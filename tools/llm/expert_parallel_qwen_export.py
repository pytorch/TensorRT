"""Qwen MoE block: profile WORLD expert parallelism and qualify local kernels.

Run with torchtrtrun on a Torch-TensorRT build containing native collectives.
This is a single-block, fixed-shape experiment; it is not an LLM serving loop.
See moe_kernel_lab/README.md for the offline agent workflow and limitations.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import timedelta
import math
import logging
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_tensorrt
from torch_tensorrt.distributed import (
    distributed_context,
    setup_nccl_for_torch_tensorrt,
)

from moe_ep_a2a_wrapper import md, shard_moe_block
from moe_kernel_lab.candidate import DTYPES, load, write_json
from moe_kernel_lab.harness import disable_profiling
from moe_kernel_lab.measure import benchmark, compare_output, decide, environment
from moe_kernel_lab.packed import install_packed_experts


def build_qwen3_block(hidden, inter, experts, topk, device, dtype, reference_experts):
    from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    config = Qwen3MoeConfig(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        num_experts=experts,
        num_experts_per_tok=topk,
        norm_topk_prob=True,
        intermediate_size=inter,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    config._experts_implementation = reference_experts
    block = Qwen3MoeSparseMoeBlock(config).eval().to(device, dtype)
    # Fused experts AND newer routers allocate torch.empty parameters.
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    return block, hidden


def load_hf_qwen3_block(model_id, layer, device, dtype, reference_experts):
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        experts_implementation=reference_experts,
    ).eval()
    block = model.model.layers[layer].mlp
    if not isinstance(block, Qwen3MoeSparseMoeBlock):
        raise ValueError(f"layer {layer} is not a Qwen3 MoE block")
    hidden = model.config.hidden_size
    block = block.to(device, dtype)
    del model
    return block, hidden


def load_captured_block(args, device, dtype):
    """Load one captured expert layer and its checkpoint router, not all 48 layers."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    info = json.loads(args.checkpoint_info.read_text())
    checkpoint = Path(info["path"])
    trace = torch.load(args.trace, map_location="cpu", weights_only=True)
    if trace["revision"] != info["revision"] or trace["model"] != info["model"]:
        raise ValueError("captured trace and checkpoint identity must match")
    weights = torch.load(
        args.trace_weights, map_location="cpu", weights_only=True, mmap=True
    )
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._experts_implementation = args.reference_experts
    with torch.device("meta"):
        block = Qwen3MoeSparseMoeBlock(config)
    key = f"model.layers.{trace['layer']}.mlp.gate.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    with safe_open(
        checkpoint / index["weight_map"][key], framework="pt", device="cpu"
    ) as source:
        gate = source.get_tensor(key)
    block.load_state_dict(
        {
            "gate.weight": gate.to(device=device, dtype=dtype),
            "experts.gate_up_proj": weights["gate_up"].to(device=device, dtype=dtype),
            "experts.down_proj": weights["down"].to(device=device, dtype=dtype),
        },
        assign=True,
    )
    block.eval()
    sample = (
        trace["hidden"]
        .reshape(1, -1, config.hidden_size)
        .to(device=device, dtype=dtype)
    )
    return (
        block,
        config.hidden_size,
        sample,
        {key: trace[key] for key in ("model", "revision", "layer", "prompt", "length")},
    )


def output(module, x):
    value = module(x)
    return value[0] if isinstance(value, (tuple, list)) else value


def capture_eager_function(function):
    """Capture a warmed fixed-input baseline; retain its output and graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            function()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_output = function()
    graph.replay()
    torch.cuda.synchronize()
    expected = function()
    torch.testing.assert_close(captured_output, expected, atol=0, rtol=0)

    def replay():
        graph.replay()
        return captured_output

    return replay


@torch.no_grad()
def verify(reference, modules, sample, iterations, rtol, atol):
    max_errors = dict.fromkeys(modules, 0.0)
    max_relative = dict.fromkeys(modules, 0.0)
    variant_passed = dict.fromkeys(modules, True)
    max_normalized = dict.fromkeys(modules, 0.0)
    min_close_fraction = dict.fromkeys(modules, 1.0)
    okay = True
    for iteration in range(iterations):
        # The first input is the actual captured workload when replay is used.
        x = sample if iteration == 0 else torch.randn_like(sample)
        dist.broadcast(x, src=0)
        expected = output(reference, x)
        for name, module in modules.items():
            actual = output(module, x)
            passed, absolute, relative = compare_output(actual, expected, rtol, atol)
            max_errors[name] = max(max_errors[name], absolute)
            max_relative[name] = max(max_relative[name], relative)
            variant_passed[name] &= passed
            difference = (actual.float() - expected.float()).abs()
            allowance = atol + rtol * expected.float().abs()
            max_normalized[name] = max(
                max_normalized[name],
                float((difference / allowance.clamp_min(1e-30)).max()),
            )
            min_close_fraction[name] = min(
                min_close_fraction[name],
                float((difference <= allowance).float().mean()),
            )
            okay &= passed
    flag = torch.tensor(int(okay), device=sample.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    errors = torch.tensor(list(max_errors.values()), device=sample.device)
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    relative = torch.tensor(list(max_relative.values()), device=sample.device)
    dist.all_reduce(relative, op=dist.ReduceOp.MAX)
    per_variant = torch.tensor(
        list(variant_passed.values()), device=sample.device, dtype=torch.int32
    )
    dist.all_reduce(per_variant, op=dist.ReduceOp.MIN)
    normalized = torch.tensor(list(max_normalized.values()), device=sample.device)
    dist.all_reduce(normalized, op=dist.ReduceOp.MAX)
    close = torch.tensor(list(min_close_fraction.values()), device=sample.device)
    dist.all_reduce(close, op=dist.ReduceOp.MIN)
    detail = {
        name: dict(
            passed=bool(passed),
            max_abs=absolute,
            relative_l2=rel,
            max_tolerance_ratio=ratio,
            minimum_close_fraction=fraction,
        )
        for name, passed, absolute, rel, ratio, fraction in zip(
            max_errors,
            per_variant.tolist(),
            errors.tolist(),
            relative.tolist(),
            normalized.tolist(),
            close.tolist(),
        )
    }
    if not flag.item():
        raise AssertionError(f"dense-reference mismatch on at least one rank: {detail}")
    return detail


def export_compile(module, sample, args):
    with torch.no_grad():
        exported = torch.export.export(module, (sample,))
    targets = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    counts = {
        "all_to_all": sum("all_to_all_single" in target for target in targets),
        "all_gather": sum("all_gather_into_tensor" in target for target in targets),
        "reduce_scatter": sum("reduce_scatter_tensor" in target for target in targets),
        "all_reduce": sum(
            "_c10d_functional.all_reduce" in target for target in targets
        ),
    }
    expected = (
        {"all_to_all": 0, "all_gather": 0, "all_reduce": 1}
        if type(module).__name__
        in ("ReplicatedInputMoE", "ReplicatedGroupedMoE", "ReplicatedOrderedMoE")
        else {"all_to_all": 2, "all_gather": 1, "all_reduce": 0}
    )
    if type(module).__name__ == "ReplicatedReturnMoE":
        expected = {"all_to_all": 1, "all_gather": 1, "all_reduce": 0}
    if type(module).__name__ == "ReplicatedScatterMoE":
        expected = {"all_to_all": 0, "all_gather": 1, "all_reduce": 0}
    expected["reduce_scatter"] = int(type(module).__name__ == "ReplicatedScatterMoE")
    if counts != expected:
        raise AssertionError(f"EP export lost communication boundaries: {counts}")
    # Distributed builders must not concurrently overwrite one timing-cache file.
    timing_dir = args.report.parent / "timing-cache"
    timing_dir.mkdir(parents=True, exist_ok=True)
    compiled = torch_tensorrt.dynamo.compile(
        exported,
        inputs=[sample],
        min_block_size=1,
        require_full_compilation=True,
        use_python_runtime=args.python_runtime,
        use_distributed_mode_trace=True,
        enabled_precisions={sample.dtype},
        timing_cache_path=str(
            timing_dir / f"{args.report.stem}-rank{dist.get_rank()}.bin"
        ),
    )
    engines = [
        m
        for m in compiled.modules()
        if type(m).__name__ in ("TorchTensorRTModule", "PythonTorchTensorRTModule")
    ]
    if len(engines) != 1:
        raise AssertionError(
            f"expected one fully compiled TRT engine, found {len(engines)}"
        )
    disable_profiling(compiled)
    return compiled, counts


@torch.no_grad()
def run(args):
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = getattr(torch, args.dtype)
    torch.backends.cuda.preferred_blas_library(args.blas_backend)
    torch.manual_seed(0)
    provenance = None
    if args.trace:
        block, hidden, sample, provenance = load_captured_block(args, device, dtype)
    elif args.hf_model:
        block, hidden = load_hf_qwen3_block(
            args.hf_model, args.layer, device, dtype, args.reference_experts
        )
    else:
        block, hidden = build_qwen3_block(
            args.hidden,
            args.inter,
            args.experts,
            args.topk,
            device,
            dtype,
            args.reference_experts,
        )
    # Identical weights on all ranks, including separate-process HF loading.
    for parameter in block.parameters():
        dist.broadcast(parameter, src=0)
    tokens = (
        sample.shape[1]
        if args.trace
        else (args.tokens if args.tokens is not None else 8 * world_size)
    )
    if args.trace and args.tokens is not None and args.tokens != tokens:
        raise ValueError("--tokens must match the captured input length")
    if tokens <= 0 or tokens % world_size:
        raise ValueError("tokens must be positive and divisible by world_size")
    if not args.trace:
        sample = torch.randn(1, tokens, hidden, device=device, dtype=dtype)
    dist.broadcast(sample, src=0)

    variants = {}
    eager_only = {}
    if args.eager_compact_return:
        from moe_kernel_lab.replicated_return_ep import CompactReturnMoE

        eager_only["compact_return"] = CompactReturnMoE(
            shard_moe_block(block, world_size, rank).eval()
        ).eval()
    baseline_names = ["packed"] if args.skip_loop else ["loop", "packed"]
    for name in baseline_names:
        wrapped = shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
        if wrapped._capacity(tokens // world_size) < tokens // world_size:
            raise ValueError(
                "acceptance requires dropless capacity; omit --capacity-factor or use at least E/top_k"
            )
        if name == "packed":
            install_packed_experts(wrapped)
        variants[name] = wrapped
    if args.indexed_routing:
        from moe_kernel_lab.routing import install_indexed_routing

        variants["indexed"] = install_indexed_routing(
            install_packed_experts(
                shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
            )
        )
    if args.scalable_routing:
        from moe_kernel_lab.scalable_routing import install_scalable_routing

        variants["scalable"] = install_scalable_routing(
            install_packed_experts(
                shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
            )
        )
    if args.cuda_routing:
        from moe_kernel_lab.routing_kernel import install_cuda_routing

        variants["cuda_routing"] = install_cuda_routing(
            install_packed_experts(
                shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
            )
        )
    if args.aot_scalable_routing:
        from moe_kernel_lab.aot_scalable_routing import install_aot_scalable_routing

        variants["aot_scalable"] = install_aot_scalable_routing(
            install_packed_experts(
                shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
            )
        )
    if args.aot_histogram_routing:
        from moe_kernel_lab.aot_scalable_routing import install_aot_scalable_routing

        variants["aot_histogram"] = install_aot_scalable_routing(
            install_packed_experts(
                shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
            ),
            histogram=True,
        )
    if args.fused_experts:
        from moe_kernel_lab.fused_experts import install_fused_experts
        from moe_kernel_lab.routing import install_indexed_routing

        fused = shard_moe_block(block, world_size, rank, args.capacity_factor).eval()
        fused = install_fused_experts(
            fused, world_size * fused._capacity(tokens // world_size)
        )
        if args.aot_scalable_routing:
            from moe_kernel_lab.aot_scalable_routing import install_aot_scalable_routing

            variants["trtllm"] = install_aot_scalable_routing(fused)
        elif args.scalable_routing:
            from moe_kernel_lab.scalable_routing import install_scalable_routing

            variants["trtllm"] = install_scalable_routing(fused)
        elif args.cuda_routing:
            from moe_kernel_lab.routing_kernel import install_cuda_routing

            variants["trtllm"] = install_cuda_routing(fused)
        else:
            variants["trtllm"] = install_indexed_routing(fused)
    if args.destination_routing:
        from moe_kernel_lab.destination_ep import DestinationMoE

        variants["destination"] = DestinationMoE(
            shard_moe_block(block, world_size, rank).eval(),
            aot_routing=args.aot_scalable_routing,
        ).eval()
    if args.replicated_input:
        from moe_kernel_lab.replicated_ep import ReplicatedInputMoE

        variants["replicated"] = ReplicatedInputMoE(
            shard_moe_block(block, world_size, rank).eval()
        ).eval()
    if args.replicated_grouped:
        from moe_kernel_lab.replicated_grouped_ep import ReplicatedGroupedMoE

        variants["replicated_grouped"] = ReplicatedGroupedMoE(
            shard_moe_block(block, world_size, rank).eval()
        ).eval()
    if args.replicated_ordered:
        from moe_kernel_lab.replicated_ordered_ep import ReplicatedOrderedMoE

        variants["replicated_ordered"] = ReplicatedOrderedMoE(
            shard_moe_block(block, world_size, rank).eval()
        ).eval()
    if args.replicated_return:
        from moe_kernel_lab.replicated_return_ep import ReplicatedReturnMoE

        variants["replicated_return"] = ReplicatedReturnMoE(
            shard_moe_block(block, world_size, rank).eval(),
            use_cutile=args.cutile_slots,
        ).eval()
    if args.replicated_scatter:
        from moe_kernel_lab.replicated_scatter_ep import ReplicatedScatterMoE

        variants["replicated_scatter"] = ReplicatedScatterMoE(
            shard_moe_block(block, world_size, rank).eval(),
            use_cutile=args.cutile_slots,
        ).eval()
    candidate = None
    if args.kernel_candidate:
        from moe_kernel_lab.plugin import register_candidate

        candidate = load(args.kernel_candidate)
        if candidate.dtype != args.dtype:
            raise ValueError("candidate dtype must match --dtype")
        activation = register_candidate(args.kernel_candidate)
        variants["candidate"] = install_packed_experts(
            shard_moe_block(block, world_size, rank, args.capacity_factor).eval(),
            activation,
        )
    packed = variants["packed"]
    workload = dict(
        schema=1,
        dtype=args.dtype,
        experts_per_rank=packed.experts_per_rank,
        rows=world_size * packed._capacity(tokens // world_size),
        hidden=hidden,
        intermediate=packed.packed_experts.down.shape[-1],
        world_size=world_size,
        tokens=tokens,
        dropless=True,
        eager_blas=args.blas_backend,
        trt_gemm_backend="TensorRT-selected",
        cuda_graphs=args.cuda_graphs,
        eager_cuda_graphs=args.capture_eager,
        scope="single_qwen_moe_block",
        reference_experts=args.reference_experts,
        input_layout="identical full hidden states on every EP rank",
        replicated_input_candidate=args.replicated_input,
        replicated_grouped_candidate=args.replicated_grouped,
        replicated_ordered_candidate=args.replicated_ordered,
        replicated_return_candidate=args.replicated_return,
        replicated_scatter_candidate=args.replicated_scatter,
        cutile_slots=args.cutile_slots,
        provenance=provenance,
        captured_trace=str(args.trace) if args.trace else None,
        captured_weights=str(args.trace_weights) if args.trace_weights else None,
        environment=environment(),
        profiles=str(args.profile_dir.resolve()) if args.profile_dir else None,
        routing_candidates=dict(
            indexed=args.indexed_routing,
            cuda=args.cuda_routing,
            scalable=args.scalable_routing,
            aot_scalable=args.aot_scalable_routing,
            aot_histogram=args.aot_histogram_routing,
            destination=args.destination_routing,
        ),
        fused_experts=("flashinfer_trtllm_bf16" if args.fused_experts else None),
        fused_skips_zero_rows=args.fused_experts,
        actual_assignments_global=tokens * packed.top_k,
        allocated_expert_rows_global=(
            packed.num_experts * world_size * packed._capacity(tokens // world_size)
        ),
    )
    if rank == 0:
        write_json(args.workload, workload)
    report = dict(
        status="built_only" if args.build_only else "verified",
        workload=workload,
        candidate_id=candidate.identity if candidate else None,
        candidate_backend=candidate.backend if candidate else None,
        plugin_mode=(
            ("aot" if candidate.backend == "cuda" else "jit") if candidate else None
        ),
        distributed_block_accepted=False,
        deployment_accepted=False,
        parent="WORLD",
        tolerances=dict(rtol=args.rtol, atol=args.atol, relative_l2_limit=0.02),
    )
    report["eager_errors"] = verify(
        block,
        {**variants, **eager_only},
        sample,
        args.verify_iters,
        args.rtol,
        args.atol,
    )
    report["eager_only_variants"] = list(eager_only)
    report["router_scope"] = (
        "Every timing includes the checkpoint router. Padded EP routes its local token shard; "
        "replicated-input EP and dense eager route the full shared batch. "
        "The logical block inputs match, but per-rank work differs; "
        "compact_return_eager uses variable-size eager NCCL and is not compiled."
    )
    if rank == 0:
        print("EAGER_VERIFIED", report["eager_errors"], flush=True)
    compiled, collective_counts = {}, {}
    # Same parent during build and execution; compatible with the explicit
    # WORLD contract in #4772 and the parent metadata in #4829.
    with ExitStack() as stack:
        stack.enter_context(distributed_context(dist.group.WORLD))
        for name, module in variants.items():
            if rank == 0:
                print("BUILDING_TRT", name, flush=True)
            compiled[name], collective_counts[name] = export_compile(
                module, sample, args
            )
            # Register each engine for communicator release even if a later
            # candidate fails to compile or verify.
            stack.enter_context(distributed_context(dist.group.WORLD, compiled[name]))
        report["exported_collectives"] = collective_counts
        old_graph_mode = torch_tensorrt.runtime.get_cudagraphs_mode()
        stack.callback(torch_tensorrt.runtime.set_cudagraphs_mode, old_graph_mode)
        torch_tensorrt.runtime.set_cudagraphs_mode(args.cuda_graphs)
        if not args.build_only:
            report["trt_errors"] = verify(
                block, compiled, sample, args.verify_iters, args.rtol, args.atol
            )
            if rank == 0:
                print("TRT_VERIFIED", report["trt_errors"], flush=True)
            if args.profile_dir:
                args.profile_dir.mkdir(parents=True, exist_ok=True)
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                    with_stack=True,
                ) as profiler:
                    for name, module in {"packed_eager": packed, **compiled}.items():
                        with torch.profiler.record_function(
                            f"qwen_ep/{name}/rank{rank}"
                        ):
                            output(module, sample)
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(
                    str(args.profile_dir / f"rank-{rank}.json")
                )
                (args.profile_dir / f"rank-{rank}.txt").write_text(
                    profiler.key_averages().table(
                        sort_by="self_device_time_total", row_limit=40
                    )
                )
            if args.benchmark:
                functions = {
                    name: (lambda module=module: output(module, sample))
                    for name, module in compiled.items()
                }
                functions.update(
                    {
                        "dense_eager": lambda: output(block, sample),
                        "packed_eager": lambda: output(packed, sample),
                    }
                )
                if "loop" in variants:
                    functions["loop_eager"] = lambda: output(variants["loop"], sample)
                for name, module in variants.items():
                    functions[f"{name}_eager"] = lambda module=module: output(
                        module, sample
                    )
                for name, module in eager_only.items():
                    functions[f"{name}_eager"] = lambda module=module: output(
                        module, sample
                    )
                if args.capture_eager:
                    for name in list(functions):
                        if name.endswith("_eager"):
                            functions[name] = capture_eager_function(functions[name])
                # Debug logging and engine profiling must not dominate timings.
                with torch_tensorrt.logging.errors():
                    report["timings"] = benchmark(
                        functions, args.warmup, args.iters, distributed=True
                    )
                if args.cpu_profile_iterations:
                    import cProfile
                    import pstats

                    args.profile_dir.mkdir(parents=True, exist_ok=True)
                    for name, function in functions.items():
                        dist.barrier()
                        torch.cuda.synchronize()
                        profiler = cProfile.Profile() if rank == 0 else None
                        if profiler is not None:
                            profiler.enable()
                        for _ in range(args.cpu_profile_iterations):
                            function()
                            torch.cuda.synchronize()
                        if profiler is not None:
                            profiler.disable()
                            with (args.profile_dir / f"{name}-host.txt").open(
                                "w"
                            ) as stream:
                                pstats.Stats(profiler, stream=stream).sort_stats(
                                    "cumulative"
                                ).print_stats(60)
                    report["cpu_profiles"] = {
                        "directory": str(args.profile_dir),
                        "iterations": args.cpu_profile_iterations,
                        "scope": "rank-zero instrumented host-call diagnostics after timing; not acceptance samples",
                    }
                if args.cuda_routing:
                    report["cuda_routing_decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "cuda_routing",
                        args.min_speedup,
                    )
                if args.fused_experts:
                    report["fused_expert_decision"] = decide(
                        report["timings"], baseline_names, "trtllm", args.min_speedup
                    )
                if args.indexed_routing:
                    report["indexed_routing_decision"] = decide(
                        report["timings"], baseline_names, "indexed", args.min_speedup
                    )
                if args.scalable_routing:
                    report["scalable_routing_decision"] = decide(
                        report["timings"], baseline_names, "scalable", args.min_speedup
                    )
                if args.aot_scalable_routing:
                    report["aot_scalable_routing_decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "aot_scalable",
                        args.min_speedup,
                    )
                if args.aot_histogram_routing:
                    report["aot_histogram_routing_decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "aot_histogram",
                        args.min_speedup,
                    )
                if args.destination_routing:
                    report["destination_routing_decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "destination",
                        args.min_speedup,
                    )
                if args.replicated_input:
                    report["replicated_input_decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "replicated",
                        args.min_speedup,
                    )
                if args.replicated_grouped:
                    report["replicated_grouped_decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "replicated_grouped",
                        args.min_speedup,
                    )
                for name, enabled in (
                    ("replicated_ordered", args.replicated_ordered),
                    ("replicated_return", args.replicated_return),
                    ("replicated_scatter", args.replicated_scatter),
                ):
                    if enabled:
                        report[f"{name}_decision"] = decide(
                            report["timings"], baseline_names, name, args.min_speedup
                        )
                if candidate:
                    report["decision"] = decide(
                        report["timings"],
                        baseline_names,
                        "candidate",
                        args.min_speedup,
                    )
                    report["distributed_block_accepted"] = (
                        world_size > 1 and report["decision"]["performance_pass"]
                    )
                decisions = {
                    "indexed": report.get("indexed_routing_decision"),
                    "scalable": report.get("scalable_routing_decision"),
                    "aot_scalable": report.get("aot_scalable_routing_decision"),
                    "aot_histogram": report.get("aot_histogram_routing_decision"),
                    "destination": report.get("destination_routing_decision"),
                    "replicated": report.get("replicated_input_decision"),
                    "replicated_grouped": report.get("replicated_grouped_decision"),
                    "replicated_ordered": report.get("replicated_ordered_decision"),
                    "replicated_return": report.get("replicated_return_decision"),
                    "replicated_scatter": report.get("replicated_scatter_decision"),
                    "cuda_routing": report.get("cuda_routing_decision"),
                    "trtllm": report.get("fused_expert_decision"),
                    "candidate": report.get("decision"),
                }
                report["accepted_variants"] = [
                    name
                    for name, decision in decisions.items()
                    if decision is not None and decision["performance_pass"]
                ]
                report["distributed_block_accepted"] = world_size > 1 and bool(
                    report["accepted_variants"]
                )
    if rank == 0:
        write_json(args.report, report)
        print(
            f"report={args.report} distributed_block_accepted={report['distributed_block_accepted']}",
            flush=True,
        )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--inter", type=int, default=128)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--hf-model")
    parser.add_argument("--checkpoint-info", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--trace-weights", type=Path)
    parser.add_argument(
        "--reference-experts",
        choices=["grouped_mm", "batched_mm", "eager"],
        default="grouped_mm",
    )
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument(
        "--blas-backend",
        choices=("cublas", "cublaslt"),
        default="cublas",
        help="PyTorch eager GEMMs only; TensorRT selects its own GEMM tactics",
    )
    parser.add_argument(
        "--capacity-factor",
        type=float,
        help="default is guaranteed dropless; lower-capacity acceptance runs are rejected",
    )
    parser.add_argument(
        "--skip-loop",
        action="store_true",
        help="Use the packed TRT baseline without compiling one MLP per expert",
    )
    parser.add_argument(
        "--cuda-routing",
        action="store_true",
        help="Compare CUDA AOT prefix routing with packed expert GEMMs",
    )
    parser.add_argument(
        "--scalable-routing",
        action="store_true",
        help="Compare three-pass stable routing through a JIT QDP plugin; requires Triton",
    )
    parser.add_argument(
        "--aot-scalable-routing",
        action="store_true",
        help="Compare three-pass CUDA routing embedded as AOT QDP kernels",
    )
    parser.add_argument(
        "--aot-histogram-routing",
        action="store_true",
        help="Compare AOT routing with a warp-histogram first pass and packed GEMMs",
    )
    parser.add_argument(
        "--fused-experts",
        action="store_true",
        help="Compare FlashInfer TRTLLM BF16 experts with indexed routing; requires aligned dimensions",
    )
    parser.add_argument(
        "--destination-routing",
        action="store_true",
        help="Compare static dropless destination packing with FlashInfer experts; requires CUDA BF16 and aligned dimensions",
    )
    parser.add_argument(
        "--replicated-input",
        action="store_true",
        help="Compare FlashInfer local experts plus one all-reduce; requires identical full inputs on every rank",
    )
    parser.add_argument(
        "--replicated-grouped",
        action="store_true",
        help="Compare replicated-input grouped GEMMs with FP32 all-reduce accumulation",
    )
    parser.add_argument(
        "--replicated-ordered",
        action="store_true",
        help="Preserve top-k slots through a BF16 all-reduce, then use the reference summation order",
    )
    parser.add_argument(
        "--replicated-return",
        action="store_true",
        help="Use replicated inputs directly, return expert slots with one all-to-all, then gather combined outputs",
    )
    parser.add_argument(
        "--replicated-scatter",
        action="store_true",
        help="Reduce-scatter ordered expert slots, sum local top-k, then all-gather outputs",
    )
    parser.add_argument(
        "--cutile-slots",
        action="store_true",
        help="Fuse local activation and slot writes in return/scatter candidates using cuTile",
    )
    parser.add_argument(
        "--eager-compact-return",
        action="store_true",
        help="Add a router-inclusive variable-size eager return baseline; CUDA BF16 only, not compiled",
    )
    parser.add_argument(
        "--indexed-routing",
        action="store_true",
        help="Compare direct indexed token dispatch/combine against dense routing",
    )
    parser.add_argument("--kernel-candidate", type=Path)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--cpu-profile-iterations", type=int, default=0)
    parser.add_argument("--workload", type=Path, default=Path("qwen_workload.json"))
    parser.add_argument("--report", type=Path, default=Path("qwen_report.json"))
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--python-runtime", action="store_true")
    parser.add_argument("--verify-iters", type=int, default=5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Capture/replay every TRT variant; eager baselines remain uncaptured",
    )
    parser.add_argument(
        "--capture-eager",
        action="store_true",
        help="Also capture fixed-input eager baselines for a graph-to-graph comparison; requires --cuda-graphs",
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    args = parser.parse_args()
    if args.cutile_slots and not (args.replicated_return or args.replicated_scatter):
        parser.error(
            "--cutile-slots requires --replicated-return or --replicated-scatter"
        )
    if args.cutile_slots and args.dtype != "bfloat16":
        parser.error("--cutile-slots currently requires --dtype bfloat16")
    if args.replicated_scatter and args.dtype != "bfloat16":
        parser.error("--replicated-scatter currently requires --dtype bfloat16")
    if args.eager_compact_return and (args.dtype != "bfloat16" or args.capture_eager):
        parser.error(
            "eager compact return requires BF16 and cannot be CUDA-graph captured"
        )
    if args.cpu_profile_iterations < 0 or (
        args.cpu_profile_iterations and (not args.profile_dir or not args.benchmark)
    ):
        parser.error("positive CPU profiling requires --profile-dir and --benchmark")
    if args.capture_eager and not args.cuda_graphs:
        parser.error("--capture-eager requires --cuda-graphs")
    replay_fields = (args.trace, args.trace_weights, args.checkpoint_info)
    if any(replay_fields) and not all(replay_fields):
        parser.error(
            "captured replay requires --trace, --trace-weights and --checkpoint-info"
        )
    if args.trace and args.hf_model:
        parser.error("select either captured replay or --hf-model")
    if args.verify_iters < 1 or args.iters < 1 or args.warmup < 0:
        parser.error("positive verify-iters/iters and nonnegative warmup required")
    if any(not math.isfinite(value) or value < 0 for value in (args.rtol, args.atol)):
        parser.error("tolerances must be finite and nonnegative")
    if not math.isfinite(args.min_speedup) or args.min_speedup <= 1:
        parser.error("min-speedup must be finite and greater than one")
    return args


def main():
    args = parse_args()
    torch_tensorrt.logging.set_level(logging.WARNING)
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29557")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    if rank == 0:
        args.report.unlink(missing_ok=True)
    try:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=10))
        setup_nccl_for_torch_tensorrt()
        md.set_config(dist.get_world_size(), rank, dist.group.WORLD.group_name)
        run(args)
    except Exception as exc:
        if rank == 0:
            write_json(
                args.report,
                dict(
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    distributed_block_accepted=False,
                    deployment_accepted=False,
                ),
            )
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
