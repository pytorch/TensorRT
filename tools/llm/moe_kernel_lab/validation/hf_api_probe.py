#!/usr/bin/env python3
"""Exercise HF's public EP loader, check logits, and probe torch.export separately."""

import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from transformers import AutoModelForCausalLM, Qwen3MoeConfig
from transformers.distributed import DistributedConfig


def replicated_tp_plan(model):
    """Explicit public no-sharding rules for an expert-only mesh.

    Transformers 5.23 documents an empty TP plan, but its loader rejects any
    empty resolved plan with tp_size > 1. Replacing every default TP rule with
    the registered `replicate` style preserves full attention/router execution.
    The EP plan still takes precedence for expert parameters and dispatch.
    """
    if not model.tp_plan:
        raise ValueError(
            "model needs a default TP plan to build explicit replicate rules"
        )
    return dict.fromkeys(model.tp_plan, "replicate")


def resolve_ep_implementation(name):
    if name not in (
        "ordered_slots",
        "hybrid_ordered",
        "return_only",
        "hybrid_return",
        "hybrid_return_graph",
    ):
        return name
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from moe_kernel_lab.hf_ep_backend import (
        register_hybrid_ordered_ep,
        register_ordered_ep,
        register_return_ep,
    )

    if name in ("return_only", "hybrid_return", "hybrid_return_graph"):
        return register_return_ep(
            hybrid=name != "return_only", graph=name == "hybrid_return_graph"
        )
    return (
        register_hybrid_ordered_ep()
        if name == "hybrid_ordered"
        else register_ordered_ep()
    )


def verify_export(exported, module, inputs, changed_inputs, kwargs, path):
    """Check live and reloaded programs on two shared inputs, with real NCCL."""

    def output(value):
        return value.logits if hasattr(value, "logits") else value

    with torch.no_grad():
        expected = [
            output(module(*values, **kwargs)) for values in (inputs, changed_inputs)
        ]
        live = exported.module()
        for values, reference in zip((inputs, changed_inputs), expected):
            torch.testing.assert_close(output(live(*values, **kwargs)), reference)
        torch.export.save(exported, path)
        loaded = torch.export.load(path).module()
        for values, reference in zip((inputs, changed_inputs), expected):
            torch.testing.assert_close(output(loaded(*values, **kwargs)), reference)
        torch.save(
            {
                "world_size": dist.get_world_size(),
                "inputs": [
                    tuple(value.cpu() for value in values)
                    for values in (inputs, changed_inputs)
                ],
                "expected": [value.cpu() for value in expected],
                "kwargs": kwargs,
            },
            path.with_suffix(".fixtures.pt"),
        )
    return {
        "executed_inputs": 2,
        "live_execution_passed": True,
        "save_reload_execution_passed": True,
        "artifact": str(path),
        "boundary": "Same live process-group registry; not a fresh distributed launch or TensorRT engine.",
    }


def verify_native_block(
    exported,
    module,
    hidden,
    changed,
    directory,
    *,
    expected_all_reduce=1,
    precision=None,
    label="block",
    save_native=False,
):
    """Probe one WORLD-bound native engine from an HF ordered export."""
    import torch_tensorrt
    from moe_kernel_lab.harness import disable_profiling
    from torch_tensorrt.distributed import distributed_context

    targets = [str(node.target) for node in exported.graph.nodes]
    count = sum("_c10d_functional.all_reduce" in target for target in targets)
    if count != expected_all_reduce:
        raise RuntimeError(
            f"expected {expected_all_reduce} ordered all-reduces, found {count}"
        )
    with torch.no_grad(), distributed_context(dist.group.WORLD):
        compiled = torch_tensorrt.dynamo.compile(
            exported,
            inputs=[hidden],
            min_block_size=1,
            require_full_compilation=True,
            use_python_runtime=False,
            use_distributed_mode_trace=True,
            enabled_precisions={precision or hidden.dtype},
            disable_tf32=True,
            timing_cache_path=str(
                directory / f"trt-{label}-cache-rank{dist.get_rank()}.bin"
            ),
        )
        engines = [
            child
            for child in compiled.modules()
            if type(child).__name__
            in ("TorchTensorRTModule", "PythonTorchTensorRTModule")
        ]
        if len(engines) != 1:
            raise RuntimeError(f"expected one native engine, found {len(engines)}")
        disable_profiling(compiled)
        errors = []
        references = []
        with distributed_context(dist.group.WORLD, compiled):
            for value in (hidden, changed):
                expected, actual = module(value), compiled(value)
                if isinstance(actual, (tuple, list)):
                    actual = actual[0]
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                errors.append((actual - expected).abs().max().item())
                references.append(expected.cpu())
        if save_native:
            artifact = directory / f"native-{label}-rank{dist.get_rank()}.pt2"
            torch_tensorrt.save(
                compiled, str(artifact), output_format="exported_program", retrace=False
            )
            torch.save(
                {
                    "world_size": dist.get_world_size(),
                    "inputs": [(value.cpu(),) for value in (hidden, changed)],
                    "expected": references,
                    "kwargs": {},
                    "atol": 1e-5,
                    "rtol": 1e-4,
                },
                artifact.with_suffix(".fixtures.pt"),
            )
    return {
        "passed": True,
        "engines": len(engines),
        "all_reduce_layers": count,
        "maximum_absolute_error": max(errors),
        "atol": 1e-5,
        "rtol": 1e-4,
        "trt_tf32_enabled": False,
        "saved_artifact": str(artifact) if save_native else None,
        "boundary": f"Small random FP32 {label}, fixed shape, WORLD parent; no pretrained or cached-generation qualification. Saved artifacts need the separate fresh-load check.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--verify-export", action="store_true")
    parser.add_argument("--compile-block", action="store_true")
    parser.add_argument("--compile-full", action="store_true")
    parser.add_argument("--save-native", action="store_true")
    parser.add_argument("--tp-size", type=int)
    parser.add_argument("--expert-only", action="store_true")
    parser.add_argument("--input-tokens", type=int, default=32)
    parser.add_argument(
        "--implementation",
        choices=[
            "all_reduce",
            "all_to_all",
            "ordered_slots",
            "hybrid_ordered",
            "return_only",
            "hybrid_return",
            "hybrid_return_graph",
        ],
        default="all_to_all",
    )
    args = parser.parse_args()
    if args.compile_full or args.save_native:
        args.compile_block = True
    if args.verify_export or args.compile_block:
        args.export = True
    if args.compile_block and (
        not args.expert_only
        or args.implementation not in ("ordered_slots", "hybrid_ordered")
    ):
        parser.error("compile-block currently probes expert-only ordered backends")
    if args.input_tokens < 1:
        parser.error("input-tokens must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        torch.manual_seed(123)
        config = Qwen3MoeConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            norm_topk_prob=True,
        )
        model = AutoModelForCausalLM.from_config(config)
        model.save_pretrained(args.checkpoint)
        print("Prepared random tiny Qwen3 MoE checkpoint:", args.checkpoint, flush=True)
        return

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl",
        device_id=torch.device("cuda", torch.cuda.current_device()),
        timeout=timedelta(seconds=180),
    )
    report = {
        "rank": rank,
        "world_size": world,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "implementation": args.implementation,
        "checkpoint": str(args.checkpoint),
        "pretrained": False,
    }
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        reference = (
            AutoModelForCausalLM.from_pretrained(
                args.checkpoint,
                dtype=torch.float32,
                attn_implementation="eager",
                experts_implementation="batched_mm",
            )
            .to(device)
            .eval()
        )
        tp_size = args.tp_size or world
        if world % tp_size:
            raise ValueError("tp-size must divide world-size")
        if args.expert_only and tp_size != world:
            raise ValueError("expert-only probing requires tp-size equal to world size")
        distributed_config = DistributedConfig(
            tp_size=tp_size,
            tp_plan=replicated_tp_plan(reference) if args.expert_only else None,
            fsdp_size=world // tp_size,
            ep_size=world,
            ep_implementation=resolve_ep_implementation(args.implementation),
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint,
            dtype=torch.float32,
            attn_implementation="eager",
            experts_implementation="batched_mm",
            distributed_config=distributed_config,
        ).eval()
        report["distributed_config"] = distributed_config.to_dict()
        report["expert_only"] = args.expert_only
        report["ep_plan"] = model.ep_plan
        parameter = model.model.layers[0].mlp.experts.gate_up_proj
        report["local_expert_weight_shape"] = list(parameter.to_local().shape)
        input_ids = torch.arange(args.input_tokens, device=device).reshape(1, -1) % 256
        report["input_tokens"] = args.input_tokens
        # FSDP's parameter all-gather updates version counters; inference_mode
        # tensors cannot provide these. no_grad still disables autograd.
        with torch.no_grad():
            expected = reference(input_ids, use_cache=False).logits
            for _ in range(2):
                actual = model(input_ids, use_cache=False).logits
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile:
                actual = model(input_ids, use_cache=False).logits
                torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        report["max_abs_error"] = (actual - expected).abs().max().item()
        report["eager_passed"] = True
        if args.implementation == "hybrid_return_graph" and args.input_tokens == 1:
            experts = model.model.layers[0].mlp.experts
            original = experts.gate_up_proj
            with torch.no_grad():
                experts.gate_up_proj = torch.nn.Parameter(
                    original.clone(), requires_grad=original.requires_grad
                )
                try:
                    model(input_ids, use_cache=False)
                except RuntimeError as error:
                    if "weight storage changed" not in str(error):
                        raise
                    report["changed_weight_storage_rejected"] = True
                else:
                    raise AssertionError("HF graph accepted replaced expert storage")
                finally:
                    experts.gate_up_proj = original
                restored = model(input_ids, use_cache=False).logits
            torch.testing.assert_close(restored, actual, atol=0, rtol=0)
            report["original_weight_storage_restored"] = True
            from moe_kernel_lab.hf_ep_backend import hybrid_execution_counts

            report["graph_execution"] = hybrid_execution_counts()
            graphs = report["graph_execution"]["graph_statistics"]
            if len(graphs) != len(model.model.layers) or any(
                row["captures"] != 1 or row["replays"] < 3 for row in graphs
            ):
                raise AssertionError("HF graph smoke did not replay every expert layer")
        report["collective_events"] = {
            event.key: event.count
            for event in profile.key_averages()
            if any(
                s in event.key.lower()
                for s in [
                    "all_to_all",
                    "alltoall",
                    "all_gather",
                    "allgather",
                    "all_reduce",
                    "allreduce",
                ]
            )
        }
        if args.export:
            block = model.model.layers[0].mlp
            hidden = torch.ones(1, args.input_tokens, 128, device=device)
            changed = hidden + torch.linspace(
                -1, 1, hidden.numel(), device=device
            ).reshape_as(hidden)
            try:
                with torch.no_grad():
                    exported = torch.export.export(block, (hidden,), strict=False)
                report["export_passed"] = True
                (args.output / f"export-rank{rank}.txt").write_text(str(exported.graph))
                if args.verify_export:
                    report["block_export_execution"] = verify_export(
                        exported,
                        block,
                        (hidden,),
                        (changed,),
                        {},
                        args.output / f"block-rank{rank}.pt2",
                    )
                if args.compile_block:
                    try:
                        report["native_block"] = verify_native_block(
                            exported,
                            block,
                            hidden,
                            changed,
                            args.output,
                            save_native=args.save_native,
                        )
                    except Exception as error:  # noqa: BLE001 - compatibility probe
                        report["native_block"] = {
                            "passed": False,
                            "error": f"{type(error).__name__}: {error}",
                        }
            except Exception as error:  # noqa: BLE001 - record export compatibility failures
                report["export_passed"] = False
                report["export_error"] = f"{type(error).__name__}: {error}"
            # Probe the public model entry point too. A direct distributed block
            # may require DTensor inputs or enclosing FSDP all-gather hooks, so
            # its failure alone does not establish a full-model export limit.
            try:
                with torch.no_grad():
                    exported = torch.export.export(
                        model, (input_ids,), kwargs={"use_cache": False}, strict=False
                    )
                report["full_model_export_passed"] = True
                (args.output / f"full-export-rank{rank}.txt").write_text(
                    str(exported.graph)
                )
                if args.verify_export:
                    report["full_export_execution"] = verify_export(
                        exported,
                        model,
                        (input_ids,),
                        ((input_ids + 1) % model.config.vocab_size,),
                        {"use_cache": False},
                        args.output / f"full-rank{rank}.pt2",
                    )
                if args.compile_full:
                    block_ok = torch.tensor(
                        int(report.get("native_block", {}).get("passed", False)),
                        device=device,
                    )
                    dist.all_reduce(block_ok, op=dist.ReduceOp.MIN)
                    if not block_ok.item():
                        report["native_full"] = {
                            "passed": False,
                            "error": "native block failed on a rank",
                        }
                    else:

                        class LogitsOnly(torch.nn.Module):
                            def __init__(self, model):
                                super().__init__()
                                self.model = model

                            def forward(self, token_ids):
                                return self.model(token_ids, use_cache=False).logits

                        wrapper = LogitsOnly(model)
                        with torch.no_grad():
                            native_export = torch.export.export(
                                wrapper, (input_ids,), strict=False
                            )
                        (args.output / f"native-full-export-rank{rank}.txt").write_text(
                            str(native_export.graph)
                        )
                        try:
                            report["native_full"] = verify_native_block(
                                native_export,
                                wrapper,
                                input_ids,
                                (input_ids + 1) % model.config.vocab_size,
                                args.output,
                                expected_all_reduce=len(model.model.layers),
                                precision=torch.float32,
                                label="full-model",
                                save_native=args.save_native,
                            )
                        except Exception as error:  # noqa: BLE001 - compatibility probe
                            report["native_full"] = {
                                "passed": False,
                                "error": f"{type(error).__name__}: {error}",
                            }
            except Exception as error:  # noqa: BLE001 - independent compatibility probe
                report["full_model_export_passed"] = False
                report["full_model_export_error"] = f"{type(error).__name__}: {error}"
        print(json.dumps(report), flush=True)
        (args.output / f"{args.implementation}-rank{rank}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        if args.verify_export or args.compile_block:
            passed = torch.tensor(
                int(
                    report.get("export_passed", False)
                    and report.get("full_model_export_passed", False)
                    and (
                        not args.compile_block
                        or report.get("native_block", {}).get("passed", False)
                    )
                    and (
                        not args.compile_full
                        or report.get("native_full", {}).get("passed", False)
                    )
                ),
                device=device,
            )
            dist.all_reduce(passed, op=dist.ReduceOp.MIN)
            if not passed.item():
                raise RuntimeError(
                    "requested export or native validation failed on at least one rank"
                )
    finally:
        if args.implementation == "hybrid_return_graph":
            from moe_kernel_lab.hf_ep_backend import close_hf_graphs

            close_hf_graphs()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
