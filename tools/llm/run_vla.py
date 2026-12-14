# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
.. _run_vla:

Running Alpamayo 1.5 (vision-language-action model) with Torch-TensorRT
==========================================================================

`Alpamayo 1.5 <https://huggingface.co/nvidia/Alpamayo-1.5-10B>`_ is a Qwen3-VL backbone with a
flow-matching action expert. It is compiled into three Torch-TensorRT engines:

1. ``vision``: the vision tower on the camera images (fixed grid),
2. ``llm``: the text decoder (unmodified Hugging Face layers) with a static KV cache added by
   ``static_cache_v2``; it runs chunked prefill and the reasoning-token decoding,
3. ``expert``: one denoising step of the action expert, cross-attending to the decoder's KV cache.

The host keeps the data-dependent glue (tokenization, embedding lookup, mRoPE index, sampling, the
Euler loop). Requires the ``alpamayo1_5`` package (and its dataset access)::

    python run_vla.py --mode build --component all --parquet <clips.parquet>     # one process per engine
    python run_vla.py --mode reference --parquet <clips.parquet> --save ref.pt   # eager PyTorch
    python run_vla.py --mode run --parquet <clips.parquet> --ref ref.pt          # TensorRT + comparison

``--model`` is the FP16 checkpoint or a ModelOpt FP8 checkpoint directory (with a
``modelopt_state.pth``; needs ``nvidia-modelopt``). FP8 weights are re-materialized as FP16 +
fake-quant, so the exported graph carries Q/DQ nodes that TensorRT folds into FP8 kernels.
"""

import argparse
import contextlib
import gc
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_tensorrt

DEVICE = torch.device("cuda:0")
MASK_MIN = -30000.0  # additive attention-mask value that is safe in fp16
ENGINES = ("vision", "llm", "expert")


def get_args():
    ap = argparse.ArgumentParser(description="Alpamayo 1.5 with Torch-TensorRT")
    ap.add_argument("--mode", choices=["build", "run", "reference"], required=True)
    ap.add_argument("--component", choices=[*ENGINES, "all"], default="all")
    ap.add_argument("--model", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--engine_dir", default="vla_engines")
    ap.add_argument("--clip_id", help="dataset clip; or take one from --parquet")
    ap.add_argument("--parquet", help="clip list; --clip_index selects the row")
    ap.add_argument("--clip_index", type=int, default=0)
    ap.add_argument("--t0_us", type=int, default=5_100_100)
    ap.add_argument("--num_traj_samples", type=int, default=6)
    ap.add_argument("--max_generation_length", type=int, default=256)
    ap.add_argument("--diffusion_steps", type=int, help="default: the model's (10)")
    ap.add_argument(
        "--max_seq_len", type=int, default=3456, help="KV-cache length (prompt ~3.1k)"
    )
    ap.add_argument(
        "--chunk_len",
        type=int,
        default=64,
        help="max tokens per decoder call; larger profiles need tens of GB of TRT scratch",
    )
    ap.add_argument(
        "--fp8_attention_output_quant",
        action="store_true",
        help="FP8 + TensorRT < 11.6: quantize o_proj inputs anyway (see maybe_disable_attention_output_quantizers)",
    )
    ap.add_argument("--top_p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--resident",
        action="store_true",
        help="keep all engines loaded and time a second call (default: one engine at a time)",
    )
    ap.add_argument("--save", help="reference mode: write results here")
    ap.add_argument("--ref", help="run mode: reference results to compare against")
    return ap.parse_args()


# %%
# Model and data
# ^^^^^^^^^^^^^^
def is_quantized(name: str) -> bool:
    return (Path(name) / "modelopt_state.pth").exists()


def load_model(name: str):
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    if is_quantized(name):
        import modelopt.torch.opt as mto

        mto.enable_huggingface_checkpointing()
    kwargs = {}
    try:
        import flash_attn  # noqa: F401
    except ImportError:  # the checkpoint asks for FlashAttention-2; only the weights matter
        kwargs["attn_implementation"] = "sdpa"
    return Alpamayo1_5.from_pretrained(name, dtype=torch.float16, **kwargs).eval()


def load_inputs(model, args):
    from alpamayo1_5 import helper
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset

    clip_id = args.clip_id
    if clip_id is None:
        import pandas as pd

        df = pd.read_parquet(args.parquet)
        clip_id = str(df[{c.lower(): c for c in df.columns}["key"]].iloc[args.clip_index])
    data = load_physical_aiavdataset(clip_id, t0_us=args.t0_us)
    messages = helper.create_message(
        data["image_frames"].flatten(0, 1), camera_indices=data["camera_indices"]
    )
    tokenized = helper.get_processor(model.tokenizer).apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    return data, tokenized


def cast_to_fp16(module: torch.nn.Module) -> torch.nn.Module:
    """Cast leftover bf16/fp32 params and buffers to fp16 (FP8 weights are left alone)."""
    wide = (torch.bfloat16, torch.float32)
    return module._apply(lambda t: t.half() if t.dtype in wide else t)


def dequantize_real_quant_weights(module: torch.nn.Module) -> None:
    """ModelOpt real-quantized (FP8-stored) weights -> FP16 + fake-quant, which can be traced.

    The weights are already on the FP8 grid, so the exported Q/DQ pair folds back into FP8 weights.
    """
    from modelopt.torch.quantization.nn import TensorQuantizer

    for m in module.modules():
        wq = getattr(m, "weight_quantizer", None)
        if isinstance(wq, TensorQuantizer) and wq.is_enabled and wq._dequantize:
            with torch.no_grad():
                w = wq(m._parameters["weight"]).detach().to(torch.float16)
            wq._dequantize = False
            wq._fake_quant = True  # before the assignment, else the weight is re-compressed
            m._parameters["weight"] = torch.nn.Parameter(w, requires_grad=False)
            m.allow_real_quant_gemm = False


def trt_version_below(version: str) -> bool:
    import tensorrt
    from packaging.version import Version

    return Version(tensorrt.__version__) < Version(version)


def maybe_separate_sibling_input_scales(module: torch.nn.Module) -> None:
    """
    TensorRT < 11.5 needs the sibling input-scale workaround (11.5 builds these engines correctly).
    Fix for below versions by making the input scales of sibling FP8 linears (q/k/v, gate/up) differ
    in the last bit.

    The siblings read the same activation, so their calibrated input amax is identical, while their
    weight amax differs. With identical input Q/DQ and different weight scales TensorRT merges the
    GEMMs (e.g. ``[up]+[gate]`` followed by a ``MulAdd`` kernel) and builds an engine whose output is
    all NaN (fixed in TensorRT 11.5, so only applied before it). Reproduced on a single MLP of the
    Alpamayo decoder, with random weights too (H=4096, FF=12288, 64 tokens, ``mtq.FP8_DEFAULT_CFG``);
    equal weight scales or any difference in the input scales avoid it, and the Torch-TensorRT graph
    is the same in all cases. A 0.2% change of an input scale is far below the FP8 grid spacing (6%);
    applied to the eager FP8 model it changes minADE by 0.01 m or less.
    """
    if not trt_version_below("11.5"):
        return
    warnings.warn(
        "Sibling input scales cause nan outputs for TensorRT versions below 11.5."
    )
    for m in module.modules():
        for group in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            if not all(hasattr(m, name) for name in group):
                continue
            seen = set()
            for name in group:
                q = getattr(m, name).input_quantizer
                if q.amax is None:
                    continue
                while q.amax.item() in seen:
                    q.amax = (q.amax * 1.002).to(q.amax.dtype)
                seen.add(q.amax.item())


def maybe_disable_attention_output_quantizers(module: torch.nn.Module) -> None:
    """
    TensorRT < 11.6 needs the attention output (the ``o_proj`` input) of the decoder unquantized
    (fixed in TensorRT 11.6, so only applied before it).

    TensorRT fuses the FP8 Q/DQ of the attention output into the epilogue of the P.V matmul (Myelin
    kernel ``__myl_FcCastMulCast``, a ``*_by_fusion_tactic`` GEMM). With the decoder's dynamic key
    length (``static_cache_v2``) and a dynamic batch, that kernel is sometimes launched with the K
    extent and P/V strides of an earlier call: of key lengths 2240 and 2304 (batch 1, 64 tokens),
    whichever runs first is correct and the other is wrong. In layer 14 of the Alpamayo decoder,
    1 of 49 prefill chunks (2240..2303) has 38% error per token, and the errors accumulate over the
    layers (minADE +0.4 m). It is a TensorRT runtime bug (seen in 11.4 and 11.5, reproduced with the
    plain TensorRT API and with random weights, where peaked attention makes it visible). Without the
    quantizer the matmul is not fused and ``o_proj`` runs in FP16; the engine then matches the eager
    FP8 model (minADE within about 0.03 m).
    """
    if not trt_version_below("11.6"):
        return
    warnings.warn(
        "Quantizing the attention output gives wrong outputs for TensorRT versions below 11.6; "
        "it is left unquantized."
    )
    for m in module.modules():
        o_proj = getattr(m, "o_proj", None)
        if o_proj is not None and hasattr(o_proj, "input_quantizer"):
            o_proj.input_quantizer.disable()


def prepare_weights(module, args, attention_output_quant: bool = True):
    """FP16 weights; for an FP8 checkpoint also traceable fake-quant weights and the TensorRT
    version workarounds above."""
    cast_to_fp16(module).requires_grad_(False)
    if is_quantized(args.model):
        dequantize_real_quant_weights(module)
        maybe_separate_sibling_input_scales(module)
        if not attention_output_quant:
            maybe_disable_attention_output_quantizers(module)
    return module


def bmm_quantize(attn: torch.nn.Module, q, k, v):
    """ModelOpt's attention q/k/v fake-quantizers (FP8 only).

    The HF attention applies them itself, the hand-written attention below must do it too (the
    layer-0 keys have attention-sink outliers that the k quantizer saturates).
    """
    qz = [getattr(attn, f"{n}_bmm_quantizer", None) for n in "qkv"]
    return tuple(f(t) if f is not None else t for f, t in zip(qz, (q, k, v)))


def min_ade(pred_xyz, data) -> float:
    gt = data["ego_future_xyz"].cpu()[0, 0, :, :2].numpy()
    pred = pred_xyz.detach().float().cpu().numpy()[0, 0, :, :, :2]
    return float(np.linalg.norm(pred - gt[None], axis=-1).mean(-1).min())


# %%
# Export wrappers
# ^^^^^^^^^^^^^^^
# The stock HF code derives some shapes from tensor *values* (image grids, rope indices, masks).
# These are precomputed or computed on the host so that ``torch.export`` sees a static graph.
class StaticVisionEncoder(torch.nn.Module):
    """Qwen3-VL vision tower for a fixed ``image_grid_thw`` (a fixed camera rig).

    Position embeddings, rotary tables and the per-image attention layout follow from the grid, so
    they are precomputed and varlen attention becomes a batched SDPA over equally sized images.
    """

    def __init__(self, visual, grid_thw: torch.Tensor):
        super().__init__()
        assert (grid_thw == grid_thw[:1]).all(), "images must share one grid_thw"
        self.num_images = grid_thw.shape[0]
        self.tokens_per_image = int(grid_thw[0].prod())
        self.visual = visual
        with torch.no_grad():
            rot = visual.rot_pos_emb(grid_thw)
            emb = torch.cat((rot, rot), dim=-1)
            self.register_buffer("pos_embeds", visual.fast_pos_embed_interpolate(grid_thw))
        self.register_buffer("cos", emb.cos())
        self.register_buffer("sin", emb.sin())

    def _attn(self, attn, x):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            apply_rotary_pos_emb_vision,
        )

        seq = x.shape[0]
        qkv = attn.qkv(x).reshape(seq, 3, attn.num_heads, -1).permute(1, 0, 2, 3)
        q, k = apply_rotary_pos_emb_vision(qkv[0], qkv[1], self.cos, self.sin)
        q, k, v = (  # [S, H, D] -> [N, H, L, D]
            t.reshape(self.num_images, self.tokens_per_image, attn.num_heads, -1)
            .transpose(1, 2)
            for t in (q, k, qkv[2])
        )
        out = F.scaled_dot_product_attention(
            *bmm_quantize(attn, q, k, v), scale=attn.scaling
        )
        return attn.proj(out.transpose(1, 2).reshape(seq, -1))

    def forward(self, pixel_values: torch.Tensor):
        v = self.visual
        x = v.patch_embed(pixel_values) + self.pos_embeds
        deepstack = []
        for i, blk in enumerate(v.blocks):
            x = x + self._attn(blk.attn, blk.norm1(x))
            x = x + blk.mlp(blk.norm2(x))
            if i in v.deepstack_visual_indexes:
                merger = v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)]
                deepstack.append(merger(x))
        return v.merger(x), deepstack


class TextDecoder(torch.nn.Module):
    """The Qwen3-VL text decoder (unmodified HF layers), final norm and ``lm_head``.

    ``static_cache_v2`` adds the KV cache and causal mask at compile time. mRoPE comes from
    ``position_ids`` [3, B, L]; DeepStack adds the vision features [num_deepstack, 1, L, H] after
    the first layers.
    """

    def __init__(self, text_model, lm_head, num_deepstack: int):
        super().__init__()
        self.layers, self.rotary_emb = text_model.layers, text_model.rotary_emb
        self.norm, self.lm_head = text_model.norm, lm_head
        self.num_deepstack = num_deepstack

    def forward(self, hidden, position_ids, deepstack):
        position_embeddings = self.rotary_emb(hidden, position_ids)
        for i, layer in enumerate(self.layers):
            hidden = layer(
                hidden, position_embeddings=position_embeddings, attention_mask=None
            )
            if i < self.num_deepstack:
                hidden = hidden + deepstack[i]
        return self.lm_head(self.norm(hidden))


def _folded_gqa_sdpa(q, k, v, mask, scale):
    """SDPA with grouped-query attention folded into the query rows, so K/V are never expanded.

    q: [B, Hq, L, D]; k, v: [B, Hkv, S, D]; mask: additive, broadcastable to [B, 1, L, S].
    """
    B, Hq, L, D = q.shape
    groups = Hq // k.shape[1]
    q = q.reshape(B, k.shape[1], groups * L, D)
    mask = torch.cat([mask] * groups, dim=2) if groups > 1 else mask
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return out.reshape(B, Hq, L, D)


class ExpertStep(torch.nn.Module):
    """One flow-matching step: ``action_in_proj -> expert -> action_out_proj``.

    The expert is non-causal and cross-attends to the (read-only) decoder KV cache, so its attention
    is written out here rather than handled by ``static_cache_v2``. Inputs: x [B, T, C], t [B, 1, 1],
    cos/sin [B, T, D], additive mask [B, 1, T, S + T], caches 2*layers x [B, Hkv, S, D].
    """

    def __init__(self, expert, action_in_proj, action_out_proj):
        super().__init__()
        self.layers, self.norm = expert.layers, expert.norm
        self.action_in_proj, self.action_out_proj = action_in_proj, action_out_proj

    def forward(self, x, t, cos, sin, mask, caches):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        h = self.action_in_proj(x, t)
        B, L, _ = h.shape
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            n = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(n).view(B, L, -1, attn.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(n).view(B, L, -1, attn.head_dim)).transpose(1, 2)
            v = attn.v_proj(n).view(B, L, -1, attn.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat([caches[2 * i], k], dim=2)
            v = torch.cat([caches[2 * i + 1], v], dim=2)
            q, k, v = bmm_quantize(attn, q, k, v)  # after the concat, as in the HF layer
            out = _folded_gqa_sdpa(q, k, v, mask, attn.scaling)
            h = h + attn.o_proj(out.transpose(1, 2).reshape(B, L, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.action_out_proj(self.norm(h))


# %%
# Building the engines
# ^^^^^^^^^^^^^^^^^^^^
# Each builder returns (module, example_args, dynamic_shapes). Torch-TensorRT takes the engine's
# shape ranges from the exported program: min/max from the ``torch.export.Dim`` bounds and the
# optimization shape from the example args.
def build_vision(args):
    model = load_model(args.model)
    _, tokenized = load_inputs(model, args)
    visual = prepare_weights(model.vlm.model.visual.to(DEVICE), args)
    grid_thw = tokenized["image_grid_thw"].to(DEVICE)
    pixel_values = tokenized["pixel_values"].to(DEVICE, torch.float16)
    return StaticVisionEncoder(visual, grid_thw).eval(), (pixel_values,), None


def build_llm(args):
    import static_cache_v2  # adds a KV cache to every SDPA of the graphs compiled from now on

    static_cache_v2.KV_CACHE_LEN = args.max_seq_len
    model = load_model(args.model)
    text_model = model.vlm.model.language_model
    num_deepstack = len(model.vlm.config.vision_config.deepstack_visual_indexes)
    decoder = TextDecoder(text_model, model.vlm.lm_head, num_deepstack)
    prepare_weights(decoder.to(DEVICE).eval(), args, args.fp8_attention_output_quant)
    H = text_model.config.hidden_size
    B, L = 2, 8  # > 1 so that export does not specialize the dynamic dims
    example = (
        torch.randn(B, L, H, device=DEVICE, dtype=torch.float16),  # hidden
        torch.arange(L, device=DEVICE, dtype=torch.int32).expand(3, B, L).contiguous(),
        torch.zeros(num_deepstack, 1, L, H, device=DEVICE, dtype=torch.float16),
    )
    batch = torch.export.Dim("batch", min=1, max=args.num_traj_samples)
    seq = torch.export.Dim("seq", min=1, max=args.chunk_len)
    return decoder, example, ({0: batch, 1: seq}, {1: batch, 2: seq}, {2: seq})


def build_expert(args):
    model = load_model(args.model)
    step = ExpertStep(model.expert, model.action_in_proj, model.action_out_proj)
    prepare_weights(step.to(DEVICE).eval(), args)
    cfg = model.expert.config
    T, C = model.action_space.get_action_space_dims()
    B, S, D, dt = args.num_traj_samples, args.max_seq_len, cfg.head_dim, torch.float16
    kv_shape = (B, cfg.num_key_value_heads, S, D)
    example = (
        torch.randn(B, T, C, device=DEVICE, dtype=dt),  # x
        torch.zeros(B, 1, 1, device=DEVICE, dtype=dt),  # t
        torch.randn(B, T, D, device=DEVICE, dtype=dt),  # cos
        torch.randn(B, T, D, device=DEVICE, dtype=dt),  # sin
        torch.zeros(B, 1, T, S + T, device=DEVICE, dtype=dt),  # mask
        [torch.zeros(kv_shape, device=DEVICE, dtype=dt) for _ in step.layers for _ in "kv"],
    )
    return step, example, None


def run_build(args):
    if args.component == "all":
        # One process per engine: each ends with its host memory fully released.
        for component in ENGINES:
            cmd = [sys.executable, os.path.abspath(__file__), *sys.argv[1:]]
            subprocess.run(cmd + ["--component", component], check=True)
        return

    builder = {"vision": build_vision, "llm": build_llm, "expert": build_expert}
    # The builder is called in here so that this frame holds the only reference to the module and
    # it can be freed before saving (host RAM would otherwise hold weights, program and engine).
    module, example, dynamic_shapes = builder[args.component](args)
    gc.collect()  # the rest of the model, which the builder dropped
    quant_ctx = contextlib.nullcontext()
    if is_quantized(args.model):  # ModelOpt quantizers -> ``tensorrt::quantize_op`` Q/DQ nodes
        from modelopt.torch.quantization.utils import export_torch_mode

        quant_ctx = export_torch_mode()
    with torch.no_grad():
        with quant_ctx:
            ep = torch.export.export(module, example, dynamic_shapes=dynamic_shapes)
        trt_mod = torch_tensorrt.dynamo.compile(
            ep,
            inputs=torch.utils._pytree.tree_leaves(example),
            offload_module_to_cpu=True,
        )
    del module, ep, example
    gc.collect()
    torch.cuda.empty_cache()
    out_path = Path(args.engine_dir) / f"{args.component}.pt2"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch_tensorrt.save(trt_mod, str(out_path), retrace=False, pickle_protocol=4)
    print("saved", out_path)


# %%
# PyTorch reference
# ^^^^^^^^^^^^^^^^^
@torch.inference_mode()
def run_reference(args):
    from alpamayo1_5 import helper

    model = load_model(args.model).to(DEVICE)
    data, tokenized = load_inputs(model, args)
    traj = {k: data[k] for k in ("ego_history_xyz", "ego_history_rot")}
    inputs = helper.to_device({"tokenized_data": tokenized, **traj}, DEVICE)
    # Deterministic check for the decoder: logits of the first generated token.
    ids = model.fuse_traj_tokens(inputs["tokenized_data"]["input_ids"], inputs)
    td = {k: v for k, v in inputs["tokenized_data"].items() if k != "input_ids"}
    with torch.autocast(DEVICE.type, dtype=torch.float16):
        first_logits = model.vlm(input_ids=ids, **td).logits[0, -1].float().cpu()

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        t = time.perf_counter()
        pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=inputs,
            top_p=args.top_p,
            temperature=args.temperature,
            num_traj_samples=args.num_traj_samples,
            max_generation_length=args.max_generation_length,
            diffusion_kwargs={"inference_step": args.diffusion_steps},
            return_extra=True,
        )
    ms = (time.perf_counter() - t) * 1e3
    print(f"[reference] {ms:.0f} ms, minADE {min_ade(pred_xyz, data):.3f} m")
    for k, v in extra.items():
        print(f"[reference] {k}[0]: {str(v.flatten()[0])[:300]}")
    if args.save:
        torch.save(
            {"first_logits": first_logits, "pred_xyz": pred_xyz.cpu(), "ms": ms},
            args.save,
        )


# %%
# TensorRT pipeline
# ^^^^^^^^^^^^^^^^^
class TrtAlpamayo:
    def __init__(self, model, args):
        from alpamayo1_5.models.alpamayo1_5 import ExpertLogitsProcessor
        from alpamayo1_5.models.token_utils import to_special_token
        from transformers.generation.logits_process import (
            LogitsProcessorList,
            TemperatureLogitsWarper,
            TopPLogitsWarper,
        )

        self.model, self.args, self.S = model, args, args.max_seq_len
        self._engines = {}
        # Host-side pieces: the embedding table and the expert's rotary tables.
        lm = model.vlm.model.language_model
        self.embed = cast_to_fp16(lm.embed_tokens).to(DEVICE)
        self.expert_rotary = cast_to_fp16(model.expert.rotary_emb).to(DEVICE)
        # Everything heavy lives in the engines: drop the CPU copies of the weights.
        model.vlm.model.visual, model.vlm.lm_head = torch.nn.Identity(), torch.nn.Identity()
        lm.layers, model.expert.layers = torch.nn.ModuleList(), torch.nn.ModuleList()
        gc.collect()

        cfg = model.vlm.config.text_config
        self.num_layers, self.H = cfg.num_hidden_layers, cfg.hidden_size
        self.kv_shape = (cfg.num_key_value_heads, self.S, cfg.head_dim)
        self.image_token_id = model.vlm.config.image_token_id
        self.eos_id = model.tokenizer.convert_tokens_to_ids(
            to_special_token("traj_future_start")
        )
        self.pad_id = model.tokenizer.pad_token_id
        gen_eos = model.vlm.generation_config.eos_token_id
        self.gen_eos = torch.tensor(gen_eos, device=DEVICE).reshape(-1)
        # The processors of the model's own generate(), in the same order.
        c = model.config
        self.logits_processor = LogitsProcessorList(
            [
                ExpertLogitsProcessor(c.traj_token_start_idx, c.traj_vocab_size),
                TemperatureLogitsWarper(args.temperature),
                TopPLogitsWarper(args.top_p),
            ]
        )
        if args.resident:
            for name in ENGINES:
                self.engine(name)

    def engine(self, name):
        if name not in self._engines:
            t = time.perf_counter()
            path = Path(self.args.engine_dir) / f"{name}.pt2"
            self._engines[name] = torch.export.load(str(path)).module()
            print(f"[run] loaded {name} in {time.perf_counter() - t:.1f}s")
        return self._engines[name]

    def release(self, name):
        """Without --resident, free an engine once its stage is done."""
        if not self.args.resident:
            del self._engines[name]
            gc.collect()
            torch.cuda.empty_cache()

    def run_llm(self, hidden, position_ids, caches, deepstack, start, end):
        """The decoder engine; returns (logits [B, L, V], all updated caches)."""
        out = self.engine("llm")(
            hidden, position_ids.to(torch.int32), deepstack, *caches, start, end
        )
        return out[0], list(out[1:])

    def prefill(self, input_ids, tokenized):
        img, ds = self.engine("vision")(tokenized["pixel_values"].to(DEVICE, torch.float16))
        self.release("vision")
        embeds = self.embed(input_ids)
        img_mask = input_ids == self.image_token_id
        embeds = embeds.masked_scatter(img_mask[..., None].expand_as(embeds), img)
        L = input_ids.shape[1]
        deepstack = torch.zeros(len(ds), 1, L, self.H, device=DEVICE, dtype=torch.float16)
        for i, d in enumerate(ds):
            deepstack[i, 0, img_mask[0]] = d
        position_ids, rope_deltas = self.model.vlm.model.get_rope_index(
            input_ids,
            tokenized["image_grid_thw"].to(DEVICE),
            None,
            tokenized["attention_mask"].to(DEVICE),
        )
        caches = [
            torch.zeros(1, *self.kv_shape, device=DEVICE, dtype=torch.float16)
            for _ in range(2 * self.num_layers)
        ]
        # Chunked prefill: each chunk attends to the cache written by the previous ones.
        for s in range(0, L, self.args.chunk_len):
            e = min(s + self.args.chunk_len, L)
            logits, caches = self.run_llm(
                embeds[:, s:e], position_ids[:, :, s:e], caches, deepstack[:, :, s:e], s, e
            )
        return logits[:, -1], caches, rope_deltas

    def generate(self, input_ids, logits, caches, rope_deltas):
        """Sampled decoding of N samples; mirrors HF generate with the model's StopAfterEOS."""
        N, L = self.args.num_traj_samples, input_ids.shape[1]
        caches = [c.expand(N, -1, -1, -1).contiguous() for c in caches]
        seqs, logits = input_ids.expand(N, -1), logits.expand(N, -1)
        finished = torch.zeros(N, dtype=torch.bool, device=DEVICE)
        eos_found = torch.zeros(N, dtype=torch.bool, device=DEVICE)
        no_deepstack = torch.zeros(3, 1, 1, self.H, device=DEVICE, dtype=torch.float16)
        for step in range(self.args.max_generation_length):
            probs = torch.softmax(self.logits_processor(seqs, logits.float()), -1)
            tok = torch.multinomial(probs, 1)[:, 0]
            tok = torch.where(finished, self.pad_id, tok)
            seqs = torch.cat([seqs, tok[:, None]], dim=1)
            finished |= torch.isin(tok, self.gen_eos)
            # StopAfterEOS: stop once every sample has emitted EOS *and* one more token was fed,
            # because a token's KV entry is only written when it is fed to the model.
            all_eos_before = bool(eos_found.all())
            eos_found |= tok == self.eos_id
            if all_eos_before or bool(finished.all()):
                break
            if step == self.args.max_generation_length - 1:
                break
            pos = L + step  # cache slot of `tok`
            pid = (pos + rope_deltas).to(DEVICE).expand(3, N, 1)
            logits, caches = self.run_llm(
                self.embed(tok[:, None]), pid, caches, no_deepstack, pos, pos + 1
            )
            logits = logits[:, 0]
        return seqs, caches

    def expert_rollout(self, seqs, caches, rope_deltas, data):
        model, N = self.model, self.args.num_traj_samples
        T, _ = model.action_space.get_action_space_dims()
        offset = model._find_eos_offset(seqs, self.eos_id, DEVICE)
        # Position ids and mask as the model builds them; for the static cache the masked gap
        # between the reasoning and the diffusion tokens also covers the unwritten slots.
        pos, mask = model._build_expert_pos_ids_and_attn_mask(
            offset, rope_deltas.to(DEVICE), self.S, T, N, DEVICE
        )
        mask = mask.clamp(min=MASK_MIN).half()
        cos, sin = self.expert_rotary(torch.zeros(1, device=DEVICE, dtype=torch.float16), pos)
        expert = self.engine("expert")

        def step_fn(x, t):
            x, t = x.half(), t.half().contiguous()
            return expert(x, t, cos, sin, mask, caches).float()

        action = model.diffusion.sample(
            batch_size=N,
            step_fn=step_fn,
            device=DEVICE,
            return_all_steps=False,
            inference_step=self.args.diffusion_steps,
        )
        self.release("expert")
        hist_xyz = data["ego_history_xyz"][:, -1].repeat_interleave(N, 0).to(DEVICE)
        hist_rot = data["ego_history_rot"][:, -1].repeat_interleave(N, 0).to(DEVICE)
        pred_xyz, _ = model.action_space.action_to_traj(action, hist_xyz, hist_rot)
        return pred_xyz.reshape(1, 1, N, *pred_xyz.shape[1:])

    @torch.inference_mode()
    def __call__(self, data, tokenized):
        """Returns (pred_xyz, sequences, stage timings in ms). Without --resident the stage
        timings include loading that stage's engine."""
        from alpamayo1_5.models.token_utils import replace_padding_after_eos

        timings, t = {}, time.perf_counter()

        def tick(name):
            nonlocal t
            torch.cuda.synchronize()
            timings[name], t = (time.perf_counter() - t) * 1e3, time.perf_counter()

        traj = {k: data[k].to(DEVICE) for k in ("ego_history_xyz", "ego_history_rot")}
        input_ids = self.model.fuse_traj_tokens(tokenized["input_ids"].to(DEVICE), traj)
        logits, caches, rope_deltas = self.prefill(input_ids, tokenized)
        self.first_logits = logits[0].float().cpu()
        tick("vision+prefill")
        seqs, caches = self.generate(input_ids, logits, caches, rope_deltas)
        self.release("llm")
        tick("decode")
        seqs = replace_padding_after_eos(seqs, self.eos_id, self.pad_id)
        pred_xyz = self.expert_rollout(seqs, caches, rope_deltas, data)
        tick("expert")
        return pred_xyz, seqs, timings


@torch.inference_mode()
def run_trt(args):
    from alpamayo1_5.models.token_utils import extract_text_tokens

    model = load_model(args.model)  # CPU: only the tokenizer and host-side pieces are used
    data, tokenized = load_inputs(model, args)
    pipe = TrtAlpamayo(model, args)

    # The first call includes context setup (and, without --resident, the engine loads), so only
    # the second call of --resident gives a steady-state timing.
    for label in ("warmup", "run")[: 2 if args.resident else 1]:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        t = time.perf_counter()
        pred_xyz, seqs, timings = pipe(data, tokenized)
        total = (time.perf_counter() - t) * 1e3
        n_gen = seqs.shape[1] - tokenized["input_ids"].shape[1]
        stages = ", ".join(f"{k} {v:.0f} ms" for k, v in timings.items())
        print(f"[trt:{label}] {total:.0f} ms total; {n_gen} tokens; {stages}")
    print(f"[trt] minADE {min_ade(pred_xyz, data):.3f} m")
    for k, v in extract_text_tokens(model.tokenizer, seqs).items():
        print(f"[trt] {k}[0]: {str(v[0])[:300]}")

    if args.ref:
        ref = torch.load(args.ref)
        a, b = pipe.first_logits, ref["first_logits"]
        cos = F.cosine_similarity(a, b, dim=0).item()
        top5 = lambda x: x.topk(5).indices.tolist()  # noqa: E731
        print(f"[compare] first-token logits cosine {cos:.5f}; top5 trt {top5(a)} ref {top5(b)}")
        ref_ade = min_ade(ref["pred_xyz"], data)
        print(f"[compare] reference {ref['ms']:.0f} ms, minADE {ref_ade:.3f} m")


if __name__ == "__main__":
    a = get_args()
    {"build": run_build, "reference": run_reference, "run": run_trt}[a.mode](a)
