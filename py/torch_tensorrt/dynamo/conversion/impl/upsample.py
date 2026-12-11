# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
from typing import Any, Literal, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import tensorrt as trt
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    cast_trt_tensor,
    get_trt_tensor,
    has_dynamic_shape,
    set_layer_name,
)
from torch_tensorrt.dynamo.conversion.impl.cat import (
    unify_and_concat_trt_tensors as unify_trt_shape_tensors,
)
from torch_tensorrt.dynamo.conversion.impl.shape import (
    get_shape_with_dynamic_shape,
)


def upsample(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    size: Optional[Sequence[int]],
    scale_factor: Optional[Sequence[float]],
    mode: str,
    align_corners: bool,
) -> TRTTensor:
    layer = ctx.net.add_resize(input)

    if scale_factor is not None:
        layer.scales = [1.0, 1.0] + list(scale_factor)
    else:
        shape = list(input.shape)[:2]
        if size is not None:
            shape += list(size)
        if has_dynamic_shape(shape):
            shape = get_shape_with_dynamic_shape(
                ctx, target, source_ir, name, shape, input
            )
            layer.set_input(1, shape)
        else:
            trt_shape = unify_trt_shape_tensors(
                ctx, target, name, shape, concat_axis=0, force_trt_output=False
            )
            if isinstance(trt_shape, list):
                layer.shape = trt_shape
            else:
                layer.set_input(1, trt_shape)

    if mode == "nearest":
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    elif mode in ("linear", "bilinear", "trilinear"):
        layer.resize_mode = trt.InterpolationMode.LINEAR
        layer.coordinate_transformation = (
            trt.ResizeCoordinateTransformation.ALIGN_CORNERS
            if align_corners
            else trt.ResizeCoordinateTransformation.HALF_PIXEL
        )
    elif mode == "bicubic":
        layer.resize_mode = trt.InterpolationMode.CUBIC
        layer.coordinate_transformation = (
            trt.ResizeCoordinateTransformation.ALIGN_CORNERS
            if align_corners
            else trt.ResizeCoordinateTransformation.HALF_PIXEL
        )

    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def _split(x: npt.NDArray[np.float64]) -> Tuple[Any, Any]:
    # Veltkamp's split: hi has 26 significant bits, so products of halves are exact.
    t = x * 134217729.0  # 2**27 + 1
    hi = t - (t - x)
    return hi, x - hi


def _antialias_ratio(
    input_size: int,
    output_size: int,
    align_corners: bool,
    scale: Optional[float],
    ft: Any,
) -> Any:
    """Returns ATen's input-to-output size ratio on one axis, computed in ``ft``."""
    if align_corners:
        return ft(input_size - 1) / ft(output_size - 1) if output_size > 1 else ft(0)
    if scale is not None and scale > 0:
        return ft(1.0 / scale)
    return ft(input_size) / ft(output_size)


def _antialias_taps(
    input_size: int,
    output_size: int,
    align_corners: bool,
    scale: Optional[float],
    mode: Literal["bilinear", "bicubic"],
    float64: bool = False,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.floating], npt.NDArray[np.bool_]]:
    """Returns ATen's antialiased resize on one axis as (output_size, taps) arrays: the
    input index of each tap, its weight, and whether it is inside the output's window.
    The weights are computed in float64 if ``float64``, as ATen does for float64 inputs.
    """
    # For float32 and float64 inputs every step rounds like
    # upsample_antialias::_compute_weights_span and _compute_weights in ATen's
    # cuda/UpSample.cuh, including the multiply-adds nvcc fuses there (checked against
    # PyTorch 2.16.0.dev20261111 with CUDA 13.2 and 13.4). For the
    # bilinear downscales that convert by default (see DEFAULT_MAX_ANTIALIAS_TAPS) the
    # TensorRT output then matched PyTorch bit for bit on the GPUs tested, but TensorRT may
    # sum in another order elsewhere.
    ft: Any = np.float64 if float64 else np.float32

    def fma(a: Any, b: Any, c: Any) -> Any:
        # Rounds a * b + c once, like an FMA. A float32 product is exact in float64, so
        # float32 rounds once unless the exact sum needs more than float64 holds.
        if not float64:
            return (np.multiply(a, b, dtype=np.float64) + c).astype(np.float32)
        # NumPy has no FMA. Dekker's product gives a * b exactly as p + e, and fsum
        # rounds p + e + c once.
        a, b, c = np.broadcast_arrays(a, b, c)
        p = a * b
        (a_hi, a_lo), (b_hi, b_lo) = _split(a), _split(b)
        e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
        return np.array([math.fsum(t) for t in zip(p.flat, e.flat, c.flat)]).reshape(
            p.shape
        )

    ratio = _antialias_ratio(input_size, output_size, align_corners, scale, ft)
    # A downscale stretches the filter over every input pixel it covers.
    stretch = ratio >= 1.0
    support = ft(1.0 if mode == "bilinear" else 2.0) * (ratio if stretch else ft(1))
    invscale = ft(1.0 / float(ratio)) if stretch else ft(1)
    half = np.arange(output_size, dtype=ft) + ft(0.5)
    start = np.maximum((fma(ratio, half, -support) + ft(0.5)).astype(np.int64), 0)
    end = np.minimum((fma(ratio, half, support) + ft(0.5)).astype(np.int64), input_size)
    count = end - start
    taps = np.arange(count.max())
    in_window = taps < count[:, None]
    indices = np.minimum(start[:, None] + taps, input_size - 1)
    start_minus_center = fma(-ratio, half, start)[:, None]
    x = np.abs((taps.astype(ft) + start_minus_center + ft(0.5)) * invscale)
    if mode == "bilinear":
        weights = np.maximum(ft(1) - x, ft(0))
    else:
        a = ft(-0.5)
        weights = np.where(
            x < 1,
            fma(fma(a + 2, x, -(a + 3)) * x, x, ft(1)),
            np.where(x < 2, fma(fma(x - 5, x, ft(8)), x, ft(-4)) * a, ft(0)),
        )
    weights *= in_window
    # Summed tap by tap, in order, like the kernel (numpy's sum is pairwise).
    total = weights[:, 0].copy()
    for tap in range(1, weights.shape[1]):
        total += weights[:, tap]
    # A window whose weights sum to 0 keeps them undivided, as in the kernel.
    np.divide(weights, total[:, None], out=weights, where=total[:, None] != 0)
    return indices, weights, in_window


# convert_antialiased_resize=None converts float32 bilinear downscales with at most this
# many taps per output pixel along each axis. It is the measured limit: up to here TensorRT
# summed the taps in order like PyTorch's CUDA kernel on the GPUs tested. With more taps it
# may reorder the sum, and upscales rounded differently, by a float32 step that can flip a
# later rounding to integers.
DEFAULT_MAX_ANTIALIAS_TAPS = 6

# convert_antialiased_resize=None converts only on GPUs of these compute capabilities. Its
# output matched PyTorch's on H100, A10G and Jetson AGX Orin. On Jetson Thor (11.0) it
# differed by float32 roundings.
DEFAULT_ANTIALIAS_COMPUTE_CAPABILITIES = ((8, 6), (8, 7), (9, 0))

# convert_antialiased_resize=None converts only with the TensorRT major and minor versions
# its output was measured with on those GPUs (11.5.0.63). Another minor version can pick
# kernels that round differently. Every 11.5 build that setup.py accepts runs the default
# cases of test_antialias2d_matches_pytorch and test_antialias2d_engines in CI, which allow
# no difference. To add a version, add it here and run those tests on an H100, an A10G and
# a Jetson AGX Orin; drop the compute capability of a GPU where they fail.
DEFAULT_ANTIALIAS_TENSORRT_VERSIONS = ("11.5",)


def antialias_converts_by_default(
    input_size: int, output_size: int, align_corners: bool, scale: Optional[float]
) -> bool:
    """Returns whether one axis of a float32 bilinear antialiased resize is in the range
    that convert_antialiased_resize=None converts: a downscale with at most
    DEFAULT_MAX_ANTIALIAS_TAPS taps per output pixel.
    """
    if _antialias_ratio(input_size, output_size, align_corners, scale, np.float32) < 1:
        return False
    _, _, in_window = _antialias_taps(
        input_size, output_size, align_corners, scale, "bilinear"
    )
    return bool(in_window.shape[1] <= DEFAULT_MAX_ANTIALIAS_TAPS)


def upsample_antialias(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input: TRTTensor,
    size: Sequence[int],
    align_corners: bool,
    scales: Sequence[Optional[float]],
    mode: Literal["bilinear", "bicubic"],
    float64_weights: bool = False,
) -> TRTTensor:
    # TensorRT's resize has no antialiasing. As in ATen, each output pixel is a weighted
    # sum of the input pixels in its window, along the width and then the height. The
    # sums run in float32 and are rounded to the input dtype once, at the end.
    output = cast_trt_tensor(
        ctx, input, trt.float32, f"{name}_float32", target, source_ir
    )
    for axis in (3, 2):
        indices, weights, in_window = _antialias_taps(
            input.shape[axis],
            size[axis - 2],
            align_corners,
            scales[axis - 2],
            mode,
            float64_weights,
        )
        # All taps in one gather and one reduce: per-tap gathers and adds get fused
        # across chained resizes, and the engine build can then take minutes.
        gather = ctx.net.add_gather(
            output,
            get_trt_tensor(ctx, indices.astype(np.int32), f"{name}_indices_{axis}"),
            axis,
        )
        set_layer_name(gather, target, f"{name}_gather_{axis}", source_ir)
        # The gather swaps the resized axis for the (output, taps) axes of the indices.
        shape = (1,) * axis + weights.shape + (1,) * (3 - axis)
        taps = gather.get_output(0)
        if not in_window.all():
            # A tap past a window's end must add nothing, even for an infinite pixel.
            # Masking the pixel rather than the product lets each multiply fuse with its
            # add, as in PyTorch's kernel.
            taps = impl.condition.where(
                ctx,
                target,
                source_ir,
                f"{name}_in_window_{axis}",
                taps,
                np.zeros((1,) * 5, dtype=np.float32),
                in_window.reshape(shape),
            )
        weighted = impl.elementwise.mul(
            ctx,
            target,
            source_ir,
            f"{name}_weighted_{axis}",
            taps,
            weights.reshape(shape).astype(np.float32),
        )
        output = impl.reduce.sum(
            ctx, target, source_ir, f"{name}_sum_{axis}", weighted, axis + 1, False
        )
    return cast_trt_tensor(ctx, output, input.dtype, f"{name}_cast", target, source_ir)
