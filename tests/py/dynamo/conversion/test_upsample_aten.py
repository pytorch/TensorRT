# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import tensorrt
import torch
import torch.nn.functional as F
import torch_tensorrt
from parameterized import parameterized
from torch.testing._internal.common_utils import run_tests
from torch_tensorrt import ENABLED_FEATURES, Input
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion import aten_ops_converters
from torch_tensorrt.dynamo.conversion.aten_ops_converters import (
    antialias_default_supported,
    antialiased_upsample_validator,
)
from torch_tensorrt.dynamo.conversion.impl.upsample import (
    DEFAULT_ANTIALIAS_TENSORRT_VERSIONS,
    _antialias_taps,
)
from torch_tensorrt.dynamo.lowering import get_decompositions

from .harness import DispatchTestCase, skip_if_trt_rtx_turing

DEFAULT_CONVERTS_ANTIALIAS = antialias_default_supported()


class TestUpsampleConverter(DispatchTestCase):
    @parameterized.expand(
        [
            ([7], [3], None),
            ([7], None, [1.5]),
        ]
    )
    def test_nearest1d(self, input_size, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest1d.vec(
                    x, output_size, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3], None),
            (None, [1.5]),
        ]
    )
    def test_nearest1d_dynamic_shape(self, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest1d.vec(
                    x, output_size, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1),
                opt_shape=(5, 5, 5),
                max_shape=(9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([7, 7], [3, 3], None),
            ([7, 7], None, [0.5, 1.5]),
        ]
    )
    def test_nearest2d(self, input_size, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest2d.vec(
                    x, output_size, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3, 3], None),
            (None, [0.5, 1.5]),
        ]
    )
    def test_nearest2d_dynamic_shape(self, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest2d.vec(
                    x, output_size, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1, 1),
                opt_shape=(5, 5, 5, 5),
                max_shape=(9, 9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([7, 7, 7], [3, 3, 3], None),
            ([7, 7, 7], None, [0.5, 1.0, 1.5]),
        ]
    )
    def test_nearest3d(self, input_size, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest3d.vec(
                    x, output_size, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3, 3, 3], None),
            (None, [0.5, 1.0, 1.5]),
        ]
    )
    def test_nearest3d_dynamic_shape(self, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest3d.vec(
                    x, output_size, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1, 1, 1),
                opt_shape=(5, 5, 5, 5, 5),
                max_shape=(9, 9, 9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([7], [3], True, None),
            ([7], [3], False, None),
            ([7], None, True, [1.5]),
            ([7], None, False, [1.5]),
        ]
    )
    def test_linear1d(self, input_size, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_linear1d.vec(
                    x, output_size, align_corners, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3], True, None),
            ([3], False, None),
            (None, True, [1.5]),
            (None, False, [1.5]),
        ]
    )
    def test_linear1d_dynamic_shape(self, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_linear1d.vec(
                    x, output_size, align_corners, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1),
                opt_shape=(5, 5, 5),
                max_shape=(9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([7, 7], [3, 3], True, None),
            ([7, 7], [3, 3], False, None),
            ([7, 7], None, True, [0.5, 1.5]),
            ([7, 7], None, False, [0.5, 1.5]),
        ]
    )
    def test_bilinear2d(self, input_size, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_bilinear2d.vec(
                    x, output_size, align_corners, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3, 3], True, None),
            ([3, 3], False, None),
            (None, True, [0.5, 1.5]),
            (None, False, [0.5, 1.5]),
        ]
    )
    def test_bilinear2d_dynamic_shape(self, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_bilinear2d.vec(
                    x, output_size, align_corners, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1, 1),
                opt_shape=(5, 5, 5, 5),
                max_shape=(9, 9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([7, 7, 7], [3, 3, 3], True, None),
            ([7, 7, 7], [3, 3, 3], False, None),
            ([7, 7, 7], None, True, [0.5, 1.0, 1.5]),
            ([7, 7, 7], None, False, [0.5, 1.0, 1.5]),
        ]
    )
    def test_trilinear3d(self, input_size, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_trilinear3d.vec(
                    x, output_size, align_corners, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3, 3, 3], True, None),
            ([3, 3, 3], False, None),
            (None, True, [0.5, 1.0, 1.5]),
            (None, False, [0.5, 1.0, 1.5]),
        ]
    )
    def test_trilinear3d_dynamic_shape(self, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_trilinear3d.vec(
                    x, output_size, align_corners, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1, 1, 1),
                opt_shape=(5, 5, 5, 5, 5),
                max_shape=(9, 9, 9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([7, 7], [3, 3], True, None),
            ([7, 7], [3, 3], False, None),
            ([7, 7], None, True, [0.5, 1.5]),
            ([7, 7], None, False, [0.5, 1.5]),
        ]
    )
    def test_bicubic2d(self, input_size, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_bicubic2d.vec(
                    x, output_size, align_corners, scale_factors
                )

        inputs = [torch.randn([1, 1] + input_size)]
        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            ([3, 3], True, None),
            ([3, 3], False, None),
            (None, True, [0.5, 1.5]),
            (None, False, [0.5, 1.5]),
        ]
    )
    def test_bicubic2d_dynamic_shape(self, output_size, align_corners, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_bicubic2d.vec(
                    x, output_size, align_corners, scale_factors
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 1, 1),
                opt_shape=(5, 5, 5, 5),
                max_shape=(9, 9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            ([torch.tensor(3), 3], None),
            (None, [torch.tensor(0.5), 1.5]),
        ]
    )
    def test_nearest2d_mixed_dynamic_shape(self, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                out_size = output_size
                scale = scale_factors

                return torch.ops.aten.upsample_nearest2d.vec(x, out_size, scale)

        input_specs = [
            Input(
                min_shape=(1, 1, 1, 1),
                opt_shape=(5, 5, 5, 5),
                max_shape=(9, 9, 9, 9),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(TestModule(), input_specs)

    @parameterized.expand(
        [
            # Mix of Tensor and int in output_size
            ([torch.tensor(3), 3], None),
            # Mix of Tensor and float in scale_factors
            (None, [torch.tensor(0.5), 1.5]),
        ]
    )
    def test_nearest2d_mixed_static_input(self, output_size, scale_factors):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                out_size = output_size
                scale = scale_factors
                return torch.ops.aten.upsample_nearest2d.vec(x, out_size, scale)

        input_size = [7, 7]  # H, W
        inputs = [torch.randn([1, 1] + input_size)]  # shape [1, 1, 7, 7]

        self.run_test(TestModule(), inputs)

    @parameterized.expand(
        [
            (f"{mode}_{name}", op, *case)
            for mode, op in (
                ("bilinear", torch.ops.aten._upsample_bilinear2d_aa.default),
                ("bicubic", torch.ops.aten._upsample_bicubic2d_aa.default),
            )
            for name, *case in (
                # name, input shape, output size, align_corners, scales, dtype
                ("2x_3x", (2, 3, 32, 48), [16, 16], False, (None, None), torch.float32),
                # align_corners ignores the scales.
                (
                    "align_corners",
                    (2, 3, 32, 48),
                    [16, 1],
                    True,
                    (0.5, 0.5),
                    torch.float32,
                ),
                (
                    "scales",
                    (2, 3, 30, 40),
                    [13, 18],
                    False,
                    (0.45, 0.47),
                    torch.float32,
                ),
                ("upscale", (1, 2, 7, 9), [12, 9], False, (None, None), torch.float32),
                (
                    "same_size_scale",
                    (1, 2, 10, 12),
                    [10, 6],
                    False,
                    (1.04, 0.5),
                    torch.float32,
                ),
                (
                    "float16",
                    (1, 3, 480, 640),
                    [448, 448],
                    False,
                    (None, None),
                    torch.float16,
                ),
                (
                    "bfloat16",
                    (2, 3, 64, 64),
                    [24, 40],
                    False,
                    (None, None),
                    torch.bfloat16,
                ),
            )
        ]
    )
    def test_antialias2d(
        self, _, op, input_shape, output_size, align_corners, scales, dtype
    ):
        if dtype == torch.bfloat16:
            skip_if_trt_rtx_turing(self, "bfloat16")

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return op(x, output_size, align_corners, *scales)

        tolerance = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 5e-2}
        self.run_test(
            TestModule(),
            [torch.randn(input_shape, dtype=dtype)],
            rtol=tolerance[dtype],
            atol=tolerance[dtype],
            use_dynamo_tracer=True,
            convert_antialiased_resize=True,
        )

    @parameterized.expand(
        [
            # name, op, input size, output size, setting (None: the default converts it)
            ("bilinear", "bilinear", (288, 512), [234, 416], None),
            # 6 nonzero taps per axis; an exact 3x downscale has only 5.
            ("bilinear_6_taps", "bilinear", (26, 40), [9, 14], None),
            ("bicubic", "bicubic", (288, 512), [234, 416], True),
        ]
    )
    def test_antialias2d_matches_pytorch(
        self, _, mode, input_size, output_size, convert
    ):
        # Images are often rounded to uint8 after the resize, and at these downscales
        # many exact results end in .5, so even 1 float32 rounding step can change a
        # pixel. The default converts only sizes where TensorRT matched PyTorch bit
        # for bit, so those must match exactly. Otherwise 5e-4 is above the float32
        # bound for TensorRT summing the taps in another order or without fused
        # multiply-adds (about 1.8e-4 bilinear, 4.5e-4 bicubic), and far below the up
        # to about 5e-3 of weights computed in float64.
        if convert is None and not DEFAULT_CONVERTS_ANTIALIAS:
            self.skipTest("antialiased resize stays in PyTorch by default here")
        op = getattr(torch.ops.aten, f"_upsample_{mode}2d_aa").default

        class TestModule(torch.nn.Module):
            def forward(self, x):
                return op(x, output_size, False, None, None)

        self.run_test(
            TestModule(),
            [torch.randint(0, 256, (2, 3, *input_size)).float()],
            rtol=0,
            atol=0 if convert is None else 5e-4,
            use_dynamo_tracer=True,
            convert_antialiased_resize=convert,
        )

    def test_antialias2d_float64_compile(self):
        # Partitioning hands the engine a float32 copy of a float64 input, but the
        # converter must still compute its weights in float64, like ATen.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [234, 416], False, None, None
                )

        module = TestModule()
        x = torch.randint(0, 256, (2, 3, 288, 512), device="cuda").double()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(module, (x,)),
            inputs=(x,),
            min_block_size=1,
            truncate_double=True,
            convert_antialiased_resize=True,
        )
        self.assertEqual(
            [name for name, _ in compiled.named_children()], ["_run_on_acc_0"]
        )
        torch.testing.assert_close(compiled(x), module(x), rtol=0, atol=1e-4)

    @unittest.skipIf(
        not torch_tensorrt.ENABLED_FEATURES.refit,
        "Engine caching requires the refit feature",
    )
    def test_antialias2d_float64_engine_cache(self):
        # In float32 the widest window of this resize has 3 taps, and 2 with float64
        # weights. A float64 graph that reused the float32 engine would fail to refit.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [31, 31], False, None, None
                )

        module = TestModule()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cache_dir:
            for dtype in (torch.float32, torch.float64):
                x = torch.rand(1, 1, 3, 3, device="cuda", dtype=dtype)
                compiled = torch_tensorrt.dynamo.compile(
                    torch.export.export(module, (x,)),
                    inputs=(x,),
                    min_block_size=1,
                    truncate_double=True,
                    convert_antialiased_resize=True,
                    immutable_weights=False,
                    cache_built_engines=True,
                    reuse_cached_engines=True,
                    engine_cache_dir=cache_dir,
                    timing_cache_path=os.path.join(cache_dir, "timing_cache.bin"),
                )
                torch.testing.assert_close(compiled(x), module(x), rtol=0, atol=1e-4)
            engines = [
                entry
                for entry in os.listdir(cache_dir)
                if os.path.isdir(os.path.join(cache_dir, entry))
            ]
            self.assertEqual(len(engines), 2)

    @parameterized.expand(
        [
            (f"{mode}_{name}_{dtype_name}", mode, op, dtype, *case)
            for dtype_name, dtype in (
                ("float32", torch.float32),
                ("float64", torch.float64),
            )
            for mode, op in (
                ("bilinear", torch.ops.aten._upsample_bilinear2d_aa.default),
                ("bicubic", torch.ops.aten._upsample_bicubic2d_aa.default),
            )
            for name, *case in (
                # name, input size, output size, align_corners, scale
                ("downscale_8_6x", 1920, 224, False, None),
                ("upscale", 7, 12, False, None),
                ("align_corners", 32, 16, True, None),
                ("scale", 40, 18, False, 0.47),
            )
        ]
        + [
            # The last window's bicubic weights sum to exactly 0 in float32.
            (
                "bicubic_zero_total",
                "bicubic",
                torch.ops.aten._upsample_bicubic2d_aa.default,
                torch.float32,
                8,
                3,
                False,
                0.22784535586833954,
            ),
            # The last window has 1 tap, and its tiny bicubic weight is 0 without
            # fused multiply-adds in float64.
            (
                "bicubic_one_tiny_tap",
                "bicubic",
                torch.ops.aten._upsample_bicubic2d_aa.default,
                torch.float64,
                4,
                3,
                False,
                0.14285714285714302,
            ),
        ]
    )
    def test_antialias_taps_match_pytorch(
        self, _, mode, op, dtype, input_size, output_size, align_corners, scale
    ):
        indices, weights, in_window = _antialias_taps(
            input_size, output_size, align_corners, scale, mode, dtype == torch.float64
        )
        dense = np.zeros((input_size, output_size), dtype=weights.dtype)
        outputs, taps = np.nonzero(in_window)
        dense[indices[outputs, taps], outputs] = weights[outputs, taps]
        # Resizing the rows of an identity to one row reads out PyTorch's weights
        # exactly: each output sums at most one nonzero product.
        eye = torch.eye(input_size, dtype=dtype, device="cuda").view(
            input_size, 1, 1, input_size
        )
        expected = op(eye, [1, output_size], align_corners, None, scale)
        torch.testing.assert_close(
            torch.from_numpy(dense),
            expected.view(input_size, output_size).cpu(),
            rtol=0,
            atol=0,
        )

    def test_antialias2d_zero_weight_windows(self):
        # At scale 1.0, output row and column 10 have a single tap, and its bicubic weight
        # is 0. Those outputs must be 0, not NaN. Outputs 11 to 19 have empty windows,
        # which PyTorch leaves undefined, so they must be 0 here.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bicubic2d_aa.default(
                    x, [20, 20], False, 1.0, 1.0
                )

        module = TestModule()
        x = torch.randn(1, 2, 10, 10, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(module, (x,)),
            inputs=(x,),
            min_block_size=1,
            convert_antialiased_resize=True,
        )
        self.assertEqual(
            [name for name, _ in compiled.named_children()], ["_run_on_acc_0"]
        )
        output = compiled(x)
        expected = torch.zeros_like(output)
        expected[..., :11, :11] = module(x)[..., :11, :11]
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)

    def test_antialias2d_tensor_meta_only(self):
        # Without the dynamo tracer the input node carries tensor_meta but no val, and its
        # dtype must still select float64 weights.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [234, 416], False, None, None
                )

        self.run_test(
            TestModule(),
            [torch.randint(0, 256, (2, 3, 288, 512)).to(torch.float64)],
            rtol=0,
            atol=1e-4,
            check_dtype=False,
            use_dynamo_tracer=False,
            propagate_shapes=True,
            convert_antialiased_resize=True,
        )

    def test_antialias2d_non_finite_pixels(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bicubic2d_aa.default(
                    x, [16, 16], False, None, None
                )

        x = torch.randn(1, 1, 64, 64)
        x[0, 0, 20, 30] = float("inf")
        x[0, 0, 63, 63] = float("inf")
        x[0, 0, 40, 10] = float("nan")
        self.run_test(
            TestModule(),
            [x],
            rtol=1e-4,
            atol=1e-4,
            use_dynamo_tracer=True,
            convert_antialiased_resize=True,
        )

    @parameterized.expand(
        [
            ("uint8", torch.uint8, True, False),
            ("float64", torch.float64, False, False),
            ("float64_truncated", torch.float64, True, True),
        ]
    )
    def test_antialias2d_validator_dtypes(self, _, dtype, truncate_double, expected):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [4, 4], False, None, None
                )

        exported = torch.export.export(
            TestModule(), (torch.zeros(1, 3, 8, 8, dtype=dtype),)
        )
        (node,) = (
            n
            for n in exported.graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        )
        settings = CompilationSettings(
            convert_antialiased_resize=True, truncate_double=truncate_double
        )
        self.assertEqual(antialiased_upsample_validator(node, settings), expected)

    @parameterized.expand(
        [
            # name, input size, align_corners, scale, dtype, setting, expected (output 8x8)
            ("default_6_taps", (24, 24), False, None, torch.float32, None, True),
            ("default_7_taps", (26, 26), False, None, torch.float32, None, False),
            ("default_7_taps_width", (24, 26), False, None, torch.float32, None, False),
            (
                "default_7_taps_height",
                (26, 24),
                False,
                None,
                torch.float32,
                None,
                False,
            ),
            ("default_upscale", (6, 6), False, None, torch.float32, None, False),
            ("default_align_corners", (24, 24), True, None, torch.float32, None, False),
            (
                "default_align_corners_6_taps",
                (21, 21),
                True,
                None,
                torch.float32,
                None,
                True,
            ),
            ("default_scale", (24, 24), False, 0.25, torch.float32, None, False),
            ("default_scale_half", (16, 16), False, 0.5, torch.float32, None, True),
            ("default_float16", (24, 24), False, None, torch.float16, None, False),
            ("default_float64", (24, 24), False, None, torch.float64, None, False),
            ("on_7_taps", (26, 26), False, None, torch.float32, True, True),
            ("off_zero", (24, 24), False, None, torch.float32, 0, False),
        ]
    )
    def test_antialias2d_validator_default(
        self, _, input_size, align_corners, scale, dtype, convert, expected
    ):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [8, 8], align_corners, scale, scale
                )

        exported = torch.export.export(
            TestModule(), (torch.zeros(1, 3, *input_size, dtype=dtype),)
        )
        (node,) = (
            n
            for n in exported.graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        )
        # truncate_double lets float64 reach the default's own dtype check. The setting is
        # assigned after construction, as an old pickle restores it, so the validator
        # itself must read a falsy 0 as False.
        settings = CompilationSettings(truncate_double=True)
        settings.convert_antialiased_resize = convert
        # The machine is checked in test_antialias2d_validator_default_platforms.
        with mock.patch.object(
            aten_ops_converters, "antialias_default_supported", return_value=True
        ):
            self.assertEqual(antialiased_upsample_validator(node, settings), expected)
            if convert is None:
                self.assertEqual(antialiased_upsample_validator(node, None), expected)

    def test_antialias2d_default_measured_with_pinned_tensorrt(self):
        # Elsewhere the default keeps every resize in PyTorch, so moving to another
        # TensorRT minor version must measure it again and add it. TensorRT-RTX has its
        # own version numbers and was not measured.
        if ENABLED_FEATURES.tensorrt_rtx:
            self.assertFalse(antialias_default_supported())
        else:
            self.assertIn(
                ".".join(tensorrt.__version__.split(".")[:2]),
                DEFAULT_ANTIALIAS_TENSORRT_VERSIONS,
                f"TensorRT {tensorrt.__version__} is not in DEFAULT_ANTIALIAS_TENSORRT_VERSIONS",
            )

    def test_antialias2d_validator_default_platforms(self):
        # The default was measured with TensorRT 11.5 only, on some GPUs only, and
        # with default build settings, so elsewhere the resize stays in PyTorch unless it
        # is asked for.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [8, 8], False, None, None
                )

        x = torch.zeros(1, 3, 24, 24)
        (node,) = (
            n
            for n in torch.export.export(TestModule(), (x,)).graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        )
        # Hardware-compatible, version-compatible and Windows engines can run on other
        # GPUs or TensorRT versions, and these build settings can pick other kernels.
        other_engines_and_settings = (
            {"hardware_compatible": True},
            {"version_compatible": True},
            {"enable_cross_compile_for_windows": True},
            {"optimization_level": 5},
            {"tiling_optimization_level": "full"},
            {"l2_limit_for_tiling": 1 << 20},
            {"build_route": "-slice_fusion=off"},
            {"tune_build_routes": "-slice_fusion=[on|off]"},
            {"tune_build_route_file": "routes.txt"},
        )
        measured = "11.5.0.63"
        for rtx, version, capability, convert, options, expected in (
            (False, measured, (9, 0), None, {}, True),
            (True, measured, (9, 0), None, {}, False),
            (True, measured, (9, 0), True, {}, True),
            (False, "11.4.0.1", (9, 0), None, {}, False),
            (False, "11.4.0.1", (9, 0), True, {}, True),
            (False, "11.5.1.1", (9, 0), None, {}, True),
            (False, "11.6.0.1", (9, 0), None, {}, False),
            (False, measured, (8, 6), None, {}, True),
            (False, measured, (8, 7), None, {}, True),
            (False, measured, (11, 0), None, {}, False),
            (False, measured, (11, 0), True, {}, True),
            (False, measured, (8, 0), None, {}, False),
            *(
                (False, measured, (9, 0), None, o, False)
                for o in other_engines_and_settings
            ),
            *(
                (False, measured, (9, 0), True, o, True)
                for o in other_engines_and_settings
            ),
        ):
            with (
                self.subTest(
                    rtx=rtx,
                    version=version,
                    capability=capability,
                    convert=convert,
                    options=options,
                ),
                mock.patch(
                    "torch_tensorrt.dynamo.conversion.aten_ops_converters.ENABLED_FEATURES",
                    ENABLED_FEATURES._replace(tensorrt_rtx=rtx),
                ),
                mock.patch("tensorrt.__version__", version),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                ),
            ):
                settings = CompilationSettings(
                    convert_antialiased_resize=convert, **options
                )
                self.assertEqual(
                    antialiased_upsample_validator(node, settings), expected
                )

    def test_antialias2d_default_logs_unmeasured_platform_once(self):
        # Elsewhere the default keeps resizes in PyTorch, which must be visible once.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [8, 8], False, None, None
                )

        x = torch.zeros(1, 3, 24, 24)
        (node,) = (
            n
            for n in torch.export.export(TestModule(), (x,)).graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        )
        aten_ops_converters._log_antialias_default_unsupported.cache_clear()
        logger = "torch_tensorrt.dynamo.conversion.aten_ops_converters"
        with (
            mock.patch("tensorrt.__version__", "11.4.0.1"),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            self.assertLogs(logger, "INFO") as logs,
        ):
            self.assertFalse(antialiased_upsample_validator(node, None))
            self.assertFalse(antialiased_upsample_validator(node, None))
        self.assertEqual(
            sum(
                "11.4.0.1 on compute capability (9, 0)" in line for line in logs.output
            ),
            1,
        )

    def test_antialias2d_default_float64_log(self):
        # By default a float64 resize stays in PyTorch even with truncate_double, so the
        # log must not point to truncate_double.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [8, 8], False, None, None
                )

        x = torch.zeros(1, 3, 24, 24, dtype=torch.float64)
        (node,) = (
            n
            for n in torch.export.export(TestModule(), (x,)).graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        )
        logger = "torch_tensorrt.dynamo.conversion.aten_ops_converters"
        with (
            mock.patch.object(
                aten_ops_converters, "antialias_default_supported", return_value=True
            ),
            self.assertLogs(logger, "DEBUG") as logs,
        ):
            self.assertFalse(antialiased_upsample_validator(node, None))
        self.assertNotIn("truncate_double", "".join(logs.output))

    def test_antialias2d_setting_is_bool(self):
        # 0 and False must give equal settings, and so the same engine-cache key.
        settings = CompilationSettings(convert_antialiased_resize=0)
        self.assertIs(settings.convert_antialiased_resize, False)

    def test_antialias2d_old_pickle_keeps_resize_in_pytorch(self):
        # Settings pickled before convert_antialiased_resize existed kept antialiased
        # resize in PyTorch, and refit must partition them the same way.
        state = CompilationSettings().__dict__.copy()
        state.pop("convert_antialiased_resize")
        restored = CompilationSettings.__new__(CompilationSettings)
        restored.__setstate__(state)
        self.assertIs(restored.convert_antialiased_resize, False)

    def test_antialias2d_dynamic_batch_and_channels(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [16, 16], False, None, None
                )

        input_specs = [
            Input(
                min_shape=(1, 1, 32, 48),
                opt_shape=(2, 3, 32, 48),
                max_shape=(4, 6, 32, 48),
                dtype=torch.float32,
            )
        ]
        self.run_test_with_dynamic_shape(
            TestModule(),
            input_specs,
            use_dynamo_tracer=True,
            convert_antialiased_resize=True,
        )

    @parameterized.expand(
        [
            ("static", "bicubic", None, {"convert_antialiased_resize": True}, 1, 0),
            ("off_by_default", "bicubic", None, {}, 2, 1),
            (
                "dynamic_height",
                "bicubic",
                ({2: torch.export.Dim("h", min=32, max=96)}, None),
                {"convert_antialiased_resize": True},
                2,
                1,
            ),
            (
                "dynamic_size",
                "bicubic",
                (None, {0: torch.export.Dim("size", min=8, max=32)}),
                {"convert_antialiased_resize": True},
                2,
                1,
            ),
            ("bilinear_default", "bilinear", None, {}, 1, 0),
            (
                "bilinear_off",
                "bilinear",
                None,
                {"convert_antialiased_resize": False},
                2,
                1,
            ),
        ]
    )
    def test_antialias2d_engines(
        self, _, mode, dynamic_shapes, options, acc_count, gpu_count
    ):
        default = mode == "bilinear" and not options
        if default and not DEFAULT_CONVERTS_ANTIALIAS:
            self.skipTest("antialiased resize stays in PyTorch by default here")

        class TestModule(torch.nn.Module):
            def forward(self, x, size):
                x = F.interpolate(x.relu(), size=size.shape, mode=mode, antialias=True)
                return x + 1

        module = TestModule().eval().cuda()
        inputs = (
            torch.randn(2, 3, 64, 64, device="cuda"),
            torch.empty(24, 40, device="cuda"),
        )
        exported = torch.export.export(module, inputs, dynamic_shapes=dynamic_shapes)
        compiled = torch_tensorrt.dynamo.compile(
            exported, inputs=inputs, min_block_size=1, **options
        )
        names = [name for name, _ in compiled.named_children()]
        self.assertEqual(sum("_run_on_acc" in name for name in names), acc_count)
        self.assertEqual(sum("_run_on_gpu" in name for name in names), gpu_count)
        # The default must match PyTorch exactly also inside a larger engine.
        tolerance = 0 if default else 5e-3
        torch.testing.assert_close(
            compiled(*inputs), module(*inputs), rtol=tolerance, atol=tolerance
        )

    @parameterized.expand(
        [
            ("downscale", (16, 24), (8, 12), ["_run_on_acc_0", "_run_on_gpu_1"]),
            # An upscale stays in PyTorch, so there is nothing to fuse with.
            ("upscale", (32, 48), (16, 24), ["_run_on_gpu_0", "_run_on_acc_1"]),
        ]
    )
    def test_antialias2d_chain_default(self, _, first_size, second_size, names):
        if not DEFAULT_CONVERTS_ANTIALIAS:
            self.skipTest("antialiased resize stays in PyTorch by default here")

        # By default a resize that depends on another converted one stays in PyTorch:
        # TensorRT fuses the two into one kernel that builds and runs slowly.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                x = F.interpolate(x, size=first_size, mode="bilinear", antialias=True)
                x = x * 0.5 + 1
                return F.interpolate(
                    x, size=second_size, mode="bilinear", antialias=True
                )

        module = TestModule().eval().cuda()
        x = torch.randint(0, 256, (1, 3, 24, 36), device="cuda").float()
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(module, (x,)), inputs=(x,), min_block_size=1
        )
        self.assertEqual([name for name, _ in compiled.named_children()], names)
        torch.testing.assert_close(compiled(x), module(x), rtol=0, atol=1e-4)

    @parameterized.expand(
        [
            # name, input size, output size, reader, expected
            ("width_matmul", (1080, 1920), [540, 960], "width_matmul", False),
            ("width_matmul_small", (64, 64), [24, 40], "width_matmul", False),
            ("self_matmul", (64, 64), [24, 40], "self_matmul", False),
            ("relu_width_matmul", (1080, 1920), [540, 960], "relu_width_matmul", False),
            ("relu_width_matmul_small", (64, 64), [24, 40], "relu_width_matmul", False),
            ("scale_width_matmul", (64, 64), [24, 40], "scale_width_matmul", False),
            ("bias_width_matmul", (64, 64), [24, 40], "bias_width_matmul", False),
            ("convolution", (64, 64), [24, 40], "convolution", True),
            ("pointwise", (64, 64), [24, 40], "pointwise", True),
            ("channel_linear", (64, 64), [24, 40], "channel_linear", True),
            ("height_matmul", (64, 64), [24, 40], "height_matmul", True),
            ("width_matmul_right", (64, 64), [24, 40], "width_matmul_right", False),
            ("width_linear", (64, 64), [24, 40], "width_linear", False),
            ("channel_permute_output", (64, 64), [24, 40], "channel_permute", True),
            ("height_permute_output", (64, 64), [24, 40], "height_permute", True),
        ]
    )
    def test_antialias2d_validator_default_readers(
        self, _, input_size, output_size, reader, expected
    ):
        # TensorRT fused the resize into a matmul along the width, also through relu, and
        # rounded it differently, so by default only readers measured exact are allowed.
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 1)
                self.linear = torch.nn.Linear(3, 8)
                self.width_linear = torch.nn.Linear(output_size[1], 8)
                self.weight = torch.nn.Parameter(torch.ones(1080, 1080))

            def forward(self, x):
                x = torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, output_size, False, None, None
                )
                height, width = output_size
                if reader == "width_matmul":
                    return x @ self.weight[:width, :width]
                if reader == "relu_width_matmul":
                    return x.relu() @ self.weight[:width, :width]
                if reader == "scale_width_matmul":
                    return (x * 0.5) @ self.weight[:width, :width]
                if reader == "bias_width_matmul":
                    return (x + self.weight[0, :width]) @ self.weight[:width, :width]
                if reader == "self_matmul":
                    return x @ x.transpose(-1, -2)
                if reader == "convolution":
                    return self.conv(x)
                if reader == "pointwise":
                    return (x - 0.5) / 0.5
                if reader == "channel_linear":
                    return self.linear(x.permute(0, 2, 3, 1))
                if reader == "width_matmul_right":
                    return self.weight[:5, :width] @ x.transpose(-1, -2)
                if reader == "width_linear":
                    return self.width_linear(x.permute(0, 2, 1, 3))
                if reader == "channel_permute":
                    return x.permute(0, 2, 3, 1)
                if reader == "height_permute":
                    return x.transpose(-1, -2)
                return x.transpose(-1, -2) @ self.weight[:height, :height]

        graph = (
            torch.export.export(TestModule(), (torch.zeros(1, 3, *input_size),))
            .run_decompositions(get_decompositions(False))
            .graph
        )
        (node,) = (
            n
            for n in graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        )
        with mock.patch.object(
            aten_ops_converters, "antialias_default_supported", return_value=True
        ):
            self.assertEqual(antialiased_upsample_validator(node, None), expected)

    @parameterized.expand(
        [
            ("channel_linear", "torch.ops.aten.linear.default"),
            ("height_matmul", "torch.ops.aten.matmul.default"),
        ]
    )
    def test_antialias2d_default_reader_in_pytorch(self, reader, kept_op):
        if not DEFAULT_CONVERTS_ANTIALIAS:
            self.skipTest("antialiased resize stays in PyTorch by default here")

        # The validator runs on the whole graph and again on the engine's own graph, where
        # a reader left in PyTorch is an output. Both must convert the resize.
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 5)
                self.weight = torch.nn.Parameter(torch.randn(8, 4))

            def forward(self, x):
                x = F.interpolate(x, size=(8, 8), mode="bilinear", antialias=True)
                if reader == "channel_linear":
                    return self.linear(x.permute(0, 2, 3, 1))
                return x.transpose(-1, -2) @ self.weight

        module = TestModule().eval().cuda()
        x = torch.rand(1, 3, 24, 24, device="cuda")
        compiled = torch_tensorrt.dynamo.compile(
            torch.export.export(module, (x,)),
            inputs=(x,),
            min_block_size=1,
            torch_executed_ops={kept_op},
        )
        self.assertEqual(
            [name for name, _ in compiled.named_children()],
            ["_run_on_acc_0", "_run_on_gpu_1"],
        )
        torch.testing.assert_close(compiled(x), module(x), rtol=0, atol=0)

    @parameterized.expand([("convolution",), ("matrix_multiply",)])
    def test_antialias2d_default_chain_across(self, between):
        # TensorRT does not fuse 2 resizes across these, so both convert.
        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 1)
                self.weight = torch.nn.Parameter(torch.ones(12, 12))

            def forward(self, x):
                resize = torch.ops.aten._upsample_bilinear2d_aa.default
                x = resize(x, [12, 12], False, None, None)
                if between == "convolution":
                    x = self.conv(x)
                else:
                    x = x.transpose(-1, -2) @ self.weight
                return resize(x, [6, 6], False, None, None)

        # The validator sees the graph after Torch-TensorRT's decompositions.
        graph = (
            torch.export.export(TestModule(), (torch.zeros(1, 3, 24, 24),))
            .run_decompositions(get_decompositions(False))
            .graph
        )
        nodes = [
            n
            for n in graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        ]
        with mock.patch.object(
            aten_ops_converters, "antialias_default_supported", return_value=True
        ):
            self.assertEqual(
                [antialiased_upsample_validator(n, None) for n in nodes], [True, True]
            )

    def test_antialias2d_default_decides_earlier_resizes_in_order(self):
        # Each resize reads the sum of the 2 before it. Each validator call decides every
        # earlier resize once, in graph order, so the whole graph takes quadratic time.
        # Deciding an earlier resize again from every later one it reads takes
        # exponential time in such a graph.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                resize = torch.ops.aten._upsample_bilinear2d_aa.default
                previous, x = x, resize(x, [8, 8], False, None, None)
                for _ in range(23):
                    previous, x = x, resize(x + previous, [8, 8], False, None, None)
                return x

        nodes = [
            n
            for n in torch.export.export(
                TestModule(), (torch.zeros(1, 3, 8, 8),)
            ).graph.nodes
            if n.target == torch.ops.aten._upsample_bilinear2d_aa.default
        ]
        with (
            mock.patch.object(
                aten_ops_converters, "antialias_default_supported", return_value=True
            ),
            mock.patch.object(
                aten_ops_converters,
                "_antialiased_resize_converts_alone",
                wraps=aten_ops_converters._antialiased_resize_converts_alone,
            ) as decide,
        ):
            decisions = [antialiased_upsample_validator(n, None) for n in nodes]
        # A resize converts unless one of the 2 it reads converts.
        self.assertEqual(decisions, [i % 3 == 0 for i in range(24)])
        self.assertLessEqual(decide.call_count, len(nodes) ** 2)

    @parameterized.expand([("static_batch", 1), ("dynamic_batch", 4)])
    def test_antialias2d_input_size_differs_from_graph(self, _, max_batch):
        # The input spec allows 4x4 to 16x16, but the graph has its 8x8 sample's sizes.
        # A 4x16 input has as many pixels as 8x8 and must fail, not be resized as 8x8,
        # also when the batch is dynamic.
        class TestModule(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._upsample_bilinear2d_aa.default(
                    x, [6, 6], False, None, None
                )

        module = TestModule()
        batch = min(max_batch, 2)
        x = torch.randint(0, 256, (batch, 1, 8, 8), device="cuda").float()
        dynamic_shapes = None
        if max_batch > 1:
            dynamic_shapes = ({0: torch.export.Dim("batch", min=2, max=max_batch)},)
        engine = (
            torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                torch.export.export(module, (x,), dynamic_shapes=dynamic_shapes),
                inputs=[
                    Input(
                        min_shape=(batch, 1, 4, 4),
                        opt_shape=(batch, 1, 8, 8),
                        max_shape=(max_batch, 1, 16, 16),
                    )
                ],
                min_block_size=1,
                convert_antialiased_resize=True,
            )
        )
        trt_mod = torch_tensorrt.dynamo.runtime.TorchTensorRTModule(
            engine, ["x"], ["output0"]
        )
        torch.testing.assert_close(trt_mod(x), module(x), rtol=0, atol=5e-4)
        for shape in ((batch, 1, 4, 16), (batch, 1, 12, 12)):
            with self.assertRaises(RuntimeError):
                trt_mod(torch.randint(0, 256, shape, device="cuda").float())


if __name__ == "__main__":
    run_tests()
