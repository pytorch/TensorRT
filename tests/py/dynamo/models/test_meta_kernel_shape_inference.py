# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Test meta kernel shape inference by running TRT modules in fake mode.

Each test exports a model, compiles with TRT, then runs the TRT module in fake
mode to verify the meta kernel correctly infers symbolic output shapes.

The test approach:
1. Export a model with dynamic shapes to get an exported program with symbolic SymInts
2. Compile the exported program with Torch-TensorRT
3. Extract the symbolic fake input from the exported program
4. Run both the exported program and TRT module with the same symbolic fake input
5. Verify that both produce the same symbolic output shapes

Currently, tests with dynamic shapes are marked as xfail because the meta kernel
does not preserve symbolic SymInt dimensions - it creates new unbacked symints instead
of reusing the input SymInts. This is a known limitation.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sympy
import torch
import torch_tensorrt
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import Dim
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch_tensorrt.dynamo.runtime.meta_ops.register_meta_ops import (
    FakeTRTEngine,
    _apply_symbolic_shape_expressions,
    fake_tensorrt_execute_engine,
)


class TestMetaKernelShapeInference:
    """Test meta kernel by running TRT modules in fake mode"""

    def _test_in_fake_mode(self, model, test_input, dynamic_shapes=None):
        """
        Helper that exports model, compiles with TRT, runs in fake mode.
        Returns (exported_output, trt_output, fake_input) for shape comparison.
        """
        # Export with dynamic shapes
        if dynamic_shapes:
            exported = torch.export.export(
                model, args=(test_input,), dynamic_shapes=dynamic_shapes
            )
        else:
            exported = torch.export.export(model, args=(test_input,))

        # Compile with TRT
        compiled = torch_tensorrt.compile(
            exported, inputs=[test_input], min_block_size=1
        )

        # Get the fake input from the exported program - it has symbolic shapes
        from torch._guards import detect_fake_mode

        fake_input = None
        for node in exported.graph.nodes:
            if node.op == "placeholder" and node.name == "x" and "val" in node.meta:
                fake_input = node.meta["val"]
                break

        assert (
            fake_input is not None
        ), "Could not find input placeholder 'x' in exported program"

        # Get the fake mode
        fake_mode = detect_fake_mode((fake_input,))
        assert fake_mode is not None, "Could not detect fake mode from exported program"

        # Run both exported and compiled in the same fake mode
        with fake_mode:
            exported_output = exported.module()(fake_input)
            trt_output = compiled(fake_input)

            return exported_output, trt_output, fake_input

    def test_identity_static(self):
        """Test meta kernel with static shapes (identity operation)"""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 64, kernel_size=1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                return self.relu(self.conv(x))

        model = Model().eval().cuda()
        test_input = torch.randn(4, 3, 64, 64).cuda()

        exported_output, trt_output, fake_input = self._test_in_fake_mode(
            model, test_input
        )

        print(f"Input shape: {fake_input.shape}")
        print(f"Exported output shape: {exported_output.shape}")
        print(f"TRT output shape: {trt_output.shape}")

        # Both should produce same shape
        assert exported_output.shape == trt_output.shape
        assert trt_output.shape == (4, 64, 64, 64)

    def test_downsample_static(self):
        """Test meta kernel with static shapes (stride=2 downsampling)"""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                return self.relu(self.conv(x))

        model = Model().eval().cuda()
        test_input = torch.randn(4, 3, 64, 64).cuda()

        exported_output, trt_output, fake_input = self._test_in_fake_mode(
            model, test_input
        )

        print(f"Input shape: {fake_input.shape}")
        print(f"Exported output shape: {exported_output.shape}")
        print(f"TRT output shape: {trt_output.shape}")

        # Both should produce same downsampled shape
        assert exported_output.shape == trt_output.shape
        assert trt_output.shape == (4, 64, 32, 32)

    def test_dynamic_batch(self):
        """Test meta kernel preserves symbolic batch dimension"""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 64, kernel_size=1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                return self.relu(self.conv(x))

        model = Model().eval().cuda()
        test_input = torch.randn(4, 3, 64, 64).cuda()

        batch = Dim("batch", min=1, max=8)
        dynamic_shapes = {"x": {0: batch}}

        exported_output, trt_output, fake_input = self._test_in_fake_mode(
            model, test_input, dynamic_shapes
        )

        print(f"Input shape: {fake_input.shape}")
        print(f"Exported output shape: {exported_output.shape}")
        print(f"TRT output shape: {trt_output.shape}")

        # Both should have symbolic batch
        assert isinstance(
            fake_input.shape[0], torch.SymInt
        ), "Input batch should be symbolic"
        assert isinstance(
            exported_output.shape[0], torch.SymInt
        ), "Exported output batch should be symbolic"
        assert isinstance(
            trt_output.shape[0], torch.SymInt
        ), "TRT output batch should be symbolic"

        # Shapes should match
        assert exported_output.shape == trt_output.shape

    def test_arithmetic_h_div_2(self):
        """Test meta kernel infers h//2 symbolic relationship"""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 64, kernel_size=1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                x = self.relu(self.conv(x))
                h = x.shape[2]
                return x[:, :, : h // 2, :]

        model = Model().eval().cuda()
        test_input = torch.randn(4, 3, 64, 64).cuda()

        batch = Dim("batch", min=1, max=8)
        h_base = Dim("h_base", min=16, max=64)
        w_base = Dim("w_base", min=16, max=64)
        dynamic_shapes = {"x": {0: batch, 2: 2 * h_base, 3: 2 * w_base}}

        exported_output, trt_output, fake_input = self._test_in_fake_mode(
            model, test_input, dynamic_shapes
        )

        print(f"Input shape (height=2*h_base): {fake_input.shape}")
        print(f"Exported output shape (height=h_base): {exported_output.shape}")
        print(f"TRT output shape: {trt_output.shape}")

        # Height should be symbolic and correctly inferred
        assert isinstance(
            fake_input.shape[2], torch.SymInt
        ), "Input height should be symbolic"
        assert isinstance(
            exported_output.shape[2], torch.SymInt
        ), "Exported output height should be symbolic"
        assert isinstance(
            trt_output.shape[2], torch.SymInt
        ), "TRT output height should be symbolic"

        # Shapes should match
        assert exported_output.shape == trt_output.shape

    def test_stride_2_dynamic(self):
        """Test meta kernel infers h//2 from stride=2 convolution"""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                return self.relu(self.conv(x))

        model = Model().eval().cuda()
        test_input = torch.randn(4, 3, 64, 64).cuda()

        batch = Dim("batch", min=1, max=8)
        h_base = Dim("h_base", min=16, max=64)
        w_base = Dim("w_base", min=16, max=64)
        # Input must be even for stride=2
        dynamic_shapes = {"x": {0: batch, 2: 2 * h_base, 3: 2 * w_base}}

        exported_output, trt_output, fake_input = self._test_in_fake_mode(
            model, test_input, dynamic_shapes
        )

        print(f"Input shape (2*h_base): {fake_input.shape}")
        print(f"Exported output shape (h_base): {exported_output.shape}")
        print(f"TRT output shape: {trt_output.shape}")

        # Height should be symbolic
        assert isinstance(
            fake_input.shape[2], torch.SymInt
        ), "Input height should be symbolic"
        assert isinstance(
            exported_output.shape[2], torch.SymInt
        ), "Exported output height should be symbolic"
        assert isinstance(
            trt_output.shape[2], torch.SymInt
        ), "TRT output height should be symbolic"

        # Shapes should match
        assert exported_output.shape == trt_output.shape

    def test_concat(self):
        """Test meta kernel with concat operation (concatenates on height dimension)"""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 64, kernel_size=1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                x = self.relu(self.conv(x))
                # Concatenate x with itself on height dimension to double the height
                return torch.cat([x, x], dim=2)

        model = Model().eval().cuda()
        test_input = torch.randn(4, 3, 32, 32).cuda()

        batch = Dim("batch", min=1, max=8)
        h = Dim("h", min=16, max=64)
        w = Dim("w", min=16, max=64)
        dynamic_shapes = {"x": {0: batch, 2: h, 3: w}}

        exported_output, trt_output, fake_input = self._test_in_fake_mode(
            model, test_input, dynamic_shapes
        )

        print(f"Input shape: {fake_input.shape}")
        print(f"Exported output shape (2*h): {exported_output.shape}")
        print(f"TRT output shape: {trt_output.shape}")

        # Height should be symbolic (2x input from concat)
        assert isinstance(
            fake_input.shape[2], torch.SymInt
        ), "Input height should be symbolic"
        assert isinstance(
            exported_output.shape[2], torch.SymInt
        ), "Exported output height should be symbolic"
        assert isinstance(
            trt_output.shape[2], torch.SymInt
        ), "TRT output height should be symbolic"

        # Shapes should match
        assert exported_output.shape == trt_output.shape


class TestApplySymbolicShapeExpressions:
    """CPU-only tests for remapping serialized expressions into a fresh ShapeEnv."""

    @staticmethod
    def _shape_info(input_expr, output_expr):
        return {
            "inputs": [
                {
                    "shape_exprs": [input_expr],
                    "dtype": torch.float32,
                    "name": "x",
                }
            ],
            "outputs": [
                {
                    "shape_exprs": [output_expr],
                    "dtype": torch.float32,
                }
            ],
        }

    @pytest.mark.parametrize("engine_kind", ["wrapped", "fake", "cpp"])
    def test_constant_only_engine_uses_serialized_device(self, engine_kind):
        shape_info = self._shape_info(128, 128)
        shape_info["inputs"] = []
        serialized_device = "1%8%9%0%test GPU"
        if engine_kind == "fake":
            engine = FakeTRTEngine.__new__(FakeTRTEngine)
            engine.serialized_metadata = "metadata"
            engine.device_info = serialized_device
        else:
            # The C++ engine exposes a serialization method, not device_info.
            engine = SimpleNamespace(
                get_serialized_metadata=lambda: "metadata",
                serialize_metadata_only=lambda: ["10", "arange", serialized_device],
            )
            if engine_kind == "wrapped":
                engine = SimpleNamespace(real_obj=engine)

        with (
            patch(
                "torch_tensorrt.dynamo.runtime.meta_ops.register_meta_ops."
                "TorchTensorRTModule.decode_metadata",
                return_value={"inout_symexprs": shape_info},
            ),
            FakeTensorMode(shape_env=ShapeEnv()),
        ):
            output = fake_tensorrt_execute_engine([], engine)[0]

        assert output.shape == (128,)
        assert output.dtype == torch.float32
        assert output.device == torch.device("cuda:1")

    def test_constant_only_outputs_use_explicit_device_without_fake_mode(self):
        shape_info = self._shape_info(128, 128)
        shape_info["inputs"] = []
        output = _apply_symbolic_shape_expressions([], shape_info, torch.device("cpu"))[
            0
        ]

        assert output.shape == (128,)
        assert output.device == torch.device("cpu")

    def test_output_symbol_does_not_alias_same_named_runtime_symbol(self):
        compile_input = sympy.Symbol("s0", integer=True)
        compile_output = sympy.Symbol("u0", integer=True)
        shape_env = ShapeEnv()

        with FakeTensorMode(shape_env=shape_env):
            runtime_input = shape_env.create_unbacked_symint()
            shape_env._constrain_range_for_size(runtime_input.node.expr)
            fake_input = torch.empty(runtime_input)
            output = _apply_symbolic_shape_expressions(
                [fake_input], self._shape_info(compile_input, compile_output)
            )[0]

        assert output.shape[0].node.expr != runtime_input.node.expr

    def test_output_only_symbol_uses_fake_mode_shape_env_and_is_size_like(self):
        compile_output = sympy.Symbol("u0", integer=True)
        shape_env = ShapeEnv()
        shape_info = {
            "inputs": [
                {
                    "shape_exprs": [16],
                    "dtype": torch.float32,
                    "name": "x",
                }
            ],
            "outputs": [
                {
                    "shape_exprs": [compile_output],
                    "dtype": torch.float32,
                }
            ],
        }

        with FakeTensorMode(shape_env=shape_env):
            output = _apply_symbolic_shape_expressions([torch.empty(16)], shape_info)[0]
            output_dim = output.shape[0]
            query = 1 > output_dim + torch.sym_max(0, 1 - output_dim)

        assert output_dim.node.shape_env is shape_env
        # Check size-like behavior without depending on ShapeEnv's internal storage.
        assert not bool(shape_env.evaluate_expr(query.node.expr, size_oblivious=True))

    def test_derived_expression_uses_runtime_input_symbol(self):
        compile_input = sympy.Symbol("s0", integer=True)
        shape_env = ShapeEnv()

        with FakeTensorMode(shape_env=shape_env):
            runtime_input = shape_env.create_unbacked_symint()
            shape_env._constrain_range_for_size(runtime_input.node.expr)
            fake_input = torch.empty(runtime_input)
            output = _apply_symbolic_shape_expressions(
                [fake_input],
                self._shape_info(compile_input, 2 * compile_input + 1),
            )[0]

        assert (
            sympy.simplify(
                output.shape[0].node.expr - (2 * runtime_input.node.expr + 1)
            )
            == 0
        )

    def test_composite_input_expression_is_solved_in_runtime_namespace(self):
        compile_base = sympy.Symbol("s0", integer=True)
        shape_env = ShapeEnv()

        with FakeTensorMode(shape_env=shape_env):
            runtime_base = shape_env.create_unbacked_symint()
            shape_env._constrain_range_for_size(runtime_base.node.expr)
            fake_input = torch.empty(2 * runtime_base)
            output = _apply_symbolic_shape_expressions(
                [fake_input],
                self._shape_info(2 * compile_base, compile_base),
            )[0]

        assert output.shape[0].node.expr == runtime_base.node.expr

    def test_rejects_underdetermined_composite_mapping(self):
        """One input dim s0+s1=10 cannot pin down s0 alone, so the output
        (which is just s0) cannot be inferred. sympy.solve still returns one
        solution ({s0: 10-s1}), so this must be rejected explicitly rather
        than accepted because len(solutions) == 1."""
        compile_s0 = sympy.Symbol("s0", integer=True)
        compile_s1 = sympy.Symbol("s1", integer=True)

        shape_info = self._shape_info(
            input_expr=compile_s0 + compile_s1,
            output_expr=compile_s0,
        )

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            fake_input = torch.empty(10)

            with pytest.raises(
                RuntimeError,
                match="Could not verify the compile-time input relationship",
            ):
                _apply_symbolic_shape_expressions(
                    [fake_input],
                    shape_info,
                )

    @staticmethod
    def _two_input_shape_info(x_expr, y_expr, output_expr):
        return {
            "inputs": [
                {"shape_exprs": [x_expr], "dtype": torch.float32, "name": "x"},
                {"shape_exprs": [y_expr], "dtype": torch.float32, "name": "y"},
            ],
            "outputs": [
                {"shape_exprs": [output_expr], "dtype": torch.float32},
            ],
        }

    def test_rejects_inconsistent_composite_input_relationship(self):
        """s0 is mapped directly from x, so composite_input_equations from y's
        `2*s0` is never solved (nothing is left unresolved) -- it still has to
        be checked against the runtime shapes, or an inconsistent pairing like
        x=4, y=7 (requires y=8) is silently accepted."""
        compile_base = sympy.Symbol("s0", integer=True)
        shape_info = self._two_input_shape_info(
            compile_base, 2 * compile_base, compile_base
        )

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            fake_x = torch.empty(4)
            fake_y = torch.empty(7)
            with pytest.raises(RuntimeError):
                _apply_symbolic_shape_expressions([fake_x, fake_y], shape_info)

    def test_accepts_consistent_composite_input_relationship(self):
        compile_base = sympy.Symbol("s0", integer=True)
        shape_info = self._two_input_shape_info(
            compile_base, 2 * compile_base, compile_base
        )

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            runtime_base = shape_env.create_unbacked_symint()
            shape_env._constrain_range_for_size(runtime_base.node.expr)
            fake_x = torch.empty(runtime_base)
            fake_y = torch.empty(2 * runtime_base)
            output = _apply_symbolic_shape_expressions([fake_x, fake_y], shape_info)[0]

        assert output.shape[0].node.expr == runtime_base.node.expr

    def test_rejects_inconsistent_repeated_direct_mapping(self):
        """The same compile-time symbol s0 as a bare dimension on two inputs
        must resolve to the same runtime value; x=4, z=5 disagree."""
        compile_base = sympy.Symbol("s0", integer=True)
        shape_info = self._two_input_shape_info(
            compile_base, compile_base, compile_base
        )

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            fake_x = torch.empty(4)
            fake_z = torch.empty(5)
            with pytest.raises(RuntimeError):
                _apply_symbolic_shape_expressions([fake_x, fake_z], shape_info)

    def test_guards_distinct_runtime_symbols_for_repeated_direct_mapping(self):
        """A re-export can allocate distinct backed symbols for dimensions
        that the engine metadata records as equal. Preserve that relationship
        as a ShapeEnv guard rather than rejecting the fake execution."""
        compile_base = sympy.Symbol("s0", integer=True)
        shape_info = self._two_input_shape_info(
            compile_base, compile_base, compile_base
        )

        shape_env = ShapeEnv()
        runtime_x_expr = shape_env.create_symbol(
            4, LocalSource("x"), dynamic_dim=DimDynamic.DYNAMIC
        )
        runtime_y_expr = shape_env.create_symbol(
            4, LocalSource("y"), dynamic_dim=DimDynamic.DYNAMIC
        )
        runtime_x = shape_env.create_symintnode(runtime_x_expr, hint=4)
        runtime_y = shape_env.create_symintnode(runtime_y_expr, hint=4)

        with FakeTensorMode(shape_env=shape_env):
            fake_x = torch.empty(runtime_x)
            fake_y = torch.empty(runtime_y)
            _apply_symbolic_shape_expressions([fake_x, fake_y], shape_info)

        assert runtime_x_expr != runtime_y_expr
        assert shape_env.simplify(runtime_x_expr - runtime_y_expr) == 0

    def test_guards_distinct_runtime_symbols_for_composite_mapping(self):
        """The same guard mechanism preserves derived engine-input
        relationships such as y.shape[0] == 2 * x.shape[0]."""
        compile_base = sympy.Symbol("s0", integer=True)
        shape_info = self._two_input_shape_info(
            compile_base, 2 * compile_base, compile_base
        )

        shape_env = ShapeEnv()
        runtime_x_expr = shape_env.create_symbol(
            4, LocalSource("x"), dynamic_dim=DimDynamic.DYNAMIC
        )
        runtime_y_expr = shape_env.create_symbol(
            8, LocalSource("y"), dynamic_dim=DimDynamic.DYNAMIC
        )
        runtime_x = shape_env.create_symintnode(runtime_x_expr, hint=4)
        runtime_y = shape_env.create_symintnode(runtime_y_expr, hint=8)

        with FakeTensorMode(shape_env=shape_env):
            fake_x = torch.empty(runtime_x)
            fake_y = torch.empty(runtime_y)
            _apply_symbolic_shape_expressions([fake_x, fake_y], shape_info)

        assert shape_env.simplify(2 * runtime_x_expr - runtime_y_expr) == 0

    def test_defers_repeated_direct_mapping_for_unbacked_symbols(self):
        """Distinct data-dependent symbols have no hints, so their required
        equality must be recorded as a deferred runtime assertion."""
        compile_base = sympy.Symbol("s0", integer=True)
        shape_info = self._two_input_shape_info(
            compile_base, compile_base, compile_base
        )

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            runtime_x = shape_env.create_unbacked_symint()
            runtime_y = shape_env.create_unbacked_symint()
            shape_env._constrain_range_for_size(runtime_x.node.expr)
            shape_env._constrain_range_for_size(runtime_y.node.expr)
            fake_x = torch.empty(runtime_x)
            fake_y = torch.empty(runtime_y)
            deferred_asserts_before = shape_env.num_deferred_runtime_asserts

            _apply_symbolic_shape_expressions([fake_x, fake_y], shape_info)

        assert shape_env.num_deferred_runtime_asserts == deferred_asserts_before + 1

    @staticmethod
    def _scalar_first_shape_info():
        return {
            "inputs": [
                {
                    "shape_exprs": [],
                    "dtype": torch.int64,
                    "name": "length",
                    "is_scalar": True,
                },
                {
                    "shape_exprs": [4],
                    "dtype": torch.float32,
                    "name": "x",
                },
            ],
            "outputs": [
                {
                    "shape_exprs": [4],
                    "dtype": torch.float32,
                }
            ],
        }

    def test_scalar_input_is_not_walked_as_a_tensor(self):
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            scalar = shape_env.create_unbacked_symint()
            tensor = torch.empty(4, device="cuda")
            output = _apply_symbolic_shape_expressions(
                [scalar, tensor], self._scalar_first_shape_info()
            )[0]

        assert output.shape == (4,)

    def test_output_device_comes_from_first_tensor_input(self):
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            scalar = shape_env.create_unbacked_symint()
            tensor = torch.empty(4, device="cuda")
            fake_output = _apply_symbolic_shape_expressions(
                [scalar, tensor], self._scalar_first_shape_info()
            )[0]

        concrete_output = _apply_symbolic_shape_expressions(
            [shape_env.create_unbacked_symint(), torch.empty(4)],
            self._scalar_first_shape_info(),
        )[0]

        assert fake_output.device == tensor.device
        assert concrete_output.device.type == "cpu"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
