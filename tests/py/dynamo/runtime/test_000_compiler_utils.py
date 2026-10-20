# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import unittest
from unittest import mock

import torch
import torch_tensorrt
from torch_tensorrt.dynamo.utils import (
    deallocate_module,
    get_torch_tensor,
    prepare_inputs,
    to_torch_device,
    to_torch_tensorrt_device,
)

from ..testing_utilities import same_output_format


class TestToTorchDevice(unittest.TestCase):
    def test_cast_cuda_device(self):
        gpu_id = 0
        device = torch.device(f"cuda:{gpu_id}")
        prepared_device = to_torch_device(device)
        self.assertTrue(isinstance(prepared_device, torch.device))
        self.assertTrue(prepared_device.index == gpu_id)

    def test_cast_trt_device(self):
        gpu_id = 4
        device = torch_tensorrt.Device(gpu_id=gpu_id)
        prepared_device = to_torch_device(device)
        self.assertTrue(isinstance(prepared_device, torch.device))
        self.assertTrue(prepared_device.index == gpu_id)

    def test_cast_str_device(self):
        gpu_id = 2
        device = f"cuda:{2}"
        prepared_device = to_torch_device(device)
        self.assertTrue(isinstance(prepared_device, torch.device))
        self.assertTrue(prepared_device.index == gpu_id)


class TestToTorchTRTDevice(unittest.TestCase):
    def test_cast_cuda_device(self):
        gpu_id = 0
        device = torch.device(f"cuda:{gpu_id}")
        prepared_device = to_torch_tensorrt_device(device)
        self.assertTrue(isinstance(prepared_device, torch_tensorrt.Device))
        self.assertTrue(prepared_device.gpu_id == gpu_id)

    def test_cast_trt_device(self):
        gpu_id = 4
        device = torch_tensorrt.Device(gpu_id=gpu_id)
        prepared_device = to_torch_tensorrt_device(device)
        self.assertTrue(isinstance(prepared_device, torch_tensorrt.Device))
        self.assertTrue(prepared_device.gpu_id == gpu_id)

    def test_cast_str_device(self):
        gpu_id = 2
        device = f"cuda:{2}"
        prepared_device = to_torch_tensorrt_device(device)
        self.assertTrue(isinstance(prepared_device, torch_tensorrt.Device))
        self.assertTrue(prepared_device.gpu_id == gpu_id)


class TestGetTorchTensor(unittest.TestCase):
    def test_shape_tensor_preserves_multiple_values(self):
        shape = torch_tensorrt.Input(
            min_shape=(3, 5),
            opt_shape=(3, 7),
            max_shape=(4, 10),
            dtype=torch.int64,
            is_shape_tensor=True,
        )

        value = get_torch_tensor(shape, torch.device("cpu"))

        self.assertEqual(value, [3, 7])


class TestPrepareInputs(unittest.TestCase):
    def test_prepare_single_tensor_input(self):
        inputs = [torch.ones((4, 4))]
        prepared_inputs_trt = prepare_inputs(inputs)
        self.assertTrue(
            same_output_format(inputs, prepared_inputs_trt, enforce_tensor_type=False)
        )

    def test_prepare_trt_input(self):
        inputs = [torch_tensorrt.Input(shape=(4, 3), dtype=torch.float)]
        prepared_inputs_trt = prepare_inputs(inputs)
        self.assertTrue(
            same_output_format(inputs, prepared_inputs_trt, enforce_tensor_type=False)
        )

    def test_prepare_mixed_type_compound_tensor_input(self):
        inputs = {
            "first": [
                torch.ones((4, 4)),
                torch_tensorrt.Input(shape=(4, 3), dtype=torch.float),
            ],
            "second": (
                torch.rand((5, 1)),
                (torch.rand((5, 1)), torch_tensorrt.Input(shape=(2, 3))),
            ),
        }
        prepared_inputs_trt = prepare_inputs(inputs)
        self.assertTrue(
            same_output_format(inputs, prepared_inputs_trt, enforce_tensor_type=False)
        )

    def test_prepare_tensor_does_not_copy_data(self):
        """Verify that prepare_inputs does not duplicate GPU tensor data.

        When torch.compile lifts model parameters as graph inputs,
        prepare_inputs receives every weight tensor. Previously,
        torch.tensor(t) created a full copy of each tensor, doubling GPU
        memory usage. Input.from_tensor only needs shape/dtype metadata,
        so no copy is necessary.
        """
        original = torch.randn(1024, 1024, device="cuda")
        before = torch.cuda.memory_allocated()
        result = prepare_inputs([original])
        after = torch.cuda.memory_allocated()
        # No significant new allocation (allow small overhead, but not a full copy)
        self.assertLess(
            after - before,
            original.nelement() * original.element_size(),
            "prepare_inputs should not allocate a full copy of the input tensor",
        )
        # Result should preserve shape and dtype
        self.assertEqual(result[0].shape, original.shape)
        self.assertEqual(result[0].dtype, original.dtype)

    def test_prepare_scalar_inputs(self):
        """Verify that scalar inputs are still converted to tensors."""
        int_result = prepare_inputs(42)
        self.assertIsInstance(int_result, torch_tensorrt.Input)

        float_result = prepare_inputs(3.14)
        self.assertIsInstance(float_result, torch_tensorrt.Input)

        bool_result = prepare_inputs(True)
        self.assertIsInstance(bool_result, torch_tensorrt.Input)

    def test_prepare_noncontiguous_requires_flag(self):
        x = torch.randn(1, 4, 8).transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        with self.assertRaises(ValueError):
            prepare_inputs([x])
        prepared = prepare_inputs([x], disable_memory_format_check=True)
        self.assertEqual(tuple(prepared[0].shape), tuple(x.shape))


@dataclasses.dataclass
class _KVPair:
    keys: torch.Tensor
    values: torch.Tensor


torch.utils._pytree.register_dataclass(_KVPair)


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
class TestPytreeContainerInputs(unittest.TestCase):
    def test_dynamo_compile_accepts_registered_pytree_input(self):
        # e.g. Hugging Face's StaticCache, passed as a kwarg
        class M(torch.nn.Module):
            def forward(self, x, kv):
                return x @ kv.keys.T + kv.values

        x = torch.randn(2, 8, device="cuda")
        kv = _KVPair(torch.randn(3, 8, device="cuda"), torch.randn(2, 3, device="cuda"))
        ep = torch.export.export(M(), (x,), {"kv": kv})
        for full_compilation in (False, True):
            with self.subTest(require_full_compilation=full_compilation):
                trt_mod = torch_tensorrt.dynamo.compile(
                    ep,
                    arg_inputs=(x,),
                    kwarg_inputs={"kv": kv},
                    min_block_size=1,
                    require_full_compilation=full_compilation,
                )
                with torch.no_grad():
                    torch.testing.assert_close(
                        trt_mod(x, kv=kv), M()(x, kv=kv), rtol=1e-2, atol=1e-2
                    )


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
class TestNoncontiguousArgInputs(unittest.TestCase):
    def test_dynamo_compile_accepts_transposed_view(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        x = torch.randn(1, 4, 8, device="cuda").transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        ep = torch.export.export(M(), (x,))
        trt_mod = torch_tensorrt.dynamo.compile(ep, arg_inputs=[x], min_block_size=1)
        with torch.no_grad():
            torch.testing.assert_close(trt_mod(x), M().cuda()(x), rtol=1e-2, atol=1e-2)

    def test_top_level_compile_accepts_transposed_view(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        x = torch.randn(1, 4, 8, device="cuda").transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        trt_mod = torch_tensorrt.compile(
            M().eval().cuda(),
            ir="dynamo",
            arg_inputs=[x],
            min_block_size=1,
        )
        with torch.no_grad():
            torch.testing.assert_close(trt_mod(x), M().cuda()(x), rtol=1e-2, atol=1e-2)

    def test_convert_method_to_trt_engine_accepts_transposed_view(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        x = torch.randn(1, 4, 8, device="cuda").transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        engine = torch_tensorrt.convert_method_to_trt_engine(
            M().eval().cuda(), "forward", arg_inputs=[x], ir="dynamo"
        )
        self.assertIsInstance(engine, bytes)
        self.assertGreater(len(engine), 0)


class TestDeprecatedInputsAlias(unittest.TestCase):
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
    def test_empty_inputs_tuple_with_kwarg_inputs(self):
        class KwargsOnly(torch.nn.Module):
            def forward(self, *, x):
                return x + 1

        model = KwargsOnly().eval().cuda()
        x = torch.randn(2, 3, device="cuda")
        ep = torch.export.export(model, (), {"x": x})
        trt_gm = torch_tensorrt.dynamo.compile(
            ep,
            inputs=(),
            kwarg_inputs={"x": x},
            min_block_size=1,
            cache_built_engines=False,
            reuse_cached_engines=False,
        )
        torch.testing.assert_close(trt_gm(x=x), model(x=x), rtol=1e-2, atol=1e-2)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
    def test_empty_arg_inputs_tuple_convert_method_to_trt_engine(self):
        class KwargsOnly(torch.nn.Module):
            def forward(self, *, x):
                return x + 1

        model = KwargsOnly().eval().cuda()
        x = torch.randn(2, 3, device="cuda")
        engine = torch_tensorrt.convert_method_to_trt_engine(
            model,
            "forward",
            arg_inputs=(),
            kwarg_inputs={"x": x},
            ir="dynamo",
            min_block_size=1,
        )
        self.assertIsInstance(engine, bytes)
        self.assertGreater(len(engine), 0)

    def test_save_rejects_empty_arg_inputs_with_inputs(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        with self.assertRaises(AssertionError):
            torch_tensorrt.save(M(), arg_inputs=(), inputs=(torch.randn(2, 3),))


class _TinyLinear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestDeallocateModule(unittest.TestCase):
    def test_cpu_module_skips_empty_cache(self) -> None:
        gm = torch.fx.symbolic_trace(_TinyLinear().eval())
        with mock.patch("torch.cuda.empty_cache") as empty_cache:
            deallocate_module(gm)
        empty_cache.assert_not_called()
        self.assertEqual(next(gm.parameters()).device.type, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_module_moves_to_cpu(self) -> None:
        gm = torch.fx.symbolic_trace(_TinyLinear().eval().cuda())
        deallocate_module(gm)
        self.assertEqual(next(gm.parameters()).device.type, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_second_call_is_noop(self) -> None:
        gm = torch.fx.symbolic_trace(_TinyLinear().eval().cuda())
        deallocate_module(gm)
        with mock.patch("torch.cuda.empty_cache") as empty_cache:
            deallocate_module(gm)
        empty_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
