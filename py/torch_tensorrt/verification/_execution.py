# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Isolated eval-mode execution and mutation checks shared by both APIs."""

from __future__ import annotations

import copy
import random
import sys
from contextlib import contextmanager
from typing import Any, Iterator, cast

import torch
from torch.utils import _pytree

from ._inputs import InputSample, VerificationError, _snapshot, _storage_key

_StorageKey = tuple[torch.device, int]
_TensorMetadata = tuple[_StorageKey, tuple[int, ...], tuple[int, ...], int, int | None]


@contextmanager
def _preserve_rng(seed: int) -> Iterator[None]:
    """Preserve caller RNG state while validating the requested seed."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= 2**64:
        raise VerificationError("seed must be an integer in [0, 2**64)")
    python_state = random.getstate()
    numpy = cast(Any, sys.modules.get("numpy"))
    numpy_state = numpy.random.get_state() if numpy is not None else None
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        if numpy_state is not None:
            numpy.random.set_state(numpy_state)


def _seed(seed: int) -> None:
    """Reset Torch, Python, and loaded NumPy RNGs for one invocation."""
    torch.manual_seed(seed)
    random.seed(seed)
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy.random.seed(seed % (2**32))


def _isolated_module(module: torch.nn.Module) -> torch.nn.Module:
    """Deep-copy a module into eval mode without retaining caller tensor state."""
    if not isinstance(module, torch.nn.Module):
        raise VerificationError("Verification requires torch.nn.Module instances")
    try:
        # Match TorchTensorRTModule.__deepcopy__: reuse C++ TensorRT Engine
        # ScriptObjects attached to inline ExportedProgram GraphModules rather
        # than re-serializing/deserializing full engine plans (which duplicates
        # GPU engine memory and resets per-engine runtime/profiling flags).
        memo = {
            id(val): val
            for sub in module.modules()
            for val in sub.__dict__.values()
            if isinstance(val, torch.ScriptObject) and hasattr(val, "disable_profiling")
        }
        isolated = copy.deepcopy(module, memo)
        if {id(sub) for sub in isolated.modules()} & {
            id(sub) for sub in module.modules()
        }:
            raise VerificationError(
                "Deep-copied module still shares submodule objects with the original module"
            )
        original_storages = {
            _storage_key(tensor) for tensor in (*module.parameters(), *module.buffers())
        }
        if any(
            _storage_key(tensor) in original_storages
            for tensor in (*isolated.parameters(), *isolated.buffers())
        ):
            raise VerificationError(
                "Deep-copied module still shares tensor state with the original module"
            )
        try:
            isolated.eval()
        except NotImplementedError:
            # ExportedProgram.module() freezes mode in graph constants, and
            # deliberately disallows train()/eval(). Retain its capture semantics.
            if not isinstance(isolated, torch.fx.GraphModule):
                raise
        return isolated
    except VerificationError:
        raise
    except Exception as error:
        raise VerificationError(
            "Deep-copying the module failed during isolated verification"
        ) from error


def _tensors(sample: InputSample) -> list[torch.Tensor]:
    """Collect tensor leaves from an input sample's args and kwargs."""
    leaves, _ = _pytree.tree_flatten((sample.args, sample.kwargs))
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _reject_module_input_aliases(module: torch.nn.Module, sample: InputSample) -> None:
    """Reject input storage shared with a module parameter or buffer."""
    if not isinstance(module, torch.nn.Module):
        raise VerificationError("Verification requires torch.nn.Module instances")
    input_storages = {_storage_key(tensor) for tensor in _tensors(sample)}
    for tensor in (*module.parameters(), *module.buffers()):
        if _storage_key(tensor) in input_storages:
            raise VerificationError(
                "Input tensors must not share storage with module parameters or buffers"
            )


def _device(sample: InputSample, *modules: torch.nn.Module) -> torch.device:
    """Select the sole CUDA device in an invocation, or CPU when none exists."""
    devices = {tensor.device for tensor in _tensors(sample)}
    for module in modules:
        devices.update(tensor.device for tensor in module.parameters())
        devices.update(tensor.device for tensor in module.buffers())
    cuda_devices = {device for device in devices if device.type == "cuda"}
    if len(cuda_devices) > 1:
        raise VerificationError(
            "Verification supports at most one CUDA device per invocation"
        )
    if any(device.type not in {"cpu", "cuda"} for device in devices):
        raise VerificationError("Verification supports CPU and CUDA tensors")
    return next(iter(cuda_devices)) if cuda_devices else torch.device("cpu")


_CPU_EXACT_BYTES_LIMIT = 16 * 1024 * 1024
_BYTES_CHUNK = 16 * 1024 * 1024
_DIGEST_CHUNK_WORDS = (4 * 1024 * 1024) // 8


def _raw_storage_view(tensor: torch.Tensor) -> torch.Tensor:
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _gpu_bytes_digest(raw: torch.Tensor) -> tuple[int, int]:
    """Compute a chunked 128-bit GPU digest without cloning full weight storages."""
    n = raw.numel()
    if n == 0:
        return (0, 0)
    n8 = (n // 8) * 8
    s1 = torch.zeros((), dtype=torch.int64, device=raw.device)
    s2 = torch.zeros((), dtype=torch.int64, device=raw.device)
    words = raw[:n8].view(torch.int64)
    ramp: torch.Tensor | None = None
    for offset in range(0, words.numel(), _DIGEST_CHUNK_WORDS):
        part = words[offset : offset + _DIGEST_CHUNK_WORDS]
        if ramp is None or ramp.numel() != part.numel():
            ramp = torch.arange(
                1, part.numel() + 1, dtype=torch.int64, device=raw.device
            )
        s1 = s1 + part.sum()
        s2 = s2 + ((part ^ (offset + ramp)) * 2862933555777941757).sum()
    tail = int.from_bytes(bytes(raw[n8:].cpu().tolist()), "little") if n > n8 else 0
    return (int(s1.item()) ^ tail, int(s2.item()) + tail * 257)


def _cpu_bytes_equal(raw: torch.Tensor, expected_cpu: torch.Tensor) -> bool:
    """Compare a device or host byte view against a CPU snapshot in bounded chunks."""
    if raw.numel() != expected_cpu.numel():
        return False
    if raw.device.type == "cpu":
        return bool(torch.equal(raw, expected_cpu))
    for offset in range(0, raw.numel(), _BYTES_CHUNK):
        if not torch.equal(
            raw[offset : offset + _BYTES_CHUNK].cpu(),
            expected_cpu[offset : offset + _BYTES_CHUNK],
        ):
            return False
    return True


def _capture_storage_snapshots(
    tensors: list[torch.Tensor],
) -> dict[_StorageKey, tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]]:
    """Snapshot unique tensor storages on CPU so GPU weight memory is not doubled."""
    storages: dict[
        _StorageKey, tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]
    ] = {}
    for tensor in tensors:
        key = _storage_key(tensor)
        if key not in storages:
            raw = _raw_storage_view(tensor)
            cpu_copy = raw.cpu() if raw.device.type == "cuda" else raw.clone()
            digest = (
                _gpu_bytes_digest(raw)
                if raw.device.type == "cuda"
                and raw.numel() > _CPU_EXACT_BYTES_LIMIT
                and raw.data_ptr() % 8 == 0
                else None
            )
            storages[key] = (raw, cpu_copy, digest)
    return storages


def _storages_unchanged(
    storages: dict[
        _StorageKey, tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]
    ],
    *,
    exact: bool = False,
) -> bool:
    for raw, cpu_copy, digest in storages.values():
        if not exact and digest is not None:
            if raw.numel() != cpu_copy.numel() or _gpu_bytes_digest(raw) != digest:
                return False
        elif not _cpu_bytes_equal(raw, cpu_copy):
            return False
    return True


class _ModuleStateBaseline:
    """Reusable CPU-backed snapshot of a module's registered parameters and buffers."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.named_state = self._state()
        self.tensors = list(self.named_state.values())
        self.metadata = [self._metadata(tensor) for tensor in self.tensors]
        self.storages = _capture_storage_snapshots(self.tensors)

    def _state(self) -> dict[str, torch.Tensor]:
        return {
            **{
                f"parameter:{name}": value
                for name, value in self.module.named_parameters()
            },
            **{f"buffer:{name}": value for name, value in self.module.named_buffers()},
        }

    @staticmethod
    def _metadata(tensor: torch.Tensor) -> _TensorMetadata:
        try:
            version = tensor._version
        except RuntimeError:  # Inference tensors have no version counter.
            version = None
        return (
            _storage_key(tensor),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.storage_offset(),
            version,
        )

    def check(self, *, exact: bool = False) -> None:
        state = self._state()
        if state.keys() != self.named_state.keys() or any(
            state[key] is not value for key, value in self.named_state.items()
        ):
            raise VerificationError(
                "Module replaced registered state; verification requires stateless evaluation"
            )
        if any(
            self._metadata(tensor) != before
            for tensor, before in zip(self.tensors, self.metadata)
        ):
            raise VerificationError(
                "Input or module state mutated; verification requires stateless evaluation"
            )
        if not _storages_unchanged(self.storages, exact=exact):
            raise VerificationError(
                "Input or module state mutated; verification requires stateless evaluation"
            )


class _MutationGuard:
    """Snapshot input and registered tensor state and reject changes after a call."""

    def __init__(
        self,
        sample: InputSample,
        module: torch.nn.Module,
        module_baseline: _ModuleStateBaseline | None = None,
    ) -> None:
        """Capture tensor identities, metadata, and CPU-backed storage bytes."""
        self.module_baseline = (
            module_baseline
            if module_baseline is not None
            else _ModuleStateBaseline(module)
        )
        self._owns_baseline = module_baseline is None
        self.input_tensors = _tensors(sample)
        self.input_metadata = [
            _ModuleStateBaseline._metadata(tensor) for tensor in self.input_tensors
        ]
        self.input_storages = _capture_storage_snapshots(self.input_tensors)

    def check(self) -> None:
        """Raise when registered state, tensor metadata, or bytes changed."""
        self.module_baseline.check(exact=self._owns_baseline)
        if any(
            _ModuleStateBaseline._metadata(tensor) != before
            for tensor, before in zip(self.input_tensors, self.input_metadata)
        ):
            raise VerificationError(
                "Input or module state mutated; verification requires stateless evaluation"
            )
        if not _storages_unchanged(self.input_storages, exact=True):
            raise VerificationError(
                "Input or module state mutated; verification requires stateless evaluation"
            )


def _prepare(
    module: torch.nn.Module,
    sample: InputSample,
    seed: int,
    module_baseline: _ModuleStateBaseline | None = None,
) -> tuple[InputSample, _MutationGuard]:
    """Reset RNGs, snapshot inputs, and add mutation guards."""
    _seed(seed)
    prepared = _snapshot(sample)
    return prepared, _MutationGuard(prepared, module, module_baseline)


def _invoke(module: torch.nn.Module, sample: InputSample) -> Any:
    """Run one prepared module invocation with autograd disabled."""
    with torch.inference_mode():
        return module(*sample.args, **sample.kwargs)
