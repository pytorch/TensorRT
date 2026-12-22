# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import logging
import threading
from typing import Any, Dict, Iterator, Optional, Set, Tuple

import torch
from torch_tensorrt._utils import sanitized_torch_version
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.lowering.constant_fold_exclusions import _core
from torch_tensorrt.dynamo.lowering.passes.pass_utils import (
    clean_up_graph_after_modifications,
)
from torch_tensorrt.dynamo.lowering.passes.reset_folded_constructors import (
    FOLDED_CONSTRUCTOR_META,
    FOLDED_WITHOUT_PARAMETERS_META,
    _storage_escapes,
)

from packaging import version

# Modify import location of utilities based on Torch version
if version.parse(sanitized_torch_version()) < version.parse("2.1.1"):
    from torch._inductor.freezing import ConstantFolder
else:
    from torch._inductor.constant_folding import ConstantFolder

logger = logging.getLogger(__name__)

# Skip installing large folded tensors that already share storage with an
# existing module attribute (typically weight permutes/views). On Flux NVFP4
# those dominate replace cost via cpu().contiguous() under offload_module_to_cpu.
# Do NOT skip materialized folds (e.g. VLA position embedding outputs) — those
# can be required for TRT legality (int64 indices never reach the converter).
_MAX_CONSTANT_FOLD_BYTES = 1 << 20  # 1 MiB

_SAME_SIZE_INTEGER = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

# Only skip installing aliased folds whose converters are verified to accept
# constant inputs. Unknown operations retain the established install behavior.
_SAFE_ALIASED_FOLD_SKIP_OPS: Set[torch._ops.OpOverload] = {
    torch.ops.aten.permute.default,
}

# Compared by value in fold keys; any other argument is compared by identity.
_VALUE_TYPES = (
    bool,
    int,
    float,
    str,
    type(None),
    slice,
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
)


def _tensor_reuses_module_storage(
    gm: torch.fx.GraphModule, constant: torch.Tensor
) -> bool:
    try:
        ptr = constant.untyped_storage().data_ptr()
    except Exception:
        return False
    for tensor in gm.state_dict().values():
        if isinstance(tensor, torch.Tensor):
            try:
                if tensor.untyped_storage().data_ptr() == ptr:
                    return True
            except Exception:
                continue
    return False


def _has_offloaded_constants(gm: torch.fx.GraphModule) -> bool:
    """Whether a constant sits on the CPU while its metadata names a device."""
    for node in gm.graph.nodes:
        meta = node.meta.get("val")
        if node.op != "get_attr" or not isinstance(meta, torch.Tensor):
            continue
        value: Any = gm
        for atom in str(node.target).split("."):
            value = getattr(value, atom, None)
        if (
            isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and meta.device.type != "cpu"
        ):
            return True
    return False


@torch.utils._python_dispatch._disable_current_modes()  # type: ignore
def constant_fold(
    gm: torch.fx.GraphModule, settings: CompilationSettings
) -> torch.fx.GraphModule:
    """Adapted from:
    https://github.com/pytorch/pytorch/blob/3a79621c9dce17f77fbddc06aab21f6bc477f313/torch/_inductor/freezing.py#L178-L197

    Folds constants in the graph module, not skipping constructors

    Modifies the graph in-place and replaces node with constants
    """
    folder = (
        _OffloadedConstantFolder
        if _has_offloaded_constants(gm)
        else _TorchTensorRTConstantFolder
    )
    cf = folder(gm, skip_constructors=False)
    # With TF32 allowed, TensorRT computes in TF32 too, so folding keeps the caller's settings.
    with _ieee_float32() if settings.disable_tf32 else contextlib.nullcontext():
        cf.run()

    # The constants are created on CPU to save GPU memory for TensorRT compilation.
    # For TRT INetwork construction the constants are moved to CPU in get_attr call.
    skipped_alias = 0
    # Repeats of an op share the tensor folded first, so install it only once.
    installed: Dict[Tuple[int, bool], torch.fx.Node] = {}
    # Whether each value reads a parameter, in one pass in graph order, which puts a node's inputs
    # before it. The constant installed for a value that reads none inherits the mark from its meta.
    parameters = {name for name, _ in gm.named_parameters(remove_duplicate=False)}
    reads_parameter: Dict[torch.fx.Node, bool] = {}
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            reads_parameter[node] = (
                not node.meta.get(FOLDED_WITHOUT_PARAMETERS_META)
                if node.meta.get(FOLDED_CONSTRUCTOR_META)
                else str(node.target) in parameters
            )
        else:
            reads_parameter[node] = any(
                reads_parameter[i] for i in node.all_input_nodes
            )
        if node in cf.node_replacements and not reads_parameter[node]:
            node.meta[FOLDED_WITHOUT_PARAMETERS_META] = True
    for node, constant in cf.node_replacements.items():
        # TensorRT only accepts a quantized constant directly in front of a
        # DQ layer, so a permute feeding a dequantize must still be folded.
        if (
            isinstance(constant, torch.Tensor)
            and node.target in _SAFE_ALIASED_FOLD_SKIP_OPS
            and not any(user.target in cf.quantization_ops for user in node.users)
        ):
            nbytes = int(constant.numel() * constant.element_size())
            if nbytes > _MAX_CONSTANT_FOLD_BYTES and _tensor_reuses_module_storage(
                gm, constant
            ):
                skipped_alias += 1
                logger.debug(
                    "Skipping constant-fold install for supported aliased op %s "
                    "(%d bytes > %d)",
                    node.target,
                    nbytes,
                    _MAX_CONSTANT_FOLD_BYTES,
                )
                continue

        source = None
        # Comparing values reads the whole constant, so the cheap reader check goes first.
        # Refitted weights may not repeat, so a refittable engine stores them whole.
        if (
            settings.store_repeated_constants_once
            and settings.immutable_weights
            and not _storage_escapes(node)
            and all(
                torch.Tag.pointwise in getattr(user.target, "tags", ())
                for user in node.users
            )
        ):
            source = _repeated_source(constant)
            if source is not None and not all(
                _broadcasts_from(user, node, source) for user in node.users
            ):
                source = None
        key = (id(constant), source is not None)
        shared = installed.get(key)
        if shared is not None:
            node.replace_all_uses_with(shared)
            gm.graph.erase_node(node)
            continue
        value = constant if source is None else source
        if settings.offload_module_to_cpu:
            value = value.cpu().contiguous()
        attr = installed[key] = replace_node_with_constant(
            gm, node, torch.nn.Parameter(value, requires_grad=False)
        )
        if source is not None:
            attr.meta.pop("tensor_meta", None)
            if isinstance(full := attr.meta.get("val"), torch.Tensor):
                # Laid out like the installed slice, which later checks read.
                sliced = full[tuple(slice(0, n) for n in source.shape)]
                attr.meta["val"] = sliced.clone(memory_format=torch.contiguous_format)

    if skipped_alias:
        logger.info(
            "Skipped installing %d large aliased folded constant(s) (>%d bytes); "
            "leaving original view/permute ops in the graph",
            skipped_alias,
            _MAX_CONSTANT_FOLD_BYTES,
        )

    erased_params = []
    for node in gm.graph.nodes:
        # If get_attr node has no users, mark it for deletion
        if node.op == "get_attr" and len(node.users) == 0:
            erased_params.append(node)

    # Remove unused nodes from the graph
    for node in erased_params:
        gm.graph.erase_node(node)

    gm = clean_up_graph_after_modifications(gm)

    # Delete the constant folder instance which holds GPU memory
    del cf

    logger.debug(f"Graph after constant folding:\n{gm.graph}")
    return gm


# Two folds that overlap in time would otherwise restore each other's TF32 flags.
_TF32_FLAGS_LOCK = threading.Lock()


@contextlib.contextmanager
def _ieee_float32() -> Iterator[None]:
    """A folded value is baked into the engine as it was computed, so with disable_tf32
    compute it in full float32. PyTorch lets cuDNN convolutions use TF32 by default, which
    disable_tf32 does not reach. The flags are process-wide, so other threads also run
    without TF32 while a fold holds them."""
    matmul = torch.backends.cuda.matmul
    with _TF32_FLAGS_LOCK:
        if hasattr(matmul, "fp32_precision"):
            conv = torch.backends.cudnn.conv
            # A setting that inherits reads back as the value it resolves to, and writing that
            # back would pin it. Newer PyTorch can save what is stored instead.
            exact = hasattr(torch.backends, "_get_fp32_precision_state")
            if exact:
                saved = torch.backends._get_fp32_precision_state(
                    "cuda.conv", "cuda.matmul"
                )
            else:
                saved = conv.fp32_precision, matmul.fp32_precision
            conv.fp32_precision = matmul.fp32_precision = "ieee"
            try:
                yield
            finally:
                if exact:
                    torch.backends._set_fp32_precision_state(saved)
                else:
                    conv.fp32_precision, matmul.fp32_precision = saved
        else:
            # PyTorch before 2.9, as on the JetPack build, has only these flags. The matmul one is
            # kept by name: allow_tf32 reads True for both "high" and "medium".
            cudnn = torch.backends.cudnn
            saved_conv = cudnn.allow_tf32
            saved_matmul = torch.get_float32_matmul_precision()
            cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            try:
                yield
            finally:
                cudnn.allow_tf32 = saved_conv
                torch.set_float32_matmul_precision(saved_matmul)


def _repeated_source(constant: Any) -> Optional[torch.Tensor]:
    """One slice along each dimension whose slices all hold the same bits, or None when
    that saves 1 MiB or less."""
    # Viewing the bits as integers is not allowed with a conjugate or negative bit set.
    if (
        not isinstance(constant, torch.Tensor)
        or constant.is_quantized
        or constant.is_conj()
        or constant.is_neg()
        or constant.numel() * constant.element_size() <= _MAX_CONSTANT_FOLD_BYTES
    ):
        return None
    integer = _SAME_SIZE_INTEGER.get(constant.element_size())
    source = constant
    for dim, size in enumerate(constant.shape):
        if size > 1 and (
            source.stride(dim) == 0
            or (integer is not None and _repeats(source.view(integer), dim))
        ):
            source = source.narrow(dim, 0, 1)
    saved = (constant.numel() - source.numel()) * constant.element_size()
    # A contiguous copy, so the installed slice does not keep the full storage alive
    # and its strides do not change when it is offloaded.
    return (
        source.clone(memory_format=torch.contiguous_format)
        if saved > _MAX_CONSTANT_FOLD_BYTES
        else None
    )


def _repeats(bits: torch.Tensor, dim: int) -> bool:
    """Whether every slice along dim holds the bits of the first. Comparing bits tells
    -0.0 from 0.0 and matches equal NaNs. A corner rules out most tensors cheaply."""
    corner = bits[
        tuple(slice(0, 2) if d == dim else slice(0, 8) for d in range(bits.dim()))
    ]
    return torch.equal(
        corner, corner.narrow(dim, 0, 1).expand_as(corner)
    ) and torch.equal(bits, bits.narrow(dim, 0, 1).expand_as(bits))


def _broadcasts_from(
    user: torch.fx.Node, folded: torch.fx.Node, source: torch.Tensor
) -> bool:
    """Whether a pointwise user gives an output of the same shape and strides when it
    reads the slice instead, as an op that runs in PyTorch can read strides."""
    output = user.meta.get("val")
    if not isinstance(output, torch.Tensor):
        return False
    inputs = {inp: inp.meta.get("val") for inp in user.all_input_nodes}
    inputs[folded] = source
    if not all(
        isinstance(value, torch.Tensor)
        and all(isinstance(n, int) for n in (*value.shape, *value.stride()))
        for value in inputs.values()
    ):
        return False
    args, kwargs = torch.fx.node.map_arg(
        (user.args, user.kwargs),
        lambda inp: torch.empty_strided(
            inputs[inp].shape,
            inputs[inp].stride(),
            dtype=inputs[inp].dtype,
            device="meta",
        ),
    )
    try:
        result = user.target(*args, **kwargs)
    except Exception:
        # Without a meta kernel the strides cannot be checked, so the copies stay.
        return False
    return (
        isinstance(result, torch.Tensor)
        and result.shape == output.shape
        and result.stride() == output.stride()
    )


def replace_node_with_constant(
    gm: torch.fx.GraphModule, node: torch.fx.Node, constant: torch.Tensor
) -> torch.fx.Node:
    """Adapted from:
    https://github.com/pytorch/pytorch/blob/bcf35c6ae62bb6560befa3550e37a8283944e5f4/torch/_inductor/constant_folding.py#L17-L43

    Registers frozen constants as non-trainable parameters.
    """
    g = gm.graph

    if not hasattr(gm, "_frozen_param_count"):
        gm._frozen_param_count = 0

    i = gm._frozen_param_count

    while True:
        qualname = f"_frozen_param{i}"
        if not hasattr(gm, qualname):
            break
        i += 1

    gm._frozen_param_count = i + 1

    with g.inserting_before(node):
        new_input_node = g.create_node("get_attr", qualname, (), {})
        node.replace_all_uses_with(new_input_node)
        new_input_node.meta.update(node.meta)
        # Distinguishes this from module state that existed before folding: the
        # value came from an op in the graph body, so eager rebuilds it per call.
        new_input_node.meta[FOLDED_CONSTRUCTOR_META] = True
        g.erase_node(node)

    # Needed to suppress `does not reference an nn.Module, nn.Parameter, or buffer` warning
    gm.register_parameter(qualname, constant)
    setattr(gm, qualname, constant)
    return new_input_node


def _describe_args(arg: Any, repeat_of: Dict[torch.fx.Node, torch.fx.Node]) -> Any:
    """A hashable description of node arguments, naming each input by the first node
    that computes its value."""
    if isinstance(arg, torch.fx.Node):
        return repeat_of.get(arg, arg)
    if isinstance(arg, (list, tuple)):
        return type(arg), tuple(_describe_args(a, repeat_of) for a in arg)
    if isinstance(arg, dict):
        return dict, tuple((k, _describe_args(v, repeat_of)) for k, v in arg.items())
    if isinstance(arg, _VALUE_TYPES):
        # The type and repr keep apart values that compare equal, such as 1, 1.0
        # and True, or 0.0 and -0.0.
        return type(arg), repr(arg)
    return type(arg), id(arg)


# TODO: Delete this class when the following code is fixed in nightly:
# https://github.com/pytorch/pytorch/blob/4b881b0da390c1290bb12850ef9daad6f6eb2cb6/torch/_inductor/constant_folding.py#L53-L63
class _TorchTensorRTConstantFolder(ConstantFolder):  # type: ignore[misc]
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._first_with_key: Dict[Tuple[Any, ...], torch.fx.Node] = {}
        self._repeat_of: Dict[torch.fx.Node, torch.fx.Node] = {}
        self.quantization_ops = _core._quantization_ops()

    def _deduce_value(self, node: torch.fx.Node) -> Any:
        # Readers of a constant often repeat the same op on it, such as one cast per
        # step of an unrolled loop under autocast. Keeping a folded result per repeat
        # would hold one copy per reader, so a repeat reuses the first result while
        # it is still held.
        key = self._fold_key(node)
        if key is not None:
            first = self._first_with_key.setdefault(key, node)
            if first is not node:
                self._repeat_of[node] = first
                if first in self.node_replacements:
                    return self.node_replacements[first]
        # The parent computes a node's value before it asks is_impure, so a node that
        # stays in the graph would still run here. A quantize kernel that cannot run
        # in this environment would then fail the compile for a value never used.
        # Returning unknown also stops folding past a marked get_attr node or a marked
        # node that returns several tensors, which the parent would fold past.
        if self.is_impure(node):
            return self.unknown_value
        return super()._deduce_value(node)

    def _fold_key(self, node: torch.fx.Node) -> Optional[Tuple[Any, ...]]:
        # A value that escapes or is mutated must stay a tensor of its own.
        if node.op != "call_function" or node.is_impure() or _storage_escapes(node):
            return None
        return node.target, _describe_args((node.args, node.kwargs), self._repeat_of)

    # TODO: Update this function when quantization is added
    def is_impure(self, node: torch.fx.node.Node) -> bool:
        from torch_tensorrt.dynamo.region_compilation._types import REGION_META_KEY

        # Constant-input regions must still execute on their requested backend.
        if REGION_META_KEY in node.meta and node.op != "placeholder":
            return True
        return _core._kept_by_folder(node, self.quantization_ops)


class _OffloadedConstantFolder(_TorchTensorRTConstantFolder):
    """Folds a graph holding constants that offload_module_to_cpu left on the CPU."""

    def run_node(self, node: torch.fx.Node) -> Any:
        try:
            return super().run_node(node)
        except RuntimeError as error:
            # offload_module_to_cpu leaves folded constants on the CPU while their
            # metadata keeps the device that computed them. An op that also reads a
            # tensor on that device, such as a scalar the complex lowering's retrace
            # created there, can fail on the mix. Only then does it run again with
            # those constants on their device, so every op that ran before still
            # computes where it did, and an op that fails either way keeps its error.
            inputs = {inp: self.env.get(inp) for inp in node.all_input_nodes}
            devices = {v.device for v in inputs.values() if isinstance(v, torch.Tensor)}
            offloaded = {
                inp: meta.device
                for inp, value in inputs.items()
                if isinstance(value, torch.Tensor)
                and value.device.type == "cpu"
                and isinstance(meta := inp.meta.get("val"), torch.Tensor)
                and meta.device.type != "cpu"
                and meta.device in devices
            }
            if not offloaded:
                raise
            try:
                self.env.update(
                    {inp: inputs[inp].to(device) for inp, device in offloaded.items()}
                )
                return super().run_node(node)
            except RuntimeError:
                raise error from None
            finally:
                self.env.update({inp: inputs[inp] for inp in offloaded})
