# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch a compiled kernel through Torch-TensorRT's native ``CompiledKernel`` plugin.

TensorRT launches AOT plugin kernels without opting them in to more than CUDA's default 48 KiB of
dynamic shared memory. The ``CompiledKernel`` plugin, which Torch-TensorRT's runtime library and its
ExecuTorch delegate register, does. Its fields carry the PTX and the whole launch. The output shapes,
the grid and the kernel's int32 arguments are integer expressions of the input shapes, which this module
records by calling the same ``meta_fn``, ``grid`` and ``extra_args_fn`` the AOT path calls, on stand-ins
for ``trtp.TensorDesc`` that support the operators of ``trtp.ShapeExpr``.
"""

from __future__ import annotations

import logging
import operator
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy
import torch
from torch_tensorrt.kernels import _common

_LOGGER = logging.getLogger(__name__)

PLUGIN_NAME = "CompiledKernel"
PLUGIN_VERSION = "1"
PLUGIN_NAMESPACE = "torch_tensorrt"

# Leaves of the plugin's expression nodes. Every other node is a TensorRT DimensionOperation.
_CONSTANT = -1
_INPUT_DIM = -2
_INT64 = np.iinfo(np.int64)


def _creator() -> Any:
    import tensorrt as trt

    return trt.get_plugin_registry().get_creator(
        PLUGIN_NAME, PLUGIN_VERSION, PLUGIN_NAMESPACE
    )


def available() -> bool:
    """Whether the process registered the plugin, which loading Torch-TensorRT's runtime library does."""
    return _creator() is not None


class _Expressions:
    """The expression nodes of one plugin, each ``(op, a, b)`` as the plugin reads them."""

    def __init__(self) -> None:
        self.nodes: List[Tuple[int, int, int]] = []
        self._index: Dict[Tuple[int, int, int], int] = {}

    def node(self, op: int, a: int, b: int) -> int:
        key = (op, a, b)
        if key not in self._index:
            self._index[key] = len(self.nodes)
            self.nodes.append(key)
        return self._index[key]

    def of(self, value: Any) -> int:
        if isinstance(value, _Expr) and value.expressions is self:
            return value.node
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                "A launch of the CompiledKernel plugin takes ints and expressions of "
                f"the input shapes, not {type(value).__name__}. Return the shape "
                "expressions themselves rather than trtp.SymInt32 wrappers, and pass "
                "the expression first to trtp.cdiv, trtp.max and trtp.min, as in "
                "trtp.cdiv(x, 64): with an int first they return an expression that "
                "has lost x."
            )
        return self.node(_CONSTANT, value, 0)


class _Expr:
    """An integer expression of the input shapes, with the operators of ``trtp.ShapeExpr``.

    ``trtp.cdiv``, ``trtp.max`` and ``trtp.min`` call ``_op`` of their first argument, so they work when
    it comes first. Wrapping it in ``trtp.SymInt32`` drops it, which the plugin's fields then reject.
    """

    is_fake = False

    def __init__(self, expressions: _Expressions, node: int) -> None:
        self.expressions = expressions
        self.node = node

    @property
    def is_constant(self) -> bool:
        return self.expressions.nodes[self.node][0] == _CONSTANT

    def constant_value(self) -> int:
        if not self.is_constant:
            raise RuntimeError("The expression is not a constant.")
        return self.expressions.nodes[self.node][1]

    def _op(self, op: Any, other: Any, reflected: bool = False) -> "_Expr":
        a, b = self.node, self.expressions.of(other)
        if reflected:
            a, b = b, a
        (kind_a, x, _), (kind_b, y, _) = (self.expressions.nodes[n] for n in (a, b))
        if kind_a == kind_b == _CONSTANT:
            # TensorRT folds an operation on constants into a constant, which is_constant reports.
            value = _fold(op, x, y)
            if value is not None:
                return _Expr(self.expressions, self.expressions.of(value))
        return _Expr(self.expressions, self.expressions.node(int(op), a, b))

    def __add__(self, other: Any) -> "_Expr":
        return self._op(_operation("SUM"), other)

    def __radd__(self, other: Any) -> "_Expr":
        return self._op(_operation("SUM"), other, reflected=True)

    def __sub__(self, other: Any) -> "_Expr":
        return self._op(_operation("SUB"), other)

    def __rsub__(self, other: Any) -> "_Expr":
        return self._op(_operation("SUB"), other, reflected=True)

    def __mul__(self, other: Any) -> "_Expr":
        return self._op(_operation("PROD"), other)

    def __rmul__(self, other: Any) -> "_Expr":
        return self._op(_operation("PROD"), other, reflected=True)

    def __floordiv__(self, other: Any) -> "_Expr":
        return self._op(_operation("FLOOR_DIV"), other)

    def __rfloordiv__(self, other: Any) -> "_Expr":
        return self._op(_operation("FLOOR_DIV"), other, reflected=True)

    def _refuse(self, *args: Any) -> Any:
        raise TypeError(
            "A launch of the CompiledKernel plugin is recorded once for every input "
            "size, so it cannot compare a shape expression or branch on one. Use "
            "trtp.max and trtp.min instead."
        )

    # Otherwise == compares identity and every expression is true, so a branch is recorded silently.
    __bool__ = __eq__ = __ne__ = _refuse


def _operation(name: str) -> Any:
    import tensorrt as trt

    return getattr(trt.DimensionOperation, name)


_FOLDS: Dict[str, Callable[[int, int], int]] = {
    "SUM": operator.add,
    "SUB": operator.sub,
    "PROD": operator.mul,
    "FLOOR_DIV": operator.floordiv,
    "CEIL_DIV": lambda x, y: -(-x // y),
    "MAX": max,
    "MIN": min,
}


def _fold(op: Any, x: int, y: int) -> Optional[int]:
    """The value of operation op on the constants x and y, or None to leave it to the plugin."""
    name = next((n for n in _FOLDS if int(op) == int(_operation(n))), None)
    # The plugin reports a division by zero or an int64 overflow when the engine runs.
    if name is None or (y == 0 and name in ("FLOOR_DIV", "CEIL_DIV")):
        return None
    value = _FOLDS[name](x, y)
    return value if _INT64.min <= value <= _INT64.max else None


class _ShapeExprs(tuple):  # type: ignore[type-arg]
    """The dimensions of a ``_TensorDesc``, like ``trtp.ShapeExprs``."""

    def numel(self) -> Any:
        result: Any = 1
        for dim in self:
            result = result * dim
        return result


class _TensorDesc:
    """The parts of ``trtp.TensorDesc`` a launch callable reads."""

    def __init__(self, shape_expr: Sequence[Any], dtype: Any) -> None:
        self.shape_expr = _ShapeExprs(shape_expr)
        self.ndim = len(self.shape_expr)
        self.dtype = dtype


def _from_sympy(value: Any, leaves: Dict[Any, _Expr], expressions: _Expressions) -> Any:
    """Rewrite a symbolic output size of the meta function in terms of the input shapes."""
    from torch.utils._sympy.functions import FloorDiv, Max, Min

    if isinstance(value, sympy.Integer):
        return int(value)
    if value in leaves:
        return leaves[value]
    args = [_from_sympy(arg, leaves, expressions) for arg in value.args]
    if isinstance(value, (sympy.Add, sympy.Mul)) or value.func in (Max, Min):
        result = args[0]
        for arg in args[1:]:
            if isinstance(value, sympy.Add):
                result = result + arg
            elif isinstance(value, sympy.Mul):
                result = result * arg
            else:
                name = "MAX" if value.func is Max else "MIN"
                result = _Expr(
                    expressions,
                    expressions.node(
                        int(_operation(name)),
                        expressions.of(result),
                        expressions.of(arg),
                    ),
                )
        return result
    if value.func is FloorDiv:
        return args[0] // args[1]
    # sympy writes a product of a size with itself as a power.
    if isinstance(value, sympy.Pow) and isinstance(args[1], int) and args[1] > 0:
        result = args[0]
        for _ in range(args[1] - 1):
            result = result * args[0]
        return result
    raise ValueError(
        f"The meta function's output size {value} uses an operation the CompiledKernel "
        "plugin cannot express."
    )


def _evaluate(expressions: _Expressions, node: int, sizes: Sequence[Any]) -> Any:
    """The value of an expression for these input sizes, or None where the plugin would fail."""
    op, a, b = expressions.nodes[node]
    if op in (_CONSTANT, _INPUT_DIM):
        return a if op == _CONSTANT else sizes[a][b]
    x, y = _evaluate(expressions, a, sizes), _evaluate(expressions, b, sizes)
    return None if x is None or y is None else _fold(op, x, y)


def static_shapes(node: Any) -> Tuple[Tuple[Optional[int], ...], ...]:
    """The input shapes of this FX node, with None for each dynamic size."""
    return tuple(
        tuple(
            None if isinstance(dim, torch.SymInt) else int(dim)
            for dim in arg.meta["val"].shape
        )
        for arg in node.args
    )


def min_shapes(node: Any) -> Optional[Tuple[Tuple[int, ...], ...]]:
    """The smallest input shapes the engine allows for this FX node, if a size can be 0 or 1."""
    from torch_tensorrt.dynamo.utils import extract_var_range_info

    shapes = tuple(
        tuple(
            extract_var_range_info(dim)["min"] if isinstance(dim, torch.SymInt) else dim
            for dim in arg.meta["val"].shape
        )
        for arg in node.args
    )
    return shapes if any(dim <= 1 for shape in shapes for dim in shape) else None


def _output_shapes(
    op: Any,
    inputs: Sequence[_TensorDesc],
    input_dtypes: Sequence[torch.dtype],
    expressions: _Expressions,
    concrete: Optional[Sequence[Tuple[int, ...]]] = None,
) -> List[List[Any]]:
    """Run the operator's meta function on symbolic input shapes, or on these concrete ones."""
    from torch._dynamo.source import LocalSource
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
    from torch_tensorrt.dynamo.conversion.plugins._generate_plugin import mksym

    # Then a torch._check of the inputs is deferred instead of guarded, so a guard comes only from a
    # branch on the sizes, which the output shape may depend on. Branches on a size of 0 or 1 are not
    # detected yet.
    shape_env = ShapeEnv(prefer_deferred_runtime_asserts_over_guards=True)
    leaves: Dict[Any, _Expr] = {}
    sizes = []
    for index, desc in enumerate(inputs):
        dims = []
        for dim, leaf in enumerate(desc.shape_expr):
            if concrete is not None:
                dims.append(concrete[index][dim])
                continue
            if leaf.is_constant:
                dims.append(leaf.constant_value())
                continue
            symbol = mksym(
                shape_env, 2, LocalSource(f"input{index}_{dim}"), DimDynamic.DYNAMIC
            )
            leaves[symbol.node.expr] = leaf
            dims.append(symbol)
        sizes.append(dims)
    with FakeTensorMode(shape_env=shape_env):
        fake_args = [
            torch.empty(dims, dtype=dtype, device="cuda")
            for dims, dtype in zip(sizes, input_dtypes)
        ]
        produced = op(*fake_args)
    if shape_env.guards:
        raise ValueError(
            "The meta function's output shape holds only where "
            f"{', '.join(str(guard.expr) for guard in shape_env.guards)}, a condition "
            "the CompiledKernel plugin cannot express. Check the input sizes with "
            "torch._check instead of assert or if, and use torch.sym_min and "
            "torch.sym_max instead of comparisons of sizes."
        )
    outputs = produced if isinstance(produced, (tuple, list)) else [produced]
    return [
        [
            (
                _from_sympy(dim.node.expr, leaves, expressions)
                if isinstance(dim, torch.SymInt)
                else int(dim)
            )
            for dim in output.shape
        ]
        for output in outputs
    ]


def _ptx_param_types(ptx: bytes, kernel_name: str) -> List[str]:
    """The PTX types of the kernel's parameters, such as ``u64`` for a pointer."""
    match, name, _ = _common.parse_entry(ptx.decode("utf-8"))
    if match is None or name != kernel_name:
        raise ValueError(f"PTX does not declare one entry named {kernel_name!r}.")
    return re.findall(r"\.param\s+\.(\w+)", match.group(3))


class TritonKernelLaunch:
    """What the plugin needs of a compiled Triton kernel that the AOT path would otherwise launch."""

    def __init__(
        self,
        op_name: str,
        artifact: Any,
        layout: Any,
        grid: Callable[..., Any],
        extra_args_fn: Optional[Callable[..., Any]],
    ) -> None:
        self.op_name = op_name
        self.artifact = artifact
        self.input_dtypes = [param.dtype for param in layout.inputs]
        self.output_dtypes = [param.dtype for param in layout.outputs]
        self.scalar_names = [param.name for param in layout.scalars]
        self.grid = grid
        self.extra_args_fn = extra_args_fn
        # Triton appends its scratch pointers after the outputs. A launch passes null for them, as
        # TensorRT's AOT path does, which is only correct because their sizes are checked to be 0.
        params = _ptx_param_types(artifact.ptx, artifact.kernel_name)
        declared = (
            len(self.input_dtypes) + len(self.scalar_names) + len(self.output_dtypes)
        )
        self.null_args = len(params) - declared
        if self.null_args < 0 or any(kind != "u64" for kind in params[declared:]):
            raise RuntimeError(
                f"Triton kernel '{artifact.kernel_name}' declares PTX parameters {params}, "
                "which do not match its signature followed by null pointers."
            )

    def plugin_fields(
        self,
        op: Any,
        input_shapes: Sequence[Sequence[Optional[int]]],
        smallest: Any = None,
    ) -> Tuple[Any, List[np.ndarray]]:
        """The plugin's fields, with None for a dynamic input size, and the arrays they point into."""
        import tensorrt as trt

        if len(input_shapes) != len(self.input_dtypes):
            raise ValueError(
                f"Kernel '{self.op_name}' takes {len(self.input_dtypes)} inputs, not "
                f"{len(input_shapes)}."
            )
        expressions = _Expressions()
        input_types = [_common.to_trt_dtype(dtype) for dtype in self.input_dtypes]
        output_types = [_common.to_trt_dtype(dtype) for dtype in self.output_dtypes]
        inputs = [
            _TensorDesc(
                [
                    _Expr(
                        expressions,
                        (
                            expressions.node(_INPUT_DIM, index, dim)
                            if size is None
                            else expressions.of(size)
                        ),
                    )
                    for dim, size in enumerate(shape)
                ],
                dtype,
            )
            for index, (shape, dtype) in enumerate(zip(input_shapes, input_types))
        ]
        output_shapes = _output_shapes(op, inputs, self.input_dtypes, expressions)
        if len(output_shapes) != len(output_types):
            raise ValueError(
                f"Kernel '{self.op_name}' meta function returns {len(output_shapes)} "
                f"tensors, but the signature has {len(output_types)} outputs."
            )
        # Dynamic sizes are recorded as at least 2, and a comparison with 0 or 1 adds no guard, so
        # the meta function is also checked at the smallest shapes the engine allows.
        if smallest is not None:
            expected = _output_shapes(
                op, inputs, self.input_dtypes, expressions, smallest
            )
            recorded = [
                [_evaluate(expressions, expressions.of(dim), smallest) for dim in shape]
                for shape in output_shapes
            ]
            if expected != recorded:
                raise ValueError(
                    f"The meta function's output shapes for inputs {smallest} are {expected}, "
                    f"but the recorded ones are {recorded}: it compares a size with 0 or 1."
                )
        outputs = [
            _TensorDesc(
                [
                    (
                        dim
                        if isinstance(dim, _Expr)
                        else _Expr(expressions, expressions.of(dim))
                    )
                    for dim in shape
                ],
                dtype,
            )
            for shape, dtype in zip(output_shapes, output_types)
        ]

        grid = self.grid(inputs, outputs)
        grid = list(grid) if isinstance(grid, (tuple, list)) else [grid]
        if not 1 <= len(grid) <= 3:
            raise ValueError(
                f"triton_op '{self.op_name}' grid returned {len(grid)} dimension(s); "
                "a launch takes 1 to 3."
            )
        grid += [1] * (3 - len(grid))
        for index, dim in enumerate(grid):
            _common.check_constant_grid_dim(
                self.op_name, index, dim, frontend="triton_op"
            )
        args = (
            []
            if self.extra_args_fn is None
            else list(self.extra_args_fn(inputs, outputs))
        )
        if len(args) != len(self.scalar_names):
            raise ValueError(
                f"triton_op '{self.op_name}' extra_args_fn returned {len(args)} value(s), "
                f"but the signature declares {len(self.scalar_names)} scalar parameter(s)."
            )
        for index, (name, arg) in enumerate(zip(self.scalar_names, args)):
            _common.check_constant_int32_arg(
                self.op_name, index, name, arg, frontend="triton_op"
            )
        # Recording these can add constant nodes, so it comes before the nodes are copied.
        output_dims: List[int] = []
        for output in outputs:
            output_dims.append(output.ndim)
            output_dims.extend(expressions.of(dim) for dim in output.shape_expr)
        grid_nodes = [expressions.of(dim) for dim in grid]
        arg_nodes = [expressions.of(arg) for arg in args]

        def int32(*values: Any) -> np.ndarray:
            return np.array(values, dtype=np.int32)

        arrays = {
            "ptx": np.frombuffer(self.artifact.ptx, dtype=np.int8),
            "kernel_name": np.frombuffer(
                self.artifact.kernel_name.encode("utf-8"), dtype=np.int8
            ),
            "block": int32(self.artifact.num_warps * 32, 1, 1),
            "shared_mem": int32(self.artifact.shared_mem),
            "input_types": int32(*(int(dtype) for dtype in input_types)),
            "output_types": int32(*(int(dtype) for dtype in output_types)),
            "nodes": np.array(expressions.nodes, dtype=np.int64).reshape(-1),
            "output_dims": int32(*output_dims),
            "grid": int32(*grid_nodes),
            "int32_args": int32(*arg_nodes),
            "null_args": int32(self.null_args),
        }
        types = {
            "ptx": trt.PluginFieldType.CHAR,
            "kernel_name": trt.PluginFieldType.CHAR,
            "nodes": trt.PluginFieldType.INT64,
        }
        fields = trt.PluginFieldCollection(
            [
                trt.PluginField(name, array, types.get(name, trt.PluginFieldType.INT32))
                for name, array in arrays.items()
            ]
        )
        # A PluginField points into its array without keeping it alive.
        return fields, list(arrays.values())

    def add_plugin(self, ctx: Any, op: Any, inputs: Sequence[Any], name: str) -> Any:
        """Add the plugin layer for these input tensors to the network."""
        import tensorrt as trt

        node = ctx.current_node
        fields, arrays = self.plugin_fields(op, static_shapes(node), min_shapes(node))
        plugin = _creator().create_plugin(name, fields, trt.TensorRTPhase.BUILD)
        if plugin is None:
            raise RuntimeError(
                f"TensorRT could not create the CompiledKernel plugin for '{self.op_name}'; "
                "its log has the reason."
            )
        return ctx.net.add_plugin_v3(list(inputs), [], plugin)


def register_triton_kernel(
    launch: TritonKernelLaunch,
    meta_fn: Callable[..., Any],
    eager_fn: Optional[Callable[..., Any]],
    schema_info: Any,
    *,
    capability_validator: Optional[Callable[..., bool]],
    priority: Any,
    supports_dynamic_shapes: bool,
) -> None:
    """Register the PyTorch operator and a converter that lowers it to the plugin."""
    from torch_tensorrt.dynamo.conversion._ConverterRegistry import (
        dynamo_tensorrt_converter,
    )
    from torch_tensorrt.dynamo.conversion.converter_utils import get_trt_tensor
    from torch_tensorrt.kernels import _register, _triton

    op_name = launch.op_name
    namespace, name = op_name.split("::")

    with _register._REGISTRATION_LOCK:
        _register._assert_registration_name_available(op_name)
        lib = _register._register_pytorch_op(
            op_name, meta_fn, eager_fn, schema_info=schema_info
        )
        overload = getattr(getattr(torch.ops, namespace), name).default
        # The reason a launch cannot be recorded, per static input sizes and smallest shapes.
        unrecordable: Dict[Tuple[Any, ...], Optional[str]] = {}

        def validator(node: Any, settings: Any = None) -> bool:
            if capability_validator is not None and not capability_validator(
                node, settings
            ):
                return False
            # Without an eager_fn the converter's error is more useful than a fallback that cannot run.
            if eager_fn is None:
                return True
            shapes = static_shapes(node)
            smallest = min_shapes(node)
            key = (shapes, smallest)
            if key not in unrecordable:
                # Recording runs meta_fn, grid and extra_args_fn on symbolic sizes, and any error
                # they raise there means only that this launch cannot be recorded.
                try:
                    launch.plugin_fields(overload, shapes, smallest)
                    unrecordable[key] = None
                except Exception as exc:
                    unrecordable[key] = str(exc) or type(exc).__name__
            if unrecordable[key] is None:
                return True
            _LOGGER.warning(
                "Not lowering '%s' to the %s plugin, so it runs through its eager_fn: %s",
                op_name,
                PLUGIN_NAME,
                unrecordable[key],
            )
            return False

        def converter(
            ctx: Any, target: Any, args: Any, kwargs: Any, layer_name: str
        ) -> Any:
            import tensorrt as trt

            _triton.validate_target(launch.artifact)
            # As in the AOT path's converter: without it an int8 constant becomes an int32 tensor.
            inputs = [
                get_trt_tensor(
                    ctx,
                    arg,
                    f"{layer_name}_input_{index}",
                    target_quantized_type=(
                        trt.DataType.INT8
                        if getattr(arg, "dtype", None) == torch.int8
                        else None
                    ),
                )
                for index, arg in enumerate(args)
            ]
            layer = launch.add_plugin(ctx, overload, inputs, layer_name)
            layer.name = f"[{target}]-[{layer_name}]"
            if layer.num_outputs == 1:
                return layer.get_output(0)
            return tuple(layer.get_output(i) for i in range(layer.num_outputs))

        try:
            dynamo_tensorrt_converter(
                overload,
                capability_validator=validator,
                priority=priority,
                supports_dynamic_shapes=supports_dynamic_shapes,
            )(converter)
        except Exception:
            _register._destroy_torch_registration(lib)
            raise
