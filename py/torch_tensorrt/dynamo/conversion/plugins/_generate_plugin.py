# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import inspect
import itertools
import logging
import operator
import re
from types import FunctionType
from typing import Any, Callable, Optional, Tuple

import numpy as np
import sympy
import torch
from sympy import lambdify
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch_tensorrt._features import ENABLED_FEATURES, needs_qdp_plugin
from torch_tensorrt.dynamo.conversion.plugins._alias_utils import (
    detect_and_validate_output_aliases,
    is_tensor_arg,
    mutated_tensor_indices,
    plugin_output_count,
    plugin_outputs,
    returns_none,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Torch's symbolic shapes write integer division as its own sympy function
# (``FloorDiv``), which ``lambdify`` prints by name. Give the generated output
# shape functions an implementation that ``tensorrt.plugin.ShapeExpr`` (which
# defines ``//``) and plain ints both accept.
_SHAPE_EXPR_FUNCTIONS = {"FloorDiv": operator.floordiv}


def _patch_trt_validator_issubclass() -> None:
    # TRT's plugin validator does unguarded ``issubclass(param.annotation, ...)``
    # at several sites in ``tensorrt_bindings.plugin._validate`` (``register``,
    # ``impl``, ``aot_impl``, autotune). Before Python 3.13, CPython quietly
    # unwrapped ``types.GenericAlias`` to its ``__origin__`` for ``issubclass``,
    # so ``issubclass(npt.NDArray[np.float64], TensorDesc)`` returned ``False``
    # without raising. Python 3.13 tightened that path: the same call now
    # raises ``TypeError: issubclass() arg 1 must be a class``, breaking every
    # plugin that declares a scalar attribute as ``npt.NDArray[dtype]`` (which
    # we do — and must do — to bypass a separate scalar-conversion bug in TRT's
    # ``_TemplatePluginCreator.create_plugin``).
    #
    # We shadow ``issubclass`` in the validator's module globals with a wrapper
    # that returns ``False`` for non-class first args. Idempotent — once TRT
    # ships the upstream guard, this is a no-op and can be deleted.
    try:
        from tensorrt_bindings.plugin import _validate as _trt_validate
    except ImportError:
        return
    if getattr(_trt_validate, "_torch_trt_issubclass_patched", False):
        return

    _builtin_issubclass = issubclass

    def _safe_issubclass(cls: Any, classinfo: Any) -> bool:
        if not inspect.isclass(cls):
            return False
        return _builtin_issubclass(cls, classinfo)

    _trt_validate.issubclass = _safe_issubclass
    _trt_validate._torch_trt_issubclass_patched = True


if ENABLED_FEATURES.qdp_plugin:
    _patch_trt_validator_issubclass()


def np_scalar_attr_annotation(dtype: Any) -> Any:
    # The annotation TRT expects for a scalar plugin attribute backed by a
    # 1-element numpy array. Deliberately *not* ``npt.NDArray[dtype]``: numpy
    # 2.5 redefined ``NDArray`` as a PEP 695 alias
    # (``type NDArray[ScalarT] = np.ndarray[_AnyShape, np.dtype[ScalarT]]``),
    # so ``typing.get_origin(npt.NDArray[np.float64])`` is the alias itself
    # rather than ``np.ndarray``. TRT's ``_is_npt_ndarray`` checks exactly that
    # origin, so on numpy >= 2.5 every scalar attribute is rejected with
    # "Attribute '<name>' of type NDArray[numpy.float64] is not a supported
    # serializable type." Spelling the alias' own expansion keeps the origin
    # ``np.ndarray`` on every numpy version.
    return np.ndarray[Any, np.dtype[dtype]]


_TORCH_SCHEMA_TYPE_TO_PLUGIN_ATTR_TYPE = {
    "float": np_scalar_attr_annotation(np.float64),
    "int": np_scalar_attr_annotation(np.int64),
    "bool": np_scalar_attr_annotation(np.bool_),
}


def _torch_dtype_to_trt(dtype: torch.dtype) -> Any:
    """Translate a fake/meta tensor dtype to TensorRT's ``DataType`` enum."""
    import tensorrt as trt
    from torch_tensorrt._enums import dtype as torchtrt_dtype

    try:
        return torchtrt_dtype._from(dtype).to(trt.DataType)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"QDP plugin output uses unsupported torch dtype {dtype}."
        ) from exc


def _trt_dtype_to_torch(dtype: Any) -> torch.dtype:
    """Translate a QDP input descriptor dtype for fake/meta propagation."""
    from torch_tensorrt._enums import dtype as torchtrt_dtype

    try:
        torch_dtype = torchtrt_dtype._from(dtype).to(torch.dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"QDP plugin input uses unsupported TensorRT dtype {dtype}."
        ) from exc
    assert isinstance(torch_dtype, torch.dtype)
    return torch_dtype


def _validate_mutating_schema(schema: Any, plugin_name: str) -> None:
    if (
        mutated_tensor_indices(schema)
        and not returns_none(schema)
        and not all(is_tensor_arg(ret) for ret in schema.returns)
    ):
        raise ValueError(
            f"In-place QDP plugin {plugin_name} must return Tensor(s) or None; "
            "non-Tensor returns are not supported."
        )


def _identifier_from_plugin_name(plugin_name: str) -> str:
    """Return a valid Python identifier fragment for generated plugin functions."""
    return re.sub(r"\W|^(?=\d)", "_", plugin_name)


def _scalar_attr_to_python(value: Any) -> Any:
    """Convert QDP scalar-attribute arrays back to Python scalars."""
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(
                "Expected scalar plugin attribute, got ndarray with shape"
                f" {value.shape}"
            )
        return value.reshape(()).item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def mksym(
    shape_env: ShapeEnv, value: int, source: LocalSource, dynamic_dim: DimDynamic
) -> torch.SymInt:
    return shape_env.create_symintnode(
        shape_env.create_symbol(
            value,
            source=source,
            dynamic_dim=dynamic_dim,
        ),
        hint=value,
        source=source,
    )


def _generate_plugin(plugin_name: str) -> None:
    try:
        import tensorrt.plugin as trtp
    except ImportError as e:
        raise RuntimeError(
            "Unable to import TensorRT plugin. TensorRT version must be 10.7.0 or"
            " higher to support for Triton based TensorRT plugins"
        )

    namespace, name = plugin_name.split("::")

    # retrieve the corresponding torch operation using the passed in string
    torch_op = getattr(getattr(torch.ops, namespace), name)
    default_schema = torch_op.default._schema
    _validate_mutating_schema(default_schema, plugin_name)

    # Aliased output indices, set by the desc func at build time so the
    # runtime impl skips the per-call probe.
    _aliased_out_indices: Optional[frozenset[int]] = None

    # helper function that generates the required signature based on the torch operation
    def generate_signature(
        torch_op: Callable[[Any], Any],
    ) -> Tuple[str, str, str, dict[str, Any], dict[str, Any]]:
        schema = torch_op.default._schema

        arg_list = []

        register_func_annotation = {}
        impl_func_annotation = {}

        for arg in schema.arguments:
            arg_list.append(arg.name)

            # TODO: Torch types need to be converted to python primitive types here
            # Some other types are not handled:
            # - torch._C.ListType.ofT(<type>)
            # - torch._C.TupleType.get()
            # - torch._C.DictType.get(<key_type>, <value_type>)
            # - torch._C.OptionalType.ofT(<type>)
            # - torch._C.DeviceObjType.get()
            # - torch._C.FunctionType.get()
            # - torch._C.ClassType

            if arg.type.isSubtypeOf(torch._C.TensorType.get()):
                register_func_annotation[arg.name] = trtp.TensorDesc
                impl_func_annotation[arg.name] = trtp.Tensor
            elif arg.type.isSubtypeOf(torch._C.FloatType.get()):
                register_func_annotation[arg.name] = (
                    _TORCH_SCHEMA_TYPE_TO_PLUGIN_ATTR_TYPE["float"]
                )
                impl_func_annotation[arg.name] = register_func_annotation[arg.name]
            elif arg.type.isSubtypeOf(torch._C.IntType.get()):
                register_func_annotation[arg.name] = (
                    _TORCH_SCHEMA_TYPE_TO_PLUGIN_ATTR_TYPE["int"]
                )
                impl_func_annotation[arg.name] = register_func_annotation[arg.name]
            elif arg.type.isSubtypeOf(torch._C.BoolType.get()):
                register_func_annotation[arg.name] = (
                    _TORCH_SCHEMA_TYPE_TO_PLUGIN_ATTR_TYPE["bool"]
                )
                impl_func_annotation[arg.name] = register_func_annotation[arg.name]
            elif arg.type.isSubtypeOf(torch._C.StringType.get()):
                register_func_annotation[arg.name] = str
                impl_func_annotation[arg.name] = str
            else:
                raise ValueError("arg type is not handled")

        input_signature = ", ".join(arg_list)

        plugin_signature = f"def add_plugin_desc({input_signature}):"

        plugin_impl_arg_list = arg_list
        plugin_impl_arg_list.append("outputs")
        plugin_impl_arg_list.append("stream")
        plugin_impl_input = ", ".join(plugin_impl_arg_list)
        plugin_impl_signature = f"def add_plugin_impl({plugin_impl_input}):"

        # trtp validates these annotations by calling ``typing.get_args`` and
        # then ``issubclass`` on each element. Variadic ``Tuple[X, ...]`` would
        # surface ``Ellipsis`` (not a class) and raise. Build an exact-arity
        # tuple instead, one TensorDesc/Tensor per schema return.
        num_outputs = plugin_output_count(schema)
        register_func_annotation["return"] = Tuple[(trtp.TensorDesc,) * num_outputs]
        impl_func_annotation["outputs"] = Tuple[(trtp.Tensor,) * num_outputs]
        impl_func_annotation["stream"] = int

        return (
            input_signature,
            plugin_signature,
            plugin_impl_signature,
            register_func_annotation,
            impl_func_annotation,
        )

    # Use the helper function to get the required signatures
    (
        input_signature,
        plugin_signature,
        plugin_impl_signature,
        register_func_annotation,
        impl_func_annotation,
    ) = generate_signature(torch_op)

    def _generic_plugin_desc(*args: Any, **kwargs: Any) -> Tuple[trtp.TensorDesc, ...]:
        nonlocal _aliased_out_indices
        shape_env = ShapeEnv()
        syms_args = []
        tensor_args = [elem for elem in args if isinstance(elem, trtp.TensorDesc)]
        non_tensor_args = [
            _scalar_attr_to_python(elem)
            for elem in args
            if not isinstance(elem, trtp.TensorDesc)
        ]
        torch_kwargs = {k: _scalar_attr_to_python(v) for k, v in kwargs.items()}

        for tensor_arg in tensor_args:
            sample = {f"{i}": 5 for i in range(tensor_arg.ndim)}
            syms_arg = [
                mksym(shape_env, v, LocalSource(k), DimDynamic.DYNAMIC)
                for k, v in sample.items()
            ]
            syms_args.append(syms_arg)

        with FakeTensorMode(shape_env=shape_env):
            fake_args = []
            for tensor_arg, syms_arg in zip(tensor_args, syms_args):
                # Meta functions commonly derive output dtype with
                # ``empty_like``. Model the QDP descriptor's actual dtype
                # on CUDA, where the QDP kernel executes.
                fake_arg = torch.empty(
                    syms_arg,
                    dtype=_trt_dtype_to_torch(tensor_arg.dtype),
                    device="cuda",
                )
                fake_args.append(fake_arg)

            output = torch_op(*fake_args, *non_tensor_args, **torch_kwargs)

        outputs_list = plugin_outputs(torch_op.default, output, fake_args)

        alias_map = detect_and_validate_output_aliases(
            torch_op.default, outputs_list, fake_args
        )
        _aliased_out_indices = frozenset(alias_map)

        input_node_expr = list(
            itertools.chain.from_iterable(
                [sym.node.expr for sym in syms_arg] for syms_arg in syms_args
            )
        )
        # TODO(upstream-torch): torch's ShapeEnv.create_symbol(source=...)
        # produces sympy.Symbol names derived from the source (e.g. ``L['0']``
        # for ``LocalSource('0')``), which are not valid Python identifiers.
        # ``sympy.lambdify`` pastes arg names verbatim into the generated
        # ``def`` body, so without this substitution we'd emit
        # ``lambda L['0']: ...`` — a SyntaxError. Renaming to ``_a0, _a1, ...``
        # before lambdifying sidesteps the issue.
        clean_args = [sympy.Symbol(f"_a{j}") for j in range(len(input_node_expr))]
        subs_map = dict(zip(input_node_expr, clean_args))

        input_shape_expr = list(
            itertools.chain.from_iterable(arg.shape_expr for arg in tensor_args)
        )

        out_descs = []
        for out_idx, fake_out in enumerate(outputs_list):
            if out_idx in alias_map:
                # Aliased output: shares the mutated input's buffer/shape/dtype.
                # TRT limitation (ALIASED_PLUGIN_IO_10_03): a defensive copy
                # breaks aliasing when a multi-output plugin's aliased output
                # feeds another layer; single-output plugins work end-to-end.
                out_descs.append(tensor_args[alias_map[out_idx]].aliased())
                continue

            shape_calc_fns: list[Any] = [None] * fake_out.ndim
            for i in range(fake_out.ndim):
                out_dim = fake_out.shape[i]
                if hasattr(out_dim, "node"):
                    if out_dim.node.expr is None:
                        raise ValueError(
                            f"output[{out_idx}].shape[{i}].node.expr cannot be None"
                        )
                    out_expr = out_dim.node.expr.subs(subs_map)
                else:
                    out_expr = sympy.Integer(int(out_dim))
                shape_calc_fns[i] = lambdify(
                    tuple(clean_args), out_expr, [_SHAPE_EXPR_FUNCTIONS, "math"]
                )

            # ``TensorDesc.like()`` keeps the input rank, which is wrong for
            # shape-changing ops such as reductions. Use the meta output rank
            # and dtype; inheriting input 0's dtype would make TensorRT bind an
            # incorrectly sized output buffer for mixed-dtype kernels.
            out_desc = tensor_args[0].like()
            out_desc.dtype = _torch_dtype_to_trt(fake_out.dtype)
            new_shape_expr = trtp.ShapeExprs(fake_out.ndim)
            for i in range(fake_out.ndim):
                new_shape_expr[i] = shape_calc_fns[i](*input_shape_expr)
            out_desc.shape_expr = new_shape_expr
            out_descs.append(out_desc)

        return tuple(out_descs)

    plugin_name_fragment = _identifier_from_plugin_name(plugin_name)
    desc_func_name = f"add_plugin_desc_{plugin_name_fragment}"
    impl_func_name = f"add_plugin_impl_{plugin_name_fragment}"
    plugin_signature = plugin_signature.replace("add_plugin_desc", desc_func_name, 1)
    plugin_impl_signature = plugin_impl_signature.replace(
        "add_plugin_impl", impl_func_name, 1
    )

    codegen_plugin = f"""
{plugin_signature}
    return _generic_plugin_desc({input_signature})
    """

    plugin_code = compile(codegen_plugin, "<string>", "exec")

    # Keep each generated descriptor bound to its own closure. A shared module
    # global lets later plugin registrations overwrite earlier descriptors.
    plugin_desc_globals = {**globals(), "_generic_plugin_desc": _generic_plugin_desc}

    plugin = FunctionType(
        plugin_code.co_consts[0],
        plugin_desc_globals,
        desc_func_name,
    )
    plugin.__qualname__ = desc_func_name

    # Function annotation is required for dynamic function to work in TensorRT.Plugin
    plugin.__annotations__ = register_func_annotation

    trtp.register(plugin_name)(plugin)

    def _generic_plugin_impl(
        outputs: Tuple[trtp.Tensor], stream: int, *args: Any, **kwargs: Any
    ) -> None:
        tensor_args = [elem for elem in args if isinstance(elem, trtp.Tensor)]
        non_tensor_args = [elem for elem in args if not isinstance(elem, trtp.Tensor)]
        non_tensor_args = [_scalar_attr_to_python(v) for v in non_tensor_args]
        torch_kwargs = {k: _scalar_attr_to_python(v) for k, v in kwargs.items()}
        in_tensors = [torch.as_tensor(i, device="cuda") for i in tensor_args]

        dest_tensors = [torch.as_tensor(o, device="cuda") for o in outputs]

        # Aliased outputs share storage with the input the eager op already
        # mutated — copying would no-op or clobber the in-place result.
        aliased_outputs = _aliased_out_indices
        if aliased_outputs is None:
            aliased_outputs = frozenset(
                i for i, o in enumerate(outputs) if o.get_aliased() is not None
            )

        stream = torch.cuda.ExternalStream(stream)
        with torch.cuda.stream(stream):
            out_tensors = torch_op(*in_tensors, *non_tensor_args, **torch_kwargs)
            if returns_none(default_schema):
                # The op already wrote to the input/output buffers. Synthetic
                # alias outputs represent that side effect, not PyTorch returns.
                return
            if isinstance(out_tensors, torch.Tensor):
                out_tensors = (out_tensors,)
            for i, (d, o) in enumerate(zip(dest_tensors, out_tensors)):
                if i in aliased_outputs:
                    continue
                d.copy_(o)

    plugin_impl_func = f"""
{plugin_impl_signature}
    _generic_plugin_impl(outputs, stream, {input_signature})
    """

    plugin_impl_code = compile(plugin_impl_func, "<string>", "exec")

    # Use a per-plugin globals dict so each plugin gets its own isolated
    # _generic_plugin_impl binding. Writing to the shared module globals()
    # causes cross-plugin contamination when multiple plugins are registered
    # in the same process.
    plugin_globals = {**globals(), "_generic_plugin_impl": _generic_plugin_impl}

    plugin_impl = FunctionType(
        plugin_impl_code.co_consts[0], plugin_globals, impl_func_name
    )
    plugin_impl.__qualname__ = impl_func_name

    plugin_impl.__annotations__ = impl_func_annotation

    trtp.impl(plugin_name)(plugin_impl)


@needs_qdp_plugin  # type: ignore
def generate_plugin(plugin_name: str) -> None:
    """
    Generate the Plugin using external kernels and TensorRT Quick Deployable Plugin APIs.

    Args:
        plugin_name: the plugin name that is used to generate the plugin automatically.
            There should be existing kernels and pytorch custom operation for this plugin name.

            For a mutating custom op, its fake kernel must return each mutated input
            by object identity so the generated plugin can declare aliased I/O. The
            real kernel must continue to follow PyTorch's custom-op contract and
            return non-aliasing tensors. Operators returning ``None`` get synthetic
            aliased outputs for each mutated tensor, without changing their
            PyTorch return value.
    """
    _generate_plugin(plugin_name)
