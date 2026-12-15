# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import collections.abc
import contextlib
import gc
import importlib
import inspect
import keyword
import logging
import operator
import os
import platform
import warnings
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import torch
import torch.utils._pytree as pytree
from torch.export import ExportedProgram
from torch.fx.graph import _PyTreeCodeGen, _PyTreeInfo
from torch_tensorrt._enums import dtype
from torch_tensorrt._features import ENABLED_FEATURES, needs_cross_compile
from torch_tensorrt._Input import Input
from torch_tensorrt._utils import executorch_install_command
from torch_tensorrt.dynamo.runtime._CudaGraphsTorchTensorRTModule import (
    CudaGraphsTorchTensorRTModule,
)

if ENABLED_FEATURES.dynamo_frontend:
    from torch_tensorrt.dynamo._compiler import compile as dynamo_compile
    from torch_tensorrt.dynamo._compiler import (
        convert_exported_program_to_serialized_trt_engine as dynamo_convert_exported_program_to_serialized_trt_engine,
    )
    from torch_tensorrt.dynamo._compiler import (
        cross_compile_for_windows as dynamo_cross_compile_for_windows,
    )
    from torch_tensorrt.dynamo._compiler import (
        load_cross_compiled_exported_program as dynamo_load_cross_compiled_exported_program,
    )
    from torch_tensorrt.dynamo._compiler import (
        save_cross_compiled_exported_program as dynamo_save_cross_compiled_exported_program,
    )
    from torch_tensorrt.dynamo._compiler import (
        validate_compiler_kwargs,
    )
    from torch_tensorrt.dynamo._defaults import default_device
    from torch_tensorrt.dynamo._tracer import (
        build_dim_registry,
        get_dynamic_shapes_args,
        get_dynamic_shapes_kwargs,
    )
    from torch_tensorrt.dynamo._tracer import trace as dynamo_trace
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule
    from torch_tensorrt.dynamo.runtime._offloaded_engines import (
        offload_engines_for_save,
        offload_engines_to_disk,
        prepare_engine_offload_dir,
    )
    from torch_tensorrt.dynamo.utils import get_torch_inputs

logger = logging.getLogger(__name__)

__all__ = [
    "compile",
    "compile_and_save",
    "cross_compile_for_windows",
    "load_cross_compiled_exported_program",
    "convert_method_to_trt_engine",
    "save",
    "load",
]


def _reject_enabled_precisions_for_dynamo(
    enabled_precisions: Optional[Set[Union[torch.dtype, dtype]]],
) -> None:
    if enabled_precisions is not None:
        raise TypeError(
            "`enabled_precisions` has been removed from Dynamo compilation. "
            "Dynamo compilation is strongly typed and uses the "
            "precisions in the model. Use the autocast options to change model "
            "precision."
        )


def _prepare_dynamo_compiler_kwargs(
    kwargs: Dict[str, Any],
    compiler: Callable[..., Any],
    *,
    strip_strict: bool,
) -> Dict[str, Any]:
    compiler_kwargs = (
        {k: v for k, v in kwargs.items() if k != "strict"} if strip_strict else kwargs
    )
    validate_compiler_kwargs(compiler_kwargs, compiler)
    return compiler_kwargs


def _has_executorch_exir() -> bool:
    try:
        return importlib.util.find_spec("executorch.exir") is not None
    except ModuleNotFoundError:
        return False


class _IRType(Enum):
    """Enum to determine the type of IR selected for model compilation"""

    dynamo = 2
    torch_compile = 3
    exported_program = 4


class _ModuleType(Enum):
    """Enum to determine the type of model provided as input"""

    nn = 0
    fx = 2
    ep = 3


def _trace_with_regions(
    module: torch.nn.Module,
    arg_inputs: Any,
    kwarg_inputs: Any,
    options: dict[str, Any],
) -> tuple[torch.export.ExportedProgram, Any]:
    """Trace a model for the Dynamo frontend, recording what its regions need.

    Returns the program and the ``regions`` rules of ``options`` matched
    against the model, which knows subclasses and every name of a shared module.
    """
    from torch_tensorrt.dynamo.region_compilation import (
        resolve_rules,
        validate_model_mode,
    )

    rules = options.get("regions")
    trace_options = {key: value for key, value in options.items() if key != "regions"}
    if rules:
        validate_model_mode(module)
        rules, replaced = resolve_rules(module, rules)
        # Rules select modules in the program as torch.export records it.
        trace_options["undecomposed"] = True
        # A rule that replaces a module call binds its tensors by call order.
        trace_options["preserve_module_call_signature"] = replaced
    exp_program = dynamo_trace(
        module, arg_inputs, kwarg_inputs=kwarg_inputs, **trace_options
    )
    return exp_program, rules


def _parse_module_type(module: Any) -> _ModuleType:
    if isinstance(module, torch.fx.GraphModule):
        return _ModuleType.fx
    elif isinstance(module, ExportedProgram):
        return _ModuleType.ep
    elif isinstance(module, torch.nn.Module):
        return _ModuleType.nn
    else:
        raise RuntimeError("Module is an unknown format")


def _get_target_fe(module_type: _ModuleType, ir: str) -> _IRType:
    module_is_traceable = any(
        module_type == t for t in [_ModuleType.nn, _ModuleType.fx]
    )
    module_is_exportable = module_type == _ModuleType.ep

    ir_targets_dynamo = ir == "dynamo"
    ir_targets_torch_compile = ir == "torch_compile"

    if ir in {"ts", "torchscript"}:
        raise ValueError(
            "TorchScript support has been removed. Use ir='dynamo' instead."
        )
    if ir == "fx":
        raise ValueError(
            "FX frontend support has been removed. Use ir='dynamo' instead."
        )
    if (module_is_traceable or module_is_exportable) and ir_targets_dynamo:
        if ENABLED_FEATURES.dynamo_frontend:
            return _IRType.dynamo
        else:
            raise ValueError(
                "Requested using the Dynamo frontend but the Dynamo frontend is not available in this build of Torch-TensorRT"
            )
    elif module_is_traceable and ir_targets_torch_compile:
        if ENABLED_FEATURES.dynamo_frontend:
            return _IRType.torch_compile
        else:
            raise ValueError(
                "Requested using the Torch-TensorRT torch.compile backend but the Torch-TensorRT torch.compile backend is not available in this build of Torch-TensorRT"
            )
    else:
        if ir == "default":
            # Options are listed in order of preference
            if ENABLED_FEATURES.dynamo_frontend and module_is_traceable:
                logger.info("ir was set to default, using dynamo frontend")
                return _IRType.dynamo
            elif ENABLED_FEATURES.dynamo_frontend and module_is_exportable:
                logger.info("ir was set to default, using dynamo frontend")
                return _IRType.dynamo
            else:
                raise ValueError(
                    f"Module was provided in an unsupported format\nInstalled frontends:\n\tDynamo - {ENABLED_FEATURES.dynamo_frontend}"
                )
        else:
            raise ValueError("Unknown ir was requested")


def compile(
    module: Any,
    ir: str = "default",
    inputs: Optional[Sequence[Input | torch.Tensor]] = None,
    arg_inputs: Optional[Sequence[Sequence[Any]]] = None,
    kwarg_inputs: Optional[Dict[str, Any]] = None,
    enabled_precisions: Optional[Set[Union[torch.dtype, dtype]]] = None,
    **kwargs: Any,
) -> torch.nn.Module | torch.fx.GraphModule | Callable[..., Any]:
    """Compile a PyTorch module for NVIDIA GPUs using TensorRT

    Takes a existing PyTorch module and a set of settings to configure the compiler
    and using the path specified in ``ir`` lower and compile the module to TensorRT
    returning a PyTorch Module back

    Converts specifically the forward method of a Module

    Arguments:
        module (Union[torch.nn.Module, torch.fx.GraphModule, torch.export.ExportedProgram]): Source module

    Keyword Arguments:
        inputs (List[Union(torch_tensorrt.Input, torch.Tensor)]): **Required** List of specifications of input shape, dtype and memory layout for inputs to the module. This argument is required. Input Sizes can be specified as torch sizes, tuples or lists. dtypes can be specified using
            torch datatypes or torch_tensorrt datatypes and you can use either torch devices or the torch_tensorrt device type enum
            to select device type. ::

                inputs=[
                    torch_tensorrt.Input((1, 3, 224, 224)), # Static NCHW input shape for input #1
                    torch_tensorrt.Input(
                        min_shape=(1, 224, 224, 3),
                        opt_shape=(1, 512, 512, 3),
                        max_shape=(1, 1024, 1024, 3),
                        dtype=torch.int32
                        format=torch.channel_last
                    ), # Dynamic input shape for input #2
                    torch.randn((1, 3, 224, 244)) # Use an example tensor and let torch_tensorrt infer settings
                ]
        arg_inputs (Tuple[Any, ...]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (dict[Any, ...]): Optional, kwarg inputs to the module forward function.
        enabled_precisions (Optional[Set[Union[torch.dtype, torch_tensorrt.dtype]]]): Removed option. Dynamo and ``torch_compile`` reject this option; express precision in the model or use the Dynamo autocast options instead.
        ir (str): The requested strategy to compile. (Options: default - Let Torch-TensorRT decide, dynamo - torch.export, torch_compile - torch.compile)
        regions (Mapping): With ``ir="dynamo"`` or ``ir="torch_compile"``, rules that place whole submodules in regions without editing their source, such as ``{"encoder.layers.*.mlp": torch_tensorrt.region.ExecuteInTorch()}``. See ``torch_tensorrt.dynamo.compile``.
        **kwargs: Additional settings for the specific requested strategy (See submodules for more info)

    Returns:
        torch.nn.Module: Compiled Module, when run it will execute via TensorRT
    """

    module_type = _parse_module_type(module)
    target_ir = _get_target_fe(module_type, ir)
    if target_ir == _IRType.dynamo:
        _reject_enabled_precisions_for_dynamo(enabled_precisions)
        compiler_kwargs = _prepare_dynamo_compiler_kwargs(
            kwargs,
            dynamo_compile,
            strip_strict=module_type != _ModuleType.ep,
        )

        # Prepare torch and torchtrt inputs
        if arg_inputs is None and inputs is None and not kwarg_inputs:
            raise AssertionError("'arg_inputs' and 'inputs' should not both be None.")

        elif arg_inputs is not None and inputs is not None:
            raise AssertionError(
                "'arg_inputs' and 'inputs' should not be used at the same time."
            )
        if inputs is not None:
            arg_inputs = inputs

        if kwarg_inputs is None:
            kwarg_inputs = {}

        from torch_tensorrt.dynamo.utils import prepare_inputs

        if arg_inputs is None:
            arg_inputs = []
        elif not isinstance(arg_inputs, collections.abc.Sequence):
            arg_inputs = [arg_inputs]

        torchtrt_arg_inputs = prepare_inputs(
            arg_inputs, disable_memory_format_check=True
        )
        torchtrt_kwarg_inputs = prepare_inputs(
            kwarg_inputs, disable_memory_format_check=True
        )

        from torch_tensorrt.dynamo.region_compilation import TRACED_MODEL

        if module_type == _ModuleType.ep:
            exp_program = module
        else:
            exp_program, rules = _trace_with_regions(
                module, torchtrt_arg_inputs, torchtrt_kwarg_inputs, kwargs
            )
            if rules:
                compiler_kwargs = {**compiler_kwargs, "regions": rules}
        # Regions require eval mode, which the model says better than its trace.
        token = TRACED_MODEL.set(None if module_type == _ModuleType.ep else module)
        try:
            trt_graph_module = dynamo_compile(
                exp_program,
                arg_inputs=torchtrt_arg_inputs,
                **compiler_kwargs,
            )
        finally:
            TRACED_MODEL.reset(token)
        return trt_graph_module
    elif target_ir == _IRType.torch_compile:
        _reject_enabled_precisions_for_dynamo(enabled_precisions)
        return torch_compile(module, **kwargs)
    else:
        raise RuntimeError("Module is an unknown format or the ir requested is unknown")


@needs_cross_compile  # type: ignore[misc]
def cross_compile_for_windows(
    module: torch.nn.Module,
    file_path: str,
    inputs: Optional[Sequence[Input | torch.Tensor]] = None,
    arg_inputs: Optional[Sequence[Sequence[Any]]] = None,
    kwarg_inputs: Optional[dict[Any, Any]] = None,
    enabled_precisions: Optional[Set[Union[torch.dtype, dtype]]] = None,
    **kwargs: Any,
) -> None:
    """Compile a PyTorch module using TensorRT in Linux for Inference in Windows

    Takes an existing PyTorch module and a set of settings to configure the compiler
    and it will convert methods to AOT graphs which call equivalent TensorRT serialized
    engine info into the disk in the specified file_path user provided.
    It will then allow user to load the deserialized model from the disk in Windows.
    Note: the model cross compiled for windows in Linux environmen can only be loaded
    in Windows.

    Argument:
        module (torch.nn.Module): Source module
        file_path (str): the file path to store the serialized module into the disk

    Keyword Arguments:
        inputs (List[Union(torch_tensorrt.Input, torch.Tensor)]): **Required** List of specifications of input shape, dtype and memory layout for inputs to the module. This argument is required. Input Sizes can be specified as torch sizes, tuples or lists. dtypes can be specified using
            torch datatypes or torch_tensorrt datatypes and you can use either torch devices or the torch_tensorrt device type enum
            to select device type. ::

                inputs=[
                    torch_tensorrt.Input((1, 3, 224, 224)), # Static NCHW input shape for input #1
                    torch_tensorrt.Input(
                        min_shape=(1, 224, 224, 3),
                        opt_shape=(1, 512, 512, 3),
                        max_shape=(1, 1024, 1024, 3),
                        dtype=torch.int32
                        format=torch.channel_last
                    ), # Dynamic input shape for input #2
                    torch.randn((1, 3, 224, 244)) # Use an example tensor and let torch_tensorrt infer settings
                ]
        arg_inputs (Tuple[Any, ...]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (dict[Any, ...]): Optional, kwarg inputs to the module forward function.
        enabled_precisions (Optional[Set[Union[torch.dtype, torch_tensorrt.dtype]]]): Removed from the Dynamo frontend used by cross-compilation. Passing this option raises ``TypeError``; express precision in the model or use the Dynamo autocast options instead.
        **kwargs: Additional settings for the specific requested strategy (See submodules for more info)

    """

    _reject_enabled_precisions_for_dynamo(enabled_precisions)
    compiler_kwargs = _prepare_dynamo_compiler_kwargs(
        kwargs,
        dynamo_cross_compile_for_windows,
        strip_strict=True,
    )

    if platform.system() != "Linux" or platform.architecture()[0] != "64bit":
        raise RuntimeError(
            f"Cross compile for windows is only supported on x86-64 Linux architecture, current platform: {platform.system()=}, {platform.architecture()[0]=}"
        )

    if not file_path:
        raise ValueError("File path cannot be empty. Please provide a valid file path")

    # Prepare torch and torchtrt inputs
    if arg_inputs is None and inputs is None:
        raise AssertionError("'arg_inputs' and 'inputs' should not both be None.")

    elif arg_inputs is not None and inputs is not None:
        raise AssertionError(
            "'arg_inputs' and 'inputs' should not be used at the same time."
        )

    arg_inputs = inputs if inputs is not None else arg_inputs

    if kwarg_inputs is None:
        kwarg_inputs = {}

    from torch_tensorrt.dynamo.utils import prepare_inputs

    if not isinstance(arg_inputs, collections.abc.Sequence):
        arg_inputs = [arg_inputs]  # type: ignore

    # Export the module
    torchtrt_arg_inputs = prepare_inputs(arg_inputs, disable_memory_format_check=True)
    torchtrt_kwarg_inputs = prepare_inputs(
        kwarg_inputs, disable_memory_format_check=True
    )

    # The compile call below rejects scopes that the trace records.
    exp_program = dynamo_trace(
        module, torchtrt_arg_inputs, kwarg_inputs=torchtrt_kwarg_inputs, **kwargs
    )
    logger.debug("successfully exported the module")

    # Compile and save the module
    trt_gm = dynamo_cross_compile_for_windows(
        exp_program,
        arg_inputs=torchtrt_arg_inputs,
        **compiler_kwargs,
    )

    dynamo_save_cross_compiled_exported_program(trt_gm, file_path)
    logger.debug("successfully compiled and saved the module for windows")


def torch_compile(module: torch.nn.Module, **kwargs: Any) -> Any:
    """
    Returns a boxed model which is the output of torch.compile.
    This does not compile the model to TRT. Execute this model on
    sample inputs to compile the model to TRT.
    """
    from torch_tensorrt.dynamo.backend import torch_tensorrt_backend

    if kwargs.get("regions"):
        from torch_tensorrt.dynamo.region_compilation import (
            bind_rules,
            validate_model_mode,
        )

        # torch.compile traces at the first call: match the rules against the
        # model now, so that a rule that selects nothing is reported here.
        validate_model_mode(module)
        kwargs["regions"] = bind_rules(module, kwargs["regions"])

    # TODO: Remove dynamic=False when SymInt Dynamic shape support is ready
    boxed_fn = torch.compile(
        module, backend=torch_tensorrt_backend, dynamic=False, options={**kwargs}
    )

    return boxed_fn


def convert_method_to_trt_engine(
    module: Any,
    method_name: str = "forward",
    inputs: Optional[Sequence[Input | torch.Tensor]] = None,
    arg_inputs: Optional[Sequence[Sequence[Any]]] = None,
    kwarg_inputs: Optional[dict[Any, Any]] = None,
    ir: str = "default",
    enabled_precisions: Optional[Set[Union[torch.dtype, dtype]]] = None,
    **kwargs: Any,
) -> bytes:
    """Convert a PyTorch module to a serialized TensorRT engine

    Converts the forward method of a module to a serialized TensorRT engine.

    Arguments:
        module (Union[torch.nn.Module, torch.fx.GraphModule, torch.export.ExportedProgram]): Source module

    Keyword Arguments:
        inputs (List[Union(torch_tensorrt.Input, torch.Tensor)]): **Required** List of specifications of input shape, dtype and memory layout for inputs to the module. This argument is required. Input Sizes can be specified as torch sizes, tuples or lists. dtypes can be specified using
            torch datatypes or torch_tensorrt datatypes and you can use either torch devices or the torch_tensorrt device type enum
            to select device type. ::

                input=[
                    torch_tensorrt.Input((1, 3, 224, 224)), # Static NCHW input shape for input #1
                    torch_tensorrt.Input(
                        min_shape=(1, 224, 224, 3),
                        opt_shape=(1, 512, 512, 3),
                        max_shape=(1, 1024, 1024, 3),
                        dtype=torch.int32
                        format=torch.channel_last
                    ), # Dynamic input shape for input #2
                    torch.randn((1, 3, 224, 244)) # Use an example tensor and let torch_tensorrt infer settings
                ]

        arg_inputs (Tuple[Any, ...]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (dict[Any, ...]): Optional, kwarg inputs to the module forward function.
        enabled_precisions (Optional[Set[Union[torch.dtype, torch_tensorrt.dtype]]]): Removed option. The Dynamo path rejects this option; express precision in the model or use the Dynamo autocast options instead.
        ir (str): The requested strategy to compile. (Options: default - Let Torch-TensorRT decide, dynamo - torch.export, torch_compile - torch.compile)
        **kwargs: Additional settings for the specific requested strategy (See submodules for more info)
    Returns:
        bytes: Serialized TensorRT engine, can either be saved to a file or deserialized via TensorRT APIs
    """
    if arg_inputs is None and inputs is None:
        raise AssertionError("'arg_inputs' and 'inputs' should not both be None.")

    elif arg_inputs is not None and inputs is not None:
        raise AssertionError(
            "'arg_inputs' and 'inputs' should not be used at the same time."
        )
    arg_inputs = inputs if inputs is not None else arg_inputs

    module_type = _parse_module_type(module)
    target_ir = _get_target_fe(module_type, ir)
    if method_name != "forward":
        raise ValueError(
            "Only method_name='forward' is supported by the Dynamo frontend."
        )
    if target_ir == _IRType.dynamo:
        _reject_enabled_precisions_for_dynamo(enabled_precisions)
        compiler_kwargs = _prepare_dynamo_compiler_kwargs(
            kwargs,
            dynamo_convert_exported_program_to_serialized_trt_engine,
            strip_strict=True,
        )

        # Prepare torch and torchtrt inputs
        if kwarg_inputs is None:
            kwarg_inputs = {}

        from torch_tensorrt.dynamo.utils import prepare_inputs

        normalized_arg_inputs: Sequence[Any]
        if isinstance(arg_inputs, collections.abc.Sequence):
            normalized_arg_inputs = arg_inputs
        else:
            normalized_arg_inputs = [arg_inputs]

        # Export the module
        torchtrt_arg_inputs = prepare_inputs(
            normalized_arg_inputs, disable_memory_format_check=True
        )
        torchtrt_kwarg_inputs = prepare_inputs(
            kwarg_inputs, disable_memory_format_check=True
        )

        # The conversion call below rejects scopes that the trace records.
        exp_program = dynamo_trace(
            module, torchtrt_arg_inputs, kwarg_inputs=torchtrt_kwarg_inputs, **kwargs
        )

        return cast(
            bytes,
            dynamo_convert_exported_program_to_serialized_trt_engine(
                exp_program,
                arg_inputs=tuple(normalized_arg_inputs),
                kwarg_inputs=torchtrt_kwarg_inputs,
                **compiler_kwargs,
            ),
        )
    elif target_ir == _IRType.torch_compile:
        raise RuntimeError(
            "convert_method_to_trt_engine call is not supported for ir=torch_compile"
        )
    else:
        raise RuntimeError("Module is an unknown format or the ir requested is unknown")


def load_cross_compiled_exported_program(file_path: str = "") -> Any:
    """
    Load an ExportedProgram file in Windows which was previously cross compiled in Linux

    Arguments:
        file_path (str): Path to file on the disk

    Raises:
        ValueError: If the api is not called in windows or there is no file or the file is not a valid ExportedProgram file
    """
    return dynamo_load_cross_compiled_exported_program(file_path)


def load(
    file_path: str = "",
    extra_files: Optional[dict[str, Any]] = None,
    *,
    format: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """
    Load an ExportedProgram or ExecuTorch program.

    Arguments:
        file_path (str): Path to file on the disk
        extra_files (dict[str, Any]): Extra files to load with the model
        format (Optional[str]): None loads an ExportedProgram file.
            The deprecated ``"executorch"`` option loads a ``.pte`` program.

    Example:
    # Load with extra files.
        extra_files = {"foo.txt": ""}  # values will be replaced with serialized data
        ep = torch.export.load("exported_program.pt2", extra_files=extra_files)
        print(extra_files["foo.txt"])

    Raises:
        ImportError: If ExecuTorch format is requested without its runtime dependencies
        ValueError: If the format is unsupported or the ExportedProgram loader rejects the file

    Note:
        ``format="executorch"`` preserves the legacy ``method_names`` property,
        ``run(inputs, method="forward")``, and ``forward(*inputs)`` interface.
        CUDA inputs are copied to CPU. As before, ``extra_files`` and additional
        kwargs are ignored for this format; external ``.ptd`` files are not supported.
        This compatibility path will remain for at least six months after the
        deprecation first ships. New code should import the TensorRT delegate and
        use ExecuTorch's own runtime API directly::

            from pathlib import Path

            import torch_tensorrt_executorch_runtime  # noqa: F401
            from executorch.runtime import Runtime

            program = Runtime.get().load_program(Path("model.pte"))
            forward = program.load_method("forward")
            outputs = forward.execute((tensor,))
    """

    if format == "executorch":
        warnings.warn(
            "torch_tensorrt.load(format='executorch') is deprecated and will remain "
            "supported for at least six months after this deprecation first ships. "
            "Import torch_tensorrt_executorch_runtime to register the TensorRT delegate, "
            "then load it with executorch.runtime.Runtime.get().load_program(path) and run it "
            "with program.load_method('forward').execute(inputs).",
            DeprecationWarning,
            stacklevel=2,
        )
        from torch_tensorrt._executorch_compat import load as load_executorch

        return load_executorch(file_path)
    if format is not None:
        raise ValueError(
            f"Unsupported format {format!r}; expected None or 'executorch'"
        )

    # Ensure Python TRT engine ops are registered so torch.export.load can
    # resolve tensorrt::execute_engine when the C++ runtime is absent.
    if not ENABLED_FEATURES.torch_tensorrt_runtime:
        import torch_tensorrt.dynamo.runtime._TRTEngine  # noqa: F401

    try:
        logger.debug(f"Loading the provided file {file_path} using torch.export.load()")
        exp_program = function_overload_with_kwargs(
            torch.export.load,
            file_path,
            extra_files=extra_files,
            **kwargs,
        )
        return exp_program

    except Exception as e:
        raise ValueError(
            f"The file {file_path} doesn't correspond to a valid ExportedProgram. "
            "TorchScript loading is no longer supported."
        ) from e


def _engine_module_as_graph_module(
    module: "TorchTensorRTModule",
) -> torch.fx.GraphModule:
    """Wrap one engine module in a GraphModule shaped like the one partitioning returns, which gives
    back the model's output structure."""
    names = list(module.input_binding_names)
    # FX writes placeholder names into the Python source of forward(), so a binding name such as
    # "input.1" would not compile, and a crafted one would run as code.
    if not all(
        name.isidentifier() and not keyword.iskeyword(name) and name != "self"
        for name in names
    ):
        names = [f"input_{i}" for i in range(len(names))]
    graph = torch.fx.Graph()
    engine_inputs = [graph.placeholder(name) for name in names]
    outputs = graph.call_module("_run_on_acc_0", tuple(engine_inputs))
    out_spec = getattr(module, "_out_spec", None)
    if out_spec is None:
        graph.output(outputs)
    else:
        # The engine returns a single output bare and several as a tuple, so (y,) or a dict would be lost.
        leaves = (
            [outputs]
            if out_spec.num_leaves == 1
            else [
                graph.call_function(operator.getitem, (outputs, index))
                for index in range(out_spec.num_leaves)
            ]
        )
        graph.output(tuple(leaves))
        in_spec = pytree.tree_structure((tuple(names), {}))
        graph._codegen = _PyTreeCodeGen(_PyTreeInfo(names, in_spec, out_spec))
    return torch.fx.GraphModule({"_run_on_acc_0": module}, graph)


def _dims_marked_dynamic(spec: Any) -> Set[int]:
    """The dimensions one input's dynamic_shapes entry marks dynamic. None, an int and
    Dim.STATIC mark a dimension static; static torch_tensorrt.Input objects give empty dicts.
    """
    if isinstance(spec, dict):
        dims = list(spec.items())
    elif isinstance(spec, (list, tuple)):
        dims = list(enumerate(spec))
    else:
        return set()
    return {
        dim
        for dim, size in dims
        if not (
            size is None or isinstance(size, int) or size is torch.export.Dim.STATIC
        )
    }


def _input_spec(dynamic_shapes: Any, index: int, name: str) -> Any:
    """The dynamic_shapes entry of one input, keyed by its name or by its position."""
    if isinstance(dynamic_shapes, dict):
        return dynamic_shapes.get(name)
    if isinstance(dynamic_shapes, (list, tuple)) and index < len(dynamic_shapes):
        return dynamic_shapes[index]
    return None


# The keyword arguments save() consumes only for output_format="executorch",
# including explicit keyword-only parameters, with their defaults. Keep the
# unexpected-keyword error's supported set in sync with the accepted options.
_EXECUTORCH_SAVE_OPTIONS: Dict[str, Any] = {
    "partitioners": None,
    "compile_specs": None,
    "backend_config": None,
    "constant_methods": None,
    "transform_passes": None,
    "compile_config": None,
    "generate_etrecord": False,
    "weight_streaming_budget_per_engine": None,
    "use_cuda_graphs": None,
    "zero_copy_kv": False,
    "external_engine_data": None,
    "engine_offload_dir": None,
}


def save(
    module: Any,
    file_path: str = "",
    *,
    extra_files: Optional[dict[str, str]] = None,
    output_format: Literal[
        "exported_program", "aot_inductor", "executorch"
    ] = "exported_program",
    inputs: Optional[Sequence[torch.Tensor | Input]] = None,
    arg_inputs: Optional[Sequence[torch.Tensor | Input]] = None,
    kwarg_inputs: Optional[Dict[str, Any]] = None,
    retrace: Optional[bool] = None,
    use_legacy_exporter: Optional[bool] = None,
    pickle_protocol: int = 2,
    dynamic_shapes: Optional[Dict[str, Any]] = None,
    use_cuda_graphs: bool | None = None,
    **kwargs: Any,
) -> None:
    """
    Save the model to disk in the specified output format.

    Arguments:
        module (Optional(torch.export.ExportedProgram | torch.fx.GraphModule | TorchTensorRTModule | CudaGraphsTorchTensorRTModule)): Compiled Torch-TensorRT module
        inputs (Union[torch.Tensor, torch_tensorrt.Input]): Torch input tensors or Input specifications
        arg_inputs (Tuple[Union[torch.Tensor, torch_tensorrt.Input], ...]): Same as inputs. Alias for better understanding with kwarg_inputs.
        kwarg_inputs (dict[str, Union[torch.Tensor, torch_tensorrt.Input]]): Optional, kwarg inputs to the module forward function.
        output_format (str): Format to save the model. Options include exported_program | aot_inductor | executorch.
        retrace (Optional[bool]): When the module type is a fx.GraphModule, this option re-exports the graph using torch.export.export(strict=False) to save it.

                Defaults to True, except for ``output_format="executorch"``, where it defaults to False:
                the compiled graph is lowered as it is, so no example inputs are needed.
                A single TensorRT engine module, as ``compile(require_full_compilation=True)``
                returns for a fully supported graph, is always retraced, so it needs example inputs.
                Give ``torch_tensorrt.Input`` ranges or ``dynamic_shapes`` to keep its shape range.

                For TRT-compiled modules with dynamic shapes, both retrace=True and retrace=False are supported:

                - **retrace=True**: Automatically detects symbolic shape metadata in the TRT module and preserves it
                  without retracing. This is the recommended approach as it maintains the exact symbolic shapes
                  from the original compilation.

                - **retrace=False**: Directly serializes the existing graph metadata without any re-export.
                  This is faster but may not be compatible with all torch.export consumers.

                For static shape models, retrace=True performs a standard torch.export.export() call.

        use_legacy_exporter (Optional[bool]): Override the exporter used when serializing a torch.fx.GraphModule.
                By default (None) the choice is made automatically:

                - ``retrace=False`` always uses the legacy exporter (pure graph surgery, no re-execution).
                - ``retrace=True`` with dynamic shapes uses ``torch.export.export`` on the inlined graph,
                  which produces a fully standards-compliant ExportedProgram.

                Set to ``True`` to force the legacy exporter regardless of ``retrace``.
                Set to ``False`` to force ``torch.export.export`` on the inlined graph; this requires
                example inputs and a live CUDA device.

        pickle_protocol (int): The pickle protocol to use to save the model. Default is 2. Increase this to 4 or higher for large models
        dynamic_shapes (Optional[Union[dict[str, Any], tuple[Any, ...]]]): Dynamic shape specifications for re-exporting the model.

                **Method 1: Explicit dynamic_shapes (torch.export style)**

                Provide explicit torch.export.Dim specifications::

                    # For a single input with dynamic batch dimension
                    dyn_batch = torch.export.Dim("batch", min=1, max=32)
                    dynamic_shapes = {"x": {0: dyn_batch}}
                    torch_tensorrt.save(model, "model.ep", arg_inputs=[example_tensor], dynamic_shapes=dynamic_shapes)

                    # For multiple inputs
                    dynamic_shapes = ({"x": {0: dyn_batch}}, {"y": {0: dyn_batch}})

                **Method 2: Inferred from torch_tensorrt.Input**

                Pass torch_tensorrt.Input objects with min/opt/max shapes in arg_inputs/kwarg_inputs,
                and dynamic_shapes will be inferred automatically::

                    inputs = [
                        torch_tensorrt.Input(
                            min_shape=(1, 3, 224, 224),
                            opt_shape=(8, 3, 224, 224),
                            max_shape=(32, 3, 224, 224),
                            name="x"  # Optional: name for better dim naming
                        )
                    ]
                    torch_tensorrt.save(model, "model.ep", arg_inputs=inputs)  # dynamic_shapes inferred!

                **Important Limitations:**

                - Automatic inference creates **separate Dim objects for each input**. If your model requires
                  multiple inputs to share the same dimension (e.g., matching batch sizes), you MUST use
                  Method 1 with explicit shared Dim objects::

                      batch = torch.export.Dim("batch", min=1, max=8)
                      dynamic_shapes = {"x": {0: batch}, "mask": {0: batch}}  # Shared batch dimension

                - Automatic inference is **disabled for mixed Input/Tensor inputs** to avoid spurious
                  equality constraints. Use explicit dynamic_shapes for these cases.

                - If both dynamic_shapes and Input objects are provided, the explicit dynamic_shapes
                  parameter takes precedence.
        use_cuda_graphs (Optional[bool]): Bake CUDA graph replay on (True) or off
                (False) into every TensorRT delegate for ``output_format="executorch"``.
                None leaves the choice unset so the runtime default applies. A load
                option, or a process option set to False, overrides this value.
                Non-booleans are rejected for ExecuTorch;
                other formats ignore non-None values with a warning. Use this keyword,
                not a raw ``CompileSpec("use_cuda_graphs", ...)``.
        kwargs: Additional format-specific kwargs. ``partitioners=``,
                ``compile_specs=``, ``backend_config=``, ``constant_methods=``,
                ``transform_passes=``, ``compile_config=``, ``generate_etrecord=``,
                ``weight_streaming_budget_per_engine=``, ``zero_copy_kv=``,
                ``external_engine_data=`` and ``engine_offload_dir=`` are
                only used with ``output_format="executorch"``; otherwise they are
                ignored with a warning. A ``CompileSpec("target_device", ...)`` in
                ``compile_specs=`` only labels the delegate's inputs and outputs; each
                engine runs on the GPU it was built on.
                ``backend_config=`` takes an ``Optional[ExecutorchBackendConfig]``
                and is forwarded to ``to_executorch(config=...)`` to customize
                ExecuTorch lowering (e.g. memory planning or device placement).
                Its ``MemoryPlanningPass`` is aligned to 256 bytes on a copy, the
                boundary TensorRT needs for every input and output.
                ``partitioners=`` appends caller partitioners after the TensorRT
                partitioner, so ops TensorRT does not take can be routed to another
                delegate, for example a ``CudaPartitioner`` for a coalesced TensorRT +
                CUDA ``.pte``. See :ref:`the ExecuTorch deployment guide
                <executorch_deployment>` for the ``CudaPartitioner`` recipe, its
                export-time requirements (CUDA backend + nvcc), and the external
                ``.ptd`` weight caveats.
                ``constant_methods=``, ``transform_passes=`` and
                ``compile_config=`` are forwarded to
                ``to_edge_transform_and_lower(...)``. When ``compile_config`` is
                omitted it defaults to ``_check_ir_validity=False`` (the TRT engine
                graph fails edge IR validation); a caller-supplied
                ``compile_config`` is forwarded verbatim, so set
                ``_check_ir_validity=False`` on it explicitly when the graph carries
                TRT engines.
                ``generate_etrecord=True`` writes an ETRecord to
                ``<model>_etrecord.bin`` next to the ``.pte`` for use with the
                ExecuTorch Inspector. It does not work for a program with
                TensorRT engines: writing the record raises a ``SerializeError``.
                ``weight_streaming_budget_per_engine=`` takes an ``Optional[int]``
                number of bytes of engine weights that may stay resident in GPU
                memory, with the rest streamed from host memory. It applies to
                **each** TensorRT engine separately, not as a total for the program,
                so a program with N engines can hold up to N times this value
                resident. Requires the engine to have been compiled with
                ``enable_weight_streaming=True``. See
                :func:`torch_tensorrt.executorch.export` for the full description.
                ``zero_copy_kv=`` (default ``False``, single-method only) opts a
                decode method's KV cache into in-place updates: the TensorRT
                engine writes the aliased KV buffer directly instead of receiving
                a staging copy that ExecuTorch copies back afterward. Unlike the
                direct ``executorch.export()`` + ``to_executorch()`` path -- where
                producing zero-copy KV takes two paired calls the caller must not
                forget, and nothing enforces the pairing -- ``save()`` owns both
                steps: it installs the finalization config itself and runs
                :func:`torch_tensorrt.executorch.check_zero_copy_kv` on the
                finalized program before writing the file, so a single
                ``zero_copy_kv=True`` is enough.
                ``external_engine_data=`` (default ``None``) takes a file name without
                the ``.ptd`` extension and
                writes every TensorRT engine to ``<name>.ptd`` next to the ``.pte``
                instead of into it. Pass that file as the program's data file when
                loading. An existing file with that name is replaced, so give each
                program in a directory its own name, for example
                ``external_engine_data="model"`` for ``model.pte``. A program that also
                has a CUDA backend part needs its own directory and
                ``external_engine_data="aoti_cuda_blob"`` instead. See
                :func:`torch_tensorrt.executorch.export`.
                ``engine_offload_dir=`` (default ``None``, Linux only) takes a folder (``~`` is
                expanded), created if missing but not its parents. Each TensorRT engine is written to a file in a
                private ``torch_tensorrt_engines_*`` directory inside it and streamed into the
                program from there. Each engine still passes through host memory once while it
                is written to its file, but with the C++ runtime the save no longer keeps a
                copy of every engine.
                The folder needs room for every engine at once and should be on a disk. The
                folder and every folder above it must belong to you or root, and others must not
                be able to write to them unless they have the sticky bit, as ``/tmp`` does.
                Otherwise the folder is refused, since another user could replace an engine file
                before the save copies it.
                The private directory is removed when the save returns or raises, and the folder and
                its other files stay; a process killed during the save can leave the directory
                behind. With ``None``, each engine is copied in memory.
    """
    if isinstance(module, CudaGraphsTorchTensorRTModule):
        module = module.compiled_module
    engine_dynamic_dims: Dict[int, List[int]] = {}
    if isinstance(module, TorchTensorRTModule):
        # compile(require_full_compilation=True) returns a fully supported graph as one
        # engine module. It keeps no graph to save as it is, so it is retraced.
        if retrace is False:
            raise ValueError(
                "This module is a single TensorRT engine, as compile(require_full_compilation=True) "
                "returns. It has no graph to save without retracing, so leave retrace unset or "
                "pass retrace=True, and give arg_inputs."
            )
        if inputs is None and not arg_inputs and not kwarg_inputs:
            raise ValueError(
                "This module is a single TensorRT engine, as compile(require_full_compilation=True) "
                "returns. save() retraces it, so it needs example inputs: pass arg_inputs as "
                "torch.Tensor or torch_tensorrt.Input objects."
            )
        for index, info in enumerate(
            (module.symbolic_shape_expressions or {}).get("inputs", [])
        ):
            dims = [
                dim
                for dim, size in enumerate(info.get("shape_exprs", []))
                if not isinstance(size, int)
            ]
            if dims:
                engine_dynamic_dims[index] = dims
        module = _engine_module_as_graph_module(module)
        retrace = True
    if retrace is None:
        # Match torch_tensorrt.executorch.export, which lowers a compiled GraphModule as it
        # is, so writing a .pte needs no example inputs.
        retrace = output_format != "executorch"
    # No saved format preserves regions yet.
    if getattr(module, "meta", {}).get("torch_tensorrt_regions"):
        from torch_tensorrt.region import RegionError

        raise RegionError("Saving a model compiled with regions is not supported yet")
    module_type = _parse_module_type(module)
    accepted_formats = {"exported_program", "aot_inductor", "executorch"}
    if arg_inputs is not None and not all(
        isinstance(input, (torch.Tensor, Input)) for input in arg_inputs
    ):
        raise ValueError(
            "Not all inputs provided are torch.Tensor or torch_tensorrt.Input objects. Please provide inputs of a valid type"
        )
    if arg_inputs is not None and inputs is not None:
        raise AssertionError(
            "'arg_inputs' and 'inputs' should not be used at the same time."
        )

    arg_inputs = inputs if inputs is not None else arg_inputs

    if kwarg_inputs is None:
        kwarg_inputs = {}

    if kwarg_inputs and any(value is None for value in kwarg_inputs.values()):
        raise ValueError("kwargs should not include None.")

    executorch_options = {
        name: kwargs.pop(name, default)
        for name, default in _EXECUTORCH_SAVE_OPTIONS.items()
    }
    executorch_partitioners = executorch_options["partitioners"]
    executorch_compile_specs = executorch_options["compile_specs"]
    executorch_backend_config = executorch_options["backend_config"]
    executorch_constant_methods = executorch_options["constant_methods"]
    executorch_transform_passes = executorch_options["transform_passes"]
    executorch_compile_config = executorch_options["compile_config"]
    executorch_generate_etrecord = executorch_options["generate_etrecord"]
    executorch_weight_streaming_budget_per_engine = executorch_options[
        "weight_streaming_budget_per_engine"
    ]
    executorch_zero_copy_kv = executorch_options["zero_copy_kv"]
    executorch_external_engine_data = executorch_options["external_engine_data"]
    executorch_engine_offload_dir = executorch_options["engine_offload_dir"]

    if output_format not in accepted_formats:
        raise ValueError(
            f"Provided output_format {output_format} is not supported. Supported options are exported_program | aot_inductor | executorch"
        )
    if output_format == "executorch" and not _has_executorch_exir():
        raise ImportError(
            "Saving with output_format='executorch' requires executorch.exir. "
            "This CUDA integration supports Linux and Windows x86-64. Setup: "
            + executorch_install_command()
        )
    if output_format == "executorch":
        # Every executorch option is popped above, so a leftover kwarg is a typo. Fail
        # here rather than silently ignoring it, since nothing downstream reads kwargs.
        if kwargs:
            supported = ", ".join(repr(name) for name in _EXECUTORCH_SAVE_OPTIONS)
            raise TypeError(
                "save() received unexpected keyword argument(s) for "
                f"output_format='executorch': {sorted(kwargs)}. Supported executorch "
                f"options are {supported}."
            )
        # Validate options before input and model-shape checks can obscure type errors.
        from torch_tensorrt.executorch.partitioner import (
            normalize_external_engine_data,
            normalize_use_cuda_graphs,
            normalize_weight_streaming_budget_per_engine,
        )

        normalize_weight_streaming_budget_per_engine(
            executorch_weight_streaming_budget_per_engine
        )
        normalize_use_cuda_graphs(use_cuda_graphs)
        normalize_external_engine_data(executorch_external_engine_data)
        # For the same reason, the one refusal zero-copy makes on the config
        # alone. _save_as_executorch reaches it only through
        # zero_copy_backend_config, which it calls after export() has partitioned
        # the graph and built every engine -- a whole compile before the caller
        # is told the combination is not allowed.
        if executorch_zero_copy_kv and executorch_backend_config is not None:
            from torch_tensorrt.executorch._zero_copy import _refuse_skip_h2d

            _refuse_skip_h2d(executorch_backend_config)
        # Every backend writes its data as <name>.ptd beside the program, so a
        # program named *.ptd can be replaced by one. Windows ignores case and
        # trailing dots and spaces in a file name.
        if os.fspath(file_path).rstrip(". ").lower().endswith(".ptd"):
            raise ValueError(
                f"file_path must not end with .ptd, got {file_path!r}. save() writes the "
                "program's data files as <name>.ptd beside it, so one of them could replace "
                "the program. Use the .pte extension."
            )
        # The same check the save runs when it lowers, so a folder it cannot use fails before
        # the export or retrace. Windows ignores the folder.
        if executorch_engine_offload_dir and platform.system() != "Windows":
            prepare_engine_offload_dir(executorch_engine_offload_dir)

    def _all_are_input_objects(obj: Any) -> bool:
        """Recursively check if all elements in nested collections are Input objects."""
        if isinstance(obj, Input):
            return True
        elif isinstance(obj, (list, tuple)):
            return all(_all_are_input_objects(item) for item in obj)
        elif isinstance(obj, dict):
            return all(_all_are_input_objects(value) for value in obj.values())
        else:
            # Not an Input object or collection
            return False

    all_inputs_are_input_objects = _all_are_input_objects(arg_inputs)
    if kwarg_inputs:
        all_inputs_are_input_objects = (
            all_inputs_are_input_objects and _all_are_input_objects(kwarg_inputs)
        )

    # Infer dynamic_shapes from Input objects if not explicitly provided
    # Only infer if ALL inputs are Input objects (not mixed with Tensors)
    #
    # Why? When we have mixed Input/Tensor inputs, torch.export may detect that
    # a dynamic Input's dimension always equals a static Tensor's dimension during
    # tracing, and enforce an equality constraint. Since we create separate Dim
    # objects for each input, this causes a constraint violation. Users must use
    # explicit dynamic_shapes for these cases.

    # Warn if user provides both dynamic_shapes and Input objects with dynamic shapes

    arg_tensors: Tuple[torch.Tensor | int, ...] = ()
    kwarg_tensors: Dict[str, Any] = {}

    if all_inputs_are_input_objects:
        if dynamic_shapes is not None:
            has_dynamic_input_objects = any(
                isinstance(inp, Input) and inp.shape_mode == Input._ShapeMode.DYNAMIC
                for inp in arg_inputs  # type: ignore[union-attr]
            )
            if kwarg_inputs:
                has_dynamic_input_objects = has_dynamic_input_objects or any(
                    isinstance(inp, Input)
                    and inp.shape_mode == Input._ShapeMode.DYNAMIC
                    for inp in kwarg_inputs.values()
                )
            if has_dynamic_input_objects:
                logger.warning(
                    "Both explicit dynamic_shapes and torch_tensorrt.Input objects with min/opt/max shapes were provided. "
                    "The explicit dynamic_shapes parameter takes precedence and Input shape specifications will be ignored."
                )
        else:
            dim_registry = build_dim_registry(arg_inputs, kwarg_inputs)
            inferred_dynamic_shapes = get_dynamic_shapes_args(
                module, arg_inputs, dim_registry
            )
            inferred_dynamic_shapes.update(
                get_dynamic_shapes_kwargs(kwarg_inputs, dim_registry)
            )

            if inferred_dynamic_shapes is not None:
                dynamic_shapes = inferred_dynamic_shapes
                logger.info(
                    f"Inferred dynamic_shapes from torch_tensorrt.Input objects with min/opt/max specifications: {dynamic_shapes}"
                )

        assert arg_inputs is not None
        arg_tensors = tuple(get_torch_inputs(arg_inputs, default_device()))
        kwarg_tensors = cast(
            Dict[str, Any], get_torch_inputs(kwarg_inputs, default_device())
        )

    else:
        # Mixed case: some inputs are Tensors, some are Input objects
        # Extract tensors from Input objects and use provided tensors as-is
        def _extract_tensor(obj: Any) -> Any:
            """Recursively extract tensors from Input objects or pass through tensors."""
            if isinstance(obj, Input):
                if (
                    obj.shape_mode == Input._ShapeMode.DYNAMIC
                    and dynamic_shapes is None
                ):
                    logger.warning(
                        "Mixed torch.Tensor and torch_tensorrt.Input objects provided in the example arguments without explicit dynamic_shapes. "
                        "We cannot infer the dynamic shape specs from these mixed cases "
                        "Consider providing explicit dynamic_shapes parameter or using Input objects for all inputs."
                    )
                return obj.example_tensor()
            elif isinstance(obj, torch.Tensor):
                return obj
            elif isinstance(obj, (list, tuple)):
                extracted = [_extract_tensor(item) for item in obj]
                return type(obj)(extracted)
            elif isinstance(obj, dict):
                return {key: _extract_tensor(value) for key, value in obj.items()}
            else:
                raise TypeError(
                    f"Unsupported input type: {type(obj)}. Expected torch.Tensor or torch_tensorrt.Input"
                )

        arg_tensors = _extract_tensor(arg_inputs) if arg_inputs is not None else ()
        kwarg_tensors = (
            _extract_tensor(kwarg_inputs) if kwarg_inputs is not None else {}
        )

    fixed_dims: List[str] = []
    if engine_dynamic_dims:
        names = [node.target for node in module.graph.nodes if node.op == "placeholder"]
        for index, dims in engine_dynamic_dims.items():
            marked = _dims_marked_dynamic(
                _input_spec(dynamic_shapes, index, names[index])
            )
            fixed_dims += [
                f"dimension {dim} of {names[index]!r}"
                for dim in dims
                if dim not in marked
            ]
    if fixed_dims:
        logger.warning(
            "This TensorRT engine was built for a range of input shapes, but these dimensions "
            f"are not marked dynamic: {', '.join(fixed_dims)}. The saved program takes only their "
            "example sizes. Pass dynamic_shapes, or pass every input in arg_inputs as "
            "torch_tensorrt.Input(min_shape=..., opt_shape=..., max_shape=...), to keep the range. "
            "Input ranges are used only when all inputs are torch_tensorrt.Input objects."
        )

    # Extract tensors from Input objects for actual execution
    # When inferring dynamic shapes, use different sizes for args vs kwargs to avoid
    # torch.export detecting spurious equality constraints

    if executorch_partitioners and output_format != "executorch":
        logger.warning(
            "partitioners= is only used with output_format='executorch' and will be "
            f"ignored for output_format='{output_format}'."
        )
    if executorch_compile_specs and output_format != "executorch":
        logger.warning(
            "compile_specs= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_backend_config and output_format != "executorch":
        logger.warning(
            "backend_config= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_constant_methods and output_format != "executorch":
        logger.warning(
            "constant_methods= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_transform_passes and output_format != "executorch":
        logger.warning(
            "transform_passes= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_compile_config and output_format != "executorch":
        logger.warning(
            "compile_config= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_generate_etrecord and output_format != "executorch":
        logger.warning(
            "generate_etrecord= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if (
        executorch_weight_streaming_budget_per_engine is not None
        and output_format != "executorch"
    ):
        logger.warning(
            "weight_streaming_budget_per_engine= is only used with "
            "output_format='executorch' and will be ignored for "
            f"output_format='{output_format}'."
        )
    if use_cuda_graphs is not None and output_format != "executorch":
        logger.warning(
            "use_cuda_graphs= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_external_engine_data is not None and output_format != "executorch":
        logger.warning(
            "external_engine_data= is only used with output_format='executorch' and "
            f"will be ignored for output_format='{output_format}'."
        )
    if executorch_zero_copy_kv and output_format != "executorch":
        logger.warning(
            "zero_copy_kv= is only used with output_format='executorch' and will "
            f"be ignored for output_format='{output_format}'."
        )
    if executorch_engine_offload_dir and output_format != "executorch":
        logger.warning(
            "engine_offload_dir= is only used with output_format='executorch' and "
            f"will be ignored for output_format='{output_format}'."
        )
    if output_format == "aot_inductor" and platform.system() != "Linux":
        raise ValueError(
            f"The AOT Inductor format is only supported on Linux, {platform.system()} is not a supported platform for this format"
        )
    from torch_tensorrt._utils import is_platform_supported_for_executorch

    if output_format == "executorch" and not is_platform_supported_for_executorch():
        raise ValueError(
            f"The executorch format supports Linux and Windows x86-64, {platform.system()} is not a supported platform for this format"
        )
    if not file_path:
        raise ValueError("File path cannot be empty. Please provide a valid file path")

    if module_type == _ModuleType.nn:
        raise ValueError(
            "Input model is of type nn.Module. Saving nn.Module directly is not supported. Supported model types torch.fx.GraphModule | torch.export.ExportedProgram."
        )
    elif module_type == _ModuleType.ep:
        if arg_inputs is not None:
            logger.warning(
                "Provided model is a torch.export.ExportedProgram, inputs or arg_inputs is not necessary during save, it uses the inputs or arg_inputs provided during export and compile"
            )
        if output_format == "exported_program":
            from torch_tensorrt.dynamo._exporter import (
                _declare_aliased_kv_mutations_on_ep,
            )

            # A retraced exported_program's signature omits the engines'
            # aliased KV mutations, so declare them here -- before
            # normalization, which rewrites the engine constants the pass
            # reads aliased_io from.
            module = _declare_aliased_kv_mutations_on_ep(module)
            _normalize_engine_constants_to_python(module)
            function_overload_with_kwargs(
                torch.export.save,
                module,
                file_path,
                pickle_protocol=pickle_protocol,
                extra_files=extra_files,
                **kwargs,
            )
        elif output_format == "aot_inductor":
            if any(
                getattr(sub, "aliased_io", None)
                for _sub_name, sub in module.graph_module.named_modules()
            ):
                logger.warning(
                    "Module has TensorRT engine(s) with aliased I/O (e.g. KV-cache), "
                    "but output_format='aot_inductor' does not declare those aliased "
                    "outputs as buffer mutations. The saved program's signature will "
                    "not reflect the in-place update."
                )
            inductor_configs = {}
            if "inductor_configs" in kwargs:
                inductor_configs = kwargs["inductor_configs"]

            torch._inductor.aoti_compile_and_package(
                module,
                inductor_configs=inductor_configs,
                package_path=file_path,
            )
        elif output_format == "executorch":
            _save_as_executorch(
                module,
                file_path,
                partitioners=executorch_partitioners,
                compile_specs=executorch_compile_specs,
                backend_config=executorch_backend_config,
                constant_methods=executorch_constant_methods,
                transform_passes=executorch_transform_passes,
                compile_config=executorch_compile_config,
                generate_etrecord=executorch_generate_etrecord,
                weight_streaming_budget_per_engine=executorch_weight_streaming_budget_per_engine,
                use_cuda_graphs=use_cuda_graphs,
                zero_copy_kv=executorch_zero_copy_kv,
                external_engine_data=executorch_external_engine_data,
                engine_offload_dir=executorch_engine_offload_dir,
            )
        else:
            raise RuntimeError(
                "Attempted to serialize an exported program with an unsupported format. Exported programs support exported_program and aot_inductor"
            )
    elif module_type == _ModuleType.fx:
        # torch.export truncates the engines' aliased KV outputs at the fx
        # boundary, so a retraced program's signature omits an update the engine
        # performs unless the mutations are re-declared; the legacy exporter
        # instead exposes them at transform time. The declaration pass skips
        # buffers that already carry a spec, so every branch below can run it
        # whichever exporter produced the program. aot_inductor is left
        # undeclared: whether an aliased in-place mutation survives
        # functionalization under inductor is unverified.
        #
        # Copy-back is gated per-branch below: the legacy exporter declares it
        # itself and consumes the trailing values while doing so.
        #
        # The program is discarded once saved, so it can share the module's
        # tensors instead of copying every weight. Not with a caller's partitioner:
        # its backend may free what it lowers, as CudaBackend's low_memory_mode
        # does, and that would free the module's weights.
        share_tensors = output_format == "exported_program" or (
            output_format == "executorch" and not executorch_partitioners
        )
        if not retrace:
            from torch_tensorrt.dynamo._exporter import export

            if arg_inputs is not None:
                logger.warning(
                    "Provided model is a torch.fx.GraphModule and retrace is False, inputs or arg_inputs is not necessary during save."
                )

            # Default for retrace=False is the legacy exporter (pure graph surgery,
            # no re-execution). Override with use_legacy_exporter if provided.
            _use_legacy = (
                use_legacy_exporter if use_legacy_exporter is not None else True
            )
            exp_program = export(
                module,
                arg_inputs=arg_tensors,
                kwarg_inputs=kwarg_tensors,
                dynamic_shapes=dynamic_shapes,
                use_legacy_exporter=_use_legacy,
                share_tensors=share_tensors,
            )

            from torch_tensorrt.dynamo._exporter import (
                _declare_aliased_kv_mutations_on_ep,
            )

            # On this path the legacy exporter is what declares copy-back, except
            # under output_format="executorch", where torch_tensorrt.executorch
            # .export() declares it for whatever source shape it is handed. The
            # remaining combination leaves it undeclared.
            if (
                not _use_legacy
                and output_format != "executorch"
                and module.meta.get("_copyback_mutation_buffers")
            ):
                logger.warning(
                    "Module has non-KV mutable buffer(s) needing copy-back, but "
                    "retrace=False with use_legacy_exporter=False does not declare "
                    "them. The saved program's signature will not reflect those "
                    "updates. Use the legacy exporter, or retrace=True."
                )

            if output_format == "exported_program":
                # Must precede normalization, which rewrites the engine constants
                # this pass reads aliased_io from.
                exp_program = _declare_aliased_kv_mutations_on_ep(exp_program)
                _normalize_engine_constants_to_python(exp_program)
                function_overload_with_kwargs(
                    torch.export.save,
                    exp_program,
                    file_path,
                    pickle_protocol=pickle_protocol,
                    extra_files=extra_files,
                    **kwargs,
                )
            elif output_format == "aot_inductor":
                if any(
                    getattr(sub, "aliased_io", None)
                    for _sub_name, sub in module.named_modules()
                ):
                    logger.warning(
                        "Module has TensorRT engine(s) with aliased I/O (e.g. KV-cache), "
                        "but output_format='aot_inductor' does not declare those aliased "
                        "outputs as buffer mutations. The saved program's signature will "
                        "not reflect the in-place update."
                    )
                inductor_configs = {}
                if "inductor_configs" in kwargs:
                    inductor_configs = kwargs["inductor_configs"]

                torch._inductor.aoti_compile_and_package(
                    exp_program,
                    inductor_configs=inductor_configs,
                    package_path=file_path,
                )
            elif output_format == "executorch":
                exp_program = _declare_aliased_kv_mutations_on_ep(exp_program)
                _save_as_executorch(
                    exp_program,
                    file_path,
                    partitioners=executorch_partitioners,
                    compile_specs=executorch_compile_specs,
                    backend_config=executorch_backend_config,
                    constant_methods=executorch_constant_methods,
                    transform_passes=executorch_transform_passes,
                    compile_config=executorch_compile_config,
                    generate_etrecord=executorch_generate_etrecord,
                    weight_streaming_budget_per_engine=executorch_weight_streaming_budget_per_engine,
                    use_cuda_graphs=use_cuda_graphs,
                    zero_copy_kv=executorch_zero_copy_kv,
                    external_engine_data=executorch_external_engine_data,
                    engine_offload_dir=executorch_engine_offload_dir,
                )
            else:
                raise RuntimeError(
                    "Attempted to serialize an exported program with an unsupported format. Exported programs support exported_program and aot_inductor"
                )
        else:
            # When retrace=True with a TRT-compiled GraphModule that has dynamic shapes,
            # use torch.export.export on the inlined graph to get a fully
            # standards-compliant ExportedProgram. Override with use_legacy_exporter
            # if provided.
            has_symbolic_metadata = any(
                isinstance(dim, torch.SymInt)
                for node in module.graph.nodes
                if node.op == "placeholder" and "val" in node.meta
                for dim in getattr(node.meta["val"], "shape", [])
            )
            _use_legacy = False
            if has_symbolic_metadata and dynamic_shapes is not None:
                from torch_tensorrt.dynamo._exporter import export

                if arg_inputs is not None:
                    logger.info(
                        "Provided model is a torch.fx.GraphModule with dynamic shapes and retrace is True. "
                        "Using existing symbolic metadata instead of retracing. Input specs are not necessary."
                    )
                # Default for this path is the non-legacy exporter.
                _use_legacy = (
                    use_legacy_exporter if use_legacy_exporter is not None else False
                )
                exp_program = export(
                    module,
                    arg_inputs=arg_tensors,
                    kwarg_inputs=kwarg_tensors,
                    dynamic_shapes=dynamic_shapes,
                    use_legacy_exporter=_use_legacy,
                    share_tensors=share_tensors,
                )
            else:
                # Regular GraphModule or no dynamic shapes - retrace normally
                if has_symbolic_metadata:
                    logger.warning(
                        "The provided module has symbolic metadata and retrace is True, however there is no dynamic shapes information available either explicitly or derived from arg/kwarg inputs (torch_tensorrt.Input) "
                        "This may lead to incorrect tracing and overly restrictive shape guards when the exported program is loaded. Please specify the dynamic shapes either explicitly or derived from arg/kwarg inputs"
                    )

                if (arg_inputs is None or arg_inputs == ()) and (
                    kwarg_tensors is None or kwarg_tensors == {}
                ):
                    raise ValueError(
                        "Provided model is a torch.fx.GraphModule without existing shape metadata and retrace is True, however no inputs specs were provided. "
                        "Please provide valid torch.Tensors or torch_tensorrt.Input objects as inputs to retrace and save the model"
                    )
                exp_program = torch.export.export(
                    module,
                    args=tuple(arg_tensors),
                    kwargs=kwarg_tensors,
                    dynamic_shapes=dynamic_shapes,
                    strict=False,
                )

            from torch_tensorrt.dynamo._exporter import (
                _declare_aliased_kv_mutations_on_ep,
            )

            # create_trt_exp_program already declares the copy-back mutations and
            # consumes their trailing outputs, so what trails the graph on that path
            # is a genuine user output. Only the torch.export paths leave the values
            # to be reclassified.
            _copyback_bufs = (
                [] if _use_legacy else module.meta.get("_copyback_mutation_buffers", [])
            )

            if output_format == "aot_inductor" and any(
                getattr(sub, "aliased_io", None)
                for _sub_name, sub in module.named_modules()
            ):
                logger.warning(
                    "Module has TensorRT engine(s) with aliased I/O (e.g. KV-cache), "
                    "but output_format='aot_inductor' does not declare those aliased "
                    "outputs as buffer mutations. The saved program's signature will "
                    "not reflect the in-place update."
                )

            if output_format == "exported_program":
                # Must precede normalization, which rewrites the engine constants
                # this pass reads aliased_io from.
                exp_program = _declare_aliased_kv_mutations_on_ep(
                    exp_program, copyback_buffers=_copyback_bufs
                )
                _normalize_engine_constants_to_python(exp_program)
                function_overload_with_kwargs(
                    torch.export.save,
                    exp_program,
                    file_path,
                    pickle_protocol=pickle_protocol,
                    extra_files=extra_files,
                    **kwargs,
                )
            elif output_format == "aot_inductor":
                inductor_configs = {}
                if "inductor_configs" in kwargs:
                    inductor_configs = kwargs["inductor_configs"]

                torch._inductor.aoti_compile_and_package(
                    exp_program,
                    inductor_configs=inductor_configs,
                    package_path=file_path,
                )
            elif output_format == "executorch":
                exp_program = _declare_aliased_kv_mutations_on_ep(
                    exp_program, copyback_buffers=_copyback_bufs
                )
                _save_as_executorch(
                    exp_program,
                    file_path,
                    partitioners=executorch_partitioners,
                    compile_specs=executorch_compile_specs,
                    backend_config=executorch_backend_config,
                    constant_methods=executorch_constant_methods,
                    transform_passes=executorch_transform_passes,
                    compile_config=executorch_compile_config,
                    generate_etrecord=executorch_generate_etrecord,
                    weight_streaming_budget_per_engine=executorch_weight_streaming_budget_per_engine,
                    use_cuda_graphs=use_cuda_graphs,
                    zero_copy_kv=executorch_zero_copy_kv,
                    external_engine_data=executorch_external_engine_data,
                    engine_offload_dir=executorch_engine_offload_dir,
                )
            else:
                raise RuntimeError(
                    "Attempted to serialize an exported program with an unsupported format. Exported programs support exported_program and aot_inductor"
                )


def compile_and_save(
    exported_program: ExportedProgram,
    file_path: Union[str, os.PathLike[str]],
    *,
    output_format: Literal[
        "exported_program", "aot_inductor", "executorch"
    ] = "exported_program",
    arg_inputs: Optional[Sequence[Input | torch.Tensor]] = None,
    kwarg_inputs: Optional[Dict[str, Any]] = None,
    save_options: Optional[Dict[str, Any]] = None,
    engine_offload_dir: Optional[Union[str, os.PathLike[str]]] = None,
    **kwargs: Any,
) -> None:
    """Compile an ExportedProgram with TensorRT and save it, keeping each engine on disk instead of in
    memory from its build to the save.

    Equivalent to::

        trt_gm = torch_tensorrt.dynamo.compile(
            exported_program, arg_inputs=arg_inputs, kwarg_inputs=kwarg_inputs, **kwargs
        )
        torch_tensorrt.save(trt_gm, file_path, output_format=output_format, **save_options)

    but each engine is written to a file as soon as it is built, so no built engine is held on the GPU
    or in host memory while the next ones build. With ``output_format="executorch"`` the save streams
    each file into the ``.pte`` (or the ``.ptd`` with ``external_engine_data``). It loads only an engine
    marked as needing an output allocator, one at a time, to ask TensorRT whether its outputs have
    fixed shapes.
    The other formats save each engine from a loaded one, so their engines are loaded once all of them
    are built, and their save needs as much memory as after ``compile``.

    The files go to a private directory, made in ``engine_offload_dir`` or by default in the system
    temporary directory (``TMPDIR``). Only that directory is removed, when the call returns or raises. It
    needs room for every engine at once, and must be on a disk: on a RAM-backed ``tmpfs`` the files take
    the memory this saves. Linux only, since Windows can't delete a file while it is memory-mapped.

    Arguments:
        exported_program (torch.export.ExportedProgram): The program to compile
        file_path (Union[str, os.PathLike]): Where to save the compiled program

    Keyword Arguments:
        output_format (str): ``exported_program``, ``aot_inductor`` or ``executorch``
        arg_inputs (Sequence[Union[torch_tensorrt.Input, torch.Tensor]]): The program's inputs, as for
            :func:`torch_tensorrt.dynamo.compile`. The formats other than ``executorch`` re-export the
            compiled module to save it, so the save gets them too.
        kwarg_inputs (dict[str, Any]): The program's keyword inputs, passed on like ``arg_inputs``
        save_options (dict[str, Any]): Keyword arguments for :func:`torch_tensorrt.save`, such as
            ``external_engine_data`` or ``retrace``
        engine_offload_dir (Union[str, os.PathLike]): The folder for the engine files (``~`` is expanded),
            created if missing, but not its parents, and checked before the first build. The files go to
            a private ``torch_tensorrt_engines_*`` directory inside it, removed when the call returns or
            raises; a process killed during the call can leave it behind. The folder and anything else
            in it stay. The folder and every folder above it must belong to you or root, and others must
            not be able to write to them unless they have the sticky bit, as ``/tmp`` does. Otherwise the
            folder is refused, since another user could replace an engine file before the program copies it.
        **kwargs: Compilation settings for :func:`torch_tensorrt.dynamo.compile`
    """
    if output_format not in ("exported_program", "aot_inductor", "executorch"):
        raise ValueError(
            f"compile_and_save saves exported_program, aot_inductor or executorch, not {output_format!r}"
        )
    if platform.system() == "Windows":
        raise NotImplementedError(
            "compile_and_save keeps each engine in a memory-mapped file, which Windows can't delete; "
            "use torch_tensorrt.dynamo.compile and torch_tensorrt.save instead."
        )
    save_kwargs = dict(save_options or {})
    # The engines are in files from their builds on, so a folder given for the save is the folder for
    # the whole call. Left in save_options, the save would open a second block, which is refused.
    save_folder = save_kwargs.pop("engine_offload_dir", None)
    if save_folder and engine_offload_dir:
        raise ValueError(
            "Pass engine_offload_dir to compile_and_save or in save_options, not both."
        )
    folder = engine_offload_dir or save_folder
    if output_format != "executorch":
        # These saves re-export the compiled module, so they need its inputs too.
        save_kwargs.setdefault("arg_inputs", arg_inputs)
        save_kwargs.setdefault("kwarg_inputs", kwarg_inputs)

    with offload_engines_to_disk(folder):
        trt_gm = dynamo_compile(
            exported_program, arg_inputs=arg_inputs, kwarg_inputs=kwarg_inputs, **kwargs
        )
        try:
            if output_format != "executorch":
                # Only an ExecuTorch save streams an engine from its file. The other formats save each
                # engine from a loaded one.
                for module in trt_gm.modules():
                    if isinstance(module, TorchTensorRTModule):
                        module.setup_engine()
            save(
                trt_gm, os.fspath(file_path), output_format=output_format, **save_kwargs
            )
        finally:
            # Its engine modules map the files, which the block removes when it ends. A file deleted
            # while mapped stays on NFS and keeps the directory from being removed.
            del trt_gm
            gc.collect()


def _write_external_tensor_data(executorch_program: Any, file_path: str) -> None:
    """Write an ExecuTorch program's external named tensor data (``.ptd``) next to the ``.pte``.

    The CUDA (AOTInductor) backend emits its weights as external named data
    (``save_data_externally``), and so does the TensorRT backend for its engines
    when saved with ``external_engine_data=``. ExecuTorch serializes that data only via
    ``write_tensor_data_to_file`` -- ``ExecutorchProgram.write_to_file`` does not
    persist it. So a partition that carries external data (e.g. a
    ``CudaPartitioner`` delegate) would lose it and the ``.pte`` could not
    load. This writes the ``.ptd`` data file(s) into the ``.pte``'s directory when
    the program has any; the runtime must then be given those data file(s) (e.g.
    via the ExecuTorch ``Module`` data-files argument) to load the program.
    """
    # Direct attribute access (no getattr default) so a future rename fails loud.
    if executorch_program._tensor_data:
        out_dir = os.path.dirname(os.path.abspath(file_path))
        executorch_program.write_tensor_data_to_file(out_dir)
        # write_tensor_data_to_file adds .ptd unless the name already ends with it.
        paths = [
            os.path.join(out_dir, name if name.endswith(".ptd") else f"{name}.ptd")
            for name in executorch_program._tensor_data
        ]
        logger.info(
            "Wrote external delegate data to %s. Pass %s, not the directory, "
            "when loading the program.",
            ", ".join(paths),
            "this file" if len(paths) == 1 else "these files",
        )


# TensorRT needs every input and output address to be a multiple of this, and the delegate copies a
# buffer that misses it.
_TENSORRT_ADDRESS_ALIGNMENT = 256


def _with_tensorrt_alignment(backend_config: Any) -> Any:
    """Return ``backend_config`` with memory planning on TensorRT's 256-byte boundary.

    ExecuTorch plans buffers on 16-byte boundaries by default, so a planned delegate input or output
    can miss 256 and be copied on every call. Each ``MemoryPlanningPass`` gets the least common
    multiple of its own alignment and 256, on a copy, so the caller's alignment still holds and the
    caller's planner keeps its own. Any other planner is left as it is.
    """
    import copy
    import dataclasses
    import math

    from executorch.exir import ExecutorchBackendConfig
    from executorch.exir.passes import MemoryPlanningPass

    def aligned(planner: Any) -> Any:
        if (
            not isinstance(planner, MemoryPlanningPass)
            or planner.alignment % _TENSORRT_ADDRESS_ALIGNMENT == 0
        ):
            return planner
        planner = copy.copy(planner)
        planner.alignment = math.lcm(planner.alignment, _TENSORRT_ADDRESS_ALIGNMENT)
        return planner

    config = backend_config if backend_config is not None else ExecutorchBackendConfig()
    planner = config.memory_planning_pass
    if isinstance(planner, dict):
        planner = {name: aligned(p) for name, p in planner.items()}
    else:
        planner = aligned(planner)
    return dataclasses.replace(config, memory_planning_pass=planner)


def _save_as_executorch(exp_program: Any, file_path: str, **kwargs: Any) -> None:
    """Save an engine-bearing ExportedProgram as an ExecuTorch program."""
    try:
        from torch_tensorrt.executorch import (  # noqa: F401
            check_zero_copy_kv,
            export,
            zero_copy_backend_config,
        )
    except ImportError:
        raise ImportError(
            "Could not import the ExecuTorch export integration for "
            "output_format='executorch'. This CUDA integration supports Linux and "
            "Windows x86-64. "
            "Setup: " + executorch_install_command()
        )
    engine_offload_dir = kwargs.pop("engine_offload_dir", None)
    # With a folder, each engine goes to a file there and is streamed into the program, so the
    # save does not keep a copy of every engine. The program must be written before the block
    # ends, since the files are deleted then.
    if engine_offload_dir and platform.system() == "Windows":
        logger.warning(
            "engine_offload_dir= is ignored on Windows, which can't delete a mapped "
            "file; each engine is copied in memory."
        )
        engine_offload_dir = None
    keep_engines_in_files = (
        offload_engines_for_save(engine_offload_dir)
        if engine_offload_dir
        else contextlib.nullcontext()
    )
    with keep_engines_in_files:
        # Inside the block, so the engines' mappings are dropped before their files are removed.
        try:
            _lower_and_write_executorch(exp_program, file_path, **kwargs)
        finally:
            _release_lowering_caches(exp_program)


def _lower_and_write_executorch(
    exp_program: Any, file_path: str, **kwargs: Any
) -> None:
    from torch_tensorrt.executorch import (
        check_zero_copy_kv,
        export,
        zero_copy_backend_config,
    )
    from torch_tensorrt.executorch._export_utils import operators_without_kernels

    # save() only ever lowers a single method, so keep rejecting the per-method
    # mappings that torch_tensorrt.executorch.export() accepts.
    for option in ("partitioners", "compile_specs"):
        value = kwargs.get(option)
        if value is not None and not isinstance(value, (list, tuple)):
            raise TypeError(
                f"{option} must be a list or tuple when using "
                "output_format='executorch'"
            )

    generate_etrecord = kwargs.get("generate_etrecord", False)
    zero_copy_kv = kwargs.get("zero_copy_kv", False)
    # export() runs the TRT partitioner and to_edge_transform_and_lower itself; it
    # defaults compile_config to get_edge_compile_config() (_check_ir_validity=False,
    # since the TRT execute_engine placeholder graph fails edge IR validation) when a
    # caller passes none, and forwards a caller-supplied compile_config verbatim.
    edge_program = export(
        exp_program,
        partitioners=kwargs.get("partitioners"),
        compile_specs=kwargs.get("compile_specs"),
        transform_passes=kwargs.get("transform_passes"),
        compile_config=kwargs.get("compile_config"),
        constant_methods=kwargs.get("constant_methods"),
        generate_etrecord=generate_etrecord,
        weight_streaming_budget_per_engine=kwargs.get(
            "weight_streaming_budget_per_engine"
        ),
        use_cuda_graphs=kwargs.get("use_cuda_graphs"),
        zero_copy_kv=zero_copy_kv,
        external_engine_data=kwargs.get("external_engine_data"),
    )
    backend_config = _with_tensorrt_alignment(kwargs.get("backend_config"))
    # Unlike the direct export()+to_executorch() path -- where the two steps
    # belong to different owners and pairing them is the caller's job -- save()
    # owns both, so it installs the finalization pass itself. Wrapping preserves
    # every field of the caller's config and reads one of them: a config that
    # turns non-CPU memory planning off cannot place the caches where the engine
    # writes, and the pass refuses it. A backend_config that already carries
    # the pass is wrapped again here; the second run finds the buffers already
    # un-staged and changes nothing.
    if zero_copy_kv:
        backend_config = zero_copy_backend_config(backend_config)
    executorch_program = edge_program.to_executorch(config=backend_config)
    if zero_copy_kv:
        # save() holds the finalized program here, which is the only place that
        # shows whether the caches actually reach the engine un-staged and in an
        # arena it can write. Both halves of zero-copy no-op quietly when they
        # find nothing to do, so without this a save() that asked for zero-copy
        # could still write an ordinary staged .pte. This is what makes save()
        # the guarded entry point: on the direct export() + to_executorch() path
        # the same call is the caller's to make, because finalization happens on
        # ExecuTorch's own manager and out of this library's sight.
        check_zero_copy_kv(executorch_program)
    with open(file_path, "wb") as f:
        executorch_program.write_to_file(f)
    _write_external_tensor_data(executorch_program, file_path)
    missing_kernels = operators_without_kernels(executorch_program)
    if missing_kernels:
        logger.warning(
            "%s calls operators outside its TensorRT delegates that the ExecuTorch "
            "runtime installed here has no kernel for: %s. Loading the program fails "
            "with OperatorMissing unless the runtime it is deployed with registers "
            "them. These are operators Torch-TensorRT left to PyTorch, usually for "
            "lack of a converter.",
            file_path,
            ", ".join(missing_kernels),
        )
    if generate_etrecord:
        # Follows ExecuTorch's example convention (e.g. examples/cuda/scripts/export.py):
        # persist the ETRecord as "<pte_base>_etrecord.bin" next to the .pte.
        etrecord_path = os.path.splitext(file_path)[0] + "_etrecord.bin"
        executorch_program.get_etrecord().save(etrecord_path)


def _release_lowering_caches(exp_program: Any) -> None:
    """Drop the cache entries that point at the lowered program once it is written, also when the save
    failed.

    to_backend's graph check memoizes ``is_same_node`` on FX nodes, and FakeTensorMode's
    dispatch cache keys entries on the ``executorch_call_delegate`` arguments: in the class-wide
    cache, or with symbolic shapes in the ShapeEnv of ``exp_program``'s fake mode, which the
    compiled module keeps. They keep the lowered modules, and with them every serialized engine,
    alive after save() returns, so each saved program stays resident until the process exits.
    Clearing them frees nothing still in use; they refill on demand. The program is a web of
    reference cycles (graph and nodes), so it is collected here rather than at some
    later automatic collection, which can land in the middle of the next save. The freed
    heap goes back to the system, which is what a Jetson shares with the GPU.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch_tensorrt.dynamo.utils import trim_host_heap

    # TODO: remove once ExecuTorch bounds or scopes the is_same_node memo (an unbounded lru_cache on FX
    # nodes, exir/backend/utils.py), and PyTorch stops keying the negative cache entry it stores for
    # executorch_call_delegate (registered skip_cache=True) on the lowered module itself.
    try:
        from executorch.exir.backend.utils import is_same_node

        is_same_node.cache_clear()
    except (ImportError, AttributeError):
        logger.debug("ExecuTorch's is_same_node cache is gone; nothing to clear")
    FakeTensorMode.cache_clear()
    # The save may have failed on its arguments, so don't assume a program: an error here would hide that.
    nodes = getattr(getattr(exp_program, "graph", None), "nodes", ())
    shape_envs = {
        id(env): env
        for node in nodes
        if (
            env := getattr(
                getattr(node.meta.get("val"), "fake_mode", None), "shape_env", None
            )
        )
        is not None
    }
    for env in shape_envs.values():
        getattr(env, "fake_tensor_cache", {}).clear()
    gc.collect()
    trim_host_heap()


def _normalize_engine_constants_to_python(exp_program: "ExportedProgram") -> None:
    """Convert C++ ``torch.classes.tensorrt.Engine`` constants to Python ``TRTEngine``.

    The C++ runtime stores engine constants as ``torch._C.ScriptObject``
    (``torch.classes.tensorrt.Engine``).  Python ``TRTEngine`` is registered as
    an opaque type so ``torch.export`` can serialise it with ``pickle``.  By
    converting before save the artifact is portable across both runtimes.
    """
    import base64

    from torch_tensorrt.dynamo.runtime._serialized_engine_layout import ENGINE_IDX
    from torch_tensorrt.dynamo.runtime._TRTEngine import EngineSerializer, TRTEngine

    for fqn, constant in list(exp_program.constants.items()):
        if isinstance(constant, (torch._C.ScriptObject, TRTEngine)):
            state = constant.__getstate__()
            if len(state) == 2 and (
                state[1] == "TRTEngine"
                or state[1] == "__torch__.torch.classes.tensorrt.Engine"
            ):
                serialized_info = list(state[0])
                serialized_info[ENGINE_IDX] = base64.b64decode(
                    serialized_info[ENGINE_IDX]
                )
                exp_program.constants[fqn] = EngineSerializer(serialized_info)


def function_overload_with_kwargs(
    fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    fn_signature = inspect.signature(fn).parameters
    fn_kwargs = {}
    for k, v in kwargs.items():
        if k in fn_signature:
            fn_kwargs[k] = v
        else:
            logger.warning(
                f"Keyword argument {k} is not a valid argument for {fn.__name__}"
            )

    return fn(*args, **fn_kwargs)
