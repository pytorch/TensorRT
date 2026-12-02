"""cuTile QDP JIT plugin: Python and cuTile are required at execution.

TensorRT 11.4 QDP AOT accepts PTX; cuTile exports CUBIN/TileIR. Use JIT
explicitly rather than claiming that this is a portable AOT plugin.
"""

import linecache
import sys
import types
import torch


def register_cutile(candidate, op_name):
    import cuda.tile as ct
    from torch_tensorrt.dynamo.conversion.plugins import custom_op

    # Compile the verified snapshot; cuTile inspects its source at compile time.
    name = f"_qwen_moe_cutile_{candidate.identity}"
    module = types.ModuleType(name)
    module.__file__ = candidate.source_path
    linecache.cache[candidate.source_path] = (
        len(candidate.source),
        None,
        candidate.source.splitlines(True),
        candidate.source_path,
    )
    sys.modules[name] = module
    try:
        exec(compile(candidate.source, candidate.source_path, "exec"), module.__dict__)
        kernel = module.qwen_silu_mul
        if not isinstance(kernel, ct.kernel):
            raise TypeError("cuTile source must define @ct.kernel qwen_silu_mul")
    except Exception:
        sys.modules.pop(name, None)
        raise

    @torch.library.custom_op(op_name, mutates_args=(), device_types="cuda")
    def operation(x: torch.Tensor) -> torch.Tensor:
        y = torch.empty(
            (x.shape[0], x.shape[1], x.shape[3]), device=x.device, dtype=x.dtype
        )
        with torch.cuda.device(x.device):
            ct.launch(
                torch.cuda.current_stream(x.device),
                ((y.numel() + candidate.block_size - 1) // candidate.block_size,),
                kernel,
                (x.flatten(), y.flatten(), x.shape[-1], candidate.block_size),
            )
        return y

    @operation.register_fake
    def fake(x):
        return x.new_empty((x.shape[0], x.shape[1], x.shape[3]))

    custom_op(op_name, supports_dynamic_shapes=False, use_aot_if_available=False)
    return operation
