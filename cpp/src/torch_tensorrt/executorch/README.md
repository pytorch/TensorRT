# Torch-TensorRT ExecuTorch Backend

This directory is the source of the TensorRT delegate for ExecuTorch: the plugin that runs the
TensorRT engines stored in a `.pte` file. It ships in `libtorchtrt.tar.gz` as
`torch_tensorrt/src/torch_tensorrt/executorch/`, except in the JetPack and TensorRT-RTX builds.

Most applications do not need to build it. The `torch-tensorrt-executorch-runtime` wheel ships it
prebuilt, with a CMake package. The
[ExecuTorch deployment guide](https://docs.pytorch.org/TensorRT/user_guide/runtime_performance/executorch.html)
covers installing, exporting and running a model. This README covers building the delegate from
source, and what a C++ application has to know when it runs one.

## Build it with your runner

You need:

- A CUDA Toolkit, 12.5 or newer. The prebuilt pieces need CUDA 13: the wheels, and the
  `libextension_cuda.so` in `libtorchtrt.tar.gz` that the standalone archive below uses.
- A TensorRT SDK. Point `TensorRT_ROOT` at it.
- An ExecuTorch source checkout with its submodules (`git submodule update --init --recursive`),
  at the commit your Torch-TensorRT release pins in its `MODULE.bazel`. `libtorchtrt.tar.gz` does
  not carry that file, so look the commit up in the release's source on GitHub.
- PyTorch and PyYAML, installed in the Python environment that CMake finds. ExecuTorch's kernel
  code generator uses both, and its CUDA backend looks for PyTorch when it is configured.

Put ExecuTorch and Torch-TensorRT side by side. The paths below are the ones in
`libtorchtrt.tar.gz`. In a source checkout of Torch-TensorRT, the delegate is in
`cpp/src/torch_tensorrt/executorch` instead.

```text
user_runner_project/
  executorch/
  torch_tensorrt/
```

Then add both to your runner's CMake build and link the delegate's target:

```cmake
set(EXECUTORCH_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/executorch")
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_PYBIND OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_CUDA ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_TENSOR ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_MODULE ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP ON CACHE BOOL "" FORCE)

add_subdirectory("executorch")
add_subdirectory("torch_tensorrt/src/torch_tensorrt/executorch")

target_link_libraries(my_runner PRIVATE
  executorch
  executorch::backends
  executorch::extensions
  executorch::kernels
  executorch::backend_tensorrt
)
```

- **Turn on ExecuTorch's CUDA backend, even if your programs use only TensorRT.** It builds the
  shared `extension_cuda` library that the delegate links, and it registers the GPU memory
  allocator that the program's GPU buffers need. Configuring it needs PyTorch, but the runner it
  builds does not link libtorch.
- **Keep `extension_cuda` a shared library.** Every CUDA delegate in the process must read the same
  caller stream, so the build refuses a static copy.
- `EXECUTORCH_SOURCE_DIR` (or `EXECUTORCH_ROOT`) tells the delegate where the ExecuTorch checkout
  is. It reads the headers from there, and the build in the next paragraph needs it too.
- The extension options are what the CUDA backend and the `Module` class need.

If you cannot turn on the CUDA backend, add ExecuTorch without it. The delegate then builds the
shared `extension_cuda` library itself from the checkout that `EXECUTORCH_SOURCE_DIR` names, or uses
a prebuilt one that you name with `EXECUTORCH_EXTENSION_CUDA_LIBRARY` (Linux only), such as
`torch_tensorrt/lib/libextension_cuda.so` from `libtorchtrt.tar.gz`. Nothing then registers the GPU
memory allocator, so your runner has to register ExecuTorch's `CudaAllocator` itself before it loads
a program, as `cpp/src/torch_tensorrt/executorch/RegisterCudaDeviceAllocator.cpp` in the
Torch-TensorRT repository does. Without that, loading fails with `No device allocator registered`.

Linking `executorch::backend_tensorrt` builds the delegate's static archive,
`${CMAKE_BINARY_DIR}/lib/libexecutorch_trt_backend.a` (target `executorch_trt_backend`), as a
dependency of your runner. There is no separate step.

`examples/executorch_reference_runner/` in the Torch-TensorRT repository is a complete runner
built this way.

### Standalone archive

Use this only when you need `libexecutorch_trt_backend.a` without a runner that adds ExecuTorch
with `add_subdirectory`. First build the ExecuTorch core runtime and its portable kernels:

```bash
export EXECUTORCH_ROOT="${PWD}/executorch"
export TensorRT_ROOT=/path/to/extracted/TensorRT
export LD_LIBRARY_PATH="${TensorRT_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

cmake -S "${EXECUTORCH_ROOT}" -B "${EXECUTORCH_ROOT}/cmake-out" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF \
  -DEXECUTORCH_BUILD_PYBIND=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON

cmake --build "${EXECUTORCH_ROOT}/cmake-out" --target executorch_core portable_ops_lib -j
```

Then build the archive, from the folder that holds `executorch/` and `torch_tensorrt/`:

```bash
cmake -S torch_tensorrt/src/torch_tensorrt/executorch -B build-torchtrt-executorch \
  -DEXECUTORCH_ROOT="${EXECUTORCH_ROOT}" \
  -DEXECUTORCH_EXTENSION_CUDA_LIBRARY="${PWD}/torch_tensorrt/lib/libextension_cuda.so" \
  -DTensorRT_ROOT="${TensorRT_ROOT}"

cmake --build build-torchtrt-executorch --target executorch_trt_backend -j
```

- `EXECUTORCH_EXTENSION_CUDA_LIBRARY` names the prebuilt `extension_cuda` library that
  `libtorchtrt.tar.gz` ships. It links CUDA 13, so use a CUDA 13 toolkit with it. Leave it out to
  build that library from the checkout instead. It then links the `libexecutorch_core.a` built
  above. Set `EXECUTORCH_CORE_LIBRARY` if that file is somewhere else.
- Link the archive into your program with `-Wl,--whole-archive`, together with
  `libextension_cuda.so`, ExecuTorch's portable kernels (`libportable_ops_lib.a`, also with
  `-Wl,--whole-archive`, and `libportable_kernels.a`), the ExecuTorch core (`libexecutorch_core.a`),
  TensorRT's `nvinfer` and `nvinfer_plugin`, the CUDA runtime and pthreads. The delegate and the
  kernels register themselves from static initializers, and a plain static link drops them.
- The portable kernels include the two copy operators that a default export puts at the edges of
  the program, `et_copy::_h2d_copy.out` and `et_copy::_d2h_copy.out`. Without them, loading fails
  with `Error::OperatorMissing`, and a build with ExecuTorch logging on also logs
  `kernel 'et_copy::_h2d_copy.out' not found`.
- Nothing in this setup registers the GPU memory allocator, so your program has to register
  ExecuTorch's `CudaAllocator` itself, as described above.

## Running programs from C++

The delegate registers itself as `TensorRTBackend` (`TensorRTRTXBackend` for an RTX build) when
its library loads. After that you use the
ordinary ExecuTorch C++ API, for example `executorch::extension::Module`. The rules below are the
ones a caller has to keep.

### Threads

- **Use one `Module` per thread.** Many threads, each with its own `Module`, work, including
  threads that share one input buffer, and threads that share one caller stream when the engine is built
  with `max_aux_streams=0` (see [CUDA streams](#cuda-streams)). ExecuTorch's `Module` is not thread
  safe, so never call one `Module` from two threads at once, not even two different methods of it.
  Mostly ExecuTorch then fails with `Error::InvalidState`, but sometimes a thread gets the other
  thread's answer.

### Buffers

Every buffer you pass in must stay alive and unchanged until `execute()` returns. If another
thread frees an input during the call, the call can return a wrong answer with `Error::Ok`. Nothing
below your code can detect that. Python callers cannot hit this, because a tensor owns its memory.
A call recorded into a CUDA graph is different: its buffers must stay alive while the graph is in
use, and must not change while a replay may be running.

An output that shares memory with an input, other than an output the program declares an alias of
that input, is written to a buffer of the delegate and copied over once the engine finishes, with or
without CUDA graphs. The answer is right; the cost is an extra copy of that output per call.
ExecuTorch's memory planning never makes them overlap.

TensorRT needs every input and output address to be a multiple of 256 bytes, and it does not check.
A view that starts partway into its storage, such as `x[1:]` of a 1-D tensor, misses that. So the
delegate copies such a buffer through an aligned one of its own, and logs this once per engine. The
answer is right; the cost is one copy per buffer per call, and two for a buffer the engine updates
in place. `torch_tensorrt.save()` plans memory on 256-byte boundaries. ExecuTorch's own default is
16 bytes, so a program finalized with `to_executorch()` directly should pass
`MemoryPlanningPass(alignment=256)`, or its planned buffers are copied too.

TensorRT also reads every input in row-major order. ExecuTorch can give an input another dim order,
for example a channels-last program input, or the output of efficient attention in the CUDA backend.
The delegate copies such an input into row-major order before every call, so the answer is right,
and logs this once per engine. The cost depends on the layout. Attention's output and channels-last
need only a few copy calls: about 0.25 ms for a 640x480 float32 image on an A100. A transposed
matrix needs one call per row: about 6 ms for 1024x1024. From host memory the copy is much slower,
tens of milliseconds or more for an image, so export such an input in row-major order where you can.
An input that the engine updates in place must be row-major, or the call fails with
`Error::InvalidArgument`. The delegate reads an input's layout from its strides, not from its dim
order, so a tensor built by hand that is not row-major must carry strides that describe its layout.
A tensor with no strides is read as row-major.

Every input and output must have the type its engine binding has, or the call fails with
`Error::InvalidProgram` and the log names both types. TensorRT has no float64, so a float64 model
compiled without `truncate_double=True` gets an engine that binds float32, while the program keeps
float64 tensors. Without the check it would return wrong numbers. Export such a model again with
`truncate_double=True`. A binding whose TensorRT type has no ExecuTorch type, such as INT4, FP4 or
E8M0, accepts no tensor, and the log says that the binding has no ExecuTorch type. An output the
program declares an alias of an input must have that input's type, or the program fails to load with
`Error::InvalidProgram`.

### CUDA streams

- With no stream chosen, the delegate runs on `cudaStreamPerThread`, the default stream of the
  calling thread. ExecuTorch's CUDA backend does the same, so a program split between the two runs
  in the right order on one thread.
- To choose a stream, scope `executorch::extension::cuda::CallerStreamGuard` from
  `<executorch/extension/cuda/caller_stream.h>` around the call. The guard applies to the calling
  thread, and there it reaches every CUDA delegate. The stream can come from a CUDA green context,
  which keeps the program inside a fixed set of the GPU's streaming multiprocessors (SMs). TensorRT
  then warns that the engine was built without green context constraints, which it says may cause
  crashes or undefined behavior. Torch-TensorRT has no option to build engines with them.
- The stream must be on the same device as the engine.
- `execute()` waits for the engine to finish before it returns, on any stream, unless that stream is
  capturing a CUDA graph. See [Capturing an unpooled call](#capturing-an-unpooled-call).
- Calls on one delegate handle are serialized by the delegate. Destroying a handle while a call on
  it runs is not allowed.
- If another thread uses the same stream at the same time, for example to launch a CUDA graph and
  synchronize the stream, build the engine with `max_aux_streams=0`. NVIDIA drivers 580 and 595 were
  seen to drop a stream's wait on an event in that case, and TensorRT joins the auxiliary streams it
  runs kernels on back to your stream with such a wait at the end of each call. When that wait is
  dropped, the call returns outputs computed from unfinished results, with no error. With the shared
  activation scratch on, the next pooled call, on any stream, can also start while those kernels
  still use the scratch: the pool's flag does not cover TensorRT's own wait. A call that replays a
  CUDA graph is not affected, since the recording turns that wait into a dependency inside the graph.
  An engine built with `max_aux_streams=0` has no auxiliary streams.

`torch_tensorrt::executorch_backend::CudaStreamGuard` was removed in Torch-TensorRT 2.14. Use
`CallerStreamGuard` instead; it is the same idea, shared by every CUDA delegate:

```cpp
#include <executorch/extension/cuda/caller_stream.h>

executorch::extension::cuda::CallerStreamGuard guard(stream);
module.forward(inputs);
```

### Trusted input

Treat every `.pte` and `.ptd` file as trusted input, like code. The engines in them run on the GPU,
and nothing checks them against a digest: the file format has none. A corrupted header is refused,
but corrupted engine bytes can load and return wrong answers.

### Load errors

- With no usable CUDA device, for example under `CUDA_VISIBLE_DEVICES=""`, the delegate reports
  itself unavailable, so loading returns `Error::NotFound`. The log says CUDA is unavailable and
  gives CUDA's reason.
- Loading returns `Error::MemoryAllocationFailed` when TensorRT runs out of memory while it
  deserializes the engine, applies the weight streaming budget, or creates the execution context.
  The log then shows the free and total GPU memory. Other TensorRT load failures return
  `Error::InvalidProgram`, with TensorRT's reason in the log.
- An engine loads only on the TensorRT version that built it, unless it was built version
  compatible. When TensorRT cannot read an engine, the log names the TensorRT version that exported
  it and the one the delegate runs on. A program exported before the export side recorded that
  version says so instead.
- An engine saved without its weights, for example compiled with
  `immutable_weights=False, strip_engine_weights=True`, is refused with `Error::InvalidProgram`,
  because this delegate cannot refit it. To check, the delegate asks TensorRT how many weight bytes
  the engine still holds, and refuses it when that is less than its total. An engine that had
  nothing to strip, or has no weights at all, loads. A stripped engine saved again as it is stays
  refused. Saved again without `SerializationFlag::kEXCLUDE_WEIGHTS` and not refitted first, it no
  longer counts as stripped and this check misses it, so refit before you save it again. For an
  ordinary engine, TensorRT logs one harmless warning each time it is deserialized, saying it was
  not built with `kSTRIP_PLAN`.

### Known issues

- **Coalesced programs with weights need one directory each.** A coalesced program is one split
  between TensorRT and ExecuTorch's CUDA backend. The CUDA backend always names its weight file
  `aoti_cuda_blob.ptd`, so a second export into the same directory overwrites the first one's
  weights. The first program can then return wrong answers with no error, or fail to load.
- **Loading a coalesced program again and again grows host memory**, by about 400 KB per load,
  run and drop. ExecuTorch's CUDA backend opens a compiled library on every load and never closes
  it. GPU memory does not grow, and a program with only TensorRT engines does not grow. Load once
  and keep the program if you can.
- **A coalesced program may fail on any GPU but the first**, with an illegal memory access. This
  was seen only with a program whose recorded device was edited by hand, not one exported for that
  device, so it is not confirmed. On a machine with several GPUs, prefer the first one for a
  coalesced program.

## Runtime options

The delegate reads these options. A load option applies to one `Module::load` call. A process
option applies to every program loaded after it is set with `executorch::runtime::set_option`.
The [deployment guide](https://docs.pytorch.org/TensorRT/user_guide/runtime_performance/executorch.html#runtime-options)
shows how to set both, from C++ or from Python.

| Option | Kind | Default | What it does |
| --- | --- | --- | --- |
| `use_cuda_graphs` | load and process, bool | the choice saved at export, else off | CUDA graph replay, below |
| `use_shared_activation_scratch` | process, bool | off | One scratch buffer per device, below |
| `use_shared_engines` | load, bool | on | Loads of the same engine share it, below |
| `weight_streaming_budget` | load, bytes as a decimal string or an int | the budget saved at export, else TensorRT's automatic one | GPU bytes for each engine's weights |

A load option of the wrong type fails the load, and a process option of the wrong type fails
`set_option`. An int budget must be smaller than 2^31 bytes (2 GiB), so pass a larger one as a
string. `set_option` returns `Error::NotFound` when the delegate is not linked into the binary, and
`Error::InvalidArgument` for `use_shared_engines`, which is a load option only. It ignores keys it
does not read, including `weight_streaming_budget`.

### CUDA graph replay

With replay on, the delegate records an engine's kernel launches once as a CUDA graph, and then
replays the whole engine with one launch. It helps engines with fixed shapes that launch many
short kernels.

Each engine reads the setting when it loads, so a later change does not affect engines already
loaded. The first match wins:

1. The `use_cuda_graphs` load option.
2. A process option set to `false`.
3. The choice saved at export with `use_cuda_graphs=` in `torch_tensorrt.save()` or
   `torch_tensorrt.executorch.export()`.
4. The process option, which is off if it was never set.

How it runs: the first call with a set of input shapes runs normally, the second records the graph
and launches it, and later calls replay it. When the second call brings the buffers of the first,
the graph is on those buffers, except the ones that moved twice (see below), and later calls with
the same buffers replay it and copy only the ones that moved twice. A buffer the delegate copies
without replay, such as host memory on a GPU that does not read host memory directly, pinned or not,
memory not aligned to 256 bytes, or an input not in row-major order, is still copied. A call of an
engine that uses the shared activation scratch does not wait while another engine loads, is
destroyed or records. It runs normally, and a later call records. A stream of another regular CUDA
context is the exception (see below).

Keep each input and output in the same buffer from call to call, as ExecuTorch's memory planning
does, and as a caller that reuses its device tensors does. Each input and output goes on the
caller's buffer once a call brings the same buffer for it as the call before it. Until then it goes
on a GPU buffer of its own, one for each graph, and every call after the first copies it in or out.
When an input or output the graph reads or writes in place changes, that call records again on the
new buffer. When the same input or output changes a second time, for any shapes, that graph stops
following it, also after the shapes or the profile change: it records that input or output on a
buffer of its own, and every call copies it. Buffers that change in the same call as the shapes or
the profile are not counted, since new shapes record again. The others stay in place, so inputs
that never move, such as weights passed as inputs, are not copied even when an output moves on every
call. An aliased output and the input it updates never go on buffers of their own (see below). The
plain graph and the graph of each green context count their own changes. For an engine with few
kernels, or with large inputs and outputs, these copies can cost more than they save. So a caller
that moves its buffers on every call, or alternates two sets, records once for each set of shapes in
each graph, as one that keeps them does, and both first replay on the 3rd call, unless the engine
has aliased outputs. Inputs and outputs that change at different calls each count on their own, so N
of them that change one after another can cost up to 3N+1 recordings for one set of shapes in each
graph, apart from an aliased output and its input. More can come from each growth of the shared
scratch, which also adds a call without a graph, from a call on a stream of another regular CUDA
context (see below), and from a recording that fails, or that a call on the shared scratch skips
while another engine loads, is destroyed or records.

CUDA allows a green context handle on one CPU thread at a time. The delegate takes a lock around
its own calls on the handle, but your threads do not take that lock, so do not use the same green
context handle from another thread while a call runs on one of its streams.

A graph runs its kernels in the CUDA context it was recorded in, so a green context's calls keep a
graph of their own, recorded in that green context, and its replays stay on the green context's SMs
(checked with TensorRT 11.1, 11.4 and 11.5). In calls without a graph, kernels that TensorRT runs on
auxiliary streams it creates itself stay in the green context with TensorRT 11.4 and newer, which
creates those streams in the green context of the stream it is given.
TensorRT 11.1 and older create them outside it, so their kernels can run on any SM. With those
versions, build the engine with `max_aux_streams=0` to keep all of its kernels on the green
context's SMs. TensorRT 11.2 and 11.3 were not checked. With them, build with `max_aux_streams=0`
and destroy the engine before its green contexts.
An engine keeps such a graph for each of up to 4 green contexts, and one for plain streams, so a
caller that uses both, or up to 4 green contexts in turn, replays on each. These graphs share one
record of the engine's input shapes, so they replay only while every caller passes the same shapes:
a call with other shapes starts every graph over, not only its own. A fifth green context takes the
place of the one called longest ago, and a green context whose graph was replaced starts over: a
warm-up call, then a recording on its next call. So a caller that makes one call on each of more
than 4 green contexts in turn never replays. A caller may free its own buffers after any call,
since a later call on other addresses records again or copies.

Destroy the engine before the regular CUDA context it was loaded in, and before the green contexts
it ran on. A call after the load context is destroyed can crash, also when a new context was given
the destroyed one's handle. TensorRT requires a green context to outlive every CUDA graph recorded
in it, and the engine keeps a green context's graph until the engine is destroyed or a newer green
context takes its place. With TensorRT 11.4 and newer, an engine with auxiliary streams needs this
order even with replay off: TensorRT makes those streams in the green context it runs in, and
destroying the engine after that context logs a "context is destroyed" error.

An engine loaded while a green context is current is created in the device's primary context, which it
keeps until it is destroyed, so that green context may be destroyed first if the engine never runs
on its streams. Only the owner changes: calls still run on the stream they are given, in its
context. This needs a CUDA 12.5 or newer driver, since only its cuStreamGetCtx_v2 reports that a
green context is current: with an older one the engine is created in that green context.

Some calls do not replay:

- A change of input shapes, or of the optimization profile, records again.
  A growth of the shared activation scratch below runs one call without a graph, then records again
  on the same buffers as before. A loop that changes shape or profile on every call never replays.
- A GPU without stream-ordered memory, or a driver older than CUDA 12.5, never replays. The delegate
  logs the reason.
- An engine with aliased outputs, such as one that updates a KV cache in place, does not replay
  while the cache keeps moving. See below.
- A green context stream while a regular context other than its device's primary one is current,
  and a plain stream while a green context is current, take the ordinary path, and the recorded
  graphs are kept.
- A stream on another device fails, with or without replay. So does a stream from a regular CUDA
  context other than the one the engine was loaded in, except that, while the stream's own context
  is current, the engine's own graph replays on it. When that caller brings another buffer for any
  input or output the graph reads or writes in place, an engine without aliased outputs records
  again in its own context, on buffers of its own, and from then on every call of the engine that
  replays on a plain stream, its own included, copies the inputs in and the outputs out until its
  shapes or its profile change. When that recording cannot go ahead (the engine's own context has
  not run the shapes yet, or the recording fails), the call fails with an error that says why. The
  engine's own calls keep their graph, unless that call brought new shapes, which drop it. The
  buffers the delegate keeps for such a call are allocated in the engine's context, so that other
  context may be destroyed first.
- An engine on the shared activation scratch fails on a stream of another device or of another
  regular CUDA context than the one it was loaded in, with or without replay. Such a call fails
  before it sets its shapes or claims the shared scratch, and the engine keeps its graphs. Green
  context streams of its device run when it was loaded in the device's primary context. The scratch
  and its completion event are one per device, made in the context of the device's first pooled
  call, so load every pooled engine on a device in the same regular context. A pooled engine loaded
  in another one fails before it runs. Keep that context alive while the process uses the scratch:
  the scratch, and every larger buffer it grows into, is made in it. With a driver older than CUDA
  12.5, that context is a green context when the first pooled engine was loaded while one was
  current, so keep that green context alive too. The check on the stream uses cuStreamGetCtx_v2,
  which CUDA 12.5 added, so with an older driver a call on a stream of another device or context
  still fails, but only later, after it claims the scratch.
- After three failed recordings for one set of shapes, the engine logs an error and stays on the
  ordinary path until its shapes or its profile change. Each graph counts its own, and a green graph
  that gives up its place to a newer green context starts over.

Engines on the shared activation scratch replay too.

**Engines that update a cache in place.** An engine with aliased outputs writes an input in place
and returns it, such as a decoder step that updates its KV cache. The delegate keeps that input and
its aliased output on the caller's buffer, never on a buffer of the graph's own, since that would
copy the whole cache on every call. Its other inputs and outputs follow the rules above. The cache
buffer follows these rules:

- While it moves, calls run without a graph. The first call that brings the same buffer as the
  call before it records again on it. After 32 calls in a row that each move it, the engine logs
  that.
- A move to another buffer than the one of the last recording under the current shapes counts. A
  move that comes with new shapes or a new profile does not, since those record again.
- At the second counted move with fewer than 32 calls in between, the engine runs without a graph
  and logs that. Once 32 calls pass without a counted move, the count starts over and the engine
  records again.
- Plain streams and each green context keep their own count. A green context's count starts over
  when its graph is dropped to make room for another green context.

Some examples:

- A decode loop with ExecuTorch's memory planning keeps the cache in place. It records on its 2nd
  call with a set of shapes and replays while the shapes stay the same. A new token or position
  tensor on every call goes through a buffer of the graph's own, as for any engine, so decode still
  replays.
- With one set of buffers for prefill and another for decode, decode replays in every round, also
  when the last prefill chunk has the decode shapes.
- A one-token prompt on the prefill buffer has the decode shapes, so it moves the cache and counts.
  A second one within 32 calls stops recording for at least 32 calls.
- A new cache for each conversation, or a server that switches between cache slots every few
  hundred tokens, costs one call without a graph and one recording at each switch, and replays in
  between.
- A loop that switches caches on every call never records. One that switches every few calls
  stops recording at its second switch.

An updated input that the engine also returns in a separate output tensor is copied into that
tensor after every call, replay or not.

A call on a stream of another regular CUDA context replays such an engine's graph only when it
brings the buffers the graph reads and writes in place. Otherwise it fails with an error that says
why.

**When recording is unsafe.** The delegate keeps its own engine loads and destroys from overlapping
a recording. It cannot protect against the rest of the process. While a recording runs, these are
unsafe on any thread:

- creating or destroying a TensorRT engine or execution context outside this delegate,
- a whole device sync, such as `cudaDeviceSynchronize()` or `torch.cuda.synchronize()`. Loading a
  program with ExecuTorch's CUDA backend can make such a sync too.

Recording can happen at any time in an engine's life, for example on its first larger shape. Leave
replay off when other threads may do any of these things. A call of an engine with replay on cannot
be recorded into a CUDA graph of your own: it fails with `Error::NotSupported`.

### Shared activation scratch

Every TensorRT execution context keeps its own scratch memory for intermediate results. A model
lowered to many small engines pays for that many times, and can run out of GPU memory on the
number of engines alone. With the `use_shared_activation_scratch` process option on, the contexts
created after it share one buffer per device. The buffer grows to the largest size any call has
needed, so you save the sum of the separate sizes minus the largest one. An engine that needs no
scratch at all stays out of the pool.

```cpp
#include <executorch/runtime/backend/interface.h>

using namespace executorch::runtime;

BackendOptions<1> options;
options.set_option("use_shared_activation_scratch", true);
// RTX builds use "TensorRTRTXBackend" as the backend name.
const Error error = set_option("TensorRTBackend", options.view());
```

Set it before you load the methods that should use the pool. Load every pooled engine on a device in
the same regular CUDA context, and keep that context alive while the process uses the pool, with
replay on or off; [CUDA graph replay](#cuda-graph-replay) has the detail. What it costs:

- **No parallelism between pooled calls on one device.** The delegate holds a per-device lock from
  claiming the buffer until the work is queued and marked. Two pooled calls can be submitted from
  two threads, on one stream or two, but they never run at the same time on the device. Each call's
  stream waits for the call before it on the pool's CUDA event and also on a small flag in GPU
  memory that the pool owns: NVIDIA drivers 580 and 595 were seen to drop a stream's wait on an
  event while another thread used the same stream, and the wait on the flag is not dropped. A GPU
  without 64-bit stream memory operations has no flag, so there the delegate holds the lock until
  the call has finished, and the next pooled call queues its work only after that.
- **Each pooled call takes a few microseconds longer.** Where the GPU has the flag, the wait on it
  protects the handoff between pooled calls from the dropped event wait above, whether or not another
  thread shares a stream. It does not cover the wait TensorRT joins its auxiliary streams with; see
  the note on threads that share a stream. On an
  H100 it adds about 4 microseconds per call against the event wait alone, and keeping the event
  wait beside it adds about 0.3 microseconds more.
- **A pooled call waits for the pooled call before it.** Do not hold back the work of one pooled
  call, for example with a host function on its stream, until a later pooled call returns. The
  later call then never returns.
- **The buffer never shrinks.** The largest size ever needed stays allocated until the process
  exits. Whether an engine asks for the size its current shapes need, or for the most its profile
  allows, is decided when TensorRT builds it.
- **No CUDA graph capture of a pooled call.** See
  [Capturing a pooled call into a CUDA graph is not supported](#capturing-a-pooled-call-into-a-cuda-graph-is-not-supported).
- **No `cudaDeviceReset()`.** The pool keeps its buffer, an event, a stream and the handoff flag for
  the life of the process. Do not reset a device that ran a pooled engine.

With `use_cuda_graphs` on as well, an engine that copies through buffers of its own, as described
above, keeps them apart from the pool.

#### Capturing a pooled call into a CUDA graph is not supported

A pooled call whose stream is being captured fails with `Error::NotSupported`. The handoff from one
pooled call to the next waits on an event recorded outside the capture, and that wait fails with
`cudaErrorStreamCaptureIsolation` and invalidates the capture in every capture mode. The handoff
also waits on the pool's flag and then writes it. A capture records those into the graph, so a
replay would write an old value to the flag, and every later pooled call on that GPU would wait
forever. A growth of the buffer adds a `cudaMalloc` and a host wait, which invalidate a global or
thread-local capture. Without the refusal, you would learn of these only when
`cudaStreamEndCapture` returns `cudaErrorStreamCaptureInvalidated`, or from a hang.

- The check runs before anything in the call that could break the capture.
- If the query fails for another reason, such as an earlier fault on the device, the call fails
  with `Error::InvalidProgram` and that fault's message instead.
- Every call checks only its own stream, except a call on the legacy default stream, which is
  refused while another blocking stream captures. Otherwise a capture on another stream is not caught.
  So do not overlap `execute()` with a global capture of another stream on any thread, or with a
  thread-local capture of another stream on the calling thread. This holds also with the option off
  or for an engine that needs no scratch. These calls in `execute()`, for example, can invalidate
  the capture:
  - its final `cudaStreamSynchronize`;
  - the `cudaMalloc` that grows a staging buffer, and the `cudaFree` of the buffer it replaces;
  - the `cudaFree(nullptr)` it makes before a call on a default stream, before a call of an engine
    that replays CUDA graphs, and before a switch of optimization profile. It makes this call only on
    a thread with no current CUDA context.

  So on a thread with a context current, the call can queue the engine before it is refused. A thread
  has one once it has called `cudaSetDevice` or allocated, copied or launched work, or once `execute()`
  has switched devices, checked a pooled call, or checked a call on the legacy default stream.
  Before it returns its error, `execute()` waits for what it queued, so none of it is still running.
  The exception is a call on the legacy default stream (`nullptr` or `cudaStreamLegacy`), where the
  capture refuses that wait too, so the engine can still be running when the error returns.
  Its outputs, and any input the engine updates in place, may then already be written, so a retry
  runs those updates a second time.

None of this makes capturing a pooled call supported.

#### Capturing an unpooled call

A call of an engine that does not use the pool can be recorded into a CUDA graph that the caller
captures on the stream it selected with `CallerStreamGuard`. `execute()` then queues the engine and
returns without its final wait, and the engine runs when the graph is launched. Python callers
cannot do this yet: in ExecuTorch 1.6 and earlier, the Python `execute()` allocates its outputs
with `cudaMalloc`, or waits for the whole GPU, and a capture refuses both.

- Pass inputs and outputs in device memory or in pinned host memory (`cudaHostAlloc`). Unless the
  GPU uses the host's page tables, as on Grace Hopper, a call with pageable memory fails with
  `Error::NotSupported`. Recording with pageable memory on such a GPU has not been tested. The host
  code of the method, for example an operator that no delegate takes, runs once, during the capture,
  and not on a replay.
- Export the method with its inputs and outputs in device memory (`skip_h2d_for_method_inputs=True`
  and `skip_d2h_for_method_outputs=True`). A default export puts an `et_copy::_h2d_copy` before the
  delegate, which refuses an input in device memory, and an `et_copy::_d2h_copy.out` after it, which
  waits for the stream, which a capture refuses. A zero-copy KV export (`zero_copy_kv=True`) refuses
  `skip_h2d_for_method_inputs`. For one, set only `skip_d2h_for_method_outputs=True` and pass the
  method's own inputs in pinned host memory: the `et_copy::_h2d_copy` then queues a copy from it on
  the selected stream, which the capture records. The engine updates the caches in place on every
  replay. A whole zero-copy KV program has not been recorded in a test yet.
- Run the method right before the capture, outside it, with the same buffers and shapes. TensorRT's
  first run after a shape change does setup work that a capture must not record. During the
  capture, a call fails with `Error::NotSupported` before it records anything, and the capture stays
  valid, when it needs a larger buffer of the delegate, a switch of optimization profile, or other
  shapes than the last call outside a capture. This holds in every capture mode,
  `cudaStreamCaptureModeRelaxed` too, since CUDA does not report the mode of a capture. It holds
  for the delegate call, not for the whole method: GPU work the method recorded before that call
  stays in the graph, and running the method again in the same capture records that work twice.
  So after a refused `method.execute()`, end the capture and discard its graph, unless nothing
  ran before the refused call.
- After any other error from a call during the capture, end the capture and discard its graph. The
  staging copies that call bound are kept until the program is destroyed, as for a recorded call.
- Select the capturing stream itself. A call on the legacy default stream while another blocking
  stream captures fails with `Error::NotSupported`, because work there would invalidate that
  capture. While only non-blocking streams capture, a call on the legacy stream is not refused and
  not recorded, but its final wait still invalidates a capture the calling thread began, in
  `cudaStreamCaptureModeThreadLocal` too.
- If other threads use the legacy default stream during your capture, for example for `cudaMemcpy()`,
  or call an engine with replay on, no stream in the capture may be blocking. So capture on a
  non-blocking stream (one from `cudaStreamCreate()` is blocking), and build the engine that you
  record with `max_aux_streams=0`, since the auxiliary streams that TensorRT creates are blocking.
  Otherwise the other thread's call can fail, your capture ends, and the process can crash or hang.
- An engine whose internal sizes depend on its data, such as one with a `NonZero` layer (what
  boolean mask indexing becomes), cannot be recorded: TensorRT allocates memory and waits inside
  every run of it, which invalidates the capture.
- Keep the method loaded, and its shapes, buffer addresses and optimization profile unchanged, while
  the graph is in use, and destroy the program only after no replay can run. The graph uses memory
  the delegate owns: the engine's activation memory, and a staging copy of any input or output that
  cannot be bound directly. A call with other shapes changes what that memory holds, so the graph is
  right only for the shapes it was recorded with. Even so, a later call that outgrows a staging copy
  a recorded call bound does not free it. The delegate keeps it until the program is destroyed, even
  after the graph is gone, so a replay never writes to freed memory. So recording again after each
  growth adds memory each time, also for a caller that keeps the rule above. Growing a kept copy
  doubles it, and only to the size the call needs when the doubled size cannot be allocated. An
  input's copy never grows past the most its optimization profile admits. An output's copy has no
  such limit, so it can reach almost twice the largest output. So recording after each small growth
  keeps a few copies, not one per size. Destroy and load the program again to release them.
- Do not run the method while a replay of the graph may still be running. Do not run two replays
  that recorded the same method at once either, for example from two captures, or from one graph
  instantiated twice. They all use that memory.
- Prefer `cudaStreamCaptureModeThreadLocal`. Under `cudaStreamCaptureModeGlobal`, a call of this
  delegate on another stream, from any thread, can invalidate the capture. In either mode, while the capture
  is open, other threads should not load or destroy a TensorRT program or context, or synchronize
  the whole device.
- A call on a capturing stream is recorded whichever thread began the capture, and returns
  `Error::Ok` before its outputs are written. So do not share the selected stream with a thread that
  may capture it.
- On TensorRT-RTX, keep all weights resident. A call of an engine that streams weights fails there
  with `Error::NotSupported`, since TensorRT-RTX cannot record it.
  A call that TensorRT-RTX reports it cannot capture, which can happen after it specializes kernels
  again, fails with `Error::NotSupported`. Recording on TensorRT-RTX has not been tested.
- Load these engines with `use_cuda_graphs` off. An engine that replays CUDA graphs of its own
  refuses such a call with `Error::NotSupported`, because later calls replace the buffers those
  graphs use.

#### How the pool grows

The delegate asks each engine for its scratch size on every `execute()`, after the input shapes are
bound. An engine whose answer does not change with the shapes grows the pool at most once, on its
first run, so running the largest such engine first leaves one allocation. An engine whose answer
does change can grow it on any call that needs more than every call before it. Which kind an engine
is gets decided when TensorRT builds it, for example by the `kRUNTIME_ACTIVATION_RESIZE_10_10`
preview feature.

A growth frees the old buffer before `execute()` returns, without holding the per-device lock: it
waits on the host for the last call that used the buffer, queues `cudaFreeAsync` on a stream the
pool owns, and synchronizes that stream. The host wait is a whole inference with no time limit, so
if work queued ahead of that call is released only after this thread returns, the call never
returns. Measured on an A100 with CUDA 13.0, with 512 MiB behind a 10 ms call and a host function
parked for 1500 ms on an unrelated stream:

- A device-wide `cudaFree` waits for the whole device: 1500.8 to 1501.4 ms.
- The pool's own stream waits only for the buffer's work: 10.6 to 11.7 ms.
- The caller's stream does not work. A `cudaFreeAsync` of `cudaMalloc` memory gives the bytes back
  only at the next synchronize of that stream, and a caller that keeps its data on the GPU may
  never synchronize it. Measured, 4 GiB queued that way stayed lost for the life of the process,
  and a growth sequence of 8, 16, 24 and 32 GiB ran out of memory on the fourth step.

Where the device has no stream-ordered allocator, or the pool's stream could not be created, the
growth falls back to a device-wide `cudaFree`.

A call whose shapes need no scratch still needs a buffer installed, because `enqueueV3` refuses a
context with none when its engine needs scratch for any shape. Against an empty pool such a call
allocates the one-byte minimum, not the engine's figure for its whole profile, because the pool
never shrinks: on one dynamic test engine that figure is 4 MiB, against 128 KiB for the next real
call. Each call also installs its own size rather than the pool's capacity. TensorRT refuses a
buffer smaller than the bound shapes need, and the delegate then fails the call with
`Error::InvalidState` instead of running on a buffer it may have freed.

Some engines cannot tell their size for the bound shapes before their first run. One example is an
engine with a boolean mask assignment such as `y[mask] = x[mask]`, where the number of selected
elements depends on the data. TensorRT reports an error for that query, and the delegate then uses
the upper bound for the engine's optimization profile, which is no more than the engine
allocates for itself with the option off. The first time this happens in a process, it logs two lines
at the Info level, the second with TensorRT's reason.

### Shared engines

Loading the same program twice in one process, for example once per robot arm, keeps one
TensorRT engine in GPU memory instead of two. Loads share an engine when they have the same engine
bytes, the same device, and the same requested weight streaming budget. Each load still creates its
own execution context, buffers and lock, so two loads of one engine can run at the same time from
two threads, unless both use the shared activation scratch.

Measured on an 8 GB Jetson Orin Nano, loading one robot policy a second time took 806 MiB more GPU
memory without sharing, and 122 MiB more with it. Inference speed did not change. To find a match,
every load hashes the engine bytes, which takes about 0.15 seconds per GB on a Jetson AGX Thor and
0.25 seconds per GB on the Orin Nano.

- The hash does not resist deliberate collisions, so every program in the process must be trusted.
- The weight streaming budget belongs to the engine, so a load that asks for a different budget
  gets its own engine. With no budget requested, the first load's automatic budget is kept.
- The engine is freed when the last load that uses it is destroyed.

Set the `use_shared_engines` load option to `false` to keep one program's engines private, for
example to compare memory, or when loads run under different CUDA driver contexts on one device,
which sharing does not tell apart. A private load does not hash the bytes.

### Engines in a .ptd file

A program exported with `external_engine_data=` keeps its engines in a `.ptd` file
next to the `.pte`. Load it with that file, for example
`Module module("model.pte", "model.ptd");`. Without the file, or with one that lacks the engine,
loading returns `Error::InvalidExternalData`. A program whose engines share `aoti_cuda_blob.ptd`
with the CUDA backend can fail first in that backend, with `Error::NotFound`. Each engine is
stored under a key made from its SHA-256 hash, but the key is only a name: nothing checks the
engine against it.

### Optimization profiles

An engine exported with several optimization profiles, for example one for
decoding one token at a time and one for a long prompt, runs one profile at a time. A C++ host
picks it for each call with `OptimizationProfileGuard` from
`torch_tensorrt/executorch/TensorRTBackend.h`:

```cpp
#include <torch_tensorrt/executorch/TensorRTBackend.h>

using torch_tensorrt::executorch_backend::OptimizationProfileGuard;

constexpr int32_t kDecodeProfile = 0;  // same order as the profiles at export
constexpr int32_t kPrefillProfile = 1;

{
  OptimizationProfileGuard guard(kPrefillProfile);
  module.forward(prefill_inputs);
}
{
  auto guard = OptimizationProfileGuard::automatic();  // chosen from the input shapes
  module.forward(inputs);
}
```

- Without a guard, every engine runs profile 0. An input outside profile 0's range fails with
  `Error::InvalidArgument`, and when the engine has more profiles the message says so.
- A pinned index runs that profile, and an index the engine does not have fails the call. The one
  exception is an engine with a single profile and a pin above 0: it runs profile 0 and logs that
  once. A negative index always fails.
- `automatic()` keeps the current profile while the inputs fit it, and otherwise takes the lowest
  index that fits. Where ranges overlap, the choice depends on earlier calls, so pin when it
  matters.
- The guard belongs to the thread that made it, and a nested guard restores the outer one when it
  ends. Every TensorRT engine in the method reads the same index, so pin by index only when the
  engines were built from one list of profiles.
- Each load keeps its own active profile, so loads that share an engine switch on their own. A
  switch drops the load's recorded CUDA graph.
- The header is `cpp/include/torch_tensorrt/executorch/TensorRTBackend.h` in the source tree, and
  `torch_tensorrt/include/torch_tensorrt/executorch/TensorRTBackend.h` in `libtorchtrt.tar.gz`. The
  wheel ships no header. On Linux, an application can compile against the header, which also needs
  the TensorRT headers, and link the wheel's delegate. On Windows, the wheel's library does not
  export the guard. Python cannot choose a profile.


### TensorRT-RTX engines

The same delegate sources can be built against TensorRT-RTX 1.7 or newer. First
build the ExecuTorch core runtime as described in **Standalone archive** above,
keeping `EXECUTORCH_ROOT` set to that source checkout. Then run from the
Torch-TensorRT repository root, pointing `EXECUTORCH_EXTENSION_CUDA_LIBRARY` at
the prebuilt shared `libextension_cuda.so` (for example, the one shipped in
`libtorchtrt.tar.gz`):

```sh
cmake -S cpp/src/torch_tensorrt/executorch -B build/et-rtx \
  -DEXECUTORCH_ROOT="${EXECUTORCH_ROOT}" \
  -DEXECUTORCH_EXTENSION_CUDA_LIBRARY=/path/to/libextension_cuda.so \
  -DTORCH_TENSORRT_EXECUTORCH_USE_RTX=ON \
  -DTensorRTRTX_ROOT=/path/to/TensorRT-RTX
cmake --build build/et-rtx --target executorch_trt_backend -j
```

An RTX build registers `TensorRTRTXBackend`; a standard build registers
`TensorRTBackend`. RTX applications must pass `"TensorRTRTXBackend"` to
`executorch::runtime::set_option`, including in the option examples above and in
`TensorRTBackend.h`. For example:

```cpp
const Error error = set_option("TensorRTRTXBackend", options.view());
```

Export automatically selects the backend matching the active
Torch-TensorRT compiler. Engine blobs record the family and use distinct `RX01`,
`RX02`, and `RX03` signatures. Engines cannot be exchanged between the two runtimes.

RTX contexts use eager dynamic-shape specialization and disable RTX's internal
CUDA graphs, so the delegate owns capture/replay. If RTX reports that the stream
is not capturable, the delegate logs once and defers new recordings until the
input shapes or optimization profile change. Existing graphs can still replay.
Persistent RTX runtime-cache files are not
exposed by this initial integration. TensorRT plugins and lean runtimes are not
used by the RTX delegate. The existing output-allocator and refitting restrictions
also apply to RTX exports.
