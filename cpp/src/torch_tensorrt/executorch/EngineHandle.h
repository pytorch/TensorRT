/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * Private state of a TensorRT ExecuTorch delegate.
 *
 * This header is deliberately not installed. EngineHandle grows fields as the
 * backend gains features, so keeping it out of the public API means a new
 * header can never disagree about its layout with an already-built backend
 * archive.
 */
#pragma once

#include "torch_tensorrt/executorch/OptimizationProfileSelection.h"
#include "torch_tensorrt/executorch/TensorRTBackend.h"

#include <NvInfer.h>
#include <cuda.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace torch_tensorrt {
namespace executorch_backend {

class ExecutionGraph;

struct EngineHandle {
  EngineHandle();
  std::unique_ptr<ExecutionGraph> execution_graph;
  // Shared with every other handle loaded with kSharedEnginesKey on from the same engine bytes, for
  // the same device and weight streaming request, so the weights are on the device once. The context
  // and everything below it stay this handle's own.
  std::shared_ptr<nvinfer1::ICudaEngine> engine;
#ifdef TRT_MAJOR_RTX
  TRTUniquePtr<nvinfer1::IRuntimeConfig> runtime_config;
  // RTX engines built for caller stream capture require kUSER_MANAGED even
  // with pooling disabled. Keep their private scratch until context teardown.
  void* private_scratch = nullptr;
#endif
  TRTUniquePtr<nvinfer1::IExecutionContext> exec_ctx;
  std::vector<std::string> input_binding_names;
  std::vector<std::string> output_binding_names;
  ProfileTable profiles;
  std::vector<void*> cached_input_ptrs;
  std::vector<size_t> cached_input_sizes;
  std::vector<void*> cached_output_ptrs;
  std::vector<size_t> cached_output_sizes;
  // The buffers above that a call recorded into a caller's CUDA graph uses. When a later call outgrows one, it
  // moves to kept_for_graphs instead of being freed, until this handle is destroyed.
  std::vector<void*> recorded_buffers;
  std::vector<void*> kept_for_graphs;
  // What exec_ctx holds, so execute() skips the TensorRT call when a shape or an address is the one it
  // already gave. Setting an unchanged input shape still costs about half a microsecond, and an address
  // or inferShapes tens of nanoseconds, and most callers pass the same ones every time. An unknown shape
  // has nbDims -1 and an unknown address is null. Only this delegate may set shapes, addresses or the
  // profile on exec_ctx, or these go stale.
  std::vector<nvinfer1::Dims> bound_input_dims;
  std::vector<void*> bound_addresses;
  // Changes whenever exec_ctx's input shapes or optimization profile may have changed, so a recorded
  // CUDA graph can tell that the shapes it was recorded under are gone.
  uint64_t shape_epoch = 0;
  // shape_epoch at the last successful enqueue that was not recorded into a caller's CUDA graph, or UINT64_MAX
  // before the first. TensorRT's first enqueue after a shape change does setup work that a capture must not record.
  uint64_t uncaptured_enqueue_epoch = UINT64_MAX;
  // Whether inferShapes has succeeded since the shapes or the profile last changed.
  bool shapes_inferred = false;
  // What exec_ctx reports for each output's shape, read right after inferShapes succeeds, so a call whose shapes
  // did not change skips one TensorRT lookup by name per output.
  std::vector<nvinfer1::Dims> output_dims;
  size_t num_inputs = 0;
  size_t num_outputs = 0;
  // The ExecuTorch type of each binding, inputs then outputs, read once at init so execute() checks each
  // tensor without a TensorRT call. Undefined where ExecuTorch has no such type, so no tensor matches it.
  std::vector<::executorch::aten::ScalarType> binding_types;
  // Per output binding [0..num_outputs): index into input_binding_names of the
  // input it aliases (in-place KV-cache / user alias), or -1 for a normal output.
  // Built at init from the blob's aliased_io. Either way execute() binds the
  // aliased TRT output binding to its aliased input's binding, the caller's
  // pointer or, for an unaligned one, an aligned copy that execute() copies back,
  // so the engine's write lands in the caller's buffer; what differs is how the
  // .pte carries the buffer. Threaded: the buffer is both a delegate input arg
  // and a delegate output arg (the caller-owned mutable buffer's mutation slot),
  // and execute() reflects the result into that output EValue for ExecuTorch's
  // write-back copy_ to read. Elided -- zero-copy KV -- the buffer is an input
  // arg only, the delegate has no output for it, and execute() skips the
  // reflect: the in-place write already is the update.
  std::vector<int> output_aliased_input_idx;
  // Per input binding [0..num_inputs): true if any output aliases this input, so
  // its in-place (KV/user) update must land in the caller-owned storage. Built at
  // init from aliased_io; execute() uses it to reject a non-device-resident
  // aliased input, and to copy back the update of one it staged for alignment.
  std::vector<bool> input_is_alias_target;
  size_t num_aliased_outputs = 0;
  int device_id = 0;
  // The regular CUDA context current when exec_ctx was created. It owns the engine and the buffers execute()
  // keeps across calls; a call on a green context stream still runs in that green context. With a driver older
  // than CUDA 12.5, a green context current at load is recorded here instead.
  CUcontext context = nullptr;
  // That context's id, zero when the driver cannot report it. The driver can give a destroyed context's
  // handle to a new one, but never its id.
  unsigned long long context_id = 0;
  // The device's primary context, retained when a green context was current at load, so that context is
  // the one current while the engine and exec_ctx are created. Released when this handle is destroyed.
  CUcontext retained_primary = nullptr;
  // Whether this device can reach pageable host memory through shared host page tables, which is the
  // question the uses of this flag ask. A discrete card answers no: it can reach pageable memory, but
  // only by faulting pages in one at a time, so it takes the staged-copy path instead.
  bool pageable_host_access = false;
  // Whether kSharedActivationScratchKey was on at this handle's load. Such a context takes
  // its activation scratch from the shared per-device pool on every call, unless
  // claims_pooled_scratch below is false, in which case the engine needs none and
  // never claims from the pool at all.
  bool shared_scratch = false;
  // Whether this handle takes its activation scratch from the pool. Set at init
  // only where shared_scratch above is on, and then only where the engine reports
  // needing activation scratch under some shape; a handle loaded with the option
  // off keeps this false and says nothing about what its engine needs, because it
  // has its own private scratch either way. It is a predicate and not a size
  // because the size is not the amount to install while TensorRT can size the
  // bound shapes (pooled_scratch_bytes_for_shapes): enqueueV3 refuses a
  // kUSER_MANAGED context with no device memory once the engine needs any, however
  // little the shapes bound to a given call need, so execute() must hand such a
  // call some buffer -- but the engine's own figure covers every shape in the
  // profile, and installing it would size the pool for the largest of them.
  bool claims_pooled_scratch = false;
  std::mutex mu;
  // A pin this engine cannot honor is a property of the caller's guard, not of the
  // call, so it would otherwise be reported identically on every execute(). One
  // engine, one report: a decode loop must not turn it into a log flood.
  bool pin_ignored_reported = false;
  // Same reasoning: an unaligned buffer is usually the same view on every call.
  bool unaligned_io_reported = false;
  // And a program gives an input the same dim order on every call.
  bool reordered_input_reported = false;

  // setTensorAddress for binding `index`, inputs then outputs, unless exec_ctx already holds `address`.
  bool bind_address(size_t index, void* address);
  // Whether exec_ctx already holds `dims` for input `index`.
  bool holds_input_shape(size_t index, const nvinfer1::Dims& dims) const;
  // setInputShape for input `index`, unless exec_ctx already holds `dims` and `again` is false.
  bool bind_input_shape(size_t index, const nvinfer1::Dims& dims, bool again = false);
  // setOptimizationProfileAsync, after forgetting every shape and address exec_ctx holds and the active profile.
  bool switch_profile(int32_t profile, cudaStream_t stream);
  // Clears the record of bound addresses. Call it when exec_ctx may hold other addresses, so the next
  // bind_address sets each.
  void forget_bound_addresses();

  ~EngineHandle();
};

} // namespace executorch_backend
} // namespace torch_tensorrt
