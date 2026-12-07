/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <NvInfer.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <executorch/runtime/core/error.h>

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>

namespace torch_tensorrt {
namespace executorch_backend {

struct EngineHandle;

// The driver function `name` at `cuda_version`, which selects its ABI, so pass the version in the name
// of Function, for example PFN_cuStreamGetCtx_v12050 and 12050. Null when the driver lacks it.
template <typename Function>
Function driver_entry_point(const char* name, int cuda_version) {
  void* entry = nullptr;
  if (cudaGetDriverEntryPointByVersion(name, &entry, cuda_version, cudaEnableDefault) != cudaSuccess ||
      entry == nullptr) {
    cudaGetLastError();
    return nullptr;
  }
  return reinterpret_cast<Function>(entry);
}

// Makes `context` current on this thread until the end of the scope, when `needed`.
class ContextScope {
 public:
  ContextScope(CUcontext context, bool needed) {
    if (!needed) {
      ok_ = true;
      return;
    }
    static const auto push = driver_entry_point<PFN_cuCtxPushCurrent_v4000>("cuCtxPushCurrent", 4000);
    pushed_ = push != nullptr && push(context) == CUDA_SUCCESS;
    ok_ = pushed_;
  }
  ~ContextScope() {
    static const auto pop = driver_entry_point<PFN_cuCtxPopCurrent_v4000>("cuCtxPopCurrent", 4000);
    CUcontext popped = nullptr;
    if (pushed_ && pop != nullptr) {
      pop(&popped);
    }
  }
  ContextScope(const ContextScope&) = delete;
  ContextScope& operator=(const ContextScope&) = delete;
  bool ok() const {
    return ok_;
  }

 private:
  bool ok_ = false;
  bool pushed_ = false;
};

// Loads and destruction share this lock. A recording takes it exclusively for its capture window, and a
// call from another regular context from before it sets up the graph's own buffers.
std::shared_mutex& cuda_graph_capture_mutex();

// enqueueV3, logging the error the delegate reports when TensorRT refuses the enqueue.
::executorch::runtime::Error enqueue_plain(nvinfer1::IExecutionContext& context, cudaStream_t stream);

// Records a TensorRT enqueue into a CUDA graph and replays it: on the caller's buffers while they
// stay put, and on buffers of its own for the ones that keep moving, except an aliased output and its input.
class ExecutionGraph {
 public:
  ExecutionGraph() = default;
  ExecutionGraph(const ExecutionGraph&) = delete;
  ExecutionGraph& operator=(const ExecutionGraph&) = delete;
  ~ExecutionGraph();

  // Calls in a row without a counted move of an aliased output or its input, after which their moves count from zero
  // again. A recording costs about what 4 replays save, so a buffer that moves this rarely pays its recordings back
  // many times over.
  static constexpr int kSettledCalls = 32;

  // Requires the engine's device and a context to be current and the handle lock to be held. The
  // caller drains the stream before it releases that lock. addresses and binding_bytes hold one
  // entry per binding, the inputs and then the outputs, and the context must hold those addresses
  // on entry. scratch is the pooled activation scratch this call installed on the context, or null
  // when it installed none. The caller holds the pool's claim until the stream is drained or the
  // enqueue is recorded on the pool's handoff event and flag, so the buffer stays live for the work
  // submitted here. With scratch set, a call never waits for cuda_graph_capture_mutex(): if it is
  // taken, recording moves to a later call. The context may hold other addresses on return. A
  // change of input shapes or of the optimization profile is seen only through handle.shape_epoch.
  // Returns Ok after submission, before the stream is drained.
  ::executorch::runtime::Error enqueue(
      EngineHandle& handle,
      cudaStream_t stream,
      const std::vector<void*>& addresses,
      const std::vector<size_t>& binding_bytes,
      const void* scratch);

  // Whether the graph for the context of the last call that could replay is recorded.
  bool is_captured() const {
    return last_graph_->graph_exec_ != nullptr;
  }

 private:
  // enqueue() once the stream's context is known. A call from another regular context still records in the
  // engine's context.
  ::executorch::runtime::Error enqueue_in(
      EngineHandle& handle,
      cudaStream_t stream,
      const std::vector<void*>& addresses,
      const std::vector<size_t>& binding_bytes,
      const void* scratch,
      CUcontext stream_context,
      CUgreenCtx stream_green);
  void drop_graph();
  void reset_graph();
  void release_buffers(cudaStream_t stream);

  std::vector<void*> buffers_;
  std::vector<size_t> capacities_;
  // The binding addresses the graph was recorded on.
  std::vector<void*> recorded_;
  // The caller's addresses on the previous call in this graph's context: the engine's own, or the green
  // context of a green context's graph.
  std::vector<void*> previous_;
  // Borrowed: any growth of the pool frees it, this engine's own included. Compared, never
  // dereferenced. A later buffer at the same address keeps the graph safely, since the pool always
  // hands over at least what these shapes need.
  const void* scratch_ = nullptr;
  uint64_t shape_epoch_ = 0;
  cudaGraphExec_t graph_exec_ = nullptr;
  int failed_captures_ = 0;
  // Times the caller's address of each binding moved away from a recording on it, across shapes and profiles. A
  // recording under other shapes does not count. For an aliased output and its input, a move at a growth of the
  // shared scratch counts too, and so does one between calls that run without a graph, and the count starts over
  // after kSettledCalls calls without such a move.
  std::vector<int> moves_;
  // Calls in a row in this graph's context without a counted move of an aliased output or its input.
  int settled_calls_ = 0;
  // Calls in a row in this graph's context that ran plainly because an aliased output or its input moved, so a cache
  // that never stays put is logged.
  int moving_calls_ = 0;
  // The bindings the graph records on buffers_, which every call copies in or out. The others stay on the
  // caller's addresses, so an input that stays put, such as a weight, is not copied while an output that moves on
  // every call is. A binding goes on buffers_ once its address moved away from a recording on it twice, which
  // lasts across changes of shapes and profile, or while staged_until_repeat_ holds it. A recording for a call
  // from another regular context puts every binding on buffers_. An aliased output and its input never go on
  // buffers_: their calls run plainly while that would be needed.
  std::vector<bool> staged_;
  bool warmed_up_ = false;
  bool capture_failed_ = false;
  // RTX refused recording for these shapes/profile. Keep any cached graph available for replay,
  // but do not retry recording until shape_epoch changes (including across scratch growth).
  bool capture_refused_ = false;
  // Buffers of this graph could not be allocated for these shapes. So while no graph is recorded, a call that moves
  // any binding read in place runs plainly instead of staging it, until a call repeats them all.
  bool own_buffers_failed_ = false;
  // Recording goes to buffers_ for the bindings a call brought at other addresses than the call before it,
  // while no graph is recorded. Each goes back to the caller's address at the first call from this graph's own
  // context that repeats the previous call's address for it, or first warms up again when the shared scratch
  // pool has grown. A recording for a call from another regular context ends this.
  bool staged_until_repeat_ = false;
  // The graphs of green context calls, by green context id, most recently called first. This one
  // serves plain contexts.
  std::vector<std::pair<unsigned long long, std::unique_ptr<ExecutionGraph>>> greens_;
  const ExecutionGraph* last_graph_ = this;
};

} // namespace executorch_backend
} // namespace torch_tensorrt
