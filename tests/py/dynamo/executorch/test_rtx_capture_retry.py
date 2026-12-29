# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the real capture state machine with CPU stand-ins for CUDA and RTX.

This covers retry/replay decisions, not CUDA capture or TensorRT inference.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]


def test_rtx_capture_refusal_waits_for_a_new_shape_epoch(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++ compiler")
    directory = ROOT / "cpp/src/torch_tensorrt/executorch"
    header = (directory / "ExecutionGraph.h").read_text()
    source = (directory / "ExecutionGraph.cpp").read_text()
    # Keep the production state and method bodies. Expose internals only to supply fake
    # context identities and inspect whether an existing graph survives a refused recording.
    declaration = header[
        header.index("class ExecutionGraph {") : header.rindex(
            "} // namespace executorch_backend"
        )
    ]
    declaration = declaration.replace(" private:", " public:")
    lifecycle = source[
        source.index("ExecutionGraph::~ExecutionGraph()") : source.index(
            "Error ExecutionGraph::enqueue("
        )
    ]
    enqueue = source[
        source.index("Error ExecutionGraph::enqueue_in(") : source.rindex(
            "} // namespace executorch_backend"
        )
    ]
    harness = tmp_path / "capture.cpp"
    harness.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>
#define TRT_MAJOR_RTX 1
using cudaStream_t = void*;
using CUcontext = void*;
using CUgreenCtx = void*;
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
enum cudaError_t { cudaSuccess, cudaErrorDeviceUninitialized, cudaErrorStreamCaptureUnsupported };
constexpr int cudaMemcpyDefault = 0, cudaStreamCaptureModeThreadLocal = 0;
namespace executorch { namespace runtime {
enum class Error { Ok, InvalidArgument, InvalidState, MemoryAllocationFailed };
}}
using executorch::runtime::Error;
int streams = 0, logs = 0, binds = 0, launches = 0, enqueues = 0, aux = 0, live = 0, fail_stream = 0;
bool capturable = false;
#define ET_LOG(...) (++logs)
namespace nvinfer1 {
struct Dims { int nbDims = -1; };
struct ICudaEngine { int32_t getNbAuxStreams() const { return aux; } };
struct IExecutionContext {
  bool isStreamCapturable(cudaStream_t) { return capturable; }
  void setAuxStreams(cudaStream_t*, int32_t) {}
  bool enqueueV3(cudaStream_t) { ++enqueues; return true; }
};
}
struct ContextScope {
  ContextScope(CUcontext, bool) {}
  bool ok() const { return true; }
};
struct EngineHandle {
  std::shared_ptr<nvinfer1::ICudaEngine> engine = std::make_shared<nvinfer1::ICudaEngine>();
  nvinfer1::IExecutionContext execution;
  nvinfer1::IExecutionContext* exec_ctx = &execution;
  size_t num_inputs = 1, num_outputs = 1, num_aliased_outputs = 0;
  CUcontext context = reinterpret_cast<void*>(1);
  uint64_t shape_epoch = 1;
  std::vector<bool> input_is_alias_target{false};
  std::vector<int> output_aliased_input_idx{-1};
  std::vector<nvinfer1::Dims> bound_input_dims{nvinfer1::Dims{}};
  bool bind_address(size_t, void*) { ++binds; return true; }
  bool bind_input_shape(size_t, nvinfer1::Dims, bool) { return true; }
  void forget_bound_addresses() {}
};
constexpr int kMaxCaptureAttempts = 3;
std::shared_mutex& cuda_graph_capture_mutex() { static std::shared_mutex mutex; return mutex; }
Error enqueue_plain(nvinfer1::IExecutionContext& context, cudaStream_t stream) {
  return context.enqueueV3(stream) ? Error::Ok : Error::InvalidState;
}
cudaError_t create_capture_stream(CUgreenCtx, cudaStream_t& stream) {
  if (++streams == fail_stream) return cudaErrorDeviceUninitialized;
  ++live; stream = reinterpret_cast<void*>(3); return cudaSuccess;
}
cudaError_t join_capture(const std::vector<cudaStream_t>&) { return cudaSuccess; }
cudaError_t cudaStreamBeginCapture(cudaStream_t, int) { return cudaSuccess; }
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph) {
  *graph = reinterpret_cast<void*>(4); return cudaSuccess;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t, void*, void*, int) {
  *exec = reinterpret_cast<void*>(5); return cudaSuccess;
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { ++launches; return cudaSuccess; }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
void cudaGraphDestroy(cudaGraph_t) {}
cudaError_t cudaStreamDestroy(cudaStream_t) { --live; return cudaSuccess; }
cudaError_t cudaMalloc(void** pointer, size_t) { *pointer = reinterpret_cast<void*>(6); return cudaSuccess; }
void cudaFree(void*) {}
cudaError_t cudaMemcpyAsync(void*, void*, size_t, int, cudaStream_t) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "fake CUDA error"; }
void cudaGetLastError() {}
Error cuda_error(cudaError_t, const char*) { return Error::Ok; }
void fall_back(const char*, cudaError_t) {}
void retire(void*, cudaStream_t) {}
const std::string& binding_name(const EngineHandle&, size_t) { static std::string name; return name; }
"""
        + declaration
        + lifecycle
        + enqueue
        + r"""
int main() {
  EngineHandle handle;
  ExecutionGraph graph;
  std::vector<void*> addresses{reinterpret_cast<void*>(10), reinterpret_cast<void*>(11)};
  std::vector<size_t> bytes{4, 4};
  auto run = [&](bool foreign = false, const void* scratch = nullptr) {
    return graph.enqueue_in(handle, nullptr, addresses, bytes, scratch,
        foreign ? reinterpret_cast<void*>(2) : handle.context, nullptr);
  };
  assert(run() == Error::Ok); // warm-up
  assert(run() == Error::Ok); // RTX refuses recording
  assert(streams == 1 && logs == 1);
  int first_binds = binds;
  for (int i = 0; i < 10; ++i) assert(run() == Error::Ok);
  // Even becoming capturable or growing scratch must wait for a shape/profile change.
  capturable = true;
  assert(run(false, reinterpret_cast<void*>(12)) == Error::Ok);
  assert(streams == 1 && logs == 1 && binds == first_binds && launches == 0);
  int before_foreign = enqueues;
  assert(run(true, reinterpret_cast<void*>(12)) == Error::InvalidState);
  assert(enqueues == before_foreign && streams == 1 && logs == 1);

  ++handle.shape_epoch; // both shape and profile changes advance this epoch
  assert(run() == Error::Ok); // warm-up again
  assert(run() == Error::Ok); // now records
  assert(streams == 2 && launches == 1);
  auto cached = graph.graph_exec_;
  addresses[0] = reinterpret_cast<void*>(13);
  capturable = false;
  assert(run(true) == Error::InvalidState); // refuses a different recording
  assert(streams == 3 && logs == 2 && graph.graph_exec_ == cached);
  first_binds = binds;
  assert(run(true) == Error::InvalidState); // no repeated attempt or log
  assert(streams == 3 && logs == 2 && binds == first_binds);
  addresses[0] = reinterpret_cast<void*>(10);
  assert(run() == Error::Ok); // existing graph still replays
  assert(run(true) == Error::Ok); // also from another regular context
  assert(streams == 3 && logs == 2 && launches == 3);

  ++handle.shape_epoch;
  assert(run() == Error::Ok);
  assert(run() == Error::Ok); // refusal can be logged once for the new epoch
  assert(run() == Error::Ok);
  assert(streams == 4 && logs == 3 && launches == 3);

  ++handle.shape_epoch; capturable = true; aux = 2; fail_stream = streams + 3; // the last of 3 streams fails once
  for (int i = 0; i < 3; ++i) assert(run() == Error::Ok); // warm-up, runs plainly, records
  assert(streams == 10 && live == 0 && launches == 4);
}
"""
    )
    executable = tmp_path / "capture"
    build = subprocess.run(
        [compiler, "-std=c++17", "-pthread", str(harness), "-o", str(executable)],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert build.returncode == 0, build.stderr
    result = subprocess.run(
        [str(executable)], text=True, capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
