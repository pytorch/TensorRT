/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "torch_tensorrt/executorch/TensorRTBackend.h"
#include "EngineHandle.h"
#include "torch_tensorrt/executorch/ExecutionGraph.h"
#include "torch_tensorrt/executorch/PooledScratchInstall.h"
#include "torch_tensorrt/executorch/SharedEngineKey.h"
#include "torch_tensorrt/executorch/SharedScratchPool.h"
#include "torch_tensorrt/executorch/TensorRTBindingNames.h"
#include "torch_tensorrt/executorch/TensorRTBlobHeader.h"
#include "torch_tensorrt/executorch/WeightStreamingBudget.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <NvInfer.h>
#if !defined(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME) && !defined(TRT_MAJOR_RTX)
#include <NvInferPlugin.h>
#include "core/plugins/impl/compiled_kernel_plugin.h"
#endif
#include <cuda_runtime.h>

#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/log.h>

namespace torch_tensorrt {
namespace executorch_backend {

using namespace ::executorch::aten;
using ::executorch::backends::cuda::CudaAllocator;
using ::executorch::runtime::ArrayRef;
using ::executorch::runtime::BackendExecutionContext;
using ::executorch::runtime::BackendInitContext;
using ::executorch::runtime::BackendOption;
using ::executorch::runtime::BackendOptionContext;
using ::executorch::runtime::CompileSpec;
using ::executorch::runtime::DelegateHandle;
using ::executorch::runtime::DeviceAllocator;
using ::executorch::runtime::Error;
using ::executorch::runtime::EValue;
using ::executorch::runtime::FreeableBuffer;
using ::executorch::runtime::MemoryAllocator;
using ::executorch::runtime::Result;
using ::executorch::runtime::Span;

#define TORCHTRT_ET_CHECK_NOT_NULL(VALUE, ERROR_CODE, ...) \
  do {                                                     \
    if ((VALUE) == nullptr) {                              \
      ET_LOG(Error, __VA_ARGS__);                          \
      return ERROR_CODE;                                   \
    }                                                      \
  } while (false)

namespace {

extern const Error kRegistrationResult;

// Fixed storage keeps the noexcept logger usable when memory is exhausted.
struct TensorRTLoadError {
  char message[1024] = {};
  bool out_of_memory = false;
};
thread_local TensorRTLoadError last_load_error;

bool is_allocation_error(const char* message) {
  const std::string_view text(message);
  // TensorRT 11.1 reports allocation failures as kINTERNAL_ERROR to an error recorder,
  // which also suppresses logger calls. Match its OutOfMemory text and 11.3's CUDA wording.
  for (const std::string_view reason : {"out of memory", "outofmemory"}) {
    if (std::search(text.begin(), text.end(), reason.begin(), reason.end(), [](unsigned char a, unsigned char b) {
          return std::tolower(a) == b;
        }) != text.end()) {
      return true;
    }
  }
  return false;
}

Error report_load_error(const char* operation) {
  const bool out_of_memory = last_load_error.out_of_memory;
  if (out_of_memory) {
    size_t free_bytes = 0;
    size_t total = 0;
    const cudaError_t memory_error = cudaMemGetInfo(&free_bytes, &total);
    if (memory_error == cudaSuccess) {
      ET_LOG(
          Error,
          "TensorRTBackend::init: failed to %s: out of memory (free=%zu, total=%zu bytes)",
          operation,
          free_bytes,
          total);
    } else {
      ET_LOG(
          Error,
          "TensorRTBackend::init: failed to %s: out of memory (device memory unavailable: %s)",
          operation,
          cudaGetErrorString(memory_error));
    }
  } else {
    ET_LOG(Error, "TensorRTBackend::init: failed to %s", operation);
  }
  const char* const reason = last_load_error.message[0] != '\0' ? last_load_error.message : "no TensorRT error logged";
  // Leave room for the prefix in ExecuTorch's 256 byte log buffer.
  const size_t length = std::strlen(reason);
  for (size_t offset = 0; offset < length; offset += 200) {
    ET_LOG(Error, "TensorRTBackend::init: TensorRT error: %.200s", reason + offset);
  }
  return out_of_memory ? Error::MemoryAllocationFailed : Error::InvalidProgram;
}

// TensorRT reads an engine only with the version that built it, unless it was built version
// compatible, and its own error then names internal serialization tags rather than versions.
void log_tensorrt_versions(const std::string& exported_version) {
  // The exporter records tensorrt.__version__, which includes the build number, so print the
  // runtime's build number too. Otherwise equal versions read as different.
  const int major = getInferLibMajorVersion();
  const int minor = getInferLibMinorVersion();
  const int patch = getInferLibPatchVersion();
  const int build = getInferLibBuildVersion();
  if (exported_version.empty()) {
    ET_LOG(
        Error,
        "TensorRTBackend::init: this runtime is TensorRT %d.%d.%d.%d, and the program does not record which TensorRT exported the engine",
        major,
        minor,
        patch,
        build);
  } else {
    ET_LOG(
        Error,
        "TensorRTBackend::init: the engine was exported with TensorRT %s, and this runtime is TensorRT %d.%d.%d.%d",
        exported_version.c_str(),
        major,
        minor,
        patch,
        build);
  }
}

Error check_registration() {
  if (kRegistrationResult != Error::Ok) {
    ET_LOG(Error, "TensorRTBackend registration failed: %s", ::executorch::runtime::to_string(kRegistrationResult));
  }
  return kRegistrationResult;
}

// The profile request in effect for this thread. `g_profile_index` is read only
// when the request is kPinned. Read by execute(), never by the guard itself.
thread_local ProfileRequest g_profile_request = ProfileRequest::kUnset;
thread_local int32_t g_profile_index = 0;

} // namespace

OptimizationProfileGuard::OptimizationProfileGuard(int32_t profile_index)
    : prev_request_(g_profile_request), prev_index_(g_profile_index) {
  g_profile_request = ProfileRequest::kPinned;
  g_profile_index = profile_index;
}

OptimizationProfileGuard::OptimizationProfileGuard(AutoTag)
    : prev_request_(g_profile_request), prev_index_(g_profile_index) {
  g_profile_request = ProfileRequest::kAuto;
}

OptimizationProfileGuard OptimizationProfileGuard::automatic() {
  return OptimizationProfileGuard(AutoTag{});
}

OptimizationProfileGuard::~OptimizationProfileGuard() {
  g_profile_request = prev_request_;
  g_profile_index = prev_index_;
}

void TRTLogger::log(Severity severity, const char* msg) noexcept {
  if (severity <= Severity::kERROR) {
    std::strncpy(last_load_error.message, msg, sizeof(last_load_error.message) - 1);
    last_load_error.message[sizeof(last_load_error.message) - 1] = '\0';
    last_load_error.out_of_memory = is_allocation_error(msg);
    ET_LOG(Error, "TensorRT: %s", msg);
  } else if (severity == Severity::kWARNING) {
    ET_LOG(Info, "TensorRT warning: %s", msg);
  }
}

EngineHandle::EngineHandle() = default;

bool EngineHandle::bind_address(size_t index, void* address) {
  if (address != nullptr && bound_addresses[index] == address) {
    return true;
  }
  const std::string& name = index < num_inputs ? input_binding_names[index] : output_binding_names[index - num_inputs];
  const bool bound = exec_ctx->setTensorAddress(name.c_str(), address);
  bound_addresses[index] = bound ? address : nullptr;
  return bound;
}

void EngineHandle::forget_bound_addresses() {
  std::fill(bound_addresses.begin(), bound_addresses.end(), nullptr);
}

bool EngineHandle::holds_input_shape(size_t index, const nvinfer1::Dims& dims) const {
  const nvinfer1::Dims& bound = bound_input_dims[index];
  return bound.nbDims == dims.nbDims && std::equal(bound.d, bound.d + std::max(bound.nbDims, 0), dims.d);
}

bool EngineHandle::bind_input_shape(size_t index, const nvinfer1::Dims& dims, bool again) {
  nvinfer1::Dims& bound = bound_input_dims[index];
  const bool same = holds_input_shape(index, dims);
  if (same && !again) {
    return true;
  }
  if (!same) {
    ++shape_epoch;
  }
  shapes_inferred = false;
  if (!exec_ctx->setInputShape(input_binding_names[index].c_str(), dims)) {
    bound.nbDims = -1;
    return false;
  }
  bound = dims;
  return true;
}

bool EngineHandle::switch_profile(int32_t profile, cudaStream_t stream) {
  // Cleared first, the active profile too: a switch that fails leaves the context in an unknown state, and the
  // next call must then switch again.
  profiles.active = -1;
  for (auto& dims : bound_input_dims) {
    dims.nbDims = -1;
  }
  forget_bound_addresses();
  ++shape_epoch;
  shapes_inferred = false;
  return exec_ctx->setOptimizationProfileAsync(profile, stream);
}

EngineHandle::~EngineHandle() {
  const std::shared_lock<std::shared_mutex> capture_lock(cuda_graph_capture_mutex());
  // Freeing runs on the engine's device. Borrowed rather than selected outright,
  // because this can run from arena teardown on a thread that was working
  // elsewhere, and a destructor has no way to report a failure.
  const auto guard = ::executorch::extension::cuda::CUDAGuard::create(device_id);
  (void)guard;
  execution_graph.reset();
  // No wait here, as a device-wide one blocks unrelated work. execute() waited for every call it did not record,
  // and a graph that recorded one must be out of use before the handle is destroyed.
  for (void* p : kept_for_graphs) {
    cudaFree(p);
  }
  for (void* p : cached_input_ptrs) {
    if (p != nullptr) {
      cudaFree(p);
    }
  }
  for (void* p : cached_output_ptrs) {
    if (p != nullptr) {
      cudaFree(p);
    }
  }
  exec_ctx.reset();
#ifdef TRT_MAJOR_RTX
  if (private_scratch != nullptr) {
    cudaFree(private_scratch);
  }
#endif
  engine.reset();
  // The runtime is shared and outlives this handle, so there is nothing to release for it.
  if (retained_primary != nullptr) {
    static const auto get_device = driver_entry_point<PFN_cuDeviceGet_v2000>("cuDeviceGet", 2000);
    static const auto release =
        driver_entry_point<PFN_cuDevicePrimaryCtxRelease_v11000>("cuDevicePrimaryCtxRelease", 11000);
    CUdevice device = 0;
    if (get_device != nullptr && release != nullptr && get_device(&device, device_id) == CUDA_SUCCESS) {
      release(device);
    }
  }
}

namespace {

// TensorRT's default allocator takes engine memory from CUDA's stream-ordered pool, which on a
// Jetson, whose GPU shares the board's memory, can fail to place a large block that cudaMalloc
// still can. ExecuTorch's CUDA allocator uses cudaMalloc, and every CUDA delegate shares it.
class ExecuTorchCudaAllocator final : public nvinfer1::IGpuAsyncAllocator {
 public:
  void* allocateAsync(
      uint64_t size,
      uint64_t alignment,
      nvinfer1::AllocatorFlags /*flags*/,
      cudaStream_t /*stream*/) noexcept override {
    if (size == 0) {
      return nullptr;
    }
    // TensorRT passes 0 when any alignment will do.
    auto memory = CudaAllocator::instance().allocate(
        size, kCurrentDevice, alignment == 0 ? DeviceAllocator::kDefaultAlignment : alignment);
    return memory.ok() ? memory.get() : nullptr;
  }

  // TensorRT requires the memory to stay valid until `stream` reaches this point.
  bool deallocateAsync(void* memory, cudaStream_t stream) noexcept override {
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    CudaAllocator::instance().deallocate(memory, kCurrentDevice);
    return true;
  }

 private:
  static constexpr ::executorch::runtime::etensor::DeviceIndex kCurrentDevice = -1;
};

} // namespace

// The process-wide TensorRT runtime and its logger, built once on first use and then never
// destroyed. TensorRT requires the runtime to outlive every engine deserialized from it, and never
// destroying it is the only way to promise that here. Destroying it at exit would not: statics are
// torn down in reverse order of when their construction FINISHED, and an application holding a
// program in a global finishes that global's constructor during static initialization, before
// anything has called this. The runtime would then be destroyed first and the engine second, which
// is the wrong way round. The cost is one runtime and one logger still allocated at exit.
nvinfer1::IRuntime* TensorRTBackend::shared_runtime() {
  static std::mutex mutex;
  static TRTLogger* logger = nullptr;
  static nvinfer1::IRuntime* runtime = nullptr;
  const std::lock_guard<std::mutex> lock(mutex);
  // Retried while null, so one transient failure does not disable the backend for the process.
  if (runtime == nullptr) {
    const std::shared_lock<std::shared_mutex> capture_lock(cuda_graph_capture_mutex());
    // Without a usable CUDA device, createInferRuntime logs an error and then returns a pointer that
    // is not null and is not a runtime either (seen with TensorRT 11.4), so check CUDA first.
    int device_count = 0;
    const cudaError_t cuda_err = cudaGetDeviceCount(&device_count);
    if (cuda_err != cudaSuccess) {
      cudaGetLastError();
      ET_LOG(
          Error,
          "TensorRTBackend: cannot create the TensorRT runtime, because CUDA is unavailable: %s",
          cudaGetErrorString(cuda_err));
      return nullptr;
    }
    if (logger == nullptr) {
      logger = new TRTLogger();
#if !defined(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME) && !defined(TRT_MAJOR_RTX)
      // Engines can use TensorRT's standard plugins, such as ScatterElements for an
      // accumulating index_put, and their creators are only registered on request.
      // The lean library has no plugins, so a lean build cannot load such an engine.
      initLibNvInferPlugins(logger, "");
      // Torch-TensorRT's own plugin, which runs its kernels that need more than 48 KiB of shared memory.
      if (!torch_tensorrt::core::plugins::impl::registerCompiledKernelPlugin()) {
        ET_LOG(Error, "TensorRTBackend: could not register the CompiledKernel plugin");
      }
#endif
    }
    runtime = nvinfer1::createInferRuntime(*logger);
    if (runtime != nullptr) {
      // Never destroyed, for the same reason as the runtime: every engine frees through it.
      runtime->setGpuAllocator(new ExecuTorchCudaAllocator());
    }
  }
  return runtime;
}

namespace {

// Drains on an early exit, so a retry cannot land in a staging buffer still being written.
class StreamDrainOnEarlyReturn {
 public:
  // A capturing stream records the call's work instead of running it, so there is nothing to wait for, and the
  // wait would invalidate the capture.
  StreamDrainOnEarlyReturn(cudaStream_t stream, bool capturing) : stream_(stream), capturing_(capturing) {}
  StreamDrainOnEarlyReturn(const StreamDrainOnEarlyReturn&) = delete;
  StreamDrainOnEarlyReturn& operator=(const StreamDrainOnEarlyReturn&) = delete;
  ~StreamDrainOnEarlyReturn() {
    if (armed_ && !capturing_) {
      // Relaxed, so a global capture on another thread cannot refuse this wait and leave the call's work running. On
      // the legacy default stream the capture refuses it in every mode.
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      const bool relaxed = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
      (void)cudaStreamSynchronize(stream_);
      if (relaxed) {
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
      }
      cudaGetLastError();
    }
  }
  void arm() {
    armed_ = true;
  }
  void disarm() {
    armed_ = false;
  }

 private:
  cudaStream_t stream_;
  const bool capturing_;
  bool armed_ = false;
};

struct EngineHandleDeleter {
  void operator()(EngineHandle* handle) const {
    if (handle != nullptr) {
      handle->~EngineHandle();
    }
  }
};

nvinfer1::Dims to_trt_dims(const exec_aten::Tensor& t) {
  nvinfer1::Dims dims{};
  dims.nbDims = t.dim();
  if (dims.nbDims > nvinfer1::Dims::MAX_DIMS) {
    return dims;
  }
  for (int d = 0; d < t.dim(); ++d) {
    dims.d[d] = static_cast<int64_t>(t.size(d));
  }
  return dims;
}

// The ExecuTorch type a binding of this TensorRT type reads and writes, or Undefined where ExecuTorch has none.
ScalarType to_scalar_type(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
      return ScalarType::Float;
    case nvinfer1::DataType::kHALF:
      return ScalarType::Half;
    case nvinfer1::DataType::kBF16:
      return ScalarType::BFloat16;
    case nvinfer1::DataType::kINT8:
      return ScalarType::Char;
    case nvinfer1::DataType::kUINT8:
      return ScalarType::Byte;
    case nvinfer1::DataType::kINT32:
      return ScalarType::Int;
    case nvinfer1::DataType::kINT64:
      return ScalarType::Long;
    case nvinfer1::DataType::kBOOL:
      return ScalarType::Bool;
    case nvinfer1::DataType::kFP8:
      return ScalarType::Float8_e4m3fn;
    default:
      return ScalarType::Undefined;
  }
}

// A tensor whose type differs from its binding would be read or written as the binding's type. A float64 model
// compiled without truncate_double gives such a program: its engine binds float32.
bool matches_binding_type(const EngineHandle& engine, size_t binding, const exec_aten::Tensor& t) {
  const ScalarType expected = engine.binding_types[binding];
  if (t.scalar_type() == expected) {
    return true;
  }
  const bool is_input = binding < engine.num_inputs;
  if (expected == ScalarType::Undefined) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: %s '%s' has a TensorRT type that no ExecuTorch tensor type matches, such as INT4, FP4 or E8M0",
        is_input ? "input" : "output",
        is_input ? engine.input_binding_names[binding].c_str()
                 : engine.output_binding_names[binding - engine.num_inputs].c_str());
    return false;
  }
  ET_LOG(
      Error,
      "TensorRTBackend::execute: %s '%s' is %s but the engine binds %s, so the engine would misread it.%s",
      is_input ? "input" : "output",
      is_input ? engine.input_binding_names[binding].c_str()
               : engine.output_binding_names[binding - engine.num_inputs].c_str(),
      ::executorch::runtime::toString(t.scalar_type()),
      ::executorch::runtime::toString(expected),
      t.scalar_type() == ScalarType::Double && expected == ScalarType::Float
          ? " Export the model again with truncate_double=True."
          : "");
  return false;
}

bool infer_binding_names(
    nvinfer1::ICudaEngine* engine,
    std::vector<std::string>& inputs,
    std::vector<std::string>& outputs) {
  if (engine == nullptr) {
    return false;
  }

  detail::TensorRTBindingNames binding_names;
  if (!detail::infer_engine_binding_names(*engine, binding_names)) {
    return false;
  }

  inputs = std::move(binding_names.input_names);
  outputs = std::move(binding_names.output_names);
  return true;
}

// The setting behind kSharedActivationScratchKey: whether an execution context
// created subsequently draws its activation scratch from the shared per-device
// pool rather than allocating its own.
//
// execute() must read EngineHandle::claims_pooled_scratch, never this. This can
// have moved since the handle was loaded, and what the handle can do about it
// cannot: its context's allocation strategy was fixed when the context was
// created. initialize_engine_io below is the one place this is read.
std::atomic<bool> scratch_enabled{false};
enum class CudaGraphsOption { Unset, Disabled, Enabled };
std::atomic<CudaGraphsOption> cuda_graphs_option{CudaGraphsOption::Unset};

// TensorRT forbids moving the budget while any execution context exists, so this must run before
// the engine's first context.
Error apply_weight_streaming_budget(nvinfer1::ICudaEngine& engine, const WsBudget& request) {
  const int64_t streamable = engine.getStreamableWeightsSize();
  if (streamable > 0) {
    // getStreamableWeightsSize is > 0 only when the engine was built with
    // BuilderFlag::kWEIGHT_STREAMING.
    int64_t budget;
    if (request.valid) {
      // An explicit budget is a non-negative byte count, clamped to the
      // streamable size (TensorRT also caps it, but clamp for a clear log).
      budget = request.bytes > streamable ? streamable : request.bytes;
    } else {
      budget = engine.getWeightStreamingAutomaticBudget();
    }
    if (!engine.setWeightStreamingBudgetV2(budget)) {
      if (!request.valid && engine.setWeightStreamingBudgetV2(0)) {
        // The automatic budget could not be applied; fall back to budget 0, which
        // streams all weights (minimum resident memory) and always fits.
        ET_LOG(
            Info,
            "TensorRTBackend::init: automatic weight streaming budget failed; falling back to budget 0 (stream all weights)");
      } else {
        ET_LOG(
            Error,
            "TensorRTBackend::init: setWeightStreamingBudgetV2 failed (requested=%lld%s)",
            (long long)budget,
            request.valid ? "" : ", and fallback to 0 also failed");
        return Error::InvalidProgram;
      }
    }
    ET_LOG(
        Info,
        "TensorRTBackend::init: weight streaming budget=%lld streamable=%lld scratch=%lld",
        (long long)engine.getWeightStreamingBudgetV2(),
        (long long)streamable,
        (long long)engine.getWeightStreamingScratchMemorySize());
  } else if (request.valid) {
    // A budget was requested but the engine has no streamable weights (it was not
    // built with enable_weight_streaming=True, or nothing is streamable). The
    // engine is still valid and runs fully resident, so log and continue rather
    // than fail; failing here would break mixed multi-engine programs where only
    // some engines were built for streaming. Logged at Error because the caller
    // asked for a memory setting that will not take effect, and ExecuTorch has no
    // Warning level.
    ET_LOG(
        Error,
        "TensorRTBackend::init: weight_streaming_budget ignored; engine has no streamable weights (it was not built with enable_weight_streaming=True, or none of its weights are streamable). The engine runs with all weights resident.");
  }
  return Error::Ok;
}

Error load_engine(
    nvinfer1::IRuntime& runtime,
    const void* data,
    uint64_t size,
    const WsBudget& request,
    const std::string& exported_version,
    std::shared_ptr<nvinfer1::ICudaEngine>& out) {
  last_load_error = {};
  std::shared_ptr<nvinfer1::ICudaEngine> engine(runtime.deserializeCudaEngine(data, size), TRTDeleter{});
  if (engine == nullptr) {
    const Error err = report_load_error("deserialize TensorRT engine");
    if (err != Error::MemoryAllocationFailed) {
      log_tensorrt_versions(exported_version);
#ifdef TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME
      ET_LOG(
          Error,
          "TensorRTBackend::init: this delegate links TensorRT's lean library, which supports only engines compiled with version_compatible=True that use no TensorRT plugin");
#endif
    }
    return err;
  }
  // A plan serialized without its weights (built with STRIP_PLAN, or saved with EXCLUDE_WEIGHTS)
  // deserializes and runs without an error, but computes with placeholder weights, and this backend
  // never refits. For such a plan TensorRT reports the weight bytes it still holds, which equal the
  // total when there was nothing to strip. A plain re-save keeps that. Any other plan reports -1,
  // including a stripped one saved again with EXCLUDE_WEIGHTS cleared and no refit, so that case is
  // not caught here. A plan with no weights cannot lack any, and skipping the query for it avoids
  // the warning TensorRT logs for a plan that is not stripped.
  const int64_t total_weights = engine->getEngineStat(nvinfer1::EngineStat::kTOTAL_WEIGHTS_SIZE);
  const int64_t kept_weights =
      total_weights > 0 ? engine->getEngineStat(nvinfer1::EngineStat::kSTRIPPED_WEIGHTS_SIZE) : -1;
  if (kept_weights >= 0 && kept_weights < total_weights) {
    ET_LOG(
        Error,
        "TensorRTBackend::init: the TensorRT engine was serialized without its weights, and this backend cannot refit them. Compile it with strip_engine_weights=False, or serialize it with its weights, and export again.");
    return Error::InvalidProgram;
  }
  const Error err = apply_weight_streaming_budget(*engine, request);
  if (err != Error::Ok) {
    return report_load_error("set TensorRT weight streaming budget");
  }
  out = std::move(engine);
  return Error::Ok;
}

// Weak entries let the last handle free its engine without taking the map lock. Expired entries
// stay until the next publish sweeps them. Never destroyed, like the runtime above. Nothing may
// call an ICudaEngine setter on a published engine.
struct SharedEngines {
  std::mutex mutex;
  std::map<SharedEngineKey, std::weak_ptr<nvinfer1::ICudaEngine>> by_key;
};

SharedEngines& shared_engines() {
  static SharedEngines* const engines = new SharedEngines();
  return *engines;
}

// Sets `out` to the engine a live handle already holds for these bytes, device and budget request,
// or to a newly loaded one. The lock covers lookup, sweep and insert, never a TensorRT call or a log line:
// TensorRT logs while it deserializes, and under the Python bindings a log line waits for the
// interpreter lock, which a thread blocked on this lock may be holding. So two loads racing on the
// same bytes can both deserialize; the second to insert drops its copy and shares the first.
Error acquire_shared_engine(
    nvinfer1::IRuntime& runtime,
    const void* data,
    uint64_t size,
    int device_id,
    const WsBudget& request,
    const std::string& exported_version,
    std::shared_ptr<nvinfer1::ICudaEngine>& out) {
  const SharedEngineKey key = shared_engine_key(data, size, device_id, request.valid ? request.bytes : -1);
  SharedEngines& engines = shared_engines();
  const auto find_live = [&]() -> std::shared_ptr<nvinfer1::ICudaEngine> {
    const std::lock_guard<std::mutex> lock(engines.mutex);
    const auto found = engines.by_key.find(key);
    return found != engines.by_key.end() ? found->second.lock() : nullptr;
  };
  out = find_live();
  // Declared out here so a copy that lost the race is freed after the lock is released.
  std::shared_ptr<nvinfer1::ICudaEngine> loaded;
  if (out == nullptr) {
    const Error err = load_engine(runtime, data, size, request, exported_version, loaded);
    if (err != Error::Ok) {
      // A racing load of the same bytes may have published its engine meanwhile, and this load may
      // have failed only because the device had no room for a second copy.
      out = find_live();
      if (out == nullptr) {
        return err;
      }
      ET_LOG(
          Info,
          "TensorRTBackend::init: recovered from the error above: a racing load published the same engine, so this load shares it");
    }
  }
  if (loaded != nullptr) {
    const std::lock_guard<std::mutex> lock(engines.mutex);
    for (auto it = engines.by_key.begin(); it != engines.by_key.end();) {
      if (it->second.expired()) {
        it = engines.by_key.erase(it);
      } else {
        ++it;
      }
    }
    std::weak_ptr<nvinfer1::ICudaEngine>& entry = engines.by_key[key];
    out = entry.lock();
    if (out == nullptr) {
      entry = loaded;
      out = loaded;
      return Error::Ok;
    }
  }
  ET_LOG(
      Info,
      "TensorRTBackend::init: sharing the TensorRT engine already loaded from these bytes on device %d, now held by %ld handles",
      device_id,
      static_cast<long>(out.use_count()));
  return Error::Ok;
}

Error initialize_engine_io(EngineHandle& handle) {
  if (handle.input_binding_names.empty() && handle.output_binding_names.empty() &&
      !infer_binding_names(handle.engine.get(), handle.input_binding_names, handle.output_binding_names)) {
    ET_LOG(Error, "TensorRTBackend::init: failed to infer TensorRT binding names");
    return Error::InvalidProgram;
  }

  handle.num_inputs = handle.input_binding_names.size();
  handle.num_outputs = handle.output_binding_names.size();

  // Against the engine's own count, since a metadata list that lost an entry still parses.
  const int32_t engine_io_count = handle.engine->getNbIOTensors();
  const size_t named_io_count = handle.num_inputs + handle.num_outputs;
  if (engine_io_count < 0 || named_io_count != static_cast<size_t>(engine_io_count)) {
    ET_LOG(
        Error,
        "TensorRTBackend::init: the program names %zu bindings (%zu in, %zu out) but the engine "
        "has %d. The metadata and the engine disagree, so the program is damaged rather than "
        "merely unsupported.",
        named_io_count,
        handle.num_inputs,
        handle.num_outputs,
        engine_io_count);
    return Error::InvalidProgram;
  }

  for (const auto* names : {&handle.input_binding_names, &handle.output_binding_names}) {
    for (const std::string& name : *names) {
      handle.binding_types.push_back(to_scalar_type(handle.engine->getTensorDataType(name.c_str())));
    }
  }

  // Capture the pooling option at load, independently of the context allocation
  // strategy: RTX capture-ready engines require kUSER_MANAGED in both modes.
  handle.shared_scratch = scratch_enabled.load(std::memory_order_relaxed);
  last_load_error = {};
#ifdef TRT_MAJOR_RTX
  // Own capture in the delegate. RTX specialization can change kernels after a
  // warm-up, so ExecutionGraph also checks isStreamCapturable before recording.
  handle.runtime_config.reset(handle.engine->createRuntimeConfig());
  auto* config = handle.runtime_config.get();
  if (!config || !config->setCudaGraphStrategy(nvinfer1::CudaGraphStrategy::kDISABLED)) {
    return Error::InvalidState;
  }
  config->setDynamicShapesKernelSpecializationStrategy(nvinfer1::DynamicShapesKernelSpecializationStrategy::kEAGER);
  config->setExecutionContextAllocationStrategy(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
  handle.exec_ctx.reset(handle.engine->createExecutionContext(config));
#else
  const auto strategy = handle.shared_scratch ? nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED
                                              : nvinfer1::ExecutionContextAllocationStrategy::kSTATIC;
  handle.exec_ctx.reset(handle.engine->createExecutionContext(strategy));
#endif
  if (handle.exec_ctx == nullptr) {
    return report_load_error("create TensorRT execution context");
  }
  static const auto get_current = driver_entry_point<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent", 4000);
  if (get_current == nullptr || get_current(&handle.context) != CUDA_SUCCESS) {
    handle.context = nullptr;
  }
  static const auto get_id = driver_entry_point<PFN_cuCtxGetId_v12000>("cuCtxGetId", 12000);
  if (handle.context == nullptr || get_id == nullptr || get_id(handle.context, &handle.context_id) != CUDA_SUCCESS) {
    handle.context_id = 0;
  }

  if (handle.shared_scratch) {
    // Gated so a handle loaded with the option off pays no TensorRT call for a
    // pool it will never claim from. Read after the weight streaming budget is
    // applied, which happens before the engine's first context because TensorRT
    // forbids moving the budget once a context exists, and the budget is the one
    // thing that moves this figure.
    handle.claims_pooled_scratch = handle.engine->getDeviceMemorySizeV2() > 0;
  }
#ifdef TRT_MAJOR_RTX
  else {
    // Match kSTATIC's maximum across all profiles, after the weight streaming
    // budget is applied. Allocate once at load so later caller stream captures
    // neither allocate nor replace memory that a recorded graph still uses.
    const int64_t bytes = handle.engine->getDeviceMemorySizeV2();
    if (bytes < 0) {
      return Error::InvalidProgram;
    }
    if (bytes > 0) {
      const cudaError_t error = cudaMalloc(&handle.private_scratch, static_cast<size_t>(bytes));
      if (error != cudaSuccess) {
        ET_LOG(
            Error,
            "TensorRTBackend::init: private activation scratch allocation failed: %s",
            cudaGetErrorString(error));
        return Error::MemoryAllocationFailed;
      }
    }
  }
#endif

  return Error::Ok;
}

// Each reason replay stays off is logged, because a caller who turned it on expects it.
void enable_cuda_graphs(EngineHandle& handle) {
  int memory_pools_supported = 0;
  if (cudaDeviceGetAttribute(&memory_pools_supported, cudaDevAttrMemoryPoolsSupported, handle.device_id) !=
      cudaSuccess) {
    cudaGetLastError();
  }
  if (memory_pools_supported == 0) {
    ET_LOG(Info, "TensorRTBackend::init: CUDA graph replay needs stream-ordered memory; using enqueueV3");
    return;
  }
  handle.execution_graph = std::make_unique<ExecutionGraph>();
}

Error initialize_input_profiles(EngineHandle& handle) {
  for (const auto& name : handle.input_binding_names) {
    if (handle.engine->isShapeInferenceIO(name.c_str())) {
      ET_LOG(Error, "TensorRTBackend::init: shape tensor input '%s' is not supported", name.c_str());
      return Error::InvalidProgram;
    }
  }

  const int32_t num_profiles = handle.engine->getNbOptimizationProfiles();
  if (num_profiles < 1) {
    ET_LOG(Error, "TensorRTBackend::init: engine reports %d optimization profiles", num_profiles);
    return Error::InvalidProgram;
  }

  handle.profiles.bounds.resize(static_cast<size_t>(num_profiles));
  for (int32_t p = 0; p < num_profiles; ++p) {
    auto& bounds_for_profile = handle.profiles.bounds[static_cast<size_t>(p)];
    bounds_for_profile.reserve(handle.num_inputs);
    for (const auto& name : handle.input_binding_names) {
      InputProfileBounds bounds;
      bounds.min = handle.engine->getProfileShape(name.c_str(), p, nvinfer1::OptProfileSelector::kMIN);
      bounds.max = handle.engine->getProfileShape(name.c_str(), p, nvinfer1::OptProfileSelector::kMAX);
      if (bounds.min.nbDims < 0 || bounds.max.nbDims < 0) {
        ET_LOG(Error, "TensorRTBackend::init: getProfileShape failed for input '%s' in profile %d", name.c_str(), p);
        return Error::InvalidProgram;
      }
      bounds_for_profile.push_back(bounds);
    }
  }

  return Error::Ok;
}

std::string dims_to_string(const nvinfer1::Dims& dims) {
  std::string out = "(";
  for (int d = 0; d < dims.nbDims; ++d) {
    if (d > 0) {
      out += ", ";
    }
    out += std::to_string(dims.d[d]);
  }
  return out + ")";
}

// Auto-selection failing says nothing on its own about which input is out of
// range, and the offending shapes and every profile's envelope are already in
// hand. Print them so the fix does not need a rebuild with extra logging.
void log_no_profile_matches(const EngineHandle& handle, const std::vector<nvinfer1::Dims>& input_dims) {
  ET_LOG(
      Error,
      "TensorRTBackend::execute: none of the engine's %d optimization profiles accept the input shapes; "
      "fix the shapes or pin a profile with OptimizationProfileGuard",
      handle.profiles.size());
  for (size_t i = 0; i < input_dims.size(); ++i) {
    std::string ranges;
    for (int32_t p = 0; p < handle.profiles.size(); ++p) {
      const auto& bounds = handle.profiles.bounds[static_cast<size_t>(p)][i];
      ranges += "  profile " + std::to_string(p) + ": [" + dims_to_string(bounds.min) + ", " +
          dims_to_string(bounds.max) + "]";
    }
    ET_LOG(
        Error,
        "  input '%s' is %s;%s",
        handle.input_binding_names[i].c_str(),
        dims_to_string(input_dims[i]).c_str(),
        ranges.c_str());
  }
}

// Redundant with profile_fits() on the auto path, which already established the
// selected profile accepts these shapes. It is the only bounds check on the
// pinned and unset paths, where select_profile() never tests fit.
Error validate_input_dims(const EngineHandle& handle, int32_t profile, const std::vector<nvinfer1::Dims>& input_dims) {
  const auto& bounds = handle.profiles.bounds[static_cast<size_t>(profile)];
  // With no guard in scope this is the error a caller who forgot one gets, so say
  // that other profiles exist and how to reach them.
  const auto hint = [&handle]() -> std::string {
    if (handle.profiles.size() <= 1) {
      return "";
    }
    return "; this engine has " + std::to_string(handle.profiles.size()) +
        " profiles, so pin another with OptimizationProfileGuard or use OptimizationProfileGuard::automatic()";
  };
  for (size_t i = 0; i < input_dims.size(); ++i) {
    const char* name = handle.input_binding_names[i].c_str();
    const nvinfer1::Dims& dims = input_dims[i];
    if (dims.nbDims != bounds[i].min.nbDims) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: input '%s' rank %d does not match profile %d rank %d%s",
          name,
          dims.nbDims,
          profile,
          bounds[i].min.nbDims,
          hint().c_str());
      return Error::InvalidArgument;
    }
    for (int d = 0; d < dims.nbDims; ++d) {
      if (dims.d[d] < bounds[i].min.d[d] || dims.d[d] > bounds[i].max.d[d]) {
        ET_LOG(
            Error,
            "TensorRTBackend::execute: input '%s' dim %d is %ld, outside profile %d bounds [%ld, %ld]%s",
            name,
            d,
            static_cast<long>(dims.d[d]),
            profile,
            static_cast<long>(bounds[i].min.d[d]),
            static_cast<long>(bounds[i].max.d[d]),
            hint().c_str());
        return Error::InvalidArgument;
      }
    }
  }
  return Error::Ok;
}

// setTensorAddress documents this alignment and does not check it. A tensor viewed at an offset into a
// larger buffer misses it, and the engine then returns a wrong answer or faults and leaves the CUDA
// context unusable.
constexpr uintptr_t kTensorAddressAlignment = 256;

bool is_tensor_address_aligned(const void* ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % kTensorAddressAlignment == 0;
}

// Grows one of the buffers execute() keeps across calls, the one for binding `name`, to at least `bytes`, and
// never past `limit`, the most any call of that binding can need, unless `bytes` is more. It is allocated in the
// engine's context: one allocated while a call from another regular context had that context current would go
// away with that context and leave the engine's later calls copying into freed memory.
Error grow_kept_buffer(
    EngineHandle& engine,
    bool capturing,
    const std::string& name,
    void*& buffer,
    size_t& capacity,
    size_t bytes,
    size_t limit = SIZE_MAX) {
  // A Global or ThreadLocal capture refuses the cudaMalloc and the cudaFree of a growth and is invalidated, and a
  // Relaxed one runs them uncaptured.
  if (capturing) {
    // Two lines, because ExecuTorch cuts a log line at 255 characters.
    ET_LOG(
        Error,
        "TensorRTBackend::execute: '%s' needs a larger buffer of the delegate while the stream is capturing a CUDA graph.",
        name.c_str());
    ET_LOG(
        Error,
        "TensorRTBackend::execute: a capture cannot allocate one. Run the method once with the same buffers and shapes before the capture.");
    return Error::NotSupported;
  }
  ContextScope scope(engine.context, engine.context != nullptr);
  if (!scope.ok()) {
    return Error::MemoryAllocationFailed;
  }
  size_t new_capacity = bytes;
  const auto recorded = std::find(engine.recorded_buffers.begin(), engine.recorded_buffers.end(), buffer);
  if (recorded != engine.recorded_buffers.end()) {
    engine.recorded_buffers.erase(recorded);
    engine.kept_for_graphs.push_back(buffer);
    // A kept buffer lives until the handle is destroyed. Doubling keeps few of them, where exact sizes would keep
    // one buffer per size a caller records at.
    new_capacity = std::max(bytes, std::min(2 * capacity, limit));
  } else if (buffer != nullptr) {
    cudaFree(buffer);
  }
  if (cudaMalloc(&buffer, new_capacity) != cudaSuccess) {
    // The doubling only limits what later recordings keep, so a call that fits in `bytes` still runs.
    cudaGetLastError();
    if (new_capacity == bytes || cudaMalloc(&buffer, bytes) != cudaSuccess) {
      buffer = nullptr;
      capacity = 0;
      return Error::MemoryAllocationFailed;
    }
    new_capacity = bytes;
  }
  capacity = new_capacity;
  return Error::Ok;
}

// Size-1 dims are skipped, since they move no element. ExecuTorch requires strides, but the version pinned here
// returns none for a tensor built without them instead of asserting, so such a tensor reads as row-major.
int innermost_non_row_major_dim(const exec_aten::Tensor& t) {
  const auto strides = t.strides();
  if (strides.data() == nullptr) {
    return -1;
  }
  int64_t row_major_stride = 1;
  for (int d = static_cast<int>(t.dim()) - 1; d >= 0; --d) {
    if (t.size(d) != 1 && strides[d] != row_major_stride) {
      return d;
    }
    row_major_stride *= t.size(d);
  }
  return -1;
}

// Each row of the 2-D copies is a run of the row-major inner dims, so no CUDA kernel is needed. An outer dim whose
// stride spans all the rows so far joins them, so channels-last costs one copy per channel, not one per image row.
cudaError_t copy_to_row_major(void* dst, const exec_aten::Tensor& src, cudaStream_t stream) {
  const int dim = innermost_non_row_major_dim(src);
  const size_t element_size = static_cast<size_t>(src.element_size());
  size_t row_bytes = element_size;
  for (int d = dim + 1; d < src.dim(); ++d) {
    row_bytes *= static_cast<size_t>(src.size(d));
  }
  const size_t pitch = static_cast<size_t>(src.strides()[dim]);
  size_t rows = static_cast<size_t>(src.size(dim));
  int top = dim;
  while (top > 0 && static_cast<size_t>(src.strides()[top - 1]) == rows * pitch) {
    rows *= static_cast<size_t>(src.size(--top));
  }
  size_t blocks = 1;
  for (int d = 0; d < top; ++d) {
    blocks *= static_cast<size_t>(src.size(d));
  }
  const auto* src_bytes = static_cast<const uint8_t*>(src.const_data_ptr());
  auto* dst_bytes = static_cast<uint8_t*>(dst);
  for (size_t block = 0; block < blocks; ++block) {
    size_t src_offset = 0;
    size_t index = block;
    for (int d = top - 1; d >= 0; --d) {
      const size_t size = static_cast<size_t>(src.size(d));
      src_offset += index % size * static_cast<size_t>(src.strides()[d]);
      index /= size;
    }
    const cudaError_t err = cudaMemcpy2DAsync(
        dst_bytes + block * rows * row_bytes,
        row_bytes,
        src_bytes + src_offset * element_size,
        pitch * element_size,
        row_bytes,
        rows,
        cudaMemcpyDefault,
        stream);
    if (err != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

// What execute() needs to know about a buffer, from one cuPointerGetAttributes per buffer, or two for a buffer on
// another GPU asked from a thread with no current context.
struct BufferPlacement {
  // Device or managed memory.
  bool cuda_accessible = false;
  // Host memory that CUDA has not pinned or registered.
  bool pageable_host = false;
  // The device of a buffer on another GPU that this engine cannot address, or -1.
  int foreign_device = -1;
};

// Asks the driver for only these 4 attributes, which costs less than a cudaPointerGetAttributes and gives the same
// answers, except on a thread with no current context: there a peer-mapped buffer on another GPU gets an address from
// the engine's context and is accepted, where cudaPointerGetAttributes gives none. Plain host memory is not an error
// here: it reads as memory type 0.
BufferPlacement placement_of(const void* ptr, int engine_device, CUcontext engine_context) {
  static const auto get_attributes =
      driver_entry_point<PFN_cuPointerGetAttributes_v7000>("cuPointerGetAttributes", 7000);
  BufferPlacement placement;
  if (ptr == nullptr || get_attributes == nullptr) {
    return placement;
  }
  unsigned int type = 0;
  unsigned int managed = 0;
  int device = -1;
  CUdeviceptr device_pointer = 0;
  CUpointer_attribute attributes[] = {
      CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
      CU_POINTER_ATTRIBUTE_IS_MANAGED,
      CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
      CU_POINTER_ATTRIBUTE_DEVICE_POINTER};
  void* values[] = {&type, &managed, &device, &device_pointer};
  if (get_attributes(4, attributes, values, reinterpret_cast<CUdeviceptr>(ptr)) != CUDA_SUCCESS) {
    return placement;
  }
  // Managed memory reads as device memory on most GPUs, and as host memory on a Jetson Orin.
  placement.cuda_accessible = type == CU_MEMORYTYPE_DEVICE || managed != 0;
  placement.pageable_host = type == 0 && managed == 0;
  // A non-null device pointer is an address usable from here, which is the question. Asking instead
  // whether the two cards CAN reach each other answered yes on every pair measured and still faulted,
  // because a mapping has to be enabled per pair; refusing outright then rejected buffers that work
  // once it is. Managed memory is never refused.
  if (type == CU_MEMORYTYPE_DEVICE && managed == 0 && device != engine_device && device_pointer == 0) {
    // The driver gives no address while no context is current, as on a thread that has made no CUDA call yet. So
    // that case asks again from the engine's context, which is where a mapping to the other card is enabled.
    static const auto get_current = driver_entry_point<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent", 4000);
    CUcontext current = nullptr;
    if (engine_context != nullptr && get_current != nullptr && get_current(&current) == CUDA_SUCCESS &&
        current == nullptr) {
      ContextScope scope(engine_context, true);
      CUpointer_attribute attribute = CU_POINTER_ATTRIBUTE_DEVICE_POINTER;
      void* value = &device_pointer;
      if (!scope.ok() || get_attributes(1, &attribute, &value, reinterpret_cast<CUdeviceptr>(ptr)) != CUDA_SUCCESS) {
        device_pointer = 0;
      }
    }
    if (device_pointer == 0) {
      placement.foreign_device = device;
    }
  }
  return placement;
}

bool has_sizes(const exec_aten::Tensor& tensor, const nvinfer1::Dims& dims) {
  return tensor.dim() == dims.nbDims && std::equal(tensor.sizes().begin(), tensor.sizes().end(), dims.d);
}

// A caller's hold on one device's shared scratch: the device lock, plus the
// buffer a growth displaced, freed once that lock is dropped.
//
// The lock spans the enqueue, not just the choice of buffer. A claimant that
// released it as soon as it had a buffer would leave its enqueue live for a
// window the marker's event does not yet cover, and a second claimant entering
// that window is handed the same buffer and told to wait for the enqueue before
// it -- so nothing orders the two and both write the same scratch. The failure
// is silent: wrong output, no CUDA error, no TensorRT error.
//
// This lock nests inside the per-handle EngineHandle::mu, which already spans
// the enqueue, and is never taken in the other order. A pooled call only ever
// tries cuda_graph_capture_mutex() while holding it, never waits for it, and
// nothing takes this lock while holding that one.
//
// Once the drain guard in execute() is armed, an early return drains the stream
// before this lock is dropped, because the claim is declared before the guard. A
// failed enqueue can have queued work on the buffer, and a claimant handed it
// then would race it.
class SharedScratchClaim {
 public:
  SharedScratchClaim() = default;
  SharedScratchClaim(const SharedScratchClaim&) = delete;
  SharedScratchClaim& operator=(const SharedScratchClaim&) = delete;
  ~SharedScratchClaim() {
    // A claim that still holds a retired buffer here was never released, so
    // execute() returned between the claim and the release below -- a refused
    // install, a refused enqueue, or a failed record of one already submitted.
    // The disposal it makes is the one every other path makes, and it has the
    // bytes back before it returns, so a bail-out after a growth costs the
    // retired buffer and not the whole pool.
    //
    // The return is the caller's to report, and on this path there is no caller
    // left to report it to: an execute() that returned early has already failed.
    (void)release();
  }

  SharedScratchDevice& hold(int device_id) {
    dev_ = &scratch_pool().get(device_id);
    device_id_ = device_id;
    lock_ = std::unique_lock<std::mutex>(dev_->mu);
    return *dev_;
  }

  // Null until hold() runs and null again after release(): non-null exactly while
  // this claim holds the device's lock.
  SharedScratchDevice* device() const {
    return dev_;
  }

  // Takes ownership of a buffer a growth displaced, to be freed by release().
  // `wait_for` is the marker event the enqueues that used it were recorded on, or
  // null if none were; `disposal_stream` is the pool's own stream for this device,
  // or null if one could not be created.
  void retire(void* buffer, cudaEvent_t wait_for, cudaStream_t disposal_stream) {
    retired_ = buffer;
    retired_wait_ = wait_for;
    disposal_stream_ = disposal_stream;
  }

  // Records a growth for release() to log once the lock is dropped: a log sink can
  // block, and every pooled engine on this device waits for this lock meanwhile.
  void note_growth(size_t bytes, bool first_buffer) {
    grown_bytes_ = bytes;
    first_buffer_ = first_buffer;
  }

  // Drops the lock, and the device pointer with it so device() cannot hand out a
  // pointer this claim no longer holds the lock for. Then disposes of whatever a
  // growth displaced, after the unlock, because that disposal waits for an enqueue
  // another pooled engine on this device has nothing to do with.
  //
  // The disposal reads nothing the caller supplies and asks nothing about it: wait
  // on the host for the enqueue the marker names, queue the free on the pool's own
  // stream for this device, and synchronize that stream, which is what has the
  // bytes back before this returns. It is the same three steps on every path,
  // including the destructor's, so a return added between the claim and the
  // release cannot change what the disposal does. Deciding instead from what the
  // calling execute() has still to do is a claim about the caller, and three
  // defects on this path in a row were a disposal getting that claim wrong.
  //
  // The free is stream-ordered, and on the pool's own stream, for two reasons. A
  // device-wide cudaFree waits for everything queued on the device rather than for
  // the work that touched the buffer, and that wait has no upper bound. And a
  // cudaFreeAsync of a cudaMalloc'd pointer, which is what the pool holds, hands
  // the bytes back at the next synchronize of the stream it was queued on and at
  // no point before it, so whoever queues the free has to be able to promise that
  // synchronize -- which a caller on the path this pool exists for cannot, since it
  // never synchronizes its stream and is free to destroy it the moment execute()
  // returns. The README's shared activation scratch section has the measurements
  // behind both.
  //
  // cudaFreeAsync needs the device's stream-ordered allocator, which not every
  // platform has. Where it is missing, or the pool's stream could not be created,
  // the free is device-wide instead and blocks until the device is idle.
  //
  // Returns false when the wait for the enqueue failed, which leaves the buffer
  // leaked rather than freed under a live enqueue; the caller reports it. Frees on
  // the current device, which must still be the buffer's.
  bool release() {
    void* const retired = retired_;
    const cudaEvent_t wait_for = retired_wait_;
    const cudaStream_t disposal_stream = disposal_stream_;
    // Clearing the pointer is what stops the destructor's release from disposing
    // of the same buffer twice.
    retired_ = nullptr;
    if (lock_.owns_lock()) {
      lock_.unlock();
    }
    dev_ = nullptr;
    if (grown_bytes_ != 0) {
      ET_LOG(
          Info,
          "TensorRTBackend::execute: shared scratch pool (device %d) %s %zu bytes",
          device_id_,
          first_buffer_ ? "allocated" : "grew to",
          grown_bytes_);
      grown_bytes_ = 0;
    }
    if (retired == nullptr) {
      return true;
    }
    if (!wait_for_the_enqueue_that_used_it(wait_for)) {
      return false;
    }
    if (disposal_stream == nullptr || !free_on_the_pools_stream(retired, disposal_stream)) {
      free_device_wide(retired);
    }
    return true;
  }

 private:
  // Waits for the enqueue that last used the retired buffer, so the free below is
  // not made under one still reading it. `wait_for` is the device's handoff marker,
  // so where the calling execute() has already recorded its own enqueue there, the
  // wait covers that one as well. Unbounded either way -- it is a whole inference,
  // and the execute() contract says as much.
  bool wait_for_the_enqueue_that_used_it(cudaEvent_t wait_for) {
    if (wait_for == nullptr) {
      return true;
    }
    const cudaError_t wait_err = cudaEventSynchronize(wait_for);
    if (wait_err != cudaSuccess) {
      // This wait is the only thing keeping the free off a buffer an enqueue may
      // still be reading, so a failed wait leaks it instead. What it reports is
      // usually an asynchronous fault raised by earlier work on this device.
      ET_LOG(
          Error,
          "TensorRTBackend::execute: waiting for the enqueue on the replaced shared activation scratch on device %d failed (%s), which for a wait on device work is usually an earlier asynchronous fault on this device surfacing here; leaking that buffer rather than freeing it under a live enqueue",
          device_id_,
          cudaGetErrorString(wait_err));
      cudaGetLastError();
      return false;
    }
    return true;
  }

  // Queues the free on the pool's stream for this device and synchronizes it,
  // which is what returns the bytes. Reports whether the buffer was freed, so a
  // refusal falls back to the device-wide free; a synchronize that fails after the
  // free was accepted is not one, and freeing again would be freeing twice.
  bool free_on_the_pools_stream(void* retired, cudaStream_t disposal_stream) {
    const cudaError_t free_err = cudaFreeAsync(retired, disposal_stream);
    if (free_err != cudaSuccess) {
      // The error is this call's own, so it is cleared here rather than left for
      // the next CUDA call in execute() to report under its own name.
      cudaGetLastError();
      if (free_err == cudaErrorNotSupported) {
        ET_LOG(
            Info,
            "TensorRTBackend::execute: device %d has no stream-ordered allocator, so the free of the shared activation scratch buffer a pool growth replaced falls back to a device-wide free, which blocks this call until the device is idle",
            device_id_);
      } else {
        // Any other code is a fault on a device that does have the allocator, so
        // this does not say the platform lacks one.
        ET_LOG(
            Info,
            "TensorRTBackend::execute: the stream-ordered free of the shared activation scratch buffer a pool growth replaced on device %d returned %s, so it falls back to a device-wide free, which blocks this call until the device is idle",
            device_id_,
            cudaGetErrorString(free_err));
      }
      return false;
    }

    const cudaError_t sync_err = cudaStreamSynchronize(disposal_stream);
    if (sync_err != cudaSuccess) {
      // Nothing was on this stream but the free, and the enqueue it had to follow
      // was already waited for, so a failure here is a fault this device was
      // already in. Whether the bytes came back is not knowable from it.
      ET_LOG(
          Error,
          "TensorRTBackend::execute: synchronizing the shared activation scratch pool's disposal stream on device %d reported %s, so the free of the buffer a growth replaced may not have returned its bytes",
          device_id_,
          cudaGetErrorString(sync_err));
      cudaGetLastError();
    }
    return true;
  }

  void free_device_wide(void* retired) {
    const cudaError_t err = cudaFree(retired);
    if (err != cudaSuccess) {
      // cudaFree synchronizes, so what it reports is more often an earlier
      // asynchronous fault on this device than a fault in the free -- which is
      // why the message does not call it one.
      ET_LOG(
          Error,
          "TensorRTBackend::execute: freeing the shared activation scratch buffer that a pool growth replaced on device %d reported %s; a device-wide free reports whatever fault this device is already in, so this need not be the pool's",
          device_id_,
          cudaGetErrorString(err));
      // Clears a non-sticky error so it does not resurface under the name of the
      // next CUDA call in execute(). A sticky one survives the clear and will
      // resurface anyway; the caller learns of it from that call.
      cudaGetLastError();
    }
  }

  SharedScratchDevice* dev_ = nullptr;
  int device_id_ = -1;
  std::unique_lock<std::mutex> lock_;
  void* retired_ = nullptr;
  cudaEvent_t retired_wait_ = nullptr;
  cudaStream_t disposal_stream_ = nullptr;
  size_t grown_bytes_ = 0;
  bool first_buffer_ = false;
};

// The driver's 64-bit stream memory operations, which carry the pool's handoff
// from one enqueue to the next. Null on a driver that lacks them.
struct StreamMemoryOps {
  PFN_cuStreamWaitValue64_v11070 wait = nullptr;
  PFN_cuStreamWriteValue64_v11070 write = nullptr;
};

const StreamMemoryOps& stream_memory_ops() {
  static const StreamMemoryOps ops{
      driver_entry_point<PFN_cuStreamWaitValue64_v11070>("cuStreamWaitValue64", 11070),
      driver_entry_point<PFN_cuStreamWriteValue64_v11070>("cuStreamWriteValue64", 11070)};
  return ops;
}

const char* driver_error_string(CUresult result) {
  static const auto get_string = driver_entry_point<PFN_cuGetErrorString_v6000>("cuGetErrorString", 6000);
  const char* text = nullptr;
  return get_string != nullptr && get_string(result, &text) == CUDA_SUCCESS && text != nullptr
      ? text
      : "unknown CUDA driver error";
}

bool device_has_stream_memory_ops(int device_id) {
  static const auto get_device = driver_entry_point<PFN_cuDeviceGet_v2000>("cuDeviceGet", 2000);
  static const auto get_attribute = driver_entry_point<PFN_cuDeviceGetAttribute_v2000>("cuDeviceGetAttribute", 2000);
  const StreamMemoryOps& ops = stream_memory_ops();
  CUdevice device = 0;
  int supported = 0;
  return ops.wait != nullptr && ops.write != nullptr && get_device != nullptr && get_attribute != nullptr &&
      get_device(&device, device_id) == CUDA_SUCCESS &&
      get_attribute(&supported, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, device) == CUDA_SUCCESS &&
      supported != 0;
}

// Allocates the pool's handoff flag in `context` on the current device and clears it before
// any claimant can read it. cudaMalloc does not clear memory and the wait compares
// cyclically, so a stale value could let the first wait pass early, or leave the
// flag behind the sequence and every later pooled call waiting forever. The clear
// runs on a stream of its own and is waited for, once per device, so no caller's
// stream is involved.
Error make_handoff_flag(int device_id, CUcontext context, void*& out_flag) {
  ContextScope scope(context, context != nullptr);
  void* flag = nullptr;
  if (!scope.ok() || cudaMalloc(&flag, sizeof(std::uint64_t)) != cudaSuccess) {
    cudaGetLastError();
    ET_LOG(
        Error,
        "TensorRTBackend::execute: failed to allocate the shared activation scratch handoff flag on device %d",
        device_id);
    return Error::MemoryAllocationFailed;
  }
  cudaStream_t clear_stream = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&clear_stream, cudaStreamNonBlocking);
  if (err == cudaSuccess) {
    err = cudaMemsetAsync(flag, 0, sizeof(std::uint64_t), clear_stream);
    const cudaError_t sync_err = cudaStreamSynchronize(clear_stream);
    if (err == cudaSuccess) {
      err = sync_err;
    }
    (void)cudaStreamDestroy(clear_stream);
  }
  if (err != cudaSuccess) {
    (void)cudaFree(flag);
    cudaGetLastError();
    ET_LOG(
        Error,
        "TensorRTBackend::execute: failed to clear the shared activation scratch handoff flag on device %d: %s",
        device_id,
        cudaGetErrorString(err));
    return Error::Internal;
  }
  out_flag = flag;
  return Error::Ok;
}

// What a call needing no activation scratch is given when the pool holds nothing
// yet. It cannot be given nothing: enqueueV3 refuses a kUSER_MANAGED context with
// no device memory installed as soon as the engine reports needing any under some
// shape, whatever the shapes actually bound need. So the pool starts at the
// smallest allocation that satisfies that check and the first call with a real
// requirement grows it -- as against standing the engine's profile-wide figure in
// for the zero, which would pin the pool at the largest shape the engine admits
// on the strength of a call that uses none of it.
constexpr size_t kMinPooledScratchBytes = 1;

// Refuses a pooled call whose stream is capturing a CUDA graph.
//
// The handoff's wait on the pool's event, recorded outside the capture, fails
// with cudaErrorStreamCaptureIsolation and invalidates the capture under every
// mode. Its wait on the pool's flag and its write of the flag after the enqueue
// are recorded into the capture with no error, so a replay would write a stale
// value, leaving the flag behind the sequence and every later pooled call on
// the device waiting forever. A growth's cudaMalloc and its disposal of the
// buffer it replaces invalidate the capture under every mode but
// cudaStreamCaptureModeRelaxed, and under Relaxed run uncaptured, leaving a
// replay pointed at a buffer the pool may since have freed. None of that fails
// cleanly: the caller learns of it from a wrong replay, or only when
// cudaStreamEndCapture hands back an error and a null graph. Refusing names the
// cause instead.
//
// execute() calls this ahead of every CUDA call it makes that a capture cannot
// take, not just the pool's own: the cudaFree(nullptr) that makes a context
// current for a default stream, the cudaEventSynchronize on a previous enqueue,
// the cudaMalloc that grows an input staging buffer, and, for a call that
// queued work before failing, the cudaStreamSynchronize of its early return.
// Any of them leaves a refusal made after it nothing to save. Only the device
// query and the device switch run earlier, and a capture takes both.
//
// It sees only `stream`, and there is no query for "is any capture live in this
// process": a capture on another stream under Global, or under ThreadLocal from
// this thread, is invalidated by the pool's calls just the same and is not caught.
// The header and the README say so.
//
// The query fails in two ways, and they are not the same answer.
// cudaErrorStreamCaptureImplicit -- `stream` is the legacy stream and some other
// stream is capturing -- is a capture, so it is refused with the rest. Any other
// code is not a capture at all: cudaStreamIsCapturing also hands back a sticky
// fault left by earlier work on this device, measured on an A100 with CUDA 12.8
// after an illegal memory access, returning that fault with the status still
// cudaStreamCaptureStatusNone. Answering that with the capture refusal names a
// cause that is not there and buries the one that is, so it is reported as itself.
Error refuse_pooled_call_on_a_capturing_stream(cudaStream_t stream, int device_id) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  const cudaError_t capture_err = cudaStreamIsCapturing(stream, &capture);
  if (capture_err != cudaSuccess && capture_err != cudaErrorStreamCaptureImplicit) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: could not tell whether the selected stream is capturing a CUDA graph, because cudaStreamIsCapturing on device %d reported %s. That code is not a capture, and it need not be this call's doing: cudaStreamIsCapturing also hands back a sticky fault left by earlier work on this device. The shared activation scratch pool reports it because it is the first thing here to ask the device a question.",
        device_id,
        cudaGetErrorString(capture_err));
    // The query's own failure is this call's, not the next one's; a sticky fault
    // survives the clear and resurfaces on whatever this thread calls next, which
    // is where an unpooled call would have reported it.
    cudaGetLastError();
    return Error::InvalidProgram;
  }
  if (capture_err == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
    return Error::Ok;
  }
  // Two lines, because ExecuTorch cuts a log line at 255 characters.
  ET_LOG(
      Error,
      "TensorRTBackend::execute: the selected stream is capturing a CUDA graph (%s), which the shared activation scratch pool on device %d does not support.",
      capture_err == cudaSuccess ? "capture in progress" : cudaGetErrorString(capture_err),
      device_id);
  ET_LOG(
      Error,
      "TensorRTBackend::execute: load the engine with '%s' and '%s' off to capture its calls. The capture section of the backend README has the detail.",
      kSharedActivationScratchKey,
      kCudaGraphsKey);
  if (capture_err != cudaSuccess) {
    // cudaErrorStreamCaptureImplicit, the one failure that still reports a
    // capture. Its error is the query's own, so it is cleared here rather than
    // left for the next CUDA call to report under its own name. Not on the
    // ordinary refusal: there the query succeeded, so anything pending on this
    // thread was left by earlier work and belongs to whoever calls CUDA next.
    cudaGetLastError();
  }
  return Error::NotSupported;
}

// Settles, once for an unpooled call and before it queues anything, whether `stream` is capturing a CUDA graph.
// Any status but None counts, an Invalidated capture too, since it still refuses what an active one refuses.
// The driver is asked first because, unlike the runtime, it does not make a context current on a thread that has
// none, so a later cudaFree(nullptr) still runs, and fails under another thread's global capture before anything
// is queued. Only a default stream needs a current context to answer. With none, this thread has not used CUDA, so
// its per-thread stream is not capturing. The legacy stream can still be reached by another thread's capture, so
// it is asked through the runtime. cudaErrorStreamCaptureImplicit is the legacy stream while another blocking
// stream captures: that stream records nothing, and work on it would invalidate the other capture, so the call is
// refused. A capture on a non-blocking stream does not involve the legacy stream, and is not reported. Any other
// failure is reported as itself, with the pooled check's code.
Error unpooled_capture_state(cudaStream_t stream, int device_id, bool& capturing) {
  static const auto is_capturing = driver_entry_point<PFN_cuStreamIsCapturing_v10000>("cuStreamIsCapturing", 10000);
  static const auto get_current = driver_entry_point<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent", 4000);
  CUstreamCaptureStatus driver_capture = CU_STREAM_CAPTURE_STATUS_NONE;
  const CUresult driver_err = is_capturing != nullptr
      ? is_capturing(reinterpret_cast<CUstream>(stream), &driver_capture)
      : CUDA_ERROR_NOT_FOUND;
  if (driver_err == CUDA_SUCCESS) {
    capturing = driver_capture != CU_STREAM_CAPTURE_STATUS_NONE;
    return Error::Ok;
  }
  cudaError_t capture_err = cudaErrorStreamCaptureImplicit;
  if (driver_err != CUDA_ERROR_STREAM_CAPTURE_IMPLICIT) {
    CUcontext current = nullptr;
    if (stream == cudaStreamPerThread && get_current != nullptr && get_current(&current) == CUDA_SUCCESS &&
        current == nullptr) {
      capturing = false;
      return Error::Ok;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    capture_err = cudaStreamIsCapturing(stream, &capture);
    if (capture_err == cudaSuccess) {
      capturing = capture != cudaStreamCaptureStatusNone;
      return Error::Ok;
    }
    // The query's own error is this call's, not the next one's. A sticky fault survives the clear.
    cudaGetLastError();
  }
  if (capture_err == cudaErrorStreamCaptureImplicit) {
    // Two lines, because ExecuTorch cuts a log line at 255 characters.
    ET_LOG(
        Error,
        "TensorRTBackend::execute: the selected stream is the legacy default stream of device %d, and another stream is capturing a CUDA graph, which work on it would invalidate.",
        device_id);
    ET_LOG(Error, "TensorRTBackend::execute: select the capturing stream with CallerStreamGuard to record the call.");
    return Error::NotSupported;
  }
  ET_LOG(
      Error,
      "TensorRTBackend::execute: could not tell whether the selected stream is capturing a CUDA graph: cudaStreamIsCapturing on device %d reported %s.",
      device_id,
      cudaGetErrorString(capture_err));
  return Error::InvalidProgram;
}

// Refuses a pooled call on a stream of another device or of another regular CUDA context than the
// engine's, a new context with the handle of the engine's destroyed one included. Such a call would
// claim, and maybe grow, the pool, and only then fail in enqueueV3. A green context stream reports the
// primary context of its device, so it passes when the engine was loaded in that context.
Error refuse_pooled_call_from_another_context(cudaStream_t stream, const EngineHandle& engine) {
  static const auto get_context = driver_entry_point<PFN_cuStreamGetCtx_v12050>("cuStreamGetCtx", 12050);
  static const auto get_id = driver_entry_point<PFN_cuCtxGetId_v12000>("cuCtxGetId", 12000);
  CUcontext context = nullptr;
  CUgreenCtx green = nullptr;
  if (engine.context == nullptr || get_context == nullptr || get_context(stream, &context, &green) != CUDA_SUCCESS) {
    return Error::Ok;
  }
  // The driver gives a destroyed context's handle to a new one, so the same handle is the engine's context only
  // when the id matches too. An id that cannot be read, as on a driver without cuCtxGetId, counts as a match.
  unsigned long long id = 0;
  if (context == engine.context &&
      (engine.context_id == 0 || get_id == nullptr || get_id(context, &id) != CUDA_SUCCESS ||
       id == engine.context_id)) {
    return Error::Ok;
  }
  ET_LOG(
      Error,
      "TensorRTBackend::execute: the selected stream belongs to another CUDA device or regular CUDA context than the one this engine on the shared activation scratch was loaded in, on device %d",
      engine.device_id);
  return Error::InvalidState;
}

// Sets out_ptr to a buffer of at least `need` bytes on `device_id`, with `stream`
// ordered after the enqueue that last used the buffer: by a wait on the pool's event,
// and on its flag where the device has 64-bit stream memory operations. Returns
// with `claim` holding the device's lock: the caller must submit its enqueue, call
// record_shared_scratch_enqueue, and only then release the claim. On a device with
// no flag the caller keeps the claim until the call has finished.
//
// The buffer's capacity is not reported, because no caller has any use for it:
// what a call installs on its context is its own requirement, not whatever the
// pool grew to for someone else.
//
// What the pool makes is made in `context`, the engine's: the thread's current
// context may be a green context or another regular context, which the caller
// may destroy first. `context_id` is that context's id, which the pool keeps to
// refuse an engine of another context.
//
// `need` is a real request and never zero -- execute() substitutes
// kMinPooledScratchBytes for a zero before calling, so that the size the pool
// guarantees and the size the context is told it owns are one figure and not two.
//
// The caller must already have refused a capturing `stream`; see
// refuse_pooled_call_on_a_capturing_stream for what the handoff and a growth would
// do to the capture.
//
// Must be called with `device_id` already current when `context` is null:
// everything the pool makes is otherwise made with `context` pushed.
//
// The first call on a device makes the handoff's flag, or learns the device cannot
// wait on one. A flag that could not be allocated fails the call, so on a device
// that can wait on a flag no enqueue is recorded without it.
Error claim_shared_scratch(
    SharedScratchClaim& claim,
    int device_id,
    CUcontext context,
    unsigned long long context_id,
    size_t need,
    cudaStream_t stream,
    void*& out_ptr) {
  SharedScratchDevice& dev = claim.hold(device_id);
  if (dev.context_id != 0 && context_id != 0 && context_id != dev.context_id) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: the shared activation scratch on device %d belongs to the regular CUDA context of the device's first pooled call, and this engine was loaded in another one",
        device_id);
    return Error::InvalidState;
  }

  const SharedScratchHandoff handoff = shared_scratch_claim_event(dev, [context]() -> cudaEvent_t {
    ContextScope scope(context, context != nullptr);
    cudaEvent_t event = nullptr;
    // Blocking-sync so the host yields instead of busy-spinning. The only host
    // wait ever made on this event is the one a growth's disposal makes in
    // SharedScratchClaim::release(), and it waits for a whole inference; spinning
    // would burn a core for that time and be no faster. Nothing on a call that
    // does not grow the pool waits on it from the host, and the flag costs
    // nothing there.
    if (!scope.ok() ||
        cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
      // The pool's own failure, cleared where it is made: the caller is told by
      // the return, and leaving it pending would surface it under the name of
      // whatever this thread calls next.
      cudaGetLastError();
      return nullptr;
    }
    return event;
  });
  if (handoff.event == nullptr) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: failed to create the shared activation scratch handoff event on device %d",
        device_id);
    return Error::Internal;
  }
  // Tied once the pool holds something made in the context, so a first claim that made nothing leaves the
  // pool free for a later one in another context.
  if (dev.context_id == 0) {
    dev.context_id = context_id;
  }
  SharedScratchMarker& marker = dev.marker;
  if (marker.flag == nullptr && !marker.event_wait_only) {
    if (!device_has_stream_memory_ops(device_id)) {
      marker.event_wait_only = true;
    } else {
      const Error flag_err = make_handoff_flag(device_id, context, marker.flag);
      if (flag_err != Error::Ok) {
        return flag_err;
      }
    }
  }
  if (handoff.needs_wait) {
    // The event wait is the dependency CUDA documents for ordering streams, and the
    // flag wait keeps the order when the driver drops that event wait while another
    // thread uses the same stream. Neither blocks the host, so where there is a flag
    // the device's lock is not held while this call's GPU work runs.
    const cudaError_t event_err = cudaStreamWaitEvent(stream, handoff.event, 0);
    if (event_err != cudaSuccess) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: waiting for the enqueue that last used the shared activation scratch failed: %s",
          cudaGetErrorString(event_err));
      cudaGetLastError();
      return Error::InvalidState;
    }
    if (marker.flag != nullptr) {
      const CUresult result = stream_memory_ops().wait(
          reinterpret_cast<CUstream>(stream),
          reinterpret_cast<CUdeviceptr>(marker.flag),
          marker.sequence,
          CU_STREAM_WAIT_VALUE_GEQ);
      if (result != CUDA_SUCCESS) {
        ET_LOG(
            Error,
            "TensorRTBackend::execute: waiting on the shared activation scratch handoff flag failed: %s",
            driver_error_string(result));
        return Error::InvalidState;
      }
    }
  }

  const bool first_buffer = dev.buffer == nullptr;
  RetiredScratch retired;
  void* const buffer = shared_scratch_get_or_grow(
      dev,
      need,
      [&claim, first_buffer, context](size_t bytes) -> void* {
        ContextScope scope(context, context != nullptr);
        void* p = nullptr;
        if (!scope.ok() || cudaMalloc(&p, bytes) != cudaSuccess) {
          cudaGetLastError();
          return nullptr;
        }
        claim.note_growth(bytes, first_buffer);
        return p;
      },
      retired);
  if (buffer == nullptr) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: failed to allocate %zu bytes of shared activation scratch on device %d",
        need,
        device_id);
    return Error::MemoryAllocationFailed;
  }

  // The retired buffer is disposed of at release(), with the device's lock
  // dropped; see SharedScratchClaim::release() for what that costs. Nothing here
  // makes a CUDA call that blocks on device work under that lock -- the stream is
  // created and not waited on, and only a growth that displaced a buffer creates
  // one at all.
  if (retired.buffer != nullptr) {
    const cudaStream_t disposal_stream = shared_scratch_disposal_stream(dev, [device_id, context]() -> cudaStream_t {
      ContextScope scope(context, context != nullptr);
      cudaStream_t stream_for_disposals = nullptr;
      // Non-blocking, so a free queued here is not ordered against the legacy
      // default stream: the disposal waits for the enqueue that used the buffer
      // and for nothing else, and the legacy stream would add whatever any other
      // library on this device happens to have queued on it.
      if (!scope.ok() || cudaStreamCreateWithFlags(&stream_for_disposals, cudaStreamNonBlocking) != cudaSuccess) {
        // The pool's own failure, cleared where it is made: the disposal falls
        // back to a device-wide free and says so, and leaving this pending would
        // surface it under the name of whatever this thread calls next.
        cudaGetLastError();
        ET_LOG(
            Info,
            "TensorRTBackend::execute: could not create the shared activation scratch pool's disposal stream on device %d, so this growth's free of the buffer it replaced is device-wide",
            device_id);
        return nullptr;
      }
      return stream_for_disposals;
    });
    claim.retire(retired.buffer, retired.wait_for, disposal_stream);
  }

  out_ptr = buffer;
  return Error::Ok;
}

// Records the enqueue now in flight on `stream` against the claimed device's
// shared scratch, so the next call to claim_shared_scratch waits for it.
//
// Call on a `claim` that claim_shared_scratch returned Error::Ok on and that
// still holds the device's lock. Both halves matter, and together they are why
// neither the device nor the event below is checked: a claim's device is non-null
// exactly while it holds the lock, and claim_shared_scratch has already failed the
// call with Error::Internal if the marker had no event, which only the test-only
// reset clears again and that needs the lock this claim is holding.
Error record_shared_scratch_enqueue(SharedScratchClaim& claim, cudaStream_t stream) {
  SharedScratchMarker& marker = claim.device()->marker;
  const cudaEvent_t event = shared_scratch_mark_in_flight(*claim.device());
  const cudaError_t err = cudaEventRecord(event, stream);
  if (err != cudaSuccess) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: recording the completion event for the shared activation scratch enqueue failed: %s",
        cudaGetErrorString(err));
    cudaGetLastError();
    return Error::InvalidState;
  }
  if (marker.flag != nullptr) {
    // The sequence moves only once the write is queued, so a failed write leaves
    // the next claimant waiting for a value that was written; the caller drains
    // this enqueue before the claim is released.
    const std::uint64_t next = marker.sequence + 1;
    const CUresult result = stream_memory_ops().write(
        reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(marker.flag),
        next,
        CU_STREAM_WRITE_VALUE_DEFAULT);
    if (result != CUDA_SUCCESS) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: marking the shared activation scratch enqueue on the handoff flag failed: %s",
          driver_error_string(result));
      return Error::InvalidState;
    }
    marker.sequence = next;
  }
  return Error::Ok;
}

} // namespace

// ---------------------------------------------------------------------------
// is_available
// ---------------------------------------------------------------------------
bool TensorRTBackend::is_available() const {
  if (check_registration() != Error::Ok) {
    return false;
  }

  // Building it is the check, so a process that asks and loads nothing still carries one.
  return shared_runtime() != nullptr;
}

// ---------------------------------------------------------------------------
// init
//
// Loads the processed blob into a TensorRT engine handle. The engine is
// deserialized, or shared with a live handle loaded from the same engine bytes,
// device and weight streaming request. The handle is placement-new'd into memory
// provided by the ExecuTorch MemoryAllocator so that ExecuTorch owns the arena
// lifetime; destroy() calls the destructor.
// ---------------------------------------------------------------------------
Result<DelegateHandle*> TensorRTBackend::init(
    BackendInitContext& context,
    FreeableBuffer* processed,
    ArrayRef<CompileSpec> compile_specs) const {
  (void)compile_specs;

  const Error registration_result = check_registration();
  if (registration_result != Error::Ok) {
    return registration_result;
  }

  TORCHTRT_ET_CHECK_NOT_NULL(processed, Error::InvalidArgument, "TensorRTBackend::init: null processed buffer");
  TORCHTRT_ET_CHECK_NOT_NULL(processed->data(), Error::InvalidArgument, "TensorRTBackend::init: null processed buffer");

  TensorRTBlobHeader header;
  if (!TensorRTBlobHeader::parse(processed->data(), processed->size(), header)) {
    ET_LOG(Error, "TensorRTBackend::init: failed to parse TensorRT blob");
    return Error::InvalidProgram;
  }

#ifdef TRT_MAJOR_RTX
  constexpr const char* expected_family = "tensorrt_rtx";
#else
  constexpr const char* expected_family = "tensorrt";
#endif
  if (header.engine_family != expected_family) {
    ET_LOG(
        Error,
        "TensorRT delegate: engine family '%s' requires its matching delegate (this is '%s')",
        header.engine_family.c_str(),
        expected_family);
    return Error::InvalidProgram;
  }

  MemoryAllocator* allocator = context.get_runtime_allocator();
  TORCHTRT_ET_CHECK_NOT_NULL(allocator, Error::InvalidState, "TensorRTBackend::init: null runtime allocator");

  EngineHandle* handle = allocator->allocateInstance<EngineHandle>();
  TORCHTRT_ET_CHECK_NOT_NULL(
      handle, Error::MemoryAllocationFailed, "TensorRTBackend::init: EngineHandle allocation failed");
  new (handle) EngineHandle();
  std::unique_ptr<EngineHandle, EngineHandleDeleter> handle_guard(handle);

  handle->input_binding_names = std::move(header.input_binding_names);
  handle->output_binding_names = std::move(header.output_binding_names);
  handle->device_id = header.device_id;

  auto device_guard = ::executorch::extension::cuda::CUDAGuard::create(handle->device_id);
  if (!device_guard.ok()) {
    ET_LOG(Error, "TensorRTBackend::init: cannot select device %d", handle->device_id);
    return Error::InvalidProgram;
  }
  // TensorRT destroys the engine and its execution context in the context that was current when it
  // created them, and a green context current here may be destroyed first when the engine never runs on
  // its streams. So while one is current they are created in the device's primary context instead. Calls
  // still run in the context of the stream they are given. A driver older than CUDA 12.5 cannot tell that a
  // green context is current, so there they are created in it.
  static const auto get_stream_context = driver_entry_point<PFN_cuStreamGetCtx_v12050>("cuStreamGetCtx", 12050);
  CUcontext null_stream_context = nullptr;
  CUgreenCtx current_green = nullptr;
  if (get_stream_context != nullptr &&
      get_stream_context(nullptr, &null_stream_context, &current_green) == CUDA_SUCCESS && current_green != nullptr) {
    static const auto get_device = driver_entry_point<PFN_cuDeviceGet_v2000>("cuDeviceGet", 2000);
    static const auto retain = driver_entry_point<PFN_cuDevicePrimaryCtxRetain_v7000>("cuDevicePrimaryCtxRetain", 7000);
    CUdevice device = 0;
    if (get_device == nullptr || retain == nullptr || get_device(&device, handle->device_id) != CUDA_SUCCESS ||
        retain(&handle->retained_primary, device) != CUDA_SUCCESS) {
      handle->retained_primary = nullptr;
      ET_LOG(
          Error,
          "TensorRTBackend::init: a green context is current, and the primary context of device %d, where the engine is created instead, could not be retained",
          handle->device_id);
      return Error::InvalidState;
    }
  }
  ContextScope load_scope(handle->retained_primary, handle->retained_primary != nullptr);
  if (!load_scope.ok()) {
    ET_LOG(Error, "TensorRTBackend::init: could not make the primary context of device %d current", handle->device_id);
    return Error::InvalidState;
  }

  // Whether this device can reach pageable host memory at all. Speed is the query below.
  int pageable_access = 0;
  cudaError_t cuda_err = cudaDeviceGetAttribute(&pageable_access, cudaDevAttrPageableMemoryAccess, handle->device_id);
  if (cuda_err != cudaSuccess) {
    ET_LOG(
        Info,
        "TensorRTBackend::init: cudaDeviceGetAttribute(cudaDevAttrPageableMemoryAccess) failed: %s",
        cudaGetErrorString(cuda_err));
  }
  // Both, because reachable and reachable-without-per-page-faults are different questions.
  int pageable_via_page_tables = 0;
  cuda_err = cudaDeviceGetAttribute(
      &pageable_via_page_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, handle->device_id);
  if (cuda_err != cudaSuccess) {
    ET_LOG(
        Info,
        "TensorRTBackend::init: cudaDeviceGetAttribute(cudaDevAttrPageableMemoryAccessUsesHostPageTables) "
        "failed: %s",
        cudaGetErrorString(cuda_err));
  }
  handle->pageable_host_access = pageable_access != 0 && pageable_via_page_tables != 0;

  // One per process: TensorRT wants one runtime outliving every engine from it.
  nvinfer1::IRuntime* runtime = shared_runtime();
  TORCHTRT_ET_CHECK_NOT_NULL(
      runtime, Error::InvalidProgram, "TensorRTBackend::init: failed to create TensorRT runtime");

  // The weight streaming budget is parsed first, because it is part of the sharing key. It is a
  // non-negative decimal byte count and may come from two places, in order of precedence:
  //   1. A load-time backend option ("weight_streaming_budget" runtime spec) that
  //      the caller passes to Module::load(LoadBackendOptionsMap). This lets a
  //      deployment size the budget for its own GPU without re-exporting.
  //   2. The same key baked into the .pte as a compile spec at export, used as a
  //      default when no load-time option is given (and the only channel for
  //      loaders that cannot pass backend options yet, e.g. Python/Android).
  // When neither is present and the engine supports streaming, we apply
  // TensorRT's automatic budget, mirroring what the PyTorch runtimes do on
  // deserialize. Negative or malformed values are rejected as InvalidProgram.
  WsBudget ws_request;

  // (1) A load-time runtime spec takes precedence over the baked compile spec.
  // The value is a decimal byte string; a non-negative int is also accepted for
  // small budgets. A present-but-wrong-type or empty option is handled explicitly
  // so a runtime option is never silently dropped. The const char* returned by
  // get_runtime_spec points into the caller's LoadBackendOptionsMap storage, which
  // outlives init(); we parse it immediately and keep only the int64 result.

  const auto ws_runtime = context.get_runtime_spec<const char*>(kWeightStreamingBudgetKey);
  if (ws_runtime.ok()) {
    const char* const value = ws_runtime.get();
    // The option array need not be NUL terminated (the struct is public), so
    // bound the scan. An empty value means "unset", so fall through to (2).
    constexpr std::size_t kRuntimeBudgetMaxScan = 256;
    std::size_t len = 0;
    if (value != nullptr) {
      while (len < kRuntimeBudgetMaxScan && value[len] != '\0') {
        ++len;
      }
    }
    if (len > 0) {
      ws_request = parse_weight_streaming_budget(value, len);
      if (!ws_request.valid) {
        ET_LOG(Error, "TensorRTBackend::init: malformed weight_streaming_budget runtime option");
        return Error::InvalidProgram;
      }
    } else {
      // The option was supplied but carries no characters, so nothing was set. Say so
      // rather than falling through silently, since a caller who passed the option
      // expects it to take effect. The actual fallback is resolved below: either a
      // budget compile spec if the program carries one, or TensorRT's automatic
      // budget, so do not name one here.
      ET_LOG(Error, "TensorRTBackend::init: weight_streaming_budget runtime option is empty and was ignored");
    }
  } else if (ws_runtime.error() != Error::NotFound) {
    // The key is present but stored as a non-string type. Accept a non-negative
    // int for convenience (its 32-bit range only covers budgets under 2 GB);
    // otherwise reject it so a wrong-typed option is never silently ignored.
    const auto ws_runtime_int = context.get_runtime_spec<int>(kWeightStreamingBudgetKey);
    if (ws_runtime_int.ok() && ws_runtime_int.get() >= 0) {
      ws_request.valid = true;
      ws_request.bytes = ws_runtime_int.get();
    } else {
      ET_LOG(
          Error,
          "TensorRTBackend::init: weight_streaming_budget runtime option must be a "
          "non-negative int or a decimal byte string");
      return Error::InvalidProgram;
    }
  }

  // (2) Otherwise fall back to the compile spec baked into the .pte at export.
  if (!ws_request.valid) {
    const CompileSpec* ws_spec = nullptr;
    for (const auto& spec : compile_specs) {
      if (spec.key != nullptr && std::strcmp(spec.key, kWeightStreamingBudgetKey) == 0) {
        if (ws_spec != nullptr) {
          // The budget must appear at most once; a second match means the spec
          // list is inconsistent, so reject the program instead of guessing.
          ET_LOG(Error, "TensorRTBackend::init: duplicate weight_streaming_budget compile spec");
          return Error::InvalidProgram;
        }
        ws_spec = &spec;
      }
    }
    if (ws_spec != nullptr) {
      ws_request = parse_weight_streaming_budget(ws_spec->value.buffer, ws_spec->value.nbytes);
      if (!ws_request.valid) {
        ET_LOG(Error, "TensorRTBackend::init: malformed weight_streaming_budget compile spec");
        return Error::InvalidProgram;
      }
    }
  }

  // A saved setting must not override a host that explicitly refused recording.
  const auto process_graphs = cuda_graphs_option.load(std::memory_order_relaxed);
  bool cuda_graphs = process_graphs == CudaGraphsOption::Enabled;
  const CompileSpec* graphs_spec = nullptr;
  for (const auto& spec : compile_specs) {
    if (spec.key != nullptr && std::strcmp(spec.key, kCudaGraphsKey) == 0) {
      if (graphs_spec != nullptr) {
        ET_LOG(Error, "TensorRTBackend::init: duplicate %s compile spec", kCudaGraphsKey);
        return Error::InvalidProgram;
      }
      graphs_spec = &spec;
    }
  }
  if (graphs_spec != nullptr) {
    const auto* value = static_cast<const char*>(graphs_spec->value.buffer);
    if (value == nullptr || graphs_spec->value.nbytes != 1 || (value[0] != '0' && value[0] != '1')) {
      ET_LOG(Error, "TensorRTBackend::init: %s compile spec must be b\"0\" or b\"1\"", kCudaGraphsKey);
      return Error::InvalidProgram;
    }
    cuda_graphs = process_graphs != CudaGraphsOption::Disabled && value[0] == '1';
  }
  const auto graphs_option = context.get_runtime_spec<bool>(kCudaGraphsKey);
  if (graphs_option.ok()) {
    cuda_graphs = graphs_option.get();
  } else if (graphs_option.error() != Error::NotFound) {
    ET_LOG(Error, "TensorRTBackend::init: %s runtime option must be a boolean", kCudaGraphsKey);
    return Error::InvalidArgument;
  }

  // Read per load, not through set_option, so a load that must not share changes nothing for loads
  // on other threads.
  const auto share_spec = context.get_runtime_spec<bool>(kSharedEnginesKey);
  if (!share_spec.ok() && share_spec.error() != Error::NotFound) {
    ET_LOG(Error, "TensorRTBackend::init: %s runtime option must be a boolean", kSharedEnginesKey);
    return Error::InvalidArgument;
  }

  const void* engine_data = TensorRTBlobHeader::engine_data(processed->data(), header);
  std::size_t engine_size = header.engine_size;
  std::optional<FreeableBuffer> named_engine;
  if (!header.engine_key.empty()) {
    // A program exported with external_engine_data keeps its engines in a .ptd file, so a
    // missing map or key most likely means that file was not passed at load.
    const auto* named_data = context.get_named_data_map();
    TORCHTRT_ET_CHECK_NOT_NULL(
        named_data,
        Error::InvalidExternalData,
        "TensorRTBackend::init: the TensorRT engine is named data, but the program has none. If it was exported with external_engine_data, load it together with its .ptd file.");
    auto engine_buffer = named_data->get_data(header.engine_key);
    if (!engine_buffer.ok()) {
      if (engine_buffer.error() != Error::NotFound) {
        ET_LOG(
            Error,
            "TensorRTBackend::init: failed to read TensorRT engine '%s' from named data: %s",
            header.engine_key.c_str(),
            ::executorch::runtime::to_string(engine_buffer.error()));
        return engine_buffer.error();
      }
      ET_LOG(
          Error,
          "TensorRTBackend::init: the program's data has no TensorRT engine with key '%s'. If it was exported with external_engine_data, load it together with the .ptd file written with it.",
          header.engine_key.c_str());
      return Error::InvalidExternalData;
    }
    named_engine.emplace(std::move(engine_buffer.get()));
    engine_data = named_engine->data();
    engine_size = named_engine->size();
  }
  const bool share = !share_spec.ok() || share_spec.get();
  Error err;
  {
    const std::shared_lock<std::shared_mutex> capture_lock(cuda_graph_capture_mutex());
    if (share) {
      err = acquire_shared_engine(
          *runtime, engine_data, engine_size, handle->device_id, ws_request, header.tensorrt_version, handle->engine);
    } else {
      err = load_engine(*runtime, engine_data, engine_size, ws_request, header.tensorrt_version, handle->engine);
    }
    // The engine now lives on the GPU, so release the host copy before building the context.
    named_engine.reset();
    if (err != Error::Ok) {
      return err;
    }

    err = initialize_engine_io(*handle);
    if (err != Error::Ok) {
      return err;
    }
  }

  // Map each aliased output binding to the index of the input it aliases so
  // execute() can bind it to that input's device pointer (in-place).
  // Non-aliased models have an empty header.aliased_io -> all -1, unchanged path.
  // The parser has already refused a blob claiming one output twice, so the count
  // built below is one per distinct output binding, which is what execute()
  // subtracts on. It has also refused a blob repeating a binding name, so the
  // first-match scans below reach the only slot carrying that name -- otherwise
  // the alias would be recorded on the first slot while execute() re-bound the
  // same TensorRT name for the later one, replacing the caller's buffer address.
  handle->output_aliased_input_idx.assign(handle->num_outputs, -1);
  handle->input_is_alias_target.assign(handle->num_inputs, false);
  for (const auto& ab : header.aliased_io) {
    int oi = -1;
    for (size_t k = 0; k < handle->output_binding_names.size(); ++k) {
      if (handle->output_binding_names[k] == ab.output) {
        oi = static_cast<int>(k);
        break;
      }
    }
    int ii = -1;
    for (size_t k = 0; k < handle->input_binding_names.size(); ++k) {
      if (handle->input_binding_names[k] == ab.input) {
        ii = static_cast<int>(k);
        break;
      }
    }
    if (oi < 0 || ii < 0) {
      ET_LOG(
          Error,
          "TensorRTBackend::init: aliased_io names not found (output='%s', input='%s')",
          ab.output.c_str(),
          ab.input.c_str());
      return Error::InvalidProgram;
    }
    // Validate the alias kind against the two we understand. The blob parser
    // defaults a missing "kind" to "kv_cache_update"; any other value is a
    // corrupt or newer-than-us wire format we can't safely bind, so fail loudly
    // rather than fall through and treat it as a KV alias (which would bind two
    // tensors to the same storage). Mirrors the Python _reconcile_aliased_io.
    if (ab.kind != "kv_cache_update" && ab.kind != "user") {
      ET_LOG(
          Error,
          "TensorRTBackend::init: aliased_io entry (output='%s') has unknown kind '%s'",
          ab.output.c_str(),
          ab.kind.c_str());
      return Error::InvalidProgram;
    }
    if (ab.kind == "kv_cache_update") {
      // TensorRT's IKVCacheUpdateLayer aliasing is the source of truth for
      // kv_cache_update; the persisted map must agree with what the engine
      // reports (via ICudaEngine::getAliasedInputTensor), else the blob is
      // inconsistent with its own engine.
      const char* trt_alias = handle->engine->getAliasedInputTensor(ab.output.c_str());
      if (trt_alias == nullptr || ab.input != trt_alias) {
        ET_LOG(
            Error,
            "TensorRTBackend::init: kv_cache_update alias for output '%s' disagrees with the "
            "engine (persisted input='%s', engine input='%s')",
            ab.output.c_str(),
            ab.input.c_str(),
            trt_alias == nullptr ? "<none>" : trt_alias);
        return Error::InvalidProgram;
      }
    } else {
      // AliasKind::USER aliases are declared by Torch-TensorRT and not tracked
      // by TensorRT, so it can't validate them; confirm the aliased output and
      // input share a shape before binding them to the same storage.
      const nvinfer1::Dims od = handle->engine->getTensorShape(ab.output.c_str());
      const nvinfer1::Dims id = handle->engine->getTensorShape(ab.input.c_str());
      bool compatible = od.nbDims == id.nbDims;
      for (int d = 0; compatible && d < od.nbDims; ++d) {
        compatible = od.d[d] == id.d[d];
      }
      if (!compatible) {
        ET_LOG(
            Error,
            "TensorRTBackend::init: user alias output '%s' shape is incompatible with input '%s'",
            ab.output.c_str(),
            ab.input.c_str());
        return Error::InvalidProgram;
      }
    }
    // An elided aliased output passes no tensor that execute() could check, so the pair is checked here.
    if (handle->binding_types[static_cast<size_t>(ii)] !=
        handle->binding_types[handle->num_inputs + static_cast<size_t>(oi)]) {
      ET_LOG(
          Error,
          "TensorRTBackend::init: aliased output '%s' and input '%s' have different types",
          ab.output.c_str(),
          ab.input.c_str());
      return Error::InvalidProgram;
    }
    handle->output_aliased_input_idx[static_cast<size_t>(oi)] = ii;
    handle->input_is_alias_target[static_cast<size_t>(ii)] = true;
    ++handle->num_aliased_outputs;
  }

  if (handle->num_aliased_outputs > 0) {
    ET_LOG(
        Info,
        "TensorRTBackend::init: %zu aliased output(s) bound in-place to caller-owned inputs",
        handle->num_aliased_outputs);
  }
  if (cuda_graphs) {
    enable_cuda_graphs(*handle);
  }

  err = initialize_input_profiles(*handle);
  if (err != Error::Ok) {
    return err;
  }

  processed->Free();

  ET_LOG(
      Info,
      "TensorRTBackend::init: TensorRT engine ready (%zu inputs, %zu outputs)",
      handle->num_inputs,
      handle->num_outputs);

  handle_guard.release();
  return static_cast<DelegateHandle*>(handle);
}

// ---------------------------------------------------------------------------
// execute
//
// Binds the ExecuTorch tensors to TensorRT and enqueues the engine, through
// ExecutionGraph when CUDA graph replay is on.
//
// Args layout (mirroring the Python exporter):
//   args[0 .. num_inputs-1]                               -- input EValues
//   args[num_inputs .. num_inputs+num_delegate_outputs-1] -- output EValues
// num_delegate_outputs is num_outputs, less the aliased outputs when zero-copy KV
// elided them from the delegate; see the arity branch at the top of execute().
// ---------------------------------------------------------------------------
Error TensorRTBackend::execute(BackendExecutionContext& context, DelegateHandle* handle, Span<EValue*> args) const {
  (void)context;
  TORCHTRT_ET_CHECK_NOT_NULL(handle, Error::InvalidArgument, "TensorRTBackend::execute: null delegate handle");
  auto* engine = static_cast<EngineHandle*>(handle);

  const size_t num_inputs = engine->num_inputs;
  const size_t num_outputs = engine->num_outputs;
  // Caller-owned KV comes in two shapes. Either each aliased output is threaded as
  // a delegate output arg (the caller-owned mutable buffer's mutation slot), so all
  // engine bindings map 1:1 to delegate args; or -- zero-copy KV -- the aliased
  // outputs are elided from the delegate entirely, because the engine's in-place
  // write through the aliased input already IS the buffer update. A .pte written
  // before zero-copy existed still takes the first branch, and export will not emit
  // the shorter arity unless zero-copy was asked for, so a short argument list
  // cannot instead mean "the aliased outputs were never declared".
  const size_t num_delegate_inputs = num_inputs;
  const size_t num_aliased_outputs = engine->num_aliased_outputs;
  // The blob parser refuses a second aliased_io entry for an output already
  // claimed, and init refuses an entry whose output is not one of the recorded
  // output bindings, so this holds for any header that reached here. It is
  // checked anyway because the subtractions below are unsigned: on a header
  // built some other way one of them wraps, and the length check then accepts
  // an argument count it should not. Exactly one such count, not any: with the
  // aliased count above the outputs, the only count that can set the elided
  // flag is inputs plus outputs minus aliased, and once it is set
  // num_delegate_outputs is the wrapped outputs-minus-aliased, which adding the
  // inputs back wraps round to that same count -- so the length check passes
  // and the call goes on to index past the end of args. Every other count below
  // inputs plus outputs is still rejected. The two subtractions never wrap in
  // the same call either: with the aliased count above the outputs but not
  // above inputs plus outputs only the second wraps, and above both the first
  // wraps to a value no argument count can match, so the flag is never set and
  // the second never runs. A duplicate entry is the case this does not catch:
  // it inflates the count while staying within num_outputs, passes both checks,
  // and still indexes one past the end of args; the parser's refusal is what
  // stops that.
  if (num_aliased_outputs > num_outputs) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: %zu aliased output(s) recorded for %zu output binding(s)",
        num_aliased_outputs,
        num_outputs);
    return Error::InvalidProgram;
  }
  const bool aliased_outputs_elided =
      num_aliased_outputs > 0 && args.size() == num_delegate_inputs + num_outputs - num_aliased_outputs;
  const size_t num_delegate_outputs = num_outputs - (aliased_outputs_elided ? num_aliased_outputs : 0);
  // Elided and nothing left over means the delegate produces nothing a caller can
  // read, which is the pure node a later dead-code elimination erases along with
  // the engine. The exporter refuses to emit it, but a header built another way
  // arrives here with both bounds above satisfied. Only the elided reading is
  // wrong: the same aliased outputs threaded through as real delegate outputs is
  // how this worked before zero-copy, and stays valid.
  if (aliased_outputs_elided && num_delegate_outputs == 0) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: all %zu output binding(s) are aliased and elided, "
        "which leaves the delegate no output of its own",
        num_outputs);
    return Error::InvalidProgram;
  }
  if (args.size() < num_delegate_inputs + num_delegate_outputs) {
    // With aliased outputs there are two right answers and only one of them can
    // ever be num_delegate_outputs here: the elided flag is set only by an
    // argument count that already fits, so a program that arrives short is
    // always measured against the threaded count. Reporting that alone tells a
    // zero-copy .pte to supply the longer list, which is the shape that consumes
    // its real outputs as mutation slots -- so both counts are named, and the
    // aliasing that is the reason for the two.
    if (num_aliased_outputs > 0) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: expected %zu args with the engine's %zu aliased output(s) threaded, "
          "or %zu with them elided (zero-copy KV), got %zu",
          num_delegate_inputs + num_outputs,
          num_aliased_outputs,
          num_delegate_inputs + num_outputs - num_aliased_outputs,
          args.size());
    } else {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: expected at least %zu args, got %zu",
          num_delegate_inputs + num_delegate_outputs,
          args.size());
    }
    return Error::InvalidArgument;
  }

  // Put the engine on its own device for multi-GPU correctness, restoring the
  // caller's device on exit; green-context confinement rides the selected stream,
  // independent of the current device/context.
  auto device_guard = ::executorch::extension::cuda::CUDAGuard::create(engine->device_id);
  if (!device_guard.ok()) {
    ET_LOG(Error, "TensorRTBackend::execute: cannot select device %d", engine->device_id);
    return Error::InvalidProgram;
  }
  cudaError_t cuda_err = cudaSuccess;

  std::unique_lock<std::mutex> lock(engine->mu);

  nvinfer1::IExecutionContext* ctx = engine->exec_ctx.get();
  TORCHTRT_ET_CHECK_NOT_NULL(ctx, Error::InvalidState, "TensorRTBackend::execute: backend is not initialized");

  const auto caller_stream = ::executorch::extension::cuda::getCallerStream();
  cudaStream_t stream = caller_stream.value_or(cudaStreamPerThread);
  // Declared before the drain guard so that on an early return the guard drains
  // while the claim still holds the device's pool lock; see SharedScratchClaim.
  SharedScratchClaim scratch_claim;

  // Settled at init: the option was on at this handle's load and the engine needs
  // scratch under some shape. An engine that needs none is left out of the pool
  // entirely -- enqueueV3 accepts it with no device memory installed, so it need
  // not claim the device and does not serialize against the engines that do.
  const bool pooled_scratch = engine->claims_pooled_scratch;

  // Refuse before staging cudaMalloc or context setup with cudaFree(nullptr), since these can
  // invalidate the capture before the pool is reached.
  if (pooled_scratch) {
    const Error capture_err = refuse_pooled_call_on_a_capturing_stream(stream, engine->device_id);
    if (capture_err != Error::Ok) {
      return capture_err;
    }
    const Error context_err = refuse_pooled_call_from_another_context(stream, *engine);
    if (context_err != Error::Ok) {
      return context_err;
    }
  }
  // Every refusal of a capturing call has to come before the call queues anything: a recorded copy or profile
  // switch stays in the caller's graph, and the early return cannot wait for it. A pooled call that gets here is
  // not capturing, since its own check refused that.
  bool capturing = false;
  if (!pooled_scratch) {
    const Error capture_err = unpooled_capture_state(stream, engine->device_id, capturing);
    if (capture_err != Error::Ok) {
      return capture_err;
    }
  }
  // The engine's own CUDA graphs keep buffers and recordings that later calls replace, and a caller's graph would
  // go on using them.
  if (capturing && engine->execution_graph) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: the selected stream is capturing a CUDA graph, and this engine replays CUDA graphs of its own. Load it with '%s' off to capture its calls.",
        kCudaGraphsKey);
    return Error::NotSupported;
  }
  StreamDrainOnEarlyReturn drain_on_early_return(stream, capturing);

  if (engine->cached_input_ptrs.empty()) {
    engine->cached_input_ptrs.resize(num_inputs, nullptr);
    engine->cached_input_sizes.resize(num_inputs, 0);
  }
  if (engine->cached_output_ptrs.empty()) {
    engine->cached_output_ptrs.resize(num_outputs, nullptr);
    engine->cached_output_sizes.resize(num_outputs, 0);
  }
  if (engine->bound_addresses.empty()) {
    engine->bound_addresses.resize(num_inputs + num_outputs, nullptr);
    nvinfer1::Dims unknown{};
    unknown.nbDims = -1;
    engine->bound_input_dims.resize(num_inputs, unknown);
  }

  // ------------------------------------------------------------------
  // 1. Collect the input shapes and settle on an optimization profile
  //
  // TensorRT requires setOptimizationProfileAsync() to precede setInputShape()
  // for dynamic inputs, so the shapes are gathered and the profile chosen,
  // validated, and switched up front rather than inside the binding loop below.
  // ------------------------------------------------------------------
  // Device pointer each binding was bound to, inputs then outputs; aliased outputs
  // reuse the pointer of the input they alias so their update lands in-place.
  std::vector<void*> bind_ptrs(num_inputs + num_outputs, nullptr);
  std::vector<size_t> binding_bytes(num_inputs + num_outputs);
  // Where each input's caller memory starts and ends, for the overlap test on the outputs below.
  std::vector<std::pair<uintptr_t, uintptr_t>> input_ranges;
  input_ranges.reserve(num_inputs);
  size_t arg_idx = 0; // running index into delegate args
  std::vector<nvinfer1::Dims> input_dims(num_inputs);
  std::vector<BufferPlacement> input_placements(num_inputs);
  for (size_t i = 0; i < num_inputs; ++i) {
    EValue* arg = args[arg_idx++];
    TORCHTRT_ET_CHECK_NOT_NULL(
        arg, Error::InvalidArgument, "TensorRTBackend::execute: input arg %zu is not a tensor", i);
    if (!arg->isTensor()) {
      ET_LOG(Error, "TensorRTBackend::execute: input %zu is not a tensor", i);
      return Error::InvalidArgument;
    }
    exec_aten::Tensor et_in = arg->toTensor();
    if (!matches_binding_type(*engine, i, et_in)) {
      return Error::InvalidProgram;
    }
    binding_bytes[i] = et_in.nbytes();
    if (et_in.nbytes() != 0) {
      const uintptr_t begin = reinterpret_cast<uintptr_t>(et_in.const_data_ptr());
      input_ranges.emplace_back(begin, begin + et_in.nbytes());
    }
    // Caught here rather than at submission. Device memory on the wrong GPU binds without complaint
    // and then fails inside TensorRT as an invalid program, which sends the reader to re-export a
    // model that was never the problem.
    input_placements[i] = placement_of(et_in.const_data_ptr(), engine->device_id, engine->context);
    const int input_device = input_placements[i].foreign_device;
    if (input_device >= 0) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: input '%s' is on CUDA device %d, this engine on %d. Move it, or "
          "load the program on that device. Cards able to reach each other is not enough: the "
          "mapping must be on, and nothing here turns it on.",
          engine->input_binding_names[i].c_str(),
          input_device,
          engine->device_id);
      return Error::InvalidArgument;
    }
    input_dims[i] = to_trt_dims(et_in);
    if (input_dims[i].nbDims > nvinfer1::Dims::MAX_DIMS) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: input '%s' rank exceeds TensorRT limit",
          engine->input_binding_names[i].c_str());
      return Error::InvalidArgument;
    }
  }

  // Snapshot the thread-local once: reading it again below would tie the log
  // messages to the fact that only kPinned can reach them.
  const ProfileRequest request = g_profile_request;
  const int32_t requested_index = g_profile_index;

  int32_t profile = 0;
  switch (select_profile(engine->profiles, request, requested_index, input_dims, profile)) {
    case ProfileSelection::kOk:
      break;
    case ProfileSelection::kPinIgnoredSingleProfile:
      if (!engine->pin_ignored_reported) {
        engine->pin_ignored_reported = true;
        ET_LOG(
            Info,
            "TensorRTBackend::execute: ignoring the pin on profile %d; this engine has one profile, "
            "so it runs profile 0 (reported once per engine)",
            requested_index);
      }
      break;
    case ProfileSelection::kRequestedProfileUnavailable:
      ET_LOG(
          Error,
          "TensorRTBackend::execute: OptimizationProfileGuard requested profile %d but this engine has %d profile(s)",
          requested_index,
          engine->profiles.size());
      return Error::InvalidArgument;
    case ProfileSelection::kNoProfileMatchesInputs:
      log_no_profile_matches(*engine, input_dims);
      return Error::InvalidArgument;
  }

  Error profile_err = validate_input_dims(*engine, profile, input_dims);
  if (profile_err != Error::Ok) {
    return profile_err;
  }
  // A new thread has no current context, and the device guard sets one only when it switches devices.
  // cudaFree(nullptr) makes the primary context current. Graph replay, default streams and profile switches need
  // a context on every call, and cuCtxGetCurrent costs a fraction of cudaFree(nullptr), so that runs only when
  // cuCtxGetCurrent finds none.
  const auto make_context_current = [&engine]() -> Error {
    static const auto get_current = driver_entry_point<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent", 4000);
    CUcontext current = nullptr;
    if (get_current != nullptr && get_current(&current) == CUDA_SUCCESS && current != nullptr) {
      return Error::Ok;
    }
    const cudaError_t err = cudaFree(nullptr);
    if (err == cudaSuccess) {
      return Error::Ok;
    }
    ET_LOG(
        Error,
        "TensorRTBackend::execute: cudaFree(nullptr) on device %d failed: %s",
        engine->device_id,
        cudaGetErrorString(err));
    // The error is this call's, so it is cleared rather than left for the caller's next CUDA call to
    // report. A sticky fault survives the clear.
    cudaGetLastError();
    return Error::Internal;
  };

  if (profile != engine->profiles.active) {
    // The switch changes the context for every later call, and a recorded one would leave profiles.active
    // describing a switch that only the caller's graph holds.
    if (capturing) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: these input shapes need optimization profile %d, and a switch to it is not recorded into a CUDA graph. Run the method once with these shapes before the capture.",
          profile);
      return Error::NotSupported;
    }
    // On every stream, TensorRT fails the switch with no current context.
    const Error context_err = make_context_current();
    if (context_err != Error::Ok) {
      return context_err;
    }
    // The switch enqueues work on the stream, and TensorRT forbids reconfiguring or
    // destroying a context while it runs. The binding loop below can still fail and
    // return, so arm the drain before the switch is submitted. It writes none of a
    // user-managed context's scratch, which is why it can precede the pool claim.
    drain_on_early_return.arm();
    if (!engine->switch_profile(profile, stream)) {
      ET_LOG(Error, "TensorRTBackend::execute: setOptimizationProfileAsync(%d) failed", profile);
      return Error::InvalidState;
    }
    engine->profiles.active = profile;
    // Debug, not Info: a decode/prefill loop switches on nearly every call.
    ET_LOG(Debug, "TensorRTBackend::execute: switched to optimization profile %d", profile);
  }

  // ------------------------------------------------------------------
  // 2. Bind input shapes and addresses
  // ------------------------------------------------------------------
  // TensorRT's first enqueue after a shape change does setup work that a capture must not record, so these shapes
  // must have been enqueued, uncaptured, since they were last changed. Checked before anything is bound, so a
  // refused call leaves the bound shapes and the output sizes as the last uncaptured call left them.
  if (capturing) {
    bool shapes_ran = engine->uncaptured_enqueue_epoch == engine->shape_epoch;
    for (size_t i = 0; shapes_ran && i < num_inputs; ++i) {
      shapes_ran = engine->holds_input_shape(i, input_dims[i]);
    }
    if (!shapes_ran) {
      // Two lines, because ExecuTorch cuts a log line at 255 characters.
      ET_LOG(
          Error,
          "TensorRTBackend::execute: the input shapes changed since the last call that was not captured, and TensorRT must run new shapes once before a CUDA graph records them.");
      ET_LOG(Error, "TensorRTBackend::execute: run the method with these shapes right before the capture.");
      return Error::NotSupported;
    }
  }
  const auto report_unaligned = [&engine](const std::string& name, const void* ptr) {
    if (engine->unaligned_io_reported) {
      return;
    }
    engine->unaligned_io_reported = true;
    ET_LOG(
        Info,
        "TensorRTBackend::execute: '%s' is at an address %zu bytes past a %zu-byte boundary, and TensorRT "
        "needs that boundary, so it is copied through an aligned buffer (reported once per engine)",
        name.c_str(),
        static_cast<size_t>(reinterpret_cast<uintptr_t>(ptr) % kTensorAddressAlignment),
        static_cast<size_t>(kTensorAddressAlignment));
  };
  // Caller-owned KV: (dst, src, nbytes) copies issued after enqueue. One kind reflects an engine
  // in-place update into the delegate output EValue, so ExecuTorch's write-back copy_ sees the updated
  // cache. The other carries that update from an aligned staging buffer back to the caller's input.
  std::vector<std::tuple<void*, void*, size_t>> aliased_reflects;
  // Inputs copied into their staging buffers. The copies are queued once every binding is settled, so a call
  // refused on the way, a capturing one among them, has queued nothing.
  std::vector<size_t> staged_inputs;
  for (size_t i = 0; i < num_inputs; ++i) {
    exec_aten::Tensor et_in = args[i]->toTensor();
    const std::string& name = engine->input_binding_names[i];
    const nvinfer1::Dims& dims = input_dims[i];

    if (!engine->bind_input_shape(i, dims)) {
      ET_LOG(Error, "TensorRTBackend::execute: setInputShape failed for '%s'", name.c_str());
      return Error::InvalidState;
    }

    const bool device_reachable =
        et_in.nbytes() > 0 && (engine->pageable_host_access || input_placements[i].cuda_accessible);
    // Caller-owned aliased input: an aliased output binds in-place to this
    // input's pointer, so its update must land in the caller's storage. Host
    // memory is refused. A device buffer the branches below stage for alignment
    // gets its update copied back after the enqueue.
    if (engine->input_is_alias_target[i] && !device_reachable) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: aliased input '%s' must be device-reachable, "
          "because its caller-owned in-place update cannot go through host scratch",
          name.c_str());
      return Error::InvalidArgument;
    }
    if (capturing && et_in.nbytes() > 0 && !device_reachable && input_placements[i].pageable_host) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: input '%s' is in pageable host memory, and on this GPU the delegate does not record a copy from it into a CUDA graph. Pass device or pinned host memory.",
          name.c_str());
      return Error::NotSupported;
    }
    // TensorRT reads row-major, and ExecuTorch can plan another dim order, such as efficient attention's output.
    const bool row_major = innermost_non_row_major_dim(et_in) < 0;
    if (engine->input_is_alias_target[i] && !row_major) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: aliased input '%s' must be row-major, because the engine updates it in place",
          name.c_str());
      return Error::InvalidArgument;
    }

    void* bind_ptr = nullptr;
    if (et_in.nbytes() == 0) {
      if (engine->cached_input_sizes[i] == 0) {
        const Error grow_err =
            grow_kept_buffer(*engine, capturing, name, engine->cached_input_ptrs[i], engine->cached_input_sizes[i], 1);
        if (grow_err != Error::Ok) {
          return grow_err;
        }
      }
      bind_ptr = engine->cached_input_ptrs[i];
    } else if (device_reachable && row_major && is_tensor_address_aligned(et_in.const_data_ptr())) {
      bind_ptr = et_in.mutable_data_ptr();
    } else {
      if (device_reachable && row_major) {
        report_unaligned(name, et_in.const_data_ptr());
      } else if (!row_major && !engine->reordered_input_reported) {
        engine->reordered_input_reported = true;
        ET_LOG(
            Info,
            "TensorRTBackend::execute: input '%s' is not in row-major dim order, and TensorRT reads row-major, so "
            "it is copied into row-major order on every call (reported once per engine)",
            name.c_str());
      }
      const size_t needed = et_in.nbytes();
      if (needed > engine->cached_input_sizes[i]) {
        size_t most = et_in.element_size();
        const nvinfer1::Dims& max_dims = engine->profiles.bounds[static_cast<size_t>(profile)][i].max;
        for (int d = 0; d < max_dims.nbDims; ++d) {
          most *= static_cast<size_t>(max_dims.d[d]);
        }
        const Error grow_err = grow_kept_buffer(
            *engine, capturing, name, engine->cached_input_ptrs[i], engine->cached_input_sizes[i], needed, most);
        if (grow_err != Error::Ok) {
          return grow_err;
        }
      }
      bind_ptr = engine->cached_input_ptrs[i];
      staged_inputs.push_back(i);
      if (engine->input_is_alias_target[i]) {
        aliased_reflects.emplace_back(et_in.mutable_data_ptr(), bind_ptr, needed);
      }
    }

    bind_ptrs[i] = bind_ptr;
    if (!engine->bind_address(i, bind_ptr)) {
      ET_LOG(Error, "TensorRTBackend::execute: setTensorAddress failed for input '%s'", name.c_str());
      return Error::InvalidState;
    }
  }

  // ------------------------------------------------------------------
  // 3. Infer output shapes (requires all input shapes to be set first)
  // ------------------------------------------------------------------
  if (!engine->shapes_inferred) {
    const int32_t io_size = engine->engine->getNbIOTensors();
    std::vector<const char*> unresolved(static_cast<size_t>(io_size), nullptr);
    const int32_t n_unresolved = ctx->inferShapes(io_size, unresolved.data());
    if (n_unresolved != 0) {
      ET_LOG(Error, "TensorRTBackend::execute: inferShapes could not resolve %d tensor(s)", n_unresolved);
      return Error::InvalidState;
    }
    engine->output_dims.resize(num_outputs);
    for (size_t o = 0; o < num_outputs; ++o) {
      engine->output_dims[o] = ctx->getTensorShape(engine->output_binding_names[o].c_str());
    }
    engine->shapes_inferred = true;
  }

  // ------------------------------------------------------------------
  // 4. Bind output addresses
  // ExecuTorch pre-allocates output tensors at the maximum shape for
  // dynamic models.  After inferShapes() TRT knows the actual output
  // dims, so update the ExecuTorch TensorImpl's sizes before computing
  // nbytes() and before the Python binding reads back the shape.
  // If the buffer is CPU or not aligned for TensorRT, stage through a CUDA allocation.
  // ------------------------------------------------------------------
  // (arg index, device_src ptr) for outputs staged through a device buffer.
  std::vector<std::pair<size_t, void*>> outputs_needing_copy;
  // An engine's kernels can write an output before they finish reading an input, so an output that
  // shares memory with an input is staged too. The caller's memory is what counts: a staged input
  // that the engine updates is copied back into it after the engine. Comparing every pair would cost
  // hundreds of microseconds a call for an engine with hundreds of inputs and outputs, so the ranges are
  // sorted by start, each end is raised to the largest end so far, and one binary search per output answers.
  std::sort(input_ranges.begin(), input_ranges.end());
  for (size_t i = 1; i < input_ranges.size(); ++i) {
    input_ranges[i].second = std::max(input_ranges[i].second, input_ranges[i - 1].second);
  }
  const auto overlaps_an_input = [&input_ranges](const void* ptr, size_t bytes) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    const auto starts_after = std::lower_bound(
        input_ranges.begin(),
        input_ranges.end(),
        begin + bytes,
        [](const std::pair<uintptr_t, uintptr_t>& range, uintptr_t end) { return range.first < end; });
    return starts_after != input_ranges.begin() && (starts_after - 1)->second > begin;
  };
  for (size_t o = 0; o < num_outputs; ++o) {
    const std::string& name = engine->output_binding_names[o];

    // Aliased output (KV-cache / user): the engine updates the aliased input in
    // place, so bind this output binding to the aliased input's device pointer.
    const int alias_in = engine->output_aliased_input_idx[o];
    if (alias_in >= 0) {
      void* bind_ptr = bind_ptrs[static_cast<size_t>(alias_in)];
      if (bind_ptr == nullptr) {
        ET_LOG(Error, "TensorRTBackend::execute: aliased output '%s' has no bound input pointer", name.c_str());
        return Error::InvalidState;
      }
      bind_ptrs[num_inputs + o] = bind_ptr;
      if (!engine->bind_address(num_inputs + o, bind_ptr)) {
        ET_LOG(Error, "TensorRTBackend::execute: setTensorAddress failed for aliased output '%s'", name.c_str());
        return Error::InvalidState;
      }
      // Elided: setTensorAddress above pointed this output binding at the caller's
      // buffer, or at the aligned copy the input loop already copies back, so the
      // engine's write reaches the buffer; nothing to reflect into.
      if (aliased_outputs_elided) {
        continue;
      }

      // Otherwise the aliased output IS a delegate output arg (the caller-owned
      // mutable buffer's mutation slot). Consume it and record a reflect so
      // ExecuTorch's write-back copy_ sees the engine's in-place update.
      const size_t arg_i = arg_idx++;
      EValue* out_arg = args[arg_i];
      TORCHTRT_ET_CHECK_NOT_NULL(
          out_arg, Error::InvalidArgument, "TensorRTBackend::execute: aliased output %zu is not a tensor", o);
      if (!out_arg->isTensor()) {
        ET_LOG(Error, "TensorRTBackend::execute: aliased output %zu is not a tensor", o);
        return Error::InvalidArgument;
      }
      exec_aten::Tensor et_alias_out = out_arg->toTensor();
      if (!matches_binding_type(*engine, num_inputs + o, et_alias_out)) {
        return Error::InvalidProgram;
      }
      // nbytes() below sizes both the reflect copy and ExecuTorch's write-back, so
      // the tensor has to carry the shape TRT inferred before either of them reads it.
      const nvinfer1::Dims& a_dims = engine->output_dims[o];
      if (a_dims.nbDims < 0 || a_dims.nbDims > nvinfer1::Dims::MAX_DIMS) {
        ET_LOG(Error, "TensorRTBackend::execute: invalid rank for aliased output '%s'", name.c_str());
        return Error::InvalidState;
      }
      SizesType a_sizes[nvinfer1::Dims::MAX_DIMS];
      for (int d = 0; d < a_dims.nbDims; ++d) {
        a_sizes[d] = static_cast<SizesType>(a_dims.d[d]);
      }
      if (!has_sizes(et_alias_out, a_dims)) {
        Error a_resize_err =
            executorch::runtime::resize_tensor(et_alias_out, {a_sizes, static_cast<size_t>(a_dims.nbDims)});
        if (a_resize_err != Error::Ok) {
          ET_LOG(Error, "TensorRTBackend::execute: resize_tensor failed for aliased output '%s'", name.c_str());
          return a_resize_err;
        }
      }
      // Nothing to copy when the slot holds no bytes, which is a shape TensorRT inferred as empty
      // rather than a mistake, so it is skipped rather than refused.
      if (et_alias_out.nbytes() == 0) {
        continue;
      }
      void* dst = et_alias_out.mutable_data_ptr();
      // Bytes to write and no address: refuse, or the engine's update goes nowhere silently.
      if (dst == nullptr) {
        ET_LOG(
            Error,
            "TensorRTBackend::execute: aliased output '%s' needs %zu bytes but carries no address. A "
            "program built without runtime-allocated outputs needs the caller to supply each output "
            "buffer through set_output_data_ptr before running.",
            name.c_str(),
            size_t(et_alias_out.nbytes()));
        return Error::InvalidArgument;
      }
      // The ordinary output path asks this and the aliased one did not, so a buffer on a card
      // this engine cannot reach was copied into rather than refused.
      const BufferPlacement alias_placement = placement_of(dst, engine->device_id, engine->context);
      const int foreign_alias_device = alias_placement.foreign_device;
      if (foreign_alias_device >= 0) {
        ET_LOG(
            Error,
            "TensorRTBackend::execute: aliased output '%s' is on CUDA device %d, this engine on "
            "%d. Move it, or load the program on that device.",
            name.c_str(),
            foreign_alias_device,
            engine->device_id);
        return Error::InvalidArgument;
      }
      // dst != bind_ptr guards against issuing a self-copy. The memory planner does
      // not currently place the delegate's output slot on the aliased input -- the
      // two are live at the same time -- so this holds for every aliased output.
      if (dst != bind_ptr) {
        if (capturing && !engine->pageable_host_access && alias_placement.pageable_host) {
          ET_LOG(
              Error,
              "TensorRTBackend::execute: aliased output '%s' is in pageable host memory, and on this GPU the delegate does not record a copy to it into a CUDA graph. Pass device or pinned host memory.",
              name.c_str());
          return Error::NotSupported;
        }
        aliased_reflects.emplace_back(dst, bind_ptr, et_alias_out.nbytes());
      }
      continue;
    }

    const size_t arg_i = arg_idx++; // continue the shared running arg index after the inputs
    EValue* arg = args[arg_i];
    TORCHTRT_ET_CHECK_NOT_NULL(arg, Error::InvalidArgument, "TensorRTBackend::execute: output %zu is not a tensor", o);
    if (!arg->isTensor()) {
      ET_LOG(Error, "TensorRTBackend::execute: output %zu is not a tensor", o);
      return Error::InvalidArgument;
    }

    exec_aten::Tensor et_out = arg->toTensor();
    if (!matches_binding_type(*engine, num_inputs + o, et_out)) {
      return Error::InvalidProgram;
    }
    // Asked separately, because an output address comes from the caller rather than the engine.
    const BufferPlacement output_placement = placement_of(et_out.const_data_ptr(), engine->device_id, engine->context);
    const int output_device = output_placement.foreign_device;
    if (output_device >= 0) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: the buffer supplied for output '%s' is on CUDA device %d but "
          "this engine runs on device %d. Supply a buffer on the engine's device. The program "
          "itself is fine.",
          name.c_str(),
          output_device,
          engine->device_id);
      return Error::InvalidArgument;
    }

    // Update the ExecuTorch tensor shape to the actual TRT output shape.
    const nvinfer1::Dims& actual_dims = engine->output_dims[o];
    if (actual_dims.nbDims < 0 || actual_dims.nbDims > nvinfer1::Dims::MAX_DIMS) {
      ET_LOG(Error, "TensorRTBackend::execute: invalid output rank for '%s'", name.c_str());
      return Error::InvalidState;
    }
    SizesType new_sizes[nvinfer1::Dims::MAX_DIMS];
    for (int d = 0; d < actual_dims.nbDims; ++d) {
      new_sizes[d] = static_cast<SizesType>(actual_dims.d[d]);
    }
    // A 0-d output has an immutable rank of zero, and TensorRT reports it as a
    // 1-element 1-D shape, so resizing would be rejected. Skip it when the
    // element count already agrees.
    const bool scalar_output = et_out.dim() == 0 && actual_dims.nbDims == 1 && actual_dims.d[0] == 1;
    if (!scalar_output && !has_sizes(et_out, actual_dims)) {
      Error resize_err =
          executorch::runtime::resize_tensor(et_out, {new_sizes, static_cast<size_t>(actual_dims.nbDims)});
      if (resize_err != Error::Ok) {
        ET_LOG(Error, "TensorRTBackend::execute: resize_tensor failed for output '%s'", name.c_str());
        return resize_err;
      }
    }

    binding_bytes[num_inputs + o] = et_out.nbytes();
    void* bind_ptr = nullptr;
    const bool device_reachable =
        et_out.nbytes() > 0 && (engine->pageable_host_access || output_placement.cuda_accessible);
    if (capturing && et_out.nbytes() > 0 && !device_reachable && output_placement.pageable_host) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: output '%s' is in pageable host memory, and on this GPU the delegate does not record a copy to it into a CUDA graph. Pass device or pinned host memory.",
          name.c_str());
      return Error::NotSupported;
    }
    if (et_out.nbytes() == 0) {
      if (engine->cached_output_sizes[o] == 0) {
        const Error grow_err = grow_kept_buffer(
            *engine, capturing, name, engine->cached_output_ptrs[o], engine->cached_output_sizes[o], 1);
        if (grow_err != Error::Ok) {
          return grow_err;
        }
      }
      bind_ptr = engine->cached_output_ptrs[o];
    } else if (
        device_reachable && is_tensor_address_aligned(et_out.const_data_ptr()) &&
        !overlaps_an_input(et_out.const_data_ptr(), et_out.nbytes())) {
      bind_ptr = et_out.mutable_data_ptr();
    } else {
      if (device_reachable && !is_tensor_address_aligned(et_out.const_data_ptr())) {
        report_unaligned(name, et_out.const_data_ptr());
      }
      const size_t needed = et_out.nbytes();
      if (needed > engine->cached_output_sizes[o]) {
        const Error grow_err = grow_kept_buffer(
            *engine, capturing, name, engine->cached_output_ptrs[o], engine->cached_output_sizes[o], needed);
        if (grow_err != Error::Ok) {
          return grow_err;
        }
      }
      bind_ptr = engine->cached_output_ptrs[o];
      outputs_needing_copy.push_back({arg_i, bind_ptr});
    }

    bind_ptrs[num_inputs + o] = bind_ptr;
    if (!engine->bind_address(num_inputs + o, bind_ptr)) {
      ET_LOG(Error, "TensorRTBackend::execute: setTensorAddress failed for output '%s'", name.c_str());
      return Error::InvalidState;
    }
  }

#ifdef TRT_MAJOR_RTX
  // RTX rejects the budget query for engines built without weight streaming. Check for streamable weights first
  // so its error return cannot make a fully resident engine look like it is streaming weights.
  if (capturing && engine->engine->getStreamableWeightsSize() > 0 &&
      engine->engine->getWeightStreamingBudgetV2() < engine->engine->getStreamableWeightsSize()) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: this engine streams weights, which TensorRT-RTX cannot record into a CUDA graph. Load it with all weights resident to capture its calls.");
    return Error::NotSupported;
  }
  // RTX specialization can change kernels after a warm-up, so the next enqueue may not be capturable. The caller
  // began the capture already, so this asks on a capturing stream, where ExecutionGraph asks before it begins its own.
  if (capturing && !ctx->isStreamCapturable(stream)) {
    ET_LOG(
        Error,
        "TensorRTBackend::execute: TensorRT-RTX reports that this call cannot be recorded into the CUDA graph the selected stream is capturing. Run the method again with these shapes before the capture.");
    return Error::NotSupported;
  }
#endif

  // TensorRT's enqueue can look up a default stream's context through the driver, and graph replay compares the
  // stream's context with the current one, and both fail while no context is current. Outside
  // cudaStreamCaptureModeRelaxed a capture cannot take the cudaFree(nullptr) that make_context_current makes on a
  // thread with no current context, so it runs after the pooled capture refusal and the argument checks. Any
  // earlier, it would fail first under a capture, hiding their error and invalidating the capture.
  if (engine->execution_graph || stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) {
    const Error context_err = make_context_current();
    if (context_err != Error::Ok) {
      return context_err;
    }
  }

  if (capturing) {
    // Marked before the call queues anything, so a call that fails after that still keeps what the caller's graph
    // may hold. Only the staging buffers this call bound: the graph reads and writes those, and no other.
    for (size_t b = 0; b < bind_ptrs.size(); ++b) {
      void* const p = bind_ptrs[b];
      const bool staged =
          b < num_inputs ? p == engine->cached_input_ptrs[b] : p == engine->cached_output_ptrs[b - num_inputs];
      if (staged && p != nullptr &&
          std::find(engine->recorded_buffers.begin(), engine->recorded_buffers.end(), p) ==
              engine->recorded_buffers.end()) {
        engine->recorded_buffers.push_back(p);
      }
    }
  }
  for (const size_t i : staged_inputs) {
    exec_aten::Tensor et_in = args[i]->toTensor();
    cuda_err = innermost_non_row_major_dim(et_in) < 0
        ? cudaMemcpyAsync(bind_ptrs[i], et_in.const_data_ptr(), et_in.nbytes(), cudaMemcpyDefault, stream)
        : copy_to_row_major(bind_ptrs[i], et_in, stream);
    drain_on_early_return.arm();
    if (cuda_err != cudaSuccess) {
      ET_LOG(
          Error,
          "TensorRTBackend::execute: staging copy failed for input '%s': %s",
          engine->input_binding_names[i].c_str(),
          cudaGetErrorString(cuda_err));
      return Error::InvalidProgram;
    }
  }

  // ------------------------------------------------------------------
  // 5. Back activation scratch with the shared per-device pool
  // ------------------------------------------------------------------
  // The query requires every input shape to be bound, which they are by here, and
  // whatever it answers is binding rather than advisory: an engine backed by less
  // than it asked for writes past the end. The buffer is installed on every call,
  // not once, because any call needing more than the pool holds -- this engine on
  // other shapes, or another one -- grows it and moves it. A kSTATIC context owns
  // its private scratch, so the install must not be made on one.
  //
  // A query that TensorRT reports as failed is answered with the profile's upper
  // bound instead; see pooled_scratch_bytes_for_shapes. A zero left after that
  // means the bound shapes genuinely need none (an empty input inside a profile
  // that admits one) and does not size the pool: it asks for
  // kMinPooledScratchBytes, which any live buffer already covers. The README's
  // shared activation scratch section says why the minimum rather than the
  // engine's profile-wide figure. The install is still checked, because
  // setDeviceMemoryV2 refuses a buffer smaller than the bound shapes need, so a
  // size that falls short ends the call here rather than enqueueing against
  // whatever pointer the context was last given, which a growth may since have
  // freed.
  //
  // What is installed is this call's own requirement and not the capacity the pool
  // holds, which is larger whenever an earlier call asked for more. The larger
  // figure would tell TensorRT it owns bytes holding another engine's activations
  // -- the pool never clears the buffer -- and would blunt the refusal above,
  // since after a growth the capacity may well cover a size that falls short.
  //
  // The claim holds the device's pool lock from here through the record of the
  // enqueue below; see SharedScratchClaim for why it spans that far. Every return
  // in between drops it through the destructor, which runs ahead of the device
  // restore above, so its free lands on the right device.
  void* scratch_buffer = nullptr;
  if (pooled_scratch) {
    const size_t need = pooled_scratch_bytes_for_shapes(*ctx, engine->device_id);
    // The substitution for a zero is made here and once: the same figure has to
    // be the size the pool guarantees and the size the context is told it owns,
    // and nothing downstream checks that two copies of it still agree --
    // setDeviceMemoryV2 refuses an install smaller than the bound shapes need and
    // says nothing about one that is larger. A context whose engine needs scratch
    // under some shape has to be given a buffer whatever this call's shapes need,
    // or enqueueV3 refuses it.
    const size_t scratch_bytes = need == 0 ? kMinPooledScratchBytes : need;
    const Error scratch_err = claim_shared_scratch(
        scratch_claim, engine->device_id, engine->context, engine->context_id, scratch_bytes, stream, scratch_buffer);
    if (scratch_err != Error::Ok) {
      return scratch_err;
    }
    if (!install_pooled_scratch(*ctx, scratch_buffer, scratch_bytes, engine->device_id)) {
      return Error::InvalidState;
    }
  }
#ifdef TRT_MAJOR_RTX
  else {
    // Updating the shapes can replace RTX's specialized runner. Recompute its
    // activation layout before installing memory, as the pooled path does;
    // setDeviceMemoryV2 alone does not initialize the new runner, even when it
    // needs zero bytes. Capture can only reach shapes already run uncaptured,
    // so keep their initialized layout while recording the caller's graph.
    const int64_t capacity = engine->engine->getDeviceMemorySizeV2();
    if (!capturing) {
      const size_t need = pooled_scratch_bytes_for_shapes(*ctx, engine->device_id);
      if (capacity < 0 || need > static_cast<size_t>(capacity)) {
        ET_LOG(
            Error,
            "TensorRTBackend::execute: the bound shapes need %zu bytes of activation scratch, exceeding the %lld-byte private allocation",
            need,
            static_cast<long long>(capacity));
        return Error::InvalidState;
      }
    }
    if (!install_pooled_scratch(*ctx, engine->private_scratch, capacity, engine->device_id)) {
      return Error::InvalidState;
    }
  }
#endif

  // ------------------------------------------------------------------
  // 6. Enqueue inference on the current CUDA stream
  // ------------------------------------------------------------------
  // Armed before the launch, so a partial launch still drains what it submitted.
  drain_on_early_return.arm();
  const Error enqueue_err = engine->execution_graph
      ? engine->execution_graph->enqueue(*engine, stream, bind_ptrs, binding_bytes, scratch_buffer)
      : enqueue_plain(*ctx, stream);
  if (enqueue_err != Error::Ok) {
    return enqueue_err;
  }
  if (!capturing) {
    engine->uncaptured_enqueue_epoch = engine->shape_epoch;
  }

  // Pairs with claim_shared_scratch: the next claimant waits for this enqueue on the pool's event and flag.
  if (pooled_scratch) {
    const Error mark_err = record_shared_scratch_enqueue(scratch_claim, stream);
    if (mark_err != Error::Ok) {
      return mark_err;
    }
  }
  // The enqueue is now recorded on the pool's event and flag, so the device's pool can
  // go to the next claimant. Neither covers TensorRT's own join of an engine's auxiliary
  // streams, which a driver can drop while another thread uses this stream (see the
  // README note on threads that share a stream). Released here rather than at the end of
  // the function so the rest of execute() -- the aliased reflects, the D2H copies and
  // their synchronizations -- does not hold up another engine on this device. A device
  // with no flag is the exception: there a dropped event wait would let the next
  // claimant start on this call's scratch, so the claim is held until the final
  // synchronize below. The release is also where a growth disposes of the buffer it
  // replaced, with the lock dropped, so it is made here or after that synchronize, never
  // left to the claim's destructor on success.
  const bool hold_claim_until_finished = pooled_scratch && scratch_claim.device()->marker.event_wait_only;
  if (!hold_claim_until_finished && !scratch_claim.release()) {
    // The only failure it reports is its wait for the enqueue on the buffer a
    // growth retired, which for a wait on device work means this device is
    // already in a faulted state. drain_on_early_return, armed before the launch,
    // waits for this call's own enqueue on the way out.
    return Error::InvalidProgram;
  }

  // Caller-owned KV: reflect each engine in-place update into its delegate output
  // EValue or the input it was staged from (on the same stream, after the engine work).
  for (const auto& r : aliased_reflects) {
    cuda_err = cudaMemcpyAsync(std::get<0>(r), std::get<1>(r), std::get<2>(r), cudaMemcpyDefault, stream);
    drain_on_early_return.arm();
    if (cuda_err != cudaSuccess) {
      ET_LOG(Error, "TensorRTBackend::execute: aliased-output reflect copy failed: %s", cudaGetErrorString(cuda_err));
      // Drain first: the engine work is on this stream and the buffers outlive the call.
      if (!capturing) {
        (void)cudaStreamSynchronize(stream);
      }
      return Error::InvalidProgram;
    }
  }

  // The engine work is in flight on `stream`, and we wait for it. ExecuTorch's runtime
  // has no asynchronous execute: its execute() returns Error::Ok to mean the work is finished,
  // every caller reads the outputs straight after it returns, and the API hands back no event or
  // future to wait on. So there is nobody an early return could be honest with. The exception is
  // a caller's stream that is capturing a CUDA graph: the capture records the work instead of
  // running it, a wait would invalidate the capture, and the work runs in order when the graph launches.
  Error copy_err = Error::Ok;
  for (auto& output : outputs_needing_copy) {
    exec_aten::Tensor et_out = args[output.first]->toTensor();
    cuda_err = cudaMemcpyAsync(et_out.mutable_data_ptr(), output.second, et_out.nbytes(), cudaMemcpyDefault, stream);
    if (cuda_err != cudaSuccess) {
      // Name the output and number it the way the caller does. output.first indexes the whole
      // argument list, so on a one-input engine the first output read as "output 1", and the
      // index a caller passes to set_output_data_ptr counts outputs from zero.
      const size_t output_index = output.first - engine->num_inputs;
      const char* output_name = output_index < engine->output_binding_names.size()
          ? engine->output_binding_names[output_index].c_str()
          : "unknown";
      ET_LOG(
          Error,
          "TensorRTBackend::execute: copy out of output %zu ('%s') failed: %s. Either no buffer "
          "was supplied for it with set_output_data_ptr, or an earlier failure left the device "
          "unusable. Read the first error, not this one.",
          output_index,
          output_name,
          cudaGetErrorString(cuda_err));
      // The engine is still running on the stream, so drain before returning.
      copy_err = Error::InvalidArgument;
      break;
    }
  }
  cuda_err = capturing ? cudaSuccess : cudaStreamSynchronize(stream);
  if (cuda_err != cudaSuccess) {
    // Returning with the guard still armed, so its destructor waits: a failed drain says nothing
    // about whether the work finished, and the staging buffers it may still be writing outlive
    // this call.
    // Two lines, since ExecuTorch prints only the first 255 characters of each.
    ET_LOG(
        Error,
        "TensorRTBackend::execute: the device reported '%s' while finishing this call.",
        cudaGetErrorString(cuda_err));
    ET_LOG(
        Error,
        "TensorRTBackend::execute: usual causes, in order: an input buffer shorter than its shape, storage freed "
        "while the call was running, an output address that is not writable, and a CUDA graph capture on another "
        "thread.");
    return Error::Internal;
  }
  if (hold_claim_until_finished && !scratch_claim.release()) {
    return Error::InvalidProgram;
  }
  if (copy_err != Error::Ok) {
    return copy_err;
  }
  drain_on_early_return.disarm();
  return Error::Ok;
}

// ---------------------------------------------------------------------------
// set_option
// ---------------------------------------------------------------------------
Error TensorRTBackend::set_option(ET_UNUSED BackendOptionContext& context, const Span<BackendOption>& backend_options) {
  // The whole span is read before anything is stored. A span is one request, so a
  // caller told it was refused must not find part of it applied -- and the part
  // that would be applied here is process-wide and governs every method loaded
  // after it. Where a span names this key more than once the last one wins, which
  // is what applying each in turn did.
  bool requested = false;
  bool have_request = false;
  bool graphs_requested = false;
  bool have_graphs_request = false;
  for (const auto& option : backend_options) {
    if (std::strcmp(option.key, kSharedEnginesKey) == 0) {
      ET_LOG(
          Error,
          "TensorRTBackend::set_option: option '%s' is load-only; pass it to Module::load in LoadBackendOptionsMap",
          kSharedEnginesKey);
      return Error::InvalidArgument;
    }
    // A caller may address one option span to several backends, so a key this
    // backend does not read is skipped rather than refused.
    if (std::strcmp(option.key, kSharedActivationScratchKey) == 0) {
      const bool* const val = std::get_if<bool>(&option.value);
      if (val == nullptr) {
        ET_LOG(Error, "TensorRTBackend::set_option: option '%s' must be a boolean", kSharedActivationScratchKey);
        return Error::InvalidArgument;
      }
      requested = *val;
      have_request = true;
    } else if (std::strcmp(option.key, kCudaGraphsKey) == 0) {
      const bool* const val = std::get_if<bool>(&option.value);
      if (val == nullptr) {
        ET_LOG(Error, "TensorRTBackend::set_option: option '%s' must be a boolean", kCudaGraphsKey);
        return Error::InvalidArgument;
      }
      graphs_requested = *val;
      have_graphs_request = true;
    }
  }

  if (have_graphs_request) {
    cuda_graphs_option.store(
        graphs_requested ? CudaGraphsOption::Enabled : CudaGraphsOption::Disabled, std::memory_order_relaxed);
  }
  if (have_request) {
    scratch_enabled.store(requested, std::memory_order_relaxed);
  }
  return Error::Ok;
}

// ---------------------------------------------------------------------------
// destroy
//
// Explicitly destructs the EngineHandle. The underlying memory was allocated
// by ExecuTorch's MemoryAllocator and will be reclaimed by the arena.
// ---------------------------------------------------------------------------
void TensorRTBackend::destroy(DelegateHandle* handle) const {
  if (handle != nullptr) {
    static_cast<EngineHandle*>(handle)->~EngineHandle();
  }
}

} // namespace executorch_backend
} // namespace torch_tensorrt

// ---------------------------------------------------------------------------
// Static registration – links the name "TensorRTBackend" used in the .pte
// file to this implementation at program startup.
// ---------------------------------------------------------------------------
namespace torch_tensorrt {
namespace executorch_backend {
namespace {

TensorRTBackend& get_backend() {
  static torch_tensorrt::executorch_backend::TensorRTBackend backend;
  return backend;
}

#ifdef TRT_MAJOR_RTX
const ::executorch::runtime::Backend kBackendId{"TensorRTRTXBackend", &get_backend()};
#else
const ::executorch::runtime::Backend kBackendId{"TensorRTBackend", &get_backend()};
#endif
const Error kRegistrationResult = ::executorch::runtime::register_backend(kBackendId);

} // namespace

// Compiled everywhere, not only in the wheel build. The Python package refuses to import unless it
// can ask this, and a C++ consumer linking two delegates is the case most likely to need the answer,
// yet the in-tree build that serves those consumers used to leave it out entirely.
extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        bool torch_tensorrt_owns_executorch_registration() {
  return ::executorch::runtime::get_backend_class(kBackendId.name) == &get_backend();
}

} // namespace executorch_backend
} // namespace torch_tensorrt
