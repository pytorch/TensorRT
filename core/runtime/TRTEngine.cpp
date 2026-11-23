/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <algorithm>
#include <filesystem>
#include <optional>
#include <utility>

#include <cuda_runtime.h>
#include "NvInfer.h"
#include "c10/cuda/CUDACachingAllocator.h"
#include "c10/cuda/CUDAGuard.h"
#include "c10/cuda/CUDAStream.h"
#include "torch/csrc/jit/frontend/function_schema_parser.h"
#include "torch/cuda.h"

#include "core/runtime/runtime.h"
#include "core/util/prelude.h"
#include "torch/torch.h"

#ifdef ENABLE_TRT_NCCL_COLLECTIVES
#include "c10/util/Type.h"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/NCCLUtils.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
// Newer PyTorch wheels can expose NCCL2 without the legacy backend.
#ifdef TORCHTRT_HAS_LEGACY_PROCESS_GROUP_NCCL
#include "torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp"
#endif
#ifdef TORCHTRT_HAS_PROCESS_GROUP_NCCL2
#include "torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp"
#endif
#endif

namespace torch_tensorrt {
namespace core {
namespace runtime {

namespace {
// TensorRT marks unspecified dimensions in dynamic-shape engines with -1.
constexpr int32_t kDynamicDim = -1;

TraceFormat parse_profile_format(const std::string& format) {
  if (format == "trex") {
    return TraceFormat::kTREX;
  }
  if (format == "perfetto") {
    return TraceFormat::kPERFETTO;
  }
  TORCHTRT_THROW_ERROR("Invalid profile format: " + format);
}

// Returns true iff any of the listed input bindings (including shape tensors) has a
// dynamic dimension.
[[nodiscard]] bool engine_has_dynamic_inputs(
    nvinfer1::ICudaEngine* cuda_engine,
    std::vector<std::string> const& in_binding_names) {
  TORCHTRT_CHECK(cuda_engine != nullptr, "engine_has_dynamic_inputs requires a live ICudaEngine");
  return std::any_of(std::begin(in_binding_names), std::cend(in_binding_names), [cuda_engine](std::string const& name) {
    auto const dims = cuda_engine->getTensorShape(name.c_str());
    return std::any_of(dims.d, dims.d + dims.nbDims, [](int32_t d) { return d == kDynamicDim; });
  });
}

#ifdef ENABLE_TRT_NCCL_COLLECTIVES
// PyTorch may expose the legacy ProcessGroupNCCL, nccl2, or both under the
// built-in "nccl" backend. Both implementations provide the raw
// ncclComm_t that TensorRT's setCommunicator() expects.
std::optional<int64_t> get_nccl_comm_ptr(c10d::Backend* backend) {
#ifdef TORCHTRT_HAS_LEGACY_PROCESS_GROUP_NCCL
  if (auto* legacy_nccl = dynamic_cast<c10d::ProcessGroupNCCL*>(backend)) {
    return legacy_nccl->getCommPtr();
  }
#endif
#ifdef TORCHTRT_HAS_PROCESS_GROUP_NCCL2
  if (auto* nccl2 = dynamic_cast<c10d::nccl2::ProcessGroupNCCL*>(backend)) {
    return nccl2->getCommPtr();
  }
#endif
  return std::nullopt;
}
#endif
} // namespace

std::string slugify(std::string s) {
  std::replace(s.begin(), s.end(), '.', '_');
  return s;
}

DynamicOutputAllocator::DynamicOutputAllocator(const std::unordered_map<std::string, at::ScalarType>& output_dtypes)
    : dtypes(output_dtypes) {}

void* DynamicOutputAllocator::reallocateOutputAsync(
    char const* tensorName,
    void* currentMemory,
    uint64_t size,
    uint64_t alignment,
    cudaStream_t stream) {
  std::vector<int64_t> shape = {static_cast<int64_t>(size)};
  auto it = buffers.find(tensorName);
  if (it == buffers.end() || it->second.sizes() != shape) {
    buffers[tensorName] = at::empty(shape, at::TensorOptions().dtype(dtypes.at(tensorName)).device(at::kCUDA));
    return buffers[tensorName].data_ptr();
  } else {
    return it->second.data_ptr();
  }
}

void DynamicOutputAllocator::notifyShape(char const* tensorName, nvinfer1::Dims const& dims) noexcept {
  shapes[tensorName] = dims;
}

void TRTEngine::clear_active_input_tensors() {
  active_input_tensors.clear();
  active_shape_tensor_values.clear();
}

void TRTEngine::reset_active_input_tensors() {
  clear_active_input_tensors();
  active_input_tensors.resize(num_io.first);
}

void TRTEngine::record_active_input_tensor_stream_usage(const c10::cuda::CUDAStream& stream) {
  for (const auto& input : active_input_tensors) {
    if (input.defined() && input.is_cuda() && input.has_storage() && input.numel() > 0) {
      c10::cuda::CUDACachingAllocator::recordStream(input.storage().data_ptr(), stream);
    }
  }
}

TRTEngine::TRTEngine(
    const std::string& serialized_engine,
    const RTDevice& cuda_device,
    const std::vector<std::string>& _in_binding_names,
    const std::vector<std::string>& _out_binding_names,
    const Platform& target_platform,
    bool hardware_compatible,
    bool requires_output_allocator,
    const std::string& serialized_metadata,
    const ResourceAllocationStrategy resource_allocation_strategy,
    RuntimeSettings runtime_settings,
    const std::unordered_map<std::string, AliasedIOSpec>& aliased_io)
    : TRTEngine(
          "deserialized_trt",
          serialized_engine,
          cuda_device,
          _in_binding_names,
          _out_binding_names,
          target_platform,
          hardware_compatible,
          requires_output_allocator,
          serialized_metadata,
          resource_allocation_strategy,
          std::move(runtime_settings),
          aliased_io) {}

TRTEngine::TRTEngine(std::vector<std::string> serialized_info)
    : TRTEngine(serialized_info, serialized_info[ENGINE_IDX]) {}

TRTEngine::TRTEngine(const std::vector<std::string>& serialized_info, std::string_view serialized_engine)
    : TRTEngine(
          serialized_info[NAME_IDX],
          serialized_engine,
          RTDevice(serialized_info[DEVICE_IDX]),
          split_serialized_binding_names(serialized_info[INPUT_BINDING_NAMES_IDX]),
          split_serialized_binding_names(serialized_info[OUTPUT_BINDING_NAMES_IDX]),
          Platform(serialized_info[TARGET_PLATFORM_IDX]),
          static_cast<bool>(std::stoi(serialized_info[HW_COMPATIBLE_IDX])),
          static_cast<bool>(std::stoi(serialized_info[REQUIRES_OUTPUT_ALLOCATOR_IDX])),
          serialized_info[SERIALIZED_METADATA_IDX],
          (static_cast<bool>(std::stoi(serialized_info[RESOURCE_ALLOCATION_STRATEGY_IDX]))
               ? ResourceAllocationStrategy::kDynamic
               : ResourceAllocationStrategy::kStatic),
          RuntimeSettings{},
          deserialize_aliased_io(serialized_info[ALIASED_IO_IDX])) {
  // Single visible marker that this engine was instantiated through the C++ runtime
  // entry point (i.e. torch.classes.tensorrt.Engine), distinguishing it from the Python
  // TRTEngine path. Tests look for this string in captured stderr to verify the
  // expected backend was exercised.
  LOG_INFO("[torch-TensorRT C++ runtime] TRTEngine constructed from serialized info");
  this->requires_native_multidevice = std::stoi(serialized_info[REQUIRES_NATIVE_MULTIDEVICE_IDX]);
  if (this->requires_native_multidevice) {
    LOG_INFO("Loaded distributed TRT engine (contains NCCL collectives); NCCL comm will be bound on first execution");
  }
}

TRTEngine::TRTEngine(
    const std::string& mod_name,
    std::string_view serialized_engine,
    const RTDevice& cuda_device,
    const std::vector<std::string>& _in_binding_names,
    const std::vector<std::string>& _out_binding_names,
    const Platform& target_platform,
    bool hardware_compatible,
    bool requires_output_allocator,
    const std::string& serialized_metadata,
    const ResourceAllocationStrategy resource_allocation_strategy,
    RuntimeSettings runtime_settings,
    const std::unordered_map<std::string, AliasedIOSpec>& aliased_io) {
  this->runtime_cfg = TRTRuntimeConfig(std::move(runtime_settings));
  TORCHTRT_CHECK(
      target_platform._platform != Platform::PlatformEnum::kUNKNOWN,
      "The serialized TensorRT engine target platform is unknown. Torch-TensorRT cannot verify that the engine "
      "matches the loaded TensorRT runtime platform. Rebuild or reserialize the engine with a Torch-TensorRT version "
      "that records a supported target platform.");
  TORCHTRT_CHECK(
      is_supported_on_current_platform(target_platform),
      "This engine was not built to run on the loaded TensorRT runtime platform (built for: "
          << target_platform << ", current runtime platform: " << get_current_platform() << ")");
  this->target_platform = target_platform;

  this->hardware_compatible = hardware_compatible;
  auto most_compatible_device = get_most_compatible_device(cuda_device, RTDevice(), hardware_compatible);
  TORCHTRT_CHECK(most_compatible_device, "No compatible device was found for instantiating TensorRT engine");

  this->serialized_metadata = serialized_metadata;
  this->requires_output_allocator = requires_output_allocator;
  device_info = most_compatible_device.value();
  multi_gpu_device_check();
  set_rt_device(device_info);
  default_stream = c10::cuda::getDefaultCUDAStream(device_info.id);
  owned_pool_stream = c10::cuda::getStreamFromPool(false, device_info.id);

  rt = make_trt(nvinfer1::createInferRuntime(util::logging::get_logger()));

  name = slugify(mod_name);

  cuda_engine = make_trt(rt->deserializeCudaEngine(serialized_engine.data(), serialized_engine.size()));
  TORCHTRT_CHECK((cuda_engine.get() != nullptr), "Unable to deserialize the TensorRT engine");

  if (get_streamable_device_memory_budget() > 0) {
    int64_t budget_bytes = get_automatic_device_memory_budget();
    LOG_DEBUG("Weight streaming budget set to " << budget_bytes << "B");
    cuda_engine->setWeightStreamingBudgetV2(budget_bytes);
  }

  this->resource_allocation_strategy = resource_allocation_strategy;
  LOG_DEBUG(
      "Resource allocation strategy: "
      << (this->resource_allocation_strategy == ResourceAllocationStrategy::kDynamic ? "Dynamic" : "Static"));
  // ``exec_ctx_`` is created lazily on first ``exec_ctx()`` read so that any
  // JIT compilations can occur after all runtime settings are provided.

  // Pre-allocate placeholder for empty tensors (TensorRT requires non-null addresses)
  cudaMalloc(&empty_tensor_placeholder, 1);

  runtime_states.old_cudagraphs = CUDAGRAPHS_MODE;
  runtime_states.old_pre_allocated_outputs = false;
  runtime_states.context_changed = false;

  if (_in_binding_names.size() == 0 && _out_binding_names.size() == 0) {
    TensorRTBindingNames binding_names;
    TORCHTRT_CHECK(
        infer_engine_binding_names(*cuda_engine, binding_names),
        "Unable to determine binding indices from TensorRT engine binding names"
            << "\nEnsure module was compiled with Torch-TensorRT.ts or follows Torch-TensorRT Runtime conventions");

    num_io = std::make_pair(binding_names.input_names.size(), binding_names.output_names.size());
    in_binding_map = std::move(binding_names.input_map);
    out_binding_map = std::move(binding_names.output_map);
    in_binding_names = std::move(binding_names.input_names);
    out_binding_names = std::move(binding_names.output_names);
    cudagraph_input_staging_buffers.resize(num_io.first);
    cudagraph_output_staging_buffers.resize(num_io.second);
  } else {
    uint64_t inputs_size = _in_binding_names.size();
    in_binding_names.resize(inputs_size);
    cudagraph_input_staging_buffers.resize(inputs_size);
    for (uint64_t pyt_idx = 0; pyt_idx < inputs_size; pyt_idx++) {
      auto binding_name = _in_binding_names[pyt_idx];
      // Check if the binding name provided is in the list of engine's bindings
      // by iterating through nbIOTensors and verify it is an input binding
      bool is_binding = false, is_input = false;
      int32_t trt_idx;
      for (int32_t idx = 0; idx < cuda_engine->getNbIOTensors(); idx++) {
        std::string curr_bind_name = cuda_engine->getIOTensorName(idx);
        if (curr_bind_name == binding_name) {
          is_binding = true;
          trt_idx = idx;
          if (cuda_engine->getTensorIOMode(binding_name.c_str()) == nvinfer1::TensorIOMode::kINPUT) {
            is_input = true;
            break;
          }
        }
      }
      TORCHTRT_CHECK(is_binding, "Could not find a TensorRT engine binding for input named " << binding_name);
      TORCHTRT_CHECK(
          is_input, "Binding " << binding_name << " specified as input but found as output in TensorRT engine");
      LOG_DEBUG(
          "Input binding name: " << binding_name << " has TensorRT binding index: " << trt_idx
                                 << ", Torch binding index: " << pyt_idx);
      in_binding_map[trt_idx] = pyt_idx;
      in_binding_names[pyt_idx] = binding_name;
    }

    uint64_t outputs = _out_binding_names.size();
    out_binding_names.resize(outputs);
    cudagraph_output_staging_buffers.resize(outputs);
    for (size_t pyt_idx = 0; pyt_idx < outputs; pyt_idx++) {
      auto binding_name = _out_binding_names[pyt_idx];
      // Check if the binding name provided is in the list of engine's bindings
      // by iterating through nbIOTensors and verify it is an output binding
      bool is_binding = false, is_output = false;
      int32_t trt_idx;
      for (int32_t idx = 0; idx < cuda_engine->getNbIOTensors(); idx++) {
        std::string curr_bind_name = cuda_engine->getIOTensorName(idx);
        if (curr_bind_name == binding_name) {
          is_binding = true;
          trt_idx = idx;
          if (cuda_engine->getTensorIOMode(binding_name.c_str()) == nvinfer1::TensorIOMode::kOUTPUT) {
            is_output = true;
            break;
          }
        }
      }

      TORCHTRT_CHECK(is_binding, "Could not find a TensorRT engine binding for output named " << binding_name);
      TORCHTRT_CHECK(
          is_output, "Binding " << binding_name << " specified as output but found as input in TensorRT engine");

      LOG_DEBUG(
          "Output binding name: " << binding_name << " has TensorRT binding index: " << trt_idx
                                  << ", Torch binding index: " << inputs_size + pyt_idx);
      out_binding_map[trt_idx] = pyt_idx;
      out_binding_names[pyt_idx] = binding_name;
    }
    num_io = std::make_pair(inputs_size, outputs);
  }

  has_dynamic_inputs = engine_has_dynamic_inputs(cuda_engine.get(), in_binding_names);

  // Store the build-time aliased_io map as the starting point. Then reconcile
  // against ICudaEngine::getAliasedInputTensor — that API is the source of
  // truth for KV-cache-style aliasing (TRT-enforced via IKVCacheUpdateLayer)
  // and may report aliases the build-time path didn't record (e.g. for
  // engines built outside Torch-TensorRT). User-declared aliases (kind=kUser)
  // are preserved as-is since TRT doesn't know about them.
  this->aliased_io = aliased_io;
  for (const auto& out_name : this->out_binding_names) {
    // TRT returns nullptr / empty string for non-aliased outputs; any thrown
    // exception is a real error in the engine state and propagates.
    const char* aliased_in = cuda_engine->getAliasedInputTensor(out_name.c_str());
    if (aliased_in == nullptr || aliased_in[0] == '\0') {
      continue;
    }
    auto it = this->aliased_io.find(out_name);
    if (it == this->aliased_io.end()) {
      this->aliased_io[out_name] = AliasedIOSpec{std::string(aliased_in), AliasKind::kKVCacheUpdate};
      LOG_DEBUG("aliased_io reconciliation: discovered " << out_name << " -> " << aliased_in << " (kv_cache_update)");
    } else if (it->second.kind == AliasKind::kUser) {
      // A kUser alias is declared by Torch-TensorRT, not TRT. TRT does not track
      // user-declared aliases, so its view is not authoritative here; keep the
      // build-time value (and kUser kind) as-is.
    } else if (it->second.input_binding_name != std::string(aliased_in)) {
      LOG_WARNING(
          "aliased_io: build-time map disagrees with engine for output "
          << out_name << " (build: " << it->second.input_binding_name << ", engine: " << aliased_in
          << "); using engine value.");
      it->second = AliasedIOSpec{std::string(aliased_in), AliasKind::kKVCacheUpdate};
    }
  }

  // Precompute the set of input binding names that are the alias source of some
  // output (for the O(1) per-call membership test) and validate every aliased
  // output against the output allocator. The reconciliation loop above is
  // engine-driven and only visits kv_cache_update outputs; user-declared aliases
  // are never reported by TRT, so iterating the merged map here is what covers
  // them too. Aliasing binds an output to an input's static storage, which is
  // incompatible with the dynamic-allocation output-allocator path.
  this->aliased_input_binding_names.clear();
  for (const auto& kv : this->aliased_io) {
    TORCHTRT_CHECK(
        !this->requires_output_allocator,
        "Aliased output " << kv.first
                          << " is incompatible with dynamic output allocator. Aliasing requires fixed output shape.");
    this->aliased_input_binding_names.insert(kv.second.input_binding_name);
  }

  // Cache input binding metadata used by the runtime hot path (depends on
  // aliased_input_binding_names above), then reconstruct optimization-profile
  // info from the TRT API so multi-profile selection works for any loaded engine.
  this->setup_input_binding_infos();
  this->setup_optimization_profiles();

#ifndef NDEBUG
  this->enable_profiling_impl();
#endif
  LOG_DEBUG(*this);

#ifdef ENABLE_TRT_NCCL_COLLECTIVES
  // Distributed engines must have a bound communicator on the IExecutionContext
  // before the first collective; bind here. ``bind_nccl_comm`` materializes
  // ``exec_ctx_`` lazily via the ``exec_ctx()`` getter if it isn't built yet.
  // For non-distributed engines we leave ``exec_ctx_`` null so the first
  // ``execute_engine`` (typically right after the Python settings dispatch)
  // is the single TRT context-create site.
  if (this->requires_native_multidevice) {
    bind_nccl_comm();
  }
#endif
}

TRTEngine::~TRTEngine() {
  // Release the captured graph and context before the TensorRT objects below, which unload the kernels it runs.
  invalidate_exec_ctx();
  // Disk persistence for runtime caches is owned by the Python side
  // (`RuntimeCacheHandle.save()` invoked from the runtime_cache CM or the engine
  // wrapper). The C++ side just lets refcounts drop.
  trt_engine_profiler.reset();
  cuda_engine.reset();
  if (empty_tensor_placeholder) {
    cudaFree(empty_tensor_placeholder);
  }
  rt.reset();
}

void TRTEngine::disable_profiling() {
  std::scoped_lock lock(mu);
  sync_global_profiling_state();
  disable_profiling_impl();
}

void TRTEngine::disable_profiling_impl() {
  c10::cuda::CUDAGuard device_guard(device_info.id);
  torch::cuda::synchronize(device_info.id);
  profile_execution = false;
  trt_engine_profiler.reset();
  // Drop the profiler-attached context; next execute lazily creates a fresh
  // one with no profiler.
  invalidate_exec_ctx();
#ifdef ENABLE_TRT_NCCL_COLLECTIVES
  // The communicator was bound onto the IExecutionContext we just dropped, so
  // the next ``execute_engine`` must re-bind via ``bind_nccl_comm()``.
  nccl_initialized = false;
#endif
}

void TRTEngine::dump_engine_layer_info_to_file(const std::string& path) {
  auto inspector = make_trt(cuda_engine->createEngineInspector());
  std::ofstream f(path);
  f << std::string(inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON));
  f.close();
  return;
}

void TRTEngine::dump_engine_layer_info() {
  std::string layer_info_file =
      std::filesystem::path{profile_path_prefix + "/" + name + "_layer_information.json"}.string();
  dump_engine_layer_info_to_file(layer_info_file);
  return;
}

void TRTEngine::enable_profiling() {
  std::scoped_lock lock(mu);
  sync_global_profiling_state();
  enable_profiling_impl();
}

void TRTEngine::enable_profiling_impl() {
  c10::cuda::CUDAGuard device_guard(device_info.id);
  profile_execution = true;
  trt_engine_profiler = std::make_unique<TRTEngineProfiler>(name);
  trt_engine_profiler->set_profile_format(profile_format_);
  exec_ctx()->setProfiler(trt_engine_profiler.get());
}

std::string TRTEngine::get_profile_path_prefix() {
  std::scoped_lock lock(mu);
  return profile_path_prefix;
}

void TRTEngine::set_profile_path_prefix(const std::string& path) {
  std::scoped_lock lock(mu);
  sync_global_profiling_state();
  profile_path_prefix = path;
}

void TRTEngine::sync_global_profiling_state() {
  // The unchanged path is one atomic load. Copy the string-bearing snapshot
  // under its mutex only after a global setter publishes a new generation.
  if (get_global_profiling_generation() == applied_global_profiling_generation) {
    return;
  }
  const auto config = get_global_profiling_config();

  profile_path_prefix = config.profile_path_prefix;
  set_profile_format_impl(parse_profile_format(config.profile_format));
  if (config.enabled) {
    if (!profile_execution || trt_engine_profiler == nullptr) {
      enable_profiling_impl();
    }
  } else if (profile_execution) {
    disable_profiling_impl();
  }

  applied_global_profiling_generation = config.generation;
}

void TRTEngine::set_output_tensors_as_unowned(bool enable) {
  this->output_tensors_are_unowned = enable;
}

bool TRTEngine::are_output_tensors_unowned() {
  return this->output_tensors_are_unowned;
}

void TRTEngine::set_profile_format(std::string format) {
  const auto parsed_format = parse_profile_format(format);
  std::scoped_lock lock(mu);
  sync_global_profiling_state();
  set_profile_format_impl(parsed_format);
}

void TRTEngine::set_profile_format_impl(TraceFormat format) {
  profile_format_ = format;
  if (trt_engine_profiler != nullptr) {
    trt_engine_profiler->set_profile_format(format);
  }
}

std::string TRTEngine::get_engine_layer_info() {
  auto inspector = make_trt(cuda_engine->createEngineInspector());
  return inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
}

std::string TRTEngine::get_serialized_metadata() {
  return this->serialized_metadata;
}

std::vector<at::Tensor> TRTEngine::infer_outputs(std::vector<std::vector<int64_t>> input_shapes) {
  // Lazy-create via the getter -- callers can hit this before the first
  // execute_engine.
  auto* ctx = exec_ctx();
  std::vector<at::Tensor> outputs;
  TORCHTRT_CHECK(
      (in_binding_names.size() == input_shapes.size()),
      "The number of input shapes provided doesn't match with the number of input names registered.");
  // TensorRT accepts a shape that fits any optimization profile, not only the
  // active one, so this needs no profile selection.
  for (size_t i = 0; i < input_shapes.size(); i++) {
    // Like the run path, skip shape tensors. Their shape is fixed in the
    // engine and can differ from the input's (a scalar is declared [1]).
    if (input_binding_infos[i].is_shape_tensor) {
      continue;
    }
    auto dims = core::util::toDims(input_shapes[i]);
    TORCHTRT_CHECK(
        ctx->setInputShape(in_binding_names[i].c_str(), dims),
        "TensorRT refused shape " << dims << " for input " << in_binding_names[i] << " of engine " << name
                                  << ", the engine declares "
                                  << cuda_engine->getTensorShape(in_binding_names[i].c_str()));
  }
  for (size_t i = 0; i < out_binding_names.size(); i++) {
    auto output_shape = core::util::toVec(ctx->getTensorShape(out_binding_names[i].c_str()));
    auto output_dtype =
        core::util::TRTDataTypeToScalarType(cuda_engine->getTensorDataType(out_binding_names[i].c_str()));
    auto output_tensor = torch::empty(output_shape, torch::dtype(output_dtype));
    outputs.push_back(output_tensor);
  }
  TORCHTRT_CHECK(
      (out_binding_names.size() == outputs.size()),
      "The number of output shapes inferred doesn't match with the number of output names registered.");
  return outputs;
}

void TRTEngine::set_profiling_paths() {
  device_profile_path =
      std::filesystem::path{profile_path_prefix + "/" + name + "_device_config_profile.trace"}.string();
  input_profile_path = std::filesystem::path{profile_path_prefix + "/" + name + "_input_profile.trace"}.string();
  output_profile_path = std::filesystem::path{profile_path_prefix + "/" + name + "_output_profile.trace"}.string();
  enqueue_profile_path = std::filesystem::path{profile_path_prefix + "/" + name + "_enqueue_profile.trace"}.string();
  trt_engine_profile_path =
      std::filesystem::path{profile_path_prefix + "/" + name + "_engine_execution_profile.trace"}.string();
  cuda_graph_debug_path = std::filesystem::path{profile_path_prefix + "/" + name + "_cudagraph.dot"}.string();
}

int64_t TRTEngine::get_device_memory_budget() {
  return cuda_engine->getWeightStreamingBudgetV2();
}

bool TRTEngine::set_device_memory_budget(int64_t budget) {
  // Weight-streaming budget cannot be modified while a context is live; drop it.
  invalidate_exec_ctx();
  if (profile_execution) {
    trt_engine_profiler.reset();
  }
  bool result = cuda_engine->setWeightStreamingBudgetV2(budget);
  // Eagerly rebuild if the user had profiling on (so the profiler is attached
  // before they query it); otherwise leave lazy.
  if (profile_execution) {
    enable_profiling_impl();
  }
#ifdef ENABLE_TRT_NCCL_COLLECTIVES
  // Context was invalidated -- re-bind the NCCL communicator if this is a
  // distributed engine that has already been set up. ``bind_nccl_comm``
  // ensures the context before binding via the ``exec_ctx()`` getter.
  if (nccl_initialized) {
    bind_nccl_comm();
  }
#endif

  return result;
}

// Returns 0 if BuilderFlag::kWEIGHT_STREAMING is unset during engine building.
int64_t TRTEngine::get_streamable_device_memory_budget() {
  return cuda_engine->getStreamableWeightsSize();
}

int64_t TRTEngine::get_automatic_device_memory_budget() {
  return cuda_engine->getWeightStreamingAutomaticBudget();
}

std::string TRTEngine::to_str() const {
  // clang-format off
  std::stringstream ss;
  ss << "Torch-TensorRT TensorRT Engine:" << std::endl;
  ss << "  Name: " << name << std::endl;
  // Shape/dtype queries require a live IExecutionContext. Under the lazy-create
  // policy the context may be null at debug-log time (e.g. ctor-time LOG_DEBUG
  // before the first execute_engine). Probe via ``has_exec_ctx()`` so we don't
  // accidentally trigger creation just to print a debug message.
  if (!has_exec_ctx()) {
    ss << "  Inputs: <execution context not yet materialized>" << std::endl;
    ss << "  Outputs: <execution context not yet materialized>" << std::endl;
  } else {
    auto* ctx = exec_ctx_.get();
    ss << "  Inputs: [" << std::endl;
    for (uint64_t i = 0; i < num_io.first; i++) {
      ss << "    id: " << i << std::endl;
      ss << "      name: " << in_binding_names[i].c_str() << std::endl;
      ss << "      shape: " << ctx->getTensorShape(in_binding_names[i].c_str()) << std::endl;
      ss << "      dtype: "
         << util::TRTDataTypeToScalarType(ctx->getEngine().getTensorDataType(in_binding_names[i].c_str()))
         << std::endl;
    }
    ss << "  ]" << std::endl;
    ss << "  Outputs: [" << std::endl;
    for (uint64_t o = 0; o < num_io.second; o++) {
      ss << "    id: " << o << std::endl;
      ss << "      name: " << out_binding_names[o].c_str() << std::endl;
      ss << "      shape: " << ctx->getTensorShape(out_binding_names[o].c_str()) << std::endl;
      ss << "      dtype: "
         << util::TRTDataTypeToScalarType(
                ctx->getEngine().getTensorDataType(out_binding_names[o].c_str()))
         << std::endl;
    }
    ss << "  ]" << std::endl;
  }
  ss << "  Device: " << device_info << std::endl;
  ss << "  Hardware Compatibility: " << (hardware_compatible ? "Enabled" : "Disabled") << std::endl;
  ss << "  Target Platform: " << target_platform << std::endl;
  ss << "  Resource Allocation Strategy: " << (resource_allocation_strategy == ResourceAllocationStrategy::kDynamic ? "Dynamic" : "Static") << std::endl;
  ss << "  Multi-Device Engine: " << (requires_native_multidevice) << std::endl;
  ss << runtime_cfg.settings().to_str();
  // clang-format on
  return ss.str();
}

std::ostream& operator<<(std::ostream& os, const TRTEngine& engine) {
  os << engine.to_str();
  return os;
}

void TRTEngine::verify_serialization_fmt(const std::vector<std::string>& serialized_info) {
  TORCHTRT_CHECK(
      serialized_info.size() == SERIALIZATION_LEN,
      "Program to be deserialized targets an incompatible Torch-TensorRT ABI");
  TORCHTRT_CHECK(
      serialized_info[ABI_TARGET_IDX] == ABI_VERSION,
      "Program to be deserialized targets a different Torch-TensorRT ABI Version ("
          << serialized_info[ABI_TARGET_IDX] << ") than the Torch-TensorRT Runtime ABI Version (" << ABI_VERSION
          << ")");
}

FlattenedState TRTEngine::__obj_flatten__() {
  // This method would be called by meta kernel of this custom class and it only needs to return a tuple
  std::vector<std::string> serialized_info = this->serialize();

  return std::tuple(
      std::tuple("version", serialized_info[ABI_TARGET_IDX]),
      std::tuple("name", serialized_info[NAME_IDX]),
      std::tuple("device_info", serialized_info[DEVICE_IDX]),
      std::tuple("serialized_engine", serialized_info[ENGINE_IDX]),
      std::tuple("in_binding_names", serialized_info[INPUT_BINDING_NAMES_IDX]),
      std::tuple("out_binding_names", serialized_info[OUTPUT_BINDING_NAMES_IDX]),
      std::tuple("hardware_compatible", serialized_info[HW_COMPATIBLE_IDX]),
      std::tuple("serialized_metadata", serialized_info[SERIALIZED_METADATA_IDX]),
      std::tuple("requires_output_allocator", serialized_info[REQUIRES_OUTPUT_ALLOCATOR_IDX]),
      std::tuple("target_platform", serialized_info[TARGET_PLATFORM_IDX]),
      std::tuple("resource_allocation_strategy", serialized_info[RESOURCE_ALLOCATION_STRATEGY_IDX]),
      std::tuple("requires_native_multidevice", serialized_info[REQUIRES_NATIVE_MULTIDEVICE_IDX]),
      std::tuple("aliased_io", serialized_info[ALIASED_IO_IDX]));
}

std::vector<std::string> TRTEngine::serialize_metadata_only() {
  // Nothing here touches the ICudaEngine: each field is a member or a cheap string
  // encoding of one. ENGINE_IDX is deliberately left empty, so a caller that needs
  // the engine must use serialize() or serialized_engine_tensor().
  // rank/world_size are runtime facts (may differ at load time); not serialized.
  // RuntimeSettings are intentionally NOT serialized: they're per-engine, in-memory
  // initialization values, not part of the engine's identity.
  std::vector<std::string> serialized_info;
  serialized_info.resize(SERIALIZATION_LEN);

  serialized_info[ABI_TARGET_IDX] = ABI_VERSION;
  serialized_info[NAME_IDX] = this->name;
  serialized_info[DEVICE_IDX] = this->device_info.serialize();
  serialized_info[ENGINE_IDX] = "";
  serialized_info[INPUT_BINDING_NAMES_IDX] = serialize_bindings(this->in_binding_names);
  serialized_info[OUTPUT_BINDING_NAMES_IDX] = serialize_bindings(this->out_binding_names);
  serialized_info[HW_COMPATIBLE_IDX] = this->hardware_compatible ? "1" : "0";
  serialized_info[REQUIRES_OUTPUT_ALLOCATOR_IDX] = this->requires_output_allocator ? "1" : "0";
  serialized_info[SERIALIZED_METADATA_IDX] = this->serialized_metadata;
  serialized_info[TARGET_PLATFORM_IDX] = this->target_platform.serialize();
  serialized_info[RESOURCE_ALLOCATION_STRATEGY_IDX] =
      this->resource_allocation_strategy == ResourceAllocationStrategy::kDynamic ? "1" : "0";
  serialized_info[REQUIRES_NATIVE_MULTIDEVICE_IDX] = this->requires_native_multidevice ? "1" : "0";
  serialized_info[ALIASED_IO_IDX] = serialize_aliased_io(this->aliased_io);

  return serialized_info;
}

at::Tensor TRTEngine::serialized_engine_tensor() {
  // Wraps TensorRT's buffer instead of copying it: an engine can be multiple GB, and
  // at::empty + memcpy would hold that buffer and its copy at the same time. The
  // captured shared_ptr keeps the IHostMemory alive for exactly as long as the
  // tensor's storage points into it. The storage is therefore not resizable.
  auto serialized_trt_engine = make_trt(this->cuda_engine->serialize());
  auto size = static_cast<int64_t>(serialized_trt_engine->size());
  void* data = serialized_trt_engine->data();
  return at::from_blob(
      data,
      {size},
      [holder = std::move(serialized_trt_engine)](void*) mutable { holder.reset(); },
      at::TensorOptions().dtype(at::kByte).device(at::kCPU));
}

std::vector<std::string> TRTEngine::serialize() {
  // Same record as serialize_metadata_only() with the engine filled in. Delegates
  // rather than repeating the field list, so a newly added field cannot land in one
  // and be silently missing from the other.
  auto serialized_info = serialize_metadata_only();

  auto serialized_trt_engine = make_trt(this->cuda_engine->serialize());
  auto trt_engine = std::string((const char*)serialized_trt_engine->data(), serialized_trt_engine->size());
  serialized_info[ENGINE_IDX] = base64_encode(trt_engine);

  return serialized_info;
}

void TRTEngine::reset_captured_graph() {
  cudagraph.reset();
  cudagraph_workspace.reset();
}

void TRTEngine::setup_input_binding_infos() {
  std::unordered_set<std::string> kv_cache_inputs;
  for (const auto& kv : aliased_io) {
    if (kv.second.kind == AliasKind::kKVCacheUpdate) {
      kv_cache_inputs.insert(kv.second.input_binding_name);
    }
  }
  input_binding_infos.clear();
  input_binding_infos.reserve(in_binding_names.size());
  for (const auto& name : in_binding_names) {
    input_binding_infos.push_back(
        {name,
         util::TRTDataTypeToScalarType(cuda_engine->getTensorDataType(name.c_str())),
         cuda_engine->isShapeInferenceIO(name.c_str()),
         aliased_input_binding_names.find(name) != aliased_input_binding_names.end(),
         kv_cache_inputs.find(name) != kv_cache_inputs.end()});
  }
}

void TRTEngine::setup_optimization_profiles() {
  num_optimization_profiles = cuda_engine->getNbOptimizationProfiles();
  profile_dynamic_dims.clear();
  // Single-profile engines never auto-select a profile, so the per-profile dim
  // cache below isn't needed.
  if (num_optimization_profiles <= 1) {
    return;
  }
  // One entry per input binding position; shape-inference IO and all-static
  // inputs keep their default empty list so auto-selection can skip them without
  // any name lookup.
  profile_dynamic_dims.resize(in_binding_names.size());
  for (size_t i = 0; i < input_binding_infos.size(); ++i) {
    const auto& binding = input_binding_infos[i];
    const auto& name = binding.name;
    // Shape tensors carry value ranges, not dim ranges, so they can't be matched
    // by getProfileShape; skip them (leaving an empty entry).
    if (binding.is_shape_tensor) {
      continue;
    }
    // Gather [min, max] for every dim across every profile: dim -> [profile] -> (min, max).
    std::vector<std::vector<std::pair<int64_t, int64_t>>> per_dim;
    for (int64_t p = 0; p < num_optimization_profiles; ++p) {
      auto dmin =
          cuda_engine->getProfileShape(name.c_str(), static_cast<int32_t>(p), nvinfer1::OptProfileSelector::kMIN);
      auto dmax =
          cuda_engine->getProfileShape(name.c_str(), static_cast<int32_t>(p), nvinfer1::OptProfileSelector::kMAX);
      if (per_dim.empty()) {
        per_dim.resize(dmin.nbDims);
      }
      for (int d = 0; d < dmin.nbDims; ++d) {
        per_dim[d].push_back(std::make_pair(dmin.d[d], dmax.d[d]));
      }
    }
    // Keep only dims that vary within a profile (min != max) or differ across
    // profiles; a dim that is the same fixed extent in every profile cannot
    // distinguish profiles, so we skip it (TRT validates it at setInputShape).
    auto& dynamic_dims = profile_dynamic_dims[i];
    for (int32_t d = 0; d < static_cast<int32_t>(per_dim.size()); ++d) {
      const auto& ranges = per_dim[d];
      bool is_dynamic = false;
      for (const auto& r : ranges) {
        if (r.first != r.second || r != ranges[0]) {
          is_dynamic = true;
          break;
        }
      }
      if (is_dynamic) {
        dynamic_dims.push_back({d, ranges});
      }
    }
  }
}

void TRTEngine::set_active_profile(int64_t profile_index) {
  // Manual-pin / torchbind path: this runs outside execute_engine's stream
  // choreography, so the switch's async memcpys aren't otherwise ordered against
  // the (later, separate) enqueue. Resolve the current stream and fully
  // synchronize to make the switch safe. This path is rare and not perf-critical.
  auto stream = c10::cuda::getCurrentCUDAStream(device_info.id);
  set_active_profile_with_stream(profile_index, stream);
  stream.synchronize();
}

void TRTEngine::set_active_profile_with_stream(int64_t profile_index, const c10::cuda::CUDAStream& stream) {
  // An index this engine does not have cannot be honored. A single-profile engine
  // is the one case where that is not a mistake to fail on: it has profile 0 and
  // nothing to switch to, so a pin aimed at some other engine is ignored with a
  // warning rather than raising. A multi-profile engine handed an index it lacks
  // could have done something different, and a negative index is a computed value
  // gone wrong on any engine, so both stay hard errors -- silently running on
  // mistuned kernels is worse than stopping. Same split as the ExecuTorch backend
  // (kPinIgnoredSingleProfile vs kRequestedProfileUnavailable).
  //
  // Reachable only by driving the engine directly; the Python wrapper validates
  // the index against the profile count first.
  if (num_optimization_profiles <= 1 && profile_index > 0) {
    LOG_WARNING(
        "Ignoring optimization profile index " << profile_index << ": this engine has " << num_optimization_profiles
                                               << " optimization profile(s), so it stays on profile "
                                               << active_profile_index << ".");
    return;
  }
  TORCHTRT_CHECK(
      profile_index >= 0 && profile_index < num_optimization_profiles,
      "Optimization profile index " << profile_index << " is out of range: this engine has "
                                    << num_optimization_profiles << " optimization profile(s).");
  if (profile_index == active_profile_index) {
    return;
  }

  // The index is in range by the check above, so a false return here is TensorRT
  // refusing the switch for some other reason.
  TORCHTRT_CHECK(
      exec_ctx()->setOptimizationProfileAsync(static_cast<int32_t>(profile_index), stream.stream()),
      "Failed to switch to optimization profile index " << profile_index);

  active_profile_index = profile_index;
  // A profile switch invalidates any captured CUDA graph and changes the
  // context state, so force re-record / shape re-inference on the next call.
  runtime_states.context_changed = true;
  reset_captured_graph();
  shape_key = "None";
  LOG_DEBUG("Switched to optimization profile index " << profile_index);
}

bool TRTEngine::profile_fits(int64_t profile_index, const std::vector<at::Tensor>& inputs) const {
  // Indexed positionally by input (inputs[i] <-> in_binding_names[i], the same
  // convention setup_input_tensors uses); empty entries (shape-inference IO /
  // all-static inputs) are skipped with no name lookup. Static dims are not
  // cached (they cannot distinguish profiles) and are validated later by TRT at
  // setInputShape.
  //
  // Example profile_dynamic_dims for an image input (1, 3, H, W) with H/W
  // dynamic across 3 profiles plus a fully-static second input:
  //   profile_dynamic_dims = [
  //     # input 0: dims 2 (H), 3 (W) vary; dims 0 (N=1) and 1 (channels=3) fixed -> omitted
  //     [
  //       (2, [(224, 224), (256, 512), (256, 512)]),  # H   ranges for profiles 0,1,2
  //       (3, [(224, 224), (256, 512), (256, 512)]),  # W
  //     ],
  //     # input 1: fully static (and/or shape-inference IO) -> empty, skipped
  //     [],
  //   ]
  const size_t num_to_check = std::min(inputs.size(), profile_dynamic_dims.size());
  for (size_t i = 0; i < num_to_check; ++i) {
    const auto& dynamic_dims = profile_dynamic_dims[i];
    if (dynamic_dims.empty()) {
      continue;
    }
    auto sizes = inputs[i].sizes();
    for (const auto& dyn : dynamic_dims) {
      if (dyn.dim_index < static_cast<int32_t>(sizes.size())) {
        int64_t lo = dyn.profile_ranges[profile_index].first;
        int64_t hi = dyn.profile_ranges[profile_index].second;
        int64_t sz = sizes[dyn.dim_index];
        if (!(lo <= sz && sz <= hi)) {
          return false;
        }
      }
    }
  }
  return true;
}

int64_t TRTEngine::auto_select_profile(const std::vector<at::Tensor>& inputs) {
  // Prefer the profile already loaded: if it still fits the inputs, keep it.
  // This avoids thrashing between equally-valid profiles when shapes alternate
  // (e.g. decode/prefill), since a switch invalidates the captured CUDA graph
  // and forces shape re-inference. Only fall back to a scan when it no longer
  // fits.
  if (profile_fits(active_profile_index, inputs)) {
    return active_profile_index;
  }
  // Lazy / first-working: switch to the first profile whose [min, max] ranges
  // fit every input. Overlapping profiles therefore resolve to the lowest
  // matching index (pin manually to force a specific one). This method owns the
  // switch so callers don't have to follow up.
  for (int64_t p = 0; p < num_optimization_profiles; ++p) {
    if (profile_fits(p, inputs)) {
      set_active_profile_with_stream(p, this->engine_stream);
      return p;
    }
  }
  TORCHTRT_THROW_ERROR(
      "No optimization profile matches the input shapes. Fix the input shapes or pin a profile "
      "explicitly via optimization_profile(module, index).");
  return 0; // unreachable
}

void TRTEngine::set_resource_allocation_strategy(TRTEngine::ResourceAllocationStrategy new_strategy) {
  if (new_strategy != this->resource_allocation_strategy) {
    this->resource_allocation_strategy = new_strategy;
    LOG_DEBUG(
        "Setting resource allocation strategy to "
        << (this->resource_allocation_strategy == TRTEngine::ResourceAllocationStrategy::kDynamic ? "dynamic"
                                                                                                  : "static"));
    invalidate_exec_ctx();
#ifdef ENABLE_TRT_NCCL_COLLECTIVES
    // The communicator was bound onto the IExecutionContext we just dropped, so
    // the next ``execute_engine`` must re-bind via ``bind_nccl_comm()``.
    nccl_initialized = false;
#endif
  }
}

#ifdef ENABLE_TRT_NCCL_COLLECTIVES
bool TRTEngine::bind_nccl_comm() {
  // When group_name is empty (e.g. engine loaded from a serialized
  // ExportedProgram where the Python TorchTensorRTModule wrapper was
  // inlined and set_group_name() was never called), auto-resolve the
  // process group from the c10d registry.
  if (this->group_name.empty() && this->requires_native_multidevice) {
    // PyTorch assigns numeric names ("0", "1", ...) via a monotonically
    // increasing group_count counter:
    //   - init_process_group()                      → always numeric
    //   - new_group(use_local_synchronization=False) → numeric (default)
    //   - new_group(use_local_synchronization=True)  → hashed name, but
    //     still increments group_count, leaving a gap in numeric names
    //     (e.g. "0", gap at "1", "2" for the next new_group()).
    //
    // In PyTorch 2.x, resolve_process_group throws c10::Error for missing
    // group names instead of returning nullptr (previous behaviour). We catch
    // and continue (not break) so gaps from use_local_synchronization=True
    // don't stop us from finding numeric groups beyond the gap.
    //
    // We collect all numeric groups with an NCCL backend. Auto-resolution
    // is only possible when exactly one is found. If multiple exist (e.g.
    // world group + TP subgroup in a TP+DP setup), we cannot know which
    // group this engine's collectives belong to — the caller must pin
    // explicitly via distributed_context(group, model).
    std::vector<std::string> nccl_groups;
    for (int i = 0; i < 20; ++i) {
      auto candidate = std::to_string(i);
      c10::intrusive_ptr<c10d::ProcessGroup> probe;
      try {
        probe = c10d::resolve_process_group(candidate);
      } catch (const c10::Error&) {
        continue; // gap in numeric names — keep probing
      }
      if (probe != nullptr && probe->getBackendType() == c10d::ProcessGroup::BackendType::NCCL) {
        nccl_groups.push_back(candidate);
      }
    }

    if (nccl_groups.size() == 1) {
      this->group_name = nccl_groups[0];
      LOG_INFO("Auto-resolved distributed group name to '" << this->group_name << "'");
    } else if (nccl_groups.size() > 1) {
      std::string names;
      for (const auto& n : nccl_groups) {
        if (!names.empty())
          names += ", ";
        names += "'" + n + "'";
      }
      LOG_WARNING(
          "This TRT engine requires NCCL but multiple NCCL process groups are registered ("
          << names
          << "). Cannot auto-select a group — NCCL bind deferred. "
             "Use the recommended workflow: "
             "with torch_tensorrt.distributed.distributed_context(group, model) as m: m(inp)");
    } else {
      LOG_WARNING(
          "This TRT engine requires NCCL (requires_native_multidevice=true) but no NCCL process group "
          "was found in the c10d registry. Ensure dist.init_process_group(backend='nccl') "
          "has been called before loading the engine. You can also set the group name "
          "manually via: torch_tensorrt.distributed.distributed_context(group, model)");
    }
  }

  // Soft-return when the process group isn't available yet (e.g. at engine
  // construction time when the caller hasn't called dist.init_process_group()).
  // resolve_process_group throws c10::Error in newer PyTorch when the group
  // doesn't exist (previously returned nullptr) — treat the exception as absent.
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  try {
    pg = c10d::resolve_process_group(this->group_name);
  } catch (const c10::Error&) {
    pg = nullptr;
  }
  if (pg == nullptr) {
    LOG_DEBUG("ProcessGroup '" << this->group_name << "' not yet registered in c10d; NCCL bind deferred.");
    return false;
  }

  this->rank = pg->getRank();
  this->world_size = pg->getSize();

  auto backend = pg->getBackend(c10d::ProcessGroup::BackendType::NCCL);
  TORCHTRT_CHECK(backend != nullptr, "ProcessGroup '" << this->group_name << "' has no NCCL backend");

  auto comm_ptr = get_nccl_comm_ptr(backend.get());
  TORCHTRT_CHECK(
      comm_ptr.has_value(),
      "Unsupported NCCL backend for ProcessGroup '" << this->group_name
                                                    << "': " << c10::demangle(typeid(*backend).name()));

  at::cuda::set_device(this->device_info.id);

  // Soft-return when NCCL hasn't run a collective yet.  The communicator is
  // created lazily by PyTorch on the first collective — callers should ensure
  // at least one collective (e.g. dist.barrier()) has been issued before the
  // first TRT forward pass.
  if (*comm_ptr == 0) {
    LOG_DEBUG(
        "NCCL communicator not yet initialized for device " << this->device_info.id
                                                            << "; NCCL bind deferred until first execute_engine call.");
    return false;
  }

  // Distributed engines must hold a live IExecutionContext at bind time.
  // The ``exec_ctx()`` getter materializes it lazily on first call.
  exec_ctx()->setCommunicator(reinterpret_cast<void*>(*comm_ptr));
  this->nccl_initialized = true;
  LOG_INFO("NCCL comm bound (rank=" << this->rank << ", device=" << this->device_info.id << ")");
  return true;
}

void TRTEngine::release_nccl_comm() {
  if (!this->nccl_initialized) {
    return;
  }
  LOG_INFO("Releasing NCCL communicator from engine '" << this->name << "'");
  torch::cuda::synchronize(device_info.id);
  invalidate_exec_ctx();
  // Eagerly rebuild so the engine returns to a "context-live, no NCCL" state
  // (callers may immediately query the context for shape/dtype info post-release).
  (void)exec_ctx();
  this->nccl_initialized = false;
  LOG_INFO("NCCL communicator released from engine '" << this->name << "'");
}
#endif // ENABLE_TRT_NCCL_COLLECTIVES

bool TRTEngine::is_monolithic_capturable(cudaStream_t stream) const {
  // Probe via the raw backing pointer -- this is a read-only check, we don't
  // want to materialize the context just to ask whether capture is feasible.
  return runtime_cfg.is_monolithic_capturable(has_dynamic_inputs, exec_ctx_.get(), stream);
}

void TRTEngine::disable_rtx_native_cudagraphs() {
#ifdef TRT_MAJOR_RTX
  if (runtime_cfg.settings().cuda_graph_strategy == CudaGraphStrategy::kDISABLED) {
    return;
  }
  LOG_WARNING(
      "Outer CUDA stream capture detected; disabling TensorRT-RTX native CUDA graph strategy on engine "
      << name << " for the remainder of its lifetime.");
  RuntimeSettings new_settings = runtime_cfg.settings();
  new_settings.cuda_graph_strategy = CudaGraphStrategy::kDISABLED;
  (void)runtime_settings(std::move(new_settings));
#endif
}

bool TRTEngine::runtime_settings(RuntimeSettings new_settings) {
  if (!runtime_cfg.settings(std::move(new_settings))) {
    return false;
  }
  // Lazy: drop the live context, but do NOT eagerly recreate. The next user
  // (typically the next ``execute_engine`` call) will lazy-create with the
  // new settings via the ``exec_ctx()`` getter. This collapses the historical
  // "ctor-create-with-defaults + dispatch-recreate-with-settings" pair on the
  // Python ``setup_engine`` cpp branch into a single create.
  invalidate_exec_ctx();
#ifdef ENABLE_TRT_NCCL_COLLECTIVES
  // The communicator was bound onto the IExecutionContext we just dropped, so
  // the next ``execute_engine`` must re-bind via ``bind_nccl_comm()``.
  nccl_initialized = false;
#endif
  return true;
}

nvinfer1::IExecutionContext* TRTEngine::exec_ctx() {
  if (exec_ctx_ == nullptr) {
    recreate_execution_context();
  }
  return exec_ctx_.get();
}

void TRTEngine::invalidate_exec_ctx() noexcept {
  // A captured graph replays this context's kernels and memory, so the graph must not outlive the context.
  reset_captured_graph();
  runtime_states.context_changed = true;
  exec_ctx_.reset();
}

bool TRTEngine::has_exec_ctx() const noexcept {
  return exec_ctx_ != nullptr;
}

void TRTEngine::recreate_execution_context() {
  const auto allocation_strategy = resource_allocation_strategy == ResourceAllocationStrategy::kDynamic
      ? nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED
      : nvinfer1::ExecutionContextAllocationStrategy::kSTATIC;
  exec_ctx_ = runtime_cfg.create_execution_context(cuda_engine.get(), allocation_strategy);
  TORCHTRT_CHECK(exec_ctx_.get() != nullptr, "Unable to (re)create TensorRT execution context");
  // Local configuration can enable profiling before a later context rebuild.
  // The profiler belongs to the engine and must follow its replacement context.
  if (profile_execution && trt_engine_profiler != nullptr) {
    exec_ctx_->setProfiler(trt_engine_profiler.get());
  }
  ++num_execution_contexts_created_;
}

} // namespace runtime
} // namespace core
} // namespace torch_tensorrt
