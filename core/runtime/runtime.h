/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once
/** @file runtime.h
 * @brief Native runtime execution, CUDA graph, and device controls.
 */
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include "ATen/core/function_schema.h"
#include "NvInfer.h"
#include "core/runtime/Platform.h"
#include "core/runtime/RTDevice.h"
#include "core/runtime/TRTEngine.h"
#include "core/util/prelude.h"
#include "torch/custom_class.h"

namespace torch_tensorrt {
namespace core {
namespace runtime {

using EngineID = int64_t;
const std::string ABI_VERSION = "10";
extern bool MULTI_DEVICE_SAFE_MODE;
// AliasKind, AliasedIOSpec, and the alias_kind_(to|from)_string helpers are
// declared in core/runtime/TRTEngine.h since runtime.h includes that header.

/** @brief Process-wide CUDA graph execution mode for the native runtime. */
typedef enum {
  /// Execute without CUDA graph capture.
  STANDARD = 0,
  /// Capture individual TensorRT subgraphs.
  SUBGRAPH_CUDAGRAPHS,
  /// Use whole-graph capture managed by the calling runtime wrapper.
  WHOLE_GRAPH_CUDAGRAPHS,
} CudaGraphsMode;

extern CudaGraphsMode CUDAGRAPHS_MODE;

// Process-wide profiling configuration. Unlike the per-engine TorchBind methods,
// this state is reachable when engines are owned by an opaque AOTInductor package.
// Engines compare ``generation`` before execution or a local profiling change
// and apply a newer snapshot, so changing the setting works both before and
// after package loading without maintaining a global registry of engine pointers.
// Every global setter publishes a snapshot for all native-runtime engines, not
// just AOTI engines. A pending snapshot overwrites per-engine profiling settings
// at the next execution or local setter. Local setters synchronize first, then
// apply the requested change, which persists until the next global update.
struct GlobalProfilingConfig {
  bool enabled;
  std::string profile_format;
  std::string profile_path_prefix;
  uint64_t generation;
};

GlobalProfilingConfig get_global_profiling_config();

uint64_t get_global_profiling_generation() noexcept;

bool get_profile_execution();

void set_profile_execution(bool enabled);

std::string get_profile_format();

void set_profile_format(const std::string& profile_format);

std::string get_profile_path_prefix();

void set_profile_path_prefix(const std::string& profile_path_prefix);

typedef enum {
  ABI_TARGET_IDX = 0,
  NAME_IDX,
  DEVICE_IDX,
  ENGINE_IDX,
  INPUT_BINDING_NAMES_IDX,
  OUTPUT_BINDING_NAMES_IDX,
  HW_COMPATIBLE_IDX,
  SERIALIZED_METADATA_IDX,
  TARGET_PLATFORM_IDX,
  REQUIRES_OUTPUT_ALLOCATOR_IDX,
  RESOURCE_ALLOCATION_STRATEGY_IDX,
  REQUIRES_NATIVE_MULTIDEVICE_IDX,
  ALIASED_IO_IDX,
  SERIALIZATION_LEN, // NEVER USED FOR DATA, USED TO DETERMINE LENGTH OF SERIALIZED INFO
} SerializedInfoIndex;

inline constexpr std::array<const char*, SERIALIZATION_LEN> kSerializedInfoIndexNames = {{
    "ABI_TARGET_IDX",
    "NAME_IDX",
    "DEVICE_IDX",
    "ENGINE_IDX",
    "INPUT_BINDING_NAMES_IDX",
    "OUTPUT_BINDING_NAMES_IDX",
    "HW_COMPATIBLE_IDX",
    "SERIALIZED_METADATA_IDX",
    "TARGET_PLATFORM_IDX",
    "REQUIRES_OUTPUT_ALLOCATOR_IDX",
    "RESOURCE_ALLOCATION_STRATEGY_IDX",
    "REQUIRES_NATIVE_MULTIDEVICE_IDX",
}};
// For adding new serialized info indices, update above and update /dynamo/runtime/_serialized_engine_layout.py

std::string base64_encode(const std::string& in);
std::string base64_decode(const std::string& in);
std::string serialize_bindings(const std::vector<std::string>& bindings);

// Encode/decode the aliased_io map. Records are separated by BINDING_DELIM
// ('%') and each record is "output_name@input_name@kind" (the '@' avoids
// collision with TRT binding names which are alphanumeric + underscore).
std::string serialize_aliased_io(const std::unordered_map<std::string, AliasedIOSpec>& aliased_io);
std::unordered_map<std::string, AliasedIOSpec> deserialize_aliased_io(const std::string& s);

c10::optional<RTDevice> get_most_compatible_device(
    const RTDevice& target_device,
    const RTDevice& curr_device = RTDevice(),
    bool hardware_compatible = false);
std::vector<RTDevice> find_compatible_devices(const RTDevice& target_device, bool hardware_compatible);

/**
 * @brief Execute a deserialized TensorRT engine on CUDA tensors.
 * @param inputs Tensors in the engine's input binding order.
 * @param compiled_engine Engine and execution state to use.
 * @return Output tensors in the engine's output binding order.
 */
std::vector<at::Tensor> execute_engine(std::vector<at::Tensor> inputs, c10::intrusive_ptr<TRTEngine> compiled_engine);

void multi_gpu_device_check();

/** @brief Return whether device compatibility checks and switching are enabled. */
bool get_multi_device_safe_mode();

/**
 * @brief Enable or disable process-wide device compatibility checks and switching.
 * @param multi_device_safe_mode Whether to check devices before native execution.
 * @note Configure this before concurrent inference; access is not synchronized.
 */
void set_multi_device_safe_mode(bool multi_device_safe_mode);

/** @brief Return the process-wide native runtime CUDA graph mode. */
CudaGraphsMode get_cudagraphs_mode();

/**
 * @brief Set the process-wide native runtime CUDA graph mode.
 * @param cudagraphs_mode Execution mode for subsequent native runtime calls.
 * @note Configure this before concurrent inference; access is not synchronized.
 */
void set_cudagraphs_mode(CudaGraphsMode cudagraphs_mode);

class DeviceList {
  using DeviceMap = std::unordered_map<int, RTDevice>;
  DeviceMap device_list;

 public:
  // Scans and updates the list of available CUDA devices
  DeviceList();

 public:
  void insert(int device_id, RTDevice cuda_device);
  RTDevice find(int device_id);
  DeviceMap get_devices();
  std::string dump_list();
};

DeviceList get_available_device_list();
const std::unordered_map<std::string, std::string>& get_dla_supported_SMs();

/**
 * @brief Select a CUDA device on the calling thread.
 * @param cuda_device Runtime device whose CUDA ordinal will be selected.
 * @throws torch_tensorrt::Error If CUDA device selection fails.
 */
void set_rt_device(RTDevice& cuda_device);
/**
 * @brief Describe the active CUDA GPU on this thread; DLA is not reported.
 * @return The current GPU's ordinal, compute capability, and name.
 * @throws torch_tensorrt::Error If CUDA device discovery fails.
 */
RTDevice get_current_device();

} // namespace runtime
} // namespace core
} // namespace torch_tensorrt
