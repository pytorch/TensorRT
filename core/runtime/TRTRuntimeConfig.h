/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <cuda_runtime.h>
#include <memory>
#include <ostream>
#include <string>
#include <utility>

#include "NvInfer.h"
#include "NvInferVersion.h"
#include "core/runtime/RuntimeSettings.h"

// nvinfer1::IRuntimeConfig, with ICudaEngine::createRuntimeConfig() and
// createExecutionContext(IRuntimeConfig*), is in TensorRT 10.11 and later and in
// TensorRT-RTX since 1.0. Decide from TensorRT's own version macros, so that all
// code built against the same TensorRT agrees, whether built by Bazel or not.
// TensorRT-RTX defines NV_TENSORRT_MAJOR as TRT_MAJOR_RTX, so test it first.
// Test with `#if TORCHTRT_HAS_IRUNTIME_CONFIG()`: where this header is missing,
// that fails to compile instead of reading as false, as `#ifdef` would.
#if defined(TRT_MAJOR_RTX)
#define TORCHTRT_HAS_IRUNTIME_CONFIG() 1
#elif NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 11)
#define TORCHTRT_HAS_IRUNTIME_CONFIG() 1
#else
#define TORCHTRT_HAS_IRUNTIME_CONFIG() 0
#endif

#if !TORCHTRT_HAS_IRUNTIME_CONFIG()
// Declared only where TensorRT lacks it, so that a later TensorRT may redefine
// it (as an alias, say) without conflicting. See TRTRuntimeConfig::config.
namespace nvinfer1 {
class IRuntimeConfig;
} // namespace nvinfer1
#endif

namespace torch_tensorrt {
namespace core {
namespace runtime {

/** @brief Manage the TensorRT runtime configuration derived from RuntimeSettings. */
struct TRTRuntimeConfig {
  TRTRuntimeConfig() = default;
  explicit TRTRuntimeConfig(RuntimeSettings settings) : settings_(std::move(settings)) {}

  /** @brief Return the canonical per-engine runtime settings. */
  [[nodiscard]] RuntimeSettings const& settings() const noexcept {
    return settings_;
  }

  /**
   * @brief Update settings and invalidate the live TensorRT runtime configuration.
   * @return True if settings changed; false if no rebuild is needed.
   */
  [[nodiscard]] bool settings(RuntimeSettings new_settings);

  /**
   * @brief Build the TensorRT runtime configuration from the current settings.
   * @param cuda_engine Engine whose runtime configuration will be created.
   * @details Reuses the configuration if the settings have not changed.
   */
  void ensure_initialized(nvinfer1::ICudaEngine* cuda_engine);

  /** @brief Force the next ensure_initialized() call to rebuild from scratch. */
  void reset();

  /** @brief Create an execution context using the current runtime configuration. */
  [[nodiscard]] std::shared_ptr<nvinfer1::IExecutionContext> create_execution_context(
      nvinfer1::ICudaEngine* cuda_engine,
      nvinfer1::ExecutionContextAllocationStrategy allocation_strategy);

  /**
   * @brief Return whether TensorRT-RTX owns CUDA graph capture and replay.
   * @details When true, callers should bypass their own capture around enqueueV3.
   * Always false on builds without TensorRT-RTX.
   */
  [[nodiscard]] bool uses_internal_capture(bool cudagraphs_enabled) const noexcept;

  /**
   * @brief Return whether the context can be included in an outer whole-graph capture.
   * @details Always true on builds without TensorRT-RTX.
   * @throws torch_tensorrt::Error If TensorRT-RTX is given a null execution context.
   */
  [[nodiscard]] bool is_monolithic_capturable(
      bool has_dynamic_inputs,
      nvinfer1::IExecutionContext* exec_ctx,
      cudaStream_t stream) const;

  // Lazy-constructed live config. `nullptr` until first `ensure_initialized`,
  // and always when TORCHTRT_HAS_IRUNTIME_CONFIG() is 0. Declared in every
  // build, so that TRTEngine's layout does not depend on it (see TRTEngine.h).
  std::shared_ptr<nvinfer1::IRuntimeConfig> config;

 private:
  RuntimeSettings settings_;
};

std::ostream& operator<<(std::ostream& os, const TRTRuntimeConfig& cfg);

} // namespace runtime
} // namespace core
} // namespace torch_tensorrt
