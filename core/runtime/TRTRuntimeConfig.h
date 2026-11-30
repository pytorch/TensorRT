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
#include "core/runtime/RuntimeSettings.h"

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

#ifdef TRT_HAS_IRUNTIME_CONFIG
  // Lazy-constructed live config. `nullptr` until first `ensure_initialized`.
  std::shared_ptr<nvinfer1::IRuntimeConfig> config;
#endif

 private:
  RuntimeSettings settings_;
};

std::ostream& operator<<(std::ostream& os, const TRTRuntimeConfig& cfg);

} // namespace runtime
} // namespace core
} // namespace torch_tensorrt
