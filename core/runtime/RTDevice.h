/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once
/** @file RTDevice.h
 * @brief Native runtime device description using TensorRT device types.
 */
#include <string>
#include "NvInfer.h"

namespace torch_tensorrt {
namespace core {
namespace runtime {

const std::string DEVICE_INFO_DELIM = "%";

/** @brief CUDA device identity and compute capability for engine deployment. */
struct RTDevice {
  int64_t id; ///< CUDA device ordinal.
  int64_t major; ///< CUDA compute capability major version.
  int64_t minor; ///< CUDA compute capability minor version.
  /// TensorRT GPU or DLA device type.
  nvinfer1::DeviceType device_type;
  /// CUDA device name.
  std::string device_name;

  /** @brief Create an unspecified GPU device with ordinal and capability -1. */
  RTDevice();
  /**
   * @brief Query CUDA for the selected device's properties.
   * @param gpu_id CUDA device ordinal.
   * @param device_type TensorRT GPU or DLA device type.
   */
  RTDevice(int64_t gpu_id, nvinfer1::DeviceType device_type);
  /** @brief Restore a device description produced by serialize(). */
  RTDevice(std::string serialized_device_info);
  ~RTDevice() = default;
  RTDevice(const RTDevice& other) = default;
  RTDevice& operator=(const RTDevice& other);
  /** @brief Serialize ordinal, compute capability, device type, and name. */
  std::string serialize();
  /** @brief Return the compute capability as a major.minor string. */
  std::string getSMCapability() const;
  friend std::ostream& operator<<(std::ostream& os, const RTDevice& device);
};

} // namespace runtime
} // namespace core
} // namespace torch_tensorrt
