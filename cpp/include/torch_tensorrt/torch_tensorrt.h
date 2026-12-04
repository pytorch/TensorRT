/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

/**
 * @file torch_tensorrt.h
 * @brief Build information and CUDA device selection for the native runtime.
 */

#include <string>
#include "torch_tensorrt/logging.h"
#include "torch_tensorrt/macros.h"

namespace torch_tensorrt {

/**
 * @brief Get the Torch-TensorRT, TensorRT, CUDA, and LibTorch build versions.
 * @return A multiline description of the versions used to build the library.
 */
TORCHTRT_API std::string get_build_info();

/** @brief Print get_build_info() to standard output followed by a newline. */
TORCHTRT_API void dump_build_info();

/**
 * @brief Select the active CUDA device for subsequent operations on this thread.
 * @param gpu_id CUDA device ordinal passed to cudaSetDevice().
 * @throws torch_tensorrt::Error If CUDA cannot select the requested device.
 */
TORCHTRT_API void set_device(int gpu_id);

} // namespace torch_tensorrt
