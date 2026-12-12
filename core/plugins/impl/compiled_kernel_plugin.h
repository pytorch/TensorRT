/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once
#include "NvInferRuntime.h"

namespace torch_tensorrt {
namespace core {
namespace plugins {
namespace impl {

/**
 * @brief The creator of the "CompiledKernel" plugin (version "1", namespace "torch_tensorrt").
 *
 * The plugin launches a precompiled CUDA kernel, serialized as PTX, on TensorRT's stream. Its fields
 * also carry the kernel's launch: block size, dynamic shared memory, and integer expressions of the
 * input shapes for the output shapes, the grid and the kernel's int32 arguments. Unlike TensorRT's AOT
 * plugin launch, it opts the kernel in to more than CUDA's default 48 KiB of dynamic shared memory.
 * It depends only on TensorRT and the CUDA runtime, so a process without PyTorch can run it.
 *
 * Engines store the fields, and torch_tensorrt.kernels._native writes them, so they are a serialized format. KernelSpec
 * in compiled_kernel_plugin.cpp lists them. Changing a field's name, type or meaning, how expressions are encoded, or
 * the order of the kernel's arguments needs a new plugin version, in kPLUGIN_VERSION and in _native.PLUGIN_VERSION.
 *
 * @return The creator, or nullptr when built against a CUDA runtime older than 12.8, which lacks the
 *         library API the plugin loads kernels with.
 */
nvinfer1::IPluginCreatorV3One* getCompiledKernelPluginCreator() noexcept;

/**
 * @brief Registers getCompiledKernelPluginCreator() in TensorRT's plugin registry.
 *
 * Does nothing if a creator of the same name, version and namespace is already registered, as it is
 * when another library of the process registered its own copy first.
 *
 * @return Whether the registry has the creator. Also true when this build has no plugin to register
 *         (CUDA runtime older than 12.8).
 */
bool registerCompiledKernelPlugin() noexcept;

} // namespace impl
} // namespace plugins
} // namespace core
} // namespace torch_tensorrt
