# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_pkg//:pkg.bzl", "pkg_tar")
load("@rules_pkg//pkg:mappings.bzl", "pkg_files")
load("//toolchains/torch_nccl:defs.bzl", "if_torch_legacy_nccl", "if_torch_nccl", "if_torch_nccl2")

package(default_visibility = ["//visibility:public"])

config_setting(
    name = "driveos",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:linux",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "driveos",
    },
)

config_setting(
    name = "use_torch_whl",
    flag_values = {
        "//toolchains/dep_src:torch": "whl",
    },
)

config_setting(
    name = "rtx_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "rtx",
    },
)

config_setting(
    name = "rtx_sbsa",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:linux",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "rtx",
    },
)

config_setting(
    name = "rtx_win_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:windows",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "rtx",
    },
)

config_setting(
    name = "rtx_win_arm64",
    constraint_values = [
        "@platforms//cpu:arm64",
        "@platforms//os:windows",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "rtx",
    },
)

config_setting(
    name = "sbsa",
    constraint_values = [
        "@platforms//cpu:aarch64",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "default",
    },
)

config_setting(
    name = "jetpack",
    constraint_values = [
        "@platforms//cpu:aarch64",
    ],
    flag_values = {
        "//toolchains/dep_collection:compute_libs": "jetpack",
    },
)

config_setting(
    name = "windows",
    constraint_values = [
        "@platforms//os:windows",
    ],
)

cc_library(
    name = "cudagraph_utils",
    hdrs = ["CUDAGraphUtils.h"],
    deps = select({
        ":jetpack": ["@torch_l4t//:libtorch"],
        ":rtx_win_arm64": ["@libtorch_win_arm64//:libtorch"],
        ":rtx_win_x86_64": ["@libtorch_win//:libtorch"],
        ":use_torch_whl": ["@torch_whl//:libtorch"],
        ":windows": ["@libtorch_win//:libtorch"],
        "//conditions:default": ["@libtorch"],
    }) + select({
        ":jetpack": ["@cuda_l4t//:cudart"],
        ":windows": ["@cuda_win//:cudart"],
        "//conditions:default": ["@cuda//:cudart"],
    }),
)

# runtime_base: TRTEngine + device management + serialization utilities.
# Does NOT include register_jit_hooks.cpp (TorchScript torch::class_ /
# TORCH_LIBRARY registrations), so it can be linked into the static
# ExecuTorch TensorRT backend without causing a duplicate-registration
# crash when libtorchtrt.so is also loaded in the same process.
cc_library(
    name = "tensorrt_binding_names",
    hdrs = [
        "TensorRTBindingNames.h",
    ],
    deps = select({
        ":jetpack": ["@tensorrt_l4t//:nvinfer"],
        ":rtx_sbsa": ["@tensorrt_rtx_sbsa//:nvinfer"],
        ":rtx_win_arm64": ["@tensorrt_rtx_win_arm64//:nvinfer"],
        ":rtx_win_x86_64": ["@tensorrt_rtx_win//:nvinfer"],
        ":rtx_x86_64": ["@tensorrt_rtx//:nvinfer"],
        ":sbsa": ["@tensorrt_sbsa//:nvinfer"],
        ":windows": ["@tensorrt_win//:nvinfer"],
        ":driveos": ["@tensorrt_driveos//:nvinfer"],
        "//conditions:default": ["@tensorrt//:nvinfer"],
    }),
)

cc_library(
    name = "runtime_base",
    srcs = [
        "DeviceList.cpp",
        "Platform.cpp",
        "RTDevice.cpp",
        "RuntimeSettings.cpp",
        "TRTEngine.cpp",
        "TRTEngineProfiler.cpp",
        "TRTRuntimeConfig.cpp",
        "execute_engine.cpp",
        "metadata.cpp",
        "runtime.cpp",
        "runtime_utils.cpp",
    ],
    hdrs = [
        "Platform.h",
        "RTDevice.h",
        "RuntimeSettings.h",
        "TRTEngine.h",
        "TRTEngineProfiler.h",
        "TRTRuntimeConfig.h",
        "TensorRTBindingNames.h",
        "runtime.h",
    ],
    defines = if_torch_nccl(["USE_C10D_NCCL"]) + if_torch_legacy_nccl(["TORCHTRT_HAS_LEGACY_PROCESS_GROUP_NCCL"]) + if_torch_nccl2(["TORCHTRT_HAS_PROCESS_GROUP_NCCL2"]) + select({
        # nvinfer1::IRuntimeConfig (and the matching ICudaEngine::createRuntimeConfig
        # / createExecutionContext(IRuntimeConfig*) overloads) was introduced in
        # TensorRT 10.11. The TensorRT shipped with the Jetpack l4t-r36.4 toolchain
        # (@tensorrt_l4t) predates 10.11 and does not export this type. Every other
        # configuration here (RTX, SBSA, Windows, default x86_64 Linux) is on a
        # TensorRT >= 10.11 bundle, so it gets the macro.
        #
        # Gate every IRuntimeConfig-using site in core/runtime with
        # `#ifdef TRT_HAS_IRUNTIME_CONFIG`; the Jetpack path falls back to the
        # legacy createExecutionContext() no-arg overload.
        ":jetpack": [],
        "//conditions:default": ["TRT_HAS_IRUNTIME_CONFIG"],
    }),
    linkopts = [
        "-lstdc++fs",
    ],
    deps = [
        ":cudagraph_utils",
        ":tensorrt_binding_names",
        "//core/plugins:torch_tensorrt_plugins",
        "//core/util:prelude",
        "//cpp:api_headers",
    ] + if_torch_nccl(["@torch_nccl//:nccl_headers"]) + select({
        ":jetpack": ["@tensorrt_l4t//:nvinfer"],
        ":rtx_sbsa": ["@tensorrt_rtx_sbsa//:nvinfer"],
        ":rtx_win_arm64": ["@tensorrt_rtx_win_arm64//:nvinfer"],
        ":rtx_win_x86_64": ["@tensorrt_rtx_win//:nvinfer"],
        ":rtx_x86_64": ["@tensorrt_rtx//:nvinfer"],
        ":sbsa": ["@tensorrt_sbsa//:nvinfer"],
        ":windows": ["@tensorrt_win//:nvinfer"],
        "//conditions:default": ["@tensorrt//:nvinfer"],
    }) + select({
        ":jetpack": ["@torch_l4t//:libtorch"],
        ":rtx_win_arm64": ["@libtorch_win_arm64//:libtorch"],
        ":rtx_win_x86_64": ["@libtorch_win//:libtorch"],
        ":use_torch_whl": ["@torch_whl//:libtorch"],
        ":windows": ["@libtorch_win//:libtorch"],
        "//conditions:default": ["@libtorch"],
    }),
    alwayslink = True,
)

# runtime: full runtime including TorchScript torch::class_ / TORCH_LIBRARY
# registrations. Used by the main libtorchtrt.so.
cc_library(
    name = "runtime",
    srcs = [
        "register_jit_hooks.cpp",
    ],
    hdrs = [
        "Platform.h",
        "RTDevice.h",
        "RuntimeSettings.h",
        "TRTEngine.h",
        "TRTEngineProfiler.h",
        "TRTRuntimeConfig.h",
        "TensorRTBindingNames.h",
        "runtime.h",
    ],
    deps = [
        ":runtime_base",
    ],
    alwayslink = True,
)

filegroup(
    name = "include_files",
    srcs = [
        "Platform.h",
        "RTDevice.h",
        "RuntimeSettings.h",
        "TRTEngine.h",
        "TRTEngineProfiler.h",
        "TRTRuntimeConfig.h",
        "TensorRTBindingNames.h",
        "runtime.h",
    ],
    visibility = ["//visibility:public"],
)

pkg_tar(
    name = "include",
    srcs = [":include_files"],
    package_dir = "core/runtime/",
)

pkg_files(
    name = "include_pkg_files",
    srcs = [":include_files"],
    prefix = "include/torch_tensorrt/core/runtime/",
    visibility = ["//visibility:public"],
)

pkg_files(
    name = "binding_names_include_pkg_files",
    srcs = ["TensorRTBindingNames.h"],
    prefix = "include/torch_tensorrt/core/runtime/",
    visibility = ["//visibility:public"],
)
