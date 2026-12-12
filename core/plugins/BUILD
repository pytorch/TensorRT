# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_pkg//:pkg.bzl", "pkg_tar")
load("@rules_pkg//pkg:mappings.bzl", "pkg_files")

package(default_visibility = ["//visibility:public"])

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
    name = "torch_tensorrt_plugins",
    srcs = select({
        ":jetpack": [
            "impl/interpolate_plugin.cpp",
            "impl/normalize_plugin.cpp",
            "register_plugins.cpp",
        ],
        ":rtx_sbsa": [],
        ":rtx_win_arm64": [],
        ":rtx_win_x86_64": [],
        ":rtx_x86_64": [],
        "//conditions:default": [
            "impl/interpolate_plugin.cpp",
            "impl/normalize_plugin.cpp",
            "impl/scatter_add_plugin.cpp",
            "register_plugins.cpp",
        ],
    }),
    hdrs = select({
        ":jetpack": [
            "impl/interpolate_plugin.h",
            "impl/normalize_plugin.h",
            "plugins.h",
        ],
        ":rtx_sbsa": [],
        ":rtx_win_arm64": [],
        ":rtx_win_x86_64": [],
        ":rtx_x86_64": [],
        "//conditions:default": [
            "impl/interpolate_plugin.h",
            "impl/normalize_plugin.h",
            "impl/scatter_add_plugin.h",
            "plugins.h",
        ],
    }),
    copts = [
        "-pthread",
    ] + select({
        # The plugins pull in <ATen/cuda/CUDAEvent.h> / torch/torch.h, whose
        # structs use alignas(c10::hardware_destructive_interference_size).
        # GCC 12+ flags that ABI-sensitive constant via -Winterference-size
        # (fatal under -Werror), so silence it on GCC/Clang. Do NOT pass it to
        # MSVC: cl.exe reads -Wno-interference-size as /W<arg> and fails with
        # "D8021: invalid numeric argument".
        ":windows": [],
        "//conditions:default": ["-Wno-interference-size"],
    }),
    linkopts = [
        "-lpthread",
    ],
    deps = [
        "//core/util:prelude",
    ] + select({
        ":jetpack": [
            ":compiled_kernel_plugin",
            "@tensorrt_l4t//:nvinfer",
            "@tensorrt_l4t//:nvinferplugin",
        ],
        ":rtx_sbsa": [],
        ":rtx_win_arm64": [],
        ":rtx_win_x86_64": [],
        ":rtx_x86_64": [],
        ":sbsa": [
            ":compiled_kernel_plugin",
            "@tensorrt_sbsa//:nvinfer",
            "@tensorrt_sbsa//:nvinferplugin",
        ],
        ":windows": [
            ":compiled_kernel_plugin",
            "@tensorrt_win//:nvinfer",
            "@tensorrt_win//:nvinferplugin",
        ],
        "//conditions:default": [
            ":compiled_kernel_plugin",
            "@tensorrt//:nvinfer",
            "@tensorrt//:nvinferplugin",
        ],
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

# Depends on TensorRT and the CUDA runtime only, so that the ExecuTorch delegate, which runs without
# PyTorch, can register the same plugin.
cc_library(
    name = "compiled_kernel_plugin",
    srcs = select({
        ":rtx_sbsa": [],
        ":rtx_win_arm64": [],
        ":rtx_win_x86_64": [],
        ":rtx_x86_64": [],
        "//conditions:default": ["impl/compiled_kernel_plugin.cpp"],
    }),
    hdrs = select({
        ":rtx_sbsa": [],
        ":rtx_win_arm64": [],
        ":rtx_win_x86_64": [],
        ":rtx_x86_64": [],
        "//conditions:default": ["impl/compiled_kernel_plugin.h"],
    }),
    deps = select({
        ":jetpack": [
            "@cuda_l4t//:cudart",
            "@tensorrt_l4t//:nvinfer",
        ],
        ":rtx_sbsa": [],
        ":rtx_win_arm64": [],
        ":rtx_win_x86_64": [],
        ":rtx_x86_64": [],
        ":sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        ":windows": [
            "@cuda_win//:cudart",
            "@tensorrt_win//:nvinfer",
        ],
        "//conditions:default": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
    }),
)

# For the ExecuTorch delegate's CMake build.
filegroup(
    name = "compiled_kernel_plugin_sources",
    srcs = [
        "impl/compiled_kernel_plugin.cpp",
        "impl/compiled_kernel_plugin.h",
    ],
)

filegroup(
    name = "include_files",
    srcs = ["plugins.h"],
    visibility = ["//visibility:public"],
)

pkg_tar(
    name = "include",
    srcs = [":include_files"],
    package_dir = "core/plugins/",
)

filegroup(
    name = "impl_include_files",
    srcs = [
        "impl/compiled_kernel_plugin.h",
        "impl/interpolate_plugin.h",
        "impl/normalize_plugin.h",
        "impl/scatter_add_plugin.h",
    ],
    visibility = ["//visibility:public"],
)

pkg_files(
    name = "impl_include_pkg_files",
    srcs = [":impl_include_files"],
    prefix = "include/torch_tensorrt/core/plugins/impl",
    visibility = ["//visibility:public"],
)

pkg_tar(
    name = "impl_include",
    srcs = [":impl_include_files"],
    package_dir = "core/plugins/impl",
)
