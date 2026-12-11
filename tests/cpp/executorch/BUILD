# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

load("@rules_cc//cc:defs.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

test_suite(
    name = "executorch_backend_tests",
    tests = [
        ":test_binding_types",
        ":test_caller_stream",
        ":test_execution_graph",
        ":test_executorch_binding_names",
        ":test_executorch_blob_header",
        ":test_executorch_weight_streaming_budget",
        ":test_optimization_profile_backend",
        ":test_optimization_profile_selection",
        ":test_shared_engines",
        ":test_shared_scratch_backend",
        ":test_shared_scratch_pool",
        ":test_unaligned_io",
    ],
)

cc_test(
    name = "test_binding_types",
    srcs = [
        "test_binding_types.cpp",
        "test_engine_family.h",
    ],
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_backend",
        "//cpp:tensorrt_executorch_engine_handle_test_access",
        "@executorch//:executorch_core",
        "@executorch//:executorch_headers",
        "@googletest//:gtest_main",
    ] + select({
        "//cpp:linux_x86_64": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
        "//cpp:rtx_sbsa": [
            "@cuda//:cudart",
            "@tensorrt_rtx_sbsa//:nvinfer",
        ],
        "//cpp:rtx_x86_64": [
            "@cuda//:cudart",
            "@tensorrt_rtx//:nvinfer",
        ],
        "//cpp:sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "test_caller_stream",
    srcs = ["test_caller_stream.cpp"],
    deps = [
        "@executorch//:extension_cuda",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "test_executorch_binding_names",
    srcs = ["test_executorch_binding_names.cpp"],
    deps = [
        "//core/runtime:tensorrt_binding_names",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "test_executorch_blob_header",
    srcs = ["test_executorch_blob_header.cpp"],
    deps = [
        "//cpp:tensorrt_executorch_blob_header",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "test_executorch_weight_streaming_budget",
    srcs = ["test_executorch_weight_streaming_budget.cpp"],
    deps = [
        "//cpp:tensorrt_executorch_weight_streaming_budget",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "test_execution_graph",
    timeout = "long",
    srcs = [
        "execution_graph_cuda_wrappers.cpp",
        "execution_graph_cuda_wrappers.h",
        "test_engine_family.h",
        "test_execution_graph.cpp",
    ],
    # Route CUDA calls through test wrappers to count calls and inject failures.
    linkopts = [
        "-Wl,--wrap=cudaMalloc",
        "-Wl,--wrap=cudaFree",
        "-Wl,--wrap=cudaFreeAsync",
        "-Wl,--wrap=cudaMemcpyAsync",
        "-Wl,--wrap=cudaStreamBeginCapture",
        "-Wl,--wrap=cudaStreamEndCapture",
        "-Wl,--wrap=cudaGraphLaunch",
        "-Wl,--wrap=cudaDeviceGetAttribute",
        "-Wl,--wrap=cudaStreamSynchronize",
        "-Wl,--wrap=cudaStreamDestroy",
        "-Wl,--wrap=cudaGraphExecDestroy",
        "-Wl,--wrap=cudaGetDriverEntryPointByVersion",
        "-Wl,--wrap=cudaEventRecord",
        "-Wl,--wrap=cudaEventCreateWithFlags",
        "-Wl,--wrap=cudaStreamWaitEvent",
    ],
    linkstatic = True,
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_backend",
        "//cpp:tensorrt_executorch_engine_handle_test_access",
        "//cpp:tensorrt_executorch_shared_scratch_pool",
        "//cpp:tensorrt_executorch_shared_scratch_pool_test_hooks",
        "@executorch//:executorch_core",
        "@executorch//:executorch_headers",
        "@executorch//:extension_cuda",
        "@googletest//:gtest_main",
    ] + select({
        "//cpp:linux_x86_64": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
        "//cpp:rtx_sbsa": [
            "@cuda//:cudart",
            "@tensorrt_rtx_sbsa//:nvinfer",
        ],
        "//cpp:rtx_x86_64": [
            "@cuda//:cudart",
            "@tensorrt_rtx//:nvinfer",
        ],
        "//cpp:sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "test_optimization_profile_backend",
    srcs = [
        "test_engine_family.h",
        "test_optimization_profile_backend.cpp",
    ],
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_backend",
        "//cpp:tensorrt_executorch_engine_handle_test_access",
        "@executorch//:executorch_core",
        "@executorch//:executorch_headers",
        "@executorch//:extension_cuda",
        "@googletest//:gtest_main",
    ] + select({
        "//cpp:linux_x86_64": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
        "//cpp:rtx_sbsa": [
            "@cuda//:cudart",
            "@tensorrt_rtx_sbsa//:nvinfer",
        ],
        "//cpp:rtx_x86_64": [
            "@cuda//:cudart",
            "@tensorrt_rtx//:nvinfer",
        ],
        "//cpp:sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        "//conditions:default": [],
    }),
)

# Asserts against the profile-selection policy only, so unlike the runtime tests
# it needs neither a GPU nor a TensorRT engine. It does need TensorRT headers,
# hence the same platform gate the backend carries.
cc_test(
    name = "test_optimization_profile_selection",
    srcs = ["test_optimization_profile_selection.cpp"],
    # Turns an out-of-bounds read in the policy into an abort instead of a pass.
    copts = ["-D_GLIBCXX_ASSERTIONS"],
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_optimization_profile_selection",
        "@googletest//:gtest_main",
    ],
)

# The long timeout is what makes the fork case's per-child deadline mean anything:
# it reaps 24 children at 30 s each, so the path where they wedge budgets 720 s
# against Bazel's 300 s default for a target that names neither size nor timeout.
# Two source files because one of them is how the target sees that scratch_pool()
# is one registry across translation units; see the second file's comment.
cc_test(
    name = "test_shared_scratch_pool",
    timeout = "long",
    srcs = [
        "test_shared_scratch_pool.cpp",
        "test_shared_scratch_pool_other_tu.cpp",
    ],
    deps = [
        "//cpp:tensorrt_executorch_shared_scratch_pool",
        "//cpp:tensorrt_executorch_shared_scratch_pool_reset",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "test_shared_engines",
    srcs = [
        "test_engine_family.h",
        "test_shared_engines.cpp",
    ],
    linkopts = ["-Wl,--wrap=cudaMemGetInfo"],
    # The wrapper needs the backend's CUDA reference at this executable's link.
    linkstatic = True,
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_backend",
        "//cpp:tensorrt_executorch_engine_handle_test_access",
        "//cpp:tensorrt_executorch_shared_engine_key",
        "//cpp:tensorrt_executorch_shared_engine_test_hooks",
        "@executorch//:executorch_core",
        "@executorch//:executorch_headers",
        "@executorch//:extension_cuda",
        "@googletest//:gtest_main",
    ] + select({
        "//cpp:linux_x86_64": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
        "//cpp:rtx_sbsa": [
            "@cuda//:cudart",
            "@tensorrt_rtx_sbsa//:nvinfer",
        ],
        "//cpp:rtx_x86_64": [
            "@cuda//:cudart",
            "@tensorrt_rtx//:nvinfer",
        ],
        "//cpp:sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        "//conditions:default": [],
    }),
)

# exclusive because the memory comparison reads device-wide free memory, which
# any other GPU target running at the same time would move.
cc_test(
    name = "test_shared_scratch_backend",
    timeout = "long",
    srcs = [
        "test_engine_family.h",
        "test_shared_scratch_backend.cpp",
    ],
    # Injects allocation failures without taking real device memory.
    linkopts = ["-Wl,--wrap=cudaMalloc"],
    # The wrapper needs the backend's CUDA reference at this executable's link.
    linkstatic = True,
    tags = ["exclusive"],
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_backend",
        "//cpp:tensorrt_executorch_blob_header",
        "//cpp:tensorrt_executorch_engine_handle_test_access",
        "//cpp:tensorrt_executorch_pooled_scratch_install",
        "//cpp:tensorrt_executorch_shared_scratch_pool",
        "//cpp:tensorrt_executorch_shared_scratch_pool_test_hooks",
        "@executorch//:executorch_core",
        "@executorch//:executorch_headers",
        "@executorch//:extension_cuda",
        "@googletest//:gtest_main",
    ] + select({
        "//cpp:linux_x86_64": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
        "//cpp:rtx_sbsa": [
            "@cuda//:cudart",
            "@tensorrt_rtx_sbsa//:nvinfer",
        ],
        "//cpp:rtx_x86_64": [
            "@cuda//:cudart",
            "@tensorrt_rtx//:nvinfer",
        ],
        "//cpp:sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        "//conditions:default": [],
    }),
)

# Its own target because the failure it guards against is a device fault, which leaves
# the CUDA context unusable for every later case in the same process.
cc_test(
    name = "test_unaligned_io",
    srcs = [
        "test_engine_family.h",
        "test_unaligned_io.cpp",
    ],
    # Counts the 2-D copies that reorder an input.
    linkopts = ["-Wl,--wrap=cudaMemcpy2DAsync"],
    # The wrapper needs the backend's CUDA reference at this executable's link.
    linkstatic = True,
    target_compatible_with = select({
        "//cpp:linux_x86_64": [],
        "//cpp:rtx_sbsa": [],
        "//cpp:rtx_x86_64": [],
        "//cpp:sbsa": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//cpp:tensorrt_executorch_backend",
        "//cpp:tensorrt_executorch_engine_handle_test_access",
        "@executorch//:executorch_core",
        "@executorch//:executorch_headers",
        "@googletest//:gtest_main",
    ] + select({
        "//cpp:linux_x86_64": [
            "@cuda//:cudart",
            "@tensorrt//:nvinfer",
        ],
        "//cpp:rtx_sbsa": [
            "@cuda//:cudart",
            "@tensorrt_rtx_sbsa//:nvinfer",
        ],
        "//cpp:rtx_x86_64": [
            "@cuda//:cudart",
            "@tensorrt_rtx//:nvinfer",
        ],
        "//cpp:sbsa": [
            "@cuda//:cudart",
            "@tensorrt_sbsa//:nvinfer",
        ],
        "//conditions:default": [],
    }),
)
