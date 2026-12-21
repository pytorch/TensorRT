# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

set(lib_name "core_plugins")
add_library(${lib_name} OBJECT)

target_sources(${lib_name}
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/impl/compiled_kernel_plugin.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/impl/interpolate_plugin.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/impl/normalize_plugin.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/impl/scatter_add_plugin.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/register_plugins.cpp"
    PUBLIC  "$<BUILD_INTERFACE:$<TARGET_OBJECTS:core_util>>"
)

set(HEADER_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/plugins.h"
)

target_include_directories(${lib_name}
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>"
)

# The plugins pull in <ATen/cuda/CUDAEvent.h> / torch/torch.h, whose structs use
# alignas(c10::hardware_destructive_interference_size). GCC 12+ flags that
# ABI-sensitive constant via -Winterference-size (fatal under -Werror). Silence
# it on GCC only: Clang has no such warning and, under -Werror, rejects the
# unknown option (-Wunknown-warning-option); MSVC has no such warning either.
target_compile_options(${lib_name}
    PRIVATE
        $<$<CXX_COMPILER_ID:GNU>:-Wno-interference-size>
)

target_link_libraries(${lib_name}
    PUBLIC
        TensorRT::nvinfer
        TensorRT::nvinfer_plugin
        torch
        core_util
    PRIVATE
        Threads::Threads
)

# Install headers
install(FILES ${HEADER_FILES} DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/torch_tensorrt/core/plugins/")
install(
    FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/impl/compiled_kernel_plugin.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/impl/interpolate_plugin.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/impl/normalize_plugin.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/impl/scatter_add_plugin.h"
    DESTINATION
        "${CMAKE_INSTALL_INCLUDEDIR}/torch_tensorrt/core/plugins/impl"
)
