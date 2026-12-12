# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.19)
project(torch_tensorrt_executorch LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

foreach(_torchtrt_cmake_module_dir IN ITEMS
    "${CMAKE_CURRENT_LIST_DIR}/cmake/Modules"
    "${CMAKE_CURRENT_LIST_DIR}/../../../../cmake/Modules"
)
    if(EXISTS "${_torchtrt_cmake_module_dir}")
        list(APPEND CMAKE_MODULE_PATH "${_torchtrt_cmake_module_dir}")
    endif()
endforeach()

option(TORCH_TENSORRT_EXECUTORCH_USE_RTX "Build the TensorRT-RTX ExecuTorch delegate" OFF)
if(TORCH_TENSORRT_EXECUTORCH_USE_RTX)
    find_package(TensorRTRTX 1.7 REQUIRED)
    set(_torchtrt_engine_libraries TensorRTRTX::runtime)
else()
    find_package(TensorRT REQUIRED)
    set(_torchtrt_engine_libraries TensorRT::nvinfer TensorRT::nvinfer_plugin)
endif()
if(NOT TORCH_TENSORRT_EXECUTORCH_USE_RTX AND NOT TARGET TensorRT::nvinfer_plugin)
    message(FATAL_ERROR
        "Torch-TensorRT's ExecuTorch backend requires TensorRT's plugin library "
        "(nvinfer_plugin), which was not found. Set TensorRT_ROOT to a TensorRT "
        "installation that includes it, or TensorRT_nvinfer_plugin_LIBRARY to the library.")
endif()
find_package(CUDAToolkit 12.5 REQUIRED)
find_package(Threads REQUIRED)

set(_executorch_backend_tensorrt_sources
    "${CMAKE_CURRENT_LIST_DIR}/ExecutionGraph.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/PooledScratchInstall.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/TensorRTBackend.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/TensorRTBlobHeader.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/WeightStreamingBudget.cpp"
)

add_library(executorch_trt_backend STATIC ${_executorch_backend_tensorrt_sources})
set_target_properties(executorch_trt_backend
    PROPERTIES
        OUTPUT_NAME "executorch_trt_backend"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

target_include_directories(executorch_trt_backend
    PUBLIC
        "${CMAKE_CURRENT_LIST_DIR}/../../../include"
    PRIVATE
        # SharedScratchPool.h and PooledScratchInstall.h are implementation
        # details, so they sit beside the sources instead of in the installed
        # include tree. This directory is
        # .../torch_tensorrt/executorch in both the repository and the released
        # package, so two levels up is the root its #include path is relative to.
        "${CMAKE_CURRENT_LIST_DIR}/../.."
)

get_filename_component(_torchtrt_repo_root "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
if(EXISTS "${_torchtrt_repo_root}/core/runtime/TensorRTBindingNames.h")
    target_include_directories(executorch_trt_backend
        PUBLIC
            "${_torchtrt_repo_root}"
    )
endif()

# The CompiledKernel plugin is at core/plugins/impl in the repository, and the released package ships
# it at the same path below src/, which is on the include path above in both layouts.
# TensorRT-RTX builds do not register it, as TensorRTBackend.cpp shows.
if(NOT TORCH_TENSORRT_EXECUTORCH_USE_RTX)
    set(_compiled_kernel_plugin "${CMAKE_CURRENT_LIST_DIR}/../../core/plugins/impl/compiled_kernel_plugin.cpp")
    if(NOT EXISTS "${_compiled_kernel_plugin}")
        set(_compiled_kernel_plugin "${_torchtrt_repo_root}/core/plugins/impl/compiled_kernel_plugin.cpp")
    endif()
    target_sources(executorch_trt_backend PRIVATE "${_compiled_kernel_plugin}")
endif()

target_compile_definitions(executorch_trt_backend
    PUBLIC
        C10_USING_CUSTOM_GENERATED_MACROS
)

set(_executorch_backend_tensorrt_source_root "")
foreach(_executorch_root_candidate IN ITEMS "${EXECUTORCH_SOURCE_DIR}" "${EXECUTORCH_ROOT}")
    if(_executorch_root_candidate AND EXISTS "${_executorch_root_candidate}/runtime/core/portable_type/c10")
        set(_executorch_backend_tensorrt_source_root "${_executorch_root_candidate}")
        get_filename_component(_executorch_include_parent "${_executorch_root_candidate}" DIRECTORY)
        target_include_directories(executorch_trt_backend
            PUBLIC
                "${_executorch_include_parent}"
                "${_executorch_root_candidate}/runtime/core/portable_type/c10"
        )
    endif()
endforeach()

# Select ExecuTorch's shared extension_cuda so every CUDA-capable delegate shares
# one caller-stream thread-local. A static copy linked into a second shared object
# would create a second thread-local and silently break the handshake, so every
# branch below must resolve to one shared library. Precedence: the installed wheel's
# package, then an ExecuTorch-provided target, then an explicit prebuilt shared
# library, then a source build.
if(TARGET executorch::extension_cuda)
    # Already provided by a parent project that called find_package(executorch), i.e. the
    # installed wheel. This file does not call it itself, because it is also configured
    # standalone against a source tree. Aliased rather than queried for its type: the package
    # only ever defines this as a shared imported target, so the static-copy hazard the other
    # branches guard against cannot arise here. The wheel's config withholds these targets
    # entirely below CMake 3.28, and none of the branches below can stand in for them: each
    # needs an add_subdirectory of ExecuTorch, an explicit prebuilt library, or a source
    # checkout, none of which a wheel-only consumer has. That case is diagnosed at the bottom of
    # this chain rather than left to fail as a missing target.
    # Only when the plain name is free. A consumer that already defines extension_cuda, which is
    # what an add_subdirectory of ExecuTorch produces, would otherwise fail on a duplicate name
    # while trying to use both packages together.
    if(NOT TARGET extension_cuda)
        add_library(extension_cuda ALIAS executorch::extension_cuda)
    else()
        # Both names exist, so the plain one wins the link below and the package's own target is
        # never reached. Check the one that will actually be linked, or a static copy slips past
        # the branch further down that was written to catch exactly this.
        get_target_property(_extension_cuda_type extension_cuda TYPE)
        if(NOT _extension_cuda_type STREQUAL "SHARED_LIBRARY")
            message(FATAL_ERROR
                "ExecuTorch's extension_cuda target must be shared; got "
                "${_extension_cuda_type}. Static copies break caller-stream sharing."
            )
        endif()
        # The runtime below has to come from the same build as the target that just won this link,
        # or the backend carries two ExecuTorch builds at once.
        set(_executorch_backend_tensorrt_et_not_from_package TRUE)
    endif()
elseif(TARGET extension_cuda)
    # Provided by ExecuTorch, e.g. add_subdirectory() with EXECUTORCH_BUILD_CUDA=ON.
    get_target_property(_extension_cuda_type extension_cuda TYPE)
    if(NOT _extension_cuda_type STREQUAL "SHARED_LIBRARY")
        message(FATAL_ERROR
            "ExecuTorch's extension_cuda target must be shared; got "
            "${_extension_cuda_type}. Static copies break caller-stream sharing."
        )
    endif()
elseif(EXECUTORCH_EXTENSION_CUDA_LIBRARY)
    # Use a prebuilt shared library, e.g. the one shipped in libtorchtrt.tar.gz.
    # A caller-supplied override is authoritative: never silently fall back to a
    # different source-built library when its path is invalid.
    if(NOT EXISTS "${EXECUTORCH_EXTENSION_CUDA_LIBRARY}")
        message(FATAL_ERROR
            "EXECUTORCH_EXTENSION_CUDA_LIBRARY does not exist: "
            "${EXECUTORCH_EXTENSION_CUDA_LIBRARY}"
        )
    endif()
    # Read the ELF header rather than trusting the file name: the linker accepts
    # a static archive or a linker script named ".so", and either one embeds a
    # private copy of the caller-stream thread-local. e_ident is always 16 bytes,
    # so e_type sits at byte 16 for both ELF32 and ELF64; EI_DATA at byte 5 says
    # whether to read it little- or big-endian.
    file(READ "${EXECUTORCH_EXTENSION_CUDA_LIBRARY}" _extension_cuda_header LIMIT 18 HEX)
    if(_extension_cuda_header MATCHES "^7f454c46..02")
        set(_extension_cuda_et_dyn "0003")
    else()
        set(_extension_cuda_et_dyn "0300")
    endif()
    if(NOT _extension_cuda_header MATCHES "^7f454c46" OR
       NOT _extension_cuda_header MATCHES "${_extension_cuda_et_dyn}$")
        message(FATAL_ERROR
            "EXECUTORCH_EXTENSION_CUDA_LIBRARY is not an ELF shared object: "
            "${EXECUTORCH_EXTENSION_CUDA_LIBRARY}. Static archives, linker scripts "
            "and other platform formats are rejected because each would duplicate "
            "the caller-stream thread-local."
        )
    endif()
    add_library(extension_cuda SHARED IMPORTED)
    set_target_properties(extension_cuda PROPERTIES
        IMPORTED_LOCATION "${EXECUTORCH_EXTENSION_CUDA_LIBRARY}"
    )
elseif(_executorch_backend_tensorrt_source_root AND
       EXISTS "${_executorch_backend_tensorrt_source_root}/extension/cuda/CMakeLists.txt")
    # Build the single shared library from ExecuTorch's own definition rather
    # than a copy of it, so this stays correct if ExecuTorch changes the target
    # and so a duplicate definition is a hard error instead of two libraries.
    if(NOT _common_include_directories)
        set(_common_include_directories
            "${_executorch_include_parent}"
            "${_executorch_backend_tensorrt_source_root}/runtime/core/portable_type/c10"
        )
    endif()
    # extension_cuda links executorch_core. Built standalone, no ExecuTorch build in this project
    # defines it, so stand in the prebuilt core that the delegate links below.
    if(NOT TARGET executorch_core)
        if(NOT DEFINED EXECUTORCH_CORE_LIBRARY)
            set(EXECUTORCH_CORE_LIBRARY
                "${_executorch_backend_tensorrt_source_root}/cmake-out/libexecutorch_core.a"
                CACHE FILEPATH "Path to the ExecuTorch core static library")
        endif()
        if(NOT EXISTS "${EXECUTORCH_CORE_LIBRARY}")
            message(FATAL_ERROR "EXECUTORCH_CORE_LIBRARY='${EXECUTORCH_CORE_LIBRARY}' does not exist")
        endif()
        add_library(executorch_core STATIC IMPORTED)
        set_target_properties(executorch_core PROPERTIES IMPORTED_LOCATION "${EXECUTORCH_CORE_LIBRARY}")
    endif()
    add_subdirectory(
        "${_executorch_backend_tensorrt_source_root}/extension/cuda"
        "${CMAKE_CURRENT_BINARY_DIR}/executorch_extension_cuda"
    )
else()
    # Name the version gate first when that is what happened, so a consumer who did everything
    # right is not told to install what they already installed.
    if(executorch_FOUND AND CMAKE_VERSION VERSION_LESS 3.28)
        message(FATAL_ERROR
            "The installed ExecuTorch wheel withholds its CMake targets below CMake 3.28, and "
            "this build is running CMake ${CMAKE_VERSION}. Upgrade to 3.28 or newer, or point "
            "EXECUTORCH_EXTENSION_CUDA_LIBRARY at the wheel's "
            "libexecutorch_extension_cuda.so directly.")
    endif()
    message(FATAL_ERROR
        "Torch-TensorRT's ExecuTorch backend requires ExecuTorch's shared "
        "extension_cuda library. Add ExecuTorch first with EXECUTORCH_BUILD_CUDA=ON, "
        "or set EXECUTORCH_EXTENSION_CUDA_LIBRARY to a prebuilt shared "
        "libextension_cuda, or set EXECUTORCH_SOURCE_DIR/EXECUTORCH_ROOT to an "
        "ExecuTorch checkout containing extension/cuda. Do not link a static copy: "
        "all delegates must share one caller-stream thread-local."
    )
endif()

set(_executorch_backend_tensorrt_link_libraries
    CUDA::cudart
    ${_torchtrt_engine_libraries}
    Threads::Threads
    extension_cuda
)

if(_executorch_backend_tensorrt_et_not_from_package AND (TARGET executorch_core OR TARGET executorch))
    # extension_cuda above resolved to the consumer's own ExecuTorch, so take the runtime from there
    # too rather than from the installed package.
    if(TARGET executorch_core)
        list(APPEND _executorch_backend_tensorrt_link_libraries executorch_core)
    else()
        list(APPEND _executorch_backend_tensorrt_link_libraries executorch)
    endif()
elseif(TARGET executorch::runtime)
    # The installed wheel's prebuilt runtime, which also carries the include directories,
    # compile definitions and C++ standard it was built with.
    list(APPEND _executorch_backend_tensorrt_link_libraries executorch::runtime)
elseif(TARGET executorch_core)
    list(APPEND _executorch_backend_tensorrt_link_libraries executorch_core)
elseif(TARGET executorch)
    list(APPEND _executorch_backend_tensorrt_link_libraries executorch)
elseif(DEFINED EXECUTORCH_ROOT AND EXISTS "${EXECUTORCH_ROOT}/runtime")
    if(NOT DEFINED EXECUTORCH_CORE_LIBRARY)
        set(
            EXECUTORCH_CORE_LIBRARY
            "${EXECUTORCH_ROOT}/cmake-out/libexecutorch_core.a"
            CACHE FILEPATH
            "Path to the ExecuTorch core static library"
        )
    endif()
    if(NOT EXISTS "${EXECUTORCH_CORE_LIBRARY}")
        message(FATAL_ERROR "EXECUTORCH_CORE_LIBRARY='${EXECUTORCH_CORE_LIBRARY}' does not exist")
    endif()
    list(APPEND _executorch_backend_tensorrt_link_libraries "${EXECUTORCH_CORE_LIBRARY}")
else()
    message(FATAL_ERROR "Add ExecuTorch before torch_tensorrt_executorch or set EXECUTORCH_ROOT to an ExecuTorch source tree")
endif()

target_link_libraries(executorch_trt_backend
    PUBLIC
        ${_executorch_backend_tensorrt_link_libraries}
)

add_library(executorch_backend_tensorrt_backend INTERFACE)
add_library(executorch::backend_tensorrt ALIAS executorch_backend_tensorrt_backend)
# The names this target had before, so a project outside this repository that links it by an old
# name keeps working. Both are aliases, which covers linking and nothing else: CMake refuses an
# alias in install(TARGETS) and in set_target_properties, so a consumer doing either has to move to
# executorch::backend_tensorrt. The base branch carried both spellings and a consumer could link
# either, so dropping one would let an out-of-tree project configure clean and then fail at link
# time looking for a library nobody builds any more.
add_library(torchtrt::executorch_backend ALIAS executorch_backend_tensorrt_backend)
add_library(torchtrt_executorch_backend ALIAS executorch_backend_tensorrt_backend)
add_dependencies(executorch_backend_tensorrt_backend executorch_trt_backend)

# The archive is linked by file below rather than by target, so the include path
# does not come along with it. Carry it here: a runner that scopes
# OptimizationProfileGuard needs the public header. (The caller-stream guard now
# comes from ExecuTorch, not from this header.)
target_include_directories(executorch_backend_tensorrt_backend
    INTERFACE
        "${CMAKE_CURRENT_LIST_DIR}/../../../include"
)

if(MSVC)
    target_link_options(executorch_backend_tensorrt_backend INTERFACE
        "LINKER:/WHOLEARCHIVE:$<TARGET_FILE:executorch_trt_backend>")
    target_link_libraries(executorch_backend_tensorrt_backend
        INTERFACE
            executorch_trt_backend
            ${_executorch_backend_tensorrt_link_libraries}
    )
else()
    target_link_libraries(executorch_backend_tensorrt_backend
        INTERFACE
            "-Wl,--whole-archive"
            "$<TARGET_FILE:executorch_trt_backend>"
            "-Wl,--no-whole-archive"
            ${_executorch_backend_tensorrt_link_libraries}
    )
endif()

install(
    TARGETS executorch_trt_backend
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
