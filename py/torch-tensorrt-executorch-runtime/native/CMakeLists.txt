# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# ExecuTorch's package config withholds every imported target below CMake 3.28, because it exports
# "$ORIGIN"-relative runpaths as link options and CMake writes that token incorrectly before then.
# This build asks for components, and asked that way ExecuTorch fails outright below 3.28 rather than
# falling back, so the floor here is not a courtesy. rules_foreign_cc 0.15.1 supplies 3.31.8, so
# nobody installs it by hand.
cmake_minimum_required(VERSION 3.28)

project(torch_tensorrt_executorch_runtime LANGUAGES CXX)

if(NOT TORCH_TENSORRT_SOURCE_DIR)
  message(FATAL_ERROR "TORCH_TENSORRT_SOURCE_DIR is required")
endif()

list(APPEND CMAKE_MODULE_PATH "${TORCH_TENSORRT_SOURCE_DIR}/cmake/Modules")
option(TORCH_TENSORRT_EXECUTORCH_USE_RTX "Build the TensorRT-RTX ExecuTorch delegate" OFF)
if(TORCH_TENSORRT_EXECUTORCH_USE_RTX)
  find_package(TensorRTRTX 1.7 REQUIRED)
else()
  find_package(TensorRT REQUIRED)
endif()
# libnvinfer also holds the engine builder, which a process that only runs engines never uses, yet
# its code is mapped and its static initializers run in every such process. The lean library supports
# only engines compiled with version_compatible=True that use no TensorRT plugin, and some layers
# cannot be compiled that way, so it is a separate build rather than the default. CMake only: the
# wheel build does not pass it.
option(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME
  "Link TensorRT's lean runtime library instead of libnvinfer and libnvinfer_plugin" OFF)
if(TORCH_TENSORRT_EXECUTORCH_USE_RTX AND TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME)
  message(FATAL_ERROR "TensorRT-RTX has no lean runtime; choose one engine family")
endif()
if(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME is supported on Linux only.")
  endif()
  if(NOT TARGET TensorRT::nvinfer_lean)
    message(FATAL_ERROR
      "TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME needs TensorRT's lean library (nvinfer_lean), which "
      "was not found. Set TensorRT_ROOT to a TensorRT installation that includes it, or "
      "TensorRT_nvinfer_lean_LIBRARY to the library.")
  endif()
  # The delegate compiles against the headers of the TensorRT found above, so the lean library has to be
  # that TensorRT's. This compares the versions at the end of the file names of libnvinfer and the lean
  # library, which a TensorRT installation carries in full and the pip wheels do not.
  get_filename_component(_tensorrt_real "${TensorRT_LIBRARY}" REALPATH)
  get_filename_component(_tensorrt_lean_real "${TensorRT_nvinfer_lean_LIBRARY}" REALPATH)
  string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+$" _tensorrt_version "${_tensorrt_real}")
  string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+$" _tensorrt_lean_version "${_tensorrt_lean_real}")
  if(NOT _tensorrt_lean_version OR NOT _tensorrt_lean_version STREQUAL _tensorrt_version)
    message(FATAL_ERROR
      "TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME needs the lean library of the same TensorRT as "
      "${_tensorrt_real}, and the file name of ${_tensorrt_lean_real} does not show the same full "
      "version. Set TensorRT_ROOT to one TensorRT installation that includes both.")
  endif()
elseif(NOT TORCH_TENSORRT_EXECUTORCH_USE_RTX AND NOT TARGET TensorRT::nvinfer_plugin)
  message(FATAL_ERROR
    "The TensorRT delegate requires TensorRT's plugin library (nvinfer_plugin), which was "
    "not found. Set TensorRT_ROOT to a TensorRT installation that includes it, or "
    "TensorRT_nvinfer_plugin_LIBRARY to the library.")
endif()
find_package(CUDAToolkit 12.5 REQUIRED)
find_package(Threads REQUIRED)

# The prebuilt ExecuTorch runtime, from the installed wheel. Everything this wheel used to
# rebuild from source now comes from here, so the delegate links the same libexecutorch.so the
# user's ExecuTorch already loaded rather than a second private copy of it.
#
# setup.py locates the prefix through installed distribution metadata and passes it through Bazel.
# rules_foreign_cc merges its own dependency prefixes in, so this list is not empty even when
# that value is, and the check below is only a clearer message for the case where CMake is
# driven directly with no prefix at all.
if(NOT CMAKE_PREFIX_PATH)
  message(FATAL_ERROR
    "CMAKE_PREFIX_PATH is empty, so the installed ExecuTorch cannot be located. Build this "
    "wheel through its setup.py, which locates the path through installed distribution metadata.")
endif()
find_package(executorch REQUIRED)

foreach(_torch_tensorrt_required_target executorch::runtime executorch::extension_cuda)
  if(NOT TARGET ${_torch_tensorrt_required_target})
    message(FATAL_ERROR
      "The installed ExecuTorch does not provide ${_torch_tensorrt_required_target}. A CUDA "
      "wheel of the pinned version from its PyTorch CUDA channel is required; the CPU wheel "
      "ships no CUDA extension, and releases up to 1.4.1 ship no linkable runtime at all.")
  endif()
endforeach()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# One shared library, holding only the TensorRT-specific code. This is the same shape as
# ExecuTorch's own delegates: leave register_backend undefined, carry a DT_NEEDED on
# libexecutorch.so, and let the loader bind the two together. executorch::extension_cuda
# supplies the caller stream, whose thread-local must have exactly one definition in the
# process; linking the shipped shared library is what guarantees that, since a static copy
# would give this library a second, invisibly separate stream.
add_library(executorch_backend_tensorrt SHARED
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src/torch_tensorrt/executorch/ExecutionGraph.cpp"
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src/torch_tensorrt/executorch/PooledScratchInstall.cpp"
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src/torch_tensorrt/executorch/TensorRTBackend.cpp"
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src/torch_tensorrt/executorch/TensorRTBlobHeader.cpp"
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src/torch_tensorrt/executorch/WeightStreamingBudget.cpp")

target_include_directories(executorch_backend_tensorrt PRIVATE
  "${TORCH_TENSORRT_SOURCE_DIR}"
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/include"
  # Headers the backend sources include but that are not part of the installed
  # API, such as SharedScratchPool.h.
  "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src")

# Compile definitions come from the package rather than being repeated here.
# ET_EVENT_TRACER_ENABLED in particular has to match how the runtime was built: it
# switches the tracer hooks between real bodies and empty ones, so a delegate that guesses
# wrong still links and runs while recording nothing.
target_link_libraries(executorch_backend_tensorrt PRIVATE
  executorch::runtime
  executorch::extension_cuda
  CUDA::cudart
  Threads::Threads)
if(TORCH_TENSORRT_EXECUTORCH_USE_RTX)
  target_link_libraries(executorch_backend_tensorrt PRIVATE TensorRTRTX::runtime)
  set_target_properties(executorch_backend_tensorrt PROPERTIES OUTPUT_NAME executorch_backend_tensorrt_rtx)
elseif(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME)
  target_compile_definitions(executorch_backend_tensorrt PRIVATE TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME)
  target_link_libraries(executorch_backend_tensorrt PRIVATE TensorRT::nvinfer_lean)
else()
  target_sources(executorch_backend_tensorrt PRIVATE
    "${TORCH_TENSORRT_SOURCE_DIR}/core/plugins/impl/compiled_kernel_plugin.cpp")
  target_link_libraries(executorch_backend_tensorrt PRIVATE TensorRT::nvinfer TensorRT::nvinfer_plugin)
endif()

# Build to the standard ExecuTorch's own exported configuration asks for. The delegate is compiled
# through CMake from Bazel, which forwards the main build's -std=c++20, and under C++20 an ordinary
# std::string assignment reaches for a libstdc++ helper that only newer runtimes export. That would
# put the artifact above the platform its wheel is tagged for. This is a compile option rather than
# the CXX_STANDARD property because the forwarded flag arrives in CMAKE_CXX_FLAGS, and only an option
# on the target is placed after it on the command line.
if(WIN32)
  # Windows Python bindings do not load ExecuTorch's CUDA backend, whose
  # initializer normally registers the device allocator. TensorRT programs
  # still need it for device-planned buffers and host/device copy operators.
  target_sources(executorch_backend_tensorrt PRIVATE
    "${TORCH_TENSORRT_SOURCE_DIR}/cpp/src/torch_tensorrt/executorch/RegisterCudaDeviceAllocator.cpp")
  # ExecuTorch's Windows headers require C++20 and the DLLs use the shared CRT.
  target_compile_features(executorch_backend_tensorrt PRIVATE cxx_std_20)
  set_property(TARGET executorch_backend_tensorrt PROPERTY
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  target_compile_options(executorch_backend_tensorrt PRIVATE /EHsc /bigobj)
else()
  target_compile_options(executorch_backend_tensorrt PRIVATE -std=c++17)
endif()

# Link the C++ runtime dynamically, the way ExecuTorch's own delegates and every other shared object
# in the process (libtorch, libc10, libnvinfer) already do. The build toolchain is newer than the
# libstdc++.so.6 on a user's machine, so an optimized build emits out-of-line calls into the newer
# runtime (for example std::string::_M_replace_cold). Naming stdc++ as a link library places `-lstdc++`
# after the objects, where the toolchain's own libstdc++.so linker script resolves those references:
# it dynamic-links the old system libstdc++.so.6 for the stable, versioned symbols and pulls only the
# newer helpers statically from its libstdc++_nonshared.a. The result carries a normal DT_NEEDED on
# libstdc++.so.6; the artifact guard checks its versions against the wheel's platform policy. A static C++
# runtime is deliberately avoided: this delegate is dlopened beside libtorch and ExecuTorch, and a
# private libstdc++ would give it its own exception type_info and locale state, which breaks exceptions
# and dynamic_cast across the boundary.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(executorch_backend_tensorrt PRIVATE stdc++)
endif()

# extension_cuda has to be a shared library, or the delegate statically absorbs the CUDA stream
# implementation instead of sharing ExecuTorch's, and a mixed-delegate run ends up on a different
# stream while every registration and import check still passes. The link-time guard requires a
# DT_NEEDED on libexecutorch_extension_cuda.so, which only a shared target leaves; fail configuration
# here too so the cause is named at configure time rather than as a missing DT_NEEDED later.
get_target_property(_extension_cuda_type executorch::extension_cuda TYPE)
if(_extension_cuda_type STREQUAL "STATIC_LIBRARY")
  message(FATAL_ERROR
    "executorch::extension_cuda is a STATIC_LIBRARY; the delegate would absorb a private CUDA "
    "stream implementation instead of sharing ExecuTorch's. Use a CUDA ExecuTorch build that "
    "ships libexecutorch_extension_cuda.so.")
endif()

# ExecuTorch exports each delegate as executorch::backend_<name>, backing a
# libexecutorch_backend_<name>.so. It reaches that from short internal target names such as
# xnnpack_backend plus OUTPUT_NAME and an alias; naming the target for the file it produces gets
# to the same place with one fewer indirection, so the target, the alias and the shipped file all
# agree and OUTPUT_NAME is unnecessary. What a C++ consumer spells is identical either way.
#
# The runpath reaches sibling site-packages distributions, because this wheel deliberately
# bundles neither ExecuTorch, PyTorch, TensorRT, nor CUDA. The ExecuTorch entry is the new one:
# libexecutorch.so lives in another distribution's lib directory, so $ORIGIN/../lib does not
# reach it. TWO levels, because the wheel ships this library in a lib/ subdirectory of the
# package, matching where ExecuTorch keeps its own backends: $ORIGIN is site-packages/
# torch_tensorrt_executorch_runtime/lib, so site-packages itself is two levels up. Derive the
# depth from that layout, because ExecuTorch's own delegates are laid out differently: measured
# on the shipped wheel, libexecutorch_backend_cuda.so has RUNPATH
# $ORIGIN:$ORIGIN/../../nvidia/cu13/lib:$ORIGIN/../backends/cuda:$ORIGIN/../lib:...,
# where $ORIGIN/../lib reaches the runtime because that delegate sits in a subdirectory of the
# same distribution. This one sits in a different distribution, so the same relative path lands
# somewhere else entirely and the depth has to come from this wheel's layout instead.
#
# The depth and the install location are one decision. setup.py installs the library under
# lib/, __init__.py looks for it there, and the CMake package searches there; if any of those
# moves, every entry below is off by a level and the delegate fails to resolve its own
# dependencies. tests/py/dynamo/executorch/test_api.py asserts the pairing.
#
# One list, two consumers: CMake wants it semicolon-separated, patchelf below wants colons, and
# patchelf runs last so it is the one that decides what ships. Keeping two hand-written copies
# meant the ineffective one could drift without any signal.
#
# This delegate requires CUDA 13, whose runtime wheel uses the shared cu13 directory.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
option(TORCH_TENSORRT_EXECUTORCH_EDITABLE_BUILD
  "Build for this development host rather than a distributable manylinux wheel" OFF)
set(TORCH_TENSORRT_DELEGATE_RUNPATH
  "$ORIGIN"
  "$ORIGIN/../../executorch/lib"
  "$ORIGIN/../../tensorrt_libs"
  "$ORIGIN/../../nvidia/cu13/lib")
if(TORCH_TENSORRT_EXECUTORCH_USE_RTX)
  list(REMOVE_ITEM TORCH_TENSORRT_DELEGATE_RUNPATH "$ORIGIN/../../tensorrt_libs")
  list(APPEND TORCH_TENSORRT_DELEGATE_RUNPATH "$ORIGIN/../../tensorrt_rtx_libs")
endif()
# TensorRT's lean wheel installs the library in a sibling directory of its own.
if(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME)
  list(INSERT TORCH_TENSORRT_DELEGATE_RUNPATH 2 "$ORIGIN/../../tensorrt_lean_libs")
endif()
if(TORCH_TENSORRT_EXECUTORCH_EDITABLE_BUILD)
  # The delegate lives in the checkout (or the strict editable link tree), not
  # beside the dependency wheels. Local builds may name this active environment;
  # distributable builds retain only the relocatable ORIGIN entries above.
  set(_editable_site_packages "$<TARGET_FILE_DIR:executorch::runtime>/../..")
  list(APPEND TORCH_TENSORRT_DELEGATE_RUNPATH
    "$<TARGET_FILE_DIR:executorch::runtime>"
    "${_editable_site_packages}/nvidia/cu13/lib")
  if(TORCH_TENSORRT_EXECUTORCH_USE_RTX)
    list(APPEND TORCH_TENSORRT_DELEGATE_RUNPATH "${_editable_site_packages}/tensorrt_rtx_libs")
  else()
    list(APPEND TORCH_TENSORRT_DELEGATE_RUNPATH "${_editable_site_packages}/tensorrt_libs")
    if(TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME)
      list(APPEND TORCH_TENSORRT_DELEGATE_RUNPATH "${_editable_site_packages}/tensorrt_lean_libs")
    endif()
  endif()
endif()
string(JOIN ":" TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS ${TORCH_TENSORRT_DELEGATE_RUNPATH})

# Match the architecture-specific tags applied by the shared wheel build.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  # Arm needs the newer baseline: its build container has no devtoolset, so the C++
  # runtime symbols the delegate references are not absorbed statically as on x86.
  set(TORCH_TENSORRT_MANYLINUX_TAG "manylinux_2_35_aarch64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(TORCH_TENSORRT_MANYLINUX_TAG "manylinux_2_28_x86_64")
else()
  message(FATAL_ERROR "Unsupported companion architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif()

if(TORCH_TENSORRT_EXECUTORCH_EDITABLE_BUILD)
  # PEP 660 installs the library into the checkout for use on this host. Its temporary
  # linux wheel makes no manylinux promise. Retain every structural artifact check,
  # but use a local policy that permits this environment's dependency paths.
  set(TORCH_TENSORRT_MANYLINUX_TAG editable)
endif()

set_target_properties(executorch_backend_tensorrt PROPERTIES
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "${TORCH_TENSORRT_DELEGATE_RUNPATH}")

# executorch::runtime carries the build machine's own site-packages path as a raw
# INTERFACE_LINK_OPTIONS -rpath, which BUILD_WITH_INSTALL_RPATH does not suppress and install
# does not rewrite, so without this the published wheel ships a path from the CI builder. It is
# also placed ahead of the entries above, and measuring with LD_DEBUG=libs shows the loader
# resolving libexecutorch.so straight out of it rather than from $ORIGIN/../../executorch/lib --
# which is exactly the blind spot that let an earlier wrong RUNPATH depth go unnoticed, because
# on the build machine the absolute path works no matter what the relative entries say.
#
# Rewritten rather than deleted: the relative entries are the ones that have to do the work, and
# a run with no absolute fallback is the only run that can prove they do.
#
# Plain --set-rpath, never --force-rpath: patchelf writes DT_RUNPATH without it and the older
# DT_RPATH with it. The pinned ExecuTorch passes --enable-new-dtags for exactly this reason and
# writes down why -- DT_RPATH is searched before LD_LIBRARY_PATH and applies transitively to a
# dependency's dependencies, so a consumer could not point an instrumented or locally built
# runtime at their application. Forcing the old tag here would reverse that for the delegate.
find_program(TORCH_TENSORRT_PATCHELF NAMES patchelf)
if(TORCH_TENSORRT_PATCHELF)
  add_custom_command(TARGET executorch_backend_tensorrt POST_BUILD
    COMMAND "${TORCH_TENSORRT_PATCHELF}" --remove-rpath
      "$<TARGET_FILE:executorch_backend_tensorrt>"
    COMMAND "${TORCH_TENSORRT_PATCHELF}" --set-rpath
      "${TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS}"
      "$<TARGET_FILE:executorch_backend_tensorrt>"
    COMMENT "Removing absolute build-machine RUNPATH entries from the delegate"
    VERBATIM)
else()
  message(FATAL_ERROR
    "patchelf is required to strip the absolute build-machine RUNPATH that ExecuTorch's "
    "imported targets add. Install patchelf, or configure with "
    "-DTORCH_TENSORRT_PATCHELF=/path/to/patchelf. find_program() reads a cache entry, not the "
    "environment, so exporting that name has no effect.")
endif()

endif() # Linux RUNPATH and patchelf

# The same spelling consumers use for ExecuTorch's own delegates, so a project that builds this
# in-tree and links executorch::backend_cuda can link executorch::backend_tensorrt without
# learning a second convention.
#
# This alias is in-tree only. Bazel collects the native library; setup.py installs the
# separate CMake package used by consumers of the wheel.
add_library(executorch::backend_tensorrt ALIAS executorch_backend_tensorrt)

# Registration happens in a static initializer, so a consumer references no symbol from this
# library and --as-needed drops the DT_NEEDED entirely -- measured: the entry disappears and the
# initializer never runs, with no diagnostic. ExecuTorch wraps its own registration-only component
# libraries the same way, one option per library because CMake dedupes identical push-state text,
# and only on Linux because that is where the linker has the flag.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(executorch_backend_tensorrt INTERFACE
    "LINKER:--push-state,--no-as-needed,$<TARGET_FILE:executorch_backend_tensorrt>,--pop-state")
elseif(WIN32)
  # Retain a registration-only DLL in the consumer's import table.
  target_link_options(executorch_backend_tensorrt INTERFACE
    "LINKER:/INCLUDE:torch_tensorrt_owns_executorch_registration")
endif()

install(TARGETS executorch_backend_tensorrt
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib
  ARCHIVE DESTINATION lib)

# The delegate has to resolve register_backend from the shipped runtime rather than carry its
# own copy, because a private copy would register into a registry nothing queries. Undefined is
# the correct state for that symbol here, so assert it on the real artifact.
#
# The same check requires dynamic libstdc++ linkage and validates numeric and named symbol
# versions against the architecture-specific manylinux policy.
# eu-readelf too: the guard parses all three dialects, so it should be able to find all
# three. Its output differs (bare RPATH, UNDEF for UND), which is why the guard accepts both.
find_program(TORCH_TENSORRT_READELF NAMES readelf llvm-readelf eu-readelf)
if(NOT TORCH_TENSORRT_READELF AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR
    "readelf is required to verify the delegate imports the ExecuTorch runtime. Install "
    "binutils, or configure with -DTORCH_TENSORRT_READELF=/path/to/readelf. find_program() "
    "reads a cache entry, not the environment, so exporting that name has no effect.")
endif()
if(TORCH_TENSORRT_READELF AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_custom_command(TARGET executorch_backend_tensorrt POST_BUILD
    COMMAND sh
      "${CMAKE_CURRENT_LIST_DIR}/check_imports_executorch_runtime.sh"
      "${TORCH_TENSORRT_READELF}"
      "$<TARGET_FILE:executorch_backend_tensorrt>"
      "$<TARGET_FILE:executorch::runtime>"
      # The same string patchelf applies above, so the guard compares the whole set against what
      # the build asked for rather than spot-checking one entry it restates. Checking only
      # $ORIGIN/../../executorch/lib accepted a delegate with the tensorrt_libs or the CUDA entry
      # missing, and the loader cannot substitute for this check: any runner with a CUDA toolkit
      # installed resolves libcudart out of ld.so.cache whatever the RUNPATH says.
      "${TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS}"
      ${TORCH_TENSORRT_MANYLINUX_TAG}
    VERBATIM)
endif()
