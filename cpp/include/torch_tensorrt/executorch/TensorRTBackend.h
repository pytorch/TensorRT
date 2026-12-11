/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file TensorRTBackend.h
 * @brief ExecuTorch backend delegate that runs TensorRT engines serialized by
 * torch_tensorrt.
 *
 * The processed blob uses the standalone TR01 wire format from
 * py/torch_tensorrt/executorch/serialization.py and is parsed directly here.
 * This runtime path intentionally does not depend on the legacy
 * Torch-TensorRT C++ runtime or libtorch.
 */
#pragma once

#include <NvInfer.h>

#include <executorch/runtime/backend/interface.h>

#include "torch_tensorrt/executorch/OptimizationProfileSelection.h"

#include <cstdint>
#include <memory>
#include <type_traits>

namespace torch_tensorrt {
namespace executorch_backend {

/// @brief Deletes TensorRT interface objects, which are freed with `delete`.
struct TRTDeleter {
  template <typename T>
  void operator()(T* p) const {
    delete p;
  }
};

/// @brief Owning pointer to a TensorRT interface object.
template <typename T>
using TRTUniquePtr = std::unique_ptr<T, TRTDeleter>;

/// @brief Forwards TensorRT diagnostics to the ExecuTorch log.
class TRTLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override;
};

/**
 * @brief Runtime backend option that backs execution-context activation scratch
 * with a shared per-device pool instead of giving every context its own.
 *
 * Boolean, default false. Read by TensorRTBackend::set_option, and delivered as
 * `executorch::runtime::set_option("TensorRTBackend", options.view())` (use
 * `"TensorRTRTXBackend"` for an RTX build). A
 * context's allocation strategy is fixed when the context is created, so a
 * later call governs only the methods loaded after it, and a pooled context and
 * a private-scratch one coexist in one process.
 *
 * The pool is one per device and belongs to the regular context of the first
 * pooled engine that runs there, so load every pooled engine on a device in
 * that context: one loaded in another regular context fails before it runs,
 * even on its own streams, with or without kCudaGraphsKey. The pool's context
 * must stay alive while the process uses the pool. With a CUDA 12.5 or newer
 * driver a pooled call on a stream of another regular context fails before it
 * sets its shapes or claims the pool.
 */
inline constexpr char kSharedActivationScratchKey[] = "use_shared_activation_scratch";

/**
 * @brief Load-time backend option that shares one deserialized engine when the
 * engine bytes have the same std::hash and size, for the same device and weight
 * streaming request.
 *
 * The bytes are not compared, and the hash is not collision resistant: every
 * program in the process must be trusted. Boolean, default true. It is a
 * property of one load: init reads it from that load's runtime specs, passed to
 * Module::load in a LoadBackendOptionsMap like the weight streaming budget, and
 * a load with it false neither uses nor publishes a shared engine. Each handle
 * still creates its own execution context, so handles of a shared engine can run
 * at the same time, unless both were loaded with kSharedActivationScratchKey on
 * and the engine needs activation scratch.
 */
inline constexpr char kSharedEnginesKey[] = "use_shared_engines";

/**
 * @brief Records each eligible engine as a CUDA graph and replays it.
 *
 * Read when an engine loads, from the load option of this name, a boolean passed
 * to Module::load, which overrides everything else. Otherwise an explicit process
 * option of false refuses recording. Then the program's compile spec, b"1" or
 * b"0", overrides the process default, which is false unless set. Any other
 * compile spec value, or the key twice, fails the load. GPUs without
 * stream-ordered memory and drivers older than CUDA 12.5 keep ordinary
 * enqueueV3. A replay reads and writes the buffers it was recorded on, so keep
 * each input and output in the same device buffer from call to call, and
 * replays copy nothing, except an updated input that the engine also returns in
 * a separate output tensor, which is copied into that tensor after every call.
 * Each input and output goes on the caller's buffer once a call brings the same
 * buffer for it as the call before it, and on a buffer of the graph's own until
 * then. When a buffer the graph reads or writes in place moves, that call
 * records again on the new one. When the same input or output moves a second
 * time, for any shapes, that graph records it on a buffer of its own and copies
 * it in or out on every call, also after the shapes or the optimization profile
 * change. Buffers that change in the same call as the shapes or the profile are
 * not counted as a move, since new shapes record again. The others stay in
 * place, so inputs that never move, such as weights passed as inputs, are not
 * copied. For an engine without aliased outputs, a recording for a call from
 * another regular context puts every input and output of the plain graph on
 * buffers of the graph's own until the shapes or the profile change. An aliased
 * output, which updates an input in place, and that input never go on buffers
 * of the graph's own: while their buffer moves, calls run without a graph, and
 * the first call that repeats the previous call's buffer records again on it. A
 * move to another buffer than the one of the last recording under the current
 * shapes counts, and from the second one on the engine runs without a graph
 * until 32 calls pass without another, which also starts its count of moves
 * over. The plain graph and the graph of each green context count their own
 * moves. Host buffers on a GPU that does not read host memory directly, buffers
 * off a 256-byte boundary, inputs that are not row-major, and outputs that
 * share memory with an input they do not update in place are still copied on
 * every call.
 * An engine on the shared activation scratch pool records again whenever the
 * pool hands it a different buffer. Streams of the current regular context,
 * green context streams of the engine's device, and calls with no caller stream
 * replay; the backend README covers the green context and other regular context
 * cases; a call of an engine with aliased outputs from another regular context
 * replays only on the buffers its graph was recorded on, and fails otherwise.
 * The engine keeps the graphs it records on green contexts, so destroy
 * it before any green context it ran on. A stream of another device fails. An
 * engine on the shared activation scratch pool also fails on a stream of another
 * regular context; see kSharedActivationScratchKey. Unless the GPU lacks
 * stream-ordered memory, an engine loaded with this key refuses a call on a
 * stream that is capturing a CUDA graph with Error::NotSupported, because later
 * calls replace the buffers its own graphs use.
 */
inline constexpr char kCudaGraphsKey[] = "use_cuda_graphs";

/**
 * @brief The delegate ExecuTorch calls to run a TensorRT engine.
 *
 * Registered under the backend id `TensorRTBackend` (`TensorRTRTXBackend` for an
 * RTX build), the name the partitioner writes into the `.pte`; a `.pte` produced by
 * torch_tensorrt.save(output_format="executorch") dispatches to it.
 */
class TensorRTBackend final : public ::executorch::runtime::BackendInterface {
 public:
  /// @return Whether a usable CUDA device and TensorRT runtime are present.
  bool is_available() const override;

  /// @brief Deserializes one engine from its processed blob into a handle.
  ::executorch::runtime::Result<::executorch::runtime::DelegateHandle*> init(
      ::executorch::runtime::BackendInitContext& context,
      ::executorch::runtime::FreeableBuffer* processed,
      ::executorch::runtime::ArrayRef<::executorch::runtime::CompileSpec> compile_specs) const override;

  /**
   * @brief Binds `args` and runs the engine, selecting the optimization profile
   * the calling thread's OptimizationProfileGuard asked for, on the CUDA stream
   * its executorch::extension::cuda::CallerStreamGuard selected.
   *
   * Returns once the work is finished, whatever memory it was given, so outputs
   * are readable as soon as this returns. On a stream that is capturing a CUDA
   * graph the work is recorded instead, and runs when the graph is launched,
   * whichever thread began the capture, so do not share the selected stream
   * with a thread that may capture it. A call is refused with
   * Error::NotSupported before it records anything when it needs a larger
   * buffer of the delegate, a switch of optimization profile, other input
   * shapes than the last call that was not captured, or, on a GPU that does not
   * use the host's page tables, a copy from or to pageable host memory. A call
   * on the legacy default stream is refused too while another blocking stream
   * captures. GPU work a method recorded
   * before a refused call stays in the graph. Other calls that a capture
   * cannot take invalidate it; the backend README lists what a recording needs.
   * The stream in use must be on the engine's device, and calls on one handle
   * must not overlap each other or its destruction. Do not call this while a
   * replay of a graph that recorded a call of this handle may run, and do not
   * run two such replays at once. While such a graph is in use, every call of
   * this handle must keep the input shapes, buffer addresses and optimization
   * profile the graph recorded, or a replay returns a wrong answer with no
   * error. Every buffer passed in must stay alive and unchanged until this
   * returns, and for a recorded call, alive while the graph is in use and
   * unchanged while a replay may run. Freeing one while the call runs is not
   * detectable here or anywhere below, and returns a plausible wrong answer
   * rather than an error. A replay of a recorded call writes through the
   * addresses it recorded, so after a buffer is freed it overwrites whatever
   * took that memory, or can leave the CUDA context unusable.
   *
   * With the shared activation scratch pool (kSharedActivationScratchKey) one
   * buffer per device backs every context created while the option was on. What
   * a caller has to know:
   *   - Calls on two such handles on one device are serialized at submission.
   *     The backend does that itself, with a per-device lock held across the
   *     enqueue, and on a GPU without 64-bit stream memory operations until the
   *     call has finished. A handle loaded with the option off keeps its own
   *     scratch, and so does one whose engine needs no activation scratch under
   *     any shape; neither is affected.
   *   - A call can wait on the host for pooled work submitted earlier on that
   *     device, and a call that grows the pool can wait for an unbounded amount
   *     of it. If the caller parks work that only the caller will release once
   *     execute() returns, the call does not return. Do not hold a pooled call
   *     behind something it has to come back to release.
   *   - A handle that claims pooled scratch refuses a capturing selected
   *     stream with Error::NotSupported, and so does one that replays CUDA
   *     graphs of its own (kCudaGraphsKey). Any other handle can be recorded
   *     into a graph captured on the selected stream when it meets the
   *     conditions the backend README lists. Other streams are not checked,
   *     except that a call on the legacy default stream is refused while
   *     another blocking stream captures.
   *     Do not overlap execution with a Global capture of another stream on
   *     any thread or a ThreadLocal one on the calling thread, even with the
   *     option off or with an engine that needs no scratch: the call can
   *     invalidate it.
   *   - cudaDeviceReset() invalidates the pool without emptying it, and the next
   *     call on that device uses what it destroyed. There is no guard: do not
   *     reset a device this backend has run a pooled engine on.
   *   - Pool failures share error codes with other failures in execute().
   *     Error::NotSupported can also mean an output resize was refused, or
   *     that an unpooled call on a capturing stream was refused, as described
   *     above. Error::InvalidProgram can also mean the query of whether the
   *     stream is capturing failed, pooled or not. Error::Internal can mean
   *     handoff event creation, cudaFree(nullptr), or the final stream
   *     synchronization failed. The CUDA call can fail because
   *     of a capture or an earlier device fault. Check the error log for the
   *     cause.
   *
   * The mechanism behind all of that, the measurements, and which calls grow
   * the pool are in the backend README rather than here.
   */
  ::executorch::runtime::Error execute(
      ::executorch::runtime::BackendExecutionContext& context,
      ::executorch::runtime::DelegateHandle* handle,
      ::executorch::runtime::Span<::executorch::runtime::EValue*> args) const override;

  /**
   * @brief Applies the runtime backend options a caller passes to
   * `executorch::runtime::set_option("TensorRTBackend", ...)` (use
   * `"TensorRTRTXBackend"` for an RTX build).
   *
   * The keys read are kSharedActivationScratchKey and kCudaGraphsKey, both
   * booleans. A kCudaGraphsKey load option wins over this one, and an explicit
   * false refuses a saved true. kSharedEnginesKey is load-only and is rejected
   * here.
   */
  ::executorch::runtime::Error set_option(
      ET_UNUSED ::executorch::runtime::BackendOptionContext& context,
      const ::executorch::runtime::Span<::executorch::runtime::BackendOption>& backend_options) override;

  /// @brief Releases the handle. execute() waited for every call it did not record,
  /// and every CUDA graph that recorded one must be out of use first.
  void destroy(::executorch::runtime::DelegateHandle* handle) const override;

 private:
  static nvinfer1::IRuntime* shared_runtime();
  friend nvinfer1::IRuntime* shared_runtime_for_testing();
};

/**
 * @brief Selects, for the calling thread, which TensorRT optimization profile
 * the delegate runs; scope it around Module::forward() / Module::execute().
 *
 * A profile is identified by its index in the export-time profile list, so name
 * them to match whatever the exporter declared:
 *
 * @code
 * constexpr int32_t kDecodeProfile = 0;  // export order: decode first,
 * constexpr int32_t kPrefillProfile = 1; // then prefill
 *
 * executorch::extension::Module module("model.pte");
 * {
 *   OptimizationProfileGuard profile_guard(kPrefillProfile);
 *   auto result = module.forward(prefill_inputs);
 * }
 * @endcode
 *
 * The guard records a request for the current thread and does nothing else: it
 * never inspects the Module, Method, or delegate handles, and never calls
 * TensorRT. Each TensorRT delegate reads the request inside its own execute(),
 * where the engine, its lock, and the execution stream are already available,
 * and switches there. Without a guard every delegate runs profile 0.
 *
 * The torch-tensorrt-executorch-runtime wheel ships no headers and, on Windows,
 * does not export this class, so selecting a profile needs the source tree or the
 * release tarball.
 *
 * Composes with executorch::extension::cuda::CallerStreamGuard, which is
 * orthogonal: the stream guard says where the GPU work runs, this one says which
 * profile it runs under. A switch is issued on whichever stream execute()
 * selected.
 *
 * Contract: construct the guard on the thread that calls forward()/execute()
 * (ExecuTorch does not support concurrent execution of one Module anyway).
 * Nested guards restore the enclosing request on scope exit.
 *
 * One execution sees one consistent request, but several TensorRT engines in a
 * method apply it independently as they run. TensorRT offers no way to undo a
 * switch, so if a later engine rejects the request (a pinned index it does not
 * have, or no profile matching its inputs) it returns an error with earlier
 * engines already switched.
 *
 * @warning The index is delivered to every TensorRT delegate in the method, and
 * each one resolves it against its own profile list. Nothing makes index 1 mean
 * the same thing in two engines: if a `.pte` contains two engines compiled from
 * different profile lists, one index can select prefill in one and decode in the
 * other. Pin by index only when the engines were built from a single profile
 * list, or when the `.pte` holds one TensorRT engine. An engine with a single
 * profile is the benign case -- it runs profile 0 and logs that the pin did
 * nothing -- while a multi-profile engine that lacks the index fails the
 * execution.
 *
 * @warning Name the guard. A discarded temporary is destroyed at the end of the
 * full-expression that made it, restoring the enclosing request before
 * forward() is ever called, so the execution runs profile 0 rather than the one
 * asked for:
 *
 * @code
 * OptimizationProfileGuard{kPrefillProfile};         // no-op, guard already dead
 * OptimizationProfileGuard::automatic();             // no-op, guard already dead
 * OptimizationProfileGuard guard(kPrefillProfile);   // correct
 * auto guard = OptimizationProfileGuard::automatic(); // correct
 * @endcode
 *
 * (The braces on the first line are load-bearing: written with parentheses it
 * is a declaration of a variable named `kPrefillProfile`, not a temporary.)
 *
 * Both mistakes are compiler warnings rather than a silently mistuned
 * execution: the pinning constructor and automatic() are each [[nodiscard]]
 * individually, because GCC applies a class-level [[nodiscard]] only to
 * returned values, not to a discarded constructor temporary.
 */
class [[nodiscard]] OptimizationProfileGuard {
 public:
  /**
   * @brief Pin an exact profile by its export-time index.
   *
   * An index this engine does not have is reported by execute(), not here, since
   * the guard never sees the engine; that is deliberate, so a computed index
   * (say -1 from a failed lookup) surfaces as an error rather than quietly
   * meaning something else.
   *
   * @param profile_index Position in the export-time profile list.
   */
  [[nodiscard]] explicit OptimizationProfileGuard(int32_t profile_index);

  /**
   * @brief Pin using any other integer spelling of an index.
   *
   * An index arrives as int64_t from TRTEngine::set_active_profile and as size_t
   * from a container. Without this overload the deleted bool constructor would
   * make those spellings ambiguous rather than converting, since narrowing to
   * int32_t and converting to bool rank equally. An index outside the int32_t
   * range is pinned as -1, so execute() rejects it like any other index the
   * engine lacks instead of it wrapping onto a real profile.
   *
   * @param profile_index Position in the export-time profile list.
   */
  template <
      typename T,
      typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<std::remove_cv_t<T>, bool>>>
  [[nodiscard]] explicit OptimizationProfileGuard(T profile_index)
      : OptimizationProfileGuard(to_profile_index(profile_index)) {}

  /// @brief Rejected so that OptimizationProfileGuard(true) cannot become index 1.
  OptimizationProfileGuard(bool) = delete;

  /**
   * @brief Have each delegate choose from the runtime input shapes instead of
   * being told an index.
   *
   * Named rather than a sentinel index so it cannot collide with a computed one:
   *
   * @code
   * auto profile_guard = OptimizationProfileGuard::automatic();
   * @endcode
   *
   * @return A guard that must be bound to a name; discarding it selects nothing.
   */
  [[nodiscard]] static OptimizationProfileGuard automatic();

  ~OptimizationProfileGuard();
  OptimizationProfileGuard(const OptimizationProfileGuard&) = delete;
  OptimizationProfileGuard& operator=(const OptimizationProfileGuard&) = delete;

 private:
  struct AutoTag {};
  explicit OptimizationProfileGuard(AutoTag);

  ProfileRequest prev_request_;
  int32_t prev_index_;
};

} // namespace executorch_backend
} // namespace torch_tensorrt
