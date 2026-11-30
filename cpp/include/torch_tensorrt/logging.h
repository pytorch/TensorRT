/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 * Copyright (c) NVIDIA Corporation.
 * All rights reserved.
 *
 * This library is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

/** @file logging.h
 * @brief Controls for the logger shared with the native TensorRT runtime.
 */

#include <string>
#include "torch_tensorrt/macros.h"

namespace torch_tensorrt {
namespace logging {
/**
 * @brief Message severity in increasing order of verbosity.
 */
enum Level {
  /// Only print messages for internal errors
  kINTERNAL_ERROR,
  /// Print all internal errors and errors (default)
  kERROR,
  /// Print warnings and errors
  kWARNING,
  /// Print all info, warnings and errors
  kINFO,
  /// Print all debug info, info, warnings and errors
  kDEBUG,
  /// Print all messages, including graph diagnostics when available
  kGRAPH,
};

/** @brief Return the prefix prepended to runtime log messages. */
TORCHTRT_API std::string get_logging_prefix();
/**
 * @brief Set the prefix prepended to runtime log messages.
 * @param prefix Prefix shared by application and native runtime messages.
 */
TORCHTRT_API void set_logging_prefix(std::string prefix);

/**
 * @brief Sets the level that logging information needs to be to be added to the
 * log
 *
 * @param lvl Most verbose severity to report. More severe messages are also logged.
 */
TORCHTRT_API void set_reportable_log_level(Level lvl);

/**
 * @brief Sets if logging prefix will be colored (helpful when debugging but not
 * always supported by terminal)
 *
 * @param colored_output_on Whether to color the logging prefix.
 */
TORCHTRT_API void set_is_colored_output_on(bool colored_output_on);

/**
 * @brief Get the current reportable log level
 *
 * @return The most verbose severity currently reported.
 */
TORCHTRT_API Level get_reportable_log_level();

/**
 * @brief Is colored output enabled?
 *
 * @return True if the logging prefix is colored.
 */
TORCHTRT_API bool get_is_colored_output_on();

/**
 * @brief Adds a message to the global log
 *
 * @param lvl Severity of the message.
 * @param msg Message to write to standard error if its severity is reportable.
 */
TORCHTRT_API void log(Level lvl, std::string msg);
} // namespace logging
} // namespace torch_tensorrt
