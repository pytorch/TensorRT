/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "NvInferPlugin.h"
#include "NvInferPluginUtils.h"
#include "NvInferVersion.h"
#include "core/plugins/impl/compiled_kernel_plugin.h"
#include "core/plugins/impl/interpolate_plugin.h"
#include "core/plugins/impl/normalize_plugin.h"
// ScatterAdd plugin is not available on Jetpack (TRT 10.3.x / L4T) or TRT-RTX builds
#if NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR > 3)
#include "core/plugins/impl/scatter_add_plugin.h"
#endif
#include "core/plugins/plugins.h"
#include "core/util/prelude.h"

namespace torch_tensorrt {
namespace core {
namespace plugins {
namespace impl {

// Main registry for all flavours of plugins (eg: TRT plugins, Torch-TensorRT opensourced plugins)
class TorchTRTPluginRegistry {
 public:
  TorchTRTPluginRegistry() {
    // register libNvInferPlugins and Torch-TensorRT plugins
    // torch_tensorrt_logger logging level is set to kERROR and reset back to kDEBUG.
    // This is because initLibNvInferPlugins initializes only a subset of plugins and logs them.
    // Plugins outside this subset in TensorRT are not being logged in this. So temporarily we disable this to prevent
    // multiple logging of same plugins. To provide a clear list of all plugins, we iterate through getPluginRegistry()
    // where it prints the list of all the plugins registered in TensorRT with their namespaces.
    plugin_logger.set_reportable_log_level(util::logging::LogLevel::kERROR);
    initLibNvInferPlugins(&plugin_logger, "");
    plugin_logger.set_reportable_log_level(util::logging::get_logger().get_reportable_log_level());
    if (!registerCompiledKernelPlugin()) {
      plugin_logger.log(util::logging::LogLevel::kERROR, "Could not register the CompiledKernel plugin");
    }

    int numCreators = 0;
    auto pluginsList = getPluginRegistry()->getAllCreators(&numCreators);
    for (int k = 0; k < numCreators; ++k) {
      if (!pluginsList[k]) {
        plugin_logger.log(util::logging::LogLevel::kDEBUG, "Plugin creator for plugin " + str(k) + " is a nullptr");
        continue;
      }
      auto interface_info = pluginsList[k]->getInterfaceInfo();
      plugin_logger.log(
          util::logging::LogLevel::kDEBUG,
          "Registered plugin creator interface - " + std::string(interface_info.kind) + " v" +
              str(interface_info.major) + "." + str(interface_info.minor));
    }
    plugin_logger.log(util::logging::LogLevel::kDEBUG, "Total number of plugins registered: " + str(numCreators));
  }

 public:
  util::logging::TorchTRTLogger plugin_logger = util::logging::TorchTRTLogger(
      "[Torch-TensorRT Plugins Context] - ",
      util::logging::get_logger().get_reportable_log_level(),
      util::logging::get_logger().get_is_colored_output_on());
};

namespace {
static TorchTRTPluginRegistry plugin_registry;
}

} // namespace impl
} // namespace plugins
} // namespace core
} // namespace torch_tensorrt
