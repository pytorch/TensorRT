/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "core/plugins/impl/compiled_kernel_plugin.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// The plugin loads its kernels with the CUDA runtime's library API, which CUDA 12.8 added. Older toolkits,
// such as JetPack 6's CUDA 12.6, build without the plugin.
#if CUDART_VERSION >= 12080
#include <cudaTypedefs.h>
#endif

namespace torch_tensorrt {
namespace core {
namespace plugins {
namespace impl {

#if CUDART_VERSION >= 12080

namespace {

using namespace nvinfer1;

constexpr char const* kPLUGIN_NAME = "CompiledKernel";
constexpr char const* kPLUGIN_VERSION = "1";
constexpr char const* kPLUGIN_NAMESPACE = "torch_tensorrt";

// An expression node is (op, a, b). A non-negative op is the DimensionOperation applied to nodes a and b,
// which come earlier in the list. These two are its leaves.
constexpr int64_t kCONSTANT = -1; // the value a
constexpr int64_t kINPUT_DIM = -2; // dimension b of input a

void appendPart(std::string& text, char const* part) {
  text += part;
}

void appendPart(std::string& text, std::string const& part) {
  text += part;
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
void appendPart(std::string& text, T part) {
  text += std::to_string(part);
}

// Joins the message's parts here rather than at the call, so that logging from a noexcept method cannot throw.
template <typename... Parts>
void logError(Parts const&... parts) noexcept {
  try {
    if (ILogger* logger = ::getLogger()) {
      std::string message = std::string(kPLUGIN_NAME) + " plugin: ";
      (appendPart(message, parts), ...);
      logger->log(ILogger::Severity::kERROR, message.c_str());
    }
  } catch (...) {
  }
}

// Logs the exception being handled; call it only from a catch block. A noexcept method catches every exception,
// because one that escapes it ends the process.
void logCurrentException() noexcept {
  try {
    throw;
  } catch (std::exception const& e) {
    logError(e.what());
  } catch (...) {
    logError("an exception that is not a std::exception");
  }
}

bool cudaCheck(cudaError_t status, char const* what) noexcept {
  if (status == cudaSuccess) {
    return true;
  }
  // Clears the error, so it is not reported again by an unrelated later call.
  cudaGetLastError();
  logError(what, " failed: ", cudaGetErrorString(status));
  return false;
}

template <typename Function>
Function driverFunction(char const* name, unsigned int version) noexcept {
  void* function = nullptr;
  cudaDriverEntryPointQueryResult found{};
  if (cudaGetDriverEntryPointByVersion(name, &function, version, cudaEnableDefault, &found) != cudaSuccess ||
      found != cudaDriverEntryPointSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  return reinterpret_cast<Function>(function);
}

// The id of the CUDA context current on this thread. Unlike the context's handle, it is never reused.
bool currentContextId(unsigned long long& id) noexcept {
  static auto const get_current = driverFunction<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent", 4000);
  static auto const get_id = driverFunction<PFN_cuCtxGetId_v12000>("cuCtxGetId", 12000);
  CUcontext context = nullptr;
  if (get_current == nullptr || get_id == nullptr || get_current(&context) != CUDA_SUCCESS || context == nullptr ||
      get_id(context, &id) != CUDA_SUCCESS) {
    logError("reading the current CUDA context failed");
    return false;
  }
  return true;
}

// What the plugin's fields describe.
struct KernelSpec {
  std::string ptx;
  std::string kernel_name;
  std::vector<int32_t> block; // x, y, z
  int32_t shared_mem{0};
  std::vector<int32_t> input_types; // DataType of each input
  std::vector<int32_t> output_types; // DataType of each output
  std::vector<int64_t> nodes; // (op, a, b) per expression node
  std::vector<int32_t> output_dims; // per output, its rank and then the node of each dimension
  std::vector<int32_t> grid; // the nodes of grid x, y and z
  std::vector<int32_t> int32_args; // the node of each int32 kernel argument
  int32_t null_args{0}; // pointer arguments after the outputs, passed as null
};

template <typename T>
void copyField(PluginField const& field, std::vector<T>& out) {
  auto const* data = static_cast<T const*>(field.data);
  out.assign(data, data + field.length);
}

// A kCHAR field's length may or may not count a terminating null.
void copyField(PluginField const& field, std::string& out) {
  auto const* data = static_cast<char const*>(field.data);
  out.assign(data, std::find(data, data + field.length, '\0'));
}

void copyField(PluginField const& field, int32_t& out) {
  out = *static_cast<int32_t const*>(field.data);
}

struct FieldDesc {
  char const* name;
  PluginFieldType type;
  void (*copy)(PluginField const&, KernelSpec&);
  bool scalar{false};
};

constexpr FieldDesc kFIELDS[] = {
    {"ptx", PluginFieldType::kCHAR, [](PluginField const& f, KernelSpec& s) { copyField(f, s.ptx); }},
    {"kernel_name", PluginFieldType::kCHAR, [](PluginField const& f, KernelSpec& s) { copyField(f, s.kernel_name); }},
    {"block", PluginFieldType::kINT32, [](PluginField const& f, KernelSpec& s) { copyField(f, s.block); }},
    {"shared_mem",
     PluginFieldType::kINT32,
     [](PluginField const& f, KernelSpec& s) { copyField(f, s.shared_mem); },
     true},
    {"input_types", PluginFieldType::kINT32, [](PluginField const& f, KernelSpec& s) { copyField(f, s.input_types); }},
    {"output_types",
     PluginFieldType::kINT32,
     [](PluginField const& f, KernelSpec& s) { copyField(f, s.output_types); }},
    {"nodes", PluginFieldType::kINT64, [](PluginField const& f, KernelSpec& s) { copyField(f, s.nodes); }},
    {"output_dims", PluginFieldType::kINT32, [](PluginField const& f, KernelSpec& s) { copyField(f, s.output_dims); }},
    {"grid", PluginFieldType::kINT32, [](PluginField const& f, KernelSpec& s) { copyField(f, s.grid); }},
    {"int32_args", PluginFieldType::kINT32, [](PluginField const& f, KernelSpec& s) { copyField(f, s.int32_args); }},
    {"null_args",
     PluginFieldType::kINT32,
     [](PluginField const& f, KernelSpec& s) { copyField(f, s.null_args); },
     true},
};
constexpr int32_t kNUM_FIELDS = sizeof(kFIELDS) / sizeof(kFIELDS[0]);

bool parseFields(PluginFieldCollection const* fc, KernelSpec& spec, std::string& error) {
  if (fc == nullptr) {
    error = "no fields";
    return false;
  }
  std::vector<bool> seen(kNUM_FIELDS, false);
  for (int32_t i = 0; i < fc->nbFields; ++i) {
    PluginField const& field = fc->fields[i];
    if (field.name == nullptr) {
      error = "a field has no name";
      return false;
    }
    int32_t index = 0;
    while (index < kNUM_FIELDS && std::strcmp(field.name, kFIELDS[index].name) != 0) {
      ++index;
    }
    if (index == kNUM_FIELDS) {
      error = std::string("unknown field ") + field.name;
      return false;
    }
    FieldDesc const& desc = kFIELDS[index];
    if (field.type != desc.type || field.length < 0 || (field.length > 0 && field.data == nullptr) ||
        (desc.scalar && field.length != 1)) {
      error = std::string("field ") + field.name + " has the wrong type or length";
      return false;
    }
    seen[index] = true;
    desc.copy(field, spec);
  }
  for (int32_t index = 0; index < kNUM_FIELDS; ++index) {
    if (!seen[index]) {
      error = std::string("missing field ") + kFIELDS[index].name;
      return false;
    }
  }
  return true;
}

bool validate(KernelSpec const& spec, std::string& error) {
  auto const fail = [&error](std::string message) {
    error = std::move(message);
    return false;
  };
  if (spec.ptx.empty()) {
    return fail("ptx is empty");
  }
  if (spec.kernel_name.empty()) {
    return fail("kernel_name is empty");
  }
  if (spec.block.size() != 3 || spec.block[0] < 1 || spec.block[0] > 1024 || spec.block[1] < 1 ||
      spec.block[1] > 1024 || spec.block[2] < 1 || spec.block[2] > 64 ||
      spec.block[0] * spec.block[1] * spec.block[2] > 1024) {
    return fail("block must be 3 positive sizes of at most 1024, 1024 and 64, and 1024 threads in all");
  }
  if (spec.shared_mem < 0 || spec.null_args < 0) {
    return fail("shared_mem and null_args must not be negative");
  }
  if (spec.output_types.empty()) {
    return fail("the kernel needs an output");
  }
  for (std::vector<int32_t> const* types : {&spec.input_types, &spec.output_types}) {
    for (int32_t type : *types) {
      if (type < 0 || type >= EnumMax<DataType>()) {
        return fail("invalid data type " + std::to_string(type));
      }
    }
  }
  if (spec.nodes.size() % 3 != 0) {
    return fail("nodes must hold 3 values per node");
  }
  int64_t const num_nodes = static_cast<int64_t>(spec.nodes.size() / 3);
  for (int64_t node = 0; node < num_nodes; ++node) {
    int64_t const op = spec.nodes[3 * node];
    int64_t const a = spec.nodes[3 * node + 1];
    int64_t const b = spec.nodes[3 * node + 2];
    bool const valid = op == kCONSTANT ||
        (op == kINPUT_DIM && a >= 0 && a < static_cast<int64_t>(spec.input_types.size()) && b >= 0 &&
         b < Dims::MAX_DIMS) ||
        (op >= 0 && op < EnumMax<DimensionOperation>() && a >= 0 && a < node && b >= 0 && b < node);
    if (!valid) {
      return fail("invalid expression node " + std::to_string(node));
    }
  }
  auto const valid_node = [num_nodes](int32_t node) { return node >= 0 && node < num_nodes; };
  size_t position = 0;
  for (size_t output = 0; output < spec.output_types.size(); ++output) {
    if (position >= spec.output_dims.size()) {
      return fail("output_dims describes too few outputs");
    }
    int32_t const rank = spec.output_dims[position++];
    if (rank < 0 || rank > Dims::MAX_DIMS || position + rank > spec.output_dims.size()) {
      return fail("invalid rank of output " + std::to_string(output));
    }
    for (int32_t dim = 0; dim < rank; ++dim) {
      if (!valid_node(spec.output_dims[position++])) {
        return fail("invalid dimension of output " + std::to_string(output));
      }
    }
  }
  if (position != spec.output_dims.size()) {
    return fail("output_dims describes too many outputs");
  }
  if (spec.grid.size() != 3) {
    return fail("grid must name 3 nodes");
  }
  for (std::vector<int32_t> const* nodes : {&spec.grid, &spec.int32_args}) {
    for (int32_t node : *nodes) {
      if (!valid_node(node)) {
        return fail("grid or int32_args names an invalid node");
      }
    }
  }
  return true;
}

// Computes x op y as TensorRT does, and returns false where the result does not fit in int64.
bool apply(DimensionOperation op, int64_t x, int64_t y, int64_t& result) {
  constexpr int64_t kMAX = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMIN = std::numeric_limits<int64_t>::min();
  switch (op) {
    case DimensionOperation::kSUM:
      if ((y > 0 && x > kMAX - y) || (y < 0 && x < kMIN - y)) {
        return false;
      }
      result = x + y;
      return true;
    case DimensionOperation::kSUB:
      if ((y < 0 && x > kMAX + y) || (y > 0 && x < kMIN + y)) {
        return false;
      }
      result = x - y;
      return true;
    case DimensionOperation::kPROD:
      if (x != 0 && y != 0 && (x > 0 ? (y > 0 ? x > kMAX / y : y < kMIN / x) : (y > 0 ? x < kMIN / y : x < kMAX / y))) {
        return false;
      }
      result = x * y;
      return true;
    case DimensionOperation::kMAX:
      result = x > y ? x : y;
      return true;
    case DimensionOperation::kMIN:
      result = x < y ? x : y;
      return true;
    case DimensionOperation::kEQUAL:
      result = x == y;
      return true;
    case DimensionOperation::kLESS:
      result = x < y;
      return true;
    case DimensionOperation::kFLOOR_DIV:
    case DimensionOperation::kCEIL_DIV: {
      if (x == kMIN && y == -1) {
        return false;
      }
      int64_t quotient = x / y;
      bool const inexact = quotient * y != x;
      if (op == DimensionOperation::kFLOOR_DIV) {
        quotient -= inexact && ((x < 0) != (y < 0));
      } else {
        quotient += inexact && ((x < 0) == (y < 0));
      }
      result = quotient;
      return true;
    }
  }
  return false;
}

// Computes x op y as apply does, and logs why where it cannot.
bool compute(DimensionOperation op, int64_t x, int64_t y, int64_t& result) {
  if ((op == DimensionOperation::kFLOOR_DIV || op == DimensionOperation::kCEIL_DIV) && y == 0) {
    logError("an expression divides by zero");
    return false;
  }
  if (!apply(op, x, y, result)) {
    logError("an expression overflows int64");
    return false;
  }
  return true;
}

bool evaluate(KernelSpec const& spec, PluginTensorDesc const* inputs, int32_t nb_inputs, std::vector<int64_t>& values) {
  size_t const num_nodes = spec.nodes.size() / 3;
  values.resize(num_nodes);
  for (size_t node = 0; node < num_nodes; ++node) {
    int64_t const op = spec.nodes[3 * node];
    int64_t const a = spec.nodes[3 * node + 1];
    int64_t const b = spec.nodes[3 * node + 2];
    if (op == kCONSTANT) {
      values[node] = a;
      continue;
    }
    if (op == kINPUT_DIM) {
      if (a >= nb_inputs || b >= inputs[a].dims.nbDims) {
        logError("an expression reads a dimension the input does not have");
        return false;
      }
      values[node] = inputs[a].dims.d[b];
      continue;
    }
    if (!compute(static_cast<DimensionOperation>(op), values[a], values[b], values[node])) {
      return false;
    }
  }
  return true;
}

// One CUDA library per distinct kernel in the process. Every layer of an engine that runs the same
// kernel shares it, so the driver compiles its PTX once rather than once per layer.
class LoadedKernel {
 public:
  static std::shared_ptr<LoadedKernel> get(std::string const& ptx, std::string const& kernel_name) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<LoadedKernel>> loaded;
    std::string key = kernel_name;
    key.push_back('\0');
    key += ptx;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto entry = loaded.begin(); entry != loaded.end();) {
      entry = entry->second.expired() ? loaded.erase(entry) : std::next(entry);
    }
    std::shared_ptr<LoadedKernel> kernel = loaded[key].lock();
    if (kernel == nullptr) {
      cudaLibrary_t library = nullptr;
      if (!cudaCheck(
              cudaLibraryLoadData(&library, ptx.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0),
              "loading the kernel's PTX")) {
        return nullptr;
      }
      cudaKernel_t function = nullptr;
      if (!cudaCheck(cudaLibraryGetKernel(&function, library, kernel_name.c_str()), "finding the kernel")) {
        cudaLibraryUnload(library);
        return nullptr;
      }
      kernel = std::make_shared<LoadedKernel>(library, function);
      loaded[key] = kernel;
    }
    return kernel;
  }

  LoadedKernel(cudaLibrary_t library, cudaKernel_t kernel) : library_(library), kernel_(kernel) {}
  LoadedKernel(LoadedKernel const&) = delete;
  LoadedKernel& operator=(LoadedKernel const&) = delete;
  ~LoadedKernel() {
    // At process exit the CUDA runtime can already be gone, and there is nothing to do about it then.
    cudaLibraryUnload(library_);
  }

  void const* function() const {
    return reinterpret_cast<void const*>(kernel_);
  }

  // Loads the kernel into the current CUDA context and opts it in to shared_mem bytes of dynamic shared
  // memory there. An opt-in covers only the current device, and with the CUDA 12 runtime only the current
  // context, so it is tracked per context. Also returns the size of each of the kernel's parameters.
  bool prepare(int32_t shared_mem, std::vector<size_t>& param_sizes) {
    std::lock_guard<std::mutex> lock(mutex_);
    cudaFuncAttributes attributes{};
    unsigned long long context = 0;
    if (!cudaCheck(cudaFuncGetAttributes(&attributes, function()), "loading the kernel") ||
        !currentContextId(context)) {
      return false;
    }
    if (!param_sizes_read_) {
      size_t offset = 0;
      size_t size = 0;
      while (cudaFuncGetParamInfo(function(), param_sizes_.size(), &offset, &size) == cudaSuccess) {
        param_sizes_.push_back(size);
      }
      // The call past the last parameter fails, and that is how the loop ends.
      cudaGetLastError();
      param_sizes_read_ = true;
    }
    param_sizes = param_sizes_;
    auto const prepared = prepared_.find(context);
    if (prepared != prepared_.end() && prepared->second >= shared_mem) {
      return true;
    }
    int device = 0;
    int limit = 0;
    if (!cudaCheck(cudaGetDevice(&device), "reading the current device") ||
        !cudaCheck(
            cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
            "reading the device's shared memory limit")) {
      return false;
    }
    if (attributes.sharedSizeBytes + shared_mem > static_cast<size_t>(limit)) {
      logError(
          "the kernel needs " + std::to_string(attributes.sharedSizeBytes) + " bytes of static and " +
          std::to_string(shared_mem) + " bytes of dynamic shared memory, but the device allows a block " +
          std::to_string(limit));
      return false;
    }
    // Without opting in, a kernel may use 48 KiB of shared memory minus its static shared memory.
    if (shared_mem > attributes.maxDynamicSharedSizeBytes &&
        !cudaCheck(
            cudaFuncSetAttribute(function(), cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem),
            "opting the kernel in to more dynamic shared memory")) {
      return false;
    }
    prepared_[context] = shared_mem;
    return true;
  }

 private:
  cudaLibrary_t library_;
  cudaKernel_t kernel_;
  std::mutex mutex_;
  bool param_sizes_read_{false};
  std::vector<size_t> param_sizes_;
  std::unordered_map<unsigned long long, int32_t> prepared_; // per context id, the shared memory opted in to
};

class CompiledKernelPlugin : public IPluginV3,
                             public IPluginV3OneCore,
                             public IPluginV3OneBuild,
                             public IPluginV3OneRuntime {
 public:
  explicit CompiledKernelPlugin(KernelSpec spec) : spec_(std::move(spec)) {
    setUp();
  }

  CompiledKernelPlugin(CompiledKernelPlugin const& other) : spec_(other.spec_), kernel_(other.kernel_) {
    setUp();
  }

  CompiledKernelPlugin& operator=(CompiledKernelPlugin const&) = delete;

  // IPluginV3

  IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
    switch (type) {
      case PluginCapabilityType::kCORE:
        return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD:
        return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME:
        return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }

  IPluginV3* clone() noexcept override {
    try {
      return new CompiledKernelPlugin(*this);
    } catch (...) {
      logCurrentException();
      return nullptr;
    }
  }

  // IPluginV3OneCore

  AsciiChar const* getPluginName() const noexcept override {
    return kPLUGIN_NAME;
  }

  AsciiChar const* getPluginVersion() const noexcept override {
    return kPLUGIN_VERSION;
  }

  AsciiChar const* getPluginNamespace() const noexcept override {
    return kPLUGIN_NAMESPACE;
  }

  // IPluginV3OneBuild

  int32_t configurePlugin(
      DynamicPluginTensorDesc const* /*in*/,
      int32_t nb_inputs,
      DynamicPluginTensorDesc const* /*out*/,
      int32_t nb_outputs) noexcept override {
    return matchesCounts(nb_inputs, nb_outputs) ? 0 : -1;
  }

  int32_t getOutputDataTypes(
      DataType* output_types,
      int32_t nb_outputs,
      DataType const* /*input_types*/,
      int32_t nb_inputs) const noexcept override {
    if (!matchesCounts(nb_inputs, nb_outputs)) {
      return -1;
    }
    for (int32_t i = 0; i < nb_outputs; ++i) {
      output_types[i] = static_cast<DataType>(spec_.output_types[i]);
    }
    return 0;
  }

  int32_t getOutputShapes(
      DimsExprs const* inputs,
      int32_t nb_inputs,
      DimsExprs const* /*shape_inputs*/,
      int32_t /*nb_shape_inputs*/,
      DimsExprs* outputs,
      int32_t nb_outputs,
      IExprBuilder& expr_builder) noexcept override {
    if (!matchesCounts(nb_inputs, nb_outputs)) {
      return -1;
    }
    size_t const num_nodes = spec_.nodes.size() / 3;
    std::vector<IDimensionExpr const*> values;
    try {
      values.resize(num_nodes);
    } catch (...) {
      logCurrentException();
      return -1;
    }
    for (size_t node = 0; node < num_nodes; ++node) {
      int64_t const op = spec_.nodes[3 * node];
      int64_t const a = spec_.nodes[3 * node + 1];
      int64_t const b = spec_.nodes[3 * node + 2];
      if (op == kCONSTANT) {
        values[node] = expr_builder.constant(a);
      } else if (op == kINPUT_DIM) {
        if (b >= inputs[a].nbDims) {
          logError("an expression reads a dimension the input does not have");
          return -1;
        }
        values[node] = inputs[a].d[b];
      } else if (values[a]->isConstant() && values[b]->isConstant()) {
        // TensorRT would fold these itself, and its INT64_MIN / -1 raises SIGFPE.
        int64_t result = 0;
        if (!compute(
                static_cast<DimensionOperation>(op),
                values[a]->getConstantValue(),
                values[b]->getConstantValue(),
                result)) {
          return -1;
        }
        values[node] = expr_builder.constant(result);
      } else {
        values[node] = expr_builder.operation(static_cast<DimensionOperation>(op), *values[a], *values[b]);
      }
      if (values[node] == nullptr) {
        return -1;
      }
    }
    size_t position = 0;
    for (int32_t output = 0; output < nb_outputs; ++output) {
      int32_t const rank = spec_.output_dims[position++];
      outputs[output].nbDims = rank;
      for (int32_t dim = 0; dim < rank; ++dim) {
        outputs[output].d[dim] = values[spec_.output_dims[position++]];
      }
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t pos,
      DynamicPluginTensorDesc const* in_out,
      int32_t nb_inputs,
      int32_t nb_outputs) noexcept override {
    if (!matchesCounts(nb_inputs, nb_outputs) || pos < 0 || pos >= nb_inputs + nb_outputs) {
      return false;
    }
    int32_t const expected = pos < nb_inputs ? spec_.input_types[pos] : spec_.output_types[pos - nb_inputs];
    return in_out[pos].desc.format == TensorFormat::kLINEAR && in_out[pos].desc.type == static_cast<DataType>(expected);
  }

  int32_t getNbOutputs() const noexcept override {
    return static_cast<int32_t>(spec_.output_types.size());
  }

  // IPluginV3OneRuntime

  int32_t onShapeChange(
      PluginTensorDesc const* in,
      int32_t nb_inputs,
      PluginTensorDesc const* /*out*/,
      int32_t nb_outputs) noexcept override {
    if (!matchesCounts(nb_inputs, nb_outputs)) {
      return -1;
    }
    try {
      if (!evaluate(spec_, in, nb_inputs, values_)) {
        return -1;
      }
    } catch (...) {
      logCurrentException();
      return -1;
    }
    int64_t grid[3];
    for (int32_t i = 0; i < 3; ++i) {
      grid[i] = values_[spec_.grid[i]];
      int64_t const limit = i == 0 ? std::numeric_limits<int32_t>::max() : 65535;
      if (grid[i] < 0 || grid[i] > limit) {
        logError("grid dimension ", i, " is ", grid[i], ", outside 0 to ", limit);
        return -1;
      }
    }
    // As Triton's launcher does, an empty grid launches nothing.
    empty_grid_ = grid[0] == 0 || grid[1] == 0 || grid[2] == 0;
    grid_ = dim3(
        static_cast<unsigned int>(grid[0]), static_cast<unsigned int>(grid[1]), static_cast<unsigned int>(grid[2]));
    for (size_t i = 0; i < spec_.int32_args.size(); ++i) {
      int64_t const value = values_[spec_.int32_args[i]];
      if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) {
        logError("int32 argument ", i, " is ", value, ", outside int32");
        return -1;
      }
      int32_args_[i] = static_cast<int32_t>(value);
    }
    return 0;
  }

  int32_t enqueue(
      PluginTensorDesc const* /*input_desc*/,
      PluginTensorDesc const* /*output_desc*/,
      void const* const* inputs,
      void* const* outputs,
      void* /*workspace*/,
      cudaStream_t stream) noexcept override {
    if (!prepared_) {
      logError("the kernel could not be loaded when TensorRT created the execution context");
      return -1;
    }
    if (empty_grid_) {
      return 0;
    }
    size_t const nb_inputs = spec_.input_types.size();
    for (size_t i = 0; i < nb_inputs; ++i) {
      pointers_[i] = inputs[i];
    }
    for (size_t i = 0; i < spec_.output_types.size(); ++i) {
      pointers_[nb_inputs + i] = outputs[i];
    }
    return cudaCheck(
               cudaLaunchKernel(
                   kernel_->function(), grid_, block_, params_.data(), static_cast<size_t>(spec_.shared_mem), stream),
               "launching the kernel")
        ? 0
        : -1;
  }

  IPluginV3* attachToContext(IPluginResourceContext* /*context*/) noexcept override {
    std::unique_ptr<CompiledKernelPlugin> plugin;
    try {
      plugin.reset(new CompiledKernelPlugin(*this));
    } catch (...) {
      logCurrentException();
      return nullptr;
    }
    // TensorRT creates the context in the CUDA context it runs in, so the kernel is loaded and opted in
    // here, and enqueue only launches it. TensorRT does not expect a null plugin, so a failure is logged
    // here and makes enqueue fail.
    plugin->prepared_ = plugin->prepare();
    return plugin.release();
  }

  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    return &field_collection_;
  }

 private:
  bool matchesCounts(int32_t nb_inputs, int32_t nb_outputs) const {
    return nb_inputs == static_cast<int32_t>(spec_.input_types.size()) &&
        nb_outputs == static_cast<int32_t>(spec_.output_types.size());
  }

  bool prepare() noexcept {
    try {
      if (kernel_ == nullptr) {
        kernel_ = LoadedKernel::get(spec_.ptx, spec_.kernel_name);
      }
      std::vector<size_t> param_sizes;
      if (kernel_ == nullptr || !kernel_->prepare(spec_.shared_mem, param_sizes)) {
        return false;
      }
      // cudaLaunchKernel reads as many parameters as the kernel declares, of the sizes it declares.
      if (param_sizes != param_sizes_) {
        auto const list = [](std::vector<size_t> const& sizes) {
          std::string text;
          for (size_t size : sizes) {
            text += (text.empty() ? "" : " ") + std::to_string(size);
          }
          return "[" + text + "]";
        };
        logError(
            "the kernel's parameters have the sizes " + list(param_sizes) +
            ", which do not match the fields' inputs, int32 arguments, outputs and null pointers " +
            list(param_sizes_));
        return false;
      }
    } catch (...) {
      logCurrentException();
      return false;
    }
    return true;
  }

  // Points the kernel's parameters at this plugin's own storage, which enqueue then fills in, so that it
  // allocates nothing. The order is TensorRT's AOT plugin order: inputs, int32 arguments, outputs, nulls.
  void setUp() {
    size_t const nb_pointers = spec_.input_types.size() + spec_.output_types.size() + spec_.null_args;
    pointers_.assign(nb_pointers, nullptr);
    int32_args_.assign(spec_.int32_args.size(), 0);
    params_.clear();
    for (size_t i = 0; i < spec_.input_types.size(); ++i) {
      params_.push_back(&pointers_[i]);
    }
    for (int32_t& value : int32_args_) {
      params_.push_back(&value);
    }
    for (size_t i = spec_.input_types.size(); i < nb_pointers; ++i) {
      params_.push_back(&pointers_[i]);
    }
    param_sizes_.assign(spec_.input_types.size(), sizeof(void*));
    param_sizes_.insert(param_sizes_.end(), int32_args_.size(), sizeof(int32_t));
    param_sizes_.insert(param_sizes_.end(), nb_pointers - spec_.input_types.size(), sizeof(void*));
    block_ = dim3(spec_.block[0], spec_.block[1], spec_.block[2]);

    fields_ = {
        PluginField("ptx", spec_.ptx.data(), PluginFieldType::kCHAR, static_cast<int32_t>(spec_.ptx.size())),
        PluginField(
            "kernel_name",
            spec_.kernel_name.data(),
            PluginFieldType::kCHAR,
            static_cast<int32_t>(spec_.kernel_name.size())),
        PluginField("block", spec_.block.data(), PluginFieldType::kINT32, 3),
        PluginField("shared_mem", &spec_.shared_mem, PluginFieldType::kINT32, 1),
        PluginField(
            "input_types",
            spec_.input_types.data(),
            PluginFieldType::kINT32,
            static_cast<int32_t>(spec_.input_types.size())),
        PluginField(
            "output_types",
            spec_.output_types.data(),
            PluginFieldType::kINT32,
            static_cast<int32_t>(spec_.output_types.size())),
        PluginField("nodes", spec_.nodes.data(), PluginFieldType::kINT64, static_cast<int32_t>(spec_.nodes.size())),
        PluginField(
            "output_dims",
            spec_.output_dims.data(),
            PluginFieldType::kINT32,
            static_cast<int32_t>(spec_.output_dims.size())),
        PluginField("grid", spec_.grid.data(), PluginFieldType::kINT32, 3),
        PluginField(
            "int32_args",
            spec_.int32_args.data(),
            PluginFieldType::kINT32,
            static_cast<int32_t>(spec_.int32_args.size())),
        PluginField("null_args", &spec_.null_args, PluginFieldType::kINT32, 1),
    };
    field_collection_.nbFields = static_cast<int32_t>(fields_.size());
    field_collection_.fields = fields_.data();
  }

  KernelSpec spec_;
  std::shared_ptr<LoadedKernel> kernel_;
  bool prepared_{false};
  std::vector<int64_t> values_;
  bool empty_grid_{false};
  dim3 grid_;
  dim3 block_;
  std::vector<void const*> pointers_;
  std::vector<int32_t> int32_args_;
  std::vector<void*> params_;
  std::vector<size_t> param_sizes_;
  std::vector<PluginField> fields_;
  PluginFieldCollection field_collection_{};
};

class CompiledKernelPluginCreator : public IPluginCreatorV3One {
 public:
  CompiledKernelPluginCreator() noexcept {
    for (int32_t i = 0; i < kNUM_FIELDS; ++i) {
      fields_[i] = PluginField(kFIELDS[i].name, nullptr, kFIELDS[i].type);
    }
    field_collection_.nbFields = kNUM_FIELDS;
    field_collection_.fields = fields_.data();
  }

  IPluginV3* createPlugin(AsciiChar const* /*name*/, PluginFieldCollection const* fc, TensorRTPhase /*phase*/) noexcept
      override {
    try {
      KernelSpec spec;
      std::string error;
      if (!parseFields(fc, spec, error) || !validate(spec, error)) {
        logError("invalid fields: " + error);
        return nullptr;
      }
      return new CompiledKernelPlugin(std::move(spec));
    } catch (...) {
      logCurrentException();
      return nullptr;
    }
  }

  PluginFieldCollection const* getFieldNames() noexcept override {
    return &field_collection_;
  }

  AsciiChar const* getPluginName() const noexcept override {
    return kPLUGIN_NAME;
  }

  AsciiChar const* getPluginVersion() const noexcept override {
    return kPLUGIN_VERSION;
  }

  AsciiChar const* getPluginNamespace() const noexcept override {
    return kPLUGIN_NAMESPACE;
  }

 private:
  std::array<PluginField, kNUM_FIELDS> fields_;
  PluginFieldCollection field_collection_{};
};

} // namespace

IPluginCreatorV3One* getCompiledKernelPluginCreator() noexcept {
  static CompiledKernelPluginCreator creator;
  return &creator;
}

bool registerCompiledKernelPlugin() noexcept {
  IPluginRegistry* registry = ::getPluginRegistry();
  if (registry == nullptr) {
    return false;
  }
  if (registry->getCreator(kPLUGIN_NAME, kPLUGIN_VERSION, kPLUGIN_NAMESPACE) != nullptr) {
    return true;
  }
  return registry->registerCreator(*getCompiledKernelPluginCreator(), kPLUGIN_NAMESPACE);
}

#else

nvinfer1::IPluginCreatorV3One* getCompiledKernelPluginCreator() noexcept {
  return nullptr;
}

bool registerCompiledKernelPlugin() noexcept {
  return true;
}

#endif

} // namespace impl
} // namespace plugins
} // namespace core
} // namespace torch_tensorrt
