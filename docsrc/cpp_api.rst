C++ API
=======

C++ API reference for the Torch-TensorRT native runtime, generated from source
headers via Doxygen. Both ``torchtrt`` and ``torchtrt_runtime`` export these APIs.

.. note::

   Compile models with the Python Dynamo frontend via ``torch.compile`` or
   ``torch.export``. The TorchScript compiler and its C++ compilation APIs have
   been removed. The APIs below configure the Torch-TensorRT native runtime;
   self-contained AOTInductor packages using generated execution paths have
   their own runtime controls. Python callers can use :doc:`py_api/runtime`.

Native runtime controls
-----------------------

Include ``torch_tensorrt/torch_tensorrt.h`` for build information and CUDA device
selection, and ``torch_tensorrt/logging.h`` for the shared native runtime logger.
Execution controls are declared in ``torch_tensorrt/core/runtime/runtime.h``
under ``torch_tensorrt::core::runtime``:

* ``get_multi_device_safe_mode`` and ``set_multi_device_safe_mode`` control
  device compatibility checks and automatic device switching.
* ``CudaGraphsMode``, ``get_cudagraphs_mode``, and ``set_cudagraphs_mode`` select
  standard execution, per-subgraph capture, or whole-graph capture.
* ``RTDevice``, ``get_current_device``, and ``set_rt_device`` describe and select
  runtime devices.
* ``TRTEngine`` owns a deserialized TensorRT engine. Its ``runtime_settings``
  accessors use ``RuntimeSettings`` from
  ``torch_tensorrt/core/runtime/RuntimeSettings.h`` for per-engine configuration.

With CMake, use ``find_package(torchtrt REQUIRED)`` and link either ``torchtrt``
or ``torchtrt_runtime`` to inherit the installed include paths and dependencies.

Runtime types
-------------

The removed ``DataType``, ``TensorFormat``, ``Device``, and ``EngineCapability``
wrappers described TorchScript compiler inputs and build settings. The native
runtime uses the following types directly:

* ``at::Tensor`` and ``at::ScalarType`` describe tensor values and element types.
  TensorRT binding types use ``nvinfer1::DataType`` and
  ``nvinfer1::TensorFormat``; these are fixed by the serialized engine.
* ``RTDevice`` uses ``nvinfer1::DeviceType`` to represent GPU or DLA devices.
* ``TRTEngine::ResourceAllocationStrategy`` controls execution context memory
  allocation.
* ``RuntimeSettings`` retains ``DynamicShapesKernelSpecializationStrategy``,
  ``CudaGraphStrategy``, and ``RuntimeCacheHandle``. Kernel specialization and
  runtime caching apply to TensorRT-RTX builds.

These types remain available from the installed runtime headers and their
LibTorch and TensorRT dependencies. Compiler input specifications do not change
the dtype, layout, or capability of an already serialized engine.

Generated reference
-------------------

.. toctree::
   :maxdepth: 1

   _cpp_api/torch_tensort_cpp
