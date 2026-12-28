.. _mixed_precision:

Compile Mixed Precision models with Torch-TensorRT
===================================================
.. currentmodule:: torch_tensorrt.dynamo

.. automodule:: torch_tensorrt.dynamo
   :members:
   :undoc-members:
   :show-inheritance:

Explicit Typing
---------------

Consider the following PyTorch model which explicitly casts intermediate layer to run in FP16.

.. code-block:: python

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(10,10)
            self.linear2 = torch.nn.Linear(10,30).half()
            self.linear3 = torch.nn.Linear(30,40)

        def forward(self, x):
            x = self.linear1(x)
            x = x.to(torch.float16)
            x = self.linear2(x)
            x = x.to(torch.float32)
            x = self.linear3(x)
            return x


Before TensorRT 10.12, if we compile the above model using Torch-TensorRT with the following settings,
layer profiling logs indicate that all the layers are run in FP32. This is because old TensorRT picks
the kernels for layers which result in the best performance (i.e., weak typing in old TensorRT).

.. code-block:: python

    inputs = [torch.randn((1, 10), dtype=torch.float32).cuda()]
    mod = MyModule().eval().cuda()
    ep = torch.export.export(mod, tuple(inputs))
    trt_gm = torch_tensorrt.dynamo.compile(ep, arg_inputs=inputs)

    # Debug log info
    # Layers:
    # Name: __myl_MulSum_myl0_0, LayerType: kgen, Inputs: [ { Name: __mye116_dconst, Dimensions: [10,10], Format/Datatype: Float }, { Name: x, Dimensions: [10,1], Format/Datatype: Float }], Outputs: [ { Name: __myln_k_arg__bb1_2, Dimensions: [1,10], Format/Datatype: Float }], TacticName: __myl_MulSum_0xfa6c1858aea1b13b03f90165d7149ec6, StreamId: 0, Metadata:
    # Name: __myl_AddResMulSum_myl0_1, LayerType: kgen, Inputs: [ { Name: __mye131_dconst, Dimensions: [10,30], Format/Datatype: Float }, { Name: __myln_k_arg__bb1_2, Dimensions: [1,10], Format/Datatype: Float }, { Name: linear1/addmm_constant_0 _ linear1/addmm_add_broadcast_to_same_shape_lhs_broadcast_constantFloat, Dimensions: [1,10], Format/Datatype: Float }], Outputs: [ { Name: __myln_k_arg__bb1_3, Dimensions: [1,30], Format/Datatype: Float }], TacticName: __myl_AddResMulSum_0xb3915d7ebfe48be45b6d49083479e12f, StreamId: 0, Metadata:
    # Name: __myl_AddResMulSumAdd_myl0_2, LayerType: kgen, Inputs: [ { Name: __mye146_dconst, Dimensions: [30,40], Format/Datatype: Float }, { Name: linear3/addmm_2_constant_0 _ linear3/addmm_2_add_broadcast_to_same_shape_lhs_broadcast_constantFloat, Dimensions: [1,40], Format/Datatype: Float }, { Name: __myln_k_arg__bb1_3, Dimensions: [1,30], Format/Datatype: Float }, { Name: linear2/addmm_1_constant_0 _ linear2/addmm_1_add_broadcast_to_same_shape_lhs_broadcast_constantFloat, Dimensions: [1,30], Format/Datatype: Float }], Outputs: [ { Name: output0, Dimensions: [1,40], Format/Datatype: Float }], TacticName: __myl_AddResMulSumAdd_0xcdd0085ad25f5f45ac5fafb72acbffd6, StreamId: 0, Metadata:


Since TensorRT 10.12, TensorRT uses strong typing (explicit typing) by default, which means users must specify
the precision of the nodes in the model. For example, in the case above, we set ``linear2`` layer to run in FP16,
so if we compile the model with the following settings, the ``linear2`` layer will run in FP16 and other layers
will run in FP32 as shown in the following TensorRT logs:

.. code-block:: python

    inputs = [torch.randn((1, 10), dtype=torch.float32).cuda()]
    mod = MyModule().eval().cuda()
    ep = torch.export.export(mod, tuple(inputs))
    trt_gm = torch_tensorrt.dynamo.compile(ep, arg_inputs=inputs)

    # Debug log info
    # Layers:
    # Name: __myl_MulSumAddCas_myl0_0, LayerType: kgen, Inputs: [ { Name: linear1/addmm_constant_0 _ linear1/addmm_add_broadcast_to_same_shape_lhs_broadcast_constantFloat, Dimensions: [1,10], Format/Datatype: Float }, { Name: __mye112_dconst, Dimensions: [10,10], Format/Datatype: Float }, { Name: x, Dimensions: [10,1], Format/Datatype: Float }], Outputs: [ { Name: __myln_k_arg__bb1_2, Dimensions: [1,10], Format/Datatype: Half }], TacticName: __myl_MulSumAddCas_0xacf8f5dd9be2f3e7bb09cdddeac6c936, StreamId: 0, Metadata:
    # Name: __myl_ResMulSumAddCas_myl0_1, LayerType: kgen, Inputs: [ { Name: __mye127_dconst, Dimensions: [10,30], Format/Datatype: Half }, { Name: linear2/addmm_1_constant_0 _ linear2/addmm_1_add_broadcast_to_same_shape_lhs_broadcast_constantHalf, Dimensions: [1,30], Format/Datatype: Half }, { Name: __myln_k_arg__bb1_2, Dimensions: [1,10], Format/Datatype: Half }], Outputs: [ { Name: __myln_k_arg__bb1_3, Dimensions: [1,30], Format/Datatype: Float }], TacticName: __myl_ResMulSumAddCas_0x5a3b318b5a1c97b7d5110c0291481337, StreamId: 0, Metadata:
    # Name: __myl_ResMulSumAdd_myl0_2, LayerType: kgen, Inputs: [ { Name: __mye142_dconst, Dimensions: [30,40], Format/Datatype: Float }, { Name: linear3/addmm_2_constant_0 _ linear3/addmm_2_add_broadcast_to_same_shape_lhs_broadcast_constantFloat, Dimensions: [1,40], Format/Datatype: Float }, { Name: __myln_k_arg__bb1_3, Dimensions: [1,30], Format/Datatype: Float }], Outputs: [ { Name: output0, Dimensions: [1,40], Format/Datatype: Float }], TacticName: __myl_ResMulSumAdd_0x3fad91127c640fd6db771aa9cde67db0, StreamId: 0, Metadata:

Autocast
---------------

Weak typing behavior in TensorRT is deprecated. However mixed precision is a good way to maximize performance.
Therefore, in Torch-TensorRT, we want to provide a way to enable mixed precision behavior like weak typing in
old TensorRT, which is called `Autocast`.

Before we dive into Torch-TensorRT Autocast, let's first take a look at PyTorch Autocast. PyTorch Autocast is a
context-based autocast, which means it will affect the precision of the nodes inside the context. For example,
in PyTorch, we can do the following:

.. code-block:: python

    x = self.linear1(x)
    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.float16):
        x = self.linear2(x)
    x = self.linear3(x)

This will run ``linear2`` in FP16 and other layers remain in FP32. Please refer to `PyTorch Autocast documentation <https://docs.pytorch.org/docs/stable/amp.html#torch.autocast>`_ for more details.

Unlike PyTorch Autocast, Torch-TensorRT Autocast is a rule-based autocast, which intelligently selects nodes to
keep in FP32 precision to maintain model accuracy while benefiting from reduced precision on the rest of the nodes.
Torch-TensorRT Autocast also supports users to specify which nodes to exclude from Autocast, considering some nodes
might be more sensitive to affecting accuracy. In addition, Torch-TensorRT Autocast can cooperate with PyTorch Autocast,
allowing users to use both PyTorch Autocast and Torch-TensorRT Autocast in the same model. Torch-TensorRT Autocast
respects the precision of the nodes within PyTorch Autocast context. To let Torch-TensorRT Autocast choose the
precision inside those contexts too, set ``autocast_model_regions="reclassify"``.
``"reclassify_all"`` also lets it choose inside the contexts with ``enabled=False``. Some models use those
contexts to keep ops in FP32 for correctness, so check the accuracy, and keep such a context in FP32 by adding
the path of its module, as ``named_modules()`` gives it, to ``autocast_excluded_nodes`` as a full match,
such as ``^rotary$``. That keeps the ops the module runs directly in FP32, but not those of its submodules.
Casts to FP32 that the model writes itself, such as ``x.float()``, stay in the graph too. Between two ops that run in
the low precision type, such a cast adds a round trip through FP32 to the graph. TensorRT removes most of these when it
builds the engine, and ``autocast_model_casts="reclassify"`` removes them from the graph already.

To enable Torch-TensorRT Autocast, we need to set ``enable_autocast=True``.
On top of that, we can also specify the precision of the nodes to reduce to by ``autocast_low_precision_type``,
and exclude certain nodes/ops from Torch-TensorRT Autocast by ``autocast_excluded_nodes`` or ``autocast_excluded_ops``.
For example,

.. code-block:: python

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(10,10)
            self.linear2 = torch.nn.Linear(10,30)
            self.linear3 = torch.nn.Linear(30,40)

        def forward(self, x):
            x = self.linear1(x)
            x = self.linear2(x)
            x = self.linear3(x)
            return x

    inputs = [torch.randn((1, 10), dtype=torch.float32).cuda()]
    mod = MyModule().eval().cuda()
    ep = torch.export.export(mod, tuple(inputs))
    trt_gm = torch_tensorrt.dynamo.compile(
        ep,
        arg_inputs=inputs,
        enable_autocast=True,
        autocast_low_precision_type=torch.float16,
        autocast_excluded_nodes={"^linear2$"},
    )

This model excludes ``linear2`` from Autocast, so it will run ``linear2`` in FP32 and other layers in FP16.

In summary, now there are two ways in Torch-TensorRT to choose the precision of the nodes:

1. User specifies precision (strong typing):                ``enable_autocast=False`` (default)
2. Autocast chooses precision (autocast + strong typing):   ``enable_autocast=True``

FP32 Accumulation
-----------------

When ``use_fp32_acc=True`` is set, Torch-TensorRT uses FP32 accumulation for FP16
matmul layers while retaining FP16 inputs and outputs. This is particularly useful
for models that are sensitive to numerical errors introduced by lower-precision
accumulation.

When ``decompose_attention=True`` is also set, this behavior extends across the
complete decomposed FP16 scaled dot product attention calculation. Query, key, and
value tensors are promoted to FP32; the score matmul, scaling and masking, softmax,
and value matmul remain in FP32; and only the final attention output is cast back to
FP16.

For native attention in strongly typed TensorRT networks, ``use_fp32_acc=True``
requests FP32 accumulation when query, key, and value are FP16 and attention
uses no mask, a causal mask, or a boolean mask.
Query scaling stays in FP16, and the output remains FP16.

Additive floating-point masks and FP8 softmax normalization disable this native
promotion. For example, if a Hugging Face model supplies a 4D floating-point
padding mask, set ``decompose_attention=True`` together with ``use_fp32_acc=True``
to run the decomposed attention calculation in FP32. The accumulation option
has no effect on FP32 or BF16 inputs.

.. important::

    When enabling ``use_fp32_acc=True``, strong typing (explicit typing) is required — this is always enabled in the Dynamo path.

.. code-block:: python

    inputs = [torch.randn((1, 10), dtype=torch.float16).cuda()]
    mod = MyModule().eval().cuda()
    ep = torch.export.export(mod, tuple(inputs))
    trt_gm = torch_tensorrt.dynamo.compile(
        ep,
        arg_inputs=inputs,
        use_fp32_acc=True,
    )

    # Debug log info
    # Layers:
    # Name: __myl_MulSumAddCas_myl0_0, LayerType: kgen, Inputs: [ ... ], Outputs: [ ... ], Format/Datatype: Half, Accumulation: Float
    # ...

For more information on these settings, see the explicit typing examples above.

FP32 Pointwise Chains
---------------------

When ``use_fp32_pointwise=True`` is set, each TensorRT engine computes chains of FP16
and BF16 pointwise ops and reductions, such as a residual add, an RMSNorm or a GELU,
in FP32, and rounds a value to 16 bits only where it leaves the chain. Most casts to
16 bits that the model writes inside such a chain are computed in FP32 too. Values
computed only from constants, such as the weights of an exported program, are folded
before that, in 16 bits. A matrix multiply keeps its dtype, and code that runs in
PyTorch does not change. See :ref:`compilation_settings` for the full rules and the
costs.

.. code-block:: python

    trt_gm = torch_tensorrt.dynamo.compile(ep, arg_inputs=inputs, use_fp32_pointwise=True)
