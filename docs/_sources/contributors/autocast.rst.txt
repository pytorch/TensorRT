.. _autocast_design:

Autocast and Precision Management
===================================

.. note::

   This page documents the design for rule-based autocast in Torch-TensorRT.
   Original design discussion:
   `RFC #3869 <https://github.com/pytorch/TensorRT/discussions/3869>`_.

Background
-----------

TensorRT historically supported *weak typing* — the builder was allowed to select
the lowest-precision kernel for each layer (e.g. downcast fp32 inputs to fp16
automatically). This behavior was deprecated in TensorRT 10.x. Torch-TensorRT
replaces it with a PyTorch-native approach: a lowering pass that inserts explicit
cast nodes before layers that should run in lower precision, following rules
similar to
`NVIDIA ModelOpt Autocast <https://nvidia.github.io/TensorRT-Model-Optimizer/guides/8_autocast.html>`_.

Three Precision Modes
----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Mode
     - ``enable_autocast``
   * - User-defined per-layer precision (strong typing, always on)
     - ``False`` (default)
   * - Autocast (rule-based mixed precision)
     - ``True``

The autocast mode is the focus of this page.

User API
---------

.. code-block:: python

    import torch_tensorrt

    trt_mod = torch_tensorrt.compile(
        exported_program.module(),
        arg_inputs=inputs,
        min_block_size=1,
        enable_autocast=True,
        low_precision_type=torch.float16,   # target low-precision dtype
        nodes_to_exclude={"^conv2d$"},       # regex patterns → keep fp32
        targets_to_exclude={},
        data_max=512,                        # threshold for data-sensitive ops
        max_depth_of_reduction=None,
    )

Autocast-aware PyTorch code (``torch.autocast`` context managers) is respected:
ops inside a ``torch.autocast(fp32)`` context remain fp32 even when the global
low-precision type is fp16.

Internal Implementation
------------------------

Stage 1 — Rule-Based Node Classifier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each node in the FX graph is assigned a precision (high or low) according to a
predefined ruleset. A node stays in fp32 (high precision) if **any** of the
following rules fire:

* It is inside a ``torch.autocast`` context (``wrap_with_autocast`` node).
* Its name matches a ``nodes_to_exclude`` regex.
* Its target matches ``targets_to_exclude``.
* It performs a reduction over a large domain (``max_depth_of_reduction`` heuristic).
* The maximum data value flowing through it exceeds ``data_max`` (guards against
  overflow in fp16).
* It reads a floating point weight or a number such as the ``1e6`` of ``x / 1e6``,
  with a finite value that becomes ``inf`` in the low precision type, such as a
  BatchNorm running variance of ``1e6`` in fp16. See
  :ref:`autocast_constant_range`.
* It is an ``operator.getitem`` node (output unpacking).

All other nodes are assigned the ``low_precision_type``.

For the example CNN in the RFC, the classifier output is:

.. code-block:: text

    Low Precision:  relu, max_pool2d, conv2d_1, relu_1, max_pool2d_1, flatten
    High Precision: conv2d  (matches nodes_to_exclude="^conv2d$")

.. _autocast_constant_range:

Constants Out of the Low Precision Range
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What counts.** ``NaN`` and ``inf`` constants stay as they are, so they do
not count. A value that the graph computes from constants alone, with an input
or a number above the float16 range, is a constant too, such as the
``(running_var + eps).rsqrt()`` of a frozen BatchNorm, and so is
``torch.full_like(x, 1e6)``, which reads only the shape of ``x``.

**Masks.** A mask tensor whose largest finite magnitude is the limit of its
type, such as ``torch.finfo(torch.float32).min``, does not count when an op
only places it in its output, as ``torch.where``, ``masked_fill``,
``index_put`` without ``accumulate=True``, ``fill_`` and ``copy_`` do, or when
``scaled_dot_product_attention`` adds it to its scores as ``attn_mask``: such
a value stands for infinity and becomes ``-inf``, as it does without this
rule. So a row where every value is masked holds only ``-inf``, also as
without this rule. For a row of only ``-inf``, eager
``scaled_dot_product_attention`` gives 0 on CPU and CUDA, and a softmax gives
``NaN``, also with ``dtype=torch.float32``. For a row of only
``torch.finfo(torch.float32).min``, as in the fp32 model, it averages the
values of all keys on CPU and gives 0 on CUDA by default, and a softmax gives
a uniform row. When an op that reads the placed values runs in fp32, such as
``softmax(dtype=torch.float32)``, an excluded op, a ``torch.autocast`` region
of the model or an op that this rule keeps for its own constants, the value
counts, so the op that places it runs in fp32 and such a row stays
finite, as in the fp32 model.

The other finite values of that tensor still count, so a buffer that holds
both the mask value and ``1e6`` keeps the op in fp32. A placed tensor with a
smaller largest magnitude, such as a weight of ``1e6``, still counts. A placed
weight that holds ``torch.finfo(torch.float32).max`` as a real value becomes
``inf`` before a low precision op, but not in ``torch.where(c, w, x) / w``,
whose div reads ``w`` itself and so runs in fp32. A number
given to ``masked_fill`` still counts: in fp16, ``masked_fill(mask, -1e9)``
does not compile otherwise. An additive mask, as in ``scores + mask``, also
counts, so the add runs in fp32 and the scores are cast twice; pass the mask
as ``attn_mask`` to avoid that.

**In-place writes.** A view or an in-place op on a tensor that this rule keeps
runs in fp32 with it, since a cast would make an in-place op write into a
copy. So a constant that an in-place op reads, such as the ``1e6`` of
``h.add_(1e6)``, keeps the op that made ``h`` in fp32 when another op also
reads ``h``, such as a view of it taken before. When the only readers of ``h``
are in-place ops on it, as for ``scores.masked_fill_(mask, -1e9)`` after
``scores = q @ k.transpose(-2, -1)``, the matmul stays in fp16, and
``masked_fill_`` runs in fp32 on a copy that the ops after it read.

A constant that an in-place op computes with, such as the ``1e6`` of
``s.mul_(1e6)``, also counts for the ops that read ``s``, such as ``x / s``.
A value that it only places, such as the ``-1e9`` of ``masked_fill_``, does
not, and neither does the value it writes over, so a causal mask that
``masked_fill_`` writes into a ``torch.full`` of
``torch.finfo(torch.float32).min`` stays a mask.

A weight, buffer or graph input is not an op, so the in-place ops on it run in
fp32 when one of them reads such a constant, as ``buffer.add_(w)`` does for a
weight ``w`` of ``1e6``. So do the in-place ops on another tensor that this
rule cannot keep, such as the output of ``torch.full``, of an op given a dtype
such as ``x.float()``, or of an op that another rule keeps in fp32. On one of
another floating type, they compute in fp32 and write the result in that type,
rounded as in eager for float16 and bfloat16, and its views see the write. A
float64 buffer written this way needs ``truncate_double=True``, as without
autocast.

An op that writes another tensor it takes, such as the ``out=`` of
``torch.add``, even one that it also reads, writes into a cast copy of it,
which is rounded and written back, as in eager, also when the op resizes it,
though ``resize_as_`` has no converter, so that write-back runs in PyTorch. A
list writer such as ``_foreach_add_`` writes each tensor in its own type, as
in eager, so the constants it reads count for each tensor it writes, and it
gets each source in the type of its tensor, or in the type the source was
traced with when that differs, as eager computes ``_foreach_mul_`` of a
float32 source into a float16 tensor in float32. A ``torch.no_grad()`` block
runs in one type for all the tensors it takes, so it runs in fp32 when this
rule keeps one that it may write into, and it gets the others as cast copies,
of which those that its body writes are written back after it. When it writes
a tensor of another type that keeps its type, such as a float16 buffer, it
gets every tensor in the type it was traced with instead, as in eager, so a
view of that tensor that it returns sees the writes after it.

**Not covered yet.**

* An integer weight, such as an int64 buffer of ``100000``.
* A value computed from constants that all fit, such as ``x / w.sum()`` with
  1000 weights of ``100``, or ``x / w.exp()`` with a weight of ``12``.
* A value computed from a chunk of a constant, such as ``(var + eps).rsqrt()``
  after ``mean, var = stats.unbind(0)``, or from a fill that reads a tensor or
  a dynamic size, such as ``torch.full_like(x, 1e6) + 1``.
* A number or a computed value used inside a ``torch.no_grad()`` block, which
  export keeps as one node, and a weight that such a block reads when it writes
  in place, such as ``w`` in ``y.div_(w)``: the block counts as writing every
  tensor it takes.
* A view of an op that another rule keeps in fp32.
* A list of numbers, such as the ``[1e6, 1.0]`` of
  ``_foreach_add_(tensors, [1e6, 1.0])``, or a number the graph reads with
  ``item()``.
* The users of an op kept for a constant that it only places or gathers, such
  as ``torch.where(c, x, w)``, ``torch.cat([x, w])``, ``index_select``,
  ``gather`` or ``embedding`` with a weight ``w`` of ``1e6``: they read its
  large values in the low precision type.

Stage 2 — Graph Modification (Pre-Lowering Pass)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The pass is implemented in
``py/torch_tensorrt/dynamo/lowering/passes/rule_based_autocast.py``.
It inserts ``aten._to_copy`` (cast) nodes before each low-precision op to convert
its inputs to the target dtype. High-precision nodes are left unmodified.

Example transformed graph fragment:

.. code-block:: text

    %convolution   : fp32  (conv2d excluded from autocast)
    %_to_copy      : cast convolution → fp16
    %relu          : fp16
    %max_pool2d    : fp16
    %_to_copy_1    : cast back → fp32  (before fc1 which is in autocast(fp32) context)
    %linear        : fp32
    %add           : fp32

The resulting graph has explicit dtype annotations on every edge, satisfying
TensorRT's strong-typing requirement without relying on deprecated weak-typing.

Interaction with ``torch.autocast``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a user wraps ops in ``torch.autocast``:

.. code-block:: python

    with torch.autocast(x.device.type, enabled=True, dtype=torch.float32):
        x = self.fc1(x)
        x = torch.add(x, x)

the exported graph contains a ``torch.ops.higher_order.wrap_with_autocast`` node.
The classifier detects this and marks all ops inside the context as high-precision
(fp32), regardless of the global ``low_precision_type``.

Related
-------

* :ref:`lowering` — autocast is a pre-lowering pass.
* :ref:`lowering_passes_catalog` — pass ordering and management.
* `Example: autocast_example.py <https://github.com/pytorch/TensorRT/blob/main/examples/dynamo/autocast_example.py>`_
