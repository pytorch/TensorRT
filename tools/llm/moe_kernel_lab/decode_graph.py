"""Single-token eager expert replay with owned input and output buffers.

Capture occurs on the first single-token call, outside steady-state timings.
Every replay copies new hidden states, expert IDs and routing weights. Returned
outputs are cloned so a later replay cannot overwrite a caller's tensor.
Weights and their storage must remain stable until close() is called. This is
an eager inference experiment, not TensorRT graph capture or a megakernel.
Calls share replay buffers and must be serialized. A caller that changes CUDA
streams must order the new stream after the preceding replay; this wrapper is
not reentrant. The full-model measurements use one inference stream per rank.
"""

import time

import torch
from torch import nn


class DecodeGraphExperts(nn.Module):
    def __init__(self, expert):
        super().__init__()
        self.expert = expert
        self.graph = None
        self.static_inputs = None
        self.static_output = None
        self.signature = None
        self.forward_calls = 0
        self.captures = 0
        self.replays = 0
        self.capture_seconds = 0.0

    @staticmethod
    def input_signature(inputs):
        return tuple((tuple(x.shape), x.dtype, x.device) for x in inputs)

    def forward(self, hidden, ids, weights):
        if torch.is_grad_enabled():
            raise RuntimeError("decode graphs require no_grad or inference_mode")
        self.forward_calls += 1
        if hidden.shape[0] != 1:
            return self.expert(hidden, ids, weights)
        inputs = (hidden, ids, weights)
        if not all(x.is_cuda and x.device == hidden.device for x in inputs):
            raise ValueError("decode graph inputs must share a CUDA device")
        signature = self.input_signature(inputs)
        if self.graph is None:
            started = time.perf_counter()
            self.signature = signature
            self.static_inputs = tuple(x.detach().clone() for x in inputs)
            stream = torch.cuda.Stream(device=hidden.device)
            stream.wait_stream(torch.cuda.current_stream(hidden.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.expert(*self.static_inputs)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_output = self.expert(*self.static_inputs)
            torch.cuda.current_stream(hidden.device).wait_stream(stream)
            self.captures += 1
            self.capture_seconds += time.perf_counter() - started
        elif signature != self.signature:
            raise ValueError(
                "single-token graph shape/dtype/device changed; close first"
            )
        for target, value in zip(self.static_inputs, inputs):
            target.copy_(value)
        self.graph.replay()
        self.replays += 1
        return self.static_output.clone()

    def statistics(self):
        return {
            "forward_calls": self.forward_calls,
            "captures": self.captures,
            "replays": self.replays,
            "capture_seconds": self.capture_seconds,
        }

    def close(self):
        if self.graph is not None:
            torch.cuda.synchronize(self.static_inputs[0].device)
            self.graph.reset()
        self.graph = self.static_inputs = self.static_output = self.signature = None
