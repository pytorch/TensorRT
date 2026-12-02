// Starter candidate, not a measured optimization. scalar_t and conversions
// are supplied by plugin.py for float32 / float16 / bfloat16.
// x: contiguous [E_local, rows, 2, I], y: contiguous [E_local, rows, I].
// NVRTC provides expf as a device builtin; host math headers are not needed.

extern "C" __global__ void qwen_silu_mul(
    const scalar_t* x, int input_numel, int width, scalar_t* y) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_numel / 2) return;
    int row = index / width;
    int col = index % width;
    float gate = as_float(x[row * 2 * width + col]);
    float up = as_float(x[row * 2 * width + width + col]);
    // Match eager's rounding after SiLU as well as after multiplication.
    scalar_t activated = as_scalar(gate / (1.0f + expf(-gate)));
    y[index] = as_scalar(as_float(activated) * up);
}
