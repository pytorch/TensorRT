// One block per expert. Warp ballots compute stable prefix positions without
// materializing a token-by-expert matrix or launching a loop per token.
extern "C" __global__ void qwen_route_indices(
    const int* ids, int count, int capacity, int* indices) {
    const int expert = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int warp_counts[8];
    __shared__ int previous;
    if (tid == 0) previous = 0;
    __syncthreads();
    for (int base = 0; base < count; base += 256) {
        const int i = base + tid;
        const bool selected = i < count && ids[i] == expert;
        const unsigned mask = __ballot_sync(0xffffffffu, selected);
        const int prefix = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) warp_counts[warp] = __popc(mask);
        __syncthreads();
        int offset = previous;
        for (int w = 0; w < warp; ++w) offset += warp_counts[w];
        if (selected) indices[i] = expert * capacity + offset + prefix;
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < 8; ++w) previous += warp_counts[w];
        }
        __syncthreads();
    }
}
