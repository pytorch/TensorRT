// Stable routing in three AOT launches. The tile pass distributes work over
// both expert and assignment tiles; only small tile counts need a serial loop.
#ifndef ROUTE_EXPERTS
#define ROUTE_EXPERTS 128
#endif

// Alternative first pass: read each assignment once, then match equal IDs
// within each warp. A per-warp histogram supplies the earlier-warp counts.
// Work is O(N + experts * tiles), rather than reading all N IDs per expert.
// Every lane reaches match_any, including tail lanes with the sentinel -1.
extern "C" __global__ void route_tiles_histogram(
    const int* ids, int n, int* positions, int* counts) {
  __shared__ int warp_counts[8 * ROUTE_EXPERTS];
  for (int j = threadIdx.x; j < 8 * ROUTE_EXPERTS; j += 256)
    warp_counts[j] = 0;
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int expert = i < n ? ids[i] : -1;
  const unsigned matches = __match_any_sync(0xffffffffu, expert);
  if (i < n && lane == __ffs(matches) - 1)
    warp_counts[expert * 8 + warp] = __popc(matches);
  __syncthreads();
  if (i < n) {
    int previous = 0;
    for (int w = 0; w < warp; ++w)
      previous += warp_counts[expert * 8 + w];
    positions[i] = previous + __popc(matches & ((1u << lane) - 1u));
  }
  const int tiles = (n + 255) / 256;
  for (int e = threadIdx.x; e < ROUTE_EXPERTS; e += 256) {
    int total = 0;
    for (int w = 0; w < 8; ++w) total += warp_counts[e * 8 + w];
    counts[e * tiles + blockIdx.x] = total;
  }
}

extern "C" __global__ void route_tiles(
    const int* ids, int n, int* positions, int* counts) {
  __shared__ int warp_counts[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * 256 + threadIdx.x;
  const bool selected = i < n && ids[i] == blockIdx.y;
  const unsigned mask = __ballot_sync(0xffffffffu, selected);
  const int local = __popc(mask & ((1u << lane) - 1u));
  if (lane == 31) warp_counts[warp] = __popc(mask);
  __syncthreads();
  int previous = 0;
  for (int w = 0; w < warp; ++w) previous += warp_counts[w];
  if (selected) positions[i] = previous + local;
  if (threadIdx.x == 0) {
    int total = 0;
    for (int w = 0; w < 8; ++w) total += warp_counts[w];
    counts[blockIdx.y * ((n + 255) / 256) + blockIdx.x] = total;
  }
}

extern "C" __global__ void route_tile_offsets(
    const int* counts, int tiles, int* offsets) {
  __shared__ int warp_totals[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int base = blockIdx.x * tiles;
  int carry = 0;
  for (int begin = 0; begin < tiles; begin += 256) {
    const int tile = begin + threadIdx.x;
    const int count = tile < tiles ? counts[base + tile] : 0;
    int inclusive = count;
    for (int delta = 1; delta < 32; delta *= 2) {
      const int earlier = __shfl_up_sync(0xffffffffu, inclusive, delta);
      if (lane >= delta) inclusive += earlier;
    }
    if (lane == 31) warp_totals[warp] = inclusive;
    __syncthreads();
    int previous = 0, total = 0;
    for (int w = 0; w < 8; ++w) {
      const int value = warp_totals[w];
      if (w < warp) previous += value;
      total += value;
    }
    if (tile < tiles)
      offsets[base + tile] = carry + previous + inclusive - count;
    carry += total;
    __syncthreads();
  }
}

extern "C" __global__ void route_finish(
    const int* ids, const int* positions, const int* offsets,
    int n, int capacity, int* output) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const int expert = ids[i];
    const int tiles = (n + 255) / 256;
    output[i] = expert * capacity + positions[i] + offsets[expert * tiles + i / 256];
  }
}
