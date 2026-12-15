// One decode step of a DeepSeek-V2 mixture-of-experts layer, for a single token.
//
// Three launches replace the gate matmul, softmax, sort, a copy of the routing to the CPU and
// a loop over the chosen experts: route picks the experts on the GPU, gate_up runs the chosen
// experts' gate and up projections and their SiLU product, and down runs the down projections
// and sums the experts by their routing weights. Activations are f32; weights stay bf16 and are
// widened exactly (a bf16 is the top half of an f32), so the maths matches the f32 path.
//
// Part of SickustrationEX (Apache-2.0).

#include <stdint.h>

#define WARP 32

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// Warp-wide dot product of a bf16 row with an f32 vector in shared memory. `n` is a multiple of 4
// and `row` is 8-byte aligned (checked on the host), so each lane reads four weights at once.
__device__ __forceinline__ float row_dot(const uint16_t* row, const float* x, int n) {
    const int lane = threadIdx.x & (WARP - 1);
    float acc = 0.0f;
    for (int i = lane * 4; i < n; i += WARP * 4) {
        const uint2 packed = *reinterpret_cast<const uint2*>(row + i);
        acc += __uint_as_float(packed.x << 16) * x[i];
        acc += __uint_as_float(packed.x & 0xffff0000u) * x[i + 1];
        acc += __uint_as_float(packed.y << 16) * x[i + 2];
        acc += __uint_as_float(packed.y & 0xffff0000u) * x[i + 3];
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void load_shared(float* dst, const float* src, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
}

// One block. Softmax over the expert logits, then greedy top-k (ties go to the lower index).
extern "C" __global__ void moe_route(const float* x, const uint16_t* gate, int experts, int hidden, int topk,
                                     int norm_topk, float scale, int* out_idx, float* out_weight) {
    extern __shared__ float shared[];
    float* xs = shared;
    float* scores = shared + hidden;
    load_shared(xs, x, hidden);
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
    for (int e = warp; e < experts; e += warps) {
        const float logit = row_dot(gate + (size_t)e * hidden, xs, hidden);
        if ((threadIdx.x & (WARP - 1)) == 0) scores[e] = logit;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float max_logit = scores[0];
    for (int e = 1; e < experts; ++e) max_logit = fmaxf(max_logit, scores[e]);
    float total = 0.0f;
    for (int e = 0; e < experts; ++e) {
        scores[e] = expf(scores[e] - max_logit);
        total += scores[e];
    }
    for (int e = 0; e < experts; ++e) scores[e] /= total;
    float picked = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int best = -1;
        for (int e = 0; e < experts; ++e)
            if (scores[e] >= 0.0f && (best < 0 || scores[e] > scores[best])) best = e;
        out_idx[k] = best;
        out_weight[k] = scores[best];
        picked += scores[best];
        scores[best] = -1.0f;  // taken
    }
    for (int k = 0; k < topk; ++k) {
        float w = out_weight[k];
        if (norm_topk && topk > 1) w /= picked + 1e-20f;
        out_weight[k] = w * scale;
    }
}

// grid (ceil(inter / warps), topk). `table` holds the experts' gate pointers, then up, then down.
extern "C" __global__ void moe_gate_up(const float* x, const uint64_t* table, int experts, const int* idx,
                                       int hidden, int inter, float* h) {
    extern __shared__ float xs[];
    load_shared(xs, x, hidden);
    const int slot = blockIdx.y;
    const int expert = idx[slot];
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= inter) return;
    const uint16_t* gate = reinterpret_cast<const uint16_t*>(table[expert]) + (size_t)row * hidden;
    const uint16_t* up = reinterpret_cast<const uint16_t*>(table[experts + expert]) + (size_t)row * hidden;
    const float g = row_dot(gate, xs, hidden);
    const float u = row_dot(up, xs, hidden);
    if ((threadIdx.x & (WARP - 1)) == 0) h[(size_t)slot * inter + row] = g / (1.0f + expf(-g)) * u;
}

// grid ceil(hidden / warps). Each warp makes one output channel from every chosen expert.
extern "C" __global__ void moe_down(const float* h, const uint64_t* table, int experts, const int* idx,
                                    const float* weight, int hidden, int inter, int topk, float* out) {
    extern __shared__ float hs[];
    load_shared(hs, h, topk * inter);
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= hidden) return;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const uint16_t* down = reinterpret_cast<const uint16_t*>(table[2 * experts + idx[k]]) + (size_t)row * inter;
        acc += weight[k] * row_dot(down, hs + (size_t)k * inter, inter);
    }
    if ((threadIdx.x & (WARP - 1)) == 0) out[row] = acc;
}
