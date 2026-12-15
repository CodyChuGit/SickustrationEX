// One decode step of a DeepSeek-V2 mixture-of-experts layer, for a single token.
//
// Three launches replace the gate matmul, softmax, sort, a copy of the routing to the CPU, a
// loop over the chosen experts and the shared experts' own projections: route picks the experts
// on the GPU, gate_up runs the chosen experts' and the shared experts' gate and up projections
// and their SiLU product, and down runs the down projections, sums the chosen experts by their
// routing weights and adds the shared experts. Activations are f32; weights stay bf16 and are
// widened exactly (a bf16 is the top half of an f32), so the maths matches the f32 path.
//
// Part of SickustrationEX (Apache-2.0).

#include "common.cuh"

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

// grid (ceil(max(inter, shared_inter) / warps), topk + 1). `table` holds the experts' gate
// pointers, then up, then down. Slot `topk` is the shared experts (none when shared_inter is 0),
// whose rows go after the chosen experts' in `h`.
extern "C" __global__ void moe_gate_up(const float* x, const uint64_t* table, int experts, const int* idx,
                                       int hidden, int inter, int topk, const uint16_t* shared_gate,
                                       const uint16_t* shared_up, int shared_inter, float* h) {
    extern __shared__ float xs[];
    load_shared(xs, x, hidden);
    const int slot = blockIdx.y;
    const bool shared = slot == topk;
    const int rows = shared ? shared_inter : inter;
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= rows) return;
    const uint16_t* gate;
    const uint16_t* up;
    if (shared) {
        gate = shared_gate + (size_t)row * hidden;
        up = shared_up + (size_t)row * hidden;
    } else {
        const int expert = idx[slot];
        gate = reinterpret_cast<const uint16_t*>(table[expert]) + (size_t)row * hidden;
        up = reinterpret_cast<const uint16_t*>(table[experts + expert]) + (size_t)row * hidden;
    }
    const float g = row_dot(gate, xs, hidden);
    const float u = row_dot(up, xs, hidden);
    if ((threadIdx.x & (WARP - 1)) == 0) h[(size_t)slot * inter + row] = g / (1.0f + expf(-g)) * u;
}

// grid ceil(hidden / warps). Each warp makes one output channel from every chosen expert, then
// adds the shared experts' channel.
extern "C" __global__ void moe_down(const float* h, const uint64_t* table, int experts, const int* idx,
                                    const float* weight, int hidden, int inter, int topk,
                                    const uint16_t* shared_down, int shared_inter, float* out) {
    extern __shared__ float hs[];
    load_shared(hs, h, topk * inter + shared_inter);
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= hidden) return;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const uint16_t* down = reinterpret_cast<const uint16_t*>(table[2 * experts + idx[k]]) + (size_t)row * inter;
        acc += weight[k] * row_dot(down, hs + (size_t)k * inter, inter);
    }
    if (shared_inter > 0) acc += row_dot(shared_down + (size_t)row * shared_inter, hs + (size_t)topk * inter, shared_inter);
    if ((threadIdx.x & (WARP - 1)) == 0) out[row] = acc;
}
