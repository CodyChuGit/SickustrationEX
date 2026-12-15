// One decode step of a DeepSeek-V2 attention layer (no MLA, as many key/value heads as query
// heads), for a single token. gemv_bf16 does the q, k and v projections in one launch and the
// output projection in another; attn_decode applies the rotary embedding, scores the token
// against every cached key, takes the softmax and mixes the values, one block per head. That
// replaces some forty small tensor operations per layer.
//
// Part of SickustrationEX (Apache-2.0).

#include "common.cuh"

// out[m * rows + r] = dot(weight m row r, x) for every matrix m in `table`. One warp per row.
extern "C" __global__ void gemv_bf16(const float* x, int in_dim, const uint64_t* table, int rows, int matrices, float* out) {
    extern __shared__ float xs[];
    load_shared(xs, x, in_dim);
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= rows * matrices) return;
    const int matrix = row / rows;
    const uint16_t* weight = reinterpret_cast<const uint16_t*>(table[matrix]) + (size_t)(row % rows) * in_dim;
    const float value = row_dot(weight, xs, in_dim);
    if ((threadIdx.x & (WARP - 1)) == 0) out[row] = value;
}

__device__ __forceinline__ float rope(const float* x, const float* cos, const float* sin, int d, int rope_dim) {
    if (d >= rope_dim) return x[d];
    const int half = rope_dim / 2;
    const float rotated = d < half ? -x[d + half] : x[d - half];
    return x[d] * cos[d] + rotated * sin[d];
}

// grid = heads. `qkv` is q, k and v for the token, each heads × head_dim. The cache holds `past`
// earlier keys and values per head, each `cap` rows of head_dim. `scores` is scratch for
// heads × (past + 1). The rotated key and the value go to k_out and v_out for the cache.
extern "C" __global__ void attn_decode(const float* qkv, const float* cos, const float* sin, int rope_dim,
                                       const float* cache_k, const float* cache_v, int past, int cap, int head_dim,
                                       int heads, float inv_scale, float* scores, float* k_out, float* v_out,
                                       float* out) {
    extern __shared__ float shared[];
    float* q = shared;
    float* k = shared + head_dim;
    float* scratch = shared + 2 * head_dim;      // one float per warp
    float* partial = scratch + WARP;             // blockDim floats
    const int head = blockIdx.x;
    const int width = heads * head_dim;
    const float* q_in = qkv + head * head_dim;
    const float* k_in = qkv + width + head * head_dim;
    const float* v_in = qkv + 2 * width + head * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q[d] = rope(q_in, cos, sin, d, rope_dim);
        k[d] = rope(k_in, cos, sin, d, rope_dim);
        k_out[head * head_dim + d] = k[d];
        v_out[head * head_dim + d] = v_in[d];
    }
    __syncthreads();

    const int len = past + 1;
    float* s = scores + (size_t)head * len;
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
    for (int t = warp; t < len; t += warps) {
        const float* key = t < past ? cache_k + ((size_t)head * cap + t) * head_dim : k;
        const float score = dot_f32(q, key, head_dim);
        if ((threadIdx.x & (WARP - 1)) == 0) s[t] = score * inv_scale;
    }
    __syncthreads();

    float local = NEG_INF;
    for (int t = threadIdx.x; t < len; t += blockDim.x) local = fmaxf(local, s[t]);
    const float max_score = block_reduce<true>(local, scratch);
    local = 0.0f;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        const float e = expf(s[t] - max_score);
        s[t] = e;
        local += e;
    }
    const float total = block_reduce<false>(local, scratch);
    for (int t = threadIdx.x; t < len; t += blockDim.x) s[t] /= total;
    __syncthreads();

    // Threads split into groups of head_dim; each group mixes every groups-th position.
    const int groups = blockDim.x / head_dim;
    const int d = threadIdx.x % head_dim;
    const int group = threadIdx.x / head_dim;
    float acc = 0.0f;
    if (group < groups) {
        for (int t = group; t < len; t += groups) {
            const float value = t < past ? cache_v[((size_t)head * cap + t) * head_dim + d] : v_in[d];
            acc += s[t] * value;
        }
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x < head_dim) {
        float sum = 0.0f;
        for (int g = 0; g < groups; ++g) sum += partial[g * head_dim + threadIdx.x];
        out[head * head_dim + threadIdx.x] = sum;
    }
}
