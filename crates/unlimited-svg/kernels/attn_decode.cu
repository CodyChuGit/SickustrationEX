// One decode step of a DeepSeek-V2 attention layer (no MLA, as many key/value heads as query
// heads), for a single token. gemv_bf16 does the q, k and v projections in one launch and the
// output projection in another; attn_partial and attn_combine apply the rotary embedding, score
// the token against every cached key, take the softmax and mix the values. That replaces some
// forty small tensor operations per layer.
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

// Split decoding: grid (heads, chunks), blockDim = head_dim. Each block scores CHUNK cached
// positions against the token's query and keeps a running max, the sum of exponentials and the
// value mix for them; attn_combine then merges the chunks of each head. Spreading the positions
// over many blocks keeps the GPU busy however long the cache grows. Block (head, 0) also writes
// the rotated key and the value for the cache.
#define CHUNK 64

extern "C" __global__ void attn_partial(const float* qkv, const float* cos, const float* sin, int rope_dim,
                                        const float* cache_k, const float* cache_v, int past, int cap, int heads,
                                        float inv_scale, float* partial, float* k_out, float* v_out) {
    extern __shared__ float shared[];
    const int head_dim = blockDim.x;
    float* q = shared;
    float* k = shared + head_dim;
    float* s = shared + 2 * head_dim;  // CHUNK scores
    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int width = heads * head_dim;
    const float* q_in = qkv + head * head_dim;
    const float* k_in = qkv + width + head * head_dim;
    const float* v_in = qkv + 2 * width + head * head_dim;
    const int d = threadIdx.x;
    q[d] = rope(q_in, cos, sin, d, rope_dim);
    k[d] = rope(k_in, cos, sin, d, rope_dim);
    if (chunk == 0) {
        k_out[head * head_dim + d] = k[d];
        v_out[head * head_dim + d] = v_in[d];
    }
    __syncthreads();

    const int len = past + 1;
    const int start = chunk * CHUNK;
    const int count = min(CHUNK, len - start);
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
#pragma unroll 4
    for (int i = warp; i < count; i += warps) {
        const int t = start + i;
        const float* key = t < past ? cache_k + ((size_t)head * cap + t) * head_dim : k;
        const float score = dot_f32(q, key, head_dim);
        if ((threadIdx.x & (WARP - 1)) == 0) s[i] = score * inv_scale;
    }
    __syncthreads();

    float m = NEG_INF;
    for (int i = 0; i < count; ++i) m = fmaxf(m, s[i]);
    // Each exponential once, by one thread, instead of by every thread (blockDim >= CHUNK).
    __syncthreads();
    if (d < count) s[d] = expf(s[d] - m);
    __syncthreads();
    float sum = 0.0f;
    float mix = 0.0f;
#pragma unroll 8
    for (int i = 0; i < count; ++i) {
        const int t = start + i;
        const float e = s[i];
        sum += e;
        mix += e * (t < past ? cache_v[((size_t)head * cap + t) * head_dim + d] : v_in[d]);
    }
    float* out = partial + ((size_t)head * gridDim.y + chunk) * (head_dim + 2);
    out[d] = mix;
    if (d == 0) {
        out[head_dim] = m;
        out[head_dim + 1] = sum;
    }
}

// grid = heads, blockDim = head_dim: merges a head's chunks into its share of the output.
extern "C" __global__ void attn_combine(const float* partial, int chunks, float* out) {
    const int head_dim = blockDim.x;
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    const float* p = partial + (size_t)head * chunks * (head_dim + 2);
    float m = NEG_INF;
    for (int c = 0; c < chunks; ++c) m = fmaxf(m, p[c * (head_dim + 2) + head_dim]);
    float total = 0.0f;
    float mix = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float* row = p + c * (head_dim + 2);
        const float scale = expf(row[head_dim] - m);
        total += row[head_dim + 1] * scale;
        mix += row[d] * scale;
    }
    out[head * head_dim + d] = mix / total;
}
