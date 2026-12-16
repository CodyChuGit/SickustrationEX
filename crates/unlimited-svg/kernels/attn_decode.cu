// One decode step of a DeepSeek-V2 attention layer (no MLA, as many key/value heads as query
// heads), for a single token. gemv_bf16 does the q, k and v projections in one launch and the
// output projection in another; attn_partial applies the rotary embedding, scores the token
// against every cached key, takes the softmax and mixes the values. That replaces some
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
// positions against the token's query and keeps their max, the sum of exponentials and the
// value mix; the last block of each head to finish merges that head's chunks into `mixed`.
// Spreading the positions over many small blocks keeps the GPU busy however long the cache
// grows, and merging in the last block saves a launch. Block (head, 0) also writes the rotated
// key and the value for the cache. `done` holds one zeroed counter per head and is left zeroed.
#define CHUNK 32
#define KEYS_PER_WARP 8

extern "C" __global__ void attn_partial(const float* qkv, const float* cos, const float* sin, int rope_dim,
                                        const float* cache_k, const float* cache_v, int past, int cap, int heads,
                                        float inv_scale, float* partial, float* k_out, float* v_out, int* done,
                                        float* mixed) {
    extern __shared__ float shared[];
    __shared__ bool last;
    const int head_dim = blockDim.x;
    float* q = shared;
    float* k = shared + head_dim;
    float* s = shared + 2 * head_dim;  // CHUNK scores, then their exponentials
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
    const int lane = threadIdx.x & (WARP - 1);
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
    const float4* q4 = reinterpret_cast<const float4*>(q);
    const int quads = head_dim / 4;
    // Each warp scores KEYS_PER_WARP keys at a time, every key's reads issued before any
    // reduction.
    for (int first = warp * KEYS_PER_WARP; first < count; first += warps * KEYS_PER_WARP) {
        float dots[KEYS_PER_WARP];
#pragma unroll
        for (int r = 0; r < KEYS_PER_WARP; ++r) {
            const int i = first + r;
            const int t = start + i;
            float acc = 0.0f;
            if (i < count) {
                const float4* key = reinterpret_cast<const float4*>(t < past ? cache_k + ((size_t)head * cap + t) * head_dim : k);
                for (int j = lane; j < quads; j += WARP) {
                    const float4 a = q4[j];
                    const float4 b = key[j];
                    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
            dots[r] = acc;
        }
#pragma unroll
        for (int r = 0; r < KEYS_PER_WARP; ++r) {
            const float dot = warp_sum(dots[r]);
            if (lane == 0 && first + r < count) s[first + r] = dot * inv_scale;
        }
    }
    __syncthreads();

    // CHUNK is one warp's worth: warp 0 takes the max, the exponentials and their sum.
    __shared__ float chunk_max, chunk_sum;
    if (warp == 0) {
        const float score = lane < count ? s[lane] : NEG_INF;
        const float m = warp_max(score);
        const float e = lane < count ? __expf(score - m) : 0.0f;
        const float sum = warp_sum(e);
        s[lane] = e;
        if (lane == 0) {
            chunk_max = m;
            chunk_sum = sum;
        }
    }
    __syncthreads();

    float mix = 0.0f;
#pragma unroll 8
    for (int i = 0; i < count; ++i) {
        const int t = start + i;
        mix += s[i] * (t < past ? cache_v[((size_t)head * cap + t) * head_dim + d] : v_in[d]);
    }
    float* out = partial + ((size_t)head * gridDim.y + chunk) * (head_dim + 2);
    out[d] = mix;
    if (d == 0) {
        out[head_dim] = chunk_max;
        out[head_dim + 1] = chunk_sum;
    }

    // The last block of this head to get here merges the head's chunks.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&done[head], 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float* p = partial + (size_t)head * gridDim.y * (head_dim + 2);
    float m = NEG_INF;
    for (int c = 0; c < (int)gridDim.y; ++c) m = fmaxf(m, __ldcg(p + c * (head_dim + 2) + head_dim));
    float total = 0.0f;
    float merged = 0.0f;
    for (int c = 0; c < (int)gridDim.y; ++c) {
        const float* row = p + c * (head_dim + 2);
        const float scale = __expf(__ldcg(row + head_dim) - m);
        total += __ldcg(row + head_dim + 1) * scale;
        merged += __ldcg(row + d) * scale;
    }
    mixed[head * head_dim + d] = merged / total;
    if (threadIdx.x == 0) done[head] = 0;
}
