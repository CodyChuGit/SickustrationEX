// Small decode-step kernels around the layers: RMSNorm with its residual add, the vocabulary
// projection, and the greedy pick of the next token.
//
// As tensor operations an RMSNorm is a weight cast and six launches (square, sum, scale, add
// epsilon, square root, divide, multiply), and the greedy pick copied all the logits to the CPU.
// Activations are f32; weights stay bf16 and are widened exactly (a bf16 is the top half of an
// f32), and each step follows the tensor path's order of operations.
//
// Part of SickustrationEX (Apache-2.0).

#include "common.cuh"

#define ARGMAX_THREADS 256

__device__ __forceinline__ float widen(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// One block per row of `n`. `sum` is `x + delta` when `delta` is given (otherwise `x` itself);
// `norm` is `sum / sqrt(mean(sum²) + eps) * w`.
template <bool ADD>
__device__ void rms_norm_row(const float* x, const float* delta, const uint16_t* w, int n, float inv_n, float eps,
                             float* sum, float* norm) {
    __shared__ float scratch[WARP];
    const size_t base = (size_t)blockIdx.x * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[base + i];
        if (ADD) {
            v += delta[base + i];
            sum[base + i] = v;
        }
        acc += v * v;
    }
    const float total = block_reduce<false>(acc, scratch);
    // Rounded after the scale and again after epsilon, as the tensor path's two steps are.
    const float root = sqrtf(__fadd_rn(__fmul_rn(total, inv_n), eps));
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = ADD ? sum[base + i] : x[base + i];
        norm[base + i] = v / root * widen(w[i]);
    }
}

extern "C" __global__ void rms_norm_f32(const float* x, const uint16_t* w, int n, float inv_n, float eps, float* norm) {
    rms_norm_row<false>(x, nullptr, w, n, inv_n, eps, nullptr, norm);
}

extern "C" __global__ void add_rms_norm_f32(const float* x, const float* delta, const uint16_t* w, int n, float inv_n,
                                            float eps, float* sum, float* norm) {
    rms_norm_row<true>(x, delta, w, n, inv_n, eps, sum, norm);
}

// out[r] = dot(weight row r, x) for a `rows × in_dim` bf16 weight. One warp per row.
extern "C" __global__ void gemv_rows_bf16(const float* x, int in_dim, const uint16_t* weight, int rows, float* out) {
    extern __shared__ float xs[];
    load_shared(xs, x, in_dim);
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= rows) return;
    const float value = row_dot(weight + (size_t)row * in_dim, xs, in_dim);
    if ((threadIdx.x & (WARP - 1)) == 0) out[row] = value;
}

// Whether (value a, index ia) beats (b, ib): the larger value, the lower index on a tie.
// Index -1 means none yet.
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return a > b || (a == b && ia < ib);
}

// The best (value, index) of a block's threads, into thread 0's slot.
__device__ void block_best(float* best_value, int* best_index) {
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float v = best_value[threadIdx.x + stride];
            const int i = best_index[threadIdx.x + stride];
            if (beats(v, i, best_value[threadIdx.x], best_index[threadIdx.x])) {
                best_value[threadIdx.x] = v;
                best_index[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }
}

// The index of the largest finite value, the first on a tie, or -1 when none is finite, as the
// CPU pick does, in two launches: argmax_blocks finds each block's best over `per_block`
// values, then argmax_final (one block) the best of those.
extern "C" __global__ void argmax_blocks(const float* values, int n, int per_block, float* block_value, int* block_index) {
    __shared__ float best_value[ARGMAX_THREADS];
    __shared__ int best_index[ARGMAX_THREADS];
    float value = 0.0f;
    int index = -1;
    const int begin = blockIdx.x * per_block;
    const int end = min(n, begin + per_block);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = values[i];
        if (isfinite(v) && beats(v, i, value, index)) {
            value = v;
            index = i;
        }
    }
    best_value[threadIdx.x] = value;
    best_index[threadIdx.x] = index;
    __syncthreads();
    block_best(best_value, best_index);
    if (threadIdx.x == 0) {
        block_value[blockIdx.x] = best_value[0];
        block_index[blockIdx.x] = best_index[0];
    }
}

extern "C" __global__ void argmax_final(const float* block_value, const int* block_index, int blocks, int* out) {
    __shared__ float best_value[ARGMAX_THREADS];
    __shared__ int best_index[ARGMAX_THREADS];
    float value = 0.0f;
    int index = -1;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        if (beats(block_value[b], block_index[b], value, index)) {
            value = block_value[b];
            index = block_index[b];
        }
    }
    best_value[threadIdx.x] = value;
    best_index[threadIdx.x] = index;
    __syncthreads();
    block_best(best_value, best_index);
    if (threadIdx.x == 0) out[0] = best_index[0];
}
