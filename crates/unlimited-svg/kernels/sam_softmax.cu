// The SAM image encoder's attention softmax, with its scale and decomposed relative-position
// bias, in one pass over the scores.
//
// As tensor operations each block of scores went through eight passes: scale, build the bias
// from its two halves, add it, then max, subtract, exp, sum and divide. On the 2048 px canvas the
// global layers hold 16 384 × 16 384 scores per head, so those passes were most of reading the
// picture. This kernel reads each score once and writes each probability once.
//
// It repeats the tensor path's arithmetic exactly, so the probabilities are the same bits: the
// same roundings in the same order (no fused multiply-adds), `expf`, and the sum taken the way
// Candle's reduction takes it, each of `blockDim.x` threads adding every `blockDim.x`-th value in
// turn and the threads then combined pairwise, halving each time. The host launches the same
// block size Candle does, the smallest power of two at least min(1024, keys).
//
// Part of SickustrationEX (Apache-2.0).

#include <stdint.h>

#define MAX_PER_THREAD 16
#define NEG_INF __int_as_float(0xff800000)

// One block per row. Row r's bias for key k = a * kw + b is rh[r * kh + a] + rw[r * kw + b];
// `has_bias` 0 skips it.
extern "C" __global__ void sam_bias_softmax(const float* scores, const float* rh, const float* rw, int keys, int kh,
                                            int kw, float scale, int has_bias, float* out) {
    __shared__ float shr[1024];
    const int tid = threadIdx.x;
    const size_t row = blockIdx.x;
    const float* in = scores + row * (size_t)keys;
    float values[MAX_PER_THREAD];

    float local_max = NEG_INF;
#pragma unroll
    for (int j = 0; j < MAX_PER_THREAD; ++j) {
        const int k = tid + j * blockDim.x;
        if (k < keys) {
            float v = __fmul_rn(in[k], scale);
            if (has_bias) {
                const int a = k / kw;
                const int b = k - a * kw;
                v = __fadd_rn(v, __fadd_rn(rh[row * kh + a], rw[row * kw + b]));
            }
            values[j] = v;
            local_max = fmaxf(local_max, v);
        }
    }

    // The row's maximum; any order gives the same value.
    shr[tid] = local_max;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) shr[tid] = fmaxf(shr[tid], shr[tid + s]);
    }
    __syncthreads();
    const float row_max = shr[0];
    __syncthreads();

    // The sum, in Candle's order.
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_PER_THREAD; ++j) {
        const int k = tid + j * blockDim.x;
        if (k < keys) {
            values[j] = expf(__fsub_rn(values[j], row_max));
            sum = __fadd_rn(sum, values[j]);
        }
    }
    shr[tid] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) shr[tid] = __fadd_rn(shr[tid], shr[tid + s]);
    }
    __syncthreads();
    const float total = shr[0];

    float* dst = out + row * (size_t)keys;
#pragma unroll
    for (int j = 0; j < MAX_PER_THREAD; ++j) {
        const int k = tid + j * blockDim.x;
        if (k < keys) dst[k] = __fdiv_rn(values[j], total);
    }
}
