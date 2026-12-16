// Helpers shared by our decode kernels. Part of SickustrationEX (Apache-2.0).
#pragma once

#include <stdint.h>

#define WARP 32
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// This lane's share of the dot product of a bf16 row with an f32 vector; `warp_sum` of the
// lanes' shares is the whole. `n` is a multiple of 4 and `row` is 8-byte aligned (checked on the
// host), so each lane reads four weights at once. A bf16 is the top half of an f32, so widening
// it is exact.
__device__ __forceinline__ float row_dot_lane(const uint16_t* row, const float* x, int n) {
    const int lane = threadIdx.x & (WARP - 1);
    float acc = 0.0f;
#pragma unroll 4
    for (int i = lane * 4; i < n; i += WARP * 4) {
        const uint2 packed = *reinterpret_cast<const uint2*>(row + i);
        acc += __uint_as_float(packed.x << 16) * x[i];
        acc += __uint_as_float(packed.x & 0xffff0000u) * x[i + 1];
        acc += __uint_as_float(packed.y << 16) * x[i + 2];
        acc += __uint_as_float(packed.y & 0xffff0000u) * x[i + 3];
    }
    return acc;
}

// Warp-wide dot product of a bf16 row with an f32 vector.
__device__ __forceinline__ float row_dot(const uint16_t* row, const float* x, int n) {
    return warp_sum(row_dot_lane(row, x, n));
}

// Warp-wide dot product of two f32 vectors.
__device__ __forceinline__ float dot_f32(const float* a, const float* b, int n) {
    const int lane = threadIdx.x & (WARP - 1);
    float acc = 0.0f;
    for (int i = lane; i < n; i += WARP) acc += a[i] * b[i];
    return warp_sum(acc);
}

__device__ __forceinline__ void load_shared(float* dst, const float* src, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
}

// Block-wide reduction; every thread gets the result. `scratch` holds one float per warp.
template <bool MAX>
__device__ float block_reduce(float v, float* scratch) {
    const int lane = threadIdx.x & (WARP - 1);
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = lane < warps ? scratch[lane] : (MAX ? NEG_INF : 0.0f);
    r = MAX ? warp_max(r) : warp_sum(r);
    return r;
}
