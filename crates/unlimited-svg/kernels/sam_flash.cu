// The SAM image encoder's attention in one pass: scores, scale, decomposed relative-position
// bias, softmax and the weighted sum of values, without ever writing the scores out.
//
// On the 2048 px canvas the global layers attend 16 384 tokens to 16 384, so each head's scores
// were a 1 GB matrix that went to memory and back three times; reading the picture spent most of
// its time there. Here each block keeps 64 query rows and walks the keys 64 at a time, keeping a
// running maximum and sum per row (the online softmax), so the scores never leave the chip. The
// two products run on the tensor cores in TF32 with f32 sums.
//
// This does not give the same bits as the tensor path (TF32 products, fast exp, a different sum
// order); `UNLIMITED_SVG_EXACT=1` keeps the exact path.
//
// Part of SickustrationEX (Apache-2.0).

#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

#define HEAD_DIM 64
#define TILE 64
#define WARPS 4
#define ROWS_PER_WARP 16
#define NEG_INF __int_as_float(0xff800000)

typedef wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> FragBCol;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragBRow;
typedef wmma::fragment<wmma::accumulator, 16, 16, 8, float> FragC;

template <typename Frag>
__device__ __forceinline__ void to_tf32(Frag& frag) {
#pragma unroll
    for (int i = 0; i < frag.num_elements; i++) frag.x[i] = wmma::__float_to_tf32(frag.x[i]);
}

// Copies `rows` rows of 64 floats starting at row `first` into `tile`, zeros past `seq`.
__device__ __forceinline__ void load_tile(float* tile, const float* src, int first, int seq) {
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* tile4 = reinterpret_cast<float4*>(tile);
    for (int i = threadIdx.x; i < TILE * HEAD_DIM / 4; i += WARPS * 32) {
        const int r = i / (HEAD_DIM / 4);
        const int row = first + r;
        tile4[i] = row < seq ? src4[(size_t)row * (HEAD_DIM / 4) + i % (HEAD_DIM / 4)] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// q, k, v and out are (heads, seq, 64) f32. Grid (ceil(seq / 64), heads), 128 threads. With a
// bias, the bias of query i to key j = a * kw + b is rh[i * kh + a] + rw[i * kw + b], where rh
// is (heads, seq, kh) and rw (heads, seq, kw); `has_bias` 0 skips it.
extern "C" __global__ void __launch_bounds__(WARPS * 32)
    sam_flash_attention(const float* q, const float* k, const float* v, const float* rh, const float* rw, int seq,
                        int kh, int kw, float scale, int has_bias, float* out) {
    __shared__ __align__(16) float keys[TILE * HEAD_DIM];
    __shared__ __align__(16) float values[TILE * HEAD_DIM];
    // First the block's queries, then each warp's 16 × 64 scores, probabilities and products.
    __shared__ __align__(16) float scratch[WARPS * ROWS_PER_WARP * TILE];

    const int head = blockIdx.y;
    const int q0 = blockIdx.x * TILE;
    const size_t base = (size_t)head * seq * HEAD_DIM;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float* mine = scratch + warp * ROWS_PER_WARP * TILE;

    load_tile(scratch, q + base, q0, seq);
    __syncthreads();
    FragA query[HEAD_DIM / 8];
#pragma unroll
    for (int d = 0; d < HEAD_DIM / 8; d++) {
        wmma::load_matrix_sync(query[d], mine + d * 8, HEAD_DIM);
        to_tf32(query[d]);
    }

    // Each pair of lanes owns one query row, each lane half of its 64 columns.
    const int row = lane >> 1;
    const int half = (lane & 1) * 32;
    const int qi = q0 + warp * ROWS_PER_WARP + row;
    const bool live = qi < seq;
    const float* bias_h = (has_bias && live) ? rh + ((size_t)head * seq + qi) * kh : nullptr;
    const float* bias_w = (has_bias && live) ? rw + ((size_t)head * seq + qi) * kw : nullptr;
    float running_max = NEG_INF;
    float running_sum = 0.f;
    float acc[32];
#pragma unroll
    for (int c = 0; c < 32; c++) acc[c] = 0.f;

    for (int k0 = 0; k0 < seq; k0 += TILE) {
        __syncthreads();  // everyone is done with the last tile (and the queries)
        load_tile(keys, k + base, k0, seq);
        load_tile(values, v + base, k0, seq);
        __syncthreads();

        // scores = queries · keysᵀ; keys stored [key][dim] read as a column-major dim × key.
#pragma unroll
        for (int n = 0; n < TILE / 16; n++) {
            FragC s;
            wmma::fill_fragment(s, 0.f);
#pragma unroll
            for (int d = 0; d < HEAD_DIM / 8; d++) {
                FragBCol kt;
                wmma::load_matrix_sync(kt, keys + n * 16 * HEAD_DIM + d * 8, HEAD_DIM);
                to_tf32(kt);
                wmma::mma_sync(s, query[d], kt, s);
            }
            wmma::store_matrix_sync(mine + n * 16, s, TILE, wmma::mem_row_major);
        }
        __syncwarp();

        // Online softmax over this tile's 64 keys.
        float* srow = mine + row * TILE + half;
        float x[32];
        float tile_max = NEG_INF;
#pragma unroll
        for (int c = 0; c < 32; c++) {
            const int key = k0 + half + c;
            float value = NEG_INF;
            if (live && key < seq) {
                value = srow[c] * scale;
                if (bias_h) value += bias_h[key / kw] + bias_w[key % kw];
            }
            x[c] = value;
            tile_max = fmaxf(tile_max, value);
        }
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
        const float new_max = fmaxf(running_max, tile_max);
        const bool none = new_max == NEG_INF;
        const float keep = (none || running_max == NEG_INF) ? (none ? 1.f : 0.f) : __expf(running_max - new_max);
        float tile_sum = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c++) {
            const float p = (x[c] == NEG_INF) ? 0.f : __expf(x[c] - new_max);
            tile_sum += p;
            srow[c] = p;
        }
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1);
        running_sum = running_sum * keep + tile_sum;
        running_max = new_max;
#pragma unroll
        for (int c = 0; c < 32; c++) acc[c] *= keep;
        __syncwarp();

        // products = probabilities · values; the probabilities are read whole before the
        // products overwrite them.
        FragA probs[TILE / 8];
#pragma unroll
        for (int j = 0; j < TILE / 8; j++) {
            wmma::load_matrix_sync(probs[j], mine + j * 8, TILE);
            to_tf32(probs[j]);
        }
        __syncwarp();
#pragma unroll
        for (int n = 0; n < HEAD_DIM / 16; n++) {
            FragC o;
            wmma::fill_fragment(o, 0.f);
#pragma unroll
            for (int j = 0; j < TILE / 8; j++) {
                FragBRow vt;
                wmma::load_matrix_sync(vt, values + j * 8 * HEAD_DIM + n * 16, HEAD_DIM);
                to_tf32(vt);
                wmma::mma_sync(o, probs[j], vt, o);
            }
            wmma::store_matrix_sync(mine + n * 16, o, TILE, wmma::mem_row_major);
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 32; c++) acc[c] += srow[c];
    }

    if (live) {
        const float inv = running_sum > 0.f ? 1.f / running_sum : 0.f;
        float* dst = out + base + (size_t)qi * HEAD_DIM + half;
#pragma unroll
        for (int c = 0; c < 32; c++) dst[c] = acc[c] * inv;
    }
}
