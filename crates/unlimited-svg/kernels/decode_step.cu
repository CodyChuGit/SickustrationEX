// Every decoder layer of one decode step in a single launch.
//
// Run as separate kernels, a token took about 110 launches, and each small kernel spent much of
// its time starting up and draining while the memory bus sat idle; the step ran at well under
// half the speed the card can stream the weights. Here one cooperative launch keeps a block on
// every SM for the whole step. The blocks share the work of each phase (projections, attention,
// experts) and wait for each other at a grid-wide barrier between phases, about six times a
// layer. Small sequential work (residual adds, RMSNorm, the expert routing) is done by every
// block on its own copy, which is cheaper than another barrier.
//
// Data written by one block and read by another inside the launch is read with __ldcg, from L2,
// because L1 is not kept coherent between SMs.
//
// The arithmetic is that of the separate kernels, but sums are taken in a different order, so
// results can differ in the last bits; `UNLIMITED_SVG_EXACT=1` uses the separate kernels.
//
// Part of SickustrationEX (Apache-2.0).

#include "common.cuh"

// A layer's plan: PLAN_SLOTS 64-bit values, addresses or integers.
#define PLAN_IN_NORM 0    // bf16 [hidden]
#define PLAN_POST_NORM 1  // bf16 [hidden]
#define PLAN_Q 2          // bf16 [width, hidden], then K and V
#define PLAN_O 5          // bf16 [hidden, width]
#define PLAN_MOE 6        // 0: dense MLP, 1: mixture of experts
#define PLAN_GATE 7       // dense: bf16 gate [inter, hidden]; experts: bf16 router [experts, hidden]
#define PLAN_UP 8         // dense: bf16 up [inter, hidden]
#define PLAN_DOWN 9       // dense: bf16 down [hidden, inter]
#define PLAN_INTER 10     // dense intermediate width
#define PLAN_EXPERTS 11   // experts: address of every expert's gate, then up, then down address
#define PLAN_SHARED 12    // experts: shared gate, up, down (bf16), then their width at 15
#define PLAN_SHARED_INTER 15
#define PLAN_SLOTS 16

// A layer's cache: key buffer, value buffer (f32 [heads, capacity, head_dim]) and capacity.
#define CACHE_SLOTS 3

#define HEAD_DIM 128
#define CHUNK 32
#define KEYS_PER_WARP (CHUNK / (THREADS / WARP))
#define THREADS 256
#define MAX_EXPERTS 256
#define MAX_TOPK 16

struct StepArgs {
    const uint64_t* plans;
    const uint64_t* caches;
    float* resid;     // 2 × hidden: the residual stream, double-buffered
    const float* x_in;
    float* x_out;
    float* qkv;       // 3 × width
    float* partial;   // heads × chunks × (HEAD_DIM + 2)
    float* mixed;     // width
    float* attn_out;  // PARTS × hidden
    float* h;         // the widest MLP hidden row
    float* mlp_out;   // PARTS × hidden
    float* router_logits;  // experts
    const float* cos;
    const float* sin;
    unsigned* barrier;  // 2 counters, zero between launches
    unsigned long long* times;  // with timing on: the clock at the start and after each phase
    int layers;
    int hidden;
    int heads;
    int rope_dim;
    int past;
    int chunks;
    int experts;
    int topk;
    int moe_inter;
    int norm_topk;
    int barriers_only;  // 1: skip all work, to time the barriers alone (the result is wrong)
    float routed_scale;
    float eps;
    float inv_n;
    float inv_scale;
};

__device__ __forceinline__ float widen(uint16_t bits) { return __uint_as_float(static_cast<uint32_t>(bits) << 16); }

// This lane's share of dot(row, x) over `n` values, eight bf16 weights (16 bytes) a read. `n` is
// a multiple of 8 and `row` 16-byte aligned (checked on the host).
__device__ __forceinline__ float dot8_lane(const uint16_t* row, const float* x, int n) {
    const int lane = threadIdx.x & (WARP - 1);
    float acc = 0.0f;
#pragma unroll 4
    for (int i = lane * 8; i < n; i += WARP * 8) {
        const uint4 w = *reinterpret_cast<const uint4*>(row + i);
        const float4 a = *reinterpret_cast<const float4*>(x + i);
        const float4 b = *reinterpret_cast<const float4*>(x + i + 4);
        acc += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y;
        acc += __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w;
        acc += __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y;
        acc += __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
    }
    return acc;
}

__device__ __forceinline__ float dot8(const uint16_t* row, const float* x, int n) { return warp_sum(dot8_lane(row, x, n)); }

// Projections into `hidden` outputs are split in PARTS along their inputs, so twice as many
// warps share them; the parts' sums are added where the result is read.
#define PARTS 2

// Grid-wide barriers, and so timing marks, per layer.
#define PHASES 7

template <typename T>
__device__ __forceinline__ const T* ptr(uint64_t address) {
    return reinterpret_cast<const T*>(address);
}

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

// With timing on, block 0 notes the clock as mark `n`.
__device__ __forceinline__ void mark(const StepArgs& a, int n) {
    if (a.times && blockIdx.x == 0 && threadIdx.x == 0) a.times[n] = now_ns();
}

// Every block waits here until every block has arrived. The cooperative launch guarantees all
// blocks are resident, so none waits on one that cannot run.
__device__ void grid_sync(unsigned* barrier) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* generation = barrier + 1;
        const unsigned seen = *generation;
        __threadfence();
        if (atomicAdd(barrier, 1u) == gridDim.x - 1) {
            atomicExch(barrier, 0u);
            __threadfence();
            atomicAdd(barrier + 1, 1u);
        } else {
            while (*generation == seen) __nanosleep(20);
        }
        __threadfence();
    }
    __syncthreads();
}

// xs = RMSNorm(base + delta) × w, in this block's shared memory, where delta is the sum of its
// PARTS parts; `keep`, when given, gets base + delta.
__device__ void add_norm(const float* base, const float* delta, const uint16_t* w, const StepArgs& a, float* xs,
                         float* keep, float* scratch) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < a.hidden; i += blockDim.x) {
        float v = __ldcg(base + i);
        if (delta) {
#pragma unroll
            for (int p = 0; p < PARTS; ++p) v += __ldcg(delta + p * a.hidden + i);
        }
        xs[i] = v;
        if (keep) keep[i] = v;
        acc += v * v;
    }
    const float total = block_reduce<false>(acc, scratch);
    const float root = sqrtf(total * a.inv_n + a.eps);
    for (int i = threadIdx.x; i < a.hidden; i += blockDim.x) xs[i] = xs[i] / root * widen(w[i]);
    __syncthreads();
}

__device__ __forceinline__ float rope_at(const float* x, const float* cos, const float* sin, int d, int rope_dim) {
    if (d >= rope_dim) return __ldcg(x + d);
    const int half = rope_dim / 2;
    const float rotated = d < half ? -__ldcg(x + d + half) : __ldcg(x + d - half);
    return __ldcg(x + d) * cos[d] + rotated * sin[d];
}

// Softmax over the router's logits (in global memory, from the phase before) and greedy top-k,
// ties to the lower index; every block runs this on its own copy.
__device__ void route(const float* router_logits, const StepArgs& a, float* logits, int* idx, float* weight) {
    const int lane = threadIdx.x & (WARP - 1);
    const int warp = threadIdx.x / WARP;
    for (int e = threadIdx.x; e < a.experts; e += blockDim.x) logits[e] = __ldcg(router_logits + e);
    __syncthreads();
    if (warp == 0) {
        float m = NEG_INF;
        for (int e = lane; e < a.experts; e += WARP) m = fmaxf(m, logits[e]);
        m = warp_max(m);
        float sum = 0.0f;
        for (int e = lane; e < a.experts; e += WARP) {
            const float v = expf(logits[e] - m);
            logits[e] = v;
            sum += v;
        }
        sum = warp_sum(sum);
        for (int e = lane; e < a.experts; e += WARP) logits[e] /= sum;
        __syncwarp();
        float picked = 0.0f;
        for (int k = 0; k < a.topk; ++k) {
            float best_value = -1.0f;
            int best = -1;
            for (int e = lane; e < a.experts; e += WARP) {
                const float v = logits[e];
                if (v >= 0.0f && (best < 0 || v > best_value)) {
                    best_value = v;
                    best = e;
                }
            }
            for (int offset = WARP / 2; offset > 0; offset >>= 1) {
                const float other_value = __shfl_xor_sync(0xffffffffu, best_value, offset);
                const int other = __shfl_xor_sync(0xffffffffu, best, offset);
                if (other >= 0 && (best < 0 || other_value > best_value || (other_value == best_value && other < best))) {
                    best_value = other_value;
                    best = other;
                }
            }
            if (lane == 0) {
                idx[k] = best;
                weight[k] = best_value;
                picked += best_value;
                logits[best] = -1.0f;
            }
            __syncwarp();
        }
        if (lane == 0) {
            for (int k = 0; k < a.topk; ++k) {
                float w = weight[k];
                if (a.norm_topk && a.topk > 1) w /= picked + 1e-20f;
                weight[k] = w * a.routed_scale;
            }
        }
    }
    __syncthreads();
}

// One (head, chunk) of split attention for the whole block: scores CHUNK cached positions and
// writes their max, sum of exponentials and value mix. Chunk 0 also stores the token's rotated
// key and its value in the cache.
__device__ void attend_chunk(const StepArgs& a, int head, int chunk, float* cache_k, float* cache_v, int cap, float* work) {
    float* q = work;
    float* k = work + HEAD_DIM;
    float* s = work + 2 * HEAD_DIM;           // CHUNK
    float* mix = work + 2 * HEAD_DIM + CHUNK;  // 2 × HEAD_DIM
    float* stats = mix + 2 * HEAD_DIM;          // max, sum
    const int width = a.heads * HEAD_DIM;
    const float* q_in = a.qkv + head * HEAD_DIM;
    const float* k_in = a.qkv + width + head * HEAD_DIM;
    const float* v_in = a.qkv + 2 * width + head * HEAD_DIM;
    const int tid = threadIdx.x;
    if (tid < HEAD_DIM) {
        q[tid] = rope_at(q_in, a.cos, a.sin, tid, a.rope_dim);
        k[tid] = rope_at(k_in, a.cos, a.sin, tid, a.rope_dim);
        if (chunk == 0) {
            const size_t row = ((size_t)head * cap + a.past) * HEAD_DIM + tid;
            cache_k[row] = k[tid];
            cache_v[row] = __ldcg(v_in + tid);
        }
    }
    __syncthreads();

    const int len = a.past + 1;
    const int start = chunk * CHUNK;
    const int count = min(CHUNK, len - start);
    const int lane = tid & (WARP - 1);
    const int warp = tid / WARP;
    const float4 q4 = reinterpret_cast<const float4*>(q)[lane];
    float dots[KEYS_PER_WARP];
#pragma unroll
    for (int r = 0; r < KEYS_PER_WARP; ++r) {
        const int i = warp * KEYS_PER_WARP + r;
        const int t = start + i;
        float acc = 0.0f;
        if (i < count) {
            const float4* key = reinterpret_cast<const float4*>(t < a.past ? cache_k + ((size_t)head * cap + t) * HEAD_DIM : k);
            const float4 b = key[lane];
            acc = q4.x * b.x + q4.y * b.y + q4.z * b.z + q4.w * b.w;
        }
        dots[r] = acc;
    }
#pragma unroll
    for (int r = 0; r < KEYS_PER_WARP; ++r) {
        const float dot = warp_sum(dots[r]);
        const int i = warp * KEYS_PER_WARP + r;
        if (lane == 0 && i < count) s[i] = dot * a.inv_scale;
    }
    __syncthreads();

    if (warp == 0) {
        float v[CHUNK / WARP];
        float m = NEG_INF;
#pragma unroll
        for (int j = 0; j < CHUNK / WARP; ++j) {
            const int i = lane + j * WARP;
            v[j] = i < count ? s[i] : NEG_INF;
            m = fmaxf(m, v[j]);
        }
        m = warp_max(m);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < CHUNK / WARP; ++j) {
            const int i = lane + j * WARP;
            const float e = i < count ? __expf(v[j] - m) : 0.0f;
            s[i] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            stats[0] = m;
            stats[1] = sum;
        }
    }
    __syncthreads();

    const int d = tid & (HEAD_DIM - 1);
    const int part = tid / HEAD_DIM;
    const int first = part * (CHUNK / 2);
    const int last = min(first + CHUNK / 2, count);
    float acc = 0.0f;
#pragma unroll 8
    for (int i = first; i < last; ++i) {
        const int t = start + i;
        acc += s[i] * (t < a.past ? cache_v[((size_t)head * cap + t) * HEAD_DIM + d] : __ldcg(v_in + d));
    }
    mix[part * HEAD_DIM + d] = acc;
    __syncthreads();
    if (tid < HEAD_DIM) {
        float* out = a.partial + ((size_t)head * a.chunks + chunk) * (HEAD_DIM + 2);
        out[tid] = mix[tid] + mix[HEAD_DIM + tid];
        if (tid == 0) {
            out[HEAD_DIM] = stats[0];
            out[HEAD_DIM + 1] = stats[1];
        }
    }
    __syncthreads();
}

// Grid: every SM's share of resident blocks (cooperative launch), THREADS threads, dynamic
// shared memory (hidden + widest) floats, where widest is the largest of width, the widest MLP
// hidden row and the attention work area.
extern "C" __global__ void __launch_bounds__(THREADS) decode_step(const StepArgs a) {
    extern __shared__ float shared[];
    float* xs = shared;
    float* wide = shared + a.hidden;
    __shared__ float scratch[WARP];
    __shared__ float logits[MAX_EXPERTS];
    __shared__ int route_idx[MAX_TOPK];
    __shared__ float route_weight[MAX_TOPK];

    const int lane = threadIdx.x & (WARP - 1);
    const int warps = blockDim.x / WARP;
    const int global_warp = blockIdx.x * warps + threadIdx.x / WARP;
    const int all_warps = gridDim.x * warps;
    const int hidden = a.hidden;
    const int width = a.heads * HEAD_DIM;
    const bool writer = blockIdx.x == 0;

    const float* base = a.x_in;
    const float* delta = nullptr;
    int next = 0;
    mark(a, 0);
    if (a.barriers_only) {
        for (int i = 0; i < a.layers * PHASES; ++i) {
            grid_sync(a.barrier);
            mark(a, 1 + i);
        }
        return;
    }
    for (int layer = 0; layer < a.layers; ++layer) {
        const uint64_t* plan = a.plans + (size_t)layer * PLAN_SLOTS;
        const uint64_t* cache = a.caches + (size_t)layer * CACHE_SLOTS;

        // The residual so far and the input norm; block 0 keeps the residual.
        float* keep = a.resid + next * hidden;
        add_norm(base, delta, ptr<uint16_t>(plan[PLAN_IN_NORM]), a, xs, writer ? keep : nullptr, scratch);
        base = keep;
        next ^= 1;

        // q, k and v projections.
        for (int r = global_warp; r < 3 * width; r += all_warps) {
            const uint16_t* w = ptr<uint16_t>(plan[PLAN_Q + r / width]) + (size_t)(r % width) * hidden;
            const float v = dot8(w, xs, hidden);
            if (lane == 0) a.qkv[r] = v;
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 0);

        // Split attention over (head, chunk).
        float* cache_k = reinterpret_cast<float*>(cache[0]);
        float* cache_v = reinterpret_cast<float*>(cache[1]);
        const int cap = (int)cache[2];
        for (int item = blockIdx.x; item < a.heads * a.chunks; item += gridDim.x) {
            attend_chunk(a, item / a.chunks, item % a.chunks, cache_k, cache_v, cap, wide);
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 1);

        // Merge each head's chunks.
        for (int head = blockIdx.x; head < a.heads; head += gridDim.x) {
            const int d = threadIdx.x;
            if (d < HEAD_DIM) {
                const float* p = a.partial + (size_t)head * a.chunks * (HEAD_DIM + 2);
                float m = NEG_INF;
                for (int c = 0; c < a.chunks; ++c) m = fmaxf(m, __ldcg(p + c * (HEAD_DIM + 2) + HEAD_DIM));
                float total = 0.0f;
                float merged = 0.0f;
                for (int c = 0; c < a.chunks; ++c) {
                    const float* row = p + c * (HEAD_DIM + 2);
                    const float scale = expf(__ldcg(row + HEAD_DIM) - m);
                    total += __ldcg(row + HEAD_DIM + 1) * scale;
                    merged += __ldcg(row + d) * scale;
                }
                a.mixed[head * HEAD_DIM + d] = merged / total;
            }
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 2);

        // Output projection.
        for (int i = threadIdx.x; i < width; i += blockDim.x) wide[i] = __ldcg(a.mixed + i);
        __syncthreads();
        const int half_width = width / PARTS;
        for (int r = global_warp; r < PARTS * hidden; r += all_warps) {
            const int part = r / hidden;
            const int row = r % hidden;
            const float v = dot8(ptr<uint16_t>(plan[PLAN_O]) + (size_t)row * width + part * half_width, wide + part * half_width, half_width);
            if (lane == 0) a.attn_out[r] = v;
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 3);

        // Residual add and the post-attention norm; then the expert routing.
        keep = a.resid + next * hidden;
        add_norm(base, a.attn_out, ptr<uint16_t>(plan[PLAN_POST_NORM]), a, xs, writer ? keep : nullptr, scratch);
        base = keep;
        next ^= 1;
        const bool moe = plan[PLAN_MOE] != 0;
        const uint64_t* expert_table = ptr<uint64_t>(plan[PLAN_EXPERTS]);
        const int shared_inter = (int)plan[PLAN_SHARED_INTER];
        const int inter = moe ? a.moe_inter : (int)plan[PLAN_INTER];
        const int routed_rows = moe ? a.topk * inter : 0;
        const int rows = moe ? routed_rows + shared_inter : inter;

        // Gate and up projections and their SiLU product, for the rows that need no routing
        // (a dense MLP's, the shared experts'), alongside the router's logits.
        const int first_rows = moe ? a.experts + shared_inter : inter;
        for (int r = global_warp; r < first_rows; r += all_warps) {
            if (moe && r < a.experts) {
                const float logit = dot8(ptr<uint16_t>(plan[PLAN_GATE]) + (size_t)r * hidden, xs, hidden);
                if (lane == 0) a.router_logits[r] = logit;
                continue;
            }
            const int row = moe ? r - a.experts : r;
            const size_t at = (size_t)row * hidden;
            const uint16_t* gate = ptr<uint16_t>(moe ? plan[PLAN_SHARED] : plan[PLAN_GATE]) + at;
            const uint16_t* up = ptr<uint16_t>(moe ? plan[PLAN_SHARED + 1] : plan[PLAN_UP]) + at;
            float g = dot8_lane(gate, xs, hidden);
            float u = dot8_lane(up, xs, hidden);
            g = warp_sum(g);
            u = warp_sum(u);
            if (lane == 0) a.h[routed_rows + row] = g / (1.0f + expf(-g)) * u;
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 4);

        // The routing (every block on its own copy), then the chosen experts' gate and up rows.
        if (moe) {
            route(a.router_logits, a, logits, route_idx, route_weight);
            for (int r = global_warp; r < routed_rows; r += all_warps) {
                const int expert = route_idx[r / inter];
                const size_t at = (size_t)(r % inter) * hidden;
                float g = dot8_lane(ptr<uint16_t>(expert_table[expert]) + at, xs, hidden);
                float u = dot8_lane(ptr<uint16_t>(expert_table[a.experts + expert]) + at, xs, hidden);
                g = warp_sum(g);
                u = warp_sum(u);
                if (lane == 0) a.h[r] = g / (1.0f + expf(-g)) * u;
            }
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 5);

        // Down projections, weighted by the routing, plus the shared experts.
        for (int i = threadIdx.x; i < rows; i += blockDim.x) wide[i] = __ldcg(a.h + i);
        __syncthreads();
        // The inputs (every chosen expert's row of h, then the shared experts') are split in
        // PARTS ranges; a range boundary may fall inside an expert.
        const int part_len = (rows / PARTS + 7) & ~7;
        for (int r = global_warp; r < PARTS * hidden; r += all_warps) {
            const int part = r / hidden;
            const int row = r % hidden;
            const int lo = part * part_len;
            const int hi = min(rows, lo + part_len);
            float acc = 0.0f;
            if (!moe) {
                if (lo < hi) acc = dot8_lane(ptr<uint16_t>(plan[PLAN_DOWN]) + (size_t)row * inter + lo, wide + lo, hi - lo);
            } else {
                const int segments = a.topk + (shared_inter > 0 ? 1 : 0);
                for (int k = 0; k < segments; ++k) {
                    const bool routed = k < a.topk;
                    const int start = k * inter;
                    const int len = routed ? inter : shared_inter;
                    const int from = max(lo, start);
                    const int to = min(hi, start + len);
                    if (from >= to) continue;
                    const uint16_t* down = routed ? ptr<uint16_t>(expert_table[2 * a.experts + route_idx[k]]) + (size_t)row * inter
                                                  : ptr<uint16_t>(plan[PLAN_SHARED + 2]) + (size_t)row * shared_inter;
                    const float part_sum = dot8_lane(down + (from - start), wide + from, to - from);
                    acc += routed ? route_weight[k] * part_sum : part_sum;
                }
            }
            acc = warp_sum(acc);
            if (lane == 0) a.mlp_out[r] = acc;
        }
        grid_sync(a.barrier);
        mark(a, 1 + layer * PHASES + 6);
        delta = a.mlp_out;
    }

    if (writer) {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float v = __ldcg(base + i);
            if (delta) {
#pragma unroll
                for (int p = 0; p < PARTS; ++p) v += __ldcg(delta + p * hidden + i);
            }
            a.x_out[i] = v;
        }
    }
}
