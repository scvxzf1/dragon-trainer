// Production SM75 FP16 FlashAttention-2 backward (v4_64x64_pref_8w).
// Non-causal, dropout=0, D=128, scale=1/sqrt(128). All FP16 tensors are contiguous
// BSHD. Q/K/V/dO use uint4 (16B), O uses half2 (4B). LSE is contiguous [B, H, LSE_S] FP32
// natural-log (LSE_S may be padded >= S). Delta is dense [B, H, S] FP32.
// Zero atomics; zero libtorch headers so nvcc compiles in ~2s via ctypes.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <limits.h>
#include <stdint.h>

namespace {
constexpr int D = 128;
constexpr int ROWS = 64;
constexpr int COLS = 64;
constexpr int SLICE = 64;
constexpr int THREADS = 256;
constexpr int MATRIX = COLS * D;     // 8192 halfs = 16 KiB per K/V or Q/dO slice
constexpr int WEIGHTS = ROWS * COLS; // 4096 halfs = 8 KiB
constexpr float sm_scale = 0.08838834764831844f;  // 1 / sqrt(128)
constexpr float log2e = 1.4426950408889634f;
constexpr float qk_scale = sm_scale * log2e;

struct Frag { unsigned x[4]; };
struct Acc { float x[4]; };
struct Incoming { uint4 x[4], y[4]; };
struct Stats { float log2_lse, delta; };

// For |dO| < 2^-10 and finite FP16 O,V, |dP - delta| < 2*128*65504/1024.
// Even at P=1, 32x headroom fits after sm_scale. Preserve small dS on long rows.
constexpr float ds_gain = 32.f;

__device__ __forceinline__ unsigned check_pair(unsigned pair) {
    // Two FP16 magnitudes. Set each sign bit iff its magnitude >= 0x1400 (2^-10).
    // Addition cannot carry between the two unsigned 16-bit lanes.
    return (pair & 0x7fff7fffu) + 0x6c006c00u;
}

__device__ __forceinline__ bool large_dout(const Frag (&data)[8]) {
    unsigned flags = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) flags |= check_pair(data[i].x[j]);
    }
    return (flags & 0x80008000u) != 0;
}

__device__ __forceinline__ bool large_dout(const uint4 (&data)[4]) {
    unsigned flags = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 t = data[i];
        flags |= check_pair(t.x) | check_pair(t.y) | check_pair(t.z) | check_pair(t.w);
    }
    return (flags & 0x80008000u) != 0;
}

__device__ __forceinline__ void undo_gain(Acc* dg) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) dg[j].x[i] *= 1.f / ds_gain;
    }
}

__device__ __forceinline__ void mma(Acc& c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
        : "r"(a0), "r"(a1), "r"(b));
}

template<bool Transpose = false>
__device__ __forceinline__ Frag load4(const half* ptr) {
    const unsigned addr = __cvta_generic_to_shared(ptr);
    Frag r;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x[0]), "=r"(r.x[1]), "=r"(r.x[2]), "=r"(r.x[3])
                     : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x[0]), "=r"(r.x[1]), "=r"(r.x[2]), "=r"(r.x[3])
                     : "r"(addr) : "memory");
    }
    return r;
}

__device__ __forceinline__ int64_t head_base(int bh, int S, int H) {
    return (int64_t(bh / H) * S * H + bh % H) * D;
}

template<int Width>
__device__ __forceinline__ int swizzle(int row, int col) {
    return row * Width + (col ^ ((row & 7) * 8));
}

__device__ __forceinline__ int weight_offset(int row, int col) {
    return ((row / 8) * (COLS / 8) + col / 8) * 64;
}

__device__ __forceinline__ void stage64(half* dst, const half* src, int start, int S, int H) {
    constexpr int vectors = SLICE / 8;
    src += int64_t(start) * H * D;
    #pragma unroll
    for (int i = 0; i < ROWS * vectors / THREADS; ++i) {
        const int v = threadIdx.x + i * THREADS;
        const int r = v / vectors, d = (v % vectors) * 8;
        uint4 data = {};
        if (start + r < S) {
            data = *reinterpret_cast<const uint4*>(src + (int64_t(r) * H * D + d));
        }
        *reinterpret_cast<uint4*>(dst + swizzle<SLICE>(r, d)) = data;
    }
}

__device__ __forceinline__ Frag block16(const half* x, int row, int col) {
    const int lane = threadIdx.x & 31;
    return load4(x + swizzle<SLICE>(row + (lane & 15), col + (lane >> 4) * 8));
}

__device__ __forceinline__ void keep_owner(
    Frag* a, Frag* b, half* x, half* y, const half* src_a, const half* src_b,
    int start, int row, int S, int H) {
    #pragma unroll
    for (int d = 0; d < D; d += SLICE) {
        stage64(x, src_a + d, start, S, H);
        stage64(y, src_b + d, start, S, H);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < SLICE; k += 16) {
            a[(d + k) / 16] = block16(x, row, k);
            b[(d + k) / 16] = block16(y, row, k);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void dot_slice16(
    Acc* acc, const Frag* owner, const half* stream, int col) {
    #pragma unroll
    for (int k = 0; k < SLICE; k += 16) {
        const Frag a = owner[k / 16];
        const Frag b = block16(stream, col, k);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            mma(acc[h], a.x[0], a.x[1], b.x[h]);
            mma(acc[h], a.x[2], a.x[3], b.x[2 + h]);
        }
    }
}

template<bool Full>
__device__ __forceinline__ void fetch64(Incoming& tile, const half* x, const half* y,
                                        int base, int S, int H) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = base + (threadIdx.x >> 3) + (i & 1) * 32;
        const int d = (i >> 1) * 64 + (threadIdx.x & 7) * 8;
        const int64_t offset = int64_t(r) * H * D + d;
        if (Full || r < S) {
            tile.x[i] = __ldg(reinterpret_cast<const uint4*>(x + offset));
            tile.y[i] = __ldg(reinterpret_cast<const uint4*>(y + offset));
        } else {
            tile.x[i] = tile.y[i] = {};
        }
    }
}

__device__ __forceinline__ void publish64(const Incoming& tile, half* x, half* y) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = (threadIdx.x >> 3) + (i & 1) * 32;
        const int off = (i >> 1) * 4096 + swizzle<SLICE>(r, (threadIdx.x & 7) * 8);
        *reinterpret_cast<uint4*>(x + off) = tile.x[i];
        *reinterpret_cast<uint4*>(y + off) = tile.y[i];
    }
}

template<bool Full>
__device__ __forceinline__ Stats query_stats(
    const float* lse, const float* delta, int m, int S) {
    if (!Full && m >= S) return {};
    return {__ldg(lse + m) * log2e, __ldg(delta + m)};
}

template<bool KV, bool Full>
__device__ __forceinline__ void normalize16(
    Acc* s, const Stats* stats, int first, int col, int S, int group) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rc = (lane >> 2) + (i >> 1) * 8;
            const int cc = j * 8 + (lane & 3) * 2 + (i & 1);
            const float l = KV ? __shfl_sync(0xffffffff, stats[0].log2_lse, group + cc)
                               : stats[i >> 1].log2_lse;
            float x = s[j].x[i] * qk_scale - l;
            if (!Full && (first + rc >= S || col + cc >= S)) x = -CUDART_INF_F;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(s[j].x[i]) : "f"(x));
        }
    }
}

template<bool KV>
__device__ __forceinline__ void pack16(
    half* ds, half* p, const Acc* prob, const Acc* dp, const Stats* stats, int row, int col, bool boosted) {
    const int lane = threadIdx.x & 31;
    const float scale = boosted ? sm_scale * ds_gain : sm_scale;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float grad[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int cc = j * 8 + (lane & 3) * 2 + i;
                const float d = KV ? __shfl_sync(0xffffffff, stats[0].delta, (col & 16) + cc)
                                   : stats[h].delta;
                // Scale dS in FP32 before packing for dQ/dK. dV uses unscaled P.
                grad[i] = prob[j].x[2*h+i] * (dp[j].x[2*h+i] - d) * scale;
            }
            const int off = weight_offset(row + 8*h, col + 8*j) + lane * 2;
            *reinterpret_cast<half2*>(ds + off) = __floats2half2_rn(grad[0], grad[1]);
            if constexpr (KV) {
                *reinterpret_cast<half2*>(p + off) =
                    __floats2half2_rn(prob[j].x[2*h], prob[j].x[2*h+1]);
            }
        }
    }
}

__device__ __forceinline__ void update64(Acc* out, const half* weights, const half* x, int tid) {
    const int lane = tid & 31;
    const int row = (tid >> 6) * 16, stripe = (tid >> 5) & 1;
    const int d = stripe * 64;
    x += (d / SLICE) * SLICE * COLS;
    #pragma unroll
    for (int k = 0; k < COLS; k += 16) {
        const int offset = weight_offset(row + (lane & 8), k + (lane >> 4) * 8);
        const Frag a = load4(weights + offset + (lane & 7) * 8);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = d % SLICE + j * 32 + (lane >> 3) * 8;
                const Frag b = load4<true>(x + swizzle<SLICE>(k + 8*h + (lane & 7), c));
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma(out[4*j+n], a.x[2*h], a.x[2*h+1], b.x[n]);
                }
            }
        }
    }
}

__device__ __forceinline__ void store_stripe(
    half* dst, const Acc* out, int first, int stripe, int S, int H) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = first + (lane >> 2) + 8*h;
        if (r < S) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c = stripe * 64 + 8*j + 2*(lane & 3);
                *reinterpret_cast<half2*>(dst + int64_t(r) * H * D + c) =
                    __floats2half2_rn(out[j].x[2*h], out[j].x[2*h+1]);
            }
        }
    }
}

__global__ void preprocess_delta(const half* o, const half* dout, float* delta, int S, int H) {
    const int bh = blockIdx.y, lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m >= S) return;
    const int64_t off = head_base(bh, S, H) + int64_t(m) * H * D;
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = 32*i + lane;
        const float2 a = __half22float2(reinterpret_cast<const half2*>(o + off)[j]);
        const float2 b = __half22float2(reinterpret_cast<const half2*>(dout + off)[j]);
        sum += a.x*b.x + a.y*b.y;
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1) sum += __shfl_down_sync(0xffffffff, sum, step);
    if (!lane) delta[int64_t(bh) * S + m] = sum;
}

template<bool KV>
__global__ void
#ifdef __maxnreg__
__maxnreg__(KV ? 227 : 192)  // Keep the original SM75 register budget.
#endif
fa2_bwd_pref64(const half* q, const half* k, const half* v, const half* dout,
               const float* lse, const float* delta, half* grad, half* dv,
               int S, int H, int64_t lse_stride_h) {
    __shared__ __align__(16) half smem[2 * MATRIX + (KV ? 2 : 1) * WEIGHTS];
    half *x = smem, *y = x + MATRIX, *ds = y + MATRIX, *p = ds + WEIGHTS;
    const int bh = blockIdx.y, start = blockIdx.x * ROWS;
    const int lane = threadIdx.x & 31, row = (threadIdx.x >> 6) * 16;
    const int stripe = (threadIdx.x >> 5) & 1;
    const int64_t off = head_base(bh, S, H);
    const half *sx = (KV ? q : k) + off, *sy = (KV ? dout : v) + off;
    lse += int64_t(bh) * lse_stride_h;
    delta += int64_t(bh) * S;
    Frag a[8], b[8];
    keep_owner(a, b, x, y, (KV ? k : q) + off, (KV ? v : dout) + off, start, row, S, H);
    Stats stats[2] = {};
    if constexpr (!KV) {
        const int m = start + row + (lane >> 2);
        stats[0] = query_stats<false>(lse, delta, m, S);
        stats[1] = query_stats<false>(lse, delta, m + 8, S);
    }
    Acc dg[8] = {}, dval[8] = {};
    bool boosted = true;
    if constexpr (!KV) boosted = !__syncthreads_or(large_dout(b));
    Incoming incoming;
    if (S >= COLS) fetch64<true>(incoming, sx, sy, 0, S, H);
    else fetch64<false>(incoming, sx, sy, 0, S, H);
    #pragma unroll 1
    for (int base = 0; base < S; base += COLS) {
        const bool full = base + COLS <= S && start + ROWS <= S;
        publish64(incoming, x, y);
        // dQ owns a fixed dO tile. dK streams dO and can switch to unit
        // gain once. Reuse the publish barrier for the uniform decision.
        if (KV && boosted) {
            const bool large = __syncthreads_or(large_dout(incoming.y));
            if (large) {
                undo_gain(dg);
                boosted = false;
            }
        } else {
            __syncthreads();
        }
        if constexpr (KV) {
            const int m = base + stripe * 32 + lane;
            stats[0] = full ? query_stats<true>(lse, delta, m, S)
                            : query_stats<false>(lse, delta, m, S);
        }
        #pragma unroll
        for (int group = 0; group < 32; group += 16) {
            const int col = stripe * 32 + group;
            Acc s[2] = {}, dp[2] = {};
            dot_slice16(s, a, x, col);
            dot_slice16(s, a + 4, x + 4096, col);
            if (full) normalize16<KV, true>(s, stats, start + row, base + col, S, group);
            else normalize16<KV, false>(s, stats, start + row, base + col, S, group);
            dot_slice16(dp, b, y, col);
            dot_slice16(dp, b + 4, y + 4096, col);
            pack16<KV>(ds, p, s, dp, stats, row, col, boosted);
        }
        __syncthreads();
        const int next = base + COLS;
        if (next < S) {
            if (next <= S - COLS) fetch64<true>(incoming, sx, sy, next, S, H);
            else fetch64<false>(incoming, sx, sy, next, S, H);
        }
        unsigned tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
        update64(dg, ds, x, tid);
        if constexpr (KV) update64(dval, p, y, tid);
        __syncthreads();
    }
    if (boosted) undo_gain(dg);
    store_stripe(grad + off, dg, start + row, stripe, S, H);
    if constexpr (KV) store_stripe(dv + off, dval, start + row, stripe, S, H);
}

bool valid_shape(int B, int S, int H) {
    return B > 0 && H > 0 && int64_t(B) * H <= 65535 && S > 0 && S <= INT_MAX - 64;
}
}  // namespace

extern "C" int sm75_fa2_bwd_launch(
    const half* q, const half* k, const half* v, const half* o, const half* dout,
    const float* lse, float* delta, half* dq, half* dk, half* dv,
    int B, int S, int H, int64_t lse_stride_h, cudaStream_t stream) {
    if (!q || !k || !v || !o || !dout || !lse || !delta || !dq || !dk || !dv ||
        !valid_shape(B, S, H) || lse_stride_h < S ||
        uint64_t(lse_stride_h) > INT64_MAX / sizeof(float) / (uint64_t(B) * H)) {
        return cudaErrorInvalidValue;
    }
    preprocess_delta<<<dim3((S + 7) / 8, B * H), THREADS, 0, stream>>>(o, dout, delta, S, H);
    int err = cudaGetLastError();
    if (err) return err;
    const dim3 grid((S + ROWS - 1) / ROWS, B * H);
    fa2_bwd_pref64<true><<<grid, THREADS, 0, stream>>>(
        q, k, v, dout, lse, delta, dk, dv, S, H, lse_stride_h);
    err = cudaGetLastError();
    if (err) return err;
    fa2_bwd_pref64<false><<<grid, THREADS, 0, stream>>>(
        q, k, v, dout, lse, delta, dq, nullptr, S, H, lse_stride_h);
    return cudaGetLastError();
}
