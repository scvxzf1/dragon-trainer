// SM75 FP16 non-causal FlashAttention-2 forward, dropout=0, D=128.
// BSHD input/output, dense [B,H,S] natural-log LSE for sm75_fa2_bwd.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

namespace {
constexpr int D = 128;
constexpr int BN = 64;
constexpr float sm_scale = 0.08838834764831844f;
constexpr float log2e = 1.4426950408889634f;
constexpr float qk_scale = sm_scale * log2e;
constexpr float ln2 = 0.6931471805599453f;

struct Frag { unsigned x[4]; };
struct Acc { float x[4]; };
struct Prob { unsigned a[2]; };
struct Row { float m, l; };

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

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Eight 16-byte rows within each 8x8 matrix cover all 32 banks.
__device__ __forceinline__ int swizzle(int row, int col) {
    return row * D + (col ^ ((row & 7) * 8));
}

template<int Rows, int Threads>
struct Tile {
    static constexpr int count = Rows * D / (Threads * 8);
    uint4 vec[count];

    __device__ __forceinline__ void fetch(const half* src, int start, int S, int H) {
        const int r = threadIdx.x / 16, d = (threadIdx.x & 15) * 8;
        src += int64_t(start) * H * D;
        // Intra-tile offsets fit in 32 bits even for H=65535.
        const int stride = H * D;
        if (start <= S - Rows) {
            #pragma unroll
            for (int i = 0; i < count; ++i) {
                const int row = r + i * (Threads / 16);
                vec[i] = __ldg(reinterpret_cast<const uint4*>(src + row * stride + d));
            }
            return;
        }
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const int row = r + i * (Threads / 16);
            vec[i] = start + row < S ? __ldg(reinterpret_cast<const uint4*>(src + row * stride + d))
                                     : uint4{};
        }
    }

    __device__ __forceinline__ void publish(half* dst) const {
        const int r = threadIdx.x / 16, d = (threadIdx.x & 15) * 8;
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const int row = r + i * (Threads / 16);
            *reinterpret_cast<uint4*>(dst + swizzle(row, d)) = vec[i];
        }
    }
};

// x4 order: top-left, bottom-left, top-right, bottom-right.
__device__ __forceinline__ Frag block16(const half* x, int row, int d) {
    const int lane = threadIdx.x & 31;
    return load4(x + swizzle(row + (lane & 15), d + (lane >> 4) * 8));
}

template<int N>
__device__ __forceinline__ void scores(Acc (&s)[N], const Frag* q, const half* k, int col) {
    #pragma unroll
    for (int d = 0; d < D; d += 16) {
        const Frag a = q[d / 16];
        #pragma unroll
        for (int j = 0; j < N; j += 2) {
            const Frag b = block16(k, col + j * 8, d);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                mma(s[j+h], a.x[0], a.x[1], b.x[h]);
                mma(s[j+h], a.x[2], a.x[3], b.x[2+h]);
            }
        }
    }
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}

__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

// Variant 1 splits a 16-row group between adjacent warps (32 keys, 64 output
// channels each). After QK both warps reuse K storage for P and row statistics.
struct Exchange {
    unsigned p[8][4][2][32];
    float maximum[8][16];
    float sum[8][16];
};
static_assert(sizeof(Exchange) <= BN * D * sizeof(half));

template<int N, int M>
__device__ __forceinline__ void softmax(
    Acc (&s)[N], Acc (&out)[M], Prob* p, Row* rows, int remaining, Exchange* shared) {
    constexpr bool split = N == 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = j * 8 + (lane & 3) * 2 + (i & 1);
            // Round before subtraction, including for very large equal logits.
            float x = __fmul_rn(s[j].x[i], qk_scale);
            if (remaining < N * 8 && c >= remaining) x = -CUDART_INF_F;
            s[j].x[i] = x;
            mx[i/2] = fmaxf(mx[i/2], x);
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) mx[h] = quad_max(mx[h]);
    if constexpr (split) {
        __syncthreads();  // All ldmatrix reads from K have completed.
        if (!(lane & 3)) {
            shared->maximum[warp][lane/4] = mx[0];
            shared->maximum[warp][lane/4+8] = mx[1];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = lane / 4 + 8*h;
        if constexpr (split) mx[h] = fmaxf(mx[h], shared->maximum[warp^1][r]);
        const float m_new = fmaxf(rows[h].m, mx[h]);
        const float origin = m_new == -CUDART_INF_F ? 0.f : m_new;
        const float alpha = ex2(rows[h].m - origin);
        rows[h].m = m_new;
        rows[h].l *= alpha;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            out[j].x[2*h] *= alpha;
            out[j].x[2*h+1] *= alpha;
        }
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float a = ex2(s[j].x[2*h] - origin);
            const float b = ex2(s[j].x[2*h+1] - origin);
            sum += a + b;
            const half2 pair = __floats2half2_rn(a, b);
            unsigned packed;
            memcpy(&packed, &pair, sizeof(packed));
            if constexpr (split) shared->p[warp][j][h][lane] = packed;
            else p[j].a[h] = packed;
        }
        sum = quad_sum(sum);
        if constexpr (split) {
            if (!(lane & 3)) shared->sum[warp][r] = sum;
        } else {
            rows[h].l += sum;
        }
    }
    if constexpr (split) {
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = lane / 4 + 8*h;
            rows[h].l += shared->sum[warp & ~1][r] + shared->sum[warp | 1][r];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                p[j].a[h] = shared->p[(warp & ~1) + j/4][j%4][h][lane];
        }
    }
}

template<int M>
__device__ __forceinline__ void update(Acc (&out)[M], const Prob* p, const half* v, int stripe) {
    const int lane = threadIdx.x & 31;
    // P.a[0/1] holds the lane's consecutive key pair for rows g and g+8.
    // Transposing V supplies that same pair at output column 8*n+g, g=lane/4.
    #pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
        #pragma unroll
        for (int d = 0; d < M; d += 4) {
            const int col = stripe + d*8 + (lane >> 3)*8;
            const Frag b = load4<true>(v + swizzle(j*8 + (lane & 7), col));
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                mma(out[d+n], p[j].a[0], p[j].a[1], b.x[n]);
        }
    }
}

template<int M>
__device__ __forceinline__ void store(
    half* o, float* lse, const Acc (&out)[M], const Row* rows,
    int start, int stripe, int S, int H) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = start + lane/4 + h*8;
        if (r < S) {
            const float l = rows[h].l;
            const float inv = l > 0.f ? __frcp_rn(l) : 0.f;
            if (!stripe && !(lane & 3))
                lse[r] = l > 0.f ? (rows[h].m + log2f(l)) * ln2 : -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const int d = stripe + j*8 + (lane & 3)*2;
                *reinterpret_cast<half2*>(o + int64_t(r) * H * D + d) =
                    __floats2half2_rn(out[j].x[2*h] * inv, out[j].x[2*h+1] * inv);
            }
        }
    }
}

template<int Variant>
__global__ void
#ifdef __maxnreg__
__maxnreg__(Variant == 1 ? 128 : 255)  // Budget two 256-thread CTAs for the split variant.
#endif
fa2_fwd(const half* q, const half* k, const half* v, half* o, float* lse, int S, int H) {
    constexpr int BM = Variant == 2 ? 128 : 64;
    constexpr int Threads = Variant == 0 || Variant == 3 ? 128 : 256;
    constexpr bool split = Variant == 1, prefetch = Variant == 3;
    constexpr int N = split ? 4 : 8, M = split ? 8 : 16;
    __shared__ __align__(16) half smem[2 * BN * D];
    const int bh = blockIdx.y, start = blockIdx.x * BM, warp = threadIdx.x >> 5;
    const int row = (split ? warp / 2 : warp) * 16;
    const int stripe = split ? (warp & 1) : 0;
    const int64_t offset = (int64_t(bh / H) * S * H + bh % H) * D;
    half *sk = smem, *sv = smem + BN * D;

    Tile<BM, Threads> query;
    query.fetch(q + offset, start, S, H);
    query.publish(smem);
    __syncthreads();
    Frag resident[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) resident[j] = block16(smem, row, j * 16);
    __syncthreads();

    Acc out[M] = {};
    Row rows[2] = {{-CUDART_INF_F, 0.f}, {-CUDART_INF_F, 0.f}};
    Tile<BN, Threads> keys, values;
    if constexpr (prefetch) {
        keys.fetch(k + offset, 0, S, H);
        values.fetch(v + offset, 0, S, H);
    }
    #pragma unroll 1
    for (int base = 0; base < S; base += BN) {
        if constexpr (!prefetch) {
            keys.fetch(k + offset, base, S, H);
            values.fetch(v + offset, base, S, H);
        }
        keys.publish(sk);
        values.publish(sv);
        __syncthreads();
        const int next = base + BN;
        if (prefetch && next < S) keys.fetch(k + offset, next, S, H);
        Acc s[N] = {};
        scores(s, resident, sk, stripe * 32);
        Prob p[8];
        softmax(s, out, p, rows, S - base - stripe * 32, reinterpret_cast<Exchange*>(sk));
        if (prefetch && next < S) values.fetch(v + offset, next, S, H);
        update(out, p, sv, stripe * 64);
        __syncthreads();
    }
    store(o + offset, lse + int64_t(bh) * S, out, rows, start + row, stripe * 64, S, H);
}
}  // namespace

extern "C" int sm75_fa2_fwd_launch(
    const half* q, const half* k, const half* v, half* o, float* lse,
    int B, int S, int H, int variant, cudaStream_t stream) {
    if (!q || !k || !v || !o || !lse || B <= 0 || H <= 0 || int64_t(B) * H > 65535 ||
        S <= 0 || S > INT_MAX - 64 || ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v)) & 15) ||
        ((uintptr_t(o) | uintptr_t(lse)) & 3)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(1 + (S - 1) / (variant == 2 ? 128 : 64), B * H);
    switch (variant) {
        case 0: fa2_fwd<0><<<grid, 128, 0, stream>>>(q, k, v, o, lse, S, H); break;
        case 1: fa2_fwd<1><<<grid, 256, 0, stream>>>(q, k, v, o, lse, S, H); break;
        case 2: fa2_fwd<2><<<grid, 256, 0, stream>>>(q, k, v, o, lse, S, H); break;
        case 3: fa2_fwd<3><<<grid, 128, 0, stream>>>(q, k, v, o, lse, S, H); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
