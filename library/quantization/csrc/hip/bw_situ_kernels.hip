// Hygon BW (gfx936), packed BF16 [hidden, gate] -> SiTU-GLU.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

namespace {
constexpr unsigned kBlock = 256;
constexpr float kLog2E = 1.4426950408889634f;

template <int V>
__device__ __forceinline__ float reciprocal(float d) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_rcpf)
    if constexpr (V != 1) return __builtin_amdgcn_rcpf(d);
#endif
    return 1.0f / d;
}

// Preserve the original v1/v2 math for A/B comparisons.
template <int V>
__device__ __forceinline__ float fast_tanh(float x, float& decay) {
    const float ax = __builtin_fabsf(x);
    decay = __builtin_exp2f((-2.0f * kLog2E) * ax);
    const float t = (1.0f - decay) * reciprocal<V>(1.0f + decay);
    return ax < 0x1p-12f ? x : __builtin_copysignf(ax > 9.0f ? 1.0f : t, x);
}

// Odd [7/8] relative minimax fit on [0,9], with P(0)=Q(0)=1.
// Horner chains are independent. Clamping prevents polynomial overflow and
// keeps the reconstructed sigmoid and both tanh derivatives in range.
__device__ __forceinline__ float rational_tanh(float x) {
    const float ax = __builtin_fabsf(x);
    const float u = ax > 9.0f ? 9.0f : ax;
    const float s = u * u;
    float p = __builtin_fmaf(s, 1.047630933e-5f, 0.002861040883f);
    p = __builtin_fmaf(s, p, 0.1284146127f);
    p = __builtin_fmaf(s, p, 1.0f);
    float q = __builtin_fmaf(s, 2.160311125e-7f, 0.0002260536048f);
    q = __builtin_fmaf(s, q, 0.02344594489f);
    q = __builtin_fmaf(s, q, 0.4617460217f);
    q = __builtin_fmaf(s, q, 1.0f);
    const float t = u * p * reciprocal<3>(q);
    return __builtin_copysignf(ax > 9.0f || t > 1.0f ? 1.0f : t, x);
}

struct Result {
    float first, second;
};

template <int V, bool Backward>
__device__ __forceinline__ Result situ(float h, float g, float dy) {
    float tg, th, sg;
    if constexpr (V == 3) {
        tg = rational_tanh(g * 0.25f);
        th = rational_tanh(h * 0.04f);
        // sigmoid(g) = (1 + tanh(g/4))^2 / (2 * (1 + tanh(g/4)^2)).
        const float plus = 1.0f + tg;
        sg = 0.5f * plus * plus * reciprocal<3>(1.0f + tg * tg);
    } else if constexpr (V == 4) {
        // eg = exp(-g/2). One square gives exp(-g), so cap the base-2
        // exponent at 63.5 to keep eg^2 <= 2^127, even for extreme BF16.
        const float zg = (-0.5f * kLog2E) * g;
        const float zh = (-0.08f * kLog2E) * h;
        const float eg = __builtin_exp2f(zg > 63.5f ? 63.5f : zg);
        const float eh = __builtin_exp2f(zh > 63.5f ? 63.5f : zh);
        tg = __builtin_fmaf(2.0f, reciprocal<4>(1.0f + eg), -1.0f);
        th = __builtin_fmaf(2.0f, reciprocal<4>(1.0f + eh), -1.0f);
        sg = reciprocal<4>(1.0f + eg * eg);
    } else {
        float eg, eh;
        tg = fast_tanh<V>(g * 0.25f, eg);
        th = fast_tanh<V>(h * 0.04f, eh);
        const float e = V == 2 ? eg * eg : __builtin_exp2f(-kLog2E * __builtin_fabsf(g));
        sg = (g < 0.0f ? e : 1.0f) * reciprocal<V>(1.0f + e);
    }
    const float a = 4.0f * tg * sg;
    const float b = 25.0f * th;
    if constexpr (Backward) {
        const float dh = dy * a * (1.0f - th * th);
        const float dg = dy * b * sg * ((1.0f - tg * tg) + 4.0f * tg * (1.0f - sg));
        return {dh, dg};
    }
    return {a * b, 0.0f};
}

// Keep each pair in a 32-bit word. No address-taken lane arrays or dynamic
// indexing. Round to nearest even by adding the low retained bit to the bias.
__device__ __forceinline__ uint32_t rounded(float f) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, f);
    return bits + 0x7fffu + ((bits >> 16) & 1u);
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    return (rounded(lo) >> 16) | (rounded(hi) & 0xffff0000u);
}

struct Pair {
    uint32_t first, second;
};

template <int V, bool Backward>
__device__ __forceinline__ Pair situ_pair(uint32_t h, uint32_t g, uint32_t dy) {
    const Result lo = situ<V, Backward>(
        __builtin_bit_cast(float, h << 16), __builtin_bit_cast(float, g << 16),
        __builtin_bit_cast(float, dy << 16));
    const Result hi = situ<V, Backward>(
        __builtin_bit_cast(float, h & 0xffff0000u), __builtin_bit_cast(float, g & 0xffff0000u),
        __builtin_bit_cast(float, dy & 0xffff0000u));
    return {pack(lo.first, hi.first), Backward ? pack(lo.second, hi.second) : 0u};
}

template <int V, bool Backward>
__device__ __forceinline__ void store_vector(
    uint4 h, uint4 g, uint4 dy, uint4* dst, size_t offset, unsigned width
) {
    const Pair a = situ_pair<V, Backward>(h.x, g.x, dy.x);
    const Pair b = situ_pair<V, Backward>(h.y, g.y, dy.y);
    const Pair c = situ_pair<V, Backward>(h.z, g.z, dy.z);
    const Pair d = situ_pair<V, Backward>(h.w, g.w, dy.w);
    dst[offset] = uint4{a.first, b.first, c.first, d.first};
    if constexpr (Backward) {
        dst[offset + width] = uint4{a.second, b.second, c.second, d.second};
    }
}

template <int V, bool Backward, int ILP>
__global__ __launch_bounds__(256)
void situ_vector(
    const uint4* __restrict__ dy, const uint4* __restrict__ x,
    uint4* __restrict__ dst, unsigned width
) {
    // width, col and offsets are in uint4 units. ILP=2 only sees complete tiles.
    const unsigned col = blockIdx.y * (ILP * kBlock) + threadIdx.x;
    if constexpr (ILP == 1) {
        if (col >= width) return;
    }
    // Put uniform 64-bit row offsets in the base pointers. Lane-local
    // offsets now fit in one 32-bit register even for large tensors.
    const size_t row = static_cast<size_t>(blockIdx.x) * width;
    x += 2 * row;
    dst += Backward ? 2 * row : row;
    if constexpr (Backward) dy += row;
    const uint4 h = x[col], g = x[col + width];
    uint4 grad{};
    if constexpr (Backward) grad = dy[col];

    // Prefetch both inputs in forward. In backward, stagger the next gate
    // and gradient loads so only one extra uint4 remains live across group 0.
    uint4 next_h, next_g;
    if constexpr (ILP == 2) {
        next_h = x[col + kBlock];
        if constexpr (!Backward) next_g = x[col + width + kBlock];
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
        // Compiler scheduling boundary only. No workgroup sync or LDS.
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
    store_vector<V, Backward>(h, g, grad, dst, col, width);
    if constexpr (ILP == 2) {
        if constexpr (Backward) {
            grad = dy[col + kBlock];
            next_g = x[col + width + kBlock];
        }
        store_vector<V, Backward>(next_h, next_g, grad, dst, col + kBlock, width);
    }
}

template <int V, bool Backward>
__global__ __launch_bounds__(256)
void situ_scalar(
    const hip_bfloat16* __restrict__ dy, const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ dst, unsigned half
) {
    const unsigned col = blockIdx.y * kBlock + threadIdx.x;
    if (col >= half) return;
    const size_t row = static_cast<size_t>(blockIdx.x) * half;
    const size_t base = 2 * row + col;
    const float grad = Backward ? static_cast<float>(dy[row + col]) : 0.0f;
    const Result r = situ<V, Backward>(static_cast<float>(x[base]), static_cast<float>(x[base + half]), grad);
    if constexpr (Backward) {
        dst[base] = hip_bfloat16(r.first);
        dst[base + half] = hip_bfloat16(r.second);
    } else {
        dst[row + col] = hip_bfloat16(r.first);
    }
}

template <int V, bool Backward>
int launch(const hip_bfloat16* dy, const hip_bfloat16* x, hip_bfloat16* dst,
           int rows, int half, hipStream_t stream) {
    if (rows < 0 || half <= 0) return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;
    if (!x || !dst || (Backward && !dy)) return hipErrorInvalidValue;
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(x) |
                                reinterpret_cast<uintptr_t>(dy) |
                                reinterpret_cast<uintptr_t>(dst);
    if ((half & 7) == 0 && (addresses & 15) == 0) {
        const auto* dy4 = reinterpret_cast<const uint4*>(dy);
        const auto* x4 = reinterpret_cast<const uint4*>(x);
        auto* dst4 = reinterpret_cast<uint4*>(dst);
        const unsigned width = half / 8;
        if constexpr (V == 4) {
            if (width % (2 * kBlock) == 0) {
                const dim3 grid(rows, width / (2 * kBlock));
                situ_vector<V, Backward, 2><<<grid, kBlock, 0, stream>>>(dy4, x4, dst4, width);
                return static_cast<int>(hipGetLastError());
            }
        }
        const dim3 grid(rows, (width + kBlock - 1) / kBlock);
        situ_vector<V, Backward, 1><<<grid, kBlock, 0, stream>>>(dy4, x4, dst4, width);
    } else {
        const dim3 grid(rows, (half + kBlock - 1) / kBlock);
        situ_scalar<V, Backward><<<grid, kBlock, 0, stream>>>(dy, x, dst, half);
    }
    return static_cast<int>(hipGetLastError());
}
}  // namespace

extern "C" int bw_situ_glu_fwd_bf16(
    const hip_bfloat16* x, hip_bfloat16* out, int rows, int half, hipStream_t stream
) {
    return launch<1, false>(nullptr, x, out, rows, half, stream);
}

extern "C" int bw_situ_glu_bwd_bf16(
    const hip_bfloat16* dy, const hip_bfloat16* x, hip_bfloat16* dx, int rows, int half, hipStream_t stream
) {
    return launch<1, true>(dy, x, dx, rows, half, stream);
}

extern "C" int bw_situ_glu_fwd_bf16_v2(
    const hip_bfloat16* x, hip_bfloat16* out, int rows, int half, hipStream_t stream
) {
    return launch<2, false>(nullptr, x, out, rows, half, stream);
}

extern "C" int bw_situ_glu_bwd_bf16_v2(
    const hip_bfloat16* dy, const hip_bfloat16* x, hip_bfloat16* dx, int rows, int half, hipStream_t stream
) {
    return launch<2, true>(dy, x, dx, rows, half, stream);
}

extern "C" int bw_situ_glu_fwd_bf16_v3(
    const hip_bfloat16* x, hip_bfloat16* out, int rows, int half, hipStream_t stream
) {
    return launch<3, false>(nullptr, x, out, rows, half, stream);
}

extern "C" int bw_situ_glu_bwd_bf16_v3(
    const hip_bfloat16* dy, const hip_bfloat16* x, hip_bfloat16* dx, int rows, int half, hipStream_t stream
) {
    return launch<3, true>(dy, x, dx, rows, half, stream);
}

extern "C" int bw_situ_glu_fwd_bf16_v4(
    const hip_bfloat16* x, hip_bfloat16* out, int rows, int half, hipStream_t stream
) {
    return launch<4, false>(nullptr, x, out, rows, half, stream);
}

extern "C" int bw_situ_glu_bwd_bf16_v4(
    const hip_bfloat16* dy, const hip_bfloat16* x, hip_bfloat16* dx, int rows, int half, hipStream_t stream
) {
    return launch<4, true>(dy, x, dx, rows, half, stream);
}
