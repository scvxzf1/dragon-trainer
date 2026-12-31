// Hygon BW (gfx936), packed BF16 [hidden | gate] -> v4 SiTU-GLU -> rowwise INT8.
// One Wave64 workgroup per row. Y is rounded to BF16 even when not stored.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <math.h>
#include <stdint.h>

namespace {
using BF = hip_bfloat16;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float reciprocal(float d) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_rcpf)
    return __builtin_amdgcn_rcpf(d);
#else
    return 1.0f / d;
#endif
}

// Keep expression order, saturation and RNE identical to bw_situ_kernels.hip.
__device__ __forceinline__ float situ_v4(float h, float g) {
    const float zg = (-0.5f * kLog2E) * g;
    const float zh = (-0.08f * kLog2E) * h;
    const float eg = __builtin_exp2f(zg > 63.5f ? 63.5f : zg);
    const float eh = __builtin_exp2f(zh > 63.5f ? 63.5f : zh);
    const float tg = __builtin_fmaf(2.0f, reciprocal(1.0f + eg), -1.0f);
    const float th = __builtin_fmaf(2.0f, reciprocal(1.0f + eh), -1.0f);
    const float sg = reciprocal(1.0f + eg * eg);
    const float a = 4.0f * tg * sg;
    const float b = 25.0f * th;
    return a * b;
}

__device__ __forceinline__ uint32_t rounded(float f) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, f);
    return bits + 0x7fffu + ((bits >> 16) & 1u);
}

__device__ __forceinline__ float lo(uint32_t pair) {
    return __builtin_bit_cast(float, pair << 16);
}

__device__ __forceinline__ float hi(uint32_t pair) {
    return __builtin_bit_cast(float, pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t situ_pair(uint32_t h, uint32_t g) {
    const uint32_t a = rounded(situ_v4(lo(h), lo(g)));
    const uint32_t b = rounded(situ_v4(hi(h), hi(g)));
    return (a >> 16) | (b & 0xffff0000u);
}

__device__ __forceinline__ float pair_max(uint32_t y) {
    return fmaxf(fabsf(lo(y)), fabsf(hi(y)));
}

template <int Threads>
__device__ __forceinline__ float row_multiplier(float peak, float* partial, float* scale) {
    constexpr int waves = Threads / 64;
    const unsigned tid = threadIdx.x;
    #pragma unroll
    for (int step = 32; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, step, 64));
    if ((tid & 63) == 0) partial[tid >> 6] = peak;
    __syncthreads();

    // Replicate the 4 or 8 partials across each wave for a single-barrier reduction.
    float amax = partial[tid & (waves - 1)];
    #pragma unroll
    for (int step = waves / 2; step; step >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, step, 64));

    // Jetfire k_bw_quant_rw_1pass<Threads, false> has no epsilon floor.
    if (tid == 0) *scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    return amax > 0.0f ? 127.0f / amax : 0.0f;
}

__device__ __forceinline__ int8_t quantize(float v, float inv_s) {
    const float qf = rintf(v * inv_s);
    return (int8_t)(int)fminf(fmaxf(qf, -127.0f), 127.0f);
}

__device__ __forceinline__ uint32_t quant_pair(uint32_t y, float inv_s) {
    const uint32_t a = static_cast<uint8_t>(quantize(lo(y), inv_s));
    const uint32_t b = static_cast<uint8_t>(quantize(hi(y), inv_s));
    return a | (b << 8);
}

template <int Threads, int K, bool Emit>
__global__ __launch_bounds__(Threads, 1)
void situ_quant_1pass(const uint4* __restrict__ combined, uint2* __restrict__ q,
                      float* __restrict__ s, uint4* __restrict__ y) {
    constexpr int width = K / 8;
    constexpr int packs = width / Threads;
    static_assert(width % Threads == 0 && packs >= 1 && packs <= 4);
    __shared__ float partial[Threads / 64];
    const size_t row = size_t(blockIdx.x) * width;
    combined += 2 * row;
    q += row;
    if constexpr (Emit) y += row;

    // At K=8192, 512 threads retain two uint4s (16 BF16 values) per lane.
    // All pack indices are compile-time constants after unrolling.
    uint4 cached[packs];
    float peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        const unsigned col = threadIdx.x + i * Threads;
        const uint4 h = combined[col], g = combined[width + col];
        const uint4 v{situ_pair(h.x, g.x), situ_pair(h.y, g.y),
                      situ_pair(h.z, g.z), situ_pair(h.w, g.w)};
        cached[i] = v;
        if constexpr (Emit) y[col] = v;
        const float ab = fmaxf(pair_max(v.x), pair_max(v.y));
        const float cd = fmaxf(pair_max(v.z), pair_max(v.w));
        peak = fmaxf(peak, fmaxf(ab, cd));
    }

    const float inv_s = row_multiplier<Threads>(peak, partial, s + blockIdx.x);
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        const uint4 v = cached[i];
        q[threadIdx.x + i * Threads] = uint2{
            quant_pair(v.x, inv_s) | (quant_pair(v.y, inv_s) << 16),
            quant_pair(v.z, inv_s) | (quant_pair(v.w, inv_s) << 16)};
    }
}

template <int Threads, bool Emit>
__global__ __launch_bounds__(Threads, 1)
void situ_quant_2pass(const BF* __restrict__ combined, int8_t* __restrict__ q,
                      float* __restrict__ s, BF* __restrict__ y, unsigned k) {
    __shared__ float partial[Threads / 64];
    const size_t row = size_t(blockIdx.x) * k;
    const BF* h = combined + 2 * row;
    const BF* g = h + k;
    float peak = 0.0f;
    for (unsigned col = threadIdx.x; col < k; col += Threads) {
        const BF v = BF(situ_v4(float(h[col]), float(g[col])));
        if constexpr (Emit) y[row + col] = v;
        peak = fmaxf(peak, fabsf(float(v)));
    }
    const float inv_s = row_multiplier<Threads>(peak, partial, s + blockIdx.x);
    for (unsigned col = threadIdx.x; col < k; col += Threads) {
        // Reuse the scalar BF16 output if requested. Otherwise recompute in place.
        BF v;
        if constexpr (Emit) v = y[row + col];
        else v = BF(situ_v4(float(h[col]), float(g[col])));
        q[row + col] = quantize(float(v), inv_s);
    }
}

template <int Threads, bool Emit>
void launch(const BF* x, int8_t* q, float* s, BF* y, int rows, int k, hipStream_t stream) {
    const bool aligned = ((uintptr_t(x) | uintptr_t(y)) & 15) == 0 && (uintptr_t(q) & 7) == 0;
    if (aligned && (k == 8192 || k == 4096)) {
        const auto* x4 = reinterpret_cast<const uint4*>(x);
        auto* q2 = reinterpret_cast<uint2*>(q);
        auto* y4 = reinterpret_cast<uint4*>(y);
        if (k == 8192)
            situ_quant_1pass<Threads, 8192, Emit><<<rows, Threads, 0, stream>>>(x4, q2, s, y4);
        else
            situ_quant_1pass<Threads, 4096, Emit><<<rows, Threads, 0, stream>>>(x4, q2, s, y4);
    } else {
        situ_quant_2pass<Threads, Emit><<<rows, Threads, 0, stream>>>(x, q, s, y, k);
    }
}
}  // namespace

// Null Y selects the quant-only specialization. No column scale in forward.
extern "C" int bw_situ_glu_quant_rw_bf16(
    const BF* x, int8_t* q, float* s, BF* y, int rows, int k, int threads, hipStream_t stream
) {
    if (rows < 0 || k <= 0 || (threads != 256 && threads != 512)) return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;
    if (!x || !q || !s) return hipErrorInvalidValue;
    if (threads == 512) {
        if (y) launch<512, true>(x, q, s, y, rows, k, stream);
        else launch<512, false>(x, q, s, y, rows, k, stream);
    } else {
        if (y) launch<256, true>(x, q, s, y, rows, k, stream);
        else launch<256, false>(x, q, s, y, rows, k, stream);
    }
    return int(hipGetLastError());
}
