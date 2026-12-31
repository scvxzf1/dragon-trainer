// Anima exact GELU and rowwise activation quantization on Hygon BW (gfx936).
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <math.h>
#include <stdint.h>

namespace {
using BF = hip_bfloat16;
constexpr float kAlpha = 0.70710678118654752440f;
constexpr float kBeta = 0.39894228040143267794f;

__device__ __forceinline__ float gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * kAlpha));
}

__device__ __forceinline__ float gelu_grad(float xf, float dyf) {
    // Outside this range the FP32 PDF vanishes. Avoid inf * 0 for either tail.
    if (!isfinite(xf) || fabsf(xf) > 15.0f) {
        if (isnan(xf)) return xf;
        return dyf * (xf > 0.0f ? 1.0f : 0.0f);
    }
    const float cdf = 0.5f * (1.0f + erff(xf * kAlpha));
    const float pdf = kBeta * expf(-0.5f * xf * xf);
    return dyf * (cdf + xf * pdf);
}

// Return the BF16 payload, rounding halfway cases to an even retained bit.
__device__ __forceinline__ uint16_t rne(float v) {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float low(uint32_t pair) {
    return __builtin_bit_cast(float, pair << 16);
}

__device__ __forceinline__ float high(uint32_t pair) {
    return __builtin_bit_cast(float, pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack(float a, float b) {
    return uint32_t(rne(a)) | (uint32_t(rne(b)) << 16);
}

__device__ __forceinline__ uint32_t activate_pair(uint32_t x) {
    return pack(gelu(low(x)), gelu(high(x)));
}

__device__ __forceinline__ float pair_peak(uint32_t y) {
    return fmaxf(fabsf(low(y)), fabsf(high(y)));
}

__device__ __forceinline__ int8_t quantize(float value, float inv_s) {
    const float code = rintf(value * inv_s);
    return static_cast<int8_t>(fminf(fmaxf(code, -127.0f), 127.0f));
}

__device__ __forceinline__ uint32_t quantize_pair(uint32_t y, float inv_s) {
    const uint32_t a = static_cast<uint8_t>(quantize(low(y), inv_s));
    const uint32_t b = static_cast<uint8_t>(quantize(high(y), inv_s));
    return a | (b << 8);
}

template <int Threads>
__device__ __forceinline__ float row_multiplier(float peak, float* partial, float* scale) {
    constexpr int waves = Threads / 64;
    const unsigned tid = threadIdx.x;
    #pragma unroll
    for (int mask = 32; mask; mask >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, mask, 64));
    if (tid % 64 == 0) partial[tid / 64] = peak;
    __syncthreads();

    // Each group of 4/8 lanes now owns all wave maxima. No second barrier.
    float amax = partial[tid % waves];
    #pragma unroll
    for (int mask = waves / 2; mask; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, mask, 64));
    if (tid == 0) *scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    return amax > 0.0f ? 127.0f / amax : 0.0f;
}

template <int Threads, int K, bool Emit>
__global__ __launch_bounds__(Threads, 1)
void gelu_quant_1pass(const uint4* __restrict__ x, uint2* __restrict__ q,
                      float* __restrict__ s, uint4* __restrict__ y) {
    constexpr unsigned width = K / 8;
    constexpr int packs = (width + Threads - 1) / Threads;
    constexpr bool full_tiles = width % Threads == 0;
    static_assert(K % 8 == 0 && packs >= 1 && packs <= 4);
    __shared__ float partial[Threads / 64];
    const size_t base = size_t(blockIdx.x) * width;
    uint4 cached[packs];
    float peak = 0.0f;

    // Keep up to four packed BF16 vectors live across the reduction. For
    // K=2048 and 512 threads, the upper waves contribute a zero peak.
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        const unsigned col = threadIdx.x + i * Threads;
        if (full_tiles || col < width) {
            const uint4 a = x[base + col];
            const uint4 v{activate_pair(a.x), activate_pair(a.y), activate_pair(a.z), activate_pair(a.w)};
            cached[i] = v;
            if constexpr (Emit) y[base + col] = v;
            const float ab = fmaxf(pair_peak(v.x), pair_peak(v.y));
            const float cd = fmaxf(pair_peak(v.z), pair_peak(v.w));
            peak = fmaxf(peak, fmaxf(ab, cd));
        }
    }
    const float inv_s = row_multiplier<Threads>(peak, partial, s + blockIdx.x);
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        const unsigned col = threadIdx.x + i * Threads;
        if (full_tiles || col < width) {
            const uint4 v = cached[i];
            q[base + col] = uint2{
                quantize_pair(v.x, inv_s) | (quantize_pair(v.y, inv_s) << 16),
                quantize_pair(v.z, inv_s) | (quantize_pair(v.w, inv_s) << 16)};
        }
    }
}

__device__ __forceinline__ BF activate_scalar(BF x) {
    return __builtin_bit_cast(BF, rne(gelu(float(x))));
}

template <int Threads, bool Emit>
__global__ __launch_bounds__(Threads, 1)
void gelu_quant_2pass(const BF* __restrict__ x, int8_t* __restrict__ q,
                      float* __restrict__ s, BF* __restrict__ y, unsigned k) {
    __shared__ float partial[Threads / 64];
    const size_t base = size_t(blockIdx.x) * k;
    float peak = 0.0f;
    for (unsigned col = threadIdx.x; col < k; col += Threads) {
        const BF v = activate_scalar(x[base + col]);
        if constexpr (Emit) y[base + col] = v;
        peak = fmaxf(peak, fabsf(float(v)));
    }
    const float inv_s = row_multiplier<Threads>(peak, partial, s + blockIdx.x);
    for (unsigned col = threadIdx.x; col < k; col += Threads) {
        const BF v = Emit ? y[base + col] : activate_scalar(x[base + col]);
        q[base + col] = quantize(float(v), inv_s);
    }
}

template <int Threads, bool Emit>
void launch_forward(const BF* x, int8_t* q, float* s, BF* y, int rows, int k, hipStream_t stream) {
    const bool aligned = ((uintptr_t(x) | uintptr_t(y)) & 15) == 0 && (uintptr_t(q) & 7) == 0;
    if (aligned && (k == 8192 || k == 4096 || k == 2048)) {
        const auto* x4 = reinterpret_cast<const uint4*>(x);
        auto* y4 = reinterpret_cast<uint4*>(y);
        auto* q2 = reinterpret_cast<uint2*>(q);
        if (k == 8192)
            gelu_quant_1pass<Threads, 8192, Emit><<<rows, Threads, 0, stream>>>(x4, q2, s, y4);
        else if (k == 4096)
            gelu_quant_1pass<Threads, 4096, Emit><<<rows, Threads, 0, stream>>>(x4, q2, s, y4);
        else
            gelu_quant_1pass<Threads, 2048, Emit><<<rows, Threads, 0, stream>>>(x4, q2, s, y4);
    } else {
        gelu_quant_2pass<Threads, Emit><<<rows, Threads, 0, stream>>>(x, q, s, y, k);
    }
}

__device__ __forceinline__ uint32_t grad_pair(uint32_t x, uint32_t dy) {
    return pack(gelu_grad(low(x), low(dy)), gelu_grad(high(x), high(dy)));
}

constexpr unsigned kBlock = 256;

template <bool Vector>
__global__ __launch_bounds__(kBlock)
void gelu_backward(const BF* x, const BF* dy, BF* __restrict__ dx, size_t total) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    if constexpr (Vector) {
        const auto* x4 = reinterpret_cast<const uint4*>(x);
        const auto* dy4 = reinterpret_cast<const uint4*>(dy);
        auto* dx4 = reinterpret_cast<uint4*>(dx);
        for (size_t i = tid; i < total / 8; i += stride) {
            const uint4 a = x4[i], b = dy4[i];
            dx4[i] = uint4{grad_pair(a.x, b.x), grad_pair(a.y, b.y),
                           grad_pair(a.z, b.z), grad_pair(a.w, b.w)};
        }
    }
    // In vector mode only the final 0..7 elements use scalar accesses.
    const size_t start = Vector ? total / 8 * 8 : 0;
    for (size_t i = start + tid; i < total; i += stride)
        dx[i] = __builtin_bit_cast(BF, rne(gelu_grad(float(x[i]), float(dy[i]))));
}
}  // namespace

extern "C" int bw_gelu_quant_rw_bf16(
    const BF* x, int8_t* q, float* s, BF* y, int rows, int k, int threads, hipStream_t stream
) {
    if (rows < 0 || k <= 0 || (threads != 256 && threads != 512)) return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;
    if (!x || !q || !s) return hipErrorInvalidValue;
    if (threads == 512) {
        if (y) launch_forward<512, true>(x, q, s, y, rows, k, stream);
        else launch_forward<512, false>(x, q, s, y, rows, k, stream);
    } else {
        if (y) launch_forward<256, true>(x, q, s, y, rows, k, stream);
        else launch_forward<256, false>(x, q, s, y, rows, k, stream);
    }
    return int(hipGetLastError());
}

extern "C" int bw_gelu_bwd_bf16(
    const BF* x, const BF* dy, BF* dx, int rows, int k, hipStream_t stream
) {
    if (rows == 0) return hipSuccess;
    if (rows < 0 || k <= 0 || !x || !dy || !dx) return hipErrorInvalidValue;
    const size_t total = size_t(rows) * k;
    const bool aligned = ((uintptr_t(x) | uintptr_t(dy) | uintptr_t(dx)) & 15) == 0;
    const size_t work = aligned ? (total + 7) / 8 : total;
    const size_t blocks = (work + kBlock - 1) / kBlock;
    const unsigned grid = blocks > 65535 ? 65535 : static_cast<unsigned>(blocks);
    if (aligned)
        gelu_backward<true><<<grid, kBlock, 0, stream>>>(x, dy, dx, total);
    else
        gelu_backward<false><<<grid, kBlock, 0, stream>>>(x, dy, dx, total);
    return int(hipGetLastError());
}
