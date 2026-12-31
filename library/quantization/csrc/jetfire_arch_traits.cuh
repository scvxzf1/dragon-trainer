#pragma once

#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 750 && __CUDA_ARCH__ < 800
#error "Jetfire primitives require SM75 or SM80+"
#endif

// Integer rounding preserves FP32 subnormals under FTZ. Use PyTorch c10's
// software BF16 canonical NaN (0x7fc0) for either sign. Some x86 AVX casts
// on the reference host produce 0xffff for NaNs instead.
__device__ __forceinline__ uint16_t jf_sw_float_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float jf_bf16_to_float(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

__device__ __forceinline__ uint32_t jf_pack_bf16x2(float lo, float hi) {
    return jf_sw_float_to_bf16(lo) | (uint32_t(jf_sw_float_to_bf16(hi)) << 16);
}

__device__ __forceinline__ uint16_t jf_float_to_bf16(float value) {
#if __CUDA_ARCH__ >= 800
    uint16_t result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
#else
    return jf_sw_float_to_bf16(value);
#endif
}

__device__ __forceinline__ uint32_t jf_pack_bf16x2_native_or_sw(float lo, float hi) {
#if __CUDA_ARCH__ >= 800
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(lo), "f"(hi));
    return result;
#else
    return jf_pack_bf16x2(lo, hi);
#endif
}

__device__ __forceinline__ uint16_t jf_float_to_fp16(float value) {
    uint16_t result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}

__device__ __forceinline__ float jf_fp16_to_float(uint16_t bits) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
    return result;
}

__device__ __forceinline__ uint32_t jf_pack_fp16x2(float lo, float hi) {
    return jf_float_to_fp16(lo) | (uint32_t(jf_float_to_fp16(hi)) << 16);
}

// Match decode_e8m0 in jetfire_cuda_kernels.cu exactly: u == 0 gives +0.0f
// (zero exponent and mantissa), and u == 255 gives a quiet NaN.
__device__ __forceinline__ float jf_decode_e8m0(uint8_t u) {
    return __uint_as_float((uint32_t(u) << 23) | (u == 255 ? 0x400000u : 0u));
}

__device__ __forceinline__ void jf_ldmatrix_x4(uint32_t addr, uint32_t (&frag)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
        : "r"(addr) : "memory");
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750
__device__ __forceinline__ void jf_mma_s8_m8n8k16(uint32_t a, uint32_t b, int (&d)[2]) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b));
}

__device__ __forceinline__ void jf_mma_f16_m16n8k8(
    uint32_t a0, uint32_t a1, uint32_t b, float (&d)[4]
) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void jf_mma_s8_m16n8k32(
    const uint32_t (&a)[4], const uint32_t* b, int (&d)[4]
) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif
