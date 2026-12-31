// The standalone SM86 experiment includes this TU for its S12 controls.
#ifndef JETFIRE_CUDA_KERNELS_CU
#define JETFIRE_CUDA_KERNELS_CU

#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p,%0,0;\n @p cp.async.cg.shared.global [%1],[%2],16;\n @!p st.shared.v4.u32 [%1],{0,0,0,0};\n}\n" :: "r"((int)pred), "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
#endif

__device__ __forceinline__ float decode_e8m0(uint8_t u) {
    return __uint_as_float(((uint32_t)u << 23) | (u == 255 ? 0x400000u : 0u));
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint16_t float_to_bf16(float f) {
    uint16_t res; asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f)); return res;
}
#endif
__device__ __forceinline__ float bf16_to_float(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t float_to_fp16(float f) {
    uint16_t res; asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(res) : "f"(f)); return res;
}
__device__ __forceinline__ float fp16_to_float(uint16_t h) {
    float res; asm volatile("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(h)); return res;
}

__device__ __forceinline__ int swiz_64b_off(int r, int k_byte) {
    int c16 = k_byte >> 4, rp = r >> 1, half = r & 1;
    return (rp << 7) + (((((half << 2) + c16) ^ (rp & 7))) << 4) + (k_byte & 15);
}
__device__ __forceinline__ void ldmatrix_a_16x32(const int8_t* sa_st, int r_base, int k_off, int lane, uint32_t frag[4]) {
    int r = r_base + (lane & 15), c = k_off + ((lane >> 4) << 4);
    uint32_t addr = cvta_smem(sa_st + swiz_64b_off(r, c));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_b_16x32(const int8_t* sb_st, int n_base, int k_off, int lane, uint32_t b_frag[2][2]) {
    int r = n_base + (lane & 15), c = k_off + ((lane >> 4) << 4);
    uint32_t addr = cvta_smem(sb_st + swiz_64b_off(r, c));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(b_frag[0][0]), "=r"(b_frag[1][0]), "=r"(b_frag[0][1]), "=r"(b_frag[1][1]) : "r"(addr));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#define JF_SM75_ONLY_WAVE2 1
#include "jetfire_sm75_gemm.cuh"
#undef JF_SM75_ONLY_WAVE2
#include "jetfire_sm75_lora.cuh"

// The standalone header also defines N64 controls. Leave those as declarations
// with uninstantiated template bodies so only N128 enters the production ABI.
#define JF_SM75_BENCH_ONLY(name, ...) name(__VA_ARGS__); template <int> __global__ void name(__VA_ARGS__)
#define jf_sm75_bm64_n64_fp16(...) JF_SM75_BENCH_ONLY(jf_sm75_bm64_n64_fp16, __VA_ARGS__)
#define jf_sm75_bm64_n64_fp32(...) JF_SM75_BENCH_ONLY(jf_sm75_bm64_n64_fp32, __VA_ARGS__)
#include "jetfire_sm75_small_m.cuh"
#undef jf_sm75_bm64_n64_fp32
#undef jf_sm75_bm64_n64_fp16
#undef JF_SM75_BENCH_ONLY
static_assert(jf_sm75_bm64_n128_fp16_threads == 128 && jf_sm75_bm64_n128_fp16_smem_bytes == 12288);
static_assert(jf_sm75_bm64_n128_fp32_threads == 128 && jf_sm75_bm64_n128_fp32_smem_bytes == 12288);
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// Reusable BF16 Tensor Core LoRA epilogue inside existing shared memory (0 extra SMEM!)
// acc[2][WN_BLOCKS][4][4] sits in FP32 registers; smem has >= 36864 bytes allocated.
// overlap_rows skips MMA work on warps whose rows overlap with the preceding CTA while
// keeping cooperative SMEM loads and __syncthreads() uniform across all warps.
template <int BM, int BN, int NUM_THREADS>
__device__ __forceinline__ void apply_lora_epilogue_bf16(
    int8_t* smem,
    float acc[2][2][4][4],
    const uint16_t* __restrict__ LORA_H,
    const uint16_t* __restrict__ LORA_W,
    int block_m, int block_n, int M, int N, int R,
    int tid, int wm, int wn, int lane, int overlap_rows = 0
) {
    __syncthreads();
    // sH[BM][72] uint16 + sW[BN][72] uint16 (for BM=128,BN=128 -> 18432 + 18432 = 36864 <= 49152B!)
    uint16_t* sH = (uint16_t*)smem;
    uint16_t* sW = sH + BM * 72;
    int r_pad16 = ((R + 15) >> 4) << 4;

    bool aligned16 = ((R & 7) == 0) && ((((uintptr_t)LORA_H | (uintptr_t)LORA_W) & 15u) == 0);
    if (aligned16) {
        int n_chunks = r_pad16 >> 3;
        if (n_chunks == 2 && NUM_THREADS == 256) {
            // Fast path for rank == 16 with BM=BN=128, 256 threads: 1 uint4 per thread, zero division!
            int row = tid >> 1, col = (tid & 1) << 3;
            uint4 vh = make_uint4(0, 0, 0, 0);
            if (row < BM && (block_m + row) < M && col < R) {
                vh = *(const uint4*)(LORA_H + (int64_t)(block_m + row) * R + col);
            }
            if (row < BM) *(uint4*)&sH[row * 72 + col] = vh;
            uint4 vw = make_uint4(0, 0, 0, 0);
            if (row < BN && (block_n + row) < N && col < R) {
                vw = *(const uint4*)(LORA_W + (int64_t)(block_n + row) * R + col);
            }
            if (row < BN) *(uint4*)&sW[row * 72 + col] = vw;
        } else {
            // Row-strided 8-thread-per-row loop (handles up to R=64 with zero integer division).
            int col = (tid & 7) << 3;
            if (col < r_pad16) {
                for (int row = tid >> 3; row < BM; row += (NUM_THREADS >> 3)) {
                    uint4 vh = make_uint4(0, 0, 0, 0);
                    if ((block_m + row) < M && col < R) {
                        vh = *(const uint4*)(LORA_H + (int64_t)(block_m + row) * R + col);
                    }
                    *(uint4*)&sH[row * 72 + col] = vh;
                }
                for (int row = tid >> 3; row < BN; row += (NUM_THREADS >> 3)) {
                    uint4 vw = make_uint4(0, 0, 0, 0);
                    if ((block_n + row) < N && col < R) {
                        vw = *(const uint4*)(LORA_W + (int64_t)(block_n + row) * R + col);
                    }
                    *(uint4*)&sW[row * 72 + col] = vw;
                }
            }
        }
    } else {
        // Row-strided 32-thread-per-row loop (32 * 2 = 64 elements max, zero integer division).
        int col = (tid & 31) << 1;
        if (col < r_pad16) {
            for (int row = tid >> 5; row < BM; row += (NUM_THREADS >> 5)) {
                uint16_t h0 = 0, h1 = 0;
                if (block_m + row < M && col < R) {
                    h0 = LORA_H[(int64_t)(block_m + row) * R + col];
                    if (col + 1 < R) h1 = LORA_H[(int64_t)(block_m + row) * R + col + 1];
                }
                *(uint32_t*)&sH[row * 72 + col] = ((uint32_t)h1 << 16) | h0;
            }
            for (int row = tid >> 5; row < BN; row += (NUM_THREADS >> 5)) {
                uint16_t w0 = 0, w1 = 0;
                if (block_n + row < N && col < R) {
                    w0 = LORA_W[(int64_t)(block_n + row) * R + col];
                    if (col + 1 < R) w1 = LORA_W[(int64_t)(block_n + row) * R + col + 1];
                }
                *(uint32_t*)&sW[row * 72 + col] = ((uint32_t)w1 << 16) | w0;
            }
        }
    }
    __syncthreads();

    if (wm * 32 < overlap_rows) return;

    for (int k = 0; k < r_pad16; k += 16) {
        uint32_t a[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r = wm * 32 + mi * 16 + (lane & 15);
            int c = k + ((lane >> 4) << 3);
            uint32_t addr = cvta_smem(&sH[r * 72 + c]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(addr));
        }
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            uint32_t b[4][2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = wn * 64 + nb * 32 + p * 16 + (lane & 15);
                int c = k + ((lane >> 4) << 3);
                uint32_t addr = cvta_smem(&sW[r * 72 + c]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b[p * 2][0]), "=r"(b[p * 2 + 1][0]), "=r"(b[p * 2][1]), "=r"(b[p * 2 + 1][1]) : "r"(addr));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][nb][nj][0]), "+f"(acc[mi][nb][nj][1]),
                          "+f"(acc[mi][nb][nj][2]), "+f"(acc[mi][nb][nj][3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                          "r"(b[nj][0]), "r"(b[nj][1])
                    );
                }
            }
        }
    }
}

#include "jetfire_sm86_gemm.cuh"

// Only the production TU owns these entries. Audit/codegen include this file
// from the experiment (or a copy named templates.inc) and emit all seven later.
#if !defined(__INCLUDE_LEVEL__) || __INCLUDE_LEVEL__ == 0
// As for SM75 above, leave the five controls uninstantiated.
#define JF_SM86_BENCH_ONLY(name, ...) name(__VA_ARGS__); template <int> __global__ void name(__VA_ARGS__)
#define jf_sm86_s12_2stage(...) JF_SM86_BENCH_ONLY(jf_sm86_s12_2stage, __VA_ARGS__)
#define jf_sm86_s12_g8(...) JF_SM86_BENCH_ONLY(jf_sm86_s12_g8, __VA_ARGS__)
#define jf_sm86_s12_g16(...) JF_SM86_BENCH_ONLY(jf_sm86_s12_g16, __VA_ARGS__)
#define jf_sm86_bm64_n128(...) JF_SM86_BENCH_ONLY(jf_sm86_bm64_n128, __VA_ARGS__)
#define jf_sm86_lora_2stage(...) JF_SM86_BENCH_ONLY(jf_sm86_lora_2stage, __VA_ARGS__)
#include "jetfire_sm86_tail_exp.cuh"
#undef jf_sm86_lora_2stage
#undef jf_sm86_bm64_n128
#undef jf_sm86_s12_g16
#undef jf_sm86_s12_g8
#undef jf_sm86_s12_2stage
#undef JF_SM86_BENCH_ONLY
#endif

// ============================================================================
// 1. 128x128x64 (8 warps, 3 stages, 0-spill, 138 TOPS) Block-INT8 TT GEMM + optional LoRA epilogue
// ============================================================================
template <bool LEFT_E8M0, bool RIGHT_E8M0, int OUT_TYPE, bool WITH_LORA>
__device__ void jf_gemm_128x128_impl(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const void* __restrict__ SA, const void* __restrict__ SB,
    const void* __restrict__ BIAS, void* __restrict__ Y,
    int M, int N, int K, int M_pad, int N_pad, int K_pad, int M_tiles, int N_tiles, int K_tiles,
    const uint16_t* __restrict__ LORA_H, const uint16_t* __restrict__ LORA_W, int R
) {
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3, GROUP_M = 8;
    int grids_m = (M + BM - 1) / BM, grids_n = (N + BN - 1) / BN;
    int pid = blockIdx.x, gw = GROUP_M * grids_n;
    int fm = (pid / gw) * GROUP_M, gm = min(grids_m - fm, GROUP_M);
    int block_m = (fm + (pid % gw) % gm) * BM, block_n = ((pid % gw) / gm) * BN;

    extern __shared__ int8_t smem[];
    int8_t* sA = smem, *sB = smem + STAGES * (BM * BK);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1, wn = wid & 1;

    float acc[2][2][4][4];
    #pragma unroll
    for (int mi=0;mi<2;++mi) for(int nb=0;nb<2;++nb) for(int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[mi][nb][nj][e]=0.0f;

    int num_k_iters = (K_pad + BK - 1) / BK;
    auto issue = [&](int k_iter, int st) {
        int8_t* sa = sA + st * (BM * BK), *sb = sB + st * (BN * BK);
        int kb = k_iter * BK;
        #pragma unroll
        for (int i=0;i<2;++i) {
            int ch = tid + i*256, r = ch >> 2, c16 = (ch & 3) << 4;
            cp_async_16(cvta_smem(sa + swiz_64b_off(r, c16)), A + (int64_t)(block_m+r)*K_pad + kb + c16, (block_m+r)<M_pad && kb+c16<K_pad);
        }
        #pragma unroll
        for (int i=0;i<2;++i) {
            int ch = tid + i*256, n = ch >> 2, c16 = (ch & 3) << 4;
            cp_async_16(cvta_smem(sb + swiz_64b_off(n, c16)), B + (int64_t)(block_n+n)*K_pad + kb + c16, (block_n+n)<N_pad && kb+c16<K_pad);
        }
        cp_async_commit();
    };
    int prefetch = min(STAGES - 1, num_k_iters);
    for (int s=0; s<prefetch; ++s) issue(s, s);

    int sa_m_base = (block_m >> 5) + wm;
    int sb_n_base = (block_n >> 5) + (wn << 1);
    const uint8_t* sa_u8 = (const uint8_t*)SA;
    const float* sa_f32 = (const float*)SA;
    const uint8_t* sb_u8 = (const uint8_t*)SB;
    const float* sb_f32 = (const float*)SB;

    for (int k_iter = 0; k_iter < num_k_iters; ++k_iter) {
        int cur = k_iter % STAGES;
        if (k_iter + 1 < num_k_iters) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        if (k_iter + 2 < num_k_iters) issue(k_iter + 2, (k_iter + 2) % STAGES);
        const int8_t* sa_st = sA + cur*(BM*BK), *sb_st = sB + cur*(BN*BK);

        #pragma unroll
        for (int subk = 0; subk < 2; ++subk) {
            int tk = (k_iter << 1) + subk;
            if (tk >= K_tiles) break;
            int koff = subk << 5;
            uint32_t a_reg[2][4], b_nb[4][2];
            ldmatrix_a_16x32(sa_st, wm*32,    koff, lane, a_reg[0]);
            ldmatrix_a_16x32(sa_st, wm*32+16, koff, lane, a_reg[1]);
            ldmatrix_b_16x32(sb_st, wn*64,    koff, lane, &b_nb[0]);
            ldmatrix_b_16x32(sb_st, wn*64+16, koff, lane, &b_nb[2]);

            float sa = (sa_m_base < M_tiles) ? (LEFT_E8M0 ? decode_e8m0(sa_u8[(int64_t)sa_m_base*K_tiles+tk]) : sa_f32[(int64_t)sa_m_base*K_tiles+tk]) : 0.0f;
            float sb0 = (sb_n_base < N_tiles) ? (RIGHT_E8M0 ? decode_e8m0(sb_u8[(int64_t)sb_n_base*K_tiles+tk]) : sb_f32[(int64_t)sb_n_base*K_tiles+tk]) : 0.0f;
            float sb1 = (sb_n_base+1 < N_tiles) ? (RIGHT_E8M0 ? decode_e8m0(sb_u8[(int64_t)(sb_n_base+1)*K_tiles+tk]) : sb_f32[(int64_t)(sb_n_base+1)*K_tiles+tk]) : 0.0f;
            auto accumulate = [=](int32_t dot, float sb, float partial) {
                if constexpr (OUT_TYPE == 2) {
                    // Keep FP32 subnormals and zero dots when the product of
                    // two scales alone would underflow or overflow.
                    float smaller = sa < sb ? sa : sb;
                    float larger = sa < sb ? sb : sa;
                    return fmaf(__fmul_rn(float(dot), smaller), larger, partial);
                }
                return fmaf(float(dot), sa * sb, partial);
            };

            int32_t c0[4][4], c1[4][4];
            #pragma unroll
            for (int nj=0;nj<4;++nj) { c0[nj][0]=c0[nj][1]=c0[nj][2]=c0[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c0[nj][0]),"+r"(c0[nj][1]),"+r"(c0[nj][2]),"+r"(c0[nj][3]):"r"(a_reg[0][0]),"r"(a_reg[0][1]),"r"(a_reg[0][2]),"r"(a_reg[0][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) { c1[nj][0]=c1[nj][1]=c1[nj][2]=c1[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c1[nj][0]),"+r"(c1[nj][1]),"+r"(c1[nj][2]),"+r"(c1[nj][3]):"r"(a_reg[1][0]),"r"(a_reg[1][1]),"r"(a_reg[1][2]),"r"(a_reg[1][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[0][0][nj][e]=accumulate(c0[nj][e], sb0, acc[0][0][nj][e]);

            ldmatrix_b_16x32(sb_st, wn*64+32, koff, lane, &b_nb[0]);
            ldmatrix_b_16x32(sb_st, wn*64+48, koff, lane, &b_nb[2]);

            #pragma unroll
            for (int nj=0;nj<4;++nj) { c0[nj][0]=c0[nj][1]=c0[nj][2]=c0[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c0[nj][0]),"+r"(c0[nj][1]),"+r"(c0[nj][2]),"+r"(c0[nj][3]):"r"(a_reg[0][0]),"r"(a_reg[0][1]),"r"(a_reg[0][2]),"r"(a_reg[0][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[1][0][nj][e]=accumulate(c1[nj][e], sb0, acc[1][0][nj][e]);

            #pragma unroll
            for (int nj=0;nj<4;++nj) { c1[nj][0]=c1[nj][1]=c1[nj][2]=c1[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c1[nj][0]),"+r"(c1[nj][1]),"+r"(c1[nj][2]),"+r"(c1[nj][3]):"r"(a_reg[1][0]),"r"(a_reg[1][1]),"r"(a_reg[1][2]),"r"(a_reg[1][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[0][1][nj][e]=accumulate(c0[nj][e], sb1, acc[0][1][nj][e]);
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[1][1][nj][e]=accumulate(c1[nj][e], sb1, acc[1][1][nj][e]);
        }
    }

    if constexpr (WITH_LORA) {
        if (R > 0 && LORA_H != nullptr && LORA_W != nullptr) {
            apply_lora_epilogue_bf16<BM, BN, 256>(smem, acc, LORA_H, LORA_W, block_m, block_n, M, N, R, tid, wm, wn, lane);
        }
    }

    int grp = lane >> 2, c_off = (lane & 3) * 2;
    bool has_bias = (BIAS != nullptr), n_even = (N & 1) == 0;
    const uint16_t* b_u16 = (const uint16_t*)BIAS;
    const float* b_f32 = (const float*)BIAS;
    uint16_t* y_u16 = (uint16_t*)Y;
    float* y_f32 = (float*)Y;

    #pragma unroll
    for (int mi=0;mi<2;++mi) {
        int r0 = block_m + wm*32 + mi*16 + grp, r1 = r0 + 8;
        bool r0_ok = r0 < M, r1_ok = r1 < M;
        #pragma unroll
        for (int nb=0;nb<2;++nb) for(int nj=0;nj<4;++nj) {
            int col = block_n + wn*64 + nb*32 + nj*8 + c_off;
            if (col < N) {
                float v0 = acc[mi][nb][nj][0], v1 = acc[mi][nb][nj][1];
                float v2 = acc[mi][nb][nj][2], v3 = acc[mi][nb][nj][3];
                if (has_bias) {
                    float b0 = (OUT_TYPE==0) ? bf16_to_float(b_u16[col]) : ((OUT_TYPE==1) ? fp16_to_float(b_u16[col]) : b_f32[col]);
                    v0 += b0; v2 += b0;
                    if (col + 1 < N) {
                        float b1 = (OUT_TYPE==0) ? bf16_to_float(b_u16[col+1]) : ((OUT_TYPE==1) ? fp16_to_float(b_u16[col+1]) : b_f32[col+1]);
                        v1 += b1; v3 += b1;
                    }
                }
                if constexpr (OUT_TYPE == 0) {
                    uint16_t h0=float_to_bf16(v0), h1=float_to_bf16(v1), h2=float_to_bf16(v2), h3=float_to_bf16(v3);
                    if (col + 1 < N && n_even) {
                        if (r0_ok) *(uint32_t*)&y_u16[(int64_t)r0*N+col] = ((uint32_t)h1<<16)|h0;
                        if (r1_ok) *(uint32_t*)&y_u16[(int64_t)r1*N+col] = ((uint32_t)h3<<16)|h2;
                    } else {
                        if (r0_ok) { y_u16[(int64_t)r0*N+col]=h0; if(col+1<N) y_u16[(int64_t)r0*N+col+1]=h1; }
                        if (r1_ok) { y_u16[(int64_t)r1*N+col]=h2; if(col+1<N) y_u16[(int64_t)r1*N+col+1]=h3; }
                    }
                } else if constexpr (OUT_TYPE == 1) {
                    uint16_t h0=float_to_fp16(v0), h1=float_to_fp16(v1), h2=float_to_fp16(v2), h3=float_to_fp16(v3);
                    if (col + 1 < N && n_even) {
                        if (r0_ok) *(uint32_t*)&y_u16[(int64_t)r0*N+col] = ((uint32_t)h1<<16)|h0;
                        if (r1_ok) *(uint32_t*)&y_u16[(int64_t)r1*N+col] = ((uint32_t)h3<<16)|h2;
                    } else {
                        if (r0_ok) { y_u16[(int64_t)r0*N+col]=h0; if(col+1<N) y_u16[(int64_t)r0*N+col+1]=h1; }
                        if (r1_ok) { y_u16[(int64_t)r1*N+col]=h2; if(col+1<N) y_u16[(int64_t)r1*N+col+1]=h3; }
                    }
                } else {
                    if (col + 1 < N && n_even) {
                        if (r0_ok) *(float2*)&y_f32[(int64_t)r0*N+col] = make_float2(v0, v1);
                        if (r1_ok) *(float2*)&y_f32[(int64_t)r1*N+col] = make_float2(v2, v3);
                    } else {
                        if (r0_ok) { y_f32[(int64_t)r0*N+col]=v0; if(col+1<N) y_f32[(int64_t)r0*N+col+1]=v1; }
                        if (r1_ok) { y_f32[(int64_t)r1*N+col]=v2; if(col+1<N) y_f32[(int64_t)r1*N+col+1]=v3; }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. 64x128x64 (4 warps, 3 stages, for small-M M <= 768) + optional LoRA epilogue
// ============================================================================
template <bool LEFT_E8M0, bool RIGHT_E8M0, int OUT_TYPE, bool WITH_LORA>
__device__ void jf_gemm_64x128_impl(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const void* __restrict__ SA, const void* __restrict__ SB,
    const void* __restrict__ BIAS, void* __restrict__ Y,
    int M, int N, int K, int M_pad, int N_pad, int K_pad, int M_tiles, int N_tiles, int K_tiles,
    const uint16_t* __restrict__ LORA_H, const uint16_t* __restrict__ LORA_W, int R
) {
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3, GROUP_M = 8;
    int grids_m = (M + BM - 1) / BM, grids_n = (N + BN - 1) / BN;
    int pid = blockIdx.x, gw = GROUP_M * grids_n;
    int fm = (pid / gw) * GROUP_M, gm = min(grids_m - fm, GROUP_M);
    int block_m = (fm + (pid % gw) % gm) * BM, block_n = ((pid % gw) / gm) * BN;

    extern __shared__ int8_t smem[];
    int8_t* sA = smem, *sB = smem + STAGES * (BM * BK);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1, wn = wid & 1;

    float acc[2][2][4][4];
    #pragma unroll
    for (int mi=0;mi<2;++mi) for(int nb=0;nb<2;++nb) for(int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[mi][nb][nj][e]=0.0f;

    int num_k_iters = (K_pad + BK - 1) / BK;
    auto issue = [&](int k_iter, int st) {
        int8_t* sa = sA + st * (BM * BK), *sb = sB + st * (BN * BK);
        int kb = k_iter * BK;
        #pragma unroll
        for (int i=0;i<2;++i) {
            int ch = tid + i*128, r = ch >> 2, c16 = (ch & 3) << 4;
            cp_async_16(cvta_smem(sa + swiz_64b_off(r, c16)), A + (int64_t)(block_m+r)*K_pad + kb + c16, (block_m+r)<M_pad && kb+c16<K_pad);
        }
        #pragma unroll
        for (int i=0;i<4;++i) {
            int ch = tid + i*128, n = ch >> 2, c16 = (ch & 3) << 4;
            cp_async_16(cvta_smem(sb + swiz_64b_off(n, c16)), B + (int64_t)(block_n+n)*K_pad + kb + c16, (block_n+n)<N_pad && kb+c16<K_pad);
        }
        cp_async_commit();
    };
    int prefetch = min(STAGES - 1, num_k_iters);
    for (int s=0; s<prefetch; ++s) issue(s, s);

    int sa_m = (block_m >> 5) + wm, sb_n = (block_n >> 5) + (wn << 1);
    const uint8_t* sa_u8 = (const uint8_t*)SA, *sb_u8 = (const uint8_t*)SB;
    const float* sa_f32 = (const float*)SA, *sb_f32 = (const float*)SB;

    for (int k_iter = 0; k_iter < num_k_iters; ++k_iter) {
        int cur = k_iter % STAGES;
        if (k_iter + 1 < num_k_iters) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        if (k_iter + 2 < num_k_iters) issue(k_iter + 2, (k_iter + 2) % STAGES);
        const int8_t* sa_st = sA + cur*(BM*BK), *sb_st = sB + cur*(BN*BK);
        #pragma unroll
        for (int subk = 0; subk < 2; ++subk) {
            int tk = (k_iter << 1) + subk;
            if (tk >= K_tiles) break;
            int koff = subk << 5;
            uint32_t a_reg[2][4], b_nb[4][2];
            ldmatrix_a_16x32(sa_st, wm*32,    koff, lane, a_reg[0]);
            ldmatrix_a_16x32(sa_st, wm*32+16, koff, lane, a_reg[1]);
            ldmatrix_b_16x32(sb_st, wn*64,    koff, lane, &b_nb[0]);
            ldmatrix_b_16x32(sb_st, wn*64+16, koff, lane, &b_nb[2]);

            float sa = (sa_m < M_tiles) ? (LEFT_E8M0 ? decode_e8m0(sa_u8[(int64_t)sa_m*K_tiles+tk]) : sa_f32[(int64_t)sa_m*K_tiles+tk]) : 0.0f;
            float sb0 = (sb_n < N_tiles) ? (RIGHT_E8M0 ? decode_e8m0(sb_u8[(int64_t)sb_n*K_tiles+tk]) : sb_f32[(int64_t)sb_n*K_tiles+tk]) : 0.0f;
            float sb1 = (sb_n+1 < N_tiles) ? (RIGHT_E8M0 ? decode_e8m0(sb_u8[(int64_t)(sb_n+1)*K_tiles+tk]) : sb_f32[(int64_t)(sb_n+1)*K_tiles+tk]) : 0.0f;
            float prod0 = sa * sb0, prod1 = sa * sb1;

            int32_t c0[4][4], c1[4][4];
            #pragma unroll
            for (int nj=0;nj<4;++nj) { c0[nj][0]=c0[nj][1]=c0[nj][2]=c0[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c0[nj][0]),"+r"(c0[nj][1]),"+r"(c0[nj][2]),"+r"(c0[nj][3]):"r"(a_reg[0][0]),"r"(a_reg[0][1]),"r"(a_reg[0][2]),"r"(a_reg[0][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) { c1[nj][0]=c1[nj][1]=c1[nj][2]=c1[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c1[nj][0]),"+r"(c1[nj][1]),"+r"(c1[nj][2]),"+r"(c1[nj][3]):"r"(a_reg[1][0]),"r"(a_reg[1][1]),"r"(a_reg[1][2]),"r"(a_reg[1][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[0][0][nj][e]=fmaf((float)c0[nj][e], prod0, acc[0][0][nj][e]);
            ldmatrix_b_16x32(sb_st, wn*64+32, koff, lane, &b_nb[0]);
            ldmatrix_b_16x32(sb_st, wn*64+48, koff, lane, &b_nb[2]);
            #pragma unroll
            for (int nj=0;nj<4;++nj) { c0[nj][0]=c0[nj][1]=c0[nj][2]=c0[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c0[nj][0]),"+r"(c0[nj][1]),"+r"(c0[nj][2]),"+r"(c0[nj][3]):"r"(a_reg[0][0]),"r"(a_reg[0][1]),"r"(a_reg[0][2]),"r"(a_reg[0][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[1][0][nj][e]=fmaf((float)c1[nj][e], prod0, acc[1][0][nj][e]);
            #pragma unroll
            for (int nj=0;nj<4;++nj) { c1[nj][0]=c1[nj][1]=c1[nj][2]=c1[nj][3]=0; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n":"+r"(c1[nj][0]),"+r"(c1[nj][1]),"+r"(c1[nj][2]),"+r"(c1[nj][3]):"r"(a_reg[1][0]),"r"(a_reg[1][1]),"r"(a_reg[1][2]),"r"(a_reg[1][3]),"r"(b_nb[nj][0]),"r"(b_nb[nj][1])); }
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[0][1][nj][e]=fmaf((float)c0[nj][e], prod1, acc[0][1][nj][e]);
            #pragma unroll
            for (int nj=0;nj<4;++nj) for(int e=0;e<4;++e) acc[1][1][nj][e]=fmaf((float)c1[nj][e], prod1, acc[1][1][nj][e]);
        }
    }

    if constexpr (WITH_LORA) {
        if (R > 0 && LORA_H != nullptr && LORA_W != nullptr) {
            apply_lora_epilogue_bf16<BM, BN, 128>(smem, acc, LORA_H, LORA_W, block_m, block_n, M, N, R, tid, wm, wn, lane);
        }
    }

    int grp = lane >> 2, c_off = (lane & 3) * 2;
    bool has_bias = (BIAS != nullptr), n_even = (N & 1) == 0;
    const uint16_t* b_u16 = (const uint16_t*)BIAS;
    const float* b_f32 = (const float*)BIAS;
    uint16_t* y_u16 = (uint16_t*)Y;
    float* y_f32 = (float*)Y;
    #pragma unroll
    for (int mi=0;mi<2;++mi) {
        int r0 = block_m + wm*32 + mi*16 + grp, r1 = r0 + 8;
        bool r0_ok = r0 < M, r1_ok = r1 < M;
        #pragma unroll
        for (int nb=0;nb<2;++nb) for(int nj=0;nj<4;++nj) {
            int col = block_n + wn*64 + nb*32 + nj*8 + c_off;
            if (col < N) {
                float v0=acc[mi][nb][nj][0], v1=acc[mi][nb][nj][1], v2=acc[mi][nb][nj][2], v3=acc[mi][nb][nj][3];
                if (has_bias) {
                    float b0 = (OUT_TYPE==0) ? bf16_to_float(b_u16[col]) : ((OUT_TYPE==1) ? fp16_to_float(b_u16[col]) : b_f32[col]);
                    v0 += b0; v2 += b0;
                    if (col + 1 < N) {
                        float b1 = (OUT_TYPE==0) ? bf16_to_float(b_u16[col+1]) : ((OUT_TYPE==1) ? fp16_to_float(b_u16[col+1]) : b_f32[col+1]);
                        v1 += b1; v3 += b1;
                    }
                }
                if constexpr (OUT_TYPE == 0) {
                    uint16_t h0=float_to_bf16(v0), h1=float_to_bf16(v1), h2=float_to_bf16(v2), h3=float_to_bf16(v3);
                    if (col + 1 < N && n_even) {
                        if (r0_ok) *(uint32_t*)&y_u16[(int64_t)r0*N+col] = ((uint32_t)h1<<16)|h0;
                        if (r1_ok) *(uint32_t*)&y_u16[(int64_t)r1*N+col] = ((uint32_t)h3<<16)|h2;
                    } else {
                        if (r0_ok) { y_u16[(int64_t)r0*N+col]=h0; if(col+1<N) y_u16[(int64_t)r0*N+col+1]=h1; }
                        if (r1_ok) { y_u16[(int64_t)r1*N+col]=h2; if(col+1<N) y_u16[(int64_t)r1*N+col+1]=h3; }
                    }
                } else if constexpr (OUT_TYPE == 1) {
                    uint16_t h0=float_to_fp16(v0), h1=float_to_fp16(v1), h2=float_to_fp16(v2), h3=float_to_fp16(v3);
                    if (col + 1 < N && n_even) {
                        if (r0_ok) *(uint32_t*)&y_u16[(int64_t)r0*N+col] = ((uint32_t)h1<<16)|h0;
                        if (r1_ok) *(uint32_t*)&y_u16[(int64_t)r1*N+col] = ((uint32_t)h3<<16)|h2;
                    } else {
                        if (r0_ok) { y_u16[(int64_t)r0*N+col]=h0; if(col+1<N) y_u16[(int64_t)r0*N+col+1]=h1; }
                        if (r1_ok) { y_u16[(int64_t)r1*N+col]=h2; if(col+1<N) y_u16[(int64_t)r1*N+col+1]=h3; }
                    }
                } else {
                    if (col + 1 < N && n_even) {
                        if (r0_ok) *(float2*)&y_f32[(int64_t)r0*N+col] = make_float2(v0, v1);
                        if (r1_ok) *(float2*)&y_f32[(int64_t)r1*N+col] = make_float2(v2, v3);
                    } else {
                        if (r0_ok) { y_f32[(int64_t)r0*N+col]=v0; if(col+1<N) y_f32[(int64_t)r0*N+col+1]=v1; }
                        if (r1_ok) { y_f32[(int64_t)r1*N+col]=v2; if(col+1<N) y_f32[(int64_t)r1*N+col+1]=v3; }
                    }
                }
            }
        }
    }
}

#define INST_128(NAME, LE, RE, OT, WL) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME(const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* BIAS, void* Y, int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, const uint16_t* LH, const uint16_t* LW, int R) { jf_gemm_128x128_impl<LE, RE, OT, WL>(A,B,SA,SB,BIAS,Y,M,N,K,Mp,Np,Kp,Mt,Nt,Kt,LH,LW,R); }

#define INST_64(NAME, LE, RE, OT, WL) \
extern "C" __global__ __launch_bounds__(128, 3) void NAME(const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* BIAS, void* Y, int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, const uint16_t* LH, const uint16_t* LW, int R) { jf_gemm_64x128_impl<LE, RE, OT, WL>(A,B,SA,SB,BIAS,Y,M,N,K,Mp,Np,Kp,Mt,Nt,Kt,LH,LW,R); }

INST_128(jf_128_e8_e8_bf16, true,  true,  0, false)
INST_128(jf_128_fp_e8_bf16, false, true,  0, false)
INST_128(jf_128_e8_fp_bf16, true,  false, 0, false)
INST_128(jf_128_fp_fp_bf16, false, false, 0, false)
INST_128(jf_128_e8_e8_bf16_lora, true,  true,  0, true)
INST_128(jf_128_fp_e8_bf16_lora, false, true,  0, true)
INST_128(jf_128_e8_fp_bf16_lora, true,  false, 0, true)
INST_128(jf_128_fp_fp_bf16_lora, false, false, 0, true)
INST_128(jf_128_e8_e8_fp16, true,  true,  1, false)
INST_128(jf_128_fp_e8_fp16, false, true,  1, false)
INST_128(jf_128_e8_fp_fp16, true,  false, 1, false)
INST_128(jf_128_fp_fp_fp16, false, false, 1, false)
INST_128(jf_128_e8_e8_fp32, true,  true,  2, false)
INST_128(jf_128_fp_e8_fp32, false, true,  2, false)
INST_128(jf_128_e8_fp_fp32, true,  false, 2, false)
INST_128(jf_128_fp_fp_fp32, false, false, 2, false)

INST_64(jf_64_e8_e8_bf16, true,  true,  0, false)
INST_64(jf_64_fp_e8_bf16, false, true,  0, false)
INST_64(jf_64_e8_fp_bf16, true,  false, 0, false)
INST_64(jf_64_fp_fp_bf16, false, false, 0, false)
INST_64(jf_64_e8_e8_bf16_lora, true,  true,  0, true)
INST_64(jf_64_fp_e8_bf16_lora, false, true,  0, true)
INST_64(jf_64_e8_fp_bf16_lora, true,  false, 0, true)
INST_64(jf_64_fp_fp_bf16_lora, false, false, 0, true)
#endif  // SM80+ GEMMs

// ============================================================================
// 3. Coalesced 64x64 INT8 + Scale Transpose
// ============================================================================
template <typename SCALE_T>
__device__ void jf_transpose_impl(
    const int8_t* __restrict__ src_q, const SCALE_T* __restrict__ src_s,
    int8_t* __restrict__ dst_q, SCALE_T* __restrict__ dst_s,
    int R_pad, int C_pad, int R_tiles, int C_tiles
) {
    const int row_tile = blockIdx.z * gridDim.y + blockIdx.y;
    if (row_tile >= (R_pad + 63) / 64) return;
    int br = row_tile * 64, bc = blockIdx.x * 64;
    int tid = threadIdx.x;
    int quad_id = tid >> 2, q = tid & 3;
    int r_quad = quad_id >> 2, c_chunk = quad_id & 3;

    int g_r = br + r_quad * 4 + q;
    int g_c = bc + c_chunk * 16;
    uint4 ld = make_uint4(0, 0, 0, 0);
    if (g_r < R_pad && g_c < C_pad) ld = *(const uint4*)(src_q + (int64_t)g_r * C_pad + g_c);

    uint32_t v[4] = { ld.x, ld.y, ld.z, ld.w };
    int is_q13 = q & 1, is_q23 = (q >> 1) & 1;
    uint32_t sel1 = is_q13 ? 0x7362u : 0x5140u;
    uint32_t sel2 = is_q23 ? 0x7632u : 0x5410u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1);
        uint32_t t1 = __byte_perm(is_q13 ? p1 : v[i], is_q13 ? v[i] : p1, sel1);
        uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, t1, 2);
        v[i] = __byte_perm(is_q23 ? p2 : t1, is_q23 ? t1 : p2, sel2);
    }
    int c_off_q = (q == 0) ? 0 : (q == 1 ? 2 : (q == 2 ? 1 : 3));

    __shared__ uint32_t smem[64][17];
    #pragma unroll
    for (int j = 0; j < 4; ++j) smem[c_chunk * 16 + j * 4 + c_off_q][r_quad] = v[j];
    __syncthreads();

    int dst_r = tid >> 2, dst_u32 = (tid & 3) * 4;
    int out_r = bc + dst_r, out_c = br + dst_u32 * 4;
    if (out_r < C_pad && out_c < R_pad) {
        uint4 out;
        out.x = smem[dst_r][dst_u32 + 0];
        out.y = smem[dst_r][dst_u32 + 1];
        out.z = smem[dst_r][dst_u32 + 2];
        out.w = smem[dst_r][dst_u32 + 3];
        *(uint4*)(dst_q + (int64_t)out_r * R_pad + out_c) = out;
    }

    if (tid < 4 && src_s != nullptr) {
        int sr = (row_tile * 2) + (tid >> 1);
        int sc = (blockIdx.x * 2) + (tid & 1);
        if (sr < R_tiles && sc < C_tiles) dst_s[(int64_t)sc * R_tiles + sr] = src_s[(int64_t)sr * C_tiles + sc];
    }
}

extern "C" __global__ void jf_tr_64x64_u8(const int8_t* sq, const void* ss, int8_t* dq, void* ds, int R, int C, int Rt, int Ct) {
    jf_transpose_impl<uint8_t>(sq, (const uint8_t*)ss, dq, (uint8_t*)ds, R, C, Rt, Ct);
}
extern "C" __global__ void jf_tr_64x64_f32(const int8_t* sq, const void* ss, int8_t* dq, void* ds, int R, int C, int Rt, int Ct) {
    jf_transpose_impl<float>(sq, (const float*)ss, dq, (float*)ds, R, C, Rt, Ct);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// 128x64 ILP2 E8M0 transpose: 3-stage register butterfly (shfl_xor 1,2,16 + PRMT),
// STS.64, zero-padding XOR-swizzled smem[2][64][16], and LDS.128 coalesced writes.
// Avoids power-of-2 row-stride aliasing on wide matrices (e.g. Krea 6144x16384: +16.1%).
extern "C" __global__ void jf_tr_128x64_u8(
    const int8_t* __restrict__ src_q, const void* __restrict__ src_s,
    int8_t* __restrict__ dst_q, void* __restrict__ dst_s,
    int R_pad, int C_pad, int R_tiles, int C_tiles
) {
    const int row_tile = blockIdx.z * gridDim.y + blockIdx.y;
    if (row_tile >= (R_pad + 127) / 128) return;
    int br_base = row_tile * 128, bc = blockIdx.x * 64;
    int tid = threadIdx.x;
    int quad_id = tid >> 2, q = tid & 3;
    int r_quad = quad_id >> 2, c_chunk = quad_id & 3;
    int is_q13 = q & 1, is_q23 = (q >> 1) & 1;
    uint32_t sel1 = is_q13 ? 0x7362u : 0x5140u;
    uint32_t sel2 = is_q23 ? 0x7632u : 0x5410u;
    int c_off_q = (q == 0) ? 0 : (q == 1 ? 2 : (q == 2 ? 1 : 3));
    int is_odd_rq = r_quad & 1;
    int rq_even = r_quad & ~1;
    int swz_s = rq_even ^ (c_chunk << 2);
    int r0 = c_chunk * 16 + (is_odd_rq ? 4 : 0) + c_off_q;
    int r2 = c_chunk * 16 + (is_odd_rq ? 12 : 8) + c_off_q;

    int g_c = bc + c_chunk * 16;
    int g_r0 = br_base + r_quad * 4 + q;
    int g_r1 = g_r0 + 64;
    uint4 ld0 = make_uint4(0, 0, 0, 0), ld1 = make_uint4(0, 0, 0, 0);
    if (g_r0 < R_pad && g_c < C_pad) ld0 = *(const uint4*)(src_q + (int64_t)g_r0 * C_pad + g_c);
    if (g_r1 < R_pad && g_c < C_pad) ld1 = *(const uint4*)(src_q + (int64_t)g_r1 * C_pad + g_c);

    __shared__ __align__(16) uint32_t smem[2][64][16];
    uint32_t v0[4] = { ld0.x, ld0.y, ld0.z, ld0.w };
    uint32_t v1[4] = { ld1.x, ld1.y, ld1.z, ld1.w };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, v0[i], 1);
        uint32_t t1 = __byte_perm(is_q13 ? p1 : v0[i], is_q13 ? v0[i] : p1, sel1);
        uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, t1, 2);
        v0[i] = __byte_perm(is_q23 ? p2 : t1, is_q23 ? t1 : p2, sel2);
        uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, v1[i], 1);
        uint32_t u1 = __byte_perm(is_q13 ? q1 : v1[i], is_q13 ? v1[i] : q1, sel1);
        uint32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, u1, 2);
        v1[i] = __byte_perm(is_q23 ? q2 : u1, is_q23 ? u1 : q2, sel2);
    }
    uint32_t s0_j0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd_rq ? v0[0] : v0[1], 16);
    uint32_t s0_j2 = __shfl_xor_sync(0xFFFFFFFFu, is_odd_rq ? v0[2] : v0[3], 16);
    *reinterpret_cast<uint2*>(&smem[0][r0][swz_s]) = is_odd_rq ? make_uint2(s0_j0, v0[1]) : make_uint2(v0[0], s0_j0);
    *reinterpret_cast<uint2*>(&smem[0][r2][swz_s]) = is_odd_rq ? make_uint2(s0_j2, v0[3]) : make_uint2(v0[2], s0_j2);

    uint32_t s1_j0 = __shfl_xor_sync(0xFFFFFFFFu, is_odd_rq ? v1[0] : v1[1], 16);
    uint32_t s1_j2 = __shfl_xor_sync(0xFFFFFFFFu, is_odd_rq ? v1[2] : v1[3], 16);
    *reinterpret_cast<uint2*>(&smem[1][r0][swz_s]) = is_odd_rq ? make_uint2(s1_j0, v1[1]) : make_uint2(v1[0], s1_j0);
    *reinterpret_cast<uint2*>(&smem[1][r2][swz_s]) = is_odd_rq ? make_uint2(s1_j2, v1[3]) : make_uint2(v1[2], s1_j2);
    __syncthreads();

    int dst_r = tid >> 2, dst_u32 = (tid & 3) * 4;
    int swz_l = dst_u32 ^ ((dst_r >> 4) << 2);
    int out_r = bc + dst_r;
    int out_c0 = br_base + dst_u32 * 4;
    int out_c1 = out_c0 + 64;
    if (out_r < C_pad && out_c0 < R_pad)
        *(uint4*)(dst_q + (int64_t)out_r * R_pad + out_c0) = *reinterpret_cast<const uint4*>(&smem[0][dst_r][swz_l]);
    if (out_r < C_pad && out_c1 < R_pad)
        *(uint4*)(dst_q + (int64_t)out_r * R_pad + out_c1) = *reinterpret_cast<const uint4*>(&smem[1][dst_r][swz_l]);

    if (tid < 8 && src_s != nullptr) {
        int sr = (row_tile * 4) + (tid >> 1);
        int sc = (blockIdx.x * 2) + (tid & 1);
        if (sr < R_tiles && sc < C_tiles)
            ((uint8_t*)dst_s)[(int64_t)sc * R_tiles + sr] = ((const uint8_t*)src_s)[(int64_t)sr * C_tiles + sc];
    }
}
#endif

// ============================================================================
// 4. 128-bit Warp-32 Block-INT8 Quantizer
// ============================================================================
__device__ __forceinline__ void philox4x32_sr(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1, float u[4]) {
    uint32_t c2 = 0, c3 = 0;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
        uint32_t hi1 = __umulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0; c1 = lo1;
        c2 = hi0 ^ c3 ^ k1; c3 = lo0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    constexpr float INV_2_32 = 2.3283064365386963e-10f;
    u[0] = (float)c0 * INV_2_32 - 0.5f;
    u[1] = (float)c1 * INV_2_32 - 0.5f;
    u[2] = (float)c2 * INV_2_32 - 0.5f;
    u[3] = (float)c3 * INV_2_32 - 0.5f;
}

// K128 launches always have four live warps per CTA, one per 32-column stripe.
__device__ __forceinline__ float quant_group_max(float warp_max) {
    __shared__ float maxima[4];
    if ((threadIdx.x & 31) == 0) maxima[threadIdx.x >> 5] = warp_max;
    __syncthreads();
    return fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
}

template <int IN_TYPE, bool IS_E8M0, bool STOCHASTIC, bool K128 = false>
__device__ void jf_quant_warp_impl(
    const void* __restrict__ X_ptr, int8_t* __restrict__ Q, void* __restrict__ S,
    int M, int N, int64_t stride_m, int64_t stride_k, int M_tiles, int N_tiles, uint64_t seed
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mt = blockIdx.z * gridDim.y + blockIdx.y, nt = blockIdx.x * 4 + wid;
    // K128 tail warps must participate in the shared reduction before exiting.
    if (mt >= M_tiles || (!K128 && nt >= N_tiles)) return;

    int row_base = mt * 32, col_base = nt * 32;
    int r_in_tile = lane >> 2, c_off8 = (lane & 3) * 8, g_col = col_base + c_off8;

    float vals[4][8];
    float local_max = 0.0f;
    bool lane_bad = false;

    bool full_c = (g_col + 8 <= N);
    bool row_contig = (stride_k == 1);
    const uint16_t* X16 = (const uint16_t*)X_ptr;
    const float* X32 = (const float*)X_ptr;
    bool aligned16_16 = row_contig && (stride_m & 7) == 0 && (((uintptr_t)X16 & 15u) == 0);
    bool aligned16_32 = row_contig && (stride_m & 3) == 0 && (((uintptr_t)X32 & 15u) == 0);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = row_base + p * 8 + r_in_tile;
        if constexpr (IN_TYPE == 0) {
            if (r < M && full_c && aligned16_16) {
                uint4 ld = *(const uint4*)(X16 + (int64_t)r * stride_m + g_col);
                const uint16_t* h = (const uint16_t*)&ld;
                #pragma unroll
                for (int e=0;e<8;++e) vals[p][e] = bf16_to_float(h[e]);
            } else {
                #pragma unroll
                for (int e=0;e<8;++e) {
                    vals[p][e] = (r < M && (g_col+e) < N) ? bf16_to_float(X16[(int64_t)r*stride_m + (int64_t)(g_col+e)*stride_k]) : 0.0f;
                }
            }
        } else if constexpr (IN_TYPE == 1) {
            if (r < M && full_c && aligned16_16) {
                uint4 ld = *(const uint4*)(X16 + (int64_t)r * stride_m + g_col);
                const uint16_t* h = (const uint16_t*)&ld;
                #pragma unroll
                for (int e=0;e<8;++e) vals[p][e] = fp16_to_float(h[e]);
            } else {
                #pragma unroll
                for (int e=0;e<8;++e) {
                    vals[p][e] = (r < M && (g_col+e) < N) ? fp16_to_float(X16[(int64_t)r*stride_m + (int64_t)(g_col+e)*stride_k]) : 0.0f;
                }
            }
        } else {
            if (r < M && full_c && aligned16_32) {
                float4 ld0 = *(const float4*)(X32 + (int64_t)r * stride_m + g_col);
                float4 ld1 = *(const float4*)(X32 + (int64_t)r * stride_m + g_col + 4);
                vals[p][0]=ld0.x; vals[p][1]=ld0.y; vals[p][2]=ld0.z; vals[p][3]=ld0.w;
                vals[p][4]=ld1.x; vals[p][5]=ld1.y; vals[p][6]=ld1.z; vals[p][7]=ld1.w;
            } else {
                #pragma unroll
                for (int e=0;e<8;++e) {
                    vals[p][e] = (r < M && (g_col+e) < N) ? X32[(int64_t)r*stride_m + (int64_t)(g_col+e)*stride_k] : 0.0f;
                }
            }
        }
        // Check every load before fmaxf can discard a NaN. Padding is finite zero.
        #pragma unroll
        for (int e=0;e<8;++e) {
            float v = vals[p][e];
            lane_bad |= !isfinite(v);
            local_max = fmaxf(local_max, fabsf(v));
        }
    }

    bool tile_bad = (__any_sync(0xffffffffu, lane_bad) != 0);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));

    if constexpr (K128) {
        __shared__ bool bad[4];
        if (lane == 0) bad[wid] = tile_bad;
        // The barrier inside quant_group_max publishes both maxima and flags.
        local_max = quant_group_max(local_max);
        tile_bad = bad[0] | bad[1] | bad[2] | bad[3];
        if (nt >= N_tiles) return;
    }
    int N_pad = N_tiles * 32;
    if (tile_bad) {
        // A zero dot times a NaN scale still propagates overflow through GEMM.
        if (lane == 0) {
            int64_t idx = (int64_t)mt * N_tiles + nt;
            if constexpr (IS_E8M0) ((uint8_t*)S)[idx] = 255u;
            else ((float*)S)[idx] = __uint_as_float(0x7fc00000u);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = row_base + p * 8 + r_in_tile;
            *(uint2*)(Q + (int64_t)r * N_pad + g_col) = make_uint2(0u, 0u);
        }
        return;
    }
    float inv_scale = 0.0f;
    float fp32_denom = 1.0f;
    if constexpr (IS_E8M0) {
        float raw = __fdiv_rn(local_max, 127.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t biased_exp = (bits >> 23) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u);
        uint32_t encoded = (bits == 0u) ? 127u : min(max(biased_exp, 1u), 254u);
        uint8_t u8 = (local_max == 0.0f) ? 0u : (uint8_t)encoded;
        if (lane == 0) ((uint8_t*)S)[(int64_t)mt * N_tiles + nt] = u8;
        uint32_t inv_bits = (encoded == 254u) ? 0x00400000u : ((254u - encoded) << 23);
        inv_scale = (local_max == 0.0f) ? 0.0f : __uint_as_float(inv_bits);
    } else {
        float raw = __fdiv_rn(local_max, 127.0f);
        uint32_t bits = __float_as_uint(raw);
        float decoded = __uint_as_float(max(bits, 1u));
        float scale = (local_max == 0.0f) ? 0.0f : decoded;
        if (lane == 0) ((float*)S)[(int64_t)mt * N_tiles + nt] = scale;
        fp32_denom = (local_max == 0.0f) ? 1.0f : decoded;
    }

    uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = row_base + p * 8 + r_in_tile;
        uint8_t q8[8];
        if constexpr (STOCHASTIC) {
            float u0[4], u1[4];
            uint32_t elem_base = (uint32_t)((int64_t)r * N_pad + g_col);
            philox4x32_sr(elem_base, (uint32_t)p, k0, k1, u0);
            philox4x32_sr(elem_base + 4u, (uint32_t)p, k0, k1, u1);
            #pragma unroll
            for (int e=0;e<4;++e) {
                float sc0 = IS_E8M0 ? (vals[p][e] * inv_scale)   : __fdiv_rn(vals[p][e], fp32_denom);
                float sc1 = IS_E8M0 ? (vals[p][4+e] * inv_scale) : __fdiv_rn(vals[p][4+e], fp32_denom);
                float s0 = sc0 + u0[e];
                float s1 = sc1 + u1[e];
                q8[e]   = ((r < M) && ((g_col + e) < N))     ? (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(s0, -127.0f), 127.0f)) : 0u;
                q8[4+e] = ((r < M) && ((g_col + 4 + e) < N)) ? (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(s1, -127.0f), 127.0f)) : 0u;
            }
        } else {
            #pragma unroll
            for (int e=0;e<8;++e) {
                float scaled = IS_E8M0 ? (vals[p][e] * inv_scale) : __fdiv_rn(vals[p][e], fp32_denom);
                q8[e] = ((r < M) && ((g_col + e) < N)) ? (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(scaled, -127.0f), 127.0f)) : 0u;
            }
        }
        *(uint2*)(Q + (int64_t)r * N_pad + g_col) = *(const uint2*)q8;
    }
}

#define JF_QUANT_K128(NAME, TYPE) \
extern "C" __global__ void NAME(const void* X, int8_t* Q, void* S, int M, int N, \
    int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { \
    jf_quant_warp_impl<TYPE, true, false, true>(X, Q, S, M, N, sm, sk, Mt, Nt, sd); \
}
JF_QUANT_K128(jf_q_bf16_k128, 0)
JF_QUANT_K128(jf_q_fp16_k128, 1)
JF_QUANT_K128(jf_q_fp32_k128, 2)
#undef JF_QUANT_K128

extern "C" __global__ void jf_q_bf16_e8(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<0,true,false>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_bf16_e8_sr(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<0,true,true>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_bf16_fp(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<0,false,false>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_bf16_sr(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<0,false,true>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp16_e8(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<1,true,false>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp16_e8_sr(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<1,true,true>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp16_fp(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<1,false,false>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp16_sr(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<1,false,true>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp32_e8(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<2,true,false>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp32_e8_sr(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<2,true,true>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp32_fp(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<2,false,false>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }
extern "C" __global__ void jf_q_fp32_sr(const void* X, int8_t* Q, void* S, int M, int N, int64_t sm, int64_t sk, int Mt, int Nt, uint64_t sd) { jf_quant_warp_impl<2,false,true>(X,Q,S,M,N,sm,sk,Mt,Nt,sd); }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// ============================================================================
// 5. BF16 Tensor-Core Fused LoRA Up + Add (standalone fallback when not fused into GEMM)
// ============================================================================
extern "C" __global__ void jf_lora_up_add_bf16(
    const uint16_t* __restrict__ BASE, const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ W, uint16_t* __restrict__ OUT, int M, int N, int R
) {
    constexpr int BM = 64, BN = 64;
    const int row_tile = blockIdx.z * gridDim.y + blockIdx.y;
    if (row_tile >= (M + BM - 1) / BM) return;
    int bm = row_tile * BM, bn = blockIdx.x * BN;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1, wn = wid & 1;

    __shared__ uint16_t sH[64][72];
    __shared__ uint16_t sW[64][72];

    int r_pad16 = ((R + 15) >> 4) << 4;
    for (int idx = tid * 2; idx < 64 * r_pad16; idx += 256) {
        int row = idx / r_pad16, col = idx % r_pad16;
        uint16_t h0 = 0, h1 = 0, w0 = 0, w1 = 0;
        if (bm + row < M && col < R) {
            h0 = H[(int64_t)(bm + row) * R + col];
            if (col + 1 < R) h1 = H[(int64_t)(bm + row) * R + col + 1];
        }
        if (bn + row < N && col < R) {
            w0 = W[(int64_t)(bn + row) * R + col];
            if (col + 1 < R) w1 = W[(int64_t)(bn + row) * R + col + 1];
        }
        *(uint32_t*)&sH[row][col] = ((uint32_t)h1 << 16) | h0;
        *(uint32_t*)&sW[row][col] = ((uint32_t)w1 << 16) | w0;
    }
    __syncthreads();

    // Match base + F.linear(hidden, weight): round the delta to BF16 before adding it.
    float acc[2][4][4] = {};
    int grp = lane >> 2, c_off = (lane & 3) * 2;
    for (int k = 0; k < r_pad16; k += 16) {
        uint32_t a[2][4], b[4][2];
        #pragma unroll
        for (int mi=0;mi<2;++mi) {
            int r = wm*32 + mi*16 + (lane & 15), c = k + ((lane >> 4) << 3);
            uint32_t addr = cvta_smem(&sH[r][c]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(addr));
        }
        #pragma unroll
        for (int p=0;p<2;++p) {
            int r = wn*32 + p*16 + (lane & 15), c = k + ((lane >> 4) << 3);
            uint32_t addr = cvta_smem(&sW[r][c]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(b[p*2][0]), "=r"(b[p*2+1][0]), "=r"(b[p*2][1]), "=r"(b[p*2+1][1]) : "r"(addr));
        }
        #pragma unroll
        for (int mi=0;mi<2;++mi) for (int nj=0;nj<4;++nj) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[mi][nj][0]), "+f"(acc[mi][nj][1]), "+f"(acc[mi][nj][2]), "+f"(acc[mi][nj][3])
                : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[nj][0]), "r"(b[nj][1]));
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                int row = bm + wm * 32 + mi * 16 + grp + (element / 2) * 8;
                int col = bn + wn * 32 + nj * 8 + c_off + element % 2;
                if (row < M && col < N) {
                    int64_t index = (int64_t)row * N + col;
                    float delta = bf16_to_float(float_to_bf16(acc[mi][nj][element]));
                    OUT[index] = float_to_bf16(bf16_to_float(BASE[index]) + delta);
                }
            }
        }
    }
}

// ============================================================================
// 6. Fused Nonlinear + Quantization CUDA Kernels (Zero Triton/Python overhead)
// ============================================================================
__device__ __forceinline__ float read_param(const void* p, int64_t idx, bool is_f32) {
    return is_f32 ? ((const float*)p)[idx] : bf16_to_float(((const uint16_t*)p)[idx]);
}

__device__ __forceinline__ float round_bf16_f(float v) {
    return bf16_to_float(float_to_bf16(v));
}

struct FusedQuantStats {
    float local_max = 0.0f;
    bool lane_bad = false;

    __device__ __forceinline__ uint16_t record(float value, bool raw_bad, float& rounded) {
        uint16_t qh = float_to_bf16(value);
        rounded = bf16_to_float(qh);
        lane_bad |= raw_bad || !isfinite(rounded);
        local_max = fmaxf(local_max, fabsf(rounded));
        // Only the current element's inputs may override its BF16 output.
        return raw_bad ? 0x7fc0u : qh;
    }
};

__device__ __forceinline__ void emit_quant_tile32_warp(
    const float vals[4][8], FusedQuantStats stats,
    int8_t* Q, void* S, int row_base, int g_col, int M, int N, int mt, int nt, int N_tiles,
    bool is_e8m0, int lane, int r_in_tile, bool k128 = false
) {
    bool tile_bad = (__any_sync(0xffffffffu, stats.lane_bad) != 0);
    float local_max = stats.local_max;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));

    if (k128) {
        __shared__ bool bad[4];
        if (lane == 0) bad[threadIdx.x >> 5] = tile_bad;
        // All four warps publish flags and maxima at the same barrier, even on tails.
        local_max = quant_group_max(local_max);
        tile_bad = bad[0] | bad[1] | bad[2] | bad[3];
        if (nt >= N_tiles) return;
    }

    int N_pad = N_tiles * 32;
    if (tile_bad) {
        if (lane == 0) {
            int64_t idx = (int64_t)mt * N_tiles + nt;
            if (is_e8m0) ((uint8_t*)S)[idx] = 255u;
            else ((float*)S)[idx] = __uint_as_float(0x7fc00000u);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = row_base + p * 8 + r_in_tile;
            *(uint2*)(Q + (int64_t)r * N_pad + g_col) = make_uint2(0u, 0u);
        }
        return;
    }

    float inv_scale = 0.0f;
    float fp32_denom = 1.0f;
    if (is_e8m0) {
        float raw = __fdiv_rn(local_max, 127.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t biased_exp = (bits >> 23) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u);
        uint32_t encoded = (bits == 0u) ? 127u : min(max(biased_exp, 1u), 254u);
        uint8_t u8 = (local_max == 0.0f) ? 0u : (uint8_t)encoded;
        if (lane == 0) ((uint8_t*)S)[(int64_t)mt * N_tiles + nt] = u8;
        uint32_t inv_bits = (encoded == 254u) ? 0x00400000u : ((254u - encoded) << 23);
        inv_scale = (local_max == 0.0f) ? 0.0f : __uint_as_float(inv_bits);
    } else {
        float raw = __fdiv_rn(local_max, 127.0f);
        uint32_t bits = __float_as_uint(raw);
        float decoded = __uint_as_float(max(bits, 1u));
        float scale = (local_max == 0.0f) ? 0.0f : decoded;
        if (lane == 0) ((float*)S)[(int64_t)mt * N_tiles + nt] = scale;
        fp32_denom = (local_max == 0.0f) ? 1.0f : decoded;
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = row_base + p * 8 + r_in_tile;
        uint8_t q8[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float scaled = is_e8m0 ? (vals[p][e] * inv_scale) : __fdiv_rn(vals[p][e], fp32_denom);
            q8[e] = ((r < M) && ((g_col + e) < N)) ? (uint8_t)(int8_t)__float2int_rn(fminf(fmaxf(scaled, -127.0f), 127.0f)) : 0u;
        }
        *(uint2*)(Q + (int64_t)r * N_pad + g_col) = *(const uint2*)q8;
    }
}

extern "C" __global__ void jf_fused_gelu_quant_bf16(
    const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
    int8_t* __restrict__ Q, void* __restrict__ S,
    int M, int K, int M_tiles, int K_tiles, int flags
) {
    bool approx_tanh = (flags & 1) != 0;
    bool is_e8m0     = (flags & 2) != 0;
    bool write_fp    = (flags & 4) != 0;

    bool k128 = (flags & 8) != 0;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mt = blockIdx.z * gridDim.y + blockIdx.y, nt = blockIdx.x * 4 + wid;
    if (mt >= M_tiles || (!k128 && nt >= K_tiles)) return;

    int row_base = mt * 32, col_base = nt * 32;
    int r_in_tile = lane >> 2, c_off8 = (lane & 3) * 8, g_col = col_base + c_off8;
    bool full_c = (g_col + 8 <= K);
    bool aligned_x = (K & 7) == 0 && (((uintptr_t)X & 15u) == 0);
    bool aligned_y = write_fp && (K & 7) == 0 && (((uintptr_t)Y & 15u) == 0);

    float vals[4][8];
    FusedQuantStats stats;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = row_base + p * 8 + r_in_tile;
        uint16_t out_h[8];
        if (r < M && full_c && aligned_x) {
            uint4 ld = *(const uint4*)(X + (int64_t)r * K + g_col);
            const uint16_t* h = (const uint16_t*)&ld;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = bf16_to_float(h[e]);
                bool raw_bad = !isfinite(v);
                float cdf = approx_tanh ? tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)) : erff(v * 0.7071067811865475f);
                out_h[e] = stats.record(0.5f * v * (1.0f + cdf), raw_bad, vals[p][e]);
            }
            if (write_fp) {
                if (aligned_y) *(uint4*)(Y + (int64_t)r * K + g_col) = *(const uint4*)out_h;
                else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) Y[(int64_t)r * K + g_col + e] = out_h[e];
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float rv = 0.0f;
                if (r < M && (g_col + e) < K) {
                    float v = bf16_to_float(X[(int64_t)r * K + g_col + e]);
                    bool raw_bad = !isfinite(v);
                    float cdf = approx_tanh ? tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)) : erff(v * 0.7071067811865475f);
                    uint16_t qh = stats.record(0.5f * v * (1.0f + cdf), raw_bad, rv);
                    if (write_fp) Y[(int64_t)r * K + g_col + e] = qh;
                }
                vals[p][e] = rv;
            }
        }
    }

    emit_quant_tile32_warp(vals, stats, Q, S, row_base, g_col, M, K, mt, nt, K_tiles, is_e8m0, lane, r_in_tile, k128);
}

extern "C" __global__ void jf_fused_gelu_bwd_bf16(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ DY, uint16_t* __restrict__ DX,
    int64_t numel, int flags
) {
    bool approx_tanh = (flags & 1) != 0;
    int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = vec_idx * 8;
    if (base >= numel) return;
    if (base + 8 <= numel && (((uintptr_t)X | (uintptr_t)DY | (uintptr_t)DX) & 15u) == 0) {
        uint4 lx = *(const uint4*)(X + base);
        uint4 lg = *(const uint4*)(DY + base);
        const uint16_t* hx = (const uint16_t*)&lx;
        const uint16_t* hg = (const uint16_t*)&lg;
        uint16_t out_h[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = bf16_to_float(hx[e]);
            float g = bf16_to_float(hg[e]);
            float deriv;
            if (approx_tanh) {
                float cdf = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
                float factor = 0.7978845608028654f * (1.0f + 0.134145f * v * v);
                deriv = 0.5f * (1.0f + cdf + v * (1.0f - cdf * cdf) * factor);
            } else {
                float cdf = erff(v * 0.7071067811865475f);
                deriv = 0.5f * (1.0f + cdf) + 0.3989422804014327f * v * __expf(-0.5f * v * v);
            }
            out_h[e] = float_to_bf16(g * deriv);
        }
        *(uint4*)(DX + base) = *(const uint4*)out_h;
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int64_t i = base + e;
            if (i < numel) {
                float v = bf16_to_float(X[i]);
                float g = bf16_to_float(DY[i]);
                float deriv;
                if (approx_tanh) {
                    float cdf = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
                    float factor = 0.7978845608028654f * (1.0f + 0.134145f * v * v);
                    deriv = 0.5f * (1.0f + cdf + v * (1.0f - cdf * cdf) * factor);
                } else {
                    float cdf = erff(v * 0.7071067811865475f);
                    deriv = 0.5f * (1.0f + cdf) + 0.3989422804014327f * v * __expf(-0.5f * v * v);
                }
                DX[i] = float_to_bf16(g * deriv);
            }
        }
    }
}

extern "C" __global__ void jf_fused_swiglu_quant_bf16(
    const uint16_t* __restrict__ G, const uint16_t* __restrict__ U, uint16_t* __restrict__ Y,
    int8_t* __restrict__ Q, void* __restrict__ S,
    int M, int K, int M_tiles, int K_tiles, int flags
) {
    bool is_e8m0  = (flags & 2) != 0;
    bool write_fp = (flags & 4) != 0;

    bool k128 = (flags & 8) != 0;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mt = blockIdx.z * gridDim.y + blockIdx.y, nt = blockIdx.x * 4 + wid;
    if (mt >= M_tiles || (!k128 && nt >= K_tiles)) return;

    int row_base = mt * 32, col_base = nt * 32;
    int r_in_tile = lane >> 2, c_off8 = (lane & 3) * 8, g_col = col_base + c_off8;
    bool full_c = (g_col + 8 <= K);
    bool aligned_in = (K & 7) == 0 && ((((uintptr_t)G | (uintptr_t)U) & 15u) == 0);
    bool aligned_y = write_fp && (K & 7) == 0 && (((uintptr_t)Y & 15u) == 0);

    float vals[4][8];
    FusedQuantStats stats;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = row_base + p * 8 + r_in_tile;
        uint16_t out_h[8];
        if (r < M && full_c && aligned_in) {
            uint4 lg = *(const uint4*)(G + (int64_t)r * K + g_col);
            uint4 lu = *(const uint4*)(U + (int64_t)r * K + g_col);
            const uint16_t* hg = (const uint16_t*)&lg;
            const uint16_t* hu = (const uint16_t*)&lu;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float gv = bf16_to_float(hg[e]);
                float uv = bf16_to_float(hu[e]);
                bool raw_bad = !isfinite(gv) || !isfinite(uv);
                float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
                out_h[e] = stats.record((gv * sig) * uv, raw_bad, vals[p][e]);
            }
            if (write_fp) {
                if (aligned_y) *(uint4*)(Y + (int64_t)r * K + g_col) = *(const uint4*)out_h;
                else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) Y[(int64_t)r * K + g_col + e] = out_h[e];
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float rv = 0.0f;
                if (r < M && (g_col + e) < K) {
                    float gv = bf16_to_float(G[(int64_t)r * K + g_col + e]);
                    float uv = bf16_to_float(U[(int64_t)r * K + g_col + e]);
                    bool raw_bad = !isfinite(gv) || !isfinite(uv);
                    float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
                    uint16_t qh = stats.record((gv * sig) * uv, raw_bad, rv);
                    if (write_fp) Y[(int64_t)r * K + g_col + e] = qh;
                }
                vals[p][e] = rv;
            }
        }
    }

    emit_quant_tile32_warp(vals, stats, Q, S, row_base, g_col, M, K, mt, nt, K_tiles, is_e8m0, lane, r_in_tile, k128);
}

extern "C" __global__ void jf_fused_swiglu_bwd_bf16(
    const uint16_t* __restrict__ G, const uint16_t* __restrict__ U, const uint16_t* __restrict__ DY,
    uint16_t* __restrict__ DG, uint16_t* __restrict__ DU, int64_t numel
) {
    int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = vec_idx * 8;
    if (base >= numel) return;
    if (base + 8 <= numel && (((uintptr_t)G | (uintptr_t)U | (uintptr_t)DY | (uintptr_t)DG | (uintptr_t)DU) & 15u) == 0) {
        uint4 lg = *(const uint4*)(G + base);
        uint4 lu = *(const uint4*)(U + base);
        uint4 ldy = *(const uint4*)(DY + base);
        const uint16_t* hg = (const uint16_t*)&lg;
        const uint16_t* hu = (const uint16_t*)&lu;
        const uint16_t* hdy = (const uint16_t*)&ldy;
        uint16_t og[8], ou[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float gv = bf16_to_float(hg[e]);
            float uv = bf16_to_float(hu[e]);
            float dyv = bf16_to_float(hdy[e]);
            float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
            og[e] = float_to_bf16(dyv * uv * sig * (1.0f + gv * (1.0f - sig)));
            ou[e] = float_to_bf16(dyv * gv * sig);
        }
        *(uint4*)(DG + base) = *(const uint4*)og;
        *(uint4*)(DU + base) = *(const uint4*)ou;
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int64_t i = base + e;
            if (i < numel) {
                float gv = bf16_to_float(G[i]);
                float uv = bf16_to_float(U[i]);
                float dyv = bf16_to_float(DY[i]);
                float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
                DG[i] = float_to_bf16(dyv * uv * sig * (1.0f + gv * (1.0f - sig)));
                DU[i] = float_to_bf16(dyv * gv * sig);
            }
        }
    }
}

extern "C" __global__ void jf_fused_situ_glu_quant_bf16(
    const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
    int8_t* __restrict__ Q, void* __restrict__ S,
    int M, int K, int M_tiles, int K_tiles, int flags
) {
    bool is_e8m0  = (flags & 2) != 0;
    bool write_fp = (flags & 4) != 0;

    bool k128 = (flags & 8) != 0;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mt = blockIdx.z * gridDim.y + blockIdx.y, nt = blockIdx.x * 4 + wid;
    if (mt >= M_tiles || (!k128 && nt >= K_tiles)) return;

    int row_base = mt * 32, col_base = nt * 32;
    int r_in_tile = lane >> 2, c_off8 = (lane & 3) * 8, g_col = col_base + c_off8;
    bool full_c = (g_col + 8 <= K);
    bool aligned_x = (K & 7) == 0 && (((uintptr_t)X & 15u) == 0);
    bool aligned_y = write_fp && (K & 7) == 0 && (((uintptr_t)Y & 15u) == 0);

    float vals[4][8];
    FusedQuantStats stats;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = row_base + p * 8 + r_in_tile;
        uint16_t out_h[8];
        if (r < M && full_c && aligned_x) {
            int64_t x_off = (int64_t)r * (2 * K) + g_col;
            uint4 lh = *(const uint4*)(X + x_off);
            uint4 lg = *(const uint4*)(X + x_off + K);
            const uint16_t* hh = (const uint16_t*)&lh;
            const uint16_t* hg = (const uint16_t*)&lg;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float hv = bf16_to_float(hh[e]);
                float gv = bf16_to_float(hg[e]);
                bool raw_bad = !isfinite(hv) || !isfinite(gv);
                float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
                float active = 4.0f * tanhf(gv * 0.25f) * sig;
                float bounded = 25.0f * tanhf(hv * 0.04f);
                out_h[e] = stats.record(active * bounded, raw_bad, vals[p][e]);
            }
            if (write_fp) {
                if (aligned_y) *(uint4*)(Y + (int64_t)r * K + g_col) = *(const uint4*)out_h;
                else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) Y[(int64_t)r * K + g_col + e] = out_h[e];
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float rv = 0.0f;
                if (r < M && (g_col + e) < K) {
                    int64_t x_off = (int64_t)r * (2 * K) + g_col + e;
                    float hv = bf16_to_float(X[x_off]);
                    float gv = bf16_to_float(X[x_off + K]);
                    bool raw_bad = !isfinite(hv) || !isfinite(gv);
                    float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
                    float active = 4.0f * tanhf(gv * 0.25f) * sig;
                    float bounded = 25.0f * tanhf(hv * 0.04f);
                    uint16_t qh = stats.record(active * bounded, raw_bad, rv);
                    if (write_fp) Y[(int64_t)r * K + g_col + e] = qh;
                }
                vals[p][e] = rv;
            }
        }
    }

    emit_quant_tile32_warp(vals, stats, Q, S, row_base, g_col, M, K, mt, nt, K_tiles, is_e8m0, lane, r_in_tile, k128);
}

extern "C" __global__ void jf_fused_situ_glu_bwd_bf16(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ DY, uint16_t* __restrict__ DX,
    int M, int K
) {
    int r = blockIdx.y + blockIdx.z * gridDim.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (r >= M || col >= K) return;
    int64_t x_base = (int64_t)r * (2 * K) + col;
    int64_t y_base = (int64_t)r * K + col;
    if (col + 8 <= K && (K & 7) == 0 && (((uintptr_t)X | (uintptr_t)DY | (uintptr_t)DX) & 15u) == 0) {
        uint4 lh = *(const uint4*)(X + x_base);
        uint4 lg = *(const uint4*)(X + x_base + K);
        uint4 ldy = *(const uint4*)(DY + y_base);
        const uint16_t* hh = (const uint16_t*)&lh;
        const uint16_t* hg = (const uint16_t*)&lg;
        const uint16_t* hdy = (const uint16_t*)&ldy;
        uint16_t oh[8], og[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float hv = bf16_to_float(hh[e]);
            float gv = bf16_to_float(hg[e]);
            float dyv = bf16_to_float(hdy[e]);
            float tg = tanhf(gv * 0.25f);
            float th = tanhf(hv * 0.04f);
            float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
            float dh = dyv * (4.0f * tg * sig) * (1.0f - th * th);
            float dg = dyv * (25.0f * th) * sig * ((1.0f - tg * tg) + 4.0f * tg * (1.0f - sig));
            oh[e] = float_to_bf16(dh);
            og[e] = float_to_bf16(dg);
        }
        *(uint4*)(DX + x_base) = *(const uint4*)oh;
        *(uint4*)(DX + x_base + K) = *(const uint4*)og;
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (col + e < K) {
                float hv = bf16_to_float(X[x_base + e]);
                float gv = bf16_to_float(X[x_base + K + e]);
                float dyv = bf16_to_float(DY[y_base + e]);
                float tg = tanhf(gv * 0.25f);
                float th = tanhf(hv * 0.04f);
                float sig = __fdiv_rn(1.0f, 1.0f + __expf(-gv));
                DX[x_base + e] = float_to_bf16(dyv * (4.0f * tg * sig) * (1.0f - th * th));
                DX[x_base + K + e] = float_to_bf16(dyv * (25.0f * th) * sig * ((1.0f - tg * tg) + 4.0f * tg * (1.0f - sig)));
            }
        }
    }
}

// Split 2-stage Norm+Mod+Quant (higher SM occupancy + vectorized uint4 SCALE/SHIFT)
extern "C" __global__ void jf_norm_stats_bf16(
    const uint16_t* __restrict__ X,
    float* __restrict__ RSTD,
    float* __restrict__ MEAN,
    int M, int D, float eps, int flags
) {
    bool is_ln = (flags & 1) != 0;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    if (r >= M) return;

    bool aligned_x = (D & 7) == 0 && (((uintptr_t)X & 15u) == 0);
    float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
    if (is_ln) {
        if (aligned_x) {
            for (int col = lane * 8; col < D; col += 256) {
                uint4 ld = *(const uint4*)(X + (int64_t)r * D + col);
                const uint16_t* h = (const uint16_t*)&ld;
                float chunk_m = 0.0f, fv[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) { fv[e] = bf16_to_float(h[e]); chunk_m += fv[e]; }
                chunk_m *= 0.125f;
                float chunk_m2 = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) { float d = fv[e] - chunk_m; chunk_m2 += d * d; }
                float tot = cnt + 8.0f, delta = chunk_m - mean, frac = 8.0f / tot;
                mean += delta * frac;
                m2 += chunk_m2 + delta * delta * (cnt * frac);
                cnt = tot;
            }
        } else {
            for (int col = lane; col < D; col += 32) {
                float v = bf16_to_float(X[(int64_t)r * D + col]);
                cnt += 1.0f;
                float delta = v - mean;
                mean += delta / cnt;
                m2 += delta * (v - mean);
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float cnt_b = __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
            float m_b   = __shfl_xor_sync(0xFFFFFFFFu, mean, off);
            float m2_b  = __shfl_xor_sync(0xFFFFFFFFu, m2, off);
            if (cnt_b > 0.0f) {
                float tot = cnt + cnt_b, delta = m_b - mean, frac = cnt_b / tot;
                mean += delta * frac;
                m2 += m2_b + delta * delta * (cnt * frac);
                cnt = tot;
            }
        }
    } else {
        if (aligned_x) {
            for (int col = lane * 8; col < D; col += 256) {
                uint4 ld = *(const uint4*)(X + (int64_t)r * D + col);
                const uint16_t* h = (const uint16_t*)&ld;
                #pragma unroll
                for (int e = 0; e < 8; ++e) { float v = bf16_to_float(h[e]); m2 += v * v; }
            }
        } else {
            for (int col = lane; col < D; col += 32) {
                float v = bf16_to_float(X[(int64_t)r * D + col]);
                m2 += v * v;
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m2 += __shfl_xor_sync(0xFFFFFFFFu, m2, off);
    }
    if (lane == 0) {
        RSTD[r] = rsqrtf(m2 / (float)D + eps);
        if (is_ln && MEAN != nullptr) MEAN[r] = mean;
    }
}

// Four warps per CTA. Keep five CTAs/SM on SM80/86 (at most 96 registers/thread).
extern "C" __global__ __launch_bounds__(128, 5) void jf_norm_mod_q_stage2_bf16(
    const uint16_t* __restrict__ X,
    const void* __restrict__ WEIGHT,
    const void* __restrict__ BIAS,
    const void* __restrict__ SCALE,
    const void* __restrict__ SHIFT,
    const void* __restrict__ SAMPLE_IDS,
    const float* __restrict__ RSTD,
    const float* __restrict__ MEAN,
    uint16_t* __restrict__ Y,
    int8_t* __restrict__ Q,
    void* __restrict__ S,
    int M, int D, int M_tiles, int D_tiles, int seq_len, int flags
) {
    bool is_ln    = (flags & 1) != 0;
    bool has_w    = (flags & 2) != 0;
    bool w_f32    = (flags & 4) != 0;
    bool has_b    = (flags & 8) != 0;
    bool b_f32    = (flags & 16) != 0;
    bool has_mod  = (flags & 32) != 0;
    bool mod_f32  = (flags & 64) != 0;
    bool has_ids  = (flags & 128) != 0;
    bool ids_i64  = (flags & 256) != 0;
    bool is_e8m0  = (flags & 512) != 0;
    bool write_fp = (flags & 1024) != 0;
    int rmode     = (flags >> 11) & 3;
    bool has_sh   = (flags & 8192) != 0;
    bool r_inp    = (rmode == 1);
    bool r_aff    = (rmode == 2);

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mt = blockIdx.z * gridDim.y + blockIdx.y, nt = blockIdx.x * 4 + wid;
    if (mt >= M_tiles || nt >= D_tiles) return;

    int row_base = mt * 32, col_base = nt * 32;
    int r_in_tile = lane >> 2, c_off8 = (lane & 3) * 8, g_col = col_base + c_off8;
    bool full_c = (g_col + 8 <= D);
    bool aligned_x = (D & 7) == 0 && (((uintptr_t)X & 15u) == 0);
    bool aligned_y = write_fp && (D & 7) == 0 && (((uintptr_t)Y & 15u) == 0);
    bool single_mod = !has_mod || (!has_ids && (seq_len >= M));
    bool aligned_w = !has_w || (((uintptr_t)WEIGHT & 15u) == 0);
    bool aligned_b = !has_b || (((uintptr_t)BIAS & 15u) == 0);
    bool aligned_mod = !has_mod || ((((uintptr_t)SCALE | (has_sh ? (uintptr_t)SHIFT : 0u)) & 15u) == 0);
    bool fast_path = full_c && aligned_x && single_mod && aligned_w && aligned_b && aligned_mod;

    float vals[4][8];
    FusedQuantStats stats;

    if (fast_path) {
        float w_v[8], b_v[8], scale_v[8], sh_v[8];
        if (has_w) {
            if (w_f32) {
                float4 w0 = *(const float4*)((const float*)WEIGHT + g_col);
                float4 w1 = *(const float4*)((const float*)WEIGHT + g_col + 4);
                w_v[0]=w0.x; w_v[1]=w0.y; w_v[2]=w0.z; w_v[3]=w0.w;
                w_v[4]=w1.x; w_v[5]=w1.y; w_v[6]=w1.z; w_v[7]=w1.w;
            } else {
                uint4 lw = *(const uint4*)((const uint16_t*)WEIGHT + g_col);
                const uint16_t* hw = (const uint16_t*)&lw;
                #pragma unroll
                for (int e = 0; e < 8; ++e) w_v[e] = bf16_to_float(hw[e]);
            }
        }
        if (has_b) {
            if (b_f32) {
                float4 b0 = *(const float4*)((const float*)BIAS + g_col);
                float4 b1 = *(const float4*)((const float*)BIAS + g_col + 4);
                b_v[0]=b0.x; b_v[1]=b0.y; b_v[2]=b0.z; b_v[3]=b0.w;
                b_v[4]=b1.x; b_v[5]=b1.y; b_v[6]=b1.z; b_v[7]=b1.w;
            } else {
                uint4 lb = *(const uint4*)((const uint16_t*)BIAS + g_col);
                const uint16_t* hb = (const uint16_t*)&lb;
                #pragma unroll
                for (int e = 0; e < 8; ++e) b_v[e] = bf16_to_float(hb[e]);
            }
        }
        if (has_mod) {
            if (mod_f32) {
                float4 s0 = *(const float4*)((const float*)SCALE + g_col);
                float4 s1 = *(const float4*)((const float*)SCALE + g_col + 4);
                scale_v[0]=s0.x; scale_v[1]=s0.y; scale_v[2]=s0.z; scale_v[3]=s0.w;
                scale_v[4]=s1.x; scale_v[5]=s1.y; scale_v[6]=s1.z; scale_v[7]=s1.w;
                if (has_sh) {
                    float4 h0 = *(const float4*)((const float*)SHIFT + g_col);
                    float4 h1 = *(const float4*)((const float*)SHIFT + g_col + 4);
                    sh_v[0]=h0.x; sh_v[1]=h0.y; sh_v[2]=h0.z; sh_v[3]=h0.w;
                    sh_v[4]=h1.x; sh_v[5]=h1.y; sh_v[6]=h1.z; sh_v[7]=h1.w;
                }
            } else {
                uint4 l_sc = *(const uint4*)((const uint16_t*)SCALE + g_col);
                const uint16_t* hsc = (const uint16_t*)&l_sc;
                #pragma unroll
                for (int e = 0; e < 8; ++e) scale_v[e] = bf16_to_float(hsc[e]);
                if (has_sh) {
                    uint4 l_sh = *(const uint4*)((const uint16_t*)SHIFT + g_col);
                    const uint16_t* hsh = (const uint16_t*)&l_sh;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sh_v[e] = bf16_to_float(hsh[e]);
                }
            }
        }
        // The fast path reuses each column's parameters across all four rows.
        bool param_bad[8];
        float fac_v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            param_bad[e] = (has_w && !isfinite(w_v[e])) || (has_b && !isfinite(b_v[e]));
            if (has_mod) {
                param_bad[e] |= !isfinite(scale_v[e]) || (has_sh && !isfinite(sh_v[e]));
                float factor = 1.0f + scale_v[e];
                if ((r_inp || r_aff) && !mod_f32) factor = round_bf16_f(factor);
                fac_v[e] = factor;
            }
        }
        bool round_prod = !(r_inp && has_w && w_f32) && (r_inp || r_aff) && !mod_f32;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = row_base + p * 8 + r_in_tile;
            if (r < M) {
                float rm = is_ln ? MEAN[r] : 0.0f;
                float rs = RSTD[r];
                bool row_bad = !isfinite(rm) || !isfinite(rs);
                uint4 lx = *(const uint4*)(X + (int64_t)r * D + g_col);
                const uint16_t* hx = (const uint16_t*)&lx;
                uint16_t out_h[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float x = bf16_to_float(hx[e]);
                    bool raw_bad = row_bad || param_bad[e] || !isfinite(x);
                    float res = (x - rm) * rs;
                    if (r_inp) res = round_bf16_f(res);
                    if (has_w) {
                        res *= w_v[e];
                        if (r_inp && !w_f32) res = round_bf16_f(res);
                    }
                    if (has_b) res += b_v[e];
                    if (r_aff) res = round_bf16_f(res);
                    if (has_mod) {
                        res *= fac_v[e];
                        if (round_prod) res = round_bf16_f(res);
                        if (has_sh) res += sh_v[e];
                    }
                    out_h[e] = stats.record(res, raw_bad, vals[p][e]);
                }
                if (write_fp) {
                    if (aligned_y) *(uint4*)(Y + (int64_t)r * D + g_col) = *(const uint4*)out_h;
                    else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) Y[(int64_t)r * D + g_col + e] = out_h[e];
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) vals[p][e] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = row_base + p * 8 + r_in_tile;
            float row_m = (r < M && is_ln) ? MEAN[r] : 0.0f;
            float row_rs = (r < M) ? RSTD[r] : 0.0f;
            bool row_bad = !isfinite(row_m) || !isfinite(row_rs);
            int64_t mr = (r < M && has_mod) ? (has_ids ? (ids_i64 ? ((const int64_t*)SAMPLE_IDS)[r] : (int64_t)((const int32_t*)SAMPLE_IDS)[r]) : (int64_t)(r / seq_len)) : 0;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int col = g_col + e;
                float rv = 0.0f;
                if (r < M && col < D) {
                    float x = bf16_to_float(X[(int64_t)r * D + col]);
                    bool raw_bad = row_bad || !isfinite(x);
                    float res = (x - row_m) * row_rs;
                    if (r_inp) res = round_bf16_f(res);
                    if (has_w) {
                        float gamma = read_param(WEIGHT, col, w_f32);
                        raw_bad |= !isfinite(gamma);
                        res *= gamma;
                        if (r_inp && !w_f32) res = round_bf16_f(res);
                    }
                    if (has_b) {
                        float beta = read_param(BIAS, col, b_f32);
                        raw_bad |= !isfinite(beta);
                        res += beta;
                    }
                    if (r_aff) res = round_bf16_f(res);
                    if (has_mod) {
                        int64_t midx = mr * D + col;
                        float scale = read_param(SCALE, midx, mod_f32);
                        raw_bad |= !isfinite(scale);
                        float factor = 1.0f + scale;
                        if ((r_inp || r_aff) && !mod_f32) factor = round_bf16_f(factor);
                        res *= factor;
                        if (!(r_inp && has_w && w_f32) && (r_inp || r_aff) && !mod_f32) res = round_bf16_f(res);
                        if (has_sh) {
                            float shift = read_param(SHIFT, midx, mod_f32);
                            raw_bad |= !isfinite(shift);
                            res += shift;
                        }
                    }
                    uint16_t qh = stats.record(res, raw_bad, rv);
                    if (write_fp) Y[(int64_t)r * D + col] = qh;
                }
                vals[p][e] = rv;
            }
        }
    }

    emit_quant_tile32_warp(vals, stats, Q, S, row_base, g_col, M, D, mt, nt, D_tiles, is_e8m0, lane, r_in_tile);
}

// Fast 1-pass Norm Backward dx (1 CTA = 256 threads per row, D <= 6144 aligned -> 0 second pass!)
extern "C" __global__ void jf_norm_bwd_dx_1pass_bf16(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ DY,
    const void* __restrict__ WEIGHT,
    const void* __restrict__ SCALE,
    const void* __restrict__ SAMPLE_IDS,
    const float* __restrict__ RSTD,
    const float* __restrict__ MEAN,
    uint16_t* __restrict__ DX,
    int M, int D, int seq_len, int flags
) {
    bool is_ln   = (flags & 1) != 0;
    bool has_w   = (flags & 2) != 0;
    bool w_f32   = (flags & 4) != 0;
    bool has_mod = (flags & 32) != 0;
    bool mod_f32 = (flags & 64) != 0;
    bool has_ids = (flags & 128) != 0;
    bool ids_i64 = (flags & 256) != 0;
    int rmode    = (flags >> 11) & 3;
    bool r_inp   = (rmode == 1);
    bool r_aff   = (rmode == 2);

    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    float rs = RSTD[r];
    float m  = is_ln ? MEAN[r] : 0.0f;
    int64_t mr = has_mod ? (has_ids ? (ids_i64 ? ((const int64_t*)SAMPLE_IDS)[r] : (int64_t)((const int32_t*)SAMPLE_IDS)[r]) : (int64_t)(r / seq_len)) : 0;

    float norm_v[3][8];
    float grad_v[3][8];
    float dot = 0.0f, total = 0.0f;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int col = tid * 8 + k * 2048;
        if (col < D) {
            uint4 lx = *(const uint4*)(X + (int64_t)r * D + col);
            uint4 lg = *(const uint4*)(DY + (int64_t)r * D + col);
            const uint16_t* hx = (const uint16_t*)&lx;
            const uint16_t* hg = (const uint16_t*)&lg;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int c = col + e;
                float nv = (bf16_to_float(hx[e]) - m) * rs;
                float g = bf16_to_float(hg[e]);
                if (has_mod) {
                    float f = 1.0f + read_param(SCALE, mr * D + c, mod_f32);
                    if ((r_inp || r_aff) && !mod_f32) f = round_bf16_f(f);
                    g *= f;
                    if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
                }
                if (has_w) g *= read_param(WEIGHT, c, w_f32);
                if (r_inp) g = round_bf16_f(g);
                norm_v[k][e] = nv;
                grad_v[k][e] = g;
                dot += nv * g;
                total += g;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (is_ln) total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
    }
    __shared__ float s_dot[8], s_tot[8];
    if (lane == 0) { s_dot[wid] = dot; s_tot[wid] = total; }
    __syncthreads();
    if (tid == 0) {
        float sd = 0.0f, st = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sd += s_dot[w]; st += s_tot[w]; }
        s_dot[0] = sd / (float)D;
        s_tot[0] = is_ln ? (st / (float)D) : 0.0f;
    }
    __syncthreads();
    float m_dot = s_dot[0], m_tot = s_tot[0];

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int col = tid * 8 + k * 2048;
        if (col < D) {
            uint16_t out_h[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float nv = norm_v[k][e], g = grad_v[k][e];
                float dx = (r_inp && !is_ln)
                    ? (round_bf16_f(g * rs) - round_bf16_f(nv * m_dot * rs))
                    : ((g - m_tot - nv * m_dot) * rs);
                out_h[e] = float_to_bf16(dx);
            }
            *(uint4*)(DX + (int64_t)r * D + col) = *(const uint4*)out_h;
        }
    }
}

// Backward dx: 8 warps/CTA, 1 warp per row
extern "C" __global__ void jf_norm_bwd_dx_bf16(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ DY,
    const void* __restrict__ WEIGHT,
    const void* __restrict__ SCALE,
    const void* __restrict__ SAMPLE_IDS,
    const float* __restrict__ RSTD,
    const float* __restrict__ MEAN,
    uint16_t* __restrict__ DX,
    int M, int D, int seq_len, int flags
) {
    bool is_ln   = (flags & 1) != 0;
    bool has_w   = (flags & 2) != 0;
    bool w_f32   = (flags & 4) != 0;
    bool has_mod = (flags & 32) != 0;
    bool mod_f32 = (flags & 64) != 0;
    bool has_ids = (flags & 128) != 0;
    bool ids_i64 = (flags & 256) != 0;
    int rmode    = (flags >> 11) & 3;
    bool r_inp   = (rmode == 1);
    bool r_aff   = (rmode == 2);

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    if (r >= M) return;

    float rs = RSTD[r];
    float m  = is_ln ? MEAN[r] : 0.0f;
    int64_t mr = has_mod ? (has_ids ? (ids_i64 ? ((const int64_t*)SAMPLE_IDS)[r] : (int64_t)((const int32_t*)SAMPLE_IDS)[r]) : (int64_t)(r / seq_len)) : 0;

    bool aligned = (D & 7) == 0 && (((uintptr_t)X & 15u) == 0) && (((uintptr_t)DY & 15u) == 0) && (((uintptr_t)DX & 15u) == 0);
    float dot = 0.0f, total = 0.0f;

    if (aligned) {
        for (int col = lane * 8; col < D; col += 256) {
            uint4 lx = *(const uint4*)(X + (int64_t)r * D + col);
            uint4 lg = *(const uint4*)(DY + (int64_t)r * D + col);
            const uint16_t* hx = (const uint16_t*)&lx;
            const uint16_t* hg = (const uint16_t*)&lg;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int c = col + e;
                float norm = (bf16_to_float(hx[e]) - m) * rs;
                float g = bf16_to_float(hg[e]);
                if (has_mod) {
                    float f = 1.0f + read_param(SCALE, mr * D + c, mod_f32);
                    if ((r_inp || r_aff) && !mod_f32) f = round_bf16_f(f);
                    g *= f;
                    if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
                }
                if (has_w) g *= read_param(WEIGHT, c, w_f32);
                if (r_inp) g = round_bf16_f(g);
                dot += norm * g;
                total += g;
            }
        }
    } else {
        for (int col = lane; col < D; col += 32) {
            float norm = (bf16_to_float(X[(int64_t)r * D + col]) - m) * rs;
            float g = bf16_to_float(DY[(int64_t)r * D + col]);
            if (has_mod) {
                float f = 1.0f + read_param(SCALE, mr * D + col, mod_f32);
                if ((r_inp || r_aff) && !mod_f32) f = round_bf16_f(f);
                g *= f;
                if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
            }
            if (has_w) g *= read_param(WEIGHT, col, w_f32);
            if (r_inp) g = round_bf16_f(g);
            dot += norm * g;
            total += g;
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (is_ln) total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
    }
    dot /= (float)D;
    total = is_ln ? (total / (float)D) : 0.0f;

    if (aligned) {
        for (int col = lane * 8; col < D; col += 256) {
            uint4 lx = *(const uint4*)(X + (int64_t)r * D + col);
            uint4 lg = *(const uint4*)(DY + (int64_t)r * D + col);
            const uint16_t* hx = (const uint16_t*)&lx;
            const uint16_t* hg = (const uint16_t*)&lg;
            uint16_t out_h[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int c = col + e;
                float norm = (bf16_to_float(hx[e]) - m) * rs;
                float g = bf16_to_float(hg[e]);
                if (has_mod) {
                    float f = 1.0f + read_param(SCALE, mr * D + c, mod_f32);
                    if ((r_inp || r_aff) && !mod_f32) f = round_bf16_f(f);
                    g *= f;
                    if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
                }
                if (has_w) g *= read_param(WEIGHT, c, w_f32);
                if (r_inp) g = round_bf16_f(g);
                float dx = (r_inp && !is_ln)
                    ? (round_bf16_f(g * rs) - round_bf16_f(norm * dot * rs))
                    : ((g - total - norm * dot) * rs);
                out_h[e] = float_to_bf16(dx);
            }
            *(uint4*)(DX + (int64_t)r * D + col) = *(const uint4*)out_h;
        }
    } else {
        for (int col = lane; col < D; col += 32) {
            float norm = (bf16_to_float(X[(int64_t)r * D + col]) - m) * rs;
            float g = bf16_to_float(DY[(int64_t)r * D + col]);
            if (has_mod) {
                float f = 1.0f + read_param(SCALE, mr * D + col, mod_f32);
                if ((r_inp || r_aff) && !mod_f32) f = round_bf16_f(f);
                g *= f;
                if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
            }
            if (has_w) g *= read_param(WEIGHT, col, w_f32);
            if (r_inp) g = round_bf16_f(g);
            float dx = (r_inp && !is_ln)
                ? (round_bf16_f(g * rs) - round_bf16_f(norm * dot * rs))
                : ((g - total - norm * dot) * rs);
            DX[(int64_t)r * D + col] = float_to_bf16(dx);
        }
    }
}

// Backward params: coalesced across columns (128 cols/CTA x split_m strips)
extern "C" __global__ void jf_norm_bwd_params_bf16(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ DY,
    const void* __restrict__ WEIGHT,
    const void* __restrict__ BIAS,
    const void* __restrict__ SCALE,
    const void* __restrict__ SAMPLE_IDS,
    const float* __restrict__ RSTD,
    const float* __restrict__ MEAN,
    float* __restrict__ DW,
    float* __restrict__ DB,
    float* __restrict__ DSCALE,
    float* __restrict__ DSHIFT,
    int M, int D, int seq_len, int flags
) {
    int col = blockIdx.x * 128 + threadIdx.x;
    if (col >= D) return;

    bool is_ln   = (flags & 1) != 0;
    bool has_w   = (flags & 2) != 0;
    bool w_f32   = (flags & 4) != 0;
    bool has_b   = (flags & 8) != 0;
    bool b_f32   = (flags & 16) != 0;
    bool has_mod = (flags & 32) != 0;
    bool mod_f32 = (flags & 64) != 0;
    bool has_ids = (flags & 128) != 0;
    bool ids_i64 = (flags & 256) != 0;
    int rmode    = (flags >> 11) & 3;
    bool r_inp   = (rmode == 1);
    bool r_aff   = (rmode == 2);

    float w_col = has_w ? read_param(WEIGHT, col, w_f32) : 1.0f;
    float b_col = has_b ? read_param(BIAS, col, b_f32) : 0.0f;
    float dw_acc = 0.0f, db_acc = 0.0f;

    int r_start = blockIdx.y, r_step = gridDim.y;
    if (has_mod && !has_ids && seq_len >= 1) {
        int samples = M / seq_len;
        if (samples == 1) {
            float sc_col = read_param(SCALE, col, mod_f32);
            float factor = 1.0f + sc_col;
            if ((r_inp || r_aff) && !mod_f32) factor = round_bf16_f(factor);
            float dsc = 0.0f, dsh = 0.0f;
            for (int r = r_start; r < M; r += r_step) {
                float norm = (bf16_to_float(X[(int64_t)r * D + col]) - (is_ln ? MEAN[r] : 0.0f)) * RSTD[r];
                float g = bf16_to_float(DY[(int64_t)r * D + col]);
                if (DSCALE != nullptr) {
                    float aff = norm;
                    if (r_inp) aff = round_bf16_f(aff);
                    if (has_w) { aff *= w_col; if (r_inp && !w_f32) aff = round_bf16_f(aff); }
                    if (has_b) aff += b_col;
                    if (r_aff) aff = round_bf16_f(aff);
                    float prod = g * aff;
                    if (!(r_inp && has_w && w_f32) && (r_inp || r_aff)) prod = round_bf16_f(prod);
                    dsc += prod;
                }
                if (DSHIFT != nullptr) dsh += g;
                if (DW != nullptr || DB != nullptr) {
                    g *= factor;
                    if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
                    if (DW != nullptr) dw_acc += g * (r_inp ? round_bf16_f(norm) : norm);
                    if (DB != nullptr) db_acc += g;
                }
            }
            if (DSCALE != nullptr) atomicAdd(DSCALE + col, dsc);
            if (DSHIFT != nullptr) atomicAdd(DSHIFT + col, dsh);
        } else {
            for (int s = 0; s < samples; ++s) {
                int64_t midx = (int64_t)s * D + col;
                float sc_col = read_param(SCALE, midx, mod_f32);
                float factor = 1.0f + sc_col;
                if ((r_inp || r_aff) && !mod_f32) factor = round_bf16_f(factor);
                float dsc = 0.0f, dsh = 0.0f;
                int base_r = s * seq_len;
                for (int pos = r_start; pos < seq_len; pos += r_step) {
                    int r = base_r + pos;
                    float norm = (bf16_to_float(X[(int64_t)r * D + col]) - (is_ln ? MEAN[r] : 0.0f)) * RSTD[r];
                    float g = bf16_to_float(DY[(int64_t)r * D + col]);
                    if (DSCALE != nullptr) {
                        float aff = norm;
                        if (r_inp) aff = round_bf16_f(aff);
                        if (has_w) { aff *= w_col; if (r_inp && !w_f32) aff = round_bf16_f(aff); }
                        if (has_b) aff += b_col;
                        if (r_aff) aff = round_bf16_f(aff);
                        float prod = g * aff;
                        if (!(r_inp && has_w && w_f32) && (r_inp || r_aff)) prod = round_bf16_f(prod);
                        dsc += prod;
                    }
                    if (DSHIFT != nullptr) dsh += g;
                    if (DW != nullptr || DB != nullptr) {
                        g *= factor;
                        if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
                        if (DW != nullptr) dw_acc += g * (r_inp ? round_bf16_f(norm) : norm);
                        if (DB != nullptr) db_acc += g;
                    }
                }
                if (DSCALE != nullptr) atomicAdd(DSCALE + midx, dsc);
                if (DSHIFT != nullptr) atomicAdd(DSHIFT + midx, dsh);
            }
        }
    } else {
        for (int r = r_start; r < M; r += r_step) {
            float norm = (bf16_to_float(X[(int64_t)r * D + col]) - (is_ln ? MEAN[r] : 0.0f)) * RSTD[r];
            float g = bf16_to_float(DY[(int64_t)r * D + col]);
            if (has_mod) {
                int64_t mr = has_ids ? (ids_i64 ? ((const int64_t*)SAMPLE_IDS)[r] : (int64_t)((const int32_t*)SAMPLE_IDS)[r]) : 0;
                int64_t midx = mr * D + col;
                if (DSCALE != nullptr) {
                    float aff = norm;
                    if (r_inp) aff = round_bf16_f(aff);
                    if (has_w) { aff *= w_col; if (r_inp && !w_f32) aff = round_bf16_f(aff); }
                    if (has_b) aff += b_col;
                    if (r_aff) aff = round_bf16_f(aff);
                    float prod = g * aff;
                    if (!(r_inp && has_w && w_f32) && (r_inp || r_aff)) prod = round_bf16_f(prod);
                    atomicAdd(DSCALE + midx, prod);
                }
                if (DSHIFT != nullptr) atomicAdd(DSHIFT + midx, g);
                float factor = 1.0f + read_param(SCALE, midx, mod_f32);
                if ((r_inp || r_aff) && !mod_f32) factor = round_bf16_f(factor);
                g *= factor;
                if ((r_inp || r_aff) && !mod_f32) g = round_bf16_f(g);
            }
            if (DW != nullptr) dw_acc += g * (r_inp ? round_bf16_f(norm) : norm);
            if (DB != nullptr) db_acc += g;
        }
    }
    if (DW != nullptr) atomicAdd(DW + col, dw_acc);
    if (DB != nullptr) atomicAdd(DB + col, db_acc);
}
#endif  // SM80+ BF16 kernels

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
// Four 32x32 warps. With 128 threads U3's two-loaders-per-row panel
// covers exactly 64 rows, including zero fill for M, N and rank tails.
extern "C" __global__ void jf_lora_up_add_fp16(
    const uint16_t* __restrict__ BASE, const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ W, uint16_t* __restrict__ OUT, int M, int N, int R
) {
    using jf_sm75_lora::pitch;
    constexpr int BM = 64, BN = 64;
    const int row_tile = blockIdx.z * gridDim.y + blockIdx.y;
    if (row_tile >= (M + BM - 1) / BM) return;
    const int bm = row_tile * BM, bn = blockIdx.x * BN;
    const int lane = threadIdx.x & 31, wm = threadIdx.x / 64, wn = (threadIdx.x / 32) & 1;
    __shared__ __align__(16) uint16_t sH[BM * pitch], sW[BN * pitch];
    const int offset = (lane & 15) * pitch + (lane >> 4) * 8;
    const uint32_t ha = cvta_smem(sH + wm * 32 * pitch + offset);
    const uint32_t wa = cvta_smem(sW + wn * 32 * pitch + offset);
    constexpr int panel_stride = 16 * pitch * sizeof(uint16_t);
    float acc[2][4][4] = {};
    #pragma unroll 1
    for (int k = 0; k < R; k += jf_sm75_lora::rank_tile) {
        if (k) __syncthreads();  // Retire both panels before reusing them.
        jf_sm75_lora::load_panel(sH, H, bm, M, R, k);
        jf_sm75_lora::load_panel(sW, W, bn, N, R, k);
        __syncthreads();
        uint32_t a[2][4];
        jf_ldmatrix_x4(ha, a[0]);
        jf_ldmatrix_x4(ha + panel_stride, a[1]);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t b[4];
            jf_ldmatrix_x4(wa + p * panel_stride, b);
            #pragma unroll
            for (int s = 0; s < 4; s += 2) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        jf_mma_f16_m16n8k8(a[m][s], a[m][s + 1], b[s + n], acc[m][2 * p + n]);
                    }
                }
            }
        }
    }

    // Keep the delta in FP32 until after the residual add. Odd strides
    // and offset views may leave a pair only half-word aligned.
    const bool paired = !(N & 1) && !((uintptr_t(BASE) | uintptr_t(OUT)) & 3u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = bm + wm * 32 + i * 8 + (lane >> 2);
        if (row >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = bn + wn * 32 + j * 8 + (lane & 3) * 2;
            if (col >= N) continue;
            const int64_t idx = int64_t(row) * N + col;
            const float* delta = acc[i / 2][j] + (i & 1) * 2;
            if (paired) {
                const uint32_t pair = *reinterpret_cast<const uint32_t*>(BASE + idx);
                *reinterpret_cast<uint32_t*>(OUT + idx) = jf_pack_fp16x2(
                    jf_fp16_to_float(uint16_t(pair)) + delta[0], jf_fp16_to_float(pair >> 16) + delta[1]);
            } else {
                OUT[idx] = jf_float_to_fp16(jf_fp16_to_float(BASE[idx]) + delta[0]);
                if (col + 1 < N) OUT[idx + 1] = jf_float_to_fp16(jf_fp16_to_float(BASE[idx + 1]) + delta[1]);
            }
        }
    }
}
#endif  // SM75 standalone LoRA
#endif  // JETFIRE_CUDA_KERNELS_CU
