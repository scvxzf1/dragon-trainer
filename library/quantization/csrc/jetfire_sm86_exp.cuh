#pragma once

// Compile this header as its own translation unit. One-way inclusion keeps the
// shipping TU unchanged and gives us its real helpers, LoRA and control kernels.
#include "jetfire_cuda_kernels.cu"

namespace jf_sm86_exp {
using jf_aligned::copy16;
using jf_aligned::load4;

// Choose entire m16n8 fragments at compile time. With |dot| <= 32 * 128^2,
// seed + dot stays inside the FP32 unit-spacing binade, including both endpoints.
template<int MAGIC_BIAS_MODE>
__device__ __forceinline__ void dot32(
    const uint32_t (&a)[4], const uint32_t* b, float scale, float (&acc)[4], int fragment
) {
    static_assert(0 <= MAGIC_BIAS_MODE && MAGIC_BIAS_MODE <= 4);
    const bool biased = (fragment & 3) < MAGIC_BIAS_MODE;
    const int seed = biased ? 0x4b400000 : 0;
    int dot[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(seed));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = biased ? __fsub_rn(__int_as_float(dot[i]), 12582912.0f) : float(dot[i]);
        // RN subtraction of equal operands gives +0, just like cvt.rn.f32.s32.
        // Always FMA: a zero dot times E8M0 NaN or an overflowed scale is NaN.
        acc[i] = fmaf(x, scale, acc[i]);
    }
}

template<bool OUT_BF16>
__device__ __forceinline__ uint32_t pack_pair(float lo, float hi) {
    // One final round-to-nearest-even conversion after the optional FP32 LoRA update.
    if constexpr (OUT_BF16) return jf_aligned::pack_pair(lo, hi);
    uint32_t result;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(lo), "f"(hi));
    return result;
}

// Aligned E8 x E8 contract: Mp >= 128 in 32-row blocks, full N128,
// Kp >= 128 in K64 blocks. Preserve snake + L2 hint even when varying GROUP_M.
template<int MAGIC_BIAS_MODE, bool OUT_BF16, bool LORA, int GROUP_M = 12, int STAGES = 3>
__device__ __forceinline__ void gemm(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const void* __restrict__ SA, const void* __restrict__ SB,
    uint32_t* __restrict__ out,
    int M, int N, int M_pad, int K_pad,
    const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ up, int rank
) {
    static_assert(STAGES == 2 || STAGES == 3);
    static_assert(!LORA || (OUT_BF16 && STAGES == 3));
    constexpr int stride = 16384;
    constexpr int warp_n = 64, n_blocks = 2;
    constexpr int group_m = GROUP_M;
    int iters = K_pad / 64;
    int tid = threadIdx.x, lane = tid & 31;
    int wm = tid >> 6, wn = (tid >> 5) & 1;
    int pid = blockIdx.x;
    int grids_n = N >> 7;
    int grids_m = (M_pad + 127) >> 7;
    int group = pid / (group_m * grids_n);
    int rows = min(group_m, grids_m - group * group_m);
    int inner = pid - group * group_m * grids_n;
    int first_owned_row = (group * group_m + inner % rows) * 128;
    // Variable text lengths can leave only 32, 64 or 96 packed rows. Slide the
    // reads back by whole scale blocks so cp.async still loads a full tile.
    int block_m = min(first_owned_row, M_pad - 128);
    // Adjacent groups meet at the same B column, including the last partial group.
    int column = inner / rows;
    if (group & 1) column = grids_n - 1 - column;
    int block_n = column * 128;

    extern __shared__ __align__(128) int8_t aligned_smem[];
    uint32_t base = cvta_smem(aligned_smem);
    float acc[2][n_blocks][4][4] = {};
    int row = tid >> 2, col = (tid & 3) << 4;
    const int8_t* src_a = A + int64_t(block_m + row) * K_pad + col;
    const int8_t* src_b = B + int64_t(block_n + row) * K_pad + col;
    uint32_t write_base = base + swiz_64b_off(row, col);
    auto copy_tile = [&](int it, int offset) {
        int k = it << 6;
        uint32_t dst = write_base + offset;
        copy16<true>(dst, src_a + k);
        copy16<true>(dst + 4096, src_a + k + 64 * K_pad);
        copy16<true>(dst + 8192, src_b + k);
        copy16<true>(dst + 12288, src_b + k + 64 * K_pad);
    };
    copy_tile(0, 0);
    cp_async_commit();
    if constexpr (STAGES == 3) {
        copy_tile(1, stride);
        cp_async_commit();
    }

    // B's 8x16-byte quadrants use column-major order so each IMMA consumes adjacent registers.
    uint32_t a_base = base + swiz_64b_off(wm * 32 + (lane & 15), lane & 16);
    uint32_t b_base = base + 8192 + swiz_64b_off(
        wn * warp_n + (lane & 7) + ((lane & 16) >> 1), (lane & 8) * 2);
    int64_t scale_row = int64_t((block_m >> 5) + wm) * iters;
    auto sb = static_cast<const uint16_t*>(SB) + int64_t((block_n >> 5) + n_blocks * wn) * iters;
    int stage = 0;
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        if (it + STAGES - 1 < iters) {
            copy_tile(it + STAGES - 1, stage ? stage - stride : (STAGES - 1) * stride);
        }
        // Commit empty groups during drain so wait_group covers the last tile.
        cp_async_commit();
        uint32_t qa = static_cast<const uint16_t*>(SA)[scale_row + it];
        uint32_t qb[n_blocks];
        #pragma unroll
        for (int nb = 0; nb < n_blocks; ++nb) {
            qb[nb] = sb[it + nb * iters];
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t a[2][4];
            uint32_t addr_a = (a_base ^ (sub << 5)) + stage;
            uint32_t addr_b = (b_base ^ (sub << 5)) + stage;
            load4(addr_a, a[0]);
            load4(addr_a + 1024, a[1]);
            float scale_a = decode_e8m0(uint8_t(qa >> (sub * 8)));
            #pragma unroll
            for (int nb = 0; nb < n_blocks; ++nb) {
                float scale_b = decode_e8m0(uint8_t(qb[nb] >> (sub * 8)));
                float prod = scale_a * scale_b;
                uint32_t b[2][4];
                load4(addr_b + nb * 2048, b[0]);
                load4(addr_b + nb * 2048 + 1024, b[1]);
                // Once the last fragments are in registers, release this stage
                // and wait for the next tile before the final eight IMMA ops.
                if (sub == 1 && nb == n_blocks - 1) {
                    cp_async_wait<STAGES - 2>();
                    __syncthreads();
                }
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        // At 75% bias both rows of the first three columns.
                        // This keeps ptxas 12.8 from spilling extra fragments.
                        int fragment = MAGIC_BIAS_MODE == 3 ? nj : nj * 2 + mi;
                        dot32<MAGIC_BIAS_MODE>(a[mi], b[nj / 2] + (nj % 2) * 2,
                                               prod, acc[mi][nb][nj], fragment);
                    }
                }
            }
        }
        stage = stage == (STAGES - 1) * stride ? 0 : stage + stride;
    }
    // Each warp owns 32 rows. Only the preceding CTA may write overlapping rows.
    int overlap_rows = (-block_m) & 127;
    if constexpr (LORA) {
        apply_lora_epilogue_bf16<128, 128, 256>(
            aligned_smem, acc, hidden, up, block_m, block_n, M, N, rank, tid, wm, wn, lane, overlap_rows);
    }
    // The padded output tile needs 36 KiB. For two stages use exactly
    // 32 KiB, rotating the eight uint4 groups by XOR instead of padding.
    __syncthreads();
    if (wm * 32 < overlap_rows) return;
    constexpr int pitch = warp_n / 2 + (STAGES == 3 ? 4 : 0);
    static_assert(8 * 32 * pitch * sizeof(uint32_t) <= STAGES * stride);
    constexpr int lanes_per_row = warp_n / 8;
    auto output_tile = reinterpret_cast<uint32_t*>(aligned_smem) + (tid >> 5) * 32 * pitch;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int nb = 0; nb < n_blocks; ++nb) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                float* v = acc[mi][nb][nj];
                int index = (mi * 16 + (lane >> 2)) * pitch + nb * 16 + nj * 4 + (lane & 3);
                // Both halves have r & 7 == lane >> 2. XOR only changes bits
                // 2..4 within the same 32-word row, preserving uint4 alignment.
                if constexpr (STAGES == 2) index ^= (lane >> 2) << 2;
                output_tile[index] = pack_pair<OUT_BF16>(v[0], v[1]);
                output_tile[index + 8 * pitch] = pack_pair<OUT_BF16>(v[2], v[3]);
            }
        }
    }
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < lanes_per_row; ++j) {
        int r = (32 / lanes_per_row) * j + lane / lanes_per_row;
        int col_out = (lane % lanes_per_row) * 4;
        int src_col = STAGES == 2 ? col_out ^ ((r & 7) << 2) : col_out;
        int row_out = block_m + wm * 32 + r;
        auto result = *reinterpret_cast<uint4*>(output_tile + r * pitch + src_col);
        if (row_out < M) {
            int64_t offset = int64_t(row_out) * (N / 2) + (block_n / 2) + wn * (warp_n / 2) + col_out;
            *reinterpret_cast<uint4*>(out + offset) = result;
        }
    }
}

}  // namespace jf_sm86_exp

#define JF_SM86_ENTRY(NAME, MODE, LORA, GROUP_M, STAGES) \
constexpr int NAME##_smem_bytes = STAGES * 16384; \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const uint16_t* bias, uint32_t* out, \
    int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, \
    const uint16_t* hidden, const uint16_t* up, int rank) { \
    jf_sm86_exp::gemm<MODE, true, LORA, GROUP_M, STAGES>( \
        A, B, SA, SB, out, M, N, Mp, Kp, hidden, up, rank); \
}

JF_SM86_ENTRY(jf_sm86_mb0, 0, false, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb25, 1, false, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb50, 2, false, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb75, 3, false, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb100, 4, false, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb50_lora, 2, true, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb100_lora, 4, true, 12, 3)
JF_SM86_ENTRY(jf_sm86_mb50_g8, 2, false, 8, 3)
JF_SM86_ENTRY(jf_sm86_mb50_2stage, 2, false, 12, 2)
#undef JF_SM86_ENTRY
