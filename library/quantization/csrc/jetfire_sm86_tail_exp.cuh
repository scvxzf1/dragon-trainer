#pragma once

// Standalone experimental TU. Include the live entry points as controls and
// share their E8M0 decode, K32 dot/FP32 FMA, async copies and BF16 rounding.
#include "jetfire_cuda_kernels.cu"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
namespace jf_sm86_tail {
using jf_aligned::copy16;
using jf_aligned::dot32;
using jf_aligned::load4;
using jf_aligned::pack_pair;

// LoRA H and W use 64 BF16 elements per row, including zero extension to
// ceil(R/16)*16. Rotate 16-byte chunks instead of adding 8 elements per row.
__device__ __forceinline__ int rank_offset(int row, int col) {
    return row * 64 + (col ^ ((row & 7) << 3));
}

template<int ROWS>
__device__ __forceinline__ void stage_rank(
    uint16_t* dst, const uint16_t* src, int start, int limit, int rank, int padded, int tid
) {
    if ((rank & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        int c = (tid & 7) * 8;
        if (c < padded) {
            for (int r = tid >> 3; r < ROWS; r += 32) {
                uint4 v = make_uint4(0, 0, 0, 0);
                if (start + r < limit && c < rank) {
                    v = *reinterpret_cast<const uint4*>(src + int64_t(start + r) * rank + c);
                }
                *reinterpret_cast<uint4*>(dst + rank_offset(r, c)) = v;
            }
        }
    } else {
        int c = (tid & 31) * 2;
        if (c < padded) {
            #pragma unroll 1
            for (int r = tid >> 5; r < ROWS; r += 8) {
                uint32_t v = 0;
                if (start + r < limit && c < rank) {
                    auto p = src + int64_t(start + r) * rank + c;
                    v = p[0];
                    if (c + 1 < rank) v |= uint32_t(p[1]) << 16;
                }
                *reinterpret_cast<uint32_t*>(dst + rank_offset(r, c)) = v;
            }
        }
    }
}

// Keep the live ascending K16 HMMA order on the original FP32 accumulators.
// For BN64 each warp owns just one N32 fragment group, including its W rows.
template<int BN>
__device__ __forceinline__ void add_lora(
    int8_t* smem, float (&acc)[2][BN / 64][4][4],
    const uint16_t* hidden, const uint16_t* up, int block_m, int block_n, int M, int N,
    int rank, int tid, int wm, int wn, int lane, int overlap
) {
    __syncthreads();
    auto h = reinterpret_cast<uint16_t*>(smem);
    auto w = h + 128 * 64;
    int padded = (rank + 15) & ~15;
    stage_rank<128>(h, hidden, block_m, M, rank, padded, tid);
    stage_rank<BN>(w, up, block_n, N, rank, padded, tid);
    __syncthreads();
    if (wm * 32 < overlap) return;

    // Match the live K16 loop unrolling. Forcing a single iteration here
    // introduced local loads in the earlier K64 loop with ptxas 12.8.
    for (int k = 0; k < padded; k += 16) {
        uint32_t a[2][4];
        int c = k + ((lane >> 4) << 3);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r = wm * 32 + mi * 16 + (lane & 15);
            load4(cvta_smem(h + rank_offset(r, c)), a[mi]);
        }
        #pragma unroll
        for (int nb = 0; nb < BN / 64; ++nb) {
            uint32_t b[2][4];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = wn * (BN / 2) + nb * 32 + p * 16 + (lane & 15);
                load4(cvta_smem(w + rank_offset(r, c)), b[p]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    auto& v = acc[mi][nb][nj];
                    // ldmatrix.x4 returns the two N8 halves interleaved by K8.
                    auto frag = b[nj / 2] + (nj & 1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                          "r"(frag[0]), "r"(frag[2]));
                }
            }
        }
    }
}

// Same aligned input contract as jf_aligned_e8_s12: Mp >= 128 (multiple of
// 32), N % 128 == 0, Kp == K >= 128 in K64 tiles. Fused ranks are 1..64.
// All CTAs have eight warps. BM64 uses 2x4 warps, BN64 uses 4x2.
template<int BM, int BN, int STAGES, int GROUP_M, bool LORA>
__device__ __forceinline__ void gemm(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const void* __restrict__ SA, const void* __restrict__ SB,
    const uint16_t* __restrict__ bias, uint32_t* __restrict__ out,
    int M, int N, int M_pad, int K_pad,
    const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ up, int rank
) {
    static_assert((BM == 128 && (BN == 128 || BN == 64)) || (BM == 64 && BN == 128));
    static_assert(STAGES == 2 || STAGES == 3);
    if constexpr (LORA) {
        if (rank < 1 || rank > 64) return;
    }
    constexpr int stride = (BM + BN) * 64;
    constexpr int warps_n = 256 / BM;
    constexpr int warp_n = BN / warps_n;
    constexpr int n_blocks = warp_n / 32;
    int tid = threadIdx.x, lane = tid & 31;
    int wm = tid >> (BM == 64 ? 7 : 6), wn = (tid >> 5) & (warps_n - 1);
    int pid = blockIdx.x;
    int grids_n = N >> 7, grids_m = (M_pad + BM - 1) >> (BM == 64 ? 6 : 7);
    if constexpr (BN == 64) {
        // Suffix of the *original* S12 traversal. The host launches only the
        // prefix with the production LoRA (or LoRA+bias) kernel.
        pid = grids_m * grids_n - int(gridDim.x / 2) + (pid >> 1);
    }
    int group = pid / (GROUP_M * grids_n);
    int rows = min(GROUP_M, grids_m - group * GROUP_M);
    int inner = pid - group * GROUP_M * grids_n;
    int first_owned_row = (group * GROUP_M + inner % rows) * BM;
    int block_m = min(first_owned_row, M_pad - BM);
    int column = inner / rows;
    if (group & 1) column = grids_n - 1 - column;
    int block_n = column * 128;
    if constexpr (BN == 64) block_n += (blockIdx.x & 1) * 64;

    extern __shared__ __align__(128) int8_t aligned_smem[];
    uint32_t base = cvta_smem(aligned_smem);
    float acc[2][n_blocks][4][4] = {};
    int iters = K_pad / 64;
    int row = tid >> 2, col = (tid & 3) << 4;
    // BM64 shares one lane offset between both operands to reduce live
    // pointers at 3 CTAs/SM. Like the host aligned gate, require K <= INT_MAX/64.
    int lane_offset = row * K_pad + col;
    const int8_t* src_a = A + int64_t(block_m) * K_pad;
    const int8_t* src_b = B + int64_t(block_n) * K_pad;
    if constexpr (BM == 128) {
        src_a = A + int64_t(block_m + row) * K_pad + col;
        src_b = B + int64_t(block_n + row) * K_pad + col;
    }
    uint32_t write_base = base + swiz_64b_off(row, col);
    auto copy_tile = [&](int it, int offset) {
        int k = it << 6;
        if constexpr (BM == 64) k += lane_offset;
        uint32_t dst = write_base + offset;
        copy16<true>(dst, src_a + k);
        if constexpr (BM == 128) copy16<true>(dst + 4096, src_a + k + 64 * K_pad);
        copy16<true>(dst + BM * 64, src_b + k);
        if constexpr (BN == 128) copy16<true>(dst + BM * 64 + 4096, src_b + k + 64 * K_pad);
    };
    copy_tile(0, 0);
    cp_async_commit();
    if constexpr (STAGES == 3) {
        copy_tile(1, stride);
        cp_async_commit();
    }

    // B's 8x16-byte quadrants use column-major order so each IMMA consumes adjacent registers.
    uint32_t a_base = base + swiz_64b_off(wm * 32 + (lane & 15), lane & 16);
    uint32_t b_base = base + BM * 64 + swiz_64b_off(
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
                        dot32(a[mi], b[nj / 2] + (nj % 2) * 2,
                              prod, acc[mi][nb][nj]);
                    }
                }
            }
        }
        stage = stage == (STAGES - 1) * stride ? 0 : stage + stride;
    }
    // Each warp owns 32 rows. Only the preceding CTA may write overlapping rows.
    int overlap_rows = (-block_m) & (BM - 1);
    if constexpr (LORA) {
        static_assert(BM == 128 && (BM + BN) * 64 * sizeof(uint16_t) <= STAGES * stride);
        add_lora<BN>(
            aligned_smem, acc, hidden, up, block_m, block_n, M, N, rank, tid, wm, wn, lane, overlap_rows);
    }
    // Reuse staging only after every warp has finished reading its operands.
    __syncthreads();
    if (wm * 32 < overlap_rows) return;
    // The 36 KiB padded 128x128 layout would overflow two stages.
    constexpr bool compact = STAGES == 2 && warp_n == 64;
    constexpr int pitch = warp_n / 2 + (compact ? 0 : 4);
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
                if (LORA && bias) {
                    int c = block_n + wn * warp_n + nb * 32 + nj * 8 + (lane & 3) * 2;
                    float b0 = bf16_to_float(bias[c]);
                    float b1 = bf16_to_float(bias[c + 1]);
                    v[0] += b0;
                    v[1] += b1;
                    v[2] += b0;
                    v[3] += b1;
                }
                int index = (mi * 16 + (lane >> 2)) * pitch + nb * 16 + nj * 4 + (lane & 3);
                if constexpr (compact) index ^= (lane >> 2) << 2;
                output_tile[index] = pack_pair(v[0], v[1]);
                output_tile[index + 8 * pitch] = pack_pair(v[2], v[3]);
            }
        }
    }
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < lanes_per_row; ++j) {
        int r = (32 / lanes_per_row) * j + lane / lanes_per_row;
        int col_out = (lane % lanes_per_row) * 4;
        int row_out = block_m + wm * 32 + r;
        int src_col = compact ? col_out ^ ((r & 7) << 2) : col_out;
        auto result = *reinterpret_cast<uint4*>(output_tile + r * pitch + src_col);
        if (row_out < M) {
            int64_t offset = int64_t(row_out) * (N / 2) + (block_n / 2) + wn * (warp_n / 2) + col_out;
            *reinterpret_cast<uint4*>(out + offset) = result;
        }
    }
}

}  // namespace jf_sm86_tail

#define JF_TAIL_ENTRY(NAME, BM, BN, STAGES, GROUP_M, LORA, MIN_CTAS) \
constexpr int NAME##_bm = BM, NAME##_bn = BN, NAME##_group_m = GROUP_M; \
constexpr int NAME##_smem_bytes = (BM + BN) * 64 * STAGES; \
extern "C" __global__ __launch_bounds__(256, MIN_CTAS) void NAME( \
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const uint16_t* bias, uint32_t* out, \
    int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, \
    const uint16_t* hidden, const uint16_t* up, int rank) { \
    jf_sm86_tail::gemm<BM, BN, STAGES, GROUP_M, LORA>( \
        A, B, SA, SB, bias, out, M, N, Mp, Kp, hidden, up, rank); \
}

JF_TAIL_ENTRY(jf_sm86_s12_2stage, 128, 128, 2, 12, false, 2)
JF_TAIL_ENTRY(jf_sm86_s12_g8, 128, 128, 3, 8, false, 2)
JF_TAIL_ENTRY(jf_sm86_s12_g16, 128, 128, 3, 16, false, 2)
JF_TAIL_ENTRY(jf_sm86_bm64_n128, 64, 128, 3, 12, false, 2)
JF_TAIL_ENTRY(jf_sm86_bm64_n128_2stage, 64, 128, 2, 12, false, 3)
JF_TAIL_ENTRY(jf_sm86_lora_tail_bn64, 128, 64, 3, 12, true, 2)
JF_TAIL_ENTRY(jf_sm86_lora_2stage, 128, 128, 2, 12, true, 2)
#undef JF_TAIL_ENTRY
#endif
