// SM86 specialization for full N and K tiles with 32-row packed inputs.
// K32 uses three K64 stages. Grouped K128 uses two full A/B stages.
namespace jf_aligned {

template<bool PREFETCH>
__device__ __forceinline__ void copy16(uint32_t dst, const int8_t* src) {
    if constexpr (PREFETCH) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0],[%1],16;" :: "r"(dst), "l"(src));
    } else {
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(dst), "l"(src));
    }
}

__device__ __forceinline__ void load4(uint32_t addr, uint32_t (&frag)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3]) : "r"(addr));
}

__device__ __forceinline__ void dot32(
    const uint32_t (&a)[4], const uint32_t* b, float scale, float (&acc)[4]
) {
    int dot[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = fmaf(float(dot[i]), scale, acc[i]);
    }
}

__device__ __forceinline__ uint32_t pack_pair(float lo, float hi) {
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(lo), "f"(hi));
    return result;
}

// Double-buffer a full K128 quantization group. A and B each occupy 16 KiB.
// Adjacent lanes transfer a complete 128-byte row, with an XOR swizzle for ldmatrix.
__device__ __forceinline__ void grouped_dot128(
    const int8_t* A, const int8_t* B, const uint8_t* SA, const uint8_t* SB,
    int block_m, int block_n, int K_pad, uint32_t base, int wm, int wn, int lane,
    float (&acc)[2][2][4][4]
) {
    constexpr int stride = 2 * 128 * 128;
    int row = threadIdx.x >> 3;
    int col = (threadIdx.x & 7) << 4;
    uint32_t dst = base + row * 128 + (col ^ ((row & 7) << 4));
    const int8_t* src_a = A + int64_t(block_m + row) * K_pad + col;
    const int8_t* src_b = B + int64_t(block_n + row) * K_pad + col;
    auto copy_group = [&](int k, int offset) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            copy16<true>(dst + offset + i * 4096, src_a + int64_t(i * 32) * K_pad + k);
            copy16<true>(dst + offset + 16384 + i * 4096, src_b + int64_t(i * 32) * K_pad + k);
        }
    };
    copy_group(0, 0);
    cp_async_commit();
    int ar = wm * 32 + (lane & 15);
    int br = wn * 64 + (lane & 7) + ((lane & 16) >> 1);
    uint32_t a_base = base + ar * 128 + ((lane & 16) ^ ((ar & 7) << 4));
    uint32_t b_base = base + 16384 + br * 128 + (((lane & 8) * 2) ^ ((br & 7) << 4));
    int scale_stride = K_pad / 32;
    auto sa = SA + int64_t((block_m >> 5) + wm) * scale_stride;
    auto sb = SB + int64_t((block_n >> 5) + 2 * wn) * scale_stride;
    int stage = 0;
    cp_async_wait<0>();
    __syncthreads();
    #pragma unroll 1
    for (int k = 0; k < K_pad; k += 128) {
        if (k + 128 < K_pad) copy_group(k + 128, stage ^ stride);
        cp_async_commit();
        float scale_a = decode_e8m0(sa[k >> 5]);
        float prod[2] = {scale_a * decode_e8m0(sb[k >> 5]),
                         scale_a * decode_e8m0(sb[(k >> 5) + scale_stride])};
        // Four signed IMMA results sum to at most 128 * 127^2, exact in FP32.
        int dots[2][2][4][4] = {};
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t a[2][4];
            uint32_t addr_a = (a_base ^ (sub << 5)) + stage;
            uint32_t addr_b = (b_base ^ (sub << 5)) + stage;
            load4(addr_a, a[0]);
            load4(addr_a + 2048, a[1]);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b[2][4];
                load4(addr_b + nb * 4096, b[0]);
                load4(addr_b + nb * 4096 + 2048, b[1]);
                if (sub == 3 && nb == 1) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t* frag = b[nj / 2] + (nj % 2) * 2;
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        auto& d = dots[mi][nb][nj];
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                              "r"(frag[0]), "r"(frag[1]));
                        if (sub == 3) {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float& v = acc[mi][nb][nj][i];
                                v = fmaf(float(d[i]), prod[nb], v);
                            }
                        }
                    }
                }
            }
        }
        stage ^= stride;
    }
}

template<bool LEFT_E8, bool BIAS, bool LORA, int TILE_N, int GROUP_M, bool K128>
__device__ __forceinline__ void gemm(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const void* __restrict__ SA, const void* __restrict__ SB,
    const uint16_t* __restrict__ bias, uint32_t* __restrict__ out,
    int M, int N, int M_pad, int K_pad,
    const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ up, int rank
) {
    static_assert(TILE_N == 128 || (TILE_N == 64 && !BIAS && !LORA));
    constexpr int stride = (128 + TILE_N) * 64;
    constexpr int warp_n = TILE_N / 2;
    constexpr int n_blocks = warp_n / 32;
    // The 12-row schedule pairs alternating column order, L2 prefetch hints,
    // and early wait-after-loads across all E8, FP, bias, LoRA, and tail variants.
    constexpr bool snake = GROUP_M == 12;
    constexpr bool wait_after_loads = snake;
    constexpr int group_m = GROUP_M;
    int iters = K_pad / 64;
    int tid = threadIdx.x, lane = tid & 31;
    int wm = tid >> 6, wn = (tid >> 5) & 1;
    int pid = blockIdx.x;
    int grids_n = N >> 7;
    int grids_m = (M_pad + 127) >> 7;
    if constexpr (TILE_N == 64) {
        // The second launch covers the suffix of the same grouped 128x128 grid.
        // Each pair of CTAs owns both halves of one original tile, with the full K range.
        int tiles = grids_m * grids_n;
        pid = tiles - int(gridDim.x / 2) + (pid >> 1);
    }
    int group = pid / (group_m * grids_n);
    int rows = min(group_m, grids_m - group * group_m);
    int inner = pid - group * group_m * grids_n;
    int first_owned_row = (group * group_m + inner % rows) * 128;
    // Variable text lengths can leave only 32, 64 or 96 packed rows. Slide the
    // reads back by whole scale blocks so cp.async still loads a full tile.
    int block_m = min(first_owned_row, M_pad - 128);
    // Adjacent groups meet at the same B column, including the last partial group.
    int column = inner / rows;
    if constexpr (snake) {
        if (group & 1) column = grids_n - 1 - column;
    }
    int block_n = column * 128;
    if constexpr (TILE_N == 64) {
        block_n += (blockIdx.x & 1) * 64;
    }

    extern __shared__ __align__(128) int8_t aligned_smem[];
    uint32_t base = cvta_smem(aligned_smem);
    float acc[2][n_blocks][4][4] = {};
    if constexpr (K128) {
        static_assert(LEFT_E8 && TILE_N == 128);
        grouped_dot128(A, B, static_cast<const uint8_t*>(SA), static_cast<const uint8_t*>(SB),
                       block_m, block_n, K_pad, base, wm, wn, lane, acc);
    } else {
        int row = tid >> 2, col = (tid & 3) << 4;
        const int8_t* src_a = A + int64_t(block_m + row) * K_pad + col;
        const int8_t* src_b = B + int64_t(block_n + row) * K_pad + col;
        uint32_t write_base = base + swiz_64b_off(row, col);
        auto copy_tile = [&](int it, int offset) {
            int k = it << 6;
            uint32_t dst = write_base + offset;
            copy16<snake>(dst, src_a + k);
            copy16<snake>(dst + 4096, src_a + k + 64 * K_pad);
            copy16<snake>(dst + 8192, src_b + k);
            if constexpr (TILE_N == 128) {
                copy16<snake>(dst + 12288, src_b + k + 64 * K_pad);
            }
        };
        copy_tile(0, 0);
        cp_async_commit();
        copy_tile(1, stride);
        cp_async_commit();

        // B's 8x16-byte quadrants use column-major order so each IMMA consumes adjacent registers.
        uint32_t a_base = base + swiz_64b_off(wm * 32 + (lane & 15), lane & 16);
        uint32_t b_base = base + 8192 + swiz_64b_off(
            wn * warp_n + (lane & 7) + ((lane & 16) >> 1), (lane & 8) * 2);
        int64_t scale_row = int64_t((block_m >> 5) + wm) * iters;
        auto sb = static_cast<const uint16_t*>(SB) + int64_t((block_n >> 5) + n_blocks * wn) * iters;
        int stage = 0;
        if constexpr (wait_after_loads) {
            cp_async_wait<1>();
            __syncthreads();
        }
        #pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            if constexpr (!wait_after_loads) {
                cp_async_wait<1>();
                __syncthreads();
            }
            if (it + 2 < iters) {
                copy_tile(it + 2, stage ? stage - stride : 2 * stride);
            }
            // Commit empty groups during drain so wait_group 1 covers the last tile.
            cp_async_commit();
            uint32_t qa;
            float2 scales;
            if constexpr (LEFT_E8) {
                qa = static_cast<const uint16_t*>(SA)[scale_row + it];
            } else {
                scales = static_cast<const float2*>(SA)[scale_row + it];
            }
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
                float scale_a;
                if constexpr (LEFT_E8) {
                    scale_a = decode_e8m0(uint8_t(qa >> (sub * 8)));
                } else {
                    scale_a = sub ? scales.y : scales.x;
                }
                #pragma unroll
                for (int nb = 0; nb < n_blocks; ++nb) {
                    float scale_b = decode_e8m0(uint8_t(qb[nb] >> (sub * 8)));
                    float prod = scale_a * scale_b;
                    uint32_t b[2][4];
                    load4(addr_b + nb * 2048, b[0]);
                    load4(addr_b + nb * 2048 + 1024, b[1]);
                    // Once the last fragments are in registers, release this stage
                    // and wait for the next tile before the final eight IMMA ops.
                    if (wait_after_loads && sub == 1 && nb == n_blocks - 1) {
                        cp_async_wait<1>();
                        __syncthreads();
                    }
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            dot32(a[mi], b[nj / 2] + (nj % 2) * 2, prod, acc[mi][nb][nj]);
                        }
                    }
                }
            }
            stage = stage == 2 * stride ? 0 : stage + stride;
        }
    }
    // Each warp owns 32 rows. Only the preceding CTA may write overlapping rows.
    int overlap_rows = (-block_m) & 127;
    if constexpr (LORA) {
        apply_lora_epilogue_bf16<128, 128, 256>(
            aligned_smem, acc, hidden, up, block_m, block_n, M, N, rank, tid, wm, wn, lane, overlap_rows);
    }
    // Each warp reuses 32 x (warp_n / 2 + 4) words of the staging buffer. Padding rotates
    // 4-word lane groups across banks before the aligned 16-byte output stores.
    __syncthreads();
    if (wm * 32 < overlap_rows) return;
    constexpr int pitch = warp_n / 2 + 4;
    constexpr int lanes_per_row = warp_n / 8;
    auto output_tile = reinterpret_cast<uint32_t*>(aligned_smem) + (tid >> 5) * 32 * pitch;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int nb = 0; nb < n_blocks; ++nb) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                float* v = acc[mi][nb][nj];
                if constexpr (BIAS) {
                    int c = block_n + wn * warp_n + nb * 32 + nj * 8 + (lane & 3) * 2;
                    float b0 = bf16_to_float(bias[c]);
                    float b1 = bf16_to_float(bias[c + 1]);
                    v[0] += b0;
                    v[1] += b1;
                    v[2] += b0;
                    v[3] += b1;
                }
                int index = (mi * 16 + (lane >> 2)) * pitch + nb * 16 + nj * 4 + (lane & 3);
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
        auto result = *reinterpret_cast<uint4*>(output_tile + r * pitch + col_out);
        if (row_out < M) {
            int64_t offset = int64_t(row_out) * (N / 2) + (block_n / 2) + wn * (warp_n / 2) + col_out;
            *reinterpret_cast<uint4*>(out + offset) = result;
        }
    }
}

}  // namespace jf_aligned

#define JF_ALIGNED_IMPL(NAME, LEFT_E8, BIAS, LORA, TILE_N, GROUP_M, K128, MIN_CTAS) \
extern "C" __global__ __launch_bounds__(256, MIN_CTAS) void NAME( \
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const uint16_t* bias, uint32_t* out, \
    int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, \
    const uint16_t* hidden, const uint16_t* up, int rank) { \
    jf_aligned::gemm<LEFT_E8, BIAS, LORA, TILE_N, GROUP_M, K128>(A, B, SA, SB, bias, out, M, N, Mp, Kp, hidden, up, rank); \
}

#define JF_ALIGNED(NAME, LEFT_E8, BIAS, LORA, TILE_N, GROUP_M) \
    JF_ALIGNED_IMPL(NAME, LEFT_E8, BIAS, LORA, TILE_N, GROUP_M, false, 2)
JF_ALIGNED(jf_aligned_e8, true, false, false, 128, 2)
JF_ALIGNED(jf_aligned_fp, false, false, false, 128, 2)
JF_ALIGNED(jf_aligned_bias, true, true, false, 128, 2)
JF_ALIGNED(jf_aligned_lora, true, false, true, 128, 2)
JF_ALIGNED(jf_aligned_lora_bias, true, true, true, 128, 2)
JF_ALIGNED(jf_aligned_e8_tail, true, false, false, 64, 2)
JF_ALIGNED(jf_aligned_e8_g8, true, false, false, 128, 8)
JF_ALIGNED(jf_aligned_lora_g8, true, false, true, 128, 8)
JF_ALIGNED(jf_aligned_e8_s12, true, false, false, 128, 12)
JF_ALIGNED(jf_aligned_fp_s12, false, false, false, 128, 12)
JF_ALIGNED(jf_aligned_bias_s12, true, true, false, 128, 12)
JF_ALIGNED(jf_aligned_lora_s12, true, false, true, 128, 12)
JF_ALIGNED(jf_aligned_lora_bias_s12, true, true, true, 128, 12)
JF_ALIGNED(jf_aligned_e8_s12_tail, true, false, false, 64, 12)
JF_ALIGNED(jf_aligned_fp_s12_tail, false, false, false, 64, 12)
#undef JF_ALIGNED
JF_ALIGNED_IMPL(jf_aligned_k128, true, false, false, 128, 12, true, 1)
JF_ALIGNED_IMPL(jf_aligned_k128_bias, true, true, false, 128, 12, true, 1)
JF_ALIGNED_IMPL(jf_aligned_k128_lora, true, false, true, 128, 12, true, 1)
JF_ALIGNED_IMPL(jf_aligned_k128_lora_bias, true, true, true, 128, 12, true, 1)
#undef JF_ALIGNED_IMPL
