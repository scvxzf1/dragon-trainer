#pragma once

#include "jetfire_arch_traits.cuh"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750
namespace jf_sm75 {

// Aligned ABI: A[Mp,Kp], B[Np,Kp] are 16-byte aligned, scales are row-major
// [Mp/32 or Np/32, Kp/32]. Require Mp >= 128, Mp % 32 == 0, N % 128 == 0
// and Kp % BK == 0. Host must pad partial K32 blocks through Kp and use
// padded N for B/SB row counts, bias length and output stride (then crop).
// Output pairs require 4-byte alignment for BF16/FP16 and 8 bytes for FP32.
// A full BN=64 grid also accepts N % 64 == 0. A split launch requires
// N % 128 == 0 and the same GROUP_M for both phases.
// The sliding schedule below is for legacy entries and candidates only.
struct Tile {
    int m, n, overlap_rows;
};

template<int BM, int BN, int GROUP_M>
__device__ __forceinline__ Tile schedule(int M_pad, int N) {
    int grids_m = (M_pad + BM - 1) / BM;
    int grids_n = N / 128;
    int pid = blockIdx.x;
    int width = 128;
    int offset = 0;
    if constexpr (BN == 64) {
        if (N % 128 == 0) {
            // Pairs of half tiles cover the suffix omitted by the full-width launch.
            pid = grids_m * grids_n - int(gridDim.x / 2) + pid / 2;
            offset = (blockIdx.x & 1) * 64;
        } else {
            // An odd number of half tiles per row cannot be paired across rows.
            width = 64;
            grids_n = N / 64;
        }
    }
    int group = pid / (GROUP_M * grids_n);
    int rows = min(GROUP_M, grids_m - group * GROUP_M);
    int inner = pid - group * GROUP_M * grids_n;
    int first_owned_row = (group * GROUP_M + inner % rows) * BM;
    int block_m = min(first_owned_row, M_pad - BM);
    int column = inner / rows;
    if (group & 1) column = grids_n - 1 - column;
    int block_n = column * width + offset;
    return {block_m, block_n, first_owned_row - block_m};
}

// Permute 16-byte sectors within each aligned 128-byte line. A row increment
// of 16 and a K increment of 32 can be applied to the resulting address by
// addition and XOR, respectively, for either of the supported row strides.
template<int BK>
__device__ __forceinline__ int sector(int row, int k) {
    return (row * BK + k) ^ ((row & 7) << 4);
}

template<int BM, int BN, int BK, int THREADS>
struct Stage {
    // Allocate whole CTA vector rounds. For 128x64x32 only the first
    // half CTA transfers B. The coalesced store reuses all 16 KiB.
    static constexpr int rows = THREADS * 16 / BK;
    static_assert(BM % rows == 0 && (BN % rows == 0 || BN * 2 == rows));
    static constexpr int vectors = (BM + BN + rows - 1) / rows;
    static constexpr int bytes = vectors * THREADS * 16;
    uint4 data[vectors];

    template<bool EARLY_LDG = false>
    __device__ __forceinline__ void read(const int8_t* a, const int8_t* b, int stride, int k) {
        int row = threadIdx.x / (BK / 16);
        int col = (threadIdx.x % (BK / 16)) * 16;
        #pragma unroll
        for (int i = 0; i < vectors; ++i) {
            if (BN < rows && i == vectors - 1 && row >= BN) continue;
            constexpr int split = BM / rows;
            const int8_t* src = i < split ? a : b;
            int r = row + (i < split ? i : i - split) * rows;
            auto* ptr = reinterpret_cast<const uint4*>(src + int64_t(r) * stride + k + col);
            if constexpr (EARLY_LDG) data[i] = __ldg(ptr);  // ld.global.nc.v4.u32 on SM75
            else data[i] = *ptr;
        }
    }

    __device__ __forceinline__ void write(int8_t* dst) const {
        int row = threadIdx.x / (BK / 16);
        int col = (threadIdx.x % (BK / 16)) * 16;
        int offset = sector<BK>(row, col);
        #pragma unroll
        for (int i = 0; i < vectors; ++i) {
            if (BN < rows && i == vectors - 1 && row >= BN) continue;
            *reinterpret_cast<uint4*>(dst + i * THREADS * 16 + offset) = data[i];
        }
    }
};

// PTX m8n8k16.row.col.s32.s8.s8.s32: g = lane >> 2, t = lane & 3.
// Byte i (0..3, little endian) of A is A[g,4*t+i], of B is B[4*t+i,g]
// (stored as B_T[g,4*t+i]). C/D register j (0..1) is D[g,2*t+j].
// ldmatrix.x4 uses address lane 8*q+r for row r of matrix q. For BOTH
// operands frag[q] selects row group 8*(q&1) and K offset 16*(q>>1).
// Thus q=0/2 and 1/3 are the two K16 halves for rows/columns 0..7 and
// 8..15 respectively. No transpose: B_T has contiguous K just like A.
template<int BK>
__device__ __forceinline__ uint32_t fragment_base(uint32_t base, int row, int lane) {
    return base + sector<BK>(row + (lane & 15), lane & 16);
}

constexpr int MAGIC = 0x4b400000;

// Mode 0 uses I2F. Mode 1 biases one of the two m8 fragments, mode 2 both.
// |S8 dot32| <= 2^19, so the biased bits always have FP32 spacing 1.
template<int MAGIC_BIAS_MODE = 0>
__device__ __forceinline__ void dot32(
    const uint32_t (&a)[4], const uint32_t (&b)[4], int row_half, int n,
    float scale, float (&acc)[4], int magic_lo = MAGIC, int magic_hi = MAGIC
) {
#ifndef JF_SM75_ONLY_WAVE2
    // Rank the eight m8n8 fragments per 32x16 panel by m8 within a
    // dot32, then row half, then n. This keeps mode 1's exact split
    // and avoids spills at 6/8 on CUDA 12.8. The MMA order is unchanged.
    constexpr int eighths[] = {0, 4, 8, 3, 5, 6};
    static_assert(MAGIC_BIAS_MODE >= 0 && MAGIC_BIAS_MODE <= 5);
    constexpr int biased_fragments = eighths[MAGIC_BIAS_MODE];
#else
    static_assert(MAGIC_BIAS_MODE >= 0 && MAGIC_BIAS_MODE <= 2);
    constexpr int biased_fragments = 4 * MAGIC_BIAS_MODE;
#endif
    constexpr float neg_magic = -12582912.0f;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const bool biased = 4 * m + 2 * row_half + n < biased_fragments;
        int dot[2] = {biased ? magic_lo : 0, biased ? magic_hi : 0};
        jf_mma_s8_m8n8k16(a[m], b[n], dot);
        jf_mma_s8_m8n8k16(a[m + 2], b[n + 2], dot);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x = biased ? __int_as_float(dot[j]) + neg_magic : float(dot[j]);
            // Include zero dots in FMA to propagate non-finite scales.
            acc[m * 2 + j] = fmaf(x, scale, acc[m * 2 + j]);
        }
    }
}

template<bool E8>
__device__ __forceinline__ const void* scale_row(const void* scales, int row, int stride) {
    int64_t offset = int64_t(row) * stride;
    if constexpr (E8) return static_cast<const uint8_t*>(scales) + offset;
    else return static_cast<const float*>(scales) + offset;
}

template<bool E8>
__device__ __forceinline__ float load_scale(const void* scales, int64_t index) {
    if constexpr (E8) return jf_decode_e8m0(static_cast<const uint8_t*>(scales)[index]);
    else return static_cast<const float*>(scales)[index];
}

// OUT_MODE: 0 = BF16, 1 = FP16, 2 = FP32. jf_aligned uses BF16 bias
// (uint16_t bits). FnId 8..15 take a nullable bias in the internal output
// dtype. The host must promote mixed bias to the internal dtype before launch.
template<int OUT_MODE>
__device__ __forceinline__ float load_bias(const void* bias, int c) {
    if constexpr (OUT_MODE == 2) {
        return static_cast<const float*>(bias)[c];
    } else {
        uint16_t bits = static_cast<const uint16_t*>(bias)[c];
        return OUT_MODE == 1 ? jf_fp16_to_float(bits) : jf_bf16_to_float(bits);
    }
}

// One warp owns 32 x WN outputs. Each group of four FP32 accumulators
// also has exactly the C/D layout of one FP16 m16n8k8 instruction.
template<int WN>
struct WarpTile {
    float acc[2][WN / 8][4];

    template<bool LEFT_E8, bool RIGHT_E8, int BK, int MAGIC_BIAS_MODE, class Publish>
    __device__ __forceinline__ void update(
        uint32_t addr_a, uint32_t addr_b, const void* sa, const void* sb,
        int scale_a_row, int scale_stride, int k, Publish publish_next,
        int magic_lo = MAGIC, int magic_hi = MAGIC
    ) {
        // Keep a single K32 fragment set live at the two-CTA register limit.
        #pragma unroll 1
        for (int sub = 0; sub < BK / 32; ++sub) {
            int sk = k / 32 + sub;
            float left = load_scale<LEFT_E8>(sa, int64_t(scale_a_row) * scale_stride + sk);

            uint32_t a[2][4];
            jf_ldmatrix_x4(addr_a ^ (sub * 32), a[0]);
            jf_ldmatrix_x4((addr_a ^ (sub * 32)) + 16 * BK, a[1]);
            #pragma unroll
            for (int p = 0; p < WN / 16; ++p) {
                int index = (p / 2) * scale_stride + sk;
                float scale = left * load_scale<RIGHT_E8>(sb, index);
                uint32_t b[4];
                // Publish before T's last B panel (first for the 32-column
                // warp) to keep read-only LDGs early and reuse the IMMA seed.
                if (p == (WN == 32 ? 0 : WN / 16 - 1)) publish_next();
                jf_ldmatrix_x4((addr_b ^ (sub * 32)) + p * 16 * BK, b);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        dot32<MAGIC_BIAS_MODE>(a[m], b, m, n, scale, acc[m][p * 2 + n],
                                               magic_lo, magic_hi);
                    }
                }
            }
        }
    }

    // Run only for a non-null bias, after the final dot and before narrowing.
    template<int OUT_MODE>
    __device__ __forceinline__ void add_bias(const void* bias, int col, int lane) {
        #pragma unroll
        for (int n = 0; n < WN / 8; ++n) {
            int c = col + n * 8 + (lane & 3) * 2;
            float b0 = load_bias<OUT_MODE>(bias, c);
            float b1 = load_bias<OUT_MODE>(bias, c + 1);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto* pair = acc[r / 2][n] + (r % 2) * 2;
                pair[0] += b0;
                pair[1] += b1;
            }
        }
    }

    template<int OUT_MODE>
    __device__ __forceinline__ void store(void* out, int row, int col, int M, int N, int lane) {
        static_assert(OUT_MODE >= 0 && OUT_MODE <= 2);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m = row + r * 8 + (lane >> 2);
            if (m >= M) continue;
            #pragma unroll
            for (int n = 0; n < WN / 8; ++n) {
                int c = col + n * 8 + (lane & 3) * 2;
                const float* pair = acc[r / 2][n] + (r % 2) * 2;
                float lo = pair[0], hi = pair[1];
                // N counts elements. Each row contains N/2 pairs at either width.
                int64_t index = int64_t(m) * (N / 2) + c / 2;
                if constexpr (OUT_MODE == 2) {
                    // Four adjacent lanes span one 32-byte sector when the
                    // output base is 32-byte aligned. float2 itself needs 8.
                    static_cast<float2*>(out)[index] = make_float2(lo, hi);
                } else {
                    static_cast<uint32_t*>(out)[index] =
                        OUT_MODE == 1 ? jf_pack_fp16x2(lo, hi) : jf_pack_bf16x2(lo, hi);
                }
            }
        }
    }
};

// Rank chunks reuse the INT8 stages. Pitch 24 rotates the 16-byte sectors
// across banks. Two 128 x 24 FP16 panels take 12 KiB including padding.
constexpr int TILE_R = 16;
constexpr int PITCH_R = TILE_R + 8;

__device__ __forceinline__ void load_panel(
    uint16_t* panel, const uint16_t* src, int start, int limit, int rank, int k
) {
    int col = threadIdx.x % TILE_R;
    #pragma unroll 1
    for (int r = threadIdx.x / TILE_R; r < 128; r += 256 / TILE_R) {
        uint16_t value = 0;
        if (start + r < limit && k + col < rank) {
            value = src[int64_t(start + r) * rank + k + col];
        }
        panel[r * PITCH_R + col] = value;
    }
}

__device__ __forceinline__ void apply_lora(
    WarpTile<64>& warp, int8_t* smem, const uint16_t* hidden, const uint16_t* up,
    Tile tile, int M, int N, int rank, int wm, int wn, int lane
) {
    auto h = reinterpret_cast<uint16_t*>(smem);
    auto w = h + 128 * PITCH_R;
    int offset = (lane & 15) * PITCH_R + (lane >> 4) * 8;
    uint32_t ha = __cvta_generic_to_shared(h + wm * 32 * PITCH_R + offset);
    uint32_t wa = __cvta_generic_to_shared(w + wn * 64 * PITCH_R + offset);
    #pragma unroll 1
    for (int k = 0; k < rank; k += TILE_R) {
        __syncthreads();
        load_panel(h, hidden, tile.m, M, rank, k);
        load_panel(w, up, tile.n, N, rank, k);
        __syncthreads();
        if (wm * 32 < tile.overlap_rows) continue;  // All warps rendezvous again next chunk.
        uint32_t a[2][4];
        jf_ldmatrix_x4(ha, a[0]);
        jf_ldmatrix_x4(ha + 16 * PITCH_R * 2, a[1]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t b[4];
            jf_ldmatrix_x4(wa + p * 16 * PITCH_R * 2, b);
            #pragma unroll
            for (int s = 0; s < 4; s += 2) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        jf_mma_f16_m16n8k8(a[m][s], a[m][s + 1], b[s + n], warp.acc[m][p * 2 + n]);
                    }
                }
            }
        }
    }
}

#ifndef JF_SM75_ONLY_WAVE2
// EXPERIMENTAL / UNVERIFIED ON SILICON
// Issue one K16 pass across all m/n pairs, then accumulate the second
// K16 in S32. Keep all 64 MMA ahead of the conversions in PTX. ptxas can
// interleave them in SASS to fit the 128-register budget.
__device__ __forceinline__ void update_burst(
    WarpTile<64>& warp, uint32_t addr_a, uint32_t addr_b, const void* sa, const void* sb, int stride, int k
) {
    int sk = k / 32;
    float left = load_scale<true>(sa, sk);
    float scales[2] = {left * load_scale<true>(sb, sk), left * load_scale<true>(sb, stride + sk)};
    uint32_t a[2][4], b[4][4];
    jf_ldmatrix_x4(addr_a, a[0]);
    jf_ldmatrix_x4(addr_a + 16 * 32, a[1]);
    #pragma unroll
    for (int p = 0; p < 4; ++p) jf_ldmatrix_x4(addr_b + p * 16 * 32, b[p]);
    int dots[4][8][2] = {};
    #pragma unroll
    for (int s = 0; s < 4; s += 2) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    jf_mma_s8_m8n8k16(a[r / 2][s + r % 2], b[p][s + n], dots[r][2 * p + n]);
                }
            }
        }
    }
    // Draining columns in reverse extends the initial IMMA burst on CUDA 12.8.
    #pragma unroll
    for (int n = 7; n >= 0; --n) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float& dst = warp.acc[r / 2][n][(r % 2) * 2 + j];
                dst = fmaf(float(dots[r][n][j]), scales[n / 4], dst);
            }
        }
    }
}

// U1 always starts a pair in stage 0. Read both following K32 tiles
// before computing, but publish each only after its old readers rendezvous.
__device__ __forceinline__ void update_pairs(
    WarpTile<64>& warp, int8_t* smem, const int8_t* a, const int8_t* b,
    uint32_t addr_a, uint32_t addr_b, const void* sa, const void* sb, int scale_a_row, int K_pad
) {
    using Buffer = Stage<128, 128, 32, 256>;
    // Broadcast from two lanes so ptxas keeps a register pair for IMMA.
    // A single source induces repeated copies in the second K32 on CUDA 12.8.
    const int source = threadIdx.x % 32 < 2 ? MAGIC : 0;
    const int seed_lo = __shfl_sync(0xffffffff, source, 0);
    const int seed_hi = __shfl_sync(0xffffffff, source, 1);
    #pragma unroll 1
    for (int k = 0; k < K_pad; k += 64) {
        Buffer odd, even;
        if (k < K_pad - 32) {
            odd.read<true>(a, b, K_pad, k + 32);
            if (k < K_pad - 64) even.read<true>(a, b, K_pad, k + 64);
        }
        __syncthreads();
        warp.update<true, true, 32, 1>(addr_a, addr_b, sa, sb, scale_a_row, K_pad / 32, k, [&] {
            if (k < K_pad - 32) odd.write(smem + Buffer::bytes);
        }, seed_lo, seed_hi);
        if (k < K_pad - 32) {
            __syncthreads();
            warp.update<true, true, 32, 1>(addr_a + Buffer::bytes, addr_b + Buffer::bytes,
                                            sa, sb, scale_a_row, K_pad / 32, k + 32, [&] {
                if (k < K_pad - 64) even.write(smem);
            }, seed_lo, seed_hi);
        }
    }
}
#endif

// Each warp uses 2 KiB for two 16x64 slabs or one 32x32 slab. XOR the
// vector column with row bits so the pair writers use distinct banks.
template<int WN>
__device__ __forceinline__ void store_coalesced(
    const WarpTile<WN>& warp, int8_t* smem, void* out, int row, int col, int M, int N, int lane
) {
    auto* vectors = reinterpret_cast<uint4*>(smem) + (threadIdx.x / 32) * 128;
    auto* pairs = reinterpret_cast<uint32_t*>(vectors);
    static_assert(WN == 32 || WN == 64);
    constexpr int cols = WN / 8;  // Vectors per row.
    constexpr int rows = 128 / cols;
    constexpr int strip = 32 / cols;
    constexpr int rotation = 8 / cols;
    int g = lane >> 2;
    #pragma unroll
    for (int start = 0; start < 32; start += rows) {
        if (start) __syncwarp();  // Retire all reads of the first slab.
        #pragma unroll
        for (int r = 0; r < rows; r += 8) {
            #pragma unroll
            for (int n = 0; n < cols; ++n) {
                const float* pair = warp.acc[(start + r) / 16][n] + ((r / 8) & 1) * 2;
                int v = (r + g) * cols + (n ^ (g / rotation));
                pairs[v * 4 + (lane & 3)] = jf_pack_fp16x2(pair[0], pair[1]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int r = q * strip + lane / cols;
            int dst_row = row + start + r;
            if (dst_row >= M) continue;
            int n = lane % cols;
            uint4 value = vectors[r * cols + (n ^ ((r & 7) / rotation))];
            uint64_t index = uint64_t(dst_row) * N + col + n * 8;
            if ((reinterpret_cast<uintptr_t>(out) & 15) == 0) {
                static_cast<uint4*>(out)[index / 8] = value;
            } else {
                // The original aligned ABI only guarantees pair alignment.
                auto* dst = static_cast<uint32_t*>(out) + index / 2;
                dst[0] = value.x;
                dst[1] = value.y;
                dst[2] = value.z;
                dst[3] = value.w;
            }
        }
    }
}

template<bool LEFT_E8, bool RIGHT_E8, bool OPTIONAL_BIAS, bool LORA, int OUT_MODE, int BM, int BN, int BK,
         int STAGES, int GROUP_M, bool PREFETCH_REG, int THREADS = 256,
         bool COALESCED = false, bool BURST = false, int MAGIC_BIAS_MODE = 0, int PREFETCH_STEPS = 0>
__device__ __forceinline__ void gemm(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const void* __restrict__ SA, const void* __restrict__ SB,
    const void* __restrict__ bias, void* __restrict__ out,
    int M, int N, int M_pad, int K_pad,
    const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ up, int rank
) {
    static_assert(BM == 128 && (BN == 128 || BN == 64) && (BK == 64 || BK == 32));
    static_assert((STAGES == 2 || (STAGES == 3 && PREFETCH_REG)) && GROUP_M > 0);
    static_assert(!COALESCED || (OUT_MODE == 1 && THREADS == 256));
    static_assert(PREFETCH_STEPS >= 0 && PREFETCH_STEPS <= 2);
    constexpr bool EARLY_LDG = PREFETCH_STEPS > 0;
    static_assert(!BURST || (COALESCED && LEFT_E8 && RIGHT_E8 && BK == 32));
    static_assert(!BURST || MAGIC_BIAS_MODE == 0);
    static_assert(THREADS == 256 || (THREADS == 128 && BN == 64));
    static_assert(!LORA || (OUT_MODE == 1 && BN == 128));
    constexpr int warp_cols = THREADS / 128;
    constexpr int WN = BN / warp_cols;
    using Buffer = Stage<BM, BN, BK, THREADS>;
    static_assert(STAGES * Buffer::bytes <= 32768);
    static_assert(!COALESCED || 8 * 2048 <= STAGES * Buffer::bytes);
    static_assert(!LORA || (BM + BN) * PITCH_R * 2 <= STAGES * Buffer::bytes);
    extern __shared__ __align__(128) int8_t jf_sm75_smem[];
    int lane = threadIdx.x & 31;
    int wm = (threadIdx.x / 32) / warp_cols;
    int wn = (threadIdx.x / 32) % warp_cols;
    Tile tile = schedule<BM, BN, GROUP_M>(M_pad, N);
    const int8_t* a = A + int64_t(tile.m) * K_pad;
    const int8_t* b = B + int64_t(tile.n) * K_pad;
    int stride = K_pad / 32;
    // Keep the left row as an integer on T and LoRA to limit register pressure.
    int scale_a_row = tile.m / 32 + wm;
    const void* sa = SA;
#ifndef JF_SM75_ONLY_WAVE2
    // Hoist SA for U2 to keep both prefetches ahead of IMMA.
    if constexpr (BURST || (EARLY_LDG && MAGIC_BIAS_MODE == 5)) {
        sa = scale_row<LEFT_E8>(SA, scale_a_row, stride);
        scale_a_row = 0;
    }
#endif
    auto sb = scale_row<RIGHT_E8>(SB, (tile.n + wn * WN) / 32, stride);
    uint32_t base = __cvta_generic_to_shared(jf_sm75_smem);
    uint32_t addr_a = fragment_base<BK>(base, wm * 32, lane);
    uint32_t addr_b = fragment_base<BK>(base + BM * BK, wn * WN, lane);
    WarpTile<WN> warp = {};
    Buffer buffer;
    int stage = 0;
    constexpr int ahead = (STAGES - 1) * BK;
    int write_stage = (STAGES - 1) * Buffer::bytes;
    if constexpr (PREFETCH_REG) {
        #pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
            if (i * BK < K_pad) {
                buffer.template read<EARLY_LDG>(a, b, K_pad, i * BK);
                buffer.write(jf_sm75_smem + i * Buffer::bytes);
            }
        }
    }
#ifndef JF_SM75_ONLY_WAVE2
    if constexpr (PREFETCH_STEPS == 2) {
        static_assert(LEFT_E8 && RIGHT_E8 && BK == 32 && BN == 128 && STAGES == 2 &&
                      PREFETCH_REG && MAGIC_BIAS_MODE == 1);
        update_pairs(warp, jf_sm75_smem, a, b, addr_a, addr_b, sa, sb, scale_a_row, K_pad);
    } else
#endif
    #pragma unroll 1
    for (int k = 0; k < K_pad; k += BK) {
        Buffer next;
        if constexpr (EARLY_LDG) {
            static_assert(PREFETCH_REG && STAGES == 2 && BK == 32 && !BURST);
            if (k < K_pad - ahead) next.template read<true>(a, b, K_pad, k + ahead);
            __syncthreads();
        } else if constexpr (PREFETCH_REG) {
            // Publish the current stage and retire the previous one at the
            // same barrier. F/O hold k+2 in registers while k+1 is staged.
            __syncthreads();
            if (k < K_pad - ahead) buffer.read(a, b, K_pad, k + ahead);
        } else {
            buffer.read(a, b, K_pad, k);
            buffer.write(jf_sm75_smem + stage);
            __syncthreads();
        }
#ifndef JF_SM75_ONLY_WAVE2
        if constexpr (BURST) {
            update_burst(warp, addr_a + stage, addr_b + stage, sa, sb, stride, k);
        } else
#endif
        {
            auto publish_next = [&] {
                if constexpr (EARLY_LDG) {
                    // The CTA barrier retired all reads of this alternate stage.
                    if (k < K_pad - ahead) next.write(jf_sm75_smem + (stage ^ Buffer::bytes));
                }
            };
            warp.template update<LEFT_E8, RIGHT_E8, BK, MAGIC_BIAS_MODE>(
                addr_a + stage, addr_b + stage, sa, sb, scale_a_row, stride, k, publish_next);
        }
        if constexpr (PREFETCH_REG) {
            if constexpr (!EARLY_LDG) {
                if (k < K_pad - ahead) buffer.write(jf_sm75_smem + write_stage);
                write_stage = stage;
            }
        } else {
            __syncthreads();
        }
        if constexpr (STAGES == 2) stage ^= Buffer::bytes;
        else stage = stage == 2 * Buffer::bytes ? 0 : stage + Buffer::bytes;
    }
    if constexpr (LORA) {
        apply_lora(warp, jf_sm75_smem, hidden, up, tile, M, N, rank, wm, wn, lane);
    }
    if constexpr (COALESCED) {
        __syncthreads();  // All warps must retire GEMM/LoRA reads before scratch reuse.
    }
    if (wm * 32 < tile.overlap_rows) return;
    int row = tile.m + wm * 32;
    int col = tile.n + wn * WN;
    if (OPTIONAL_BIAS && bias) warp.template add_bias<OUT_MODE>(bias, col, lane);
    if constexpr (COALESCED) {
        store_coalesced(warp, jf_sm75_smem, out, row, col, M, N, lane);
    } else {
        warp.template store<OUT_MODE>(out, row, col, M, N, lane);
    }
}

// FnId 8..15 use a full grid, with no split launch or sliding tail.
namespace burst {
constexpr int stage_bytes = Stage<128, 128, 32, 256>::bytes;

// Host checks Mp*Kp, N*Kp and M*N <= INT_MAX. Kp >= 32 bounds each
// tile axis by 2^19. ceil(Mp/128) == ceil(M/128), so the grid has
// < 2^17 + 2^19 CTAs. Both pid/8 and inner (< 8*cols) fit 23 bits.
// The quotient is <= 2^19: even a 2-ulp divide error is < 0.5.
// Round to floor or ceil, then correct an overshoot without I2F.RP.
__device__ __forceinline__ unsigned grid_div(unsigned x, unsigned y) {
    float a = __uint_as_float(0x4b000000u + x) - 8388608.f;
    float b = __uint_as_float(0x4b000000u + y) - 8388608.f;
    unsigned q = __float2uint_rn(__fdividef(a, b));
    return q - (q * y > x);
}

__device__ __forceinline__ int2 origin(unsigned pid, int mp, int n) {
    unsigned cols = n / 128;
    unsigned group = grid_div(pid / 8, cols);
    unsigned rows = min(8u, (mp + 127) / 128 - group * 8);
    unsigned inner = pid - group * 8 * cols;
    unsigned column = grid_div(inner, rows);
    unsigned row = group * 8 + inner - column * rows;
    if (group & 1) column = cols - 1 - column;
    return make_int2(row * 128, column * 128);
}

// Eight consecutive lanes load a full K128 row. Rotate the row on
// alternate batches to avoid keeping eight addresses live across the loop.
__device__ __forceinline__ void load_batch(
    int8_t* smem, const int8_t* a, const int8_t* b, int2 tile, int mp, int kp, int k
) {
    uint4 data[8];
    int base_row = (threadIdx.x ^ (k & 128)) / 8;
    int c = (threadIdx.x % 8) * 16;
    int col = min(k + c, kp - 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = i * 32 + base_row;
        const int8_t* src = i < 4 ? a : b;
        int row = i < 4 ? min(tile.x + r, mp - 1) : tile.y + r - 128;
        data[i] = __ldg(reinterpret_cast<const uint4*>(src + int64_t(row) * kp + col));
    }
    // Scatter into four K32 stages. The same XOR selects each LDSM sector.
    int sub = (c / 32) * 32;
    int offset = (sub / 32) * stage_bytes + (sector<32>(base_row, c % 32) ^ sub);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<uint4*>(smem + i * 1024 + offset) = data[i];
    }
}

struct Warp : WarpTile<64> {
    // Eight independent m8n8 dots per panel, both K16 passes issued
    // before the reverse drain. Do not elide zero * NaN in the FFMA.
    __device__ __forceinline__ void burst(
        const uint32_t (&fixed)[2][4], const uint32_t (&panel)[4], int p, float scale
    ) {
        int dots[4][2][2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                dots[r][j][0] = dots[r][j][1] = jf_sm75::MAGIC;
                jf_mma_s8_m8n8k16(fixed[r / 2][r % 2], panel[j], dots[r][j]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                jf_mma_s8_m8n8k16(fixed[r / 2][2 + r % 2], panel[j + 2], dots[r][j]);
            }
        }
        #pragma unroll
        for (int r = 3; r >= 0; --r) {
            #pragma unroll
            for (int j = 1; j >= 0; --j) {
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float x = __int_as_float(dots[r][j][t]) - 12582912.f;
                    float& dst = acc[r / 2][2 * p + j][2 * (r % 2) + t];
                    dst = fmaf(x, scale, dst);
                }
            }
        }
    }

    template<bool LEFT_E8, bool RIGHT_E8>
    __device__ __forceinline__ void update(
        uint32_t ha, uint32_t hb, const void* sa, const void* sb,
        int stride, int k, int sub, int ra, int rb
    ) {
        int sk = (k + sub) / 32;
        int offset = (sub / 32) * stage_bytes;
        uint32_t fixed[2][4];
        jf_ldmatrix_x4((ha ^ sub) + offset, fixed[0]);
        jf_ldmatrix_x4((ha ^ sub) + offset + 512, fixed[1]);
        float left = load_scale<LEFT_E8>(sa, ra + sk);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float scale = left * load_scale<RIGHT_E8>(sb, rb + sk + (p / 2) * stride);
            uint32_t panel[4];
            jf_ldmatrix_x4((hb ^ sub) + offset + p * 512, panel);
            burst(fixed, panel, p, scale);
        }
    }
};

template<bool LEFT_E8, bool RIGHT_E8, int OUT_MODE>
__device__ __forceinline__ void gemm(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b,
    const void* __restrict__ sa, const void* __restrict__ sb,
    const void* bias, void* out, int m, int n, int mp, int kp
) {
    static_assert(OUT_MODE == 1 || OUT_MODE == 2);
    extern __shared__ __align__(128) int8_t jf_sm75_smem[];
    int lane = threadIdx.x & 31;
    int wm = threadIdx.x / 64, wn = threadIdx.x / 32 % 2;
    int2 tile = origin(blockIdx.x, mp, n);
    int row = tile.x + wm * 32, col = tile.y + wn * 64;
    int stride = kp / 32;
    // Scale indices fit in 21 bits under the packed operand limits.
    int ra = (min(row, mp - 1) / 32) * stride;
    int rb = (col / 32) * stride;
    uint32_t base = __cvta_generic_to_shared(jf_sm75_smem);
    uint32_t ha = fragment_base<32>(base, wm * 32, lane);
    uint32_t hb = fragment_base<32>(base + 4096, wn * 64, lane);
    Warp warp = {};
    #pragma unroll 1
    for (int k = 0; k < kp; k += 128) {
        if (k) __syncthreads();
        load_batch(jf_sm75_smem, a, b, tile, mp, kp, k);
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 128; sub += 32) {
            if (k + sub < kp) warp.update<LEFT_E8, RIGHT_E8>(ha, hb, sa, sb, stride, k, sub, ra, rb);
        }
    }
    if constexpr (OUT_MODE == 2) {
        // Recompute float2 store coordinates instead of keeping them live
        // across the unrolled loop at the two-CTA register limit.
        unsigned t;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
        lane = t & 31;
        row = tile.x + t / 64 * 32;
        col = tile.y + t / 32 % 2 * 64;
    }
    if (bias) warp.add_bias<OUT_MODE>(bias, col, lane);
    if constexpr (OUT_MODE == 1) {
        __syncthreads();  // Retire the last LDSM before reusing warp scratch.
        store_coalesced(warp, jf_sm75_smem, out, row, col, m, n, lane);
    } else {
        warp.store<2>(out, row, col, m, n, lane);
    }
}
}  // namespace burst

}  // namespace jf_sm75

// Launch with NAME_smem_bytes of dynamic shared memory. Keep the full
// jf_aligned kernel parameter list for all entries.
#define JF_SM75_KERNEL(NAME, THREADS) \
extern "C" __global__ __launch_bounds__(THREADS, 2) void NAME( \
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* bias, void* out, \
    int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, \
    const uint16_t* hidden, const uint16_t* up, int rank)

#define JF_SM75_ENTRY(...) JF_SM75_ENTRY_IMPL(__VA_ARGS__, false, false, 0, 0)
#define JF_SM75_ENTRY_IMPL(NAME, LEFT_E8, RIGHT_E8, BIAS, LORA, OUT_MODE, BM, BN, BK, STAGES, GROUP_M, PREFETCH_REG, THREADS, COALESCED, BURST, MAGIC_BIAS_MODE, PREFETCH_STEPS) \
inline constexpr int NAME##_threads = THREADS; \
inline constexpr int NAME##_smem_bytes = jf_sm75::Stage<BM, BN, BK, THREADS>::bytes * (STAGES); \
JF_SM75_KERNEL(NAME, THREADS) { \
    jf_sm75::gemm<LEFT_E8, RIGHT_E8, BIAS, LORA, OUT_MODE, BM, BN, BK, STAGES, GROUP_M, PREFETCH_REG, THREADS, COALESCED, BURST, MAGIC_BIAS_MODE, PREFETCH_STEPS>( \
        A, B, SA, SB, bias, out, M, N, Mp, Kp, hidden, up, rank); \
}

#ifndef JF_SM75_ONLY_WAVE2
JF_SM75_ENTRY(jf_sm75_e8_bf16,      true,  true, false, false, 0, 128, 128, 64, 2, 8, false, 256)
JF_SM75_ENTRY(jf_sm75_fp_bf16,      false, true, false, false, 0, 128, 128, 64, 2, 8, false, 256)
JF_SM75_ENTRY(jf_sm75_e8_fp16,      true,  true, false, false, 1, 128, 128, 64, 2, 8, false, 256)
JF_SM75_ENTRY(jf_sm75_e8_fp16_lora, true,  true, false, true,  1, 128, 128, 64, 2, 8, false, 256)
JF_SM75_ENTRY(jf_sm75_e8_bf16_tail, true,  true, false, false, 0, 128, 64,  64, 2, 8, false, 256)
JF_SM75_ENTRY(jf_sm75_e8_fp16_tail, true,  true, false, false, 1, 128, 64,  64, 2, 8, false, 256)
#endif

// FnId 8..15 in dispatch order. Bit 0 selects FP32 SA, bit 1 FP32 SB,
// and bit 2 FP32 output. All eight entries accept optional bias.
#define JF_SM75_WAVE2(NAME, LEFT_E8, RIGHT_E8, OUT_MODE) \
inline constexpr int NAME##_threads = 256; \
inline constexpr int NAME##_smem_bytes = 4 * jf_sm75::burst::stage_bytes; \
JF_SM75_KERNEL(NAME, NAME##_threads) { \
    jf_sm75::burst::gemm<LEFT_E8, RIGHT_E8, OUT_MODE>(A, B, SA, SB, bias, out, M, N, Mp, Kp); \
}
JF_SM75_WAVE2(jf_sm75_e8_e8_fp16, true,  true,  1)
JF_SM75_WAVE2(jf_sm75_fp_e8_fp16, false, true,  1)
JF_SM75_WAVE2(jf_sm75_e8_fp_fp16, true,  false, 1)
JF_SM75_WAVE2(jf_sm75_fp_fp_fp16, false, false, 1)
JF_SM75_WAVE2(jf_sm75_e8_e8_fp32, true,  true,  2)
JF_SM75_WAVE2(jf_sm75_fp_e8_fp32, false, true,  2)
JF_SM75_WAVE2(jf_sm75_e8_fp_fp32, true,  false, 2)
JF_SM75_WAVE2(jf_sm75_fp_fp_fp32, false, false, 2)
#undef JF_SM75_WAVE2

#ifndef JF_SM75_ONLY_WAVE2
// EXPERIMENTAL / UNVERIFIED ON SILICON
// A/D compare one-barrier prefetch vs two-barrier staging at equal GROUP_M.
// B halves tail threads for wave balance. C needs <= 80 regs/thread for
// three 256-thread CTAs/SM at 256-register allocation granularity per warp.
JF_SM75_ENTRY(jf_sm75_candidate_a, true, true, false, false, 0, 128, 128, 64, 2, 4, true,  256)
JF_SM75_ENTRY(jf_sm75_candidate_b, true, true, false, false, 0, 128, 64,  64, 2, 8, false, 128)
JF_SM75_ENTRY(jf_sm75_candidate_c, true, true, false, false, 0, 128, 128, 32, 2, 8, false, 256)
JF_SM75_ENTRY(jf_sm75_candidate_d, true, true, false, false, 0, 128, 128, 64, 2, 4, false, 256)

// EXPERIMENTAL / UNVERIFIED ON SILICON
// Wave 4: E8/E8 -> FP16, no bias. The vector store path prefers 16-byte aligned output.
#define JF_SM75_WAVE4_MODE(NAME, STAGES, COALESCED, BURST, LORA, MODE) \
    JF_SM75_ENTRY_IMPL(NAME, true, true, false, LORA, 1, 128, 128, 32, STAGES, 8, true, 256, COALESCED, BURST, MODE, 0)
#define JF_SM75_WAVE4(...) JF_SM75_WAVE4_MODE(__VA_ARGS__, 0)
JF_SM75_WAVE4(jf_sm75_candidate_e, 2, false, false, false)
JF_SM75_WAVE4(jf_sm75_candidate_f, 3, false, false, false)
JF_SM75_WAVE4(jf_sm75_candidate_g, 2, true,  false, false)
JF_SM75_WAVE4(jf_sm75_candidate_h, 2, true,  true,  false)
JF_SM75_WAVE4(jf_sm75_candidate_i, 2, true,  false, true)
#undef JF_SM75_WAVE4

// EXPERIMENTAL / UNVERIFIED ON SILICON
// J/K compare conversion ratios against E. M/N/O match G/I/F respectively.
JF_SM75_WAVE4_MODE(jf_sm75_candidate_j, 2, false, false, false, 1)
JF_SM75_WAVE4_MODE(jf_sm75_candidate_k, 2, false, false, false, 2)
JF_SM75_WAVE4_MODE(jf_sm75_candidate_m, 2, true,  false, false, 1)
JF_SM75_WAVE4_MODE(jf_sm75_candidate_n, 2, true,  false, true,  2)
JF_SM75_WAVE4_MODE(jf_sm75_candidate_o, 3, false, false, false, 2)
#undef JF_SM75_WAVE4_MODE

// Wave 5: vary one parameter of M at a time. Q reuses the TILE_R=16 epilogue.
#define JF_SM75_PREFETCH(NAME, MODE, GROUP_M, LORA, PREFETCH_STEPS) \
    JF_SM75_ENTRY_IMPL(NAME, true, true, false, LORA, 1, 128, 128, 32, 2, GROUP_M, true, 256, true, false, MODE, PREFETCH_STEPS)
JF_SM75_PREFETCH(jf_sm75_candidate_p375, 3,  8, false, 0)
JF_SM75_PREFETCH(jf_sm75_candidate_p625, 4,  8, false, 0)
JF_SM75_PREFETCH(jf_sm75_candidate_p750, 5,  8, false, 0)
JF_SM75_PREFETCH(jf_sm75_candidate_q,    1,  8, true,  0)
JF_SM75_PREFETCH(jf_sm75_candidate_r,    1, 12, false, 0)
JF_SM75_PREFETCH(jf_sm75_candidate_s,    1, 16, false, 0)
JF_SM75_PREFETCH(jf_sm75_candidate_t,    1,  8, false, 1)

// Wave 6: K64 pairs, 75% conversion, fused TILE_R=16 LoRA, and split N tail.
JF_SM75_PREFETCH(jf_sm75_candidate_u1,   1,  8, false, 2)
JF_SM75_PREFETCH(jf_sm75_candidate_u2,   5,  8, false, 1)
JF_SM75_PREFETCH(jf_sm75_candidate_u3,   1,  8, true,  1)
#undef JF_SM75_PREFETCH
JF_SM75_ENTRY_IMPL(jf_sm75_candidate_u4, true, true, false, false, 1, 128, 64, 32, 2, 8, true, 256,
                   true, false, 1, 1)
#endif
#undef JF_SM75_ENTRY_IMPL
#undef JF_SM75_ENTRY
#undef JF_SM75_KERNEL
#endif
