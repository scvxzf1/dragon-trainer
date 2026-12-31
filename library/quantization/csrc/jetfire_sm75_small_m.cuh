#pragma once

#include <stdint.h>

#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)
#include "jetfire_arch_traits.cuh"
#endif

// Standalone SM75 E8/E8 candidates. Launch a full 1D grid per entry, with
// NAME_threads and NAME_smem_bytes of dynamic shared memory. jf_aligned ABI:
// A[Mp,Kp], B[Np,Kp] are 16-byte aligned, zero-padded s8. SA[Mt,Kt] and
// SB[Nt,Kt] are row-major E8M0, one byte per 32x32 block. Mp >= 64,
// Mp and Kp multiples of 32, Np a multiple of BN. Pass logical M,N,K,
// optional bias[N] in the output dtype, pair-aligned out[M,Np] (crop to N).
// Same signed element limits as the host GEMM. No fused LoRA.
namespace jf_sm75_small_m {
constexpr int BM = 64, BK = 32, STAGES = 2, GROUP_M = 8;

#ifdef __CUDACC__
#define JF_SMALL_HD __host__ __device__
#else
#define JF_SMALL_HD
#endif

struct Tile {
    int m, n, overlap;
};

JF_SMALL_HD constexpr int grid_rows(int mp) {
    return mp / BM + int(mp % BM != 0);
}

template<int BN>
JF_SMALL_HD constexpr int grid_size(int mp, int np) {
    return grid_rows(mp) * (np / BN);
}

template<int BN>
JF_SMALL_HD constexpr bool valid_shape(int m, int n, int k, int mp, int np, int kp) {
    return m > 0 && m <= mp && mp >= BM && mp % 32 == 0 &&
           n > 0 && n <= np && np % BN == 0 && k > 0 && k <= kp && kp % BK == 0 &&
           int64_t(mp) * kp <= INT32_MAX && int64_t(np) * kp <= INT32_MAX &&
           int64_t(m) * np <= INT32_MAX;
}

// Serpentine G8. The final tile may slide back by 32 rows. Suppress its
// overlapping warps only after all cooperative reads and barriers finish.
template<int BN>
JF_SMALL_HD constexpr Tile schedule(int pid, int mp, int np) {
    int columns = np / BN;
    int group = pid / (GROUP_M * columns);
    int remaining = grid_rows(mp) - group * GROUP_M;
    int rows = remaining < GROUP_M ? remaining : GROUP_M;
    int inner = pid - group * GROUP_M * columns;
    int first = (group * GROUP_M + inner % rows) * BM;
    int m = first < mp - BM ? first : mp - BM;
    int column = inner / rows;
    if (group & 1) column = columns - 1 - column;
    return {m, column * BN, first - m};
}

JF_SMALL_HD constexpr int sector(int row, int k) {
    return (row * BK + k) ^ ((row & 7) << 4);
}

// WN 32 or 64. Use 16 FP16 rows or 8 FP32 rows per warp-local slab.
// This also fits eight 32-column warps in the retired 12 KiB stages.
template<int WN, bool FP32>
struct Slab {
    static constexpr int pairs = FP32 ? 2 : 4;  // Output pairs per uint4.
    static constexpr int cols = WN / (2 * pairs);
    static constexpr int rows = FP32 ? 8 : 16;
    static constexpr int vectors = cols * rows;

    JF_SMALL_HD static constexpr int vector_index(int row, int col) {
        return row * cols + (col ^ ((row & 7) * cols / 8 % 8));
    }

    JF_SMALL_HD static constexpr int pair_index(int row, int n, int t) {
        return vector_index(row, (4 * n + t) / pairs) * pairs + t % pairs;
    }
};
#undef JF_SMALL_HD

#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)
template<int BN, int Threads>
struct Stage {
    static_assert((BN == 64 || BN == 128) && (Threads == 128 || (BN == 128 && Threads == 256)));
    static constexpr int bytes = (BM + BN) * BK;
    static constexpr int rounds = BN * 2 / Threads;
    uint4 a, b[rounds];

    // The host bounds both padded code arrays to INT_MAX elements.
    // Keep offsets in 32 bits so the eight-warp control fits 80 registers.
    __device__ __forceinline__ void read(const int8_t* A, const int8_t* B, int kp, int k) {
        int i = int(threadIdx.x / 2) * kp + k + (threadIdx.x & 1) * 16;
        if (Threads == 128 || threadIdx.x < 2 * BM) a = __ldg(reinterpret_cast<const uint4*>(A + i));
        #pragma unroll
        for (int r = 0; r < rounds; ++r) {
            b[r] = __ldg(reinterpret_cast<const uint4*>(B + i + (r * Threads / 2) * kp));
        }
    }

    __device__ __forceinline__ void write(int8_t* dst) const {
        int offset = sector(threadIdx.x / 2, (threadIdx.x & 1) * 16);
        if (Threads == 128 || threadIdx.x < 2 * BM) *reinterpret_cast<uint4*>(dst + offset) = a;
        #pragma unroll
        for (int r = 0; r < rounds; ++r) {
            *reinterpret_cast<uint4*>(dst + BM * BK + r * Threads * 16 + offset) = b[r];
        }
    }
};

// Each warp owns 32 x WN. The two K16 halves share a K32 scale.
// Bias one of each two m8 fragments. |dot32| <= 2^19 so FP32 spacing
// around the seed is exactly 1, including the entire signed dot range.
__device__ __forceinline__ void dot32(
    const uint32_t (&a)[4], const uint32_t (&b)[4], int n, float scale, float (&acc)[4]
) {
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int seed = m == 0 ? 0x4b400000 : 0;
        int d[2] = {seed, seed};
        jf_mma_s8_m8n8k16(a[m], b[n], d);
        jf_mma_s8_m8n8k16(a[m + 2], b[n + 2], d);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x = m == 0 ? __int_as_float(d[j]) - 12582912.0f : float(d[j]);
            // P0: even a zero dot must consume NaN scales.
            acc[2 * m + j] = fmaf(x, scale, acc[2 * m + j]);
        }
    }
}

template<int WN>
struct Warp {
    float acc[2][WN / 8][4];

    template<int BN, int Threads>
    __device__ __forceinline__ void mainloop(
        int8_t* smem, const int8_t* A, const int8_t* B, const uint8_t* SA, const uint8_t* SB,
        int kp, Tile tile, int wm, int wn, int lane
    ) {
        using Buffer = Stage<BN, Threads>;
        A += tile.m * kp;
        B += tile.n * kp;
        int stride = kp / BK;
        SA += (tile.m / 32 + wm) * stride;
        SB += ((tile.n + wn * WN) / 32) * stride;
        uint32_t base = __cvta_generic_to_shared(smem);
        uint32_t ha = base + sector(wm * 32 + (lane & 15), lane & 16);
        uint32_t hb = base + BM * BK + sector(wn * WN + (lane & 15), lane & 16);
        Buffer first;
        first.read(A, B, kp, 0);
        first.write(smem);
        int stage = 0;
        #pragma unroll 1
        for (int k = 0; k < kp; k += BK) {
            Buffer next;
            if (k < kp - BK) next.read(A, B, kp, k + BK);
            __syncthreads();  // Publish current and retire alternate stage.
            float left = jf_decode_e8m0(SA[k / BK]);
            uint32_t a[2][4];
            jf_ldmatrix_x4(ha + stage, a[0]);
            jf_ldmatrix_x4(ha + stage + 16 * BK, a[1]);
            #pragma unroll
            for (int p = 0; p < WN / 16; ++p) {
                float scale = left * jf_decode_e8m0(SB[(p / 2) * stride + k / BK]);
                if (p == (WN == 32 ? 0 : 3) && k < kp - BK) next.write(smem + (stage ^ Buffer::bytes));
                uint32_t b[4];
                jf_ldmatrix_x4(hb + stage + p * 16 * BK, b);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        dot32(a[m], b, n, scale, acc[m][2 * p + n]);
                    }
                }
            }
            stage ^= Buffer::bytes;
        }
    }

    template<bool FP32>
    __device__ __forceinline__ void add_bias(const void* bias, int col, int N, int lane) {
        #pragma unroll
        for (int n = 0; n < WN / 8; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int c = col + n * 8 + (lane & 3) * 2 + j;
                float value = 0;
                if (c < N) {
                    if constexpr (FP32) value = static_cast<const float*>(bias)[c];
                    else value = jf_fp16_to_float(static_cast<const uint16_t*>(bias)[c]);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[r / 2][n][(r & 1) * 2 + j] += value;
            }
        }
    }

    template<bool FP32>
    __device__ __forceinline__ void store(
        int8_t* smem, void* out, int row, int col, int M, int np, int lane
    ) const {
        using S = Slab<WN, FP32>;
        auto* vectors = reinterpret_cast<uint4*>(smem) + (threadIdx.x / 32) * S::vectors;
        #pragma unroll
        for (int start = 0; start < 32; start += S::rows) {
            if (start) __syncwarp();
            #pragma unroll
            for (int r = 0; r < S::rows; r += 8) {
                #pragma unroll
                for (int n = 0; n < WN / 8; ++n) {
                    auto* pair = acc[(start + r) / 16][n] + (((start + r) / 8) & 1) * 2;
                    int i = S::pair_index(r + lane / 4, n, lane & 3);
                    if constexpr (FP32) reinterpret_cast<float2*>(vectors)[i] = make_float2(pair[0], pair[1]);
                    else reinterpret_cast<uint32_t*>(vectors)[i] = jf_pack_fp16x2(pair[0], pair[1]);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int q = 0; q < S::vectors / 32; ++q) {
                int r = q * (32 / S::cols) + lane / S::cols;
                int m = row + start + r;
                if (m >= M) continue;
                int n = lane % S::cols;
                uint4 value = vectors[S::vector_index(r, n)];
                uint64_t index = (uint64_t(m) * np + col) / (2 * S::pairs) + n;
                if ((uintptr_t(out) & 15) == 0) {
                    static_cast<uint4*>(out)[index] = value;
                } else {
                    auto* dst = static_cast<uint32_t*>(out) + 4 * index;
                    dst[0] = value.x;
                    dst[1] = value.y;
                    dst[2] = value.z;
                    dst[3] = value.w;
                }
            }
        }
    }
};

template<int BN, int Threads, bool FP32>
__device__ __forceinline__ void gemm(
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* bias, void* out,
    int M, int N, int K, int Mp, int Np, int Kp
) {
    constexpr int warp_cols = Threads / 64;
    constexpr int WN = BN / warp_cols;
    constexpr int bytes = STAGES * Stage<BN, Threads>::bytes;
    static_assert(STAGES == 2 && bytes <= 16384);
    static_assert(Threads / 32 * Slab<WN, FP32>::vectors * sizeof(uint4) <= bytes);
    if (blockDim.x != Threads || !valid_shape<BN>(M, N, K, Mp, Np, Kp) ||
        blockIdx.x >= grid_size<BN>(Mp, Np)) return;
    extern __shared__ __align__(128) int8_t scratch[];
    Tile tile = schedule<BN>(blockIdx.x, Mp, Np);
    int lane = threadIdx.x & 31;
    int wm = threadIdx.x / 32 / warp_cols, wn = threadIdx.x / 32 % warp_cols;
    Warp<WN> warp = {};
    warp.template mainloop<BN, Threads>(
        scratch, A, B, static_cast<const uint8_t*>(SA), static_cast<const uint8_t*>(SB),
        Kp, tile, wm, wn, lane);
    __syncthreads();  // All K32 reads must finish before scratch reuse.
    if (wm * 32 < tile.overlap) return;
    int col = tile.n + wn * WN;
    if (bias) warp.template add_bias<FP32>(bias, col, N, lane);
    warp.template store<FP32>(scratch, out, tile.m + wm * 32, col, M, Np, lane);
}
#endif
}  // namespace jf_sm75_small_m

#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)
#define JF_SMALL_ENTRY(NAME, BN, THREADS, MIN_CTA, FP32) \
inline constexpr int NAME##_threads = THREADS; \
inline constexpr int NAME##_smem_bytes = jf_sm75_small_m::STAGES * jf_sm75_small_m::Stage<BN, THREADS>::bytes; \
extern "C" __global__ __launch_bounds__(THREADS, MIN_CTA) void NAME( \
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* bias, void* out, \
    int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, \
    const uint16_t* hidden, const uint16_t* up, int rank) { \
    jf_sm75_small_m::gemm<BN, THREADS, FP32>(A, B, SA, SB, bias, out, M, N, K, Mp, Np, Kp); \
}

JF_SMALL_ENTRY(jf_sm75_bm64_n128_fp16, 128, 128, 4, false)
JF_SMALL_ENTRY(jf_sm75_bm64_n128_fp32, 128, 128, 4, true)
JF_SMALL_ENTRY(jf_sm75_bm64_n64_fp16,   64, 128, 6, false)
JF_SMALL_ENTRY(jf_sm75_bm64_n64_fp32,   64, 128, 6, true)

#ifdef JF_SM75_SMALL_M_COMPARE
JF_SMALL_ENTRY(jf_sm75_bm64_n128_fp16_t256, 128, 256, 3, false)
JF_SMALL_ENTRY(jf_sm75_bm64_n128_fp32_t256, 128, 256, 3, true)
#endif
#undef JF_SMALL_ENTRY
#endif
