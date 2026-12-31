#pragma once

#include <stdint.h>

#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)
#include "jetfire_arch_traits.cuh"
#endif

// SM75 only. The host can include this file without CUDA headers. Match the
// 18 jf_aligned arguments, with logical M,N,K and zero-padded Mp,Np,Kp.
// A[Mp,Kp] and B[Np,Kp] are 16-byte aligned s8. SA[Mt,Kt], SB[Nt,Kt]
// are row-major, one scale per 32x32 block. Mp >= 128, Mp and Kp are
// multiples of 32, Np is a multiple of 128. Use the host GEMM size limits.
// hidden[M,rank] and up[N,rank] are contiguous FP16 (scale folded in).
// bias[N] is nullable and matches pair-aligned out[M,Np]. Crop to M x N
// on host. Pass logical_N in argument 8 even after padding the codes.
// For BF16 requests use FP32 bias/output then convert once on the host.
// Never reinterpret BF16 data as FP16. Keep unsupported ranks on fallback.
namespace jf_sm75_lora {
inline constexpr int threads = 256;
inline constexpr int stage_bytes = (128 + 128) * 32;
inline constexpr int smem_bytes = 4 * stage_bytes;
inline constexpr int rank_tile = 16;
inline constexpr int pitch = rank_tile + 8;
static_assert(2 * 128 * pitch * sizeof(uint16_t) <= smem_bytes);
static_assert(threads / 32 * 2048 <= smem_bytes);

#ifdef __CUDACC__
#define JF_LORA_HD __host__ __device__
#else
#define JF_LORA_HD
#endif

JF_LORA_HD constexpr int grid_rows(int mp) {
    return mp / 128 + int(mp % 128 != 0);
}

JF_LORA_HD constexpr int grid_size(int mp, int np) {
    return grid_rows(mp) * (np / 128);
}

// Match the G8 serpentine GEMM order. The last CTA slides back into Mp.
// A warp owns a multiple of 32 rows, so overlap suppression is warp-uniform.
struct Tile {
    int m, n, overlap;
};

// Same exact quotient as jf_sm75::burst::grid_div under the host's packed
// size limits (inputs fit 23 bits, quotient <= 2^19). Avoid I2F.RP on SM75.
JF_LORA_HD constexpr unsigned grid_div(unsigned x, unsigned y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    float a = __uint_as_float(0x4b000000u + x) - 8388608.f;
    float b = __uint_as_float(0x4b000000u + y) - 8388608.f;
    unsigned q = __float2uint_rn(__fdividef(a, b));
    return q - (q * y > x);
#else
    return x / y;
#endif
}

JF_LORA_HD constexpr Tile schedule(int pid, int mp, int np) {
    int columns = np / 128;
    int group = grid_div(pid / 8, columns);
    int remaining = grid_rows(mp) - group * 8;
    int rows = remaining < 8 ? remaining : 8;
    int inner = pid - group * 8 * columns;
    int column = grid_div(inner, rows);
    int first = (group * 8 + inner - column * rows) * 128;
    int m = first < mp - 128 ? first : mp - 128;
    if (group & 1) column = columns - 1 - column;
    return {m, column * 128, first - m};
}

// Shared-memory vector address within one warp's 2 KiB store slab.
template<bool Promote>
struct Slab {
    static constexpr int cols = Promote ? 16 : 8;
    static constexpr int rows = 128 / cols;
    static constexpr int pairs = Promote ? 2 : 4;

    JF_LORA_HD static constexpr int vector_index(int row, int col) {
        return row * cols + (col ^ (row & 7));
    }

    JF_LORA_HD static constexpr int pair_index(int row, int n, int t) {
        return vector_index(row, (4 * n + t) / pairs) * pairs + t % pairs;
    }
};
#undef JF_LORA_HD

#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)
// One warp owns 32x64 FP32 accumulators in m16n8k8 C/D register order.
using Acc = float[2][8][4];

__device__ __forceinline__ int sector(int row, int k) {
    return (row * 32 + k) ^ ((row & 7) << 4);
}

// W15 K128 batch. Eight adjacent lanes read one row, rotating the row
// assignment on alternate batches. The sliding tile always fits Mp/Np.
__device__ __forceinline__ void load_batch(
    int8_t* smem, const int8_t* A, const int8_t* B, Tile tile, int kp, int k
) {
    uint4 data[8];
    int base_row = (threadIdx.x ^ (k & 128)) / 8;
    int c = (threadIdx.x & 7) * 16;
    // Fill unused K32 stages from the last aligned vector of the same row.
    int col = min(k + c, kp - 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int8_t* src = i < 4 ? A : B;
        int row = (i < 4 ? tile.m : tile.n) + (i % 4) * 32 + base_row;
        data[i] = __ldg(reinterpret_cast<const uint4*>(src + int64_t(row) * kp + col));
    }
    int sub = c / 32 * 32;
    int offset = (sub / 32) * stage_bytes + (sector(base_row, c % 32) ^ sub);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<uint4*>(smem + i * 1024 + offset) = data[i];
    }
}

// Issue eight independent IMMA chains before draining in reverse order.
// U3 and U2 seed six of eight fragments. Add the same bias after IMMA for the
// remaining dots to avoid I2F. |dot32| <= 2^19, so both conversions are exact.
template<int Biased>
__device__ __forceinline__ void burst(
    Acc& acc, const uint32_t (&a)[2][4], const uint32_t (&b)[4], int p, float scale
) {
    static_assert(Biased == 4 || Biased == 6);
    constexpr int magic = 0x4b400000;
    // Each m8 row group contributes two adjacent n8 fragments.
    constexpr int seed[4] = {magic, Biased == 6 ? magic : 0, magic, 0};
    int dots[4][2][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            dots[r][n][0] = dots[r][n][1] = seed[r];
            jf_mma_s8_m8n8k16(a[r / 2][r % 2], b[n], dots[r][n]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            jf_mma_s8_m8n8k16(a[r / 2][2 + r % 2], b[2 + n], dots[r][n]);
        }
    }
    #pragma unroll
    for (int r = 3; r >= 0; --r) {
        #pragma unroll
        for (int n = 1; n >= 0; --n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int bits = dots[r][n][j] + (magic - seed[r]);
                float x = __int_as_float(bits) - 12582912.0f;
                float& dst = acc[r / 2][2 * p + n][2 * (r % 2) + j];
                // P0: zero times a non-finite scale must still propagate NaN.
                dst = fmaf(x, scale, dst);
            }
        }
    }
}

template<bool LeftE8, int Biased>
__device__ __forceinline__ void mainloop(
    Acc& acc, int8_t* smem, const int8_t* A, const int8_t* B, const void* SA,
    const uint8_t* SB, int kp, Tile tile, int wm, int wn, int lane
) {
    int stride = kp / 32;
    int ra = (tile.m / 32 + wm) * stride;
    int rb = (tile.n / 32 + wn * 2) * stride;
    uint32_t base = __cvta_generic_to_shared(smem);
    uint32_t ha = base + sector(wm * 32 + (lane & 15), lane & 16);
    uint32_t hb = base + 128 * 32 + sector(wn * 64 + (lane & 15), lane & 16);
    #pragma unroll 1
    for (int k = 0; k < kp; k += 128) {
        if (k) __syncthreads();  // Retire all four stages before refilling.
        load_batch(smem, A, B, tile, kp, k);
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 128; sub += 32) {
            if (k + sub >= kp) continue;  // Guard both scales and the entire dot.
            int sk = (k + sub) / 32;
            int offset = (sub / 32) * stage_bytes;
            uint32_t a[2][4];
            jf_ldmatrix_x4((ha ^ sub) + offset, a[0]);
            jf_ldmatrix_x4((ha ^ sub) + offset + 512, a[1]);
            float left;
            if constexpr (LeftE8) left = jf_decode_e8m0(static_cast<const uint8_t*>(SA)[ra + sk]);
            else left = static_cast<const float*>(SA)[ra + sk];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float scale = left * jf_decode_e8m0(SB[rb + sk + (p / 2) * stride]);
                uint32_t b[4];
                jf_ldmatrix_x4((hb ^ sub) + offset + p * 512, b);
                burst<Biased>(acc, a, b, p, scale);
            }
        }
    }
}

// Two 128x24 FP16 panels alias the retired INT8 stages. Each lane
// transfers one half-row. Odd ranks and offset views need scalar loads.
__device__ __forceinline__ void load_panel(
    uint16_t* dst, const uint16_t* src, int start, int limit, int rank, int k
) {
    int row = threadIdx.x / 2;
    int col = (threadIdx.x & 1) * 8;
    int r = start + row;
    dst += row * pitch + col;
    int64_t offset = int64_t(r) * rank + k + col;
    if (r >= limit || k + col >= rank) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    } else if ((rank & 7) == 0 && (uintptr_t(src) & 15) == 0) {
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src + offset));
    } else {
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            dst[i] = k + col + i < rank ? src[offset + i] : 0;
        }
    }
}

template<int MaxRank>
__device__ __forceinline__ void apply_lora(
    Acc& acc, int8_t* smem, const uint16_t* hidden, const uint16_t* up,
    Tile tile, int M, int N, int rank, int wm, int wn, int lane
) {
    auto* h = reinterpret_cast<uint16_t*>(smem);
    auto* w = h + 128 * pitch;
    int offset = (lane & 15) * pitch + (lane >> 4) * 8;
    uint32_t ha = __cvta_generic_to_shared(h + wm * 32 * pitch + offset);
    uint32_t wa = __cvta_generic_to_shared(w + wn * 64 * pitch + offset);
    // Exactly one/two iterations on the R16/R32 paths. Keep one set of
    // fragments live even for R64. The generic path accepts every rank.
    int stop = MaxRank == 64 ? rank : MaxRank;
    #pragma unroll 1
    for (int k = 0; k < stop; k += rank_tile) {
        __syncthreads();
        load_panel(h, hidden, tile.m, M, rank, k);
        load_panel(w, up, tile.n, N, rank, k);
        __syncthreads();
        // Overlap warps still load both panels and join every CTA barrier.
        if (wm * 32 < tile.overlap) continue;
        uint32_t a[2][4];
        jf_ldmatrix_x4(ha, a[0]);
        jf_ldmatrix_x4(ha + 16 * pitch * 2, a[1]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t b[4];
            jf_ldmatrix_x4(wa + p * 16 * pitch * 2, b);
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
}

template<bool Promote>
__device__ __forceinline__ float bias_value(const void* bias, int c, int N) {
    if (c >= N) return 0.0f;
    if constexpr (Promote) return static_cast<const float*>(bias)[c];
    else return jf_fp16_to_float(static_cast<const uint16_t*>(bias)[c]);
}

template<bool Promote>
__device__ __forceinline__ void add_bias(Acc& acc, const void* bias, int col, int N, int lane) {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int c = col + n * 8 + (lane & 3) * 2;
        float lo = bias_value<Promote>(bias, c, N);
        float hi = bias_value<Promote>(bias, c + 1, N);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto* pair = acc[r / 2][n] + (r & 1) * 2;
            pair[0] += lo;
            pair[1] += hi;
        }
    }
}

// FP32 pairs already span a full sector per four lanes. Only FP16 needs
// the 2 KiB warp slab to repack into aligned 16-byte stores.
template<bool Promote>
__device__ __forceinline__ void store(
    const Acc& acc, int8_t* smem, void* out, int row, int col, int M, int np, int lane
) {
    int g = lane >> 2, t = lane & 3;
    if constexpr (Promote) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int m = row + r * 8 + g;
            if (m >= M) continue;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float* pair = acc[r / 2][n] + (r & 1) * 2;
                int64_t index = int64_t(m) * (np / 2) + col / 2 + n * 4 + t;
                static_cast<float2*>(out)[index] = make_float2(pair[0], pair[1]);
            }
        }
        return;
    }
    using Layout = Slab<false>;
    constexpr int cols = Layout::cols, rows = Layout::rows;
    auto* vectors = reinterpret_cast<uint4*>(smem) + (threadIdx.x / 32) * 128;
    #pragma unroll
    for (int start = 0; start < 32; start += rows) {
        if (start) __syncwarp();
        #pragma unroll
        for (int r = 0; r < rows; r += 8) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float* pair = acc[(start + r) / 16][n] + (((start + r) / 8) & 1) * 2;
                int i = Layout::pair_index(r + g, n, t);
                reinterpret_cast<uint32_t*>(vectors)[i] = jf_pack_fp16x2(pair[0], pair[1]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int r = q * (32 / cols) + lane / cols;
            int m = row + start + r;
            if (m >= M) continue;
            int n = lane % cols;
            uint4 value = vectors[Layout::vector_index(r, n)];
            uint64_t index = (uint64_t(m) * np + col) / (2 * Layout::pairs) + n;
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

template<int MaxRank, bool LeftE8, bool Promote, int Biased>
__device__ __forceinline__ void gemm(
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* bias,
    void* out, int M, int N, int Mp, int Np, int Kp, const uint16_t* hidden,
    const uint16_t* up, int rank
) {
    static_assert(MaxRank == 16 || MaxRank == 32 || MaxRank == 64);
    if (!hidden || !up || rank < 1 || rank > MaxRank || (MaxRank == 32 && rank <= 16)) return;
    if (M <= 0 || M > Mp || Mp < 128 || (Mp & 31) || N <= 0 || N > Np || (Np & 127) ||
        Kp <= 0 || (Kp & 31) || blockIdx.x >= grid_size(Mp, Np)) return;
    extern __shared__ __align__(128) int8_t scratch[];
    int lane = threadIdx.x & 31;
    int wm = threadIdx.x / 64, wn = (threadIdx.x / 32) & 1;
    Tile tile = schedule(blockIdx.x, Mp, Np);
    Acc acc = {};
    mainloop<LeftE8, Biased>(acc, scratch, A, B, SA, static_cast<const uint8_t*>(SB), Kp, tile, wm, wn, lane);
    apply_lora<MaxRank>(acc, scratch, hidden, up, tile, M, N, rank, wm, wn, lane);
    __syncthreads();  // Retire all HMMA operand reads before store scratch reuse.
    if (wm * 32 < tile.overlap) return;
    int col = tile.n + wn * 64;
    if (bias) add_bias<Promote>(acc, bias, col, N, lane);
    store<Promote>(acc, scratch, out, tile.m + wm * 32, col, M, Np, lane);
}
#endif
}  // namespace jf_sm75_lora

#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)
#define JF_LORA_ENTRY(NAME, R, E8, PROMOTE, MAGIC) \
inline constexpr int NAME##_threads = jf_sm75_lora::threads; \
inline constexpr int NAME##_smem_bytes = jf_sm75_lora::smem_bytes; \
extern "C" __global__ __launch_bounds__(jf_sm75_lora::threads, 2) void NAME( \
    const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* bias, void* out, \
    int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, \
    const uint16_t* hidden, const uint16_t* up, int rank) { \
    jf_sm75_lora::gemm<R, E8, PROMOTE, MAGIC>( \
        A, B, SA, SB, bias, out, M, N, Mp, Np, Kp, hidden, up, rank); \
}

#define JF_LORA_U3(R) \
    JF_LORA_ENTRY(jf_sm75_lora_u3_e8_e8_fp16_r##R, R, true,  false, 6) \
    JF_LORA_ENTRY(jf_sm75_lora_u3_fp_e8_fp16_r##R, R, false, false, 6) \
    JF_LORA_ENTRY(jf_sm75_lora_u3_e8_e8_fp32_r##R, R, true,  true,  6) \
    JF_LORA_ENTRY(jf_sm75_lora_u3_fp_e8_fp32_r##R, R, false, true,  6)
JF_LORA_U3(16)
JF_LORA_U3(32)
JF_LORA_U3(64)
#undef JF_LORA_U3

// Optional U2 entries share the U3 seed pattern. Never selected by production dispatch.
#ifdef JF_SM75_LORA_ENABLE_U2
JF_LORA_ENTRY(jf_sm75_lora_u2_e8_e8_fp16_r16, 16, true,  false, 6)
JF_LORA_ENTRY(jf_sm75_lora_u2_fp_e8_fp16_r16, 16, false, false, 6)
JF_LORA_ENTRY(jf_sm75_lora_u2_e8_e8_fp16_r32, 32, true,  false, 6)
JF_LORA_ENTRY(jf_sm75_lora_u2_fp_e8_fp16_r32, 32, false, false, 6)
#endif
#undef JF_LORA_ENTRY
#endif

namespace jf_sm75_lora {
// Index a dedicated CUfunction table without changing the existing FnIds.
inline constexpr const char* names[] = {
#define JF_LORA_NAMES(R) \
    "jf_sm75_lora_u3_e8_e8_fp16_r" #R, "jf_sm75_lora_u3_fp_e8_fp16_r" #R, \
    "jf_sm75_lora_u3_e8_e8_fp32_r" #R, "jf_sm75_lora_u3_fp_e8_fp32_r" #R,
    JF_LORA_NAMES(16)
    JF_LORA_NAMES(32)
    JF_LORA_NAMES(64)
#undef JF_LORA_NAMES
};

constexpr int index(int64_t rank, bool left_e8, bool right_e8, bool promote) {
    if (!right_e8 || rank < 1 || rank > 64) return -1;
    return (rank <= 16 ? 0 : rank <= 32 ? 4 : 8) + 2 * int(promote) + int(!left_e8);
}
}  // namespace jf_sm75_lora
