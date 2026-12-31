#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

// Standalone gfx936 epilogues. All launches use the caller's HIP stream.
namespace {
using bf16 = hip_bfloat16;
typedef short shortx4 __attribute__((ext_vector_type(4)));
typedef float floatx4 __attribute__((ext_vector_type(4)));

struct Args {
    const int32_t* C;
    const float* SA;
    const float* SB;
    const bf16* bias;
    const bf16* A;  // LX or d_lx [M, 16]
    const bf16* B;  // UP [N, 16] or DW [16, N], where N is K for dX
    float scale;
    bf16* Y;
    int M, N;
};

__device__ __forceinline__ floatx4 bw_mmac_bf16(shortx4 a, shortx4 b) {
    floatx4 acc = {0.f, 0.f, 0.f, 0.f};
#if defined(__gfx936__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, acc);
#elif defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#error "BW LoRA16 requires gfx936"
#else
    return acc;  // HIP host pass
#endif
}

// Same wave64 contract as jetfire_bw_kernels.hip. Keep even the invalid M
// lanes active through MMAC, since their B fragments feed other lanes.
struct Lane {
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;
    const int lr = lane & 15;
    const int lc0 = lane >> 4;
    const int lk4 = lc0 << 2;
    const int gr = blockIdx.y * 64 + wid * 16 + lr;
};

__device__ __forceinline__ shortx4 load_a(const Args& a, const Lane& l) {
    return l.gr < a.M
        ? *reinterpret_cast<const shortx4*>(a.A + (size_t)l.gr * 16 + l.lk4)
        : shortx4{0, 0, 0, 0};
}

template <bool BWD>
__device__ __forceinline__ shortx4 load_b(const Args& a, const Lane& l, int tile) {
    const int col = tile + l.lr;
    if (col >= a.N) return shortx4{0, 0, 0, 0};
    if constexpr (BWD) {
        // Each group of 16 lanes loads consecutive DW columns, packing
        // four consecutive rank rows in registers. No shuffle or LDS transpose.
        const short* p = reinterpret_cast<const short*>(a.B) + (size_t)l.lk4 * a.N + col;
        const size_t stride = a.N;
        return shortx4{p[0], p[stride], p[2 * stride], p[3 * stride]};
    } else {
        return *reinterpret_cast<const shortx4*>(a.B + (size_t)col * 16 + l.lk4);
    }
}

template <bool BWD>
__device__ __forceinline__ floatx4 delta(const Args& a, const Lane& l, shortx4 af, int tile) {
    floatx4 acc = bw_mmac_bf16(af, load_b<BWD>(a, l, tile));
    if constexpr (!BWD) acc *= a.scale;  // d_lx already includes lora_scale
    return acc;
}

template <bool HAS_SB, bool HAS_BIAS>
__device__ __forceinline__ void store_one(
    const Args& a, int row, int col, float sa, float d
) {
    if (col >= a.N) return;
    const size_t idx = (size_t)row * a.N + col;
    if constexpr (HAS_SB) sa *= a.SB[col];
    float v = (float)a.C[idx] * sa + d;
    if constexpr (HAS_BIAS) v += (float)a.bias[col];
    a.Y[idx] = bf16(v);
}

// 64x128. Each lane owns four strided columns per MMAC, not a contiguous
// float4. Fuse directly in FP32 with no LDS, barriers or intermediate BF16.
template <bool BWD, bool HAS_SB, bool HAS_BIAS>
__global__ __launch_bounds__(256, 1)
void k_bw_epilogue_i32_bf16_lora16_v2_reg(Args a) {
    const Lane l{};
    const int bn = blockIdx.x * 128;
    const shortx4 af = load_a(a, l);
    const float sa = l.gr < a.M ? a.SA[l.gr] : 0.f;
    #pragma unroll 2
    for (int j = 0; j < 8; ++j) {
        const int tile = bn + j * 16;
        const floatx4 acc = delta<BWD>(a, l, af, tile);
        if (l.gr < a.M) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                store_one<HAS_SB, HAS_BIAS>(a, l.gr, tile + l.lc0 + 4 * i, sa, acc[i]);
        }
    }
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const bf16 pair[2] = {bf16(lo), bf16(hi)};
    uint32_t word;
    __builtin_memcpy(&word, pair, sizeof(word));
    return word;
}

// q = vec4 column in a 32-column half, k = element within that vec4.
// For 32 banks of 4 B the bank is row ^ (k << 4) ^ (q << 2) mod 32.
// Writes vary (row, k&1), reads vary (q, row&3) in each half-wave.
__device__ __forceinline__ int delta_index(int row, int q, int k) {
    return (q * 64 + k * 16 + row) ^ (q << 2);
}

template <bool HAS_SB, bool HAS_BIAS>
__device__ __forceinline__ void store_four(
    const Args& a, int row, int col, float sa, floatx4 d
) {
    if (col >= a.N) return;
    if (a.N & 3) {
        // Odd row strides cannot use aligned vector accesses, even on full tiles.
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            store_one<HAS_SB, HAS_BIAS>(a, row, col + i, sa, d[i]);
        return;
    }
    const size_t idx = (size_t)row * a.N + col;
    const int4 c = *reinterpret_cast<const int4*>(a.C + idx);
    floatx4 s = {sa, sa, sa, sa};
    if constexpr (HAS_SB) s *= *reinterpret_cast<const floatx4*>(a.SB + col);
    floatx4 v = floatx4{(float)c.x, (float)c.y, (float)c.z, (float)c.w} * s + d;
    if constexpr (HAS_BIAS) {
        const uint2 b = *reinterpret_cast<const uint2*>(a.bias + col);
        v += floatx4{__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                     __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u)};
    }
    *reinterpret_cast<uint2*>(a.Y + idx) = uint2{pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3])};
}

// 64x64. Pair columns 32 apart in one LDS word to avoid halfword writes.
// Each wave exchanges only its own 16 rows, then issues adjacent int4/uint2
// accesses in groups of 8 lanes. The delta rounds to BF16 as in the old kernel.
template <bool BWD, bool HAS_SB, bool HAS_BIAS>
__global__ __launch_bounds__(256, 1)
void k_bw_epilogue_i32_bf16_lora16_v3_lds8(Args a) {
    __shared__ __align__(16) uint32_t delta_s[4][512];
    static_assert(sizeof(delta_s) == 8192);
    const Lane l{};
    const int bn = blockIdx.x * 64;
    const shortx4 af = load_a(a, l);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const floatx4 lo = delta<BWD>(a, l, af, bn + 16 * j);
        const floatx4 hi = delta<BWD>(a, l, af, bn + 16 * j + 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            delta_s[l.wid][delta_index(l.lr, 4 * j + i, l.lc0)] = pack_bf16(lo[i], hi[i]);
    }
    __syncthreads();

    const int q = l.lane & 7;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = (l.lane >> 3) + 8 * i;
        const int rr = blockIdx.y * 64 + l.wid * 16 + row;
        if (rr >= a.M) continue;
        floatx4 lo, hi;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t word = delta_s[l.wid][delta_index(row, q, k)];
            lo[k] = __uint_as_float(word << 16);
            hi[k] = __uint_as_float(word & 0xffff0000u);
        }
        const float sa = a.SA[rr];
        store_four<HAS_SB, HAS_BIAS>(a, rr, bn + 4 * q, sa, lo);
        store_four<HAS_SB, HAS_BIAS>(a, rr, bn + 4 * q + 32, sa, hi);
    }
}

// v4 stages B once per CTA. Each wave owns a disjoint 16x64 delta
// slab and reuses it for the right half. Only B and SB cross wave boundaries.
__device__ __forceinline__ void sync_delta_wave() {
#if __has_builtin(__builtin_amdgcn_wave_barrier)
    __builtin_amdgcn_wave_barrier();
#else
    __syncthreads();
#endif
}

// Each uint4 holds eight adjacent columns. Dword k pairs columns k and k+4.
// XOR the group with row[2:0], and rotate the four dwords by two in rows 8..15.
// Thus each half-wave writes 32 banks, and eight adjacent consumers read eight
// distinct aligned uint4s. The rotation is undone at compile time on read.
__device__ __forceinline__ int v4_delta_base(int row, int group) {
    return row * 32 + ((group ^ (row & 7)) * 4);
}

template <bool BWD>
__device__ __forceinline__ void stage_delta64(
    const Args& a, const Lane& l, shortx4 af, const shortx4 (*weights)[64], uint32_t* slab
) {
    const int word = l.lc0 ^ ((l.lr >> 3) * 2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        floatx4 acc = bw_mmac_bf16(af, weights[j][l.lane]);
        if constexpr (!BWD) acc *= a.scale;
        slab[v4_delta_base(l.lr, 2 * j) + word] = pack_bf16(acc[0], acc[1]);
        slab[v4_delta_base(l.lr, 2 * j + 1) + word] = pack_bf16(acc[2], acc[3]);
    }
}

template <bool HAS_SB, bool HAS_BIAS>
__device__ __forceinline__ void store_delta64(
    const Args& a, const Lane& l, int bn, const uint32_t* slab, const floatx4* sb
) {
    const int group = l.lane & 7;
    const int col = bn + group * 8;
    if (col >= a.N) return;  // No barriers inside this helper.
    floatx4 sb0, sb1;
    if constexpr (HAS_SB) {
        sb0 = sb[group];
        sb1 = sb[group + 8];
    }
    uint2 b0, b1;
    if constexpr (HAS_BIAS) {
        b0 = *reinterpret_cast<const uint2*>(a.bias + col);
        b1 = *reinterpret_cast<const uint2*>(a.bias + col + 4);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = (l.lane >> 3) + i * 8;
        const int rr = blockIdx.y * 64 + l.wid * 16 + row;
        if (rr >= a.M) continue;
        const size_t idx = (size_t)rr * a.N + col;
        const int4 c0 = *reinterpret_cast<const int4*>(a.C + idx);
        const int4 c1 = *reinterpret_cast<const int4*>(a.C + idx + 4);
        uint4 d = *reinterpret_cast<const uint4*>(slab + v4_delta_base(row, group));
        if (i == 1) d = uint4{d.z, d.w, d.x, d.y};
        const float sa = a.SA[rr];
        floatx4 s0 = {sa, sa, sa, sa}, s1 = s0;
        if constexpr (HAS_SB) {
            s0 *= sb0;
            s1 *= sb1;
        }
        floatx4 lo = floatx4{(float)c0.x, (float)c0.y, (float)c0.z, (float)c0.w} * s0
            + floatx4{__uint_as_float(d.x << 16), __uint_as_float(d.y << 16),
                      __uint_as_float(d.z << 16), __uint_as_float(d.w << 16)};
        floatx4 hi = floatx4{(float)c1.x, (float)c1.y, (float)c1.z, (float)c1.w} * s1
            + floatx4{__uint_as_float(d.x & 0xffff0000u), __uint_as_float(d.y & 0xffff0000u),
                      __uint_as_float(d.z & 0xffff0000u), __uint_as_float(d.w & 0xffff0000u)};
        if constexpr (HAS_BIAS) {
            lo += floatx4{__uint_as_float(b0.x << 16), __uint_as_float(b0.x & 0xffff0000u),
                          __uint_as_float(b0.y << 16), __uint_as_float(b0.y & 0xffff0000u)};
            hi += floatx4{__uint_as_float(b1.x << 16), __uint_as_float(b1.x & 0xffff0000u),
                          __uint_as_float(b1.y << 16), __uint_as_float(b1.y & 0xffff0000u)};
        }
        *reinterpret_cast<uint4*>(a.Y + idx) = uint4{
            pack_bf16(lo[0], lo[1]), pack_bf16(lo[2], lo[3]),
            pack_bf16(hi[0], hi[1]), pack_bf16(hi[2], hi[3])};
    }
}

template <bool BWD, bool HAS_SB, bool HAS_BIAS>
__global__ __launch_bounds__(256, 1)
void k_bw_epilogue_i32_bf16_lora16_v4_lds16(Args a) {
    __shared__ __align__(16) shortx4 up_s[8][64];  // 128x16, also holds packed DW
    __shared__ __align__(16) uint32_t delta_s[4][512];
    static_assert(sizeof(up_s) + sizeof(delta_s) == 12288);
    const Lane l{};
    const int bn = blockIdx.x * 128;
    const shortx4 af = load_a(a, l);
    const shortx4 w0 = load_b<BWD>(a, l, bn + 16 * l.wid);
    const shortx4 w1 = load_b<BWD>(a, l, bn + 16 * l.wid + 64);
    const floatx4* sb = nullptr;
    if constexpr (HAS_SB) {
        __shared__ __align__(16) floatx4 sb_s[32];
        static_assert(sizeof(up_s) + sizeof(delta_s) + sizeof(sb_s) == 12800);
        // Two planes per half so each group of 8 consumers reads aligned float4s.
        const int t = threadIdx.x;
        if (t < 32) {
            const int col = bn + (t >> 4) * 64 + (t & 7) * 8 + ((t >> 3) & 1) * 4;
            sb_s[t] = col < a.N ? *reinterpret_cast<const floatx4*>(a.SB + col)
                                : floatx4{0.f, 0.f, 0.f, 0.f};
        }
        sb = sb_s;
    }
    up_s[l.wid][l.lane] = w0;
    up_s[l.wid + 4][l.lane] = w1;
    __syncthreads();

    // Keep the two halves sequential to bound live accumulator and output VGPRs.
    #pragma unroll 1
    for (int half_tile = 0; half_tile < 2; ++half_tile) {
        if (half_tile) sync_delta_wave();  // finish left reads before reuse
        stage_delta64<BWD>(a, l, af, up_s + 4 * half_tile, delta_s[l.wid]);
        sync_delta_wave();
        store_delta64<HAS_SB, HAS_BIAS>(a, l, bn + 64 * half_tile, delta_s[l.wid],
                                         HAS_SB ? sb + 16 * half_tile : nullptr);
    }
}

template <int VERSION, bool BWD, bool HAS_SB, bool HAS_BIAS>
int launch(Args a, hipStream_t stream) {
    if (a.M <= 0 || a.N <= 0) return 0;
    constexpr int BN = VERSION == 3 ? 64 : 128;
    dim3 grid(1 + (a.N - 1) / BN, 1 + (a.M - 1) / 64);
    if constexpr (VERSION == 4) {
        // A uint4 output requires eight BF16s per row segment. Reuse v3 for
        // narrower tails without adding a scalar path to the v4 hot loop.
        if (a.N & 7) return launch<3, BWD, HAS_SB, HAS_BIAS>(a, stream);
        k_bw_epilogue_i32_bf16_lora16_v4_lds16<BWD, HAS_SB, HAS_BIAS><<<grid, 256, 0, stream>>>(a);
    } else if constexpr (VERSION == 3) {
        k_bw_epilogue_i32_bf16_lora16_v3_lds8<BWD, HAS_SB, HAS_BIAS><<<grid, 256, 0, stream>>>(a);
    } else {
        k_bw_epilogue_i32_bf16_lora16_v2_reg<BWD, HAS_SB, HAS_BIAS><<<grid, 256, 0, stream>>>(a);
    }
    return (int)hipGetLastError();
}

template <int VERSION>
int forward(Args a, hipStream_t stream) {
    if (a.SB)
        return a.bias ? launch<VERSION, false, true, true>(a, stream)
                      : launch<VERSION, false, true, false>(a, stream);
    return a.bias ? launch<VERSION, false, false, true>(a, stream)
                  : launch<VERSION, false, false, false>(a, stream);
}

template <bool BWD, bool HAS_SB, bool HAS_BIAS>
int v4_resources(int* values) {
    hipFuncAttributes attr{};
    const auto kernel = k_bw_epilogue_i32_bf16_lora16_v4_lds16<BWD, HAS_SB, HAS_BIAS>;
    const hipError_t rc = hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel));
    if (rc != hipSuccess) return (int)rc;
    values[0] = attr.numRegs;
    values[1] = (int)attr.sharedSizeBytes;
    values[2] = (int)attr.localSizeBytes;
    return 0;
}
}  // namespace

extern "C" int bw_epilogue_i32_bf16_lora16_v2(
    const int32_t* C, const float* SA, const float* SB, const bf16* bias,
    const bf16* LX, const bf16* UP, float scale, bf16* Y, int M, int N, hipStream_t stream
) {
    return forward<2>({C, SA, SB, bias, LX, UP, scale, Y, M, N}, stream);
}

extern "C" int bw_epilogue_i32_bf16_lora16_v3(
    const int32_t* C, const float* SA, const float* SB, const bf16* bias,
    const bf16* LX, const bf16* UP, float scale, bf16* Y, int M, int N, hipStream_t stream
) {
    return forward<3>({C, SA, SB, bias, LX, UP, scale, Y, M, N}, stream);
}

extern "C" int bw_epilogue_i32_bf16_lora16_bwd_v2(
    const int32_t* C, const float* SA, const bf16* d_lx, const bf16* DW,
    bf16* dx, int M, int K, hipStream_t stream
) {
    return launch<2, true, false, false>(
        {C, SA, nullptr, nullptr, d_lx, DW, 1.f, dx, M, K}, stream);
}

extern "C" int bw_epilogue_i32_bf16_lora16_bwd_v3(
    const int32_t* C, const float* SA, const bf16* d_lx, const bf16* DW,
    bf16* dx, int M, int K, hipStream_t stream
) {
    return launch<3, true, false, false>(
        {C, SA, nullptr, nullptr, d_lx, DW, 1.f, dx, M, K}, stream);
}

extern "C" int bw_epilogue_i32_bf16_lora16_v4(
    const int32_t* C, const float* SA, const float* SB, const bf16* bias,
    const bf16* LX, const bf16* UP, float scale, bf16* Y, int M, int N, hipStream_t stream
) {
    return forward<4>({C, SA, SB, bias, LX, UP, scale, Y, M, N}, stream);
}

extern "C" int bw_epilogue_i32_bf16_lora16_bwd_v4(
    const int32_t* C, const float* SA, const bf16* d_lx, const bf16* DW,
    bf16* dx, int M, int K, hipStream_t stream
) {
    return launch<4, true, false, false>(
        {C, SA, nullptr, nullptr, d_lx, DW, 1.f, dx, M, K}, stream);
}

// Read attributes from the actual loaded code object, outside timed windows.
extern "C" int bw_lora16_v4_resources(int mode, int* values) {
    switch (mode) {
        case 0: return v4_resources<false, false, false>(values);
        case 1: return v4_resources<false, true, false>(values);
        case 2: return v4_resources<false, false, true>(values);
        case 3: return v4_resources<false, true, true>(values);
        case 4: return v4_resources<true, false, false>(values);
        default: return (int)hipErrorInvalidValue;
    }
}
