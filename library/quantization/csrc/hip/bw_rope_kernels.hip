#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>
#include <initializer_list>

// Hygon BW (gfx936), wave64, split-half D=128. Keep the ABI in sync with
// _Side and _Args in library/ops/bw_hip_rope.py. All strides count elements.
namespace {
using BF = hip_bfloat16;
constexpr unsigned D = 128;
constexpr unsigned HALF = 64;
constexpr unsigned HEADS_PER_TILE = 8;
constexpr unsigned V3_WAVES = 4;
constexpr unsigned V3_MAX_DW_BLOCKS = 320;  // four CTAs/CU on the 80-CU BW

struct Side {
    const BF* x;             // [B*S,H,D], including views into packed QKV
    const void* weight;      // optional [D], null skips RMSNorm entirely
    float* inv;              // optional FP32 [B*S*H], written by fwd, read by bwd
    const BF* dy;            // upstream in output layout
    BF* out;                 // y in output layout or dx in BSHD
    float* dw;               // optional zero-initialized FP32 [D]
    uint64_t token_stride;
    int weight_fp32;
};

struct Args {
    Side q, k;
    const void *cos, *sin;   // compact or doubled, read just the first 64 channels
    int batch, length, heads, table_batch, width, table_fp32, out_bhsd;
    float eps, weight_offset;
};
static_assert(sizeof(BF) == 2 && sizeof(Side) == 64 && sizeof(Args) == 184,
              "BW RoPE requires the 64-bit ctypes ABI");

// N=1 for v1. N=2 for v2 packs adjacent channels into one 32-bit BF16
// transaction on each side of the split. v3 uses N=4 (uint2 per half).
// The caller aligns views and token strides to N elements.
template <typename T, int N>
struct alignas(sizeof(T) * N) Pack {
    T v[N];
};

template <int N>
using Vec = Pack<float, N>;

template <int N>
struct Halves {
    Vec<N> lo, hi;
};

__device__ __forceinline__ Vec<4> unpack_bf16(uint2 v) {
    return {{__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
             __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)}};
}

template <int N>
__device__ __forceinline__ Vec<N> load(const void* ptr, size_t i, bool fp32 = false) {
    if (fp32) return reinterpret_cast<const Vec<N>*>(ptr)[i / N];
    if constexpr (N == 4) return unpack_bf16(reinterpret_cast<const uint2*>(ptr)[i / 4]);
    const auto bits = reinterpret_cast<const Pack<BF, N>*>(ptr)[i / N];
    Vec<N> result;
    #pragma unroll
    for (int j = 0; j < N; ++j) result.v[j] = static_cast<float>(bits.v[j]);
    return result;
}

template <int N>
__device__ __forceinline__ void store(BF* ptr, size_t i, Vec<N> values) {
    Pack<BF, N> result;
    #pragma unroll
    for (int j = 0; j < N; ++j) result.v[j] = BF(values.v[j]);
    if constexpr (N == 4) {
        uint2 bits;
        static_assert(sizeof(bits) == sizeof(result));
        __builtin_memcpy(&bits, &result, sizeof(bits));
        reinterpret_cast<uint2*>(ptr)[i / 4] = bits;
    } else {
        reinterpret_cast<Pack<BF, N>*>(ptr)[i / N] = result;
    }
}

template <int N>
__device__ __forceinline__ float mean_dot(Vec<N> a, Vec<N> b, Vec<N> c, Vec<N> d) {
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) sum += a.v[j] * c.v[j] + b.v[j] * d.v[j];
    // Only exchange lanes within a head (64, 32 or 16 lanes respectively).
    #pragma unroll
    for (int mask = HALF / N / 2; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 64);
    return sum * (1.0f / D);
}

template <int N>
__device__ __forceinline__ Halves<N> scales(const Side& t, unsigned pair, float offset) {
    if (!t.weight) return {};
    Halves<N> w{load<N>(t.weight, pair, t.weight_fp32), load<N>(t.weight, pair + HALF, t.weight_fp32)};
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        w.lo.v[j] += offset;
        w.hi.v[j] += offset;
    }
    return w;
}

template <int N, bool BACKWARD, bool NEED_DW>
__device__ __forceinline__ void apply_head(
    const Side& t, unsigned token, unsigned head, unsigned row, unsigned out_row,
    unsigned pair, Vec<N> c, Vec<N> s, float eps, const Halves<N>& w,
    Halves<N>* accumulated = nullptr
) {
    if constexpr (BACKWARD) {
        if (!t.dy || (!t.out && !t.dw)) return;
    }
    const size_t y = size_t(out_row) * D + pair;
    Vec<N> a, b;
    float inv = 1.f;
    if (!BACKWARD || t.weight) {
        const size_t x = token * t.token_stride + size_t(head) * D + pair;
        a = load<N>(t.x, x);
        b = load<N>(t.x, x + HALF);
    }
    if (t.weight) {
        if (BACKWARD && t.inv) {
            inv = t.inv[row];
        } else {
            inv = rsqrtf(mean_dot(a, b, a, b) + eps);
            if (!BACKWARD && t.inv && pair == 0) t.inv[row] = inv;
        }
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            a.v[j] *= inv;
            b.v[j] *= inv;
            if (!BACKWARD) {
                a.v[j] *= w.lo.v[j];
                b.v[j] *= w.hi.v[j];
            }
        }
    }

    Vec<N> u, v;
    if constexpr (BACKWARD) {
        const auto g0 = load<N>(t.dy, y);
        const auto g1 = load<N>(t.dy, y + HALF);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            // R^T, followed by d(weight) using the unscaled normalized input.
            u.v[j] = c.v[j] * g0.v[j] + s.v[j] * g1.v[j];
            v.v[j] = -s.v[j] * g0.v[j] + c.v[j] * g1.v[j];
            if constexpr (NEED_DW) {
                if (t.dw) {
                    if constexpr (N == 4) {
                        accumulated->lo.v[j] += u.v[j] * a.v[j];
                        accumulated->hi.v[j] += v.v[j] * b.v[j];
                    } else {
                        atomicAdd(t.dw + pair + j, u.v[j] * a.v[j]);
                        atomicAdd(t.dw + HALF + pair + j, v.v[j] * b.v[j]);
                    }
                }
            }
        }
        if (!t.out) return;
        if (t.weight) {
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                u.v[j] *= w.lo.v[j];
                v.v[j] *= w.hi.v[j];
            }
            const float dot = mean_dot(u, v, a, b);
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                u.v[j] = (u.v[j] - a.v[j] * dot) * inv;
                v.v[j] = (v.v[j] - b.v[j] * dot) * inv;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            u.v[j] = c.v[j] * a.v[j] - s.v[j] * b.v[j];
            v.v[j] = s.v[j] * a.v[j] + c.v[j] * b.v[j];
        }
    }
    const size_t dst = BACKWARD ? size_t(row) * D + pair : y;
    store(t.out, dst, u);
    store(t.out, dst + HALF, v);
}

template <bool V2, bool OUT_BHSD, bool BACKWARD, bool NEED_DW>
__global__ __launch_bounds__(V2 ? 256 : 64)
void rope_kernel(Args args, unsigned rows, unsigned tiles) {
    constexpr int N = V2 ? 2 : 1;
    const unsigned pair = (threadIdx.x % (HALF / N)) * N;
    const unsigned heads = args.heads, length = args.length;
    unsigned token, head, row;
    bool is_k = false;
    if constexpr (V2) {
        // 4 waves, 8 heads of Q and 8 of K. Each lane keeps its coefficients
        // in registers for both projections. Tails drop whole 32-lane groups.
        token = blockIdx.x / tiles;
        head = (blockIdx.x % tiles) * HEADS_PER_TILE + threadIdx.x / 32;
        if (head >= heads) return;
        row = token * heads + head;
    } else {
        // Flatten [2, rows] to interleave Q and K CTAs for table cache locality.
        // Separate CTAs cannot share registers. Each wave reads one half-table.
        const unsigned id = blockIdx.y * rows + blockIdx.x;
        is_k = id & 1;
        row = id >> 1;
        token = row / heads;
        head = row % heads;
    }
    unsigned seq = token;
    unsigned out_row = row;
    if (OUT_BHSD || args.table_batch == 1) seq = token % length;
    if constexpr (OUT_BHSD) out_row = (token / length * heads + head) * length + seq;
    const size_t table = size_t(args.table_batch == 1 ? seq : token) * args.width + pair;
    const auto c = load<N>(args.cos, table, args.table_fp32);
    const auto s = load<N>(args.sin, table, args.table_fp32);
    const Side& first = is_k ? args.k : args.q;
    apply_head<N, BACKWARD, NEED_DW>(first, token, head, row, out_row, pair, c, s,
                                    args.eps, scales<N>(first, pair, args.weight_offset));
    if constexpr (V2) {
        apply_head<N, BACKWARD, NEED_DW>(args.k, token, head, row, out_row,
                                        pair, c, s, args.eps, scales<N>(args.k, pair, args.weight_offset));
    }
}

// A wave owns one complete token. Its first 16 lanes fetch each coefficient
// once, then broadcast the packed values to the other three groups. This is
// outside the head loop and is shared by Q and K, including the BHSD path.
__device__ __forceinline__ Vec<4> table_v3(const void* ptr, size_t base, unsigned lane, bool fp32) {
    const unsigned src = lane & 15;
    if (fp32) {
        Vec<4> v{};
        if (lane < 16) v = load<4>(ptr, base + lane * 4, true);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v.v[j] = __shfl(v.v[j], src, 64);
        return v;
    }
    uint2 bits{};
    if (lane < 16) bits = reinterpret_cast<const uint2*>(ptr)[base / 4 + lane];
    bits.x = __shfl(bits.x, src, 64);
    bits.y = __shfl(bits.y, src, 64);
    return unpack_bf16(bits);
}

// Combine matching channels from all four 16-lane groups, including zero
// contributions from partial waves. This runs once after all tokens in a CTA.
__device__ __forceinline__ void wave_dw(Halves<4> grad, unsigned lane, float* partial) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo = grad.lo.v[j], hi = grad.hi.v[j];
        lo += __shfl_xor(lo, 16, 64);
        hi += __shfl_xor(hi, 16, 64);
        lo += __shfl_xor(lo, 32, 64);
        hi += __shfl_xor(hi, 32, 64);
        if (lane < 16) {
            partial[4 * lane + j] = lo;
            partial[HALF + 4 * lane + j] = hi;
        }
    }
}

template <bool OUT_BHSD, bool BACKWARD, bool NEED_DW>
__global__ __launch_bounds__(256)
void rope_kernel_v3(Args args, unsigned tokens) {
    const unsigned lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const unsigned pair = (lane & 15) * 4;
    const unsigned heads = args.heads, length = args.length;
    const auto qw = scales<4>(args.q, pair, args.weight_offset);
    const auto kw = scales<4>(args.k, pair, args.weight_offset);
    Halves<4> dq{}, dk{};
    // Frozen: one token per wave and no block barriers. Trainable: cap the
    // grid, accumulate in registers across tokens, then flush once per CTA.
    for (unsigned token = blockIdx.x * V3_WAVES + wave; token < tokens;
         token += gridDim.x * V3_WAVES) {
        const unsigned seq = (OUT_BHSD || args.table_batch == 1) ? token % length : 0;
        const unsigned base = token * heads;
        const unsigned out_base = OUT_BHSD ? token / length * heads * length + seq : base;
        const size_t table = size_t(args.table_batch == 1 ? seq : token) * args.width;
        const auto c = table_v3(args.cos, table, lane, args.table_fp32);
        const auto s = table_v3(args.sin, table, lane, args.table_fp32);
        // Four heads per wave per iteration. Each 16-lane group transfers
        // 128 contiguous bytes per half, even when adjacent heads are strided.
        #pragma unroll 1
        for (unsigned head = lane >> 4; head < heads; head += 4) {
            const unsigned row = base + head;
            const unsigned dst = out_base + head * (OUT_BHSD ? length : 1);
            apply_head<4, BACKWARD, NEED_DW>(args.q, token, head, row, dst, pair, c, s, args.eps, qw, &dq);
            apply_head<4, BACKWARD, NEED_DW>(args.k, token, head, row, dst, pair, c, s, args.eps, kw, &dk);
        }
        if constexpr (!NEED_DW) break;
    }
    if constexpr (NEED_DW) {
        __shared__ float partial[V3_WAVES][2][D];
        if (args.q.dw) wave_dw(dq, lane, partial[wave][0]);
        if (args.k.dw) wave_dw(dk, lane, partial[wave][1]);
        __syncthreads();
        const unsigned side = threadIdx.x / D, channel = threadIdx.x % D;
        float* dw = side ? args.k.dw : args.q.dw;
        if (dw) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned i = 0; i < V3_WAVES; ++i) sum += partial[i][side][channel];
            atomicAdd(dw + channel, sum);
        }
    }
}

inline bool aligned_v3(const void* ptr, bool fp32 = false) {
    return reinterpret_cast<uintptr_t>(ptr) % (fp32 ? 16 : 8) == 0;
}

template <int VERSION, bool BACKWARD, bool NEED_DW>
int launch(const Args& a, hipStream_t stream) {
    if (a.batch <= 0 || a.length <= 0 || a.heads <= 0 ||
        (a.width != HALF && a.width != D) || (a.table_batch != 1 && a.table_batch != a.batch) ||
        !a.cos || !a.sin || !isfinite(a.eps) || a.eps < 0 || !isfinite(a.weight_offset))
        return hipErrorInvalidValue;

    // Check before multiplying. HIP requires gridDim.x * blockDim.x < 2^32.
    const uint64_t tokens = uint64_t(a.batch) * a.length;
    if (tokens > INT32_MAX / a.heads) return hipErrorInvalidValue;
    const unsigned rows = tokens * a.heads;
    const unsigned tiles = (unsigned(a.heads) + HEADS_PER_TILE - 1) / HEADS_PER_TILE;
    constexpr unsigned threads = VERSION == 1 ? 64 : 256;
    uint64_t blocks = VERSION == 1 ? rows : tokens * tiles;
    if constexpr (VERSION == 3) {
        if (!aligned_v3(a.cos, a.table_fp32) || !aligned_v3(a.sin, a.table_fp32))
            return hipErrorInvalidValue;
        blocks = (tokens + V3_WAVES - 1) / V3_WAVES;
        if (NEED_DW && blocks > V3_MAX_DW_BLOCKS) blocks = V3_MAX_DW_BLOCKS;
    }
    if (blocks > UINT32_MAX / threads) return hipErrorInvalidConfiguration;
    for (const Side* t : {&a.q, &a.k}) {
        if constexpr (VERSION == 3) {
            if (t->token_stride % 4 || !aligned_v3(t->x) || !aligned_v3(t->dy) ||
                !aligned_v3(t->out) || !aligned_v3(t->weight, t->weight_fp32))
                return hipErrorInvalidValue;
        }
        if (!t->x || (!BACKWARD && !t->out) || (t->dw && !t->weight) ||
            t->token_stride < uint64_t(a.heads) * D ||
            t->token_stride > INT64_MAX / sizeof(BF) / tokens)
            return hipErrorInvalidValue;
    }
    const dim3 grid(unsigned(blocks), VERSION == 1 ? 2 : 1);
    if constexpr (VERSION == 3) {
        if (a.out_bhsd) {
            rope_kernel_v3<true, BACKWARD, NEED_DW><<<grid, threads, 0, stream>>>(a, unsigned(tokens));
        } else {
            rope_kernel_v3<false, BACKWARD, NEED_DW><<<grid, threads, 0, stream>>>(a, unsigned(tokens));
        }
    } else {
        constexpr bool V2 = VERSION == 2;
        if (a.out_bhsd) {
            rope_kernel<V2, true, BACKWARD, NEED_DW><<<grid, threads, 0, stream>>>(a, rows, tiles);
        } else {
            rope_kernel<V2, false, BACKWARD, NEED_DW><<<grid, threads, 0, stream>>>(a, rows, tiles);
        }
    }
    return static_cast<int>(hipGetLastError());
}

template <int VERSION, bool BACKWARD>
int dispatch(const Args* args, hipStream_t stream) {
    if (!args) return hipErrorInvalidValue;
    if constexpr (BACKWARD) {
        if (args->q.dw || args->k.dw) return launch<VERSION, true, true>(*args, stream);
    }
    return launch<VERSION, BACKWARD, false>(*args, stream);
}
}  // namespace

extern "C" {
int bw_qknorm_rope_fwd_bf16(const Args* args, hipStream_t stream) {
    return dispatch<1, false>(args, stream);
}
int bw_qknorm_rope_fwd_v2_bf16(const Args* args, hipStream_t stream) {
    return dispatch<2, false>(args, stream);
}
int bw_qknorm_rope_bwd_bf16(const Args* args, hipStream_t stream) {
    return dispatch<1, true>(args, stream);
}
int bw_qknorm_rope_bwd_v2_bf16(const Args* args, hipStream_t stream) {
    return dispatch<2, true>(args, stream);
}
int bw_qknorm_rope_fwd_v3_bf16(const Args* args, hipStream_t stream) {
    return dispatch<3, false>(args, stream);
}
int bw_qknorm_rope_bwd_v3_bf16(const Args* args, hipStream_t stream) {
    return dispatch<3, true>(args, stream);
}
}
