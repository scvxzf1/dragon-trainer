// Anima, gfx936 Wave64. One block per row, 8 BF16 per thread (D=2048: 4 waves).
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <math.h>
#include <stdint.h>

namespace {
using BF = hip_bfloat16;
constexpr int kPack = 8;
constexpr int kWaves = 16;

struct Pack { BF v[kPack]; };
struct Codes { int8_t v[kPack]; };
static_assert(sizeof(Pack) == sizeof(uint4) && sizeof(Codes) == sizeof(uint2));

// Make ties-to-even explicit, independent of the toolchain's BF16 cast mode.
__device__ __forceinline__ BF rne(float x) {
    uint32_t bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        bits |= 0x00400000U;  // preserve NaNs
    else
        bits += 0x7fffU + ((bits >> 16) & 1U);
    const uint16_t hi = bits >> 16;
    BF out;
    __builtin_memcpy(&out, &hi, sizeof(hi));
    return out;
}

// Do not rely on a particular DTK hip_bfloat16 default constructor for
// absent shift/upstream or lanes outside the row.
__device__ __forceinline__ Pack zeros() {
    Pack p;
    __builtin_memset(&p, 0, sizeof(p));
    return p;
}

template <bool Aligned>
__device__ __forceinline__ Pack load(const BF* ptr, size_t offset, int count) {
    Pack p = zeros();
    if constexpr (Aligned) {
        if (count > 0) {
            uint4 bits = *reinterpret_cast<const uint4*>(ptr + offset);
            __builtin_memcpy(&p, &bits, sizeof(bits));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < kPack; ++j)
            if (j < count) p.v[j] = ptr[offset + j];
    }
    return p;
}

template <bool Aligned, typename T, typename P>
__device__ __forceinline__ void store(T* ptr, size_t offset, int count, P p) {
    if (count <= 0) return;
    if constexpr (!Aligned) {
        #pragma unroll
        for (int j = 0; j < kPack; ++j)
            if (j < count) ptr[offset + j] = p.v[j];
    } else if constexpr (sizeof(P) == sizeof(uint4)) {
        uint4 bits;
        __builtin_memcpy(&bits, &p, sizeof(bits));
        *reinterpret_cast<uint4*>(ptr + offset) = bits;
    } else {
        uint2 bits;
        __builtin_memcpy(&bits, &p, sizeof(bits));
        *reinterpret_cast<uint2*>(ptr + offset) = bits;
    }
}

template <bool Max, bool Pair, int Width>
__device__ __forceinline__ float2 shuffle_reduce(float2 v) {
    #pragma unroll
    for (int step = Width / 2; step; step >>= 1) {
        float other = __shfl_xor(v.x, step, 64);
        v.x = Max ? fmaxf(v.x, other) : v.x + other;
        if constexpr (Pair) v.y += __shfl_xor(v.y, step, 64);
    }
    return v;
}

// All waves finish the same reduction. Each invocation owns disjoint LDS,
// including the two simultaneous backward sums, so only one barrier is needed.
template <bool Max, bool Pair = false>
__device__ __forceinline__ float2 reduce(float2 v, float* first, float* second = nullptr) {
    const unsigned lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    v = shuffle_reduce<Max, Pair, 64>(v);
    if (blockDim.x == 64) return v;
    if (lane == 0) {
        first[wave] = v.x;
        if constexpr (Pair) second[wave] = v.y;
    }
    __syncthreads();
    if (blockDim.x == 256) {
        // D=2048: all four slots are populated, only two shuffle steps.
        v.x = first[lane & 3];
        if constexpr (Pair) v.y = second[lane & 3];
        return shuffle_reduce<Max, Pair, 4>(v);
    }
    const unsigned slot = lane & (kWaves - 1);
    const bool active = slot < (blockDim.x >> 6);
    v.x = active ? first[slot] : 0.0f;
    if constexpr (Pair) v.y = active ? second[slot] : 0.0f;
    return shuffle_reduce<Max, Pair, kWaves>(v);
}

struct Forward {
    const BF *x, *branch, *gate, *scale, *shift;
    BF* x_next;
    int8_t* q;
    float *s, *mean_out, *rstd_out;
    BF* y;
    float eps;
};

template <bool Aligned, bool Residual>
__global__ __launch_bounds__(1024)
void ln_mod_quant(Forward a, int dim, int tokens) {
    __shared__ float sums[kWaves], squares[kWaves], maxima[kWaves];
    const int row = blockIdx.x, col = threadIdx.x * kPack;
    const int count = Aligned ? (col < dim ? kPack : 0) : dim - col;
    const size_t i = size_t(row) * dim + col, m = size_t(row / tokens) * dim + col;
    Pack x = load<Aligned>(a.x, i, count);
    if constexpr (Residual) {
        const Pack branch = load<Aligned>(a.branch, i, count);
        const Pack gate = load<Aligned>(a.gate, m, count);
        #pragma unroll
        for (int j = 0; j < kPack; ++j)
            x.v[j] = rne(float(x.v[j]) + float(gate.v[j]) * float(branch.v[j]));
        store<Aligned>(a.x_next, i, count, x);
    }

    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPack; ++j)
        sum += float(x.v[j]);  // invalid lanes were zero-filled
    const float mean = reduce<false>({sum, 0.0f}, sums).x / dim;

    // Subtract before squaring. Re-mask the tail after centering.
    float centered[kPack], ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        centered[j] = j < count ? float(x.v[j]) - mean : 0.0f;
        ss += centered[j] * centered[j];
    }
    const float rstd = rsqrtf(reduce<false>({ss, 0.0f}, squares).x / dim + a.eps);
    if (col == 0) {
        if (a.mean_out) a.mean_out[row] = mean;
        if (a.rstd_out) a.rstd_out[row] = rstd;
    }

    const Pack scale = load<Aligned>(a.scale, m, count);
    const Pack shift = a.shift ? load<Aligned>(a.shift, m, count) : zeros();
    Pack y;
    float peak = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float z = centered[j] * rstd;
        y.v[j] = rne(z * (1.0f + float(scale.v[j])) + float(shift.v[j]));
        if (j < count) peak = fmaxf(peak, fabsf(float(y.v[j])));
    }
    if (a.y) store<Aligned>(a.y, i, count, y);
    const float amax = reduce<true>({peak, 0.0f}, maxima).x;
    const float multiplier = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (col == 0) a.s[row] = amax > 0.0f ? amax / 127.0f : 0.0f;
    Codes codes;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float q = rintf(float(y.v[j]) * multiplier);
        codes.v[j] = static_cast<int8_t>(fminf(fmaxf(q, -127.0f), 127.0f));
    }
    store<Aligned>(a.q, i, count, codes);
}

struct Backward {
    const BF *x, *dy, *scale;
    const float *mean_in, *rstd_in;
    const BF *dx_next, *gate, *branch;
    BF *dx, *dbranch;
    float *dscale, *dshift, *dgate;
};

// X is the rounded X_NEXT for a fused residual. Only dgate reads branch.
template <bool Aligned, bool Train>
__global__ __launch_bounds__(1024)
void ln_mod_bwd(Backward a, int dim, int tokens) {
    __shared__ float sums[kWaves], dots[kWaves];
    const int row = blockIdx.x, col = threadIdx.x * kPack;
    const int count = Aligned ? (col < dim ? kPack : 0) : dim - col;
    const size_t i = size_t(row) * dim + col, m = size_t(row / tokens) * dim + col;
    const float mean = a.mean_in[row], rstd = a.rstd_in[row];
    const Pack x = load<Aligned>(a.x, i, count);
    const Pack dy = load<Aligned>(a.dy, i, count);
    const Pack scale = load<Aligned>(a.scale, m, count);
    float xhat[kPack], g[kPack];
    float2 local{0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        xhat[j] = (float(x.v[j]) - mean) * rstd;
        g[j] = float(dy.v[j]) * (1.0f + float(scale.v[j]));
        if (j < count) {
            local.x += g[j];
            local.y += g[j] * xhat[j];
            if constexpr (Train) {
                if (a.dscale) atomicAdd(a.dscale + m + j, float(dy.v[j]) * xhat[j]);
                if (a.dshift) atomicAdd(a.dshift + m + j, float(dy.v[j]));
            }
        }
    }
    const float2 both = reduce<false, true>(local, sums, dots);
    if (count <= 0) return;
    const float sum_g = both.x / dim, sum_gx = both.y / dim;
    const Pack next = a.dx_next ? load<Aligned>(a.dx_next, i, count) : zeros();
    const Pack gate = a.dbranch ? load<Aligned>(a.gate, m, count) : zeros();
    const Pack branch = Train && a.dgate ? load<Aligned>(a.branch, i, count) : zeros();
    Pack dx, dbranch;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float dx_ln = rstd * (g[j] - sum_g - xhat[j] * sum_gx);
        float total = dx_ln + float(next.v[j]);
        dx.v[j] = rne(total);
        if (a.dbranch) dbranch.v[j] = rne(total * float(gate.v[j]));
        if constexpr (Train) {
            if (a.dgate && j < count) atomicAdd(a.dgate + m + j, total * float(branch.v[j]));
        }
    }
    store<Aligned>(a.dx, i, count, dx);
    if (a.dbranch) store<Aligned>(a.dbranch, i, count, dbranch);
}

inline bool valid(int rows, int dim, int tokens, int batch) {
    return rows > 0 && dim > 0 && dim <= kPack * 64 * kWaves &&
           batch > 0 && tokens > 0 && int64_t(tokens) * batch == rows;
}

inline int threads(int dim) { return ((dim + 511) / 512) * 64; }

template <typename... Ptr>
inline bool aligned16(Ptr... ptr) {
    return ((reinterpret_cast<uintptr_t>(ptr) | ...) & 15U) == 0;
}

template <bool Residual>
int forward(Forward a, int rows, int dim, int tokens, int batch, hipStream_t stream) {
    if (!valid(rows, dim, tokens, batch) || !a.x || !a.scale || !a.q || !a.s ||
        !isfinite(a.eps) || a.eps <= 0.0f || (Residual && (!a.branch || !a.gate || !a.x_next)))
        return hipErrorInvalidValue;
    if (dim % kPack == 0) {
        if (!aligned16(a.x, a.branch, a.gate, a.scale, a.shift, a.x_next, a.y) ||
            (reinterpret_cast<uintptr_t>(a.q) & 7U)) return hipErrorInvalidValue;
        ln_mod_quant<true, Residual><<<rows, threads(dim), 0, stream>>>(a, dim, tokens);
    } else {
        ln_mod_quant<false, Residual><<<rows, threads(dim), 0, stream>>>(a, dim, tokens);
    }
    return int(hipGetLastError());
}

template <bool Aligned>
void backward(Backward a, int rows, int dim, int tokens, hipStream_t stream) {
    if (a.dscale || a.dshift || a.dgate)
        ln_mod_bwd<Aligned, true><<<rows, threads(dim), 0, stream>>>(a, dim, tokens);
    else
        ln_mod_bwd<Aligned, false><<<rows, threads(dim), 0, stream>>>(a, dim, tokens);
}
}  // namespace

extern "C" int bw_ln_mod_quant_rw_bf16(
    const BF* x, const BF* scale, const BF* shift, int8_t* q, float* s,
    float* mean_out, float* rstd_out, BF* y,
    int rows, int dim, int tokens, int batch, float eps, hipStream_t stream) {
    return forward<false>({x, nullptr, nullptr, scale, shift, nullptr, q, s, mean_out, rstd_out, y, eps},
                          rows, dim, tokens, batch, stream);
}

extern "C" int bw_res_gate_ln_mod_quant_rw_bf16(
    const BF* x, const BF* branch, const BF* gate, const BF* scale, const BF* shift,
    BF* x_next, int8_t* q, float* s, float* mean_out, float* rstd_out, BF* y,
    int rows, int dim, int tokens, int batch, float eps, hipStream_t stream) {
    return forward<true>({x, branch, gate, scale, shift, x_next, q, s, mean_out, rstd_out, y, eps},
                         rows, dim, tokens, batch, stream);
}

extern "C" int bw_ln_mod_bwd_bf16(
    const BF* x, const BF* dy, const BF* scale, const float* mean_in, const float* rstd_in,
    const BF* dx_next, const BF* gate, const BF* branch, BF* dx, BF* dbranch,
    float* dscale, float* dshift, float* dgate,
    int rows, int dim, int tokens, int batch, hipStream_t stream) {
    if (!valid(rows, dim, tokens, batch) || !x || !dy || !scale || !mean_in || !rstd_in ||
        !dx || (dbranch && !gate) || (dgate && (!gate || !branch))) return hipErrorInvalidValue;
    Backward a{x, dy, scale, mean_in, rstd_in, dx_next, gate, branch, dx, dbranch, dscale, dshift, dgate};
    if (dim % kPack == 0) {
        if (!aligned16(x, dy, scale, dx_next, gate, branch, dx, dbranch)) return hipErrorInvalidValue;
        backward<true>(a, rows, dim, tokens, stream);
    } else {
        backward<false>(a, rows, dim, tokens, stream);
    }
    return int(hipGetLastError());
}
