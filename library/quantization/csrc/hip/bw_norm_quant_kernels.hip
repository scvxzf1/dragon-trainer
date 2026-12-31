// Hygon BW (gfx936), Wave64. One block per row, one register pack per lane.
// The two reductions in forward use disjoint LDS so no reuse barrier is needed.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <math.h>
#include <stdint.h>

namespace {
using BF = hip_bfloat16;
constexpr int kPack = 8;
constexpr int kWaves = 16;  // 8192 / (64 * 8)

struct Pack {
    BF v[kPack];
};
struct Quant {
    int8_t v[kPack];
};
static_assert(sizeof(Pack) == sizeof(uint4) && sizeof(Quant) == sizeof(uint2));

struct Layout {
    const int32_t* ids;
    int dim, tokens, batch;

    __device__ __forceinline__ size_t mod_offset(int row, int col) const {
        int sample = ids ? ids[row] : row / tokens;
        // Uniform across the CTA. Fail before a bad ID can address another allocation.
        if (static_cast<unsigned>(sample) >= static_cast<unsigned>(batch)) __builtin_trap();
        return size_t(sample) * dim + col;
    }
};

// No alignment branch for widths divisible by eight. For odd row strides,
// still vectorize aligned packs (e.g. W), masking only unaligned or short packs.
template <bool Aligned>
__device__ __forceinline__ Pack load(const BF* ptr, size_t offset, int count) {
    Pack a{};
    if (count <= 0) return a;
    if (Aligned || (count >= kPack && (uintptr_t(ptr + offset) & 15) == 0)) {
        uint4 bits = *reinterpret_cast<const uint4*>(ptr + offset);
        __builtin_memcpy(&a, &bits, sizeof(bits));
    } else {
        #pragma unroll
        for (int j = 0; j < kPack; ++j)
            if (j < count) a.v[j] = ptr[offset + j];
    }
    return a;
}

template <bool Aligned, typename T, typename V>
__device__ __forceinline__ void store(T* ptr, size_t offset, int count, V a) {
    if (count <= 0) return;
    if (Aligned || (count >= kPack && (uintptr_t(ptr + offset) & (sizeof(V) - 1)) == 0)) {
        if constexpr (sizeof(V) == sizeof(uint4)) {
            uint4 bits;
            __builtin_memcpy(&bits, &a, sizeof(bits));
            *reinterpret_cast<uint4*>(ptr + offset) = bits;
        } else {
            uint2 bits;
            __builtin_memcpy(&bits, &a, sizeof(bits));
            *reinterpret_cast<uint2*>(ptr + offset) = bits;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < kPack; ++j)
            if (j < count) ptr[offset + j] = a.v[j];
    }
}

template <bool Max>
__device__ __forceinline__ float reduce(float x, float* partial) {
    const int lane = threadIdx.x & 63;
    #pragma unroll
    for (int step = 32; step; step >>= 1) {
        float other = __shfl_xor(x, step, 64);
        x = Max ? fmaxf(x, other) : x + other;
    }
    if (lane == 0) partial[threadIdx.x >> 6] = x;
    __syncthreads();
    // All waves compute the same result. Zero pads both sum and absmax.
    const unsigned slot = lane & (kWaves - 1);
    x = slot < (blockDim.x >> 6) ? partial[slot] : 0.0f;
    #pragma unroll
    for (int step = kWaves / 2; step; step >>= 1) {
        float other = __shfl_xor(x, step, 64);
        x = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

__device__ __forceinline__ Pack residual(Pack x, Pack branch, Pack gate) {
    #pragma unroll
    for (int j = 0; j < kPack; ++j)
        x.v[j] = BF(float(x.v[j]) + float(gate.v[j]) * float(branch.v[j]));
    return x;
}

struct Forward {
    const BF *x, *out, *gate, *weight, *scale, *shift;
    BF *x_next, *y;
    int8_t* q;
    float *s, *stats;
    float eps, w_off;
};

template <bool Aligned, bool Residual>
__global__ __launch_bounds__(1024)
void norm_mod_quant(Forward a, Layout l) {
    __shared__ float squares[kWaves], maxima[kWaves];
    const int row = blockIdx.x, col = threadIdx.x * kPack;
    const int count = l.dim - col;
    const size_t i = size_t(row) * l.dim + col, m = l.mod_offset(row, col);
    Pack x = load<Aligned>(a.x, i, count);
    if constexpr (Residual) {
        x = residual(x, load<Aligned>(a.out, i, count), load<Aligned>(a.gate, m, count));
        store<Aligned>(a.x_next, i, count, x);
    }
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float v = float(x.v[j]);
        sum += v * v;
    }
    const float inv = rsqrtf(reduce<false>(sum, squares) / l.dim + a.eps);
    if (!col) a.stats[row] = inv;

    const Pack w = a.weight ? load<Aligned>(a.weight, col, count) : Pack{};
    const Pack scale = load<Aligned>(a.scale, m, count);
    const Pack shift = a.shift ? load<Aligned>(a.shift, m, count) : Pack{};
    Pack y;
    float peak = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float z = float(x.v[j]) * inv;
        if (a.weight) z *= float(w.v[j]) + a.w_off;
        // Match norm_mod.py -> bw_quant_rw_bf16 even when Y is not emitted.
        y.v[j] = BF(z * (1.0f + float(scale.v[j])) + float(shift.v[j]));
        peak = fmaxf(peak, fabsf(float(y.v[j])));
    }
    if (a.y) store<Aligned>(a.y, i, count, y);
    const float amax = reduce<true>(peak, maxima);
    const float multiplier = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (!col) a.s[row] = amax / 127.0f;
    Quant q;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float t = rintf(float(y.v[j]) * multiplier);
        q.v[j] = static_cast<int8_t>(fminf(fmaxf(t, -127.0f), 127.0f));
    }
    store<Aligned>(a.q, i, count, q);
}

struct Backward {
    const BF *x, *dy, *weight, *scale, *dx_next, *gate, *out;
    const float* stats;
    BF *dx, *dout;
    float *dw, *ds, *dh, *dg;
    float w_off;
};

// x is the saved BF16 X_NEXT for norm2. Only dgate needs the original OUT.
template <bool Aligned, bool Train>
__global__ __launch_bounds__(1024)
void norm_mod_bwd(Backward a, Layout l) {
    __shared__ float partial[kWaves];
    const int row = blockIdx.x, col = threadIdx.x * kPack;
    const int count = l.dim - col;
    const size_t i = size_t(row) * l.dim + col, m = l.mod_offset(row, col);
    const float inv = a.stats[row];
    const Pack x = load<Aligned>(a.x, i, count);
    const Pack dy = load<Aligned>(a.dy, i, count);
    const Pack w = a.weight ? load<Aligned>(a.weight, col, count) : Pack{};
    const Pack scale = load<Aligned>(a.scale, m, count);
    float z[kPack], grad[kPack], dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        z[j] = float(x.v[j]) * inv;
        float weight = a.weight ? float(w.v[j]) + a.w_off : 1.0f;
        float g = float(dy.v[j]) * (1.0f + float(scale.v[j]));
        grad[j] = g * weight;
        dot += grad[j] * z[j];
        if constexpr (Train) {
            if (j < count) {
                if (a.dw) atomicAdd(a.dw + col + j, g * z[j]);
                if (a.ds) atomicAdd(a.ds + m + j, float(dy.v[j]) * (z[j] * weight));
                if (a.dh) atomicAdd(a.dh + m + j, float(dy.v[j]));
            }
        }
    }
    const float projection = reduce<false>(dot, partial) / l.dim;
    if (count <= 0) return;
    const Pack upstream = a.dx_next ? load<Aligned>(a.dx_next, i, count) : Pack{};
    const Pack gate = a.dout ? load<Aligned>(a.gate, m, count) : Pack{};
    const Pack out = Train && a.dg ? load<Aligned>(a.out, i, count) : Pack{};
    Pack dx, dout;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        float g = inv * (grad[j] - z[j] * projection) + float(upstream.v[j]);
        dx.v[j] = BF(g);
        if (a.dout) dout.v[j] = BF(g * float(gate.v[j]));
        if constexpr (Train) {
            if (a.dg && j < count) atomicAdd(a.dg + m + j, g * float(out.v[j]));
        }
    }
    store<Aligned>(a.dx, i, count, dx);
    if (a.dout) store<Aligned>(a.dout, i, count, dout);
}

template <bool Aligned, bool Back>
__global__ __launch_bounds__(1024)
void res_gate(const BF* x, const BF* out, const BF* gate, BF* y, float* dg, Layout l) {
    const int row = blockIdx.x, col = threadIdx.x * kPack;
    const int count = l.dim - col;
    if (count <= 0) return;
    const size_t i = size_t(row) * l.dim + col, m = l.mod_offset(row, col);
    Pack v = load<Aligned>(x, i, count);
    const Pack g = load<Aligned>(gate, m, count);
    if constexpr (Back) {
        const Pack branch = dg ? load<Aligned>(out, i, count) : Pack{};
        #pragma unroll
        for (int j = 0; j < kPack; ++j) {
            if (dg && j < count) atomicAdd(dg + m + j, float(v.v[j]) * float(branch.v[j]));
            v.v[j] = BF(float(v.v[j]) * float(g.v[j]));
        }
    } else {
        v = residual(v, load<Aligned>(out, i, count), g);
    }
    store<Aligned>(y, i, count, v);
}

inline int threads(int dim) { return ((dim + 511) / 512) * 64; }

inline bool valid(int rows, Layout l) {
    return rows > 0 && l.dim > 0 && l.dim <= kWaves * 64 * kPack && l.batch > 0 &&
           (l.ids || (l.tokens > 0 && int64_t(l.batch) * l.tokens == rows));
}

template <bool Residual>
int forward(Forward a, Layout l, int rows, hipStream_t stream) {
    if (!valid(rows, l) || !a.x || !a.scale || !a.q || !a.s || !a.stats ||
        (Residual && (!a.out || !a.gate || !a.x_next))) return hipErrorInvalidValue;
    if (l.dim % kPack == 0)
        norm_mod_quant<true, Residual><<<rows, threads(l.dim), 0, stream>>>(a, l);
    else
        norm_mod_quant<false, Residual><<<rows, threads(l.dim), 0, stream>>>(a, l);
    return int(hipGetLastError());
}

template <bool Aligned>
void backward(Backward a, Layout l, int rows, hipStream_t stream) {
    if (a.dw || a.ds || a.dh || a.dg)
        norm_mod_bwd<Aligned, true><<<rows, threads(l.dim), 0, stream>>>(a, l);
    else
        norm_mod_bwd<Aligned, false><<<rows, threads(l.dim), 0, stream>>>(a, l);
}

template <bool Back>
int res(const BF* x, const BF* out, const BF* gate, BF* y, float* dg,
        Layout l, int rows, hipStream_t stream) {
    if (!valid(rows, l) || !x || !gate || !y || ((!Back || dg) && !out)) return hipErrorInvalidValue;
    if (l.dim % kPack == 0)
        res_gate<true, Back><<<rows, threads(l.dim), 0, stream>>>(x, out, gate, y, dg, l);
    else
        res_gate<false, Back><<<rows, threads(l.dim), 0, stream>>>(x, out, gate, y, dg, l);
    return int(hipGetLastError());
}
}  // namespace

// For D divisible by 8, BF16 and INT8 buffers must be aligned to 16 and 8
// bytes respectively. Non-null parameter gradients accumulate into FP32.
extern "C" {
int bw_norm_mod_quant_rw_bf16(
    const BF* x, const BF* w, const BF* scale, const BF* shift, const int32_t* ids,
    int8_t* q, float* s, float* stats, BF* y,
    int rows, int dim, int tokens, int batch, float eps, float w_off, hipStream_t stream) {
    return forward<false>({x, nullptr, nullptr, w, scale, shift, nullptr, y, q, s, stats, eps, w_off},
                          {ids, dim, tokens, batch}, rows, stream);
}

int bw_res_gate_norm_mod_quant_rw_bf16(
    const BF* x, const BF* out, const BF* gate, const BF* w, const BF* scale, const BF* shift,
    const int32_t* ids, BF* x_next, int8_t* q, float* s, float* stats, BF* y,
    int rows, int dim, int tokens, int batch, float eps, float w_off, hipStream_t stream) {
    return forward<true>({x, out, gate, w, scale, shift, x_next, y, q, s, stats, eps, w_off},
                         {ids, dim, tokens, batch}, rows, stream);
}

int bw_norm_mod_bwd_fast_bf16(
    const BF* x, const BF* dy, const BF* w, const BF* scale, const float* stats,
    const BF* dx_next, const BF* gate, const BF* out, const int32_t* ids,
    BF* dx, BF* dout, float* dw, float* ds, float* dh, float* dg,
    int rows, int dim, int tokens, int batch, float w_off, hipStream_t stream) {
    Layout l{ids, dim, tokens, batch};
    if (!valid(rows, l) || !x || !dy || !scale || !stats || !dx || (dw && !w) ||
        (dout && !gate) || (dg && (!out || !gate))) return hipErrorInvalidValue;
    Backward a{x, dy, w, scale, dx_next, gate, out, stats, dx, dout, dw, ds, dh, dg, w_off};
    if (dim % kPack == 0) backward<true>(a, l, rows, stream);
    else backward<false>(a, l, rows, stream);
    return int(hipGetLastError());
}

int bw_res_gate_fwd_bf16(
    const BF* x, const BF* out, const BF* gate, const int32_t* ids, BF* y,
    int rows, int dim, int tokens, int batch, hipStream_t stream) {
    return res<false>(x, out, gate, y, nullptr, {ids, dim, tokens, batch}, rows, stream);
}

int bw_res_gate_bwd_bf16(
    const BF* dy, const BF* out, const BF* gate, const int32_t* ids, BF* dout, float* dg,
    int rows, int dim, int tokens, int batch, hipStream_t stream) {
    return res<true>(dy, out, gate, dout, dg, {ids, dim, tokens, batch}, rows, stream);
}
}  // extern "C"
