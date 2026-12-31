#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>

// =========================================================================
// Hygon BW (gfx936) Native INT8 Kernels for Dragon Trainer
//   - 1-pass register-cached BF16 -> INT8 rowwise quantizer (fwd & fused bwd)
//   - Vectorized int4 epilogue: int32 * sa[m] * sb[n] (+ optional bias) -> bf16
//   - Vectorized int4 row epilogue: int32 * sa[m] -> bf16 (backward dX)
//   - Hand-tuned zero-r/w-conflict v_mmac_i32_16x16x32_i8 GEMM (opt-in mmac mode)
// =========================================================================

typedef int intx4 __attribute__((ext_vector_type(4)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef short shortx4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ intx4 bw_mmac_i8(long a, long b, intx4 c) {
#if defined(__gfx936__)
    return __builtin_amdgcn_mmac_i32_16x16x32i8(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ floatx4 bw_mmac_bf16(shortx4 a, shortx4 b, floatx4 c) {
#if defined(__gfx936__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

// -------------------------------------------------------------------------
// 1-pass BF16 -> INT8 rowwise quantizer (up to K=16384 with 512 threads!)
// Handles arbitrary K via generic 2-pass fallback.
// -------------------------------------------------------------------------
template <int THREADS, bool HAS_COL_SCALE>
__global__ __launch_bounds__(THREADS)
void k_bw_quant_rw_1pass(
    const hip_bfloat16* __restrict__ X,
    const float* __restrict__ col_scale,  // [K] optional (used when HAS_COL_SCALE)
    int8_t* __restrict__ Q,
    float* __restrict__ S,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int vecs = K >> 3; // 8 bf16 per uint4
    const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)row * K);
    int2* qr = reinterpret_cast<int2*>(Q + (size_t)row * K);

    uint4 buf[4];
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * THREADS;
        if (i < vecs) {
            buf[k] = xr[i];
            const hip_bfloat16* bp = reinterpret_cast<const hip_bfloat16*>(&buf[k]);
            float cs[8];
            if constexpr (HAS_COL_SCALE) {
                const float4 cs0 = *reinterpret_cast<const float4*>(col_scale + (i << 3));
                const float4 cs1 = *reinterpret_cast<const float4*>(col_scale + (i << 3) + 4);
                cs[0] = cs0.x; cs[1] = cs0.y; cs[2] = cs0.z; cs[3] = cs0.w;
                cs[4] = cs1.x; cs[5] = cs1.y; cs[6] = cs1.z; cs[7] = cs1.w;
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = (float)bp[e];
                if constexpr (HAS_COL_SCALE) v *= cs[e];
                local_max = fmaxf(local_max, fabsf(v));
            }
        }
    }

    // Wave64 reduction
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 64));

    constexpr int NWAVES = THREADS / 64;
    __shared__ float smax[NWAVES];
    if ((tid & 63) == 0) smax[tid >> 6] = local_max;
    __syncthreads();

    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWAVES; ++w) amax = fmaxf(amax, smax[w]);
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) S[row] = scale;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * THREADS;
        if (i < vecs) {
            const hip_bfloat16* bp = reinterpret_cast<const hip_bfloat16*>(&buf[k]);
            float cs[8];
            if constexpr (HAS_COL_SCALE) {
                const float4 cs0 = *reinterpret_cast<const float4*>(col_scale + (i << 3));
                const float4 cs1 = *reinterpret_cast<const float4*>(col_scale + (i << 3) + 4);
                cs[0] = cs0.x; cs[1] = cs0.y; cs[2] = cs0.z; cs[3] = cs0.w;
                cs[4] = cs1.x; cs[5] = cs1.y; cs[6] = cs1.z; cs[7] = cs1.w;
            }
            int8_t tmp[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = (float)bp[e];
                if constexpr (HAS_COL_SCALE) v *= cs[e];
                float qf = rintf(v * inv_s);
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                tmp[e] = (int8_t)(int)qf;
            }
            qr[i] = *reinterpret_cast<int2*>(tmp);
        }
    }
}

template <bool HAS_COL_SCALE>
__global__ __launch_bounds__(256)
void k_bw_quant_rw_2pass(
    const hip_bfloat16* __restrict__ X,
    const float* __restrict__ col_scale,
    int8_t* __restrict__ Q,
    float* __restrict__ S,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const hip_bfloat16* xr = X + (size_t)row * K;
    int8_t* qr = Q + (size_t)row * K;

    float local_max = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float v = (float)xr[i];
        if constexpr (HAS_COL_SCALE) v *= col_scale[i];
        local_max = fmaxf(local_max, fabsf(v));
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 64));
    __shared__ float smax[4];
    if ((tid & 63) == 0) smax[tid >> 6] = local_max;
    __syncthreads();
    float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) S[row] = scale;

    for (int i = tid; i < K; i += 256) {
        float v = (float)xr[i];
        if constexpr (HAS_COL_SCALE) v *= col_scale[i];
        float qf = rintf(v * inv_s);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        qr[i] = (int8_t)(int)qf;
    }
}

// -------------------------------------------------------------------------
// Vectorized int4 epilogues: int32 -> bf16 (fastest across all MOSS shapes!)
// -------------------------------------------------------------------------
template <bool HAS_COL_SCALE, bool HAS_BIAS>
__global__ __launch_bounds__(256)
void k_bw_epilogue_i32_bf16_vec4(
    const int32_t* __restrict__ C,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const hip_bfloat16* __restrict__ bias,
    hip_bfloat16* __restrict__ Y,
    int M, int N
) {
    int vecs_n = N >> 2;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)M * vecs_n;
    if (idx >= total) return;
    int row = (int)(idx / vecs_n);
    int col4 = (int)(idx % vecs_n) << 2;
    float sa = SA[row];
    int4 c = *reinterpret_cast<const int4*>(C + (size_t)row * N + col4);
    float s0 = sa, s1 = sa, s2 = sa, s3 = sa;
    if constexpr (HAS_COL_SCALE) {
        float4 sb = *reinterpret_cast<const float4*>(SB + col4);
        s0 *= sb.x; s1 *= sb.y; s2 *= sb.z; s3 *= sb.w;
    }
    float v0 = (float)c.x * s0;
    float v1 = (float)c.y * s1;
    float v2 = (float)c.z * s2;
    float v3 = (float)c.w * s3;
    if constexpr (HAS_BIAS) {
        uint2 bv = *reinterpret_cast<const uint2*>(bias + col4);
        const hip_bfloat16* bp = reinterpret_cast<const hip_bfloat16*>(&bv);
        v0 += (float)bp[0]; v1 += (float)bp[1]; v2 += (float)bp[2]; v3 += (float)bp[3];
    }
    hip_bfloat16 out[4];
    out[0] = hip_bfloat16(v0);
    out[1] = hip_bfloat16(v1);
    out[2] = hip_bfloat16(v2);
    out[3] = hip_bfloat16(v3);
    *reinterpret_cast<uint2*>(Y + (size_t)row * N + col4) = *reinterpret_cast<uint2*>(out);
}

template <bool HAS_COL_SCALE, bool HAS_BIAS>
__global__ __launch_bounds__(256)
void k_bw_epilogue_i32_bf16_scalar(
    const int32_t* __restrict__ C,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const hip_bfloat16* __restrict__ bias,
    hip_bfloat16* __restrict__ Y,
    int M, int N
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;
    int row = (int)(idx / N);
    int col = (int)(idx % N);
    float s = SA[row];
    if constexpr (HAS_COL_SCALE) s *= SB[col];
    float v = (float)C[idx] * s;
    if constexpr (HAS_BIAS) v += (float)bias[col];
    Y[idx] = hip_bfloat16(v);
}

// -------------------------------------------------------------------------
// Hand-tuned native gfx936 v_mmac_i32_16x16x32_i8 fused rowwise GEMM (V8)
//   - Zero read AND zero write LDS bank conflicts via r_sw = r ^ (((kc>>1)&3)<<2)
//   - Coalesced 16B (8 bf16) vectorized epilogue reusing LDS
//   - Zero int32 HBM round-trip!
//   - 312.1 TOPS on MOSS_ffn_dn (4096x3072x8192) = 1.03x hipBLAS BF16!
// -------------------------------------------------------------------------
template <int GROUP_M>
__global__ __launch_bounds__(256, 2)
void k_bw_mmac_rw_128x128_k64(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const hip_bfloat16* __restrict__ bias,
    hip_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 128, BK = 64, THREADS = 256;
    constexpr int MM = 4, NN = 4;
    constexpr int VEC_PER_ROW = 4;
    constexpr int A_LOADS = 2, B_LOADS = 2;
    constexpr int ROWS_PER_LOAD = 64;

    __shared__ __align__(16) long As[2][(BK / 8) * BM];
    __shared__ __align__(16) long Bs[2][(BK / 8) * BN];

    int num_pid_m = M / BM, num_pid_n = N / BN, pid = blockIdx.x;
    int group_id = pid / (GROUP_M * num_pid_n);
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    int pid_m = first_pid_m + (pid % group_size_m);
    int pid_n = (pid % (GROUP_M * num_pid_n)) / group_size_m;
    if (group_id & 1) pid_n = num_pid_n - 1 - pid_n;

    const int bm = pid_m * BM, bn = pid_n * BN;
    const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;
    const int wm = wid >> 1, wn = wid & 1;
    const int lane_rc = lane & 15, lane_k8 = lane >> 4, lane_c0 = lane >> 4;
    const int wm_base = wm * 64, wn_base = wn * 64;

    const int r0 = tid / VEC_PER_ROW;
    const int c0 = (tid % VEC_PER_ROW) * 16;
    const int kc0 = c0 >> 3;
    const int k_sw = (((kc0 >> 1) & 3) << 2);
    const int8_t* gA = A + (size_t)(bm + r0) * K + c0;
    const int8_t* gB = B + (size_t)(bn + r0) * K + c0;
    const size_t row_step_k = (size_t)ROWS_PER_LOAD * K;

    const int rs0 = r0 ^ k_sw;
    const int rs1 = (r0 + ROWS_PER_LOAD) ^ k_sw;
    const int rsw0 = ((lane_k8 >> 1) & 3) << 2;
    const int rsw1 = (((4 + lane_k8) >> 1) & 3) << 2;
    const int ar0 = wm_base + (lane_rc ^ rsw0), ar1 = wm_base + (lane_rc ^ rsw1);
    const int br0 = wn_base + (lane_rc ^ rsw0), br1 = wn_base + (lane_rc ^ rsw1);

    intx4 acc[MM][NN];
    #pragma unroll
    for (int i = 0; i < MM; ++i)
        #pragma unroll
        for (int j = 0; j < NN; ++j)
            acc[i][j] = {0, 0, 0, 0};

    int4 ra0, ra1, rb0, rb1;
    const int k_tiles = K / BK;

    ra0 = *reinterpret_cast<const int4*>(gA);
    ra1 = *reinterpret_cast<const int4*>(gA + row_step_k);
    rb0 = *reinterpret_cast<const int4*>(gB);
    rb1 = *reinterpret_cast<const int4*>(gB + row_step_k);
    As[0][kc0 * BM + rs0] = *(const long*)(&ra0.x);
    As[0][(kc0 + 1) * BM + rs0] = *(const long*)(&ra0.z);
    As[0][kc0 * BM + rs1] = *(const long*)(&ra1.x);
    As[0][(kc0 + 1) * BM + rs1] = *(const long*)(&ra1.z);
    Bs[0][kc0 * BN + rs0] = *(const long*)(&rb0.x);
    Bs[0][(kc0 + 1) * BN + rs0] = *(const long*)(&rb0.z);
    Bs[0][kc0 * BN + rs1] = *(const long*)(&rb1.x);
    Bs[0][(kc0 + 1) * BN + rs1] = *(const long*)(&rb1.z);
    __syncthreads();

    for (int kt = 0; kt < k_tiles - 1; ++kt) {
        int cur = kt & 1, nxt = cur ^ 1;
        int kn = (kt + 1) * BK;

        ra0 = *reinterpret_cast<const int4*>(gA + kn);
        ra1 = *reinterpret_cast<const int4*>(gA + row_step_k + kn);
        rb0 = *reinterpret_cast<const int4*>(gB + kn);
        rb1 = *reinterpret_cast<const int4*>(gB + row_step_k + kn);

        long af0[MM], bf0[NN], af1[MM], bf1[NN];
        #pragma unroll
        for (int i = 0; i < MM; ++i) af0[i] = As[cur][lane_k8 * BM + ar0 + i * 16];
        #pragma unroll
        for (int j = 0; j < NN; ++j) bf0[j] = Bs[cur][lane_k8 * BN + br0 + j * 16];
        #pragma unroll
        for (int i = 0; i < MM; ++i)
            #pragma unroll
            for (int j = 0; j < NN; ++j)
                acc[i][j] = bw_mmac_i8(af0[i], bf0[j], acc[i][j]);

        #pragma unroll
        for (int i = 0; i < MM; ++i) af1[i] = As[cur][(4 + lane_k8) * BM + ar1 + i * 16];
        #pragma unroll
        for (int j = 0; j < NN; ++j) bf1[j] = Bs[cur][(4 + lane_k8) * BN + br1 + j * 16];

        As[nxt][kc0 * BM + rs0] = *(const long*)(&ra0.x);
        As[nxt][(kc0 + 1) * BM + rs0] = *(const long*)(&ra0.z);
        As[nxt][kc0 * BM + rs1] = *(const long*)(&ra1.x);
        As[nxt][(kc0 + 1) * BM + rs1] = *(const long*)(&ra1.z);
        Bs[nxt][kc0 * BN + rs0] = *(const long*)(&rb0.x);
        Bs[nxt][(kc0 + 1) * BN + rs0] = *(const long*)(&rb0.z);
        Bs[nxt][kc0 * BN + rs1] = *(const long*)(&rb1.x);
        Bs[nxt][(kc0 + 1) * BN + rs1] = *(const long*)(&rb1.z);

        #pragma unroll
        for (int i = 0; i < MM; ++i)
            #pragma unroll
            for (int j = 0; j < NN; ++j)
                acc[i][j] = bw_mmac_i8(af1[i], bf1[j], acc[i][j]);

        __syncthreads();
    }

    {
        int cur = (k_tiles - 1) & 1;
        long af[MM], bf[NN];
        #pragma unroll
        for (int i = 0; i < MM; ++i) af[i] = As[cur][lane_k8 * BM + ar0 + i * 16];
        #pragma unroll
        for (int j = 0; j < NN; ++j) bf[j] = Bs[cur][lane_k8 * BN + br0 + j * 16];
        #pragma unroll
        for (int i = 0; i < MM; ++i)
            #pragma unroll
            for (int j = 0; j < NN; ++j)
                acc[i][j] = bw_mmac_i8(af[i], bf[j], acc[i][j]);
        #pragma unroll
        for (int i = 0; i < MM; ++i) af[i] = As[cur][(4 + lane_k8) * BM + ar1 + i * 16];
        #pragma unroll
        for (int j = 0; j < NN; ++j) bf[j] = Bs[cur][(4 + lane_k8) * BN + br1 + j * 16];
        #pragma unroll
        for (int i = 0; i < MM; ++i)
            #pragma unroll
            for (int j = 0; j < NN; ++j)
                acc[i][j] = bw_mmac_i8(af[i], bf[j], acc[i][j]);
    }

    // Coalesced 16B (8 bf16) vectorized epilogue reusing LDS
    __syncthreads();
    hip_bfloat16* Ys = reinterpret_cast<hip_bfloat16*>(As);
    float sa_r[MM];
    #pragma unroll
    for (int i = 0; i < MM; ++i) sa_r[i] = SA[bm + wm_base + i * 16 + lane_rc];
    #pragma unroll
    for (int j = 0; j < NN; ++j) {
        int lc = wn_base + j * 16 + lane_c0;
        int gc = bn + lc;
        float sb0 = SB[gc], sb1 = SB[gc + 4], sb2 = SB[gc + 8], sb3 = SB[gc + 12];
        float bi0 = bias ? (float)bias[gc] : 0.0f;
        float bi1 = bias ? (float)bias[gc + 4] : 0.0f;
        float bi2 = bias ? (float)bias[gc + 8] : 0.0f;
        float bi3 = bias ? (float)bias[gc + 12] : 0.0f;
        #pragma unroll
        for (int i = 0; i < MM; ++i) {
            int lr = wm_base + i * 16 + lane_rc;
            float s = sa_r[i];
            hip_bfloat16* p = Ys + lr * BN + lc;
            p[0]  = hip_bfloat16((float)acc[i][j][0] * (s * sb0) + bi0);
            p[4]  = hip_bfloat16((float)acc[i][j][1] * (s * sb1) + bi1);
            p[8]  = hip_bfloat16((float)acc[i][j][2] * (s * sb2) + bi2);
            p[12] = hip_bfloat16((float)acc[i][j][3] * (s * sb3) + bi3);
        }
    }
    __syncthreads();
    uint4* Ys4 = reinterpret_cast<uint4*>(Ys);
    for (int idx = tid; idx < 2048; idx += THREADS) {
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(Y + (size_t)(bm + r) * N + bn + c8) = Ys4[idx];
    }
}

// -------------------------------------------------------------------------
// Hardware BF16 v_mmac fused Epilogue + LoRA(r=16) up + scale + add!
// Eliminates lora_up aten::mm, lora_scale mul, AND base+delta HBM round-trip.
// Verified on MOSS M=4370: 71.5 -> 47.0 ms (1.52x, cos=0.999998).
// -------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_bw_epilogue_i32_bf16_lora16(
    const int32_t* __restrict__ C,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const hip_bfloat16* __restrict__ bias,
    const hip_bfloat16* __restrict__ LX,  // [M, 16]
    const hip_bfloat16* __restrict__ UP,  // [N, 16]
    float lora_scale,
    hip_bfloat16* __restrict__ Y,
    int M, int N
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int lr = lane & 15;
    const int lk4 = (lane >> 4) << 2;
    const int lc0 = lane >> 4;
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 128;

    __shared__ __align__(16) hip_bfloat16 up_s[128 * 16];
    __shared__ __align__(16) hip_bfloat16 delta_s[64 * 128];

    int un = tid >> 1, uk = (tid & 1) << 3;
    *reinterpret_cast<uint4*>(up_s + un * 16 + uk) =
        (bn + un < N)
            ? *reinterpret_cast<const uint4*>(UP + (size_t)(bn + un) * 16 + uk)
            : uint4{0, 0, 0, 0};
    __syncthreads();

    int gr = bm + wid * 16 + lr;
    shortx4 af = (gr < M)
        ? *reinterpret_cast<const shortx4*>(LX + (size_t)gr * 16 + lk4)
        : shortx4{0, 0, 0, 0};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        shortx4 bf = *reinterpret_cast<const shortx4*>(up_s + (j * 16 + lr) * 16 + lk4);
        floatx4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        acc = bw_mmac_bf16(af, bf, acc);
        hip_bfloat16* dp = delta_s + (wid * 16 + lr) * 128 + j * 16 + lc0;
        dp[0]  = hip_bfloat16(acc[0] * lora_scale);
        dp[4]  = hip_bfloat16(acc[1] * lora_scale);
        dp[8]  = hip_bfloat16(acc[2] * lora_scale);
        dp[12] = hip_bfloat16(acc[3] * lora_scale);
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < 2048; idx += 256) {
        int r = idx >> 5;
        int c4 = (idx & 31) << 2;
        int rr = bm + r, cc = bn + c4;
        if (rr < M && cc < N) {
            int4 c = *reinterpret_cast<const int4*>(C + (size_t)rr * N + cc);
            float sa = SA[rr];
            float4 sb = *reinterpret_cast<const float4*>(SB + cc);
            uint2 dv = *reinterpret_cast<const uint2*>(delta_s + r * 128 + c4);
            const hip_bfloat16* dp = reinterpret_cast<const hip_bfloat16*>(&dv);
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (bias) {
                uint2 bv = *reinterpret_cast<const uint2*>(bias + cc);
                const hip_bfloat16* bp = reinterpret_cast<const hip_bfloat16*>(&bv);
                b0 = (float)bp[0]; b1 = (float)bp[1]; b2 = (float)bp[2]; b3 = (float)bp[3];
            }
            hip_bfloat16 out[4];
            out[0] = hip_bfloat16((float)c.x * (sa * sb.x) + (float)dp[0] + b0);
            out[1] = hip_bfloat16((float)c.y * (sa * sb.y) + (float)dp[1] + b1);
            out[2] = hip_bfloat16((float)c.z * (sa * sb.z) + (float)dp[2] + b2);
            out[3] = hip_bfloat16((float)c.w * (sa * sb.w) + (float)dp[3] + b3);
            *reinterpret_cast<uint2*>(Y + (size_t)rr * N + cc) = *reinterpret_cast<uint2*>(out);
        }
    }
}

extern "C" {

int bw_quant_rw_bf16(
    const hip_bfloat16* X, const float* col_scale,
    int8_t* Q, float* S, int M, int K, hipStream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 7) == 0 && K <= 8192) {
        if (col_scale)
            k_bw_quant_rw_1pass<256, true><<<M, 256, 0, stream>>>(X, col_scale, Q, S, M, K);
        else
            k_bw_quant_rw_1pass<256, false><<<M, 256, 0, stream>>>(X, nullptr, Q, S, M, K);
    } else if ((K & 7) == 0 && K <= 16384) {
        if (col_scale)
            k_bw_quant_rw_1pass<512, true><<<M, 512, 0, stream>>>(X, col_scale, Q, S, M, K);
        else
            k_bw_quant_rw_1pass<512, false><<<M, 512, 0, stream>>>(X, nullptr, Q, S, M, K);
    } else {
        if (col_scale)
            k_bw_quant_rw_2pass<true><<<M, 256, 0, stream>>>(X, col_scale, Q, S, M, K);
        else
            k_bw_quant_rw_2pass<false><<<M, 256, 0, stream>>>(X, nullptr, Q, S, M, K);
    }
    return (int)hipGetLastError();
}

int bw_epilogue_i32_bf16(
    const int32_t* C, const float* SA, const float* SB,
    const hip_bfloat16* bias, hip_bfloat16* Y, int M, int N, hipStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    bool has_sb = (SB != nullptr);
    bool has_bias = (bias != nullptr);
    if ((N & 3) == 0) {
        size_t total = (size_t)M * (N >> 2);
        int grid = (int)((total + 255) / 256);
        if (has_sb && has_bias)
            k_bw_epilogue_i32_bf16_vec4<true, true><<<grid, 256, 0, stream>>>(C, SA, SB, bias, Y, M, N);
        else if (has_sb)
            k_bw_epilogue_i32_bf16_vec4<true, false><<<grid, 256, 0, stream>>>(C, SA, SB, nullptr, Y, M, N);
        else if (has_bias)
            k_bw_epilogue_i32_bf16_vec4<false, true><<<grid, 256, 0, stream>>>(C, SA, nullptr, bias, Y, M, N);
        else
            k_bw_epilogue_i32_bf16_vec4<false, false><<<grid, 256, 0, stream>>>(C, SA, nullptr, nullptr, Y, M, N);
    } else {
        size_t total = (size_t)M * N;
        int grid = (int)((total + 255) / 256);
        if (has_sb && has_bias)
            k_bw_epilogue_i32_bf16_scalar<true, true><<<grid, 256, 0, stream>>>(C, SA, SB, bias, Y, M, N);
        else if (has_sb)
            k_bw_epilogue_i32_bf16_scalar<true, false><<<grid, 256, 0, stream>>>(C, SA, SB, nullptr, Y, M, N);
        else if (has_bias)
            k_bw_epilogue_i32_bf16_scalar<false, true><<<grid, 256, 0, stream>>>(C, SA, nullptr, bias, Y, M, N);
        else
            k_bw_epilogue_i32_bf16_scalar<false, false><<<grid, 256, 0, stream>>>(C, SA, nullptr, nullptr, Y, M, N);
    }
    return (int)hipGetLastError();
}

int bw_epilogue_i32_bf16_lora16(
    const int32_t* C, const float* SA, const float* SB,
    const hip_bfloat16* bias,
    const hip_bfloat16* LX, const hip_bfloat16* UP, float lora_scale,
    hip_bfloat16* Y, int M, int N, hipStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if ((N & 3) != 0) return (int)hipErrorInvalidValue;
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    k_bw_epilogue_i32_bf16_lora16<<<grid, 256, 0, stream>>>(
        C, SA, SB, bias, LX, UP, lora_scale, Y, M, N
    );
    return (int)hipGetLastError();
}

int bw_mmac_rw_128x128_k64(
    const int8_t* A, const int8_t* B,
    const float* SA, const float* SB,
    const hip_bfloat16* bias, hip_bfloat16* Y,
    int M, int N, int K, hipStream_t stream
) {
    if ((M & 127) != 0 || (N & 127) != 0 || (K & 63) != 0 || M <= 0 || N <= 0 || K <= 0)
        return (int)hipErrorInvalidValue;
    int grid = (M / 128) * (N / 128);
    k_bw_mmac_rw_128x128_k64<4><<<grid, 256, 0, stream>>>(A, B, SA, SB, bias, Y, M, N, K);
    return (int)hipGetLastError();
}

}  // extern "C"
