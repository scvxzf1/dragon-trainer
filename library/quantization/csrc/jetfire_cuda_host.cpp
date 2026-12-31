#include <torch/extension.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/accumulate.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "jetfire_sm75_lora.cuh"
#include "jetfire_sm75_small_m.cuh"
#include "jetfire_transpose_cache.cuh"

namespace {

enum FnId {
    FN_128_E8_E8_BF16 = 0,
    FN_128_FP_E8_BF16,
    FN_128_E8_FP_BF16,
    FN_128_FP_FP_BF16,
    FN_128_E8_E8_BF16_LORA,
    FN_128_FP_E8_BF16_LORA,
    FN_128_E8_FP_BF16_LORA,
    FN_128_FP_FP_BF16_LORA,
    FN_128_E8_E8_FP16,
    FN_128_FP_E8_FP16,
    FN_128_E8_FP_FP16,
    FN_128_FP_FP_FP16,
    FN_128_E8_E8_FP32,
    FN_128_FP_E8_FP32,
    FN_128_E8_FP_FP32,
    FN_128_FP_FP_FP32,
    FN_64_E8_E8_BF16,
    FN_64_FP_E8_BF16,
    FN_64_E8_FP_BF16,
    FN_64_FP_FP_BF16,
    FN_64_E8_E8_BF16_LORA,
    FN_64_FP_E8_BF16_LORA,
    FN_64_E8_FP_BF16_LORA,
    FN_64_FP_FP_BF16_LORA,
    FN_TR_U8,
    FN_TR_F32,
    FN_Q_BF16_E8,
    FN_Q_BF16_E8_SR,
    FN_Q_BF16_FP,
    FN_Q_BF16_SR,
    FN_Q_FP16_E8,
    FN_Q_FP16_E8_SR,
    FN_Q_FP16_FP,
    FN_Q_FP16_SR,
    FN_Q_FP32_E8,
    FN_Q_FP32_E8_SR,
    FN_Q_FP32_FP,
    FN_Q_FP32_SR,
    FN_Q_BF16_K128,
    FN_Q_FP16_K128,
    FN_Q_FP32_K128,
    FN_LORA_UP_ADD_BF16,
    FN_FUSED_GELU_Q_BF16,
    FN_FUSED_GELU_BWD_BF16,
    FN_FUSED_SWIGLU_Q_BF16,
    FN_FUSED_SWIGLU_BWD_BF16,
    FN_FUSED_SITU_GLU_Q_BF16,
    FN_FUSED_SITU_GLU_BWD_BF16,
    FN_NORM_STATS_BF16,
    FN_NORM_MOD_Q_STAGE2_BF16,
    FN_NORM_BWD_DX_1PASS_BF16,
    FN_NORM_BWD_DX_BF16,
    FN_NORM_BWD_PARAMS_BF16,
    FN_ALIGNED_E8,
    FN_ALIGNED_FP,
    FN_ALIGNED_BIAS,
    FN_ALIGNED_LORA,
    FN_ALIGNED_LORA_BIAS,
    FN_ALIGNED_E8_TAIL,
    FN_ALIGNED_E8_G8,
    FN_ALIGNED_LORA_G8,
    FN_ALIGNED_E8_S12,
    FN_ALIGNED_FP_S12,
    FN_ALIGNED_BIAS_S12,
    FN_ALIGNED_LORA_S12,
    FN_ALIGNED_LORA_BIAS_S12,
    FN_ALIGNED_E8_S12_TAIL,
    FN_ALIGNED_FP_S12_TAIL,
    FN_ALIGNED_K128,
    FN_ALIGNED_K128_BIAS,
    FN_ALIGNED_K128_LORA,
    FN_ALIGNED_K128_LORA_BIAS,
    FN_SM86_BM64_N128_2STAGE,
    FN_SM86_LORA_TAIL_BN64,
    FN_TR_128X64_U8,
    FN_LORA_UP_ADD_FP16,
    FN_COUNT
};

static const char* kFnNames[FN_COUNT] = {
    "jf_128_e8_e8_bf16",
    "jf_128_fp_e8_bf16",
    "jf_128_e8_fp_bf16",
    "jf_128_fp_fp_bf16",
    "jf_128_e8_e8_bf16_lora",
    "jf_128_fp_e8_bf16_lora",
    "jf_128_e8_fp_bf16_lora",
    "jf_128_fp_fp_bf16_lora",
    "jf_128_e8_e8_fp16",
    "jf_128_fp_e8_fp16",
    "jf_128_e8_fp_fp16",
    "jf_128_fp_fp_fp16",
    "jf_128_e8_e8_fp32",
    "jf_128_fp_e8_fp32",
    "jf_128_e8_fp_fp32",
    "jf_128_fp_fp_fp32",
    "jf_64_e8_e8_bf16",
    "jf_64_fp_e8_bf16",
    "jf_64_e8_fp_bf16",
    "jf_64_fp_fp_bf16",
    "jf_64_e8_e8_bf16_lora",
    "jf_64_fp_e8_bf16_lora",
    "jf_64_e8_fp_bf16_lora",
    "jf_64_fp_fp_bf16_lora",
    "jf_tr_64x64_u8",
    "jf_tr_64x64_f32",
    "jf_q_bf16_e8",
    "jf_q_bf16_e8_sr",
    "jf_q_bf16_fp",
    "jf_q_bf16_sr",
    "jf_q_fp16_e8",
    "jf_q_fp16_e8_sr",
    "jf_q_fp16_fp",
    "jf_q_fp16_sr",
    "jf_q_fp32_e8",
    "jf_q_fp32_e8_sr",
    "jf_q_fp32_fp",
    "jf_q_fp32_sr",
    "jf_q_bf16_k128",
    "jf_q_fp16_k128",
    "jf_q_fp32_k128",
    "jf_lora_up_add_bf16",
    "jf_fused_gelu_quant_bf16",
    "jf_fused_gelu_bwd_bf16",
    "jf_fused_swiglu_quant_bf16",
    "jf_fused_swiglu_bwd_bf16",
    "jf_fused_situ_glu_quant_bf16",
    "jf_fused_situ_glu_bwd_bf16",
    "jf_norm_stats_bf16",
    "jf_norm_mod_q_stage2_bf16",
    "jf_norm_bwd_dx_1pass_bf16",
    "jf_norm_bwd_dx_bf16",
    "jf_norm_bwd_params_bf16",
    "jf_aligned_e8",
    "jf_aligned_fp",
    "jf_aligned_bias",
    "jf_aligned_lora",
    "jf_aligned_lora_bias",
    "jf_aligned_e8_tail",
    "jf_aligned_e8_g8",
    "jf_aligned_lora_g8",
    "jf_aligned_e8_s12",
    "jf_aligned_fp_s12",
    "jf_aligned_bias_s12",
    "jf_aligned_lora_s12",
    "jf_aligned_lora_bias_s12",
    "jf_aligned_e8_s12_tail",
    "jf_aligned_fp_s12_tail",
    "jf_aligned_k128",
    "jf_aligned_k128_bias",
    "jf_aligned_k128_lora",
    "jf_aligned_k128_lora_bias",
    "jf_sm86_bm64_n128_2stage",
    "jf_sm86_lora_tail_bn64",
    "jf_tr_128x64_u8",
    nullptr,  // FN_LORA_UP_ADD_FP16 is loaded with the SM75-only LoRA entries.
};

// Same scale/output bit order and 18 arguments as FnId 8..15.
static constexpr const char* kSm75GemmNames[] = {
    "jf_sm75_e8_e8_fp16",
    "jf_sm75_fp_e8_fp16",
    "jf_sm75_e8_fp_fp16",
    "jf_sm75_fp_fp_fp16",
    "jf_sm75_e8_e8_fp32",
    "jf_sm75_fp_e8_fp32",
    "jf_sm75_e8_fp_fp32",
    "jf_sm75_fp_fp_fp32",
};
static_assert(std::size(kSm75GemmNames) == FN_128_FP_FP_FP32 - FN_128_E8_E8_FP16 + 1);

static constexpr const char* kSm75Bm64Names[] = {
    "jf_sm75_bm64_n128_fp16",
    "jf_sm75_bm64_n128_fp32",
};
constexpr int kSm75Bm64Threads = 128;
constexpr int kSm75Bm64Smem = 12288;  // Two (64 + 128) x 32 INT8 stages.

// Compare the original BM128 grid with one CTA per SM. Padding N or K
// for the fallback kernel must not make an unaligned request eligible.
static inline unsigned int sm75_bm64_grid(int64_t Mp, int64_t N, int64_t K, int sm_count) {
    if (N % 128 != 0 || K % 64 != 0) return 0;
    const int64_t grid_128 = ((Mp + 127) / 128) * (N / 128);
    if (grid_128 >= sm_count) return 0;
    const char* enabled = std::getenv("JETFIRE_SM75_BM64");
    if (enabled && std::string_view(enabled) == "0") return 0;
    return jf_sm75_small_m::grid_size<128>(static_cast<int>(Mp), static_cast<int>(N));
}

static const char* sm75_fn_name(int id) {
    if (id >= FN_128_E8_E8_FP16 && id <= FN_128_FP_FP_FP32) {
        return kSm75GemmNames[id - FN_128_E8_E8_FP16];
    }
    if (id >= FN_TR_U8 && id <= FN_Q_FP32_K128) return kFnNames[id];
    return nullptr;
}

static inline bool sm75_fused_lora_enabled() {
    // Read per request so A/B runs can share the same loaded module.
    const char* enabled = std::getenv("JETFIRE_SM75_FUSED_LORA");
    return !enabled || std::string_view(enabled) == "1";
}

static inline bool sm86_tail_enabled() {
    const char* enabled = std::getenv("JETFIRE_SM86_TAIL");
    return !enabled || std::string_view(enabled) == "1";
}

static inline bool tr_ilp2_enabled() {
    const char* enabled = std::getenv("JETFIRE_TR_ILP2");
    return !enabled || std::string_view(enabled) == "1";
}

constexpr int kMaxDevs = 32;
constexpr int kSmemSm75 = 32768;  // Four (128 + 128) x 32 INT8 stages = 32 KiB, 2 CTA/SM.
static_assert(jf_sm75_lora::smem_bytes == kSmemSm75);
constexpr int kSmemK128 = 2 * 2 * 128 * 128;  // Two complete A/B groups.
constexpr int kSmem128 = 3 * (128 * 64 + 128 * 64); // 49152
constexpr int kSmem64  = 3 * (64 * 64 + 128 * 64);  // 36864
constexpr int kSmemSm86Bm64 = 2 * (64 + 128) * 64;  // 24576

enum DispatchKey {
    DK_SM75_T = 0,
    DK_SM75_U3,
    DK_SM75_BM64,
    DK_SM75_GENERAL,
    DK_SM86_S12,
    DK_SM86_K128,
    DK_SM86_LORA,
    DK_SM86_TAIL_SPLIT,
    DK_SM86_BM64_2STAGE,
    DK_SM86_LORA_BN64,
    DK_SM80_GENERAL,
    DK_LORA_UP_FALLBACK,
    DK_COUNT
};

static constexpr const char* kDispatchKeyNames[DK_COUNT] = {
    "sm75_t", "sm75_u3", "sm75_bm64", "sm75_general",
    "sm86_s12", "sm86_k128", "sm86_lora", "sm86_tail_split",
    "sm86_bm64_2stage", "sm86_lora_bn64", "sm80_general", "lora_up_fallback",
};

struct DeviceState {
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    int sm_count = 0;
    bool is_sm75 = false;
    bool is_sm86 = false;
    std::array<CUfunction, FN_COUNT> fns{};
    std::array<CUfunction, std::size(jf_sm75_lora::names)> sm75_lora_fns{};
    std::array<CUfunction, std::size(kSm75Bm64Names)> sm75_bm64_fns{};
    std::array<std::atomic<uint64_t>, DK_COUNT> dispatch_counts{};
    std::once_flag loaded;

    bool has_bf16_kernel(FnId id) const {
        return !is_sm75 && fns[id] != nullptr;
    }

    void count_dispatch(DispatchKey key) {
        dispatch_counts[key].fetch_add(1, std::memory_order_relaxed);
    }
};

static inline DispatchKey classify_gemm_dispatch(const DeviceState& ds, bool pad_sm75, FnId fn_id) {
    if (ds.is_sm75) return pad_sm75 ? DK_SM75_GENERAL : DK_SM75_T;
    if (fn_id == FN_SM86_BM64_N128_2STAGE) return DK_SM86_BM64_2STAGE;
    if (fn_id == FN_SM86_LORA_TAIL_BN64) return DK_SM86_LORA_BN64;
    if (fn_id >= FN_ALIGNED_K128 && fn_id <= FN_ALIGNED_K128_LORA_BIAS) return DK_SM86_K128;
    if (fn_id == FN_ALIGNED_LORA_S12 || fn_id == FN_ALIGNED_LORA_BIAS_S12 ||
        fn_id == FN_ALIGNED_LORA || fn_id == FN_ALIGNED_LORA_BIAS ||
        fn_id == FN_ALIGNED_LORA_G8) return DK_SM86_LORA;
    if (fn_id >= FN_ALIGNED_E8 && fn_id <= FN_ALIGNED_FP_S12_TAIL) return DK_SM86_S12;
    return DK_SM80_GENERAL;
}

static inline CUfunction checked_fn(const DeviceState& ds, int fn_id) {
    TORCH_CHECK(ds.fns[fn_id] != nullptr, "Jetfire CUDA kernel unavailable for FnId ", fn_id);
    return ds.fns[fn_id];
}

static std::mutex g_mu;
static std::array<DeviceState, kMaxDevs> g_devs;
// A second device of the same capability can lazily load the validated binary.
static std::map<std::pair<int, int>, std::string> g_cubin_paths;
static std::atomic<uint64_t> g_sr_seed{0x123456789ABCDEF1ULL};

static inline uint64_t next_sr_seed() {
    return g_sr_seed.fetch_add(0x9E3779B97F4A7C15ULL, std::memory_order_relaxed);
}

static inline void bind_device_ctx(const DeviceState& ds) {
    CUcontext cur = nullptr;
    if (cuCtxGetCurrent(&cur) != CUDA_SUCCESS || cur != ds.ctx) {
        TORCH_CHECK(cuCtxSetCurrent(ds.ctx) == CUDA_SUCCESS, "cuCtxSetCurrent failed");
    }
}

static void load_device(DeviceState& ds, int dev, const std::string* cubin_path) {
    std::lock_guard<std::mutex> lock(g_mu);
    (void)at::cuda::getCurrentCUDAStream(dev);
    CUdevice cu_dev = 0;
    CUresult res = cuDeviceGet(&cu_dev, dev);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuDeviceGet failed: ", (int)res);
    int major = 0, minor = 0;
    res = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuDeviceGetAttribute(major) failed: ", (int)res);
    res = cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuDeviceGetAttribute(minor) failed: ", (int)res);
    ds.is_sm75 = major == 7 && minor == 5;
    ds.is_sm86 = major == 8 && minor == 6;
    TORCH_CHECK(ds.is_sm75 || major >= 8, "Unsupported Jetfire CUDA capability ", major, ".", minor);
    const auto cap = std::make_pair(major, minor);
    auto cached = g_cubin_paths.find(cap);
    TORCH_CHECK(cubin_path || cached != g_cubin_paths.end(),
                "Jetfire CUDA cubin not initialized for SM", major, minor,
                ". Call ensure_jetfire_cuda_loaded() with this device current.");
    const auto& path = cubin_path ? *cubin_path : cached->second;
    res = cuDevicePrimaryCtxRetain(&ds.ctx, cu_dev);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuDevicePrimaryCtxRetain failed: ", (int)res);
    try {
        res = cuCtxSetCurrent(ds.ctx);
        TORCH_CHECK(res == CUDA_SUCCESS, "cuCtxSetCurrent failed: ", (int)res);
        ds.sm_count = at::cuda::getDeviceProperties(dev)->multiProcessorCount;
        res = cuModuleLoad(&ds.mod, path.c_str());
        TORCH_CHECK(res == CUDA_SUCCESS, "cuModuleLoad failed: ", (int)res);
        ds.fns.fill(nullptr);
        for (int i = 0; i < FN_COUNT; ++i) {
            if (!ds.is_sm86 && (i == FN_SM86_BM64_N128_2STAGE || i == FN_SM86_LORA_TAIL_BN64)) continue;
            const char* name = ds.is_sm75 ? sm75_fn_name(i) : kFnNames[i];
            if (!name) continue;
            res = cuModuleGetFunction(&ds.fns[i], ds.mod, name);
            TORCH_CHECK(res == CUDA_SUCCESS && ds.fns[i] != nullptr,
                        "cuModuleGetFunction(", name, ") failed: ", (int)res);
            if (ds.is_sm75) {
                if (i < FN_128_E8_E8_FP16 || i > FN_128_FP_FP_FP32) continue;
                res = cuFuncSetAttribute(ds.fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemSm75);
            } else if (i == FN_SM86_BM64_N128_2STAGE) {
                res = cuFuncSetAttribute(ds.fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemSm86Bm64);
            } else if (i >= FN_ALIGNED_K128 && i <= FN_ALIGNED_K128_LORA_BIAS) {
                res = cuFuncSetAttribute(ds.fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmemK128);
            } else if (i == FN_ALIGNED_E8_TAIL || i == FN_ALIGNED_E8_S12_TAIL || i == FN_ALIGNED_FP_S12_TAIL ||
                       i == FN_SM86_LORA_TAIL_BN64) {
                res = cuFuncSetAttribute(ds.fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmem64);
            } else if (i <= FN_128_FP_FP_FP32 || i >= FN_ALIGNED_E8) {
                res = cuFuncSetAttribute(ds.fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmem128);
            } else if (i <= FN_64_FP_FP_BF16_LORA) {
                res = cuFuncSetAttribute(ds.fns[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSmem64);
            }
            TORCH_CHECK(res == CUDA_SUCCESS, "cuFuncSetAttribute(", name, ") failed: ", (int)res);
        }
        if (ds.is_sm75) {
            for (size_t i = 0; i < ds.sm75_lora_fns.size(); ++i) {
                const char* name = jf_sm75_lora::names[i];
                auto& fn = ds.sm75_lora_fns[i];
                res = cuModuleGetFunction(&fn, ds.mod, name);
                TORCH_CHECK(res == CUDA_SUCCESS, "cuModuleGetFunction(", name, ") failed: ", (int)res);
                res = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, jf_sm75_lora::smem_bytes);
                TORCH_CHECK(res == CUDA_SUCCESS, "cuFuncSetAttribute(", name, ") failed: ", (int)res);
            }
            for (size_t i = 0; i < ds.sm75_bm64_fns.size(); ++i) {
                const char* name = kSm75Bm64Names[i];
                auto& fn = ds.sm75_bm64_fns[i];
                res = cuModuleGetFunction(&fn, ds.mod, name);
                TORCH_CHECK(res == CUDA_SUCCESS, "cuModuleGetFunction(", name, ") failed: ", (int)res);
                res = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSm75Bm64Smem);
                TORCH_CHECK(res == CUDA_SUCCESS, "cuFuncSetAttribute(", name, ") failed: ", (int)res);
            }
            auto& up_add = ds.fns[FN_LORA_UP_ADD_FP16];
            res = cuModuleGetFunction(&up_add, ds.mod, "jf_lora_up_add_fp16");
            TORCH_CHECK(res == CUDA_SUCCESS && up_add != nullptr,
                        "cuModuleGetFunction(jf_lora_up_add_fp16) failed: ", (int)res);
        }
        if (cubin_path) g_cubin_paths[cap] = path;
    } catch (...) {
        if (ds.mod) cuModuleUnload(ds.mod);
        ds.mod = nullptr;
        ds.fns.fill(nullptr);
        ds.sm75_lora_fns.fill(nullptr);
        ds.sm75_bm64_fns.fill(nullptr);
        cuDevicePrimaryCtxRelease(cu_dev);
        throw;
    }
}

static DeviceState& ensure_device_loaded(int dev, const std::string* cubin_path = nullptr) {
    TORCH_CHECK(dev >= 0 && dev < kMaxDevs, "Invalid CUDA device index ", dev);
    DeviceState& ds = g_devs[dev];
    std::call_once(ds.loaded, [&] { load_device(ds, dev, cubin_path); });
    bind_device_ctx(ds);
    return ds;
}

static inline void check_scale_format(c10::string_view fmt) {
    TORCH_CHECK_VALUE(fmt == "e8m0" || fmt == "fp32", "scale_format must be e8m0 or fp32");
}

// K128 uses the same physical E8M0 grid as K32. Only explicit, matching
// forward tags allow integer accumulation across four logical K32 stripes.
static inline bool check_forward_format(c10::string_view fmt, int64_t width) {
    if (fmt != "e8m0_k128") {
        check_scale_format(fmt);
        return false;
    }
    TORCH_CHECK_VALUE(width % 128 == 0, "Jetfire K128 requires a multiple of 128 columns");
    return true;
}

static inline void check_linear_mode(c10::string_view mode, c10::string_view b_sf) {
    TORCH_CHECK_VALUE(mode == "forward_int8_backward_bf16" || mode == "bidirectional_int8",
                      "Unsupported Jetfire linear mode");
    TORCH_CHECK_VALUE(b_sf == "e8m0" || b_sf == "fp32", "backward_scale_format must be fp32 or e8m0");
}

static inline bool supported_type(torch::ScalarType type) {
    return type == torch::kBFloat16 || type == torch::kHalf || type == torch::kFloat32;
}

static inline void check_axes(int64_t rows, int64_t cols) {
    constexpr int64_t max_axis = std::numeric_limits<int>::max() - 127;
    TORCH_CHECK_VALUE(rows >= 0 && rows <= max_axis && cols >= 0 && cols <= max_axis,
                      "Expected nonnegative Jetfire axes fitting signed 32-bit offsets");
}

static inline int64_t matrix_rows(const torch::Tensor& x) {
    TORCH_CHECK_VALUE(x.is_cuda() && x.dim() && x.layout() == at::kStrided && supported_type(x.scalar_type()),
                      "Expected a dense CUDA tensor shaped (*, K) with BF16, FP16 or FP32 values");
    // Preserve leading dimensions when the feature axis is empty.
    int64_t rows = c10::multiply_integers(x.sizes().slice(0, x.dim() - 1));
    check_axes(rows, x.size(-1));
    return rows;
}

static inline void check_lora(const torch::Tensor& h, const torch::Tensor& w,
                              int64_t rows, int64_t cols, c10::Device device) {
    TORCH_CHECK_VALUE(h.device() == device && w.device() == device && matrix_rows(h) == rows &&
                      w.dim() == 2 && w.size(0) == cols && w.size(1) == h.size(-1) && supported_type(w.scalar_type()),
                      "Expected LoRA hidden (*, R) and weight (N, R) matching the base output and device");
}

static inline void check_packed_layout(
    const torch::Tensor& codes,
    const torch::Tensor& scales,
    int64_t rows,
    int64_t cols,
    c10::string_view scale_format
) {
    check_axes(rows, cols);
    TORCH_CHECK_VALUE(codes.is_cuda() && scales.device() == codes.device(), "Expected packed codes and scales on the same CUDA device");
    int64_t rt = (rows + 31) / 32;
    int64_t ct = (cols + 31) / 32;
    auto expected_s_dtype = (scale_format == "e8m0") ? torch::kUInt8 : torch::kFloat32;
    TORCH_CHECK_VALUE(
        codes.dim() == 2 && codes.size(0) == rt * 32 && codes.size(1) == ct * 32 &&
        codes.scalar_type() == torch::kInt8 && codes.is_contiguous(),
        "Expected contiguous int8 codes with both axes padded to 32"
    );
    TORCH_CHECK_VALUE(
        scales.dim() == 2 && scales.size(0) == rt && scales.size(1) == ct &&
        scales.scalar_type() == expected_s_dtype && scales.is_contiguous(),
        "Expected contiguous scales matching the tile grid and scale_format"
    );
}

static inline torch::Tensor reshape_linear_out(const torch::Tensor& y_2d, const torch::Tensor& x_like, int64_t out_features) {
    if (x_like.dim() == 2) return y_2d;
    std::vector<int64_t> out_sizes(x_like.sizes().begin(), x_like.sizes().end());
    out_sizes.back() = out_features;
    return y_2d.reshape(out_sizes);
}

static dim3 tile_grid(int64_t row_tiles, int64_t col_tiles) {
    // Spill long flattened batches into grid.z. Kernels skip excess row tiles.
    return dim3(col_tiles, std::min<int64_t>(row_tiles, 65535), (row_tiles + 65534) / 65535);
}

static dim3 quant_grid(int64_t row_tiles, int64_t col_tiles) {
    return tile_grid(row_tiles, (col_tiles + 3) / 4);  // Four warps across columns.
}

static std::tuple<torch::Tensor, torch::Tensor> jf_quantize_internal(
    const torch::Tensor& x,
    bool is_e8m0,
    bool stochastic,
    uint64_t seed,
    bool k128 = false
) {
    TORCH_CHECK(x.is_cuda(), "jf_quantize requires CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());

    int64_t K = x.size(-1);
    TORCH_CHECK_VALUE(!k128 || (K % 128 == 0 && is_e8m0 && !stochastic),
                      "Jetfire K128 requires aligned E8M0 forward quantization");
    int64_t M = matrix_rows(x);
    if (K == 0 || M == 0) {
        auto mt = (M + 31) / 32;
        auto kt = (K + 31) / 32;
        auto codes = torch::empty({mt * 32, kt * 32}, x.options().dtype(torch::kInt8));
        auto scales = torch::empty({mt, kt}, x.options().dtype(is_e8m0 ? torch::kUInt8 : torch::kFloat32));
        return {codes, scales};
    }

    int64_t Mt = (M + 31) / 32;
    int64_t Kt = (K + 31) / 32;
    auto mat = (x.dim() == 2) ? x : x.reshape({M, K});
    if (mat.stride(1) != 1 && mat.stride(0) != 1) {
        mat = mat.contiguous();
    }
    auto codes = torch::empty({Mt * 32, Kt * 32}, x.options().dtype(torch::kInt8));
    auto scales = torch::empty({Mt, Kt}, x.options().dtype(is_e8m0 ? torch::kUInt8 : torch::kFloat32));

    int dtype_off = 0;
    if (mat.scalar_type() == torch::kBFloat16) dtype_off = 0;
    else if (mat.scalar_type() == torch::kHalf) dtype_off = 4;
    else if (mat.scalar_type() == torch::kFloat32) dtype_off = 8;
    else TORCH_CHECK_VALUE(false, "Unsupported Jetfire quantize dtype");

    int mode_off = (is_e8m0 ? 0 : 2) + (stochastic ? 1 : 0);
    int fn_id = k128 ? FN_Q_BF16_K128 + dtype_off / 4 : FN_Q_BF16_E8 + dtype_off + mode_off;

    const void* x_ptr = mat.data_ptr();
    void* q_ptr = codes.data_ptr();
    void* s_ptr = scales.data_ptr();
    int m = (int)M, n = (int)K, mt = (int)Mt, kt = (int)Kt;
    int64_t sm = mat.stride(0), sk = mat.stride(1);
    uint64_t sd = seed;

    void* params[] = { &x_ptr, &q_ptr, &s_ptr, &m, &n, &sm, &sk, &mt, &kt, &sd };
    auto grid = quant_grid(Mt, Kt);
    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
    CUresult res = cuLaunchKernel(checked_fn(ds, fn_id), grid.x, grid.y, grid.z, 128, 1, 1, 0, stream, params, nullptr);
    TORCH_CHECK(res == CUDA_SUCCESS, "jf_quantize launch failed: ", (int)res);
    return {codes, scales};
}

static torch::Tensor jf_lora_up_add_internal(
    const torch::Tensor& base,
    const torch::Tensor& hidden,
    const torch::Tensor& weight
) {
    TORCH_CHECK(base.is_cuda() && hidden.is_cuda() && weight.is_cuda(), "Requires CUDA tensors");
    int64_t N = base.size(-1);
    int64_t R = hidden.size(-1);
    int64_t M = matrix_rows(base);
    check_lora(hidden, weight, M, N, base.device());
    c10::cuda::CUDAGuard guard(base.device());
    DeviceState& ds = ensure_device_loaded(base.get_device());
    ds.count_dispatch(DK_LORA_UP_FALLBACK);
    if (ds.is_sm75 && base.scalar_type() == torch::kHalf && hidden.scalar_type() == torch::kHalf &&
        weight.scalar_type() == torch::kHalf && M > 0 && N > 0 && R >= 1 && R <= 64) {
        auto base_c = base.contiguous();
        auto hidden_c = hidden.contiguous();
        auto weight_c = weight.contiguous();
        auto out = torch::empty_like(base_c);
        const void* bp = base_c.data_ptr();
        const void* hp = hidden_c.data_ptr();
        const void* wp = weight_c.data_ptr();
        void* op = out.data_ptr();
        int m = (int)M, n = (int)N, r = (int)R;
        void* params[] = { &bp, &hp, &wp, &op, &m, &n, &r };
        const auto grid = tile_grid((M + 63) / 64, (N + 63) / 64);
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        CUresult res = cuLaunchKernel(
            checked_fn(ds, FN_LORA_UP_ADD_FP16), grid.x, grid.y, grid.z,
            128, 1, 1, 0, stream, params, nullptr
        );
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_lora_up_add_fp16 launch failed: ", (int)res);
        return out;
    }
    if (M == 0 || N == 0 || R == 0 || R > 64 || base.scalar_type() != torch::kBFloat16 ||
        !ds.has_bf16_kernel(FN_LORA_UP_ADD_BF16)) {
        // Turing cannot rely on a dense BF16 matmul in the ATen fallback either.
        auto dtype = base.scalar_type();
        c10::optional<c10::impl::ExcludeDispatchKeyGuard> no_autocast;
        if (ds.is_sm75) {
            no_autocast.emplace(c10::DispatchKey::AutocastCUDA);
            if (dtype == torch::kBFloat16) dtype = torch::kFloat32;
        }
        auto h = hidden.reshape({M, R}).to(dtype);
        auto delta = at::matmul(h, weight.to(dtype).t()).reshape(base.sizes());
        return base + delta.to(base.scalar_type());
    }
    auto base_c = base.contiguous();
    if (uintptr_t(base_c.data_ptr()) & 3u) base_c = base_c.clone();
    auto hid_bf = (hidden.scalar_type() == torch::kBFloat16) ? hidden : hidden.to(torch::kBFloat16);
    if (!hid_bf.is_contiguous()) hid_bf = hid_bf.contiguous();
    auto w_bf = (weight.scalar_type() == torch::kBFloat16) ? weight : weight.to(torch::kBFloat16);
    if (!w_bf.is_contiguous()) w_bf = w_bf.contiguous();
    auto out = torch::empty_like(base_c);

    const void* bp = base_c.data_ptr();
    const void* hp = hid_bf.data_ptr();
    const void* wp = w_bf.data_ptr();
    void* op = out.data_ptr();
    int m = (int)M, n = (int)N, r = (int)R;
    void* params[] = { &bp, &hp, &wp, &op, &m, &n, &r };
    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
    const auto grid = tile_grid((M + 63) / 64, (N + 63) / 64);
    CUresult res = cuLaunchKernel(
        checked_fn(ds, FN_LORA_UP_ADD_BF16), grid.x, grid.y, grid.z,
        128, 1, 1, 0, stream, params, nullptr
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "jf_lora_up_add launch failed: ", (int)res);
    return out;
}

static torch::Tensor sm75_pad_matrix(const torch::Tensor& src, int64_t rows, int64_t cols) {
    if (src.size(0) == rows && src.size(1) == cols) return src.contiguous();
    auto padded = torch::zeros({rows, cols}, src.options());
    padded.narrow(0, 0, src.size(0)).narrow(1, 0, src.size(1)).copy_(src);
    return padded;
}

static jetfire::dx::Cache<kMaxDevs> g_dx_cache;

static std::optional<unsigned long long> dx_stream_id(CUstream stream) {
    CUstreamCaptureStatus capture;
    unsigned long long id;
    if (cuStreamIsCapturing(stream, &capture) != CUDA_SUCCESS || capture != CU_STREAM_CAPTURE_STATUS_NONE ||
        cuStreamGetId(stream, &id) != CUDA_SUCCESS) return std::nullopt;
    return id;
}

static torch::Tensor jf_gemm_internal(
    const torch::Tensor& left_codes,
    const torch::Tensor& left_scales,
    const torch::Tensor& right_codes,
    const torch::Tensor& right_scales,
    const c10::optional<torch::Tensor>& bias_opt,
    int64_t M, int64_t N, int64_t K,
    bool left_e8m0, bool right_e8m0,
    bool transpose_right,
    torch::ScalarType out_dtype,
    const c10::optional<torch::Tensor>& lora_h_opt = c10::nullopt,
    const c10::optional<torch::Tensor>& lora_w_opt = c10::nullopt,
    bool k128 = false
) {
    check_packed_layout(left_codes, left_scales, M, K, left_e8m0 ? "e8m0" : "fp32");
    check_packed_layout(right_codes, right_scales, transpose_right ? N : K, transpose_right ? K : N,
                        right_e8m0 ? "e8m0" : "fp32");
    TORCH_CHECK_VALUE(std::max({left_codes.numel(), right_codes.numel(), M * N}) <= std::numeric_limits<int>::max(),
                      "Jetfire GEMM operands and output must fit signed 32-bit element offsets");
    TORCH_CHECK_VALUE(right_codes.device() == left_codes.device(), "MATMUL operands must be on the same device");
    if (bias_opt && bias_opt->defined()) {
        TORCH_CHECK_VALUE(bias_opt->device() == left_codes.device() && bias_opt->sizes() == torch::IntArrayRef({N}) &&
                          supported_type(bias_opt->scalar_type()), "bias must have shape (N,) and be on the input device");
    }
    c10::cuda::CUDAGuard guard(left_codes.device());
    int dev = left_codes.get_device();
    DeviceState& ds = ensure_device_loaded(dev);
    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();

    bool has_lora = lora_h_opt && lora_h_opt->defined();
    TORCH_CHECK_VALUE(has_lora == bool(lora_w_opt && lora_w_opt->defined()), "Expected both LoRA hidden and weight");
    if (has_lora) check_lora(*lora_h_opt, *lora_w_opt, M, N, left_codes.device());

    if (M == 0 || N == 0 || K == 0) {
        torch::Tensor out;
        if (bias_opt.has_value() && bias_opt->defined() && K == 0) {
            out = bias_opt->to(out_dtype).expand({M, N}).clone();
        } else {
            out = torch::zeros({M, N}, left_codes.options().dtype(out_dtype));
        }
        if (has_lora && M > 0 && N > 0) {
            if (ds.is_sm75) return jf_lora_up_add_internal(out, *lora_h_opt, *lora_w_opt);
            int64_t R = lora_w_opt->size(1);
            out = out + at::matmul(lora_h_opt->reshape({M, R}).to(out_dtype), lora_w_opt->to(out_dtype).t());
        }
        return out;
    }

    int64_t M_pad = left_codes.size(0);
    int64_t K_pad = left_codes.size(1);
    int64_t N_pad = transpose_right ? right_codes.size(0) : right_codes.size(1);
    if (ds.is_sm75) {
        // K128 repeats each E8M0 scale in four K32 slots. SM75 consumes all four
        // independently. Only SM86 can combine the integer dots before scaling.
        TORCH_CHECK(!k128 || (transpose_right && left_e8m0 && right_e8m0 && K % 128 == 0),
                    "Jetfire SM75 K128 requires transpose_right, two E8M0 operands and K divisible by 128");
    }

    const int64_t logical_N = N;
    const int64_t logical_K = K;
    const bool pad_sm75 = ds.is_sm75 && (M_pad < 128 || N != N_pad || N % 128 != 0 ||
                                        K != K_pad || K % 64 != 0);
    const int8_t* rc_ptr = nullptr;
    const void* rs_ptr = nullptr;
    torch::Tensor r_c_tmp, r_s_tmp;

    // Contiguous views can still have an unaligned storage offset. Both the
    // transpose and cp.async kernels load packed codes in 16-byte vectors.
    auto aligned_codes = [&] {
        return (uintptr_t(right_codes.data_ptr()) & 15u) ? right_codes.clone() : right_codes;
    };
    // Defer a potentially large dX alignment copy until a cache miss.
    auto aligned_right = (pad_sm75 || transpose_right) ? aligned_codes() : torch::Tensor{};
    torch::Tensor padded_a, padded_sa;
    if (pad_sm75) {
        // Pad for all SM75 paths. FnId 8..15 clamp redundant M reads in the last tile.
        const int64_t eff_Mp = std::max<int64_t>(128, M_pad);
        const int64_t eff_Np = (N + 127) / 128 * 128;
        const int64_t eff_Kp = (K + 63) / 64 * 64;
        TORCH_CHECK_VALUE(std::max({eff_Mp * eff_Kp, eff_Np * eff_Kp, M * eff_Np}) <= std::numeric_limits<int>::max(),
                          "Jetfire SM75 padded operands and output must fit signed 32-bit element offsets");

        // Copy only logical codes, including for partial K32 tiles. Transpose
        // with views so the copy into padded B/SB also makes them contiguous.
        auto b = transpose_right ? aligned_right : aligned_right.t();
        auto sb = transpose_right ? right_scales : right_scales.t();
        padded_a = sm75_pad_matrix(left_codes.narrow(0, 0, M).narrow(1, 0, K), eff_Mp, eff_Kp);
        r_c_tmp = sm75_pad_matrix(b.narrow(0, 0, N).narrow(1, 0, K), eff_Np, eff_Kp);
        padded_sa = sm75_pad_matrix(left_scales, eff_Mp / 32, eff_Kp / 32);
        r_s_tmp = sm75_pad_matrix(sb, eff_Np / 32, eff_Kp / 32);
        rc_ptr = r_c_tmp.data_ptr<int8_t>();
        rs_ptr = r_s_tmp.data_ptr();
        M_pad = eff_Mp;
        N = N_pad = eff_Np;
        K = K_pad = eff_Kp;
    } else if (transpose_right) {
        r_c_tmp = aligned_right;
        r_s_tmp = right_scales;
        rc_ptr = r_c_tmp.data_ptr<int8_t>();
        rs_ptr = r_s_tmp.data_ptr();
    } else {
        auto snapshot = [&] {
            return jetfire::dx::make_key(dev, stream, dx_stream_id(stream), right_codes, right_scales,
                                         N, K, right_e8m0, k128 ? 128 : 32);
        };
        // Keep both tensors alive until GEMM is queued, even on eviction.
        std::tie(r_c_tmp, r_s_tmp) = g_dx_cache.get_or_create(dev, snapshot, [&] {
            auto source = aligned_codes();
            auto codes = torch::empty({N_pad, K_pad}, right_codes.options());
            auto scales = torch::empty({N_pad / 32, K_pad / 32}, right_scales.options());
            const int8_t* sq = source.data_ptr<int8_t>();
            const void* ss = right_scales.data_ptr();
            auto dq = codes.data_ptr<int8_t>();
            auto ds_out = scales.data_ptr();
            int rp = (int)K_pad, cp = (int)N_pad, rt = rp / 32, ct = cp / 32;
            void* p_tr[] = { &sq, &ss, &dq, &ds_out, &rp, &cp, &rt, &ct };
            const bool use_ilp2 = right_e8m0 && !ds.is_sm75 && tr_ilp2_enabled();
            const int tile_rows = use_ilp2 ? 128 : 64;
            const auto grid = tile_grid((K_pad + tile_rows - 1) / tile_rows, (N_pad + 63) / 64);
            CUresult res_tr;
            if (use_ilp2) {
                res_tr = cuLaunchKernel(
                    checked_fn(ds, FN_TR_128X64_U8), grid.x, grid.y, grid.z,
                    256, 1, 1, 0, stream, p_tr, nullptr
                );
                TORCH_CHECK(res_tr == CUDA_SUCCESS, "jf_tr_128x64 launch failed: ", (int)res_tr);
            } else {
                res_tr = cuLaunchKernel(
                    checked_fn(ds, right_e8m0 ? FN_TR_U8 : FN_TR_F32), grid.x, grid.y, grid.z,
                    256, 1, 1, 0, stream, p_tr, nullptr
                );
                TORCH_CHECK(res_tr == CUDA_SUCCESS, "jf_tr_64x64 launch failed: ", (int)res_tr);
            }
            return jetfire::dx::Transpose{std::move(codes), std::move(scales)};
        });
        rc_ptr = r_c_tmp.data_ptr<int8_t>();
        rs_ptr = r_s_tmp.data_ptr();
    }

    auto lc_c = pad_sm75 ? std::move(padded_a) :
                ((uintptr_t(left_codes.data_ptr()) & 15u) ? left_codes.clone() : left_codes);
    // Padding N alone can leave A as the original contiguous offset view.
    if (pad_sm75 && (uintptr_t(lc_c.data_ptr()) & 15u)) lc_c = lc_c.clone();
    const int8_t* a_ptr = lc_c.data_ptr<int8_t>();
    if (ds.is_sm75) {
        TORCH_CHECK(((uintptr_t(a_ptr) | uintptr_t(rc_ptr)) & 15u) == 0,
                    "Jetfire SM75 GEMM requires 16-byte aligned INT8 codes");
    }
    const auto& ls_c = pad_sm75 ? padded_sa : left_scales;
    // The kernel reads bias in its output format. Accumulate mixed-dtype
    // biases before narrowing to avoid rounding away cancellation terms.
    const auto requested_dtype = out_dtype;
    if ((ds.is_sm75 && out_dtype == torch::kBFloat16) ||
        (bias_opt && bias_opt->defined() && bias_opt->scalar_type() != out_dtype)) {
        out_dtype = torch::kFloat32;
    }
    auto Y = torch::empty({M, N}, left_codes.options().dtype(out_dtype));

    const void* bias_ptr = nullptr;
    torch::Tensor bias_c;
    if (bias_opt.has_value() && bias_opt->defined()) {
        bias_c = (bias_opt->scalar_type() == out_dtype && bias_opt->is_contiguous())
            ? *bias_opt
            : bias_opt->to(out_dtype).contiguous();
        if (N != logical_N) bias_c = at::constant_pad_nd(bias_c, {0, N - logical_N}, 0);
        bias_ptr = bias_c.data_ptr();
    }
    if (ds.is_sm75) {
        TORCH_CHECK((out_dtype == torch::kHalf || out_dtype == torch::kFloat32) &&
                    (!bias_ptr || bias_c.scalar_type() == out_dtype),
                    "Jetfire SM75 GEMM requires FP16 or FP32 output and matching bias");
        // SM75 stores output pairs but loads each bias scalar separately.
        const uintptr_t scalar_alignment = out_dtype == torch::kFloat32 ? 4u : 2u;
        TORCH_CHECK((uintptr_t(Y.data_ptr()) & (2 * scalar_alignment - 1)) == 0,
                    "Jetfire SM75 GEMM requires pair-aligned output");
        TORCH_CHECK((uintptr_t(bias_ptr) & (scalar_alignment - 1)) == 0,
                    "Jetfire SM75 GEMM requires ", scalar_alignment, "-byte aligned bias");
    }

    const int64_t R = has_lora ? lora_w_opt->size(1) : 0;
    CUfunction sm75_lora_fn = nullptr;
    if (ds.is_sm75 && has_lora && sm75_fused_lora_enabled()) {
        // Select after bias conversion: FP32 also covers BF16 and mixed-bias promotion.
        const int idx = jf_sm75_lora::index(R, left_e8m0, right_e8m0, out_dtype == torch::kFloat32);
        if (idx >= 0) sm75_lora_fn = ds.sm75_lora_fns[idx];
    }
    const bool fuse_lora_in_kernel = sm75_lora_fn != nullptr ||
        (!ds.is_sm75 && has_lora && R >= 1 && R <= 64 && out_dtype == torch::kBFloat16);

    const uint16_t* lh_ptr = nullptr;
    const uint16_t* lw_ptr = nullptr;
    int r_arg = 0;
    torch::Tensor lh_c, lw_c;
    if (fuse_lora_in_kernel) {
        // U3 reads FP16 hidden and up factors even for promoted FP32 output.
        // Finite BF16/FP32 values outside the FP16 range (max 65504) can
        // overflow on conversion. Callers must ensure both factors fit.
        const auto lora_dtype = ds.is_sm75 ? torch::kHalf : torch::kBFloat16;
        lh_c = (lora_h_opt->scalar_type() == lora_dtype) ? *lora_h_opt : lora_h_opt->to(lora_dtype);
        lh_c = lh_c.reshape({M, R});
        if (!lh_c.is_contiguous()) lh_c = lh_c.contiguous();
        lw_c = (lora_w_opt->scalar_type() == lora_dtype) ? *lora_w_opt : lora_w_opt->to(lora_dtype);
        if (!lw_c.is_contiguous()) lw_c = lw_c.contiguous();
        lh_ptr = (const uint16_t*)lh_c.data_ptr();
        lw_ptr = (const uint16_t*)lw_c.data_ptr();
        r_arg = (int)R;
    }

    const void* sa_ptr = ls_c.data_ptr();
    void* y_ptr = Y.data_ptr();

    // Check structural eligibility for the SM86 aligned 128x128 kernel:
    // slides the final 128-row tile inside packed rows, requires full 128-col N & 64-col K tiles.
    const bool aligned_eligible =
        ds.is_sm86 && ds.sm_count > 0 && out_dtype == torch::kBFloat16 && right_e8m0 &&
        M_pad >= 128 && N == N_pad && N % 128 == 0 &&
        K == K_pad && K >= 128 && K % 64 == 0 && K <= std::numeric_limits<int>::max() / 64 &&
        right_codes.size(transpose_right ? 1 : 0) == K &&
        ls_c.numel() == (M_pad / 32) * (K / 32) && right_scales.numel() == (N / 32) * (K / 32) &&
        ls_c.scalar_type() == (left_e8m0 ? torch::kUInt8 : torch::kFloat32) &&
        right_scales.scalar_type() == torch::kUInt8 &&
        ((uintptr_t(a_ptr) | uintptr_t(rc_ptr) | uintptr_t(y_ptr)) & 15u) == 0 &&
        (uintptr_t(sa_ptr) & (left_e8m0 ? 1u : 7u)) == 0 && (uintptr_t(rs_ptr) & 1u) == 0 &&
        (left_e8m0 || (!bias_ptr && !fuse_lora_in_kernel));

    // Aligned SM86 projections can use a full tile even for short sequence chunks.
    bool use_small_m = !ds.is_sm75 && !aligned_eligible && (M <= 768 && out_dtype == torch::kBFloat16);
    FnId fn_id;
    int BM, threads, smem;
    int scale_idx = (!left_e8m0 ? 1 : 0) + (!right_e8m0 ? 2 : 0);
    if (use_small_m) {
        BM = 64; threads = 128; smem = kSmem64;
        fn_id = (FnId)((fuse_lora_in_kernel ? FN_64_E8_E8_BF16_LORA : FN_64_E8_E8_BF16) + scale_idx);
    } else {
        BM = 128; threads = 256; smem = ds.is_sm75 ? kSmemSm75 : kSmem128;
        if (out_dtype == torch::kBFloat16) {
            fn_id = (FnId)((fuse_lora_in_kernel ? FN_128_E8_E8_BF16_LORA : FN_128_E8_E8_BF16) + scale_idx);
        } else if (out_dtype == torch::kHalf) {
            fn_id = (FnId)(FN_128_E8_E8_FP16 + scale_idx);
        } else {
            TORCH_CHECK(out_dtype == torch::kFloat32, "Unsupported output dtype");
            fn_id = (FnId)(FN_128_E8_E8_FP32 + scale_idx);
        }
    }

    const bool use_k128 = ds.is_sm86 && aligned_eligible && k128 && transpose_right && left_e8m0 && K % 128 == 0;
    if (use_k128) {
        smem = kSmemK128;
        if (fuse_lora_in_kernel) {
            fn_id = bias_ptr ? FN_ALIGNED_K128_LORA_BIAS : FN_ALIGNED_K128_LORA;
        } else {
            fn_id = bias_ptr ? FN_ALIGNED_K128_BIAS : FN_ALIGNED_K128;
        }
    } else if (aligned_eligible) {
        // S12 traverses alternate groups in reverse order for reuse across CTA groups.
        if (left_e8m0) {
            if (fuse_lora_in_kernel) {
                fn_id = bias_ptr ? FN_ALIGNED_LORA_BIAS_S12 : FN_ALIGNED_LORA_S12;
            } else {
                fn_id = bias_ptr ? FN_ALIGNED_BIAS_S12 : FN_ALIGNED_E8_S12;
            }
        } else {
            fn_id = FN_ALIGNED_FP_S12;
        }
    }
    // U3 bounds unpadded LoRA weights by logical N and stores with stride Np.
    int m = (int)M, n = (int)(sm75_lora_fn ? logical_N : N), k = (int)(sm75_lora_fn ? logical_K : K);
    int mp = (int)M_pad, np = (int)N_pad, kp = (int)K_pad;
    int mt = (int)(M_pad / 32), nt = (int)(N_pad / 32), kt = (int)(K_pad / 32);

    void* params[] = {
        &a_ptr, &rc_ptr, &sa_ptr, &rs_ptr, &bias_ptr, &y_ptr,
        &m, &n, &k, &mp, &np, &kp, &mt, &nt, &kt,
        &lh_ptr, &lw_ptr, &r_arg
    };
    const int64_t grid_rows = ds.is_sm75 ? M_pad : M;
    unsigned int grids = (unsigned int)(((grid_rows + BM - 1) / BM) * ((N + 127) / 128));
    // The aligned gate includes BF16, right E8M0, Mp >= 128 and full N128/K64 tiles.
    // Only fused ranks 1..64 have both BF16 LoRA pointers in params.
    const bool sm86_tail = aligned_eligible && left_e8m0 && !k128 && sm86_tail_enabled();
    const bool lora_bn64 = sm86_tail && transpose_right && fuse_lora_in_kernel;
    unsigned int tail_tiles = 0;
    FnId tail_fn = FN_ALIGNED_E8_S12_TAIL;
    if (ds.is_sm86 && (fn_id == FN_ALIGNED_E8_S12 || fn_id == FN_ALIGNED_FP_S12 || lora_bn64)) {
        const unsigned int wave = 2u * ds.sm_count;
        if (grids < wave) {
            // All aligned kernels use 256 threads. Mp rounds M to 32, so both
            // tile heights preserve the last CTA's slide and masked stores.
            if (lora_bn64) {
                fn_id = FN_SM86_LORA_TAIL_BN64;
                grids *= 2;
                smem = kSmem64;
            } else if (sm86_tail && !has_lora && !bias_ptr) {
                fn_id = FN_SM86_BM64_N128_2STAGE;
                grids = (unsigned int)(((M_pad + 63) / 64) * (N / 128));
                smem = kSmemSm86Bm64;
            }
        } else if (K >= 4096) {
            // Keep full S12 waves. BN64 reconstructs the suffix's first pid
            // as total_tiles - gridDim.x / 2, including for LoRA + bias.
            const unsigned int rem = grids % wave;
            if (rem > 0 && rem <= wave / 4) {
                tail_tiles = rem;
                if (lora_bn64) tail_fn = FN_SM86_LORA_TAIL_BN64;
                else if (fn_id == FN_ALIGNED_FP_S12) tail_fn = FN_ALIGNED_FP_S12_TAIL;
            }
        }
    }
    const unsigned int grid_bm64 = ds.is_sm75 && !has_lora && left_e8m0 && right_e8m0
        ? sm75_bm64_grid(M_pad, logical_N, logical_K, ds.sm_count) : 0;
    CUresult res;
    if (grid_bm64) {
        // The validated physical dtype also selects the bias ABI after promotion.
        CUfunction fn = ds.sm75_bm64_fns[out_dtype == torch::kFloat32];
        res = cuLaunchKernel(
            fn, grid_bm64, 1, 1, kSm75Bm64Threads, 1, 1, kSm75Bm64Smem, stream, params, nullptr
        );
    } else if (sm75_lora_fn) {
        res = cuLaunchKernel(
            sm75_lora_fn, jf_sm75_lora::grid_size(mp, np), 1, 1, jf_sm75_lora::threads, 1, 1,
            jf_sm75_lora::smem_bytes, stream, params, nullptr
        );
    } else {
        res = cuLaunchKernel(
            checked_fn(ds, fn_id), grids - tail_tiles, 1, 1, (unsigned int)threads, 1, 1,
            (unsigned int)smem, stream, params, nullptr
        );
    }
    TORCH_CHECK(res == CUDA_SUCCESS, "jf_gemm launch failed: ", (int)res);
    if (grid_bm64) {
        ds.count_dispatch(DK_SM75_BM64);
    } else if (sm75_lora_fn) {
        ds.count_dispatch(DK_SM75_U3);
    } else {
        ds.count_dispatch(classify_gemm_dispatch(ds, pad_sm75, fn_id));
    }
    if (ds.is_sm86 && tail_tiles) {
        res = cuLaunchKernel(
            checked_fn(ds, tail_fn), 2 * tail_tiles, 1, 1, 256, 1, 1,
            kSmem64, stream, params, nullptr
        );
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_gemm tail launch failed: ", (int)res);
        ds.count_dispatch(DK_SM86_TAIL_SPLIT);
    }

    if (N != logical_N) Y = Y.narrow(1, 0, logical_N).contiguous();
    if (out_dtype != requested_dtype) Y = Y.to(requested_dtype);
    if (has_lora && !fuse_lora_in_kernel) {
        return jf_lora_up_add_internal(Y, *lora_h_opt, *lora_w_opt);
    }
    return Y;
}

torch::Tensor cuda_linear_forward(
    const torch::Tensor& x,
    const torch::Tensor& w_codes,
    const torch::Tensor& w_scales,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& weight_bf16_for_backward,
    int64_t out_features,
    int64_t in_features,
    c10::string_view scale_format,
    c10::string_view weight_scale_format,
    c10::string_view mode,
    c10::string_view backward_scale_format,
    bool stochastic_rounding
) {
    (void)weight_bf16_for_backward;
    (void)stochastic_rounding;
    bool k128 = check_forward_format(scale_format, in_features);
    bool weight_k128 = check_forward_format(weight_scale_format, in_features);
    check_linear_mode(mode, backward_scale_format);
    TORCH_CHECK_VALUE(x.dim() >= 1 && x.size(-1) == in_features, "Expected x shaped (*, K) matching in_features");
    int64_t M = matrix_rows(x);
    bool left_e8 = (scale_format != "fp32");
    bool right_e8 = (weight_scale_format != "fp32");
    auto [xc, xs] = jf_quantize_internal(x, left_e8, false, 0ULL, k128);
    auto y = jf_gemm_internal(
        xc, xs, w_codes, w_scales, bias,
        M, out_features, in_features,
        left_e8, right_e8, true, x.scalar_type(),
        c10::nullopt, c10::nullopt, k128 && weight_k128
    );
    return reshape_linear_out(y, x, out_features);
}

torch::Tensor cuda_prequantized_linear_forward(
    const torch::Tensor& x_carrier,
    const torch::Tensor& x_codes,
    const torch::Tensor& x_scales,
    const torch::Tensor& w_codes,
    const torch::Tensor& w_scales,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& weight_bf16_for_backward,
    int64_t out_features,
    int64_t in_features,
    c10::string_view scale_format,
    c10::string_view weight_scale_format,
    c10::string_view mode,
    c10::string_view backward_scale_format,
    bool stochastic_rounding
) {
    (void)weight_bf16_for_backward;
    (void)stochastic_rounding;
    bool k128 = check_forward_format(scale_format, in_features);
    bool weight_k128 = check_forward_format(weight_scale_format, in_features);
    check_linear_mode(mode, backward_scale_format);
    TORCH_CHECK_VALUE(x_carrier.dim() >= 1 && x_carrier.size(-1) == in_features, "Expected x_carrier matching in_features");
    int64_t M = matrix_rows(x_carrier);
    TORCH_CHECK_VALUE(x_codes.device() == x_carrier.device(), "Payload and carrier must be on the same device");
    bool left_e8 = (scale_format != "fp32");
    bool right_e8 = (weight_scale_format != "fp32");
    auto y = jf_gemm_internal(
        x_codes, x_scales, w_codes, w_scales, bias,
        M, out_features, in_features,
        left_e8, right_e8, true, x_carrier.scalar_type(),
        c10::nullopt, c10::nullopt, k128 && weight_k128
    );
    return reshape_linear_out(y, x_carrier, out_features);
}

torch::Tensor cuda_linear_backward(
    const torch::Tensor& grad_output,
    const c10::optional<torch::Tensor>& w_codes,
    const c10::optional<torch::Tensor>& w_scales,
    const c10::optional<torch::Tensor>& weight_bf16_for_backward,
    int64_t out_features,
    int64_t in_features,
    c10::string_view weight_scale_format,
    c10::string_view mode,
    c10::string_view backward_scale_format,
    bool stochastic_rounding
) {
    if (check_forward_format(weight_scale_format, in_features)) weight_scale_format = "e8m0";
    check_linear_mode(mode, backward_scale_format);
    TORCH_CHECK_VALUE(grad_output.dim() >= 1 && grad_output.size(-1) == out_features, "Expected grad_output matching out_features");
    int64_t M = matrix_rows(grad_output);

    if (mode == "forward_int8_backward_bf16") {
        c10::cuda::CUDAGuard guard(grad_output.device());
        DeviceState& ds = ensure_device_loaded(grad_output.get_device());
        TORCH_CHECK(!ds.is_sm75, "Jetfire SM75 backward requires bidirectional_int8, "
                    "forward_int8_backward_bf16 uses dense BF16 matmul");
        torch::Tensor w_dense;
        if (weight_bf16_for_backward.has_value() && weight_bf16_for_backward->defined()) {
            w_dense = *weight_bf16_for_backward;
            TORCH_CHECK_VALUE(w_dense.device() == grad_output.device() && supported_type(w_dense.scalar_type()) &&
                              w_dense.sizes() == torch::IntArrayRef({out_features, in_features}),
                              "Backward weight must match the weight shape and gradient device");
        } else {
            TORCH_CHECK_VALUE(w_codes.has_value() && w_codes->defined() && w_scales.has_value() && w_scales->defined(),
                              "forward_int8_backward_bf16 requires weight_bf16_for_backward or quantized weights");
            check_packed_layout(*w_codes, *w_scales, out_features, in_features, weight_scale_format);
            TORCH_CHECK_VALUE(w_codes->device() == grad_output.device(), "Expected packed backward weight on the gradient device");
            auto s_f32 = (weight_scale_format == "e8m0")
                ? (at::bitwise_left_shift(w_scales->to(torch::kInt32), 23).view(torch::kFloat32))
                      .masked_fill(*w_scales == 255, std::numeric_limits<float>::quiet_NaN())
                : w_scales->to(torch::kFloat32);
            int64_t rt = w_scales->size(0), ct = w_scales->size(1);
            auto tiles = w_codes->reshape({rt, 32, ct, 32}).to(torch::kFloat32) * s_f32.unsqueeze(1).unsqueeze(3);
            w_dense = tiles.reshape({rt * 32, ct * 32}).slice(0, 0, out_features).slice(1, 0, in_features).to(torch::kBFloat16);
        }
        c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::DispatchKey::AutocastCUDA);
        auto g2 = grad_output.reshape({M, out_features}).to(torch::kBFloat16);
        auto dx = at::matmul(g2, w_dense.to(torch::kBFloat16)).to(grad_output.scalar_type());
        return reshape_linear_out(dx, grad_output, in_features);
    }

    TORCH_CHECK_VALUE(w_codes.has_value() && w_codes->defined() && w_scales.has_value() && w_scales->defined(),
                      "bidirectional_int8 backward requires w_codes and w_scales");
    bool dy_e8 = (backward_scale_format == "e8m0");
    bool w_e8 = (weight_scale_format == "e8m0");
    uint64_t seed = stochastic_rounding ? next_sr_seed() : 0ULL;
    auto [dy_c, dy_s] = jf_quantize_internal(grad_output, dy_e8, stochastic_rounding, seed);
    auto dx = jf_gemm_internal(
        dy_c, dy_s, *w_codes, *w_scales, c10::nullopt,
        M, in_features, out_features,
        dy_e8, w_e8, false, grad_output.scalar_type()
    );
    return reshape_linear_out(dx, grad_output, in_features);
}

torch::Tensor cuda_linear_lora_forward(
    const torch::Tensor& x,
    const torch::Tensor& w_codes,
    const torch::Tensor& w_scales,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& weight_bf16_for_backward,
    const torch::Tensor& lora_h,
    const torch::Tensor& lora_w,
    int64_t out_features,
    int64_t in_features,
    c10::string_view scale_format,
    c10::string_view weight_scale_format,
    c10::string_view mode,
    c10::string_view backward_scale_format,
    bool stochastic_rounding
) {
    (void)weight_bf16_for_backward;
    (void)stochastic_rounding;
    bool k128 = check_forward_format(scale_format, in_features);
    bool weight_k128 = check_forward_format(weight_scale_format, in_features);
    check_linear_mode(mode, backward_scale_format);
    TORCH_CHECK_VALUE(x.dim() >= 1 && x.size(-1) == in_features, "Expected x matching in_features");
    int64_t M = matrix_rows(x);
    bool left_e8 = (scale_format != "fp32");
    bool right_e8 = (weight_scale_format != "fp32");
    auto [xc, xs] = jf_quantize_internal(x, left_e8, false, 0ULL, k128);
    auto y = jf_gemm_internal(
        xc, xs, w_codes, w_scales, bias,
        M, out_features, in_features,
        left_e8, right_e8, true, x.scalar_type(),
        lora_h, lora_w, k128 && weight_k128
    );
    return reshape_linear_out(y, x, out_features);
}

torch::Tensor cuda_prequantized_lora_forward(
    const torch::Tensor& x_carrier,
    const torch::Tensor& x_codes,
    const torch::Tensor& x_scales,
    const torch::Tensor& w_codes,
    const torch::Tensor& w_scales,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& weight_bf16_for_backward,
    const torch::Tensor& lora_h,
    const torch::Tensor& lora_w,
    int64_t out_features,
    int64_t in_features,
    c10::string_view scale_format,
    c10::string_view weight_scale_format,
    c10::string_view mode,
    c10::string_view backward_scale_format,
    bool stochastic_rounding
) {
    (void)weight_bf16_for_backward;
    (void)stochastic_rounding;
    bool k128 = check_forward_format(scale_format, in_features);
    bool weight_k128 = check_forward_format(weight_scale_format, in_features);
    check_linear_mode(mode, backward_scale_format);
    TORCH_CHECK_VALUE(x_carrier.dim() >= 1 && x_carrier.size(-1) == in_features, "Expected x_carrier matching in_features");
    int64_t M = matrix_rows(x_carrier);
    TORCH_CHECK_VALUE(x_codes.device() == x_carrier.device(), "Payload and carrier must be on the same device");
    bool left_e8 = (scale_format != "fp32");
    bool right_e8 = (weight_scale_format != "fp32");
    auto y = jf_gemm_internal(
        x_codes, x_scales, w_codes, w_scales, bias,
        M, out_features, in_features,
        left_e8, right_e8, true, x_carrier.scalar_type(),
        lora_h, lora_w, k128 && weight_k128
    );
    return reshape_linear_out(y, x_carrier, out_features);
}

torch::Tensor cuda_lora_up_add_any(
    const torch::Tensor& base,
    const torch::Tensor& hidden,
    const torch::Tensor& weight
) {
    // Internal GEMM callers also use the dense FP32 fallback. Only the
    // standalone op requires a native output dtype and matching FP16 factors.
    TORCH_CHECK_VALUE(base.scalar_type() == torch::kBFloat16 || base.scalar_type() == torch::kHalf,
                      "_lora_up_add_any requires a BF16 or FP16 base");
    if (base.scalar_type() == torch::kHalf) {
        TORCH_CHECK_VALUE(hidden.scalar_type() == torch::kHalf && weight.scalar_type() == torch::kHalf,
                          "_lora_up_add_any requires FP16 hidden and weight for an FP16 base");
    }
    return jf_lora_up_add_internal(base, hidden, weight);
}

static inline int round_mode_code(c10::string_view rounding) {
    if (rounding == "float") return 0;
    if (rounding == "input") return 1;
    if (rounding == "affine") return 2;
    TORCH_CHECK_VALUE(false, "Invalid rounding mode");
    return 0;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cuda_fused_gelu_quant_fwd(
    const torch::Tensor& x,
    c10::string_view approximate,
    c10::ScalarType out_dtype,
    c10::string_view scale_format,
    bool write_fp
) {
    TORCH_CHECK_VALUE(supported_type(out_dtype), "Expected a BF16, FP16 or FP32 output");
    TORCH_CHECK_VALUE(approximate == "none" || approximate == "tanh", "approximate must be none or tanh");
    int64_t K = x.size(-1);
    int64_t M = matrix_rows(x);
    int64_t Mt = (M + 31) / 32;
    int64_t Kt = (K + 31) / 32;
    bool k128 = check_forward_format(scale_format, K);
    bool is_e8 = (scale_format != "fp32");
    auto Y = torch::empty(x.sizes(), x.options().dtype(out_dtype));

    if (M == 0 || K == 0) {
        auto Q = torch::empty({Mt * 32, Kt * 32}, x.options().dtype(torch::kInt8));
        auto S = torch::empty({Mt, Kt}, x.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
        return {Y, Q, S};
    }

    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());
    if (x.scalar_type() == torch::kBFloat16 && out_dtype == torch::kBFloat16 &&
        ds.has_bf16_kernel(FN_FUSED_GELU_Q_BF16)) {
        auto x_c = x.is_contiguous() ? x : x.contiguous();
        auto Q = torch::empty({Mt * 32, Kt * 32}, x.options().dtype(torch::kInt8));
        auto S = torch::empty({Mt, Kt}, x.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
        const void* xp = x_c.data_ptr();
        void* yp = Y.data_ptr();
        void* qp = Q.data_ptr();
        void* sp = S.data_ptr();
        int m = (int)M, k = (int)K, mt = (int)Mt, kt = (int)Kt;
        int flags = ((approximate == "tanh") ? 1 : 0) | (is_e8 ? 2 : 0) | (write_fp ? 4 : 0) | (k128 ? 8 : 0);
        void* params[] = { &xp, &yp, &qp, &sp, &m, &k, &mt, &kt, &flags };
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        auto grid = quant_grid(Mt, Kt);
        CUresult res = cuLaunchKernel(
            checked_fn(ds, FN_FUSED_GELU_Q_BF16), grid.x, grid.y, grid.z, 128, 1, 1, 0, stream, params, nullptr
        );
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_fused_gelu_quant_bf16 launch failed: ", (int)res);
        return {Y, Q, S};
    }

    auto val = at::gelu(x.to(torch::kFloat32), approximate).to(out_dtype);
    if (write_fp) Y.copy_(val);
    auto [Q, S] = jf_quantize_internal(val, is_e8, false, 0ULL, k128);
    return {Y, Q, S};
}

torch::Tensor cuda_fused_gelu_quant_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    c10::string_view approximate
) {
    TORCH_CHECK_VALUE(approximate == "none" || approximate == "tanh", "approximate must be none or tanh");
    (void)matrix_rows(x);
    TORCH_CHECK_VALUE(dy.is_cuda() && dy.device() == x.device() && dy.sizes() == x.sizes() && supported_type(dy.scalar_type()),
                      "dy must match the producer output shape and device");
    int64_t numel = x.numel();
    auto dx = torch::empty(x.sizes(), x.options());
    if (numel == 0) return dx;
    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());
    if (x.scalar_type() == torch::kBFloat16 && dy.scalar_type() == torch::kBFloat16 &&
        ds.has_bf16_kernel(FN_FUSED_GELU_BWD_BF16)) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto dyc = dy.is_contiguous() ? dy : dy.contiguous();
        const void* xp = xc.data_ptr();
        const void* dyp = dyc.data_ptr();
        void* dxp = dx.data_ptr();
        int flags = (approximate == "tanh") ? 1 : 0;
        void* params[] = { &xp, &dyp, &dxp, &numel, &flags };
        int64_t vecs = (numel + 7) / 8;
        unsigned int gx = (unsigned int)((vecs + 255) / 256);
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        CUresult res = cuLaunchKernel(checked_fn(ds, FN_FUSED_GELU_BWD_BF16), gx, 1, 1, 256, 1, 1, 0, stream, params, nullptr);
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_fused_gelu_bwd_bf16 launch failed: ", (int)res);
        return dx;
    }
    return at::gelu_backward(dy.to(torch::kFloat32), x.to(torch::kFloat32), approximate).to(x.scalar_type());
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cuda_fused_swiglu_quant_fwd(
    const torch::Tensor& gate,
    const torch::Tensor& up,
    c10::ScalarType out_dtype,
    c10::string_view scale_format,
    bool write_fp
) {
    TORCH_CHECK_VALUE(supported_type(out_dtype), "Expected a BF16, FP16 or FP32 output");
    int64_t K = gate.size(-1);
    int64_t M = matrix_rows(gate);
    TORCH_CHECK_VALUE(up.is_cuda() && up.device() == gate.device() && up.sizes() == gate.sizes() &&
                      up.scalar_type() == gate.scalar_type(),
                      "SwiGLU gate and up must have identical shape, dtype and device");
    int64_t Mt = (M + 31) / 32;
    int64_t Kt = (K + 31) / 32;
    bool k128 = check_forward_format(scale_format, K);
    bool is_e8 = (scale_format != "fp32");
    auto Y = torch::empty(gate.sizes(), gate.options().dtype(out_dtype));

    if (M == 0 || K == 0) {
        auto Q = torch::empty({Mt * 32, Kt * 32}, gate.options().dtype(torch::kInt8));
        auto S = torch::empty({Mt, Kt}, gate.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
        return {Y, Q, S};
    }

    c10::cuda::CUDAGuard guard(gate.device());
    DeviceState& ds = ensure_device_loaded(gate.get_device());
    if (gate.scalar_type() == torch::kBFloat16 && out_dtype == torch::kBFloat16 &&
        ds.has_bf16_kernel(FN_FUSED_SWIGLU_Q_BF16)) {
        auto gc = gate.is_contiguous() ? gate : gate.contiguous();
        auto uc = up.is_contiguous() ? up : up.contiguous();
        auto Q = torch::empty({Mt * 32, Kt * 32}, gate.options().dtype(torch::kInt8));
        auto S = torch::empty({Mt, Kt}, gate.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
        const void* gp = gc.data_ptr();
        const void* up_p = uc.data_ptr();
        void* yp = Y.data_ptr();
        void* qp = Q.data_ptr();
        void* sp = S.data_ptr();
        int m = (int)M, k = (int)K, mt = (int)Mt, kt = (int)Kt;
        int flags = (is_e8 ? 2 : 0) | (write_fp ? 4 : 0) | (k128 ? 8 : 0);
        void* params[] = { &gp, &up_p, &yp, &qp, &sp, &m, &k, &mt, &kt, &flags };
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        auto grid = quant_grid(Mt, Kt);
        CUresult res = cuLaunchKernel(
            checked_fn(ds, FN_FUSED_SWIGLU_Q_BF16), grid.x, grid.y, grid.z, 128, 1, 1, 0, stream, params, nullptr
        );
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_fused_swiglu_quant_bf16 launch failed: ", (int)res);
        return {Y, Q, S};
    }

    auto val = (at::silu(gate.to(torch::kFloat32)) * up.to(torch::kFloat32)).to(out_dtype);
    if (write_fp) Y.copy_(val);
    auto [Q, S] = jf_quantize_internal(val, is_e8, false, 0ULL, k128);
    return {Y, Q, S};
}

std::tuple<torch::Tensor, torch::Tensor> cuda_fused_swiglu_quant_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& gate,
    const torch::Tensor& up
) {
    (void)matrix_rows(gate);
    TORCH_CHECK_VALUE(up.is_cuda() && up.device() == gate.device() && up.sizes() == gate.sizes() &&
                      up.scalar_type() == gate.scalar_type(),
                      "SwiGLU gate and up must have identical shape, dtype and device");
    TORCH_CHECK_VALUE(dy.is_cuda() && dy.device() == gate.device() && dy.sizes() == gate.sizes() &&
                      supported_type(dy.scalar_type()),
                      "dy must match the producer output shape and device");
    int64_t numel = gate.numel();
    auto dg = torch::empty(gate.sizes(), gate.options());
    auto du = torch::empty(up.sizes(), up.options());
    if (numel == 0) return {dg, du};
    c10::cuda::CUDAGuard guard(gate.device());
    DeviceState& ds = ensure_device_loaded(gate.get_device());
    if (gate.scalar_type() == torch::kBFloat16 && dy.scalar_type() == torch::kBFloat16 &&
        ds.has_bf16_kernel(FN_FUSED_SWIGLU_BWD_BF16)) {
        auto gc = gate.is_contiguous() ? gate : gate.contiguous();
        auto uc = up.is_contiguous() ? up : up.contiguous();
        auto dyc = dy.is_contiguous() ? dy : dy.contiguous();
        const void* gp = gc.data_ptr();
        const void* up_p = uc.data_ptr();
        const void* dyp = dyc.data_ptr();
        void* dgp = dg.data_ptr();
        void* dup = du.data_ptr();
        void* params[] = { &gp, &up_p, &dyp, &dgp, &dup, &numel };
        int64_t vecs = (numel + 7) / 8;
        unsigned int gx = (unsigned int)((vecs + 255) / 256);
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        CUresult res = cuLaunchKernel(checked_fn(ds, FN_FUSED_SWIGLU_BWD_BF16), gx, 1, 1, 256, 1, 1, 0, stream, params, nullptr);
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_fused_swiglu_bwd_bf16 launch failed: ", (int)res);
        return {dg, du};
    }
    auto gf = gate.to(torch::kFloat32);
    auto uf = up.to(torch::kFloat32);
    auto dyf = dy.to(torch::kFloat32);
    auto sig = at::sigmoid(gf);
    return {
        (dyf * uf * sig * (1.0f + gf * (1.0f - sig))).to(gate.scalar_type()),
        (dyf * gf * sig).to(up.scalar_type()),
    };
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cuda_fused_situ_glu_quant_fwd(
    const torch::Tensor& x,
    c10::ScalarType out_dtype,
    c10::string_view scale_format,
    bool write_fp
) {
    TORCH_CHECK_VALUE(supported_type(out_dtype), "Expected a BF16, FP16 or FP32 output");
    int64_t full_k = x.size(-1);
    TORCH_CHECK_VALUE((full_k & 1) == 0, "Expected even last dimension for [hidden, gate]");
    int64_t K = full_k / 2;
    int64_t M = matrix_rows(x);
    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end());
    out_sizes.back() = K;
    int64_t Mt = (M + 31) / 32;
    int64_t Kt = (K + 31) / 32;
    bool k128 = check_forward_format(scale_format, K);
    bool is_e8 = (scale_format != "fp32");
    auto Y = torch::empty(out_sizes, x.options().dtype(out_dtype));

    if (M == 0 || K == 0) {
        auto Q = torch::empty({Mt * 32, Kt * 32}, x.options().dtype(torch::kInt8));
        auto S = torch::empty({Mt, Kt}, x.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
        return {Y, Q, S};
    }

    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());
    if (x.scalar_type() == torch::kBFloat16 && out_dtype == torch::kBFloat16 &&
        ds.has_bf16_kernel(FN_FUSED_SITU_GLU_Q_BF16)) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto Q = torch::empty({Mt * 32, Kt * 32}, x.options().dtype(torch::kInt8));
        auto S = torch::empty({Mt, Kt}, x.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
        const void* xp = xc.data_ptr();
        void* yp = Y.data_ptr();
        void* qp = Q.data_ptr();
        void* sp = S.data_ptr();
        int m = (int)M, k = (int)K, mt = (int)Mt, kt = (int)Kt;
        int flags = (is_e8 ? 2 : 0) | (write_fp ? 4 : 0) | (k128 ? 8 : 0);
        void* params[] = { &xp, &yp, &qp, &sp, &m, &k, &mt, &kt, &flags };
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        auto grid = quant_grid(Mt, Kt);
        CUresult res = cuLaunchKernel(
            checked_fn(ds, FN_FUSED_SITU_GLU_Q_BF16), grid.x, grid.y, grid.z, 128, 1, 1, 0, stream, params, nullptr
        );
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_fused_situ_glu_quant_bf16 launch failed: ", (int)res);
        return {Y, Q, S};
    }

    auto parts = x.to(torch::kFloat32).chunk(2, -1);
    auto hidden = parts[0], gate = parts[1];
    // tanh saturates infinities, so preserve raw exceptions for the quantizer.
    const auto nonfinite = ~torch::isfinite(hidden) | ~torch::isfinite(gate);
    auto val = ((4.0f * at::tanh(gate / 4.0f) * at::sigmoid(gate)) * (25.0f * at::tanh(hidden / 25.0f))).to(out_dtype);
    val.masked_fill_(nonfinite, std::numeric_limits<float>::quiet_NaN());
    if (write_fp) Y.copy_(val);
    auto [Q, S] = jf_quantize_internal(val, is_e8, false, 0ULL, k128);
    return {Y, Q, S};
}

torch::Tensor cuda_fused_situ_glu_quant_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x
) {
    int64_t full_k = x.size(-1);
    TORCH_CHECK_VALUE((full_k & 1) == 0, "Expected even last dimension for [hidden, gate]");
    int64_t K = full_k / 2;
    int64_t M = matrix_rows(x);
    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end());
    out_sizes.back() = K;
    TORCH_CHECK_VALUE(dy.is_cuda() && dy.device() == x.device() && dy.sizes() == torch::IntArrayRef(out_sizes) &&
                      supported_type(dy.scalar_type()),
                      "dy must match the producer output shape and device");
    auto dx = torch::empty(x.sizes(), x.options());
    if (M == 0 || K == 0) return dx;
    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());
    if (x.scalar_type() == torch::kBFloat16 && dy.scalar_type() == torch::kBFloat16 &&
        ds.has_bf16_kernel(FN_FUSED_SITU_GLU_BWD_BF16)) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto dyc = dy.is_contiguous() ? dy : dy.contiguous();
        const void* xp = xc.data_ptr();
        const void* dyp = dyc.data_ptr();
        void* dxp = dx.data_ptr();
        int m = (int)M, k = (int)K;
        void* params[] = { &xp, &dyp, &dxp, &m, &k };
        unsigned int gx = (unsigned int)((((K + 7) / 8) + 255) / 256);
        unsigned int gy = (unsigned int)std::min<int64_t>(M, 65535);
        unsigned int gz = (unsigned int)((M + 65534) / 65535);
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        CUresult res = cuLaunchKernel(checked_fn(ds, FN_FUSED_SITU_GLU_BWD_BF16), gx, gy, gz, 256, 1, 1, 0, stream, params, nullptr);
        TORCH_CHECK(res == CUDA_SUCCESS, "jf_fused_situ_glu_bwd_bf16 launch failed: ", (int)res);
        return dx;
    }
    auto parts = x.to(torch::kFloat32).chunk(2, -1);
    auto hidden = parts[0], gate = parts[1];
    auto dyf = dy.to(torch::kFloat32);
    auto tg = at::tanh(gate / 4.0f);
    auto th = at::tanh(hidden / 25.0f);
    auto sig = at::sigmoid(gate);
    auto dh = dyf * (4.0f * tg * sig) * (1.0f - th.square());
    auto dg = dyf * (25.0f * th) * sig * (1.0f - tg.square() + 4.0f * tg * (1.0f - sig));
    return at::cat({dh, dg}, -1).to(x.scalar_type());
}

static int64_t check_norm_layout(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight_opt,
    const c10::optional<torch::Tensor>& bias_opt,
    const c10::optional<torch::Tensor>& scale_opt,
    const c10::optional<torch::Tensor>& shift_opt,
    const c10::optional<torch::Tensor>& sample_ids_opt
) {
    int64_t M = matrix_rows(x), D = x.size(-1);
    TORCH_CHECK_VALUE(D > 0, "Norm requires positive width");
    for (const auto* param : {&weight_opt, &bias_opt, &scale_opt, &shift_opt}) {
        if (!*param || !(*param)->defined()) continue;
        const auto& t = **param;
        TORCH_CHECK_VALUE(t.device() == x.device() && supported_type(t.scalar_type()) && t.dim() && t.size(-1) == D,
                          "Norm parameters must match input device and width");
        if (param == &weight_opt || param == &bias_opt) {
            TORCH_CHECK_VALUE(t.dim() == 1, "Expected one affine weight or bias per channel");
        }
    }
    bool has_mod = scale_opt && scale_opt->defined();
    bool has_shift = shift_opt && shift_opt->defined();
    bool has_ids = sample_ids_opt && sample_ids_opt->defined();
    TORCH_CHECK_VALUE(!has_shift || has_mod, "Norm shift requires scale modulation");
    int64_t seq_len = 1;
    if (has_mod) {
        int64_t samples = scale_opt->numel() / D;
        TORCH_CHECK_VALUE(samples > 0, "Expected nonempty scale modulation");
        if (has_shift) {
            TORCH_CHECK_VALUE(scale_opt->scalar_type() == shift_opt->scalar_type() &&
                              scale_opt->sizes() == shift_opt->sizes(),
                              "Expected matching nonempty scale and shift");
        }
        if (!has_ids) {
            TORCH_CHECK_VALUE(M % samples == 0, "Modulation must evenly partition the flattened rows");
            seq_len = std::max<int64_t>(M / samples, 1);
        } else {
            TORCH_CHECK_VALUE(sample_ids_opt->device() == x.device() &&
                              (sample_ids_opt->scalar_type() == torch::kInt32 || sample_ids_opt->scalar_type() == torch::kInt64) &&
                              sample_ids_opt->dim() == 1 && sample_ids_opt->size(0) == M, "Expected one integer sample ID per flattened row");
            at::_assert_async(((*sample_ids_opt >= 0) & (*sample_ids_opt < samples)).all(), "Invalid modulation sample ID");
        }
    } else {
        TORCH_CHECK_VALUE(!has_ids, "sample_ids requires modulation");
    }

    return seq_len;
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> cuda_norm_mod_impl(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight_opt,
    const c10::optional<torch::Tensor>& bias_opt,
    const c10::optional<torch::Tensor>& scale_opt,
    const c10::optional<torch::Tensor>& shift_opt,
    const c10::optional<torch::Tensor>& sample_ids_opt,
    double eps,
    bool is_layernorm,
    c10::ScalarType out_dtype,
    c10::string_view scale_format,
    bool write_fp,
    c10::string_view rounding
) {
    TORCH_CHECK_VALUE(supported_type(out_dtype), "Expected a BF16, FP16 or FP32 output");
    TORCH_CHECK_VALUE(eps > 0.0, "Invalid norm epsilon");
    int rmode = round_mode_code(rounding);
    check_scale_format(scale_format);
    int64_t D = x.size(-1);
    int64_t seq_len = check_norm_layout(x, weight_opt, bias_opt, scale_opt, shift_opt, sample_ids_opt);
    int64_t M = x.numel() / D;
    int64_t Mt = (M + 31) / 32;
    int64_t Dt = (D + 31) / 32;
    bool is_e8 = (scale_format == "e8m0");
    bool has_w = weight_opt.has_value() && weight_opt->defined();
    bool has_b = bias_opt.has_value() && bias_opt->defined();
    bool has_mod = scale_opt.has_value() && scale_opt->defined();
    bool has_shift = shift_opt.has_value() && shift_opt->defined();
    bool has_ids = sample_ids_opt.has_value() && sample_ids_opt->defined();

    auto Y = torch::empty(x.sizes(), x.options().dtype(out_dtype));
    auto Q = torch::empty({Mt * 32, Dt * 32}, x.options().dtype(torch::kInt8));
    auto S = torch::empty({Mt, Dt}, x.options().dtype(is_e8 ? torch::kUInt8 : torch::kFloat32));
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto mean = torch::empty({is_layernorm ? M : 0}, x.options().dtype(torch::kFloat32));

    if (M == 0) {
        return {Y, Q, S, rstd, mean};
    }

    bool w_ok = !has_w || weight_opt->scalar_type() == torch::kBFloat16 || weight_opt->scalar_type() == torch::kFloat32;
    bool b_ok = !has_b || bias_opt->scalar_type() == torch::kBFloat16 || bias_opt->scalar_type() == torch::kFloat32;
    bool m_ok = !has_mod || scale_opt->scalar_type() == torch::kBFloat16 || scale_opt->scalar_type() == torch::kFloat32;
    bool i_ok = !has_ids || sample_ids_opt->scalar_type() == torch::kInt32 || sample_ids_opt->scalar_type() == torch::kInt64;

    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());
    if (x.scalar_type() == torch::kBFloat16 && out_dtype == torch::kBFloat16 && w_ok && b_ok && m_ok && i_ok &&
        ds.has_bf16_kernel(FN_NORM_STATS_BF16) &&
        ds.has_bf16_kernel(FN_NORM_MOD_Q_STAGE2_BF16)) {
        auto xc = x.is_contiguous() ? x : x.contiguous();
        torch::Tensor wc, bc, scc, shc, idc;
        const void *wp = nullptr, *bp = nullptr, *scp = nullptr, *shp = nullptr, *idp = nullptr;
        if (has_w) { wc = weight_opt->is_contiguous() ? *weight_opt : weight_opt->contiguous(); wp = wc.data_ptr(); }
        if (has_b) { bc = bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous(); bp = bc.data_ptr(); }
        if (has_mod) {
            scc = scale_opt->is_contiguous() ? *scale_opt : scale_opt->contiguous(); scp = scc.data_ptr();
            if (has_shift) { shc = shift_opt->is_contiguous() ? *shift_opt : shift_opt->contiguous(); shp = shc.data_ptr(); }
        }
        if (has_ids) { idc = sample_ids_opt->is_contiguous() ? *sample_ids_opt : sample_ids_opt->contiguous(); idp = idc.data_ptr(); }

        const void* xp = xc.data_ptr();
        void *yp = Y.data_ptr(), *qp = Q.data_ptr(), *sp = S.data_ptr();
        float *rp = rstd.data_ptr<float>(), *mp = is_layernorm ? mean.data_ptr<float>() : nullptr;
        int m_arg = (int)M, d_arg = (int)D, dt_arg = (int)Dt, seq_arg = (int)seq_len;
        float eps_f = (float)eps;
        int flags =
            (is_layernorm ? 1 : 0) |
            (has_w ? 2 : 0) | ((has_w && weight_opt->scalar_type() == torch::kFloat32) ? 4 : 0) |
            (has_b ? 8 : 0) | ((has_b && bias_opt->scalar_type() == torch::kFloat32) ? 16 : 0) |
            (has_mod ? 32 : 0) | ((has_mod && scale_opt->scalar_type() == torch::kFloat32) ? 64 : 0) |
            (has_ids ? 128 : 0) | ((has_ids && sample_ids_opt->scalar_type() == torch::kInt64) ? 256 : 0) |
            (is_e8 ? 512 : 0) |
            (write_fp ? 1024 : 0) |
            ((rmode & 3) << 11) |
            (has_shift ? 8192 : 0);

        void* p_stats[] = { &xp, &rp, &mp, &m_arg, &d_arg, &eps_f, &flags };
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
        CUresult res1 = cuLaunchKernel(
            checked_fn(ds, FN_NORM_STATS_BF16), (unsigned int)((M + 7) / 8), 1, 1, 256, 1, 1, 0, stream, p_stats, nullptr
        );
        TORCH_CHECK(res1 == CUDA_SUCCESS, "jf_norm_stats_bf16 launch failed: ", (int)res1);

        int mt_arg = (int)Mt;
        void* p_s2[] = {
            &xp, &wp, &bp, &scp, &shp, &idp, &rp, &mp, &yp, &qp, &sp,
            &m_arg, &d_arg, &mt_arg, &dt_arg, &seq_arg, &flags
        };
        auto grid = quant_grid(Mt, Dt);
        CUresult res2 = cuLaunchKernel(
            checked_fn(ds, FN_NORM_MOD_Q_STAGE2_BF16), grid.x, grid.y, grid.z, 128, 1, 1, 0, stream, p_s2, nullptr
        );
        TORCH_CHECK(res2 == CUDA_SUCCESS, "jf_norm_mod_q_stage2_bf16 launch failed: ", (int)res2);
        return {Y, Q, S, rstd, mean};
    }

    auto vals = x.reshape({M, D}).to(torch::kFloat32);
    torch::Tensor norm;
    if (is_layernorm) {
        auto [mn, var] = std::tuple<torch::Tensor, torch::Tensor>{vals.mean(-1, true), vals.var(-1, false, true)};
        auto rs = at::rsqrt(var + eps);
        mean.copy_(mn.squeeze(-1));
        rstd.copy_(rs.squeeze(-1));
        norm = (vals - mn) * rs;
    } else {
        auto rs = at::rsqrt(vals.square().mean(-1, true) + eps);
        rstd.copy_(rs.squeeze(-1));
        norm = vals * rs;
    }
    if (rmode == 1) norm = norm.to(x.scalar_type()).to(torch::kFloat32);
    if (has_w) {
        norm = norm * weight_opt->to(torch::kFloat32);
        if (rmode == 1 && weight_opt->scalar_type() == x.scalar_type()) norm = norm.to(x.scalar_type()).to(torch::kFloat32);
    }
    if (has_b) norm = norm + bias_opt->to(torch::kFloat32);
    if (rmode == 2) norm = norm.to(x.scalar_type()).to(torch::kFloat32);
    if (has_mod) {
        auto sc = scale_opt->reshape({-1, D});
        if (rmode == 0) sc = sc.to(torch::kFloat32);
        torch::Tensor fac, sh_b;
        if (!has_ids) {
            norm = norm.reshape({sc.size(0), -1, D});
            fac = (1 + sc).unsqueeze(1);
            if (has_shift) {
                auto sh = shift_opt->reshape({-1, D});
                if (rmode == 0) sh = sh.to(torch::kFloat32);
                sh_b = sh.unsqueeze(1);
            }
        } else {
            auto idx64 = sample_ids_opt->to(torch::kInt64);
            fac = (1 + sc).index_select(0, idx64);
            if (has_shift) {
                auto sh = shift_opt->reshape({-1, D});
                if (rmode == 0) sh = sh.to(torch::kFloat32);
                sh_b = sh.index_select(0, idx64);
            }
        }
        if ((rmode == 1 || rmode == 2) && scale_opt->scalar_type() == x.scalar_type()) {
            fac = fac.to(x.scalar_type()).to(torch::kFloat32);
        }
        auto prod = norm * fac.to(torch::kFloat32);
        if (!(rmode == 1 && has_w && weight_opt->scalar_type() != x.scalar_type()) && (rmode == 1 || rmode == 2) && scale_opt->scalar_type() == x.scalar_type()) {
            prod = prod.to(x.scalar_type()).to(torch::kFloat32);
        }
        norm = (has_shift ? (prod + sh_b.to(torch::kFloat32)) : prod).reshape({M, D});
    }
    auto res_fp = norm.reshape(x.sizes()).to(out_dtype);
    if (write_fp) Y.copy_(res_fp);
    auto [Q2, S2] = jf_quantize_internal(res_fp, is_e8, false, 0ULL);
    return {Y, Q2, S2, rstd, mean};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cuda_fused_norm_mod_quant_fwd(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& scale,
    const c10::optional<torch::Tensor>& shift,
    const c10::optional<torch::Tensor>& sample_ids,
    double eps,
    bool is_layernorm,
    c10::ScalarType out_dtype,
    c10::string_view scale_format,
    bool write_fp,
    c10::string_view rounding
) {
    auto [y, q, s, rstd, mean] = cuda_norm_mod_impl(
        x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, out_dtype, scale_format, write_fp, rounding
    );
    return {y, q, s};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> cuda_fused_norm_mod_quant_bwd(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight_opt,
    const c10::optional<torch::Tensor>& bias_opt,
    const c10::optional<torch::Tensor>& scale_opt,
    const torch::Tensor& rstd,
    const c10::optional<torch::Tensor>& mean_opt,
    const c10::optional<torch::Tensor>& sample_ids_opt,
    int64_t mask,
    c10::string_view rounding
) {
    TORCH_CHECK_VALUE(supported_type(dy.scalar_type()) && dy.sizes() == x.sizes() && dy.device() == x.device(), "Gradient must match forward shape and device");
    int rmode = round_mode_code(rounding);
    TORCH_CHECK_VALUE(mask >= 0 && mask <= 31, "Invalid norm gradient mask or rounding mode");
    int64_t seq_len = check_norm_layout(x, weight_opt, bias_opt, scale_opt, scale_opt, sample_ids_opt);
    int64_t D = x.size(-1);
    int64_t M = x.numel() / D;
    bool has_w = weight_opt.has_value() && weight_opt->defined();
    bool has_b = bias_opt.has_value() && bias_opt->defined();
    bool has_mod = scale_opt.has_value() && scale_opt->defined();
    bool is_ln = mean_opt.has_value() && mean_opt->defined() && mean_opt->numel() > 0;
    bool has_ids = sample_ids_opt.has_value() && sample_ids_opt->defined();

    TORCH_CHECK_VALUE(rstd.device() == x.device() && rstd.sizes() == torch::IntArrayRef({M}) && rstd.scalar_type() == torch::kFloat32 && rstd.is_contiguous(),
                      "Norm statistics must be contiguous FP32 values, one per input row");
    if (is_ln) {
        TORCH_CHECK_VALUE(mean_opt->device() == x.device() && mean_opt->sizes() == torch::IntArrayRef({M}) && mean_opt->scalar_type() == torch::kFloat32 && mean_opt->is_contiguous(),
                          "Norm statistics must be contiguous FP32 values, one per input row");
    }
    TORCH_CHECK_VALUE(!((mask & 2) && !has_w) && !((mask & 4) && !has_b) && !((mask & 24) && !has_mod),
                      "Cannot request a gradient for an absent norm parameter");

    auto dx = (mask & 1) ? torch::empty(x.sizes(), x.options()) : x.new_empty({0});
    auto dw = (mask & 2) ? torch::empty_like(*weight_opt) : x.new_empty({0});
    auto db = (mask & 4) ? torch::empty_like(*bias_opt) : x.new_empty({0});
    auto dsc = (mask & 8) ? torch::empty_like(*scale_opt) : x.new_empty({0});
    auto dsh = (mask & 16) ? torch::empty_like(*scale_opt) : x.new_empty({0});
    if (M == 0) {
        if (mask & 1) dx.zero_();
        if (mask & 2) dw.zero_();
        if (mask & 4) db.zero_();
        if (mask & 8) dsc.zero_();
        if (mask & 16) dsh.zero_();
        return {dx, dw, db, dsc, dsh};
    }

    bool w_ok = !has_w || weight_opt->scalar_type() == torch::kBFloat16 || weight_opt->scalar_type() == torch::kFloat32;
    bool b_ok = !has_b || bias_opt->scalar_type() == torch::kBFloat16 || bias_opt->scalar_type() == torch::kFloat32;
    bool m_ok = !has_mod || scale_opt->scalar_type() == torch::kBFloat16 || scale_opt->scalar_type() == torch::kFloat32;
    bool i_ok = !has_ids || sample_ids_opt->scalar_type() == torch::kInt32 || sample_ids_opt->scalar_type() == torch::kInt64;

    c10::cuda::CUDAGuard guard(x.device());
    DeviceState& ds = ensure_device_loaded(x.get_device());
    if (x.scalar_type() == torch::kBFloat16 && dy.scalar_type() == torch::kBFloat16 && w_ok && b_ok && m_ok && i_ok &&
        ds.has_bf16_kernel(FN_NORM_BWD_DX_1PASS_BF16) &&
        ds.has_bf16_kernel(FN_NORM_BWD_DX_BF16) &&
        ds.has_bf16_kernel(FN_NORM_BWD_PARAMS_BF16)) {
        CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();

        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto dyc = dy.is_contiguous() ? dy : dy.contiguous();
        torch::Tensor wc, bc, scc, idc;
        const void *wp = nullptr, *bp = nullptr, *scp = nullptr, *idp = nullptr;
        if (has_w) { wc = weight_opt->is_contiguous() ? *weight_opt : weight_opt->contiguous(); wp = wc.data_ptr(); }
        if (has_b) { bc = bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous(); bp = bc.data_ptr(); }
        if (has_mod) { scc = scale_opt->is_contiguous() ? *scale_opt : scale_opt->contiguous(); scp = scc.data_ptr(); }
        if (has_ids) { idc = sample_ids_opt->is_contiguous() ? *sample_ids_opt : sample_ids_opt->contiguous(); idp = idc.data_ptr(); }

        const void* xp = xc.data_ptr();
        const void* dyp = dyc.data_ptr();
        const float* rp = rstd.data_ptr<float>();
        const float* mp = is_ln ? mean_opt->data_ptr<float>() : nullptr;
        int m_arg = (int)M, d_arg = (int)D, seq_arg = (int)seq_len;
        int flags =
            (is_ln ? 1 : 0) |
            (has_w ? 2 : 0) | ((has_w && weight_opt->scalar_type() == torch::kFloat32) ? 4 : 0) |
            (has_b ? 8 : 0) | ((has_b && bias_opt->scalar_type() == torch::kFloat32) ? 16 : 0) |
            (has_mod ? 32 : 0) | ((has_mod && scale_opt->scalar_type() == torch::kFloat32) ? 64 : 0) |
            (has_ids ? 128 : 0) | ((has_ids && sample_ids_opt->scalar_type() == torch::kInt64) ? 256 : 0) |
            ((rmode & 3) << 11);

        if (mask & 1) {
            void* dxp = dx.data_ptr();
            void* p_dx[] = { &xp, &dyp, &wp, &scp, &idp, &rp, &mp, &dxp, &m_arg, &d_arg, &seq_arg, &flags };
            bool use_1pass = ((D & 7) == 0) && D <= 6144 &&
                ((((uintptr_t)xp | (uintptr_t)dyp | (uintptr_t)dxp) & 15u) == 0);
            CUresult r1 = use_1pass
                ? cuLaunchKernel(checked_fn(ds, FN_NORM_BWD_DX_1PASS_BF16), (unsigned int)M, 1, 1, 256, 1, 1, 0, stream, p_dx, nullptr)
                : cuLaunchKernel(checked_fn(ds, FN_NORM_BWD_DX_BF16), (unsigned int)((M + 7) / 8), 1, 1, 256, 1, 1, 0, stream, p_dx, nullptr);
            TORCH_CHECK(r1 == CUDA_SUCCESS, "jf_norm_bwd_dx failed: ", (int)r1);
        }
        if (mask & 30) {
            torch::Tensor dw_f, db_f, dsc_f, dsh_f;
            float *dwp = nullptr, *dbp = nullptr, *dscp = nullptr, *dshp = nullptr;
            if (mask & 2)  { dw_f = torch::zeros(weight_opt->sizes(), weight_opt->options().dtype(torch::kFloat32)); dwp = dw_f.data_ptr<float>(); }
            if (mask & 4)  { db_f = torch::zeros(bias_opt->sizes(), bias_opt->options().dtype(torch::kFloat32)); dbp = db_f.data_ptr<float>(); }
            if (mask & 8)  { dsc_f = torch::zeros(scale_opt->sizes(), scale_opt->options().dtype(torch::kFloat32)); dscp = dsc_f.data_ptr<float>(); }
            if (mask & 16) { dsh_f = torch::zeros(scale_opt->sizes(), scale_opt->options().dtype(torch::kFloat32)); dshp = dsh_f.data_ptr<float>(); }
            unsigned int gx = (unsigned int)((D + 127) / 128);
            unsigned int gy = (unsigned int)std::min<int64_t>(has_ids ? 16 : (has_mod ? std::max<int64_t>(seq_len / 64, 1) : M / 64), 32);
            if (gy == 0) gy = 1;
            void* p_pm[] = { &xp, &dyp, &wp, &bp, &scp, &idp, &rp, &mp, &dwp, &dbp, &dscp, &dshp, &m_arg, &d_arg, &seq_arg, &flags };
            CUresult r2 = cuLaunchKernel(
                checked_fn(ds, FN_NORM_BWD_PARAMS_BF16), gx, gy, 1, 128, 1, 1, 0, stream, p_pm, nullptr
            );
            TORCH_CHECK(r2 == CUDA_SUCCESS, "jf_norm_bwd_params_bf16 failed: ", (int)r2);
            if (mask & 2)  dw = dw_f.to(weight_opt->scalar_type());
            if (mask & 4)  db = db_f.to(bias_opt->scalar_type());
            if (mask & 8)  dsc = dsc_f.to(scale_opt->scalar_type());
            if (mask & 16) dsh = dsh_f.to(scale_opt->scalar_type());
        }
        return {dx, dw, db, dsc, dsh};
    }

    auto values = x.to(torch::kFloat32).reshape({M, D});
    auto norm = (is_ln ? (values - mean_opt->unsqueeze(-1)) : values) * rstd.unsqueeze(-1);
    auto grad = dy.to(torch::kFloat32).reshape({M, D});
    auto aff_in = (rmode == 1) ? norm.to(x.scalar_type()).to(torch::kFloat32) : norm;
    if (has_mod) {
        auto sc = scale_opt->reshape({-1, D});
        auto ids = has_ids ? sample_ids_opt->to(torch::kInt64) : at::arange(sc.size(0), x.options().dtype(torch::kInt64)).repeat_interleave(M / sc.size(0));
        if (mask & 8) {
            auto aff = has_w ? (aff_in * weight_opt->to(torch::kFloat32)) : aff_in;
            if (has_b) aff = aff + bias_opt->to(torch::kFloat32);
            if (rmode == 2) aff = aff.to(x.scalar_type()).to(torch::kFloat32);
            auto prod = (rmode == 0) ? (grad * aff) : (dy.reshape({M, D}) * aff.to(dy.scalar_type())).to(torch::kFloat32);
            auto ds = torch::zeros_like(sc, torch::kFloat32).index_add_(0, ids, prod);
            dsc = ds.reshape(scale_opt->sizes()).to(scale_opt->scalar_type());
        }
        if (mask & 16) {
            auto ds = torch::zeros_like(sc, torch::kFloat32).index_add_(0, ids, grad);
            dsh = ds.reshape(scale_opt->sizes()).to(scale_opt->scalar_type());
        }
        if (rmode == 0) grad = grad * (1 + sc.to(torch::kFloat32)).index_select(0, ids);
        else grad = (dy.reshape({M, D}) * (1 + sc).index_select(0, ids)).to(torch::kFloat32);
    }
    if (mask & 2) dw = (grad * aff_in).sum(0).to(weight_opt->scalar_type());
    if (mask & 4) db = grad.sum(0).to(bias_opt->scalar_type());
    if (mask & 1) {
        if (has_w) grad = grad * weight_opt->to(torch::kFloat32);
        if (rmode == 1) grad = grad.to(x.scalar_type()).to(torch::kFloat32);
        auto rs1 = rstd.unsqueeze(-1);
        auto corr = norm * (grad * norm).mean(-1, true);
        if (rmode == 1 && !is_ln) {
            dx = ((grad * rs1).to(x.scalar_type()) - (corr * rs1).to(x.scalar_type())).reshape(x.sizes());
        } else {
            auto gdx = grad - corr;
            if (is_ln) gdx = gdx - grad.mean(-1, true);
            dx = (gdx * rs1).to(x.scalar_type()).reshape(x.sizes());
        }
    }
    return {dx, dw, db, dsc, dsh};
}

} // namespace

static torch::Library register_cuda_kernels() {
    auto m = MAKE_TORCH_LIBRARY_IMPL(dragon_jetfire, CUDA);
    m.impl("linear_forward", &cuda_linear_forward);
    m.impl("prequantized_linear_forward", &cuda_prequantized_linear_forward);
    m.impl("linear_backward", &cuda_linear_backward);
    m.impl("linear_lora_forward", &cuda_linear_lora_forward);
    m.impl("prequantized_lora_forward", &cuda_prequantized_lora_forward);
    m.impl("_lora_up_add_any", &cuda_lora_up_add_any);
    m.impl("fused_gelu_quant_fwd", &cuda_fused_gelu_quant_fwd);
    m.impl("fused_gelu_quant_bwd", &cuda_fused_gelu_quant_bwd);
    m.impl("fused_swiglu_quant_fwd", &cuda_fused_swiglu_quant_fwd);
    m.impl("fused_swiglu_quant_bwd", &cuda_fused_swiglu_quant_bwd);
    m.impl("fused_situ_glu_quant_fwd", &cuda_fused_situ_glu_quant_fwd);
    m.impl("fused_situ_glu_quant_bwd", &cuda_fused_situ_glu_quant_bwd);
    m.impl("_norm_mod_with_stats", &cuda_norm_mod_impl);
    m.impl("fused_norm_mod_quant_fwd", &cuda_fused_norm_mod_quant_fwd);
    m.impl("fused_norm_mod_quant_bwd", &cuda_fused_norm_mod_quant_bwd);
    return m;
}

void init_cubin(const std::string& cubin_path) {
    TORCH_CHECK(!cubin_path.empty(), "Jetfire CUDA cubin path not initialized");
    // Register once, only after all required symbols and attributes succeeded.
    ensure_device_loaded(c10::cuda::current_device(), &cubin_path);
    static auto registrations = register_cuda_kernels();
}

std::tuple<torch::Tensor, torch::Tensor> jf_quantize(
    torch::Tensor x,
    bool is_e8m0,
    bool stochastic,
    uint64_t seed
) {
    return jf_quantize_internal(x, is_e8m0, stochastic, seed);
}

torch::Tensor jf_gemm(
    torch::Tensor left_codes,
    torch::Tensor left_scales,
    torch::Tensor right_codes,
    torch::Tensor right_scales,
    c10::optional<torch::Tensor> bias_opt,
    int64_t M, int64_t N, int64_t K,
    bool left_e8m0, bool right_e8m0,
    bool transpose_right,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> lora_h_opt,
    c10::optional<torch::Tensor> lora_w_opt,
    bool k128
) {
    TORCH_CHECK_VALUE(out_dtype_code >= 0 && out_dtype_code <= 2, "Unsupported output dtype code");
    torch::ScalarType out_dtype = (out_dtype_code == 0) ? torch::kBFloat16 : ((out_dtype_code == 1) ? torch::kHalf : torch::kFloat32);
    return jf_gemm_internal(
        left_codes.contiguous(), left_scales.contiguous(), right_codes.contiguous(), right_scales.contiguous(), bias_opt,
        M, N, K, left_e8m0, right_e8m0, transpose_right, out_dtype,
        lora_h_opt, lora_w_opt, k128
    );
}

torch::Tensor jf_lora_up_add(torch::Tensor base, torch::Tensor hidden, torch::Tensor weight) {
    return jf_lora_up_add_internal(base, hidden, weight);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> jf_fused_gelu_quant(
    torch::Tensor x, std::string approximate, c10::ScalarType out_dtype, std::string scale_format, bool write_fp
) {
    return cuda_fused_gelu_quant_fwd(x, approximate, out_dtype, scale_format, write_fp);
}

torch::Tensor jf_fused_gelu_bwd(torch::Tensor dy, torch::Tensor x, std::string approximate) {
    return cuda_fused_gelu_quant_bwd(dy, x, approximate);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> jf_fused_swiglu_quant(
    torch::Tensor gate, torch::Tensor up, c10::ScalarType out_dtype, std::string scale_format, bool write_fp
) {
    return cuda_fused_swiglu_quant_fwd(gate, up, out_dtype, scale_format, write_fp);
}

std::tuple<torch::Tensor, torch::Tensor> jf_fused_swiglu_bwd(
    torch::Tensor dy, torch::Tensor gate, torch::Tensor up
) {
    return cuda_fused_swiglu_quant_bwd(dy, gate, up);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> jf_fused_situ_glu_quant(
    torch::Tensor x, c10::ScalarType out_dtype, std::string scale_format, bool write_fp
) {
    return cuda_fused_situ_glu_quant_fwd(x, out_dtype, scale_format, write_fp);
}

torch::Tensor jf_fused_situ_glu_bwd(torch::Tensor dy, torch::Tensor x) {
    return cuda_fused_situ_glu_quant_bwd(dy, x);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> jf_norm_mod_fwd(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> scale,
    c10::optional<torch::Tensor> shift,
    c10::optional<torch::Tensor> sample_ids,
    double eps,
    bool is_layernorm,
    c10::ScalarType out_dtype,
    std::string scale_format,
    bool write_fp,
    std::string rounding
) {
    return cuda_norm_mod_impl(
        x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, out_dtype, scale_format, write_fp, rounding
    );
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> jf_norm_mod_bwd(
    torch::Tensor dy,
    torch::Tensor x,
    c10::optional<torch::Tensor> weight,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> scale,
    torch::Tensor rstd,
    c10::optional<torch::Tensor> mean,
    c10::optional<torch::Tensor> sample_ids,
    int64_t mask,
    std::string rounding
) {
    return cuda_fused_norm_mod_quant_bwd(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding);
}

static std::map<std::string, uint64_t> jf_dispatch_stats(int device = -1) {
    TORCH_CHECK(device >= -1 && device < kMaxDevs, "Invalid CUDA device index ", device);
    std::map<std::string, uint64_t> out;
    for (int k = 0; k < DK_COUNT; ++k) out[kDispatchKeyNames[k]] = 0;
    const int begin = (device == -1) ? 0 : device;
    const int end = (device == -1) ? kMaxDevs : device + 1;
    for (int d = begin; d < end; ++d) {
        for (int k = 0; k < DK_COUNT; ++k) {
            out[kDispatchKeyNames[k]] += g_devs[d].dispatch_counts[k].load(std::memory_order_relaxed);
        }
    }
    return out;
}

static void jf_dispatch_stats_clear(int device = -1) {
    TORCH_CHECK(device >= -1 && device < kMaxDevs, "Invalid CUDA device index ", device);
    const int begin = (device == -1) ? 0 : device;
    const int end = (device == -1) ? kMaxDevs : device + 1;
    for (int d = begin; d < end; ++d) {
        for (int k = 0; k < DK_COUNT; ++k) {
            g_devs[d].dispatch_counts[k].store(0, std::memory_order_relaxed);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_cubin", &init_cubin, "Initialize Jetfire CUDA cubin path");
    m.def("jf_dispatch_stats", &jf_dispatch_stats,
          py::arg("device") = -1, "Native kernel dispatch counters for a device or all devices (-1)");
    m.def("jf_dispatch_stats_clear", &jf_dispatch_stats_clear,
          py::arg("device") = -1, "Reset native kernel dispatch counters for a device or all devices (-1)");
    m.def("jf_dx_transpose_cache_stats", [](int device) { return g_dx_cache.stats(device).as_dict(); },
          py::arg("device") = -1, "dX transpose counters for a device or all devices (-1)");
    m.def("jf_dx_transpose_cache_clear", [](int device) { g_dx_cache.clear(device); },
          py::arg("device") = -1, "Release dX transposes and reset counters for a device or all devices (-1)");
    m.attr("clear_dx_transpose_cache") = m.attr("jf_dx_transpose_cache_clear");
    m.def("jf_quantize", &jf_quantize, "Fast 128-bit warp-32 block INT8 quantizer");
    m.def("jf_quantize_k128", [](torch::Tensor x) {
        return jf_quantize_internal(x, true, false, 0ULL, true);
    });
    m.def("jf_gemm", &jf_gemm, "Fast CUDA 32x32 block INT8 GEMM (with optional fused LoRA epilogue)",
          py::arg("left_codes"), py::arg("left_scales"), py::arg("right_codes"), py::arg("right_scales"),
          py::arg("bias_opt"), py::arg("M"), py::arg("N"), py::arg("K"),
          py::arg("left_e8m0"), py::arg("right_e8m0"), py::arg("transpose_right"), py::arg("out_dtype_code"),
          py::arg("lora_h_opt") = py::none(), py::arg("lora_w_opt") = py::none(), py::arg("k128") = false);
    m.def("jf_lora_up_add", &jf_lora_up_add, "Fused BF16 or SM75 FP16 Tensor Core LoRA up + add");
    m.def("jf_fused_gelu_quant", &jf_fused_gelu_quant, "Fused GeLU + 32x32 block INT8 quantizer");
    m.def("jf_fused_gelu_bwd", &jf_fused_gelu_bwd, "Fused GeLU backward");
    m.def("jf_fused_swiglu_quant", &jf_fused_swiglu_quant, "Fused SwiGLU + 32x32 block INT8 quantizer");
    m.def("jf_fused_swiglu_bwd", &jf_fused_swiglu_bwd, "Fused SwiGLU backward");
    m.def("jf_fused_situ_glu_quant", &jf_fused_situ_glu_quant, "Fused SiTU-GLU + 32x32 block INT8 quantizer");
    m.def("jf_fused_situ_glu_bwd", &jf_fused_situ_glu_bwd, "Fused SiTU-GLU backward");
    m.def("jf_norm_mod_fwd", &jf_norm_mod_fwd, "Fused Norm/Mod + 32x32 block INT8 quantizer");
    m.def("jf_norm_mod_bwd", &jf_norm_mod_bwd, "Fused Norm/Mod backward");
}
