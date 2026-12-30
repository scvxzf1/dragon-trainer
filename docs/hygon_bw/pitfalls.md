# 海光 BW 适配踩坑与避雷清单

> 状态：活跃维护。已复现问题、源码线索与 Wave 1 待复测项分列。

## 1. 架构能力码假阳性（`cap=(9, 3)`）

- **现象**：ROCm/DTK 下 `torch.cuda.get_device_capability()` 返回 GCN 架构号 `(9, 3)`（`gfx936`），`major >= 8` 会将其误判为 NVIDIA Ampere+，误放行 cuDNN attention、TF32、LoKr Triton backward 等仅适配 NVIDIA 的路径；相反，早期无原生 BF16 的 GCN 卡（如 `gfx906` `(9, 0)`）也会被误判为支持 BF16。
- **修复**：统一收口至 `library/runtime/device_backend.py`（commit `0cad4aa8`）：
  - 以 `torch.version.hip` 判断 `hip` vs `cuda`；
  - HIP 下以 `torch.cuda.is_bf16_supported(including_emulation=False)` 判定原生 BF16；
  - HIP 下 `device_is_pre_ampere_cuda()`、`device_supports_cudnn_attention()`、`device_supports_tf32()` 恒为 `False`。

## 2. SDPA 后端标志虚高导致崩溃

- **现象**：DTK `torch 2.9.0` 中 `flash_sdp_enabled()`、`mem_efficient_sdp_enabled()`、`cudnn_sdp_enabled()` **全部虚高返回 `True`**，但实际 `EFFICIENT_ATTENTION` 与 `CUDNN_ATTENTION` 均未编译进 PyTorch，无约束调用 `F.scaled_dot_product_attention()` 会尝试加载 `flash_attn_2_cuda*.so` 并直接抛出：
  `RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`
- **即使装了 `flash-attn 2.8.3` wheel 也一样**：`F.scaled_dot_product_attention` 不会自动分派给 `flash_attn` Python 包，必须显式调用 `flash_attn_func` / `flash_attn_varlen_func`（`attn_mode="flash"`）。
- **修复**：
  - `networks/attention_dispatch.py::flash_attn_device_supported()` 在 HIP 且非 V100 provider 时放行 `flash_attn`；
  - `sdpa_backend_context()` 在 HIP 的 `torch` / `mem_efficient` 模式下显式包一层 `sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])`，排除会崩溃的 `FLASH_ATTENTION` 与 `CUDNN_ATTENTION`（commit `0cad4aa8`）；
  - `library/models/krea2_raw/attention_backend.py` 在 HIP 下跳过无效的 `CUDNN_ATTENTION` 尝试。
- **Wave 1 已合入**　`f9740a88` 中 `library/anima/models.py` 的 `LLMAdapterAttention` 已用 `sdpa_backend_context("torch")` 包裹 SDPA 调用。HIP + `attn_mode=torch` 仍需单独上卡复测。`attn_mode=flash`（BF16）走 `flash_attn_varlen_func`，不覆盖该回退路径。

## 3. `triton 3.5.1` 触发 LLVM 17 `SIGSEGV`（exit 139）

- **现象**：`DAS1.8/` 中最新的 `triton-3.5.1+das.opt1.dtk2604.torch290` 在编译最简单的 BF16 `add_kernel` 时报：
  `addSource: error: expected type: %17 = getelementptr inbounds nuw i8, ptr addrspace(1) %12, i64 2`
  并直接段错误（`nuw` 标志来自 LLVM 18/19，而 `/opt/dtk-26.04/llvm` 为 Clang/LLVM 17）。
- **修复**：改用同目录 **`triton-3.3.0+das.opt1.dtk2604.torch290`**；实测 `add_kernel`（`max_err=0.0`）、`torch.compile` 冒烟、满血 28L Anima `compile_blocks`（提速 **1.52×**）全部稳定通过。

## 4. `torch._inductor.config.triton.mix_order_reduction` 不存在

- **现象**：`Anima.compile_blocks(..., dynamic_seq=True)` 在 DTK Torch 2.9 下直接报 `AttributeError: torch._inductor.config.triton.mix_order_reduction does not exist`。
- **修复**：`library/anima/models.py:2360` 改为 `getattr(_inductor_config.triton, "mix_order_reduction", False)`（commit `36cefb2e`）。

## 5. 海光版 `flash_attn` 隐式依赖 `pytest`

- **现象**：`flash_attn/__init__.py` 导入了 `flash_attn_triton.py`，其中无条件执行 `import pytest`，未装 `pytest` 时连 `import flash_attn` 都会报 `ModuleNotFoundError`。
- **修复**：在 venv 中补装 `einops` 与 `pytest`。

## 6. `numpy 2.x` 与 DTK `torch` ABI 不兼容

- **现象**：`pip` 安装 `opencv-python-headless` / `scipy` 时若未约束 `numpy<2`，会将其升至 `2.4.6`，导致 `torch` 导入时打印 `Failed to initialize NumPy` 警告，存在崩风险。
- **修复**：在 `constraints-dtk.txt` 中钉死 `numpy<2`，安装 `numpy==1.26.4`（配合 `scipy<1.15`、`opencv-python-headless<4.12`）。

## 7. `diffusers` 版本过高触发 `safetensors` / `hf-hub` 冲突

- **现象**：默认拉取 `diffusers 0.44.0` 会要求 `safetensors>=0.8.0` 并尝试从 `huggingface_hub` 导入 `resolve_revision`（预装为 `0.7.0` / `0.36.0`）。
- **修复**：对齐为 `diffusers==0.35.2`（配合预装 `transformers 4.57.6`）。

## 8. 硬件与驱动级已知限制 / 无害告警

- **FP8 不可用**：`float8_e4m3fn` / `e5m2` / `e4m3fnuz` / `e5m2fnuz` 的 `torch._scaled_mm` 全报 `only supported on CUDA devices with compute capability >= 9.0 or 8.9, or ROCm MI300+`。
- **LoKr Triton 回退**：`networks/plugins/lokr/autograd.py` 中依赖 NVIDIA TF32 位掩码语义的 Triton backward kernel 已在 HIP 上禁用，安全回退 PyTorch。
- **非阻塞告警**：
  - `[ROCT-Thunk-Interface/src/rocmgr.c:435, WARNING]: Version mismatch`（DTK 26.04 Runtime `6.3.26113` vs PyTorch `6.3.26093`）；
  - `expandable_segments not supported on this platform`（`HIPAllocatorConfig.h:37`）；
  - `PYTORCH_CUDA_ALLOC_CONF is deprecated, use PYTORCH_ALLOC_CONF instead`（Torch 2.9 提示）。更换变量名仍无法让 HIP 支持可扩展段。默认值来源和关闭方式见 [allocator.py 启动配置](environment.md#5-hip-分配器启动配置)。
  - `hy-smi` 空载下 `AvgPwr` 显示 `888.0W / 1000.0W`（52℃，0% 占用），属平台读数口径异常。
- **`train.py` 与 `--use_vae_cache`**：远端实测搭配 `--use_vae_cache` 启动时建议显式同时传入 `--vae <path>`。

## 9. suite_v2 性能对照注意事项

- **FA2 断图**　[Stage 0](anima_validation.md#stage-0-dynamo-审计) 已用 `custom_op` 消除 `flash_attn_2_cuda.fwd` 引起的静态断图。解读[整模对照](anima_validation.md#stage-23-端到端对照)时需同时看步时与 Active。A3 的 Active 高于 A2，步时却更长，需复查逐步波动。
- **布局和长度**　[Stage 1](anima_validation.md#stage-1-fa2-微基准) 的 BHSD 单算子计时未含往返 transpose，A6 也出现额外启动开销。4224 仅为微基准探针，训练仍用原生 4032 / 4200 桶，保留 Anima 文本 padding。
- **归约与精度**　[Stage 4](anima_validation.md#stage-4-wavefront-64-微基准) 比较了特定形状的 `num_warps`。Inductor 的 `persistent_reductions` 另看 B1/B2 对照。FA2 的输出与梯度对照未覆盖 GELU 近似和归约精度变化。

## 10. Jetfire 独立内核

在 `f9740a88` 中，`library/ops/` 的 wave64 与 `libdevice.tanh` 适配只覆盖共享算子。Jetfire 的[量化内核](../../library/quantization/_jetfire_triton_kernels.py)和[融合非线性内核](../../library/quantization/_jetfire_fused_nonlinear_kernels.py)仍直接从 `triton.language.extra.cuda` 导入 `libdevice`，并有独立的启动参数。

**待改造与验收**　按后端检查 `rint`、`tanh`、`erf` 的可用性，单独适配 wave64 的 `num_warps`，再用 BW 实测量化舍入、前反向误差和步时。[M0 首跑](README.md#moss-image-base-42l-首跑)仅覆盖 BF16、`fusion=off` 基线。
