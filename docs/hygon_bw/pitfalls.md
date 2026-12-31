# 海光 BW 适配踩坑与避雷清单

> 状态：活跃维护（已记录 Wave 1 / Wave 3 / Phase 2 / Phase 3 / Phase 4 全部实测问题与修复）。

## 1. 架构能力码假阳性（`cap=(9, 3)`）

- **现象**：ROCm/DTK 下 `torch.cuda.get_device_capability()` 返回 GCN 架构号 `(9, 3)`（`gfx936`），`major >= 8` 会误判为 NVIDIA Ampere+，误放行 cuDNN attention、TF32、LoKr Triton backward 等仅适配 NVIDIA 的路径。
- **修复**：统一收口至 `library/runtime/device_backend.py`（`0cad4aa8`、`9ac67a95`）及五族兼容门禁（`c434b5fe`）：
  - 以 `torch.version.hip` 判断 `hip` vs `cuda`；
  - HIP 下以 `device_supports_native_bf16()`（调用 `torch.cuda.is_bf16_supported(including_emulation=False)`）判定原生 BF16；
  - HIP 下 `device_is_pre_ampere_cuda()`、`device_supports_cudnn_attention()`、`device_supports_tf32()` 恒为 `False`；新增 `device_warp_size()` / `is_wavefront64()`。

## 2. SDPA 后端标志虚高导致崩溃（含 `Qwen3_5Model`）

- **现象**：DTK `torch 2.9.0` 中 `flash_sdp_enabled()`、`mem_efficient_sdp_enabled()`、`cudnn_sdp_enabled()` **全部虚高返回 `True`**，实际 `EFFICIENT_ATTENTION` 与 `CUDNN_ATTENTION` 均未编译进 PyTorch；无约束调用 `F.scaled_dot_product_attention()` 会抛出 `RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`。
- **修复（全路径收口）**：
  - `sdpa_backend_context()` 在 HIP 下显式排除 `FLASH_ATTENTION` 与 `CUDNN_ATTENTION`（`0cad4aa8`）；
  - Anima `LLMAdapterAttention` 包裹 `sdpa_backend_context("torch")`（`9ac67a95`）；
  - MOSS **`Qwen3_5Model`** 文本编码器前向在 `transformers/models/qwen3_5/modeling_qwen3_5.py:882` 命中同样崩溃 → 已在 `library/models/moss_image/text_encoder_runtime.py` 用 `sdpa_backend_context("torch")` 包裹（`51e43037`，修复后 91/91 BF16 9B TE 缓存仅 54s 完成）；
  - `krea2_raw` / `z_image` / `qwen_image_2_1` 均已接入 HIP SDPA 护卫（Wave 3 `f7d019f1`、`fcefb88c`、`a53185fb`、`45fa7d83`），真卡合成冒烟 `9/9` 通过。

## 3. `triton 3.5.1` 触发 LLVM 17 `SIGSEGV`（exit 139）

- **现象**：`DAS1.8/` 中最新的 `triton-3.5.1` 编译 BF16 kernel 时报 `getelementptr inbounds nuw`（LLVM 18/19 IR，而 DTK 26.04 `/opt/dtk-26.04/llvm` 为 LLVM 17）并段错误。
- **修复**：锁定 `triton-3.3.0+das.opt1.dtk2604.torch290`。

## 4. `triton.language.extra.cuda.libdevice` 在 HIP 上崩溃

- **现象**：MOSS `M1/M4/M6` 开启 Triton 融合时崩溃：
  `RuntimeError: Implicit conversion of CUDA __nv_tanhf device function has been dropped; please, update your source program to use triton.language.extra.<op> to replace triton.language.extra.cuda.<op>`
- **根因与修复**：DTK `triton 3.3.0` 提供原生 **`triton.language.extra.hip.libdevice`**（含 `atanh`、`erf`、`erfc`、`erfcx`、`erfinv`、`fast_tanhf`、`llrint`、`rint`、`tanh`）。已在共享算子 `library/ops/activations.py`（`18bc8277`）、MOSS（`af12b35e`）与 Jetfire 独立内核 `_jetfire_triton_kernels.py` / `_jetfire_fused_nonlinear_kernels.py`（`3c3092f6`）切换为按后端导入 `hip.libdevice`，且 `_jetfire_cuda_ops.py` 在 HIP 上跳过 SM80+ CUDA 扩展编译（`cffe5c0c`）。实测 MOSS `fusion=all` **提速 +30.4%（`bs=1`）/ +44.8%（`bs=2`）**。

## 5. `torch._inductor.config.triton.mix_order_reduction` 不存在

- **修复**：`library/anima/models.py` 与 Qwen 2.1 编译路径改为 `getattr(..., "mix_order_reduction", False)`（`36cefb2e`、`3843f684`）。

## 6. MOSS-Image 依赖版本与本地目录契约

- **`diffusers` 过旧**：`0.35.2` 缺失 `AutoencoderKLFlux2` → 升级至 **`diffusers==0.38.0`**（`-c constraints-dtk.txt`）。
- **`transformers` 过旧**：`4.57.6` 缺失 `Qwen3_5Model` → 升级至 **`transformers==5.27.1`**（`-c constraints-dtk.txt`）。注意随装 `huggingface-hub 2.9.0` 与 `diffusers 0.38.0` 声明的 `<2.0` 存在 pip peer 告警，目前无运行期异常。
- **同级 `tokenizer/` 软链**：`models/moss_image/MOSS-Image-TextEncoder-BF16` 同级必须存在 `models/moss_image/tokenizer`（指向 `MOSS-Image-Base/tokenizer`），否则预处理报 `No local MOSS tokenizer`。
- **海光版 `flash_attn` 隐式依赖 `pytest`**：venv 必须装 `einops` 与 `pytest`。
- **`numpy 2.x` ABI 冲突**：`constraints-dtk.txt` 必须钉死 `numpy<2`（实装 `1.26.4`）。

## 7. `train.py` 与 `inference.py` CLI 契约踩坑

- **Anima**：启用 `--use_text_cache` 必须同时传 `--network_train_unet_only`；启用 `--use_vae_cache` 建议显式传 `--vae <path>`；`inference.py` 不接受 `--bf16`。
- **MOSS**：不传 `--config_file configs/methods/moss_image_lora.toml` 直接调 `train.py` 时，会继承 Anima 默认值（`timestep_sampling=sigmoid`、`weighting_scheme=uniform`）而被 `moss_compat.py` 拒绝，须显式传 `--timestep_sampling logit_normal --discrete_flow_shift 1.0 --weighting_scheme none --p2_gamma 0.0 --loss_type l2 --sample_sampler euler --no_half_vae --selective_checkpoint off --adaptive_precision off --blocks_to_swap 0 --block_swap_transfer_dtype bf16`。
- **MOSS `inference.py`**：文本编码器参数为 `--text_encoder`（非 `--qwen3`），分辨率参数为 `--image_size 1024 1024`（非 `--video_size`）；`--save_path xxx.png` 实际按目录创建并在其下输出 `moss_image_<seed>.png`。
- **可选探针告警**：`diffusers 0.38.0` 推理时会打印 `cannot import name '_wrapped_flash_attn_backward' from 'flash_attn.flash_attn_interface'. Falling back to native PyTorch attention.`（不阻断出图，MOSS `1024×1024` 20 步单张仍仅需 ~27s）。

## 8. 硬件、驱动与遥测已知限制

- **FP8 不可用**：`torch._scaled_mm` 仅支持 SM89/90 或 ROCm MI300+。
- **LoKr Triton 回退**：依赖 NVIDIA TF32 位掩码语义的 Triton backward 已在 HIP 禁用。
- **非阻塞告警**：`[ROCT-Thunk-Interface/src/rocmgr.c:435, WARNING]: Version mismatch`（DTK 26.04 `6.3.26113` vs PyTorch `6.3.26093`）；`hy-smi` 空载 `AvgPwr` 口径异常。
- **`hy-smi` 遥测解析**：显存字段为小写 `vram Total Memory (MiB)` 与 `vram Total Used Memory (MiB)`，大小写敏感 `grep` 会漏采。
- **PP v0 fail-closed**：单卡/未验双卡 RCCL 时，`library/training/pp/gate.py`（`ed1d8ae6`）显式拒绝 `pipeline_parallel=true` 并提示双卡 RCCL 要求。
- **`expandable_segments` 已彻底根除**：`38ebc3fc` 在导入 Torch 前跳过默认注入，Phase 3 Anima 与 MOSS 千步日志零告警。

## 9. 性能对照注意事项

- **`fa2_custom_op.py` aliasing**：`head_dim % 8 == 0` 时 `out` 与 `out_padded` 共享存储，注册 Dynamo `custom_op` 只能返回 `(out_padded, softmax_lse, rng_state)`，否则触发 `may not alias` 报错。
- **布局与长度**：BHSD 计入往返 transpose 后慢于 BLHD；`4224` 仅作微基准探针，训练保留原生 `4032 / 4200` 桶与 Anima 文本 padding。
- **单步抖动与统计口径**：汇报端到端 A/B 时应同时给出中位数、均值与原始步时列表（如 Phase 2 Anima `customop_on` 存在单步尖峰 `975.81 ms`）。
