# 海光 BW3000（`gfx936`）适配踩坑与排障手册

> 状态：活跃维护（已汇总 **海光 BW3000（设备名 BW / 架构 gfx936 / 软件栈 DTK 26.04）** 全阶段实测问题、根因与修复）
> 导航：[返回海光 BW3000 专项引导](README.md) · [环境搭建与软件栈](environment.md) · [一键启动脚本说明](../../scripts/hygon_bw/README.md)

---

## 1. 架构能力码假阳性（`cap=(9, 3)`）

- **现象**：ROCm/DTK 下 `torch.cuda.get_device_capability()` 返回 GCN 架构号 `(9, 3)`（`gfx936`），`major >= 8` 会误判为 NVIDIA Ampere+，误放行 cuDNN attention、TF32、LoKr Triton backward 等仅适配 NVIDIA 的路径。
- **修复**：统一收口至 `library/runtime/device_backend.py`（`0cad4aa8`、`9ac67a95`）及五族兼容门禁（`c434b5fe`）：
  - 以 `torch.version.hip` 判断 `hip` vs `cuda`；
  - HIP 下以 `device_supports_native_bf16()`（调用 `torch.cuda.is_bf16_supported(including_emulation=False)`）判定原生 BF16；
  - HIP 下 `device_is_pre_ampere_cuda()`、`device_supports_cudnn_attention()`、`device_supports_tf32()` 恒为 `False`；新增 `device_warp_size()` / `is_wavefront64()`。

## 2. SDPA 后端标志虚高导致崩溃（含 `Qwen3_5Model`）

- **现象**：`DTK 26.04` 的 `torch 2.9.0` 中 `flash_sdp_enabled()`、`mem_efficient_sdp_enabled()`、`cudnn_sdp_enabled()` **全部虚高返回 `True`**，实际 `EFFICIENT_ATTENTION` 与 `CUDNN_ATTENTION` 均未编译进 PyTorch；无约束调用 `F.scaled_dot_product_attention()` 会抛出 `RuntimeError: No matching libraries found for flash_attn_2_cuda*.so`。
- **修复（全路径收口）**：
  - `sdpa_backend_context()` 在 HIP 下显式排除 `FLASH_ATTENTION` 与 `CUDNN_ATTENTION`（`0cad4aa8`）；
  - Anima `LLMAdapterAttention` 包裹 `sdpa_backend_context("torch")`（`9ac67a95`）；
  - MOSS **`Qwen3_5Model`** 文本编码器前向在 `transformers/models/qwen3_5/modeling_qwen3_5.py:882` 命中同样崩溃 → 已在 `library/models/moss_image/text_encoder_runtime.py` 用 `sdpa_backend_context("torch")` 包裹（`51e43037`）；
  - `krea2_raw` / `z_image` / `qwen_image_2_1` 均已接入 HIP SDPA 护卫。

## 3. `triton 3.5.1` 触发 LLVM 17 `SIGSEGV`（exit 139）

- **现象**：`DAS1.8/` 中较新的 `triton-3.5.1` 编译 BF16 kernel 时报 `getelementptr inbounds nuw`（LLVM 18/19 IR，而 `DTK 26.04` `/opt/dtk-26.04/llvm` 为 LLVM 17）并段错误。
- **修复**：在 `constraints-dtk.txt` 中锁定 `triton-3.3.0+das.opt1.dtk2604.torch290`。

## 4. `triton.language.extra.cuda.libdevice` 与遗留 ROCm 融合封锁

- **现象**：开启 Triton 融合时崩溃：
  `RuntimeError: Implicit conversion of CUDA __nv_tanhf device function has been dropped; please, update your source program to use triton.language.extra.<op> to replace triton.language.extra.cuda.<op>`
- **根因与修复**：DTK `triton 3.3.0` 提供原生 **`triton.language.extra.hip.libdevice`**（含 `atanh`、`erf`、`erfc`、`erfcx`、`erfinv`、`fast_tanhf`、`llrint`、`rint`、`tanh`）。
  - 共享算子 `library/ops/activations.py`、MOSS 与 Jetfire 独立内核已按后端切换至 `hip.libdevice`，且 `_jetfire_cuda_ops.py` 在 HIP 上跳过 SM80+ CUDA 扩展编译；
  - `library/models/qwen_image_2_1/{eager_fusion,packed_qkv,fused_mlp}.py` 原有的 `is_rocm_backend()` 硬拦截已替换为 `hip.libdevice` 安全探测，解锁 `dit_triton_fusion=norm,act,rope`（`Copy_Elem -69.2%`，提速 `1.29×`）。

## 5. `torch._inductor.config.triton.mix_order_reduction` 不存在

- **修复**：`library/anima/models.py` 与 Qwen 2.1 编译路径改为 `getattr(..., "mix_order_reduction", False)`（`36cefb2e`、`3843f684`）。

## 6. 容器 cgroup v2 `59.0 GiB` 内存硬上限触发 OOM-kill（`RC: 137`）

- **现象**：宿主机 `free -h` 显示 `503 GiB` RAM，运行 `krea2_raw` 全量微调（旧版 `copy.deepcopy(model)` + 全量 `host.grad` + CPU `bf16_adamw_sr`，峰值 `95.52 / 119.40 GiB`）进程直接被内核 OOM-kill（`RC: 137`）。
- **根因**：容器 `/sys/fs/cgroup/memory.max` 硬上限仅为 **`59.0 GiB`（`63,350,767,616` bytes）**。
- **修复与规避**：
  - `ed4222ac` 新增 cgroup v2/v1 内存预检（超出上限直接 `rc=2` fail-closed）及 `--cpu_offload_optimizer --offload_mode state_only`（逐参搬运上 GPU 更新，单参峰值仅 `432 MiB`），将 `krea2_raw` `muon_adamw` Host RAM 压至 `25.12 / 49.00 GiB`；
  - `a36b7324` 将 `scripts/krea2/train_full_ft.py` 改为 `--attn_mode auto`（GPU 默认 `flash`），避免硬编码 `torch` 回落稠密 SDPA 导致 `56.83 + 4.40 GiB` 显存 OOM；
  - Krea-2 文本编码器冷启加载已由 CPU FP32 随机初始化（`19.9 GiB` / `280 s`）改为 `init_empty_weights(include_buffers=False)` + `load_state_dict(..., assign=True)`（`10.9 GiB` / `21.74 s`，`bitwise_equal=true`）。

## 7. Qwen Image 2.1 专项坑（`diffusers 0.38.0` / `autocast fp32→varlen` / `preview_decode.py` 截断 Alpha）

- **`diffusers 0.38.0` 缺类阻塞**：主环境为支撑 MOSS 锁定 `diffusers 0.38.0`，缺少 `AutoencoderKLQwenImage21` 导致加载即报 `ImportError`。
  - **规避**：按 `pyproject.toml` 锁定提交 `e0118ade` 构建纯 Python `diffusers 0.41.0.dev0` 隔离 overlay 置于 `/tmp/py_qwen21`（约 `36 MB`，不覆盖系统 DTK `torch`），通过 `PYTHONPATH=/tmp/py_qwen21` 运行 Qwen 2.1；若模型目录缺 `tokenizer/` 须补建 `processor -> tokenizer` 软链；非 32px 对齐图像需先重缩放。
- **AMP `autocast` 下 `fp32 → flash_varlen` 崩溃**：
  - **现象**：Qwen 2.1 开启 `w8a8_jetfire`（BW INT8）报 `Flash varlen does not support dtype=torch.float32`。
  - **根因与修复**：`library/quantization/_jetfire_hip_ops.py` 原先在 `autocast` 下将 `fp32` LayerNorm 输出算完后再 `.to(x.dtype)` 转回 `fp32`。`3987c470` 新增 `_bw_output_dtype(x)` 对齐 `F.linear` autocast 输出 dtype 后彻底修复。
- **RGBA 透明通道截断阻塞（当前未解除）**：
  - **现象**：`library/models/qwen_image_2_1/preview_decode.py:21-28` 使用 `[0, :3, 0]` 截去第 4 通道，独立推理 `inference_runner.py` 复用同一解码器，无法直接输出原始 RGBA Alpha 通道。
  - **要求**：验收透明图前须改造解码器保留真实 A 通道，并直接检查原始 `.png` 的 `image.mode == "RGBA"` 与 `A` 通道极值（严禁先 `convert("RGBA")` 伪验）。
- **HIP `rope_v3` 不命中属正常**：Qwen 2.1 使用 `interleaved=True` + compact `width=64`，不满足 `library/ops/rope.py` HIP `rope_v3` 条件（`not interleaved` + `width=128`），走 Triton `_rope_kernel`，无需强设 `DRAGON_BW_HIP_FUSE_ROPE=1`。

## 8. Z-Image 缺 `_wrapped_flash_attn_backward`、CPU TE 慢与 Full-FT 学习率爆炸

- **`diffusers 0.38.0` 缺 `_wrapped_flash_attn_backward`**：
  - **现象**：容器 `flash-attn`（`2.8.3` / `2.6.1`）实际提供 `flash_attn_func` 与 `flash_attn_varlen_func`，但缺少 Diffusers `0.38.0` 检查所需的 `_wrapped_flash_attn_backward`，导致默认回落慢速稠密 `torch` SDPA（`2.89 s/step` 且 `gckpt=0` OOM）。
  - **修复**：在 `library/models/z_image/attention_backend.py` 与 `eager_fusion.py` 增加 ROCm fallback，路由至本仓 `networks.attention_dispatch`（无 mask 走 `flash_attn_func`，bool padding mask 走 `flash_varlen_with_bool_mask`），端到端提速 **`4.01×–5.08×`**（`0.72 s/step`）。注：MOSS 推理仍会打印 Diffusers 的非阻塞探针告警，不阻断出图。
- **冷启推理超时**：`library/models/z_image/inference_runner.py` 原硬编码 `device="cpu"` 跑 8 GB Qwen3 TE 导致超时 `300s`；`a36b7324` 改用推理设备 GPU 后冷启降至 `111–127s`。
- **Full-FT 学习率敏感**：`z_image` 全量微调用 `muon_adamw` 时，`lr=1e-5` 在 `step 38–50` 引发 `grad_norm` 飙至 `5.19e7`；压至 **`lr=2e-6`** 后 `grad_norm=84.8` 稳定收敛。

## 9. 全量微调导出 `full_ft_io.py` NFS 回读与 CPU OpenMP 屏障卡死

- **NFS 全量回读超 40 分钟**：旧版 `library/models/moss_image/full_ft_io.py` 写盘后 `verify=True` 通过 mmap 回读全部 `10.16 GB` 权重，在约 `3.1 MB/s` 的 NFS 上耗时超 40 分钟。已修复为默认仅校验 safetensors 头部与精确字节布局（确需全量回读有限性复查时显式传 `readback_finite=True`）。
- **NFS 逐微步读 sidecar 拖慢整步**：MOSS Full-FT `ga=4` 下从 NFS 读缓存每 4 样本额外耗时 `1.37–1.53 s`；开启 `STAGE_CACHE=1` 暂存至本地 NVMe `/tmp` 可消除。
- **CPU OpenMP 屏障卡死 12+ 分钟**：旧版 `library/training/full_ft_core/io.py` 先将 7B–13B 参数 `.cpu()` 再按 `1M` 分块执行 CPU `torch.isfinite().all().item()`，在 12 核容器触发约 7,000 次 OpenMP 屏障。`d063651b` 改为在 GPU 上执行 post-cast `isfinite`（毫秒级）后再拷回 CPU，彻底消除卡死。

## 10. 选择性重算、`CACHE_WT` 变长桶 OOM 与 `retain_attention` 兼容坑

- **`krea2_raw` `every_other` 被 `unet.eval()` 静默关闭**：
  - **现象**：开 `--selective_checkpoint every_other` 后显存和步时竟与无重算完全相同（`45.7 GiB / 1.41 s`）。
  - **根因与修复**：`library/training/bootstrap.py` 此前在 `gradient_checkpointing=False` 时仅对 `split_attention` 保持 `unet.train()`，其余模式均调用 `unet.eval()`，导致检查 `self.training` 的 `krea2_raw/dit.py`（及 `anima/models.py` 多处）静默跳过重算。`c4fda3b5`（Bug #1）已将条件放宽为 `selective_mode != "off"`，修复后 `krea2 every_other` 落于中点 `1.86 s / 30.4 GiB`（`-15.3 GiB`）。
- **`krea2_raw scope=all + CACHE_WT=1` 变长桶 OOM**：
  - **现象**：`scope=all + WT=1` 在固定 `1MP` 桶可跑通（`1.34 s / 55.5 GiB`），但在 `kayou_42` 真实变长桶报 `HIP out of memory`（`47.67 GiB allocated`）。
  - **规避**：Krea-2 变长桶主推 **`CACHE_WT=0`**（`1.40 s / 45.7 GiB`）；`WT=1` 仅限严格 `≤1MP` 固定桶。全五族开启 `gckpt=1` 时统一设 `CACHE_WT=0`。
- **MOSS `retain_attention` 在重拉容器 `flash_attn 2.6.1` 失败**：
  - **修复**：`5e7b4a81`（Bug #2，`library/models/moss_image/retain_attention.py`）已兼容 `flash_attn 2.6.1` 接口，修复后 `bs=2 retain_attention` 达 `1.13 img/s @ 11.5 GiB`（反超 `bs=2 full` `+59.8%`）。

## 11. BW INT8 数值与融合护栏（Anima RNG 分叉 / T-LoRA & Eval 护栏 / MOSS `rope_v3`）

- **`anima int8` 首步 loss 差异根因（非算子精度 bug）**：
  - **现象**：同 `seed=936` 跑 `train.py` 时，Anima `BF16` 与 `INT8` 前几步 `loss` 表观偏离（`max |Δloss|=0.0803`）。
  - **实证根因**：`requires_post_apply_packing("w8a8_jetfire")` 使 `_load_anima_dit` 在 CPU 而非 CUDA 初始化，导致 `lora_down` 初始化范数及第 1–3 步采样目标噪声/时间步 RNG 分叉。固定同一输入张量与 LoRA 初值后，前向 `Δloss=+0.000215, cos=0.999889`、反向 `grad_norm` 完全对齐（详见 [wave3_theory_gfx936.md](wave3_theory_gfx936.md)）。
- **T-LoRA 动态掩码与 Eval 切换下 `DRAGON_BW_INT8_FUSE_LORA=1` 护栏**：
  - **风险**：旧版 LoRA16 融合尾声未感知动态时间步掩码，且模型切至 `eval()` 未 merge 时可能丢失 LoRA 增量。
  - **护栏**：`jetfire_wiring.py` 与 `_jetfire_hip_ops.py` 已补齐保护——当 `use_timestep_mask=True`、`fp32_compute=True` 或 `_timestep_mask` 非全 1 / meta 时自动跳过 LoRA16 融合并保留 BW INT8 基座；`eval()` 未 merge 时转发至 `orig_lora_fwd(inputs)`（单测见 `tests/test_bw_rowwise_tlora_guard.py`）。使用 `run_{anima,moss}_bw_opt.sh` 且在训练 TOML 中配置时间步掩码时，仍建议显式传 `TLORA=1` 将 `DRAGON_BW_INT8_FUSE_LORA` 置 `0`。
- **MOSS `--moss_triton_fusion all` 静默关闭 `rope_v3`**：
  - `resolve_moss_fusion_args` 在 `--moss_triton_fusion all` 时按既定契约将 `dit_triton_fusion` 设为 `"norm,act"`，导致 `rope_kernel_v3` 命中 0 次（慢 `~125 ms/step`）。必须传 **`--moss_triton_fusion off --dit_triton_fusion all`** 并设 `MOSS_TRITON_FUSION=off`。

## 12. 依赖版本、本地目录与 CLI 契约踩坑

- **MOSS 依赖与软链**：`diffusers==0.38.0`（补 `AutoencoderKLFlux2`）、`transformers==5.27.1`（补 `Qwen3_5Model`）、`numpy<2`（实装 `1.26.4`）、`einops` + `pytest`（海光版 `flash_attn` 隐式依赖）；`models/moss_image/MOSS-Image-TextEncoder-BF16` 同级必须存在 `models/moss_image/tokenizer` 软链指向 `MOSS-Image-Base/tokenizer`，否则预处理报 `No local MOSS tokenizer`。
- **Anima CLI**：启用 `--use_text_cache` 必须同时传 `--network_train_unet_only`；启用 `--use_vae_cache` 建议显式传 `--vae <path>`；`inference.py` 不接受 `--bf16`。
- **MOSS CLI**：不传 `--config_file configs/methods/moss_image_lora.toml` 直接调 `train.py` 时，会继承 Anima 默认值而被 `moss_compat.py` 拒绝，须显式传 `--timestep_sampling logit_normal --discrete_flow_shift 1.0 --weighting_scheme none --p2_gamma 0.0 --loss_type l2 --sample_sampler euler --no_half_vae --selective_checkpoint off --adaptive_precision off --blocks_to_swap 0 --block_swap_transfer_dtype bf16`。`inference.py` 文本编码器参数为 `--text_encoder`（非 `--qwen3`）、分辨率为 `--image_size 1024 1024`（非 `--video_size`）、`--save_path` 按目录创建并在其下输出 `moss_image_<seed>.png`。
- **缓存身份一致性（`cache_identity`）**：Krea-2 latent 缓存必须按 `family=krea2_raw` 生成（不可复用 `family=anima` 缓存）；Z-Image 与 Qwen 2.1 的 `--vae` / `--qwen3` 路径粒度（根目录 vs 组件子目录）须与生成缓存时保持一致。

## 13. 硬件、驱动、遥测与性能对照注意事项

- **FP8 / LoKr 限制**：`torch._scaled_mm`（FP8）在 `gfx936` 不可用；依赖 NVIDIA TF32 位掩码语义的 LoKr Triton backward 已在 HIP 禁用。
- **非阻塞告警与遥测**：`[ROCT-Thunk-Interface/src/rocmgr.c:435, WARNING]: Version mismatch`（DTK `6.3.26113` vs PyTorch `6.3.26093`）无害；`hy-smi` 空载 `AvgPwr` 口径异常，且显存字段为小写 `vram Total Memory (MiB)` / `vram Total Used Memory (MiB)`（大小写敏感 `grep` 会漏采）。
- **PP v0 fail-closed**：单卡或未验双卡 RCCL 时，`library/training/pp/gate.py` 显式拒绝 `pipeline_parallel=true`。
- **`expandable_segments`**：`allocator.py` 已在导入 Torch 前跳过注入，仍建议显式 `export ANIMA_EXPANDABLE_SEGMENTS=0`。
- **`fa2_custom_op.py` aliasing**：`head_dim % 8 == 0` 时 `out` 与 `out_padded` 共享存储，注册 Dynamo `custom_op` 只能返回 `(out_padded, softmax_lse, rng_state)`。
- **布局与统计口径**：BHSD 计入往返 transpose 后慢于 BLHD；`4224` 仅作微基准探针，训练保留原生 `4032 / 4200` 桶与 Anima max-padded 文本；汇报端到端 A/B 时应同时给出中位数、均值与稳态窗口。
