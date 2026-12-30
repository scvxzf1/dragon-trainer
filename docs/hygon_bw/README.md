# 海光 BW（CDNA2 类国产 GPU）分支开发文档库

> 状态：活跃维护（分支：`codex/hygon-dcu-dtk`，基线：`dev` `23075ebf`）

本目录集中记录 Dragon Trainer 在 **海光 BW（`gfx936` / 64 GiB / DTK 26.04）** 上的适配与验收。[Anima suite_v2](anima_validation.md#5-suite_v2-实测) 端到端 **16 / 16 完成，0 失败**。[MOSS-Image-Base 42L 首跑](#moss-image-base-42l-首跑)已通过，后续对照进行中。

## 硬件与软件基线速览

| 项目 | 实测值 |
| --- | --- |
| 加速卡 | 海光 **BW**（`C-3000 IC Design Co., Ltd.`），`gcnArchName='gfx936:sramecc+:xnack-'` |
| 规格 | **64 GiB**（65520 MiB）显存，80 CU，`warp_size=64`，`cap=(9, 3)` |
| 算力实测（`4096³` matmul） | FP16 `~320.2 TFLOPS` / **BF16 `~323.8 TFLOPS`**（原生 BF16 硬件加速，与 FP16 等速） |
| 驱动 / DTK | Driver `6.3.31-V1.5.8`，`/opt/dtk -> /opt/dtk-26.04`，`dcc 25.10.0-0`（LLVM 17），HIP Runtime `6.3.26113` |
| 锁定 Python 栈 | `torch 2.9.0+das.opt1.dtk2604`、`torchvision 0.24.0`、`flash-attn 2.8.3`、`triton 3.3.0`、`numpy 1.26.4`、`diffusers 0.35.2`、`transformers 4.57.6` |

## 当前分支提交

| Commit | 内容 |
| --- | --- |
| `0cad4aa8` | `feat(rocm): add unified HIP/DTK backend detection and SDPA/FA2 guards` |
| `36cefb2e` | `fix(anima): guard missing inductor triton.mix_order_reduction on torch 2.9` |
| `f9740a88` | [Wave 1 合并与复测](#wave-1-合并与复测) · `w1-s01` 至 `w1-s04` 通过 R3 验收并合入 `codex/hygon-dcu-dtk` |

## 模型族支持与验收进度

| 模型族 | 权重状态（远端持久化盘） | 代码适配 | 真卡端到端验收 | 备注 |
| --- | --- | --- | --- | --- |
| **Anima** | 已就绪（5.24 GiB） | 首轮完成 | **已通过**（S1 / S2 / S3 + 出图 + 剖析） | 首轮 `nogckpt+bs=2` 为 `2.43 img/s`，推理 `3.43 it/s`。[suite_v2 对照](anima_validation.md#stage-23-端到端对照)另测全量与仅 MLP 重算 |
| **MOSS-Image** | 已就绪（25.36 GiB） | BF16 + FA2 | **M0 首跑通过** | [M1–M6 进行中](#moss-image-base-42l-首跑)，另见 [BF16 文本缓存配置](environment.md#6-moss-image-文本缓存) |
| **Krea-2** | 未下载 | 基础 HIP 护卫已接 | 待开展 | 已禁用 `sm<80` 专用 `krea2_attn_fp16` 与 `CUDNN_ATTENTION` |
| **Z-Image** | 未下载 | 公共 HIP 探测已接 | 待开展 | 禁止 `torch_compile` 契约不变 |
| **Qwen Image 2.1** | 未下载 | 公共 HIP 探测已接 | 待开展 | 待验证 4D `[B,64,H,W]` 与 block compile |

## MOSS-Image-Base 42L 首跑

海光 BW 实测采用 `1024×1024` 图像、`latent=64×64`、`txt_len=256`、BF16 和 252 个 LoRA 模块。M0 使用 `attn_mode=flash`、`fusion=off`、`gckpt=True`、`bs=1`。

| 实验臂 | 结果 | ms/step | img/s | VRAM (GiB) | GPU Active | 加载、预热与剖析总计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `M0_bf16_flash_off_gckpt_bs1` | **通过** | **2008.85** | **0.498** | **21.77 / 22.81** | **98.62%** | 63.4 s |

按 M0 步时线性估算，1000 步约 **33.5 分钟**（`2008.85 × 1000 / 60000`），仅计训练步耗时。**M1–M6 进行中**，本轮汇总时仍在远端运行。

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [environment.md](environment.md) | 软件栈锁定、持久化目录、下载源、剖析工具、HIP 分配器与 MOSS 文本缓存 |
| [pitfalls.md](pitfalls.md) | 架构误判、SDPA、Triton、依赖兼容、分配器告警、性能对照与 Jetfire 独立内核 |
| [anima_validation.md](anima_validation.md) | 首轮训练、续训、出图与剖析，`suite_v2` 各阶段实测及 A0–A6、B1–B7、C1–C2 完整对照 |

## Wave 1 合并与复测

下表列出 `f9740a88` 的合并范围。合并版在 BW 上的性能和数值仍需单独复测，模型族通用能力以[多模型支持现状](../multi_model_support.md)为准。

| 任务 | 已合入 | BW 复测重点 |
| --- | --- | --- |
| `w1-s01` | `networks/flash_attn_hip_compat.py` 为 DTK 定长 FA2 接入 Dynamo `custom_op` | 对照原版输出与反向梯度，复查断图、A3 步时抖动和不同批量的吞吐 |
| `w1-s02` | `library/ops/norm_mod.py` 按归约宽度选择 wave64 的 `num_warps` | 比较不同形状下的精度和整步开销 |
| `w1-s03` | `library/ops/` 下的 `activations.py`、`rope.py`、`fusion_config.py` 适配 wave64，SiTU 按后端解析 `libdevice.tanh` | 核验激活、RoPE 前反向与回退路径 |
| `w1-s04` | [LLMAdapterAttention 的 SDPA 护栏](pitfalls.md#2-sdpa-后端标志虚高导致崩溃)、`device_warp_size()` 与 [HIP 分配器过滤](environment.md#5-hip-分配器启动配置) | 复查 `torch` 回退、设备探测与启动顺序 |

`w1-s05` / `w1-s06` 另记录了 [MOSS 文本编码器的 BF16 配置](environment.md#6-moss-image-文本缓存)和 [Jetfire 独立内核的适配项](pitfalls.md#10-jetfire-独立内核)。M0 关闭了融合，无法据此判断这些内核的兼容性或提速幅度。

## 待办与边界

- **明确不支持**：`bitsandbytes`（NF4 / 8-bit 优化器，无 DTK 26.04 官方包）、FP8 `_scaled_mm`、`triton 3.5.1`、`torch._inductor` 依赖 `nuw` LLVM IR 的新版编译器特性。
- **后续验收**包括多卡 RCCL/PP 与其余模型族验证。合入主线前若影响 ComfyUI 节点需运行 `python tasks.py vendor-sync`。
