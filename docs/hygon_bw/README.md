# 海光 BW（CDNA2 类国产 GPU）分支开发文档库

> 状态：活跃维护（分支：`codex/hygon-dcu-dtk`，基线：`dev` `23075ebf`）

本目录集中记录 Dragon Trainer 在 **海光 BW（`gfx936` / 64 GiB / DTK 26.04）** 上的适配开发、软件栈锁定、踩坑记录与真卡验收基线。所有数据均来自真机实测；未验收项明确标注，不做推断。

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

## 模型族支持与验收进度

| 模型族 | 权重状态（远端持久化盘） | 代码适配 | 真卡端到端验收 | 备注 |
| --- | --- | --- | --- | --- |
| **Anima** | 已就绪（5.24 GiB） | 完成 | **已通过**（S1 / S2 / S3 + 出图 + 剖析） | `nogckpt+bs=2`: `2.43 img/s`, **`99.8%` GPU Active**, 峰值 `32.03 GiB`；推理 `3.43 it/s` |
| **MOSS-Image** | 已就绪（25.36 GiB） | 待实测 | 待开展 | 已按 `configs/methods/moss_image_lora.toml` 建好软链 |
| **Krea-2** | 未下载 | 基础 HIP 护卫已接 | 待开展 | 已禁用 `sm<80` 专用 `krea2_attn_fp16` 与 `CUDNN_ATTENTION` |
| **Z-Image** | 未下载 | 公共 HIP 探测已接 | 待开展 | 禁止 `torch_compile` 契约不变 |
| **Qwen Image 2.1** | 未下载 | 公共 HIP 探测已接 | 待开展 | 待验证 4D `[B,64,H,W]` 与 block compile |

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [environment.md](environment.md) | 软件栈锁定、持久化目录布局、ModelScope 提速源、`hipprof`/`rocprofv2`/`torch.profiler` 性能分析工具速查 |
| [pitfalls.md](pitfalls.md) | 全部实测踩坑与修复方案（`cap=(9,3)` 假阳性、`SDPA` 崩溃、`triton 3.5.1` SIGSEGV、`numpy` ABI 等） |
| [anima_validation.md](anima_validation.md) | Anima Stage 1 / 2 / 3 完整验收数据、28L 吞吐显存矩阵、出图核验与 GPU 利用率剖析 |

## 待办与边界

- **明确不支持**：`bitsandbytes`（NF4 / 8-bit 优化器，无 DTK 26.04 官方包）、FP8 `_scaled_mm`、`triton 3.5.1`、`torch._inductor` 依赖 `nuw` LLVM IR 的新版编译器特性。
- **待加固项**：`library/anima/models.py:3102` 的 `LLMAdapterAttention` 若走 `attn_mode=torch` 需同步包 `sdpa_backend_context("torch")`；`expandable_segments:True` 在 HIP 分配器上不受支持（仅警告，后续可默认跳过）。
- **待推进**：MOSS-Image 真卡兼容与端到端冒烟、多卡 RCCL/PP、其余模型族验证；合入主线前若影响 ComfyUI 节点需运行 `python tasks.py vendor-sync`。
