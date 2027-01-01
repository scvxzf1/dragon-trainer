# 海光 BW（CDNA2 类国产 GPU）分支开发文档库

> 状态：活跃维护（分支：`codex/hygon-dcu-dtk`，基线：`dev` `23075ebf`，已合入 `dev` `ba05ebf8`）

本目录集中记录 Dragon Trainer 在 **海光 BW（`gfx936` / 64 GiB / DTK 26.04）** 上的适配、优化、千步真实训练与五族真卡回归结论。当前已完成：

- **Wave 1 + Wave 3**：20 个正交 Codex 槽位（`w1-s01..s08`、`w3-s01..s12`，共 60 轮 R1→R2→R3）100% 合并通过。
- **远端真卡 pytest 回归**：6 套 HIP/五族契约测试 **`223 passed, 0 failed, 0 skipped`**（57.10s）。
- **五族真卡合成冒烟**：`five_family_bw_smoke.py` **`9 / 9 passed, 0 failed`**。
- **Anima 千步真实训练 + 续训 + 双种子出图**：完成（`1.70 it/s`，`5.21 / 5.38 GiB`，零漂移）。
- **MOSS-Image-Base 42L 优化 + 千步真实训练 + 续训 + 双种子 `1024×1024` 出图**：完成（`fusion=all` `bs=1` 提速 **+30.4%** / `bs=2` **+44.8%** vs M0；千步 `1.34s/it`，`11.8 / 12.1 GiB`，零漂移）。

## 硬件与软件基线速览

| 项目 | 实测值 |
| --- | --- |
| 加速卡 | 海光 **BW**（`C-3000 IC Design Co., Ltd.`），`gcnArchName='gfx936:sramecc+:xnack-'` |
| 规格 | **64 GiB**（65520 MiB）显存，80 CU，`warp_size=64`，`cap=(9, 3)` |
| 算力实测（`4096³` matmul） | FP16 `~320.2 TFLOPS` / **BF16 `~323.8 TFLOPS`**（原生 BF16 硬件加速，与 FP16 等速） |
| 驱动 / DTK | Driver `6.3.31-V1.5.8`，`/opt/dtk -> /opt/dtk-26.04`，`dcc 25.10.0-0`（LLVM 17），HIP Runtime `6.3.26113` |
| 锁定 Python 栈 | `torch 2.9.0+das.opt1.dtk2604`、`torchvision 0.24.0`、`flash-attn 2.8.3`、`triton 3.3.0`、`numpy 1.26.4`、`diffusers 0.38.0`、`transformers 5.27.1`、`safetensors 0.9.0-rc.1` |

## 关键分支提交

| Commit | 内容 |
| --- | --- |
| `0cad4aa8` | `feat(rocm): add unified HIP/DTK backend detection and SDPA/FA2 guards` |
| `36cefb2e` | `fix(anima): guard missing inductor triton.mix_order_reduction on torch 2.9` |
| `5c085289` | 零冲突合入主线 `dev` `ba05ebf8`（含 QTIP/Jetfire 性能优化提交 `fac01697`） |
| `f9740a88` | Wave 1 合并（`w1-s01..s04`）：FA2 `custom_op`、`norm_mod`/激活/RoPE wave64 与 `hip.libdevice.tanh`、`LLMAdapter` SDPA 护栏 |
| `7f874479` | Wave 1 合并（`w1-s05`）：MOSS `retain_attention` SDPA 与 Triton 3.3 融合门控 |
| `eaf5863f` | Wave 1 合并（`w1-s06..s08`）：MOSS BF16 TE 策略与 swap/offload 护卫、导入 `torch` 前过滤 `expandable_segments`、文档回填 |
| `9be72879` | Wave 3 合并（`w3-s01..s12`）：五族 HIP/gfx936 护卫、Jetfire 原生 `hip.libdevice` 与 wave64 cap、PP/RCCL fail-closed、契约测试套件 |
| `cffe5c0c` | `fix(quant): skip Jetfire SM80+ CUDA extension build on HIP/ROCm` |
| `708d920b` / `f0d99b40` | 清理测试文件尾行空白；对齐 MOSS NF4/HIP 报错断言正则 |
| `51e43037` | `fix(moss): scope Qwen3.5 TE forward with sdpa_backend_context on HIP/DTK` |

## 模型族支持与验收进度

| 模型族 | 权重状态（远端持久化盘） | 代码适配 | 真卡验收层级 | 备注 |
| --- | --- | --- | --- | --- |
| **Anima** | 已就绪（5.24 GiB） | 完成 | **真权重千步训练 + `--resume` + 双种子出图 + Kineto 剖析** | `suite_v2` 16/16、Phase 2 A/B、`mlpckpt+bs=2` 中位 `867.74 ms`（`2.305 img/s`） |
| **MOSS-Image** | 已就绪（25.36 GiB） | 完成 | **真权重千步训练 + `--resume` + 双种子 `1024×1024` 出图 + Kineto 剖析** | `fusion=all` `bs=1` `1540.38 ms`（**+30.4%**）、`bs=2` `2772.67 ms`（**+44.8%** vs M0 / **3.00×** vs `torch`） |
| **Krea-2** | 已落盘 `/tmp/models/krea2/`（`35.16 GB` + VAE 软链） | Wave 3 + P1/P4 + ROI3/4 完成 | **P2 LoRA 最快 `1.40 s/step`**（`scope=all WT=0`, **`9.16 B·img/s`**, `44.1/45.7 GiB`；极限 `WT=1`: `1.36 s`）；TE 冷启 **`21.74 s`（`12.88×`）**；P4 全参 `1024` 桶 `0→3→5` + 冷启全绿 | [three_family_bw_validation.md](three_family_bw_validation.md)；`--jetfire_scope all` 量化 `txtfusion` 等 39 个冻结大层，净省 `-310 ms` |
| **Z-Image** | 已落盘 `/tmp/models/z_image/`（`20.55 GB`） | Wave 3 + P1/P4 + ROI3/4 完成 | **P2 LoRA 最快 `0.71–0.72 s/step`**（`B2_flash_nogckpt`, `8.54–8.66 B·img/s`）；P4 全参 `0→5→10` / `50` 步（`lr=2e-6`）+ GPU-TE 冷启全绿 | [three_family_bw_validation.md](three_family_bw_validation.md)；已绕开 `diffusers 0.38.0` 缺失 `_wrapped_flash_attn_backward` 改走本仓 `attention_dispatch` |
| **Qwen Image 2.1** | 已落盘 `/tmp/models/qwen_image_2_1/`（`33.14 GB`） | Wave 3 + P1/P4 + ROI3/4 完成 | **P2 LoRA 最快 `0.80 s/step`**（`B2_nogckpt` + `norm,act,rope`, **`8.89 B·img/s`**, `31.1/31.4 GiB`）；P4 全参 `0→5→10` + 双 CFG 冷启全绿 | [three_family_bw_validation.md](three_family_bw_validation.md)；已解除遗留 ROCm 融合封锁（`Copy_Elem` `-69.2%`），依赖 `/tmp/py_qwen21`（`diffusers 0.41.0.dev0`） |

## 文档导航

| 文档 | 内容 |
| --- | --- |
| **[gfx936_dev_manual.md](gfx936_dev_manual.md)** | **一页式指令规范与内核开发手册**（`du_mma.hpp` `gfx936` vs `gfx938` 对照、屋顶线、10 条编码铁律、`CACHE_WT` 权衡、淘汰路线与验收清单） |
| **[pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)** | **五族 `16–64 GiB`（8 GiB 步进）LoRA 与全量微调 Pareto 总表**（`161` 实测点、`1MP`/`1.5MP`、`≤50%` swap 止血、动态激活斜率与估算 MFU 汇总） |
| **[wave3_theory_gfx936.md](wave3_theory_gfx936.md)** | **Wave 3 理论拟合与精度对照报告**（`52` 臂：`512²–1536²` 回归 `R²_M=1.0000`、`r=8/16/32/64` 融合悬崖、五族同种子 `BF16` vs `INT8` 曲线差与 GPU 功耗/频率快照） |
| [environment.md](environment.md) | 软件栈锁定（含 `diffusers 0.38.0` / `transformers 5.27.1` / `59 GiB` cgroup 约束 / `/tmp` 存储分层 / `du_mma.hpp` 位置） |
| [pitfalls.md](pitfalls.md) | 架构误判、SDPA（含 `Qwen3_5Model`）、Triton `hip.libdevice`、依赖兼容、MOSS CLI 与推理参数踩坑清单 |
| [anima_validation.md](anima_validation.md) | Anima 首轮 S1/S2/S3、Kineto 剖析、`suite_v2`、Phase 2 集成 A/B、`223 passed` 回归与千步训练+出图验收 |
| [moss_validation.md](moss_validation.md) | MOSS-Image-Base 42L `M0..M6` 基线、Phase 2 融合 A/B、千步训练+续训+出图与五族真卡合成冒烟（`9/9`） |
| [native_int8_gfx936.md](native_int8_gfx936.md) | `gfx936` 硅片屋顶线、手写 `v_mmac` V1→V8（`312.1 TOPS`）、Wave 1–4 融合核与端到端实测（**MOSS 42L `0.72 s/step` / `gckpt 0.95 s`、`11.75×` vs `jf_triton`**；**Anima 28L `bs=2 0.72 s/step` / `2.78 img/s`**） |
| [fa2_bwd_gfx936.md](fa2_bwd_gfx936.md) | 手写原生 `v_mmac_bf16` FA2 反向 V1→V15 实测（`dV+dK 3.972 ms` 反超原厂 `4.082 ms`，`dv_mi3_lds` 达 `351.6 TF/s`）、LDS 并发门槛与暂不合入结论 |
| [anima_bw_int8_audit.md](anima_bw_int8_audit.md) | Anima 28L 在海光 BW 上的 `rocBLAS INT8 + LoRA16 v4_lds16 + rope v3` 静态审计、边界风险与真卡入口 |
| [anima_bw_opt_wave2_plan.md](anima_bw_opt_wave2_plan.md) | Anima 28L 非 FA2 优化 Wave 2/2.5 审计与真卡实测收口（`chunk+squeeze` 清零 `CatArrayBatchedCopy`、混合 `GELU/LN`、`bs=2 0.718–0.719 s`） |
| [w3_intmm_lora_audit.md](w3_intmm_lora_audit.md) | MOSS 单层 `_int_mm` Tensile tile、Q/K/V `lora_down` 融合与残留 `add/mm` 调用点审计 |
| [moss_full_ft_static_audit.md](moss_full_ft_static_audit.md) | MOSS 全量微调前置审计、BF16 舍入 CPU 探针、算子兼容矩阵与初始方案 |
| [moss_full_ft_validation.md](moss_full_ft_validation.md) | MOSS 5.08B 全量微调单卡 25 步冒烟、冷启推理与 `A0..A8` 消融（`A8` 吞吐最高，`A7` 微步最快） |
| [krea2_bw_static_audit.md](krea2_bw_static_audit.md) | `krea2_raw`（12.9B / GQA 48:12）BW 静态审计、P2 `B0/B1/B2` 入口与 64 GiB 全参显存边界（`47.76 GiB` 权重+梯度） |
| [z_image_bw_static_audit.md](z_image_bw_static_audit.md) | `z_image`（30L / `dim=3840`）BW 静态审计、P2 `B0/B1/B2` 入口与 64 GiB 全参预算 |
| [qwen21_bw_static_audit.md](qwen21_bw_static_audit.md) | `qwen_image_2_1`（32L / RGBA）BW 静态审计、`diffusers 0.38.0` 阻塞与 `preview_decode.py` 去 Alpha 风险 |
| [three_family_bw_validation.md](three_family_bw_validation.md) | 三族 + Anima P0/P1/P2/P4 真卡全绿总表（含 cgroup `59 GiB` OOM 根因与 `ed4222ac` `state_only` 修复、`krea2` `0→3→5` + 冷启、`z_image` `127s` GPU-TE 冷启、`qwen21` 双 CFG） |
| [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md) | BW 环境档位、MOSS / Anima LoRA 启动脚本与 MOSS 全量微调一键入口（`safe`、`muon-balanced`、`muon-fast`） |

## 待办与明确边界

- **明确不支持**：`bitsandbytes`（NF4 / 8-bit 优化器，无 DTK 26.04 官方包）、FP8 `_scaled_mm`、`triton 3.5.1`、`torch._inductor` 依赖 `nuw` LLVM IR 的特性、单卡/未验 RCCL 下的双卡 PP v0（显式 fail-closed）。
- **可选后续专项**：`qwen_image_2_1` RGBA `.png` 原始 Alpha 通道出图验收、`krea2_raw` `strategy.py:309` 文本编码器 `meta + assign=True` 加速、`z_image` `flash_varlen` 兼容性评估、三族单步 Kineto `Core%` 与千步收敛对比；双卡 RCCL/PP 未在多卡拓扑实测（详见 [three_family_bw_validation.md](three_family_bw_validation.md)）。
- **本地分支状态**：P0/P1/P2/P4 基线（`5e896703`）与 ROI3/ROI4 优化及 `gfx936` 开发手册（`codex/bw-roi3-opt`）均已合入 `dev` 并推送 `origin/dev`。
- **ComfyUI `_vendor/`**：已执行 `python tasks.py vendor-sync --check`，返回 `vendor trees fresh.`（无漂移）。
- **本地备份**：轻量归档位于 `/mnt/ssd/hygon_bw_backups/20261231_10h/`（约 `325 MiB`，不含底模与优化器 `-state` 目录）。
