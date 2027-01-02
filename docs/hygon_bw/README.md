# 海光 BW3000（`gfx936`）专项引导与分区总入口

> 状态：活跃维护（海光 BW3000 专项引导与分区总入口；覆盖 `anima`、`moss_image`、`z_image`、`qwen_image_2_1`、`krea2_raw` 五模型族 LoRA 与全量微调真卡闭环）

本页是 Dragon Trainer 在 **海光 BW3000（设备名 BW / 架构 gfx936 / 软件栈 DTK 26.04）** 上的统一决策入口与文档导航：帮助你在一分钟内确认硬件边界、完成环境核对、挑选五族 LoRA / Full-FT 首选配方并直达排障。详细 8 GiB 步进 161 点矩阵、核级 ISA 规范与完整实验原始记录遵循单一事实源，分别归口于下方 8 篇核心专题文档。

---

## 1. 定位、软硬件速览与不支持边界

| 项目 | 实测基线 |
| --- | --- |
| 加速卡与架构 | **海光 BW3000**（设备名 `BW` / `C-3000 IC Design Co., Ltd.`，`gcnArchName='gfx936:sramecc+:xnack-'`） |
| 硬件规格 | **64 GiB**（`65520 MiB`）HBM（实测 `1345.6 GB/s`），`80 CU`，`warp_size=64`，`cap=(9, 3)` |
| 算力实测 | BF16 / FP16 `~320–324 TF/s`（原生 BF16 与 FP16 等速，硬件屋顶 `434.7 TF/s`）；INT8 `rocBLAS _int_mm` `461–614 TOPS`（前向 `K=8192` 可达 `650.3 TOPS`，硬件屋顶 `712.8 TOPS`） |
| 驱动与工具链 | Driver `6.3.31-V1.5.8`，`DTK 26.04`（LLVM 17），HIP Runtime `6.3.26113` |
| 锁定 Python 栈 | Python `3.11.9`、`torch 2.9.0+das.opt1.dtk2604`、`torchvision 0.24.0`、`triton 3.3.0`、`flash-attn`（早期镜像 `2.8.3` / 重拉镜像 `2.6.1`，模块 `__version__` 内部均报 `2.6.1`）、`numpy 1.26.4`、`diffusers 0.38.0`（Qwen 2.1 另挂 `/tmp/py_qwen21` `diffusers 0.41.0.dev0`）、`transformers 5.27.1` |

**明确不支持边界**：

- **无 `bitsandbytes`（NF4 / 8-bit 优化器）**：`DTK 26.04` 无光合官方包，HIP 下 `moss_compat.py` 与 `quant_checks.py` 显式 fail-closed。
- **无 FP8（`torch._scaled_mm`）**：`gfx936` 缺少 `hcu-mmop4-insts`，FP8 MMA 指令不可用。
- **严禁 `triton 3.5.1`**：生成 LLVM 18/19 `nuw` IR，在 `DTK 26.04`（LLVM 17）直接段错误（`SIGSEGV`，exit 139），必须锁定 `triton 3.3.0`。
- **单卡 / 未验双卡 RCCL 下不支持双卡 PP v0**：`library/training/pp/gate.py` 显式拒绝 `pipeline_parallel=true`。
- **其他边界**：`xformers` / `aiter` / `sageattention` 在当前 `DTK 26.04 + torch290 + cp311` 栈无匹配包；BW3000 原生 INT8 路径保持 eager（`torch_compile=false`）；`qwen_image_2_1` 原始 RGBA 透明通道输出仍受 `preview_decode.py` 截断阻塞。

详细依赖版本、剖析工具（`hipprof` / `rocprof` / `hy-smi`）与五族模型目录约定见 [environment.md](environment.md)。

---

## 2. 五分钟部署检查单

在 BW3000 容器上启动首次训练前，按顺序核对以下 5 项（完整步骤与原理见 [environment.md](environment.md) 与 [pitfalls.md](pitfalls.md)）：

1. **锁版本装依赖**：在 `--system-site-packages` 虚拟环境中始终带 `-c constraints-dtk.txt` 安装依赖，严禁覆盖系统 `torch 2.9.0+das.opt1.dtk2604` 或误升 `triton 3.5.1` / `numpy 2.x`，并确保已装 `einops` 与 `pytest`。
2. **核查容器 cgroup 内存硬上限**：不要被宿主机 `free -h`（如 `503 GiB`）误导，务必执行 `cat /sys/fs/cgroup/memory.max`（实测容器硬限仅 **`59.0 GiB`**）；运行 `krea2_raw` 全量微调时必须开启 `--cpu_offload_optimizer --offload_mode state_only`。
3. **Qwen Image 2.1 独立依赖隔离**：主环境锁定 `diffusers 0.38.0` 支撑 MOSS，运行 Qwen 2.1 时通过 `PYTHONPATH=/tmp/py_qwen21` 挂载纯 Python `diffusers 0.41.0.dev0` overlay（保留系统 DTK `torch`），并确认 `processor -> tokenizer` 软链。
4. **MOSS-Image BF16 文本缓存隔离**：预处理与训练配置统一显式设置 `moss_te_quantization="bf16"`，并在 `MOSS-Image-TextEncoder-BF16` 同级提供 `tokenizer` 软链；严禁与 NF4 或不同 `max_token_length` 的缓存混用。
5. **HIP 分配器与环境变量**：启动训练前设置 `ANIMA_EXPANDABLE_SEGMENTS=0` 与 HIP 融合开关；切换实验或跨族前清空残留的 `DRAGON_JETFIRE_K128_BLOCKS`、`DRAGON_BW_INT8_SKIP` 与 `MOSS_TRITON_FUSION`。

---

## 3. 五模型族首选推荐配置速查

> **统计口径说明**：下表仅给“首选推荐”决策入口，不抄写 161 点大表。**固定 `1MP`（`1024×1024`）Pareto** 来自 [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)（用于跨族显存档位与吞吐规划），**真实变长桶** 来自 [three_family_bw_validation.md](three_family_bw_validation.md) 与 [native_int8_gfx936.md](native_int8_gfx936.md)（`kayou_42` / `luke_61` 真实分桶训练）；分辨率缩放回归、rank 悬崖与同种子 BF16 vs INT8 精度核验见 [wave3_theory_gfx936.md](wave3_theory_gfx936.md)。

### 3.1 LoRA 首选推荐（`rocBLAS INT8`, `rank=16`, `swap=0`, `torch_compile=false`）

| 模型族（参数） | 高吞吐首选（固定 `1MP` Pareto） | 真实变长桶参考（`kayou_42` / `luke_61`） | 省显存优选（`CACHE_WT=0`） | 关键约束 |
| :--- | :--- | :--- | :--- | :--- |
| **Anima** (`2.10B`) | `bs=2, off, WT=1`<br>`2.94 img/s` (`0.68 s`, `27.4 GiB`) | `bs=2, W25 chunk`<br>`2.78 img/s` (`0.718 s`, `27.7/34.5 GiB`) | `bs=2 every_other`：`2.53 img/s` (`14.9 GiB`)<br>`bs=2 full`：`2.11 img/s` (`0.95 s`, `4.75/5.31 GiB`) | `r=16` 命中 `v4_lds16`（196 层）；T-LoRA 须关 `DRAGON_BW_INT8_FUSE_LORA` |
| **MOSS-Image** (`5.08B`) | `bs=2, off, WT=0`<br>`1.49 img/s` (`1.34 s`, `52.6 GiB`)<br>`bs=1 off`：`1.47 img/s` (`26.9 GiB`) | `bs=1, speed`<br>`1.43 it/s` (`0.66–0.68 s`, `24.2–25.0 / 26.7–27.9 GiB`) | `bs=2 retain_attention`：`1.13 img/s` (`11.5 GiB`)<br>`bs=1 every_other`：`1.27 img/s` (`0.79 s`, `15.9/17.3 GiB`)<br>`bs=1 full`：`1.06 img/s` (`0.94 s`, `7.28/8.41 GiB`) | 必传 `--moss_triton_fusion off --dit_triton_fusion all` 解锁 `rope_v3`；固定 `1MP` 可跑 `bs=2 off`，`1.5MP bs=2 off` OOM，变长桶常规仍推荐 `bs=1` |
| **Z-Image** (`6.15B`) | `bs=2, off, WT=1`<br>`1.57 img/s` (`1.27 s`, `52.7 GiB`)<br>`WT=0`：`1.56 img/s` (`47.7 GiB`) | `bs=1, B2_flash_nogckpt`<br>`1.39–1.41 img/s` (`0.71–0.72 s`, `27.0–31.9 / 36.1–41.1 GiB`) | `bs=2 full`：`1.17 img/s` (`12.3 GiB`)<br>`bs=1 full`：`1.04 img/s` (`0.96 s`, `8.89/10.2 GiB`) | 须走 `attn_mode=flash`（已绕开 `diffusers 0.38.0` 缺符号走本仓 `attention_dispatch`）；`selective_checkpoint` 仅支持 `off` |
| **Qwen Image 2.1** (`7.11B`) | `bs=2, off, WT=0`<br>`1.34 img/s` (`1.49 s`, `54.7 GiB`) | `bs=1, Q2 norm,act,rope`<br>`1.25 img/s` (`0.80 s`, `31.1/31.4 GiB`) | `bs=4 full`：`1.01 img/s` (`15.9 GiB`)<br>`bs=1 full`：`0.93 img/s` (`1.08 s`, `9.12/9.33 GiB`) | 必挂 `/tmp/py_qwen21`；开 `dit_triton_fusion=norm,act,rope`（`Copy_Elem -69.2%`）；`selective_checkpoint` 仅支持 `off` |
| **Krea-2** (`12.82B`) | `bs=1, off, scope=all, WT=1`<br>`0.75 img/s` (`1.34 s`, `55.5 GiB`)<br>`WT=0`：`0.72 img/s` (`43.5 GiB`) | `bs=1, scope=all, WT=0`<br>`0.71 img/s` (`1.40 s`, `44.1/45.7 GiB`) | `bs=1 every_other`：`0.54 img/s` (`1.86 s`, `29.3/30.4 GiB`)<br>`bs=1 full`：`0.42 img/s` (`2.41 s`, `15.0/15.7 GiB`) | 必传 `--jetfire_scope all`（量化 `txtfusion` 省 `-310 ms`）；**变长桶严禁开 `WT=1`（实测 OOM），`WT=1` 仅限严格 `≤1MP` 固定桶** |

**四条跨族硬规则**：

- **`gckpt=1` 统一 `CACHE_WT=0` 铁律**：所有模型族开启全量梯度重算时统一设 `CACHE_WT=0`（`anima` 省 `1.63 GiB`、`z_image` 省 `5.0 GiB`，步时损失仅 `0–10 ms`）。
- **`rank=16` 融合窗口**：`v4_lds16` HIP LoRA 融合尾声严格绑定 `rank=16`；实测 `r=8 / 32 / 64` 均变慢 `+6.8%–14.7%`（`r=8` 反而慢于 `r=16`；如需更大表达能力，直接上 `r=32/64` 相对 `r=8` 无额外吞吐代价）。
- **Krea-2 变长桶 `WT=1` OOM 边界**：`scope=all + WT=1` 在固定 `1MP` 桶可行（`55.5 GiB`），但在 `kayou_42` 变长桶触发 `HIP out of memory`（`47.67 GiB allocated`）；变长桶主推 `WT=0` 或 `every_other`。
- **8 GiB 步进与 `1.5MP` 选型**：16–56 GiB 档位与 `1.5MP`（`1216×1216`）完整矩阵见 [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)。

### 3.2 Full-FT 首选推荐（BF16 稠密, `bs=1`, `64 GiB HBM` + `59.0 GiB` cgroup）

| 模型族（参数） | 64 GiB 首选实用配方 | `1MP` / `1.5MP` 吞吐参考 | 显存与关键约束 |
| :--- | :--- | :--- | :--- |
| **Anima** (`2.10B`) | `bf16_adamw_sr + every_other`（均衡）或 `adafactor_fp32 + off/full` | `0.53–0.58` / `0.29 img/s` | `38.3 / 60.7 / 20.6 GiB`；默认冻结 `llm_adapter` |
| **MOSS-Image** (`5.08B`) | **主推 `MODE=safe`（A8）**：`adafactor_fp32 + full + ga=4 + 安全融合 + STAGE_CACHE=1`；备选 `muon-balanced`（A6） | `0.580`（`ga=4`） / `0.388 img/s` | `45.9–50.3 GiB`；FP32 主权重有效 ΔW RMS 为 BF16 Muon 的 `5.26×`（见 [moss_full_ft_validation.md](moss_full_ft_validation.md)） |
| **Z-Image** (`6.15B`) | `muon_adamw + full`（**`lr=2e-6`**）或 `bf16_adamw_sr` / `adafactor_fp32 + full` | `0.18–0.28` / `0.12 img/s` | `47.3–61.0 GiB`；**勿用 `lr=1e-5`**（`grad_norm` 飙至 `5.19e7`） |
| **Qwen Image 2.1** (`7.11B`) | `muon_adamw + full`（`lr=2e-6`, `cfg_dropout=0.0`） | `0.14–0.19` / `0.09 img/s` | `51.1 GiB`（`bf16_adamw_sr` 在真实变长桶易 OOM） |
| **Krea-2** (`12.82B`) | **`muon_adamw + --cpu_offload_optimizer --offload_mode state_only + attn_mode=auto(flash)`**（`full` 或 `every_other`） | `0.068` / `0.056–0.063 img/s` | **`59 GiB` cgroup 下唯一可行配方**（Host `25.12 / 49.00 GiB`）；`replica` / `bf16_adamw_sr` 由预检 fail-closed 拦截 |

---

## 4. 一键脚本与自定义训练入口

BW3000 启动脚本位于 `scripts/hygon_bw/`，按用途分为两类（完整参数对照、脚本行为差异与手动覆写方法见 [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)）：

- **五族 LoRA 与 MOSS 全参一键启动器**：
  - **Anima / MOSS LoRA**：`scripts/hygon_bw/run_anima_bw_opt.sh`、`scripts/hygon_bw/run_moss_bw_opt.sh`（共享环境档 `scripts/hygon_bw/hygon_bw_env.sh`，支持 `EXTRA_ARGS` 与 CLI 透传；注意 `anima-gckpt` 建议手动追加 `CACHE_WT=0`）
  - **Krea-2 / Z-Image / Qwen 2.1 LoRA**：`scripts/hygon_bw/run_krea2_bw_opt.sh`、`scripts/hygon_bw/run_z_image_bw_opt.sh`、`scripts/hygon_bw/run_qwen21_bw_opt.sh`（已升级内置 ROI-3/ROI-4 最优默认参数：`krea2` `int8` 默认 `JETFIRE_SCOPE=all` + `CACHE_WT=0`、`qwen21` `int8`/`bf16-fuse` 默认 `DIT_TRITON_FUSION=norm,act,rope` 并自动检测 `/tmp/py_qwen21`、`z_image` 显式启用 `DRAGON_HIP_FA2_CUSTOMOP=1` 与 `ANIMA_EXPANDABLE_SEGMENTS=0`；均支持全路径环境变量覆写与 CLI 透传，默认保守 `GCKPT=1`，64 GiB 高吞吐可设 `GCKPT=0` 或透传 `--selective_checkpoint every_other`）
  - **MOSS Full-FT**：`scripts/hygon_bw/run_moss_full_ft_opt.sh`（封装 `scripts/moss_image/train_full_ft.py`，支持 `MODE=safe|muon-balanced|muon-fast`、`STAGE_CACHE=1`、`EXTRA_ARGS` 与 CLI 透传）
- **其余四族全量微调入口**：`scripts/hygon_bw/` 当前仅封装了 MOSS 全参脚本；Anima、Z-Image、Qwen Image 2.1、Krea-2 全量微调请按 §3.2 配方直接调用 `scripts/{anima,z_image,qwen_image_2_1,krea2}/train_full_ft.py`（完整参数对照见 [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)）。

---

## 5. 高频排障直达（Top 6）

遇到异常先按表一行定位，完整根因与修复记录见 [pitfalls.md](pitfalls.md)：

| 常见症状 | 一行定位与处理 |
| --- | --- |
| 容器进程 `RC: 137` 被杀，但 `free -h` 显示数百 GiB | 容器 `/sys/fs/cgroup/memory.max` 仅 `59.0 GiB`；`krea2` 全参改 `--offload_mode state_only` |
| `No matching libraries found for flash_attn_2_cuda*.so` | DTK SDPA 标志虚高；确认路径包裹 `sdpa_backend_context("torch")` 或改走本仓 `attention_dispatch` |
| Triton 编译报 `getelementptr inbounds nuw` (`SIGSEGV 139`) 或 `__nv_tanhf` | 锁定 `triton 3.3.0`（禁 `3.5.1`），数学函数切换 `triton.language.extra.hip.libdevice` |
| `ImportError: AutoencoderKLQwenImage21` 或 `Flash varlen does not support dtype=torch.float32` | 挂 `PYTHONPATH=/tmp/py_qwen21`（`diffusers 0.41.0.dev0`），并确认 `_bw_output_dtype(x)` 修复在位 |
| `krea2` `every_other` 显存未降，或 `krea2 scope=all WT=1` 变长桶 OOM | 确认 `bootstrap.py` `selective_mode != "off"` 修复在位；变长桶改 `CACHE_WT=0` |
| Full-FT 导出卡死十余分钟或 NFS 回读超 40 分钟 | 确认 GPU post-cast `isfinite` 与默认 header-only `verify=True` 修复；缓存开 `STAGE_CACHE=1` |

---

## 6. 核心专题文档导航

`docs/hygon_bw/` 现收敛为 1 篇专项引导 + 8 篇零重叠核心专题：

| 文档 | 职责与适用读者 |
| --- | --- |
| [environment.md](environment.md) | 黄金软件栈锁定、`constraints-dtk.txt`、双镜像 `flash-attn` 口径、五族模型目录约定、剖析工具与容器 cgroup / 存储分层 |
| [pitfalls.md](pitfalls.md) | 全阶段踩坑与排障手册（`cap=(9,3)`、SDPA、Triton 3.3、cgroup 59 GiB、Qwen/Z-Image/Krea-2/MOSS/Anima 专项坑与护栏） |
| [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md) | 五模型族 `16–64 GiB`（8 GiB 步进）`1MP` / `1.5MP` LoRA & Full-FT Pareto 总表（161 实测点、动态激活斜率与估算 MFU） |
| [wave3_theory_gfx936.md](wave3_theory_gfx936.md) | Wave 3 理论拟合与精度对照（52 臂：`512²–1536²` 缩放 `R²_M=1.0000`、`r=16` U 型悬崖、五族同种子 BF16 vs INT8 对照与 Anima RNG 追踪） |
| [three_family_bw_validation.md](three_family_bw_validation.md) | 五族真卡验收总账（新三族 P0/P1/P2/P4、`5×2` 视觉矩阵、`luke_moss_bw_1000`、ROI-3/ROI-4 Kineto 与五族 `gckpt`/`every_other` 复测） |
| [moss_full_ft_validation.md](moss_full_ft_validation.md) | MOSS-Image 5.08B 全量微调实测（`A0..A8` 消融、FP32 主权重 `5.26×` ΔW RMS 证据、100 步 A8 闭环与 NFS I/O 剖析） |
| [native_int8_gfx936.md](native_int8_gfx936.md) | `gfx936` 原生 Matrix Core / `rocBLAS` Rowwise INT8 实验与 Wave 1–4 HIP 融合算子单层消融及千步 A/B 总结 |
| [gfx936_dev_manual.md](gfx936_dev_manual.md) | 面向内核开发者的 `gfx936` ISA 指令规范（`du_mma.hpp`）、硅片屋顶线、10 条编码铁律、淘汰路线、核验收清单及 `bench/hygon_bw/` 算子与单块微基准目录索引 |
| [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md) | 全部 7 个 BW3000 启动器（五族 LoRA 与 MOSS 全参）的最优默认参数、环境变量覆写、CLI 透传与手动覆盖指南 |

---

## 7. 关键实证 Run ID 轻量索引

下表仅记录经日志与 JSON 核实的逻辑 Run ID 与仓内落档去向（不暴露宿主本机路径；重复备份副本已去重合并）。**存储边界说明**：表中逻辑 Run ID 对应的原始 `.jsonl`（如 `all_pareto_rich.jsonl`、`summary.jsonl`）、逐 step 训练日志与对比样图均归档于仓外独立实验备份存储，仓库内仅保留结构化定量结论表，无需在仓内检索原始 `.jsonl`/日志文件路径。

| Run ID | 分类 / 模型族 | 核心配方与规模 | 关键实测真值 | 仓内落档去向 |
| :--- | :--- | :--- | :--- | :--- |
| `kayou_anima_1000_ab` | `LoRA / Anima` | `kayou_42` 1000 步 BF16 vs INT8 A/B（`bs=2`） | BF16 `0.78 s`（`loss=0.221`）vs INT8 `0.69–0.72 s`（`loss=0.171`, `f16=196`）；`eval_fixed` `p2 PSNR=23.81 dB / corr=0.9447` | [native_int8_gfx936.md](native_int8_gfx936.md)、[wave3_theory_gfx936.md](wave3_theory_gfx936.md) |
| `20261231_kayou_moss_1000_ab` | `LoRA / MOSS-Image` | `kayou_42` 1000 步 BF16 vs INT8 A/B + `gpu_guard` | BF16 `0.78–0.79 s`（`loss=0.521`）vs INT8 `0.66–0.68 s`（`1.43 it/s`, `24.2/27.9 GiB`, `loss=0.522`）；`LIVE_GPU_GUARD_PASS=True`；`p2 PSNR=22.40 dB / corr=0.9226` | [native_int8_gfx936.md](native_int8_gfx936.md) |
| `20270101_luke_moss_bw_1000` | `LoRA / MOSS-Image` | `luke_61` INT8 `speed` 1000 步 + 50 步官方出图 | `12m32s`（尾段 `0.68 s/step`），`25.0/26.7 GiB`，`loss=0.306`；`p1 s1000 PSNR=18.20 dB`、`p2 PSNR=12.31 dB` | [three_family_bw_validation.md](three_family_bw_validation.md) |
| `20261231_moss_full_ft_a8_kayou` | `Full-FT / MOSS-Image` | `kayou_42` A8（`adafactor_fp32`, `ga=4`, `STAGE_CACHE=1`）100 步 + `2×5` 冷启 | `26m21s`，峰值 `50.33 GiB`，均 HCU `88.8%`，2 次 `10.16 GB` 原子导出零卡死；`p1 PSNR=24.66 dB / corr=0.9397` | [moss_full_ft_validation.md](moss_full_ft_validation.md) |
| `20270101_{anima,z_image,qwen21}_full_ft_smoke`、`20270101_krea2_full_ft_retest`、`20270101_z_image_ft50_eval` | `Full-FT / 四族` | 四族 `0→5→10`（Krea-2 `0→3→5 state_only`）+ `--resume` + 冷启出图 | 4/4 全绿；Krea-2 Host `25.12/49.00 GiB`、`PSNR=32.42 dB / corr=0.9965`；Z-Image `lr=2e-6` 50 步稳定且 GPU-TE 冷启 `111–127s` | [three_family_bw_validation.md](three_family_bw_validation.md) |
| `20270101_{krea2,z_image,qwen21}_lora_eval` | `LoRA / 新三族` | 200 步真实训练 + 同种子冷启（补齐五族 `5×2` 视觉矩阵） | 10/10 格全 `finite=true`；Krea-2 `PSNR=15.99 dB`、Qwen 2.1 `13.85 dB`、Z-Image `11.54 dB` | [three_family_bw_validation.md](three_family_bw_validation.md) |
| `20270101_roi3_opt`、`20270101_roi4_opt`、`20270101_krea2_scope_all` | `Opt / 新三族` | Krea-2 TE `meta+assign` & `scope=all`、Z-Image FA2、Qwen 2.1 融合、Kineto | Krea-2 TE `12.88×`（`21.74 s`, `bitwise_equal=true`）且 `scope=all` `1.40 s`；Z-Image `4.01×`（`0.72 s`）；Qwen 2.1 `0.80 s`（`Copy_Elem -69.2%`） | [three_family_bw_validation.md](three_family_bw_validation.md) |
| `20270101_gckpt_matrix`、`20270101_krea2_every_other_fix` | `Opt / 五族` | 五族 `gckpt=1` / `every_other` 11 臂 + Bug #1 修复复测 | 确立 `gckpt=1` 下 `CACHE_WT=0` 铁律；Krea-2 `every_other` 降至 `1.86 s / 30.4 GiB`（`-15.3 GiB`） | [three_family_bw_validation.md](three_family_bw_validation.md) |
| `20270101_pareto_merged` | `Pareto / 五族` | `16–64 GiB`（8 GiB 步进）`1MP` / `1.5MP` LoRA + Full-FT（161 唯一实测点） | 113 有效点 + 39 OOM + 7 预检拒绝 + 2 Bug #2 对照；含五族动态激活斜率与估算 MFU | [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md) |
| `20270101_pareto_wave3`、`20270101_wave3_followup` | `Theory / 五族` | 52 臂（`512²–1536²`、`r=8..64`、同种子 BF16 vs INT8 + Anima RNG 追踪） | `R²_M=1.0000`；`r=16` U 型低谷；Anima 同张量前向 `Δloss=+0.000215, cos=0.999889` | [wave3_theory_gfx936.md](wave3_theory_gfx936.md) |

---

## 8. 历史归档入口

早期首轮 BF16 验收报告、已封存的 FA2 反向自研原型及五族前置静态审计等 10 篇阶段材料已完成核心结论吸收并整体迁入历史归档，不再作为当前操作说明：

- 海光 BW3000 历史归档目录：[_archive/docs/hygon_bw/README.md](../../_archive/docs/hygon_bw/README.md)
- 全仓历史归档总索引：[docs/archive-index.md](../archive-index.md)
