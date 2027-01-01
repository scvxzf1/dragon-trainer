# Jetfire 双架构（TU102 SM75 + GA102 SM86）迭代总报告（至 W20b）

状态：W19（`1b1eac87`）+ W20b 已合入 `dev`。历史各轮保留原测量条件和结果。

## 当前生产摘要（2027-01-01，W20b）

- **生产配置** [代码事实] `library/quantization/csrc/jetfire_cuda_host.cpp` 的 `kSmemSm75=32768`（32 KiB），SM75 生产符号数 **40**（新增 `jf_lora_up_add_fp16`），`U3` 12/12 变体已升级至 **`Biased=6`**（`128 regs / 32768 B SMEM / 0 stack / 0 spill / -768` 条静态指令）。`library/quantization/jetfire_fused_wiring.py` 默认 `JETFIRE_SM75_FUSED_LORA_MAX_K=8192`。MOSS 的 SM75 FP16 FA2 前反向均默认启用（`DRAGON_SM75_FA2_FWD=1` 默认 `variant=3` `64x64_pref_4w`、`DRAGON_SM75_FA2_BWD=1` `v4_64x64_pref_8w` + `ds_gain=32`），`retain_attention` 支持跳过冻结 `gate_f` 下多余的 `ffn_down` U3 / 末端 residual 重算，且关闭 T-LoRA 时跳过全 1 `_timestep_mask` 乘法；`P1-1`（按块批量 LoRA cast）、`P1-2`（`DRAGON_FUSED_GRAD_ADD=1` QKV 6 路融合）、`P1-3`（`DRAGON_FUSED_FFN_DX=1` `split_grad=True` 融进 SiTU/Norm2 反向）均已上线。
- **整步倍率（§13）** T10、MOSS 42 层、8 步短训的 W20b 默认组稳态为 **`4.05–4.18 s/it`**，中位数 **`4.16 s/it`**（8 步总耗时 `36 s`，第 4 步 `nsys` launch 数降至 **`4,615`**）。相对 Native FP16（`7.79 s/it`）为 **`1.87×`（`-46.6%`）**，相对旧 Bug（`10.20 s/it`）为 **`2.45×`（`-59.2%`）**。
- **历史口径说明（W18 §12）**：原 §12 标题的 **1.93×** 仅指 T10 第 4 步 42 层注意力反向累计核耗时之比（W16 CUTLASS `2.029 s` → W18 FA2 `1.050 s`）；W18 整步相对 FP16 为 `1.61×`（`7.79 / 4.84`），相对旧 Bug 为 `2.11×`（`10.20 / 4.84`）。

## 1. Wave 1–7 结论摘要

历史状态：双卡真机验收完成（主干集成 `95004433`，未合入脏 `dev`）。

本报告汇总围绕 `dragon-trainer` Jetfire Block INT8 CUDA 内核开展的 Wave 1–7 连续迭代与双卡真机验收结果。所有开发与集成均在独立分支链（`codex/sm75-wave1-integration` → … → `codex/sm75-wave7-integration`）完成，主仓未提交改动保持完全未触碰。

五个战略方向均已完成可复现交付：

| 方向 | 核心成果与状态 |
| --- | --- |
| 继续深入优化 | **TU102 (SM75)** 晋升 `T` 至生产 `FnId 8–15` 并下调 `kSmemSm75=16384`（解锁 64 KiB L1），MOSS/Krea/Anima 7/7 形状全胜 cuBLAS FP16（峰值 **68.86 TOPS**，Krea `576×6144×16384` **1.64×**）；独立实现并真机验证 `U3` 融合 LoRA `R=16/32/64`（相对 `F_lora` **1.15×–1.66×**）。**GA102 (SM86)** 真机证伪 magic-bias 与 `-O1`（`-O3 mb0` **120.42 TOPS** 7/7 完胜）；独立验证 `bm64_n128_2stage`（3 CTA/SM，Krea GQA **157.83 TOPS**）、`lora_tail_bn64`（0 spill，**138.75 TOPS**）与 `s12_g8`（Anima **121.70 TOPS**）。**双卡共享 P0-A**：单层有界 `dX` INT8 转置缓存上线，Krea-2 8 分块 FFN 反向真机提速 **1.31×（T10）/ 1.36×（GA102）**。 |
| 快速构建专用算子 | `scripts/quantization/gen_jetfire_kernel.py` + `jetfire_kernel_specs.json`：声明式生成、SHA-256 持久缓存（4 核冷构建 `1465.63 ms` → 热命中 `6.72 ms`，**218×**）、SASS 静态门禁、SM86 默认 `-O3`（9 配方 × O1/O3）、C++17 manifest（含 `smem_bytes`、`regs`、`cta_per_sm`、`ptxas_opt`、`source_hash`）。 |
| 自动测试流程 | `scripts/quantization/run_jetfire_accept.py` + `tests/test_jetfire_accept_runner.py`：统一双架构离线 + 真机验收器（退出码 `0/2/3/4/5/6`、原子 JSON/MD 报告、PID 与温控门禁）；集成全量离线与新增 Wave 7 测试 **350+ passed**。 |
| 跨族跨形状兼容 | 五族（`anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image`，含 Diffusers Z/Qwen 真实定义）源码闭环：主干 N/K 100% 双向 128 对齐，加权 32 行量化补行浪费仅 **0.1119%**，而 128 行 tile 空槽达 **2.7185%**（Krea **5.3393%**），最大真实瓶颈是 Krea 8 分块 dX 重复转置（理论 **63.06 GiB/步**写入）。 |
| 自适应退化 | `library/quantization/jetfire_adaptive_policy.py` 已接入 `_jetfire_cuda_ops.py`、`jetfire_triton.py`、`jetfire_fused_wiring.py`：按 `(device_idx, cap)` 隔离熔断（3 次失败 / 30s 冷却）、`512×` 补齐绕过、有界遥测快照与非有限值 fail-closed 保护。 |

## 2. 硬件与可比性边界

- **GPU 0**：`Tesla T10`（CC 7.5，56 SMs，16384 MiB，4 MiB L2，96 KiB 统一 L1/SMEM 池，150 W TDP，桌面合成器 `kwin_wayland` 占 ~8 MiB / 0% util）。
- **GPU 1**：`NVIDIA Graphics Device`（GA102，CC 8.6，82 SMs，20480 MiB，5 MiB L2，350 W TDP）。本轮用户授权竞争资源，GA102 部分测速窗口与空闲/渲染态 `blender`（`2716–3428 MiB`）并发，所有吞吐数据均在同一配对 AB/BA 窗口内对比并如实记录并发 `util`。
- **软件栈**：Python 3.13.18，PyTorch `2.12.0+cu130`，Triton `3.7.0`，CUDA `12.8.93`。
- **温控注记**：Wave 6 T10 对决维持 `36–58°C`（`1440–1515 MHz`），较 Wave 5（`58°C / 1425 MHz`）更凉爽，绝对 TOPS 上升同时包含频率与内核优化贡献；但同窗口配对相对 cuBLAS FP16 胜率（`+4.7% ~ +63.8%`）不受跨轮温差影响。

## 3. 分阶段演进链（隔离分支，未触碰脏 `dev`）

| 分支 | 提交 | 主要内容 |
| --- | --- | --- |
| `codex/sm75-wave1-integration` | `68b7d4d3` | `jetfire_arch_traits.cuh`、`jetfire_sm75_gemm.cuh`、CUBIN 审计与离线测试 |
| `codex/sm75-wave2-integration` | `bc3ecc2e` | 双架构 `compute_75/80` cubin 分派、SM75 精确 25 符号、基线量化 P0 NaN 修复 |
| `codex/sm75-wave3-integration` | `1657fadd` | `FusedQuantStats` P0、Triton E8M0 `255` NaN 修复、双卡 `_LOADED_CAPS`、SiTU-GLU 回退、T10 验收基线 |
| `codex/sm75-wave4-integration` | `bc6886d3` | Magic-bias `0x4b400000` 突破、`STG.E.128` 写回合并、温控安全基准 |
| `codex/sm75-wave5-integration` | `49ba5230` | Magic 比例扫参、50% 融合 LoRA（`Q`）、G12/G16（`R/S`）、`__ldg` 提前装载（`T`） |
| `codex/sm75-wave6-integration` | `0a21f1ba` | `T` 晋升生产 `FnId 8–15` + `kSmemSm75=16384`、`U1–U4`、SM86 magic-bias 实验、代码生成流水线、统一验收器、五族审计、自适应策略 |
| `codex/sm75-wave7-integration` | `95004433` | P0-A `dX` 转置缓存（384 MiB LRU）、`jetfire_sm75_lora.cuh`（`U3` R16–64）、三大运行入口策略接线、SM86 `O3` 生成器、SM86 `BM64/G8/LoRA` 尾波核 |

## 4. 真机核心实测数据

### 4.1 Tesla T10 (SM75, 56 SMs) Wave 6 七形状对决（`kSmemSm75=16384`，`36–58°C`，IQR `0.08%–0.99%`）

表中耗时单位为 ms，括号内首项为 TOPS。正百分比表示等工作量下相对 `F` 的吞吐增幅，即 `(F 耗时 / 候选耗时 − 1) × 100%`。`U3` 倍率以 `F_lora` 为基准。

| 形状（模型族） | `F` (cuBLAS FP16) | `P` (晋升 `FnId 8`) | `T` | `U2` (75% magic) | `F_lora` | `Q` | `U3` (`T`+LoRA16) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4608×3072×3072` (MOSS) | 1.411 ms (61.6) | **1.294 (67.19, +9.0%)** | 1.304 (66.7) | 1.305 (66.6) | 2.011 (43.3) | 1.383 (62.9) | **1.316 (66.10, 1.53×)** |
| `4608×3072×8192` (MOSS) | 3.564 ms (65.1) | 3.406 (68.09) | **3.368 (68.86, +5.8%)** | 3.407 (68.1) | 4.145 (56.0) | 3.526 (65.8) | **3.432 (67.58, 1.21×)** |
| `4608×16384×3072` (MOSS) | 7.175 ms (64.7) | 6.888 (67.34) | 6.914 (67.1) | **6.856 (67.66, +4.7%)** | 10.271 (45.2) | 7.283 (63.7) | **7.013 (66.14, 1.46×)** |
| `4573×16384×3072` (crop) | 7.200 ms (63.9) | **6.874 (66.97, +4.7%)** | 6.920 (66.5) | 6.877 (66.9) | 10.248 (44.9) | 7.307 (63.0) | **7.007 (65.69, 1.46×)** |
| `576×6144×16384` (Krea 8-chunk) | 3.500 ms (33.1) | 2.152 (53.90) | 2.215 (52.4) | **2.137 (54.26, 1.64×)** | 3.703 (31.3) | 2.258 (51.4) | **2.189 (52.98, 1.69×)** |
| `576×16384×6144` (Krea 8-chunk) | 2.233 ms (51.9) | 1.963 (59.09) | **1.952 (59.42, +14.4%)** | 1.961 (59.1) | 2.654 (43.7) | 2.067 (56.1) | **1.961 (59.14, 1.35×)** |
| `4032×8192×2048` (Anima FFN) | 2.123 ms (63.7) | 2.023 (66.88) | 2.016 (67.12) | **2.015 (67.15, +5.4%)** | 3.451 (39.2) | 2.140 (63.2) | **2.104 (64.30, 1.64×)** |

数值验证：非 LoRA 5 核 35/35 组 `rel_l2 = 0.0`；生产 `FnId 8–15 × {bias=0,1}` 16/16 + BF16 promote + 5/5 非对齐 padding 形状全通过（`e8_e8` 与 padding 全 `0.00e+00`）；P0 溢出矩阵 **24/24 passed**（`68.31s`）。

### 4.2 Tesla T10 `U3` 融合 LoRA `R=16/32/64`（独立头文件 `jetfire_sm75_lora.cuh`）

`9/9` matched-bias 数值验证全过（`rel_l2 = 0.00e+00 .. 1.50e-05`），全部 `2 CTA/SM / 128 regs / 16 KiB SMEM / 0 spill`。相对 `F_lora`（cuBLAS FP16 + LoRA）加速比：

- `4608×3072×3072`：`R16 = 1.54× (61.1 TOPS)`，`R32 = 1.45× (58.9)`，`R64 = 1.41× (57.5)`
- `4608×3072×8192`：`R16 = 1.21× (61.9)`，`R32 = 1.18× (60.3)`，`R64 = 1.15× (59.8)`
- `4608×16384×3072`：`R16 = 1.48× (62.0)`，`R32 = 1.45× (60.2)`，`R64 = 1.40× (58.9)`
- `576×6144×16384`：`R16 = 1.60× (51.2)`，`R32 = 1.57× (50.4)`，`R64 = 1.58× (50.3)`
- `4032×8192×2048`：`R16 = 1.66× (61.7)`，`R32 = 1.61× (59.9)`，`R64 = 1.55× (57.7)`

### 4.3 GA102 (SM86, 82 SMs) 微架构分叉实证

1. **Magic-bias 与 `-O1` 证伪（22/22 数值全过，7 形状 154/154 与生产核逐位一致）**：
   - `-O3 mb0`（`120.42 TOPS`）7/7 完胜 `mb25/50/75/100`（`110.2–112.6 TOPS`，回退 `-6.2% ~ -8.2%`）；
   - `-O3` 完胜 `-O1`（`120.42` vs `112.52 TOPS`，`+7.0%`）；
   - 机理：Turing 受 `16 I2F/cycle/SM` XU 管线限制，magic-bias 收益高达 `+24%–30%`；Ampere 已解除该瓶颈，magic-bias 反而增加 `IMAD.MOV`/`FADD` 与寄存器生命周期压力。
2. **SM86 尾波 / 布局候选（42/42 `exact=True` 位级一致，256 threads）**：
   - `jf_sm86_bm64_n128_2stage`（实锤 **3 CTAs/SM**）在 Krea GQA `1152/1216×1536×6144` 达 **`153.23 / 157.83 TOPS`**（较生产 `e8_s12` **`+5.4% / +4.7%`**）；在已有 240 CTA 的 `576/608×6144×16384` 则劣于 BM128（`96.7` vs `137.6 TOPS`）。
   - `jf_sm86_lora_tail_bn64`（0 B stack / 0 spill）在 `1216×1536×6144` 达 **`138.75 TOPS`**（`+4.7%`）。
   - `jf_sm86_s12_g8` 在 Anima `4032×8192×2048` 达 **`121.70 TOPS`**（`+6.6%`），在 `576×16384×6144` 达 **`130.52 TOPS`**（`+1.1%`）。

### 4.4 P0-A：Krea-2 8 分块 FFN `dX` 转置缓存双卡真机 A/B

单层 3 个 FFN 权重（`E8M0`，`bytes_live = 302,284,800 B` = `288.28 MiB`，`hits = 21 / misses = 3 / bypasses = 0 / evictions = 0`，`bytes_saved_est = 2,115,993,600 B` ≈ `1.97 GiB/层`）：

| 设备 | `cache=0` 中位数 | `cache=1` 中位数 | 单层节省 | 加速比 | 28 层估算节省 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tesla T10 (SM75, FP16) | 79.84 ms | **61.00 ms** | −18.84 ms (−23.6%) | **1.31×** | ~527 ms/步 |
| GA102 (SM86, BF16) | 45.89 ms | **33.75 ms** | −12.14 ms (−26.5%) | **1.36×** | ~340 ms/步 |

## 5. 五族对齐与关键瓶颈表

样本口径：原生桶 `4032/4200` 等权、`B=1`、`L=512`、Krea 默认 8 分块 MLP（含本地 Diffusers Z-Image/Qwen 2.1 定义复核）。

| 模型族 | H / F | 主干 N/K 双向 128 对齐 | 32 行量化补行浪费 | 128 行 tile 空槽 | 占五族 FLOPs | 默认 LoRA r/α |
| --- | --- | :---: | ---: | ---: | ---: | :---: |
| `anima` | 2048 / 8192 | 100% | 0.2881% | 1.0485% | 4.76% | 32 / 32 |
| `krea2_raw` | 6144 / 16384 | 100% | 0.0000% | **5.3393%** | **40.16%** | 16 / 8 |
| `z_image` | 3840 / 10240 | 100% | 0.0000% | 0.6849% | 17.18% | 16 / 16 |
| `qwen_image_2_1` | 4096 / 12288 | 100% | 0.2586% | 0.9418% | 22.53% | 16 / 16 |
| `moss_image` | 3072 / 8192 | 100% | 0.2586% | 0.9418% | 15.36% | 32 / 32 |
| **五族加权合计** | — | **100%** | **0.1119%** | **2.7185%** | **100%** | — |

## 6. 已接线 vs 独立头文件 / 待后续项（诚实边界）

- **已接入主干运行路径（`95004433`）并双卡真机通过**：
  - SM75 `FnId 8–15`（`T` 配方）+ `kSmemSm75=16384`；
  - `jetfire_transpose_cache.cuh`（`dX` 384 MiB LRU 缓存，含 `_source_files()` 摘要登记）；
  - `jetfire_adaptive_policy.py` 三大入口接线；
  - `run_jetfire_accept.py`、`gen_jetfire_kernel.py`（SM75 4 精选 + SM86 9 配方默认 `O3`）；
  - T10 `24/24` P0 矩阵 + GA102 `39/39` `test_jetfire_cuda_ext.py` 回归全过。
- **已真机验证、位于独立头文件（尚未接入 `jetfire_cuda_host.cpp` 生产分派）**：
  - `library/quantization/csrc/jetfire_sm75_lora.cuh`（`U3` 12 生产入口 `R=16/32/64`）；
  - `library/quantization/csrc/jetfire_sm86_tail_exp.cuh`（`bm64_n128_2stage`、`lora_tail_bn64`、`s12_g8`）。
- **未验证项**：
  - 在完全无 `blender` 并发干扰的独占 GA102 窗口复测 `s12_g8` vs `s12_g12` 与 Qwen `4712×4096×12288` **真实末波拆分**（仅拆最后 36 CTA，而非全网格）；
  - 完整多步真实扩散模型 LoRA 训练（含梯度检查点、优化器、loss 曲线与峰值显存）的端到端验收；
  - 主仓脏 `dev` 未合并，待用户审核后自行合入。

## 7. 2026-12-31 · Wave 11 补充实测（基于 `dev @ 08cc9148`）：P0-1A 核内融合 `dX` 转置证伪与 P1-2B 洁净 `11/11` 尾波复测

状态：GA102（SM86，82 SM，`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，仅桌面合成器 `kwin_wayland` 9 MiB、无 `blender` 争卡）真机实测完成。

### 7.1 P0-1A：SM86 核内融合 `PRMT` 转置（两代原型均正式证伪，No-Go）

背景：在现役 `08cc9148` 单 stream 串行路径下，GA102 实测 `jf_tr_64x64_u8` 耗时在 MOSS 上占 `dX` GEMM `6.6%–6.9%`（`30.5 / 153.5 / 81.7 µs`），Krea 单次占 `44.6%–54.2%`（`326.0 / 392.3 µs`）。本实验构建两代独立零生产侵入原型直接消费未转置 `W[K,N]`（复用 `4×4` byte `PRMT` 转置），并与现役串行 `jf_tr_64x64_u8 + jf_aligned_{fp,e8}_s12` 同台 A/B（8 次预热 + 8 轮随机 AB/BA 窗口，`24.0–43.0°C`，IQR `0.01%–0.33%`）：

- **离线审计与数值**：8/8 变体全部 **`128 regs / 0 stack / 0 spill / 2 CTA/SM`**，**`48/48 bitwise_equal=True`**，**`E8M0 255=NaN` 探针全过**，无 `ldmatrix.trans`。
- **静态 SASS 对比**：
  - R1 `jf_sm86_dx_fused_fp_s12_k64_3st`（`LDG+SHFL+PRMT+STS+LDSM`）：`SHFL.BFLY=32 | PRMT=32 | IMMA.16832=32 | LDG.E.128=4 | LDGSTS=4 | LDSM=12 | LDS=7`
  - R2 `jf_sm86_dx_fused_fp_cpasync_k64_3st`（`cp.async` raw B + `0 SHFL` + `PRMT` 直喂 MMA，K32 折叠循环）：`SHFL.BFLY=0 | PRMT=48 | IMMA.16832=16 | LDG.E.128=0 | LDGSTS=8 | LDSM=2 | LDS=74`

本表以现役串行耗时为基准。正百分比表示耗时增加，倍率为串行耗时除以原型耗时。

| 形状 `(M×N×K)` | 现役串行 (`tr_64x64 + aligned`) | R1 (`LDG+SHFL+PRMT`) | R2 (`cp.async+0 SHFL+PRMT直喂`) |
| --- | ---: | ---: | ---: |
| `4160×3072×3072` (MOSS Attn) | **`446.04 µs` (1.000×)** | `611.04 µs` (`0.730×`, +37.0%) | `784.78 µs` (`0.569×`, +75.6%) |
| `4160×3072×16384` (MOSS Up) | **`2308.14 µs` (1.000×)** | `3187.96 µs` (`0.724×`, +38.1%) | `4107.11 µs` (`0.562×`, +78.0%) |
| `4160×8192×3072` (MOSS Down) | **`1161.63 µs` (1.000×)** | `1571.55 µs` (`0.739×`, +35.3%) | `2012.03 µs` (`0.577×`, +73.2%) |
| `4180×8192×3072` (unaligned M) | **`1166.10 µs` (1.000×)** | `1572.51 µs` (`0.742×`, +34.9%) | `2012.16 µs` (`0.580×`, +72.5%) |
| `4200×2048×8192` (Anima Down) | **`817.38 µs` (1.000×)** | `1140.64 µs` (`0.717×`, +39.6%) | `1451.89 µs` (`0.563×`, +77.5%) |
| `576×6144×16384` (Krea Up) | **`1002.07 µs` (1.000×)** | `1061.46 µs` (`0.944×`, +5.9%) | `1282.87 µs` (`0.780×`, +28.2%) |

- **证伪根因**：① 现役 `jf_tr_64x64_u8` 对 `W` 只转置 1 次，核内融合则由 `M/128` 个行 tile 重复转置；② `jf_aligned_fp_s12` 已接近 Tensor Core 饱和，R1 的 `SHFL+PRMT+STS` 打爆 MIO 管道（净增耗时约为 `jf_tr_64x64` 的 5×），R2 把转置从 CTA 级改成 warp 级导致 `LDS=74/K32` 进一步挤爆 LSU/MIO。
- **裁定**：SM86 核内融合 `dX` 转置路线正式关停（实验工作树 `.worktrees/w11-p0-dx-fused-transpose` 已清理，原始 JSON 留存于会话 artifact `ga102_w11_dx_fused/results{,_r2}.json`），改走双 CUDA stream 异步预转置（P0-1B）。

### 7.2 P1-2B：GA102 `11/11` 洁净尾波复测（`24–47°C`，`20/20 exact=True`）

使用 `bench/jetfire_sm86_tail_bench.py --shapes-preset all --tail-mode both --promotion-report` 完成全量 11 形状复测（原始数据：`ga102_w11_tail_clean/w11_ga102_clean_11_11.json`）：

- **实锤可晋升（严格限定窄波 `grid_128 < 2×SM = 164`）**：
  - `512×1024×4096` (`32`)：`jf_sm86_bm64_n128_2stage` **`1.467×`**、`jf_sm86_lora_tail_bn64` **`1.534×`**（+bias **`1.501×`**）；
  - `1152×1536×6144` (`108`)：`jf_sm86_bm64_n128_2stage` **`1.051×`**、`jf_sm86_lora_tail_bn64` **`1.060×`**（+bias **`1.089×`**）；
  - `1216×1536×6144` (`120`)：`jf_sm86_bm64_n128_2stage` **`1.043×`**、`jf_sm86_lora_tail_bn64` **`1.067×`**（+bias **`1.099×`**）；
  - Qwen 真尾波分片 `jf_sm86_lora_tail_bn64_split`：`4712×4096×12288` **`1.0072×`**（+bias **`1.0122×`**）、`4544×4096×12288` **`1.0072×`**（+bias **`1.0107×`**），IQR `0.21%–0.32%`，零倒退。
- **洁净状态下明确证伪（不晋升）**：`s12_g8`（`0.9997×–1.0031×`）、`s12_g16`（`0.9951×–1.0014×`）、`s12_2stage`（`0.8883×–0.9767×`）、`lora_2stage`（`0.9641×–1.0062×`）；满波形状（`grid_128 >= 164`）上窄波核全线倒退（`0.472×–0.894×`）。

### 7.3 附：现役 `08cc9148` 通用 `SM80+` 核 vs 专项 `SM86` 核洁净对照（`25–35°C`，`1665 MHz`）

`13/13 bitwise_equal=True (rel_l2=0.0)`，原始数据：`ga102_gen_vs_aligned_20261231/results.json`。长序列通用 `jf_128_*`（`130–146 TOPS`）vs 专项 `jf_aligned_*_s12`（`171–197 TOPS`）差距 **`1.315×–1.440×`**（`-23.9% ~ -30.6%`）；短行 `M=544` 通用 `jf_64_*`（`88–96 TOPS`）vs `jf_aligned_*_s12`（`135–162 TOPS`）差距 **`1.428×–1.691×`**（`-30.0% ~ -40.9%`）。

### 7.4 P0-1B 与跨层常驻 `W^T` 裁定（仅技术沉淀，不动主线）

基于 `dev @ f115f038` 与 GA102 12 层实测（`ga102_w11_aux_stream/results_12layers.json`，`108/108 bitwise_equal=True`）：

- **双 CUDA stream 异步 `dX` 预转置**（`jetfire_dx_prefetch.py`，默认关闭 opt-in）：在满波 GDDR 饱和的 GA102 上，辅流 `jf_tr_64x64_u8` 与主流 `jf_aligned_fp_s12` 直接争抢带宽与 SM 槽位，实测 MOSS `50.82 → 51.00 / 50.76 ms`（`0.996× / 1.001×`，隐藏率 `-5.7% / +1.5%`）、Anima `28.69 → 28.34 / 28.67 ms`（`1.012× / 1.001×`，隐藏率 `+16.7% / +0.9%`），净收益接近噪声。
- **跨层常驻 `W^T` 理论上限（`C` 臂）**：MOSS `1.070×`（`+7.0%` `dX`），Anima `1.079×`（`+7.9%` `dX`），折算整步训练收益仅约 **`1%–2%`**。按主干全量线性层打包 INT8 `W^T`（含 `+2 GiB` 余量）估算额外显存需求：Anima 2B `~1.4 GiB`（建议富余 `≥3.5 GiB`）、MOSS-Image `~4.4 GiB`（`≥6.5 GiB`）、Z-Image `~5.0 GiB`（`≥7.0 GiB`）、Qwen Image 2.1 `~9.4 GiB`（`≥11.5 GiB`）、Krea-2 13B `~11.8 GiB`（`≥14.0 GiB`，且 8-chunk 分块下现有 3 槽 LRU 命中率已达 `93%–97%`）。
- **最终裁定（2026-12-31）**：**收益不足，不动主线**。保持现役单份 `W` + 单层 `384 MiB / 3 槽` LRU 缓存为唯一默认路径；双流预转置与核内融合转置结论仅作技术沉淀留痕。

*注：本节 7.1–7.3 已随 `f115f038` 提交推送至 `origin/dev`；7.4 随 Wave 12 一并归档推送。*

## 8. Wave 12（`codex/w12-integration @ 71e333de`）：SM75 融合非线性止血修复、MOSS `mem_efficient` 与 `v2` 稳态证伪

基于 Tesla T10（SM75，56 SMs，FP16，`checkpoint=True`）定位并修复用户截图中的 **「INT8 + 融合 + SR 比 FP16 慢 +29.0%，纯 INT8 与 FP16 持平」** 异常；全量 4 文件离线测试 **`269 passed in 96.69s`**，`ruff`、`git diff --check` 与 `vendor-sync --check` 全绿。

### 8.1 根因与修复要点（`71e333de`）

- **`+29.0%` 严重回退根因**：`jetfire_cuda_host.cpp` 中 11 个融合非线性 CUDA 核全部为 SM80+ BF16-only（SM75 `has_bf16_kernel() == false`），旧逻辑静默落入 C++ **未融合 FP32 ATen 回退**（`FP16 → FP32 → ATen → FP16 → copy_ → 独立 jf_quantize_internal`）。
- **止血修复**：`library/quantization/jetfire_fused_nonlinear.py` 新增 `_cuda_fused_nonlinear_ext()` 门禁，仅 `bfloat16 + cap >= (8,0)` 调用原生 CUDA 融合核；SM75/FP16 直路由至**现役 Triton 融合核**并打印单设备单次告警；`library/training/compat/quant_checks.py` 增加非阻塞提示。
- **MOSS `mem_efficient` 端到端接线**：`networks/attention_dispatch.py` 新增 `resolve_sm75_sdpa_mode()` 与失败诊断（默认分派不变），`library/models/moss_image/{dit,math}.py` 与 `library/models/family_registry.py`（仅 MOSS 条目）打通 `mem_efficient` 全链路。

### 8.2 Tesla T10 真机 6 臂消融（`t10_w12_ablation/results.json`，`exit 0`）

| 形状（层数估算） | `A` (FP16) | `B` (INT8) | `C` (+SR) | **`D` (+SR+Triton FP16)** | `E` (+SR+旧 ATen FP32) | `F` (INT8+MATH) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MOSS `4608` (42L)** | 181.035 ms (7.603 s, 1761.4 MiB) | 180.103 ms (7.564 s, 1685.3 MiB) | 179.874 ms (7.555 s, 1685.3 MiB) | **154.703 ms (6.498 s, 1103.8 MiB)** | 233.423 ms (9.804 s, 3482.7 MiB) | 426.253 ms (17.903 s, 8626.3 MiB) |
| **Anima `4200` (28L)** | 97.276 ms (2.724 s, 801.4 MiB) | 97.786 ms (2.738 s, 774.8 MiB) | 103.107 ms (2.887 s, 774.8 MiB) | **96.226 ms (2.694 s, 774.8 MiB)** | 119.050 ms (3.333 s, 1168.6 MiB) | 243.556 ms (6.820 s, 4672.2 MiB) |

- **关键对比**：MOSS `E vs A` **`+28.9%`**（与截图 `+29.0%` 吻合至 `0.1%`）；修复后 `D vs E` **`-33.7%`（`1.51×`）**、显存 **`-68.3%`**；`D vs A` **`-14.5%`**、显存 **`-37.3%`**。Anima `E vs A` `+22.4%`，`D vs A` `-1.1%`（`C` 存在单次毛刺，fwd `29.38` vs `25.29 ms`，bwd 持平 `72.66` vs `72.46 ms`）。
- **独立算子（Triton FP16 vs 旧 ATen FP32）**：MOSS `situ_glu` `44.934 → 2.057 ms`（**`21.8×`**，显存 `-84.5%`）；MOSS `norm_mod` `9.148 → 1.065 ms`（**`8.6×`**，`-78.2%`）；Anima `gelu` `5.646 → 1.376 ms`（**`4.1×`**，`-62.2%`）；Anima `norm_mod` `4.713 → 1.188 ms`（**`4.0×`**，`-72.3%`）。
- **SDPA 探针（T10 FP16 `head_dim=128`）**：MOSS `4608` `MATH 208.417 ms (8093.2 MiB)` vs `AUTO 51.895 ms` / `MEM_EFFICIENT 51.970 ms (291.1 MiB)`；Anima `4200` `MATH 115.562 ms (4503.4 MiB)` vs `AUTO 29.619 ms` / `MEM_EFFICIENT 29.640 ms (181.0 MiB)`。在检查点下 `MEM_EFFICIENT` 单独占块时约 58%，解释了纯 `B` 臂与 `A` 基本持平。

### 8.3 SM75 `v2` 内核实验（Slot 3，未合入 — 稳态复测证伪）

- 7 个实验核（`jetfire_sm75_v2_exp.cuh`）全部满足 `128 regs / 0 stack / 0 spill / 2 CTA/SM` 与 `84/84 bitwise_equal`，`mb100_*`/`k64_mb100` 将 `I2F` 从 `34` 压至 `0`。
- 初测（`t10_w12_v2/results.json`，`status=unstable`）受 150 W TDP 频率波动（`1065–1590 MHz`）干扰，`k64_mb100` 表面达 `66.53 TOPS`；稳态热身配对复测（`147–148 W`，`1410–1470 MHz`，IQR `0.4%–2.3%`）证伪：`k64_mb100` 4/4 形状慢 **`0.943×–0.965×`**，`mb50_grp`（`0.993×–1.012×`）与 `mb100_dbreg`（`0.992×–1.007×`）与生产 `T` 持平。
- **理论峰值利用率口径（56 SMs，dense INT8 `2,048` OPs/clk/SM）**：Wave 6 满波 `Prod T` **`66.7–68.9 TOPS`**（`1440–1470 MHz` 峰值 `165.2–168.6 TOPS` 的 **`39.6%–41.3%`**）；Wave 12 稳态长窗口 **`60.7–61.4 TOPS`**（`1470–1492 MHz` 峰值 `168.6–171.2 TOPS` 的 **`35.8%–36.4%`**），同窗 `cuBLAS FP16` 为 `55.0–58.5 TFLOPS`（FP16 峰值的 `65.0%–69.4%`）。证实 `I2F` 非主瓶颈，现役 `T` 已贴近 SM75 150 W TDP + 无 `cp.async`/`ldmatrix` 的 Pareto 边界，不合入 `v2`。

### 8.4 待验收项

- T10 上 42 层完整 MOSS 真实训练烟测（实测端到端 `s/step` 收益对比块外推 `6.50 s`）；
- GA102 BF16 下对 `_cuda_fused_nonlinear_ext()` 门禁的快速非回归冒烟与 T10 `74` 符号版 `24/24` P0 复跑；
- T10 上无 K32 scale 反量化的纯 `mma.m8n8k16` 微基准（用于剥离 Block INT8 缩放开销与 SM75 微架构天花板）。

## 9. 2026-12-31 · Wave 13（`dev @ 383dba3d`）：Wave 11 合并、`jf_tr_128x64_u8` 落袋与 `RHT32` 放弃裁定

- **已合入并推送 `origin/dev @ 383dba3d`**：
  - `47c72a53`：合入 Wave 11（`4ee02511`）非阻塞 SM80+/pre-SM75 架构提示（保留 Wave 12 全部 §§6–8 与 `jetfire_fused_nonlinear_triton` 提示）。
  - `383dba3d`：仅对 `__CUDA_ARCH__ >= 800` 上线 `jf_tr_128x64_u8`（3 级 `shfl_xor(1,2,16) + PRMT + STS.64 + XOR swizzle + LDS.128` + `tid < 8` scale 转置，`JETFIRE_TR_ILP2=0|1` 默认 `1`；SM75 cubin 保持精确 39 符号零变动）。GA102 独立转置 `krea_down_6144×16384` **`382.94 → 329.93 µs`（`+16.1%`）**、端到端 `dX` **`1044.48 → 991.68 µs`（`1.0532×`, `-52.8 µs`）**、`krea_up` **`1.0151×`（`-15.1 µs`）**，6/6 形状及尾块 `K=96` 全部 `exact=True`。
  - Wave 12 §8.4 GA102 BF16 `_cuda_fused_nonlinear_ext()` 门禁冒烟 `PASS`。
- **`RHT32`/`WHT32` 量化 + 融合逆 `H_32` epilogue 正式放弃（不接入主线）**：
  - **原型数据留痕**（仅在会话 scratch 目录验证，未改主仓内核）：
    - 量化核内 `WHT32`/`RHT32`（3 级寄存器内 + 2 级 `shfl_xor(1,2)`）：SM86 寄存器 `76 → 56`（离线 SM75 `77 → 63`），开销 **`-0.2% ~ +1.1%`**；`20×` 通道异常值下激活 SQNR **`28.71 → 40.19 dB`**、前向 `Y` SQNR **`28.57 → 36.88 dB`（`+8.31 dB`）**。
    - `m16n8k32` 累加器寄存器内融合逆 `H_32` epilogue（0 SMEM / 0 `BAR.SYNC`，`dx_e8_*` `128 regs / 0 stack / 0 spill / 2 CTA/SM`）：6/6 形状 `dX` 净开销 **`+1.98% ~ +4.51%`**（较独立未融合 `inv H_32` 便宜 **`1.6×–3.6×`**）。
  - **最终裁定（2026-12-31）**：**风险偏高，即刻放弃，不接入主线**。核心原因：需离线 `W` 预旋转并绑定 schema/metadata（存在与未旋转权重/LoRA/bias/merge 域混淆静默训坏的高风险），同时须维护双架构变体与 `fp` 0-spill 调优，而整步收益尚未在真实 DiT 异常值分布上证实。

## 10. 2026-12-31 · 双卡无反量化天花板测绘、W13–W15 SM75 流水线重构与生产晋升（`dev @ 5edd9d12`）

### 10.1 双卡纯 `IMMA` Roofline 与官方 `cuBLASLt` INT8 天花板测绘

按 `OPs / clock / SM`（理论上限 `2,048`）彻底消除跨轮频率差（原始输出：`ceiling_probe_20261231/{t10_sm75,ga102_sm86}.log`）：

- **GA102（SM86，82 SMs）**：纯寄存器 `imma_pure = 1,761 O/c/SM (86.0%)`，`imma_k32_dequant = 1,576 O/c/SM (77.0%，K32 损耗仅 ~10%)`。官方无反量化 `cuBLASLt_INT8_TN_s32` 为 `1,281–1,569 O/c/SM (62.6%–76.6%)`；现役 `s12` 达 **`1,383–1,445 O/c/SM (67.5%–70.6%)`**，**达 `cuBLASLt` 的 `92.1%–112.0%`**、达 `imma_k32_dequant` 的 **`87.8%–91.7%`**（`s12` 接近毕业，非主瓶颈）。
- **Tesla T10（SM75，56 SMs）**：纯寄存器 `sm75_k128_magic = 1,854 O/c/SM (90.5%)`、`sm75_k32_magic = 1,553–1,585 O/c/SM (75.8%–77.4%)`、`sm75_k32_i2f = 900–919 O/c/SM (44.0%–44.9%)`；官方无反量化 `cuBLASLt_INT8_TN_s32` 为 **`1,108–1,345 O/c/SM (54.1%–65.7%)`**（`nsys` 抓得冠军核 `cutlass_75_tensorop_i8816gemm_s8_256x128_tn_align16`、`turing_int32_i8816gemm_int8_128x128_ldg16_stages_64x1_nt`）。旧 `Prod T` 仅 `734–845 O/c/SM`，确诊主病灶为 **单次 K32 cacheline 覆盖率仅 `25%`（2 线程/行跳读 `K_pad`）、K=8192 同步 257 次、首簇仅 6 条 `IMMA`、`LDG` 距首条 `IMMA` 仅 4 条指令**。

### 10.2 W13–W14 真机 21 核大乱斗与冠军定位（T10，全量逐位与 `E8M0=255 → NaN` 门禁全过）

- **W13 初筛（14 核，`t10_w13_showdown/`）**：仅 **`jf_sm75_v3w_m128n128_k32_4st_ld128`**（8 连续线程 128B 满行 `LDG.E.128` + `4-stage K32` `32 KiB` + `0 I2F` magic-bias + G8 蛇形）脱颖而出，5/5 全形状 **`+9.0% ~ +17.5%`**。证伪方向：`m256n128` (`1 CTA/SM`, `0.86×–0.97×`)、`m64n128`/`m128n64`/`m64n64` (`0.73×–0.89×`)、`2×4` warp (`0.93×–0.95×`)、`k64_2st` (`1.006×–1.025×`)。
- **W14 精研（`t10_w14_showdown/`）**：叠加 **`#pragma unroll` 展开 + `IMMA` 批发射（首簇 `4 → 11`）+ `STG.E.128` 向量化写回** 后，实验核 **`jf_sm75_v4_burst_stg128`** 在 5/5 形状打穿 **`1,041.0 O/c/SM`**（**`+16.2% ~ +20.0%`** vs 旧 `Prod T`，`1.233×–1.540×` vs `cuBLAS FP16`，达 `cuBLASLt` **`71.5%–85.8%`**）。证伪 `PingPong/overlap_half` (`0.93×–0.98×`)、`Full/FullBurst` (`1.07×–1.16×`)、`cache_cg`。

### 10.3 W15 正式晋升生产 `FnId 8–15`（`5edd9d12`）与端到端验收

- **生产晋升**：`jetfire_sm75_gemm.cuh` `FnId 8–15` 全部切换至 `k32_4st_ld128 + BurstUnroll + STG.E.128`（`OUT_MODE==2` FP32 输出用 `STG.E.64`），`kSmemSm75` `16384 → 32768 B`，保留 `LoRA`（16,384 B）与 `small_m`（12,288 B）不变；**8/8 核均为 `128 regs / 32,768 B SMEM / 2 CTA/SM / 0 spill / 0 stack / 0 I2F`**，SM75 精确 **39 符号**、SM86 **74 符号**。
- **离线与真机 P0 回归**：`audit_sm75_cubin.py` 8/8（`13,416` 条指令）逐条一致；rebase 后离线 `test_jetfire_sm75.py` `32 passed, 24 skipped`（`20.08s`）；T10 真机全量 `test_jetfire_sm75.py` **`56 passed in 89.62s`（`24/24` P0 全过）**。
- **晋升后 `FnId 8` vs 旧 `Prod T` 同窗 AB**（`t10_w15_accept/w15_vs_old_prod.json`，5/5 + 尾块/零输入/零 scale 全部 `exact_bits=True max_abs=0 rel_l2=0`，双侧 `E8M0=255 → NaN` 全过）：

`vs 旧 Prod T` 为每周期每 SM 运算量（`O/c/SM`）增幅，`达 cuBLASLt` 为相对同形状 cuBLASLt 吞吐的百分比。第三行按表中数值复算为 `1,017.0 / 871.2 − 1 ≈ +16.7%`，与原记 `+16.0%` 有出入。保留原值，差异原因待核对原始记录。

| 形状 | 旧 `Prod T` (`O/c/SM`) | **`W15 FnId 8`** (`ms / TOPS / O/c/SM`) | **vs 旧 `Prod T`** | **vs `cuBLAS FP16`** | **达 `cuBLASLt`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4608×3072×3072` | `858.2` | `1.242 ms / 70.01 /` **`980.9`** | **`+14.3%`** | `1.265×` | **`80.0%`** |
| `4608×3072×8192` | `880.8` | `3.282 ms / 70.68 /` **`1,008.5`** | **`+14.4%`** | `1.220×` | **`70.5%`** |
| `4608×16384×3072` | `871.2` | `6.458 ms / 71.83 /` **`1,017.0`** | **`+16.0%`** | `1.242×` | **`78.9%`** |
| `4032×8192×2048` | `854.7` | `1.910 ms / 70.82 /` **`981.1`** | **`+14.6%`** | `1.224×` | **`84.5%`** |
| `576×6144×16384` | `675.0` | `1.938 ms / 59.83 /` **`801.5`** | **`+18.7%`** | `1.710×` | **`82.9%`** |

- **42 层完整 MOSS-Image 真实训练端到端烟测**（T10，FP16，`mem_efficient`，`checkpoint=True`，`max_train_steps=12`，`t10_w15_accept/moss_e2e/`）：
  - `arm_a_fp16`：稳态 `recent_s_per_step` 中位 **`7.79 s/it`**（Alloc `13.0 GiB` / Res `13.3 GiB`，第 12 步 `avr_loss=0.751`）
  - `arm_b_w15_pure`：稳态 **`7.59 s/it`**（**`-2.6%`**，Alloc **`8.64 GiB` / `-33.5%`**，`avr_loss=0.753`）
  - **`arm_c_w15_fused_sr`**：稳态 **`6.38 s/it`**（**`-18.1%` / `1.221×` vs FP16**，相对旧截图 `+29.0%` bug **`10.20 s/it`** 降 **`-37.5%` / `1.60×`**；Alloc **`7.92 GiB` / `-39.1%`**，Res `8.35 GiB`，`avr_loss=0.753`；日志确认 **`native=9072(sm75_t=9072) fallback_count=0 rejects=0`** 且 Triton FP16 融合正确命中）。

## 11. 2026-12-31 · Wave 16（`dev @ 39994fbf`）：攻占 SM75 42L MOSS 非 GEMM 热点（`10.20 → 5.02–5.21 s/it`, `2.00×`）与 Triton FA2 双卡结论

### 11.1 `nsys` 热点画像驱动与显式 `rope` 补丁（`f2ecf439`）

在 W15 `arm_c_w15_fused_sr` 稳态第 4 步（`hidden=[1,128,84,50]`, `enc=[1,725,4096]`, GPU kernel 总计 `6.722 s`, `t10_w15_profile_step4/kern_sum.csv`）中：

- `MEM_EFFICIENT` SDPA **`3.173 s (47.2%)`**：`fmha_cutlassB_f16_aligned_128x64_k128_sm75` `2.098 s (31.2%, 42×)` + `fmha_cutlassF_f16_aligned_32x128_rf_sm75` `1.075 s (16.0%, 86×)`。
- `Jetfire SM75 T` **`1.808 s (26.9%)`**：`e8_e8` `1.189 s (504×)` + `fp_e8` `0.618 s (252×)`。
- ATen Elementwise/Cast/Norm/Cat/Neg **`1.047 s (15.6%)`**：`add<Half>` `0.332 s (928×)`、`mul<float>` `0.178 s (1018×)`、`add<float>` `0.124 s (258×)`、`layer_norm<float,float,1>` + bwd `0.124 s (177×+85×)`、`direct_copy/float16_copy` `0.140 s (3232×)`、`cat` `0.104 s (256×)`、`neg` `0.042 s (256×)`。
- LoRA FP16 GEMMs `0.317 s (4.7%)`、Triton 融合非线性/残差 `0.259 s (3.8%)`、Quant `0.067 s (1.0%)`、Transpose `0.032 s (0.5%)`。

先落袋提交 **`f2ecf439`**（`fix(moss): preserve explicit rope in dit_triton_fusion`）：保留 MOSS 上显式 `dit_triton_fusion` 中的 `rope`（仍排除 `pack` 与未显式开启时的 env fallback）。

### 11.2 W16 合入三槽与真机单算子实测（`39994fbf`）

所有真机数据均固定 Tesla T10 UUID `GPU-82301866-a770-fb04-0535-9a40fa990311`（`cc=7.5, 56 SMs`）：

- **S1 `retain_attention` 支持 `mem_efficient`（`library/models/moss_image/retain_attention.py`）**：
  - 原样保留 CUTLASS 按 32 对齐的 padded LSE（如 `[1, 24, 4928]` when `S=4925`）与 Philox 标量。
  - **关键真机 bug 修复**：PyTorch 2.12 SM75 `fmha_cutlassB` 在 `oh` 被拷贝为 `BHSD`-contiguous 步长 `(..., H*S*D, S*D, D, 1)` 时第 2 轮必现 `cudaErrorIllegalAddress`；改用零拷贝 BSHD 视图 `.contiguous().transpose(1, 2)`（目标步长 `(15129600, 128, 3072, 1)`），同步消掉每层 8 次冗余转置拷贝。
  - 真 T10 单层 `S=4925`（`dim=3072, H=24, FFN=8192`）：**`204.30 → 193.85 ms`（`-10.45 ms/层`）**，`y_max=0.0, gx_max=0.0`（逐 bit 一致），单层峰值显存 `2.080 → 1.615 GiB`（`-476.5 MiB`）。
  - 集成胶水：`_project_qkv(..., normalize=False)` 将 `qk_norms=(block.q_norm, block.k_norm)` 传入 `_attention_heads`，使 `retain_attention` 同样命中配对 QKNorm+RoPE。
- **S3 `q_norm`/`k_norm` FP16 修复 + 配对 QKNorm+RoPE（`library/models/moss_image/math.py`, `library/ops/rope.py`）**：
  - **根因定位**：① **PyTorch 2.12 CUDA autocast 会将 `F.rms_norm` 自动提升为 FP32**；② `_RMSNorm` fallback `y.to(x.dtype) * self.weight` 与 FP32 权重相乘也会静默升 FP32。修复后 `fast` 与 `fallback` 均保持输入 dtype（`torch.float16`）。
  - 在 `library/ops/rope.py` 新增单次启动的 `_PairedRotary`（`q_norm + k_norm + RoPE`），真 T10 `_attention_heads`（`S=4925, H=24, D=128`）：**`6.672 → 1.612 ms`（`4.14×`, `-5.061 ms/层`）**，`q/k max_abs=3.91e-3`, `dq/dk max_abs=1.95e-3`。
- **S4 SM75 FP16 融合 LoRA U3（`networks/lora_modules/base.py`, `library/quantization/jetfire_fused_wiring.py`）**：
  - 审计确认 `jetfire_sm75_lora.cuh` 与 `jetfire_cuda_host.cpp:793–816,929–944` 已完整内置 SM75 FP16 U3 epilogue（无需重编 `.so`），仅 Python 门禁硬编码了 `torch.bfloat16`；独立 `rest_chain` `up-add` 仍保持 BF16-only 安全回退。
  - 真 T10 实测（`M=4608, rank=32, e8m0`, `JETFIRE_SM75_FUSED_LORA=0 vs 1`）：
    - `qkv_3072×3072`：`6.627 → 6.228 ms`（**`-0.399 ms`, `1.064×`**）
    - `up_gate_3072×16384`：`27.103 → 26.701 ms`（**`-0.402 ms`, `1.015×`**）
    - `down_8192×3072`：`10.454 → 10.620 ms`（`+0.166 ms`, `0.984×`，因 U3 仍为 16 KiB SMEM 未跟进 W15 base 32 KiB 升级）
    - 精度：`y_max=1.95e-3`, `gx_max=5.96e-8`, `gu_max=1.79e-7`, `gd_max=1.43e-6`。
  - 默认增加 `JETFIRE_SM75_FUSED_LORA_MAX_K=4096`，放行 Q/K/V/O + `up_gate`（5/6 投影），跳过退化的 `down K=8192`。

### 11.3 S2 双卡 Triton FA2 反向实验结论（未入主线，及时止损）

独立脚本 `bench/sm75_attn_bwd_lab.py`（备份于本次会话 `scratch/`，非生产文件；`1×24×4925×128` FP16，非因果，无 dropout）：

| 实现 | GA102（SM86） | Tesla T10（SM75） |
| --- | ---: | ---: |
| `sdpa_eff` fwd | `5.24 ms` | **`12.67 ms`** (`23.5 TFLOPS`) |
| `sdpa_eff` bwd | `67.77 ms` | **`46.82 ms`** (~`15.9 TFLOPS`, ~`23% MFU`) |
| Triton `fa2_fwd`（`32×32_w4_s1`） | `5.25 ms`（`64×32`: **`4.01 ms`**） | `191.55 ms`（慢 `15×`） |
| Triton `fa2_split` bwd（`32×32_w4_s1`） | `19.97 ms`（`32×32_s2`: **`18.63 ms`, `3.63×`**） | `5951.35 ms`（慢 `127×`） |

**结论**：Triton 3.7 在 SM75 上把 `tl.dot` 降级为 FMA（未走 Tensor Core），**不可用于 SM75 FlashAttention**；但在 GA102（SM86）上对 `sdpa_eff` 快 `3.63×`（`rel_l2=4.0e-4`）。后续若继续压 SM75 `fmha_cutlassB`（`46.82 ms`），必须采用**手写 CUDA + PTX `mma.sync.aligned.m16n8k8`**（类似 `jetfire_sm75_gemm.cuh`）。

### 11.4 42 层 MOSS-Image 真 T10 端到端 A/B（`t10_w16_moss_e2e/`）

同口径 8 步、`seed=42`、`fp16`、`w8a8_jetfire`、SR、`fused_nonlinear`、`attn_mode="mem_efficient"`、`rank=32`：

本表和 §12.3 的相对列按稳态步时计算。百分比为 `(本组步时 / 该列基准步时 − 1) × 100%`，负值表示耗时下降。倍率为 `基准步时 / 本组步时`。显存列百分比按相对 FP16 的峰值 Alloc 变化计算。

| 版本 | 8步总耗时 | 稳态步时（`recent_s_per_step`） | 峰值显存 Alloc / Res | `avr_loss`（第2→8步） | Jetfire 分派 | 相对旧 Bug | 相对 FP16 | 相对 W15 |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 旧 ATen Bug（W12 前） | — | `10.20 s/it` | — | — | — | `1.00×` | `+30.9%` | — |
| FP16 基准（W15 `arm_a`） | — | `7.79 s/it` | `13.0 / 13.3 GiB` | `0.751` | — | `-23.6%` | `1.00×` | — |
| W15 `arm_c`（`norope`） | `55 s` | `6.20–6.27 s/it` | `7.92 / 8.35 GiB` | `1.03 → 0.789` | `sm75_t=6048` | `-38.9%` | `-20.0%` | `1.00×` |
| W15 + `f2ecf439`（`rope`） | `51 s` | `6.03–6.06 s/it` | `7.92 / 8.38 GiB` | `1.03 → 0.789` | `sm75_t=6048` | `-40.8%` | `-22.4%` | `-3.3%` |
| **W16 `no_retain`（S3+S4）** | `50 s` | **`5.80–5.92 s/it`** | **`7.79 / 8.24 GiB`（`-40.1%`）** | **`1.03 → 0.789`** | `sm75_t=2688, sm75_u3=3360, fallback=0` | **`-43.1%` (`1.76×`)** | **`-25.5%` (`1.34×`)** | **`-7.6%`** |
| **W16 `full`（S1+S3+S4）** | **`44 s`** | **`5.02–5.21 s/it`** | **`8.86 / 9.39 GiB`（`-31.8%`）** | **`1.03 → 0.789`** | `sm75_t=2664, sm75_u3=3360, fallback=0` | **`-50.0%` (`2.00×`)** | **`-34.4%` (`1.52×`)** | **`-17.8%`** |

### 11.5 验证与后续最高 ROI 方向

- **离线/集成验证**：Codex 3 槽定向 CPU `pytest`（S1 `20 passed, 5 skipped`、S3 `64 passed`、S4 `72 passed`），`w16-integration` `ruff check --no-cache` 全绿、`git diff --check` 干净、`vendor trees fresh.`；未触碰既有 `library/quantization/qtip_jetfire.py:17` `is_jetfire_cuda_loaded` 导入缺失问题。
- **待验收项**：100–200 步长步数收敛验证。
- **下一步最高 ROI 候选**：
  1. 手写 SM75 CUDA + PTX `mma.sync.aligned.m16n8k8` FlashAttention-2 反向核，直攻剩余最大头 `42 × 46.82 ms = 1.97 s`。
  2. 将 W15 `k32_4st_ld128 + BurstUnroll + STG.E.128`（32 KiB SMEM）推广至 SM75 `U3` LoRA epilogue，随后用 `JETFIRE_SM75_FUSED_LORA_MAX_K=8192` 复测 `down`。

## 12. 2026-12-31 · Wave 17–18（`dev @ 5fcd4e6f`）：手写 SM75 PTX `mma.m16n8k8` FA2 反向核（核耗时加速 `1.93×`）与 `U3 32 KiB`（`MAX_K=8192`）晋升（`10.20 → 4.70–4.86 s/it`, `GPU 4.330 s`）

### 12.1 W16 精确第 4 步 `nsys` 画像（`t10_w16_profile_step4/w16_kern_sum_cuda_gpu_kern_sum.csv`）

通过 `cudaProfilerApi` 钩子抓取完整 1 步（`forward #4 → #5`）：

- GPU 总耗时 **`6.722 s (W15) → 5.365 s (W16)`（`-1.357 s / -20.2%`）**，launch 次数 **`11,953 → 8,307`（`-30.5%`）**。
- W16 已基本清零 ATen 尾巴：`layer_norm<float>` 前反向 `123.5 → 0.65 ms`、`direct_copy/float16_copy` `140.4 → 9.1 ms`、`mul/add<float>/cat/neg` `447 → ~1 ms`、`fmha_cutlassF` `1.075 s (86×) → 0.530 s (44×)`、`add<Half>` `332.0 → 139.5 ms`。
- 剩余最大两头占 **58.7%**：`fmha_cutlassB` **`2.029 s (37.8%, 42×)`** 与 `jf_sm75_lora_u3_e8_e8_fp16_r32` **`1.120 s (20.9%, 420×)`**（叠加 `down e8_e8` `0.259 s` 共 `1.379 s`，较 W15 `504× e8_e8 = 1.189 s` 慢约 `0.19 s`）。

### 12.2 W17 隔离研发与真 T10 单算子验收（修正 FLOPs 口径为 `10·B·H·S²·D`）

- **S1 手写 SM75 CUDA+PTX `mma.sync.aligned.m16n8k8` FA2 反向核**（`bench/sm75_fa2_bwd_ptx.cu` → 晋升 `library/models/moss_image/csrc/sm75_fa2_bwd.cu`）：
  - 全 6 候选 `0 spill / 0 stack / 0 local`，全形状 `all_finite=True`。`S=4925, H=24, D=128`（`745.13 GFLOPs`）对比 `sdpa_eff_bwd 49.625 ms (15.0 TF)`：
    - `v0_32x32_k128_4w`: `28.804 ms (25.9 TF, 1.72×)`
    - `v1_64x32_k128_4w`: `35.769 ms (20.8 TF, 1.39×)`
    - `v2_64x64_k64slice_8w`: `26.479 ms (28.1 TF, 1.87×)`
    - `v3_64x64_opt_8w`: `27.494 ms (27.1 TF, 1.80×)`
    - **`v4_64x64_pref_8w`（冠军，晋升生产）**：**`24.536 ms (30.4 TF, 2.02×, -25.1 ms/层)`**，`dQ 192 regs / 40 KiB`、`dKdV 227 regs / 48 KiB`，`dq/dk/dv rel_l2 = 4.57e-4 / 4.54e-4 / 7.18e-5`；`S=4200` 达 **`18.429 ms (29.4 TF, 2.01×)`**。
    - `v5_32x32_occ_4w`（`100/128 regs / 16 KiB` 高驻留，证伪）：`54.064 ms (13.8 TF, 0.92×)`——SM75 上从 SMEM 反复重载操作数代价高于 2× warp 驻留收益。
- **S2 SM75 `U3` LoRA 升级 W15 32 KiB 流水线**（`jetfire_sm75_lora.cuh`, `jetfire_cuda_host.cpp`）：
  - 12/12 生产 `U3` 核 **`128 regs / 32,768 B SMEM / 0 spill / 0 stack / 2 BAR / 0 I2F / 8 LDG.128 / 2 CTA/SM`**，精确 `39` 个 SM75 符号，SM86 PTX 与其余 27 个 SM75 核逐位一致。
  - 真 T10 `test_jetfire_sm75.py` **`56 passed in 34.81s`（`24/24` GradScaler P0 全过）**。
  - 真 T10 干净批处理 A/B（`M=4608, rank=32, e8m0`，对比 W15 Base + ATen LoRA）：`qkv_3072×3072` `2.136 → 1.717 ms` (**`-0.419 ms / 1.244×`**)、`up_gate_3072×16384` `8.382 → 7.490 ms` (**`-0.893 ms / 1.119×`**)、`down_8192×3072` `4.434 → 4.211 ms` (**`-0.223 ms / 1.053×`**，从 W16 回退彻底翻盘)。

### 12.3 W18 生产集成与 42 层 MOSS-Image 真 T10 端到端 A/B（`5fcd4e6f`）

- **接线**：独立零 libtorch 依赖模块 `library/models/moss_image/{csrc/sm75_fa2_bwd.cu,sm75_fa2_bwd.py}`（按源码 SHA 缓存 `.so`，支持 `DRAGON_SM75_FA2_BWD=0` 开关与非 SM75/异常形状回退），在 `retain_attention.py` 中 7 行接入 `mode == "efficient"`；`jetfire_fused_wiring.py` 默认 `JETFIRE_SM75_FUSED_LORA_MAX_K` 升至 **`8192`**，并同步 4 处旧 `16 KiB / 4096` 断言。
- **同口径 8 步真 T10 A/B**（`t10_w18_moss_e2e/`，`seed=42, fp16, w8a8_jetfire, SR, fused_nonlinear, attn_mode="mem_efficient", rank=32`）：

W18 各组使用稳态步时中位数。末两列的百分比表示相对 FP16（`7.79 s/it`）和旧 Bug（`10.20 s/it`）的步时变化，例如默认组 `4.84 / 7.79 − 1 ≈ -37.9%`。8 步总耗时和 `nsys` 单步 GPU 时间不参与这两列计算。

| 版本 | 8步总耗时 | 稳态步时（`recent_s_per_step`） | GPU 总耗时（`nsys`） | 峰值 Alloc / Res | `avr_loss`（第2→8步） | 相对 FP16（`7.79`） | 相对旧 Bug（`10.20`） |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| W15 `arm_c` | `55 s` | `6.20–6.27 s/it` | `6.722 s` (`11,953`) | `7.92 / 8.35 GiB` | `1.03 → 0.789` | `1.25×` (`-20.0%`) | `1.64×` (`-38.9%`) |
| W16 `full`（冷/温） | `44 s` | `5.02–5.21 s/it`（`nsys` 步 `5.62–5.78`） | `5.365 s` (`8,307`) | `8.86 / 9.39 GiB` | `1.03 → 0.789` | `1.52×` (`-34.4%`) | `2.00×` (`-50.0%`) |
| W18 `u3_only`（`FA2_BWD=0`） | `51 s` | `5.61–5.82 s/it`（中位 `5.81`） | — | `8.86 / 9.24 GiB` | `1.03 → 0.789` | `1.34×` (`-25.5%`) | `1.76×` (`-43.0%`) |
| W18 `fa2_u3_off`（`U3=0`） | `43 s` | `4.95–5.12 s/it`（中位 `5.11`） | — | `8.96 / 9.39 GiB` | `1.03 → 0.789` | `1.52×` (`-34.4%`) | `2.00×` (`-49.9%`) |
| W18 `fa2_u3_4k`（`MAX_K=4096`） | `42 s` | `4.75–4.89 s/it`（中位 `4.86`） | — | `8.86 / 9.43 GiB` | `1.03 → 0.789` | `1.60×` (`-37.6%`) | `2.10×` (`-52.4%`) |
| **W18 `full` / `fa2_u3_8k`（默认）** | **`41 s`** | **`4.70–4.86 s/it`（中位 `4.84`）** | **`4.330 s` (`8,055`)** | **`8.86 / 9.24 GiB` (`-31.8%`)** | **`1.03 → 0.789`** | **`1.61×` (`-37.9%`)** | **`2.11×` (`-52.5%`)** |

- **精确 `W18_FULL` 第 4 步 `nsys` 拆分**（`w18_true_kern_cuda_gpu_kern_sum.csv`，总 **`4.330 s`**, 相对 W16 `5.365 s` **`-1.035 s / -19.3%`**，相对 W15 `6.722 s` **`-2.392 s / -35.6%`**）：
  - `fa2_bwd_pref64`：`dKdV 620.62 ms (42×)` + `dQ 429.08 ms (42×)` = **`1.050 s`**（vs W16 `fmha_cutlassB 2.029 s`，**`-0.979 s / 1.93×`**）。
  - `jf_sm75_lora_u3_e8_e8_fp16_r32`（`504×`）：**`1.306 s`** + `add<Half>` **`0.119 s`** = **`1.424 s`**（vs W16 `1.120 + 0.259 + 0.140 = 1.519 s`，**`-0.095 s` 净收益**）。
  - 其余主要项：`jf_sm75_fp_e8_fp16` `0.620 s (14.3%)`、`fmha_cutlassF` `0.558 s (12.9%, 44×)`、Triton/LoRA GEMM/Quant/RoPE 合计 `~0.68 s`。

### 12.4 验证与后续可选方向

- **已通过**：`ruff check --no-cache` 全绿、`git diff --check` 干净、`vendor trees fresh.`、`sm75_fa2_bwd.cu` `0 spill / 0 stack`、`MAX_K=8192` 契约通过、S2 T10 `56 passed (24/24 P0)`、W18 T10 42L MOSS 5 臂 E2E 全部 `RC=0` 且 `avr_loss` 三位小数一致。
- **待验收项**：100–200 步长步数收敛验证；白名单外 `w18_fa2_u3_8k` 下 `sm75_fa2_bwd.cu` 6 条未使用 constexpr 成员 warning 可顺手清理。
- **若继续冲向 `< 4.0 s/it` 的剩余大头**：① `jf_sm75_fp_e8_fp16`（`0.620 s / 14.3%`，`dX` 反向）；② `fmha_cutlassF`（`0.558 s / 12.9%`，当前仅 ~`24.7 TFLOPS`，手写 SM75 PTX `mma.m16n8k8` FA2 前向同样有 `~2×` 空间）；③ 消除 `8,055` launch 带来的 ~`0.5 s` CPU/autograd 间隙。

## 13. Wave 19–20b：SM75 FA2 Forward PTX、FFN 尾重算跳过、Mask 短路、FP16 up-add、批量 Cast、梯度融合与 U3 Biased=6（T10 4.05–4.18 s/it，4,615 launches）

状态：W19（`1b1eac87`）与 W20b 已完成真机验收并合入 `dev`。

### 13.1 W19 核心落地（`1b1eac87`）

- **SM75 手写 CUDA+PTX `mma.sync.aligned.m16n8k8` FA2 Forward**（`library/models/moss_image/csrc/sm75_fa2_fwd.cu`、`sm75_fa2_fwd.py`，默认 `DRAGON_SM75_FA2_FWD=1`、`variant=3`）：
  - 输出连续 BSHD FP16 `O` 与无填充 natural-log FP32 `LSE` `[B,H,S]`，无缝喂给 `sm75_fa2_bwd`（零 transpose、零 padding 浪费）。
  - T10 预热交替 AB/BA（20 对中位，对比 `fmha_cutlassF`）：
    - `S=4200`：`cutlassF 9.802 ms (22.11 TF)` vs `v0 64x64_4w 5.744 ms (1.706×)`、`v2 128x64_8w 5.737 ms (1.709×)`、**`v3 64x64_pref_4w 5.362 ms (40.43 TF, 1.828×)`**。
    - `S=4925`：`cutlassF 13.428 ms (22.20 TF)` vs `v0 64x64_4w 7.670 ms (1.751×)`、`v2 128x64_8w 7.508 ms (1.788×)`、**`v3 64x64_pref_4w 7.348 ms (40.56 TF, 1.827×, min 6.711 ms)`**。
    - 精度：`o_rel=1.34e-4`、`lse_max=1.91e-6`；4 个变体均 `32 KiB SMEM / 0 stack / 0 spill / 0 警告`。
  - 整网第 4 步 `nsys`：`fmha_cutlassF 558.02 ms (44×)` → **`fa2_fwd<(int)3> 286.63 ms (42×)`（`-271.39 ms / 1.95×`）**。
- **P0-1 跳过 `retain_attention` 反向多余尾部重算**（`library/models/moss_image/retain_attention.py` `_FrozenTailVJP`）：当 `not gate_f.requires_grad` 且 `ffn_down` 为单层 Jetfire fused-LoRA 线性层时，反向不再重算 `ffn_down` U3 前向与末端 `_residual_fwd`；`nsys` 实测 `jf_sm75_lora_u3` `504 → 462`（**`-149.04 ms`**）、`_residual_fwd` `168 → 126`（**`-10.56 ms`**）。
- **P0-2 全 1 `_timestep_mask` 短路**（`networks/lora_modules/base.py`、`networks/lora_anima/module_builders.py`）：关闭 `use_timestep_mask` 时 `_gate()` 直接返回原始 `lx`（消除 `1,764` 个无用 launch 与双向 FP16↔FP32 cast）。
- **B14 SM75 FP16 独立 `jf_lora_up_add_fp16`**（`library/quantization/csrc/jetfire_cuda_kernels.cu`、`jetfire_cuda_host.cpp`、`jetfire_fused_wiring.py`）：`64 regs / 6144 B SMEM / 0 spill / 0 stack`，T10 `97 passed`；SM75 生产符号数同步 **`39 → 40`**，SM86 PTX（75 入口）SHA-256 逐字节未变。

### 13.2 W19 流水线实验台（证伪项，未晋升）

独立实验台 `w19_sm75_pipe_lab` 在 T10 上完成 `31/31` 逐 bit 对拍与 30 轮预热 + 20 对 AB/BA 计时（实验脚本已离线归档至本机实验目录，未入生产）：
- 现役生产 `gemm_v0_prod`（`68.8–70.3 TOPS`）与 `u3_v0_prod`（`63.0–64.6 TOPS`）的 `128 regs / 32 KiB / 2 CTA/SM / K128` 流水线均击败以下候选：
  - `gemm_v1_k64_dbuf`（`0.845–0.971×`）、`gemm_v2_k128_pref`（`206 regs → 1 CTA/SM`，`0.800–0.813×`）
  - `u3_v1_dbuf_k64`（`0.851–0.863×`）、`u3_v2_lora_pref`（`0.816–0.958×`）
  - `tr_v1_128x64_sm75`（仅 `4608×16384` `1.205×`，`3072×8192/3072×3072/4608×3072` 为 `0.912–0.958×`，暂留 `tr_v0_64x64`）
- 唯一正收益候选 **`u3_v3_fma_order`（`Biased=4 → 6`）** 在 W20 晋升：`4608×16384×3072` `0.994×`、`4608×3072×8192` `1.057×`、`4608×3072×3072` `1.030×`。

### 13.3 W20b 核心落地

- **`P1-1` 按块批量 LoRA FP32↔FP16 权重转换**（`networks/lora_modules/{base,lora}.py`、`library/models/moss_image/retain_attention.py`）：基于 `ContextVar` 的 `batch_cast_lora_weights` + `_BatchCastWeightsFn`（`torch._foreach_copy_`），保留 FP32 master 与原参数身份；`nsys` 实测 `float16_copy` `1,014 → 6`（较 W18 `1,770` **`-99.7%`**）、`direct_copy` `518 → 14`（较 W18 `770` **`-98.2%`**）。
- **`P1-2` QKV 6 路梯度单核融合**（`library/ops/fused_grad_add.py`、`library/quantization/jetfire_fused_wiring.py`，`DRAGON_FUSED_GRAD_ADD=1`）：`fused_add_chain_fp16` 严格保留原顺序逐次 FP16 舍入，`41` 层每层 `5 → 1` 次累加（**`-164` launches**），`nsys` 实测 `205 × add<Half> (50.33 ms) → 41 × fused_add_chain_fp16 (24.22 ms)`（**净省 `-26.11 ms` GPU**）。
- **`P1-3` FFN `down` / `up_gate` 双梯度融合**（`library/quantization/{_jetfire_fused_nonlinear_kernels,jetfire_fused_nonlinear,jetfire_fused_wiring}.py`、`retain_attention.py`，`DRAGON_FUSED_FFN_DX=1`）：通过 `split_grad=True`（`_SplitGrad`）把 `base_dx + lora_dx` 融进 `_fused_situ_glu_bwd_kernel` 与 `_norm_mod_bwd_row_kernel`；`nsys` 实测 `add<Half>` `216 (68.64 ms) → 132 (30.99 ms)`（**`-84` launches / `-37.65 ms`**），扣除 Triton 反向增量 `+8.39 ms`（SiTU）与 `+3.24 ms`（Norm2），**净省 `-25.99 ms` GPU**。
- **`U3 Biased=4 → 6`**（`library/quantization/csrc/jetfire_sm75_lora.cuh`、`scripts/quantization/{audit_sm75_lora,audit_sm75_cubin}.py`）：12/12 生产 U3 核保持 `128 regs / 32768 B SMEM / 0 stack / 0 spill / 2 CTA/SM`，每核 `-64` 条静态指令（`e8_e8_fp16_r32` `IADD3 232 → 176`）；`audit_sm75_cubin.py` **40/40 符号 / 20/20 编码（34,880 指令）**，SM86 PTX SHA-256 逐字节一致。

### 13.4 42 层 MOSS-Image 真 T10 端到端全历程对比

同口径 8 步（`seed=42, fp16, w8a8_jetfire, SR, fused_nonlinear, attn_mode="mem_efficient", retain_attention, rank=32`）：

| 版本 | 8步总耗时 | 稳态步时（`recent_s_per_step`） | `nsys` Launches | `add<Half>` | `f16_copy` / `direct_copy` | 峰值 Alloc / Res | `avr_loss` | 相对 FP16（`7.79`） | 相对旧 Bug（`10.20`） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| W15 `arm_c` | `55 s` | `6.20–6.27 s/it` | `11,953` | — | — | `7.92 / 8.35 GiB` | `1.03 → 0.789` | `1.25×` | `1.64×` |
| W16 `full` | `44 s` | `5.02–5.21 s/it` | `8,307` | — | — | `8.86 / 9.39 GiB` | `1.03 → 0.789` | `1.52×` | `2.00×` |
| W18 `full`（`5fcd4e6f`） | `41 s` | `4.70–4.86 s/it`（中位 `4.84`） | `8,055` | `421` (`118.8 ms`) | `1,770 / 770` | `8.86 / 9.24 GiB` | `1.03 → 0.789` | `1.61×` | `2.11×` |
| W19 `full`（`1b1eac87`） | `37 s` | `4.24–4.38 s/it`（中位 `4.34`） | `6,207` | `421` (`119.0 ms`) | `1,014 / 518` | `8.83 / 9.18 GiB` | `1.03 → 0.789` | `1.79×` | `2.35×` |
| W20（`P1-1+P1-2+Biased=6`） | `37 s` | `4.07–4.20 s/it`（中位 `4.17`） | `4,699` | `216` (`68.6 ms`) + `41` (`24.2 ms`) | `6 / 14` | `8.83 / 9.16 GiB` | `1.03 → 0.789` | `1.87×` | `2.45×` |
| **W20b（`+ P1-3 split_grad`）** | **`36 s`** | **`4.05–4.18 s/it`（中位 `4.16`）** | **`4,615`** | **`132` (`31.0 ms`) + `41` (`24.2 ms`)** | **`6 / 14`** | **`8.90 / 9.27 GiB`** | **`1.03 → 0.789`** | **`1.87×` (`-46.6%`)** | **`2.45×` (`-59.2%`)** |

- **GPU 合计耗时说明**：两次独立 `nsys` 采样间（W19 `3.866 s` vs W20b `3.872 s`）因 T10 升温降频导致未改动大核漂移 `+55.6 ms`（`fa2_bwd_dKdV +23.0 ms`、`fa2_bwd_dQ +13.6 ms`、`jf_sm75_fp_e8_fp16 +10.0 ms`、`U3 +9.0 ms`），掩盖了 `P1-2 + P1-3` 的 `-52.1 ms` 核级净收益；真实 8 步整网 wall 已稳定由 `4.34 → 4.16 s/it`（最低 `4.05 s/it`），总 launch 较 W18 下降 **`-42.7%`（`8,055 → 4,615`）**、较 W15 下降 **`-61.4%`**。

### 13.5 验证与待验收项

- **已通过**：`audit_sm75_cubin.py`（40/40 符号、20/20 编码 / 34,880 指令）、`ruff check --no-cache`、`git diff --check`、密钥扫描、`vendor trees fresh.`；W19/W20 T10 8 步 42L MOSS 全部 `RC=0` 且 `avr_loss` 三位小数一致。
- **待验收项**：100–200 步 MOSS 长步收敛验证；SM86 真卡回归（SM86 PTX SHA-256 逐字节不变）；其他四族（`anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`）的 T10 真卡短训烟测与通用 FA2 前反向接入评估。

## 14. 2027-01-01 · Wave 21（`5f1d4624`）：Anima-2B SM75 端到端体检与三项改造（`5.01 → 3.05–3.13 s/it`, `GPU 3.36 → 2.09 s`, `launches -61.5%`）

### 14.1 实验口径与隔离缓存

- **硬件**：`Tesla T10`（UUID `GPU-82301866-a770-fb04-0535-9a40fa990311`，CC `7.5`，56 SMs，16 GiB）。
- **模型与配置**：`anima-base-v1.0.safetensors` + `qwen_3_06b_base.safetensors` + `qwen_image_vae.safetensors`，8 张 `0896×1200` 原生桶（`56×75=4200` tokens）隔离符号链接数据集；`--dtype float16` 预缓存 8 份 `_anima_te.safetensors`（零改动用户数据目录）；`train_batch_size=1, rank=32, alpha=32, lora_target_preset="attn_mlp", seed=42, lr=5e-5, lr_warmup_steps=50, max_train_steps=8, mixed_precision="fp16", attn_mode="mem_efficient", gradient_checkpointing=true`（Jetfire 臂启用 `w8a8_jetfire, bidirectional_int8, main_blocks, jetfire_backward_scale="fp32", SR, fused_nonlinear`）。

### 14.2 改造前基线瓶颈定位（`dev @ b31e19b9`）

在 T10 上首次完成 Anima-2B 8 步全量基线测试后发现，**旧主线 Jetfire 反而比 FP16 慢 +13% 至 +27%**：`arm_e_jf_fused_sr` 稳态 `4.86–5.00 s/it`（`8/8 [00:40, 5.01s/it]`，GPU `3,363.4 ms`，`24,324` launches）vs `arm_a_fp16_torch` `4.00–4.06 s/it`（`8/8 [00:32, 4.06s/it]`，GPU `2,865.8 ms`，`12,368` launches）。`nsys`（第 4 步）精确定位两处根因：

1. **`fp32_residual` 误杀融合与 FP16 激活**：`library/training/bootstrap_helpers.py` 对 Anima `mixed_precision="fp16"` 调用 `unet.enable_fp32_residual()`，导致 `library/anima/models.py` 的 `bypass = use_fp32 or record_ops or self.fp32_residual`（及 `fp16_patch` 二次旁路）关闭了全部 Triton `fused_nonlinear` 与 `eager_fusion`——日志打印 `fused_producers=112` 但 `nsys` 中 Triton 融合核实际执行 **`0×`**。4/7 投影（`self_attn.qkv_proj`、`cross_attn.q_proj`、`mlp.layer1`、`mlp.layer2`）被迫吃 FP32 输入，`sm75_u3` 仅命中 `1,344/4,480`（30%），额外触发 `jf_sm75_e8_e8_fp32`（`311.13 ms, 224×`）、`jf_sm75_fp_e8_fp32`（`163.85 ms, 112×`）、`jf_q_fp32`（`76.68 ms, 336×`）及 FP32 `elem/copy` 风暴（`1,471.43 ms, 16,280×`）。
2. **手写 SM75 PTX FA2 未接入 Anima**：`fmha_cutlassF`（`375.32 ms, 112×`）与 `fmha_cutlassB`（`715.29 ms, 56×`）合计 `1,090.61 ms`（占旧 Jetfire GPU 耗时 32.4%）。

### 14.3 W21 三项改造落地（`5f1d4624`）

1. **FP32 残差 / AdaLN 与 FP16 Jetfire 激活解耦**（`library/anima/models.py`、`library/quantization/jetfire_fused_wiring.py`、`library/quantization/jetfire_fused_nonlinear.py`、`tests/test_anima_w21_fp16_jetfire.py`）：残差加法、`FinalLayer` 与 AdaLN（补丁 `use_adaln_fp32` 避免 `t_emb_block` FP32 误降为 FP16 引发 `mat1/mat2` dtype 冲突）继续保持 FP32，而 Jetfire 融合生产者采用 `rounding="float"`、`out_dtype=torch.float16`，修复两处 `fp32_residual` / `fp16_patch` 旁路，使 **7/7 投影**全部吃 FP16 且不静默 downcast BF16 `crossattn_emb`。
2. **SM75 PTX FA2 接入 Anima `self_attn`**（`library/ops/sm75_fa2.py`、`networks/attention_dispatch.py`、`tests/test_sm75_fa2_dispatch.py`）：零 `.cu` 重复，薄封装复用 MOSS `sm75_fa2_{fwd,bwd}`；严格 guard 仅对 `_anima_self_attn` 生效（`cross_attn`、`split_attention`、MOSS packed span、BF16、非 SM75、compile 路径均保留 SDPA）。
3. **Anima 按块批量 LoRA 权重转换**（`library/anima/block_batch_cast.py`、`library/training/bootstrap.py`、`tests/test_anima_w21_batch_cast_and_loss.py`）：复用 `batch_cast_lora_weights` 包裹 `Block._forward`（`DRAGON_ANIMA_BATCH_CAST=0` 可关闭），兼容 `split_attention` / `PP` / `torch.compile` / `block_swap`。

### 14.4 真 T10 端到端对比（同口径 8 步，`RC=0`）

| 臂 | 8 步 tqdm 均速 | 稳态 `recent_s_per_step` | 峰值 Alloc / Res | `avr_loss` | `sm75_u3 / sm75_t` | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 基线 `arm_a_fp16_torch` | `4.06 s/it` | `4.00–4.06 s/it`\* | `5.92 / 6.19 GiB` | `0.217` | — | 旧 FP16 基准 |
| 基线 `arm_b_fp16_eff` | `4.33 s/it` | `3.99–4.01 s/it` | `5.92 / 6.19 GiB` | `0.217` | — | `mem_efficient` FP16 |
| 基线 `arm_c_jf_pure` | `4.57 s/it` | `4.83–5.07 s/it`\* | `4.49 / 4.73 GiB` | `0.189` | `1,344 / 3,136` | 旧纯 INT8 |
| 基线 `arm_d_jf_unfused_sr` | `4.87 s/it` | `5.06–5.08 s/it`\* | `4.49 / 4.73 GiB` | `0.189` | `1,344 / 3,136` | 旧 INT8 + SR |
| 基线 `arm_e_jf_fused_sr` | `5.01 s/it` | `4.86–4.99 s/it`\* | `4.49 / 4.73 GiB` | `0.189` | `1,344 / 3,136` | 旧 INT8 + 融合 + SR（Triton `0×`） |
| 基线 `arm_f_jf_split_attn` | `4.84 s/it` | `4.65–4.82 s/it` | `4.93 / 5.20 GiB` | `0.189` | `1,344 / 3,136` | `selective_checkpoint=split_attention` |
| 基线 `arm_g_jf_no_gc` | OOM | — | `15.23 GiB` 溢出 | — | — | 16 GiB T10 缺 `132 MiB` |
| W21 `w21_fp16_torch` | `3.52 s/it` | `3.35–3.44 s/it` | `5.88 / 6.17 GiB` | `0.217` | — | 新 FP16（仅受益于 FA2+bcast） |
| W21 `w21_jf_no_fa2` | `3.87 s/it` | `3.53–3.57 s/it` | `4.32 / 4.54 GiB` | `0.189` | `3,136 / 1,344` | 仅去 FA2 |
| W21 `w21_jf_no_bcast` | `3.51 s/it` | `3.11 s/it` | `4.29 / 4.50 GiB` | `0.189` | `3,136 / 1,344` | 仅去 `block_batch_cast` |
| W21 `w21_jf_split_attn` | `3.76 s/it` | `3.40 s/it` | `4.78 / 4.99 GiB` | `0.189` | `3,136 / 1,344` | `split_attention` 绕开 FA2 |
| **W21 `w21_jf_fused_sr`** | **`3.54 s/it`** | **`3.11–3.14 s/it`\*** | **`4.29 / 4.50 GiB`（`-27.5%`）** | **`0.189`** | **`3,136 / 1,344`（`fb=0`）** | **完整 W21（`steps 5→8` 约 `3.0 s/it`）** |

> \* 注：标注 `*` 的臂其 `logs/*.progress.jsonl` 被同目录后续 `nsys` 复跑覆盖（如 `w21_jf_fused_sr` 第 4 步含 `3.632 s` 采集尖峰），表中 tqdm 均速来自非 `nsys` 首次完整 `.log`；非 `nsys` 下 `w21_jf_fused_sr` 相对旧 `arm_e_jf_fused_sr` 约 **`1.42×`（tqdm 均速）/ `1.60×`（稳态步时）**，相对新 `w21_fp16_torch` 省 **`1.59 GiB`（`-27.5%`）** 峰值显存并快 **`~9%–11%`**，且 `avr_loss=0.189` 三位小数完全一致。

### 14.5 第 4 步 `nsys` 算子结构变化（`arm_e_jf_fused_sr` → `w21_jf_fused_sr`）

| 算子类别 | 基线 `arm_a`（FP16） | 基线 `arm_e`（旧 JF） | W21 `w21_jf_fused_sr` | 变化（vs 旧 JF） |
| --- | ---: | ---: | ---: | --- |
| **GPU 总耗时** | `2,865.8 ms` | `3,363.4 ms` | **`2,089.3 ms`** | **`-1,274.1 ms`（`-37.9%`）** |
| **Kernel Launches** | `12,368` | `24,324` | **`9,371`** | **`-14,953`（`-61.5%`）** |
| `jf_sm75_*_fp32` + `jf_q_fp32` | — | `551.66 ms` (`672×`) | **`0 ms` (`0×`)** | 完全清零 |
| `jf_sm75_lora_u3_e8_e8_fp16_r32` | — | `60.74 ms` (`168×`) | **`384.01 ms` (`392×`)** | 7/7 投影全命中 |
| `jf_sm75_fp_e8_fp16` | — | `26.98 ms` (`56×`) | **`185.62 ms` (`168×`)** | 全部转 FP16 |
| `jf_q_fp16` + `jf_tr_64x64_u8` | — | `22.70 ms` (`392×`) | `41.91 ms` (`504×`) | FP32 量化迁移 |
| Triton 融合非线性（4 核合计） | — | **`0 ms` (`0×`)** | **`118.63 ms` (`336×`)** | norm_mod_q `49.78`/gelu_q `33.49`/norm_mod_bwd `19.74`/gelu_bwd `15.62` |
| SM75 FA2（`self_attn` 前反向） | — | — | **`493.29 ms` (`112×`)** | fwd `176.65` (`56×`) + bwd dKdV `187.51` (`28×`) + dQ `129.13` (`28×`) |
| CUTLASS FMHA（剩余 `cross_attn`） | `1,100.28 ms` (`168×`) | `1,090.61 ms` (`168×`) | **`146.38 ms` (`84×`)** | **`-944.23 ms`**（仅剩 cross_attn：`F 43.59 + B 102.79`） |
| `cuBLAS` 小 GEMM | `768.96 ms` (`2,696×`) | `139.26 ms` (`6,588×`) | `95.93 ms` (`1,744×`) | `-43.33 ms` / `-4,844×` |
| `elem_copy_other` | `996.52 ms` (`9,504×`) | `1,471.43 ms` (`16,280×`) | **`623.47 ms` (`6,031×`)** | **`-847.96 ms`** / **`-62.9%` launches** |

### 14.6 验证状态与后续方向

- **已通过**：`tests/test_anima_w21_fp16_jetfire.py`（补丁后复跑 **`16 passed in 6.15s`**）、`tests/test_sm75_fa2_dispatch.py`（`27 passed in 4.45s`）、`tests/test_anima_w21_batch_cast_and_loss.py`（`12 passed in 9.36s`）；`ruff check --no-cache` 全绿、`git diff --check` 干净、密钥扫描零命中、`vendor trees fresh.`；5 个 W21 T10 臂全部 `RC=0`。
- **已知备注**：`tests/test_sm75_fa2_fwd_static.py:364` 存在既有期望漂移（期望默认变体 `2`，代码为 `3`，本轮未改）；`family_registry.py` 中 MOSS 默认 `attn_mode` 仍为 `"torch"`（手写 SM75 FA2 PTX 需 `mem_efficient` 生效）；运行 `pytest` 时需避免设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`（本机环境会卡死无输出）。
- **待验收项**：Anima / MOSS 100–200 步长步数收敛验证；GA102（SM86）回归；其余三族（`krea2_raw`、`z_image`、`qwen_image_2_1`）T10 短训烟测；以及 W22 候选方向（Anima 约 `~1.0 s` Host/launch 间隙与 `elem_copy_other 623.5 ms / 6,031×`、`cross_attn` CUTLASS `146.4 ms`、`self_attn` QKNorm+RoPE 融合）。

## 15. T10（SM75）千步热训练 + 全 15 题盲评验收（MOSS W20b + Anima W21，2027-01-01）

### 15.1 实验口径

- **硬件与隔离目录**：GPU 0 `Tesla T10`（SM75，UUID `GPU-82301866-a770-fb04-0535-9a40fa990311`），运行目录 `output/runs/t10_sm75_w21_1000step_20270101/`（总占盘约 `463 MiB`）。基准代码 `dev @ 766aada8`（含 W20b + W21 `5f1d4624`）。
- **数据集与共同超参**：`@yaungpeng` 50 张（MOSS 复用既有 `_moss_image.npz` + `_moss_image_te_nf4.safetensors`；Anima 于 T10 现生成 `anima_cache/`），`dim=alpha=32`、`attn_mlp`、`AdamW(betas=0.9,0.95, wd=0.01)`、`cosine`、`warmup=50`、`max_grad_norm=1.0`、`uniform`、`shift=1.0`、`weighting_scheme="none"`、`l2`、`bs=1`、`seed=42`、`max_train_steps=1000`、`fp16`、`w8a8_jetfire`、`bidirectional_int8`、`main_blocks`、`jetfire_backward_scale="fp32"`、`SR`、`fused_nonlinear`、`attn_mode="mem_efficient"`、`save_precision="fp16"`，中段不验证。
  - **MOSS 42L（W20b）**：`lr=6e-5`、`gradient_checkpointing=false`、`selective_checkpoint="retain_attention"`、`moss_triton_fusion="all"`、`dit_triton_fusion="rope"`、`moss_te_quantization="nf4"`。
  - **Anima 28L（W21）**：`lr=5e-5`、`gradient_checkpointing=true`、`selective_checkpoint="off"`、默认 `block_batch_cast` 开启。
- **推理盲评**：全 15 条 `eval_prompts_v2.txt`；MOSS `1024×1024`、`euler` 24 步、`cfg=3.0`、`flow_shift=5.0`、`uncond_skip_layers=(22,)`、`seeds=42+i`（`30/30` PNG）；Anima `896×1200`、20 步、`cfg=4.5`、`seeds=42–56`（`30/30` PNG）。

### 15.2 千步训练结果（双族均 `rc=0`，零 OOM / 零 NaN / 零回退）

| 模型族 / 路径 | 总耗时 | 稳态步时（`s20–1000` `ts` 差分中位） | 峰值 Alloc / Res | Native 核命中 / 回退 | Loss（`first50 / mid / last200`） | 产物校验 |
| --- | ---: | --- | ---: | --- | --- | --- |
| **MOSS 42L（W20b）** | `1:13:13` | **`4.328 s/it`**（均值 `4.385`，`max=5.16`） | **`9.08 / 9.55 GiB`** | `711,000`（`sm75_t=249k`, `sm75_u3=462k`, `fb=0, rej=0`） | `0.7865 / 0.7544 /` **`0.7579`**（距历史 GA102 `0.75839±0.00270` 仅 `0.0005`） | `143M / 756 keys / nonfinite=0 / 252 非零 up`（`norm=0.4413`） |
| **Anima 28L（W21）** | `57:29` | **`3.155 s/it`**（均值 `3.447`，见下述尖峰） | **`4.33 / 4.56 GiB`** | `560,000`（`sm75_t=168k`, `sm75_u3=392k`, `fb=0, rej=0`） | `0.1666 / 0.1855 / 0.2041`（50 图 × 20 轮略偏高） | `88M / 840 keys / nonfinite=0 / 280 非零 up`（`norm=0.2524`） |

> 注：T10 全程稳态温度 `75°C`、时钟 `1320–1395 MHz`；两份汇总对照整图位于 `output/runs/t10_sm75_w21_1000step_20270101/eval/{moss_t10_w20b_1000step_sheet,anima_t10_w21_1000step_sheet}.png`。

### 15.3 全 15 题盲评指标

| 模型族 | PNG 校验 | `Base vs JF1000` | `T10 vs GA102 C_s42` | Laplacian 锐度均值 | 目视结论 |
| --- | --- | --- | --- | --- | --- |
| **MOSS 42L** | `30/30`（`1024×1024`, `bad=[]`） | `MAE=22.73 / PSNR=18.13 dB` | `MAE=14.667 / PSNR=21.51 dB` | `403.59 → 159.29` | 画风迁移忠实（柔彩而非模糊）；`P08`（`MAE 33.0`）与 `P13`（`MAE 31.9`）因跨卡 `FP16 vs BF16` 构图分叉，但两版自身均干净；`P11` `OPEN` 霓虹清晰。 |
| **Anima 28L** | `30/30`（`896×1200`, `bad=[]`） | `MAE=29.655 / PSNR=15.38 dB` | 无同口径 GA102 基线 | `711.53 → 333.38` | `@yaungpeng` 风格鲜明，`P06` 拉面筷子与 `P11` `OPEN` 霓虹清晰；`P01` 右眼附近见轻度过亮光斑（与 `lr=5e-5` 末期 loss 上升一致，后续建议 `lr=3e-5–4e-5` 或减少 epoch）。 |

### 15.4 本轮发现的问题与收口

1. **已修复并通过 T10 真机验收：`inference.py --model_family anima --runtime_dtype fp16` 缺 autocast**：`Anima.forward_mini_train_dit`（`library/anima/models.py:2734`）在输入为 FP16 时自动置 `use_fp32=True` 并将激活升为 FP32，推理期无 autocast 导致 `compute_qkv` 报 `RuntimeError: expected mat1 and mat2 to have the same dtype, but got: float != c10::Half`。已在 `library/inference/generation.py` 新增 `_anima_inference_autocast` 包裹 4 处 `anima(...)` 前向（仅 `cuda + float16` 且外部未开启 autocast 时生效），并补 CPU 单测 `tests/test_anima_inference_fp16_autocast.py`；`6c61cc20` T10 直调 `inference.py`（无外层 wrapper，隔离目录 `output/runs/t10_smoke_6c61cc20_20270101/`）冒烟通过：`Base`（`rc=0`, `66s`, 相对外层 wrapper `MAE=0.0350 / PSNR=62.42 dB`）与 `JF1000 LoRA`（`rc=0`, `70s`, `MAE=0.0458 / PSNR=61.20 dB`），均 `finite=True`。
2. **已修复并通过 T10 CUDA 全量：`tests/test_sm75_fa2_fwd_static.py:364` 期望漂移**：将未传参时默认 variant 断言由 `2` 更新为 `3`（对齐 W19 `library/models/moss_image/sm75_fa2_fwd.py` 的 `_DEFAULT_VARIANT = 3`）；`6c61cc20` T10 CUDA 真机全量 `186 passed in 11.11s`（`0 failed, 0 skipped`）。
3. **已知边界：SM75（CC `7.5`）MOSS 推理拒载 NF4 TE**：`library/models/moss_image/text_encoder_runtime.py:47` 硬拒绝非原生 BF16 GPU；本次由空闲 GA102 一次性预编码 `eval_moss_conds.pt`（DiT + VAE 100% 运行于 T10）。
4. **配置提示：MOSS 默认 LoRA 配置漏掉 SM75 快路径**：`configs/methods/moss_image_lora.toml` 默认 `attn_mode="torch"`、`gradient_checkpointing=true`、`selective_checkpoint="off"`，直接沿用会落到 `~6.30 s/it`；SM75 需显式设 `attn_mode="mem_efficient"`、`gradient_checkpointing=false`、`selective_checkpoint="retain_attention"`。
5. **待定位波动**：`anima_1000` 在 `s20–1000` 内出现 `52` 次 `>4.0 s` 步时尖峰（峰值 `19.10 s`，集中于 `s532/541/542/543/569` 等），均值被拉至 `3.447 s/it`（约多耗 `4.8 min`）；因未同步采集宿主 CPU/I/O/温控监控，成因暂未定位（已排除显存泄漏）。
6. **其余待验收项**：Anima 同口径 GA102 千步基线、其余 3 族（`krea2_raw`、`z_image`、`qwen_image_2_1`）与 GA102（SM86）回归；磁盘 `/mnt/ssd` 已用 `94%`（剩 `32G`）。
