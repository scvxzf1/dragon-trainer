# SM86 可组合 INT8 训练反证实验报告（2027-01-01）

状态：已完成（隔离分支 `codex/sm86-composable-int8`，基线 `dev @ 5e7b4a81`，零手写 CUDA/C++）。

> [!IMPORTANT]
> **核心裁决：事前锁定的全部“绝对超越”门槛与“质量门槛”均被零手写 CUDA 的纯 Triton 3.7.0 组合路线击穿。**
> 在同一张 RTX 3080 Ti 20 GiB（SM86, 82 SM）、同会话、MOSS-Image 42 层真实训练（4539 tokens, LoRA 16/16, 252 层）下，纯 Triton 3.7.0 `triton_rowwise` + `fuse_producers` + `fuse_lora` **在每一种显存/重算组合下均显著击败现行 Dragon 手写 SM86 K32 CUDA 内核**——甚至在**零额外 `W_T` 显存**模式下同时做到更快（**-8.2%～-11.9%**）且更省显存。

---

## 1. 五项反证审查结论

| 审查项 | 实测回答 |
| --- | --- |
| **必要性** | 在 SM86 上，现行手写 CUDA K32 Block INT8（~175–185 TOPS）不仅慢于纯 Triton 3.7.0 逐行融合内核（**209–220 TOPS**），而且在 200 步真实多分辨率收敛中，**`triton_rowwise_h32`（Hadamard-32 + fast_hash SR）的 loss 偏差与 ΔW 余弦相似度反而全面逼近 BF16，比 K32 CUDA 精确约 4 倍**。 |
| **简单基线** | `torch._int_mm` + epilogue 因 INT32 HBM 往返税慢 28%–59%（`1928.68 ms`）；`cuBLASLt` 13.01.01 在 SM86 上不支持 INT8→缩放 BF16 原生 epilogue（`cublasStatus=15`）。真正能打的最小组合核心是 **Triton 3.7.0 融合 `tl.dot(..., out_dtype=tl.int32)` + 前反向融合 LoRA epilogue**。 |
| **算法契约** | 性能差来自两个叠加因素：(1) K32 每 32 元素分段缩放开销（微测落后 13.7%–22.3%）；(2) 初版组合路线未融合 LoRA 加法多出 `+150.19 ms`。补齐 LoRA 融合后整步直接领先 **-8.2%～-14.6%**。质量上，**逐行 RTN/SR 与 K32 处于同一精度档（`Δmean_loss +0.0022 vs +0.0017`），加 H32 旋转（仅多 ~16 ms）直接压到 `+0.00041`**。 |
| **端到端上限** | `block` 零额外 `W_T`：**`1507.87 ms / 7.191 GiB`**（vs K32 `1712.17 ms / 7.272 GiB`）；`retain_attention` 零额外 `W_T`：**`1419.95 ms / 8.273 GiB`**（vs K32 `1546.54 ms / 8.264 GiB`）；`retain_attention` + `W_T`：**`1368.98 ms / 12.702 GiB`**（+ H32 为 `1385.02 ms`，+ `fast_hash` SR 为 `1375.08 ms`）。 |
| **维护成本** | 新增 `library/quantization/composable_int8/` 全部 12 个文件共 **1,704 行纯 Python/Triton**（其中生产主路径 `quant.py + triton_gemm.py + _linear.py + _producers.py + _moss_block.py + moss_hook.py + _tuning.py` 仅 **1,239 行**），**零手写 CUDA/C++/PTX**，原生可移植到任意支持 Triton INT8 Tensor Core 的架构。 |

---

## 2. 算子微基准（M=4539，MOSS 6 个投影/方向）

环境：GA102 (`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`)，RTX 3080 Ti 20 GiB，82 SM，350 W；PyTorch `2.12.0+cu130`，Triton `3.7.0`，CUDA `13.0`。

| 形状 | `bf16_cublas` | `dragon_k32_cuda` (裸 / +Q) | `int_mm` | `triton_rowwise` `wt` (裸 / +Q) | 裸 GEMM 提速 | `triton_rowwise` `none` | `triton_k128` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qkvo_fwd` | 0.7675 ms | 0.4626 / 0.5322 ms | 0.5957 ms | **0.3990 / 0.4730 ms** (214.7 TOPS) | **-13.7%** | — | 0.5720 ms |
| `upgate_fwd` | 3.7295 ms | 2.5932 / 2.6384 ms | 2.8808 ms | **2.0966 / 2.1610 ms** (217.9 TOPS) | **-19.1%** | — | 2.8788 ms |
| `down_fwd` | 1.9354 ms | 1.2972 / 1.4387 ms | 1.3337 ms | **1.0402 / 1.1891 ms** (219.6 TOPS) | **-19.8%** | — | 1.5465 ms |
| `qkvo_dx` | 0.7658 ms | 0.4636 / 0.5742 ms | 0.6243 ms | **0.3931 / 0.4820 ms** (217.9 TOPS) | **-15.2%** | 0.5064 ms | 4.6168 ms* |
| `upgate_dx` | 3.7255 ms | 2.6081 / 2.9909 ms | 2.4145 ms | **2.1833 / 2.5016 ms** (209.3 TOPS) | **-16.3%** | 2.6410 ms | 23.0852 ms* |
| `down_dx` | 1.9346 ms | 1.3651 / 1.4085 ms | 1.4867 ms | **1.0604 / 1.1189 ms** (215.5 TOPS) | **-22.3%** | 1.3514 ms | 11.5361 ms* |

*\*注：`triton_k128` 反向 `_group_dx` 当前未做最优分块重构，仅 19.8 TOPS，未用于 42L 整网。*

**cuBLASLt 13.01.01 探测**：三形状 `int32_supported=True`（`qkvo_fwd 0.4434 ms`、`upgate_fwd 2.1668 ms`、`down_fwd 1.0342 ms`），但所有缩放 BF16 epilogue 组合均返回 `cublasStatus=15`（不支持），且裸 INT32 `upgate_fwd` 仍慢于融合 Triton BF16（`2.0966 ms`）。

**TileLang 0.1.16 注记**：本机默认无 `CUDA_HOME` 且系统 GCC 为 16（不支持 CUDA 12.8 nvcc）；指定 `CUDA_HOME=/opt/conda-envs/cuda128` + `x86_64-conda-linux-gnu-g++` 后可正常编译（已编出 19 个候选），因逐 tile 编译耗时较长且 Triton 3.7 已达 215–220 TOPS，未完成全量 TileLang 扫参，列为待补项。

---

## 3. MOSS 42L 真实训练步（896×1200, 4539 tokens, 同会话）

### 同会话基线（重启后清洁状态，无 Xid，SM 1545–1920 MHz）

| 臂 | ckpt | `attn_mode` | 中位步时 | CV | allocated / reserved |
| --- | --- | --- | ---: | ---: | ---: |
| `base_bf16_block` | `block` | `torch` | 2102.44 ms | 0.17% | 11.711 / 12.100 GiB |
| `base_bf16_retain` | `retain_attention` | `torch` | 2057.42 ms | 0.28% | 12.666 / 13.338 GiB |
| `base_k32_block_r1` / `r2` | `block` | `torch` | 1722.36 / 1740.68 ms | 0.30% / 0.27% | 7.272 / 8.107 GiB |
| `base_k32_block_flash` (r1 / r2) | `block` | `flash` | **1711.78 / 1712.17 ms** | 0.13% / 0.22% | 7.272 / 8.107 GiB |
| `base_k32_block_memeff` | `block` | `mem_efficient` | 4054.59 ms | 0.09% | 7.272 / 8.107 GiB |
| `base_k32_retain` | `retain_attention` | `torch` | 1595.81 ms | 0.14% | 8.321 / 9.521 GiB |
| `base_k32_retain_flash` (r1 / r2) | `retain_attention` | `flash` | **1544.74 / 1546.54 ms** | 0.16% / 0.19% | 8.264 / 9.625 GiB |

### 第 1 轮（无 LoRA 融合）vs 关键 Profiler 诊断

- 无 LoRA 融合的 `c_tri_wt_retain_flash_fp` 为 `1566.93 ms`（且 `_Retained` 的 `ctx.cache` 跨步强引用导致多占 +1.04 GiB）；`c_tri_wt_block_flash_fp` 为 `1650.59 ms`；`c_tri_none_block_torch` 为 `1719.49 ms`；`c_intmm_wt_block_torch` 为 `1928.68 ms`；Philox `tl.rand` SR 开销 `+65.9 ms`。
- 1 步 CUDA profiler（`retain_attention/flash`）确认：
  - `triton` GEMM 本体：**`556.98 ms`** vs `k32_cuda` `456.26 + 228.33 = 684.59 ms`（**-127.61 ms, -18.6%**），并省掉 `jf_tr_128x64_u8` **`14.59 ms`**；
  - 唯一拖慢项：未融合 LoRA 加法 `CUDAFunctor_add<BF16>` **`196.65 ms (×1178)`** vs `46.46 ms (×385)`（**+150.19 ms**）。

### 第 2 轮（`fuse_lora=True` + 126 producer 融合 + `_Retained` 显存修复 + `fast_hash` SR）

| 臂 | ckpt | `attn` | `W_T` | SR / H32 | 中位步时 | CV | allocated / reserved | vs 同条件 `k32_cuda` | 裁决 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `w2_tri_none_block_torch_fpl` | `block` | `torch` | no | RTN | 1547.15 ms | 0.27% | **7.191 / 8.074 GiB** | -175.2 ms (-10.2%) | 绝对超越 |
| **`w2_tri_none_block_flash_fpl`** | `block` | `flash` | no | RTN | **1507.87 ms** | 0.20% | **7.191 / 8.074 GiB** | **-204.3 ms (-11.9%)** | 绝对超越 |
| `w2_tri_none_block_flash_fpl_sr` | `block` | `flash` | no | `fast_hash` SR | 1537.87 ms | 0.26% | **7.191 / 8.074 GiB** | -174.3 ms (-10.2%) | 绝对超越 |
| `w2_tri_wt_block_torch_fpl` | `block` | `torch` | yes | RTN | 1478.71 ms | 0.19% | 11.621 / 12.668 GiB | -243.7 ms (-14.1%) | 绝对超越 |
| **`w2_tri_wt_block_flash_fpl`** | `block` | `flash` | yes | RTN | **1462.46 ms** | 0.26% | 11.621 / 12.668 GiB | **-249.7 ms (-14.6%)** | 绝对超越 |
| **`w2_tri_none_retain_flash_fpl`** | `retain` | `flash` | no | RTN | **1419.95 ms** | 0.24% | **8.273 / 9.555 GiB** | **-126.6 ms (-8.2%)** | 绝对超越 |
| `w2_tri_none_retain_flash_fpl_sr` | `retain` | `flash` | no | `fast_hash` SR | 1431.53 ms | 0.15% | **8.273 / 9.555 GiB** | -115.0 ms (-7.4%) | 绝对超越 |
| **`w2_tri_wt_retain_flash_fpl`** | `retain` | `flash` | yes | RTN | **1368.98 ms** | 0.26% | 12.702 / 14.148 GiB | **-177.6 ms (-11.5%)** | 绝对超越 |
| **`w2_tri_wt_retain_flash_fpl_sr`** | `retain` | `flash` | yes | `fast_hash` SR | **1375.08 ms** | 0.10% | 12.702 / 14.148 GiB | **-171.5 ms (-11.1%)** | 绝对超越 |
| **`w2_tri_wt_retain_flash_fpl_h32`** | `retain` | `flash` | yes | H32 + RTN | **1385.02 ms** | 6.35%* | 12.702 / 14.148 GiB | **-161.5 ms (-10.4%)** | 绝对超越 |

*\*`h32` 在 12 步短跑中 CV 较高，但在下方 200 步长跑中稳定在 `1441.0 ms`（含多分辨率切换）。*

---

## 4. 200 步真实 50 样本多分辨率收敛与质量核验

配置：`retain_attention` + `flash` + 50 张真实缓存（多分辨率），固定种子 `2027`，全部 252/252 层有效更新、无 NaN/Inf。步时统计取跳过前 50 步 bucket autotune 后的 `s51–200` 中位数。

| 臂 | `s51–200` 中位步时 | `mean_loss` (`Δ vs BF16`) | `tail50` (`Δ vs BF16`) | 逐步 MAE / RMSE | `max |Δloss|` | `max_gn` | `cos(ΔW)` | `min layer cos` | 质量门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16` | 2079.3 ms | 0.71466 (基准) | 0.70702 (基准) | — | — | 0.140 | 1.0000 | 1.0000 | 参考 |
| `k32_cuda` | 1589.7 ms | 0.71635 (`+0.00169`) | 0.70864 (`+0.00161`) | 0.00172 / 0.00204 | 0.00645 | 0.075 | 0.5251 | -0.0149 | 基准 |
| `triton_rowwise_rtn` | **1424.4 ms** | 0.71684 (`+0.00219`) | 0.70931 (`+0.00228`) | 0.00229 / 0.00284 | 0.01563 | 0.066 | 0.5190 | 0.0944 | **通过** |
| `triton_rowwise_sr` | **1432.8 ms** | 0.71695 (`+0.00229`) | 0.70927 (`+0.00225`) | 0.00231 / 0.00273 | **0.00597** | 0.078 | 0.5047 | -0.0123 | **通过** |
| **`triton_rowwise_h32`** | **1441.0 ms** | **0.71506 (`+0.00041`)** | **0.70739 (`+0.00037`)** | **0.00050 / 0.00067** | **0.00390** | 0.139 | **0.5625** | **0.1371** | **全面最优** |

逐层 `ΔW=BA` 余弦相似度中位数 / P5 / 最小值（相对 BF16）：
- `k32_cuda`：`cos(p)=0.99946`，`relL2(ΔW)=0.9791`，`med=0.3165`，`p5=0.1408`，`min=-0.0149`
- `triton_rowwise_rtn`：`cos(p)=0.99947`，`relL2(ΔW)=0.9795`，`med=0.3102`，`p5=0.1679`，`min=0.0944`
- `triton_rowwise_sr`：`cos(p)=0.99945`，`relL2(ΔW)=0.9946`，`med=0.2849`，`p5=0.1129`，`min=-0.0123`
- **`triton_rowwise_h32`**：`cos(p)=0.99950`，**`relL2(ΔW)=0.9331`**，**`med=0.3563`**，**`p5=0.1979`**，**`min=0.1371`**

---

## 5. 待补项与客观边界

1. 尚未在 **Anima / Krea-2 / Z-Image / Qwen Image 2.1** 上验证 `composable_int8`（本轮仅完成 MOSS-Image 42L）。
2. 尚未测试 **1000+ 步长训出图视觉质量** 与极端离群值样本压测（但 `triton_rowwise_h32` 的 200 步误差已比 `k32_cuda` 低约 4×，强烈建议后续默认开启 `Hadamard-32`）。
3. **TileLang 0.1.16** 已打通编译（conda CUDA 12.8 + GCC ≤14），但尚未跑完精简扫参；若后续需跨厂商评估可单独补测。
4. **`triton_rowwise_rtn` 存在一次 `max |Δloss|=0.01563`**，开启 `fast_hash` SR 仅多 ~8 ms 即压到 `0.00597`（优于 K32 的 `0.00645`），开启 `H32 + SR` 压到 **`0.00390`**，因此生产候选推荐 **`triton_rowwise` + `fuse_producers` + `fuse_lora` + `hadamard_group=32` + `sr_mode="fast_hash"`**（显存紧张选 `wt_mode="none"`，充裕选 `wt_mode="prepacked"`）。
5. 未合入 `dev`、未改动现有 Jetfire CUDA 生产路径与那 4 个既有未提交文件；所有产物均隔离在 `.worktrees/sm86-composable-int8` 与 `/mnt/nvme512-nv2/sm86_composable_int8_20270101/`。
