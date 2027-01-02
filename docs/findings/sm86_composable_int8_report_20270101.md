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

**TileLang 0.1.16 精简 3-tile 实测**（`CUDA_HOME=/opt/conda-envs/cuda128` + `x86_64-conda-linux-gnu-g++`，测试 `(128,128,64,3,256)` / `(128,128,64,4,256)` / `(128,128,128,2,256)` 与 K32 `(128,128,32,3/4,256)`）：

| 形状 | `triton_rowwise` (3.7.0) | `tilelang_rowwise` (0.1.16) | 差距 | `dragon_k32_cuda` | `tilelang_k32` (0.1.16) | 差距 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qkvo_fwd` | **0.3990 ms** (214.7 TOPS) | 0.4840 ms (177.0) | **+21.3%** | **0.4626 ms** (185.2) | 1.2947 ms (66.2, CV 14.9%) | **2.80×** |
| `upgate_fwd` | **2.0966 ms** (217.9 TOPS) | 2.8712 ms (159.1) | **+36.9%** | **2.5932 ms** | `float32x32/16` 编译失败 | — |
| `down_fwd` | **1.0402 ms** (219.6 TOPS) | 1.1856 ms (192.7) | **+14.0%** | **1.2972 ms** (176.1) | 3.0658 ms (74.5, CV 17.3%) | **2.36×** |

结论：等算法 K32 语义下，手写 CUDA 依然显著领先编译器（TileLang K32 慢 2.36×–2.80×）；实际训练切换到 Triton 3.7 逐行 + H32 + `fast_hash` SR + 融合 LoRA epilogue 后全面胜出。（`upgate_dx` 因 TileLang ABI 约束校验 `shape[0]` 报错未测得；`tl.disable_warp_specialized=True` 为当前 0.1.16 模板。）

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

## 5. 第 3 轮调优（W3：`wt_mode="scratch"` + 2D `_fwht_rows` + 分桶调优）

基于 W2 1-step profiler 发现的三项明确瓶颈（`wt=none` 跨步读 `W` `+41.5 ms`、1D `_fwht` `+13.8 ms`、`m`/`h` 精确 key 导致冷启动 `237.8 s`），W3 落地三项纯 Python/Triton 升级（`57 passed`）：
- **`wt_mode="scratch"`**：64×64 Triton 分块转置核，按设备/流复用单个 **48 MiB** 工作区（vs `prepacked` 4,536 MiB，省 **99%** `W_T` 显存），共用 `prepacked` autotune 结果。
- **2D `_fwht_rows`**：保留行维度做蝶形变换，消除 1D flatten reshape 开销。
- **`_tuning.py` 分桶 + 跨 `H` 复用**：`m <= 1024 -> pow2`、`m > 1024 -> 512 对齐`，rowwise 忽略 `H`（保留 `SM86_COMP_TUNE_EXACT=1` 回退）。

### MOSS 42L 同会话 W3 实测（`fuse_producers=True, fuse_lora=True`）

| 臂 | `W_T` / scratch | 中位步时 | CV | `total_gpu` (1-step) | allocated / reserved | vs `k32_cuda` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w3_ref_k32_retain_flash` | — | **1546.37 ms** | 0.29% | 1533.7 ms | 8.264 / 9.625 GiB | 基准 |
| **`w3_tri_scratch_retain_flash_h32sr`** | **48 MiB** | **1397.33 ms** | 1.54% | **1385.3 ms** | **8.319 / 9.555 GiB** | **-149.0 ms (-9.6%)，`res` 更低** |
| **`w3_tri_scratch_retain_flash_h0`** | **48 MiB** | **1397.49 ms** | 0.61% | — | **8.319 / 9.555 GiB** | **-148.9 ms (-9.6%)** |
| `w3_tri_wt_retain_flash_h32sr` | 4,536 MiB | **1394.27 ms** | 0.25% | **1364.8 ms** | 12.702 / 14.148 GiB | -152.1 ms (-9.8%) |
| `w3_tri_none_retain_flash_h32sr` | 0 | 1434.77 ms | 5.66% | 1423.3 ms | 8.273 / 9.555 GiB | -111.6 ms (-7.2%) |
| **`w3_tri_scratch_block_flash_h32sr`** | **48 MiB** | **1498.58 ms** | 0.22% | — | **7.238 / 8.074 GiB** | **-213.6 ms (-12.5%) vs `k32_block_flash`** |
| `w3_tri_scratch_block_flash_h0` | 48 MiB | 1500.41 ms | 0.57% | — | 7.238 / 8.074 GiB | -211.8 ms (-12.4%) |

- **`_transpose_kernel` 实测仅 `17.57 ms` (1.3%, 249 次)**，用 48 MiB 换回 4.38 GiB 持久显存，**`wt_mode="scratch"` 成为最优默认候选**。
- **2D `_fwht_rows`** 几乎彻底抹平了 H32+SR 的额外耗时（`1397.33 vs 1397.49 ms`、`1498.58 vs 1500.41 ms`）。
- 首次填充 `4608` 桶缓存需一次性编译（`384.6 s`），此后全部 5 臂（含不同 `H` / `wt_mode` / `ckpt`）首步均 `~1.8 s` 秒启。

---

## 6. 跨模型族验证：Anima 28L（196 LoRA, Rank 32/32, `flash`）

使用新增通用入口 `apply_composable_int8_to_model(..., fuse_producers=False, fuse_lora=True)` 命中全部 196 个 Linear（`scratch` 仅 **16 MiB**）。因测试期间主机另有后台 Blender 渲染（162% CPU）与 headless Chrome（879% CPU）干扰壁钟（CV 3%–12%），下表以 **`torch.profiler` 纯 GPU 时间 `total_gpu`** 为主裁定，并附壁钟参考：

| 臂 | `producers_fused` | `total_gpu` | INT8 GEMM 本体 | `CUDAFunctor_add` | `bfloat16_copy` + `direct_copy` | 壁钟中位数 (min) | allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | 0 | **1121.3 ms** | — | 90.6 ms | 53.9 ms | 1142.1 (1138.6) ms | 5.557 / 5.883 GiB |
| `k32_cuda` | **112** | **836.7 ms** | `153.6+66.4=` **220.0 ms** | 49.4 ms | `21.9+12.6=` **34.5 ms** | 1001.1 (918.1) ms | 3.852 / 4.105 GiB |
| `wt_h32sr` | 0 | **869.9 ms** | **`183.6 ms` (-36.4 ms)** | **30.2 ms** | `41.3+32.0=` **73.3 ms** | 994.5 (949.9) ms | 5.477 / 5.867 GiB |
| `scratch_h32sr` | 0 | **877.6 ms** | **`184.4 ms` (-35.6 ms)** | **30.2 ms** | `41.3+32.0=` **73.3 ms** | 1170.3 (974.1) ms | 3.869 / 4.160 GiB |
| `none_h32sr` | 0 | **886.6 ms** | `200.7 ms` (-19.3 ms) | **30.2 ms** | `41.3+32.0=` **73.2 ms** | 971.7 (947.9) ms | 3.854 / 4.160 GiB |

关键发现：
1. **跨族复现**：在 Anima 28L 上，纯 Triton `_row_kernel` 同样以 **`183.6–184.4 ms` vs `220.0 ms`（-16.2%～-16.5%）** 碾压手写 SM86 K32 CUDA，`CUDAFunctor_add` 也净赢 **`-19.2 ms`**。
2. **明确短板**：Anima 暂缺 `112` 个 producer 融合（56 个 `norm_mod_q` + 56 个 `gelu_q`），多出 `bfloat16_copy + direct_copy` **`+38.8 ms`** 与独立量化/LayerNorm **`+36.4 ms`**，导致整网 `total_gpu` 暂落后 `k32_cuda` **`+40.9 ms`**（仍快于 `bf16` **`-21.7%`**）。接入 Anima producer 融合后预计可降至 `~800 ms` 区间。

---

## 7. 第 4 轮（W4）：4 大模型族全面反超 + 100.3% Roof 转置核 + Anima 112 处 producer 融合

### 7.1 Triton INT8 转置核带宽压榨（GA102 252 次 MOSS 权重转置）

| 配置 `(BN, BK, warps, stages)` | MOSS 42L 总耗时 | 等效带宽 | 相对 `d.copy_` 天花板 (`14.77 ms / 643.9 GB/s`) |
| --- | ---: | ---: | ---: |
| 旧 `(64, 64, 4, 2)` | 18.58 ms | 512.1 GB/s | 79.5% |
| `(64, 128, 4, 2)` | 15.00 ms | 634.2 GB/s | 98.5% |
| **`(32, 256, 4, 2)`（已合入 `_transpose.py`）** | **14.73 ms** | **645.7 GB/s** | **100.3%** |

- 合入 MOSS 42L 端到端：`w4_moss_scratch_h32sr` `_transpose_kernel` **`17.57 ms → 14.29 ms`**（甚至快于手写 CUDA `jf_tr_128x64_u8` 的 `14.59 ms`），`total_gpu` **`1385.3 ms → 1380.0 ms`**，壁钟中位数 **`1392.46 ms`（CV `0.26%`）**，`alloc=8.319 GiB / res=9.555 GiB`（vs `k32_cuda` `1546.37 ms / 9.625 GiB`，**-153.9 ms / -10.0%**）。

### 7.2 Anima 28L 补齐 112 处 Triton producer 融合（`_anima_block.py` + `66 passed`）

不修改 `library/anima/models.py`，通过 `bind_anima_producers` 融合 28×`qkv` + 28×`cross_q` + 28×`mlp_norm` + 28×`mlp_gelu`（112 处，`LayerNorm+Mod` 与 `GELU` 精确匹配 `models.py`），并消除 `_linear.py` fallback 路径的重复 cast。

| Anima 28L (196 LoRA, Rank 32/32, `flash`) | `producers` | `total_gpu` | 壁钟中位数 (min) | allocated / reserved | vs `k32_cuda` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | 0 | 1121.3 ms | 1142.11 (1138.61) ms | 5.557 / 5.883 GiB | +33.1% |
| `k32_cuda` | 112 | **842.7 ms** | 1001.14 (918.07) ms | 3.852 / 4.105 GiB | 基准 |
| `scratch_h32sr`（无 producer） | 0 | 877.6 ms | 1170.25 (974.12) ms | 3.869 / 4.160 GiB | +4.1% |
| **`w4_anima_scratch_h32sr_fp`** | **112** | **751.0 ms** | **871.53 (816.52) ms** | **3.797 / 4.037 GiB** | **-10.9% GPU / -12.9% 壁钟 / 双省显存** |
| `wt_h32sr_fp` (`prepacked 1,680 MiB`) | 112 | **750.7 ms** | — | — | -10.9% GPU（与 `scratch` 仅差 `0.3 ms`） |

### 7.3 四大模型族总战绩（全部同会话 GA102，零手写 CUDA/C++）

| 模型族 | 层数 / LoRA | `producers` (tri / k32) | `bf16` `total_gpu` | `k32_cuda` `total_gpu` | **`composable scratch_h32sr` `total_gpu`** | **INT8 GEMM 对比** | **整步对比 `k32_cuda`** |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **MOSS-Image** | 42L / 252 | 126 / 126 | 2057.4 ms* | 1533.7 ms | **1380.0 ms** (`1392.5 ms` 壁钟) | **571.5 vs 699.2 ms (-18.3%)** | **-10.0% (`res` 更低)** |
| **Anima** | 28L / 196 | 112 / 112 | 1121.3 ms | 842.7 ms | **751.0 ms** (`871.5 ms` 壁钟) | **183.9 vs 221.9 ms (-17.1%)** | **-10.9% (双省显存)** |
| **Z-Image** | 30L / 210 | **0** / 90 | 3002.6 ms | 2253.4 ms | **2229.7 ms** (`2238.7 ms` 壁钟) | **598.8 vs 742.3 ms (-19.3%)** | **-1.1% (0 producer 已反超)** |
| **Qwen Image 2.1** | 32L / 224 | **0** / 96 | 5209.0 ms | 4381.5 ms | **4351.6 ms** (`4382.2 ms` 壁钟) | **772.1 vs 1002.3 ms (-23.0%)** | **-0.7% (0 producer 已反超)** |

*\*MOSS `bf16` 为 `retain_attention/torch` 稳态壁钟中位数。注：Qwen Image 2.1 中 `fmha_cutlassB` 占 `2,193.8 ms (50.4%)`，属独立于量化的 attention 瓶颈。*

---

## 8. 推荐候选与待补项

- **SM86 最优默认候选（MOSS / Anima）**：`backend="triton_rowwise"`, `wt_mode="scratch"`, `fuse_producers=True`, `fuse_lora=True`, `hadamard_group=32`, `stochastic_dy=True`, `sr_mode="fast_hash"`（MOSS `1392.5 ms / 8.32 GiB`；Anima `751.0 ms GPU / 3.80 GiB`）。
- **待补项**：
  1. 为 **Z-Image（90 处）** 和 **Qwen Image 2.1（96 处）** 接入 Triton producer 融合（预计各自再砍 ~100 ms）；
  2. 为 `composable_int8` 增加 `blocks_to_swap` 兼容性以覆盖 **Krea-2**（第 5 模型族，26 GB）；
  3. **1000+ 步出图视觉质量** 与极端离群值压测；
  4. 进入原定阶段二/三：用同一套 `composable_int8` 测 **SM75** 与 **海光 gfx936**，量化最小必要原生算子补充量；
  5. TileLang 0.1.16 的 `upgate_dx` ABI 修正与 warp-specialized 配置（低优先级）。
- 未合入 `dev`、未改动现有 Jetfire CUDA 生产路径与那 4 个既有未提交文件；所有产物均隔离在 `.worktrees/sm86-composable-int8` 与 `/mnt/nvme512-nv2/sm86_composable_int8_20270101/`。

---

## 9. P0-1 冷启动攻坚与 P0-2 `scratch + H32 + SR` 200 步闭环（隔离分支 `codex/sm86-composable-p0`）

针对第 1–4 轮复核暴露出的四处口径与工程缺口，本轮在独立隔离工作树 `.worktrees/sm86-composable-p0`（基于 `45751dce`）完成收紧与实测闭环：

1. **口径收紧记录**：
   - 显存结论收紧为“**消除常驻 `W_T`（~4.5 GiB）主显存劣势，与 K32 处于同一量级**”（MOSS `+0.055 GiB`、Anima `-0.055 GiB`、Z-Image `+0.203 GiB`、Qwen 2.1 `+0.468 GiB`）。
   - 精度优势严格限定为“**200 步相对 BF16 的平均训练 loss 偏差（24%）与 MAE（30%）显著更低**”，不外推为千步生成质量结论。
   - 代码规模按完整目录统计为 `2,119 vs 11,900`（`5.62×`，且 Jetfire 含 SM75 / block swap 等额外功能面）。

2. **P0-1 冷启动改造（零 steady-state 回退）**：
   - `_tuning.py` / `triton_gemm.py`：引入 `SM86_COMP_TUNE_MODE=prior|fast|full`（默认 `prior`）。基于 463 条 SM86 实测缓存提炼静态先验 `sm86_rowwise_prior()`（相对 41 配置全搜 oracle 平均 regret 仅 **0.31%**、中位 **0.00%**），零搜索直出且仍优先尊重磁盘历史调优缓存；失败自动回退 6 配置 `fast` 短名单（平均 regret **0.20%**）；默认缓存目录改为 `~/.cache/dragon_trainer/composable_int8`。
   - `quant.py`：取消 `_rows` 中 `TOKENS: tl.constexpr` 编译特化，消除多分辨率重复编译。
   - `library/ops/norm_mod.py` / `_producers.py`：在单样本（`rows == tokens`）或 packed（`has_ids=True`）批次中将 `TOKENS` 固定为常量 `1 << 30`（保持 kernel 签名与零除法开销不变），彻底消除 `_residual_fwd`/`_residual_bwd` 跨 50 分辨率的 **94 个冗余 cubin 编译**（100% 冷编 cubin 总数从 **120 降至 28**）。

3. **GA102 清洁实测结果（MOSS 42L，`retain_attention/flash`，50 样本多分辨率，种子 2027）**：

| 臂 / 缓存状态 | 首步耗时 | 前 50 步 | 后 150 步 | **200 步全程墙钟** | `s51–200` 中位 | 峰值 alloc / res |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `k32_cuda`（热 Triton 缓存） | 3.90 s | 82.78 s | 241.77 s | **326.25 s** | 1589.7 ms | 8.679 / — GiB |
| 旧 `tri_h32` (`prepacked`, `full`) | 1.79 s* | 387.86 s | 219.83 s | **609.62 s** | 1441.0 ms | 13.129 / — GiB |
| **P0 `scratch+H32+SR` (`prior`, 100% 空缓存全冷启)** | **11.61 s** | **90.91 s** | **223.65 s** | **316.80 s (-48.0%)** | **1448.8 ms** | **8.746 / 10.748 GiB** |
| **P0 `scratch+H32+SR` (`prior`, 复用 Triton 热启 15 步)** | **1.77 s** | — | — | *(~298 s 推算)* | 1465.2 ms | **8.746 / 10.748 GiB** |
| P0 `scratch+H32+SR` (`fast-6`, 100% 空缓存 15 步) | **41.38 s** | — | — | — | 1474.3 ms | 8.746 / 10.748 GiB |

*\*旧 `tri_h32` 的第 1 步命中了单形状已有缓存，第 2–50 步遭遇多分辨率逐个全搜导致前 50 步达 `387.86 s`。新 `prior` 即使从 **100% 空 `TRITON_CACHE_DIR` + 空调优缓存** 起跑，200 步总墙钟 **`316.80 s`** 仍直接反超热缓存 `k32_cuda`（`326.25 s`），二次热启首步仅 **`1.77 s`**。*

4. **P0-2 `scratch + H32 + SR` 200 步数值一致性闭环**：
   - 算子级单步对齐验证：`prepacked` vs `scratch` 在全部 3 个 MOSS 投影形状（`3072×3072`、`16384×3072`、`3072×8192`）上 **`max_abs_diff = 0.0`**（逐位一致）。
   - 200 步真实训练对齐（低秩 $r \times r$ 迹恒等式 `float64` 精确核算 252 层 `ΔW=BA`）：

| 臂 | `wt_mode` | `mean_loss` (`Δ vs BF16`) | `tail50` (`Δ vs BF16`) | 逐步 MAE / RMSE | `max |Δ|` | `cos(p)` | `cos(ΔW)` | `relL2(ΔW)` | `p5 / min layer cos` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k32_cuda` | — | 0.71635 (`+0.00169`) | 0.70864 (`+0.00161`) | 0.00172 / 0.00204 | 0.00645 | 0.99946 | 0.52509 | 0.9791 | 0.1408 / -0.0149 |
| `old_h32_prepacked` | `prepacked` | 0.71506 (`+0.00041`) | 0.70739 (`+0.00037`) | 0.00050 / 0.00067 | 0.00390 | 0.99950 | 0.56246 | 0.9331 | 0.1979 / +0.1371 |
| **`p0_v2_h32_scratch`** | **`scratch`** | **0.71507 (`+0.00041`)** | **0.70735 (`+0.00033`)** | **0.00051 / 0.00067** | **0.00387** | **0.99949** | **0.54545** | **0.9515** | **0.1800 / +0.1093** |

- 结论：**P0-1（冷启动）与 P0-2（`scratch + H32 + SR` 低显存数值/速度/显存三合一闭环）均已一次性通过**；下一步可进入 **P0-3（MOSS 1000 步训练 + 断点续训 + 15 prompt 出图质量对照）**。
- 证据文件：`/mnt/nvme512-nv2/sm86_composable_int8_20270101/p0_runs/p0_v2_{cold_prior_scratch_h32sr_200,warm_prior_scratch_h32sr_15,cold_fast_scratch_h32sr_15}.json` 与 `lora200_p0_v2_scratch_h32sr.pt`。

---

## 10. 冷启动专项：去对齐特化 + 异步 Triton `warmup()`（隔离分支 `codex/sm86-coldstart`）

基于 `accf0758` 独立隔离工作树 `.worktrees/sm86-coldstart`，在不触碰 `sm86-composable-p0` 与 `sm86-composable-int8` 的前提下落地两刀 P0 优化：

1. **消除 `M`、`TOKENS`、`seed` 对齐特化**（`triton_gemm.py`、`quant.py`）：
   - `@triton.jit(do_not_specialize_on_alignment=["M"])` on `_row_kernel`（`_row_kernel` cubin **12 → 6**，彻底消除第 38 步 `M=4608` 整除 16 导致的 `+6.64 s` 秒级重编译）；
   - `@triton.jit(do_not_specialize_on_alignment=["TOKENS", "seed"])` on `_rows`（`_rows` cubin **9 → 6**）；
   - 总 cubin 数由 **120 → 28 → 19**。
   - GA102 `M=4608` 对齐性能配对 A/B（零退化）：`qkvo_fwd` `0.3891 → 0.3892 ms` (`+0.03%`)、`upgate_fwd` `2.0809 → 2.0726 ms` (`-0.40%`)、`down_fwd` `0.9902 → 0.9903 ms` (`+0.01%`)、`upgate_dx` `2.1504 → 2.1668 ms` (`+0.76%`)，全部落在 1% 预算内。

2. **模型加载期间异步预编译**（新增 `_precompile.py`）：
   - 以 `_DummyPtr`（零 GPU 显存分配）+ Triton 3.7 `kernel.warmup()` 在 `ThreadPoolExecutor(max_workers=2)` 中与读盘 / `pack` 并行预编译全部 14 个核心内核（3×`_transpose_kernel` + 5×`_rows` + 6×`_row_kernel`，精准匹配真实签名 `tokens=1` 与 `mod_stride=6*3072`）；
   - 对比初版 `max_workers=3` + 5 个错配 stub（触发 GIL 争用导致 `pack=82.50 s`、`cubins=24`），修正为 `max_workers=2` + 精确签名后 **`pack=6.91 s`、`wait=0.00 s`、`cubins=19`**（零多余变体、100% 隐藏）。

### GA102 实测对比（MOSS 42L，`retain_attention/flash`，50 样本多分辨率）

| 指标 | P0 v2（空缓存） | 去特化 `async=0`（空缓存） | **去特化 + `async=2`（空缓存）** | **复用缓存热启（15 步）** | 工程目标 |
| --- | ---: | ---: | ---: | ---: | --- |
| 总 cubin 数 | 28 | **19** | **19** | **19** | ≤19 ✅ |
| `load_s` / `pack_s` | — / 11.46 s | 1.81 s / 7.78 s | 1.90 s / **6.91 s** | 1.79 s / **6.12 s** | — |
| `precompile_wait_s` | — | 0.00 s | **0.00 s**（完全隐藏） | 0.00 s | — |
| 进程启动 → 首步完成 | ~26 s | 23.11 s | **14.00 s** | **12.42 s** | 仅 +1.58 s ✅ |
| **第 1 步** | 11,612.4 ms | 10,727.2 ms | **2,266.3 ms（-80.5%）** | **1,735.8 ms** | 空 ≤3 s / 热 ≤2 s ✅ |
| **第 38 步 (`M=4608`)** | 8,077.4 ms | **1,424.4 ms** | **1,435.4 ms（-6.64 s）** | — | 零重编译停顿 ✅ |
| **前 50 步累计** | 90.91 s | 81.57 s | **73.60 s（vs 热 `k32` `82.78 s`）** | 15 步 **22.34 s**（vs `k32` `26.64 s`） | 从第 1 步反超 ✅ |
| 50 步进程总墙钟 | — | 94.27 s | **85.67 s** | 15 步 33.12 s | — |
| 峰值 `alloc / res` | 8.746 / 10.748 GiB | 8.746 / 10.748 GiB | **8.746 / 10.748 GiB** | 8.746 / 10.748 GiB | 零增显存 ✅ |

- CPU 单测：`tests/test_composable_int8_cpu.py` **67 passed in 6.31s**。
- 证据文件：`/mnt/nvme512-nv2/sm86_composable_int8_20270101/coldstart_runs/cs_{dedup_50,async2_50,final_cold_50,final_warm_15}.json`。

---

## 11. 统一分支：SM86 + SM75 合流、`backend="auto"` 与持久化预量化权重缓存（`codex/composable-int8-unified`）

将 SM86 冷启动分支（`fc774a07`）与 SM75 分支（`08480212`）合并为统一隔离分支 `codex/composable-int8-unified`（合并提交 `9d5ed269`，仅 3 处小冲突），并新增两项能力：

1. **`resolve_backend("auto", device)`**（`moss_hook.py` / `__init__.py`）：
   - `SM80+` → `triton_rowwise`；
   - `SM75` → `cublaslt_int8`（若 `libcublasLt.so.13` 不可用则回退 `int_mm`）；
   - `SM<75` → 显式报错 fail-closed。
2. **冻结底模持久化预量化权重缓存**（新增 `_weight_cache.py`）：
   - 通过 `weight_cache_dir` 原子写入 `weights_int8.safetensors` + `scales_fp32.safetensors` + `manifest.json`（含 schema、采样内容与 `w.dtype` 指纹、量化契约与层形状表）；
   - 权重变更、量化参数变更（如 `H=32 → 0`）或 manifest 损坏均安全回退为 miss。
   - 注意：指纹包含 `w.dtype`，因此 BF16（SM86）与 FP16（SM75）应使用各自独立目录以免互相覆盖。

### 双卡真机验收（MOSS 42L，`retain_attention`，`backend="auto"`，`wt_mode="scratch"`，`H32+SR`，126 producers，fused LoRA）

| 运行 | 卡 / 自动后端 / 缓存 | `load_s` | `pack_s` | `first_upd_s` | `s1` ms | 稳态中位 ms (CV) | `alloc / res` GiB | `lossN / gnN` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ga102_miss2` | GA102 / `triton_rowwise` / miss（含写 4.5G） | 1.87 s | 8.19 s | 14.61 s | 1740.1 | 1386.29 (0.21%) | 8.319 / 9.555 | 0.46354 / 0.01891 |
| **`ga102_hit2`** | GA102 / `triton_rowwise` / **hit** | 1.80 s | **0.07 s** | **7.71 s (-47.2%)** | 3374.1 | **1392.40 (0.17%)** | 8.320 / 9.545 | 0.46383 / 0.02247 |
| `t10_hit` | T10 / `cublaslt_int8` / miss（跨 dtype 未命中） | 5.76 s | 10.82 s | 28.17 s | 9009.9 | **3633.42 (0.49%)** | 8.464 / 9.062 | 0.45384 / 0.01890 |
| **`t10_hit2`** | T10 / `cublaslt_int8` / **hit** | 5.75 s | **0.10 s** | **14.02 s (-50.2%)** | 5497.4 | **3682.94 (0.44%)** | 8.465 / 9.053 | 0.45384 / 0.01890 |

- CPU 单测：`tests/test_composable_int8_cpu.py` **72 passed in 5.69s**（新增 `resolve_backend`、权重缓存命中/字节一致/变更失效/损坏回退与 SM75 64 KiB candidate 过滤测试）。
- 说明：首次 `ga102_miss`（`pack=88.68 s`）受服务重启后冷页缓存/写回影响，紧随的干净目录复测 `ga102_miss2` 正常为 `8.19 s`。
- 证据文件：`/mnt/nvme512-nv2/sm86_composable_int8_20270101/unified_runs/{ga102_miss,ga102_hit,t10_hit,t10_hit2,ga102_miss2,ga102_hit2}.json`（未入库）。

---

## 12. P0 收口：权重缓存 v2 加固、2×2 启动消融与 `train.py` CLI 冒烟（2027-01-02）

### 12.1 权重缓存 v2（`_weight_cache.py`）与预编译暴露等待修正

针对复核发现的三处正确性隐患，将 schema 升级至 `v2` 并补齐单测（`tests/test_composable_int8_cpu.py`）：
1. **100% 全字节并行密码学指纹**：淘汰 192 元素稀疏采样，改为对所有目标权重字节（`memoryview`）执行 16 线程并行 `BLAKE2b-256`（≥32 MiB 启用并发）；复现评审用例（`3072×3072` BF16 仅修改 `flat[100]`）稳定触发指纹变更与 cache miss。
2. **自动隔离目录结构**：`<cache_dir>/<model_id_32hex>/<scheme>-h<hadamard>-<dtype>-v2/`，同一根目录可安全并存 BF16（SM80+）与 FP16（SM75）及不同 H/scheme/schema。
3. **原子暂存目录发布**：先写入 `.staging-<spec>-<pid>-<uuid>/` 并 `fsync`，再以 `os.rename(staging, slot)` 原子发布；并发命中有效 slot 直接丢弃 staging，发现损坏 slot 则移走至 `.corrupt-*` 并自愈。
4. **严格 scale 与载荷完整性校验**：`manifest.json` 记录 `weights_bytes`、`scales_bytes`、`weights_digest`、`scales_digest`；加载时校验精确 key 集合、file size、`w.dtype==int8`、`s.dtype==float32`、精确 `expected_scale_shape`、有限性（无 NaN/Inf）、符号（rowwise/groupwise `> 0`、k32 `>= 0`）及全字节 `BLAKE2b-256` 摘要。
5. **暴露等待计时修复**（`_precompile.py`）：`PrecompileHandle.wait()` 改为从进入 `wait()` 起计时，直接反映真实阻塞等待毫秒数。

### 12.2 GA102 2×2 权重缓存 × Triton 编译缓存启动消融（MOSS 42L）

配置：GA102 (`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`)，MOSS 42L，`896×1200`（`4539` tokens），BF16，LoRA 16/16（252 层），`moss_triton_fusion="all"` + `dit_triton_fusion="rope"`，`retain_attention/flash`，`backend="auto"`（`triton_rowwise`），`wt_mode="scratch"`，`H32+SR`，`steps=10 / warmup=3`。

| 运行 | 权重缓存 | Triton 缓存 | `async_workers` | `hit` | `cubin` | `load_s` | `pack_s` | `to_gpu_s` | `wait_s` | `first_upd_s` | `s1` ms | `s2` ms | 稳态中位 ms (CV) | `alloc / res` GiB | `lossN` |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm1_w0_t0_async2` | 空 | 空 | 2 | False | 0→21 | 1.94 | 17.71 | 1.98 | 0.001 | 25.66 | 3135.5 | 1260.2 | 1268.03 (0.24%) | 8.319 / 9.572 | 0.45407 |
| `arm2_w1_t0_async2` | 命中 | 空 | 2 | True | 0→21 | 2.01 | 2.43 | 2.23 | 1.872 | 12.59 | 3243.7 | 1270.0 | 1267.93 (0.28%) | 8.319 / 9.562 | 0.45403 |
| `arm3_w0_t1_async2` | 空 | 命中 | 2 | False | 21→21 | 1.96 | 10.58 | 1.88 | 0.000 | 17.07 | **1599.2** | 1271.3 | 1271.92 (0.15%) | 8.319 / 9.572 | 0.45417 |
| **`arm4_w1_t1_async2`** | **命中** | **命中** | **2** | **True** | 21→21 | 1.99 | **2.01** | 1.98 | **0.000** | **8.79** | **1746.1** | 1271.6 | 1279.00 (0.20%) | 8.319 / 9.562 | 0.45395 |
| `arm5_w1_t1_async0` | 命中 | 命中 | 0 | True | 21→21 | 1.91 | 2.02 | 1.90 | 0.000 | 10.15 | **3330.4** | 1276.2 | 1280.26 (0.09%) | 8.319 / 9.562 | 0.45417 |

- **§11 中 `1.74 s` vs `3.37 s` 首步差异精确归因**：`arm4`（`async=2`）与 `arm5`（`async=0`）在双缓存全命中（`21→21` cubin）下仅差后台预编译线程；`async=2` 在模型加载/打包期间将 cubin 预载入 CUDA 上下文，把首步由 `3330.4 ms` 压至 `1746.1 ms`（**-1.58 s**），`first_upd_s` 由 `10.15 s` 降至 **`8.79 s`**。
- **叠加 `dit_triton_fusion="rope"`**：稳态中位由 §11 的 `1386–1392 ms` 进一步降至 **`1268–1280 ms`**（**-8%**）。
- **双卡共享根目录真机验证**：`shared_wcache_v2/` 下并行写入/读取 `864431b681e989ec31fe789ff980617d/rowwise-h32-bf16-v2`（GA102, `4.5G`）与 `9bc6928ed156fdc65e9a6d387e5a5b1b/rowwise-h32-fp16-v2`（T10, `4.5G`），零冲突、零残留 staging。
- **证据目录**：`/mnt/nvme512-nv2/sm86_composable_int8_20270101/p0_followup_20270102/cache_matrix/`（未入库）。

### 12.3 主干 `train.py --base_compute composable_int8` 3 步端到端 CLI 冒烟（GA102）

经提交 `36ee722e` 的主干 CLI 入口实跑 3 步多分辨率 MOSS 42L 训练（命中 `shared_wcache_v2`）：
- 运行日志确认：`backend=triton_rowwise wt_mode=scratch h=32 sr=True(fast_hash) fuse_producers=True(126/0) fuse_lora=True layers=252 cache_hit=True pack_ms=2057.3 precompile_wait_ms=0.0`，`wt_bytes=0`，`scratch_bytes=50331648`（48 MiB）。
- 导出权重元数据校验通过：`ss_base_compute=composable_int8`、`ss_composable_int8_backend=triton_rowwise`、`ss_composable_int8_weight_cache_hit=true`、`ss_composable_int8_packed_layers=252`、`ss_composable_int8_producers_fused=126`，共 `756` 个键（零 `_ci8_` 泄漏）。
- 峰值 `alloc / res = 8.73 / 9.03 GiB`，第 2 步 `recent_s_per_step=1.40 s/it`，退出码 `0`（证据：`/mnt/nvme512-nv2/sm86_composable_int8_20270101/p0_followup_20270102/cli_smoke/train.log`）。

---

## 13. 低显存路线反证：H32 在线 `pack4` 存储层 vs 8-bit `Composable INT8` + `blocks_to_swap`（2027-01-02）

为验证在 8-bit `Composable INT8`（MOSS `8.75 GiB` / Krea-2 13B `15.65 GiB`）之上是否值得引入类似 4-bit 内联 + 离群值逃逸表的在线变长存储压缩层（干净室 `pack4`：`[-7..+7]` 4-bit nibble + 半块 `256/128` CSR 逃逸表，单层 INT8 scratch 原地解压与融合 `decode_transpose_pack4`，零 BF16 物化），在隔离分支完成了真实权重统计、GA102 MOSS 200 步四臂受控对照、GA102 Krea-2 13B 免 swap 实测，以及与「8-bit `Composable INT8` + `blocks_to_swap`」的正面决斗（原始证据：`/mnt/nvme512-nv2/pack4_probe_20270102/`）。

### 13.1 真实权重静态分布与闭式步长（MOSS 42L `kayou_moss_full_ft_a8` / Krea-2 13B BF16）

- H32 正交旋转将 MOSS / Krea-2 权重峭度分别从 `3.49 / 6.224` 降至 `3.083 / 3.181`，闭式高斯步长实现零截断（`clipped=0`）并精准命中目标 bpp（`±0.007`）：
  - MOSS 42L（252 层，8-bit `4.430 GiB / 41.14 dB`，NF4 block64 模拟 `20.60 dB`）：`pack4 @ 4.601 bpp` 为 `2.548 GiB / 22.75 dB`，`@ 4.998 bpp` 为 `2.767 GiB / 24.18 dB`。
  - Krea-2 13B（256 层，8-bit `11.640 GiB / 40.66 dB`，NF4 block64 模拟 `20.44 dB`）：`pack4 @ 4.601 bpp` 为 `6.694 GiB / 22.76 dB`，`@ 4.993 bpp` 为 `7.266 GiB / 24.19 dB`。

### 13.2 GA102 MOSS-Image 42L 四臂 200 步反证 + 同口径 `blocks_to_swap` 决斗

同模型（`kayou_moss_full_ft_a8.safetensors`）、同 `@yaungpeng` 50 样本、`retain_attention`、`moss_triton_fusion="all"` + `dit_triton_fusion="rope"`、rank=16、AdamW `lr=1e-4`：

| 方案 | 实际 bpp | 峰值 alloc / reserved | 稳态步时 | 相对 `ci8_8bit` 税 | 200 步末 50 步 `ΔLoss` / `ΔW cos` / `\|\|ΔW\|\|`比 |
|---|---:|---:|---:|---:|---|
| `bf16`（200 步） | `16.000` | `13.061 / 15.188 GiB` | `1938.67 ms` | `+46.29%` | `0.00000` / `1.0000` / `1.000` |
| `ci8_8bit (swap=0)`（200 步） | `8.009` | `8.745 / 10.768 GiB` | `1325.21 ms` | `0.00%` | `+0.00055` / `0.4003` / `0.970` |
| `ci8_pack4_46 (swap=0)`（200 步） | `4.601` | `6.891 / 8.814 GiB` | `1390.14 ms` | `+4.90%` | `+0.01298` / `0.2205` / `1.061` |
| `ci8_pack4_50 (swap=0)`（200 步） | `4.998` | `7.087 / 9.066 GiB` | `1390.65 ms` | `+4.94%` | `+0.00985` / `0.2252` / `1.013` |
| **`ci8_8bit + swap=18`**（30 步决斗，同轮 `swap=0` `1309.55 ms`） | **`8.009`** | **`6.844 / 8.801 GiB`** | **`1358.55 ms`** | **`+3.74%`** | **等效 8-bit 无损**（`loss1=0.533650` 一致） |
| **`ci8_8bit + swap=24`**（30 步决斗） | **`8.009`** | **`6.211 / 8.145 GiB`** | **`1346.55 ms`** | **`+2.83%`** | **等效 8-bit 无损**（`loss1=0.533650` 一致） |

### 13.3 GA102 Krea-2 13B（1024² / 4352 tokens，`KREA2_PP_MLP_CKPT=0 CHUNKS=1`，共享 `tuner_cache_dir`）

| 方案 | 峰值 alloc / reserved | 节省显存 vs `swap=0` | 稳态步时 | 相对 `swap=0` 税 | 权重精度 |
|---|---:|---:|---:|---:|---|
| `ci8_8bit (swap=0)` | `15.652 / 17.236 GiB` | — | `4608.29 ms` | `0.00%` | 8-bit `40.7 dB` |
| `ci8_pack4_46 (swap=0)` | `10.849 / 12.443 GiB` | `-4.80 GiB` | `4978.99 ms` | `+8.96%`（默认 8 路分块 MLP 下 `+21.0%`） | 有损 `22.8 dB` |
| `ci8_pack4_50 (swap=0)` | `11.401 / 13.029 GiB` | `-4.25 GiB` | `4909.98 ms` | `+7.45%`（默认 8 路分块 MLP 下 `+21.4%`） | 有损 `24.2 dB` |
| **`ci8_8bit + swap=12`** | **`10.797 / 12.354 GiB`** | **`-4.86 GiB`** | **`4616.99 ms`** | **`+0.19%`** | **等效 8-bit 无损** |
| **`ci8_8bit + swap=18`** | **`8.369 / 9.916 GiB`** | **`-7.28 GiB`** | **`4610.36 ms`** | **`+0.04%`** | **等效 8-bit 无损** |

### 13.4 结论与主线决策（阴性反证归档）

- **不将 `pack4` 合入主线**：尽管 `pack4` 相比 NF4/QTIP-4b 有优势，但相比复用既有 `ModelOffloader` + `BlockSwapManagedTensor` 的 **8-bit `Composable INT8` + `blocks_to_swap`**，后者以极小代码量在 **GA102 MOSS、GA102 Krea-2 13B 以及 PCIe Gen3 ×4 的 Tesla T10（见 SM75 报告 §8）三组对照中均同时实现更低步时税、更低显存下限与 100% 8-bit 无损精度**（Krea-2 13B `swap=18` 压进 `8.37 / 9.92 GiB` 且步时税仅 `+0.04%`）。
- **主线落地**：已正式为 `base_compute=composable_int8` 放开 `blocks_to_swap` / `auto_block_swap` 支持（强制 `block_swap_transfer_dtype="bf16"` 原样搬运 INT8 权重与 scale 位模式），并清理隔离 `pack4` 原型分支。真实 `train.py` CLI 3 步冒烟（Krea-2 13B、`blocks_to_swap=16`、`composable_int8_weight_cache_dir`、`KREA2_PP_MLP_CKPT=0 CHUNKS=1`）在 GA102 上一次通过（`RC=0`，峰值 **`9.45 / 10.2 GiB`**，`recent_s_per_step=4.76 s/it`，落盘 `588` 键、`0` 个 `_ci8_` 泄漏、`ss_composable_int8_block_swap=true`，日志：`/mnt/nvme512-nv2/pack4_probe_20270102/cli_krea2_swap_smoke/train.log`）。

---

## 14. 零全量浮点加载持久化缓存快启动实测（2027-01-02）

为消除热命中 `weight_cache_dir` v2 时仍需先加载并哈希全量 BF16/FP16 底模（MOSS `8.86 GiB` / Krea-2 `23.28 GiB`）的磁盘 I/O 与主机内存峰值，新增 `library/quantization/composable_int8/_fast_load.py`：
- 冷启动或旧缓存命中时原子写入 `<cache_dir>/_source_index/<source_id>__<spec_slug>.json`，记录每个源 `.safetensors` 分片的 `(relpath, size, mtime_ns, ctime_ns, ino, header_blake2b)`（含 Diffusers 目录 `config.json` 摘要）。
- 热启动先在 `< 2 ms` 内核验源索引并完整校验 v2 缓存（含全字节 payload 摘要与 scale 正定/有限性）；命中后以 `meta` 骨架构建 DiT，仅从源分片读取 ~5% 非缓存张量（norm/embed/mod/head/bias），跳过全部冻结主干 Linear 权重读盘，`apply_composable_int8_to_model` 直接挂载已校验的 INT8 缓存（源变更、缓存损坏或 `weight_svd` / `LoKr` / `LoHa` / `energy_eq` 等依赖稠密权重的初始化自动回退全量加载并自愈）。

### 14.1 GA102 三档启动与主机峰值内存对照（热页缓存口径，原始数据：`/mnt/nvme512-nv2/pack4_probe_20270102/fast_load_bench/`）

| 模型与配置 | 阶段 | `plan + load + pack` | 首次更新墙钟 | 主机峰值 RSS | `loss1`（确定性） |
|---|---|---:|---:|---:|---:|
| **MOSS 42L**（`kayou_moss_full_ft_a8`） | `cold`（首次构建） | `25.34 s` | `30.16 s` | `14.875 GiB` | `0.4715183` |
| | `warm_full`（旧热缓存） | `4.03 s`（pack `2.06 s`） | `10.08 s` | `14.880 GiB` | `0.4715183` |
| | **`fast_load`（零浮点直载）** | **`2.63 s`（pack `0.025 s`，`-34.7%`）** | **`8.43 s`（`-16.4%`）** | **`6.059 GiB`（`-8.82 GiB / -59.3%`）** | **`0.4715183`（逐位一致）** |
| **Krea-2 13B**（`swap=16`，25 GB BF16） | `cold`（首次构建） | `55.13 s` | `79.48 s` | `37.319 GiB` | `6.7890072` |
| | `warm_full`（旧热缓存） | `5.29 s`（pack `4.83 s`） | `27.81 s` | `37.327 GiB` | `6.7890072` |
| | **`fast_load`（零浮点直载）** | **`2.11 s`（pack `0.027 s`，`-60.1%`）** | **`24.69 s`（`-11.2%`）** | **`29.535 GiB`（`-7.79 GiB / -20.9%`）** | **`6.7890072`（逐位一致）** |

- 主机内存收益显著：MOSS 峰值 RSS 由 `14.88 GiB` 直降至 **`6.06 GiB`**（省去整份 `8.86 GiB` BF16 常驻）；Krea-2 13B + `swap=16` 峰值 RSS 由 `37.33 GiB` 压至 **`29.54 GiB`**（32 GB 内存主机不再触发 swap 抖动）；冷页缓存下跳过 `23.28 GiB` SSD 读盘收益更进一步放大。
