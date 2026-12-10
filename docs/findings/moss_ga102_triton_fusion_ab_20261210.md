# MOSS-Image Triton 融合原型（SiTU-GLU + RMSNorm/AdaLN）GA102 A/B 实测（2026-12-10）

状态：实验（单卡 GA102 20GB、opt-in 原型 `MOSS_TRITON_FUSION=1` 的 A-B-A 20 步实测；未合入主干、质量未测）
测试类型与证据层级：性能基准与数值一致性热测（`[本项目实测]`）
日期、分支、commit、工作树差异：2026-12-10，`codex/moss-triton-fusion-proto` @ `b0dab4ba`（基于 `dev` 新开分支，含 [triton_ops.py](../../library/models/moss_image/triton_ops.py)、[math.py](../../library/models/moss_image/math.py) 与 [test_moss_triton_ops.py](../../tests/test_moss_triton_ops.py) 原型改动）
GPU 型号、UUID、bus、占用、负载下 PCIe gen×width、功耗/时钟：`NVIDIA Graphics Device`（GA102 / `sm_86` / 20480 MiB），UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCI `00000000:04:00.0`；测前仅 `kwin_wayland` 占 14 MiB（总显存 51 MiB）；负载下功耗中位 341.5–347.5 W（上限 350 W），SM 时钟 1665–1920 MHz，温度 45–77 °C
Python、驱动、CUDA、PyTorch、Triton：Python 3.13.9、Driver 580.196.07、CUDA 12.9、PyTorch 2.10.0+cu129、Triton 3.6.0
数据/缓存、幅面、精度、swap、compile：复用 [GA102 50 步基线](moss_ga102_1024_bf16_bs2_20261210.md)同源 4 图缓存（`1024×1024`、`enable_bucket=false`、4096 image tokens、64–86 text tokens、`moss_te_quantization="bf16"`）；`mixed_precision="bf16"`、`base_compute="bf16"`、`save_precision="bf16"`、`network_dim=32/alpha=32`、`train_batch_size=2`、`blocks_to_swap=0`、`gradient_checkpointing=true`、`attn_mode="torch"`、`torch_compile=false`
预热、统计窗口、重复数、计时范围：连续 A1（eager）→ B1（Triton 融合）→ A2（eager）三臂各 20 步，同 `seed=20261119`；丢弃前 3 步预热与第 20 步（含保存），取第 **4–19 步（16 步）**为稳态窗口
证据根：`output/runs/moss-ga102-triton-fusion-ab-20261210/`

---

## 1. 结论与边界

- **速度收益（不启用 `torch_compile`）**：在 GA102 20GB / `1024×1024` / `bs=2` / `BF16` / `swap=0` 下，仅融合 `situ_glu` + `rms_norm_mod` + `F.rms_norm`：
  - 相对干净对照臂 `arm_a2_eager`（稳态均值 **`7.1638 s/step`** / 中位 **`7.1615 s/step`**），`arm_b1_fused` 降至均值 **`5.5989 s/step`** / 中位 **`5.5595 s/step`**——步时缩短 **`1.5649 s/step`（均值 −21.84% / 1.2795×；中位 −22.37% / 1.2882×）**，图像吞吐从 **`0.2792 img/s` 升至 `0.3572 img/s`**。
  - 若计入含早期外界干扰的 `arm_a1_eager`（见 §3.1），A1/A2 平均均值 `7.4575 s` / 中位 `7.1730 s`，对应提速 **24.92% / 22.49%**；实际工程口径以无干扰的 `A2` 与 `A1` 尾部（`7.164–7.166 s`）为准，即约 **22% 稳态提速**。
- **显存收益**：
  - PyTorch `peak allocated` 从 **`14.5430 GiB` 降至 `13.0119 GiB`（−1.531 GiB）**；
  - PyTorch `peak reserved` 从 **`14.7793 GiB` 降至 `13.3906 GiB`（−1.389 GiB）**；
  - `nvidia-smi` 整卡峰值（对照干净 `A2`）从 **`15,514 MiB`（`15.150 GiB`）降至 `14,092 MiB`（`13.762 GiB`）（−1,422 MiB）**。
- **数值误差（单算子 + 20 步端到端）**：
  - 单算子单元验证（`pytest` 22 passed）：`situ_glu` BF16 相对 FP32 真值 `rel_l2 = 2.97e-03`（优于 eager 的 `4.61e-03`），反向 `2.95e-03`（优于 eager 的 `4.86e-03`）；`rms_norm_mod` BF16 `y=2.88e-03 / dx=3.12e-03`；完整 `_Block` BF16 对比 eager 为 `y=4.46e-03 / dx=7.12e-03`。
  - 20 步端到端：`B1` 全程 20/20 步有限、0 跳步；逐步 `|loss_B1 - loss_A1|` 均值仅 **`8.64e-05`（0.0146%）**（同代码 `A2 vs A1` 非确定性基线为 `4.31e-05` / `0.0072%`）；第 20 步 33.03M 参数 LoRA 全局余弦相似度 **`0.999874`**（`A2 vs A1` 为 `0.999961`）、`max_abs = 7.42e-04`（`A2 vs A1` 为 `6.33e-04`）。
- **边界**：仅覆盖 20 步短窗、`bs=2` 均长方图（未热测变长 `spans` packed 训练路径，仅单测覆盖 `_forward_packed`）、短字幕（64–86 tokens）、未测画质收敛。

---

## 2. 原型实现与单算子核验

原型实现在 [triton_ops.py](../../library/models/moss_image/triton_ops.py) 与 [math.py](../../library/models/moss_image/math.py)，默认关闭，通过环境变量 `MOSS_TRITON_FUSION=1`（或 `situ` / `norm`）启用：

1. **`fused_situ_glu`（Triton 前向 + 反向，直接消费未拆分的 `[..., 16384]`）**：
   - 将 `hidden / 25 → tanh → *25` 与 `gate / 4 → tanh * sigmoid * 4 → *` 共 7 个小算子合为单 Triton kernel，且不保存中间激活张量，反向仅保存输入 `up_gate` 并在寄存器内重算梯度。
2. **`fused_rms_norm_mod`（Triton 前向 + 反向）**：
   - 在单 Triton kernel 内以 FP32 规约完成 `RMSNorm(x) * (1 + scale) + shift` 并直接按 `out_dtype` 输出，同时支持 batched `[B, L, D]` 与 packed `[1, L_total, D]`（经 `sample_ids` 查找表避免逐样本切片 `torch.cat`）。
   - LoRA 微调时 `norm.weight`、`scale`、`shift` 均冻结，反向仅运行 `dx` Triton kernel；`weight/scale/shift` 梯度分支仅在训练可微时触发（单元测试全覆盖）。
3. **`fast_rms_norm`（`F.rms_norm`）**：
   - 替换 `_RMSNorm.forward`（主要服务于 `q_norm` / `k_norm` / `final_norm`）。

单元测试（[test_moss_triton_ops.py](../../tests/test_moss_triton_ops.py)）：

| 测试项 | 形状 / 模式 | 前向误差 | 反向误差 | 结论 |
| --- | --- | --- | --- | --- |
| `fused_situ_glu` FP32 vs eager | `[2, 512, 16384]` | `allclose(1e-5)` | `allclose(1e-5)` | 通过 |
| `fused_situ_glu` BF16 vs FP32 真值 | `[2, 512, 16384]` | `2.97e-03`（eager `4.61e-03`） | `2.95e-03`（eager `4.86e-03`） | 精度优于 eager |
| `fused_rms_norm_mod` FP32 | batched & packed | `allclose(1e-4)` | `dx/dw/dsc/dsh` 全 `allclose(1e-4)` | 通过 |
| `fused_rms_norm_mod` BF16 vs FP32 | batched / packed | `2.88e-03` / `2.88e-03` | `dx: 3.12e-03` / `3.12e-03` | 通过 |
| 完整 `_Block` BF16 对比 eager | batched / packed (`gc=True`) | `4.46e-03` / `4.46e-03` | `dx: 7.12e-03` / `7.13e-03` | 通过 |

---

## 3. A-B-A 端到端实测结果（20 步 × 3 臂）

### 3.1 性能、显存与遥测对照

| 指标 | `arm_a1_eager`（A1） | `arm_b1_fused`（B1） | `arm_a2_eager`（A2） | B1 相对干净 A2 |
| --- | ---: | ---: | ---: | ---: |
| `MOSS_TRITON_FUSION` | `0` | **`1`** | `0` | — |
| 有效更新 / 跳步 | `20 / 0` | `20 / 0` | `20 / 0` | 同 |
| Step 1（冷启动） | `8.815 s` | `9.129 s` | `8.884 s` | `+0.245 s` |
| **稳态步时均值（Step 4–19）** | `7.7512 s`（尾部 11–19 为 `7.1663 s`） | **`5.5989 s`** | **`7.1638 s`** | **`-1.5649 s`（−21.84%，`1.280×`）** |
| **稳态步时中位（Step 4–19）** | `7.1845 s` | **`5.5595 s`** | **`7.1615 s`** | **`-1.6020 s`（−22.37%，`1.288×`）** |
| 稳态极差 / `std` | `7.143–8.788 s` / `0.769 s` | `5.531–5.769 s` / `0.087 s` | `7.138–7.195 s` / `0.017 s` | — |
| 等效吞吐（均值） | `0.1290 it/s` / `0.2580 img/s` | **`0.1786 it/s` / `0.3572 img/s`** | `0.1396 it/s` / `0.2792 img/s` | **`+27.9%` 吞吐** |
| 20 步训练循环墙钟 | `157.12 s` | **`116.51 s`** | `146.15 s` | **`-29.64 s`（−20.3%）** |
| PyTorch `peak allocated` | `14.5430 GiB` | **`13.0119 GiB`** | `14.5430 GiB` | **`-1.531 GiB`** |
| PyTorch `peak reserved` | `14.7793 GiB` | **`13.3906 GiB`** | `14.7793 GiB` | **`-1.389 GiB`** |
| `nvidia-smi` 整卡峰值 | `20,046 MiB`（见下注） | **`14,092 MiB`**（`13.762 GiB`） | `15,514 MiB`（`15.150 GiB`） | **`-1,422 MiB`** |
| 负载功耗中位 / 峰值 | `341.5 / 348.9 W` | `347.5 / 349.2 W` | `345.9 / 349.2 W` | 同功耗墙 |
| SM 中位时钟 / 温度 | `1860 MHz` / `45–76 °C` | `1830 MHz` / `54–77 °C` | `1845 MHz` / `56–77 °C` | — |

> **A1 局部干扰披露**：`arm_a1_eager` 在 step 3–9（`22:58:13–22:59:18`，共 64 行遥测）整卡显存出现外界临时占用尖峰（升至 `15,946–20,046 MiB`），导致这 7 步步时短暂放慢至 `8.55–8.79 s`；第 11–19 步显存回落后恢复 `7.143–7.185 s`（均值 `7.1663 s`），与 `arm_a2_eager` 全程干净稳态 `7.1638 s` 及此前 50 步基线 `7.1440 s` 高度一致。`arm_b1_fused` 与 `arm_a2_eager` 全程无任何 `>15,600 MiB` 尖峰。

### 3.2 端到端 Loss 与 Step-20 LoRA 权重误差

| 对比组 | Loss 均绝对差 | Loss 最大绝对差 | Loss 平均相对差 | LoRA 全局 `rel_l2`（fp64） | 余弦相似度（fp64） | `max_abs` | `lora_down` `rel_l2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_fused vs A1_eager` | `8.64e-05` | `1.61e-04` | `0.0146%` | `1.590e-02` | `0.99987361` | `7.42e-04` | `7.59e-03` |
| `B1_fused vs A2_eager` | — | — | — | `1.563e-02` | `0.99987792` | `7.51e-04` | `7.51e-03` |
| `A2_eager vs A1_eager`（同代码非确定性基线） | `4.31e-05` | `1.64e-04` | `0.0072%` | `8.779e-03` | `0.99996147` | `6.33e-04` | `6.03e-03` |

- 三臂 Step 1 loss：`A1=0.599573`、`B1=0.599412`、`A2=0.599573`；Step 20 loss：`A1=0.594736`、`B1=0.594787`、`A2=0.594736`。
- 三个 `.safetensors` 文件（各 504 个键、33,030,144 元素、`bfloat16`）`nonfinite=0`。

---

## 4. 结论与下一步

1. **ROI 远超预期**：不启用 `torch_compile`，仅 `situ_glu` + `rms_norm_mod` + `F.rms_norm` 三项显式融合就在 GA102 `1024×1024, bs=2` 上实现 **`~22%` 端到端提速（`7.16 → 5.56–5.60 s/step`）** 并额外释放 **`1.53 GiB` 峰值显存**（`14.54 → 13.01 GiB`），同时数值误差贴近同代码 BF16 非确定性地板。
2. **下一步可继续叠加（无需 `torch_compile`）**：
   - `qk_norm_rope` + `gated_residual` 融合（消除 42 层 `_rotate` `chunk/cat` 与残差门控临时缓冲）；
   - 利用本次多释放出来的约 `1.4 GiB` 显存（总余量现已超 `6.2 GiB`），给 MOSS 开放 selective gradient checkpointing，把空闲显存进一步换为速度。

---

## 5. 复现与产物

- 单元测试：`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 timeout 60 /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python -m pytest tests/test_moss_triton_ops.py tests/test_moss_image_family.py -q -s`
- A/B 实测根目录：`output/runs/moss-ga102-triton-fusion-ab-20261210/`（含 `env_snapshot.json`、`dataset.toml` 与 `arm_{a1_eager,b1_fused,a2_eager}/` 三套完整 `train.log`、`progress.jsonl`、`memory_probe.jsonl`、`gpu_telemetry.csv`、`precision_report.json` 及 `.safetensors` 权重）。
