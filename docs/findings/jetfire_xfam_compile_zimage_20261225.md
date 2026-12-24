# Wave 3 · Z-Image W2 六臂与 Jetfire 常驻编译短训

状态：Z-Image 六臂通过。Krea-2 13B 与 Qwen Image 2.1 均通过 5 步训练和存档审计，两族均出现图断，零图断验收失败。

- 功能验收，按 gpu-experiment 的 L3 真实模型端到端口径，单卡、真实权重、`train.py` 入口。每臂 5 步，执行预算累计 30 分钟，CPU 回归为 L1。
- 运行机日期为 2026-12-25（UTC+8），对应 UTC 2026-12-24。分支 `codex/wave3-xfam-gpu`，基线 `5fee2585` 包含 `409d26d2`。工作树差异集中在验收工具、测试和文档。
- 证据根 `output/runs/wave3-xfam-gpu-20261225/`。CSV 与训练日志使用运行机时间，精度报告使用 UTC。运行子目录均相对于该根。

## 目的与判据

[转引] [五族 Attention 的 W2 复测](five_family_attention_20261223.md)记录了 Z-Image 主干 W2 的小幅值行在共享尺度下被量化为零，修复后原配置完成了 5 次有效更新。本轮在同一版训练器上配齐每个 swap 的 BF16、Jetfire 非融合和融合三臂。[五族融合接线](jetfire_dit_fusion_ortho_20261225.md)中的重叠规则决定了融合开启时的算子优先级。历史事实取自上述文档的「Z-Image W2 双向逐行缩放」和「五族重叠矩阵」小节，未重审历史原始文件。

[实测] 依照[验收协议](../../bench/jetfire_acceptance/README.md)，每臂要求进程退出 0、`run_end=ok`、5 次连续有效更新、零跳步、零非有限梯度跳步、零重放与丢窗，逐步 loss 有限。CPU 逐张量核对 checkpoint 有限性、LoRA 三件套、rank、每个 up 非零、步数及模型和后端标记，同族核对键、形状和 dtype。另核对编译分派日志与 Dynamo 图断。套件对两种 Jetfire 与同 swap BF16 的 loss 差、步时及显存差只做描述，未预设数值等价容差或速度阈值。

## 环境与生效配置

- `env_snapshot.json` 记录物理卡 0，NVIDIA Graphics Device，SM86，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCI `00000000:04:00.0`。总量 20480 MiB，空闲采样已用 53 MiB、可用 20000 MiB，`kwin_wayland` 14 MiB，利用率 0%，功耗上限 350 W。每次启动核对 UUID、进程、利用率和可用显存。
- Python 3.13.18，PyTorch 2.12.0+cu130，CUDA 13.0，驱动 580.196.07，Triton 3.7.0，FlashAttention 2.8.3+cu130torch2.12，Accelerate 1.13.0。单进程，`OMP_NUM_THREADS=4`，`MAX_JOBS=2`，复验 `TORCHINDUCTOR_COMPILE_THREADS=2`。
- 三族各 8 张图、每图重复 8 次、单桶、seed 42、batch 1、累积 1、数据加载 worker 0。复用磁盘 latent 与本族 TE，采样和 CMMD 关闭。统一 BF16 混合精度、完整梯度检查点、Flash、普通 DiT LoRA 16/16、fused AdamW、恒定学习率 1e-4。每臂独立进程，使用相同的族内输入和 seed，日志未逐步记录样本顺序。
- Jetfire 均为 `w8a8_jetfire`、`main_blocks`、双向 INT8、前向 E8M0、反向 FP32 尺度、随机舍入关闭，实测 `backend=cuda`。Z-Image 为 896×1200、uniform、shift 6、eager、DiT auto，换块传输配置 BF16。Krea-2 为 896×1200、sigmoid、shift 1，Qwen 为 896×1184、uniform、shift 1。编译组均为 swap 0、默认 Inductor、DiT 融合关、Jetfire 非线性融合关。
- `source-configs/` 为本轮本地 TOML 副本，`inputs.toml` 指向权重和预处理缓存。最终参数以各臂 `case.toml`、`dataset.toml`、`plan.json` 的 argv 和 `model/probe.snapshot.toml` 为准。严格预检无 error 和改写，融合臂有 `dit_triton_fusion_jetfire_fused_overlap`，编译臂有 `jetfire_torch_compile` 提示。

## 统计口径

主表分别取修复后同一计划内各臂的一次完整运行，保留重试记录。预热第 1–2 步，取 `progress.jsonl` 中带 `loss/current` 的相邻时间戳差，列第 3、4、5 步墙钟秒数及其中位数。该窗口包含优化器和日志开销，排除装载、首步编译与末尾保存。峰值 A/R 为全部 5 步 `cuda/max_memory_allocated_gb` 和 `cuda/max_memory_reserved_gb` 各自最大值乘 1024，单位 MiB。整卡占用另用约 1 秒一次的 `nvidia-smi` 采样。SHA 为 `model/probe.safetensors` 的 SHA-256 前 12 位。

## Z-Image W2 六臂

[实测] `z_image_w2_parity-gpu-v3/z_image_w2_parity/z_image/<臂>/`。串行执行耗时 266.000 秒。六个 `exit.json` 均为 0，每臂尝试 / 有效 / 跳步为 5 / 5 / 0，非有限梯度跳步、重放、丢窗均为 0。每份权重 408/408 张量有限，136/136 个 LoRA up 张量非零，六臂 schema 一致。

| 臂 | 第 3 / 4 / 5 步 (s) | 中位数 (s) | 范围 (s) | A / R (MiB) | 平均 / 末步 loss | SHA |
| --- | --- | ---: | --- | ---: | ---: | --- |
| bf16_swap0 | 2.118 / 2.122 / 2.120 | 2.120 | 2.118–2.122 | 13709.33 / 13870 | 0.436763 / 0.417888 | `dec05aeb0775` |
| unfused_swap0 | 1.604 / 1.600 / 1.599 | 1.600 | 1.599–1.604 | 8651.82 / 8894 | 0.440128 / 0.422888 | `9482a3cd4c34` |
| fused_swap0 | 1.630 / 1.629 / 1.631 | 1.630 | 1.629–1.631 | 8736.28 / 8834 | 0.440068 / 0.422354 | `e446d78d50cf` |
| bf16_swap3 | 2.166 / 2.182 / 2.160 | 2.166 | 2.160–2.182 | 12674.23 / 12908 | 0.436809 / 0.417918 | `2374f73f2221` |
| unfused_swap3 | 1.611 / 1.620 / 1.622 | 1.620 | 1.611–1.622 | 8122.48 / 8352 | 0.440006 / 0.421944 | `48eeccf73a7e` |
| fused_swap3 | 1.634 / 1.637 / 1.644 | 1.637 | 1.634–1.644 | 8206.94 / 8312 | 0.439974 / 0.422357 | `2d417b0d284b` |

[实测] 四个 Jetfire 臂的 `train.log` 均为 `lora_patched=120`、`module_replaced=90`、`skipped=66`（投影计数）。融合开时 `fused_modules=60`、`fused_producers=90`、`fused_write_fp=30`，关时三项均为 0。换块臂日志确认 `swapping 3/30 main layers`、`transfer_dtype=bf16`。这轮覆盖了修复后的训练与保存，未逐层插桩计数 W2 零行。

[算术推导] 以同 swap 的 BF16 为分母计算 `1 − Jetfire 中位步时 / BF16 中位步时`，显存和五步平均 loss 的差值为 Jetfire 减 BF16。全精度读数见 `result.json` 的 `vs_bf16`。

| swap | Jetfire 融合 | 步时缩短 | Δ allocated (MiB) | Δ 平均 loss |
| ---: | --- | ---: | ---: | ---: |
| 0 | 关 | 24.53% | −5057.50 | +0.003365 |
| 0 | 开 | 23.11% | −4973.05 | +0.003305 |
| 3 | 关 | 25.21% | −4551.75 | +0.003198 |
| 3 | 开 | 24.42% | −4467.30 | +0.003166 |

本窗口内，融合开相对关的中位步时在 swap 0、3 各增加 30、17 ms。每臂计时样本仅 3 个，执行顺序固定，时钟会波动。

## 常驻整模编译冒烟

[实测] `compile_smoke-gpu-v4/compile_smoke/<族>/resident/` 连续执行 291.209 秒。两臂均为 `torch_compile=true`、`blocks_to_swap=0`，退出 0，尝试 / 有效 / 跳步各为 5 / 5 / 0，非有限梯度跳步、重放、丢窗均为 0。未发生 OOM、编译异常退出或超时。两族都出现 Dynamo 图断。

| 族与作用域 | 第 3 / 4 / 5 步 (s) | 中位数 (s) | A / R (MiB) | 平均 / 末步 loss | 有限张量 / 非零 up | SHA |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Krea-2 13B 固定 resident | 6.499 / 6.465 / 6.470 | 6.470 | 15890.14 / 16232 | 0.083866 / 0.056691 | 588 / 196 | `8bf3c9a76b29` |
| Qwen Image 2.1 动态 all | 1.808 / 1.863 / 1.811 | 1.811 | 8975.70 / 9194 | 0.438739 / 0.301980 | 384 / 128 | `3b0f5f5b805c` |

- **Krea-2** 的 `train.log:92–94` 记录 `lora_patched=196`，目标 BF16 权重释放 24310185984 字节，打包载荷 12166963200 字节（11.33 GiB）。CPU 装载后常驻训练的整卡采样峰值 16616 MiB，主进程 RSS 峰值 36.91 GiB。签名为 `dynamic_seq=False`、`backend=inductor`、`mode=default`。第 113–118 行在 checkpoint 路径记录一处图断。调用位置为 [Krea-2 注意力](../../library/models/krea2_raw/attention_backend.py) 第 238 行，第 449 行的 `@torch.compiler.disable(recursive=True)` 让 `_flash_varlen_attention` 在图外处理数据相关的打包和回填形状。
- **Qwen Image 2.1** 的 `train.log:89–90` 记录 `lora_patched=128`、`packed_bytes=6986137600` 和 `compiled 32/32 block forwards (backend=inductor, dynamic=True)`。整卡采样峰值 9578 MiB，主进程 RSS 峰值 20.83 GiB。第 110、193、203、213、223 行指向 [Qwen 注意力](../../library/models/qwen_image_2_1/attention_backend.py) 第 70 行，函数在第 189 行显式禁用追踪。第 237–241 行另报第 134 行 `outputs.append` 的内置 `list.append` 无法追踪。以上按源码位置去重为两处。目录名 `resident` 表示无换块，`case.toml` 和配置快照均为 `compile_block_scope="all"`。
- [代码事实] `5fee2585` 的 [Krea-2 块编译](../../library/models/krea2_raw/dit.py) 和 [Qwen 块编译](../../library/models/qwen_image_2_1/compile.py) 按块包装 forward。[标准审计](../../bench/jetfire_acceptance/audit.py) 检查分派标记、训练和权重。两轮均用 `TORCH_LOGS=graph_breaks` 另查捕获边界。工作树 `inductor/` 中 Krea 签名目录的 `ctldlldgi*.py`、`cgqzbcvbc*.py` 以及 Qwen 的 `czctj2blb*.py`、`cwynjvffk*.py` 可见 `torch.ops.dragon_jetfire` 前反向调用。图断日志指向注意力，无法从 `32/32` 或生成代码推断无图断覆盖。

## 异常、恢复与证据取舍

1. Z-Image 首次 `--execute` 退出 1。原门禁只查 PID，空闲桌面的 14 MiB 进程也被拦截。改为核对每个进程的 MiB，超过 500 或无法解析即拒绝。空闲显存门槛 16000 MiB、利用率上限 5%。
2. `z_image_w2_parity-gpu-v2` 的 300 秒外层限时误覆盖六臂，命令退出 124。前五臂完成，`fused_swap3` 提交第 1 步后在反向阶段中断，`run_end=stopped`，即使子进程返回 0，首次独立审计仍退出 1。该臂下 `train.timeout-partial.log`、`progress.timeout-partial.jsonl`、`model.timeout-partial/` 保留现场。单臂重跑和整组重审均退出 0。中断窗口剔除。
3. 编译组首次 dry-run 因 Krea-2 混合尺寸被拒。用 `krea-inputs/images/` 的软链接仅选已有 896×1200 图像。首次 `compile_smoke-gpu` 执行退出 1，`Latent cache is incomplete` 发生在 setup。NPZ 的 VAE 身份与 NVMe 副本路径和 mtime 不同，改用缓存记录的 `models/vae/qwen_image_vae.safetensors` 后复检通过。Krea TE 缓存缺少来源身份戳，训练器按默认策略复用并告警。
4. `compile_smoke-gpu-v2` 中 Krea 完成，切臂利用率 30% 导致退出 1。Qwen 按计划单跑退出 1，`FileNotFoundError` 指向本地 tokenizer。harness 的 `resolve` 展开了 TE 权重软链接，导致路径身份改变并丢失同目录 tokenizer。修复后保留输入绝对路径中的软链接名。通过进程内只读挂载让 `qwen21_te/` 保留缓存记录的路径，权重指向既有底模，tokenizer 沿用原软链接指定的 `library/models/krea2_raw/configs/qwen3vl_4b`，改从本工作树读取。两族均有跳过 VAE 和 TE 加载的日志。
5. `compile_smoke-gpu-v3` 的 Krea 完成后，固定等待 1 秒仍采到 79%，父进程退出 1。卡恢复空闲后按原 `plan.json` 的第 2 项经 harness 选卡、执行 Qwen 并重审整组，返回 0。该轮两臂中位步时 6.422、1.828 秒，图断位置与复验相同。Qwen 另有 Inductor 复数算子代码生成警告，见 `train.log:213`。最终门禁仅在前臂成功且唯一失败项为利用率时等待 2 秒，再完整采样一次。首次选卡或其他条件失败立即停止。
6. 前期 Krea 的 `train.log` 显示 Inductor 使用默认 `/tmp/torchinductor_scv/`，前期工具缓存未完全隔离。后续复验将临时文件、Inductor、CUDA、Triton 及扩展缓存显式定向至证据根，并以只读根挂载运行。预检 `compile_smoke-dry-run-v4.log` 中 CUDA 探测报 304，复验环境挂载 `/proc` 与临时目录后，设备探针、实际 CUDA 训练均正常。

## 资源与复验

[实测] 两个主表套件都从 `--execute` 连续执行至自动审计，随后分别用 `--audit` 重审，四个命令退出码均为 0。八臂的精度报告均为 completed，进程 A/R 峰值与逐步最大值一致。八次选卡时利用率均为 0%，最终复验成功切臂，未触发 2 秒复查。CPU 夹具覆盖利用率回落、持续超限和新进程超限。卡在结束后回到已用 53 MiB、利用率 0%。

- `z_image_w2_parity-gpu-v3.csv` 和 `compile_smoke-gpu-v4.csv` 共 82 个落在各臂起止区间且 GPU 利用率 ≥90% 的采样点。空闲时 PCIe Gen1 ×16，负载下均为 Gen3 ×16。采样功耗 52.79–348.83 W，SM 时钟 1560–1950 MHz，温度 27–53 °C。Z 六臂按表序的整卡采样峰值为 14252、9278、9218、13340、8770、8730 MiB。
- 含失败、重试及进程装载和保存，按执行日志起止和两次单臂重试计约 1546 秒，另有短时设备探针，累计约 26 分钟，预算 30 分钟。磁盘证据约 768 MiB。复验复用了工作树内可用的编译缓存，冷启动与稳态开销分开看。
- `env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -u -m pytest tests/test_jetfire_accept_harness.py -q` 退出 0，19 项通过，见 `tests-harness-v4.log`。

## 复现与产物

实测命令和采样循环存于证据根 `z_image_w2_parity-v3.sh`、`compile_smoke-v4.sh`。复跑时取新目录，先按脚本设置 `PY`、`R`、`GPU_UUID`、只读挂载数组 `box` 和各缓存目录，复用 `inputs.toml` 对应的同一批只读输入。以下为套件入口节选，`suite` 依次取 `z_image_w2_parity` 和 `compile_smoke`，对应 `limit` 为 345 和 405 秒。仅编译组设置 `TORCH_LOGS=graph_breaks`。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MAX_JOBS=2
runner=("${box[@]}" "$PY" -u -m bench.jetfire_acceptance.run)
CUDA_VISIBLE_DEVICES="" "${runner[@]}" --suite "$suite" --dry-run --check-compat \
  --inputs "$R/inputs.toml" --out-dir "$R/$suite-plan"
CUDA_VISIBLE_DEVICES="$GPU_UUID" timeout -k 20 "$limit" "${runner[@]}" --suite "$suite" \
  --execute --gpu-uuid "$GPU_UUID" --min-free-mib 16000 \
  --inputs "$R/inputs.toml" --out-dir "$R/$suite-gpu"
CUDA_VISIBLE_DEVICES="" "${runner[@]}" --audit "$R/$suite-gpu"
```

- 两组修正输入后 `--dry-run --check-compat` 均退出 0。Z 复验单臂上限 300 秒、组上限 345 秒，编译组初验上限 480 秒，复验组上限 405 秒。实际脚本由挂载内进程调用 `timeout`，Z 另按各臂 `gpu.json` 时间监控。
- 各组 `plan.json`、`preflight.json`、`result.json`、`summary.md` 与每臂 `gpu.json`、`train.log`、`progress.jsonl`、`exit.json`、`model/precision_report.json` 和 `model/probe.safetensors` 可交叉核对。独立审计在 CPU 运行，设备以训练报告及 GPU 采样为准。证据根 `details.py` 从两组目录重算步时、双峰、完整 SHA-256 和负载区间，结果为同名 `-details.json`。

## 结论边界

[实测] 指定卡上，修复后的 Z-Image 在两种换块设置和两种 Jetfire 融合状态下均完成了所有更新。Krea-2、Qwen 的整模常驻训练可走块编译，图断集中在注意力路径。[实验说明](../experimental/jetfire-triton-m23.md)据此更新了两族的编译短训状态。此前单块捕获、W2 零行诊断仍适用于各自的输入与观测范围。

[未验证] 这里只有同一设备和 seed 的短窗口。多种子长训质量、逐步数值等价、编译相对 eager 的净收益、换块与编译组合、跨分辨率动态重编译次数和修复前后同配置的因果对照仍缺证据。

## Wave 5 复核：Qwen Image 2.1 `outputs.append` 图断消除（Track M1）

2026-12-25（UTC+8），分支 `codex/wave5-qwen-compile-and-energy-eq-gpu`（基线 `cb5ecce6`，含 Wave 4 Track K 将 `outputs.append` 改为 `torch.cat((*prefix_outputs, target), dim=1)` 的修复），物理卡 0（SM86，`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。复用与 Wave 3 完全一致的 Qwen 2.1 `compile_smoke` 配置（`w8a8_jetfire`、`torch_compile=true`、`compile_dynamic_seq=true`、`compile_block_scope="all"`、`attn_mode="flash"`、`TORCH_LOGS=graph_breaks`、5 步），证据根 `output/runs/wave5-xfam-gpu-20261225/qwen_compile_smoke/`（gitignore）。

- **图断位置**：由 Wave 3 的 2 处唯一位置（`:70` 与 `:134 outputs.append`）降为 **仅 1 处唯一位置**——`library/models/qwen_image_2_1/attention_backend.py:70`（5 次触发，全部为有意保留的 `_flash_varlen_attention` `@torch.compiler.disable` 边界）。`list.append` 图断已在真实 SM86 CUDA + FlashAttention + Inductor 下完全消除。
- **运行结果**：退出码 0、`status="ok"`、`compiled 32/32 block forwards (backend=inductor, dynamic=True)`；第 2–5 步相邻时间戳差为 `1.844, 1.799, 1.850, 1.803 s`（第 3–5 步中位 **`1.803 s`**，Wave 3 为 `1.811 s`），峰值 `8.77 / 8.98 GiB`，末步 loss `0.301966`（Wave 3 为 `0.301980`），`probe.safetensors` SHA12 `dcec75aedb0a`。
