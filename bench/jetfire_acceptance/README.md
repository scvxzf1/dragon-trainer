# 五族 Jetfire GPU 对照

从仓库根目录运行，先将 `PY` 指向项目虚拟环境的 Python。默认 dry-run。每次用空目录，省略 `--out-dir` 时由 `make_run_dir` 在 `bench/jetfire_acceptance/results/` 下创建目录。

| `--suite` | 设计 | 每臂有效更新 |
| --- | --- | ---: |
| `anima_fusion_ortho` | 896×1200，4200 图像 token，目标 SM86。A1 B1 B2 A2 均为 Jetfire + DiT auto，A 关、B 开非线性融合。`--include-bf16` 在队尾追加 BF16 + auto 的 C | 20 |
| `compile_smoke` | Krea-2 固定序列 resident、Qwen Image 2.1 动态 all，均常驻、默认 Inductor、DiT 融合关。标准 `train.py` 在 LoRA apply 后编译各块 | 5 |
| `z_image_w2_parity` | swap 0 和 3 各跑 BF16、Jetfire 非融合、Jetfire 融合。`--no-swap3` 只跑常驻 | 5 |
| `four_family_quality_400` | Krea-2、Z-Image、Qwen Image 2.1、MOSS-Image 各跑 BF16、融合 Jetfire SR 关、融合 Jetfire SR 开 | 400 |

`all` 默认 24 臂，追加 C 后 25 臂。普通 LoRA 16/16、BF16 混合精度、全层梯度检查点、fused AdamW、恒定学习率、seed 42、batch 1、累积 1、每图重复 8 次。Jetfire 使用 `main_blocks`、双向 INT8、FP32 反向尺度。换块用 BF16 传输。除编译组外 DiT 均为 auto。Anima B 包含生产路径满足条件时的 Down 免重算效应。

## CPU 规划与预检

```bash
R=bench/jetfire_acceptance/results
CUDA_VISIBLE_DEVICES="" "$PY" -m bench.jetfire_acceptance.run --suite anima_fusion_ortho --dry-run --out-dir "$R/plan"
CUDA_VISIBLE_DEVICES="" "$PY" -m bench.jetfire_acceptance.run --suite all --include-bf16 --dry-run --check-compat --out-dir "$R/compat"
```

每臂写 `case.toml`、`dataset.toml`。根目录 `plan.json` 记录工作目录、可直接传给子进程的 argv、含日志重定向的命令和阈值。Jetfire、DiT 和 progress 开关来自训练 CLI，完整参数同时列在 TOML 首行注释。复跑用 harness 确保选卡门禁生效。

`preflight.json` 标明输入是否为占位符及是否执行兼容检查。`--check-compat` 使用训练 parser、严格 TOML schema、数据集校验和单进程 strict 兼容矩阵。error 或自动改写均阻断。预期警告包括 `jetfire_torch_compile` 和 `dit_triton_fusion_jetfire_fused_overlap`。Z-Image、Qwen、MOSS 显式使用 `weighting_scheme="none"`，避免 CLI 默认的 `uniform` 触发严格门禁。

## 真机窗口

用 `--inputs` 或 `JETFIRE_INPUTS` 指定本地 TOML。每个选中族各一节，节名为 `anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image`。相对路径从调用目录解析。示例路径需替换为已备妥的权重与缓存。

```toml
[anima]
pretrained_model_name_or_path = "inputs/anima/dit.safetensors"
qwen3 = "inputs/anima/te.safetensors"
vae = "inputs/anima/vae.safetensors"
image_dir = "inputs/anima/resized"
cache_dir = "inputs/anima/cache"
```

权重可指向包含 safetensors 的模型目录。每族使用独立的平铺预处理目录，Qwen 为 896×1184，其余为 896×1200。预检核对图像尺寸、唯一 stem、带零填充尺寸的 latent 及本族 TE 文件存在且非空。MOSS 使用 NF4 文本缓存和 4096 token 上限。缓存内容、模型架构由训练器复检。空路径、缺文件、错桶先修复输入，再用新目录预检。

取得 GPU 窗口后将 `GPU_UUID` 设为获配卡的完整 UUID，按套题显存预算选择 `--min-free-mib`。以下以 Anima 为例。

```bash
export JETFIRE_INPUTS="$R/inputs.toml"
CUDA_VISIBLE_DEVICES="" "$PY" -m bench.jetfire_acceptance.run --suite anima_fusion_ortho --dry-run --check-compat --out-dir "$R/anima-check"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" "$PY" -m bench.jetfire_acceptance.run --suite anima_fusion_ortho --execute --gpu-uuid "$GPU_UUID" --min-free-mib 16000 --min-gain 0 --max-extra-mib 0 --out-dir "$R/anima-gpu"
CUDA_VISIBLE_DEVICES="" "$PY" -m bench.jetfire_acceptance.run --audit "$R/anima-gpu"
```

输入路径转为绝对路径时保留软链接名，便于按预处理时的路径核对缓存身份，并从 Qwen 文本权重旁查找 `tokenizer/`。

执行强制兼容检查，拒绝多进程、错卡和影响融合或编译的环境覆盖。每臂前用 `nvidia-smi` 确认同 UUID、SM80+、各计算进程占用 ≤500 MiB、利用率 ≤5%、空闲显存达标（默认 16000 MiB，需按模型调整）。串行切臂时若仅利用率超限，等 2 秒完整复查一次，仍超限即停。首次选卡失败、查询失败、进程占用未知或超限均立即停止。核查每臂 `gpu.json` 确认 SM86 等目标硬件。训练退出非零后停止后续臂。执行结束自动审计，可用上面的 CPU 命令重算。

## 审计口径

- `compile_smoke` 的 PASS 要求训练完成并有编译分派证据。核对图断时在执行命令前加 `TORCH_LOGS=graph_breaks`，逐臂检查 `train.log` 中的 `Graph Break Reason` 与调用位置。编译签名和块数无法证明全图捕获。
- 审计读取 `exit.json`、`train.log`、`progress.jsonl` 和 `model/precision_report.json`。要求退出 0、完成事件、连续有效步、有限 loss、尝试数与提交数一致、零跳步、零非有限梯度、零重放和丢窗。Jetfire 日志的 `skipped` 是跳过的投影数。编译组核对 Krea 编译签名或 Qwen 32/32 块日志。
- 步时为相邻 step 时间戳差，含优化器及日志等墙钟开销。Anima 排除前 5 步，其余排除前 2 步，质量组另排除每百步保存。峰值取全部 step 的 `cuda/max_memory_allocated_gb`（训练器实际用 GiB）乘 1024。
- ABBA 先取每臂稳态中位数，再取同字母两臂中位数。`1 − B/A` ≥ `--min-gain` 且 B 最大峰值减 A 最大峰值 ≤ `--max-extra-mib` 才通过。默认两项均为 0，可在规划时指定，例如 `--min-gain 0.02 --max-extra-mib 64`。Z 与四族质量组按同族、同 swap 汇报相对 BF16 的差值。
- 每臂要求 `model/probe.safetensors`。质量组还要求 100/200/300/400 步的 `probe-stepNNNNNNNN.safetensors`。CPU 逐张量检查有限性、配套 up/down/alpha、rank、每个 up 非零、步数与族/底模/后端标记，并对照同套同族各臂键、形状和 dtype。
- `result.json` 和 `summary.md` 保存判定。出现 FAIL 或缺证据时返回非零，先查失败臂的日志、账本和缺失文件。400 步通过表示更新及存档符合协议，出图和留出集质量另验。
