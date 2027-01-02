# Z-Image 在单卡海光 BW 上的兼容性与 P2 基线

状态：已归档（由 [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md) 吸收取代）。原记录状态：P1 静态审计（L0）与 CPU 启动契约检查（L1）。目标为 gfx936、80 CU、64 GiB、DTK 26.04。未在 BW 执行本页训练或合成基准。

**先验证 Diffusers 的 FlashAttention 2 提供方，再比较三档 LoRA。** 主干七个投影的形状满足 BW 逐行 INT8 与 LoRA16 尾声要求。现有 HIP RoPE v3 的通道配对不同，冻结 Norm 量化封装也不能直接接收空 shift。B1、B2 都使用通用 eager 融合，避免把未接通的 HIP 核计入收益。

行号基于仓库 `b394f73d`。下文 `Z/`、`Q/`、`O/`、`T/` 分别表示 [library/models/z_image/](../../../library/models/z_image/)、[library/quantization/](../../../library/quantization/)、[library/ops/](../../../library/ops/) 和 [library/training/](../../../library/training/)。依赖行号取自本机可读的 Diffusers 0.38.0 源码，`D/` 表示其包内 `diffusers/models/`。远端版本见 [环境记录](../../../docs/hygon_bw/environment.md) 第 26–31 行，仓库另在 `pyproject.toml:13` 固定 Git 版本，P2 应记录实际导入版本。

## 1. 模型与训练契约

| 检查项 | 事实与影响 | 源码位置 |
| --- | --- | --- |
| Diffusers DiT | `dim=3840`，`n_heads=30`，`n_kv_heads=30`，`headdim=128`，`cap_feat_dim=2560`，`qk_norm=true`，`norm_eps=1e-5`。RoPE 三轴 32/48/48，theta 256 | `Z/configs/transformer/config.json:2-18`，`D/transformers/transformer_z_image.py:196-220,475-480` |
| 30 主块 + 2 层 refiner | `n_refiner_layers=2` **每支各两层**。noise 带调制，context 不带调制，无 SigLIP。共 34 个 block，只有 `layers.0..29` 属于主栈 | `Z/weights.py:240-259`，`D/transformers/transformer_z_image.py:410-439,441-474`，`library/models/family_registry.py:364-370` |
| SwiGLU | `w1/w3` 各 3840→10240，`w2` 为 10240→3840。中间宽度为 `int(8*3840/3)`，计算 `w2(SiLU(w1(x)) * w3(x))` | `D/transformers/transformer_z_image.py:169-180,213`，`Z/eager_fusion.py:82-115` |
| LoRA16 | `attn_mlp` 对 ZImageTransformerBlock 排除 AdaLN，不训练 TE。四个 attention 投影为 `to_q/to_k/to_v/to_out.0`，另有三个 FFN 投影。类匹配可覆盖 refiner，不能用模型总 LoRA 数推断 INT8 覆盖 | `Z/lora_targets.py:11-39`，`configs/methods/z_image_lora.toml:8-17,38-42` |
| 加载与精度 | 三个路径同指官方 Diffusers 根，分别解析 transformer、text_encoder、vae，并从 tokenizer 子目录加载。HIP 路径检查原生 BF16，拒绝 FP8、BNB/NF4 和混合 NF4。B2 也从稠密 BF16 加载 | `Z/weights.py:37-71,135-178,349-357,406-431,457-475`，`T/model_loading.py:319-344` |
| 缓存与形状 | Qwen3 最大长度 512，取倒数第二层与 bool mask，按有效 token 生成 prompt 列表。Flux VAE 压缩 8 倍，16 通道，空间 patch 2。loss 输入 `[B,16,1,H,W]`，模型时间 `1-σ`，输出取负 | `Z/strategy.py:19-48,63-80,85-125`，`Z/family.py:33-89,111-130`，`library/models/latent_space.py:121-130` |
| 硬约束 | **torch_compile=false**。开编译触发 `z_image_torch_compile`。关闭 selective checkpoint 和 CPU/Unsloth offload，重算只用 full 或关闭。普通 swap 允许 0..28，BW INT8 要求 0 | `T/compat/family_contracts.py:134-187`，`library/models/family_registry.py:379-385`，`Q/jetfire_wiring.py:259-262` |
| 时间与推理 | 训练用 default sampler、uniform、1000 步离散网格、`discrete_flow_shift=6.0`、权重 none、L2、caption dropout 0。独立推理支持 single/batch，仅 `euler`，默认 `flow_shift=6.0` | `Z/family.py:11-30`，`T/compat/family_contracts.py:205-264`，`Z/inference_runner.py:63-71,141-150`，`library/models/family_registry.py:355-362` |

## 2. 注意力与融合边界

- **Flash 依赖检查先于稠密分派。** `attn_mode=flash` 要求 BF16，先用 Diffusers 上下文检查 `FLASH_VARLEN`，再逐实例绑定。存在 `FLASH` 枚举时安装专用 processor，B0 关闭 Triton 融合仍经过此步。缺少提供方或找不到处理器时直接报错。见 `Z/attention_backend.py:48-79,81-120`。
- **稠密与变长要分测。** 非 HIP native、后端为 `FLASH_VARLEN`、无 mask 且无并行配置时改派稠密 `FLASH`。有 padding mask 时保留 `flash_varlen`，可回原 Diffusers processor，或在 eager 路径将二维 mask 扩成 `[B,1,1,S]`。变长路径逐样本切 K/V 再拼接，有主机同步和复制风险。见 `Z/eager_fusion.py:122-142,165-182,203-206`，`D/transformers/transformer_z_image.py:879-892`，`D/attention_dispatch.py:2632-2658`。
- **BW 风险。** Diffusers 0.38.0 检查 FA 版本 ≥2.6.3，还导入私有 `_wrapped_flash_attn_forward/backward`。DTK wheel 的包版本和模块版本可能不同，已有缺符号记录。即使 BS=1 也可能在预检失败。见 `D/attention_dispatch.py:59-68,78-95,513-518`，`docs/hygon_bw/environment.md:28`，`docs/hygon_bw/pitfalls.md:15-19,42,50`。若失败，保留失败日志，三档另用 `ATTN_MODE=torch` 走 HIP guarded native SDPA，单独报告。见 `Z/attention_backend.py:95-101`，`Z/eager_fusion.py:169-175,195-200`。
- **RoPE 不可直连。** `fused_qknorm_rope_cos_sin` 传 BF16 BSHD 的 Q/K、可选 norm 权重、eps 与复数频率的 real/imag，即宽 64 的 cos/sin，`interleaved=True` 旋转相邻通道。共享 HIP 门禁要求冻结 norm、`interleaved=False` 和重复半表宽 128。底层 `bw_rope_v3` 虽接受宽 64 的紧凑表，仍只做 split-half。仅复制表或改 flag 会改变旋转配对。保持通用 Triton 分支。见 `Z/eager_fusion.py:143-164`，`O/rope.py:240-259,339-362,378-418`，`O/bw_hip_rope.py:131-142,219-254`。
- **RMSNorm 数学相容，封装不相容。** Z-Image 的 `rms_norm_mod` 调用 `fused_rmsnorm_mod(x, weight, scale, shift=None, eps=norm.eps, scale_offset=1.0)`，残差是 `x + tanh(gate) * RMSNorm(branch)`。底层 `bw_norm_quant` 支持空 shift，固定乘 `1+scale`，须用 `weight_offset=0`、显式 eps=1e-5、连续对齐的 BF16 数据。3840 ≤ 8192。上层 `_BWNormModQuant` 直接对 shift 调 `.contiguous()`，默认 eps=1e-6，反向也不回传调制和权重梯度。若将空 shift 传给冻结封装，`bw_frozen_norm_mod_quant` 会捕获 AttributeError、告警并返回 None，不能据此认定命中 HIP 核。Z-Image 当前没有把该核输出的 codes/scales 接到投影。见 `Z/eager_fusion.py:209-234`，`O/norm_mod.py:17,330-381,556-564`，`O/bw_hip_norm_quant.py:110-150,166-176`，`Q/csrc/hip/bw_norm_quant_kernels.hip:124-139`。

## 3. B2 的 bw_int8 / rocblas 路径与字节账

1. `network.apply_to` 和可选权重加载之后再冻结基座打包。选择 `base_compute=w8a8_jetfire`、`jetfire_mode=bidirectional_int8`、`jetfire_scope=main_blocks`、`DRAGON_BW_INT8_BACKEND=rocblas`。须为 ROCm、无 swap、无 Jetfire fused nonlinear、无 K128 名单。满足时提前返回 `bw_rocblas_rowwise`，跳过通用 Jetfire producer hooks。见 `T/bootstrap.py:540-549,577-581`，`T/bootstrap_helpers.py:419-445`，`Q/jetfire_wiring.py:231-279,310-320`，`Q/_jetfire_cuda_ops.py:319-323`。
2. `layers.N.feed_forward.w2` 是 down。K128 名单映射也指向 w2，但开启它会绕开 BW 分支。当前靠主栈路径与冻结 Linear 资格入选。排除 embedding、norm、AdaLN、refiner 和 `t_embedder.mlp.0`，预期 **30 × 7 = 210** 个主投影。逐行量化后调用 `torch._int_mm`，dX 前将权重行尺度乘入 dY 再量化。见 `Q/jetfire_wiring.py:44,66-89`，`Q/frozen_linear_wiring.py:13-38,49-56`，`Q/_jetfire_hip_ops.py:162-179,272-315,677-714`。
3. **LoRA16 v4_lds16 资格。** 每层单个普通 LoRAModule，rank 16、无偏置的 down/up Linear，三项 dropout 均为 None，禁动态时间步 mask、通道缩放、门控、自定义实例 `_forward` 和 FP32 强制计算，静态 mask 缺省或全 1。开启融合，adapter 在训练、启用且未合并状态。前后向都选 v4，dX 需梯度并打开反向融合。要求 `M=B*S ≥ 17`，K/N 为 8 的倍数，up/down 形状为 `[N,16]`、`[16,K]`。小 M 可回退 BF16 反量化，扩展不可用可能回原尾声。以日志 `fused_r16` 和 Kineto 实际核名复核。见 `Q/_jetfire_hip_ops.py:428-449,475-503,513-530,540-568,577-601,663-695`，`Q/_bw_lora_epilogue_ops.py:96-118,168-180`。Anima 专用绑定标志不适合作为 Z-Image 命中判据。

每块七个无偏置投影合计 `P7 = 4×3840² + 3×3840×10240 = 176,947,200` 个权重，`N7 = 5×3840 + 2×10240 = 39,680` 个输出通道。rocBLAS 保存连续 INT8 `[K,N]` 及 FP32 行尺度（用 int32 存位），WT=1 再存一份连续 `[N,K]` 供 dX。见 `Q/_jetfire_hip_ops.py:305-315,398-417`。

| 仅主栈七投影 | 每块字节 | 30 块字节 | GiB |
| --- | ---: | ---: | ---: |
| BF16，2P7 | 353,894,400 | 10,616,832,000 | 9.8877 |
| WT=0，P7 + 4N7 | 177,105,920 | 5,313,177,600 | 4.9483 |
| WT=1，2P7 + 4N7 | 354,053,120 | 10,621,593,600 | 9.8921 |

WT=0 静态节省约 4.94 GiB。WT=1 比 BF16 多 4,761,600 字节，需用步时证明转置缓存的价值。表中未计其余模型、LoRA、激活、INT32 中间结果、打包工作区或分配器开销。

## 4. 64 GiB 全量微调预算

这是稠密 DiT 全参的规划估算。P2 启动器只训练 LoRA。用仓库 JSON 在 meta 设备构造 Diffusers 0.38.0 整模，统计得 `P = 6,154,908,736`，含 34 组七投影、34 组 norm、32 组带偏置的 256→15360 调制及输入、输出、时间、文本投影和 pad token。依据 `D/transformers/transformer_z_image.py:32-48,184-224,283-292,399-439,466-474`。假定 BS=1、full gckpt、无 EMA、无 TE/VAE 常驻。以下按 2³⁰ 字节每 GiB 计，余量尚未扣除激活和工作区。

| 阶段与假设 | 静态 GiB | 卡上约余 GiB |
| --- | ---: | ---: |
| BF16 权重 + BF16 梯度，4P（粗估 23–24 GiB） | 22.93 | 41.07 |
| `muon_adamw` BF16，主栈七投影一份动量，其他参数两份矩，无 master | 35.97 | 28.03 |
| `adafactor_fp32` 反向，另有 4P 主权重，合计 8P 加分解矩（按约 48 GiB 预留） | 45.87 | 18.13，保守留 16 |
| `adafactor_fp32` 更新，BF16 权重 + FP32 主权重和 FP32 梯度，10P 加分解矩 | 57.34 | 6.66 |

分解矩及步计数按二维张量行列之和、其他张量全长、每张量另加 1 个 FP32 标量计，共 16,189,228 字节。按 MOSS 实现类比，见 `library/models/moss_image/full_ft_optim.py:197-219,340-373` 和 `scripts/moss_image/train_full_ft.py:420-444,457-479,509-532`。实际 Z-Image 参数分组、末层策略和优化器接线待实现验证。Adafactor 必须逐张量移交并释放 BF16 梯度，双份梯度同时保留达 12P ≈ 68.79 GiB。full gckpt 只减少激活，无法消除更新峰值。例取联合序列 S=4608，30 份 BF16 块输入约 0.99 GiB，另需计 refiner、重算中间量、注意力、Muon 正交化或 Adafactor 临时区、碎片和保存峰值。优先验证 Muon 首次更新及 BF16 写回的有效变化。

## 5. P2 操作与判据

[启动器](../../../scripts/hygon_bw/run_z_image_bw_opt.sh) 默认 STEPS=20、BS=1、GCKPT=1、SEED=936、AdamW 1e-4，三档都用 BF16 混合精度、flash、无编译、无 swap。显式 `GCKPT=0` 关闭重算。启动器先清理继承的 BW 档位，只提取 [LoRA 模板](../../../configs/methods/z_image_lora.toml) 第 46–59 行的数据集配置，更新 batch 和缓存位置。编译与重算是 store_true 开关，见 `T/cli_args.py:548-550,703-705`。融合 off 还需覆盖环境回退，见 `O/fusion_config.py:63-78`。

| 档位 | MODE | 主干与融合 |
| --- | --- | --- |
| B0 | `bf16` | BF16 eager，融合 off |
| B1 | `bf16-fuse` | BF16 + `norm,act,rope`，不合并投影 |
| B2 | `int8` | 同 B1 融合 + rocBLAS 双向 INT8、LoRA16 v4，默认 CACHE_WT=0 |

先在已选定的空闲 BW 上核对依赖与资产。模型根为 `/tmp/models/z_image/Z-Image`。图像目录默认 `post_image_dataset/resized`，可用 `IMAGE_DIR` 指定预处理对应的目录。缓存 `/tmp/caches/z_image` 必须预先备齐同源 `{stem}_{WxH}_z_image.npz` 与 `{stem}_z_image_te.safetensors`。训练不补缓存，见 `T/train_session.py:303-344`、`T/cli_args_verification.py:112-121`。不复用其他族缓存。

```bash
for mode in bf16 bf16-fuse int8; do
    MODE="$mode" bash scripts/hygon_bw/run_z_image_bw_opt.sh --dry-run
done
DRY_RUN=1 MODE=int8 CACHE_WT=1 bash scripts/hygon_bw/run_z_image_bw_opt.sh
```

预览不写盘。确认配置后去掉 `--dry-run` 或 `DRY_RUN=1`，逐档串行执行。每次使用新的 RUN_NAME。大输出在 `/tmp/runs/${RUN_NAME}/`，持久目录 `/root/private_data/dragon-dtk/runs/${RUN_NAME}/` 保留命令、dataset.json、训练日志、最终 LoRA 和 STATUS.json。训练退出 0 且非空适配器复制完成后写 `done` 并创建 `.READY`。建好持久目录后的普通失败写 `failed` 和退出码，不发就绪标志。参数错误、目录冲突会在运行前拒绝。默认预留前 5 步热身，比较后 15 步中位数、波动、峰值 allocated/reserved、loss、有效更新与 INT8 命中，冷启动另记。

[合成单块基准](../../../bench/hygon_bw/bench_z_image_bw_int8.py) 不需要模型权重或训练数据。以下命令只用于 P2。

```bash
python bench/hygon_bw/bench_z_image_bw_int8.py --fusion --tokens 4352 --warmup 3 --iters 10
python bench/hygon_bw/bench_z_image_bw_int8.py --fusion --batch 2 --masked
```

- 用同一块权重、非零 LoRA up、同一输入和上游梯度，先测 BF16 再原地打包。默认两臂都关闭通用融合，`--fusion` 同开。合成 S 直接表示联合序列。第二条对样本 0 的末 16 个 key 加 mask 以探测变长分派。无优化器、无重算。
- 输出 JSONL。要求 y、dX 和 14 份 LoRA 梯度有限且非零，默认 y/dX 余弦 ≥0.99，各 LoRA 梯度 ≥0.95，另报相对 L2。HIP Event 分前向、反向、总时长，保留原始样本、中位数与标准差。数值门槛仅适用于合成探针。
- 另做一次 Kineto 前反向。`Core% = 100 × (GEMM + FlashAttention 设备事件时长) / 全部设备事件时长`，按核名近似分类，保留未匹配热点。CPU 事件只用于计数，时间不重复累加。该比例不能解释为设备利用率。B2 预期逐行量化、`aten::_int_mm`、v4 尾声各 7 前向 + 7 反向，BF16 各 0。缺失覆盖时返回非零、Core% 为空，先核对 DTK tracing 与核名。`--no-profile` 仅用于排障。

## 6. P1 验证范围

- CPU 运行 `python -m pytest tests/test_z_image_bw_audit_assets_cpu.py -q`，12 项通过。三档预览的 32/32/35 个长选项另与源码注册名静态比对，均有定义。未启动训练。
- 使用本地缓存的 Python 3.12、PyTorch 2.13.0+cpu 和 Diffusers 0.38.0，直接调用基准的 `build` 和 `snapshot`。固定 seed 936，BS=1、S=32、torch 注意力、无融合。全宽 BF16 单块有 180,910,336 个基座参数、7 个适配器。y、dX 和 14 份 LoRA 梯度均有限且非零，y/dX 的 L2 范数约为 413.36/500.54。此项只覆盖 CPU 参考臂，不证明 HIP、Flash 或 INT8 正确性。
