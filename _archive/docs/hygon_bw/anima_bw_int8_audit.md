# Anima 28L 在海光 BW 上的 rocBLAS INT8 与 LoRA16 v4 审计

状态：已归档（由 [native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md)、[pareto_16_64gb_gfx936.md](../../../docs/hygon_bw/pareto_16_64gb_gfx936.md) 与 [pitfalls.md](../../../docs/hygon_bw/pitfalls.md) 吸收取代；原初轮真卡实测见 [native_int8_gfx936.md §4.3](../../../docs/hygon_bw/native_int8_gfx936.md)）

代码基线 `9b44e48b`，证据等级 L0。目标为 Linux DTK、gfx936 Wave64、常驻 BF16 冻结基座、普通 LoRA 训练。本文只审计 28 层 f8/c16/p2，未对 40 层、DC-Gen 或预量化文件作验收。

## 启用结论

| 项目 | 判定 | 实际边界 |
| --- | --- | --- |
| rocBLAS 行量化 INT8 | 现有训练接线可用 | 先满足下方 Jetfire 条件，再设 `DRAGON_BW_INT8_BACKEND=rocblas`。主干每层 7 个投影，共 196 个 |
| LoRA16 v4_lds16 | 可直接选前、反向变体 | 单个普通 rank 16 适配器。必须分别选择两个 variant，单开融合用的是其他默认值 |
| 自注意力 Q/K RMSNorm + RoPE v3 | 可直接走共享入口 | eager、冻结 Q/K norm，加 `DRAGON_DIT_TRITON_FUSION=rope DRAGON_BW_HIP_FUSE_ROPE=1 DRAGON_BW_HIP_ROPE_VARIANT=v3` |
| `share_qkv` | 主干无三路重复量化 | self 已合 QKV，cross 已合 KV。环境变量本身不会在 Anima 建立共享作用域 |
| 独立 gated residual | 需小补丁 | 5D 输入需先展成 3D，当前即使开关打开也会回退 Triton。两个 residual + LayerNorm 组合另有入口 |
| `bw_norm_quant`、SiTU-GLU | 本轮禁用 | 主干需要居中的 LayerNorm 和 GELU。MOSS 的 RMSNorm 量化与 SiTU-GLU 均不等价 |
| `torch_compile` / `compile_blocks` | 本轮禁用 | 训练预检只警告。HIP 裸指针调用有断图及编译失败风险，未获得目标栈编译证据 |

[Anima 历史剖析第 4 节](anima_validation.md) 的 `824.7 ms/step`、峰值 allocated `32.03 GiB` 对应真实权重、4200 token、bs=2、FA2、已编译、无重算、含优化器。`40.5%` 的分母是三步累计 kernel 时间，范围包含其他 GEMM。[BW 原生 INT8 记录](../../../docs/hygon_bw/native_int8_gfx936.md) 含 `Anima_4032` 单算子探针，`0.85 s/step` 来自 MOSS 42L 组合。两者都不能给出本文三臂的 Anima 加速比。

## 一键基准

在[已配置 DTK 的环境](../../../docs/hygon_bw/environment.md)中核对 `hy-smi`，选定空闲且已分配的 BW，使其为当前可见设备。从仓库根目录执行，每条命令独立运行，结果按 JSON 行输出到 stdout。

```bash
python bench/hygon_bw/bench_anima_bw_int8.py
python bench/hygon_bw/bench_anima_bw_int8.py --layers 28 --m 8400
```

第一条跑完整单层矩阵。第二条是可选的 28 个独立 Block 串联，bs=2，无重算，显存压力高。先查单层结果及整卡余量，OOM 时保留失败臂和参数。`--m 4200 --warmup 2 --iters 5` 可缩短窗口。默认 `--attn-mode flash`，显式 `--attn-mode torch` 另测 SDPA，单独报告其时间与显存。

| `--m` | B × H × W（patch） | 每样本 self 长度 | cross Q × KV | KV 投影行数 |
| ---: | --- | ---: | --- | ---: |
| 4032 | 1 × 63 × 64 | 4032 | 4032 × 512 | 512 |
| 4200 | 1 × 60 × 70 | 4200 | 4200 × 512 | 512 |
| 4224 | 1 × 64 × 66 | 4224 | 4224 × 512 | 512 |
| 8400 | 2 × 60 × 70 | 4200 | 4200 × 512 | 1024 |

`M=B·H·W` 只合并 Linear 的行。4224 是独立合成网格，未给 4200 补 token。主干接收 `[B,1,H,W,2048]`，文本保持 `[B,512,1024]` 全长，无裁剪、无 `crossattn_seqlens` 掩码（`library/anima/models.py:2739–2751`）。

- [基准脚本](../../../bench/hygon_bw/bench_anima_bw_int8.py) 调用真实 `Block.forward`、`VideoRopePosition3DEmb`、`AttentionParams` 和 `LoRAModule.apply_to()`，再调生产 `apply_jetfire_to_training_model`。每臂同 seed 重建基座与适配器，每个 M 固定输入、条件与上游 dY。使用 BF16 基座、FP32 LoRA 主参数、BF16 矩阵乘、rank=alpha=16。`lora_up` 用标准差 0.01 的非零初始化，共享 AdaLN 调制用标准差 0.25 的合成张量，避免初始零门或零 B 让梯度校验失效。
- 顺序为 `bf16_eager`、`bw_rocblas`（显式关 LoRA 融合）、`bw_rocblas+fuse_lora_v4_lds16`（双向 v4）。三臂都关闭额外 DiT 融合、RoPE HIP 加速和共享量化，保留标准 RoPE 数学。脚本覆盖相关环境变量，不运行优化器、VAE、文本编码器、LLM adapter、patch/final 或文件加载。
- `accuracy` 以 BF16 为参考，用 CPU FP64 计算 `cos_y`、`cos_dx` 和全部 up/down 权重梯度的最小余弦 `min_lora_g`，记录最差参数名。融合臂额外给出 `vs_unfused_int8`。默认探索门槛为 y、dX ≥ 0.99，每个梯度 ≥ 0.95，可用 `--min-cos` 和 `--min-grad-cos` 预先指定。非有限、缺失或整张量全零均失败。这些门槛仅适用于合成探针，未校准长训质量。
- 精度步后默认预热 3 次，计时 10 次。`timing` 输出设备 Event 前向、反向和整段的原值、中位数、总体标准差（ms），`speedup_vs_bf16` 为同 M 两臂整段中位数之比。`alloc_gib`、`reserved_gib` 为预热后重置峰值计数的 PyTorch 窗口峰值，含模型、输入与梯度，排除初始化、打包、CPU 参考和 profiler。整卡占用另查 `hy-smi`。
- `profile.per_layer` 来自额外一次 Kineto 采样，仅此处在 block 间 detach 并逆序逐层回传实际 dX，保证层间事件可分。`k_bw_quant` 和 `lora_v4_epilogue` 统计 HIP kernel 时间，`_int_mm` 和 `lora_mm` 统计对应 ATen 调用关联的设备时间，后者按矩阵末两维含 rank 16 筛选。融合尾声含基座反量化，不能全部归给 LoRA。分项不覆盖 elementwise、注意力等其他开销。
- 文本固定且无 dContext。两 INT8 臂每层量化和 `_int_mm` 各为前 7 / 后 6 次，融合臂 v4 同样 7 / 6。LoRA 独立矩阵乘由 14 / 27 变为 7 / 21。逐层检查 `_int_mm` 两个操作数的形状。按各类别时间顺序拆分各层前向和逆序反向，形状、事件数或设备时间异常时输出 `profile_failed`，不分摊缺失数据。启动时另检查双向 v4 解析和 lane 映射。`--no-profile` 仅用于跳过 Kineto 的诊断，不能作为实际内核命中证明。
- 验收看退出码 0、`complete.accuracy_passed=true` 和 `kernel_counts_passed=true`。余弦低于门槛或归因失败时保留其余臂后返回非零，非有限、加载或执行异常立即中止。上卡需另存实际命令、版本、卡号、负载、日志和退出码，重复窗口复核波动。要与历史步时比较，还须同权重、缓存、优化器和批量的真实训练对照，单列已编译 BF16。

## 投影清单

`library/anima/weights.py:175–180,218–237` 采用 16 通道、空间 patch 2、时间 patch 1，层数来自 checkpoint。下文 `models.py` 指 [library/anima/models.py](../../../library/anima/models.py)。其 `1942–1957,2024–2056` 传入 2048、16 头、每头 128、文本宽 1024、AdaLN 瓶颈 256。`1419` 取 `int(2048 × 4.0) = 8192`，`586–593` 用 GELU。`Block` 单独构造时 `use_adaln_lora` 默认 false，基准按 `Anima` 显式设 true。

`(K,N)` 表示输入和输出宽度，原权重为 `[N,K]`。表中“对齐”仅检查 `K%64==0 && N%128==0`。按冻结、无跳过后缀、`min_features=32` 列出，实际打包另受作用域与别名约束。

| 运行时 Linear 路径 | (K,N) | bias | 对齐 | 范围与行数 | `models.py` 行 |
| --- | --- | --- | --- | --- | --- |
| `blocks.i.self_attn.qkv_proj` | (2048,6144) | 无 | 是 | main_blocks，M | 683–684,737–739 |
| `blocks.i.self_attn.output_proj` | (2048,2048) | 无 | 是 | main_blocks，M | 693,831 |
| `blocks.i.cross_attn.q_proj` | (2048,2048) | 无 | 是 | main_blocks，M | 686,737 |
| `blocks.i.cross_attn.kv_proj` | (1024,4096) | 无 | 是 | main_blocks，B×512 | 687,741–743 |
| `blocks.i.cross_attn.output_proj` | (2048,2048) | 无 | 是 | main_blocks，M | 693,831 |
| `blocks.i.mlp.layer1` / `layer2` | (2048,8192) / (8192,2048) | 无 | 是 | main_blocks、mlp，M | 592–593,610–627 |
| `blocks.i.adaln_fused_down.1` | (2048,768) | 无 | 是 | 仅 all，B×1 | 1422–1426,1587 |
| `blocks.i.adaln_up_{self_attn,cross_attn,mlp}` | 各 (256,6144) | 无 | 是 | 仅 all，B×1 | 1427–1429,1594–1602 |
| `x_embedder.proj.1` | (68,2048) | 无 | K 否 | 仅 all，M，K=17×2×2 | 1235–1249,2439–2448 |
| `t_embedder.1.linear_1` / `linear_2` | (2048,2048) / (2048,6144) | 无 | 是 | 仅 all，B×1 | 1157–1163,2017–2022 |
| `final_layer.adaln_modulation.1` / `.2` | (2048,256) / (256,4096) | 无 | 是 | 仅 all，B×1 | 1296–1306 |
| `final_layer.linear` | (2048,64) | 无 | N 否 | 仅 all，M，满足 rocBLAS 分支 | 1287–1294 |
| `pooled_text_proj.0` / `.2` | (1024,2048) / (2048,2048) | 有 | 是 | 仅 all，B，默认不执行 | 2060–2075,2713–2723 |
| `llm_adapter.blocks.j.{self_attn,cross_attn}.{q_proj,k_proj,v_proj,o_proj}` | 各 (1024,1024) | 无 | 是 | 仅 all，B×对应文本长度 | 2974–2988,3008–3016,3128–3147 |
| `llm_adapter.blocks.j.mlp.0` / `.2` | (1024,4096) / (4096,1024) | 有 | 是 | 仅 all，B×目标长度 | 3120–3122,3152–3156 |
| `llm_adapter.out_proj` | (1024,1024) | 有 | 是 | 仅 all，B×目标长度 | 3219–3237 |

- `i=0..27`，`j=0..5`。标准结构合计 `28×11 + 6×10 + 1 + 8 = 377` 个 Linear，前提是保留可选模块。`llm_adapter.in_proj` 在同宽时是 Identity，`embed` 是 Embedding。已有 adapter 输出缓存时可以不执行整段（`models.py:2647–2659`）。`use_adaln_lora=false` 的三条 `adaln_modulation_*.1` 分支不在本配置中。
- 磁盘 self `q_proj/k_proj/v_proj` 各 (2048,2048)，cross `k_proj/v_proj` 各 (1024,2048)，均无 bias。加载时沿输出维拼接。三条 AdaLN down 各 (2048,256) 也会合并。参见 `library/anima/weights.py:51–133` 和 `networks/attn_fuse.py:47–59`。主干输出名为 `output_proj`，LLM adapter 才使用 `o_proj`。
- `library/quantization/frozen_linear_wiring.py:13–56` 要求精确 `nn.Linear`、非 meta 且有存储、权重及可选 bias 冻结。`main_blocks` 排除 AdaLN、LLM adapter 和栈外模块，`mlp` 只留 56 个。`all` 放宽名称过滤，仍受特例排除、全部别名同域及 `DRAGON_BW_INT8_SKIP` 逗号分隔后缀限制。跳过的权重保持原路径。仅七投影的理论权重差为每层 `120 MiB − (60 MiB + 26624×4 B)`，28 层约省 1.64 GiB，未计激活和临时张量。

## 原生分派、回退与 LoRA 边界

训练先在合并后的配置中确认 `base_compute="w8a8_jetfire"`、`mixed_precision="bf16"`、`jetfire_mode="bidirectional_int8"`、`jetfire_scope="main_blocks"`、`blocks_to_swap=0`、`jetfire_fused_nonlinear=false`、`jetfire_stochastic_rounding=false`、`torch_compile=false`，清空 `DRAGON_JETFIRE_K128_BLOCKS` 和 `DRAGON_BW_INT8_SKIP`。普通 LoRA 设 `network_dim=16`、`network_alpha=16`，关闭 Ortho、路由、通道缩放与时间步掩码，省略三种 dropout。`configs/base.toml:138` 默认开编译，`configs/methods/lora.toml:24–26,49–68` 默认 rank 32 且有多项变体，单改 rank 不足以保证融合。

下列变量用于已满足上述条件的训练进程。基准脚本自行逐臂设置。

```bash
export DRAGON_BW_INT8_BACKEND=rocblas
export DRAGON_BW_INT8_FUSE_LORA=1
export DRAGON_BW_INT8_FUSE_LORA_BWD=1
export DRAGON_BW_HIP_LORA_FWD_VARIANT=v4_lds16
export DRAGON_BW_HIP_LORA_BWD_VARIANT=v4_lds16
```

1. `library/training/bootstrap_helpers.py:369–435` 按模型族和 base_compute 调用 [jetfire_wiring.py](../../../library/quantization/jetfire_wiring.py) `237–275`。ROCm、后端非 off、无 swap、无 nonlinear 融合、无 K128 选层、双向 INT8 才进入原生分支。否则按常规 Jetfire 处理或被其他检查拒绝。`_jetfire_cuda_ops.py:277–281` 在 ROCm 早退。原生模式固定行量化，不使用通用的 E8M0、随机舍入或 dX 转置缓存。日志须看 `mode=bw_rocblas_rowwise` 和 `fused_r16`，`bootstrap_helpers.py:423` 的 backend 二选一在 HIP 可能显示 triton。
2. 下文 `HIP` 指 [_jetfire_hip_ops.py](../../../library/quantization/_jetfire_hip_ops.py)。`HIP:109–154,571–575` 在原生库不可用时拒绝打包。`161–178,389–410` 将权重按输出通道量化，一份连续 INT8 `[K,N]` 加 FP32 尺度（int32 存位）。`253–340` 对前向 X、反向带列尺度的 dY 逐行量化，反向用转置视图。`jetfire_bw_kernels.hip:492–513` 显示表内主干宽度均走 256 线程单遍量化。
3. 本仓 rocBLAS 包装分支要求 `M≥17` 且 K、N 均为 8 的倍数。四个 M 和文本 KV 都满足。`K=68` 的 patch 和小 M 的时间、调制、池化投影即使被 `all` 打包，也会从 INT8 权重反量化再做 BF16 乘法，仍有权重量化误差。`N=64` 的 final 在常规 BF16 下可进 `_int_mm`。`models.py:1331–1333,1363–1369` 的 FP32 残差路径直读 final 权重，释放存储后不可依赖该回退。建议限定 main_blocks。底层 `_int_mm` 或 HIP 发射异常会抛错。
4. `M%128==0 && N%128==0 && K%64==0` 仅控制手写 mmac 前向。图像四档中只有 4224 满足 M 对齐，KV 的 512/1024 也满足。mmac 非整块回到 `_int_mm`，dX 始终按上述小尺寸检查选择 `_int_mm` 或 BF16。rocblas 模式不要求 M 对齐到 128。
5. `networks/lora_modules/lora.py:16–95` 定义真实 `LoRAModule`，`base.py:185–210,230–233` 设置 `scale=alpha/r` 并替换原 forward。`HIP:525–541,578–628` 在 `DRAGON_BW_INT8_FUSE_LORA` 启用（默认开）时只接受单适配器、类名精确匹配、模块实际 rank 16、无 bias 的线性 down/up、三种 dropout 均为 None（0.0 也不满足）、无通道缩放、无 `_has_gate` 和实例 `_forward` 覆盖。非 16、堆叠或不满足条件时保留适配器调用链，只替换冻结基座。DoRA 在 `frozen_linear_wiring.py:63–68` 被拒绝。逐层 rank 覆盖以 `networks/lora_anima/targeting.py:123–143` 为准。
6. `HIP:441–521` 的前向先算 down，再融合反量化、up、缩放和加法。当 `M<17`、K 或 N 非 8 倍数或 up 非 `[N,16]` 时走普通基座加单独 up，跳过反向融合。dX 还要求输入需要梯度、`M≥17`、`K%4==0`、down 为 `[16,K]` 且反向开关为 1。dUp、dLX、dDown 仍为独立矩阵乘。反向融合默认开，默认变体为前向 `orig`、反向 `v3_lds8`。可选库解析失败时前向可退回原融合核、反向退回基座 dX 加独立乘法。`_bw_lora_epilogue_ops.py:86–135,168–180` 检查连续性和指针对齐，`bw_lora_epilogue_kernels.hip:307–320` 的 v4 按 64×128 覆盖尾块，输出宽非 8 倍数转 v3。
7. **T-LoRA 动态掩码与 Eval 切换护栏（已修复并补 CPU 单测 `tests/test_bw_rowwise_tlora_guard.py`）**。`jetfire_wiring.py` 现已透传 `use_timestep_mask`，`_is_fusable_lora16` 在 `use_timestep_mask=True`、`fp32_compute=True` 或 `_timestep_mask` 非全 1 / meta 时自动跳过 LoRA16 融合并保留 BW INT8 基座；`_install_fused_lora16` 在 `eval()` 且启用未 merge 时转发至 `orig_lora_fwd(inputs)`（不再丢失 LoRA 增量）。真卡数值与采样回归仍待后续验收。

## 接线位置和禁用项

### 共享量化

`models.py:727–743` 每层 self 只有一次 `qkv_proj(x)`，cross 用不同输入执行 `q_proj(x)` 与 `kv_proj(context)`。[MOSS 的三路调用](../../../library/models/moss_image/math.py) 在 `349–361` 显式进入 `bw_qkv_prequant`。Anima 主干没有这段调用，给单个 fused QKV 加作用域也不会减少量化次数。

`HIP:198–250,352,458` 只复用同设备、地址、形状、版本的连续 2D/3D BF16 输入，拒绝 inference tensor，要求连续 INT8 `[M,K]` 与 FP32 `[M]`。`bw_qkv_prequant` 另查 ROCm、`DRAGON_BW_HIP_SHARE_QKV_QUANT`（未设时随原生后端启用）、`K%8==0` 和 `M≥17`，已有作用域则复用。可选最小接线均未实施。

- 主干可在 `models.py:2775–2782` 的 `_run_blocks` 外对同一 `crossattn_emb` 建立一次 `bw_qkv_prequant`，限定 eager、无重算、至少两个已打包 KV、输入不变。`2593–2599` 将同一文本传给各层，理论上可将 28 次文本量化减为 1 次。每层 KV 权重不同，投影仍须分别执行。
- 若另测 `scope=all` 且实际运行 LLM adapter，可在 `models.py:3008–3016` 对全部已打包的 self Q/K/V 包一层 `with bw_qkv_prequant(x)`。cross 只对同源 K/V 包 `with bw_qkv_prequant(context)`，不可与来自目标文本的 Q 共享。检查缓存命中和实际消费者数量后再评估收益。

### RoPE、残差和归一化

- `models.py:508–556,683–693,745–757,1005–1016` 明确调用 `_rotate_half(..., False)`，按前后 64 通道配对，T/H/W 半表整体重复两遍。主干 self 的 Q/K 为 `[B,S,16,128]`，RMSNorm eps 为 `1e-6`。`library/anima/eager_fusion.py:73–106` 检查 eager、hooks 和 rope 开关。`library/ops/rope.py:112–127,259–272,317–334` 接受 `[S,1,1,128]` 表并验证重复半表，`bw_hip_rope.py:116–142,219–271` 接受 packed stride 和 BSHD 输出。只设 `DRAGON_BW_ROPE=v3` 不会开启上述共享分派。HIP 失败可回退 Triton，实测需查 `rope_kernel_v3`。cross 只做 Q/K RMSNorm，无 RoPE。LLM adapter 虽也 split-half，但 D=64，不能直用此核。
- `models.py:1539–1552,1678–1682,1727–1731,1795–1797` 对三个分支做 gated residual。开启 `DRAGON_DIT_TRITON_FUSION=norm` 时，前两处通常由 `eager_fusion.py:44–58` 的 `is_rms=False` 组合处理。独立路径 `61–70` 将 5D X/out 传给 `library/ops/norm_mod.py:384–434`，而 `bw_hip_norm_quant.py:123–140,240–264` 只接受 2D/3D，捕获 ValueError 后警告并退回 Triton。最小补丁在 `eager_fusion.py:70` 限定 BF16、T=1、ROCm 和 `DRAGON_BW_HIP_FUSE_RESIDUAL=1`，将 X/out 各 `flatten(1,3)`，gate 取 `[:,0,0,0]`，调用现有 `fused_residual_gate` 后 `reshape_as(x)`，沿用其 autograd。先测 MLP 尾部。若要覆盖前两处，还要在 `47–53` 显式让组合路径让位，再测拆开归一化的代价。
- `models.py:1396–1419,1632–1642` 的三个 pre-norm 均为无仿射 LayerNorm，需要减均值。`bw_hip_norm_quant.py:166–191` 与 `bw_norm_quant_kernels.hip:124` 使用 RMS，`norm_mod.py:329–381` 的冻结包装也按 RMS 反传。仅展平、传空权重或打开 `DRAGON_BW_HIP_FUSE_NORM_QUANT` 都不能等价替换。若开发新核，需增加居中统计、匹配的反向、调制梯度和供 LoRA 使用的 BF16 输出，再以同一 3D 张量在投影前共享 codes。当前保留原生 LayerNorm。

### 编译风险

`library/training/compat/quant_checks.py:390–394` 只发 `jetfire_torch_compile` 警告。`library/training/bootstrap.py:540–546,577–581,617,690` 顺序为 apply/load → 打包 → 可选编译。`library/runtime/convrot/checks.py:21–56` 拒绝已编译模型再打包，无法保护后续编译。`library/runtime/harness.py:625–634` 最终到 `models.py:2369–2404`，按块编译 `_forward`，未要求 fullgraph。

`HIP:157–158,181–195,269–300,343–386,437–521` 通过 Python autograd.Function、线程局部状态、`data_ptr()`、当前 stream 和 ctypes 裸指针调用 HIP，未用有 fake/meta 实现的自定义算子封装。静态判断为 Dynamo 有断图风险，严格整图捕获可能直接失败。不能据此认定某个 DTK 版本一定报 Inductor 错误，也不能从 BF16 或其他 Jetfire 编译结果推断可用。FA2 的 custom_op 只覆盖注意力。

首测保持 eager。后续如需小范围隔离，在 `HIP:404–410,591–610` 两个实际 forward 闭包外显式 `torch.compiler.disable`，接受每投影断图。若目标为整图，则需将原生前后向注册为带 fake/meta 与梯度契约的算子。另开验证窗口，固定三臂输入，记录 `TORCH_LOGS=graph_breaks,recompiles`、首编异常及稳态前反向数值，再决定是否放开。
