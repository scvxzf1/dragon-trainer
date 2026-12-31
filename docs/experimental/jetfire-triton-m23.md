# Block INT8（Jetfire）：训练器与 WebUI 接线

状态：五个模型族的 CLI 和 WebUI 均开放实验选项。GA102 已通过 Krea-2 13B 换块（`bf16` 传输）、Anima 常驻编译与 MOSS-Image 1024 档 Fusion × Jetfire 短训。逐族验收范围见[多模型支持现状](../multi_model_support.md)。

CLI 和 WebUI 默认使用 `base_compute="bf16"`。显式选择 Block INT8 后，Jetfire 按 32×32 块量化冻结投影，外层混合精度由 `mixed_precision` 控制。

## CLI

模型权重及配套的 latent、文本磁盘缓存就绪后，可在训练命令中显式指定计算路径。

```bash
python tasks.py lora --base_compute blockint8 \
  --jetfire_mode bidirectional_int8 --jetfire_scope main_blocks \
  --jetfire_backward_scale fp32
```

CLI、TOML 和 WebUI 接受 `blockint8`、`block_int8`、`jetfire` 与 `w8a8_jetfire`，保存和训练元数据中的规范值为 `w8a8_jetfire`。

Linux 上的 SM75 和 SM80+ 设备优先使用原生 CUDA。首次构建需要 NVCC、ptxas、C++ 编译器和 Ninja。构建或加载失败时自动回退 Triton。可在启动前设置 `DRAGON_JETFIRE_DISABLE_CUDA_EXT=1` 选择 Triton。检查 `[jetfire]` 日志里的 `backend` 或 LoRA 文件的 `ss_jetfire_backend` 可确认实际后端。

沿用各族原有 LoRA 配置和磁盘缓存。Krea-2、Z-Image、Qwen Image 2.1、MOSS-Image 的 Jetfire 路径先在 CPU 装载未量化底模，再逐层打包；不开块交换时，共享训练流程将剩余参数和打包载荷一并迁移至训练设备。需为装载阶段预留足够主机内存。

| 选项 | 默认值 | 可选值与语义 |
| --- | --- | --- |
| `--jetfire_mode` | `bidirectional_int8` | `forward_int8_backward_bf16` 保留 INT8 前向，反向从冻结载荷恢复 BF16 权重计算输入梯度 |
| `--jetfire_scope` | `main_blocks` | 在 `blocks` / `layers` / `transformer_blocks` / `single_blocks` / `double_blocks` 中选择冻结 Linear，跳过 norm、embed、time、final、head、adaln 与调制层；`mlp` 进一步只选 MLP 投影（含 MOSS-Image 的 `ffn_up_gate` / `ffn_down`）；`all` 扩展到主干之外的合格 Linear |
| `--jetfire_backward_scale` | `fp32` | `e8m0` 可用于双向 INT8 的梯度 scale；前向 scale 按 E8M0 打包 |
| `--jetfire_stochastic_rounding` | `false` | 仅对 `bidirectional_int8` 反向 `dY` 量化启用 Philox 随机舍入；前向 `X` 和静态 `W` 保持 RTN。TOML 用 `jetfire_stochastic_rounding = true` 启用。 |
| `--jetfire_fused_nonlinear` | `false` | 在五个模型族的受支持投影前融合非线性与 32×32 INT8 量化。可用 `--no-jetfire_fused_nonlinear` 显式关闭。 |
| `--jetfire_dx_transpose_cache` | `true` | 原生 CUDA 双向 INT8 反向计算 `dX` 时，复用冻结权重的 INT8 转置，减少分块重复写入。用 `--no-jetfire_dx_transpose_cache` 关闭。 |
| `--jetfire_dx_transpose_cache_max_mib` | `384` | SM75 与 SM80+ 使用相同的 LRU 缓存上限，单位 MiB。只接受 `0..4096` 的整数，设为 `0` 也会禁用缓存。 |

### 架构适配边界

- **SM75（Turing，Tesla T10）** 上，`precision_policy.py` 将默认 `mixed_precision=bf16` 自动改写为 `fp16`。请使用 `bidirectional_int8`。预检与调度策略均拒绝 `forward_int8_backward_bf16`，预检硬错误码为 `jetfire_bf16_backward_requires_sm80`。生产主核为 Champion `T`（`FnId 8–15`，16 KiB SMEM / 64 KiB L1）。
- **SM86（Ampere，GA102）** 保留原生 `bf16`，对齐时使用 `S12` 滑窗核。`K128` 仅供显式选层实验。对无 bias、无融合 LoRA 的 E8 / FP32 尺度 `S12`，当 `K>=4096` 且已有完整波时，按 `rem = grids % (2 * sm_count)` 判断末波。若 `0 < rem <= sm_count/2`，仅将末波的每个 128×128 tile 沿 N 拆为两个 128×64 CTA（`2×128×64`）。`jetfire_sm86_tail_exp.cuh` 中的候选核不参与默认分派。
- **其他 SM80+**，包括 SM80 A100、SM89 RTX 4090 / L40S、SM90+ H100 / Blackwell，尚未专项适配。扩展自动从 `compute_80` PTX 编译目标 `sm_XX` cubin，使用通用 `jf_128_*` / `jf_64_*` 原生核，保留 C++ BF16 LoRA epilogue 和 `dX` 转置缓存。此路径不启用 SM86 的 `S12` 滑窗、K128 专项核或尾波分片。
- **低于 SM75** 的设备（如 SM70）无法使用 Jetfire 原生 CUDA cubin，自动回退到 Triton 或 ATen。BF16 反向仍要求 SM80 及以上。

Wave 11 的[架构预检](../configuration/model-training-capabilities.md#jetfire-实验组合)对其他 SM80+ 返回 `jetfire_arch_unverified_sm80_plus`，对低于 SM75 的设备返回 `jetfire_arch_unverified_pre_sm75`。两者均为非阻断警告，`strict` 下也不拦截训练。SM75 和 SM86 不触发这两类警告。

SM89 / SM90+ 可在相同模型、形状和训练配置下与原生 FP8 对照。各架构的实测范围见[双架构总报告](../findings/jetfire_dual_arch_sm75_sm86_campaign_20261231.md)。

### SM75 环境变量

以下开关默认开启，设为 `0` 可单独关闭对应优化，设为 `1` 仍须满足分派条件。

- `JETFIRE_SM75_FUSED_LORA=0|1` 控制 `U3` 融合 LoRA，要求右侧权重尺度为 E8M0，`R=1..64`。
- `JETFIRE_SM75_BM64=0|1` 控制小 M 的 `BM64×128`。仅在 `grid_128 < sm_count && !has_lora && e8_e8 && N%128==0 && K%64==0` 时启用。`grid_128` 是原 128×128 网格的 CTA 数，N、K 按补齐前的逻辑尺寸判断。`BM64×BN64` 在 T10 上未见稳定收益，不参与默认分派。

### 逐层启用前向 K128、反向 dY K32 实验

Jetfire 默认在所有投影使用 K32。仅做对照时，可在上面的双向 INT8 命令前加 `DRAGON_JETFIRE_K128_BLOCKS=0,3`，选中主干第 0、3 块的 FFN 下投影，层号从 0 开始。取消该环境变量即可恢复默认策略。层号不存在、只命中共享层的部分别名、输入或输出宽度无法被 128 整除时，打包前会报错。启动日志和 LoRA 元数据 `ss_jetfire_k128_projections` 列出实际选中的路径。

通过 WebUI 运行时，在启动服务的终端执行 `DRAGON_JETFIRE_K128_BLOCKS=0,3 ./webui.sh`。该服务启动的 Jetfire 训练子进程都会继承这一选层，包括排队任务。表单的「融合非线性」开关独立控制算子融合。再次使用运行配置时，选层取决于启动服务时的环境变量。WebUI 预检通过后，训练进程会在打包前核对实际投影和模式。

选中层的激活和冻结权重按 32×128 共享 E8M0 尺度。反向 dY 仍按 32×32 量化，可开启随机舍入。dX 复用前向打包的权重，因此也会受近似影响。SM86 对齐的 BF16 前向支持四次整数点积后统一缩放，其他路径按原 32 列网格读取重复尺度。SM86 两次对照中，4180 和 4200 行的在线前向耗时增加 13%–17%，详见 [Wave 1–2 与融合实测](../findings/jetfire_wave12_ga102_20261212.md) §15。

Z-Image 的 K128 W2 仍自动逐行缩放，反向 dY 使用 K32。Anima 选中的 K128 Down 保留完整重算，同一模型内符合下文条件的 K32 Down 可跳过重算。五族的层号、换块与首步调用次数见[整模短训记录](../findings/five_family_attention_20261223.md)。

### 融合非线性

使用 `--base_compute w8a8_jetfire --jetfire_fused_nonlinear` 启用。模型先挂载适配器、打包冻结投影，再绑定融合路径并按原门禁编译。Anima 融合 LayerNorm、AdaLN 与 GELU，MOSS-Image 融合 RMSNorm、调制与 SiTU-GLU，Krea-2 融合 RMSNorm、调制与 SwiGLU。Krea-2 在每个原始序列切片内重新划分量化块，MOSS 打包序列按样本 ID 选取调制参数。Z-Image 的 RMSNorm 与 Qwen Image 2.1 的 LayerNorm 支持仅缩放的调制，两族均融合 SwiGLU。Z-Image 按噪声掩码选择调制行，Qwen 按目标 token 掩码选择样本或共享行。

Z-Image 的无偏置冻结 W2 在融合开启和关闭时均自动按 token 缩放 SwiGLU 激活，投影后恢复幅度。双向 INT8 反向独立缩放上游梯度，避免同一分块内的大值使小行整行舍入为零。融合路径在打包前缩放 up 分支。带自定义路由或钩子的 W2 通过普通前向接收原始幅度的输入，仅在底层 Jetfire 投影内缩放。

即使关闭融合非线性，MOSS、Krea-2、Z-Image、Qwen 的多个兼容投影也可在同一次调用内共享输入编码和缩放张量。分段 FP32 LoRA 保持原切片边界，投影共用同一缩放格式时才复用。仅有冻结消费者时，浮点载体保留形状与梯度，内容未初始化，禁止读取。普通或串联 LoRA 读取真实浮点激活，并在 rank-16/BF16 等条件启用 `lora_up` 加和融合快路径。需要分段计算的 FP32 LoRA 和不支持预量化的投影按原路径执行。调整投影、适配器或钩子后，需在编译前重新绑定。使用融合非线性时调用 `apply_jetfire_fused_nonlinear(model)`，共享投影单独重绑使用 `bind_jetfire_consumers(model)`。融合激活内部以 FP32 计算，低精度路径可能与逐算子舍入产生差异。

`tests/test_jetfire_fused_nonlinear.py` 覆盖 CPU 参考一致性与离线 `sm_86` 零 spill 检查；真机 CUDA 回归见 `tests/test_jetfire_fused_nonlinear_cuda.py`，单块对照脚本见 `scripts/quantization/bench_jetfire_fused_nonlinear.py --device cuda --family all --benchmark all`。GA102 单块微基准、三族真实 `train.py` 端到端对照及 Anima 400 步 `fused + SR` 质量验收结果见 [Wave 1–2 与融合实测](../findings/jetfire_wave12_ga102_20261212.md) §8。五族单块更新、CUDA 与 Triton 回退和 SM86 GEMM 对照见同页 §14。

### Anima 的 Down 免重算

Anima 使用 `--base_compute w8a8_jetfire --jetfire_fused_nonlinear --gradient_checkpointing` 时，符合条件的层自动跳过 FFN 下投影（Down）重算。每次前向加反向只执行一次 Down 前向，Up 仍执行两次。激活编码当场消费。

适用条件为原生 CUDA、BF16、常驻 eager、标准全层检查点或 `split_attention`、双向 K32/E8M0、`jetfire_backward_scale=fp32`、`jetfire_stochastic_rounding=false`。Down 需要单个能融合升维的普通 LoRA（rank 1–64、关闭模块 dropout 和 FP32 适配器计算），末端门控须冻结。编译、换块、其他选择性检查点、CPU/Unsloth 卸载、算子级探针、有限值检查和 MLP 钩子沿用原路径。

若要同时缓存自注意力结果，关闭 `gradient_checkpointing`，改用 `--selective_checkpoint split_attention --attn_mode torch`。普通 BF16 和关闭 Jetfire 非线性融合的常驻 eager 训练也能单独使用此缓存。融合 SDPA 未命中时训练报错。详见 [Anima 自注意力缓存接线与验收](../findings/anima_split_attention_wiring_20261225.md)。

第 0 层首次命中时输出 INFO 日志 `[jetfire] Anima block=0 down_recompute=off`，其余层首次命中写入 DEBUG。SM86 上 Anima 4200 token 的配对短训峰值增加 5.47 MiB，含 AdamW 的步时收益有波动。详见 [Wave 1–2 与融合实测](../findings/jetfire_wave12_ga102_20261212.md) §17。

## WebUI

五个模型族均可在「资源 → 精度与计算后端」选择「Block INT8（Jetfire，默认原生 CUDA，自动回退 Triton）」。两种模式均可设置 `jetfire_mode`、`jetfire_scope` 和 `jetfire_fused_nonlinear`。`jetfire_backward_scale` 和 `jetfire_stochastic_rounding` 仅在 `bidirectional_int8` 时可用。导入别名时也会展开对应字段。

在 WebUI 切换到 Jetfire 或应用 Jetfire 显存预设时，通常自动开启融合非线性。Anima 和 Z-Image 在 eager 下，若 `dit_triton_fusion` 为 `auto`、`all` 或含 `norm` 的组合，WebUI 保留原选择（默认关闭）。显存规划器为这两族的 DiT `auto` 方案关闭该项。

Anima 关闭非线性融合可让 DiT 合并残差门控和后续 AdaLN，手动开启则保留 INT8 直供与符合条件的 Down 免重算。Z-Image 在 SM86 的 5 步短训中，DiT `auto` 下叠加融合后，换块 0、3 的中位步时分别增加 30、17 ms，峰值 allocated 均增加约 84.5 MiB。详见[五族融合接线与验证](../findings/jetfire_dit_fusion_ortho_20261225.md)和 [Z-Image W2 六臂](../findings/jetfire_xfam_compile_zimage_20261225.md)。

单独修改 DiT 模式、在受支持的模型族或前反向模式间切换时保留手动选择。重新打开配置时沿用保存值，撤销计算路径修改时恢复原值。CLI 和 TOML 省略该开关时默认关闭。

训练主进程在每个 epoch 结束时发送累计遥测快照，链路为 `loop.py` → `ProgressSink` → `/api/training/status` → `/next` 的 `live-monitor` 卡片。C++ custom op 快路径绕过 Python `triton_block_int8_matmul`，因此 `telemetry.dispatch.tier_hits` 仅统计 Python 层调用与回退。计数为零也可能用到了原生核。`dX` 缓存命中情况请查看 `dx_cache`。

选择 `base_compute=w8a8_jetfire` 或其别名时，WebUI 预检会主动探测硬件，按所选 GPU 的计算能力去重，并用中文提示受影响的架构。训练启动时，`bootstrap_helpers.py` 对每个进程实际使用的 CUDA 设备复用同一判定，命中时输出带 `[jetfire]` 前缀的 warning。

启用编译仍会触发通用 `jetfire_torch_compile` 警告。初次排障可用 `blocks_to_swap=0`、`torch_compile=false` 建立 eager 对照。

## 运行边界

- 在 `network.apply_to` 和 adapter 权重加载之后、投影打包与块编译之前挂载。符合维度门槛（输入、输出均至少 32）的冻结 Linear 每层只打包一次；有 LoRA 的层保留 adapter 链与 bias，释放原权重存储，无 LoRA 且未覆写前向、未挂载模块钩子的层就地替换。`[jetfire]` 启动日志列出模式、覆盖计数、权重字节以及 `stochastic_rounding` / `fused_nonlinear` / `fused_modules` / `fused_producers` / `fused_write_fp`。
- **块交换**：五族普通训练支持 `--blocks_to_swap` 配合 `--block_swap_transfer_dtype bf16`。打包在 offloader 捕获 CPU master 前完成，换块时原样搬运 INT8 codes、scale bits 和可选 bias，不转成 BF16；反向重取已恢复的载荷。`int8` 传输与 Jetfire 互斥，启用块交换时也拒绝 `fp8_e4m3`。
- **编译**：常驻冻结的打包权重走可全图捕获的 custom op，块交换 provider 和可训练权重走原 `autograd.Function`。Anima 常驻编译已通过 GA102 短训。Krea-2 / Qwen Image 2.1 已通过单块动态全图捕获。在 SM86 上两族均完成常驻整模 5 步短训，Flash 变长注意力处均记录到图断，详见 [Wave 3 编译与 Z-Image 验收](../findings/jetfire_xfam_compile_zimage_20261225.md)。Z-Image / MOSS-Image 仍禁止编译。未验收 Jetfire 换块与编译同时启用。已编译模型不可再挂载 Jetfire，Anima 40 层允许 Jetfire，训练方法仍受 Plain LoRA 或 T-LoRA + OrthoLoRA 门禁约束。
- Jetfire 与 DoRA、PP v0 互斥。预量化 mixed-NF4 权重与 `qwen_fused_projections` 均要求 `base_compute=bf16`，不能与 Jetfire 同用。运行期 `nf4` 仍仅限 Krea-2，ConvRot 仍仅限 Anima / Krea-2。
- 首轮建议使用 eager 和 `main_blocks`，SM75 使用 FP16，SM80+ 使用 BF16。`all` 保留 Z-Image 的 `t_embedder.mlp.0` 为稠密 Linear，因为上游前向直接读取其 `.weight.dtype`；仍不适用于 Anima 的 FP32 residual 输出投影等直接消费稠密权重的路径。
- 打包载荷不进入 LoRA safetensors。回载时仍使用相同的原生 BF16 底模及原有 LoRA 格式；换回 BF16 底模不等于逐位重现 Jetfire 前向。

## 验证

`python tasks.py jetfire-codegen` 按规格生成内核，`python tasks.py jetfire-accept` 统一执行验收，默认离线。`jetfire_kernel_specs.json` 的 5/5 组均为 `buildable`（0 组 `planned`）。以下命令只生成构建和验收计划，不编译、不探测 GPU。验收试运行默认不写报告。

```bash
python tasks.py jetfire-codegen --group sm75_small_m --plan-only
python tasks.py jetfire-accept --dry-run
```

CPU 单测覆盖 CLI/WebUI 预检、CPU 优先加载、LoRA 挂载、打包范围、dtype 移动和原生 BF16 回载。原生 CUDA 测试见 `tests/test_jetfire_cuda_ext.py`，覆盖扩展加载与回退、混合精度、融合 LoRA、反向和 SM86 的 Down 拆尾。

```bash
CUDA_VISIBLE_DEVICES="" timeout 90 python -m pytest \
  tests/test_jetfire_three_families.py tests/test_jetfire_m23_wiring.py \
  tests/test_webui_jetfire_m23_wiring.py tests/test_jetfire_triton.py \
  tests/test_jetfire_triton_m22.py tests/test_training_compat_matrix.py \
  tests/test_compat_unverified_policy.py -q
```

GA102 验收见 [M2.3 接线实测](../findings/jetfire_m23_wiring_ga102_20261211.md)、[多族实测](../findings/jetfire_three_families_ga102_20261211.md)与 [Wave 1–2 与融合实测](../findings/jetfire_wave12_ga102_20261212.md)（其中 Anima 2B 已完成 400 步 留出集 四臂对照：SR 臂 48 用例留出 MSE `0.097687` 追平 BF16 `0.097693`，叠加 `--jetfire_fused_nonlinear` 后稳态步时降至 **`0.963 s/step`**、峰值显存降至 **`3.92 GiB`**、留出 MSE 达 **`0.097567`**）。[五族整模短训](../findings/five_family_attention_20261223.md)中，Qwen Image 2.1 完成更新，Z-Image 的 `main_blocks` 在原版首步梯度溢出。`409d26d2` 引入 W2 逐行缩放后，原配置保留 W8A8 并完成 5 次有效更新。Krea-2 / MOSS / Z-Image / Qwen 的 400 步留出集和出图质量评测仍待完成，补测按 [GPU 实验规范](../../.agents/skills/gpu-experiment/SKILL.md) 保留设备快照与生成对照。
