# Jetfire MLP LoRA 融合专项审计

状态：已完成实现与 CPU 验证，未发现真实 bug

审计日期：2026-12-27

任务 ID：`r64-audit-jetfire-mlp-lora`

## 结论

在任务设定的 `attn_mlp` 假设下，五族主干 MLP 线性层挂载 LoRA 后，当前 Jetfire 量化与融合路径保持 LoRA 分支，未发现会静默绕过 LoRA、重复写回或把已释放权重当作普通权重读取的真实 bug。

MOSS-Image R3 组合已用 CPU 参考实现覆盖。单块测试同时挂载 `ffn_up_gate` 与 `ffn_down` 的 LoRA，并设置 `w8a8_jetfire` 对应的双向 INT8 路径、`jetfire_stochastic_rounding=True`、`jetfire_fused_nonlinear=True` 和 `moss_triton_fusion=all`。两条 LoRA 链在融合前后均被解析，融合输出与未启用 fused nonlinear 的 Jetfire 输出一致，LoRA、输入和调制参数均产生非零梯度。

MOSS 主干注册为 42 层，单层包含 `q`、`k`、`v`、`o`、`ffn_up_gate`、`ffn_down` 六个目标，因此 R3 的 252 模块计数为 `42 × 6`。注册表和 MLP 结构证据见 `library/models/family_registry.py` 第 519–524 行，以及 `library/quantization/policy.py` 第 52–57 行。

真实 bug：未发现。最小库源码 patch：无。

## 审计前提与范围

本轮按任务要求用显式 `LoRAModule.apply_to()` 模拟五族切换到 `lora_target_preset = 'attn_mlp'` 后的已挂载状态，避免改动并行 R64 核心槽位的 `library/` 源文件。当前工作树检索未发现 `lora_target_preset` 配置键，现有若干族的 `lora_targets.py` 仍然保留注意力优先的排除规则。该配置开关自身的接线不属于本白名单范围，需由负责配置切换的槽位单独验收。

本轮检查了量化 wiring、融合 wiring、冻结权重处理、NF4 policy、FP8 wiring、Z-Image 和 Qwen Image 2.1 的 Jetfire hooks，以及 MOSS Triton 融合配置。没有运行 CUDA、GPU、长训练或模型下载。

## 逐项文件证据

### `library/quantization/jetfire_wiring.py`

- 第 231–245 行要求在 `network.apply_to` 之后、编译之前执行，并先收集 LoRA 及检查未编译状态。
- 第 253 行调用 `include_inner_adapters`，第 261–279 行只对带 LoRA 的冻结普通 `Linear` 调用 `_patch_lora_base`。该函数为同一基础层只打包一次，并保留 LoRA 链。
- 第 122–192 行同时建立普通 base、预量化 base、LoRA 融合和预量化 LoRA 四种 forward。第 172–185 行的两条 LoRA forward 都调用 Jetfire 的 LoRA 线性算子。
- 第 281–295 行先替换无 LoRA 的线性层，再按 `fused_nonlinear` 选择融合绑定或普通消费者绑定。带 LoRA 的层不会进入无适配器替换集合。
- 第 271–274 行把 `stochastic_rounding` 传入带 LoRA 基础层的打包 forward，第 281–284 行也传入无 LoRA 的 Jetfire Triton 层。

### `library/quantization/jetfire_fused_wiring.py`

- 第 42–56 行沿 `org_forward` 追踪已经应用的前驱 LoRA，并要求堆叠适配器共享同一个基础 `Linear`。
- 第 59–87 行的 `_resolve_adapters` 对普通 `Linear` 要求存在预量化 base forward，并逐层确认链中的对象是标准 `LoRAModule`、属于当前基础层且没有被 hook 或自定义 forward 改写。
- 第 90–108 行把解析结果缓存到每个消费者的 `_jetfire_adapters`。第 117–125 行在绑定后发现 forward 或 hook 变化时 fail-closed，要求重新绑定。
- 第 146–198 行的 `_project_prequantized` 在存在适配器链时先执行预量化 base，再按链顺序调用 LoRA。CUDA 原生 epilogue 只优化第一条 LoRA，剩余链仍逐条执行，因此不会因融合而跳过第二条适配器。
- 第 274–300 行为 MOSS、Z-Image 和 Qwen Image 2.1 构造 producer groups。MOSS 的 `ffn_up_gate` 和 `ffn_down` 分别进入 `mlp` 与 `down` consumer group。
- 第 316–334 行的融合初始化会重新绑定消费者，再写入每个 producer group 的 `_jetfire_*_ok` 和 `_jetfire_*_fp` 状态。
- 第 434–448 行的 `moss_ffn` 先通过 `project(block.proj["ffn_up_gate"], value)`，再通过 `fused_situ_glu_quantize_block_int8_2d`，最后通过 `project(block.proj["ffn_down"], hidden)`。两个 MLP 投影都经过同一个 LoRA 感知的 `project`，没有绕过路径。

### `library/quantization/frozen_linear_wiring.py`

- 第 63–82 行从 `network.unet_loras` 收集基础 `Linear` 到 LoRA 列表，并拒绝 DoRA。
- 第 99–112 行只改写最外层适配器的 `org_forward`，保留堆叠链的前驱关系，然后释放基础权重存储。该顺序适配了 MLP 上同时存在多个 LoRA 的情况。
- 第 17–19 行和第 22–38 行包含五族 MLP 路径名，并按量化 scope 过滤主干层。

### `library/quantization/policy.py`

- 第 18–45 行从模型族注册表读取 mixed NF4 的主干和 MLP 规格，避免为某一族复制一份独立目标表。
- 第 52–92 行返回五族的静态 MLP 容器和投影名。MOSS 规格是 `proj` 下的 `ffn_up_gate` 与 `ffn_down`。
- 第 159–173 行要求 mixed NF4 policy 目标仍是未 patch 的普通 `Linear`，并拒绝已有 adapter、packed weight 或自定义 forward。这个 fail-closed 约束避免在 LoRA 已应用后重复走 NF4 base packing。

### `library/quantization/fp8_wiring.py`

- 第 45–53 行在打包前检查编译状态、block swap 和 LoRA 收集。
- 第 55–73 行对带 LoRA 的层把 FP8 packed module 挂到 `_fp8_base`，再用 `install_lora_base_forward` 保留适配器链。它没有把 LoRA 层替换为不带适配器的 FP8 module。
- FP8 路径不参与本次 MOSS R3 的 `w8a8_jetfire` 组合，但其共享冻结层 wiring 与 Jetfire 的适配器保留策略一致。

### `library/models/z_image/eager_fusion.py`

- 第 38–76 行的 `FrozenPackedLinear` 只在普通冻结 Linear、无 block swap 且无 Jetfire 标记时启用，并携带提取出的 LoRA chain。
- 第 79–110 行在检测到 Jetfire projection 或 metadata carrier 时使用 `project_shared_input`，而不是直接调用 packed eager projection。`w1`、`w3` 的 LoRA 仍由各自消费者解析，`w2` 也通过 `project` 保留 LoRA。
- 第 233–252 行在存在 Jetfire module 时关闭普通 eager packing，避免 eager packed storage 与 Jetfire 的预量化消费者状态竞争。

### `library/models/z_image/jetfire_hooks.py`

- 第 43–55 行只为标准 FFN 建立 producer groups，`w1`、`w3` 作为共享输入 producer，`w2` 作为下游 consumer。
- 第 150–178 行发现 Jetfire module 后强制使用不做普通 packing 的 FFN 和 attention processor，并保留 adapter-aware projection。
- 第 158–162 行给 `w2` 设置 rowwise 平衡时显式把 `_jetfire_fused_lora_forward` 置空，让 LoRA 保持在平衡 base GEMM 之外，避免改变 LoRA 输入幅值语义。

### `library/models/qwen_image_2_1/jetfire_hooks.py`

- 第 41–57 行把 `gate_layer`、`proj` 作为共享输入 MLP producer，把 `out` 单独作为下游 producer group。
- 第 191–208 行在标准 FFN 且存在 Jetfire projection 时安装 `_swiglu_forward`，在 block 融合启用时绑定专用 block forward。
- Qwen 的具体 `_swiglu_forward` 位于 `library/models/qwen_image_2_1/eager_fusion.py` 第 75–99 行。它通过 `project_shared_input` 计算 `gate_layer` 和 `proj`，再用 `project(self.out, payload)`，三个 MLP 投影均保留 LoRA 分支。

### `library/models/moss_image/triton_ops.py`

- 第 14–33 行把 MOSS Triton 融合模式限制为 `off`、`all`、`situ`、`norm`，非法值直接报错。
- 第 43–59 行处理配置和环境回退，第 66–73 行分别暴露 SiTU 和 norm 融合开关。
- `all` 只控制 MOSS 的 norm 与 SiTU eager 融合开关，不改变 `jetfire_fused_wiring.py` 中 `project` 的 LoRA 解析。MOSS block 在 `library/models/moss_image/math.py` 第 350–371 行先判断 Jetfire fused producer，再调用 `moss_ffn`，因此 R3 的 `all` 模式不会把两个 MLP 投影切到无 LoRA 的旧路径。

## MOSS R3 数据流核对

R3 的单层路径如下。

1. `ffn_up_gate` 的冻结 base 被打包，LoRA forward 链绑定到 `_jetfire_prequant_fused_lora_forward`。
2. `moss_ffn` 调用 `project(ffn_up_gate, value)`，得到已经叠加 LoRA 的拼接 up/gate 输出。
3. `fused_situ_glu_quantize_block_int8_2d` 对该输出进行 SiTU-GLU 和 activation carrier 生成。
4. `project(ffn_down, hidden)` 消费 carrier，执行 `ffn_down` 的冻结 base 和第二条 LoRA 链。
5. 外层 residual gate 继续由 MOSS block 的原始语义处理。

`jetfire_stochastic_rounding` 的 CLI 说明限定它用于双向 Jetfire 的梯度量化，见 `library/training/cli_args.py` 第 1017–1020 行。当前实现把该标志传给 Jetfire 线性 base 和反向输入量化，见 `library/quantization/jetfire_wiring.py` 第 271–284 行及 `library/quantization/jetfire_triton.py` 第 155–203 行。fused nonlinear producer 的公开接口没有 SR 参数，见 `library/quantization/jetfire_fused_nonlinear.py` 第 621–650 行，这与当前 CLI 语义一致，不构成 R3 的隐藏 LoRA bug。

## 实际验证

### 新增最小回归

命令使用 CPU 模式并禁用标准输出输入。

```text
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout --foreground 120 /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python -m pytest tests/test_mlp_lora_fusion_compat.py -q < /dev/null
```

结果为 `2 passed in 3.26s`。

新增测试覆盖以下断言。

- 五族静态 MLP 目标与 `MODEL_FAMILY_REGISTRY` 规格一致。
- MOSS 同时给 `ffn_up_gate` 和 `ffn_down` 挂 LoRA。
- 两个 projection 的权重进入 Jetfire packed base，两个 adapter chain 均被 `_resolve_adapters` 和 fused binding 保留。
- `stochastic_rounding=True`、fused nonlinear 和 `moss_triton_fusion=all` 同时启用时，融合前后的 block 输出一致。
- 输入、调制参数和两个 LoRA 的参数均产生有限且非零梯度。

### 交叉 CPU 回归

```text
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout --foreground 120 /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python -m pytest tests/test_jetfire_anima_moss_opt.py tests/test_jetfire_three_families.py -q < /dev/null
```

结果为 `110 passed, 14 warnings in 19.45s`。警告是既有 `torch.jit.script_method` 弃用提示，不是本次测试失败。

## 未覆盖边界与复核点

- 没有在真实 CUDA、真实 Triton kernel、真实 252 层大模型或训练长跑上验证。本轮硬约束要求 CPU 模式，因此不能据此宣称 GPU 性能、显存和 kernel 数值稳定性已经验收。
- 没有修改 `library/`，也没有验证尚未出现在当前工作树中的 `lora_target_preset` 配置接线。配置槽位完成切换后，应复核实际生成的 `network.unet_loras` 是否包含上述 MLP 路径。
- 当前测试用单个 MOSS block 代表 42 层的同构 wiring，不能替代完整模型的模块计数、block swap master capture 和长序列行为验收。
- 本轮没有运行 FP8、mixed NF4 或 CUDA 专属回归。相关代码已做静态行号审阅，结论限于适配器保留和 fail-closed wiring。

## 修改清单

- 新增 `tests/test_mlp_lora_fusion_compat.py`
- 新增本审计文档
- 未修改 `library/`、配置、vendor 或用户运行数据
