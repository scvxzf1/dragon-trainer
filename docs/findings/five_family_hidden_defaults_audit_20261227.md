# 五模型族隐藏默认与静默覆盖审计

状态：第 2 轮对抗式审查完成，静态审计报告，待第 3 轮主控复核

审计日期：2026-12-27
任务：`r64-audit-5fam-silent-defaults`
范围：`anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image`
证据等级：L0 静态源码、配置和前端默认值核对
设备边界：本轮未运行 CUDA/GPU 测试，也未对硬件性能作结论

## 1. 结论

本轮发现 10 项需要主控后续处理的隐藏默认、三端漂移或静默改写，其中 P1 8 项，P2 2 项，未发现 P0。发现集中在 LoRA 目标面、采样参数公开面、注意力默认值、融合继承、MOSS 文本量化和精度改写。

多模型 fail-closed 合同已经覆盖若干高风险输入。Z-Image 的 `torch_compile`、Qwen 的 `timestep_sampling`、MOSS 的采样和 caption dropout 违规会被拒绝或告警。下文仍记录它们的源码锁定和公开面缺口，避免用户在 CLI、TOML 或 WebUI 中看到一个看似可调的字段，却无法知道它会被拒绝、忽略或继承其他开关。

## 2. 发现清单

### F1 LoRA 目标集合由源码按族注入，三端没有同等可见的声明

- 证据
  - `library/training/bootstrap.py:208-236` 按 `model_family` 选择五个 target factory，并在用户未提供同名 network 参数时自动写入返回值。
  - Anima 使用 `networks/lora_anima/config.py:44-49` 的 `_DEFAULT_EXCLUDE`。`networks/lora_anima/config.py:335-337` 无条件追加该正则，`include_patterns` 的语义由 `networks/lora_anima/targeting.py:88-96` 决定，它是解除排除的 override，不是白名单。
  - Krea-2 固定 `SingleStreamBlock` 容器和多组 `exclude_patterns`，见 `library/models/krea2_raw/lora_targets.py:40-66`。Krea 方法文件在 `configs/methods/krea2_lora.toml:8-10` 有部分说明。
  - Z-Image 固定 `ZImageTransformerBlock`，排除 feed-forward 和 AdaLN，见 `library/models/z_image/lora_targets.py:6-16`。
  - Qwen Image 2.1 固定 `QwenImage21TransformerBlock`，排除 `img_mlp` 和 `img_mod`，见 `library/models/qwen_image_2_1/lora_targets.py:4-10`。
  - MOSS-Image 只保留 `layers.N.proj.[qkvo]`，见 `library/models/moss_image/lora_targets.py:4-11`。
- 实际行为：Z、Qwen、MOSS 的目标容器、排除正则和关闭文本编码器目标只存在于 Python factory。它们没有对应的训练 CLI 字段、`configs/methods/*.toml` 字段或 `web/frontend-next/src/features/training-config/domain/defaults.js` 字段。用户修改通用 `network_args` 前无法从三端默认值判断实际注入面。
- 严重度：P1
- 最小修复建议：在模型族能力快照或训练配置帮助中输出“有效 LoRA target 容器、排除模式、文本编码器是否可注入”，并保留 factory 的 fail-closed 校验。不要把族专属 target 退回 Anima 的默认集合。

### F2 空文本编码器 target 列表会回落到 Anima target，违反族专属空集合语义

- 证据
  - Z、Qwen、MOSS factory 显式返回 `text_encoder_target_replace_modules=[]`，分别见 `library/models/z_image/lora_targets.py:8-10`、`library/models/qwen_image_2_1/lora_targets.py:6-10`、`library/models/moss_image/lora_targets.py:6-11`。
  - `library/training/bootstrap.py:228-235` 将列表序列化为字符串后传给网络配置。
  - `networks/lora_anima/config.py:345-349` 对空列表执行 `if not ...: ... = None`。
  - `networks/lora_anima/network.py:113-116` 看到 `None` 后改用 `LoRANetwork.TEXT_ENCODER_TARGET_REPLACE_MODULE`。
  - `networks/lora_anima/builders.py:135-153` 仍会按该 target 集合创建文本编码器 LoRA 模块。最终是否应用还受 `network_train_unet_only` 控制，但 target 解析和模块构建已经发生。
- 实际行为：族 factory 的“空目标集合”不是一个可保留的空集合，而是被归一化成 `None`，随后回落到 Anima 文本编码器目标。该行为会造成错误的 target 解析和不必要的文本编码器 LoRA 构建，且三端没有字段提示。
- 严重度：P1
- 最小修复建议：为“未指定”与“明确空集合”保留两个不同的内部哨兵值，或在族 factory 之后直接跳过文本编码器 target 构建。补一条 CPU 单元测试，断言四个非 Anima 族的空文本 target 不会变成 Anima target。

### F3 `train_llm_adapter` 会从 checkpoint 名称自动开启，`train_adaln` 仅以隐式 network 参数存在

- 证据
  - `networks/lora_anima/factory_scan.py:208-212` 只要 checkpoint LoRA 名称包含 `llm_adapter` 就把 `scan.train_llm_adapter` 设为真。
  - `networks/lora_anima/factory.py:392-399` 读取该扫描结果，`networks/lora_anima/builders.py:168-170` 随后把 adapter target 追加到 DiT target 集合。
  - `networks/lora_anima/config.py:72-75` 给 `train_llm_adapter`、`exclude_patterns`、`include_patterns` 默认值，但没有专用训练 CLI 字段。`library/training/bootstrap.py:179-185` 只通过 `all_network_kwargs()` 间接转发顶层参数。
  - `configs/base.toml:145-157` 仅对 `train_adaln` 做了注释和 `false` 默认。`networks/lora_anima/config.py:356-373` 和 `:642-655` 会在启用时以 include override 方式加入 `adaln_up`，并派生 rank/alpha。
- 实际行为：加载已有 checkpoint 时，`train_llm_adapter` 可由权重名称隐式开启。`train_adaln`、`include_patterns` 和 `exclude_patterns` 依赖通用 network 参数，WebUI 默认集中没有入口。用户不能从普通训练参数面看到有效 target 面是否已被 checkpoint 或隐式 network 参数改变。
- 严重度：P1
- 最小修复建议：在启动摘要和 checkpoint 元数据中打印有效 `train_llm_adapter`、`train_adaln`、include/exclude 正则及最终 target 数量。对 checkpoint 扫描得出的 adapter target 采用显式 metadata 标记，并在缺少标记时拒绝静默启用。

### F4 采样和损失参数存在三端漂移，caption tag dropout 的 UI 默认会改变数据处理

- 证据
  - CLI 默认 `discrete_flow_shift=1.0`、`timestep_sampling=sigmoid`，见 `library/anima/training.py:388-398`。
  - CLI 默认 `weighting_scheme=uniform`，见 `library/training/cli_args.py:1052-1066`，`p2_gamma=1.0` 见 `library/training/losses.py:158-162`。
  - CLI 的 `caption_dropout_rate=0.0` 和 `caption_tag_dropout_rate=0.0` 见 `library/training/cli_args_verification.py:343-360`。
  - `configs/base.toml:64-67` 设定 `timestep_sampling=sigmoid`、`discrete_flow_shift=1.0`、`mixed_precision=bf16`。Z、Qwen、MOSS 方法又分别改为 `uniform` 和 `weighting_scheme=none`，见 `configs/methods/z_image_lora.toml:29-36`、`configs/methods/qwen_image_2_1_lora.toml:32-38`、`configs/methods/moss_image_lora.toml:35-43`。
  - WebUI `FORM_UI_DEFAULTS` 在 `web/frontend-next/src/features/training-config/domain/defaults.js:6-7` 设 `caption_dropout_rate=0.0`、`caption_tag_dropout_rate=0.1`，在 `:99-101` 设 `weighting_scheme=uniform`、`p2_gamma=1.0`，但没有 `timestep_sampling` 或 `discrete_flow_shift` 默认键。
- 实际行为：同一“空白训练配置”在 CLI、base TOML、族方法 TOML 和 WebUI 之间可能选择不同的 timestep、loss weighting 或 tag dropout。`caption_tag_dropout_rate` 尤其存在 CLI 为 0、WebUI 为 0.1 的直接漂移，可能改变训练文本。
- 严重度：P1
- 最小修复建议：建立单一默认来源，至少把 `timestep_sampling`、`discrete_flow_shift`、`caption_tag_dropout_rate` 写入族能力默认快照，并让 CLI、TOML 模板和 WebUI 从同一来源生成。提交配置时显示有效值和来源层级。

### F5 Qwen 和 MOSS 的 timestep 采样被族实现锁定，通用字段没有在 UI 中标记为不可用

- 证据
  - Qwen 训练插件的 `sample_sigmas` 只传入 batch 和图像 token 数，见 `library/models/qwen_image_2_1/plugin.py:47-50`。
  - `library/models/qwen_image_2_1/family.py:21-26` 固定 dynamic-shift 公式，未读取 `args.timestep_sampling` 或 `args.discrete_flow_shift`。
  - `library/training/compat/qwen_contract.py:93-96` 对非 uniform 的 `timestep_sampling` 直接拒绝，对非 none 的 `weighting_scheme` 只作未验证告警。`library/training/compat/policy.py:124-128` 也明确把 `qwen_image_2_1_timestep_sampling` 列为 C2 ignored。
  - MOSS 使用 `library/models/moss_image/plugin.py:41-49` 的 uniform grid，并由 `library/training/moss_compat.py:57-58` 和 `:173-177` 把 timestep、flow shift、token cap 限定在族合同内。
- 实际行为：Qwen 的 timestep 相关 CLI/TOML 值不会进入采样函数。MOSS 的通用字段会被族合同限制，违规时启动失败。当前属于“源码锁定已存在、运行时大多 fail-closed、公开配置仍像可调”的披露缺口。
- 严重度：P2
- 最小修复建议：在族能力目录中将 Qwen 的固定 dynamic-shift 和 MOSS 的 uniform grid 标成只读，前端隐藏或禁用无效字段，并在配置摘要中写出实际采样公式。保留现有 fail-closed 检查。

### F6 `attn_mode=None` 的实际默认与 CLI 说明不一致，Z-Image 和 Krea-2 会默认为 Flash

- 证据
  - CLI `attn_mode` 的默认值是 `None`，帮助却写成“None (torch)”，见 `library/anima/training.py:422-437`。
  - Krea-2 的归一化函数把空值改成 Flash，见 `library/models/krea2_raw/attention_backend.py:156-165`。训练加载路径把 `getattr(args, "attn_mode", None)` 直接交给该函数，见 `library/training/model_loading.py:403-410`。
  - Z-Image 的归一化函数把空值改成 Flash，见 `library/models/z_image/attention_backend.py:16-25`。
  - Qwen 空值归一化为 Torch，见 `library/models/qwen_image_2_1/attention_backend.py:23-32`。MOSS 模型对象初始 `attn_mode='torch'`，见 `library/models/moss_image/dit.py:35-40`。
  - `web/frontend-next/src/features/training-config/domain/defaults.js` 没有 `attn_mode` 默认键。族方法 TOML 分别显式设置 Flash 或 Torch，见 `configs/base.toml:134-135`、`configs/methods/krea2_lora.toml:58-59`、`configs/methods/z_image_lora.toml:13-16`、`configs/methods/qwen_image_2_1_lora.toml:13-15`、`configs/methods/moss_image_lora.toml:15-18`。
- 实际行为：绕过方法 TOML 或传入空值时，Z-Image 和 Krea-2 会走 Flash，而 CLI 帮助把同一空值描述为 Torch。Flash 依赖、dtype 和显存行为因此可能与用户预期不同。
- 严重度：P1
- 最小修复建议：统一 `None` 的语义。最小方案是让 CLI help、族 normalizer 和 WebUI 都明确显示每族有效默认，或者在进入族 normalizer 前把空值解析为配置层的显式值。不得继续让同一 `None` 在不同族代表不同后端而不在能力目录披露。

### F7 Triton fusion 的 `off` 仍可能继承环境或另一融合开关，存在跨配置隐式开启

- 证据
  - `library/ops/fusion_config.py:39-47` 在运行时 mode 为 `None` 或 `off` 时读取 `DRAGON_DIT_TRITON_FUSION` 环境变量。
  - `library/ops/fusion_config.py:50-54` 对配置 `off` 清空运行时 override，因而保留环境 fallback。
  - MOSS 的 `library/models/moss_image/triton_ops.py:43-59` 对 `moss_triton_fusion=off` 清空 override，再读取 `MOSS_TRITON_FUSION`。
  - `library/ops/fusion_config.py:116-129` 规定 MOSS mode 为 off 时继承全局 DiT fusion 的 act/norm 标志。
  - CLI 和 WebUI 都把相关默认显示为 off，CLI 说明虽提到环境 fallback，见 `library/training/cli_args.py:44-48`、`:85-89`，但 `configs/base.toml` 和 `configs/methods/*.toml` 没有对应字段。
- 实际行为：用户配置 `dit_triton_fusion=off` 时，环境变量仍可开启融合。用户配置 `moss_triton_fusion=off` 时，MOSS 还可能继承全局 DiT fusion。WebUI 的 off 不是严格关闭语义。
- 严重度：P1
- 最小修复建议：把 `off` 改为严格关闭，并新增显式 `inherit` 值承载环境或全局继承。启动摘要必须同时打印 configured、environment 和 effective 三个值。现有兼容检查应继续拒绝族不支持的融合组合。

### F8 兼容层会把编译配置改成别的有效值，Krea-2 的两个序列开关有告警但无配置回写

- 证据
  - `library/training/compat/family_contracts.py:47-78` 对 Krea-2 的 `compile_dynamic_seq` 和 `compile_seq_bands` 发出 warning 后用 `out.mutate(..., False, ...)` 改成 false。
  - `library/training/compat_matrix.py:761-776` 在 block swap 与 CUDAGraph 冲突时把 `torch_compile` 改成 false。
  - CLI `torch_compile` 是 `store_true`，默认 false，见 `library/training/cli_args.py:526-529`。base TOML 默认 true，见 `configs/base.toml:134-138`。前端默认键缺失，见 `web/frontend-next/src/features/training-config/domain/defaults.js:3-198`。
  - Z-Image 选择 `torch_compile=true` 会被明确拒绝，见 `library/training/compat/family_contracts.py:161-165`。Qwen 和 MOSS 编译器各自只接受受限 backend/mode，见 `library/models/qwen_image_2_1/compile.py:25-29`、`library/models/moss_image/compile.py:27-30`。
- 实际行为：部分配置是“告警后改写”，部分配置是“直接拒绝”，但有效配置没有统一回写到用户配置或 WebUI 草稿。尤其 `torch_compile` 在 base、CLI 和族方法之间存在不同初值。
- 严重度：P1
- 最小修复建议：保留安全的 fail-closed 拒绝策略，同时把每次 `out.mutate` 记录到可见的 effective config metadata，并让 WebUI 显示“请求值 → 有效值”。不要把 warning-only mutation 当作用户已同意的静默默认。

### F9 MOSS 文本量化会按权重路径改成 W4A8，用户请求值不一定是有效值

- 证据
  - `library/models/moss_image/cache_policy.py:67-75` 先校验用户请求的 `nf4`、`bf16` 或 `auto`，随后当路径被识别为 Comfy W4A8 时直接返回 `w4a8`。
  - `library/models/moss_image/text_encoder_runtime.py:34-49` 使用 `effective_quantization` 的结果，并在预量化或 auto 路径强制保持 BF16 dtype。
  - CLI 默认 `nf4`，见 `library/training/cli_args.py:80-82`。WebUI 也默认 `nf4`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:29`。MOSS 方法显式写 `nf4`，见 `configs/methods/moss_image_lora.toml:2-6`。
- 实际行为：配置、CLI 和 WebUI 都只展示 `nf4`、`bf16`、`auto`，但特定权重路径的实际 cache/runtime quantization 会变成未出现在三端选项中的 `w4a8`。这属于按输入资产静默覆盖请求值。
- 严重度：P1
- 最小修复建议：将 `w4a8` 作为只读有效状态加入启动摘要和缓存 metadata，或把请求值改名为 `requested_moss_te_quantization`，同时输出 `effective_moss_te_quantization`。预检和 WebUI 应在路径命中 W4A8 时明确提示。

### F10 文本长度和分辨率桶存在“字段存在但路径不生效”的配置误导

- 证据
  - MOSS 文本 cap 缺省为 4096，`library/models/moss_image/integration.py:71-81`、`library/models/moss_image/cache_policy.py:78-88` 和 `library/models/moss_image/plugin.py:94-100` 都将空值归一到 4096。CLI 是 `None`，见 `library/training/cli_args.py:495-499`，前端是 4096，见 `web/frontend-next/src/features/training-config/domain/defaults.js:29-32`。
  - MOSS 的缓存验证按 cap 拒绝超过上限的 cache，见 `library/models/moss_image/strategy.py:54-75`。这部分是显式 fail-closed，不属于静默截断。
  - 常量桶函数在 `library/datasets/buckets.py:207-225` 对 `max_reso is None` 或 `(1024,1024)` 直接返回完整 `CONSTANT_TOKEN_BUCKETS`，此时不会按 `min_size/max_size` 过滤。
  - MOSS 方法已经在 `configs/methods/moss_image_lora.toml:54-70` 注释说明 1024 分辨率时 min/max 三个字段在常量桶路径上是惰性的。非 1024 tier 在 `configs/methods/moss_image_lora_t512.toml:67-79` 和 `configs/methods/moss_image_lora_t768.toml:67-79` 需要同步缩放。
- 实际行为：MOSS 的 `max_token_length` 会默认到 4096，超过 cap 时拒绝 cache，不会静默截断。1024 常量桶路径上 `min_bucket_reso`、`max_bucket_reso` 看似可调，实际不会过滤完整桶表。`bucket_no_upscale` 为 true 时，通用 dataset 逻辑还会直接采用输入尺寸，见 `library/datasets/dataset_buckets.py:58-92`。
- 严重度：P2
- 最小修复建议：把 MOSS 1024 常量桶的 min/max 标记为只读或惰性字段，前端根据 resolution 显示实际生效状态。保留 cap 校验和 cache identity 绑定，不把超长文本改成无提示截断。

## 3. 三端漂移对照表

下表中的“CLI”指 argparse 声明或通用 network 参数入口，“TOML”按 `configs/base.toml -> presets -> configs/methods/*.toml` 合并链理解，“WebUI”指 `FORM_UI_DEFAULTS`。空白表示该端没有同名显式默认，不能解释为“运行时没有默认”。

| 参数 | CLI | base/方法 TOML | WebUI | 审计结论 |
|---|---|---|---|---|
| `exclude_patterns` / `include_patterns` | 无训练专用字段，依赖 network kwargs | 五族方法无同名字段 | 无 | F1，F3。有效值由源码 factory 和 `_DEFAULT_EXCLUDE` 组成 |
| `train_adaln` | 无专用字段 | base `false`，见 `configs/base.toml:145-157` | 无 | F3。功能存在但前端不可见 |
| `train_llm_adapter` | 无专用字段，checkpoint 可自动推导 | 无 | 无 | F3。存在隐式开启 |
| `timestep_sampling` | `sigmoid`，见 `library/anima/training.py:394-398` | base `sigmoid`。Z/Qwen/MOSS 方法为 `uniform` | 无 | F4，F5。Qwen/MOSS 还受族合同锁定 |
| `discrete_flow_shift` | `1.0`，见 `library/anima/training.py:388-392` | base `1.0`，Z 方法 `6.0`，Qwen 省略，MOSS `1.0` | 无 | F4，F5。Qwen 训练采样不读取该字段 |
| `weighting_scheme` | `uniform`，见 `library/training/cli_args.py:1052-1066` | Z/Qwen/MOSS 方法 `none` | `uniform`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:99` | F4。方法配置显式覆盖，但 UI 空白配置仍漂移 |
| `p2_gamma` | `1.0`，见 `library/training/losses.py:158-162` | MOSS `0.0`，其他族方法多省略 | `1.0`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:101` | F4。MOSS 合同拒绝非零 p2 |
| `caption_dropout_rate` | `0.0`，见 `library/training/cli_args_verification.py:343-348` | Anima `lora.toml` 为 `0.1`，四个新族方法为 `0.0` | `0.0`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:6` | F4。族合同对 Z/Qwen/MOSS 有明确限制 |
| `caption_tag_dropout_rate` | `0.0`，见 `library/training/cli_args_verification.py:357-360` | MOSS 为 `0.0`，其他族方法省略 | `0.1`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:7` | F4，直接数据处理漂移 |
| `attn_mode` | `None`，help 写 Torch，见 `library/anima/training.py:422-437` | base Flash，Krea/Z Flash，Qwen/MOSS Torch | 无 | F6。Z/Krea 空值实际 Flash |
| `torch_compile` | `store_true`，默认 false，见 `library/training/cli_args.py:526-529` | base true。Krea/Qwen true，Z/MOSS false | 无 | F8。兼容层还会 mutation |
| `dit_triton_fusion` | `off`，见 `library/training/cli_args.py:44-48` | 无 | `off`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:30` | F7。off 仍读取环境变量 |
| `moss_triton_fusion` | `off`，见 `library/training/cli_args.py:85-89` | 无 | `off`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:31` | F7。off 仍读环境并可继承 DiT fusion |
| `max_token_length` | `None`，见 `library/training/cli_args.py:495-499` | MOSS 4096，另有 1024 tier | 4096，见 `web/frontend-next/src/features/training-config/domain/defaults.js:32` | F10。MOSS 空值归一为 4096 |
| `min_bucket_reso` / `max_bucket_reso` | dataset 类默认 256/2048，见 `library/datasets/base.py:67-74` | 新族方法常用 672/1536，Qwen 512/1536。Anima `lora.toml` 省略 | 256/1024，见 `web/frontend-next/src/features/training-config/domain/defaults.js:186-187` | F10。Anima 空白配置三端不一致 |
| `bucket_no_upscale` | dataset 类默认 false，见 `library/datasets/base.py:71-74` | 新族方法 true | false，见 `web/frontend-next/src/features/training-config/domain/defaults.js:189` | F10。方法显式覆盖，UI 空白配置仍不同 |
| `base_compute` | `bf16`，见 `library/training/cli_args.py:1201-1208` | 新族方法显式或继承 base `bf16` | `bf16`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:23` | 未发现默认值漂移，仍需显示族限制 |
| `mixed_precision` | `no`，见 `library/training/cli_args.py:692-700` | base 和新族方法为 `bf16` | 使用 `precision_preference=bf16`，没有同名键，见 `web/frontend-next/src/features/training-config/domain/defaults.js:14` | F4/F8。直接 CLI 与配置链不同 |
| `blocks_to_swap` | `None`，见 `library/training/cli_args.py:1083-1087` | Krea/Z 为 0，Qwen 24，MOSS 20 | 无同名默认 | F8。有效值主要来自方法或运行时 family consumer |
| `moss_te_quantization` | `nf4`，见 `library/training/cli_args.py:80-82` | MOSS `nf4` | `nf4`，见 `web/frontend-next/src/features/training-config/domain/defaults.js:29` | F9。资产路径可改成有效 W4A8 |

## 4. 已核对但未列为新增缺陷的边界

1. Anima padding、跨族 latent shape、模型族 fail-closed 分派和 compile-after-apply 约束在本轮未发现新的静默回退证据。
2. `mixed_precision` 在 pre-Ampere 上的自动改写仍存在源码路径，见 `library/training/precision_policy.py:19-24`、`:62-69`。但 `library/training/train_session.py:277-289` 已在改写后重新执行兼容检查，未将其认定为当前未拦截的 P0 缺陷。本轮没有运行 GPU，不能对该路径的硬件行为下结论。
3. MOSS 的 `caption_dropout_rate`、Qwen/Z 的 caption dropout 和部分 weighting 组合已有族合同拒绝或告警，见 `library/training/moss_compat.py:185-194`、`library/training/compat/qwen_contract.py:84-96`、`library/training/compat/family_contracts.py:258-264`。问题主要是这些限制没有完整投影到三端配置可见面。
4. 未发现 `base_compute` 在五族默认值之间出现已确认的静默改写。Qwen、Z、MOSS 的不支持组合由兼容层或训练块校验处理，不能据此宣称已经通过真实硬件验证。

## 5. 最小修复优先级

1. 先修 F2 的空 target 哨兵语义，避免非 Anima 族回落到 Anima 文本编码器 target。
2. 统一 F6 的 `attn_mode=None` 语义，并把 F7 的环境继承改成显式 `inherit`。
3. 给 F9 的 MOSS 有效量化和 F8 的 compat mutation 增加 effective config 输出。
4. 用单一默认来源生成 F4 的三端默认快照，并把 F1、F5、F10 的族约束投影到 WebUI 能力目录。

## 6. 本轮验证记录

- 执行了定点 `rg -n` 和 `nl -ba` 源码、配置、前端默认核对，覆盖上述所有引用行号。
- 执行了目标文件状态检查，初始工作树干净，目标文件此前不存在。
- 未运行 pytest。此次仅新增审计文档，没有源码或测试改动。
- 未运行 CUDA/GPU 测试，未使用 GPU 证据替代静态审计。
- 未修改白名单之外的任何文件，未执行 git add、commit、push、reset、checkout、clean 或 stash。

## 7. 未验证边界与需复核点

- 未验证真实模型权重下每族最终创建的 LoRA 模块数量，尤其是 F2 的文本编码器 target 回落需要在 CPU 轻量 fixture 上补一条回归测试。
- 未验证不同 `DRAGON_DIT_TRITON_FUSION`、`MOSS_TRITON_FUSION` 环境值下的 effective fusion 结果，本轮只核对静态实现。
- 未验证 sm<80 的精度改写、FlashAttention 可用性、编译性能、显存和数值稳定性。所有 GPU 相关结论均留待目标环境验收。
- 主控复核时请优先检查 `networks/lora_anima/config.py:345-349` 与 `networks/lora_anima/network.py:113-116` 是否应保留显式空列表语义，再决定是否增加 CPU 回归测试。
