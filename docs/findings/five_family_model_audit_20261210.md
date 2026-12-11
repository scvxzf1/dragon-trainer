# 五模型族代码审计与 CPU 验证报告（2026-12-10）

状态：只读静态与 CPU 审计结论（未修改业务代码）
分支：`codex/five-family-model-audit-20261210`（基于 `dev` @ `39e9431e`）
审计范围：已注册全部 5 个模型族（`anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image`）及跨族注册表、兼容门禁、缓存与适配器共享契约
执行约束：零 GPU 占用；远程 Codex CLI（`-m group/official-6.2-sol -s read-only --ephemeral`）6 路只读分包审计 + 本机离线 CPU `pytest`（`CUDA_VISIBLE_DEVICES=""`）+ 逐项源码二次核对
关联文档：[多模型支持现状](../multi_model_support.md) · [模型训练能力说明](../configuration/model-training-capabilities.md) · [MOSS-Image 配置](../configuration/moss-image.md) · [Findings 索引](README.md)

## 1. 审计方法与实测基线

1. **分包只读审计**：通过 `codex exec -m group/official-6.2-sol -s read-only --ephemeral` 完成 6 个独立审计任务（5 个模型族各 1 路 + 跨族注册/兼容/推理共享契约 1 路），全部以 `RC=0` 返回，原始报告保存于 `output/runs/five-family-audit-20261210/raw/`。
2. **CPU 离线测试**：使用 `.venv/bin/python -m pytest` 在 `CUDA_VISIBLE_DEVICES=""` 下分 6 组运行核心静态与 CPU 单测，日志位于 `output/runs/five-family-audit-20261210/logs/`。
3. **源码交叉核对**：本报告仅收录经主工作区源码行号与符号二次核实的内容，并明确拆分「已确认缺陷（P0 / P1 / P2）」「文档/测试漂移」「误报或已有防护排除项」。

## 2. CPU 离线 `pytest` 实测回执

| 分组 | 覆盖测试集 | 退出码 | 结果摘要 | 失败/跳过说明 |
| --- | --- | --- | --- | --- |
| `shared` | 跨族注册/fail-closed/隔离/PP/兼容/文档测试 | `0` | `233 passed, 14 warnings in 18.27s` | 无失败；日志 `output/runs/five-family-audit-20261210/logs/pytest_shared.log` |
| `anima` | Anima 配置/布局/PE/SoftTokens/DirectEdit/合并等 | `0` | `123 passed, 51 skipped, 14 warnings in 25.62s` | 51 skip 为 CUDA 依赖项；日志 `output/runs/five-family-audit-20261210/logs/pytest_anima.log` |
| `krea2` | Krea-2 架构/策略/门禁/PP/推理/NF4 静态契约 | `0` | `147 passed, 12 skipped, 14 warnings in 11.82s` | 12 skip 为 CUDA 依赖项；日志 `output/runs/five-family-audit-20261210/logs/pytest_krea2.log` |
| `z_image` | Z-Image 策略/权重/推理/缓存/块交换静态契约 | `0` | `51 passed, 14 warnings in 13.07s` | 全通；日志 `output/runs/five-family-audit-20261210/logs/pytest_z_image.log` |
| `qwen` | Qwen Image 2.1 T2I/Edit/FusedBlocks/Compile 等 | `1` | `92 passed, 1 failed, 16 warnings in 15.78s` | 见下方 `QWEN-TEST`；日志 `output/runs/five-family-audit-20261210/logs/pytest_qwen.log` |
| `moss` | MOSS-Image 兼容/缓存/PP/推理/预览验证契约 | `0` | `90 passed, 7 skipped, 14 warnings in 35.43s` | 7 skip 为 CUDA 依赖项；日志 `output/runs/five-family-audit-20261210/logs/pytest_moss.log` |

> [!WARNING]
> **CPU 测试唯一失败项（`QWEN-TEST`）**：`tests/test_qwen_image_2_1_training_blocks.py:96-101`（`test_all_preflights_qkv_before_fusing_any_mlp`）使用 `pytest.raises(TypeError, match="three plain")` 校验异常文案，而 `library/models/qwen_image_2_1/packed_qkv.py:152` 实际抛出 `'packed QKV requires exactly three LoRA-family adapters'`。属于源码报错文案升级后单测断言未同步，预检提前拦截与模型未被局部修改的核心逻辑正常。

## 3. 五模型族健康度总览

| 模型族 | CPU 契约 | 关键风险分布（已核实） | 总评与首要关注点 |
| --- | --- | --- | --- |
| `anima` | `123 passed` | **2×P0** · **5×P1** · 1×P2 | `attn_mode="flex"` 破坏 max-padded softmax sinks 不变量；通用 `base_compute="nf4"` 门禁存在遗漏；辅助脚本与显存生命周期存在边界缺口 |
| `krea2_raw` | `147 passed` | 0×P0 · **3×P1** · 3×P2 | `caption_dropout` 整句清空后可触发 Flash varlen 空序列崩溃；TE 预处理缺少严格身份参数与完整键校验 |
| `z_image` | `51 passed` | 0×P0 · **5×P1** · 0×P2 | `compat_matrix` 中 `network_args` 可覆盖顶层键；推理 DiT 缺 `.eval().requires_grad_(False)` 与 `no_grad`；`inference.py` 默认 `flow_shift=3.0` 及 `--latent_path` 缺族分派 |
| `qwen_image_2_1` | `92 passed, 1 failed` | 0×P0 · **2×P1** · **1×TEST** | T2I/Edit TE 预处理默认关闭强缓存身份校验，直接读 Edit 参考 latent 时缺 fingerprint 复核；`packed_qkv` 单测正则文案过时 |
| `moss_image` | `90 passed` | 0×P0 · **1×P1** · 1×P2 | 双卡 PP 训练步忽略 `t_min`/`t_max` 配置；TE 缓存维度校验硬编码 `4096` 而非读取 `max_text_tokens` |
| 跨族共享契约 | `233 passed` | 与上方共享 **2×P1** · 文档漂移 | `scripts/merge_to_dit.py` 漏传 `model_family` 导致跳过 `require_adapter_family`；`inference.py` 与 `web/services/image_test_service.py` 存在默认值/文档声明不一致 |

---

## 4. 已核实缺陷清单（按严重级别）

### P0：破坏不可变契约或可导致静默错误训练

1. **`[ANIMA-01]` `attn_mode="flex"` 对 Anima cross-attention 掩盖 padding sinks（违背不变量 #1）**
   - **源码位置**：`library/anima/models.py:2809-2812`、`library/anima/models.py:2635-2655`、`networks/attention_dispatch.py:707-709, 735`
   - **核实细节**：`_preprocess_text_embeds` 在 `crossattn_mask is not None` 时计算 `crossattn_seqlens = crossattn_mask.sum(dim=-1).to(torch.int32)`；`Anima.forward` 当 `self.attn_mode == "flex"` 且 `crossattn_seqlens is not None` 时构建 `attn_params.crossattn_block_mask`（仅放行 `kv_idx < seqlens[b]`），并在 `dispatch_attention` 的 `flex` 分支跳过文本尾随 padding token。而 Anima 依赖 max-padded Qwen3/T5 padding 位置承担 softmax sinks，掩盖后破坏注意力分布契约。
   - **修复建议**：Anima cross-attention 上对 `flex` 同样禁止以 `crossattn_seqlens` 遮蔽文本 padding（或对 Anima `attn_mode="flex"` 显式禁用/报错提示不兼容文本 sink 语义）。

2. **`[ANIMA-02]` Anima `base_compute="nf4"` 兼容门禁与精度豁免漏洞（违背不变量 #7）**
   - **源码位置**：`library/training/compat_matrix.py:1634`、`library/training/precision_policy.py:40`、`library/training/model_loading.py:613-627`
   - **核实细节**：`compat_matrix.py` 仅按 Krea-2/Z-Image/Qwen/MOSS 各自拦截 `base_compute="nf4"`，未在通用/Anima 分支阻断非 Krea-2 族启用 `base_compute="nf4"`；同时 `precision_policy.py:40` 对任意命中 `base_compute == "nf4"` 的配置无条件豁免 `sm<80` 的 `bf16 -> fp16` 降级，且 `_load_anima_dit` 未对通用 `base_compute="nf4"` 报错。
   - **修复建议**：在 `compat_matrix.py` 与 `_load_anima_dit` 中明确拒绝 Anima 传入 `base_compute="nf4"`（仅保留 Krea-2 支持在线 `base_compute="nf4"`），并收窄 `precision_policy.py` 的 NF4 豁免条件至 Krea-2 实验路径。

### P1：运行时崩溃、静默降级或跨族安全门绕过

3. **`[ANIMA-03]` Anima 预量化混合 NF4 未经 `validate_mixed_nf4_training` 预检**
   - **源码位置**：`library/training/model_loading.py:613-627`（对比 `library/quantization/training.py:59`）
   - **核实细节**：`_load_anima_dit` 直接调用 `anima_utils.load_anima_model` 加载混合 NF4 权重，未在加载或预检链路上统一接入 `validate_mixed_nf4_training` 对 compile / checkpoint / precision 的共同约束检查。
   - **修复建议**：确认 `train_session` 或 `_load_anima_dit` 统一经过混合 NF4 策略校验后再执行模型加载。

4. **`[ANIMA-05]` Anima 独立 TE 预处理脚本忽略长度配置**
   - **源码位置**：`scripts/preprocess/cache_text_embeddings.py:267-269`（对比 `library/anima/plugin.py:112-117`）
   - **核实细节**：`scripts/preprocess/cache_text_embeddings.py` 构造 `AnimaTokenizeStrategy(qwen3_tokenizer=..., t5_tokenizer=...)` 时未透传 `qwen3_max_token_length` 与 `t5_max_token_length`，始终回退默认 `512`，与训练插件行为不一致。
   - **修复建议**：为 `cache_text_embeddings.py` 补齐并透传 `qwen3_max_token_length` / `t5_max_token_length` 参数。

5. **`[ANIMA-06]` 词表包身份校验在目录缺失或文件超限时非 fail-closed**
   - **源码位置**：`library/cache_identity.py:167-201`
   - **核实细节**：`vocab_pack_identity` 在目录不存在时返回 `{"path": ..., "exists": False}`，遍历超出文件数上限时仅记入 `record["error"]`，当两端同样异常或非严格比对时可能无法及时阻断脏缓存。
   - **修复建议**：在启用 `require_cache_identity` 时将缺失目录或 `error` 字段视作不可通过的身份校验失败并显式抛错。

6. **`[ANIMA-08]` `load_llm_adapter` 无前缀时 `strict=False` 降级加载风险**
   - **源码位置**：`library/anima/weights.py:339-388`
   - **核实细节**：当检查点中无 `llm_adapter.` 前缀键时，回退 `prefix=None` 并以 `strict=False` 加载且仅输出 logger warning，可能静默跳过权重加载而留下未初始化或部分随机参数。
   - **修复建议**：要求命中至少一组预期参数或对 missing/unexpected 键设严格校验开关。

7. **`[ANIMA-09]` Anima 独立批量推理与 CMMD 采样显存隔离不足（关联不变量 #3）**
   - **源码位置**：`inference.py:782-810`、`library/anima/training.py:1396-1400`
   - **核实细节**：`inference.py` 在批处理路径上先后把 `vae_for_batch`、`anima` 与 `text_encoder_batch` 留置 `device`；`library/anima/training.py` CMMD 阶段调用 `vae.to(accelerator.device)` 前后缺少 `try ... finally` 保证异常时及时迁回 CPU。
   - **修复建议**：在异常安全域内分阶段驻留与卸载组件，避免 TE + VAE + DiT 同时占用显存。

8. **`[KREA2-01]` 整句 `caption_dropout` 可致 Flash varlen 空序列崩溃**
   - **源码位置**：`library/models/krea2_raw/strategy.py:218-220`、`library/models/krea2_raw/dit.py:884, 511-512`、`networks/attention_dispatch.py:422-425`
   - **核实细节**：`strategy.py` 对被 dropout 的整句置 `mask[drop_mask] = False`，`dit.py` 将全 False `txtmask` 传入 `TextFusionTransformer` / `refiner_blocks`，随后 `attention_dispatch.py` 检测到 `min_length == 0` 直接抛出 `ValueError("Flash varlen does not accept empty key sequences")`。
   - **修复建议**：在 `compat_matrix` 限制 Krea-2+Flash 的整句 dropout，或在策略层保留至少 1 个空串引导 token/改走兼容保护。

9. **`[KREA2-02]` / `[ZIMG-04]` / `[QWEN-01/02]` 非 Anima 族 TE 与 Edit 缓存默认缺少强身份校验与 CLI 开关**
   - **源码位置**：
     - Krea-2：`scripts/krea2/preprocess_te_cache.py:255-259`、`library/models/krea2_raw/plugin.py:136-143`
     - Z-Image：`scripts/z_image/preprocess_te_cache.py:20-76`
     - Qwen T2I/Edit：`library/models/qwen_image_2_1/plugin.py:154-172`、`scripts/qwen_image_2_1/preprocess_te_cache.py:92`、`scripts/qwen_image_2_1/preprocess_edit_cache.py:95`、`library/models/qwen_image_2_1/strategy.py:509-526`
   - **核实细节**：Krea-2 与 Z-Image 的独立 TE 缓存脚本及 plugin 均未传入 `identity_inputs` / `require_cache_identity`，CLI 也无 `--require_cache_identity`；Qwen Edit `preprocess_edit_cache.py:95` 显式构造 `QwenImage21EditTextCache(True, 1, False)`（`require_cache_identity=False`），且 `load_edit_reference_latent` 直接按路径读取时仅核对 `edit_cache_schema` 与 shape，未再次校对 `edit_condition_fingerprint`。
   - **修复建议**：统一为非 Anima 族补齐 `identity_inputs` 传递、`--require_cache_identity` 参数，并在 `load_edit_reference_latent` 中校对 `edit_condition_fingerprint`。

10. **`[KREA2-03]` Krea-2 Qwen3-VL 文本编码器加载仅记录缺失键数**
    - **源码位置**：`library/models/krea2_raw/strategy.py:278-283`
    - **核实细节**：`load_state_dict(..., strict=False)` 仅打印 `missing`/`unexpected` 计数，若权重错配（如缺少语言主干层）不会阻断预处理。
    - **修复建议**：至少校验语言模型核心权重键前缀存在且未缺失非视觉头关键层。

11. **`[ZIMG-01]` `compat_matrix` 允许 `network_args` 覆盖顶层配置键导致预检被遮蔽**
    - **源码位置**：`library/training/compat_matrix.py:431-449`
    - **核实细节**：`_with_network_args` 仅排除了 `{"model_family", "network_module"}`，将其余 `network_args` 中的 `key=value` 一并写入临时配置字典参与 `check_training_compat`，可能导致 `network_args` 里的同名项（如 `torch_compile` / `mixed_precision`）干扰预检视图与真实顶层参数脱节。
    - **修复建议**：收窄 `_with_network_args` 覆盖白名单至实际由网络解析的选项键，不覆盖顶层训练系统开关。

12. **`[ZIMG-02]` Z-Image DiT 未在加载及推理入口关闭梯度与切至 `eval()`**
    - **源码位置**：`library/models/z_image/weights.py:259-260`、`library/models/z_image/inference_runner.py:102-131`、`library/models/z_image/training_preview.py:131-190`、`library/inference/family_runner.py:151-165`
    - **核实细节**：`load_z_image_transformer` 未像同文件 TE/VAE 加载器那样设置 `.eval().requires_grad_(False)`；独立推理 runner 与通用 `family_runner` / `generate_z_image` 也缺少外层 `torch.no_grad()` 或 `torch.inference_mode()`，纯推理时存在保留前向激活图与 Dropout/Training 态偏差风险。
    - **修复建议**：在 `generate_z_image` 与 runner 入口统一包裹 `torch.inference_mode()` / `eval()`（预览按现有训练期规则单独处理）。

13. **`[ZIMG-03]` / `[XFAM-01]` `inference.py --latent_path` 再解码硬编码二选一未走全族分派**
    - **源码位置**：`inference.py:1065-1127`
    - **核实细节**：`--latent_path` 分支仅判断 `model_family == "qwen_image_2_1"`，其余全部模型族（含 Z-Image Flux VAE、MOSS VAE 等）一律落入 `qwen_image_autoencoder_kl.load_vae`，会用错误 VAE 解码或报错。
    - **修复建议**：将 `--latent_path` 再解码收口到 `MODEL_FAMILY_REGISTRY` / 族插件 VAE 解码接口。

14. **`[ZIMG-08]` `inference.py` 全局 `--flow_shift` 默认值固定为 `3.0`**
    - **源码位置**：`inference.py:269-273`
    - **核实细节**：Argparse 默认 `--flow_shift=3.0`（Anima 调度默认值），而 Z-Image 默认 shift 为 `6.0`、MOSS 预览/推理默认 shift 为 `5.0`；Krea-2 已对非 `3.0` 报错，但 Z-Image / MOSS 未显式传 `--flow_shift` 时若直接使用 `args.flow_shift` 会偏离族默认值。
    - **修复建议**：CLI `--flow_shift` 默认设为 `None`，在验证与 runner 阶段回退各族注册表的 `image_test_flow_shift_default`。

15. **`[MOSS-01]` MOSS 双卡 PP 训练步未传递 `t_min` / `t_max` 采样窗口**
    - **源码位置**：`library/training/pp/trainer_adapters.py:117-124`（对比 `library/training/moss_compat.py:130-135`）
    - **核实细节**：`moss_compat.py` 允许 `0 <= t_min <= t_max <= 1` 配置截断采样区间，但 PP 训练适配器直接调用 `sample_moss_flow(latents)` 未将 `args.t_min`/`args.t_max` 传入。
    - **修复建议**：向 `sample_moss_flow` 透传 `(args.t_min, args.t_max)`，或在 PP 门禁中明确拒绝非 `(0, 1)` 窗口。

16. **`[XFAM-02]` `scripts/merge_to_dit.py` 未传递 `model_family` 绕过跨族适配器门禁**
    - **源码位置**：`scripts/merge_to_dit.py:247-249`、`networks/lora_anima/factory.py:521-522, 583-587`
    - **核实细节**：`require_adapter_family` 在 `model_family is None` 时直接 `return`，而 `merge_to_dit.py` 调用 `create_network_from_weights` 未传 `model_family="anima"`，使非 Anima 检查点被传入 Anima DiT merge 时失去首道跨族拦截。
    - **修复建议**：在 `merge_to_dit.py` 显式传入 `model_family="anima"`，并审查 `create_network_from_weights` 是否应对关键合并脚本要求显式 `model_family`。

### P2：边角限制或实现硬化建议

17. **`[ANIMA-10]` Anima `compile_blocks` 局部逻辑与范围日志**：`library/anima/models.py:2270-2320` 仅编译 `n_compile` 个前缀块（支持 `compile_block_scope` 为 `"resident"` 或 `"all"`），在块交换模式下依赖门禁保证策略一致。
18. **`[KREA2-05]` Krea-2 混合 v1 覆盖路径 dtype 检查遗漏**：`library/models/krea2_raw/weights.py:119, 177-184` 仅对 `(nf4 or self_contained_path)` 检查 `dtype == torch.bfloat16`，未涵盖 `resolved_nf4_path` 离线混合路径。
19. **`[KREA2-06]` Krea-2 `compile_block_scope="all"` 对非常驻块开放**：`library/models/krea2_raw/dit.py:789-808` 允许在启用块交换时编译全部块，可能影响交换开销。
20. **`[KREA2-08]` Krea-2 `q/k/v` prep 自动 4 分片二次重计算**：`library/models/krea2_raw/dit.py:392-405` 在 `not _PP_SIMPLIFY and seq >= 2048 and seq % 4 == 0 and gradient_checkpointing` 时触发切片重计算，若对 Attention/RoPE/Norm 做算子融合原型需显式对齐此分支。
21. **`[MOSS-03]` MOSS 文本缓存上限校验硬编码 `4096`**：`library/models/moss_image/strategy.py:58-60` 检查 `0 < shape[0] <= 4096` 而未对比当前策略配置的 `self.max_text_tokens`。
22. **`[QWEN-TEST]` `tests/test_qwen_image_2_1_training_blocks.py:99` 异常正则匹配过时**：见上文 §2 说明，需更新单测正则匹配 `'packed QKV requires exactly three LoRA-family adapters'`。

---

## 5. 文档、配置注释与代码漂移清单

1. **`[KREA2-09]` 配置注释块上限过期**：`configs/methods/krea2_lora_nf4_fp16.toml:39` 注释写 `28 是上限`，而 `library/models/family_registry.py:215` 与运行期约束真实最大 `blocks_to_swap` 为 `26`（28 块保留至少 2 块常驻）。
2. **`[XFAM-10]` WebUI `image-test` 边界表述与后端实现不对称**：[多模型支持现状](../multi_model_support.md) 与 [模型训练能力说明](../configuration/model-training-capabilities.md) 标明 Qwen/MOSS 尚未接入或需单独验收 WebUI `image-test`，而 `web/services/image_test_service.py:213-235, 315, 764-765` 对凡 `supported_inference_modes` 非空的模型族均已放行至 `inference.py --model_family <family>`，且前端服务在 `:319` 固定校验 `qwen3` 路径非空（暂适配当前 5 族，但若新族无 Qwen3 文本编码器会误拦，同时对“未验收”的族缺后端拦截）。
3. **`[ANIMA-04]` Anima 28 层与 40 层分类策略差异**：`library/anima/compat.py:110-112` 对 `num_blocks == 28` 直接放行 `"legacy_28"`，仅对 40 层等新变体执行 `classify_anima_training` 白名单拦截；属刻意兼容设计，建议在相关说明中补明阈值来源。

---

## 6. 误报与已有防护排除项

以下问题在原始审计中被提及，但经逐行核实源码已有明确防护或属预期契约：

- **`[KREA2-07]` Krea-2 推理参数泄漏**：`library/models/krea2_raw/inference_runner.py:116-185`（`validate_krea2_inference_args`）已系统性拦截 `pgraft`/`spectrum`/`dcw`/`ip_adapter`/`easycontrol`/`soft_tokens`/`smc_cfg`/`cns`、非 `euler` 采样器与非默认 `flow_shift != 3.0`。
- **`[ANIMA-07]` PE / contrastive TE 缓存静默回退**：`library/datasets/feature_sidecars.py:63-76, 250-266` 缺失文件或关键张量键时均明确抛出 `FileNotFoundError` / `KeyError`。
- **`[ANIMA-11]` ComfyUI 节点引用旧拷贝**：`custom_nodes/comfyui-anima-directedit/nodes.py:55-75` 与 `custom_nodes/comfyui-hydralora/adapter.py:69-79` 先尝试导入 live 源码，仅在 `ImportError` 时回退 `_vendor`，符合双模式规则。
- **`[MOSS-05]` MOSS 文本编码器 CPU 隐式回退精度**：`library/models/moss_image/text_encoder_runtime.py:77-78, 85-86` 拒绝在 CPU 上加载 NF4，要求显式传 `quantization='bf16'`，不会静默降级。
- **`[MOSS-06]` / `[MOSS-07]` PP wire 校验与预览验证**：`library/models/moss_image/pipeline_parallel.py:590-615` 与 `library/models/moss_image/preview_validation.py:15-25` 已做严格的 shape/tokens/mask 与步数/CFG/层号校验。
- **`[ZIMG-06]` Z-Image 非 BF16 与 compile 门禁**：`library/training/compat_matrix.py:1365-1388` 与 `library/training/extra_args.py:274-285` 的 `recheck_compat_after_precision_resolve` 共同实现双保险拦截。
- **`[XFAM-03]` 不可折叠适配器误合并**：`networks/lora_anima/merge.py:60-89` 在 `is_mergeable` 与 `merge_lora_weights` 阶段均拒绝含寄存器、ReFT、MoE/routing、Chimera、ConvRot 或 Packed-QKV 的适配器。

---

## 7. 非 `torch_compile` 算子/Triton 融合机会观察（各族参考）

结合近期禁用 `torch_compile` 场景下的手工 Triton 融合评估：
- **`moss_image`**：已作为首选试点建立 `situ_glu` + `rms_norm` 原型（保留在独立分支 `codex/moss-triton-fusion-proto`），可继续向 `adaLN` 调制+残差路径延伸。
- **`krea2_raw`**：`library/models/krea2_raw/dit.py:373-381` 中 `q/k/v/gate` 投影接 `qknorm` 与 `ropeapply` 为主要算子碎裂点；但注意 `:392-405` 在 `seq >= 2048` 时默认启用 4 分片二次 checkpoint，设计融合时需先接管或隔离分片策略。
- **`qwen_image_2_1`**：`library/models/qwen_image_2_1/` 已具备 `packed_qkv` 与 MLP fused projections 工程基建，是检验非 compile 算子融合门禁与数值一致性最成熟的参照系。
- **`z_image`**：禁用 `torch_compile`，结构较规整，可参照 MOSS 路线以独立模块级 SwiGLU/RMSNorm + RoPE 融合验证。
- **`anima`**：已有 `flex` / `flash` / `sageattn` 等多种注意力后端，优先修复 `[ANIMA-01]` 契约问题后再考虑常规算子融合。

---

## 8. 建议修复优先级

1. **立即修（P0 + 高风险 P1）**：`[ANIMA-01]`（`flex` 不得屏蔽 Anima padding sinks）、`[ANIMA-02]`（Anima 封堵通用 `base_compute="nf4"`）、`[ZIMG-01]`（`network_args` 禁止遮蔽顶层配置）、`[XFAM-02]`（`merge_to_dit.py` 传入 `model_family`）、`[QWEN-TEST]`（修复过时单测正则让 6 组 CPU 测试全绿）。
2. **近期修（模型族健壮性与体验）**：`[KREA2-01]`（dropout+Flash 空序列防护）、`[ZIMG-02/03/08]`（推理 `no_grad`、按族默认值与 `--latent_path` 分派）、`[MOSS-01]`（PP 透传或拒绝 `t_min`/`t_max`）、非 Anima 族预处理补齐 `--require_cache_identity`（`[KREA2-02]`/`[ZIMG-04]`/`[QWEN-01/02]`）。
3. **顺带同步（P2 与文档漂移）**：修正 `configs/methods/krea2_lora_nf4_fp16.toml:39` 注释与 `web/services/image_test_service.py` 能力边界声明。

---

## 9. 静态修复与验证闭环追踪

页首与 §1–§8 保留修复前的审计基线。下表覆盖 §4/§5 的全部条目；“CPU 闭环”指修复批次的定向 CPU 回归（L1）。2026-12-11 的 GPU 冒烟、CPU 反例及验证边界见 §10，不等同于完整训练或 WebUI 端到端验收。

| 编号 | 级别 | 状态 | Commit | 验证边界 |
| --- | --- | --- | --- | --- |
| `QWEN-TEST` | P2（测试） | 已修复 + CPU 闭环 | `48f5753b` | Packed QKV 异常正则对齐当前报错，继续验证预检在任何 MLP 融合之前失败。 |
| `KREA2-09` | 配置注释 | 已修复（注释同步） | `48f5753b` | `blocks_to_swap` 上限改为 `26`（28 块至少保留 2 块常驻），不改生产逻辑。 |
| `ANIMA-02` | P0 | 已修复 + CPU 闭环 | `21ba8094` | 预检与加载拒绝通用 `base_compute="nf4"`，pre-Ampere 的 NF4 精度豁免收窄至 Krea-2。 |
| `ZIMG-01` | P1 | 已修复 + CPU 闭环 | `21ba8094` | `network_args` 不再遮蔽顶层训练系统开关。 |
| `ANIMA-01` | P0 | 已修复 + CPU 闭环 + L3 冒烟 | `13037f14` | `s1a` 在 GA102 上用真实权重对照 `torch` / `flex`，确认 `flex` cross-attention 未屏蔽 padding sinks；数值和耗时只代表该样本。 |
| `ANIMA-03` | P1 | 已修复 + CPU 闭环 + L3 冒烟 | `13037f14` | `s1b` 用真实混合 NF4 权重完成 BF16 eager 加载和单次前向，拒绝 FP16 与开启 compile；未实测 full checkpoint 训练。 |
| `KREA2-05` | P2 | 已修复 + CPU 闭环 | `13037f14` | 混合 v1 NF4 overlay 加载路径拒绝非 BF16 dtype。 |
| `XFAM-02` | P1 | 已修复 + CPU 闭环 | `96fe98aa` | `merge_to_dit.py` 显式传入 `model_family="anima"`，恢复跨族 adapter 拦截。 |
| `MOSS-01` | P1 | 已修复 + CPU 闭环 | `96fe98aa` | PP 步输入透传 `t_min` / `t_max`，CPU 回归覆盖采样窗口。 |
| `MOSS-03` | P2 | 已修复 + CPU 闭环 | `96fe98aa` | TE 缓存长度按当前 `max_text_tokens` 校验，不再以固定 `4096` 作为唯一上限。 |
| `ANIMA-05` | P1 | 已修复 + CPU 闭环 | `8842852d` | 独立 TE 预处理转发 Qwen3 / T5 的 token 长度配置。 |
| `ANIMA-06` | P1 | 已修复 + CPU 闭环 | `8842852d` | 缺失或超限的词表包身份记录不能匹配。 |
| `KREA2-02` | P1 | 已修复 + CPU 闭环 | `8842852d` | TE 缓存预处理接入身份信息与 `--require_cache_identity`。 |
| `ZIMG-04` | P1 | 已修复 + CPU 闭环 | `8842852d` | TE 缓存预处理接入身份信息与 `--require_cache_identity`。 |
| `QWEN-01` | P1 | 已修复 + CPU 闭环 | `8842852d` | T2I TE 缓存预处理接入身份信息与 `--require_cache_identity`。 |
| `QWEN-02` | P1 | 已修复 + CPU 闭环 | `8842852d` / `bd3235f2` | Edit 底层预处理接入严格缓存身份开关，直接读取参考 latent 时复核 fingerprint；`scripts/tasks/qwen_edit_preprocess.py` 与 `scripts/tasks/preprocess.py` 透传并去重 `--require_cache_identity`，不会误触发 `--overwrite`（CPU 回归：`44 passed`）。 |
| `ZIMG-03` / `XFAM-01` | P1 | 已修复 + L1 CPU / L3 GPU 复验 | `7ed430b5` / `3d3fd868` | `--latent_path` 按族分派，补修共享路径的 5D batch 维后，`s3a` 五族均用真实 VAE 解码合成 latent 并写出 PNG；不含 DiT 生成。 |
| `ZIMG-08` | P1 | 已修复 + CPU 闭环 + Z-Image 路径冒烟 | `7ed430b5` | `s3b` 核对两处解析器在省略 `--flow_shift` 时返回 `None`，Z-Image 预览解析出族默认值 `6.0` 并用于本次 GPU 采样；未测全族独立 CLI 默认值。 |
| `ZIMG-02` | P1 | 已修复 + CPU 闭环 + L3 冒烟 | `7ed430b5` | `s3b` 用 FP8 转 BF16 的真实 DiT 核对推理和预览前向均为无梯度、eval 态，调用后恢复原状态；原生 BF16 权重未测。 |
| `ANIMA-09` | P1 | 已修复 + L1 CPU / L3 GPU A/B 复验 | `7ed430b5` / `f98988d5` | `library/anima/training.py` CMMD 阶段已改为 `try...finally` 恢复 VAE 设备；`library/inference/batch_runner.py` 将 `inference.py` `--from_file` 批量推理拆分为 TE → DiT → VAE 严格三阶段隔离（CPU 回归 `68 passed`；GA102 2-prompt 实测峰值并发组件 `3 -> 1`，峰值显存 `5451.69 -> 4117.01 MiB` 且与基线 PNG 逐像素一致）。 |
| `KREA2-01` | P1 | 已修复 + CPU 闭环 + L3 / L2 冒烟 | `25665d80` | `s2b` 用真实 NF4 DiT 完成 Flash / `torch` 前向对照（L3）；两种全空掩码均在进入 Flash varlen 前拒绝（L2），未运行完整 dropout 训练。 |
| `ANIMA-08` | P1 | 已修复 + L1 CPU 反例 | `25665d80` | `s1c` 用合成权重确认 LLM adapter 零参数命中时拒绝加载；这不是 GPU 验收。 |
| `KREA2-03` | P1 | 已修复 + CPU 闭环 + L3 冒烟 | `25665d80` | `s2a` 用真实 Qwen3-VL BF16 权重完成 GPU 加载与编码；缺语言主干的零命中反例走 CPU（L1）。 |
| `XFAM-10` | 文档 / 联调 | 已修复 + GA102 在线联调闭环 | `4273d509` / `64d29c4e` | 能力目录暴露推理元数据，补齐 `image_test_service.py` 与前端 `ImageTestPage` 的 Qwen T2I/Edit（1–4 参考图）与 MOSS-Image（`moss_te_quantization`、禁 LoRA、`torch`/`sdpa`、默认 `flow_shift=5.0`）校验，并修复 MOSS VAE 解码缺少 `no_grad` 的缺陷；GA102 隔离 WebUI 在线 `S0–S3` 真权重端到端全通过。 |
| `ANIMA-04` | 文档 | 已修正表述对齐源码 | 本轮文档同步 | 28 层保留 `legacy_28` 兼容放行，仅对 40 层等新变体执行严格分类。 |
| `ANIMA-10` | P2 | 保留记录（延后按需优化） | — | 保留编译范围与前缀块限幅设计，不改生产逻辑。 |
| `KREA2-06` | P2 | 保留记录（延后按需优化） | — | 保留 `compile_block_scope="all"` 选项，按需评估块交换开销，不改生产逻辑。 |
| `KREA2-08` | P2 | 保留记录（延后按需优化） | — | 保留长序列四分片重计算，后续算子融合需对齐该分支，不改生产逻辑。 |

- **后续任务包装器**：`scripts/tasks/qwen_edit_preprocess.py` 的 `--require_cache_identity` 透传已由 `bd3235f2` 修复并完成 CPU 回归。
- **ComfyUI vendor 检查**：修复批次已执行 `python tasks.py vendor-sync --check`，输出 `vendor trees fresh.`；该批 live 代码改动未引起 ComfyUI `_vendor/` 漂移。本轮仅同步文档，未重跑 vendor 检查。

---

## 10. GPU 真机冒烟验收（2026-12-11，GA102 20GB）

状态：主测指定路径通过；保留首跑失败记录，环境兼容性与未覆盖场景待验收。
测试类型与证据层级：功能冒烟。L3 为真实权重的指定路径，L2 为局部 GPU 探针，L1 为 CPU 契约或回归。
分支：`codex/fix-five-family-static-20261211`。`d2fdb95f` 用于 S1、S2、S3-B 与 S3-A 初跑（两份环境快照均记录工作树干净）；`3d3fd868` 收录 `library/inference/latent_decode.py` 的 5D 修复及 CPU 回归用例，用于 S3-A 五族复跑；`102fd7c5` 将 Volta Flash 门禁收窄至 `sm_70`，用于 `.venv-v100` 在 GA102 上的回退路径复跑；`bd3235f2` 修复 `QWEN-02` 包装器的 `--require_cache_identity` 透传。另在 `codex/anima09-batch-vram-20261211` 分支（候选提交 `f98988d5`）完成 `ANIMA-09` 批量推理分阶段显存 A/B 复验。
证据根：`output/runs/five-family-gpu-smoke-20261211/`。

### 结论与边界

- [实测] GA102 主测通过 Anima `torch` / `flex` 前向与混合 NF4 加载、Krea-2 文本编码与 NF4 Flash 前向、Z-Image 推理与预览，以及修复后的五族 `--latent_path` 解码（L3）。Krea-2 全空掩码的 CUDA 拒绝探针为 L2；Anima adapter 零命中和 Krea-2 文本编码器坏权重拒绝为 L1。
- [未验证] 跨分辨率数值一致性、性能是否退化及训练稳定性。固定样本的结果仅适用于下列权重、输入、后端与测量窗口；合成 latent 的 VAE 解码只验证分派、形状与 PNG 写盘，不验证从文本到图像的完整生成链路或图像质量。

### 环境与生效配置

- **设备**：`NVIDIA Graphics Device`（GA102 20 GB，`20480 MiB`，compute capability `8.6`），UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCI bus `00000000:04:00.0`，驱动 `580.196.07`。两份快照均为总占用 `48 MiB`，其中桌面 `kwin_wayland` 占 `14 MiB`；功耗上限 `350.0 W`，快照 SM 时钟 `210 MHz`。快照空闲 PCIe Gen3 上限、当前 Gen1 ×16；`s1a` 的 `flex.pcie_snapshot` 和 `s2b` 的 `pcie_snapshot` 在试验中记录到 Gen3 ×16，不是持续带宽或时钟测量。
- **GA102 主测**：`.venv-cu130`，Python `3.13.9`、PyTorch `2.12.0+cu130`、CUDA `13.0`，原生 `flash_attn 2.8.3`（`s2b.flash_attn`）。快照 `output/runs/five-family-gpu-smoke-20261211/env/env_snapshot_cu130.json`。
- **对照环境**：`.venv` 指向 `.venv-v100`，Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`、`flash_attn_v100 26.6`。快照 `output/runs/five-family-gpu-smoke-20261211/env/env_snapshot.json`；provider 版本由 `.venv-v100` 安装元数据核对。两环境 GPU 用例均为 `CUDA_DEVICE_ORDER=PCI_BUS_ID`、`CUDA_VISIBLE_DEVICES=0`、`cuda:0`。

### 实测结果

以下保留 JSON 原值。`s1a` 与 `s2b` 每臂 1 次预热、3 次 CUDA 同步前向取中位数，前向峰值窗口含预热且 DiT 已驻留；逐次 `samples_ms` 保留在对应 JSON。峰值显存是 PyTorch 分配峰值（MiB），不是整卡占用。用例 `elapsed_s` 为整段墙钟耗时，不等于单次前向延迟。

| 用例 / 层级 | 真实权重与输入 | 实测行为与原始指标 | 用例耗时 / 退出码 | 证据 |
| --- | --- | --- | --- | --- |
| `s1a` · `ANIMA-01`（L3） | TE：`/mnt/SD_Dataset/训练器相关/anima_lora/models/text_encoders/qwen_3_06b_base.safetensors`；DiT：`/mnt/SD_Dataset/训练器测试/comfyui/models/diffusion_models/anima/anima-base-v1.0.safetensors` | 真实文本编码，BF16 DiT（`torch_compile=false`），两臂输出 `[1, 16, 1, 32, 32]`、均有限。`flex` cross K/V 保持 `512`，未构造 cross block mask，保留 padding sinks。`torch`：`90.93038600076397 ms`、`4076.94873046875 MiB`；`flex`：`315.0489210001979 ms`、`4113.958984375 MiB`。相对 `torch`：`cosine_sim=0.9999750256538391`、`rel_l2_diff=0.007540375459939241`、`max_abs_diff=0.06634521484375`、`mean_abs_diff=0.008892953395843506`。 | `26.87760649199845 s`；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s1_anima/results.json` |
| `s1b` · `ANIMA-03`（L3） | 混合 NF4 DiT：`/mnt/pac/models/diffusion_models/anima/anima-base-v1.0-bf16-nf4-mlp-hot14-20.safetensors`；合成条件 | BF16 eager 加载并前向一次，输出 `[1, 16, 1, 32, 32]`、均有限；加载与单次前向峰值 `2935.57568359375 MiB`。FP16 和开启 compile 均按预期拒绝。 | `10.201343208000253 s`；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s1_anima/results.json` |
| `s1c` · `ANIMA-08`（L1） | 无真实权重；CPU 合成夹具 `output/runs/five-family-gpu-smoke-20261211/s1_anima/tmp_bad_adapter.safetensors` | 零命中时报 `No LLM adapter parameters matched`，符合预期；无 GPU 峰值。 | `3.896798070998557 s`；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s1_anima/results.json` |
| `s2a` · `KREA2-03`（L3；反例 L1） | TE：`/mnt/ssd/训练器相关/dragon-trainer/models/text_encoders/qwen3vl_4b_bf16.safetensors` | BF16 真权重加载与 GPU 编码峰值 `8913.345703125 MiB`；语言主干命中 `396` 个参数键，有限输出 `[1, 512, 12, 2560]` 与有效 token `15` 的 mask 回传 CPU。CPU 零语言主干命中反例按预期拒绝。 | `297.6651322230009 s`；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s2_krea2/results.json` |
| `s2b` · `KREA2-01`（L3；拒绝探针 L2） | NF4 v2 DiT：`/mnt/ssd/训练器相关/dragon-trainer/models/diffusion_models/krea2_raw_nf4_self_contained.safetensors`；合成条件，latent `[1, 16, 32, 32]`、有效文本 token `16` | 加载峰值 `6324.21728515625 MiB`；BF16 前向均有限。`flash`：`730.8057509981154 ms`（预热命中 `32` 次 varlen）；`torch`：`699.474758002907 ms`；两臂前向峰值均为 `6574.7568359375 MiB`。相对 `torch`：`cosine_sim=0.9999961853027344`（门槛 `0.999`）、`rel_l2_diff=0.0036030455958098173`、`max_abs_diff=0.0625`、`mean_abs_diff=0.005947861820459366`。`txtfusion` 的 2D / 4D 全空掩码均按预期拒绝，varlen 调用均为 `0`。 | `39.66010279499824 s`；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s2_krea2/results.json` |
| `s3b` · `ZIMG-02` / `ZIMG-08`（L3） | FP8 DiT 转 BF16 加载：`/mnt/pac/models/diffusion_models/z-image/z_image_fp8_e4m3fn.safetensors`；Flux VAE：`/mnt/pac/models/vae/z-image-base.safetensors`；合成文本条件 | `generate_z_image`（`0.5073522870006855 s`）与 `sample_images`（`10.154601436999656 s`）的 CUDA 前向均有限、关闭梯度且处于 eval 态，调用后恢复原状态；峰值 `11861.3720703125 MiB`。省略 `--flow_shift` 时 `inference.py` 和推理库解析器均为 `None`，Z-Image 预览解析出 `6.0` 并用于本用例。预览 RGB PNG `128 × 128`，像素 `min=0`、`max=244`、`std=45.138933450006434`。 | `121.21681639500093 s`；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s3_z_image/results.json` |
| `s3a` · `ZIMG-03` / `XFAM-01`（L3，修复后） | 合成 BF16 latent（seed `123`，夹具标准差 `0.25`）与五族真实 VAE，见下表 | 五族均用 `inference.py --latent_path` 写出空间上有变化的 RGB PNG；未记录峰值显存。 | `63.45461591500134 s`（约 `63.45 s`）；`rc=0` | `output/runs/five-family-gpu-smoke-20261211/s4_latent_decode/results.json` |

`s3a` 复跑（`run_id=1f5648021190495f8cac5c3f9ffe71c1`）逐族结果；每族的实际 CLI、输入文件、日志和 PNG 路径见 `output/runs/five-family-gpu-smoke-20261211/s4_latent_decode/results.json` 的 `families`。

| 模型族 | VAE 权重 | BF16 latent 形状 | PNG 分辨率 / 像素原值 | 耗时 / 退出码 |
| --- | --- | --- | --- | --- |
| `anima` | `/mnt/ssd/训练器相关/dragon-trainer/models/vae/qwen_image_vae.safetensors` | `[1, 16, 1, 64, 64]` | `512 × 512`；`min=0`、`max=210`、`std=23.347266515173928` | `8.524829400997987 s`；`rc=0` |
| `krea2_raw` | `/mnt/ssd/训练器相关/dragon-trainer/models/vae/qwen_image_vae.safetensors` | `[1, 16, 1, 64, 64]` | `512 × 512`；`min=0`、`max=210`、`std=23.347266515173928` | `8.622262378001324 s`；`rc=0` |
| `z_image` | `/mnt/pac/models/vae/z-image-base.safetensors` | `[1, 16, 64, 64]` | `512 × 512`；`min=0`、`max=255`、`std=25.482526350132872` | `14.60934301999805 s`；`rc=0` |
| `qwen_image_2_1` | `/mnt/SD_Dataset/ComfyUI/local_models/vae/Qwen-Image-2.1/qwen_image_2.1_vae_bf16.safetensors` | `[1, 64, 32, 32]` | `512 × 512`；`min=0`、`max=247`、`std=27.42437005017027` | `15.440119483999297 s`；`rc=0` |
| `moss_image` | `/mnt/ssd/训练器相关/dragon-trainer/models/moss_image/MOSS-Image-VAE` | `[1, 128, 32, 32]` | `512 × 512`；`min=16`、`max=191`、`std=12.535606068779567` | `14.622056888998486 s`；`rc=0` |

### 首跑异常与复验

1. **已修复并复验闭合（`3d3fd868`）**：[实测] `d2fdb95f` 的 S3-A 初跑中，`anima` 与 `krea2_raw` 的 `--latent_path` 均报 `ValueError: decode_latent expects batch size 1, got pixel shape (16, 3, 512, 512)`，两族均为 `rc=1`；其余三族通过，整轮 `rc=1`，耗时 `98.47119927600215 s`。失败保存在 `output/runs/five-family-gpu-smoke-20261211/s4_latent_decode/results_d2fdb95f_fail.json`，异常原文见对应两族 `log_path`。
   - [代码事实] `d2fdb95f` 的 `library/inference/latent_decode.py:40-46` 沿用 `inference.py` 的历史 `squeeze(0)`，移除了 `[1, 16, 1, H, W]` 的 batch 维；`library/models/qwen_vae.py` 的 `decode_to_pixels` 将其作为 4D 输入，把 `C=16` 误作 `B=16`。`3d3fd868` 保留 5D batch 维，并在加载 VAE 前校验 4D / 5D 的 batch 大小。
   - [实测] 修复批次在 CPU（L1）运行 `tests/test_family_inference_contracts.py`、`tests/test_inference_output_png_metadata.py` 和 `tests/test_phase5_closure.py`，`58 passed`、`rc=0`，原始回执见 `output/runs/five-family-gpu-smoke-20261211/logs/s3_fix.jsonl`。随后按上表复跑 S3-A，五族全部通过（L3，`rc=0`，约 `63.45 s`）。
2. **已修复并复验闭合（`102fd7c5`）**：[实测] 同一 GA102 首次用 `.venv`（指向 `.venv-v100`）跑 `s1a`，在 `LLMAdapterAttention` 的 `flash_attn_v100_compat` 路径报 `RuntimeError: Kernel supports only Volta GPUs.`，`rc=1`，耗时 `55.68590196100013 s`，未完成 DiT 对照。该失败保存在 `output/runs/five-family-gpu-smoke-20261211/s1_anima/results_v100_env.json`；同轮 `s1b`、`s1c` 通过。随后切换 `.venv-cu130` 完成主测。
   - [代码事实] `d2fdb95f` 的 `networks/attention_dispatch.py:126-127` 在 `flash_attn_v100_provider=True` 时返回 `major >= 7`，因而把 GA102（`sm_86`）交给了 Volta 内核。`102fd7c5` 在 `networks/attention_dispatch.py:124-126` 将 `flash_attn_v100_provider=True` 的支持范围限定为 `(major, minor) == (7, 0)`。
   - [实测] CPU 定向回归（L1）运行 `tests/test_v100_flash_stability.py` 等 3 个文件，结果为 `74 passed, 1 skipped`；`python tasks.py vendor-sync --check` 输出 `vendor trees fresh.`。
   - [实测] `.venv-v100` 在同一 GA102 上复跑 `s1a`，结果为 `PASS`（L3）。`torch` 前向中位数 `85.17257299899939 ms`、峰值显存 `4077.94873046875 MiB`；`flex` 前向中位数 `303.3323150011711 ms`、峰值显存 `4101.958984375 MiB`。相对 `torch`：`cosine_sim=0.9999749660491943`、`rel_l2_diff=0.007566718850284815`、`max_abs_diff=0.0625`；整段耗时 `elapsed_s=23.32143421100045 s`，`rc=0`。结果 `output/runs/five-family-gpu-smoke-20261211/s1_anima/results_v100_env_fixed.json`，日志 `output/runs/five-family-gpu-smoke-20261211/s1_anima/run_v100_env_fixed.log`。

### ANIMA-09 批量推理分阶段显存 A/B 复验（f98988d5）

- **环境与入口**：两臂在同一 GA102 20 GB（`cuda:0`）上用 `.venv-cu130` 各运行一次（PyTorch `2.12.0+cu130`、CUDA `13.0`；环境快照 `output/runs/anima09-batch-vram-20261211/env/env_snapshot_cu130.json`）。`output/runs/anima09-batch-vram-20261211/scripts/measure_batch_vram.py` 调用 `inference.main()` 的 `--from_file` 路径，使用 BF16 与夹具 `output/runs/anima09-batch-vram-20261211/prompts/two_prompts.txt`（2 条 `512 × 512`，每条 2 步，seed `123` / `456`）。
- **权重**：DiT `/mnt/SD_Dataset/训练器测试/comfyui/models/diffusion_models/anima/anima-base-v1.0.safetensors`；TE `/mnt/SD_Dataset/训练器相关/anima_lora/models/text_encoders/qwen_3_06b_base.safetensors`；VAE `/mnt/ssd/训练器相关/dragon-trainer/models/vae/qwen_image_vae.safetensors`。

| 指标 | Baseline（`ed761e2f`） | Candidate（`f98988d5`） | 差值（Candidate − Baseline） |
| --- | --- | --- | --- |
| `max_concurrent_gpu_components` | `3`（`dit`、`text_encoder`、`vae`） | `1`（`dit`） | `-2` |
| `peak_allocated_mib` | `5451.68603515625 MiB` | `4117.0126953125 MiB` | `-1334.67333984375 MiB` |
| `peak_reserved_mib` | `5558.0 MiB` | `4150.0 MiB` | `-1408.0 MiB` |
| `elapsed_s` | `21.931290561002243 s`；`rc=0` | `23.429235400002653 s`；`rc=0` | `+1.4979448390004109 s` |

- [实测] 原始结果见 `output/runs/anima09-batch-vram-20261211/baseline/results.json` 和 `output/runs/anima09-batch-vram-20261211/candidate/results.json`。并发组件峰值取自插桩事件采样，显存是 PyTorch 峰值而非整卡占用，耗时覆盖 `inference.main()` 至 CUDA 同步。结果仅代表本次两条输入，不用于判断稳态性能。
- [实测] `output/runs/anima09-batch-vram-20261211/ab_comparison.json` 记录 PNG 逐像素对照：seed `123` 和 `456` 的两臂输出均为 `512 × 512`，两组均为 `max_abs_pixel_diff=0`、`mean_abs_pixel_diff=0.0`、`exact_match=true`。
- **CPU 与 vendor 回执**：定向 CPU 回归（L1）`68 passed`，见 `output/runs/anima09-batch-vram-20261211/logs/s2_batch_runner_resume.jsonl`；ComfyUI vendor 检查沿用 §9 的历史回执 `vendor trees fresh.`，本轮未重跑。

### XFAM-10 WebUI `image-test` 在线端到端验收（4273d509 / 64d29c4e，GA102 20GB）

- **环境与入口**：在同一 GA102 20 GB（`cuda:0`）上用 `.venv-cu130` 启动隔离 WebUI 服务（`ANIMA_WEBUI_SETTINGS_FILE` 指向 `output/runs/xfam10-webui-image-test-20261211/settings.toml`，端口 `20199`；环境快照 `output/runs/xfam10-webui-image-test-20261211/env/env_snapshot_cu130.json`），由 `output/runs/xfam10-webui-image-test-20261211/scripts/e2e_webui_image_test.py` 走真实 HTTP API 与生产 `/next` 构建产物完成端到端验收；所有 `512 × 512` 请求均使用 `infer_steps=2`、`guidance_scale=1.0`、`sampler="euler"`、`attn_mode="torch"`、`runtime_dtype="bf16"`。
- **首跑失败与修复闭环（`64d29c4e`）**：[实测] 首轮联调中 `S0`、`S1`（Qwen T2I，冷盘首跑 `wall_s=769.21 s`）、`S2`（Qwen Edit 2-ref，`wall_s=92.20 s`）通过，但 `S3`（MOSS-Image NF4 TE）在 DiT 采样完成进入 VAE 解码写盘时失败，返回 `exit_code=1`、`wall_s=140.23 s`，报错 `RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.`（原始快照保留于 `output/runs/xfam10-webui-image-test-20261211/s3_moss_first_run_fail.json`）。根因为 `library/models/moss_image/weights.py::load_moss_vae` 未关闭参数梯度，且 `library/models/moss_image/training_preview.py::decode_moss_latent` 未包裹 `torch.no_grad()`。`64d29c4e` 修复两处并补充 CPU 回归单测（`71 passed, 4 skipped`）后进入第二轮全链路复跑。
- **复跑实测结果**（`output/runs/xfam10-webui-image-test-20261211/results.json`，输出根目录 `outputs_pass2`）：
  - `S0`（前端与能力目录）：`GET /next` 返回 HTTP `200` 且包含构建资源；`GET /api/config/model-families` 返回 HTTP `200`，核对 `qwen_image_2_1`（`supported_inference_samplers=["euler"]`、`automatic_flow_shift=true`、`max_preview_references=4`）与 `moss_image`（`supported_attention_modes=["sdpa", "torch"]`、`image_test_flow_shift_default=5.0`）。
  - `S1`（Qwen Image 2.1 T2I）：负例 `t2i` 携带 `reference_images` 返回 HTTP `400`；正例使用 `/mnt/SD_Dataset/ComfyUI/local_models/diffusion_models/Qwen-Image-2.1/qwen_image_2.1_bf16.safetensors` + `/mnt/SD_Dataset/ComfyUI/local_models/text_encoders/Qwen-Image-2.1/qwen3vl_8b_bf16.safetensors` + `/mnt/SD_Dataset/ComfyUI/local_models/vae/Qwen-Image-2.1/qwen_image_2.1_vae_bf16.safetensors`，`wall_s=42.09317717399972 s`、`exit_code=0`，`/api/preview/image` 返回 HTTP `200`（`512 × 512` RGB PNG，`bytes=255973`、`min=13`、`max=205`、`std=42.16808319091797`）。
  - `S2`（Qwen Image 2.1 Edit 双参考图）：通过 `POST /api/config/sample-references` 分别完成 multipart 上传（`ref_a.png`）与服务器路径导入（`ref_b.png`），缩略图预览返回 HTTP `200`（`bytes=2701`）；负例 `edit` 空参考图返回 HTTP `400`；正例 `last_request` 保持 `qwen_image_2_1_task="edit"` 与 2 张有序 `reference_images`，`wall_s=42.10413490300198 s`、`exit_code=0`，`/api/preview/image` 返回 HTTP `200`（`512 × 512` RGB PNG，`bytes=112747`、`min=0`、`max=255`、`std=93.06812286376953`）；测试后已自动删除 `configs/sample-references/` 中的 2 个临时哈希文件。
  - `S3`（MOSS-Image T2I）：负例 `attn_mode="flash"` 与传 `weight_path` 均返回 HTTP `400`；正例使用 `/mnt/ssd/训练器相关/dragon-trainer/models/moss_image/{MOSS-Image-DiT,MOSS-Image-TextEncoder-NF4,MOSS-Image-VAE}`，`last_request` 解析 `flow_shift=5.0`、`moss_te_quantization="nf4"`，`wall_s=64.1078390799994 s`、`exit_code=0`，`/api/preview/image` 返回 HTTP `200`（`512 × 512` RGB PNG，`bytes=180115`、`min=63`、`max=188`、`std=30.824142456054688`）。
- **静态与前端校验边界**：Python 定向回归（含 `tests/test_image_test_service.py`、`tests/test_moss_image_inference_contract.py`、`tests/test_dragon_config_stage_catalog_frontend.py`、`tests/test_model_family_registry.py`、`tests/test_web_http_contracts.py`、`tests/test_web_route_registry.py` 等 8 个测试文件）为 `200 passed, 4 skipped`；前端定向 Vitest（`ImageTestPage.test.tsx` + `SampleReferenceInput.test.tsx`）为 `29 passed`、`tsc -b --pretty false` 与 `tasks.py web-next-build` 均退出码 `0`、`tasks.py vendor-sync --check` 输出 `vendor trees fresh.`。注意 `tasks.py web-next-check` 全量套件中 `historySummary.test.ts`、`TrainingMetricsVisibility.test.tsx`、`TrainingHistoryChart.test.tsx` 存在基线 `dev`（`5376dced`）既有的无关失败，本轮未触碰相关模块。

### 复现与产物

入口为证据根下的 `scripts/smoke_s1_anima.py`、`scripts/smoke_s2_krea2.py`、`scripts/smoke_s3_zimage_and_decode.py`，可用 `--phase` 选择表中用例；S3-A 实际 CLI 参数保存在逐族 `command`。S1/S2 的阶段日志为各自目录的 `run.log`，S3-A 复跑总日志为 `output/runs/five-family-gpu-smoke-20261211/s4_latent_decode/run_s3a_fixed.log`。S3-B 预览 PNG 位于 `output/runs/five-family-gpu-smoke-20261211/s3_z_image/samples/`，具体文件见结果 JSON 的 `sample_images.png`。

### 仍未验证

- [未验证] Z-Image 原生 BF16 DiT 权重的真机冒烟。`s3b` 的 `dit_path`、`weight_source` 与 `dit_dtype` 证明用的是 `/mnt/pac/models/diffusion_models/z-image/z_image_fp8_e4m3fn.safetensors` 转 `torch.bfloat16` 加载；JSON 的 `real_bf16_dit_unverified=false` 随 L3 标记生成，不能作为原生 BF16 的证据。
- [未验证] `ImageTestPage` 新增交互控件的真实浏览器 Playwright DOM 点击回放（当前 UI 交互由 Vitest `ImageTestPage.test.tsx` 组件单测与真实 HTTP + 真权重 E2E 联调共同覆盖，尚未追加专门 Playwright E2E 用例）。
