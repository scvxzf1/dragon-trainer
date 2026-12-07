# 训练字段帮助维护

状态：当前 Next 工作台，2026-12-07 完成 UI 结构升级与全量 284 项文案整改（调参速查卡风格）。

帮助正文统一使用 `FieldHelpV2`（详见 [`../field-help.d.ts`](../field-help.d.ts)），由上一级 [`../field-help.js`](../field-help.js) 汇总；[`../resolveFieldHelp.ts`](../resolveFieldHelp.ts) 只处理键查找与 `qwen_sample_vae_decode` 别名。

## 内容分册

| 分册 | 条目数 | 内容 | 主要核对入口 |
| --- | ---: | --- | --- |
| [basics.js](basics.js) | 5 | 模型族、标注后缀、图片过滤、预览解码 | `library/models/family_registry.py`、`library/preprocess/captions.py`、`images.py`、`library/training/preview_decode_policy.py` |
| [input.js](input.js) | 24 | 数据集、验证切分、标注来源、keep_tokens、日志、Qwen 任务 | `library/datasets/`、`library/preprocess/captions.py`、`library/preprocess/text.py`、`web/services/config/dataset_edit_pairs.py` |
| [plan.js](plan.js) | 36 | 预算、批量、优化器、损失、预览和保存 | `library/training/bootstrap.py`、`schedulers.py`、`checkpoints.py`、各模型族 `training_preview.py` |
| [resources.js](resources.js) | 57 | 注意力、检查点、块交换、量化、PP、诊断和预处理 | `library/training/compat_matrix.py`、`moss_compat.py`、`pp/`、`auto_block_swap/`、`gradient_flow_probe.py`、`library/runtime/offloading.py` |
| [runtime.js](runtime.js) | 37 | 编译、精度、OOM 重试、缓存、路径和格式 | `library/training/adaptive_runtime/`、`bootstrap.py`、`mask_loss.py`、`web/services/training/runtime_prepare.py` |
| [adapters.js](adapters.js) | 67 | 网络容量、专家路由和适配器变体 | `networks/lora_anima/config.py`、`routing_state.py`、`networks/plugins/`、`library/training/losses.py` |
| [advanced.js](advanced.js) | 58 | Chimera、对比目标、PE-LoRA、Soft Tokens、EasyControl、SPD | `networks/methods/ip_adapter.py`、`ip_adapter_pe_lora.py`、`soft_tokens.py`、`configs/methods/spd.toml` |

合计 284 项：覆盖当前全量表单字段目录（含 `keep_tokens` / `keep_tokens_separator`）及退役迁移说明键（`use_hydra`、`use_sigma_router`、`batch_size`、`is_reg`、`use_custom_down_autograd`、`timestep_mask_mode`、`timestep_mask_at_inference`）。

## 写作规范（调参速查卡）

- **结构字段**：
  - `version: 2`、`summary`、`recommendation` 必填；严禁写回旧七段属性（`fill`、`benefit`、`cost`、`risk`、`recommend`、`ps`）。
  - `examples?: Array<{ value: string; label: string }>`：数值、比例、特殊值（`0`/`-1`/留空）与文本/数组格式参数优先补充 1–3 条真实可用的参考配置，且须写明单位与刻度（如 `0.1 = 10%`、`1e-4 = 0.0001`、字节单位）。
  - `options?: Array<{ value: string; when: string; detail?: string }>`：直白回答“什么时候选”，不写“明确要测试 XX 实验路径时”类套话；所有 `value` 必须严格属于 `fieldCatalog` 对应选项列表。
  - `cautions?: string[]`：只保留**真正反直觉或一不小心就踩坑**的点（如 `save_every_n_steps=0` 触发除零错误、`constant` 与默认 `warmup` 冲突、`save_last_n_epochs=0` 会留 1 份等）。禁止堆砌“不代表全部组合验证过”“注意先核对显存”等万金油免责词。
  - `constraints?: Array<string | { text: string; families?: string[] }>`：统一承载模型族/硬件/互斥前置约束，措辞客观中性。带 `families` 的条目会在弹窗打开时自动对照当前 `modelFamily` 高亮或淡化。
  - `advanced?: FieldHelpSection[]`：放默认折叠的原理、公式或历史兼容补充。
- **单行与关联**：
  - `summary` 控制在 ~35 字内且把核心作用和刻度放最前，适配参数行内单行截断模式。
  - `relatedKeys` 全部必须能在总目录中解析。

完整帮助按需加载，参数行使用同源生成的轻量摘要。修改任意分册后从仓库根目录执行：

```bash
node web/frontend-next/scripts/generate-field-help-summary.mjs
node web/frontend-next/scripts/generate-field-help-summary.mjs --check
```

不要手改 `field-help-summary.js`。

## 定向检查

```bash
cd web/frontend-next && node_modules/.bin/tsc -b --pretty false
cd web/frontend-next && npx vitest run \
  src/features/training-config/domain/field-help.test.ts \
  src/features/training-config/TrainingFieldHelpDialog.test.tsx \
  src/features/training-config/labelWiring.test.tsx \
  src/features/training-config/trainingForm.test.ts \
  src/features/training-config/configCatalog.test.tsx \
  src/features/training-config/TrainingBlockSwapControl.test.tsx
```
