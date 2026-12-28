# 兼容预检与 PP 的 LoRA target preset 审计

状态：已完成第 2 轮对抗式审查，已补齐 CPU 审计测试

审计日期：2026-12-27

任务 ID：`r64-audit-compat-matrix-presets`

## 结论

当前仓库没有实现 `lora_target_preset`，也没有 `attn`、`attn_mlp`、`all` 的配置解析、schema、模型族能力字段或 metadata stamp。现阶段不应把这三个名字当作可用能力暴露给 WebUI 或配置文件。

`train_adaln` 的现有语义是按模型族分开的。Anima 通过 `LoRANetworkCfg` 的 `adaln_up` include 规则支持它。Qwen Image 2.1 和 MOSS-Image 的 plain-LoRA 契约拒绝它。Z-Image 没有对应的兼容矩阵拒绝，然而它的目标规则排除 `feed_forward` 和 `adaLN_modulation`，而通用 `train_adaln` 只增加 `.*adaln_up_.*`，因此在 Z-Image 上属于静默无效配置，风险为中。

PP 方面，Krea-2 使用全局 block 编号把 adapter 归属到连续 stage。`mlp`、带有 block 编号的任意子路径和 `attn.gate` 不会因为 stage 正则而跨卡，当前 Krea-2 target policy 仍明确排除 `attn.gate`。Krea-2 归属逻辑没有 MOSS 那样的真实模块路径和 geometry 复核，未来扩展 target preset 时需要补这一层校验。

MOSS-Image 的 PP 归属正则只接受 `lora_unet_layers_<N>_proj_[qkvo]`。`mlp`、`feed_forward`、`attn.gate` 和 `adaLN_modulation` 形式会在 stage 归属处 fail-closed 报错。这个行为能阻止错卡运行，但也意味着 MOSS 不能直接复用一个包含这些目标的 `all` preset。

## 逐文件审计

| 文件和行号 | 风险级别 | 观察 | 最小修复建议 |
| --- | --- | --- | --- |
| `library/training/compat_matrix.py:425-483`，重点 `462-463` | 中 | `train_adaln` 只在 `family_spec.plain_lora_only` 分支中加入 `adapter_conflicts`。Qwen 和 MOSS 会进入该分支，Anima 与 Z-Image 不会。 | 若要正式引入 preset，先在统一 target resolver 产生“有效目标集合”，再按集合检查 `train_adaln`。在此之前至少对 Z-Image 明确拒绝 `train_adaln`，或实现它的 `adaLN_modulation` 映射，避免静默无效。 |
| `library/training/moss_compat.py:108-122`，重点 `116` 和 `122` | 低（当前行为）/高（复用 all preset 时） | MOSS 专属契约直接拒绝 `train_adaln` 和一组非 plain-LoRA 功能。该拒绝独立于共享矩阵，属于预期 fail-closed。 | 保持当前拒绝。未来若支持 MOSS 的全量目标，必须同步修改 target resolver、PP ownership 和契约测试，不能只放行兼容字段。 |
| `library/models/z_image/lora_targets.py:6-16` | 中 | 默认只保留 attention 目标，并排除 `feed_forward` 与 `adaLN_modulation`。`networks/lora_anima/config.py:642-655` 的 `train_adaln` 只追加 `adaln_up` 模式，和 Z-Image 的模块命名不相交。 | 选择一个明确方向。继续 attention-only 就在 Z-Image 契约中拒绝 `train_adaln`。支持调制层则新增 Z-Image 专属目标映射、rank/alpha 规则和 PP 运行时验证。 |
| `library/models/qwen_image_2_1/lora_targets.py:4-10` | 低（当前行为）/高（复用 all preset 时） | Qwen 默认排除 `img_mlp` 与 `img_mod`，且共享 plain-LoRA 门禁会拒绝 `train_adaln`。 | 保持当前拒绝。若要开放 all，先定义 Qwen 的调制层训练契约，再更新兼容矩阵和模型族能力。 |
| `library/models/krea2_raw/pipeline_parallel.py:48-74,130-145` | 低 | 该文件只包装共享的连续 block stage，不包含 MOSS 式 adapter 正则。 | 无需修改。继续由 Krea-2 专属 runtime 处理 adapter ownership。 |
| `library/training/pp/krea2_runtime.py:318-349` | 中 | Krea-2 用 `blocks_<N>_...` 的 block 编号决定 stage，`mlp`、`feed_forward`、`attn_gate` 和 `adaLN_modulation` 只要带有效 block 编号就会落到对应 stage，不会因名称本身跨 stage。它没有 MOSS 的 dotted path 和 Linear geometry 复核。 | 引入可扩展 preset 前，按 `model.named_modules()` 复核 adapter 的真实目标路径和参数 geometry，或把允许的模块后缀绑定到族 target spec。 |
| `library/models/z_image/pipeline_parallel.py:14-68` | 低 | Z-Image stage 只执行 `model.layers` 的连续切片，文件内没有 adapter 正则或模块数假设。 | 无需修改。 |
| `library/models/family_registry.py:408-416` | 低 | Z-Image 注册了 stage class，但 `runtime_backend` 仍为 `None`，`trainer_wired` 仍为 `False`。这只是 stage builder 能力，不能被当作已接通的训练 PP runtime。 | 保持 fail-closed。只有完成 trainer runtime、adapter ownership、checkpoint 和验收后才设置 runtime capability。 |
| `library/models/moss_image/pipeline_parallel.py:50-55,164-176,179-239` | 低（当前行为）/高（复用 all preset 时） | MOSS 正则严格接受 `lora_unet_layers_<N>_proj_[qkvo]`，并在提供 model 时复核 `layers.N.proj.<qkvo>` 和 Linear geometry。其它目标名会抛出 `PipelineParallelError`。 | 保持严格拒绝。支持新目标时新增明确的命名分支和对应 model path/geometry 校验。 |
| `library/models/pipeline_parallel.py:320-413` | 低 | 共享 builder 只根据 registry 的 block container 创建连续切片。它没有隐式 `attn`-only 假设，也不会替代族专属 adapter ownership。 | 无需修改。 |
| `library/training/pp/gate.py:150-179,216-235` | 低 | PP gate 只检查 runtime backend、族契约、运行时配置和量化边界。没有 `lora_target_preset` 读取，也没有把未知族回退到 Anima。 | 保持单一 gate。未来 preset 约束应在共享兼容矩阵和族契约中完成，不能绕过 gate。 |
| `library/training/pp/stages.py:73-88,250-289,331-414` | 低 | Anima wire boundary 明确携带 `adaln_lora`，并要求 wire 模式使用 `use_adaln_lora`。这不是 target preset 解析，也没有覆盖 Krea/Z/MOSS 的目标名。 | 保持当前 boundary 契约。若扩大目标集合，补对应族 stage 的输入输出和 adapter ownership 测试。 |
| `library/models/family_registry.py:94-125,662-724` | 中（未来扩展项） | `ModelFamilySpec` 和 public capability catalog 都没有 `lora_target_preset(s)` 字段。 | 当前不新增字段。未来正式实现时，在 registry 增加每族允许的 preset、默认值和目标语义，并在 catalog 中输出。 |
| `scripts/generate_model_family_snapshot.py:19,33-40,44-75` | 低 | snapshot 脚本完全序列化 `model_family_capability_catalog()`，没有独立的 preset 清单。 | 当前不修改脚本。registry catalog 变化后运行生成命令并用 `--check` 验证派生快照。 |

## 关键复现

新建的 CPU 审计测试覆盖以下结果。

```text
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout --foreground 120 /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python -m pytest tests/test_compat_pp_preset_audit.py -q < /dev/null
14 passed in 5.71s
退出码：0
```

预期的 `train_adaln` 兼容结果如下。

| 模型族 | 结果 |
| --- | --- |
| `anima` | 当前兼容矩阵不报 `family_plain_lora_only`，且 LoRA 配置会追加 `adaln_up` include pattern |
| `z_image` | 当前兼容矩阵不报 `family_plain_lora_only`，但默认 target 规则排除 `feed_forward` 和 `adaLN_modulation` |
| `qwen_image_2_1` | `family_plain_lora_only` 错误 |
| `moss_image` | `family_plain_lora_only` 和 `moss_image_train_adaln` 错误 |

PP 归属的最小复现由测试中的 CPU 对象完成。

- Krea-2 的 `blocks_0_*` 和 `blocks_1_*` adapter 分别归属两个连续 stage。无 block 编号的 adapter 抛出 `cannot resolve a Krea-2 stage`。
- MOSS 的 `layers_0_mlp_up`、`layers_0_feed_forward_w1`、`layers_0_attn_gate` 和 `layers_0_adaLN_modulation` 都抛出 `cannot resolve a layers index`。
- `layers_7_proj_q` 与 `layers_7_proj_o` 可解析为 layer 7。

能力目录复现结果是所有 catalog item 都没有 `lora_target_preset` 或 `lora_target_presets`，因此当前不需要修改 `family_registry.py` 或生成脚本来暴露一个尚不存在的能力。

## 测试文件

新增 `tests/test_compat_pp_preset_audit.py`，覆盖以下边界。

1. 四个模型族的 `train_adaln` 实际错误集合。
2. Z-Image 与 Qwen Image 2.1 的 MLP/调制层默认排除。
3. Krea-2 按全局 block 编号的 stage 归属和 malformed name fail-closed。
4. MOSS 对非 projection adapter name 的 fail-closed 行为。
5. Krea-2 `attn.gate` 的 target policy 排除。
6. registry catalog 不宣传未实现的 preset 能力。
7. Z-Image PP 只注册 stage builder，不注册 trainer runtime。

## 未覆盖边界

- 没有加载真实大模型、LoRA 权重或运行两进程 PP。没有 CUDA/GPU 结论。
- 没有验证未来 `lora_target_preset` 的配置 schema、WebUI 字段或 metadata stamp，因为该字段当前不存在。
- 没有验证 Krea-2 对真实 `org_module_ref` 的路径和 geometry。报告已将当前缺少这层校验列为未来引入扩展 preset 前的中风险项。
- 没有修改 `library/` 源文件。当前发现的 Z-Image `train_adaln` 静默无效风险只在报告和审计测试中固定证据，待后续实现轮决定采用拒绝还是专属目标映射。
