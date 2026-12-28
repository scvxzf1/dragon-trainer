# LoRA 5 族 `attn_mlp` / `all` 链路审计

状态：第 2 轮已完成实现与 CPU 验证，源码缺口已记录，未修改 `networks/` 或 `library/`

日期：2026-12-27

任务：`r64-audit-merge-comfy-5fam`

范围：保存、重载、`plain_lora.py` 推理装载、静态 merge、ComfyUI key 映射

## 结论

当前持久化和 ComfyUI AdaLN 重命名逻辑可以承载本轮列出的 5 族 key。新增测试覆盖了 5 族 key scanner、metadata stamp、旧 MOSS 168 个 `proj_[qkvo]` 模块、AdaLN 往返以及普通 LoRA 的 merge 可折叠扫描。

当前默认 target 尚未完成 `attn_mlp` 或 `all` 的统一切换。Z-Image、Qwen Image 2.1、MOSS-Image 仍明确排除 MLP 相关模块，Krea-2 仍排除 `attn.gate`。静态 merge 入口仍是 Anima-only，因此 4 个非 Anima 族不能通过现有 `tasks.py merge` 完成真实合并。

## 按模型族核查

| 模型族 | 关键 key | 当前判断 | exact 位置 |
| --- | --- | --- | --- |
| Anima | `adaln_fused_down`、`adaln_up_{self_attn,cross_attn,mlp}`、Comfy `adaln_modulation_{branch}_2` | `adaln_up_*` 可保存并在加载前后互转。`adaln_fused_down` 不会被 AdaLN rename 误改，但仍在默认排除中。`train_adaln` 只为 `adaln_up_*` 增加 include override | `networks/lora_anima/config.py:46-49`、`networks/lora_anima/config.py:642-655`、`networks/lora_utils.py:22-72`、`networks/lora_save.py:132-168` |
| Z-Image | `feed_forward.{w1,w2,w3}`、`adaLN_modulation` | key scanner 可以识别。默认 target 在训练时排除两类 key，`attn_mlp` / `all` 切换后会漏训 | `library/models/z_image/lora_targets.py:6-15`、`networks/lora_anima/factory_scan.py:117-190` |
| Qwen Image 2.1 | `img_mlp.{gate_layer,proj,out}`、`img_mod` | key scanner 可以识别。默认 target 仍整体排除 `img_mlp` 和 `img_mod`，切换后会漏训 | `library/models/qwen_image_2_1/lora_targets.py:4-10` |
| Krea-2-Raw | `mlp.{up,down,gate}`、`attn.gate` | `mlp` 三个 Linear 在 `SingleStreamBlock` 容器内可命中。`attn.gate` 被默认排除，故 `all` 语义不成立 | `library/models/krea2_raw/lora_targets.py:37-56` |
| MOSS-Image | `proj.ffn_up_gate`、`proj.ffn_down`、旧 `proj_[qkvo]` | scanner 和普通 LoRA key 变换可承载这些名字。当前默认 target 只保留 `qkvo`，FFN 两个 key 会漏训。旧 168 个 q/k/v/o 名称本身不经过 Anima qkv refuser，低层兼容保持 | `library/models/moss_image/lora_targets.py:4-10`、`networks/attn_fuse.py:162-182` |

## 真实缺陷与最小修复建议

### 1. 静态 merge 仍固定为 Anima

- `tasks.py:233-236` 只注册通用 `merge` 包装入口。
- `scripts/tasks/utilities.py:48-62` 只把参数转发给 `scripts/merge_to_dit.py`。
- `scripts/merge_to_dit.py:213` 调用 `assert_anima_only("merge_to_dit")`。
- `scripts/merge_to_dit.py:239-246` 固定使用 `anima_weights.load_anima_model`。
- `scripts/merge_to_dit.py:250-253` 固定传入 `model_family="anima"`。

这会在加载基础 DiT 前拒绝 Krea-2、Z-Image、Qwen Image 2.1 和 MOSS-Image。`scan_non_bakeable_keys` 对普通 LoRA key 不会误判，问题发生在 merge 入口和基础模型加载阶段。最小修复是让入口从 adapter metadata 解析已注册 family，再通过 `dispatch_model_family` 选择对应的基础模型 loader、merge 形状契约和保存器。不能仅删除 `assert_anima_only`，否则会绕过族级 fail-closed 约束。

### 2. 三个族的默认 target 仍是 attention-only

- `library/models/z_image/lora_targets.py:11-14` 排除 `feed_forward` 和 `adaLN_modulation`。
- `library/models/qwen_image_2_1/lora_targets.py:9` 排除整个 `img_mlp` 和 `img_mod`。
- `library/models/moss_image/lora_targets.py:9-10` 使用负向匹配，只放行 `proj.q/k/v/o`。
- `library/models/krea2_raw/lora_targets.py:53-56` 排除 `blocks.N.attn.gate`。

最小修复是按新默认明确列出每族允许的 attention、MLP 和调制 Linear，并同步更新 target contract 测试。MOSS 需要把 `ffn_up_gate` 和 `ffn_down` 加入允许集合。Krea-2 是否纳入 `attn.gate` 应与 `all` 的公开语义一致，若仍因 sigmoid 门控而拒绝，应把这个范围声明为受限的 `attn_mlp` 而不是 `all`。

### 3. MOSS PP 适配器识别仍只接受旧四投影

- `library/models/moss_image/pipeline_parallel.py:53-55` 的 `_MOSS_ADAPTER_RE` 只匹配 `proj_[qkvo]`。
- `library/models/moss_image/pipeline_parallel.py:164-175` 以该正则拒绝无法解析的 adapter 名称。
- `library/models/moss_image/pipeline_parallel.py:209-229` 的目标校验同样只匹配 `qkvo`。

若 MOSS 默认改为包含 FFN，训练 adapter 进入 PP stage 放置时会被当作非法名称。最小修复是把两个正则和目标存在性检查扩展到 `ffn_up_gate|ffn_down`，并保持对未知投影 fail-closed。

### 4. 旧 MOSS 无 metadata 文件的兼容边界

- `networks/lora_anima/factory.py:264-295` 把没有 `ss_model_family` 的 checkpoint 解释为 Anima。
- `library/inference/plain_lora.py:54-67` 在非 Anima 族默认要求 `ss_model_family` stamp。
- `networks/lora_anima/persistence.py:216-219` 只给非 Anima 新保存文件写入 `ss_model_family`。

带有 `ss_model_family=moss_image` 的旧 168 模块可以沿现有 family 校验继续走加载路径。若“旧 168 检查点”指的是 family stamp 引入前的无 metadata 文件，则 standalone inference 和显式 MOSS target 会拒绝它。若产品要求兼容这类文件，最小修复应只对白名单格式 `42` 层、每层恰为 `proj_[qkvo]` 的无 stamp 文件做 MOSS legacy 判定，其他无 stamp 文件继续按现有 fail-closed 规则拒绝。

## 已确认没有误改的部分

- `networks/lora_utils.py:31-67` 的两个正则只处理 `adaln_up_*` 和 Comfy `adaln_modulation_*_2`。`adaln_fused_down` 不匹配，当前不会被误重命名。
- `networks/lora_save.py:271-277` 在 attention defuse 后才做 AdaLN ComfyUI relayout，且只移动 AdaLN up projection。普通 5 族 MLP key 原样保留。
- `networks/lora_anima/factory.py:342-390` 在 key 处理前执行 family 校验，再做 Comfy AdaLN 逆变换和 qkv refusion，顺序符合 fail-closed 要求。
- `networks/lora_anima/persistence.py:244-298` 的 resume loader 与 inference factory 都使用同一套 Comfy AdaLN 逆变换入口。
- `library/inference/plain_lora.py:69-119` 拒绝非 `lora_unet_` key，并核对 network spec、alpha 和空 DiT payload。测试中的 5 族 key 均符合这一入口契约。

## CPU 验证证据

执行环境明确设置 `CUDA_VISIBLE_DEVICES=""`，没有运行 CUDA 或 GPU 测试。

- `CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout --foreground 120 /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python -m pytest tests/test_lora_5fam_roundtrip_audit.py -q < /dev/null`
  结果为 `9 passed in 5.69s`。
- `CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout --foreground 120 /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python -m pytest tests/test_u1_r19_training_plugin_contract.py -q < /dev/null`
  结果为 `3 passed in 1.96s`。

新增测试文件为 `tests/test_lora_5fam_roundtrip_audit.py:19-168`。本轮只新增测试和本报告，没有修改 `networks/`、`library/`、`scripts/`、配置文件或 `_vendor/`。

## 未覆盖边界

- 没有加载真实 5 族大模型或真实 safetensors adapter，因此没有宣称真实推理数值等价、显存表现或 GPU 兼容性。
- 没有运行 `tasks.py merge` 的真实基础模型合并，因为当前入口会触发 Anima-only 保护且任务禁止 GPU。已通过纯 CPU scanner 验证普通 LoRA key 不会被动态 adapter marker 误拒绝。
- 没有验证 LoHa、LoKr、DoRA、VeRA、Hydra 等非 plain-LoRA 变体在 5 族中的 merge 行为。
- 本报告记录了源文件中的最小修复建议，按任务白名单没有直接修改这些源码缺口。
