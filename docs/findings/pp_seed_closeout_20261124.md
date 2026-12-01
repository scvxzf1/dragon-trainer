# PP 显式 seed 与蒙版模型族收尾（2026-11-24）

状态：PP `weights_only` 修复已通过 L0 与双 rank CPU/Gloo 回归，双卡 PP 与剩余权重待真机验收。
适用版本：`ae90122f` + 本次收尾补丁（独立 worktree `task-closeout-fixes`）
复核设备：CPU（`CUDA_VISIBLE_DEVICES=`）。历史单卡冒烟见下节。

## 目标

收敛 2026-11-23 交接清单中的 CPU 可判定项：PP 显式 `seed` 契约、蒙版投影的模型族透传、NF4 预检测试桩、latent 缓存测试夹具与过时 Web 测试契约。生产 NF4 判据与 latent 缓存读盘契约均不放宽。

## 改动

| 范围 | 文件 | 内容 |
| --- | --- | --- |
| PP 准入 | `library/training/pp/trainer_admission.py` | 新增 `require_explicit_pipeline_seed()`；三族 admission 在各自业务检查之后校验 `0..2**32-1` 的整数 seed（`bool` 不算） |
| PP 配置 | `library/config/schema.py` | `seed` 字段拒绝字符串/浮点/`bool`/越界值，与 Web 续训门禁统一为严格整数契约；仓内既有 TOML 的 `seed=42` 不受影响 |
| PP 会话 | `library/training/train_session.py` | PP 启用时在普通路径随机 seed 之前早检 |
| PP 续训 | `library/training/pp/trainer_resume.py`、`trainer_session.py` | `validate_trainer_payload(expected_seed=...)` 显式比对 payload seed |
| PP Web | `web/services/training/resume_pipeline_gate.py` | 续训门禁在流水线兼容检查之后要求整数 seed |
| PP 诊断 | `web/services/training/distributed_inputs.py`、`frontend-next/.../distributedDraft.ts` | `seed` 进入诊断白名单与前端草稿透传 |
| 蒙版 | `web/services/config/mask_editor_geometry.py`、`mask_editor.py`、`web/routes/mask_editor.py` | 投影显式传递 `model_family`；路由缺参/未知族返回 400 |
| 蒙版前端 | `frontend-next/.../mask-editor/{api,useMaskImage,MaskEditorPage}.ts(x)`、`dataset-editor/{DatasetWorkspace,DatasetImageWorkspacePage}.tsx` | 请求携带 `model_family`；工作台打开时解析并与 URL 同步，切换预览/蒙版/打标时保留该参数；列表 query key 含族 |
| 蒙版契约 | `web/routes/mask_editor.py`、`web/services/config/mask_editor.py` | 仅 `read`/`save` 必填族；`list`/`apply` 可选但传入非空必校验；service 层删除 `model_family="anima"` 默认值 |
| 蒙版 E2E/文档 | `frontend-next/e2e/{mask-workspace,dataset-media-root-isolation}.spec.ts`、`scripts/verify-mask-editor.mjs`、`docs/features/manual-mask-editor.md` | 深链补 `model_family`；缺族提示态；图片列表展开改为幂等 |
| 测试夹具 | `tests/web_config_test_support.py`、`test_web_cache_semantics.py` | latent `.npz` 补齐 `original_size_*`/`crop_ltrb_*`；新增缺键拒绝用例 |
| 测试桩 | `test_web_config_datasets.py`、`test_web_config_preflight.py`、`test_mixed_nf4_preflight_risks.py` | 裸字节 `.safetensors` 改为 `write_ordinary_checkpoint()`，保留截断文件拒绝用例 |
| 过时契约 | `test_web_http_contracts.py`、`test_web_qwen_image_edit_dataset.py`、`test_web_static_server.py` | 5 族（含 MOSS）、strict 兼容策略、SPA 测试使用临时 `STATIC_DIR` |
| PP WebUI | `frontend-next/.../training-config/{trainingForm,useTrainingWorkspace}.ts` | PP 保存补丁携带合法 `seed`。载入已有 PP 配置时，缺 seed 的字段置空，用户输入合法整数后才允许保存、预检和启动。普通配置切换到 PP 的行为见 2026-11-30 复核 |
| PP 载荷 | `library/training/pp/trainer_resume.py` | payload/expected seed 要求精确 `int`，`bool`/`float` 不通过 |
| 测试隔离 | `tests/moss_pp_test_support.py` | 移除 import 期 `logging.disable(CRITICAL)`，避免污染同批次 `caplog` |
| 文档 | `docs/multi_model_support.md` | PP 共同硬约束新增显式整数 seed 条款 |

## 2026-11-30 静态与 CPU 复核

核验前后 Git 状态、跟踪差异和未跟踪 Gloo 测试文件的哈希一致。逐批命令、退出码与输出见本机日志 `/tmp/krea2-closeout-audit-20261130.HcNMpU/verification.log`。

| 级别 | 范围 | 结果 |
| --- | --- | --- |
| L0 | 32 个 Python 文件 AST 解析、`tsc -b --noEmit`、`git diff HEAD --check`、`tasks.py vendor-sync --check` | 均退出 0 |
| L0 | `tasks.py web-next-build`，使用 `DRAGON_NEXT_DESTINATION` 输出到临时目录 | 退出 0，生成 `index.html` |
| L1-CPU | 配置、文档与 PP seed Web 契约 | 90 通过 |
| L1-CPU | Web 接口、蒙版、latent 缓存及 NF4 预检 | 225 通过 |
| L1-CPU | PP 启动入口、Web 参数透传及精度门禁 | 142 通过 |
| L1-CPU | Gloo 两 rank seed 一致性与 Anima PP trainer | 37 通过，同 seed 放行、不同 seed 双 rank 拒绝 |
| L1-CPU | Anima 与 MOSS 的 Gloo 续训 | 4 通过，含同 seed 续训对照与 `pp_resume_no_work` 拒绝 |
| L1-CPU | `tests/test_training_resume_actions.py` | 13 通过，1 失败，退出 1。历史续训白名单用例在当前环境无法解析索引 `[1, 2]` |
| L1-CPU | 蒙版、图片工作台与训练配置的定向 Vitest | 46 文件、252 用例通过 |

### 复核发现

- **影响交付 · `weights_only`**。CPU 探针将阶段加载替换为成功返回，并保留真实 trainer-state 加载。显式开启 `pipeline_parallel_resume_weights_only` 时，缺少 trainer state 仍返回 `pp_checkpoint_incomplete`。`resume_pp_bundle()` 在 opt-in 门禁放行后继续调用 `load_trainer_resume()`。见 [续训入口](../../library/training/pp/trainer_session.py#L652)。
- **续训校验顺序**。相同 run identity 下，载荷 seed 不匹配会返回 `pp_checkpoint_state_mismatch`。探针记录到拒绝前已调用阶段加载，源码中的该调用会恢复阶段状态。见 [阶段恢复实现](../../library/training/pp/checkpoint.py#L532)。
- **WebUI 配置边界**。载入已有 PP 配置时，缺 seed 会置空并阻断保存。从无 seed 的普通配置切换到 PP 时，未编辑 seed 的草稿仍会生成 `{"pipeline_parallel":true,"seed":42}`。见 [模式切换入口](../../web/frontend-next/src/features/training-config/useDistributedCard.ts#L80)。

## PP 续训修复复验

`weights_only` 由各 rank 协商选定，显式开启时优先于精确续训。只加载校验通过的阶段 LoRA，从本轮 step 0 开始。精确续训先校验各 rank 的 trainer 元数据，再应用阶段状态。使用方法见 [PP 保存与恢复](../experimental/moss_image_pp_trainer_wiring.md#保存与恢复)。

| 级别 | 命令 | 结果 |
| --- | --- | --- |
| L1-CPU | `pytest -q tests/test_moss_image_pp_trainer_checkpoint.py` | 首轮 9 通过，1 个错误码前缀断言失败，退出 1。更正断言后单跑 `::test_session_seed_mismatch_leaves_both_stages_untouched`，退出 0。双 rank 确认 seed 失配时适配器、optimizer、scaler、scheduler 和 RNG 保持初始状态 |
| L1-CPU | `pytest -q tests/test_training_pp_checkpoint.py tests/test_moss_image_pp_checkpoint_validation.py tests/test_anima_pp_trainer_checkpoint.py tests/test_pp_seed_distributed.py` | 72 通过，退出 0 |
| L1-CPU | `pytest -q tests/test_config.py tests/test_documentation_integrity.py tests/test_pp_seed_web_contract.py` | 91 通过，退出 0 |
| L0 | `git diff HEAD --check` 与 `python tasks.py vendor-sync --check` | 退出 0 |

双 rank Gloo 训练从 step 5 的完整包、缺两份 trainer state 的包和仅缺 rank 1 trainer state 的包分别热启动，各完成两步。缺文件但沿用默认模式时两侧均返回 `pp_checkpoint_incomplete`，模式不一致时两侧均返回 `pp_checkpoint_state_mismatch`。本轮使用 `CUDA_VISIBLE_DEVICES=`，CUDA/NCCL 路径待验证。

### 合入前复验

热启动发现同名最终 LoRA 或同一 run identity 的阶段包时，在加载权重前双 rank 拒绝。最终 LoRA 从同一文件系统的临时路径发布，遇到训练期间出现的同名文件时保留已有内容。`pytest -q tests/test_moss_image_pp_trainer_checkpoint.py` 在 CPU/Gloo 上退出 0，13 项通过，含三项输出冲突回归。该组使用 `CUDA_VISIBLE_DEVICES=`。

## 历史 CPU 与浏览器验证

| 命令 | 结果 |
| --- | --- |
| `pytest tests/test_mixed_nf4_preflight_risks.py` | 24 passed |
| `pytest tests/test_web_mask_editor.py` | 18 passed（新增缺省族/族差异投影/可选端点契约） |
| `pytest test_web_{mask_editor,cache_semantics,config_datasets,config_preflight,http_contracts,qwen_image_edit_dataset,static_server}.py` | 201 passed |
| `pytest` PP/续训/预检/精度 13 文件 | 257 passed / 1 环境失败（见下） |
| `pytest tests/test_pp_webui_controls.py` | 27 passed |
| `pytest tests/test_training_resume_actions.py` | 19 passed / 1 环境失败（见下） |
| `pytest tests/test_documentation_integrity.py` | 13 passed |
| `tsc -b --noEmit`（frontend-next） | exit 0 |
| `pytest tests/test_config.py` | 60 passed（含 seed 严格类型/范围） |
| `pytest tests/test_pp_seed_distributed.py` | 2 passed（Gloo 两 rank：同 seed 通过，异 seed 对称 `pp_config_invalid`） |
| `vitest run src/features/mask-editor src/features/dataset-editor/DatasetImageWorkspacePage.test.tsx src/features/training-config` | 252 passed（46 files） |
| `playwright test e2e/mask-workspace.spec.ts` | 17 passed（含 dataset+缺族 fail-closed） |
| `playwright test e2e/dataset-media-root-isolation.spec.ts -g "mask deep link"` | 1 passed |
| `node web/frontend-next/scripts/verify-mask-editor.mjs`（隔离 HTTP fixture + Chrome） | 全链路通过：打开工作台→蒙版→绘制/保存/重载/应用→双标签冲突→移动端→预览/打标→返回 |
| `git diff --check` | exit 0 |
| `tasks.py vendor-sync --check` | `vendor trees fresh` |

## 历史单卡真机 GPU 冒烟（L2-GPU）

设备：`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`（20 GB，空闲卡；未触碰 GPU 0 上的 vLLM/miner）。

| 项 | 结果 |
| --- | --- |
| Krea-2 自包含 NF4 v2 真实权重加载（`krea2_raw_nf4_self_contained.safetensors`） | 6.16 GB 分配、6.38 GB 峰值，加载 22.4 s |
| Krea-2 BF16 前向（B=1，8 text tokens，4 image tokens） | 输出 `(1, 4, 64)` BF16，全部有限 |
| MOSS-Image DiT 真实权重加载（42 层，BF16） | 9.47 GB 分配，加载 359 s |
| MOSS-Image 前向（128×8×8 latent，8 text tokens） | 返回 `Transformer2DModelOutput`，未抛异常（有限性字段未采集） |

## 历史基线对照

- 先前在干净基线运行 `test_training_resume_actions.py::test_resume_from_history_forwards_gpu_whitelist` 时，测试传入的索引 2 超出当时可见的索引 0/1。
- `DatasetWorkspace.test.tsx` 在干净基线有 7 个 5s 超时（同名单）；本次修复后仍为同 7 个，未新增。

## 真机 GPU 待验收

1. 5 族真实权重加载：Krea-2 NF4 与 MOSS-Image 已单卡通过；Anima / Z-Image / Qwen Image 2.1 缺权重。
2. `main-mlp-nf4-v1` 预量化文件在 BF16 eager + full checkpoint 路径的加载与一步训练。
3. 双卡 `WORLD_SIZE=2` 1F1B 新训（三族各一条最小队列）、同 `seed` 精确续训与异 `seed` 拒绝。2026-11-30 的证据来自 CPU Gloo。
4. `network.apply_to` 之后的 compile 路径与前向/反向。
5. 训练预览采样显存生命周期（TE/VAE/DiT 不同时常驻）。
6. fp16 GradScaler 溢出跳步与跨 rank 对称决策。
7. Qwen3-VL 8B ComfyUI 文本编码器实测。

历史 `seed=None` 的 PP 包可使用显式整数 seed 做纯 LoRA 热启动。保留旧优化器状态的离线副本迁移仍待实现。
