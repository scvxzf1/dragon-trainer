# 后端接线通用化规范

新增模型族、训练方法或能力时，先确定谁声明能力、谁执行、谁拒绝无效组合。评审时沿同一条配置检查从输入到产物的每个环节。具体支持范围见[多模型能力总表](../multi_model_support.md)，任务和预检策略见[训练能力说明](../configuration/model-training-capabilities.md)。

## 九条刚性原则

1. **模型族能力只声明一次。** 在 [family_registry.py](../../library/models/family_registry.py) 的 `MODEL_FAMILY_REGISTRY` 注册规范名、别名和能力。拓扑、注意力、编译和量化读取对应的能力描述。静态目录保持可独立导入，禁止为查询能力加载 Torch 或模型权重。
2. **按能力选路径，按表分派实现。** 入口统一规范化族名。共享逻辑读取能力字段，差异可用数据表达时用表。需要不同实现时用 `dispatch_model_family()` 覆盖全部注册族。未知族、多余或缺失的 handler、未开放的操作必须显式报错，禁止回退到默认族。
3. **通用入口只编排生命周期。** 用 [family_plugins.py](../../library/models/family_plugins.py) 的 `get_family_plugin(family, capability=...)` 延迟加载并校验所需接口。默认校验 `cache`、`flow`、`inference`、`preview`。训练入口加载文本编码器或 VAE、独立推理查询默认 LoRA 目标时，均须显式请求 `capability="training"`。新族复用共享循环，禁止复制训练会话或在热点入口逐族追加业务分支。
4. **模型族与训练方法分开扩展。** LoRA 变体通过 [NetworkSpec](../../networks/registry_api.py) 声明选择条件、参数和权重处理。需要训练生命周期钩子的逻辑实现 [MethodAdapter](../../library/training/method_adapter.py)，由 [adapter_resolver.py](../../library/training/adapter_resolver.py) 统一解析。族、任务和方法的交集由能力声明与实际接口共同约束。
5. **预检和运行时使用同一判定。** CLI 与 WebUI 复用 `check_training_compat()`，任务校验归 `task_contracts.py`，流水线准入归 [pp/gate.py](../../library/training/pp/gate.py)。精度解析改写配置后调用 `recheck_compat_after_precision_resolve()`。未验证项只能按已审计策略降级，输入错误和语义冲突必须拒绝。
6. **在族边界校验数据和缓存身份。** 按族约定核对 latent 维数、通道、文本长度和 padding。只在明确的时间轴上做 4D/5D 转换。缓存后缀与 schema 由对应策略决定，显式族标记或 schema 冲突必须拒绝。共享 latent 格式不能推导出文本缓存也可共享。
7. **构造、保存与恢复遵守同一权重契约。** 先 `network.apply_to`、加载可选权重，再编译。保存和加载共用投影拆合规则，校验 `ss_model_family` 与方法元数据。无法静态折叠到 Linear 的方法必须拒绝 merge。离线分析证据不足时保留 `unknown` 或空深度，禁止据此放行训练或推理。
8. **前端按操作投影后端约束。** 在线接口与前端离线快照共用 `model_family_capability_catalog()`，禁止手改 `model-family-snapshot.generated.js` 或另存一份族清单。训练预览和独立推理分别核对各自的采样器契约。条件门禁须保留触发条件，导入的冲突值须允许用户修正，不能暗改草稿或依赖前端替代后端校验。
9. **能力声明必须有正反例和消费端证据。** 验证配置能到达实际执行点、禁用时原路径保持不变、非法组合在预期边界被拒绝。同步检查 schema、CLI、WebUI、帮助、文档及受影响的下游。CPU 契约测试与目标设备端到端验收分别记录。

## 反模式与修正示例

| 反模式 | 可能的后果 | 修正方式 |
| --- | --- | --- |
| `handlers.get(family, handlers["anima"])` | 新族漏接时误用 Anima 的形状和条件 | 通过 `dispatch_model_family(family, operation=..., handlers=handlers)` 检查完整性，未开放的操作显式拒绝 |
| `depth = max(block_ids) + 1` | 只训练部分层的 adapter 被当成浅层模型 | 参照[权重拓扑解析](../../web/services/weight_analysis/topology.py)，用主容器的最大层号校验注册深度，辅助分支分开统计，非法显式深度保留为 `None` |
| `if family == "moss_image": lock_checkpointing()` | 零交换时也无法关闭梯度检查点 | 对齐 [moss_compat.py](../../library/training/moss_compat.py)，仅在 `blocks_to_swap > 0` 时要求开启，导入的关闭值仍可修改 |
| 所有族共用 `["euler", "er_sde", "lcm"]` 作为训练预览选项 | 用户可选到预览执行器拒绝的采样器 | Krea-2、Z-Image 和 Qwen Image 2.1 的训练预览只提供 Euler，回归测试同时检查 Anima 保留原选项 |
| 在训练循环中散布 `if args.use_new_method` | 验证或恢复时漏掉方法状态 | 由方法适配器负责启动、前向或损失钩子，通用循环统一调用，并验证恢复后的行为 |

## 新模型族接入检查表

- [ ] 注册规范名、别名、任务和各操作的支持范围，区分可配置与可运行。对照 [TopologyCapabilitySpec](../../library/models/capability_specs.py) 核对主干容器、默认与合法深度、交换上限，分别确认 `supports_adaptive_swap_capacity`、`supports_auto_swap_ram_preference` 和 `supports_dynamic_auto_swap`。
- [ ] 核对拓扑中的 `supports_energy_eq`、`has_vendored_channel_stats` 和 `energy_eq_requires_target_containers`，确认本族校准来源与目标容器要求。按混合 NF4 文件策略核对 `supports_selective_nf4_policy` 和 `supports_all_linear_nf4`。
- [ ] 对照 [TextCacheSpec](../../library/models/family_registry.py) 核对 `suffix`、`schema`、`hidden_width`、`quantization_variants`、`supports_pe_cache` 与 `supports_uncond_te`，确认缓存命名和审计能识别同一批产物。
- [ ] 注册插件，补齐分派表。核对 `training` 的三个可调用方法 `load_text_encoder()`、`load_vae()`、`default_lora_target_kwargs()`。逐项验证预处理、模型加载、训练、预览与独立推理的可用路径和拒绝路径。
- [ ] 检查缓存写入与重读、文本 padding、单样本维数、跨族缓存和权重拒绝。新增权重签名时测试主干与辅助层同号、稀疏层和越界层。
- [ ] 在 [component_preflight.py](../../web/services/config/component_preflight.py) 补齐 `MODEL_COMPONENT_PREFLIGHT_SPECS`。对照 CLI、WebUI 预检和运行时，检查任务、精度、量化、编译、交换与 PP 的组合。
- [ ] 同步能力目录与[多模型能力总表](../multi_model_support.md)。目录变更后运行 `python scripts/generate_model_family_snapshot.py` 生成快照，再用 `python scripts/generate_model_family_snapshot.py --check` 校验。快照缺失或内容过期时检查失败，回归用例见 `tests/test_u5_r23_model_family_snapshot.py`。
- [ ] 参考 `tests/test_model_family_registry.py`、`tests/test_model_family_fail_closed.py`、`tests/test_adapter_family_isolation.py` 验证契约。对开放路径记录真实设备、最小端到端结果和未验收项。

## 新方法接入检查表

- [ ] 选择网络变体或训练钩子的扩展点，声明选择条件、参数转发、互斥项、适用族与任务。核对配置合并、schema、CLI、WebUI 表单和帮助。
- [ ] 验证构造、可训练参数与优化器分组、前向及损失、验证与预览。检查关闭方法时的基线和启用时的实际梯度。
- [ ] 验证权重保存加载往返、元数据、继续训练与恢复。明确推理和 merge 能力，对不支持的路径补拒绝用例。
- [ ] 参考 `tests/test_network_registry.py` 验证选择优先级、冲突和权重往返。更新[方法索引](../methods/README.md)或[实验索引](../experimental/README.md)。若影响 ComfyUI 节点，运行或注明待运行 `python tasks.py vendor-sync`，禁止手改 `_vendor/`。
