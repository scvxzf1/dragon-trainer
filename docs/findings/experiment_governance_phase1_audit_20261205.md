# 实验知识治理 Phase 1 · 文档审计

状态：审计 / 已落地（实验知识治理 Phase 1）

审计快照 `a724cb6f`，2026-12-05。逐路径盘点 Git 跟踪的 `docs/` 和 `_archive/docs/`。基线共 430 篇 Markdown，含目录页。以下行号均指基线提交。历史数字按原报告或指定附件复核，本轮消耗 GPU 时间为零。

## 盘点范围

| 分区 | 活动文档 | 首 25 行含状态 | 归档文档 | 首 25 行含状态 |
| --- | ---: | ---: | ---: | ---: |
| configuration | 9 | 9/9 | 4 | 4/4 |
| experimental | 33 | 33/33 | 0 | — |
| features | 15 | 15/15 | 5 | 5/5 |
| findings | 190 | 190/190 | 24 | 24/24 |
| guidelines | 7 | 7/7 | 5 | 5/5 |
| methods | 15 | 15/15 | 2 | 2/2 |
| optimizations | 6 | 6/6 | 0 | — |
| proposal | 19 | 19/19 | 43 | 43/43 |
| structure | 14 | 14/14 | 0 | — |
| superpowers | 0 | — | 33 | 33/33 |
| （根） | 6 | 4/6 | 0 | — |

状态覆盖按篇计。`experimental`、`findings`、`proposal` 的活动文档共 242 篇，全部具备状态标注。`docs/` 另有 196 件附件，包括运行日志、JSON、逐步 CSV、分 rank 回执、图像与配套脚本。本次保持其路径和内容。未随 Git 跟踪的运行目录按原作者记载引用。原索引的逐项长摘要可用 `git show a724cb6f:docs/findings/README.md` 查阅。

## 重叠记录如何查阅

| 专题 | 从哪里开始 | 各阶段保留的独有证据 |
| --- | --- | --- |
| MOSS 50HX 跨实现 A/B | [六轴定稿](moss_six_axis_final_20261020.md)、[块交换标度律](moss_block_swap_law_20261021.md) | 早期对比保留两侧配置；512 复测保留卡更换与链路；等预算报告给不同分母；[历史回审](moss_historical_measurements_audit_20261020.md)裁定旧说法 |
| Block Swap | [四族分块载荷](block_swap_family_payload_50hx_20261019.md)、[第 12 轮](block_swap_qwen_image_21_hot_50hx_20261019.md) | 8 月基线、9 月 AUTO 探索、10 月恢复链/水位及各族真机轮次分别保留；INT8 编码地板单列 |
| Krea-2 速度与迁移 | [速度审计](krea2_3080_speed_final.md) | [阶段索引](krea2_3080_speed_stage_summary.md)连到 12 份归档原文，[扩展矩阵](krea2_3080_speed_comparison_extended.md)给冷/热窗口；迁移 stage0–6 是 VAE、文本、DiT、注入、训练、推理、存取七个验收点 |
| Krea-2 NF4 | [探针审计](krea2_nf4_profile_audit_20261112.md)、[真实窗口](krea2_nf4_scaled_cast_20261112.md) | 区分量化存储、内层精度、数据传输、冻结回补和生产采样；回补按层级→单步 velocity→完整 rollout 追溯 |
| Anima 精度与速度 | [严格精度矩阵](anima_native_fp16_acceptance_90hx_20261001.md)、[配对短训](anima_fp16_bf16_ab200_90hx_20261002.md) | VJP 系列分别控制层、cotangent、Q/K/V、head/token；权重静态分析另列。1MP 的 50HX/V100 分卡记录，保留各自链路与功耗状态 |
| Qwen Image 2.1 | [阶段 3 验收](qwen_image_2_1_stage3_acceptance_20260928.md)、[采样三臂](qwen_sampling_kv_abc_90hx_20261002.md) | 分开索引编译、训练、Edit 参考图与独立推理；可区分 prepare 的收益和 K/V 候选的增量 |
| 多卡、PP、数值事务 | [多卡集成验收 §18–19](multigpu_reference_validation_20261107.md)、[PP 续训收尾](pp_seed_closeout_20261124.md) | 分 rank 回执和失败日志留在原专题，库级 tiny、主入口和正式模型分开解释；FP16 事务保留 CPU、单卡和跨 rank 窗口 |
| WebUI | [Next 阶段验收总览](dragon_next_stage_audit_verification_20260924.md) | 旧 Dragon/Classic 界面基线、Next 首版接线、S0–S5 的独立阶段快照，现行使用说明见[功能索引](../features/README.md) |

## 原断言、更正及证据缺口

下表按断言裁定。报告中的本机产物路径用于定位历史来源，本树可复算的附件单独链接。

| 旧记录与基线位置 | 裁定、适用范围 | 更正来源及处置 |
| --- | --- | --- |
| [MOSS 早期 A/B](moss_vs_kohakumoss_trainer_ab_20261019.md) 226–241，换卡解释 11.3386 s/步、FP16 长训风险 | 换卡归因失效。同一 UUID `GPU-bfda6d91` 后续 ×4 复现 11.3443；原轮 256²/BF16 的链路宽度仅能回推，复现轮为 512 档/FP16。A 侧 NaN/Xid 集中在 `GPU-46c7d0db`，硬件机制和长期稳定性待验证 | [回审 §3–4](moss_historical_measurements_audit_20261020.md)，`run-A2/env.json`、旧 `environment.json`、`kernel-error.log`。给旧报告和 baseline10 加注 |
| [恢复链](block_swap_restore_link_limit_50hx_20261019.md) 21–34、47–62，3.14 GB/s 卡级上限 | 保留 pinned 短测表；卡级归因失效。×4/×8 同 UUID，×16 来自另一时段的探针；原 3.14 精确值缺独立回执 | [回审 §5](moss_historical_measurements_audit_20261020.md)，`run-A2/env.json`、`run-A3/env.json`、`h2d.json`；标明 GB/s、GiB/s |
| [MOSS INT8](moss_image_int8_blockswap_diagnosis_20261018.md) 38、46 与[档位矩阵](moss_image_tier_hot_50hx_20261018.md) 54–72 | 1.222× 限 256²/22-token、Gen1×16、swap20 对照；十二行表的配置逐行读取，短字幕三档与 swap20 配对限当时链路。首轮错桶及 0/3 步作废保留 | [回审 §6–8](moss_historical_measurements_audit_20261020.md)，两页加注；旧 preflight 预算查[归档配置](../../_archive/docs/configuration/README.md) |
| [512 复测 §5.1](moss_image_512_ab_remeasure_20261020.md)，[等预算 §6](moss_equal_vram_comparison_20261020.md) | 4.976× 用 8992/2499 MiB；后续近等预算实测 B/A 1.0986×，LoRA 工作量仍不同。B 的 1.5724 GB/s 来自假设，原带宽差方向作废；B 四档回归边际带宽高 11.33%，固定项高 1.2160 s | [标度律 §4](moss_block_swap_law_20261021.md)、[六轴定稿](moss_six_axis_final_20261020.md)。置顶区分测量、拟合与因果 |
| [Block Swap 第 1 轮](block_swap_pipeline_baseline_50hx_20261019.md) 38、50–62；[第 9 轮](block_swap_family_payload_50hx_20261019.md) 39–48 | 等待点耗时可很小，训练仍受搬运量限制。第 12 轮 swap30→14 后 step span 减半。旧 Qwen 60 块是另一 FP8 权重，2.1 BF16 实际 32 块、416 MiB/块。跨相位重复计数不证明同相位冗余 | [第 12 轮 §2–4](block_swap_qwen_image_21_hot_50hx_20261019.md)。保留首轮原表和第 9 轮既有订正 |
| [NF4 消融](krea2_nf4_ablation_findings.md) 67、71–73、91、118、148；扩展矩阵 48；[归档提案](../../_archive/docs/proposal/krea2_nf4_blockswap.md) 284 | 29.454→10.492 GB，降幅 64.38%。[原始 JSONL](krea2_nf4_ablation.jsonl)前五行相邻 loss 回升次数依次 0/2/2/2/2，门槛为末五步均值低于首五步均值。另三行是补充探针。聚合误差一致仅支持所记指标，跨臂逐元素一致未验证 | [探针审计 §1](krea2_nf4_profile_audit_20261112.md)及[采集脚本](../../scripts/krea2/probe_nf4_ablation.py)。活动页与扩展表加注，归档原样 |
| [stage6 原文](../../_archive/docs/findings/krea2_3080_speed_stage6.md) 35、[后续机制报告](krea2_nf4_fp16_grad_underflow_20261108.md) 26 和 45–56 | `[无法判定]` 原参照 dtype。[旧 JSON](krea2_3080_speed_stage6.json)保存 `input_gradient_rel_l2=0.356458`；无 FP32 参考记录或当年探针。新实验的 256² LoRA 梯度 4.58% 使用 FP32 裁判，1024² 的 5.900% 是两档 scaling 自收敛差。两项指标分别引用 | 机制报告 §1、§5；阶段表、扩展矩阵、机制报告文首和索引标注，保留运行契约 |
| [launch 报告](krea2_nf4_fp16_launch_profile_20261110.md) 85–99、142；[生产参照](krea2_nf4_scaled_cast_20261112.md) 122–145 | 84.8% 是 256² 探针时间并集；786 个标量事件缺设备归属，独立小探针的 784 个 CPU 事件不能逐个回填。712.6/2361.2 ms 为 30.18%。生产 reference-v6 的 99.400% 取代 reference-v4 的 99.352%，候选 nsys 挂起。原探针与 reference-v6 的窗口和负载不同 | [CPU/GPU 探针审计](krea2_nf4_profile_audit_20261112.md)含两份 JSON；生产 `reference-v6` 只按报告引用。置顶引用边界 |
| [多卡 v1 契约](../proposal/multigpu_reference_validation_contract.md) §13、[集成验收](multigpu_reference_validation_20261107.md) §13 | 旧 S-d/S-g 四个数字混有取样错位；阈值和逐位要求由 v2 替代。对齐数据后按 C1–C4 验收，保留单桶、窗口、数据顺序条件 | [v2 修订](../proposal/multigpu_reference_validation_contract_amendment_v2.md)、集成验收 §18–19。原契约与报告顶部回链 |
| [Krea 双开](krea2_nf4_fp16_inner_path_20261109.md) 25–31 | 44.8→11.06 s/步 同时变更 swap26→20；同 swap20 行为 35.0→11.06。单变量收益无法从 4.05× 得出 | 保留各臂和配置，在旧页标记比较条件 |
| [ConvRot 的 90HX 验收](convrot_90hx_validation_20261002.md) 起始摘要 | 修复生命周期后 W8A16/swap0 全程峰值由 6.2531 降到 4.7015 GiB；原报告属于修复前环境。新一轮没有重新测完原吞吐矩阵 | [修复复测](convrot_lifecycle_fix_90hx_20261003.md)，原页加回链 |
| [Qwen 阶段 3](qwen_image_2_1_stage3_acceptance_20260928.md) 168–175 与原 Findings 索引 150 | 原索引称性能未验收。报告已完成 12 组共 400 步，收益未达默认采用门槛 | 改正索引摘要，沿用原报告的硬件、显存与工作负载边界 |

## 历史基线与当前使用入口

| 环境和阶段 | 可复用信息 | 当前入口或限制 |
| --- | --- | --- |
| 2026-08-06 RTX 3080/CMP 90HX 块交换 | 保留微基准、完整步时及预取 K≥2 的失败 | [历史基线](blockswap_baseline_20260806.md)；现行参数见[块交换配置](../configuration/auto-block-swap.md) |
| 3080/PG199 冷启动与热稳态 | stage3 的短窗口回本估算遇到 stage5 热漂移；3080 eager swap20 OOM，长期同条件速度比缺失 | [阶段 5](../../_archive/docs/findings/krea2_3080_speed_stage5.md)，按窗口查[扩展矩阵](krea2_3080_speed_comparison_extended.md) |
| Anima 50HX/V100 1MP | 各自 swap0 基线；50HX 的 swap4 遇到外部状态变化且仅 36/50 步 | [50HX 记录](anima_1mp_speed_50hx_20261022.md)、[V100 对照](anima_1mp_speed_v100_20261025.md)，无法分离链路与解锁影响 |
| 7 月 runtime、adapter 和文档清理 | 保留当时的组合拒绝、能力缺口与目录决策 | [模型能力总表](../multi_model_support.md)、[文档总入口](../README.md) |
| 旧 Dragon/Classic、Next 首版 | 旧页面渲染基线、dataset 字段、队列历史、9 月 S0 对应当时源码；归档 215 渲染块限所选 TOML、模型族和预设 | [Next 使用说明](../../web/frontend-next/README.md)、[215 字段快照](../../_archive/docs/configuration/dragon-training-config-215.md) |
| 早期编译与 Hydra 算子 | [编译阶段](../optimizations/for_compile.md)、[早期 Hydra 剖析](../optimizations/hydra_analysis.md)已有历史环境标识 | 现行默认值见[优化配置](../optimization-configs-current.md) |

## 缺失的证据与失败实验的用途

| 来源 | 已有证据 | 尚不能裁定或可避免的重复实验 |
| --- | --- | --- |
| [FP16 事务](fp16_nan_static_equivalence_20261021.md)、[PP 主入口](../experimental/moss_image_pp_trainer_wiring.md) | CPU 契约、CUDA 合成探针、tiny 双卡恢复各有记录 | 前者 H3–H7 在该报告时点待热测；后者全模型长训待验。按路径各自引用 |
| [旧 INT8 对照](int8_training_local_vs_musubi_20261002.md) | 代码和既有长训报告 | 原始 JSON 缺失，无法复算预热/显存单位；跨版本绝对速度无直接对照 |
| [MOSS 档位](moss_image_tier_hot_50hx_20261018.md) | 1024-long 首步 OOM、768-long 两步后 OOM | 容量失败可定位 token 预算；训练质量未测 |
| [Self-Flow](selfflow.md)、[FA4](../optimizations/fa4.md) | 冻结 Anima 的两项必要条件未满足；目标设备 FA4 慢于 FA2 | 保留前置探针与 LSE/padding 依赖，换 backbone/硬件时再评估 |
| [H2D 诊断](krea2_nf4_h2d_bottleneck_findings.md)、[tile 探针](krea2_90hx_nsight_tiles.md) | 当时 PG199 方向 B 理论上界约 2%；90HX 尾 tile 主因被否决 | 保留采样缺陷和 NCU 权限边界，可缩小下一次实验范围 |
| [层级回补](krea2_nf4_correction_pg199.md)→[单步](krea2_nf4_downstream_correction_90hx.md)→[完整 rollout](krea2_nf4_correction_rollout_3080.md) | 局部拟合改善；单步 held-out 改善 24.58%；3 prompts 的完整 12 步未兑现收益 | 固定 rank16 的否定结果界定了单步指标的用途，保留全部三组 |
| [INT8 编码](int8_encoding_floor_50hx_20261019.md) | 已测 per-row 搜索收益 ≤2.01%，NF8 在真实层和高斯行表现分化 | 归一化 MSE、开方后的相对 L2、最终 loss 分开；有限搜索未证明全局上界 |
| [Anima 精度探针](anima_adaptive_precision_diagnostics_90hx_20260930.md)、[严格矩阵](anima_native_fp16_acceptance_90hx_20261001.md) | 分支定位收窄误差来源；12 格有限更新但严格数值门 0/12 通过 | 独立复算通过只验证账目。质量在该轮未测；后续 [200 步配对](anima_fp16_bf16_ab200_90hx_20261002.md)另有单 seed 边界 |
| [Qwen 三臂](qwen_sampling_kv_abc_90hx_20261002.md)、[受限 NF4 编译](qwen_nf4_compile_90hx_20261005.md) | K/V 候选对 B 耗时少 0.165%，两图超过 0.1% 误差门；受限联合策略验证了两个 bucket | 保留前置 prepare 改进的归属；不能推广为普通 NF4 compile 或画质认证 |

## 日常开发试运行

下一次已有开发目的的热测在原专题追加简记或正式报告。顺带记下测试类型、难以取得的字段、因此受限的结论以及填报耗时。维护者用多轮真实记录决定增删哪些字段、是否值得自动采集。本次审计属于历史复核，试运行次数为零。

## 专题归属与完整清单

基线 Findings 含索引自身，共 190 篇。以下清单是固定提交的盘点底稿；日常检索使用[按专题浏览的 Findings 索引](README.md)。

<details><summary>维护与审计（9 篇）</summary>

```text
README.md
documentation_consolidation_20260706.md
plugin_contract_release_audit_20261120.md
project_cleanup_checkpoint_20260705.md
project_cleanup_sustained_goal_20260706.md
test_script_audit_20260809.md
test_suite_audit_20260831.md
uncommitted_audit_closure_20260913.md
uncommitted_remote_review_20260810.md
```

</details>

<details><summary>MOSS 训练与跨实现比较（10 篇）</summary>

```text
moss_block_swap_law_20261021.md
moss_equal_vram_comparison_20261020.md
moss_historical_measurements_audit_20261020.md
moss_image_512_ab_remeasure_20261020.md
moss_image_bf16_baseline10_50hx_20261017.md
moss_image_int8_blockswap_diagnosis_20261018.md
moss_image_tier_hot_50hx_20261018.md
moss_image_token_budget_tiers_20261017.md
moss_six_axis_final_20261020.md
moss_vs_kohakumoss_trainer_ab_20261019.md
```

</details>

<details><summary>Block Swap 与显存（15 篇）</summary>

```text
anima_fp8_blockswap_transfer_report.md
anima_lokr_blockswap_oom_report.md
auto_block_swap_dynamic_20260908.md
auto_block_swap_families_20260909.md
auto_block_swap_hot_20260908.md
block_swap_auto_tuner_50hx_20261019.md
block_swap_family_payload_50hx_20261019.md
block_swap_krea2_hot_50hx_20261019.md
block_swap_pipeline_baseline_50hx_20261019.md
block_swap_qwen_image_21_hot_50hx_20261019.md
block_swap_restore_link_limit_50hx_20261019.md
block_swap_zimage_hot_50hx_20261019.md
blockswap_baseline_20260806.md
int8_encoding_floor_50hx_20261019.md
training_profiling_hot_test_20260629.md
```

</details>

<details><summary>Krea-2 迁移、速度与 NF4（25 篇）</summary>

```text
krea2_3080_speed_comparison_extended.md
krea2_3080_speed_final.md
krea2_3080_speed_stage_summary.md
krea2_90hx_nsight_tiles.md
krea2_adapter_variants_170hx_300step_20260904.md
krea2_native_fp16_smoke_90hx_20261002.md
krea2_nf4_ablation_findings.md
krea2_nf4_adapter_repair_20260905.md
krea2_nf4_correction_pg199.md
krea2_nf4_correction_rollout_3080.md
krea2_nf4_downstream_correction_90hx.md
krea2_nf4_fp16_grad_underflow_20261108.md
krea2_nf4_fp16_inner_path_20261109.md
krea2_nf4_fp16_launch_profile_20261110.md
krea2_nf4_h2d_bottleneck_findings.md
krea2_nf4_profile_audit_20261112.md
krea2_nf4_scaled_cast_20261112.md
krea2_nf4_self_contained.md
krea2_raw_migration_stage0_findings.md
krea2_raw_migration_stage1_findings.md
krea2_raw_migration_stage2_findings.md
krea2_raw_migration_stage3_findings.md
krea2_raw_migration_stage4_findings.md
krea2_raw_migration_stage5_findings.md
krea2_raw_migration_stage6_findings.md
```

</details>

<details><summary>Anima 速度、精度与权重（35 篇）</summary>

```text
anima_1mp_speed_50hx_20261022.md
anima_1mp_speed_v100_20261025.md
anima_adaptive_precision_90hx_20260930.md
anima_adaptive_precision_diagnostics_90hx_20260930.md
anima_attention_split_90hx_20261001.md
anima_backward_counterfactual_90hx_20260930.md
anima_block14_vjp_90hx_20260930.md
anima_block17_paths_90hx_20261001.md
anima_block_boundaries_90hx_20260930.md
anima_committed_oom_preview_delivery_20261004.md
anima_fp16_bf16_ab200_90hx_20261002.md
anima_int8_base_linear_audit.md
anima_k_activation_distribution_90hx_20261001.md
anima_k_distribution_90hx_20261001.md
anima_k_interpolation_90hx_20261001.md
anima_k_local_90hx_20261001.md
anima_legacy_fp16_comparison_90hx_20261001.md
anima_local_vjp_90hx_20260930.md
anima_mixed_nf4_autocast_90hx_20261003.md
anima_mixed_nf4_swap_memory_90hx_20261002.md
anima_mlp_path_90hx_20260930.md
anima_native_fp16_acceptance_90hx_20261001.md
anima_native_fp16_product_entry_90hx_20261002.md
anima_native_fp16_startup_oom_static_20261002.md
anima_perband_dynamic_seq_20260830.md
anima_precision_delivery_batch1_90hx_20261001.md
anima_precision_delivery_batch2_90hx_20261001.md
anima_qknorm_90hx_20261001.md
anima_qkv_matrix_90hx_20261001.md
anima_upstream_vjp_90hx_20260930.md
anima_weight_analysis_20261001/README.md
anima_weight_analysis_20261001/character/report.md
anima_weight_analysis_20261001/style/report.md
anima_weight_analysis_20261001/summary.md
lokr_anima_shaojianV1_run_report.md
```

</details>

<details><summary>Qwen Image 2.1（13 篇）</summary>

```text
qwen_edit_1024_dual_sampling_90hx_20261003.md
qwen_edit_hot_training_20260928.md
qwen_edit_sampling_hot_20260928.md
qwen_image_2_1_90hx_hot_test_20260926.md
qwen_image_2_1_adapter_variants_90hx_20260929.md
qwen_image_2_1_flash_90hx_20260927.md
qwen_image_2_1_int8_swap_90hx_20260927.md
qwen_image_2_1_stage3_acceptance_20260928.md
qwen_nf4_compile_90hx_20261005.md
qwen_nf4_edit_eager_20261005.md
qwen_sampling_kv_abc_90hx_20261002.md
qwen_sampling_prepare_ab_90hx_20261002.md
qwen_standalone_inference_20261005.md
```

</details>

<details><summary>模型族与运行时（16 篇）</summary>

```text
adapter_registry_capabilities_audit_20260704.md
adaptive_oom_bounds_math_20260930.md
adaptive_precision_oom_static_proof_20260924.md
adaptive_runtime_20260921.md
adaptive_training_20260922.md
backend_multi_model_audit_20260810.md
cache_identity_hot_50hx_20261018.md
compat_unverified_audit_20261109.md
compat_unverified_policy_20261109.md
model_families_fp16_audit_20261109.md
preprocess_auto_batch_20260906.md
public_oom_fallback_survey_20261004.md
runtime_support_matrix_20260704.md
sampling_batch_lifecycle_20261002.md
v100_flash_attention_support.md
z_image_170hx_100step_20260905.md
```

</details>

<details><summary>多卡与 FP16 事务（17 篇）</summary>

```text
anima_dual_gpu_parallel_probe_20260904.md
anima_pp_microbatch_scan_20261109.md
fp16_nan_cross_project_comparison_20261107.md
fp16_nan_static_equivalence_20261021.md
fp16_transaction_implementation_20261107.md
krea2_pp_vram_gap_20261116.md
krea2_pp_webui_acceptance_20261117.md
lulynx_multigpu_comparison_20261107.md
moss_pp_trainer_wiring_review_20261114.md
moss_pp_trainer_wiring_validation_20261114.md
moss_pp_v0_validation_20261112.md
multigpu_reference_validation_20261107.md
multigpu_trainers_ddp_tp_pp_survey_20261004.md
multigpu_v100_nvlink_baseline_20261107.md
nsys_ncu_pytorch_cupti_20261109.md
pp-runtime-evidence-20261120.md
pp_seed_closeout_20261124.md
```

</details>

<details><summary>量化、方法与数据存储（18 篇）</summary>

```text
asymflow_parameterization.md
channel_stats_content_independence.md
convrot_90hx_validation_20261002.md
convrot_lifecycle_fix_90hx_20261003.md
convrot_longrun_bf16_w8a8_w8a16_20260727.md
diffusion_mixed_quant_post_training_survey_20261002.md
gsq_rco_quant_research_20261026.md
image_compression_bandwidth_audit_20261102.md
image_compression_bench_data_20261102.md
image_storage_pipeline_recommendation_20261102.md
int8_training_local_vs_musubi_20261002.md
l2p_pixel_transfer.md
loha_hot_test_20260725.md
lokr_fused_backward_stage1_20260902.md
lycoris_4_fused_kernel_audit_20260902.md
mod_guidance_quality_tag_axis.md
public_amp_fp16_training_survey_20261002.md
selfflow.md
```

</details>

<details><summary>WebUI 与 Dragon Next（26 篇）</summary>

```text
captioning_uiux_external_review_20260829.md
captioning_uiux_iteration_20260829.md
dragon_classic_feature_parity_audit_20260815.md
dragon_dataset_subset_field_audit_20260815.md
dragon_frontend_performance_20260826.md
dragon_frontend_uiux_review_20260829.md
dragon_next_audit_20260819.md
dragon_next_s0_baseline_20260924.md
dragon_next_s1_shell_audit_20260925.md
dragon_next_s2_isolation_20260925.md
dragon_next_s3_queue_monitor_history_20260925.md
dragon_next_s4_image_mask_caption_20260925.md
dragon_next_s5_release_candidate_20260925.md
dragon_next_stage1_queue_monitor_history_20260819.md
dragon_next_stage_audit_verification_20260924.md
dragon_responsive_hardcoding_audit_20260824.md
dragon_ui_pr1_integration_20260814.md
tagging-port-spec.md
training_history_detail_performance.md
ui_scale_independent_settings.md
webui_backend_audit_20260815.md
webui_dataset_cross_group_drag_fix_20260727.md
webui_frontend_audit_20260913.md
webui_frontend_p0_p2_fix_20260726.md
webui_frontend_visual_audit_20260530.md
webui_god_files_refactor_20260607.md
```

</details>

<details><summary>历史审计与附件（6 篇）</summary>

```text
agent_audit_20260622/00_INDEX.md
agent_audit_20260622/01_architecture_map.md
agent_audit_20260622/02_invariants_risk_audit.md
agent_audit_20260622/03_test_coverage_map.md
agent_audit_20260622/04_webui_maintenance_ux_audit.md
agent_audit_20260622/05_config_method_matrix.md
```

</details>

其余活动与归档文档按原分区归位。`structure` 清单同时标识本轮保留原文的 14 篇数学、架构文档。

<details><summary>_archive/docs · configuration（4 篇）</summary>

```text
configuration/README.md
configuration/dragon-training-config-215.md
configuration/implementation-report.md
configuration/moss-image-training-preflight.md
```

</details>

<details><summary>_archive/docs · features（5 篇）</summary>

```text
features/README.md
features/dragon-next-implementation.md
features/dragon-next-uiux-progress.md
features/dragon-ui-functional-map.md
features/dragon-ui.md
```

</details>

<details><summary>_archive/docs · findings（24 篇）</summary>

```text
findings/README.md
findings/anima_balanced_16g_blockswap_ablation_plan.md
findings/anima_fp8_blockswap_transfer_ablation_plan.md
findings/anima_lokr_16g_next_goal.md
findings/dcw-bias-findings-202605.md
findings/fasterdit_signal_densification_plan.md
findings/krea2_3080_speed_stage1.md
findings/krea2_3080_speed_stage10.md
findings/krea2_3080_speed_stage11.md
findings/krea2_3080_speed_stage12.md
findings/krea2_3080_speed_stage2.md
findings/krea2_3080_speed_stage3.md
findings/krea2_3080_speed_stage4.md
findings/krea2_3080_speed_stage5.md
findings/krea2_3080_speed_stage6.md
findings/krea2_3080_speed_stage7.md
findings/krea2_3080_speed_stage8.md
findings/krea2_3080_speed_stage9.md
findings/project_cleanup_long_running_goal_20260705.md
findings/project_cleanup_next_stage_goal_20260705.md
findings/project_cleanup_sustained_goal_20260705.md
findings/smc-cfg-analysis-and-proposal-202605.md
findings/vr-loss-headroom/README.md
findings/vr-loss-headroom/proposal.md
```

</details>

<details><summary>_archive/docs · guidelines（5 篇）</summary>

```text
guidelines/README.md
guidelines/guidebook.md
guidelines/ガイドブック.md
guidelines/指南书.md
guidelines/가이드북.md
```

</details>

<details><summary>_archive/docs · methods（2 篇）</summary>

```text
methods/README.md
methods/invert.md
```

</details>

<details><summary>_archive/docs · proposal（43 篇）</summary>

```text
proposal/README.md
proposal/adaptive_precision_delivery_reset_20261001.md
proposal/anima-app-deglobalization.md
proposal/anima-app-legacy-bridge-cleanup.md
proposal/anima-app-runtime-migration.md
proposal/anima_pp_trainer_wiring.md
proposal/compile_safety_patches_analysis.md
proposal/configs_external_data_root_plan_2026-06-24.md
proposal/configs_external_task_completed_2026-07.md
proposal/convrot_90hx_development_validation_plan_20261002.md
proposal/convrot_w8a_training_plan.md
proposal/dev_push_audit_plan_20260927.md
proposal/dpdmd.md
proposal/dragon_config_progressive_disclosure.md
proposal/dragon_frontend_rebuild_plan.md
proposal/krea2_nf4_blockswap.md
proposal/krea2_nf4_fp16_release_gates.md
proposal/krea2_pipeline_parallel.md
proposal/krea2_raw_gradient_checkpointing.md
proposal/krea2_raw_migration.md
proposal/krea2_raw_migration_notes.md
proposal/legacy_ui_retirement_plan.md
proposal/lora-network-decomposition.md
proposal/moss_image_pipeline_parallel_v0.md
proposal/moss_image_pp_trainer_wiring.md
proposal/multi_gpu_training_plan.md
proposal/optimization-roadmap.md
proposal/qwen_image_2_1_training_block_stage3_20260927.md
proposal/separation_plan.md
proposal/soft_tokens_contrastive.md
proposal/soft_tokens_softrank.md
proposal/turbo_anima_dmd_lora.md
proposal/upstream_core_merge_plan_2026-07-02.md
proposal/upstream_high_value_merge_roadmap_2026-06-24.md
proposal/upstream_merge_completion_report_2026-06-24.md
proposal/upstream_merge_completion_report_2026-06-24_audit.md
proposal/upstream_merge_completion_report_fixes_summary.md
proposal/upstream_preprocess_robustness_analysis.md
proposal/webui-instrument-panel-reskin/README.md
proposal/webui-instrument-panel-reskin/plans/2026-07-12-webui-instrument-panel-reskin-final-review.md
proposal/webui-instrument-panel-reskin/plans/2026-07-12-webui-instrument-panel-reskin-iteration-log.md
proposal/webui-instrument-panel-reskin/plans/2026-07-12-webui-instrument-panel-reskin.md
proposal/webui-instrument-panel-reskin/specs/2026-07-12-webui-instrument-panel-reskin-design.md
```

</details>

<details><summary>_archive/docs · superpowers（33 篇）</summary>

```text
superpowers/README.md
superpowers/plans/2026-07-11-backend-config-optimization.md
superpowers/plans/2026-07-11-backend-next-optimization.md
superpowers/plans/2026-07-11-backend-residual-optimization.md
superpowers/plans/2026-07-11-backend-round-c-product-decisions.md
superpowers/plans/2026-07-11-dataset-page-stage-schedule-ia.md
superpowers/plans/2026-07-11-frontend-config-optimization.md
superpowers/plans/2026-07-11-fullstack-auto-iteration-log.md
superpowers/plans/2026-07-11-networks-cycle-break.md
superpowers/plans/2026-07-11-preprocess-cache-reuse.md
superpowers/plans/2026-07-11-web-frontend-boulder-audit.md
superpowers/plans/2026-07-12-fp16-training-parity.md
superpowers/plans/2026-07-12-webui-design-system-console-upgrade-iteration-log.md
superpowers/plans/2026-07-12-webui-design-system-console-upgrade.md
superpowers/plans/2026-07-27-history-manager-extra-filters.md
superpowers/plans/2026-08-15-dragon-single-frontend-rebuild.md
superpowers/plans/2026-09-13-webui-backend-audit-followup.md
superpowers/specs/2026-07-11-backend-config-optimization-design.md
superpowers/specs/2026-07-11-backend-next-optimization-design.md
superpowers/specs/2026-07-11-backend-residual-optimization-design.md
superpowers/specs/2026-07-11-backend-round-c-product-decisions-design.md
superpowers/specs/2026-07-11-dataset-page-stage-schedule-ia-design.md
superpowers/specs/2026-07-11-five-round-auto-iteration-protocol.md
superpowers/specs/2026-07-11-frontend-config-optimization-design.md
superpowers/specs/2026-07-11-preprocess-cache-reuse-design.md
superpowers/specs/2026-07-11-web-frontend-boulder-audit-design.md
superpowers/specs/2026-07-12-fp16-training-parity-design.md
superpowers/specs/2026-07-12-webui-design-system-console-upgrade-design.md
superpowers/specs/2026-07-27-history-manager-extra-filters-design.md
superpowers/specs/2026-08-15-dragon-dataset-editor-rebuild-spec.md
superpowers/specs/2026-08-15-dragon-feature-parity-matrix.md
superpowers/specs/2026-08-15-dragon-frontend-architecture-adr.md
superpowers/specs/2026-08-15-dragon-single-frontend-rebuild-spec.md
```

</details>

<details><summary>docs · configuration（9 篇）</summary>

```text
configuration/README.md
configuration/auto-block-swap.md
configuration/dataset-cache-semantics.md
configuration/external-configs.md
configuration/model-training-capabilities.md
configuration/moss-image.md
configuration/preprocess-auto-batch.md
configuration/qwen-edit-low-memory-preprocess.md
configuration/sample-preview-memory.md
```

</details>

<details><summary>docs · experimental（33 篇）</summary>

```text
experimental/README.md
experimental/adapter-qkv-fuse-compat.md
experimental/adaptive-runtime.md
experimental/adaptive-training-recovery.md
experimental/anima-mixed-nf4.md
experimental/anima-native-fp16-acceptance.md
experimental/anima-native-fp16.md
experimental/anima_pipeline_parallel_v0.md
experimental/anima_pp_trainer_wiring.md
experimental/anima_tagger.md
experimental/byg.md
experimental/chimera-hydra.md
experimental/convrot_int8_training.md
experimental/directedit_editing_v3.md
experimental/distributed-training-card.md
experimental/dpdmd.md
experimental/easycontrol.md
experimental/fera.md
experimental/ip-adapter.md
experimental/krea2-native-fp16.md
experimental/moss_image_pipeline_parallel_v0.md
experimental/moss_image_pp_trainer_wiring.md
experimental/multi-family-mixed-nf4.md
experimental/nm-w4a16.md
experimental/p5-contract-remediation.md
experimental/pipeline_parallel_v0_prerequisites.md
experimental/postfix.md
experimental/qwen-nf4-compile.md
experimental/qwen_image_2_1_fused_projections.md
experimental/soft_tokens.md
experimental/spd.md
experimental/vera_ablation.md
experimental/vr_loss.md
```

</details>

<details><summary>docs · features（15 篇）</summary>

```text
features/README.md
features/config-workbench.md
features/data-management.md
features/dataset-editor.md
features/frontend-health-scorecard.md
features/global-model-configs.md
features/global-settings.md
features/history-collections.md
features/history-logs.md
features/manual-mask-editor.md
features/preprocess-cache-reuse.md
features/preview.md
features/tagging-workbench.md
features/training-queue.md
features/ui-scale.md
```

</details>

<details><summary>docs · guidelines（7 篇）</summary>

```text
guidelines/README.md
guidelines/authorization_tiers.md
guidelines/difference_between_comfy.md
guidelines/git-sync-policy.md
guidelines/inference.md
guidelines/linux-deployment.zh.md
guidelines/training.md
```

</details>

<details><summary>docs · methods（15 篇）</summary>

```text
methods/README.md
methods/adaln.md
methods/channel_scaling.md
methods/cns.md
methods/dcw.md
methods/dora.md
methods/hydra-lora.md
methods/loha.md
methods/lokr.md
methods/mod-guidance.md
methods/psoft-integrated-ortholora.md
methods/reft.md
methods/smc_cfg.md
methods/spectrum.md
methods/timestep_mask.md
```

</details>

<details><summary>docs · optimizations（6 篇）</summary>

```text
optimizations/README.md
optimizations/adamw_fused.md
optimizations/fa4.md
optimizations/for_compile.md
optimizations/hydra_analysis.md
optimizations/training_profiling.md
```

</details>

<details><summary>docs · proposal（19 篇）</summary>

```text
proposal/README.md
proposal/adapter-aware-checkpoint.md
proposal/adaptive_training_roadmap.md
proposal/auto_vram_v1.md
proposal/block_swap_macro_pipeline_plan.md
proposal/convrot_90hx_followup_development_plan_20261002.md
proposal/convrot_w8a_optimization_roadmap.md
proposal/dcgen_anima_f32c32.md
proposal/dragon_next_training_config_plan.md
proposal/krea2_nf4_fp16_layer_scaling.md
proposal/multigpu_reference_validation_contract.md
proposal/multigpu_reference_validation_contract_amendment_v2.md
proposal/personalization-region-curriculum.md
proposal/postfix_residual_for_directedit.md
proposal/postfix_residual_per_image_inversion.md
proposal/prior_preservation_from_synth_pool.md
proposal/qwen_image_2_1_90hx_optimization_20260927.md
proposal/soft_tokens_agsm.md
proposal/training_help_refactor_plan_20261005.md
```

</details>

<details><summary>docs · structure（14 篇）</summary>

```text
structure/README.md
structure/adaptive-precision-numerics.md
structure/anima-optimizations.md
structure/anima.md
structure/chimera-hydra.md
structure/dpdmd.md
structure/hydralora.md
structure/lora.md
structure/modulation.md
structure/nm-w4a16.md
structure/ortholora.md
structure/reft.md
structure/spectrum.md
structure/timestep-mask.md
```

</details>

<details><summary>docs · （根）（6 篇）</summary>

```text
README.md
archive-index.md
contribution-priorities.md
multi_model_support.md
optimization-configs-current.md
project-lineage.md
```

</details>
