# Findings 索引

状态：索引

按问题查专题，各表的粗体行是建议先读的报告。状态描述该记录的用途，具体断言以报告的版本、环境和勘误为准。新增热测与复核流程见 [GPU 实验 Skill](../../.agents/skills/gpu-experiment/SKILL.md)。

海光 BW3000（`gfx936`）五模型族 Pareto、Wave 3 理论拟合与千步真卡实验结论集中归口于 [海光 BW3000 专项引导](../hygon_bw/README.md)。

## 维护与审计

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[five_family_hidden_defaults_audit_20261227.md](five_family_hidden_defaults_audit_20261227.md)** | 静态审计报告 | 五模型族隐藏默认、静默覆盖与 CLI/TOML/WebUI 三端漂移盘点（10 项：8 P1 / 2 P2）。 |
| **[jetfire_dual_arch_sm75_sm86_campaign_20261231.md](jetfire_dual_arch_sm75_sm86_campaign_20261231.md)** | 双卡真机验收完成 | TU102 (SM75) 与 GA102 (SM86) Wave 1–7 迭代总报告：T10 68.86 TOPS 与 U3 LoRA 1.66×、SM86 magic-bias/O1 证伪与 BM64 157.83 TOPS、dX 转置缓存双卡 1.31×/1.36×、五族闭环与自适应退化。 |
| **[sm86_composable_int8_report_20270101.md](sm86_composable_int8_report_20270101.md)** | 已完成（隔离实测） | SM86（RTX 3080 Ti 20 GiB）可组合 INT8 反证实验：纯 Triton 3.7.0 `triton_rowwise` + producer/LoRA 融合击穿 K32 CUDA 基准，含 200 步多分辨率收敛与 H32/SR 精度对比。 |
| **[sm75_composable_int8_report_20270101.md](sm75_composable_int8_report_20270101.md)** | 已完成（隔离实测） | SM75（Tesla T10）可组合 INT8 与最小原生补充：`cuBLASLt` INT8 + 2D Triton FP16 LoRA epilogue 在 MOSS 42L 与 Anima 28L 击败 `sm75_t` K32 CUDA，并量化 `sm75_fa2` 为唯一不可替代最小原生核。 |
| [sm86_composable_int8_plan_20270101.md](sm86_composable_int8_plan_20270101.md) | 阶段方案 | SM86 可组合 INT8 反证实验方案：五项反证审查清单、事前锁定的实验矩阵与验收门槛。 |
| **[jetfire_mlp_lora_audit_20261227.md](jetfire_mlp_lora_audit_20261227.md)** | CPU 验证通过 | 五族 `attn_mlp` 下 Jetfire/FP8/fused_nonlinear LoRA 保留审计；MOSS R3 252 模块组合无 bug。 |
| **[lora_merge_comfy_5fam_audit_20261227.md](lora_merge_comfy_5fam_audit_20261227.md)** | 静态审计报告 | 五族 `attn_mlp`/`all` 持久化、ComfyUI AdaLN 往返与旧 168 模块兼容核查（记录 `merge_to_dit.py` 仍 Anima-only）。 |
| **[compat_pp_preset_audit_20261227.md](compat_pp_preset_audit_20261227.md)** | 静态审计报告 | 兼容矩阵与 PP stage 归属对 `lora_target_preset` 审计（记录 Z-Image `train_adaln` 静默无效与 Krea-2 PP geometry 缺口）。 |
| **[cpu_static_hardening_r36_r49_20261226.md](cpu_static_hardening_r36_r49_20261226.md)** | 单卡功能收口，基准与双卡待验 | R36–R63 静态、CPU 与单卡验收总账，含 8 个模块接线状态、Batch 19 全仓回归、R50–R63 修复、MOSS 内层块编译与五族解锁真权重冒烟及待验缺口。 |
| **[experiment_governance_phase1_audit_20261205.md](experiment_governance_phase1_audit_20261205.md)** | 盘点快照 | 430 篇文档快照、专题归属、失效断言、更正来源和证据缺口。 |
| [documentation_consolidation_20260706.md](documentation_consolidation_20260706.md) | 阶段快照 | 2026-07-06 文档库合并整理报告 |
| [plugin_contract_release_audit_20261120.md](plugin_contract_release_audit_20261120.md) | 阶段快照 | 按阻断项查集成、复审与发布证据。 |
| [project_cleanup_checkpoint_20260705.md](project_cleanup_checkpoint_20260705.md) | 阶段快照 | 项目清理检查点 |
| [project_cleanup_sustained_goal_20260706.md](project_cleanup_sustained_goal_20260706.md) | 阶段快照 | 持续清理目标最新记录 |
| [test_script_audit_20260809.md](test_script_audit_20260809.md) | 阶段快照 | 2026-08-09 测试脚本审计、精简结果与 probe 保护边界 |
| [test_suite_audit_20260831.md](test_suite_audit_20260831.md) | 阶段快照 | 2026-08-31 测试集规模、分层、重复、source-probe 与默认门禁审计 |
| [uncommitted_audit_closure_20260913.md](uncommitted_audit_closure_20260913.md) | 阶段快照 | 未提交更新审计修正、本地提交序列、验证证据与未关闭风险 |
| [uncommitted_remote_review_20260810.md](uncommitted_remote_review_20260810.md) | 阶段快照 | 2026-08-10 未提交改动与远端同步审计 |

## MOSS 训练与跨实现比较

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[moss_ga102_triton_fusion_ab_20261210.md](moss_ga102_triton_fusion_ab_20261210.md)** | 实验原型 A/B | GA102 20GB `1024×1024` / `bs=2` / BF16 下 `situ_glu` + `rms_norm_mod` Triton 融合 A-B-A 实测（稳态 `7.16→5.60 s/step`，−22%，alloc 降 `1.53 GiB`）。 |
| **[moss_ga102_1024_bf16_bs2_20261210.md](moss_ga102_1024_bf16_bs2_20261210.md)** | 实测快照 | GA102 20GB / `1024×1024` / BF16 / `dim=32` / `bs=2` / `swap=0` 50 步热测（`7.144 s/step`，alloc `14.52 GiB`）。 |
| **[moss_six_axis_final_20261020.md](moss_six_axis_final_20261020.md)** | 专题入口 | CMP 50HX / 512 档六轴定稿；逐轴给出计数器、比较口径和未测边界。 |
| **[moss_historical_measurements_audit_20261020.md](moss_historical_measurements_audit_20261020.md)** | 含勘误指针 | H1–H8 回审，两条旧归因推翻、五条需限定、一条保留。 |
| **[moss_block_swap_law_20261021.md](moss_block_swap_law_20261021.md)** | 专题入口 | 分块载荷及四档回归；纠正 B 的带宽假设和同字节固定开销归因。 |
| [moss_equal_vram_comparison_20261020.md](moss_equal_vram_comparison_20261020.md) | 含勘误指针 | 近等预算实测 B/A 为 1.0986×，工作量仍不同。带宽拟合看标度律。 |
| [moss_image_512_ab_remeasure_20261020.md](moss_image_512_ab_remeasure_20261020.md) | 含勘误指针 | 区分两张物理卡、链路和显存预算；4.976× 为不同预算的端到端对照。 |
| [moss_image_bf16_baseline10_50hx_20261017.md](moss_image_bf16_baseline10_50hx_20261017.md) | 历史基线 | 实际 BF16，10 次有效更新；后九步平均 11.3386 s，原链路宽度为回推。 |
| [moss_image_int8_blockswap_diagnosis_20261018.md](moss_image_int8_blockswap_diagnosis_20261018.md) | 历史基线 | 256² / 22-token / ×16 / swap20 的 INT8 编码对照，1.222× 限该配置。 |
| [moss_image_tier_hot_50hx_20261018.md](moss_image_tier_hot_50hx_20261018.md) | 历史基线 | Gen1×16 档位/长度矩阵，按行读取 swap；含错桶首轮、OOM 和有效重跑。 |
| [moss_image_token_budget_tiers_20261017.md](moss_image_token_budget_tiers_20261017.md) | 阶段快照 | 分辨率、文本上限、真实 bucket 与成本模型，系数限当时链路。 |
| [moss_vs_kohakumoss_trainer_ab_20261019.md](moss_vs_kohakumoss_trainer_ab_20261019.md) | 含勘误指针 | 旧跨训练器对照。换卡归因已推翻，A 侧 NaN 限异常卡现场。 |

## Block Swap 与显存

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[block_swap_qwen_image_21_hot_50hx_20261019.md](block_swap_qwen_image_21_hot_50hx_20261019.md)** | 专题入口 | 第 12 轮 Qwen 实卡字节核对、swap30→14 及暴露等待的归因订正。 |
| **[block_swap_family_payload_50hx_20261019.md](block_swap_family_payload_50hx_20261019.md)** | 含勘误指针 | 第 9 轮各族分块载荷；Qwen 旧 60 块条目已更正为 32 块 BF16。 |
| [anima_fp8_blockswap_transfer_report.md](anima_fp8_blockswap_transfer_report.md) | 阶段快照 | FP8 block swap transfer 最终报告 |
| [anima_lokr_blockswap_oom_report.md](anima_lokr_blockswap_oom_report.md) | 阶段快照 | LoKr 16G block swap OOM 报告 |
| [auto_block_swap_dynamic_20260908.md](auto_block_swap_dynamic_20260908.md) | 阶段快照 | 运行时显存压力退避、释放后再探索、A/B/A 决策、NF4 存储复用和策略消融。 |
| [auto_block_swap_families_20260909.md](auto_block_swap_families_20260909.md) | 阶段快照 | Anima 真实 startup AUTO 通过；Z-Image 因系统换页保护拒绝。 |
| [auto_block_swap_hot_20260908.md](auto_block_swap_hot_20260908.md) | 阶段快照 | Krea-2 真实缓存、显存竞争、OOM 回退、安全余量和速度排序的时变边界。 |
| [block_swap_auto_tuner_50hx_20261019.md](block_swap_auto_tuner_50hx_20261019.md) | 阶段快照 | `--block_swap_auto` 在第一个优化器步后按空闲显存晋升常驻块。 |
| [block_swap_krea2_hot_50hx_20261019.md](block_swap_krea2_hot_50hx_20261019.md) | 阶段快照 | 第二个模型族的真机验收。 |
| [block_swap_pipeline_baseline_50hx_20261019.md](block_swap_pipeline_baseline_50hx_20261019.md) | 含勘误指针 | 第 1 轮 swap=0/12，分析同相位重复恢复；小 exposed_wait 仍可能受搬运限制。 |
| [block_swap_restore_link_limit_50hx_20261019.md](block_swap_restore_link_limit_50hx_20261019.md) | 含勘误指针 | 第 2 轮 pinned 微基准与 slab/foreach 对照；3.14 GB/s 限当时链路。 |
| [block_swap_zimage_hot_50hx_20261019.md](block_swap_zimage_hot_50hx_20261019.md) | 阶段快照 | 给探针加 `--family` 族预设（各族 TE 缓存入口、缓存后缀、运行时键。 |
| [blockswap_baseline_20260806.md](blockswap_baseline_20260806.md) | 历史基线 | 8 月 RTX 3080/CMP 90HX 测量，保留预取 K≥2 失败。 |
| [int8_encoding_floor_50hx_20261019.md](int8_encoding_floor_50hx_20261019.md) | 否定结果（保留） | 分开行级 MSE、相对 L2 与训练 loss，保留编码地板和高斯行反例。 |
| [anima_checkpoint_activation_quant_20261210.md](anima_checkpoint_activation_quant_20261210.md) | 否定结果（保留） | Anima 整块检查点边界 INT8/INT4 对称分组量化 GA102 4200-token 热测否定结果与 Krea-2 容量 ROI 止损评估；原型封存于 `codex/agoq-ckpt-act-quant` 分支。 |
| [training_profiling_hot_test_20260629.md](training_profiling_hot_test_20260629.md) | 阶段快照 | 训练 profiling 热测记录 |

## Krea-2 迁移、速度与 NF4

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[krea2_3080_speed_final.md](krea2_3080_speed_final.md)** | 历史基线 | RTX 3080/PG199 的最终速度审计、瓶颈与否决路径。 |
| **[krea2_nf4_profile_audit_20261112.md](krea2_nf4_profile_audit_20261112.md)** | 含勘误指针 | 核对旧采样边界与有效配置，独立 CPU/CUDA 标量探针，不合并两轮计数。 |
| **[krea2_nf4_scaled_cast_20261112.md](krea2_nf4_scaled_cast_20261112.md)** | 含勘误指针 | reference-v6 单步忙时 99.400%；候选 nsys 挂起，另有无 profiler 的 ABBA 与影子校验。 |
| [krea2_3080_speed_comparison_extended.md](krea2_3080_speed_comparison_extended.md) | 含勘误指针 | 逐档读数。PG199 NF4 峰值降 64.38%；冷/热窗口与 stage6 未知参照各自标注。 |
| [krea2_3080_speed_stage_summary.md](krea2_3080_speed_stage_summary.md) | 历史基线 | 12 轮归档入口与阶段决策；stage3 冷短窗由 stage5 热漂移限定。 |
| [krea2_90hx_nsight_tiles.md](krea2_90hx_nsight_tiles.md) | 否定结果（保留） | Krea-2 CMP 90HX Nsight tile/cache 验证：尾 tile 主因 REJECT、CUTLASS/cuDNN/FA2 实际 tile、NCU 权限边界 |
| [krea2_adapter_variants_170hx_300step_20260904.md](krea2_adapter_variants_170hx_300step_20260904.md) | 阶段快照 | Krea-2 在 CMP 170HX 上的 adapter 变体 smoke 与部分 300-step 训练：Flash/checkpoint/swap/compile/fused 组合、显存、loss、checkpoint 身份和固定 prompt 预览对比 |
| [krea2_native_fp16_smoke_90hx_20261002.md](krea2_native_fp16_smoke_90hx_20261002.md) | 阶段快照 | 官方非量化 plain-LoRA 配置，BF16/FP16 各 3 次有效更新、零跳步、588 个初始 LoRA hash 匹配并保存 state；非质量或长期稳定性认证。 |
| [krea2_nf4_ablation_findings.md](krea2_nf4_ablation_findings.md) | 含勘误指针 | PG199 30 步五格：峰值 29.454→10.492 GB，降 64.38%；loss 按首末五步均值验收。 |
| **[krea2_aqlora_mixed_nf4_ga102_20261207.md](krea2_aqlora_mixed_nf4_ga102_20261207.md)** | 含补测快照 | Krea-2 13B `aqlora-nf4-v1` 25 步热测与 Dr.Relax 400 步生成对照：`scope=main-blocks` 在 11.9 GiB 峰值下前向误差 `0.01495`、低噪声 MSE 最优；§9 补测 `nf4_aqlora_alpha2`（同 `9011.8 MiB`）实现全场最低 loss（`0.07729`）与更低留出集 MSE（`0.096069`），零文本泄露且 `1.0×` 还原略优（`5–6/24` vs `2–4/24`），短训低范数规律仍需增步/调 LR 补偿。 |
| **[aqlora_higgs_hybrid_ga102_20261210.md](aqlora_higgs_hybrid_ga102_20261210.md)** | 阶段快照 | Krea-2 13B AQLoRA × HIGGS 与注意力敏感度加权 GA102 五臂受控热测：同预算下 NF4 `alpha_attn=2.0` 将步 0 `grad_cos` 提至 `0.64948` 且消除负余弦层；HIGGS `W_eff` 在 `alpha_attn=1.0` 下 `grad_cos=0.52039`。 |
| **[jetfire_block_int8_ga102_20261210.md](jetfire_block_int8_ga102_20261210.md)** | 阶段快照 | Jetfire 32×32 2D Per-Block INT8 与 E8M0/FP32 Scale GA102 三组热测：实证 FP16 在 `1e-9–1e-7` 下溢清零而 E8M0/FP32 保持 `cos > 0.9995`；原生 INT8 Tensor Core 快 BF16 `3.02×–3.10×`，纯 PyTorch 参考需后续融合内核兑现。 |
| **[jetfire_triton_m21_ga102_20261210.md](jetfire_triton_m21_ga102_20261210.md)** | 阶段快照 | Jetfire Triton M2.1（32×32 INT8 融合前向 + BF16 反向）GA102 真机验收：81 项单测全绿；全尺寸单层提速 **`1.582×–1.887×`**（在线 `1.513×–1.746×`）；Krea-2 13B `swap=0` 常驻跑通 1024/4200 tokens 并分别提速 **`1.396×` / `1.196×`**（前向 `rel_l2=0.00808`），冻结载荷逐字节不变。 |
| **[jetfire_triton_m22_ga102_20261211.md](jetfire_triton_m22_ga102_20261211.md)** | 阶段快照 | Jetfire Triton M2.2（双向全 INT8 反向 + 除微调试护栏 + 同 Swap 对照）GA102 真机验收：120 项单测全绿；`op` 前反向提速 **`1.342×–1.526×`**，可训练前向保存激活降 **`49.95%`**；Krea-2 6 块 `swap=0` 较 M2.1 快 **`1.182×`** 并超同 swap BF16（`1.030×`、省 `2281 MiB`）；全 28 块 4200-token 跑通 `9.401 s/step`（较 M2.1 快 **`1.183×`**），196 个冻结层逐字节不变。 |
| **[jetfire_m23_wiring_ga102_20261211.md](jetfire_m23_wiring_ga102_20261211.md)** | 阶段快照 | Jetfire Triton M2.3（`--base_compute w8a8_jetfire` CLI/训练器接线，Scope A1 不改 WebUI/networks）GA102 验收：250 项单测全绿；真实 `train.py` Krea-2 13B 6 步 eager `swap=0` 跑通（`lora_patched=196`、`module_replaced=28`、释放 `24.31 GB` 至 `12.17 GB`、峰值 `15.7 GiB`、稳态 `8.60–8.88 s/step`），196 组 LoRA 全非零更新且元数据隔离干净。 |
| **[jetfire_three_families_ga102_20261211.md](jetfire_three_families_ga102_20261211.md)** | 阶段快照 | Jetfire `w8a8_jetfire` 多族扩展 GA102 验收：MOSS-Image 42 层真实 `train.py`（`swap=0`）`512×512` 峰值显存降 `41.6%`、`1024×1024`（`bs=1/2`）稳态均提速 **`1.16×`**（峰值降 `30.3%–36.8%`）；Anima 28 层 4200-token 跑通且跳过 `adaln` 后稳态显存降 `39.4%`；Z-Image / Qwen 2.1 官方宽度 4 层架构探针 `grad_cos > 0.9997`。 |
| **[jetfire_wave12_ga102_20261212.md](jetfire_wave12_ga102_20261212.md)** | 已实证 | GA102 上 MOSS Fusion × Jetfire 因子对照、4-tile 量化与 GEMM 回退、`dX` 布局归因、Krea-2 13B BF16 传输换块、Anima 常驻编译三臂及 Philox 随机舍入开销。 |
| **[jetfire_dit_fusion_ortho_20261225.md](jetfire_dit_fusion_ortho_20261225.md)** | CPU L1 + SM86 L3 验收 | 五族 Jetfire × DiT Triton 融合重叠矩阵盘点、Anima 双开 `residual_gate_norm_mod` 让位根因、预检/WebUI 联动收敛与 SM86 实测（单开 `959.64 ms` vs 双开 `981.53 ms`）。 |
| **[jetfire_xfam_compile_zimage_20261225.md](jetfire_xfam_compile_zimage_20261225.md)** | SM86 L3 短训通过（仅剩显式 Flash varlen 边界） | Z-Image W2 双向逐行缩放六臂（提速 `23.1%–25.2%`、省 `4467–5058 MiB`）与 Krea-2 13B / Qwen 2.1 常驻 Jetfire 编译冒烟（Wave 5 复核确认 Qwen `list.append` 图断已消除，仅余有意保留的 `_flash_varlen_attention` 边界）。 |
| **[jetfire_order12_ga102_20261211.md](jetfire_order12_ga102_20261211.md)** | 否定与边界结果（保留） | Jetfire Order 1（激活 sidecar 缓存）与 Order 2（宽 K GEMM）GA102 实测：5 文件 CUDA `559 passed, 0 failed`；Order 2 `BK=64/128` 数值零差但 9/9 输给 `BK=32`（慢 `24%–100%+` 且翻倍冷启编译）已证伪；Order 1 仅在未融合 `q/k/v`/`SwiGLU` 扇出前向提速 `1.047×–1.329×`，MOSS/Anima 因已融合 `qkv_proj`/`up_gate` 端到端无增益。运行期已复位至 `dev @ c9c138ac` 基线，完整原型封存于 `codex/jetfire-int8-dataflow-survey @ 420a2d99`。 |
| **[moss_qtip_jetfire_ablation_20261230.md](moss_qtip_jetfire_ablation_20261230.md)** | 已实证 | MOSS-Image-heal `QTIP + AQLoRA + Block INT8 + WHT64 SR + Shared QKV + retain_attention` 全栈消融（`dev @ 9b282a20`，RTX 3080 Ti 20 GiB）：`T3/T4`（真实 `t=500.0`）叠加 Block INT8 净增量仅 `+0.039% ~ +0.178%`（SR 小梯度保留率 `1.000`）；3×1000 步全栈下 **QTIP-4b 峰值 `7.78 / 预留 9.37 GiB`（省 `1.18 / 2.07 GiB`）且与 8-bit 图像一致 `24.83 dB`**，QTIP-3b 压至 `7.29 / 8.58 GiB`（`22.20 dB`），均零 NaN。含 X99/C612 `AER SDES` / `Xid 79` 硬件观测与 3b 外部争用口径注记。 |
| **[qtip_trellis_ref_ga102_20261210.md](qtip_trellis_ref_ga102_20261210.md)** | 含勘误复测 | QTIP Trellis 2/3/4-bit GA102 全尺寸 Krea-2 四层热测（`L=8`/`L=10`）：同 4.5 bpw 下 `qtip_4b_1mad (L=10)` 达 `22.10–22.28 dB`（领先 NF4 `+1.55–3.12 dB`、领先 HIGGS 2D `+0.93–1.03 dB`），LoRA 步 0 `grad_cos` 全面第一；移除 `/1.244` 后原版 3INST 复测 `L=8` 涨 `+1.63–1.89 dB`、`L=10` 达 `21.77–21.81 dB`；纯 PyTorch 参考解码慢 `195×–389×` 需融合内核。 |
| **[qtip_1mad_triton_m21_ga102_20261211.md](qtip_1mad_triton_m21_ga102_20261211.md)** | 阶段快照 | QTIP 1MAD Triton M2.1 + AQLoRA v2（`alpha_attn=2.0`）GA102 验收：164 项单测通过；单遍旋转域解码 + cuBLAS 达 `4.47 ms` 前向（`13.82×` vs 参考）；Krea-2 全 28 块 `swap=0` 步速 `12.80 s`（NF4 的 `0.982×`）、前向 `rel_l2` 降 `16.5%`、步 0 `grad_cos` 由 `0.3766` 提至 `0.4745`（待离线导出与 400 步质量对照）。 |
| **[qtip_1mad_triton_m22_ga102_20261212.md](qtip_1mad_triton_m22_ga102_20261212.md)** | 已实证 | QTIP 1MAD Triton M2.2（离线 `.safetensors` 快加载 + `train.py` 端到端 + fail-closed 门禁 + Krea-2 4-bit L10 / 3-bit L8 400 步对照）：启动加载降至 `~7 s`；4-bit 峰值 `12.39 GiB` / `12.80 s/step`、留出集 MSE `0.095947`（优于 `nf4_aqlora_alpha2` `0.096069`）；3-bit 峰值再降至 **`11.12 GiB`**（省 `0.80 GiB`）、MSE `0.096561`、各 24 图视觉零伪影零文本泄露。 |
| **[qtip_1mad_multi_family_ga102_20261213.md](qtip_1mad_multi_family_ga102_20261213.md)** | 已实证 | QTIP 1MAD × AQLoRA v2 多模型族 GA102 全量离线转换（4-bit `L=10`）与 10 步 `train.py` 冒烟（`blocks_to_swap=0`）：`moss_image`（`3.743 GiB`，`6.349→5.614 GiB` / `3.628→2.972 s/step` on `MOSS_TRITON_FUSION=1`）、`z_image`（`4.946 GiB`，`7.356 GiB` / `3.860 s/step`）、`qwen_image_2_1`（`4.853 GiB`，`7.710 GiB` / `6.288 s/step`），全部 `--verify-only` 通过、LoRA `lora_up` 全非零、零 NaN/Inf。 |
| **[qtip_1mad_fused_w4a16_ga102_20261213.md](qtip_1mad_fused_w4a16_ga102_20261213.md)** | 已实证 | QTIP 1MAD 推理专用 Fused W4A16 Dequant-GEMM（M2.5 性能线收口）GA102 实测：4b `M <= 128` 临时显存降 `55%–99.9%` 且延迟打平/略快；DiT `M=2304` 下原 `dequant+cuBLAS` 已距原生 BF16 仅 `7%–13%`（`auto` 定标 `bits == 4 and M <= 128`）；Krea-2 `inference.py` 三臂（`on` PSNR `45.24 dB`）与 `train.py` 预览冒烟（`fused_calls=11888`）通过，顺手修复 `train_session.py` 预览释放 TE 导入。 |
| **[qtip_hessian_2bit_probe_ga102_20261213.md](qtip_hessian_2bit_probe_ga102_20261213.md)** | 已实证 | QTIP 1MAD 离线数据感知编码（Scale Refit / 对角 Hessian / Block-LDLQ）与 2-bit GA102 Krea-2 13B Block-14 留出集 8 臂消融：`3b_l8_block_ldlq` 宏均输出 SQNR `+4.40 dB`（`25.04 dB`），`2b_l10_block_ldlq` `+4.91 dB`（`19.72 dB`）并在 `attn.wq/wk` 反超未校准 3-bit 基线，同时接入 `convert_qtip_1mad.py --encoder-mode` / `--hessian-dir`（零运行时额外开销）。 |
| [qera_fourtune_ga102_20261210.md](qera_fourtune_ga102_20261210.md) | 边界结果（保留） | Krea-2 13B QERA/FourTune rank-32 冻结低秩补偿 GA102 五臂热测：`exact_svd` 使步 0 `grad_cos` 跌至 `0.01043`；激活加权 `diag_scale` 前向降 `8.8%` 但 `global_cos`（`0.63487`）仍未追平基线（`0.64889`）且慢 `3.3%`，原型封存于 `codex/qera-fourtune-stabilizer` 分支。 |
| [krea2_nf4_adapter_repair_20260905.md](krea2_nf4_adapter_repair_20260905.md) | 阶段快照 | DoRA / OrthoLoRA / ReFT 的 NF4 数值、checkpoint/compile、保存重载与 CMP 170HX 短训修复验证 |
| [krea2_nf4_correction_pg199.md](krea2_nf4_correction_pg199.md) | 阶段快照 | Krea-2 NF4 激活加权 rank-16 回补实测：层级误差下降但端到端收益不足，暂不生产化 |
| [krea2_nf4_correction_rollout_3080.md](krea2_nf4_correction_rollout_3080.md) | 否定结果（保留） | Krea-2 NF4 rank-16 回补的 RTX 3080 完整 rollout 否定结果 |
| [krea2_nf4_downstream_correction_90hx.md](krea2_nf4_downstream_correction_90hx.md) | 阶段快照 | Krea-2 NF4 下游 velocity 目标低秩回补的 90HX 校准与 held-out 验证 |
| [krea2_nf4_fp16_grad_underflow_20261108.md](krea2_nf4_fp16_grad_underflow_20261108.md) | 含勘误指针 | 旧 35.65% 缺 FP32 参考，原参照 dtype 无法判定；新对照区分 256² 与 1024²。 |
| [krea2_nf4_fp16_inner_path_20261109.md](krea2_nf4_fp16_inner_path_20261109.md) | 含勘误指针 | V100 内层 FP16 与 autocast；4.05× 组合对照同时改变 swap。 |
| [krea2_nf4_fp16_launch_profile_20261110.md](krea2_nf4_fp16_launch_profile_20261110.md) | 含勘误指针 | 256² 非生产探针的 84.8%；历史 786 个标量事件缺设备级归属。 |
| [krea2_nf4_h2d_bottleneck_findings.md](krea2_nf4_h2d_bottleneck_findings.md) | 否定结果（保留） | PG199 传输占比与理论上界；保留测量缺陷与方向 B 的否决依据。 |
| [krea2_nf4_self_contained.md](krea2_nf4_self_contained.md) | 阶段快照 | Krea-2 自包含 NF4 v2：无重新量化构建、版本化严格加载、v1 兼容与 PG199/RTX 3080 训练验证 |
| [krea2_raw_migration_stage0_findings.md](krea2_raw_migration_stage0_findings.md) | 阶段快照 | Krea-2-Raw 迁移阶段 0：R1/R2/R4/R8 定论 + VAE 互逆基准 + DiT key 清单 |
| [krea2_raw_migration_stage1_findings.md](krea2_raw_migration_stage1_findings.md) | 阶段快照 | Krea-2-Raw 迁移阶段 1：Qwen3-VL 文本链路 + 12 层 MFA + R1 padding 契约 (mask 屏蔽非 zero-sink) |
| [krea2_raw_migration_stage2_findings.md](krea2_raw_migration_stage2_findings.md) | 阶段快照 | Krea-2-Raw 迁移阶段 2：DiT 本体移植 + 加载器 + 单 latent forward 基准 |
| [krea2_raw_migration_stage3_findings.md](krea2_raw_migration_stage3_findings.md) | 阶段快照 | Krea-2-Raw 迁移阶段 3：LoRA 注入点 spec + family-aware target + attach+forward 真火测试 |
| [krea2_raw_migration_stage4_findings.md](krea2_raw_migration_stage4_findings.md) | 阶段快照 | Krea-2-Raw 迁移阶段 4：训练串通 + forward_for_loss 承重接口 + 单 prompt 过拟合 loss 下降 |
| [krea2_raw_migration_stage5_findings.md](krea2_raw_migration_stage5_findings.md) | 阶段快照 | Krea-2-Raw 迁移阶段 5：推理串通 + flow-matching Euler ODE + mu shift + CFG 采样 + VAE decode 出图 |
| [krea2_raw_migration_stage6_findings.md](krea2_raw_migration_stage6_findings.md) | 阶段快照 | 块交换、checkpoint 往返和 256² 净负结果。 |

## Anima 速度、精度与权重

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[anima_native_fp16_acceptance_90hx_20261001.md](anima_native_fp16_acceptance_90hx_20261001.md)** | 专题入口 | 12格finite且有效更新，独立FP64证据审核通过；严格0/12通过，梯度漂移明显。质量标准已预登记，质量未运行，结束05/04与scale扩张。 |
| **[anima_fp16_bf16_ab200_90hx_20261002.md](anima_fp16_bf16_ab200_90hx_20261002.md)** | 专题入口 | 两路各200有效更新、零跳步，100/200步共16张采样图、240次共同BF16固定验证；未观察到FP16明显劣化，单seed弱改善信号和FP16外部监控汇总缺失如实记录。 |
| **[anima_split_attention_wiring_20261225.md](anima_split_attention_wiring_20261225.md)** | CPU L1 通过，SM86 L3 步时未达标 | Anima 可选 `selective_checkpoint="split_attention"`。SM86 三组均通过 Flash SDPA 复用、有限性与显存检查，均未连续两轮达到步时门槛，GPU 逐位复核与长训待验收。 |
| **[moss_anima_energy_equalization_20261211.md](moss_anima_energy_equalization_20261211.md)** | 真机 30 步 A/B + L3 短训验收 | MOSS 与 Anima LoRA 能量不均匀机制诊断、死神经元 `clamp_min(1e-6)` 放大缺陷修复及三元联合均衡 opt-in 接线（SM86 生产路径复测：层均衡 `+0.91%`，FP32 薄 SVD 白化 `+55.99%`）。 |
| **[energy_eq_multi_family_20261225.md](energy_eq_multi_family_20261225.md)** | CPU L1 + 五族 SM86 短训全部通过（长训待验） | 五族 plain DiT LoRA 能量均衡扩展准入矩阵、`qkv_proj`/`up_gate` 折叠等价、跨族统计防误用、478 项 CPU 回归，以及 MOSS / Z-Image / Qwen 2.1 / Krea-2 SM86 8 步冒烟（其余四族总步时增量 `+1.39%` 至 `+3.17%`）。 |
| **[energy_eq_fast_whitening_20261225.md](energy_eq_fast_whitening_20261225.md)** | R36 白化默认后端 `eigh_tiered`，长训画质待验收 | R35 GA102 分层白化实测。历史 SM86 白化耗时对照包括 Anima 28L `Eq_svd 654.05` → `Eq_eigh 217.29 ms`、MOSS 42L `eigh 41.07` vs `batched_svd 220.50 ms`、Anima `eigh 221.04` vs `batched_svd 239.87 ms`。 |
| **[anima_1mp_speed_50hx_20261022.md](anima_1mp_speed_50hx_20261022.md)** | 历史基线 | 50HX 1MP swap0 两轮；swap4 中断且有外部状态变化，保留观察值。 |
| [anima_1mp_speed_v100_20261025.md](anima_1mp_speed_v100_20261025.md) | 历史基线 | V100 1MP、bs1、20 步及功耗对照。引用 50HX swap4 时保留混杂条件。 |
| [anima_adaptive_precision_90hx_20260930.md](anima_adaptive_precision_90hx_20260930.md) | 阶段快照 | disposable capture/replay 与首轮混合精度候选；FP16/BF16 梯度偏差 fail-closed，仅全 FP32 线性控制组通过。 |
| [anima_adaptive_precision_diagnostics_90hx_20260930.md](anima_adaptive_precision_diagnostics_90hx_20260930.md) | 否定结果（保留） | Luna 分支与 scale 热测；三个分支均影响上游梯度，scale 有帮助但六个候选仍未达标。 |
| [anima_attention_split_90hx_20261001.md](anima_attention_split_90hx_20261001.md) | 阶段快照 | 两批分析热测与独立CPU复算；归一化输入对照较小、core传回K梯度变化最大，仍未区分QK-norm/RoPE/attention。 |
| [anima_backward_counterfactual_90hx_20260930.md](anima_backward_counterfactual_90hx_20260930.md) | 阶段快照 | 两种 FP16 prediction 逐位一致，FP32 base-dx 未改善大梯度漂移；仅用于收窄因果定位。 |
| [anima_block14_vjp_90hx_20260930.md](anima_block14_vjp_90hx_20260930.md) | 阶段快照 | 八组真实4200-token对照及完整梯度独立复算；固定其他因素换cotangent的差异最大，仍非根因或生产认证。 |
| [anima_block17_paths_90hx_20261001.md](anima_block17_paths_90hx_20261001.md) | 阶段快照 | 复用捕获的分析热测与CPU独立复算；固定参考cotangent时自注意力阶段对输入轨迹的对照最大，尚未定位具体算子。 |
| [anima_block_boundaries_90hx_20260930.md](anima_block_boundaries_90hx_20260930.md) | 阶段快照 | 29个采样边界与FP32重放控制；反向首次超2%在boundary14，定位范围不等于因果归因。 |
| [anima_committed_oom_preview_delivery_20261004.md](anima_committed_oom_preview_delivery_20261004.md) | 阶段快照 | 完整 sampler/预取、optimizer/scaler/RNG 与设备布局，真实 CUDA OOM 新进程恢复对照及独立预览 CPU 回退；受限实验、默认关闭。 |
| [anima_int8_base_linear_audit.md](anima_int8_base_linear_audit.md) | 阶段快照 | Anima int8 base linear 审计（存储/传输 int8；非 ConvRot） |
| [anima_k_activation_distribution_90hx_20261001.md](anima_k_activation_distribution_90hx_20261001.md) | 阶段快照 | CPU真实norm/RoPE重建及独立NumPy核验；最大token同为3343，激活top42覆盖约93.1% fused梯度误差，仍需局部干预。 |
| [anima_k_distribution_90hx_20261001.md](anima_k_distribution_90hx_20261001.md) | 阶段快照 | 已有梯度的CPU定位，端点误差约99%集中于top1% tokens；独立统计复算通过，尚非误差源头或精度放行。 |
| [anima_k_interpolation_90hx_20261001.md](anima_k_interpolation_90hx_20261001.md) | 阶段快照 | 固定Q/du的五点×两V背景；采样梯度响应非线性，独立CPU审计通过，外层热测超时退出124如实保留。 |
| [anima_k_local_90hx_20261001.md](anima_k_local_90hx_20261001.md) | 阶段快照 | head/token真实VJP干预通过，top42距full响应残差约12%--15%，低误差对照响应小；尚非精度放行，无新梯度张量独立审计。 |
| [anima_legacy_fp16_comparison_90hx_20261001.md](anima_legacy_fp16_comparison_90hx_20261001.md) | 阶段快照 | 旧路径scale1024五步有效、零跳步，2.694s/步、GPU峰3524MiB；该轮覆盖五步，长期质量和 Turing 仍待验证。 |
| [anima_local_vjp_90hx_20260930.md](anima_local_vjp_90hx_20260930.md) | 阶段快照 | 固定 sigma/初始状态、8 层 base-output cotangent；局部 cast 误差与整网轨迹偏移分离，MLP2/GELU 尚待验证。 |
| [anima_mixed_nf4_autocast_90hx_20261003.md](anima_mixed_nf4_autocast_90hx_20261003.md) | 阶段快照 | 修复 NF4 输出意外回升 FP32、LoRA 与 checkpoint 激活膨胀；保持配置和量化策略不变。 |
| [anima_mixed_nf4_swap_memory_90hx_20261002.md](anima_mixed_nf4_swap_memory_90hx_20261002.md) | 阶段快照 | 稳定打包/dense 缓冲、采样池复用和重配置回滚；真实8步对照训练峰值略降但全程峰值未降，另有两步同初始LoRA数值对照。 |
| [anima_mlp_path_90hx_20260930.md](anima_mlp_path_90hx_20260930.md) | 阶段快照 | 真实 GELU 两侧 cotangent、MLP1/MLP2 单独 FP16 干预；两种拆分均不达标，控制通过，实际误差非单调。 |
| [anima_native_fp16_product_entry_90hx_20261002.md](anima_native_fp16_product_entry_90hx_20261002.md) | 阶段快照 | 配置、自动路由、轻量报告，以及生产保存/续训到 step5 的 scale 和真实 AdamW 验证。 |
| [anima_native_fp16_startup_oom_static_20261002.md](anima_native_fp16_startup_oom_static_20261002.md) | 阶段快照 | 冻结精度与源身份、新进程递增 swap、首次 optimizer 开始后停止；限 CPU 验证。 |
| [anima_perband_dynamic_seq_20260830.md](anima_perband_dynamic_seq_20260830.md) | 阶段快照 | Anima per-band dynamic-seq 移植、64GB CMP 170HX 60-step union/per-band A/B 与默认关闭结论 |
| [anima_precision_delivery_batch1_90hx_20261001.md](anima_precision_delivery_batch1_90hx_20261001.md) | 阶段快照 | 有界12候选及同状态实际AdamW更新对照；10个固定案例数值通过，05/04进入保留集，理论权重减少不等于显存或速度收益。 |
| [anima_precision_delivery_batch2_90hx_20261001.md](anima_precision_delivery_batch2_90hx_20261001.md) | 阶段快照 | 两样本×三sigma×初始/非零AdamW状态，05/04及控制各12/12通过；原四组真实五步与独立CPU验收通过，但候选显存峰值更高。 |
| [anima_qknorm_90hx_20261001.md](anima_qknorm_90hx_20261001.md) | 阶段快照 | 隔离dp重现、四格解析验收及Luna热测完成；显存峰值1500MiB，换attention传回梯度的K对照大于固定梯度换norm输入，尚非根因或生产认证。 |
| [anima_qkv_matrix_90hx_20261001.md](anima_qkv_matrix_90hx_20261001.md) | 阶段快照 | 固定du真实激活替换、端点/重放与CPU统计审计通过；K输入对照最大，仍不等于误差源头或安全层名单。 |
| [anima_upstream_vjp_90hx_20260930.md](anima_upstream_vjp_90hx_20260930.md) | 阶段快照 | 两次多块捕获、24组完整矩阵；block17的激活变化与cotangent对照影响接近，下一步拆查其内部路径。 |
| [anima_weight_analysis_20261001/README.md](anima_weight_analysis_20261001/README.md) | 阶段快照 | 2026-10-01 人物与画风调查产物、图表、统计和验证记录 |
| [anima_weight_analysis_20261001/character/report.md](anima_weight_analysis_20261001/character/report.md) | 阶段快照 | 5 文件的逐模型差异、集中度及人物与画风对照 |
| [anima_weight_analysis_20261001/style/report.md](anima_weight_analysis_20261001/style/report.md) | 阶段快照 | 10 文件的有效 ΔW、模块分布与层热点 |
| [anima_weight_analysis_20261001/summary.md](anima_weight_analysis_20261001/summary.md) | 阶段快照 | 15 文件、5,700 模块；共同目标对照与异常样本敏感性检查 |
| [lokr_anima_shaojianV1_run_report.md](lokr_anima_shaojianV1_run_report.md) | 阶段快照 | lokr-anima-shaojianV1 运行报告 |

## Qwen Image 2.1

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[qwen_image_2_1_stage3_acceptance_20260928.md](qwen_image_2_1_stage3_acceptance_20260928.md)** | 专题入口 | 90HX 三轮 12 组、共 400 步；torch 约 2.2%、Flash 约 0.6–1.2% 的步时收益伴随约 1.8 GiB 额外 allocated，维持默认关闭。 |
| **[qwen_sampling_kv_abc_90hx_20261002.md](qwen_sampling_kv_abc_90hx_20261002.md)** | 否定结果（保留） | 文本/参考图前缀缓存已接入；90HX 对 B 仅约0.17%耗时差且增加显存，BF16数值门槛未通过，训练预览保留 B 默认。 |
| [qwen_edit_1024_dual_sampling_90hx_20261003.md](qwen_edit_1024_dual_sampling_90hx_20261003.md) | 阶段快照 | step400、B默认、90HX两张1024方图各28步；记录去噪/解码、编译计数、显存与每秒硬件遥测，限单轮实测。 |
| [qwen_edit_hot_training_20260928.md](qwen_edit_hot_training_20260928.md) | 阶段快照 | Qwen3-VL 低显存缓存、32px 对齐和编译缓存路径修复；CMP 90HX swap24+compile 完成 50 步并通过权重 CPU 严格重载。 |
| [qwen_edit_sampling_hot_20260928.md](qwen_edit_sampling_hot_20260928.md) | 阶段快照 | CMP 90HX 10 GiB 上单/双/四参考图与 CFG 编辑采样、采样后恢复训练和低显存 Qwen3-VL 缓存验收。 |
| [qwen_image_2_1_90hx_hot_test_20260926.md](qwen_image_2_1_90hx_hot_test_20260926.md) | 阶段快照 | full checkpoint + swap24 + per-block compile 的 60-step 单图短测和硬件遥测。 |
| [qwen_image_2_1_adapter_variants_90hx_20260929.md](qwen_image_2_1_adapter_variants_90hx_20260929.md) | 阶段快照 | LoKr 编译预算修复、两步 smoke 与 20 步热测、plain LoRA 对照及后端支持边界。 |
| [qwen_image_2_1_flash_90hx_20260927.md](qwen_image_2_1_flash_90hx_20260927.md) | 阶段快照 | 左填充 mask 正确性、Flash/torch A/B/A 与 60-step 复测、缓存候选未采纳；24/32-head 探针差异、GPU wait 未测及 PCIe 传输预算修正。 |
| [qwen_image_2_1_int8_swap_90hx_20260927.md](qwen_image_2_1_int8_swap_90hx_20260927.md) | 阶段快照 | INT8 packed swap 与 BF16 各 60-step 单轮对照，步时约快 3.7%；因顺序运行和温频差异，仍需交替复测及质量验收。 |
| [qwen_nf4_compile_90hx_20261005.md](qwen_nf4_compile_90hx_20261005.md) | 阶段快照 | strict/native norm+SiLU 联合策略与两个真实 bucket 独立逐位一致；默认关闭的受限入口通过真实两步 AdamW、预览与完整状态续训短测，记录 Rich 日志消费 Python RNG 的边界，普通 NF4 compile gate 保留。 |
| [qwen_nf4_edit_eager_20261005.md](qwen_nf4_edit_eager_20261005.md) | 阶段快照 | 50 对真实 Edit 数据在 90HX 上完成全量 NF4 eager 单步、缓存重建、LoRA 更新与 checkpoint 保存。 |
| [qwen_sampling_prepare_ab_90hx_20261002.md](qwen_sampling_prepare_ab_90hx_20261002.md) | 阶段快照 | 去掉逐预测重复 prepare；90HX 两张 28 步样张耗时约减少 45.4%，A/B/A 复跑、数值一致性、异常恢复与梯度更新验收。 |
| [qwen_standalone_inference_20261005.md](qwen_standalone_inference_20261005.md) | 阶段快照 | 真实 NF4 + plain LoRA 的 T2I、单/四参考 Edit 出图，自动 TE offload、严格加载和专属 latent 再解码像素一致。 |

## 模型族与运行时

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[compat_unverified_policy_20261109.md](compat_unverified_policy_20261109.md)** | 专题入口 | 未验证类兼容拦截的降级策略（compat_unverified_policy） |
| [five_family_attention_20261223.md](five_family_attention_20261223.md) | 性能对照部分通过，功能短训通过 | SM86 五族注意力与整模短训，含 Z-Image W2 逐行缩放、Jetfire K128 选层、Anima 混合格式重算及冷启动全图回归。 |
| **[five_family_model_audit_20261210.md](five_family_model_audit_20261210.md)** | 专题入口 | 全 5 模型族只读代码审计、6 组 CPU pytest 实测与 P0/P1/P2 分级结论 |
| **[z_image_170hx_100step_20260905.md](z_image_170hx_100step_20260905.md)** | 专题入口 | Z-Image 在 CMP 170HX 上的 100-step BF16 Flash varlen + full checkpoint + swap8 + fused AdamW 真机测试：运行时 PASS，单图过拟合在 step 100 出现明显曝光和细节退化 |
| [adapter_registry_capabilities_audit_20260704.md](adapter_registry_capabilities_audit_20260704.md) | 阶段快照 | Adapter registry、merge、推理加载和续训能力边界审计 |
| [adaptive_oom_bounds_math_20260930.md](adaptive_oom_bounds_math_20260930.md) | 阶段快照 | 结构/用户/host 上限归纳、指数尝试界、CPU 预算模型及不完备搜索反例；仅 CPU 验证。 |
| [adaptive_precision_oom_static_proof_20260924.md](adaptive_precision_oom_static_proof_20260924.md) | 阶段快照 | 精度请求与重试关联的不变量证明；不含热测。 |
| [adaptive_runtime_20260921.md](adaptive_runtime_20260921.md) | 阶段快照 | 自适应运行时实测、失败路径与能力边界。 |
| [adaptive_training_20260922.md](adaptive_training_20260922.md) | 阶段快照 | 自适应训练实测与训练运行时结论。 |
| [backend_multi_model_audit_20260810.md](backend_multi_model_audit_20260810.md) | 阶段快照 | 2026-08-10 后端多模型兼容审计：Anima/Krea-2 主链、P1 风险、测试缺口与 registry 路线 |
| [cache_identity_hot_50hx_20261018.md](cache_identity_hot_50hx_20261018.md) | 阶段快照 | 三条真机热测试（VAE latent / Anima TE / 真实 train.py 启动）。 |
| [compat_unverified_audit_20261109.md](compat_unverified_audit_20261109.md) | 阶段快照 | 预检拦截逐项定性；§13 留有 CUDA 卡号错位和资源门误报现场。 |
| [model_families_fp16_audit_20261109.md](model_families_fp16_audit_20261109.md) | 阶段快照 | 全模型族 FP16 / 混合精度支持现状与分级诊断 |
| [preprocess_auto_batch_20260906.md](preprocess_auto_batch_20260906.md) | 阶段快照 | 从1起步、预测上拉、OOM退避、吞吐收敛，以及真实模型/缓存验收边界。 |
| [public_oom_fallback_survey_20261004.md](public_oom_fallback_survey_20261004.md) | 阶段快照 | Accelerate/Trainer 缩 batch、Lightning 启动校准、扩散与 LLM 训练器 checkpoint 边界；固定源码版本，区分启动重试与中途恢复。 |
| [runtime_support_matrix_20260704.md](runtime_support_matrix_20260704.md) | 阶段快照 | compile / checkpoint / block swap 组合矩阵审计 |
| [sampling_batch_lifecycle_20261002.md](sampling_batch_lifecycle_20261002.md) | 阶段快照 | 三族训练预览去除每 prompt 初始化并覆盖入口异常恢复；Anima tiled 使用一次 inference scope；CPU/Gloo 和小型真实 CUDA/slab 验收通过，完整模型性能未测。 |
| [v100_flash_attention_support.md](v100_flash_attention_support.md) | 阶段快照 | V100 FlashAttention 目标仓库对照、移植状态与生产边界 |

## 多卡与 FP16 事务

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[multigpu_reference_validation_20261107.md](multigpu_reference_validation_20261107.md)** | 含勘误指针 | v1 错位样本旧数在 §19 作废；C1–C4 及通过范围见 §18。 |
| **[pp_seed_closeout_20261124.md](pp_seed_closeout_20261124.md)** | 专题入口 | 显式 seed、恢复历史 CPU/GPU 证据及仍待真机验收的路径。 |
| [anima_dual_gpu_parallel_probe_20260904.md](anima_dual_gpu_parallel_probe_20260904.md) | 阶段快照 | Anima 异构双卡 PP2、TP2、TP2 INT8 通信的 BS=1 性能、显存、数值与同参数图片对比 |
| [anima_pp_microbatch_scan_20261109.md](anima_pp_microbatch_scan_20261109.md) | 阶段快照 | Anima PP v0 的 microbatch 扫描：M=4/8/16/32 与拐点 |
| [fp16_nan_cross_project_comparison_20261107.md](fp16_nan_cross_project_comparison_20261107.md) | 阶段快照 | 跨项目 fp16 / NaN 保护对照：lulynx-trainer ↔ dragon-trainer |
| [fp16_nan_static_equivalence_20261021.md](fp16_nan_static_equivalence_20261021.md) | 阶段快照 | CPU 静态契约、CUDA E2/E5 与 H1/H2/H8 合成探针，H3–H7 按该轮待测。 |
| [fp16_transaction_implementation_20261107.md](fp16_transaction_implementation_20261107.md) | 阶段快照 | 统计事务、多卡一致性与可观测性的实现边界（含未验项）。 |
| [krea2_pp_vram_gap_20261116.md](krea2_pp_vram_gap_20261116.md) | 阶段快照 | Krea-2 fp16 + PP=2 在双 V100 16GB 上的显存缺口：真实 25GB 权重实测、13/15 与 14/14 切分对比、attention 与梯度检查点均已生效的验证、缺口 52 MB 的定位与可选方向权衡 |
| [krea2_pp_webui_acceptance_20261117.md](krea2_pp_webui_acceptance_20261117.md) | 阶段快照 | PP 块交换界面、设置往返、当前草稿诊断、跨族守卫、微批建议及隔离 WebUI 训练启动验收 |
| [lulynx_multigpu_comparison_20261107.md](lulynx_multigpu_comparison_20261107.md) | 阶段快照 | Lulynx 多卡设计与本项目的源码对照：机制差异与正确性条件、P0-0 窗口/scaler 一致性优先项、控制面 P0 清单、FSDP2/TP 实验候选、基线口径纠偏与许可证边界 |
| [moss_pp_trainer_wiring_review_20261114.md](moss_pp_trainer_wiring_review_20261114.md) | 阶段快照 | t4 quality review **PASS**：逐行实读绑定 12 个文件 SHA（trainer 四模块/train_session/cli_entry/gate/accelerator/hot 测试/需求 v3）。 |
| [moss_pp_trainer_wiring_validation_20261114.md](moss_pp_trainer_wiring_validation_20261114.md) | 阶段快照 | 独立验收逐轮原始账目，含未启动 pair 的失败与 t11r9 恢复证据。 |
| [moss_pp_v0_validation_20261112.md](moss_pp_v0_validation_20261112.md) | 阶段快照 | **MOSS PP v0 独立验证（t3）**：CPU/Gloo 回归实测（MOSS 新用例 51 passed/3 skip + Anima 既有 PP 172 passed，exit 0，逐 skip 理由 -rs 留档）。 |
| [multigpu_trainers_ddp_tp_pp_survey_20261004.md](multigpu_trainers_ddp_tp_pp_survey_20261004.md) | 阶段快照 | sd-scripts/Musubi/OneTrainer 数据并行、diffusion-pipe 真实 DP+PP、TorchTitan LoRA TP 与 Megatron 调度；固定源码版本与全模型接入建议。 |
| [multigpu_v100_nvlink_baseline_20261107.md](multigpu_v100_nvlink_baseline_20261107.md) | 历史基线 | 2×V100-SXM2-16GB NVLink 的 NCCL 集合通信/P2P/H2D 实测与 FP16/BF16 算力对照；BF16 在 SM70 上为仿真路径 |
| [nsys_ncu_pytorch_cupti_20261109.md](nsys_ncu_pytorch_cupti_20261109.md) | 阶段快照 | nsys / ncu 在 PyTorch 上的可用性排查与多卡 PP 时间线实测 |
| [pp-runtime-evidence-20261120.md](pp-runtime-evidence-20261120.md) | 阶段快照 | 2026-11-20：P2 门禁②③真机证据——WebUI 极小 MOSS-Image PP 队列 + 续训（双 V100 fp16、报告计数、具名拒绝、卡位自证与复现命令） |

## 量化、方法与数据存储

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[image_compression_bandwidth_audit_20261102.md](image_compression_bandwidth_audit_20261102.md)** | 专题入口 | 图像压缩 → 有效带宽：6 篇材料核验与本机实测 |
| **[convrot_lifecycle_fix_90hx_20261003.md](convrot_lifecycle_fix_90hx_20261003.md)** | 专题入口 | 完成step图释放、offloader显式CPU park/restore、共享模型族兼容与真实VAE短测；不含500步长测。 |
| **[eager_triton_fusion_five_families_ga102_20261214.md](eager_triton_fusion_five_families_ga102_20261214.md)** | 阶段实测 | 五族 Eager-First 通用 Triton 融合层（`library/ops/` + `--dit_triton_fusion`）GA102 统一口径单块对照：`off/auto/all` 实现 **1.23×–1.60×** 加速、峰值显存降 **42.1–344.5 MiB**、BF16 相对 L2 `0.11%–0.99%`。 |
| [asymflow_parameterization.md](asymflow_parameterization.md) | 阶段快照 | Anima velocity / sigma 参数化记录 |
| [channel_stats_content_independence.md](channel_stats_content_independence.md) | 阶段快照 | channel stats 与 content independence 分析 |
| [convrot_90hx_validation_20261002.md](convrot_90hx_validation_20261002.md) | 含勘误指针 | 90HX 同预算速度筛选与否定结果；全程峰值口径见后续生命周期复测。 |
| [convrot_longrun_bf16_w8a8_w8a16_20260727.md](convrot_longrun_bf16_w8a8_w8a16_20260727.md) | 阶段快照 | RTX 3080 上 BF16/W8A8/W8A16 三组 1710-step 长训审计（速度、显存、loss、样图及最终保存回归修复） |
| [diffusion_mixed_quant_post_training_survey_20261002.md](diffusion_mixed_quant_post_training_survey_20261002.md) | 阶段快照 | 训练器静态混合、EfficientDM/BitsFusion量化后训练、MixDQ/ViDiT-Q敏感度搜索、Nunchaku训练边界及sm86 INT8候选。 |
| [gsq_rco_quant_research_20261026.md](gsq_rco_quant_research_20261026.md) | 阶段快照 | GSQ-RCO 量化主张对当前训练器量化栈的静态核查与研究记录 |
| [image_compression_bench_data_20261102.md](image_compression_bench_data_20261102.md) | 阶段快照 | 2026-11-02：图像压缩基准的纯数据记录（分档汇总、逐图像素指标与编解码耗时、CPU%/峰值 RSS），原始 JSONL 与采集脚本归档在 `image_compression_bench_data_20261102/raw/` |
| [image_storage_pipeline_recommendation_20261102.md](image_storage_pipeline_recommendation_20261102.md) | 阶段快照 | 2026-11-02：在 128 核 / 6 GB/s 盘 / 500 GB/s 内存假设下的容量模型与决策建议（单图 CPU 秒成本、转码 vs 传输总时间矩阵、latent 缓存后的磁盘占用、内存带宽核算、盈亏平衡链路速度） |
| [int8_training_local_vs_musubi_20261002.md](int8_training_local_vs_musubi_20261002.md) | 阶段快照 | 3080 W8A8/W8A16历史证据、真实INT8前向、Triton融合与反向精度差异；原始日志缺失和数值门槛边界。 |
| [l2p_pixel_transfer.md](l2p_pixel_transfer.md) | 阶段快照 | L2P pixel transfer 调研 |
| [loha_hot_test_20260725.md](loha_hot_test_20260725.md) | 阶段快照 | LoHa 在 RTX 3080 10GB 上的 12-step 热测与检查点验证 |
| [lokr_fused_backward_stage1_20260902.md](lokr_fused_backward_stage1_20260902.md) | 阶段快照 | 基于 LyCORIS 审计方向独立实现 LoKr `grad_w1` Triton reduction；RTX 3080 组件验证与 CMP 170HX 3-seed x 50-step 端到端热测、Nsight、resume/compile/swap gate |
| [lycoris_4_fused_kernel_audit_20260902.md](lycoris_4_fused_kernel_audit_20260902.md) | 阶段快照 | LyCORIS 4.0.0 Triton/TileLang fused kernel 发布、性能、精度与 release 宣传审计，以及对本项目 LoKr/LoHa 的借鉴优先级 |
| [mod_guidance_quality_tag_axis.md](mod_guidance_quality_tag_axis.md) | 阶段快照 | Mod-guidance quality tag 轴分析 |
| [public_amp_fp16_training_survey_20261002.md](public_amp_fp16_training_survey_20261002.md) | 阶段快照 | Diffusers Flux LoRA、Wan FP32 保护、OneTrainer 组件精度及其他训练器边界；公开源码依据，非热测或质量认证。 |
| [selfflow.md](selfflow.md) | 否定结果（保留） | Self-Flow rep-loss 在冻结 Anima backbone 上的否定结果 |

## WebUI 与 Dragon Next

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[dragon_next_stage_audit_verification_20260924.md](dragon_next_stage_audit_verification_20260924.md)** | 专题入口 | Dragon Next 当前只读盘点、验证阻塞、阶段性审计与功能验收矩阵 |
| [captioning_uiux_external_review_20260829.md](captioning_uiux_external_review_20260829.md) | 阶段快照 | Captioning 13 界面外部视觉评审 API 探针、失败边界与后续裁决要求 |
| [captioning_uiux_iteration_20260829.md](captioning_uiux_iteration_20260829.md) | 阶段快照 | Captioning/打标工作台 13 界面两轮 UI/UX 优化与验收记录 |
| [dragon_classic_feature_parity_audit_20260815.md](dragon_classic_feature_parity_audit_20260815.md) | 历史基线 | Classic、现有 Dragon 与 React 新前端的逐功能对照审计及迁移证据 |
| [dragon_dataset_subset_field_audit_20260815.md](dragon_dataset_subset_field_audit_20260815.md) | 历史基线 | Dragon 数据集 subset 字段与后端契约对照审计 |
| [dragon_frontend_performance_20260826.md](dragon_frontend_performance_20260826.md) | 历史基线 | Dragon 五个核心路由的按需加载与运行时优化历史基线（不含后续 tagging 工作台） |
| [dragon_frontend_uiux_review_20260829.md](dragon_frontend_uiux_review_20260829.md) | 阶段快照 | Dragon 13 页面双视口截图评审、外部视觉模型意见与实施顺序 |
| [dragon_next_audit_20260819.md](dragon_next_audit_20260819.md) | 历史基线 | Dragon React 前端对 live backend 的阶段性审计 |
| [dragon_next_s0_baseline_20260924.md](dragon_next_s0_baseline_20260924.md) | 历史基线 | Dragon Next S0 只读门禁、四视口基线、主题/缩放与静态包哈希溯源结果 |
| [dragon_next_s1_shell_audit_20260925.md](dragon_next_s1_shell_audit_20260925.md) | 阶段快照 | Dragon Next S1 mock E2E 进度、壳层回归补测与未关闭风险 |
| [dragon_next_s2_isolation_20260925.md](dragon_next_s2_isolation_20260925.md) | 阶段快照 | Dragon Next S2 配置、数据集、模型与设置的隔离写入验收 |
| [dragon_next_s3_queue_monitor_history_20260925.md](dragon_next_s3_queue_monitor_history_20260925.md) | 阶段快照 | Dragon Next S3 队列、监控、历史与续训控制面隔离验证报告 |
| [dragon_next_s4_image_mask_caption_20260925.md](dragon_next_s4_image_mask_caption_20260925.md) | 阶段快照 | Dragon Next S4 图片工作台、蒙版批量应用与打标候选/TXT commit 隔离验收 |
| [dragon_next_s5_release_candidate_20260925.md](dragon_next_s5_release_candidate_20260925.md) | 阶段快照 | Dragon Next S5 隔离发布候选、深链、原子替换与回退验证记录 |
| [dragon_next_stage1_queue_monitor_history_20260819.md](dragon_next_stage1_queue_monitor_history_20260819.md) | 历史基线 | Dragon React 队列、监控和历史页面阶段 1 集成记录 |
| [dragon_responsive_hardcoding_audit_20260824.md](dragon_responsive_hardcoding_audit_20260824.md) | 阶段快照 | Dragon 视口硬编码解耦、浏览器降级和响应式验证记录 |
| [dragon_ui_pr1_integration_20260814.md](dragon_ui_pr1_integration_20260814.md) | 阶段快照 | Dragon UI PR #1 的分阶段集成、测试门禁、调试与发布记录 |
| [tagging-port-spec.md](tagging-port-spec.md) | 阶段快照 | 打标能力净室移植行为契约：caption 还原点（Phase 1）与 caption 写入语义（Phase 2），含审计→修复→独立复核闭环（BAC / FAC / T9-1 全量状态）、captions_json 写回 fail-closed 设计决策与已知限制 |
| [training_history_detail_performance.md](training_history_detail_performance.md) | 阶段快照 | 训练历史详情性能记录 |
| [ui_scale_independent_settings.md](ui_scale_independent_settings.md) | 阶段快照 | UI 缩放独立设置结论 |
| [webui_backend_audit_20260815.md](webui_backend_audit_20260815.md) | 阶段快照 | WebUI 后端安全、并发、状态机和测试覆盖审计 |
| [webui_dataset_cross_group_drag_fix_20260727.md](webui_dataset_cross_group_drag_fix_20260727.md) | 阶段快照 | 2026-07-27 数据集/文件分组跨组拖动静默失败修复 |
| [webui_frontend_audit_20260913.md](webui_frontend_audit_20260913.md) | 阶段快照 | 2026-09-13 Classic/Dragon/Next 前端当前工作树审计：静态/Next 门禁、cache token、配置库键盘排序与文档风险分级 |
| [webui_frontend_p0_p2_fix_20260726.md](webui_frontend_p0_p2_fix_20260726.md) | 阶段快照 | 2026-07-26 WebUI 前端 P0–P2 审核修复记录（no-undef / 搜索 debounce / WS / dashboard） |
| [webui_frontend_visual_audit_20260530.md](webui_frontend_visual_audit_20260530.md) | 阶段快照 | WebUI 视觉和交互审计 |
| [webui_god_files_refactor_20260607.md](webui_god_files_refactor_20260607.md) | 阶段快照 | WebUI 上帝文件治理合并记录 |

## 历史审计与附件

| 记录 | 状态 | 阅读范围 |
| --- | --- | --- |
| **[agent_audit_20260622/00_INDEX.md](agent_audit_20260622/00_INDEX.md)** | 盘点快照 | Agent audit 总索引 |
| [agent_audit_20260622/01_architecture_map.md](agent_audit_20260622/01_architecture_map.md) | 阶段快照 | 架构地图 |
| [agent_audit_20260622/02_invariants_risk_audit.md](agent_audit_20260622/02_invariants_risk_audit.md) | 阶段快照 | 不变量和风险审计 |
| [agent_audit_20260622/03_test_coverage_map.md](agent_audit_20260622/03_test_coverage_map.md) | 阶段快照 | 测试覆盖地图 |
| [agent_audit_20260622/04_webui_maintenance_ux_audit.md](agent_audit_20260622/04_webui_maintenance_ux_audit.md) | 阶段快照 | WebUI 维护和 UX 审计 |
| [agent_audit_20260622/05_config_method_matrix.md](agent_audit_20260622/05_config_method_matrix.md) | 阶段快照 | 配置和方法矩阵 |

Anima PP 逐轮证据从[首轮日志](anima_pp_trainer_wiring_cuda_hot_run1.log)到[第 16 轮](anima_pp_trainer_wiring_cuda_hot_run16.log)；MOSS PP 的[运行回执](moss_pp_trainer_wiring_cuda_evidence.json)与[分 rank 明细](t11r9_phase_receipts/)保留在原位置。配套[截图与图表](assets/)可按报告名检索。ConvRot 使用说明见[实验分册](../experimental/convrot_int8_training.md)。
