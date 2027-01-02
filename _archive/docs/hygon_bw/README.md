# 海光 BW3000（`gfx936`）历史归档索引

状态：已归档

这里保存已退出活跃区 `docs/hygon_bw/` 的早期基线验收、前置静态审计、阶段施工计划与封存内核实验记录。这些材料仅用于历史溯源与对照，不再作为当前操作说明；当前权威事实源统一以 [海光 BW3000 专项引导与分区索引](../../../docs/hygon_bw/README.md) 及其核心专题为准。

## 归档文档清单（10 篇）

| 归档文档 | 原定位 | 归档日期与原因 | 最新权威事实源 |
| --- | --- | --- | --- |
| [anima_validation.md](anima_validation.md) | Anima 首轮 BF16 全链路、Kineto、`suite_v2` 与千步验收报告 | 2027-01-02；早期 BF16 基线（`0.825 s/step`）已被原生 INT8 与 Pareto 全量实测取代，千步里程碑与 `223 passed` 回归已浓缩入总账 | [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md)、[native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md)、[pareto_16_64gb_gfx936.md](../../../docs/hygon_bw/pareto_16_64gb_gfx936.md) |
| [moss_validation.md](moss_validation.md) | MOSS-Image-Base 42L 首轮 BF16 基线、Triton 融合 A/B 与五族合成冒烟报告 | 2027-01-02；早期 BF16 基线（`1.34 s/it`）已被原生 INT8、`luke_moss_bw_1000` 与 Pareto 取代，`M0..M6` 与 `9/9` 冒烟摘要已并入总账 | [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md)、[native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md)、[pareto_16_64gb_gfx936.md](../../../docs/hygon_bw/pareto_16_64gb_gfx936.md) |
| [fa2_bwd_gfx936.md](fa2_bwd_gfx936.md) | 手写原生 `v_mmac_bf16` FA2 反向核 V1→V15 攻坚与封存记录 | 2027-01-02；封存/未合入路线（V11 全路径慢于原厂 `flash_attn_2_cuda.bwd`），两条 `gfx936` 硅片硬件事实已吸收进开发手册 | [gfx936_dev_manual.md](../../../docs/hygon_bw/gfx936_dev_manual.md) |
| [anima_bw_int8_audit.md](anima_bw_int8_audit.md) | Anima 28L rocBLAS INT8 与 LoRA16 v4 L0 静态审计 | 2027-01-02；前置静态审计，真卡实测结论与 T-LoRA/Eval 护栏已分别吸收进原生 INT8 专题、Pareto 与排障手册 | [native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md)、[pareto_16_64gb_gfx936.md](../../../docs/hygon_bw/pareto_16_64gb_gfx936.md)、[pitfalls.md](../../../docs/hygon_bw/pitfalls.md) |
| [anima_bw_opt_wave2_plan.md](anima_bw_opt_wave2_plan.md) | Anima 28L Wave 2 / Wave 2.5 非 FA2 优化与归因施工方案 | 2027-01-02；阶段施工计划与伪码草案，§5 真卡收口结论已吸收进原生 INT8 专题 | [native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md) |
| [w3_intmm_lora_audit.md](w3_intmm_lora_audit.md) | Wave 3 MOSS 单层 INT8 tile 与 LoRA 加法 L0 静态审计 | 2027-01-02；Wave 3 前置静态审计，真卡结论已收口至原生 INT8 专题 | [native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md) |
| [moss_full_ft_static_audit.md](moss_full_ft_static_audit.md) | 单卡 MOSS-Image 全量微调 L0/L1 前置蓝图与静态审计 | 2027-01-02；拟议 `scripts/moss_image/train_full_ft.py` 已落地并完成真卡验收与冷启评测 | [moss_full_ft_validation.md](../../../docs/hygon_bw/moss_full_ft_validation.md) |
| [krea2_bw_static_audit.md](krea2_bw_static_audit.md) | Krea-2 Raw 单卡 BW P1 静态审计与 P2/P4 基线草案 | 2027-01-02；已被三族真卡验收总账取代（且原基于错误 `433 GiB` 宿主内存假设的 P4 规划已被 `59 GiB cgroup` 实测证伪） | [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md) |
| [z_image_bw_static_audit.md](z_image_bw_static_audit.md) | Z-Image 单卡 BW P1 静态审计与 P2 基线草案 | 2027-01-02；已被三族真卡验收总账取代（含 FA2 解锁与全链路真卡实测） | [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md) |
| [qwen21_bw_static_audit.md](qwen21_bw_static_audit.md) | Qwen Image 2.1 单卡 BW L0/L1 静态审计与依赖阻塞记录 | 2027-01-02；已被三族真卡验收总账取代（依赖阻塞与融合限制已解除，Alpha 截断等历史坑已记入排障手册） | [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md)、[pitfalls.md](../../../docs/hygon_bw/pitfalls.md) |
