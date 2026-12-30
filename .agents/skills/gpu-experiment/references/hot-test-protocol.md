# GPU 热测协议

按 [Skill 中的测试类型](../SKILL.md)取用字段。调试只需定位现场；下列完整环境和对照项用于正式报告。历史数字缺字段时标明缺失及其影响。

## 查历史

按模型族、物理卡、分辨率、精度和目标指标查[专题索引](../../../../docs/findings/README.md)。先读文首勘误和后续轮次。若已有记录能回答问题，引用其适用条件即可。需要新测时写一句问题，列出有意改变的因素及通过或停止条件。要把收益归给单一因素时，单独设置仅改变该项的对照。

## 确认运行环境

在计划运行的 checkout 和解释器环境执行 `.venv/bin/python tasks.py env-snapshot`，可将 Markdown 输出贴入记录。按物理卡筛选并保存到已创建的运行目录可用 `.venv/bin/python tasks.py env-snapshot -- --gpu 0 --json --out <运行目录>/env_snapshot.json`。默认保留已有文件；未取到的值在 JSON 中为 `null`。

快照是单一时点的读数。黄灯提示核对负载下的链路及已有进程，实际 rank 映射、生效配置和统计窗口仍由该轮日志确认。需要手工核查时可用下列命令。

```bash
git rev-parse HEAD
git status -sb
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,clocks.sm,temperature.gpu,memory.used,memory.total --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv
.venv/bin/python -c 'import sys, torch; print(sys.version, torch.__version__, torch.version.cuda)'
```

- 限定可见设备时设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，核对获配 GPU 的 UUID、总显存和 bus ID。多卡记录每个 rank 映射。历史上按默认 CUDA 顺序曾误选 GTX 1050；桌面进程也会抬高利用率，应连同计算进程和占用显存复核资源门结果。[GPU L2 跑测记录 §13](../../../../docs/findings/compat_unverified_audit_20261109.md)
- 对搬运敏感的基准在负载窗口内再读链路，区分当前与最大值。50HX 有 Gen1 ×4、×8、×16 三种现场；同 UUID 的 ×4/120 W 与 ×8/225 W 两轮都跑了 swap20，步时分别为 11.3443 和 5.8460 秒。引用该差值时要同时注明链路和功耗墙。[MOSS 历史回审](../../../../docs/findings/moss_historical_measurements_audit_20261020.md)
- 记录 Python、PyTorch、构建所用 CUDA 和驱动；工作树有差异时保存与实验有关的补丁或指纹。遵循[现有授权与磁盘预算](../../../../docs/guidelines/authorization_tiers.md)，占用中的训练和服务按现场记录处理。

## 控制变量并执行

为本轮创建唯一运行路径，保留启动命令、合并配置和启动日志。记录实际模型/权重、缓存身份、样本/bucket、有效精度、swap、checkpoint 和 compile。`sm<80` 的普通 BF16 请求可能改成 FP16；NF4 外层 BF16 与 Krea 内层 FP16 分开填。

性能测试预先约定排除的冷启动/编译步、稳态区间、计时边界、重复次数及预算。单步 profiler 显式写 `--profile_steps 3-3`，单写 `3` 会扩展到 `3-5`。该钩子的区间不含取 batch 和步末全部收尾；完整步耗时另用正常训练的墙钟。nsys 先核对 CUPTI kernel 表确有事件。保留采样失败的退出状态。[探针口径审计](../../../../docs/findings/krea2_nf4_profile_audit_20261112.md) · [CUPTI 实例](../../../../docs/findings/nsys_ncu_pytorch_cupti_20261109.md)

### 独立脚本与长训前硬门禁

- **禁止手写训练前向/FlowMatch 数学**：独立消融或基准脚本优先复用 `train.py`；必须脱离 CLI 时，直接调用族级单一事实源（如 `forward_for_loss`、`mix_latents`、`velocity_target`、`sample_*_flow`），严禁裸调 `model(..., sigma)` 绕过时间步量纲缩放（例如 MOSS 为 `sigma * 1000`）。
- **第 0 步绝对锚点门禁（fail-closed）**：进入多百/千步长训前，用固定样本与正式 `train.py` 首步 loss 或 `forward_for_loss` 对账（MOSS 常规 `eval@0` 约 `0.3–0.9`，偏差 `> 0.05` 或量级异常直接 `sys.exit(1)`）。严禁仅凭“曲线单调下降 + `nonfinite=0`”放行长跑。
- **过夜/多臂长跑分段质检**：首臂跑到早期节点（如 `step 50–200`）先核对 loss 量级、相对历史已验收同数据集 checkpoint 的 `||ΔW||` 比值与方向余弦（`> 2×` 或 `cos < 0.2` 立即告警停跑），必要时附单张带 `base` 对照的预览图后再放行后续长臂。

## 收集证据

各臂分别记起止时间、退出码、实际步数、有效更新、预热/统计区间、指标原始量及单位。多卡关联各 rank 的输出。OOM、NaN、Xid、超时或中断，写清首次出现的步、阶段、当时卡态和仍能使用的观测。日志、JSON/CSV、有效配置及生成物保留在运行目录。

## 归档与裁定

将记录追加到原专题。用[记录模板](record-format.md)选择简记或正式报告；引用可追溯的路径。按[证据规则](evidence-rules.md)分别裁定运行、数值、质量和性能。如果只有某条旧推论失效，在该页标出具体句子；保留同页其余观测与失败数据。
