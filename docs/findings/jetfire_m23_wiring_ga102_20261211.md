# Jetfire Triton M2.3（`--base_compute w8a8_jetfire` CLI/训练器接线）GA102 端到端实测（2026-12-11）

状态：阶段快照（GA102 20 GiB CLI/训练器冒烟验收通过：250 项单测全绿；真实 `train.py` Krea-2 13B 6 步 eager BF16 训练零 OOM 跑通，`lora_patched=196`、`module_replaced=28` 覆盖全 224 个主块线性层，释放 `24.31 GB` 原权重为 `12.17 GB` INT8 载荷，`swap=0` 峰值分配 `15.7 GiB`、稳态 `8.60–8.88 s/step`，落盘 LoRA 全部 196 组非零更新且元数据仅写 `ss_base_compute="w8a8_jetfire"`；本轮保持 Scope A1 不改 WebUI 与 `networks/`）

## 1. 背景与接线边界

承接 [Jetfire Triton M2.2 实测报告](jetfire_triton_m22_ga102_20261211.md)，M2.3 以「零侵入 `networks/` 与 `_vendor/`、默认 BF16 零开销、先 CLI 后 WebUI（Scope A1）」为原则完成训练器端到端接线（接口契约见 [Jetfire Triton M2.3 实验文档](../experimental/jetfire-triton-m23.md)）：
- **生命期挂接**：`library/training/model_loading.py` 在 `krea2_raw` 启用 `w8a8_jetfire` 时先于 CPU 装载 BF16 底模防止首包显存溢出；`network.apply_to` 之后由 `TrainingBootstrap.maybe_apply_jetfire_base` 调用 `library/quantization/jetfire_wiring.py::apply_jetfire_to_training_model`，在设备上逐层打包冻结权重（注册 `persistent=False` buffers `_jetfire_codes` / `_jetfire_scale_bits`）、接管 `lora.org_forward` 并释放原生权重存储，未挂 LoRA 的主块线性层由 `replace_linear_with_jetfire_triton` 就地替换。
- **范围控制**：仅对 `anima` 与 `krea2_raw` 开放 `runtime_base_compute`；与 `block_swap_transfer_dtype=int8` 严格互斥；`blocks_to_swap>0` 与 `torch_compile=True` 发预检警告；**未改动 `web/` 前端下拉、`networks/` 及 `custom_nodes/*/_vendor/`**，待后续 400 步长程出图质量验收后决定是否开放 WebUI。

## 2. 环境快照与证据目录

- **采样时间**：`2026-12-11T11:01:23+08:00`（`tasks.py env-snapshot`）
- **源码基线**：分支 `codex/jetfire-m23-wiring`（基于 `dev @ 9835f9ee`）
- **软件栈**：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`、Driver `580.196.07`
- **硬件状态**：GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCIe `00000000:04:00.0`，测前占用 `48 / 20480 MiB`，`31 °C`，`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`）
- **原始证据目录**（未受 Git 跟踪）：`output/tests/jetfire_m23_wiring_ga102_20261211/`（含 `env_snapshot.txt`、`pytest_cuda.log`、`smoke_dataset.toml`、`smoke_train.toml`、`train_smoke.log`、`smoke_out/krea2_jetfire_smoke*.safetensors`）

## 3. 单测验证（CPU + CUDA 全量）

执行 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 timeout 180 .venv/bin/python -m pytest tests/test_jetfire_m23_wiring.py tests/test_jetfire_triton.py tests/test_jetfire_triton_m22.py tests/test_training_compat_matrix.py tests/test_compat_unverified_policy.py -q`：
- **结果**：**`250 passed in 97.04s`**（0 失败、0 skip），完整覆盖 CLI/TOML schema 解析、`compat_matrix` 允许/警告/互斥与 strict 白名单门禁、DoRA 与已编译模型拒绝、CPU/CUDA 打包、真实 `LoRANetwork` 5 步训练与原生 BF16 模型回载、`bootstrap` 接线及未启用族 no-op 保护。

## 4. 真实 `train.py` Krea-2 13B 端到端冒烟实测

- **运行配置**：基于 `configs/methods/krea2_lora.toml`（真实 `krea2_raw_bf16.safetensors` + `post_image_dataset/lora` 60 张真图缓存，plain LoRA `rank=16, alpha=8.0`，`AdamW fused=True`，`gradient_checkpointing=True`），显式设置 `base_compute="w8a8_jetfire"`、`jetfire_mode="bidirectional_int8"`、`jetfire_scope="main_blocks"`、`jetfire_backward_scale="fp32"`、`torch_compile=false`、`blocks_to_swap=0`、`attn_mode="torch"`、`max_train_steps=6`。
- **关键观测指标**：
  - **挂载覆盖与显存压缩**：`[jetfire] mode=bidirectional_int8 scope=main_blocks scale_format=e8m0 backward_scale_format=fp32 lora_patched=196 module_replaced=28 skipped=40 freed_base_bytes=24310185984 packed_bytes=12166963200`（全部 224 个主块线性层就绪，静态线性权重减半约 `11.31 GiB`）。
  - **训练态显存与速度**：`blocks_to_swap=0` 常驻跑通 GA102 20 GiB 显卡，`cuda/max_memory_allocated_gb=15.7`、`cuda/max_memory_reserved_gb=16.1`、`cuda/memory_allocated_gb=13.2`；首步含多桶 JIT 热身后稳态 `recent_s_per_step = 8.60 / 8.74 / 8.88 s/step`，`avr_loss` 自 `0.207` 降为 `0.183`。
  - **落盘权重与元数据检验**：`smoke_out/krea2_jetfire_smoke.safetensors` 共 `588` 个张量（`196` 组 `lora_up`/`lora_down`/`alpha`），`196/196` 组 `lora_up` 全部非零更新（均值 L2 范数 `0.098936`，`lora_down` `2.309368`）；`ss_base_compute="w8a8_jetfire"`、`ss_model_family="krea2_raw"`，未混入 `ss_convrot_group_size`。

## 5. 边界与后续演进

- **未覆盖项**：本轮 6 步冒烟仅验证真实训练管线端到端可执行与梯度更新链路闭环，尚未执行 400 步 Dr.Relax 收敛与出图评测，未测 `blocks_to_swap > 0` / `torch_compile=True` 组合，也未向 WebUI 暴露前端选项。
- **下一步**：可在 `dev` 上按普通命令复现 400 步 Krea-2 实训对比 BF16/AQLoRA v2 的真实出图质量，达标后再补 WebUI 接线与提示摘要。
