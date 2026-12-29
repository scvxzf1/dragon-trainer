// 运行时编译、精度、缓存、路径与保存格式帮助：核对自 adaptive_runtime/、bootstrap.py、family_registry.py、compat_matrix.py。
export const FIELD_HELP_RUNTIME_ZH = {
  torch_compile: {
    version: 2,
    summary: '启用 PyTorch torch.compile 编译训练图，预热后通常显著加速每步训练。',
    recommendation: 'Anima / Krea-2 / Qwen 2.1 跑长训建议开启；只跑几十步热测或遇到 Triton 报错时关闭。',
    cautions: [
      '首次启动和遇到新分辨率桶会经历编译耗时；必须与 adaptive_precision 中的 FP16 模式保持互斥（不能同时开）。',
    ],
    constraints: [
      { text: 'Z-Image 不支持编译，请保持关闭。', families: ['z_image'] },
      { text: 'MOSS-Image 支持块级编译，Inductor 模式请选 default。PP v0 下请关闭编译。', families: ['moss_image'] },
    ],
    relatedKeys: ['compile_dynamic_seq', 'compile_block_scope', 'compile_inductor_mode', 'adaptive_precision'],
  },
  compile_dynamic_seq: {
    version: 2,
    summary: '把编译图的序列维度标为动态，避免多分桶分辨率每次切桶都重新编译。',
    recommendation: '开启多分桶训练 Anima 或 Qwen 2.1 时建议开启；Krea-2 会自动强制关闭。',
    constraints: [
      { text: 'Krea-2 用固定双图会自动关掉，Z-Image 不支持编译。', families: ['krea2_raw', 'z_image'] },
      { text: 'MOSS-Image 开启 torch_compile 后可用动态序列编译，分带编译 compile_seq_bands 需保持关闭。', families: ['moss_image'] },
    ],
    relatedKeys: ['torch_compile', 'compile_seq_bands'],
  },
  compile_seq_bands: {
    version: 2,
    summary: 'Anima 专用实验项：按序列长度区间拆分多张编译图，默认关闭。',
    recommendation: '保持关闭（false），目前并无普遍提速证据且会明显拖慢首次编译时间。',
    constraints: [
      { text: '仅限 Anima，需同时开启 torch_compile 与 compile_dynamic_seq。', families: ['anima'] },
    ],
    relatedKeys: ['torch_compile', 'compile_dynamic_seq'],
  },
  qwen_nf4_compile_experiment: {
    version: 2,
    summary: 'Qwen-Image 2.1 Edit 专属的 NF4 + torch.compile 受限实验开关，默认关闭。',
    recommendation: '日常训练保持关闭；仅按既定实验配方（BF16 + rank/alpha 16 + torch + full ckpt + swap 24）复现时开启。',
    guidance: [
      { title: '实验配套要求', paragraphs: ['要求 Qwen-Image 2.1 Edit 任务、mixed_precision/base_compute=bf16、标准 LoRA rank=alpha=16、attn_mode=torch、完整检查点、24 块 BF16 foreach 交换，以及 compile_block_scope=all（关闭动态序列与分带）。'] },
    ],
    constraints: [
      { text: '仅面向 qwen_image_2_1 edit 路径，T2I 与其他模型族不支持。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['base_compute', 'attn_mode', 'network_dim', 'network_alpha', 'gradient_checkpointing', 'blocks_to_swap'],
  },
  activation_memory_budget: {
    version: 2,
    summary: '编译模式下 AOT 分割器的激活显存预算（0.0–1.0，默认 1.0 全保存）。',
    recommendation: '保持 1.0；当关闭了 gradient_checkpointing 但开编译刚好差一点显存时，降到 0.5–0.7 让编译器重算部分节点省显存。',
    examples: [
      { value: '1.0', label: '全保存激活换取最快速度（默认）' },
      { value: '0.5 ~ 0.7', label: '不开完整检查点时适度折中激活显存' },
    ],
    cautions: [
      '一旦开启 gradient_checkpointing，此项会被自动忽略。',
    ],
    relatedKeys: ['torch_compile', 'gradient_checkpointing'],
  },
  train_adaln: {
    version: 2,
    summary: '是否把时间步调制层（adaln_up_*）一起纳入 LoRA 训练范围，默认关闭。',
    recommendation: '绝大多数配方保持关闭；做强风格迁移或发现整体节奏/对比度带不动时可开启（通常配 adaln_rank=16）。',
    cautions: [
      '会增加显存占用与保存权重体积；冻结 DiT 的方法（Soft Tokens / EasyControl）上不生效。',
    ],
    constraints: [
      { text: 'Qwen-Image 2.1 与 MOSS-Image 暂不支持 train_adaln。', families: ['qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['network_dim'],
  },
  compile_block_scope: {
    version: 2,
    summary: '选择编译常驻 GPU 的块（resident），还是连同块交换的块一并编译（all）。',
    recommendation: '一般用默认 resident 即可；开启块交换时，只有确认该模型族兼容并想压榨吞吐时试 all。',
    options: [
      { value: 'resident', when: '只编译常驻 GPU 的模型块（默认最稳，无交换时即覆盖全部块）。' },
      { value: 'all', when: '连同交换块一起编译。' },
    ],
    relatedKeys: ['torch_compile', 'blocks_to_swap'],
  },
  compile_inductor_mode: {
    version: 2,
    summary: 'PyTorch Inductor 优化档位（默认 default）。',
    recommendation: '保持 default 即可；仅在 Anima 不用块交换且愿意接受极长首编时间时试 reduce-overhead 或 max-autotune。',
    options: [
      { value: 'default', when: '通用推荐档（Krea-2 与 Qwen 2.1 唯一支持项）。' },
      { value: 'reduce-overhead', when: 'Anima 无块交换时启用 CUDA Graph 降调度开销。' },
      { value: 'max-autotune', when: 'Anima 长训前自动搜寻最优矩阵内核（编译极慢）。' },
      { value: 'max-autotune-no-cudagraphs', when: 'Anima 开启自动调优但关闭 CUDA Graph（配合块交换用）。' },
    ],
    constraints: [
      { text: 'Krea-2 与 Qwen-Image 2.1 仅支持 default 模式。', families: ['krea2_raw', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['torch_compile', 'blocks_to_swap'],
  },
  cache_llm_adapter_outputs: {
    version: 2,
    summary: '是否把 Anima 文本投影 LLM adapter 的输出也写进缓存，减少前向重复计算。',
    recommendation: '按方法配置默认即可；用 FEI 路由或先验保留时需开启，只有直接微调文本投影（train_llm_adapter）时关闭。',
    cautions: [
      '与 train_llm_adapter 互斥；更换文本或投影权重后需重建缓存。',
    ],
    relatedKeys: ['use_text_cache', 'router_source'],
  },
  masked_loss: {
    version: 2,
    summary: '训练损失是否按图片蒙版加权（白色区域权重大、黑色区域忽略）。',
    recommendation: '做局部主体、防背景污染时配合数据集蒙版配置开启；不用遮罩请同时把子集 mask_mode 设为 none。',
    cautions: [
      '即便关闭本项，只要数据集读取到了外部或 Alpha 蒙版，部分路径仍会按遮罩加权；彻底停用请在数据集子集选“不使用蒙版”。',
    ],
    advanced: [
      { title: '面积归一化方式', paragraphs: ['mask_loss_normalize 默认按整图平均；设为 foreground_mean 时按前景蒙版面积归一化，空蒙版自动回退防除零。'] },
    ],
    constraints: [
      { text: 'Qwen-Image 2.1（文生图/编辑）的 masked_loss 属于 C1（未验证）。预检在 warn（默认）或 allow 下仅告警，在 strict 下拦截。按区域加权需要有效蒙版，未提供蒙版时按整图取平均。', families: ['qwen_image_2_1'] },
      { text: 'MOSS-Image 支持按蒙版加权。请为训练图片提供有效蒙版，并保持 inverted_mask_prior_weight=0。PP v0 下请关闭 masked_loss。', families: ['moss_image'] },
    ],
  },
  mixed_precision: {
    version: 2,
    summary: '训练主计算混合精度（bf16 / fp16 / no=FP32）。',
    recommendation: 'RTX 30/40/50 系、A100/H100 等显卡统一选 bf16；V100 等旧卡跑 Anima/MOSS 可选 fp16（或配合自适应精度）。',
    options: [
      { value: 'bf16', when: 'Ampere (sm80+) 及更新架构显卡的标准选择，数值稳定无需缩放。' },
      { value: 'fp16', when: 'V100/Turing (sm<80) 等老卡使用，注意梯度缩放与溢出控制。' },
      { value: 'no', when: '关闭混合精度全 FP32 计算（显存翻倍，仅排查数值用）。' },
    ],
    constraints: [
      { text: 'Krea-2 NF4 外层要求 bf16；Qwen 2.1 仅常规支持 bf16，Z-Image 常态要求 bf16。', families: ['krea2_raw', 'qwen_image_2_1', 'z_image'] },
    ],
    relatedKeys: ['precision_preference', 'adaptive_precision', 'base_compute'],
  },
  adaptive_precision: {
    version: 2,
    summary: '自适应精度策略：让旧卡自动退回原生 FP16 AMP 或 FP16/FP32 精度岛屿模式。',
    recommendation: '新卡保持 off；V100/2080Ti 等无 BF16 卡可开 auto 或显式选 native_fp16 / fp16_fp32。',
    options: [
      { value: 'off', when: '关闭自适应，直接使用 mixed_precision 设置（默认）。' },
      { value: 'auto', when: '按 GPU 架构自动选择（sm80+→BF16，sm60/70→FP16 路径）。' },
      { value: 'native_fp16', when: '单卡 Anima 或 Krea-2 原生 FP16 AMP + 残差保护。' },
      { value: 'fp16_fp32', when: '开启实验性 FP16/FP32 混合岛屿模式。' },
    ],
    guidance: [
      { title: '岛屿/FP16 模式前置要求', paragraphs: ['要求单进程标准 LoRA、开启完整 gradient_checkpointing、workers=0、磁盘双缓存，并关闭 compile / 预览 / 验证与 NF4。'] },
    ],
    constraints: [
      { text: '支持 anima、krea2_raw 与 z_image；Qwen-Image 2.1 与 MOSS-Image 不支持。', families: ['qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['mixed_precision', 'adaptive_fp32_modules', 'adaptive_loss_scale', 'adaptive_oom_retry'],
  },
  adaptive_fp32_modules: {
    version: 2,
    summary: '在 fp16_fp32 精度岛屿模式下，强制保持 FP32 计算的模块名列表或通配符。',
    recommendation: '一般保持空数组 []；仅在特定投影层出现溢出时按完整路径加进来，如 ["blocks.0.*"]。',
    examples: [
      { value: '[]', label: '不额外指定模块，仅使用默认残差保护（默认）' },
      { value: '["blocks.0.*"]', label: '把第 0 块投影保留为 FP32' },
    ],
    cautions: [
      '只用于 fp16_fp32（native_fp16 须留空）；写错模块名匹配不到会直接报错而不是跳过。',
    ],
    relatedKeys: ['adaptive_precision'],
  },
  adaptive_loss_scale: {
    version: 2,
    summary: 'FP16 动态梯度缩放器的初始倍率（默认 1024.0），防止小梯度下溢归零。',
    recommendation: '保持默认 1024；若刚开训前几步频繁出现缩放溢出降档，可先调低到 512 或 256。',
    examples: [
      { value: '1024', label: '标准初始梯度缩放倍率（默认）' },
      { value: '256 ~ 512', label: '易溢出的实验降低初始倍率起步' },
    ],
    relatedKeys: ['adaptive_precision', 'debug_finite_checks'],
  },
  adaptive_oom_retry: {
    version: 2,
    summary: '在支持的 FP16 路径遇到 CUDA OOM 时，自动重启子进程并增加交换块重试。',
    recommendation: '一般关闭、直接填稳妥的 blocks_to_swap；无人值守盲探显存边界时才开启。',
    cautions: [
      '要求单进程、整数 seed、梯度累积=1、workers=0；每次重试只会加大 blocks_to_swap，不会降精度。',
    ],
    constraints: [
      { text: '不支持 BF16/FP32/off、Krea-2 原生 FP16、Qwen-Image 2.1 与 MOSS-Image。', families: ['krea2_raw', 'qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['adaptive_precision', 'adaptive_oom_retry_max_attempts', 'adaptive_oom_retry_max_swap', 'adaptive_oom_retry_timeout'],
  },
  adaptive_oom_retry_max_attempts: {
    version: 2,
    summary: 'OOM 监督器的最大尝试总次数（含首轮，范围 1–16，默认 4）。',
    recommendation: '保持默认 4（首轮 + 最多 3 次递增重试）；填 1 表示不重试。',
    examples: [
      { value: '4', label: '首轮失败后最多再换更大 swap 重试 3 次（默认）' },
    ],
    relatedKeys: ['adaptive_oom_retry', 'adaptive_oom_retry_max_swap'],
  },
  adaptive_oom_retry_swap_increment: {
    version: 2,
    summary: 'OOM 重试计划每次增加的起步交换块步长（默认 2，后续按指数递增）。',
    recommendation: '保持默认 2；想更激进拉开显存余量设 4。',
    examples: [
      { value: '2', label: '以 2 块为单位做指数递增探测（默认）' },
    ],
    relatedKeys: ['adaptive_oom_retry', 'adaptive_oom_retry_max_attempts', 'adaptive_oom_retry_max_swap'],
  },
  adaptive_oom_retry_max_swap: {
    version: 2,
    summary: 'OOM 重试允许加到的最高交换块数；0 表示按模型总上限自适应封顶。',
    recommendation: '保持 0（自动封顶）；如果主机 RAM 不多想避免交换过多，填一个明确数字如 16。',
    examples: [
      { value: '0', label: '自动受模型总上限与物理内存上限限制（默认）' },
      { value: '16', label: '最多交换到 16 块' },
    ],
    relatedKeys: ['adaptive_oom_retry', 'blocks_to_swap'],
  },
  adaptive_oom_retry_timeout: {
    version: 2,
    summary: 'OOM 监督器单个子进程的最长运行时限（秒，默认 3600）。',
    recommendation: '按实际训练耗时设：短跑保持 3600（1 小时），中长训调到 14400 或更高避免跑一半被掐掉。',
    examples: [
      { value: '3600', label: '1 小时超时（默认，包含加载和完整训练过程）' },
    ],
    cautions: [
      '超时计的是整个 worker 生命期（不只是启动），到时强制终止且不触发后续重试。',
    ],
    relatedKeys: ['adaptive_oom_retry', 'adaptive_oom_retry_max_attempts'],
  },
  precision_preference: {
    version: 2,
    summary: 'UI 友好的训练计算精度入口，会自动同步底层的 mixed_precision。',
    recommendation: '30/40/50 系及更新卡直接选 bf16；老卡选 fp16；需要全精度排障再选 fp32。',
    options: [
      { value: 'bf16', when: '主力推荐，稳定且省显存。' },
      { value: 'fp16', when: '无 BF16 硬件支持的老卡。' },
      { value: 'fp32', when: '关闭混合精度全精度跑（等效 mixed_precision=no）。' },
    ],
    relatedKeys: ['mixed_precision', 'adaptive_precision'],
  },
  vae_chunk_size: {
    version: 2,
    summary: '共享 VAE 空间卷积切块大小（像素空间切片，可选 16/32/64/128，默认 64）。',
    recommendation: '保持默认 64；在 VAE 编码/预览解码报显存不足时降到 32 或 16。',
    examples: [
      { value: '64', label: '平衡分块大小（默认）' },
      { value: '16 ~ 32', label: '大幅压低共享 Qwen VAE 编码解码显存峰值' },
    ],
    relatedKeys: ['vae', 'vae_disable_cache', 'use_vae_cache'],
  },
  vae_disable_cache: {
    version: 2,
    summary: '禁用共享 Qwen VAE 前向卷积内部的临时缓存（不是磁盘 latent 缓存开关）。',
    recommendation: '保持 true（省显存且适合多分辨率图预处理）。',
    relatedKeys: ['vae_chunk_size', 'use_vae_cache'],
  },
  use_vae_cache: {
    version: 2,
    summary: '训练期直接读取磁盘上的预计算图像 latent 缓存（不在线加载 VAE）。',
    recommendation: '始终保持 true；修改了分辨率、裁切或换用新 VAE 后重新跑预处理即可。',
    cautions: [
      '各模型族的 latent 缓存互不兼容（除 Anima 与 Krea-2 共用同款 VAE）。',
    ],
    constraints: [
      { text: 'MOSS-Image 与 Qwen Edit 强制要求开启磁盘 VAE 缓存。', families: ['moss_image', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['vae', 'skip_cache_check', 'adaptive_precision'],
  },
  use_text_cache: {
    version: 2,
    summary: '训练期直接读取磁盘上的预计算文本条件缓存（省下文本编码器显存）。',
    recommendation: '常规训练保持 true（Preprocess-first 架构依赖它）；改了标注、keep_tokens 或分隔符后记得重跑 TE 预处理。',
    constraints: [
      { text: 'MOSS-Image 与 Qwen Edit 强制要求开启磁盘 TE 缓存。', families: ['moss_image', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['qwen3', 'cache_llm_adapter_outputs', 'skip_cache_check'],
  },
  skip_cache_check: {
    version: 2,
    summary: '启动训练时跳过磁盘缓存逐条核验以加快冷启动（默认 true）。',
    recommendation: '刚换过图片、标注、keep_tokens 或模型族时先设为 false 跑一次核验；确定缓存齐全后开回 true 秒启。',
    relatedKeys: ['use_vae_cache', 'use_text_cache'],
  },
  use_custom_down_autograd: {
    version: 2,
    summary: '历史遗留开关，当前 LoRA 工厂已废弃并忽略此参数。',
    recommendation: '保持 false，不要指望它省显存或改变梯度。',
    relatedKeys: ['mixed_precision', 'adaptive_precision'],
  },
  log_every_n_steps: {
    version: 2,
    summary: '每多少步向 TensorBoard / 界面写入一次 Loss 等训练标量（默认 2）。',
    recommendation: '短训或需要细看 Loss 波动保持 1–2；几万步超长训可改成 10–20 减轻 IO 负担。',
    examples: [
      { value: '2', label: '每 2 步记一次指标（默认）' },
      { value: '10', label: '长训降频记录以精简日志体积' },
    ],
    relatedKeys: ['sample_every_n_steps', 'save_every_n_epochs'],
  },
  dataloader_pin_memory: {
    version: 2,
    summary: '让 DataLoader 把加载的批次数据锁在主机页内存中以加速 CPU→GPU 传输。',
    recommendation: 'GPU 训练保持 true 即可；仅在主机内存极紧或怀疑加载卡死时临时关闭。',
    relatedKeys: ['persistent_data_loader_workers', 'max_data_loader_n_workers'],
  },
  persistent_data_loader_workers: {
    version: 2,
    summary: '跨 epoch 复用数据加载子进程，省去每轮重启进程开销（仅 workers > 0 时有效）。',
    recommendation: '开了多线程加载且要跑多轮时保持 true；排查文件句柄/内存泄露或 workers=0 时关闭。',
    constraints: [
      { text: '启用双卡 PP 或自适应精度等严格合同时通常要求设为 false。', families: ['anima', 'krea2_raw', 'moss_image'] },
    ],
    relatedKeys: ['max_data_loader_n_workers', 'adaptive_oom_retry'],
  },
  pretrained_model_name_or_path: {
    version: 2,
    summary: 'DiT 底模权重路径或文件夹，须与当前所选 model_family 匹配。',
    recommendation: '在全局模型设置维护常用模型路径直接选取；离线预量化 mixed-NF4 与 QTIP 1MAD（`.safetensors`，支持 Krea-2 / Z-Image / Qwen Image 2.1 / MOSS-Image；四族均已通过 GA102 完整权重真机冒烟及 inference.py 独立推理接入，其中 Krea-2 完成 400 步质量对照与 `blocks_to_swap=12` 验证）直接填在此处即可由文件头自动识别，并保持 `base_compute=bf16`；Krea-2 选用 `base_compute=nf4` 时则使用自包含 NF4 v2 权重或在线量化。',
    relatedKeys: ['model_family', 'base_compute', 'qwen3', 'vae'],
  },
  qwen3: {
    version: 2,
    summary: '文本编码器权重路径（注意不同模型族对应的是不同编码器，不能互换）。',
    recommendation: 'Anima / Z-Image 用 Qwen3，Qwen 2.1 用 Qwen3-VL，MOSS 用 Qwen3.5 9B，支持 ComfyUI W4A8 单文件。换模型后重建文本缓存。',
    constraints: [
      { text: '使用 ComfyUI W4A8 时，请保留 ComfyUI/comfy/text_encoders/qwen35_tokenizer，或把配套分词器放入权重旁的 tokenizer 目录。', families: ['moss_image'] },
    ],
    relatedKeys: ['model_family', 'use_text_cache'],
  },
  vae: {
    version: 2,
    summary: '图像与 latent 之间编解码使用的 VAE 权重路径。',
    recommendation: '按模型族选择配套 VAE（Anima 与 Krea-2 共用，Z-Image 与 Qwen 2.1 各用专属 VAE）；更换后须重跑 VAE 缓存。',
    relatedKeys: ['model_family', 'use_vae_cache', 'vae_chunk_size'],
  },
  vocab_pack_path: {
    version: 2,
    summary: '可选的 Anima 词表包路径（用于绑定文本缓存摘要指纹）。',
    recommendation: '平时留空即可；仅当使用扩展词表包且希望切换时自动使旧 TE 缓存失效才填。',
    constraints: [
      { text: '仅面向 anima 模型族。', families: ['anima'] },
    ],
    relatedKeys: ['use_text_cache', 'qwen3'],
  },
  output_dir: {
    version: 2,
    summary: '命令行运行时的权重输出目录；WebUI 运行时会自动托管到对应任务的独立文件夹。',
    recommendation: 'WebUI 中无需修改这里（去全局设置改工作根目录）；CLI 运行才需要手动指定实验目录。',
    relatedKeys: ['output_name'],
  },
  output_name: {
    version: 2,
    summary: '最终导出的适配器权重文件名前缀（例如 anima_lora）。',
    recommendation: '建议用“角色或风格名 + 算法 + 版本”的英文下划线格式（如 alice_lora_v1），避免中文路径或斜杠。',
    examples: [
      { value: 'char_a_lora_v1', label: '清晰易辨识的实验输出文件名前缀' },
    ],
    relatedKeys: ['output_dir', 'save_model_as'],
  },
  save_model_as: {
    version: 2,
    summary: '适配器权重的保存文件格式（默认 safetensors）。',
    recommendation: '无特殊兼容性需要，始终用 safetensors（安全、零代码执行风险且 ComfyUI 等下游原生读取）。',
    options: [
      { value: 'safetensors', when: '通用推荐格式（默认）。' },
      { value: 'ckpt', when: '下游旧版加载器明确要求 ckpt 格式时。' },
      { value: 'pt', when: '下游脚本明确读取原生 .pt 状态字典时。' },
    ],
    relatedKeys: ['save_precision', 'checkpointing_epochs'],
  },
  save_precision: {
    version: 2,
    summary: '保存出来的权重文件数值精度（仅影响导出体积与精度，不改变训练时精度）。',
    recommendation: '通常与训练保持一致选 bf16；需给旧工具加载可选 fp16，追求极致无损导出对照选 float（体积翻倍）。',
    options: [
      { value: 'bf16', when: '主流推荐，半精度兼顾大动态范围（默认）。' },
      { value: 'fp16', when: '目标推理端仅支持 FP16 时。' },
      { value: 'float', when: '导出全精度 FP32 权重做合并或精算对照。' },
    ],
    relatedKeys: ['mixed_precision', 'save_model_as', 'checkpointing_epochs'],
  },
};
