// 进阶实验、缓存复用、IP/PE-LoRA/Soft Tokens/EasyControl/SPD 参数帮助：核对自 networks/methods/、defaults.js、runtime_prepare.py。
export const FIELD_HELP_ADVANCED_ZH = {
  path_pattern: {
    version: 2,
    summary: '按相对路径 glob 规则过滤要训练的图片，* 表示全选，支持 | 组合多条规则。',
    recommendation: '训练全目录保持 *；只想挑特定子文件夹或关键词图片时用 | 拼接模式（如 char_a/*|char_b/*）。',
    examples: [
      { value: '*', label: '包含该数据集目录下的全部图片（默认）' },
      { value: 'char_a/*|char_b/*', label: '只训练 char_a 与 char_b 两个子目录' },
      { value: '*portrait*', label: '只包含文件名或路径带 portrait 的图片' },
    ],
    relatedKeys: ['dataset_config'],
  },
  use_cmmd: {
    version: 2,
    summary: '验证阶段生成样本并用 PE-Core 视觉特征测算与验证集的 CMMD 分布距离。',
    recommendation: '日常快速训保持关闭（需下载/跑完整采样较慢）；做严谨定量评测且验证集有一定数量时开启。',
    cautions: [
      'CMMD 与普通的 FM-MSE 验证指标量纲完全不同，切换后不能拿两者的数值高低直接对比。',
    ],
    relatedKeys: ['validation_split', 'validation_seed'],
  },
  use_chimera_hydra: {
    version: 2,
    summary: '启用 Chimera 双路由专家结构（内容专家 + 频率/噪声时间专家）。',
    recommendation: '需要运行 Chimera 方法时开启，普通 LoRA 保持关闭。',
    constraints: [
      { text: '仅支持 anima，且要求 shared_A、逐层路由与 input 路由轴，不能用于普通 merge。', families: ['anima'] },
    ],
    relatedKeys: ['num_experts_content', 'num_experts_freq', 'use_moe_style', 'route_per_layer', 'router_source'],
  },
  num_experts_content: {
    version: 2,
    summary: 'Chimera 内容专家池中的专家数量（默认 4，须 > 0）。',
    recommendation: '一般保持默认 4；素材主题跨度极大再增至 6–8，小数据集可减为 2。',
    examples: [
      { value: '4', label: '标准内容专家数量（UI 默认）' },
    ],
    relatedKeys: ['use_chimera_hydra', 'num_experts_freq'],
  },
  num_experts_freq: {
    version: 2,
    summary: 'Chimera 频率专家池中的专家数量（默认 2，须 > 0）。',
    recommendation: '一般保持默认 2（高频细节 / 低频结构分工）或 3，继续加大收益往往不大。',
    examples: [
      { value: '2', label: '标准高低频两专家分工（UI 默认）' },
    ],
    relatedKeys: ['use_chimera_hydra', 'num_experts_content', 'balance_w_freq'],
  },
  balance_w_content: {
    version: 2,
    summary: 'Chimera 内容专家池的负载均衡权重（UI 默认 0.000002 = 2e-6；填 0 关闭）。',
    recommendation: '保持方法默认 2e-6（0.000002）；发现某个内容专家长期零负载可提高到 1e-5–1e-4。',
    examples: [
      { value: '0.000002', label: '轻度防塌缩默认权重（2e-6）' },
      { value: '0', label: '完全关闭内容池均衡约束' },
    ],
    relatedKeys: ['use_chimera_hydra', 'balance_loss_weight', 'balance_w_freq'],
  },
  balance_w_freq: {
    version: 2,
    summary: 'Chimera 频率专家池的负载均衡权重（UI 默认 0.000005 = 5e-6；填 0 关闭）。',
    recommendation: '保持方法默认 5e-6（0.000005）；按需随频率专家占比日志微调。',
    examples: [
      { value: '0.000005', label: '默认频率池均衡权重（5e-6）' },
      { value: '0', label: '完全关闭频率池均衡约束' },
    ],
    relatedKeys: ['balance_loss_weight', 'balance_w_content', 'num_experts_freq'],
  },
  network_content_router_lr_scale: {
    version: 2,
    summary: 'Chimera 内容路由器相对于主学习率的学习率倍率（默认 10.0）。',
    recommendation: '保持默认 10.0（10 倍主学习率）；若发现内容路由权重震荡剧烈可降到 2.0–5.0。',
    examples: [
      { value: '10.0', label: '内容路由器以 10 倍基础学习率更新（UI 默认）' },
      { value: '2.0', label: '较温和的路由器更新倍率' },
    ],
    relatedKeys: ['learning_rate', 'network_freq_router_lr_scale'],
  },
  network_freq_router_lr_scale: {
    version: 2,
    summary: 'Chimera 频率路由器相对于主学习率的学习率倍率（默认 2.0）。',
    recommendation: '保持默认 2.0；频率分工不动时可微升至 5.0。',
    examples: [
      { value: '2.0', label: '频率路由器 2 倍基础学习率（UI 默认）' },
    ],
    relatedKeys: ['learning_rate', 'network_content_router_lr_scale'],
  },
  freq_router_init_std: {
    version: 2,
    summary: 'Chimera 频率路由器输出层的初始化标准差（默认 0.02）。',
    recommendation: '保持默认 0.02，热启动时无需调整此项。',
    examples: [
      { value: '0.02', label: '标准初始分布尺度（UI 默认）' },
    ],
    relatedKeys: ['use_chimera_hydra', 'freq_router_layer_norm', 'seed'],
  },
  freq_router_layer_norm: {
    version: 2,
    summary: 'Chimera 频率路由器输入特征前是否做 LayerNorm（默认 true）。',
    recommendation: '保持开启（true）；热启动已有权重时须与原配置一致。',
    relatedKeys: ['freq_router_init_std', 'use_chimera_hydra'],
  },
  lokr_grouped_delta_backend: {
    version: 2,
    summary: 'LoKr 分组权重增量的前向计算内核实现（默认 triton）。',
    recommendation: 'GPU 训练保持默认 triton（更快）；如果遇到 Triton 编译报错，切到 eager 走标准 PyTorch 算子。',
    options: [
      { value: 'triton', when: 'CUDA 正常训练首选，内核融合加速（默认）。' },
      { value: 'eager', when: 'Triton 报错或排查算子数值对齐时改用普通 PyTorch。' },
    ],
    relatedKeys: ['lokr_grouped_delta_backward_backend'],
  },
  lokr_grouped_delta_backward_backend: {
    version: 2,
    summary: 'LoKr 分组增量的反向求导内核路径（默认 triton_grad_w1_w2_grad_x）。',
    recommendation: '平时保持默认 triton_grad_w1_w2_grad_x 完整梯度内核；遇到 Triton 编译失败时切回 eager。',
    options: [
      { value: 'triton_grad_w1_w2_grad_x', when: '全梯度融合 Triton 内核，吞吐最好（默认）。' },
      { value: 'triton_grad_x', when: '仅输入梯度使用 Triton 内核。' },
      { value: 'triton_grad_w2_partial', when: 'W2 部分梯度走 Triton 内核。' },
      { value: 'triton_grad_w2_grad_x', when: 'W2 与输入梯度同时走 Triton 内核。' },
      { value: 'eager', when: '全走常规 PyTorch 反向传播（排障用）。' },
    ],
    relatedKeys: ['lokr_grouped_delta_backend'],
  },
  rank_dropout: {
    version: 2,
    summary: '训练期随机置零一定比例低秩通道的概率（0–1，0 为关闭）。',
    recommendation: '默认保持 0；小数据集严重过拟合、且想在不改 dim 的情况下加正则时，可试 0.05–0.15。',
    examples: [
      { value: '0', label: '关闭秩通道随机丢弃（默认）' },
      { value: '0.1', label: '每步随机关闭约 10% 低秩通道防死记硬背' },
    ],
    relatedKeys: ['network_dim'],
  },
  cache_fingerprint_mode: {
    version: 2,
    summary: 'WebUI 共享缓存池判断原图/标注是否变动的方式（light 按元信息 / content 校验文件内容）。',
    recommendation: '日常选 light（极快）；如果你常用外部脚本覆盖文件且保留旧修改时间，改选 content 读内容算哈希。',
    options: [
      { value: 'light', when: '按路径、大小与修改时间秒级判断（默认）。' },
      { value: 'content', when: '读取文件内容算校验和，彻底防同时间戳改写漏检。' },
    ],
    relatedKeys: ['force_rebuild_preprocess_cache', 'reuse_dataset_cache_copy'],
  },
  force_rebuild_preprocess_cache: {
    version: 2,
    summary: '本次启动跳过共享缓存池、直接在任务目录全新生成预处理缓存（一次后建议关回）。',
    recommendation: '怀疑缓存串了或想干净重跑时开一次，跑完记得改回 false 恢复共享缓存复用。',
    relatedKeys: ['reuse_text_encoder_cache', 'reuse_vae_latents', 'cache_fingerprint_mode'],
  },
  reuse_dataset_cache_copy: {
    version: 2,
    summary: '从共享缓存池直接挂载/链接缩放图与缓存目录，避免每次复制整套文件（默认 true）。',
    recommendation: '始终保持 true；需要完全独立隔离一份可随便删除的私有拷贝时再关。',
    relatedKeys: ['reuse_text_encoder_cache', 'reuse_vae_latents', 'force_rebuild_preprocess_cache'],
  },
  reuse_text_encoder_cache: {
    version: 2,
    summary: '允许本次运行复用共享缓存池里已存在的文本特征 sidecar（默认 true）。',
    recommendation: '保持开启（true）；修改 caption 或保留规则时，指纹变化会自动未命中并重算，想强行全重算时临时关闭。',
    relatedKeys: ['force_rebuild_preprocess_cache', 'cache_fingerprint_mode', 'model_family'],
  },
  reuse_vae_latents: {
    version: 2,
    summary: '允许本次运行复用共享缓存池里已算好的 VAE 图像 latent（默认 true）。',
    recommendation: '保持开启（true）；分辨率、图内容或 VAE 不变时可直接秒过 VAE 编码。',
    relatedKeys: ['force_rebuild_preprocess_cache', 'vae', 'model_family'],
  },
  max_data_loader_n_workers: {
    version: 2,
    summary: 'PyTorch DataLoader 子进程数上限（可选 0/2/4/8；0 在主进程读数据）。',
    recommendation: '常规训练用 2–4 防止等数据卡住 GPU；如果主机内存紧张、在 Windows/排查读取错误，或走受限模式时设 0。',
    examples: [
      { value: '0', label: '主进程单线程读数据（省内存，AUTO/PP/精度岛屿兼容要求）' },
      { value: '2 ~ 4', label: '常规磁盘多进程预取常用设置' },
    ],
    constraints: [
      'auto_block_swap 与 adaptive_precision（fp16_fp32 / native_fp16）预检目前要求设 0。',
    ],
    relatedKeys: ['persistent_data_loader_workers'],
  },
  seed: {
    version: 2,
    summary: '训练全局随机种子（整数，默认 42），控制数据洗牌与噪声采样顺序。',
    recommendation: '做参数对照实验时固定为 42（或任意整数），只改一个变量对比效果；开 PP / OOM 重试时需填明确整数。',
    examples: [
      { value: '42', label: '默认固定随机种子（UI 默认）' },
    ],
    relatedKeys: ['validation_seed', 'sample_prompts'],
  },
  weight_decay: {
    version: 2,
    summary: 'L2 权重衰减系数（常见 0.01）；普通训练需填在 optimizer_args 里，本字段仅 SPD 配置有效。',
    recommendation: '普通 LoRA 请在 optimizer_args 里写 ["weight_decay=0.01"]；仅跑 SPD 蒸馏配置时直接填这里的 optim.weight_decay。',
    examples: [
      { value: '0.01', label: 'AdamW / SPD 常用权重衰减默认值' },
    ],
    relatedKeys: ['optimizer_args', 'optimizer_type'],
  },
  ip_diagnostics_epochs: {
    version: 2,
    summary: 'IP-Adapter 逐层 gate 范数诊断的输出间隔（轮次；UI 默认 999 等效关闭，0 也表示关闭）。',
    recommendation: '平时保持默认 999（或填 0）免除额外计算；排查 gate 到底有没有学动时临时设为 1。',
    examples: [
      { value: '999', label: 'UI 默认超长间隔（普通训练实际不触发，跳过诊断开销）' },
      { value: '1', label: '每轮输出一次条件分支 gate 诊断信息' },
    ],
    relatedKeys: ['ip_scale', 'gate_lr'],
  },
  contrastive_every_n: {
    version: 2,
    summary: 'Soft Tokens 每隔多少次优化器更新算一次对比损失（整数，默认 1）。',
    recommendation: '默认 1（每步都算）；因为额外负样本前向太拖速度，可放宽到 2–4。',
    examples: [
      { value: '1', label: '每次权重更新都计算对比损失（默认）' },
      { value: '2 ~ 4', label: '降频计算以节省训练耗时' },
    ],
    relatedKeys: ['contrastive_weight', 'contrastive_k', 'gradient_accumulation_steps'],
  },
  contrastive_k: {
    version: 2,
    summary: 'Soft Tokens 每次对比为每张图采样的负标注个数（InfoNCE >= 1，SoftRank >= 2）。',
    recommendation: 'InfoNCE 可从 1–4 起步；SoftRank 必须 >= 2（常设 4）。数值越大显存和步时成倍增加。',
    examples: [
      { value: '1', label: 'InfoNCE 最小可行负样本数（UI 默认）' },
      { value: '4', label: 'SoftRank 或强对比约束常见负样本数' },
    ],
    relatedKeys: ['contrastive_objective', 'contrastive_negative_mode', 'contrastive_weight'],
  },
  contrastive_negative_mode: {
    version: 2,
    summary: 'Soft Tokens 对比学习从哪里挑选不匹配的负文本条件。',
    recommendation: '通用默认选 shuffled；有可靠角色/画师标签索引时用 hard_backoff 找“同作者不同角色”做困难对比效果更锐利。',
    options: [
      { value: 'shuffled', when: '从数据池随机抽不同图的文本（默认，无需身份标签）。' },
      { value: 'jaccard', when: '按 tag 重合度自动降低相似负样本惩罚（温和）。' },
      { value: 'hard', when: '专挑同画师、不同角色的困难负样本（需可靠索引）。' },
      { value: 'hard_backoff', when: '优先同画师不同角色 → 不足则同作品 → 最后随机补齐。' },
    ],
    relatedKeys: ['contrastive_jaccard_alpha', 'contrastive_k', 'cache_llm_adapter_outputs'],
  },
  contrastive_objective: {
    version: 2,
    summary: 'Soft Tokens 对比辅助损失的目标函数（infonce / softrank）。',
    recommendation: '常规优先选 infonce（稳定、配 1 个以上负样本即可）；需要排序梯度再用 softrank（须 k>=2）。',
    options: [
      { value: 'infonce', when: '经典温度缩放交叉熵对比（默认推荐）。' },
      { value: 'softrank', when: '可微排序损失（要求 contrastive_k >= 2）。' },
    ],
    relatedKeys: ['contrastive_tau', 'softrank_method', 'contrastive_k', 'contrastive_weight'],
  },
  contrastive_tau: {
    version: 2,
    summary: 'InfoNCE 对比损失的 softmax 温度（正浮点数，UI 默认 0.5）。',
    recommendation: '保持默认 0.5；想更严厉拉开正负差距降到 0.1–0.2，觉得对比梯度过猛升到 0.8–1.0。',
    examples: [
      { value: '0.5', label: '标准默认对比温度（UI 默认）' },
      { value: '0.2', label: '更尖锐、更严厉拉开困难负样本的差距' },
    ],
    relatedKeys: ['contrastive_objective', 'contrastive_weight', 'softrank_softness'],
  },
  contrastive_weight: {
    version: 2,
    summary: 'Soft Tokens 对比损失占总损失的权重（0 为关闭）。',
    recommendation: '不做对比训练保持 0；开启时通常从极小权重如 0.01–0.05 起步，防止压过主生图损失。',
    examples: [
      { value: '0', label: '关闭对比分支（UI 默认）' },
      { value: '0.02', label: '轻度对比约束常用起步值' },
    ],
    cautions: [
      '开启正权重需配套 caption-index 与 cache_llm_adapter_outputs。',
    ],
    relatedKeys: ['contrastive_warmup_ratio', 'contrastive_every_n', 'cache_llm_adapter_outputs'],
  },
  contrastive_warmup_ratio: {
    version: 2,
    summary: 'Soft Tokens 对比损失在训练前段暂不开启的步数比例（0–1，UI 默认 0.1 = 前 10% 关闭）。',
    recommendation: '保持默认 0.1（前 10% 先学基础匹配，之后再切入对比权重）；想一开局就对比填 0。',
    examples: [
      { value: '0.1', label: '前 10% 步数关闭对比损失，过后立即启用目标权重' },
    ],
    relatedKeys: ['contrastive_weight', 'max_train_steps'],
  },
  contrastive_jaccard_alpha: {
    version: 2,
    summary: 'jaccard 负样本模式下按 tag 重合度降权的系数（UI 默认 1.0；0 为关闭降权）。',
    recommendation: '使用 jaccard 模式时保持 1.0 即可；觉得对相似图降权太狠降到 0.5。',
    examples: [
      { value: '1.0', label: '标准按标签交并比降权（UI 默认）' },
    ],
    relatedKeys: ['contrastive_negative_mode', 'contrastive_objective'],
  },
  softrank_method: {
    version: 2,
    summary: 'SoftRank 排序损失使用的可微排序近似（neuralsort / softsort）。',
    recommendation: '保持默认 neuralsort（GPU 友好）；仅做排序算法替换对比时试 softsort。',
    options: [
      { value: 'neuralsort', when: '默认推荐的可微排序算法。' },
      { value: 'softsort', when: '备选轻量化排序近似。' },
    ],
    relatedKeys: ['contrastive_objective', 'softrank_softness'],
  },
  softrank_softness: {
    version: 2,
    summary: 'SoftRank 可微排序的平滑参数（正数，UI 默认 0.1；不是 InfoNCE 的 tau）。',
    recommendation: '保持默认 0.1；梯度不稳定调大到 0.3，想要接近硬排序调小到 0.05。',
    examples: [
      { value: '0.1', label: '标准排序平滑度（UI 默认）' },
    ],
    relatedKeys: ['softrank_method', 'contrastive_objective', 'contrastive_k'],
  },
  pe_lora_enabled: {
    version: 2,
    summary: 'IP-Adapter 下连同 PE-Core 视觉编码器一起挂 LoRA 微调，而不只训 Resampler（默认 false）。',
    recommendation: '常规冻结编码器保持关闭（更快且能用特征缓存）；如果画风/主体视觉提取老是抓不住细节，再开启联训。',
    cautions: [
      '开启后必须实时编码参考图，不能复用 ip_features_cache_to_disk；并且需保持数据集 random_crop=false 以对齐参考与目标裁切。',
    ],
    relatedKeys: ['pe_lora_rank', 'pe_lora_layer_from', 'ip_features_cache_to_disk'],
  },
  pe_lora_rank: {
    version: 2,
    summary: 'PE-Core 视觉编码器 LoRA 的秩（UI 默认 16）。',
    recommendation: '保持默认 16 即可；只微调少量细节可降到 8，视觉特征需要大改时升到 32。',
    examples: [
      { value: '16', label: '视觉编码器 LoRA 推荐默认 rank' },
    ],
    relatedKeys: ['pe_lora_enabled', 'pe_lora_alpha'],
  },
  pe_lora_alpha: {
    version: 2,
    summary: 'PE-Core 视觉编码器 LoRA 的缩放分子（UI 默认 16，即 1:1 缩放）。',
    recommendation: '保持等于 pe_lora_rank（默认 16）。',
    examples: [
      { value: '16', label: '与 rank=16 配合 1.0 缩放（UI 默认）' },
    ],
    relatedKeys: ['pe_lora_rank', 'ip_scale'],
  },
  pe_lora_layer_from: {
    version: 2,
    summary: '给 PE-Core 最后多少个深层视觉块加 LoRA（默认 8 = 仅后 8 层；-1 = 全部层；0 = 不加）。',
    recommendation: '一般保持默认 8（视觉语义集中在后几层，省显存也防破坏底层特征）；想全层微调填 -1。',
    examples: [
      { value: '8', label: '仅适配视觉编码器最后 8 层（UI 默认）' },
      { value: '-1', label: '适配视觉编码器全部层' },
    ],
    relatedKeys: ['pe_lora_enabled', 'pe_lora_rank'],
  },
  dual_bank: {
    version: 2,
    summary: 'Soft Tokens 是否为正样本和对比负样本各自维护一组独立可学习 Token（默认 false）。',
    recommendation: '单组测试够用时保持 false；使用对比学习分支且发现正 Token 被负样本带歪时开启。',
    cautions: [
      '与正则/推理只使用正组（positive bank）；单双组权重不互通。',
    ],
    relatedKeys: ['contrastive_weight', 'n_t_buckets'],
  },
  init_std: {
    version: 2,
    summary: 'Soft Tokens 可学习基础向量的随机初始化标准差（UI 默认 0.02）。',
    recommendation: '保持默认 0.02 即可（不要用它调节推理强度）。',
    examples: [
      { value: '0.02', label: '标准默认初始化尺度（UI 默认）' },
    ],
    relatedKeys: ['seed', 'dual_bank'],
  },
  n_layers: {
    version: 2,
    summary: 'Soft Tokens 注入前多少个 DiT block（正整数，UI 默认 10）。',
    recommendation: '保持默认 10；想深入影响后期图像纹理可加到 20–28（不超过模型总层数）。',
    examples: [
      { value: '10', label: '注入前 10 个块（UI 默认）' },
    ],
    relatedKeys: ['n_t_buckets', 'splice_position'],
  },
  n_t_buckets: {
    version: 2,
    summary: 'Soft Tokens 按噪声时间步均分的桶数（UI 默认 100），每桶每层学独立偏移。',
    recommendation: '保持默认 100（每步时间变化细密）；小数据集样本太少时可降到 20–50 让每桶分到更多图。',
    examples: [
      { value: '100', label: '100 档细腻时间条件偏移（UI 默认）' },
      { value: '20', label: '小数据集降桶以防单桶样本过稀疏' },
    ],
    relatedKeys: ['dual_bank', 'n_layers'],
  },
  splice_position: {
    version: 2,
    summary: 'Soft Tokens 拼接到原始文本条件向量中的位置。',
    recommendation: '一般用默认 end_of_sequence；若使用前端无意义 padding 对齐结构可试 front_of_padding，训练与推理需选一致。',
    options: [
      { value: 'end_of_sequence', when: '拼接在完整文本条件（含 padding）末尾（默认）。' },
      { value: 'front_of_padding', when: '插在真实文字结束之后、padding 之前。' },
    ],
    relatedKeys: ['n_layers'],
  },
  timestep_mask_mode: {
    version: 2,
    summary: '已废弃的旧 T-LoRA 方向字段，当前训练代码已不再读取。',
    recommendation: '删掉即可；现版 T-LoRA 请使用 use_timestep_mask、min_rank 和 alpha_rank_scale。',
    relatedKeys: ['use_timestep_mask', 'min_rank', 'alpha_rank_scale'],
  },
  timestep_mask_at_inference: {
    version: 2,
    summary: '已废弃的旧版推理 mask 开关，当前代码已不再读取。',
    recommendation: '直接删除，不要依赖它改变推理行为。',
    relatedKeys: ['use_timestep_mask', 'timestep_mask_mode'],
  },
  apply_ffn_lora: {
    version: 2,
    summary: 'EasyControl 是否同时在条件分支的 FFN 前馈层挂载 LoRA（UI 默认 true）。',
    recommendation: '保持开启（true）表达力更完整；需要缩减体积或省显存时关闭。',
    relatedKeys: ['b_cond_init', 'cond_scale'],
  },
  b_cond_init: {
    version: 2,
    summary: 'EasyControl 条件注意力键的初始 logit 偏置（UI 默认 -10.0，从零弱介入起步）。',
    recommendation: '保持默认 -10.0（sigmoid/softmax 下几乎不破坏开局底模能力，再随训练缓慢打开）；想开局立刻重介入设 -2.0 ~ 0。',
    examples: [
      { value: '-10.0', label: '冷启几乎零介入，稳妥渐进（UI 默认）' },
      { value: '-2.0', label: '起步就有中等注意权重介入' },
    ],
    relatedKeys: ['cond_scale', 'apply_ffn_lora'],
  },
  channel_scaling_alpha: {
    version: 2,
    summary: '实验性输入通道统计缩放强度（UI 默认 0.5；0 表示关闭通道缩放）。',
    recommendation: '只有存在对应校准统计并跑兼容通道缩放配方时按需保留（0.5–1.0）；常规训练不依赖它时可设 0。',
    examples: [
      { value: '0.5', label: 'UI 默认通道缩放强度（0.5 次幂风格均衡）' },
      { value: '0', label: '关闭输入通道缩放' },
    ],
    cautions: [
      '这是 LoRA 下投影的输入预处理，与 EasyControl 条件无关；导出的权重会把缩放折入参数里。',
    ],
    relatedKeys: ['network_module', 'network_args'],
  },
  cond_scale: {
    version: 2,
    summary: 'EasyControl 条件分支的全局缩放系数（UI 默认 1.0）。',
    recommendation: '保持默认 1.0 起步，训练与推理时用同一缩放基准，再按需在推理微调强弱。',
    examples: [
      { value: '1.0', label: '标准条件分支强度（UI 默认）' },
    ],
    relatedKeys: ['b_cond_init', 'cond_token_count'],
  },
  cond_token_count: {
    version: 2,
    summary: 'EasyControl 参考图展平后的固定 Token 容量上限（UI 默认 4096，不足自动补齐，超出报错）。',
    recommendation: '保持默认 4096（足以容纳 1024×1024 及主流分桶）；如果参考图都很小且想省显存可降至 1024–2048。',
    examples: [
      { value: '4096', label: '足以兼容 1024 分桶的默认容量（UI 默认）' },
      { value: '1024', label: '低分辨率参考图省显存容量' },
    ],
    cautions: [
      '如果任意一张参考图算出来的 token 数超过这里，运行时会直接报错，请放宽容量或缩小参考图分辨率。',
    ],
    relatedKeys: ['cond_scale'],
  },
  encoder: {
    version: 2,
    summary: 'IP-Adapter 使用的参考图视觉编码器后端（当前支持 pe = PE-Core）。',
    recommendation: '保持默认 pe，并保证训练与推理所用的特征缓存和实时编码器一致。',
    options: [
      { value: 'pe', when: '使用 PE-Core 视觉编码器（当前支持选项，默认）。' },
    ],
    relatedKeys: ['encoder_dim', 'pe_lora_enabled'],
  },
  encoder_dim: {
    version: 2,
    summary: 'IP-Adapter Resampler 接收视觉特征的维度宽度（PE-Core 默认 1024）。',
    recommendation: '保持 1024 与当前 PE-Core 编码器输出匹配，不可随便填。',
    examples: [
      { value: '1024', label: 'PE-Core 视觉特征输出维度（UI 默认）' },
    ],
    relatedKeys: ['encoder', 'resampler_heads'],
  },
  gate_lr: {
    version: 2,
    summary: 'IP-Adapter 逐层门控参数的独立学习率（UI 默认 0.001 = 1e-3）。',
    recommendation: '一般用默认 0.001（比 LoRA 主学习率高以更快打开条件门控）；如果发现参考图压倒文字太快可降到 1e-4。',
    examples: [
      { value: '0.001', label: '默认门控学习率（UI 默认）' },
      { value: '0.0001', label: '更慢更稳地开启门控' },
    ],
    relatedKeys: ['learning_rate', 'ip_diagnostics_epochs', 'ip_scale'],
  },
  ip_scale: {
    version: 2,
    summary: 'IP-Adapter 视觉引导分支强度缩放（UI 默认 1.0；0 = 临时屏蔽分支输出）。',
    recommendation: '保持 1.0 训练起步；验证时如果参考图霸屏导致文字不动，可调到 0.5–0.8 测试。',
    examples: [
      { value: '1.0', label: '标准 IP 图像条件强度（UI 默认）' },
      { value: '0.6', label: '减弱参考图主导性、留更多文本空间' },
    ],
    relatedKeys: ['gate_lr', 'ip_diagnostics_epochs'],
  },
  resampler_heads: {
    version: 2,
    summary: 'IP-Adapter Resampler 交叉注意力头数（UI 默认 8）。',
    recommendation: '保持默认 8 即可；改结构后需从零重训。',
    examples: [
      { value: '8', label: '默认 Resampler 注意力头数（UI 默认）' },
    ],
    relatedKeys: ['resampler_layers', 'encoder_dim'],
  },
  resampler_layers: {
    version: 2,
    summary: 'IP-Adapter Resampler 变换层数（UI 默认 2）。',
    recommendation: '保持默认 2（够用且快）；复杂结构迁移任务重新训练时可试 4。',
    examples: [
      { value: '2', label: '默认 2 层视觉 Resampler（UI 默认）' },
    ],
    relatedKeys: ['resampler_heads', 'encoder_dim'],
  },
  data_dir: {
    version: 2,
    summary: 'SPD 专用蒸馏脚本读取预缓存的数据目录（UI 默认 post_image_dataset/lora）。',
    recommendation: '仅在跑 SPD 方法配置时填预处理完成的数据缓存目录，普通训练不读此字段。',
    examples: [
      { value: 'post_image_dataset/lora', label: '默认缓存目录（UI 默认）' },
    ],
    relatedKeys: ['dit_path', 'iterations', 'dataset_config'],
  },
  dit_path: {
    version: 2,
    summary: 'SPD 专用蒸馏使用的 Anima 底模路径（普通 train.py 请改用 pretrained_model_name_or_path）。',
    recommendation: '仅运行 SPD 蒸馏配置时填写对应 Anima 权重。',
    constraints: [
      { text: 'SPD 专用脚本目前仅面向 Anima。', families: ['anima'] },
    ],
    relatedKeys: ['data_dir', 'pretrained_model_name_or_path', 'iterations'],
  },
  iterations: {
    version: 2,
    summary: 'SPD 专用蒸馏的更新总步数（UI 默认 2000，仅 SPD 脚本使用）。',
    recommendation: 'SPD 蒸馏通常设 1000–3000 步；普通训练请用 max_train_steps 或 max_train_epochs。',
    examples: [
      { value: '2000', label: 'SPD 蒸馏默认迭代步数（UI 默认）' },
    ],
    relatedKeys: ['data_dir', 'dit_path', 'max_train_steps'],
  },
};
