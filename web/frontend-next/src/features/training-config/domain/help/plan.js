// 训练计划与调参核心帮助：核对自 bootstrap.py、schedulers.py、checkpoints.py、flow_step.py、compat_matrix.py。
export const FIELD_HELP_PLAN_ZH = {
  learning_rate: {
    version: 2,
    summary: '基础学习率（如 1e-4 = 0.0001），控制每步权重更新幅度。',
    recommendation: '普通 LoRA 通常在 2e-5 到 2e-4 之间起步；学不进就提一档，出现过拟合、过曝或画风发硬就降半。',
    examples: [
      { value: '2e-5 ~ 5e-5', label: 'Anima / MOSS 常规 LoRA 起步区间（Anima gui 默认 2e-5，CLI lora.toml 为 5e-5）' },
      { value: '1e-4', label: 'Z-Image / Qwen 2.1 / LoKr / GLoRA 常见起步值' },
      { value: '2e-4', label: 'Krea-2 LoRA 与 VeRA（高学习率适配缩放向量）常见起步值' },
      { value: '1.0', label: 'Prodigy / ProdigyPlusScheduleFree 自适应学习率优化器常用基数' },
    ],
    cautions: [
      '切换优化器家族（例如 AdamW 换成 Lion 或 Prodigy）后必须按新优化器量级重设，原值不能直接沿用。',
    ],
    relatedKeys: ['optimizer_type', 'lr_scheduler'],
  },
  max_train_epochs: {
    version: 2,
    summary: '按完整遍历数据集的轮数设定训练预算；填写后会覆盖 max_train_steps。',
    recommendation: '一般直接按轮数训练：几十张图常跑 10–20 轮，数百张图常跑 3–8 轮；想严格按步数控制请清空这里。',
    examples: [
      { value: '10', label: '中等或较小数据集常见轮数预算' },
      { value: '空值', label: '交由 max_train_steps 按绝对步数控制训练长度' },
    ],
    cautions: [
      '不要填 0：0 无法把控制权交回步数配置，不用按轮训练时必须清空留空。',
    ],
    relatedKeys: ['max_train_steps', 'train_batch_size', 'gradient_accumulation_steps'],
  },
  max_train_steps: {
    version: 2,
    summary: '按参数更新步数设定训练预算；仅当 max_train_epochs 为空时生效。',
    recommendation: '做固定步数消融对照或超大数据集只训几千步时填写（同时清空轮数），常用 500–3000 步。',
    examples: [
      { value: '1000 ~ 2000', label: '常规 LoRA 固定步数起步区间' },
      { value: '50 ~ 200', label: '快速验证流水线/热测用小步数' },
    ],
    cautions: [
      '一旦设置了 max_train_epochs，启动时会按数据集步数直接重新计算并覆盖这里的值。',
    ],
    relatedKeys: ['max_train_epochs', 'gradient_accumulation_steps'],
  },
  train_batch_size: {
    version: 2,
    summary: '单卡单步微批次处理的图片张数，会覆盖数据集配置文件里的 batch_size。',
    recommendation: '显存允许时选 2–4 能让梯度更稳；单卡吃紧设 1，再用 gradient_accumulation_steps 补足有效批大小。',
    examples: [
      { value: '1', label: '显存最省，或 Qwen Edit 模式必选值' },
      { value: '2 ~ 4', label: '画质/风格较稳且显存充足时的常见微批次大小' },
    ],
    constraints: [
      { text: 'qwen_image_2_1 开启 edit 任务时必须为 1。', families: ['qwen_image_2_1'] },
      { text: '开启双卡流水线并行（PP）时需能整除 pipeline_parallel_microbatches。', families: ['anima', 'krea2_raw', 'moss_image'] },
    ],
    relatedKeys: ['gradient_accumulation_steps', 'batch_size'],
  },
  save_every_n_steps: {
    version: 2,
    summary: '每更新多少步保存一次普通权重文件（留空或 0 表示关闭按步保存）。',
    recommendation: '按固定步数长跑（或想细粒度挑火候）时填 100–500；只按轮数保存时留空或填 0。',
    examples: [
      { value: '250', label: '每 250 步保存一次权重检查点' },
      { value: '0 或留空', label: '关闭按步保存（仅按轮或结束时保存）' },
    ],
    relatedKeys: ['save_every_n_epochs', 'checkpointing_epochs'],
  },
  save_every_n_epochs: {
    version: 2,
    summary: '每隔多少轮保存一次普通权重（留空或 0 表示仅在结束时保存最终权重）。',
    recommendation: '一般设 1–3 轮，方便事后对比各阶段欠拟合与过拟合节点挑最好的一版；不需要中间权重时留空或填 0。',
    examples: [
      { value: '1', label: '每轮保存一次（适合总轮数 <= 10 轮）' },
      { value: '2 ~ 3', label: '每 2–3 轮保存一次，节省磁盘空间' },
      { value: '0 或留空', label: '关闭按轮中间保存' },
    ],
    cautions: [
      '普通权重不包含优化器状态，不能用来断点续训。',
    ],
    constraints: [
      { text: '双卡流水线并行（PP v0）暂不支持按轮保存间隔，请留空。', families: ['anima', 'krea2_raw', 'moss_image'] },
    ],
    relatedKeys: ['save_last_n_epochs', 'checkpointing_epochs'],
  },
  save_last_n_epochs: {
    version: 2,
    summary: '按“保留份数”清理较早保存的按轮权重，任意负数（如 -1）表示全部保留。',
    recommendation: '硬盘空间够且想完整回溯选最好阶段填 -1（默认）；空间有限可填 3–5 份。',
    examples: [
      { value: '-1', label: '保留全部已保存的按轮权重，不自动删除（UI 默认）' },
      { value: '3', label: '只保留最近 3 份中间权重（最终权重单独保留）' },
    ],
    cautions: [
      '填 0 不会停止清理，而是静默按“仅保留 1 份”处理；全部保留必须填负数如 -1。',
    ],
    relatedKeys: ['checkpointing_last_n_epochs', 'save_every_n_epochs'],
  },
  checkpointing_epochs: {
    version: 2,
    summary: '每隔多少轮保存一次完整断点续训状态（含模型、优化器与随机数状态）。',
    recommendation: '长训防断电/防 OOM 建议设 2–5 轮，短跑（十几分钟）可留空或填 0 关闭以省磁盘与保存时间。',
    examples: [
      { value: '0 或留空', label: '不保存完整续训状态（短时训练省硬盘）' },
      { value: '3', label: '每 3 轮保存一次完整续训点（lora.toml 默认）' },
    ],
    relatedKeys: ['checkpointing_last_n_epochs', 'save_every_n_epochs'],
  },
  checkpointing_last_n_epochs: {
    version: 2,
    summary: '最多保留最近几个完整续训点，默认为 1；仅 -1 表示全部保留。',
    recommendation: '只需防止意外中断保留最近 1 个即可；想保留多个进度节点再调成 2 或 3。',
    examples: [
      { value: '1', label: '只保留最新 1 个续训目录（UI 默认，最省硬盘）' },
      { value: '-1', label: '保留全部完整续训目录，不自动清理' },
    ],
    cautions: [
      '注意和 save_last_n_epochs 不同：只有精确填 -1 才不清理，填 0 或 -2 等都会回退为只保留 1 份。',
    ],
    relatedKeys: ['checkpointing_epochs', 'save_last_n_epochs'],
  },
  gradient_accumulation_steps: {
    version: 2,
    summary: '连续前向反向积累多少个微批次后再更新一次参数（有效批大小 ≈ 微批 × 累积步数）。',
    recommendation: '保持有效批大小在 2–8 比较通用：微批为 1 时，设 2–4 可以稳住梯度波动，显存几乎不涨。',
    examples: [
      { value: '1', label: '每步直接更新，无额外累积（默认）' },
      { value: '4', label: '配合 train_batch_size=1 实现有效批大小 4' },
    ],
    cautions: [
      '增大累积步数会按比例减少每轮参数更新次数，按步数计的预热与采样间隔也会跟着变化。',
    ],
    constraints: [
      { text: '双卡流水线并行（PP v0）要求此项为 1。', families: ['anima', 'krea2_raw', 'moss_image'] },
    ],
    relatedKeys: ['train_batch_size', 'max_train_epochs', 'sample_every_n_steps'],
  },
  use_shuffled_caption_variants: {
    version: 2,
    summary: '训练时随机抽取预处理生成的 caption 打乱/丢词多变体缓存，减少词序过拟合。',
    recommendation: 'tag 类标注数据集建议开启，让模型不过度记住 tag 排列顺序；改完保留策略或标注后记得重建 TE 缓存。',
    cautions: [
      '训练期只会读取预处理写好盘的多个变体；若预处理时没开启多变体或标注已修改，开启也不会自动重新打乱。',
    ],
    constraints: [
      { text: 'MOSS-Image 支持 Qwen3.5 预编码变体，启用后需重新预处理文本缓存。', families: ['moss_image'] },
    ],
    relatedKeys: ['keep_tokens', 'keep_tokens_separator', 'caption_source_mode'],
  },
  caption_tag_dropout_rate: {
    version: 2,
    summary: '预处理多变体中，每个非固定标签独立丢弃的概率（0–1；0.1 = 10%）。',
    recommendation: 'MOSS-Image 开启多变体缓存后，可设置标签丢弃率。每种标签组合都会单独经过 Qwen3.5 编码。',
    examples: [
      { value: '0.1', label: '每个普通标签有 10% 概率从对应变体中移除' },
      { value: '0', label: '只打乱标签、不逐项丢弃' },
    ],
    cautions: [
      '需开启 use_shuffled_caption_variants 才会在训练中抽取已缓存的丢词变体；改值后须重新生成文本缓存。',
      'keep_tokens 和 keep_tokens_separator 固定的触发词不会被逐标签丢弃。',
    ],
    constraints: [
      { text: 'MOSS-Image 非零标签丢弃率要求 use_shuffled_caption_variants=true。', families: ['moss_image'] },
      { text: '当前支持 Anima、Krea-2、Z-Image 与 MOSS-Image；Qwen Image 2.1 不支持非零值。', families: ['anima', 'krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['use_shuffled_caption_variants', 'keep_tokens', 'keep_tokens_separator'],
  },
  caption_dropout_rate: {
    version: 2,
    summary: '按概率随机清空整条 caption 进行无条件训练（0–1，如 0.1 = 10%）。',
    recommendation: '人物/物体精准控词一般保持 0；画风/通用能力 LoRA 建议填 0.05–0.1 提升 CFG 引导与无词生图稳定性。',
    examples: [
      { value: '0', label: '关闭整条丢弃（默认，角色与强触发词推荐）' },
      { value: '0.05 ~ 0.1', label: '画风 / 泛化训练常用值（5%–10% 概率丢弃整句）' },
    ],
    cautions: [
      '丢弃的是整条标注文本，keep_tokens 和分隔符无法保护其中的触发词；比例过高会削弱提示词响应能力。',
    ],
    constraints: [
      { text: 'Z-Image 与 Qwen-Image 2.1 要求主配置和所有子集均保持 0。', families: ['z_image', 'qwen_image_2_1'] },
      { text: 'MOSS-Image 的 caption_dropout_rate > 0 时，需先用 preprocess_te_cache --write_uncond_cache 生成空提示词缓存，或用 --moss_uncond_cache_path 指定已有缓存。PP v0 下请设为 0。', families: ['moss_image'] },
    ],
    relatedKeys: ['keep_tokens', 'model_family'],
  },
  optimizer_type: {
    version: 2,
    summary: '选择梯度更新算法，决定收敛习惯以及优化器状态的显存占用。',
    recommendation: '通用默认 AdamW（或稳步微调选 CAME）；显卡紧缺选 AdamW8bit；懒得调学习率再试 Prodigy。',
    options: [
      { value: 'AdamW', when: '全精度一阶二阶矩，最稳的通用默认。' },
      { value: 'AdamW8bit', when: '优化器状态吃紧，需要 8-bit 省显存（需 bitsandbytes）。', detail: '切换到此项时注意删除 optimizer_args 里的 fused=True。' },
      { value: 'CAME', when: '希望比 AdamW 省部分显存、又兼顾较稳的收敛表现时。' },
      { value: 'Lion', when: '显存较紧且配合较小学习率（通常为 AdamW 的 1/3–1/5）时。' },
      { value: 'Prodigy', when: '希望由优化器自动估计步长（通常 learning_rate 填 1.0）。' },
      { value: 'ProdigyPlusScheduleFree', when: '想尝试自适应免调度方案（不配合常规调度器衰减，通常设 max_grad_norm=0）。' },
      { value: 'Automagic', when: '实验性逐参数自适应步长优化器。' },
    ],
    relatedKeys: ['learning_rate', 'optimizer_args', 'lr_scheduler'],
  },
  optimizer_args: {
    version: 2,
    summary: '传递给优化器构造函数的附加 key=value 字符串列表。',
    recommendation: '一般保持默认空或只保留方法自带项；用 AdamW 可加 ["fused=True"] 提速，切换优化器后记得清空不匹配参数。',
    examples: [
      { value: '["fused=True"]', label: 'AdamW 在 GPU 上开启融合更新提速（不能用于 AdamW8bit）' },
      { value: '["weight_decay=0.01"]', label: '为优化器设置权重衰减' },
    ],
    cautions: [
      '填写优化器不支持的参数名会导致启动报错；切换到 AdamW8bit / Prodigy 等前先检查删掉 fused=True。',
    ],
    relatedKeys: ['optimizer_type'],
  },
  lr_scheduler: {
    version: 2,
    summary: '控制学习率随训练步数如何变化（预热、恒定或衰减）。',
    recommendation: '通用训练首选 cosine（平滑降尾）；想全程恒定请选 constant_with_warmup（避免 constant 冲突）。',
    options: [
      { value: 'cosine', when: '先预热再余弦平滑衰减到低学习率（base.toml 默认，中长训首选）。' },
      { value: 'constant_with_warmup', when: '预热后保持固定学习率，适合短跑或不知道总步数是否要继续加训。' },
      { value: 'constant', when: '全程固定学习率（非零 lr_warmup_steps 会打警告并忽略）。' },
      { value: 'cosine_with_restarts', when: '余弦周期重启（长训探索多轮局部最优时使用）。' },
      { value: 'polynomial', when: '按多项式幂次曲线衰减。' },
      { value: 'linear', when: '学习率从预热结束后线性降到 0。' },
      { value: 'cosine_with_min_lr', when: '余弦衰减但保留设定的最低学习率。' },
      { value: 'warmup_stable_decay', when: '预热后保持稳定，再进入末段衰减。' },
      { value: 'inverse_sqrt', when: '按步数平方根倒数缓慢衰减。' },
      { value: 'lulu_loss_gated_cosine', when: '实验性基于 loss 信号门控的余弦调度器。' },
    ],
    cautions: [
      'base.toml 默认带 lr_warmup_steps=0.05，切到 constant 时预热步数会被忽略并记录警告；需要预热请选 constant_with_warmup。',
    ],
    relatedKeys: ['lr_warmup_steps', 'max_train_steps', 'optimizer_type'],
  },
  max_grad_norm: {
    version: 2,
    summary: '梯度裁剪的最大范数；超过阈值时缩放梯度，0 表示关闭。',
    recommendation: '一般保留 1.0；使用 ProdigyPlusScheduleFree 等免调度优化器时按其建议设为 0。',
    examples: [
      { value: '1.0', label: '按默认阈值裁剪梯度' },
      { value: '0', label: '关闭梯度裁剪' },
    ],
    relatedKeys: ['optimizer_type', 'learning_rate'],
  },
  loss_type: {
    version: 2,
    summary: '选择预测目标与噪声目标之间使用的误差函数。',
    recommendation: '从 l2 开始；希望降低大误差样本影响时尝试 huber 或 smooth_l1。',
    options: [
      { value: 'l2', when: '平方误差，默认且最常用。' },
      { value: 'l1', when: '绝对误差，降低极端误差的影响。' },
      { value: 'huber', when: '小误差按平方、大误差按线性处理。' },
      { value: 'smooth_l1', when: 'Huber 变体，过渡尺度固定。' },
      { value: 'pseudo_huber', when: '平滑近似 L1 的鲁棒损失。' },
    ],
    cautions: ['使用 huber 或 smooth_l1 时，将 huber_schedule 设为 constant 或 exponential。'],
    constraints: [
      { text: 'MOSS-Image 可选 l2、huber 或 smooth_l1。PP v0 仅支持 l2。', families: ['moss_image'] },
    ],
    relatedKeys: ['huber_schedule', 'weighting_scheme'],
  },
  huber_schedule: {
    version: 2,
    summary: 'Huber 与 Smooth L1 损失阈值随训练步数的变化方式。',
    recommendation: 'Flow Matching 模型使用 constant 或 exponential；snr 需要 alphas_cumprod，当前不适用。',
    options: [
      { value: 'snr', when: '按信噪比调整阈值；仅适用于支持 alphas_cumprod 的噪声调度器。' },
      { value: 'constant', when: '训练期间使用固定阈值。' },
      { value: 'exponential', when: '阈值随训练进度指数衰减。' },
    ],
    cautions: ['Flow Matching 下选择 huber 或 smooth_l1 时，snr 会报错；改用 constant 或 exponential。'],
    relatedKeys: ['loss_type', 'max_train_steps'],
  },
  save_last_n_steps: {
    version: 2,
    summary: '按训练步数窗口清理更早的按步权重；留空表示不按步数清理。',
    recommendation: '磁盘空间充足时留空；需要控制容量时设一个训练步数窗口，例如 2000。',
    examples: [
      { value: '留空', label: '不按步数窗口清理权重' },
      { value: '2000', label: '只保留最近约 2000 步范围内的按步权重' },
    ],
    relatedKeys: ['save_every_n_steps', 'save_last_n_epochs'],
  },
  lr_warmup_steps: {
    version: 2,
    summary: '学习率预热步数或占比：< 1 的小数表示占总步数比例，>= 1 的整数表示绝对步数。',
    recommendation: '通常保留 0.05（前 5% 步数预热）或按总步数设 50–100 步；总步数不到 200 步时建议设 0.05 或 10 步即可。',
    examples: [
      { value: '0.05', label: '占总训练步数的 5% 用于预热（base.toml 默认，如 2000 步 → 100 步）' },
      { value: '100', label: '固定前 100 步线性预热（>=1 一律按绝对步数解析）' },
      { value: '0', label: '关闭预热（在 constant 下会被自动忽略）' },
    ],
    relatedKeys: ['lr_scheduler', 'max_train_steps'],
  },
  timestep_sampling: {
    version: 2,
    summary: '控制训练采样随机噪声时间步 t 的概率分布。',
    recommendation: '按模型族默认走即可：Anima / Krea-2 默认 sigmoid；Z-Image / Qwen 2.1 / MOSS 默认 uniform。',
    options: [
      { value: 'sigmoid', when: '重点覆盖中间结构到细节的过渡阶段（Anima / Krea-2 默认）。' },
      { value: 'uniform', when: '全时间段均匀采样（Z-Image / Qwen 2.1 / MOSS 默认）。' },
      { value: 'shift', when: '按偏移分布偏向特定噪声段。' },
      { value: 'logit_normal', when: '使用 MOSS-Image 的 Logit 正态分布采样时间步。' },
      { value: 'clean_end', when: '调节 MOSS-Image 低噪声端的采样占比，可用 clean_end_share 指定目标比例（0–1）。' },
      { value: 'flux_shift', when: '使用 Flux 风格动态分辨率偏移分布。' },
      { value: 'sigma', when: '使用基于 sigma 的传统采样路径。' },
    ],
    constraints: [
      { text: 'MOSS-Image 支持 uniform、shift、logit_normal 和 clean_end。仅 clean_end 可设置 clean_end_share。PP v0 仅支持 uniform。', families: ['moss_image'] },
      { text: 'Qwen 2.1 与 Z-Image 偏离 uniform 属于未验证/忽略项。', families: ['qwen_image_2_1', 'z_image'] },
    ],
    relatedKeys: ['sigmoid_scale', 'sigmoid_bias', 'discrete_flow_shift'],
  },
  sigmoid_scale: {
    version: 2,
    summary: '控制 sigmoid 时间步采样分布的展宽程度，默认 1.0。',
    recommendation: '保持默认 1.0 即可；想把采样更集中到中间噪声段可提高（如 2.0），想铺得更宽泛降到 0.5。',
    examples: [
      { value: '1.0', label: '标准 sigmoid 采样展宽（默认）' },
      { value: '0.5', label: '采样更分散覆盖高低两端噪声阶段' },
    ],
    relatedKeys: ['timestep_sampling', 'sigmoid_bias'],
  },
  sigmoid_bias: {
    version: 2,
    summary: '平移 sigmoid 时间步分布的重心，默认 0.0。',
    recommendation: '通常保持 0.0；感觉构图/大模型轮廓没学进去试正值（如 0.5–1.0），质感/小细节不够清晰试负值（如 -0.5）。',
    examples: [
      { value: '0.0', label: '对称无偏移（默认）' },
      { value: '0.5', label: '偏向高噪声阶段（强化大构图与整体概念学习）' },
      { value: '-0.5', label: '偏向低噪声阶段（强化纹理与画面细节学习）' },
    ],
    relatedKeys: ['timestep_sampling', 'sigmoid_scale'],
  },
  weighting_scheme: {
    version: 2,
    summary: '按时间步信噪比（SNR）调整不同阶段对总 Loss 的贡献权重。',
    recommendation: '主流 Rectified Flow 模型默认保持 none 或 uniform（两者均为全 1 无加权）；想抑制极端高噪/低噪梯度再用 min_snr。',
    options: [
      { value: 'none', when: '不施加额外权重（Z-Image / Qwen 2.1 / MOSS 默认）。' },
      { value: 'uniform', when: '等权（Rectified Flow 路径下等效 none，Anima 默认）。' },
      { value: 'min_snr', when: '启用 Min-SNR 截断权重，配合 min_snr_gamma（如 5.0）防止低噪阶段主导。' },
      { value: 'p2', when: '启用 P2 权重曲线，配合 p2_gamma 与 p2_k。' },
      { value: 'sigma_sqrt', when: '按 sigma 平方根加权。' },
      { value: 'cosmap', when: '使用 CosMap 余弦映射权重。' },
      { value: 'logit_normal', when: '仅在特定方法使用（当前 Flow 路径下按等权处理）。' },
      { value: 'mode', when: '仅在特定方法使用（当前 Flow 路径下按等权处理）。' },
    ],
    cautions: [
      '修改加权方案后 Loss 的绝对数值量级会变，不能直接对比改前后的 Loss 高低。',
    ],
    constraints: [
      { text: 'MOSS-Image 可选 none、sigma_sqrt、cosmap、min_snr 或 p2。PP v0 仅支持 none。', families: ['moss_image'] },
      { text: 'Z-Image / Qwen 2.1 非 none 会有告警。', families: ['z_image', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['min_snr_gamma', 'p2_gamma', 'p2_k'],
  },
  min_snr_gamma: {
    version: 2,
    summary: 'Min-SNR 损失加权的截断上限值，仅在 weighting_scheme=min_snr 时生效。',
    recommendation: '启用 min_snr 时默认填 5.0；值越小对极低噪声细节步的降权越明显，一般不要低于 1.0。',
    examples: [
      { value: '5.0', label: '最经典的 Min-SNR 截断阈值（UI 默认）' },
      { value: '1.0', label: '较强降权，更偏重高噪声构图阶段' },
    ],
    relatedKeys: ['weighting_scheme'],
  },
  p2_gamma: {
    version: 2,
    summary: 'P2 损失加权的衰减指数，仅在 weighting_scheme=p2 时生效（UI 默认 1.0）。',
    recommendation: '启用 p2 时通常填 0.5 或 1.0，数值越大对高 SNR（细节）阶段降权越狠。',
    examples: [
      { value: '1.0', label: '标准 P2 衰减指数（UI 默认）' },
      { value: '0.5', label: '更温和的 P2 权重衰减' },
    ],
    relatedKeys: ['weighting_scheme', 'p2_k'],
  },
  p2_k: {
    version: 2,
    summary: 'P2 权重分母里的 SNR 平滑偏移常数，仅在 weighting_scheme=p2 时生效。',
    recommendation: '启用 p2 时一般固定填 1.0，只调 p2_gamma 即可。',
    examples: [
      { value: '1.0', label: '论文及常用默认偏移值' },
    ],
    relatedKeys: ['weighting_scheme', 'p2_gamma'],
  },
  velocity_direction_loss_weight: {
    version: 2,
    summary: '速度方向余弦一致性辅助损失的权重，0 表示关闭。',
    recommendation: '常规训练保持 0；若感觉画面色彩/方向偏移明显，可尝试 0.05–0.2 做方向约束。',
    examples: [
      { value: '0', label: '关闭方向辅助损失（默认）' },
      { value: '0.1', label: '轻度方向约束起步权重' },
    ],
    cautions: [
      '验证集计算的是纯 FM-MSE，不包含这项辅助损失，因此训练 Loss 会和验证 Loss 量纲不同。',
    ],
    relatedKeys: ['weighting_scheme'],
  },
  prior_preservation_weight: {
    version: 2,
    summary: '无正则数据集的先验保留损失权重，通过比对关闭 adapter 时的底模预测防止遗忘；0 为关闭。',
    recommendation: '日常训练保持 0；只有在没配正则图、又明显发现模型忘掉基础类概念时才填 0.5–1.0（需搭配空白提示或 DOP 类提示）。',
    examples: [
      { value: '0', label: '关闭无数据集先验保留（默认）' },
      { value: '0.5 ~ 1.0', label: '开启 DOP 或空提示先验保留时的常用权重' },
    ],
    cautions: [
      '开启后每步需额外执行一次底模前向计算，且前提是预处理已缓存 TE/LLM 适配器输出。',
    ],
    relatedKeys: ['blank_prompt_preservation', 'diff_output_preservation_class', 'prior_loss_weight'],
  },
  blank_prompt_preservation: {
    version: 2,
    summary: '使用空提示词作为无条件先验参考目标（需配合 prior_preservation_weight > 0）。',
    recommendation: '需要不改标注就做通用先验保护时开启，并把 prior_preservation_weight 设为正数。',
    constraints: [
      '与 DOP 类提示互斥，二者不能同时开启。',
    ],
    relatedKeys: ['prior_preservation_weight', 'diff_output_preservation_class'],
  },
  diff_output_preservation_trigger: {
    version: 2,
    summary: 'DOP（差异输出先验保留）里需要被替换掉的专属触发词。',
    recommendation: '填入你标注里的角色/风格专有词（如 sks），预处理会自动把它替换成类别词生成先验缓存；修改后需重建 TE 缓存。',
    examples: [
      { value: 'sks', label: '把标注中的 "sks woman" 替换成 "class词 woman"' },
    ],
    cautions: [
      '单独填写触发词不会启用 DOP，还需同时填写泛化类别词和正的先验权重。',
    ],
    relatedKeys: ['diff_output_preservation_class', 'prior_preservation_weight'],
  },
  diff_output_preservation_class: {
    version: 2,
    summary: 'DOP 先验保留所用的泛化基础类别词（例如 woman、anime style）。',
    recommendation: '填能代表这批图大类的基础词（不含专有触发词），并设置 prior_preservation_weight > 0，改完重建 TE 缓存。',
    examples: [
      { value: '1girl', label: '训练单人角色 LoRA 时保护基础女性人物先验' },
      { value: 'digital illustration', label: '训练特定画风时保护通用插画底模能力' },
    ],
    constraints: [
      '与 blank_prompt_preservation 互斥。',
    ],
    relatedKeys: ['diff_output_preservation_trigger', 'prior_preservation_weight', 'blank_prompt_preservation'],
  },
  inverted_mask_prior_weight: {
    version: 2,
    summary: '蒙版外部区域的先验保护权重，约束遮罩外尽量贴近底模原预测；0 为关闭。',
    recommendation: '局部概念/构图训练且开启 masked_loss 时，如果需要防止背景被带偏，可填 0.2–1.0。',
    examples: [
      { value: '0', label: '关闭蒙版外先验约束（默认）' },
      { value: '0.5', label: '中等力度保护蒙版以外的背景预测' },
    ],
    cautions: [
      '对没有有效 mask 的图片此权重不生效；同时会额外增加一次底模前向开销。',
    ],
    relatedKeys: ['masked_loss', 'prior_preservation_weight'],
  },
  discrete_flow_shift: {
    version: 2,
    summary: 'Flow 模型噪声调度的偏移系数（shift），影响时间步映射与采样分布。',
    recommendation: 'Anima / MOSS 默认 1.0，Z-Image 默认 6.0。Qwen 2.1 会根据序列长度自动计算。',
    examples: [
      { value: '1.0', label: 'Anima / MOSS 默认值，无偏移' },
      { value: '6.0', label: 'Z-Image 官方配方默认 shift' },
    ],
    cautions: [
      '训练配置里的该值是全局默认值，在预览提示词里单条写的 --fs 会覆盖训练预览时的对应条目。',
    ],
    constraints: [
      { text: 'MOSS-Image 仅在 timestep_sampling=shift 时可改为其他有限正数。切换到其他采样模式或开启 PP v0 前，请先恢复为 1。', families: ['moss_image'] },
    ],
    relatedKeys: ['timestep_sampling', 'sample_prompts', 'model_family'],
  },
  sample_ratio: {
    version: 2,
    summary: '按比例抽样使用训练数据集（> 0 且 <= 1），填了会覆盖所有子集的个人比例。',
    recommendation: '平时留空（或 1.0 用全量数据）；大数据集想先用 10% 快速试跑流程再填 0.1。',
    examples: [
      { value: '1.0', label: '使用全部数据（默认）' },
      { value: '0.1', label: '只抽 10% 数据快速跑通实验' },
    ],
    cautions: [
      '在多子集数据集里填写此值，会把每个子集都改成同一抽样比例。',
    ],
    relatedKeys: ['dataset_config'],
  },
  sample_prompts: {
    version: 2,
    summary: '训练过程中定时出预览图的提示词配置，支持表格可视化编辑或纯文本行。',
    recommendation: '放 2–4 条带固定种子的典型测试词，既能看出触发效果又不至于让每次采样等太久。',
    examples: [
      { value: '1girl, solo --w 1024 --h 1024 --s 20 --g 4 --d 42', label: '单行文本格式示例（固定宽高/步数/CFG/种子）' },
    ],
    relatedKeys: ['sample_every_n_epochs', 'sample_every_n_steps', 'sample_sampler'],
  },
  sample_every_n_epochs: {
    version: 2,
    summary: '每隔多少个 epoch 自动生成一组训练预览图（留空或 0 表示关闭按轮采样）。',
    recommendation: '十几轮的小训练填 1–2 轮看一次进展；单轮特别久请改用 sample_every_n_steps。',
    examples: [
      { value: '1', label: '每完成 1 轮出一次预览图' },
      { value: '空值', label: '不按轮触发预览采样' },
    ],
    relatedKeys: ['sample_prompts', 'sample_every_n_steps'],
  },
  sample_every_n_steps: {
    version: 2,
    summary: '每更新多少步自动生成一组预览图（留空或 0 表示关闭按步采样）。',
    recommendation: '百步以上中长训常设 100–500 步；每步本来就很慢时不要设太密，避免大部分时间在出预览图。',
    examples: [
      { value: '200', label: '每 200 次权重更新出一组预览图' },
      { value: '空值', label: '不按步触发预览采样' },
    ],
    relatedKeys: ['sample_prompts', 'gradient_accumulation_steps'],
  },
  sample_at_first: {
    version: 2,
    summary: '训练开始第 0 步先出一次预览图，作为底模未训练前的对比基线。',
    recommendation: '需要“第 0 步 vs 训练后”同种子直觉对比时开启；赶时间可关闭。',
    relatedKeys: ['sample_prompts'],
  },
  sample_sampler: {
    version: 2,
    summary: '训练预览图的采样器。',
    recommendation: '通用默认 euler；仅 Anima 跑少步数/随机对照时再换 er_sde 或 lcm。',
    options: [
      { value: 'euler', when: '标准欧拉采样器，五个模型族训练预览均支持（推荐）。' },
      { value: 'er_sde', when: 'Anima 预览需要测试 ER-SDE 随机采样时。' },
      { value: 'lcm', when: 'Anima 配合少步数蒸馏或一致性目标做快速预览时。' },
    ],
    constraints: [
      { text: 'Krea-2、Z-Image、Qwen 2.1 与 MOSS-Image 的训练预览仅支持 euler。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['model_family', 'sample_prompts'],
  },
};
