// 输入与数据集参数帮助：核对自 library/datasets/、library/preprocess/、web/services/config/。
export const FIELD_HELP_INPUT_ZH = {
  moss_te_quantization: {
    version: 2,
    summary: 'MOSS 文本编码器量化方式。ComfyUI Qwen3.5 9B W4A8 单文件自动识别，不会重复量化。',
    recommendation: 'ComfyUI 的 qwen3.5_9b_w4a8_gptq.safetensors 直接填在 Qwen3 文本编码器路径，建议选 auto。默认 nf4 也会保留原生 W4A8。',
    options: [
      { value: 'nf4', when: '降低文本缓存阶段的显存占用（默认）。', detail: '从本地 BF16 权重按需 4-bit 量化；若检测到预量化 config 则自动保留原生配置。' },
      { value: 'bf16', when: '显存充足，希望使用未量化文本编码器时。' },
      { value: 'auto', when: '加载自带 quantization_config 的预量化权重（如 W4A8）或自动沿用原生精度时。' },
    ],
    cautions: [
      'ComfyUI 单文件使用独立的 _moss_image_te_w4a8.safetensors 缓存。切换文本编码器后请重建文本缓存。',
    ],
    constraints: [
      { text: '仅用于 moss_image，控制生成文本缓存时的文本编码器量化方式。DiT 训练的 mixed_precision 可单独设为 bf16、fp16 或 no（关闭混合精度）。', families: ['moss_image'] },
    ],
    relatedKeys: ['model_family', 'qwen3', 'use_text_cache', 'base_compute'],
  },
  source_image_dir: {
    version: 2,
    summary: '兼容旧配置的单目录原图入口，WebUI 会由数据集配置自动镜像第一组目录。',
    recommendation: '平时在「数据集」页管理目录与子集即可，无需手改这里；仅排查旧单目录 TOML 时使用。',
    examples: [
      { value: 'image_dataset', label: '项目默认原图目录' },
    ],
    relatedKeys: ['dataset_config'],
  },
  resized_image_dir: {
    version: 2,
    summary: '兼容旧配置的缩放图目录，WebUI 运行时会自动分配独立缓存路径。',
    recommendation: '留作兼容字段即可，训练期实际读取由数据集配置和缓存复用开关管理。',
    examples: [
      { value: 'post_image_dataset/resized', label: '默认预处理缩放图目录' },
    ],
    relatedKeys: ['dataset_config', 'resolution', 'reuse_dataset_cache_copy'],
  },
  lora_cache_dir: {
    version: 2,
    summary: '兼容旧配置的训练缓存目录（存放 latent 与文本编码 sidecar）。',
    recommendation: '通过「数据集」页和预处理管理即可；改了图片或标注后重跑预处理刷新对应缓存。',
    examples: [
      { value: 'post_image_dataset/lora', label: '默认预处理缓存目录' },
    ],
    cautions: [
      '不同模型族缓存格式和文件名后缀不同，不能把一族生成的缓存目录直接复用到另一族。',
    ],
    relatedKeys: ['dataset_config', 'model_family', 'reuse_text_encoder_cache', 'reuse_vae_latents'],
  },
  dataset_config: {
    version: 2,
    summary: '当前训练引用的数据集预设 TOML 路径，记录图片目录、子集与分桶参数。',
    recommendation: '先在「数据集」页编辑并保存预设，再在此处下拉选用；手写 TOML 时注意路径相对项目根。',
    examples: [
      { value: 'configs/datasets/rokkotsu_goddess.toml', label: '引用已保存的数据集配置文件路径' },
    ],
    relatedKeys: ['source_image_dir', 'qwen_image_2_1_task', 'is_reg'],
  },
  resolution: {
    version: 2,
    summary: '预处理与训练的基础分辨率（像素边长）；开启分桶时按各桶目标尺寸处理。',
    recommendation: 'Anima / Krea-2 / Z-Image / MOSS 常用 1024；显存偏紧可降到 768 或 512。改完需重跑预处理。',
    examples: [
      { value: '1024', label: '主流高清训练基准分辨率（1024×1024）' },
      { value: '768', label: '中低显存折中分辨率' },
      { value: '512', label: '快速验证或 8–12 GB 显存起步分辨率' },
    ],
    relatedKeys: ['enable_bucket', 'min_bucket_reso', 'max_bucket_reso'],
  },
  batch_size: {
    version: 2,
    summary: '数据集配置文件里的批大小旧字段，WebUI 运行时会被 train_batch_size 覆盖。',
    recommendation: '直接在训练参数页改 train_batch_size 即可，无需改动此兼容字段。',
    relatedKeys: ['train_batch_size', 'gradient_accumulation_steps'],
  },
  enable_bucket: {
    version: 2,
    summary: '按图片长宽比自动分桶训练，保留横图、竖图等不同构图比例。',
    recommendation: '绝大多数多比例素材保持开启；只有全部原图预先裁成统一尺寸时才关闭。',
    cautions: [
      '修改分桶开关或尺寸边界后，需要重跑 resize 与 VAE 缓存预处理。',
    ],
    relatedKeys: ['resolution', 'min_bucket_reso', 'max_bucket_reso', 'bucket_reso_steps'],
  },
  min_bucket_reso: {
    version: 2,
    summary: '分桶允许的最小边长（像素），默认常设 256 或 512。',
    recommendation: '通常保持 256–512；想避免极窄长条图切出过窄短边，可提高到 512 或 640。',
    examples: [
      { value: '256', label: '允许较广的长宽比跨度' },
      { value: '512', label: '限制最小短边不低于 512（1024 基准常用）' },
    ],
    relatedKeys: ['max_bucket_reso', 'bucket_reso_steps', 'enable_bucket'],
  },
  max_bucket_reso: {
    version: 2,
    summary: '分桶允许的最大边长（像素），例如 1024 基准下常设 1536–2048。',
    recommendation: '需要保留高长宽比大图长边时设为 1536 或 2048；显存紧张时调低以限制超宽/超高桶。',
    examples: [
      { value: '1024', label: '限制单边不超过 1024' },
      { value: '1536', label: '兼顾长图构图与显存开销' },
      { value: '2048', label: '允许 2:1 / 1:2 等高长宽比图保留更长边' },
    ],
    relatedKeys: ['min_bucket_reso', 'resolution', 'enable_bucket'],
  },
  bucket_reso_steps: {
    version: 2,
    summary: '常规分桶路径下的边长递增步长（像素），要求能被 16 整除。',
    recommendation: '常规设 64 即可；想让分桶长宽比更贴近原图减少裁切可设 32。',
    examples: [
      { value: '64', label: '标准桶粒度（最常用，batch 内易凑齐同尺寸图）' },
      { value: '32', label: '较细粒度，减少裁切但分散分桶数' },
    ],
    cautions: [
      'Anima / Krea-2 的恒定 Token 分桶（4032/4200 桶表）不按此步长逐档生成桶尺寸。',
    ],
    constraints: [
      '非恒定 Token 分桶路径下数值必须能被 16 整除。',
    ],
    relatedKeys: ['enable_bucket', 'model_family'],
  },
  bucket_no_upscale: {
    version: 2,
    summary: '分桶时尽量不把低分辨率小图放大到高尺寸桶。',
    recommendation: '素材里有大量小图、不想放大出糊块时开启；希望所有图都吃满高分辨率时保持关闭。',
    cautions: [
      '开启后不同尺寸小图会分散到更多小桶，可能降低单个 batch 的凑批效率；修改后需重跑预处理。',
    ],
    relatedKeys: ['enable_bucket', 'resolution'],
  },
  validation_split: {
    version: 2,
    summary: '按比例留出验证集图片不参与训练（范围 0–1，如 0.1 = 10%）。',
    recommendation: '默认 0 关闭；数据超过 50 张且想看验证 Loss 曲线时填 0.05–0.1，小数据集建议改用 validation_split_num。',
    examples: [
      { value: '0', label: '关闭按比例切分（默认）' },
      { value: '0.05', label: '留出 5% 图片作验证集' },
      { value: '0.1', label: '留出 10% 图片作验证集' },
    ],
    cautions: [
      '当 validation_split_num > 0 时，固定张数优先并会忽略这里的比例。',
    ],
    relatedKeys: ['validation_split_num', 'validation_seed'],
  },
  validation_split_num: {
    version: 2,
    summary: '按固定张数留出验证集图片（整数，> 0 时覆盖 validation_split 比例）。',
    recommendation: '默认 0 关闭；几十张图的小数据集想精准控制验证集张数时，直接填 2–8 张。',
    examples: [
      { value: '0', label: '关闭固定张数切分（默认）' },
      { value: '4', label: '固定抽出 4 张图作为验证集' },
    ],
    relatedKeys: ['validation_split', 'validation_seed'],
  },
  validation_seed: {
    version: 2,
    summary: '抽取验证集的随机种子（整数），保证多次对照实验切出同一批验证图。',
    recommendation: '固定一个整数（如 42）即可，仅需要换一批验证图时修改。',
    examples: [
      { value: '42', label: '常用固定验证种子' },
    ],
    relatedKeys: ['validation_split', 'validation_split_num'],
  },
  prior_loss_weight: {
    version: 2,
    summary: '正则化子集（is_reg=true）相对于普通训练图的损失权重，默认 1.0。',
    recommendation: '无正则化子集时无需调整；有 is_reg 子集时通常保持 1.0，觉得正则图约束过强可降到 0.5。',
    examples: [
      { value: '1.0', label: '与普通训练图同等损失权重（默认）' },
      { value: '0.5', label: '减半正则图权重，减少对目标风格/主体的稀释' },
    ],
    relatedKeys: ['is_reg', 'prior_preservation_weight'],
  },
  keep_tokens: {
    version: 2,
    summary: '打乱或丢弃 tag 时，固定保护开头前 N 个以逗号分隔的标签片段。',
    recommendation: '触发词都在最前面且数量固定时直接填数量（如 1–3）；开头数量不固定请用 keep_tokens_separator。',
    examples: [
      { value: '0', label: '不固定开头（Anima 下按原艺术家前缀逻辑处理）' },
      { value: '1', label: '固定最开头 1 个标签（适合单一触发词）' },
      { value: '3', label: '固定开头 3 个标签（如“画师, 角色, 画风”）' },
    ],
    cautions: [
      '这里的 Token 指逗号分隔的标签段数，不是分词器 token 数；且无法保护整条 caption_dropout_rate 丢弃。',
    ],
    relatedKeys: ['keep_tokens_separator', 'use_shuffled_caption_variants', 'caption_dropout_rate'],
  },
  keep_tokens_separator: {
    version: 2,
    summary: '用自定义分隔符锁定 caption 固定前缀（如填 ||| 固定分隔符前的所有标签）。',
    recommendation: '每张图固定词数量不同时用这个最省心：在标注开头后加上分隔符并填入此处（编码前会自动剔除标记）。',
    examples: [
      { value: '留空', label: '不启用分隔符（仅使用 keep_tokens）' },
      { value: '|||', label: '针对 "arty cherry, ||| 1girl, solo" 固定前缀 arty cherry' },
      { value: '|||（双标记）', label: '双标记时，第一段前作固定前缀、第二段后作固定后缀，中间照常打乱' },
    ],
    cautions: [
      '某个文本里没写这个分隔符时会自动回退到 keep_tokens；且不能防止整条 caption_dropout_rate 丢弃。',
    ],
    relatedKeys: ['keep_tokens', 'use_shuffled_caption_variants'],
  },
  prefer_json_caption: {
    version: 2,
    summary: '兼容旧配置开关：未指定来源模式时优先读取同名 .json 标注。',
    recommendation: '新项目直接用 caption_source_mode；仅复跑未设置该模式的历史配置时保留原值。',
    relatedKeys: ['caption_source_mode'],
  },
  caption_source_mode: {
    version: 2,
    summary: '指定预处理读取哪种格式的标注文件。',
    recommendation: '大多数数据集选 auto 即可；同一目录混放多种标注文件时，显式选 txt 或 json 避免读错。',
    options: [
      { value: 'auto', when: '自动识别（默认）：依次尝试目录 captions.json → 同名 .json → 同名文本。' },
      { value: 'txt', when: '强制只读同名纯文本（如 .txt）。' },
      { value: 'json', when: '强制只读同名结构化 .json 文件。' },
      { value: 'captions_json', when: '强制只读目录下的汇总 captions.json。' },
    ],
    cautions: [
      '强制选定单一来源后找不到文件会报错或读成空标注；切换标注来源后需重建文本缓存。',
    ],
    relatedKeys: ['prefer_json_caption', 'caption_extension'],
  },
  logging_dir: {
    version: 2,
    summary: '兼容旧配置的日志输出目录，WebUI 运行时会自动归档到每次任务独立目录。',
    recommendation: 'WebUI 下保持默认留空或由系统管理即可；纯命令行跑多次对照时请每次指定不同目录。',
    relatedKeys: ['log_with', 'output_dir'],
  },
  log_with: {
    version: 2,
    summary: '训练指标（Loss、学习率等）的记录后端。',
    recommendation: '本地查看曲线选 tensorboard；需要同步云端面板再选 wandb 或 all。',
    options: [
      { value: 'tensorboard', when: '本地 TensorBoard 记录与 WebUI 曲线展示（默认）。' },
      { value: 'wandb', when: '已登录 Weights & Biases 并希望上传到线上实验面板时。' },
      { value: 'all', when: '同时写入 TensorBoard 与 WandB。' },
    ],
    relatedKeys: ['logging_dir'],
  },
  qwen_image_2_1_task: {
    version: 2,
    summary: 'Qwen-Image 2.1 的训练任务类型（文生图 t2i / 参考图编辑 edit）。',
    recommendation: '常规文生图选 t2i；做参考图编辑训练时先在数据集页配对好「编辑前 / 编辑后」子集，再切到 edit。',
    options: [
      { value: 't2i', when: '普通文生图训练。' },
      { value: 'edit', when: '参考图编辑（I2I Edit）训练，需要成对 before/after 数据集。' },
    ],
    constraints: [
      { text: '仅用于 qwen_image_2_1；edit 模式要求批大小=1、关闭数据增强与正则子集，且只开放标准 LoRA。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['dataset_config', 'model_family'],
  },
  is_reg: {
    version: 2,
    summary: '数据集子集属性：标记该子集为“正则化图片”而非目标训练图。',
    recommendation: '只有添加防泛化崩坏的类别底图子集时才勾选，普通主体/画风子集保持关闭。',
    constraints: [
      { text: 'qwen_image_2_1 的 edit 配对数据集不支持正则子集。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['dataset_config', 'prior_loss_weight'],
  },
};
