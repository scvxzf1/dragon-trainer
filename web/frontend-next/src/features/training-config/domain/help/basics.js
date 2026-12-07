// 训练基础参数帮助：核对自 family_registry.py、caption_reader 与 preview_decode_policy.py。
export const FIELD_HELP_BASICS_ZH = {
    model_family: {
        version: 2,
        summary: '选择要训练的底模模型族，决定模型加载、文本编码器与预览流程。',
        recommendation: '按实际底模权重选择。切换后先在顶部核对底模路径、文本编码器和 VAE，再保存或预检。',
        options: [
            { value: 'anima', when: '训练 Anima 底模权重（能力支持最完整）。' },
            { value: 'krea2_raw', when: '训练 Krea-2 Raw 底模权重（支持 NF4 与双卡 swap）。' },
            { value: 'z_image', when: '训练 Z-Image 底模权重（需 BF16 + 非编译路径）。' },
            { value: 'qwen_image_2_1', when: '训练 Qwen-Image 2.1 文生图或参考图编辑权重。' },
            { value: 'moss_image', when: '训练 MOSS-Image 底模权重（仅标准 LoRA，需磁盘缓存）。' },
        ],
        cautions: [
            '切换模型族不会自动替换已选的底模、文本编码器或 VAE 路径，也不会自动重置旧配置里的编译和显存设置。',
            '不同模型族的文本编码缓存互不通用，切换后需要重新预处理生成对应缓存。',
        ],
        relatedKeys: ['pretrained_model_name_or_path', 'qwen3', 'vae'],
    },
    caption_extension: {
        version: 2,
        summary: '同名文本标注文件的后缀名（如 .txt）。',
        recommendation: '常见 TXT 标注保持 .txt；若使用其他纯文本后缀（如 .caption），改成对应后缀。',
        examples: [
            { value: '.txt', label: '标准同名文本标注（默认，如 img01.png 配 img01.txt）' },
            { value: '.caption', label: '使用 .caption 后缀的文本标注' },
        ],
        cautions: [
            '只控制纯文本文件后缀，不会把 .json 当成纯文本读取；使用 JSON 标注请改设 caption_source_mode。',
        ],
        advanced: [
            {
                title: '与标注来源的配合',
                paragraphs: [
                    'caption_source_mode 为 auto 时按“目录 captions.json → 同名 JSON → 同名文本”顺序查找，只有落到文本文件时才用到这个后缀。',
                ],
            },
        ],
        relatedKeys: ['caption_source_mode', 'prefer_json_caption'],
    },
    drop_lowres_images: {
        version: 2,
        summary: '预处理时是否过滤掉总像素低于“最低像素数”的小图。',
        recommendation: '常规训练保持开启，避免模糊小图拉低细节；若小图是重要主体或画风样本，可调低 min_pixels 或关闭。',
        options: [
            { value: 'true', when: '跳过总像素低于 min_pixels 的小图（默认）。' },
            { value: 'false', when: '保留全部图片，由自己控制数据集质量。' },
        ],
        cautions: [
            '这是预处理阶段的一次性过滤，改动后需要重新运行预处理才会影响训练缓存。',
        ],
        relatedKeys: ['min_pixels', 'resolution'],
    },
    min_pixels: {
        version: 2,
        summary: '低分辨率过滤的最低总像素门槛（宽 × 高），默认 500000（约 0.5 MP）。',
        recommendation: '通用过滤用默认 500000；想保留 512×512 小图请降到 262144 或关闭过滤；只留高清图可升到 786432 以上。',
        examples: [
            { value: '262144', label: '512×512 门槛，保留主流小尺寸图' },
            { value: '500000', label: '约 0.5 MP（默认），跳过 512×512、保留 1024×512' },
            { value: '786432', label: '约 1024×768 门槛，仅保留中高分辨率素材' },
            { value: '0', label: '关闭像素门槛过滤' },
        ],
        constraints: [
            'drop_lowres_images 关闭时此处数值被忽略。',
        ],
        relatedKeys: ['drop_lowres_images', 'resolution'],
    },
    sample_vae_decode: {
        version: 2,
        summary: '训练中生成预览图时的 VAE 解码设备与分块策略。',
        recommendation: '默认用 tiled（分块 GPU 解码）；预览图解码阶段显存紧张或 OOM 时改用 auto 或 cpu。',
        options: [
            { value: 'tiled', when: '直接分块 GPU 解码，显存峰值低且速度较快（默认）。' },
            { value: 'auto', when: '优先 GPU 解码，遇到 CUDA OOM 时自动依次降级为分块 GPU、分块 CPU。' },
            { value: 'cpu', when: 'GPU 显存余量极小，直接放 CPU 分块解码（耗时较长）。' },
        ],
        cautions: [
            '仅作用于训练预览出图阶段，不改变训练前向/反向传图的显存占用。',
        ],
        advanced: [
            {
                title: '与旧配置键的兼容',
                paragraphs: [
                    '五个模型族共用同一套预览解码策略。旧配置键 qwen_sample_vae_decode 会自动映射到此字段，取值同为 auto / tiled / cpu。',
                ],
            },
        ],
        relatedKeys: ['sample_prompts', 'sample_every_n_steps'],
    },
};
