// 适配器容量、算法家族、路由与扩展方法帮助：核对自 networks/lora_anima/config.py、routing_state.py、networks/plugins/、networks/methods/。
export const FIELD_HELP_ADAPTERS_ZH = {
    network_dim: {
        version: 2,
        summary: '适配器低秩矩阵的维度 rank，决定可训练容量与文件大小。',
        recommendation: '常规角色/画风 LoRA 选 16 或 32（简单概念用 16，复杂画风/多人多元素用 32）；VeRA 需配合随机投影通常设为 256。',
        examples: [
            { value: '16', label: '轻量概念、人物特征或 Krea-2 / Z-Image / Qwen 2.1 常见 rank' },
            { value: '32', label: 'Anima / MOSS 常见 rank，适合画风或复杂细节' },
            { value: '256', label: 'VeRA 冻结随机投影推荐维度' },
        ],
        cautions: [
            '不同结构（LoRA vs LoHa/LoKr/VeRA）的 dim 含义不同，不能直接按数值对比参数量。',
        ],
        relatedKeys: ['network_alpha', 'lora_adapter_kind'],
    },
    network_alpha: {
        version: 2,
        summary: '更新缩放分子，普通 LoRA 实际缩放倍率为 alpha / dim。',
        recommendation: '通常设为与 network_dim 相等（缩放 1.0）或一半（dim / 2，缩放 0.5）；修改 rank 时建议按比例同步调整，保持等效学习尺度。',
        examples: [
            { value: '等于 dim（如 32）', label: '缩放比 1.0，多数 gui-methods 默认配置' },
            { value: 'dim / 2（如 8/16）', label: '缩放比 0.5，常用于抑制过拟合并温和学习' },
        ],
        cautions: [
            'CLI 未配置 network_alpha 时兜底是 1 而非等于 dim，漏写会意外把缩放变成 1/dim。',
        ],
        relatedKeys: ['network_dim', 'dim_from_weights'],
    },
    lora_target_preset: {
        version: 2,
        summary: '选择五个模型族共用的 LoRA 注入范围，默认覆盖注意力与 MLP/FFN 主要权重。',
        recommendation: '通常保持 attn_mlp；显存紧张时选 attn；需要额外学习块内调制或门控层时选 all。',
        options: [
            { value: 'attn_mlp', when: '默认档：覆盖注意力与 MLP/FFN 主要权重（推荐）。' },
            { value: 'attn', when: '轻量档：仅覆盖注意力投影，可降低显存占用。' },
            { value: 'all', when: '扩展档：在 attn_mlp 基础上纳入块内调制或门控层（以各族实际结构为准）。' },
        ],
        notes: [
            '各族目标：Anima（self/cross attn + mlp，all 加 adaln_*）；Krea-2（attn + mlp，all 加 attn.gate）；Z-Image（attention + feed_forward，all 加 adaLN_modulation）；Qwen 2.1（attn + img_mlp，all 预留 img_mod）；MOSS-Image（q/k/v/o + ffn_up_gate/ffn_down，块内无额外 Linear，all 与 attn_mlp 等效）。',
            '显式 network_args 中的 exclude_patterns、include_patterns 或 unet_target_replace_modules 仍优先于预设默认。',
        ],
        relatedKeys: ['network_dim', 'network_alpha', 'train_adaln', 'network_args', 'model_family'],
    },
    network_module: {
        version: 2,
        summary: '加载训练网络结构的 Python 模块入口。',
        recommendation: '普通 LoRA / DoRA / LoHa / LoKr / VeRA / MoE 全都选 networks.lora_anima；其余仅在运行对应专项方法时选用。',
        options: [
            { value: 'networks.lora_anima', when: '标准 LoRA 家族及其变体（通用推荐）。' },
            { value: 'networks.methods.ip_adapter', when: 'IP-Adapter 参考图视觉条件训练（仅 Anima）。' },
            { value: 'networks.methods.easycontrol', when: 'EasyControl 参考图控制训练（仅 Anima）。' },
            { value: 'networks.methods.soft_tokens', when: 'Soft Tokens 文本侧可学习提示训练（仅 Anima）。' },
        ],
        constraints: [
            { text: 'Krea-2 / Z-Image / Qwen 2.1 / MOSS 仅支持 networks.lora_anima（method adapters 仅 Anima 开放）。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['model_family', 'network_args'],
    },
    network_args: {
        version: 2,
        summary: '传给网络模块的附加参数列表（["key=value"] 字符串数组）。',
        recommendation: '没有特殊脚本参数需求时留空；填写时只写已有表单字段未覆盖到的底层参数。',
        examples: [
            { value: '["mode=cond", "cond_hidden_dim=256"]', label: 'TOML 字符串数组写法示例' },
        ],
        cautions: [
            '尽量不要在 network_args 里重复写已有表单字段（如 dora_wd），避免冲突或难排查实际生效值。',
        ],
        relatedKeys: ['network_module'],
    },
    network_train_unet_only: {
        version: 2,
        summary: '只把适配器挂载到 DiT 主干网络，保持文本编码器冻结。',
        recommendation: '始终保持开启（true）；当前所有模型族都通过预处理 TE 缓存训练，文本编码器冻结。',
        constraints: [
            { text: 'Qwen 2.1 与 MOSS-Image 强制要求此项为 true。', families: ['qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['network_module', 'model_family'],
    },
    network_weights: {
        version: 2,
        summary: '已有适配器检查点路径，用于在此基础上继续微调（热启动）。',
        recommendation: '从头新训留空；在旧 LoRA 上继续调整时填对应 .safetensors 路径。若要断点续训优化器进度，请用恢复入口而非这里。',
        cautions: [
            '只载入适配器权重进行热启动，不会恢复优化器状态、学习率调度进度或步数。',
        ],
        relatedKeys: ['dim_from_weights', 'network_module'],
    },
    dim_from_weights: {
        version: 2,
        summary: '加载 network_weights 时直接从检查点推导出 rank 与 alpha，忽略表单手填值。',
        recommendation: '热启动已有权重且沿用原结构时开启；从零开训时保持关闭。',
        relatedKeys: ['network_weights', 'network_dim', 'network_alpha'],
    },
    use_ortho: {
        version: 2,
        summary: '启用 OrthoLoRA 正交参数化约束，抑制不同概念之间的方向串扰。',
        recommendation: '多角色混合或想减少画面漂移污染时用 OrthoLoRA 变体开启；常规单概念关闭。',
        constraints: [
            { text: '不与 DoRA、LoHa、LoKr、GLoRA、VeRA 或 MoE 共用；Qwen 2.1 与 MOSS 不支持。', families: ['qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['lora_adapter_kind', 'dora_wd'],
    },
    use_timestep_mask: {
        version: 2,
        summary: '启用 T-LoRA 按噪声时间步动态调节活跃 rank（高噪声少秩、低噪声渐放开）。',
        recommendation: '主攻主次分离（避免过早把细节记住）时使用 T-LoRA 变体开启，配合 min_rank 与 alpha_rank_scale。',
        constraints: [
            { text: 'Qwen 2.1 与 MOSS-Image 不支持 T-LoRA。', families: ['qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['min_rank', 'alpha_rank_scale', 'network_dim'],
    },
    lora_adapter_kind: {
        version: 2,
        summary: '选择互斥的基础适配器矩阵结构。',
        recommendation: '绝大多数场景首选 lora（通用、生态兼容性最好）；想用相同容量换不同归纳偏置时可选 lokr 或 loha。',
        options: [
            { value: 'lora', when: '标准低秩分解，所有模型族与推理器支持最好（推荐）。' },
            { value: 'loha', when: 'Hadamard 乘积（双低秩相乘，同 rank 参数量约为 LoRA 2 倍）。' },
            { value: 'lokr', when: 'Kronecker 乘积分解，适合极高压缩率或画风结构学习。' },
            { value: 'glora', when: '广义低秩结构（输入调制 + 输出增量，需兼容加载器）。' },
            { value: 'vera', when: '共享冻结随机基底只训缩放向量（rank 需设较大如 256）。' },
        ],
        constraints: [
            { text: 'MOSS-Image 与 Qwen 2.1 Edit 仅支持标准 lora；Qwen 2.1 T2I 额外开放 lokr 与 loha。', families: ['moss_image', 'qwen_image_2_1'] },
        ],
        relatedKeys: ['network_dim', 'dora_wd', 'model_family'],
    },
    dora_wd: {
        version: 2,
        summary: '启用 DoRA（Weight-Decomposed LoRA），将方向更新与输出幅度缩放分开学习。',
        recommendation: '仅在标准 LoRA 下希望提升风格/细节拟合度时开启；会比纯 LoRA 略慢一点并略增显存。',
        cautions: [
            '导出包含 dora_scale 键，下游 ComfyUI/推理脚本需支持 DoRA；部分合并脚本无法按纯 LoRA 折叠。',
        ],
        constraints: [
            { text: '仅支持标准 lora 结构（不能与 LoHa/LoKr/GLoRA/VeRA/Ortho/MoE 混开）；Qwen 2.1 与 MOSS 不支持。', families: ['qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['lora_adapter_kind', 'model_family'],
    },
    use_glora: {
        version: 2,
        summary: '底层 GLoRA 开关，UI 请优先通过 lora_adapter_kind 选择 glora。',
        recommendation: '从 lora_adapter_kind 下拉选 glora 即可，无需单独手改此开关。',
        advanced: [{ title: '计算路径', paragraphs: ['同时调制 Linear 输入激活并叠加输出低秩增量，权重依赖原底模结构。'] }],
        relatedKeys: ['lora_adapter_kind'],
    },
    use_vera: {
        version: 2,
        summary: '底层 VeRA 开关，UI 请优先通过 lora_adapter_kind 选择 vera。',
        recommendation: '从 lora_adapter_kind 下拉选 vera；注意把 network_dim 设大（如 256）并适当加大 learning_rate（如 2e-4）。',
        relatedKeys: ['vera_projection_prng_key', 'vera_d_initial', 'vera_save_projection'],
    },
    use_lokr: {
        version: 2,
        summary: '底层 LoKr 开关，UI 请优先通过 lora_adapter_kind 选择 lokr。',
        recommendation: '从 lora_adapter_kind 下拉选 lokr，再按需调整 lokr_factor 与是否分解 W2。',
        relatedKeys: ['lokr_factor', 'lokr_full_factor', 'lokr_decompose_w2'],
    },
    use_loha: {
        version: 2,
        summary: '底层 LoHa 开关，UI 请优先通过 lora_adapter_kind 选择 loha。',
        recommendation: '从 lora_adapter_kind 下拉选 loha，常搭配 8e-5 左右学习率起步。',
        advanced: [{ title: '参数规模', paragraphs: ['每层学习四个低秩矩阵（两对乘积的逐元素乘），同 rank 下参数量约为普通 LoRA 的两倍。'] }],
        relatedKeys: ['lora_adapter_kind', 'network_dim', 'model_family'],
    },
    lokr_factor: {
        version: 2,
        summary: 'LoKr Kronecker 因子切分系数（可选 2/4/8/16，默认 8）。',
        recommendation: '一般用默认 8；想让单个 LoKr 文件更小改 16，想堆更多参数改 4。',
        examples: [
            { value: '8', label: '常规平衡分解因子（默认）' },
            { value: '4', label: '更大的因子矩阵与拟合容量' },
            { value: '16', label: '更小的因子体积，压缩率高' },
        ],
        advanced: [{ title: '切分逻辑', paragraphs: ['按输入输出维度自动寻找接近 factor 的因式分解尺寸，并非死板硬切成固定方形矩阵。'] }],
        relatedKeys: ['lokr_use_einsum', 'lokr_decompose_w2'],
    },
    lokr_factor_group_size: {
        version: 2,
        summary: 'LoKr 分组投影每次处理的输出因子组数（可选 1/2/4/8，默认 8）。',
        recommendation: '保持默认 8 跑得最快；若 LoKr 投影峰值显存偏高，依次降成 4、2 或 1。',
        examples: [
            { value: '8', label: '最大吞吐默认档（默认）' },
            { value: '2 ~ 4', label: '降低临时张量峰值显存' },
        ],
        relatedKeys: ['lokr_project_chunk_bytes'],
    },
    lokr_use_einsum: {
        version: 2,
        summary: '使用结构化 einsum 路径计算 LoKr，避免实例化巨大的完整 Kronecker 增量矩阵。',
        recommendation: '保持开启（true，默认），能显著省显存与提速；仅排查算子差异时关闭。',
        relatedKeys: ['lokr_decompose_w2', 'lokr_factor'],
    },
    lokr_full_factor: {
        version: 2,
        summary: '显式使用完整 W2 因子布局（默认 true），取代早期 114514 魔法 rank 写法。',
        recommendation: '使用完整 W2 的 LoKr 保持开启（true），并填写正常的 dim/alpha。与 lokr_decompose_w2 互斥。',
        cautions: [
            '与 lokr_decompose_w2 互斥，需要分解 W2 省体积时请关掉本项。',
        ],
        relatedKeys: ['lokr_decompose_w2', 'lokr_allow_legacy_dim', 'network_alpha'],
    },
    lokr_allow_legacy_dim: {
        version: 2,
        summary: '兼容读取历史旧版 LoKr 常用的 network_dim=114514 哨兵配置（默认 false）。',
        recommendation: '新训练始终关闭；仅热启动极早期的 114514 LoKr 旧权重时临时开启。',
        cautions: [
            '开启且使用 114514 时会沿用 alpha/114514 缩放，直接改回普通 dim 会改变学习率尺度。',
        ],
        relatedKeys: ['lokr_full_factor', 'network_weights'],
    },
    lokr_decompose_w2: {
        version: 2,
        summary: '是否把较大的 LoKr W2 矩阵也进一步拆成低秩乘积以缩小体积。',
        recommendation: '默认 false 用完整 W2；当因子太大想按 network_dim 压缩 W2 参数时开启（需关闭 lokr_full_factor）。',
        cautions: [
            '与 lokr_full_factor 互斥。',
        ],
        relatedKeys: ['network_dim', 'lokr_full_factor'],
    },
    lokr_project_chunk_bytes: {
        version: 2,
        summary: 'LoKr 行分块投影的临时张量目标字节上限（单位：字节，默认 4194304 = 4 MiB）。',
        recommendation: '保持默认 4 MiB（4194304）；若遇到投影显存峰值报错降成 1048576（1 MiB），大卡可提至 8–16 MiB。',
        examples: [
            { value: '4194304', label: '4 MiB 默认分块上限（默认）' },
            { value: '1048576', label: '1 MiB，极端省显存' },
            { value: '16777216', label: '16 MiB，减少循环拆分开销' },
        ],
        relatedKeys: ['lokr_factor_group_size'],
    },
    vera_projection_prng_key: {
        version: 2,
        summary: 'VeRA 冻结随机投影矩阵的生成种子（整数，默认 0）。',
        recommendation: '保持默认 0 即可；仅在同一个结构想换一套随机投影正交基底做对照时改 1/2/3。',
        examples: [
            { value: '0', label: '默认确定性随机投影种子（默认）' },
        ],
        relatedKeys: ['vera_save_projection', 'network_weights'],
    },
    vera_d_initial: {
        version: 2,
        summary: 'VeRA 缩放向量 lambda_d 的初始值（常见 0.01–0.2，默认 0.1）。',
        recommendation: '通常保持 0.1；觉得初期收敛太慢可试 0.2，觉得起步太猛改 0.05。',
        examples: [
            { value: '0.1', label: '标准默认初始缩放值（默认）' },
            { value: '0.05', label: '更温和的初始梯度规模' },
        ],
        advanced: [{ title: '零初始输出', paragraphs: ['输出侧向量 lambda_b 初始为 0，所以第 0 步更新严格为 0，lambda_d 主要决定初期梯度幅度。'] }],
        relatedKeys: ['use_vera'],
    },
    vera_save_projection: {
        version: 2,
        summary: '是否把 VeRA 随机投影矩阵一并存进权重文件（关闭体积极小，开启方便单文件迁移）。',
        recommendation: '用配套脚本推理保持 false（按 prng_key 现场确定性还原，文件仅几 MB）；需要兼容第三方直接读权重可开启。',
        relatedKeys: ['vera_projection_prng_key'],
    },
    min_rank: {
        version: 2,
        summary: 'T-LoRA 动态日程保底保留的最小活跃 rank（整数，默认 4 或 1–8）。',
        recommendation: '32 rank 下常设 4–8；确保它小于你的 network_dim。',
        examples: [
            { value: '4', label: '高噪声阶段最少保留 4 个活跃秩通道（常见默认）' },
        ],
        relatedKeys: ['use_timestep_mask', 'network_dim', 'alpha_rank_scale'],
    },
    alpha_rank_scale: {
        version: 2,
        summary: 'T-LoRA 随时间步释放活跃 rank 的曲线指数（默认 1.0 表示线性释放）。',
        recommendation: '保持 1.0 线性节奏；设成 2.0 以上会让中期噪声段保持较少 rank、把大部分容量留到接近成图的低噪细节步。',
        examples: [
            { value: '1.0', label: '随去噪步数线性递增开放 rank' },
            { value: '2.0', label: '偏重后期低噪声细节再放开完整 rank' },
        ],
        advanced: [{ title: '调度公式', paragraphs: ['活跃 rank ≈ min_rank + (dim - min_rank) × (1 - t / max_t)^指数，仅在训练前向有效，导出合并依然用全 rank。'] }],
        relatedKeys: ['min_rank', 'use_timestep_mask'],
    },
    use_moe_style: {
        version: 2,
        summary: 'MoE 路由三轴之一：多专家低秩矩阵的共享结构（false / shared_A / independent_A）。',
        recommendation: '普通 LoRA 选 false；用 Hydra 风格多专家共享输入投影选 shared_A；用 FeRA 独立专家选 independent_A。',
        options: [
            { value: 'false', when: '关闭 MoE 多专家路由（默认）。' },
            { value: 'shared_A', when: 'Hydra 风格：所有专家共享降维 A 矩阵，节省参数量。' },
            { value: 'independent_A', when: 'FeRA 风格：每个专家各自拥有独立的 A/B 矩阵。' },
        ],
        constraints: [
            { text: 'Qwen 2.1 与 MOSS-Image 不支持 MoE 专家结构。', families: ['qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['route_per_layer', 'router_source', 'num_experts'],
    },
    route_per_layer: {
        version: 2,
        summary: 'MoE 路由三轴之二：每层各算各的路由（true），还是全网共用一个全局路由（false）。',
        recommendation: '按需配套选择：router_source=input 时必选 true；全局 FEI/时间步/文本特征通常设 false（省路由开销）。',
        options: [
            { value: 'true', when: '每层独立选专家（使用 input 逐层隐状态信号时必选）。' },
            { value: 'false', when: '全网每步共用一次路由分数（FEI / Sigma / crossattn_emb 常用）。' },
        ],
        relatedKeys: ['use_moe_style', 'router_source'],
    },
    router_source: {
        version: 2,
        summary: 'MoE 路由三轴之三：路由器根据什么输入信号决定各专家权重。',
        recommendation: '非 MoE 选 none；Hydra 按图像特征逐层分工选 input；FeRA 按频率特征全局路由选 fei，按时间步选 sigma。',
        options: [
            { value: 'none', when: '非 MoE 适配器（默认）。' },
            { value: 'input', when: '按每层激活特征分流（Hydra 常用，需 route_per_layer=true）。' },
            { value: 'fei', when: '按噪声图频率能量比例分流（FeRA 常用）。' },
            { value: 'sigma', when: '按当前去噪时间步分流专家。' },
            { value: 'crossattn_emb', when: '按全局文本交叉注意力嵌入分流，需 route_per_layer=false。' }
        ],
        advanced: [{ title: '文本特征路由', paragraphs: ['部分方法在配置文件支持全局 crossattn_emb 路由，但 Chimera 的内容路由由专门字段 content_router_source 控制。'] }],
        relatedKeys: ['use_moe_style', 'route_per_layer'],
    },
    num_experts: {
        version: 2,
        summary: 'MoE 池里的专家数量（可选 2/4/6/8）。',
        recommendation: '日常用 4 个专家起步最稳；任务简单或怕算力开销用 2，素材风格/角色极其多样试 6 或 8。',
        examples: [
            { value: '4', label: '最常用均衡专家数' },
            { value: '2', label: '轻量分组实验' },
        ],
        relatedKeys: ['use_moe_style', 'balance_loss_weight'],
    },
    balance_loss_weight: {
        version: 2,
        summary: 'MoE 专家负载均衡辅助损失的权重（常见 1e-4 ~ 1e-2，0 为关闭）。',
        recommendation: '一般用方法默认值（如 1e-3 或 2e-6 量级）；只在日志显示某些专家长期 0 占比死掉时适当调大。',
        examples: [
            { value: '0.001', label: '常规标准专家均衡起步参考' },
            { value: '0', label: '不强迫均匀分流（允许专家自然垄断或分化）' },
        ],
        relatedKeys: ['balance_loss_warmup_ratio', 'per_bucket_balance_weight'],
    },
    balance_loss_warmup_ratio: {
        version: 2,
        summary: '前多少比例的训练步数暂不加负载均衡损失（0–1，如 0.1 = 前 10% 关闭）。',
        recommendation: '通常设 0.05–0.1，让前期路由器自由找准偏好，过了预热比例再开始防塌缩。',
        examples: [
            { value: '0.1', label: '前 10% 步数关闭均衡约束，之后切换目标权重' },
        ],
        advanced: [{ title: '切换方式', paragraphs: ['不是线性爬坡，而是前段权重为 0，达到总步数 × 比例后切到目标值。'] }],
        relatedKeys: ['balance_loss_weight'],
    },
    network_router_lr_scale: {
        version: 2,
        summary: '路由器参数组相对于基础学习率（learning_rate）的倍率，默认 1.0。',
        recommendation: '保持 1.0–2.0；路由长期卡死不动可提至 5.0–10.0，路由跳变剧烈则降到 0.5–1.0。',
        examples: [
            { value: '1.0', label: '路由器与 LoRA 主体同速更新' },
            { value: '2.0 ~ 5.0', label: '让路由器比专家 LoRA 更快学会分流' },
        ],
        relatedKeys: ['learning_rate', 'router_tau'],
    },
    router_targets: {
        version: 2,
        summary: '限定哪些匹配层名的模块装配 MoE 路由器（正则表达式）。',
        recommendation: '保持当前模型方法自带的正则匹配，改后在启动日志确认匹配层数不为 0。',
        relatedKeys: ['model_family', 'use_moe_style'],
    },
    sigma_feature_dim: {
        version: 2,
        summary: 'Sigma 路由器把标量时间步编码成的特征向量维度。',
        recommendation: '保持方法默认值即可（例如 16 或 32）；热启动已有权重时不要改动。',
        relatedKeys: ['router_source', 'network_weights'],
    },
    per_bucket_balance_weight: {
        version: 2,
        summary: '在每个噪声 sigma 分桶内部各自算均衡损失的额外权重（0 为关闭）。',
        recommendation: '用 sigma 桶路由实验时一般保持方法默认值（如 1e-3 量级）；太大可能把按噪声段专精的专家抹平。',
        relatedKeys: ['balance_loss_weight', 'num_sigma_buckets'],
    },
    num_sigma_buckets: {
        version: 2,
        summary: '按噪声强弱把时间步划分成的分桶数量（可选 2/3/4）。',
        recommendation: '通常选 2（高噪构图 / 低噪细节）或 3（构图 / 过渡 / 细节）。',
        examples: [
            { value: '2', label: '高噪声 + 低噪声两段分工' },
            { value: '3', label: '前中后三段噪声分工' },
        ],
        relatedKeys: ['sigma_bucket_boundaries', 'num_experts'],
    },
    specialize_experts_by_sigma_buckets: {
        version: 2,
        summary: '强制把专家按组绑死到不同的噪声 sigma 桶，禁止跨桶抢用。',
        recommendation: '只想硬隔离高噪/低噪专家时开启；允许专家自主决定什么时候出手则保持关闭。',
        constraints: [
            '开启时要求 num_sigma_buckets > 1，且 num_experts 必须能被 num_sigma_buckets 整除。',
        ],
        relatedKeys: ['num_sigma_buckets', 'num_experts', 'sigma_bucket_boundaries'],
    },
    sigma_bucket_boundaries: {
        version: 2,
        summary: '自定义噪声分桶边界列表（须从 0 开始到 1 结束，共 桶数+1 个递增数）。',
        recommendation: '留空使用均分默认即可；仅在开启按桶硬专精且明确想划出不同区间（如 [0, 0.3, 0.7, 1]）时填写。',
        examples: [
            { value: '[0, 0.3, 0.7, 1]', label: '3 个噪声桶的自定义切分边界（共 4 个数）' },
        ],
        relatedKeys: ['num_sigma_buckets', 'specialize_experts_by_sigma_buckets'],
    },
    add_reft: {
        version: 2,
        summary: '在 DiT 残差流上附加 ReFT 表示干预分支（不能静态折叠进 Linear）。',
        recommendation: '需要做隐藏态直接引导时通过 ReFT 变体开启，常规训练保持关闭。',
        cautions: [
            'ReFT 是残差表示干预而非矩阵权重增量，不能用普通 merge 静态折叠合并成底模。',
        ],
        constraints: [
            { text: 'Qwen 2.1 与 MOSS-Image 暂不支持 ReFT。', families: ['qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['reft_dim', 'reft_alpha', 'reft_layers'],
    },
    reft_dim: {
        version: 2,
        summary: 'ReFT 表示干预投影的秩（可选 16/32/64/128）。',
        recommendation: '常用 16 或 32 起步，表达复杂属性或大变化再提至 64。',
        examples: [
            { value: '16 ~ 32', label: 'ReFT 常规起步秩' },
        ],
        relatedKeys: ['reft_alpha', 'reft_layers', 'add_reft'],
    },
    reft_alpha: {
        version: 2,
        summary: 'ReFT 干预的缩放分子（实际缩放在 reft_alpha / reft_dim）。',
        recommendation: '通常设为与 reft_dim 相等（如均设 32，保持 1.0 缩放）。',
        relatedKeys: ['reft_dim'],
    },
    reft_layers: {
        version: 2,
        summary: '指定哪些层挂载 ReFT 干预（支持 presets 或逗号层号）。',
        recommendation: '通常选 last_8（靠输出的后 8 层，语义与构图效果集中）或 stride_2（隔层插）。',
        options: [
            { value: 'last_8', when: '仅在最后 8 层施加干预（常用推荐）。' },
            { value: 'first_4', when: '只在前 4 层施加浅层条件干预。' },
            { value: 'stride_2', when: '每隔一层均匀介入一次。' },
            { value: 'all', when: '全部 Transformer 块接入（参数最多）。' },
        ],
        relatedKeys: ['add_reft', 'model_family'],
    },
    layer_start: {
        version: 2,
        summary: '从第几号层（0-based 整数）开始挂载适配器，0 表示从第一层起全部挂载。',
        recommendation: '常规训练保持 0（全层挂载）；想保留早期底层特征不动、只改中高层时可填 4–10。',
        examples: [
            { value: '0', label: '从第 0 层起全部挂载（默认）' },
            { value: '8', label: '跳过前 8 层（0–7 层冻结不挂），只训后段层' },
        ],
        constraints: [
            { text: 'Z-Image、Qwen 2.1 与 MOSS-Image 暂忽略或不支持局部 layer_start 过滤。', families: ['z_image', 'qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['model_family', 'network_module'],
    },
    use_ip_adapter: {
        version: 2,
        summary: '启用 IP-Adapter 参考图视觉引导训练方法（仅 Anima 支持）。',
        recommendation: '做参考图生图引导训练时选 IP-Adapter 变体开启，并配齐参考图数据与特征缓存。',
        constraints: [
            { text: '仅面向 Anima 的专属方法，其余模型族不支持。', families: ['anima', 'krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['network_module', 'ip_pair_mode', 'ip_features_cache_to_disk'],
    },
    ip_image_drop_p: {
        version: 2,
        summary: '训练期随机把 IP 参考图置零的概率（范围 0–1，如 0.1 = 10%）。',
        recommendation: '常设 0.05–0.1，用来保留模型的纯文生图与无条件 CFG 能力；希望极限死贴参考图设为 0。',
        examples: [
            { value: '0.1', label: '10% 概率丢弃图像条件（常用起步值）' },
            { value: '0', label: '全程保留参考图引导' },
        ],
        relatedKeys: ['use_ip_adapter'],
    },
    ip_features_cache_to_disk: {
        version: 2,
        summary: '把 IP 参考图的视觉编码特征预先缓存到磁盘，加速训练并支持异图配对。',
        recommendation: '除了开启 PE-LoRA 必须在线重算编码外，其余一律保持 true。',
        cautions: [
            '与 PE-LoRA（在线微调视觉编码器）冲突，开 PE-LoRA 时需关闭。',
        ],
        relatedKeys: ['ip_pair_mode'],
    },
    validation_baselines: {
        version: 2,
        summary: '验证阶段额外跑“去图/错图对比前向”，确认模型是真的在用参考图而不是忽略它。',
        recommendation: '调试 IP-Adapter 是否真正起作用时开启；正式跑长训为了验证快可关闭。',
        relatedKeys: ['use_ip_adapter'],
    },
    ip_pair_mode: {
        version: 2,
        summary: 'IP-Adapter 选择参考图与目标图的配对方式。',
        recommendation: '只要准备了同一角色多张不同图（防模型只会“整图原样复读”），优先用 identity；没有多角度图库则用 self。',
        options: [
            { value: 'identity', when: '从同角色/同画师的其他照片中挑参考图（防复制贴图捷径，推荐）。' },
            { value: 'identity_cross_artist', when: '强制跨画师同角色配对（进一步解耦画风，仅留角色长相）。' },
            { value: 'self', when: '用同一张图当参考图，无需索引（仅作基础对照，易学成原图抄袭）。' },
        ],
        relatedKeys: ['ip_pair_prob', 'ip_pair_min_level', 'ip_features_cache_to_disk'],
    },
    ip_pair_prob: {
        version: 2,
        summary: '在异图配对模式下，尝试抽取不同图作参考的概率（0–1，默认 0.8 = 80%）。',
        recommendation: '保持默认 0.8（80% 异图 + 20% 原图混合）最稳；数据足够丰富想严防复制可调到 1.0。',
        examples: [
            { value: '0.8', label: '80% 概率异图参考，20% 原图自参考（UI 默认）' },
            { value: '1.0', label: '尽量全用异图（无候选图时仍会安全回退原图）' },
        ],
        relatedKeys: ['ip_pair_mode', 'ip_pair_min_level'],
    },
    ip_pair_min_level: {
        version: 2,
        summary: '异图配对找不到严格同角色图时，允许放宽检索的最低标签层级。',
        recommendation: '做角色一致必选 character；如果数据集几乎没有同角色多图但想按风格/画风学，再放宽到 artist。',
        options: [
            { value: 'character', when: '严格限定同角色异图（角色一致性首选）。' },
            { value: 'copyright', when: '找不到同角色时可放宽到同作品其它角色。' },
            { value: 'artist', when: '允许放宽到同画师其它图片（UI 默认值）。' },
        ],
        relatedKeys: ['ip_pair_mode'],
    },
    ip_pair_caption_strip_p: {
        version: 2,
        summary: '异图配对步中随机抹掉标注里角色/作品名标签的概率（0–1，默认 0），逼模型去参考图找身份。',
        recommendation: '保持 0（使用快速磁盘文本缓存时本项不会生效）；只有关闭 TE 缓存做文本脱敏实验时设 0.3–0.5。',
        cautions: [
            '启用了 use_text_cache 时缓存特征已经写死，这里设为非零也不会改变编码出来的文本。',
        ],
        relatedKeys: ['ip_pair_mode', 'use_text_cache'],
    },
    use_easycontrol: {
        version: 2,
        summary: '启用 EasyControl 图像条件控制分支方法（仅 Anima 支持）。',
        recommendation: '训练线稿/深度图/参考条件控制时通过 EasyControl 变体开启。',
        constraints: [
            { text: '仅面向 Anima 的专属方法，其余模型族不支持。', families: ['anima', 'krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
        ],
        relatedKeys: ['network_module', 'easycontrol_drop_p', 'easycontrol_cond_noise_max'],
    },
    easycontrol_drop_p: {
        version: 2,
        summary: '训练 EasyControl 时随机丢弃控制图的概率（0–1，如 0.1 = 10%）。',
        recommendation: '常设 0.05–0.15 保持纯文生图与无条件引导能力；需要最强控制力时设为 0。',
        examples: [
            { value: '0.1', label: '10% 概率不给控制图，稳住空条件分支' },
        ],
        relatedKeys: ['use_easycontrol'],
    },
    easycontrol_cond_noise_max: {
        version: 2,
        summary: '向 EasyControl 控制图加入高斯噪声的最大强度（默认 0 关闭）。',
        recommendation: '日常清晰控制图保持 0；如果推理时参考图经常糊或有压缩噪点，可尝试 0.05–0.1 做抗噪增强。',
        examples: [
            { value: '0', label: '不对控制图加噪（默认）' },
            { value: '0.05', label: '轻度抗噪增强起步值' },
        ],
        relatedKeys: ['use_easycontrol'],
    },
    use_hydra: {
        version: 2,
        summary: '已废弃的旧 Hydra 开关（配置解析已拒绝读取）。',
        recommendation: '从配置中删掉它；请改设 use_moe_style=shared_A + route_per_layer=true + router_source=input。',
        relatedKeys: ['use_moe_style', 'route_per_layer', 'router_source'],
    },
    use_sigma_router: {
        version: 2,
        summary: '已废弃的旧 Sigma 路由开关（配置解析已拒绝读取）。',
        recommendation: '从配置中删掉它；请改设 router_source=sigma 并配合 use_moe_style。',
        relatedKeys: ['router_source', 'use_moe_style', 'route_per_layer'],
    },
    fera_num_bands: {
        version: 2,
        summary: 'FeRA 频率能量一致性辅助损失（FECL）把频谱拆成的频带数（整数）。',
        recommendation: '保持方法默认（常见 4 或 8）；不开启 fera_fecl_weight 时此项无影响。',
        relatedKeys: ['fera_fecl_weight', 'fei_feature_dim'],
    },
    fei_feature_dim: {
        version: 2,
        summary: 'FEI 路由器输入向量的特征维度（默认 2，即低频与高频两项能量比）。',
        recommendation: '保持默认 2 即可；热启动已有 FeRA 权重时切勿修改维度。',
        advanced: [{ title: '特征构成', paragraphs: ['提取自当前带噪 latent 的归一化高低频能量分布比例，与文本或专家数量无关。'] }],
        relatedKeys: ['router_source', 'fei_sigma_low_div'],
    },
    fei_sigma_low_div: {
        version: 2,
        summary: 'FEI 提取低频能量时高通/低通滤波截止尺度的除数。',
        recommendation: '保持方法默认值（通常无需手改）；仅复现频率消融时调节。',
        cautions: [
            '这是频域空间滤波器半径除数，不是去噪时间步 sigma 桶。',
        ],
        relatedKeys: ['fei_feature_dim', 'router_source'],
    },
    router_hidden_dim: {
        version: 2,
        summary: '全局路由 MLP 隐藏层神经元宽度。',
        recommendation: '保持方法默认值（如 32 或 64）；增加宽度对全局低维信号提升有限且不能兼容旧权重续训。',
        relatedKeys: ['route_per_layer', 'network_weights'],
    },
    router_tau: {
        version: 2,
        summary: '路由 softmax 的温度系数（默认通常为 1.0）。',
        recommendation: '保持 1.0；希望专家选拔更极致（赢家通吃）降到 0.5，希望各专家权重更平缓柔和升到 2.0。',
        examples: [
            { value: '1.0', label: '标准 softmax 温度（默认）' },
            { value: '0.5', label: '更尖锐的专家选择倾向' },
            { value: '2.0', label: '更柔和均衡的专家权重混合' },
        ],
        relatedKeys: ['balance_loss_weight'],
    },
    fera_fecl_weight: {
        version: 2,
        summary: 'FeRA 频率能量一致性辅助损失（FECL）的权重，0 表示关闭。',
        recommendation: '常规 FeRA 保持 0；仅在做频率对齐实验时给小权重（如 0.01–0.1）。',
        relatedKeys: ['fera_num_bands', 'fei_sigma_low_div'],
    },
    content_router_source: {
        version: 2,
        summary: 'ChimeraHydra 内容专家池的路由器信号来源。',
        recommendation: 'Chimera 全局内容池选 crossattn_emb（基于文本条件特征路由）。',
        options: [{ value: 'crossattn_emb', when: '用文本嵌入特征控制内容专家权重（推荐默认）。' }],
        relatedKeys: ['content_router_layer_norm', 'content_router_init_std', 'router_source'],
    },
    content_router_init_std: {
        version: 2,
        summary: 'Chimera 内容路由器输出层的随机初始化标准差（默认 0.001）。',
        recommendation: '保持默认 0.001 即可（非零微扰助推早期快速分化，设太大容易初期一边倒）。',
        examples: [
            { value: '0.001', label: '温和打破对称性的小标准差（UI 默认）' },
        ],
        relatedKeys: ['content_router_source'],
    },
    content_router_layer_norm: {
        version: 2,
        summary: 'Chimera 全局内容路由输入特征之前是否先做 LayerNorm 归一化（默认 true）。',
        recommendation: '保持开启（true，稳住文本向量尺度差异）；续训已有 Chimera 权重时保持和原训练一致。',
        relatedKeys: ['content_router_source', 'network_weights'],
    },
};
