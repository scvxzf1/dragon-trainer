// 系统资源、显存交换、量化、分布式与诊断帮助：核对自 compat_matrix.py、moss_compat.py、pp/、auto_block_swap/、offloading.py。
export const FIELD_HELP_RESOURCES_ZH = {
  attn_mode: {
    version: 2,
    summary: '选择注意力后端。MOSS-Image 在 SM75 上使用 FP16 和 retain_attention 时建议选 mem_efficient。',
    recommendation: '支持 FlashAttention 的显卡优先选 flash；旧卡（如 V100）或遇到内核报错时改选 torch / sdpa。',
    options: [
      { value: 'flash', when: '追求最快速度与低显存，且环境已装 flash-attn。' },
      { value: 'torch', when: 'PyTorch 原生调度最稳（旧卡、MOSS 或排障时选此项）。' },
      { value: 'sdpa', when: 'PyTorch SDPA（Krea-2 / Z-Image / Qwen / MOSS 下等效 torch）。' },
      { value: 'mem_efficient', when: 'Anima 或 MOSS-Image 使用 PyTorch 省显存注意力时。MOSS 在 SM75 上可配合 FP16 和 retain_attention 使用专用 FA2 反向核。' },
      { value: 'xformers', when: 'Anima 环境已安装兼容版 xformers 时。' },
      { value: 'sageattn', when: 'Anima 仅推理对比用（训练不开放）。' },
      { value: 'flex', when: 'Anima 启用 PyTorch FlexAttention 时。' },
    ],
    constraints: [
      { text: 'MOSS-Image 支持 torch、sdpa、mem_efficient 和 flash（限 BF16），不支持 xformers。', families: ['moss_image'] },
      { text: 'Krea-2、Z-Image 与 Qwen-Image 2.1 开放 torch / sdpa / flash（后两者 flash 仅限 BF16）。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['v100_flash_stability', 'debug_finite_checks'],
  },
  v100_flash_stability: {
    version: 2,
    summary: 'Anima 在 Tesla V100 等旧卡上排查 FlashAttention 数值异常的诊断模式。',
    recommendation: '常规训练保持 off；V100 建议直接切 attn_mode=torch。仅在复现 Flash 溢出时临时切 hybrid 或 safe。',
    options: [
      { value: 'off', when: '关闭专项诊断（默认）。' },
      { value: 'hybrid', when: '仅把交叉注意力切到 Torch SDPA，用于二分定位溢出层。' },
      { value: 'safe', when: '在关键张量边界提前检查 NaN / Inf。' },
    ],
    constraints: [
      { text: '仅适用于 anima，其他模型族请保持 off。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['attn_mode', 'debug_finite_checks'],
  },
  debug_finite_checks: {
    version: 2,
    summary: '实时检测关键前向/反向张量与梯度的 NaN / Inf，出现异常立即中止。',
    recommendation: '平时保持关闭（有同步耗时）；一旦遇到 Loss 变 NaN 或梯度爆炸，打开用来抓第一处出错点。',
    cautions: [
      '开启后会增加 GPU 同步点，请勿在开启状态下测算正常训练速度。',
    ],
  },
  gradient_checkpointing: {
    version: 2,
    summary: '反向传播时重算前向中间激活，大幅降低激活显存占用（约省 50%–70%）。',
    recommendation: '24 GB 及以下显卡通常建议开启；仅在 48 GB+ 大显存卡且不缺显存时关闭以换取约 20%–30% 速度提升。',
    cautions: [
      '与 selective_checkpoint（非 off）互斥，不能同时开启。',
    ],
    constraints: [
      { text: 'MOSS-Image 与 Qwen 2.1 在 blocks_to_swap > 0 时要求开启完整梯度重算。', families: ['moss_image', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['selective_checkpoint', 'cpu_offload_checkpointing', 'unsloth_offload_checkpointing'],
  },
  unsloth_offload_checkpointing: {
    version: 2,
    summary: '使用 Unsloth 异步路径把检查点中间激活放到主机内存，比普通检查点更省显存。',
    recommendation: '开了普通 gradient_checkpointing 还是 OOM、且主机内存充足时开启（常用于 Anima 极低显存卡）。',
    cautions: [
      '与 blocks_to_swap、cpu_offload_checkpointing、selective_checkpoint 互斥。',
    ],
    constraints: [
      { text: '仅支持 anima，Krea-2 / Z-Image / Qwen 2.1 / MOSS 均不支持。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['gradient_checkpointing', 'cpu_offload_checkpointing'],
  },
  cpu_offload_checkpointing: {
    version: 2,
    summary: '标准 PyTorch CPU 激活卸载路径，把部分检查点中间结果移到主机内存。',
    recommendation: '开启完整梯度检查点后依然 OOM、主机 RAM 宽裕且未使用块交换时再开启。',
    cautions: [
      '要求 gradient_checkpointing=true，且与 blocks_to_swap、Unsloth 卸载、选择性检查点互斥。',
    ],
    constraints: [
      { text: '仅支持 anima，Krea-2 / Z-Image / Qwen 2.1 / MOSS 均不支持。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['gradient_checkpointing', 'blocks_to_swap', 'selective_checkpoint'],
  },
  auto_block_swap: {
    version: 2,
    summary: '启动时自动在显存/内存预算内试探最佳块交换数并覆盖 blocks_to_swap。',
    recommendation: '一般保持关闭、直接手填预设的 blocks_to_swap 最省时间；不想手动调交换数时再开启。',
    cautions: [
      '要求单进程普通 LoRA、完整磁盘缓存、BF16 或 NF4 底模与 BF16 传输。校准进程使用 workers=0，选出的块数仅覆盖本次运行的手动值。',
    ],
    constraints: [
      { text: 'MOSS-Image 支持单进程启动校准（startup）。请选择 BF16 底模和 BF16 传输，并开启完整梯度重算。PP v0 下请关闭 AUTO。', families: ['moss_image'] },
      { text: 'Qwen-Image 2.1 暂不支持 AUTO 块交换。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['auto_block_swap_mode', 'auto_block_swap_preference', 'blocks_to_swap'],
  },
  auto_block_swap_mode: {
    version: 2,
    summary: 'AUTO 块交换策略：只在启动时校准固定值，还是训练期动态微调。',
    recommendation: '绝大多数场景选 startup；仅在 Krea-2 上观察运行期动态调优时选 dynamic。',
    options: [
      { value: 'startup', when: '启动前跑一次短校准确定固定 swap 块数（默认）。' },
      { value: 'dynamic', when: 'Krea-2 运行期每隔固定窗口重评并动态增减交换块。' },
    ],
    constraints: [
      { text: 'dynamic 仅支持 krea2_raw 且要求 compile_block_scope=resident。', families: ['krea2_raw'] },
    ],
    relatedKeys: ['auto_block_swap_interval', 'auto_block_swap'],
  },
  auto_block_swap_interval: {
    version: 2,
    summary: 'dynamic AUTO 模式下，每多少次优化器更新做一次速度与资源评估（默认 8）。',
    recommendation: '通常保持默认 8；觉得采样步抖动影响判断时调高到 16，想更快反应降到 4。',
    examples: [
      { value: '8', label: '每 8 次参数更新评估一次窗口平均耗时（默认）' },
      { value: '16', label: '拉长统计窗口，减少单步抖动误判' },
    ],
    relatedKeys: ['auto_block_swap_mode'],
  },
  auto_block_swap_max_trials: {
    version: 2,
    summary: 'AUTO 启动校准最多尝试多少个候选 swap 块数（默认 6）。',
    recommendation: '通常保持 6；想加快启动校准速度可降为 3–4。',
    examples: [
      { value: '6', label: '最多测试 6 个候选配置（默认）' },
      { value: '3', label: '减少试探轮数，缩短启动耗时' },
    ],
    relatedKeys: ['auto_block_swap', 'auto_block_swap_timeout'],
  },
  auto_block_swap_vram_reserve_percent: {
    version: 2,
    summary: '为系统及其他任务保留的总显存百分比（填百分数，默认 10 即 10%）。',
    recommendation: '单卡独占跑保持 10；如果同卡还开着浏览器/桌面或常爆显存，提高到 15–20。',
    examples: [
      { value: '10', label: '预留 10% 总显存（默认；填 10 而非 0.1）' },
      { value: '15 ~ 20', label: '给桌面显示或其他 GPU 进程留更多安全余量' },
    ],
    cautions: [
      '填入的是 0–100 的百分数（如 10 表示 10%），不是小数 0.1；且基于显卡总容量而非当前空闲值。',
    ],
  },
  auto_block_swap_preference: {
    version: 2,
    summary: 'AUTO 筛选候选交换数时的优先级权衡（平衡 / 省显存 / 省主机内存）。',
    recommendation: '默认选 balanced；显存见底选 vram；Krea-2 物理内存偏小时可选 ram。',
    options: [
      { value: 'balanced', when: '显存够用前提下尽量少换块以兼顾速度（默认）。' },
      { value: 'vram', when: '优先压低显存占用，哪怕多交换几块降点速度。' },
      { value: 'ram', when: 'Krea-2 机器主机内存偏紧，减少 CPU 驻留副本。' },
    ],
    constraints: [
      { text: 'ram 偏好目前仅支持 krea2_raw。', families: ['krea2_raw'] },
    ],
  },
  auto_block_swap_timeout: {
    version: 2,
    summary: 'AUTO 单个探测子进程的超时上限（秒，默认 1800）。',
    recommendation: '一般保持 1800（30 分钟）；首次编译很慢的大模型或极多桶时可提高到 3600。',
    examples: [
      { value: '1800', label: '单次探测上限 30 分钟（默认）' },
      { value: '3600', label: '模型大或首次 compile 耗时较长时放宽到 1 小时' },
    ],
  },
  auto_block_swap_swap_io_limit_mb: {
    version: 2,
    summary: 'AUTO 运行期允许的最高系统分页 IO 限额（MiB，默认 1024；0 为不限）。',
    recommendation: '保持默认 1024 防止硬盘 swap 拖垮系统；确定不会撞到内存天花板可保持原值或按需放宽。',
    examples: [
      { value: '1024', label: '允许最多 1 GiB 换页 IO 作为保护线（默认）' },
      { value: '0', label: '不检查分页 IO 限额（仍受物理内存保留线约束）' },
    ],
  },
  max_token_length: {
    version: 2,
    summary: 'MOSS-Image 文本编码允许的最大 token 长度（1–4096，默认 4096）。',
    recommendation: '短标签一般设为 512 或 1024 即可，省显存也更快；只有特别长的自然语言描述才开到 2048–4096。',
    examples: [
      { value: '512', label: '普通 Danbooru 短 tag 常用，显存与编码耗时低' },
      { value: '1024', label: '中长自然语言描述推荐档位' },
      { value: '4096', label: '长文本最大上限（UI 默认，显存增长快）' },
    ],
    cautions: [
      '该值写进 MOSS 文本缓存身份里，修改后需要重新预处理生成对应缓存。',
    ],
    constraints: [
      { text: '仅用于 moss_image。', families: ['moss_image'] },
    ],
    relatedKeys: ['use_text_cache', 'moss_te_quantization', 'blocks_to_swap'],
  },
  blocks_to_swap: {
    version: 2,
    summary: '把 DiT 的 N 个计算块常驻在主机内存、按步交换进 GPU，0 表示关闭。',
    recommendation: '显存够（24 GB+ 跑 Anima/Krea-2）设 0 最快；16 GB 显卡一般先设 8–12 块，Qwen 2.1 / MOSS 常用 20–24 块。',
    examples: [
      { value: '0', label: '关闭块交换，全模型常驻 GPU（速度最快）' },
      { value: '8 ~ 12', label: 'Anima / Krea-2 在 12–16 GB 显存常见起步区间（上限 26 / 大模型 38）' },
      { value: '20 ~ 24', label: 'Qwen 2.1（上限 30）与 MOSS（上限 40）24 GB 卡常见预设值' },
    ],
    cautions: [
      '与 cpu_offload_checkpointing、unsloth_offload_checkpointing、pipeline_parallel 互斥；开启 auto_block_swap 时本项会被覆盖。',
    ],
    constraints: [
      { text: '各族上限：Anima 26（40块版 38）、Krea-2 26、Z-Image 28、Qwen 2.1 30、MOSS 40。', families: ['anima', 'krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
      { text: 'Qwen 2.1 与 MOSS-Image 在 blocks_to_swap > 0 时须同时开启 gradient_checkpointing。', families: ['qwen_image_2_1', 'moss_image'] },
    ],
    relatedKeys: ['auto_block_swap', 'block_swap_transfer_dtype', 'block_swap_disk_slab_dir', 'block_swap_profile_jsonl'],
  },
  pipeline_parallel: {
    version: 2,
    summary: '开启双卡 1F1B 流水线并行，把模型前后两半拆分到两张 GPU 上联合训练。',
    recommendation: '单卡训练保持关闭；有两张卡且单卡塞不下底模（如 Anima / Krea-2 / MOSS）时开启，并切到 fp16 配合双卡运行。',
    cautions: [
      '当前 PP 会话要求：mixed_precision=fp16、gradient_accumulation_steps=1、关闭 torch_compile 与普通 blocks_to_swap、并提供完整缓存。',
    ],
    constraints: [
      { text: '已接入：anima、krea2_raw、moss_image；z_image 与 qwen_image_2_1 暂不支持。', families: ['z_image', 'qwen_image_2_1'] },
      { text: 'MOSS-Image PP v0 要求 timestep_sampling=uniform、discrete_flow_shift=1、loss_type=l2、weighting_scheme=none。请关闭遮罩损失、整条 caption 丢弃、AUTO 块交换与选择性重算。', families: ['moss_image'] },
    ],
    relatedKeys: ['pipeline_parallel_stages', 'pipeline_parallel_microbatches', 'pipeline_parallel_blocks_to_swap', 'pipeline_parallel_schedule', 'pipeline_parallel_split'],
  },
  pipeline_parallel_blocks_to_swap: {
    version: 2,
    summary: 'Krea-2 双卡流水线并行时，每张卡各自向 CPU 交换的阶段块数量（0 为关闭）。',
    recommendation: '双卡 16 GB（如双 V100）跑 1024 级分辨率可先设 4；24 GB 双卡先设 0，显存不够再每次加 2。',
    examples: [
      { value: '0', label: '不开启 PP 阶段内 CPU 交换（会回退检查 KREA2_PP_SWAP_BLOCKS 环境变量）' },
      { value: '4', label: '双 V100 16 GB 跑 Krea-2 的已测可用基线值' },
    ],
    constraints: [
      { text: '仅支持 krea2_raw，且普通 blocks_to_swap 需保持 0。', families: ['krea2_raw'] },
    ],
    relatedKeys: ['pipeline_parallel', 'blocks_to_swap'],
  },
  pipeline_parallel_stages: {
    version: 2,
    summary: '流水线并行的卡数 / 阶段数（当前固定为 2）。',
    recommendation: '保持 2，并用 2 张 GPU 进程启动。',
    options: [{ value: '2', when: '双 GPU 两阶段流水线（当前唯一支持值）。' }],
    relatedKeys: ['pipeline_parallel'],
  },
  pipeline_parallel_microbatches: {
    version: 2,
    summary: '1F1B 流水线每步拆分调度的微批份数（>= 2 且需整除 train_batch_size）。',
    recommendation: 'train_batch_size=2 时选 2；batch=4 时可选 2 或 4（微批越多流水气泡越少）。',
    options: [
      { value: '2', when: 'batch=2 时使用，或希望每个微批较大时。' },
      { value: '4', when: 'batch=4 或更大时的常规 1F1B 切分。' },
      { value: '8', when: '较大 batch（>=8）希望进一步降低流水线空泡比例。' },
      { value: '16', when: '超大 batch 时细粒度切分微批。' },
    ],
    relatedKeys: ['pipeline_parallel', 'gradient_accumulation_steps'],
  },
  pipeline_parallel_schedule: {
    version: 2,
    summary: '双卡流水线执行调度器（当前固定 1f1b）。',
    recommendation: '保持 1f1b。',
    options: [{ value: '1f1b', when: '一次前向紧跟一次反向交替调度，省激活显存（当前唯一支持项）。' }],
    relatedKeys: ['pipeline_parallel'],
  },
  pipeline_parallel_split: {
    version: 2,
    summary: '将连续模型层分配给两张 GPU 的切分策略（当前固定 balanced）。',
    recommendation: '保持 balanced。',
    options: [{ value: 'balanced', when: '按层数均分到两张卡（当前唯一支持项）。' }],
    relatedKeys: ['pipeline_parallel'],
  },
  block_swap_transfer_dtype: {
    version: 2,
    summary: '块交换时底模权重在 CPU 侧的存放与搬运格式（bf16 无损 / int8 或 fp8 压缩搬运）。',
    recommendation: 'PCIe 够快或显存够时选 bf16 无损（默认）；交换占满带宽导致每步很慢时，可试 int8 减半传输量。',
    options: [
      { value: 'bf16', when: '无损搬运冻结权重（默认）。' },
      { value: 'int8', when: '减半 CPU↔GPU 拷贝体积与主机内存，换取更高交换吞吐。', detail: '配合 block_swap_int8_restore_mode=fused 使用，不适用于 ConvRot 底模。' },
      { value: 'fp8_e4m3', when: '以 FP8 格式压缩冻结权重搬运。' },
    ],
    cautions: [
      '只作用于交换出去的冻结底模权重，不影响 LoRA 与优化器精度。',
      '先用 BF16 确认交换块数足够，再观察传输是否拖慢每步。INT8 或 FP8 压缩会引入量化误差和还原开销，吞吐提升取决于带宽与算力。',
      'Jetfire 和 ConvRot 与 INT8 传输互斥，即使手动交换块数为 0 也要改回 BF16。',
    ],
    constraints: [
      'Jetfire、FP8 和 MXFP8 启用块交换时必须使用 bf16，以原样搬运打包权重；不支持 int8 或 fp8_e4m3 压缩传输。',
      { text: 'MOSS-Image 目前仅支持 bf16 与 int8（int8 会对每步 loss 带来轻微量化偏移）。', families: ['moss_image'] },
    ],
    relatedKeys: ['blocks_to_swap', 'base_compute', 'block_swap_restore_mode', 'block_swap_int8_restore_mode', 'mixed_precision'],
  },
  base_compute: {
    version: 2,
    summary: '底模计算默认使用 BF16。选择 Block INT8（Jetfire）后优先使用原生 CUDA，加载失败时自动回退 Triton。',
    recommendation: '五个模型族均提供 Block INT8。SM75 上请选择双向 INT8。使用 PP v0、DoRA 或预量化 mixed-NF4 权重时，请显式选择 bf16。Krea-2 低显存场景可选 nf4，Anima 和 Krea-2 也可用 ConvRot 做对照。底模计算路径独立于 LoRA 与优化器精度。',
    options: [
      { value: 'bf16', when: '默认使用 BF16 非量化底模。' },
      { value: 'w8a16_convrot', when: 'Anima / Krea-2 兼容对照方案：8-bit 权重 + 16-bit 激活旋转量化。' },
      {
        value: 'w8a8_convrot',
        when: 'Anima / Krea-2 兼容对照方案：8-bit 权重与激活旋转量化（FP32 反向）。',
        detail: '收敛稳定但吞吐慢于 BF16 与 Jetfire，仅作兼容/对照保留。',
      },
      { value: 'nf4', when: 'Krea-2 加载 4-bit NF4 量化底模以大幅压低权重显存。', detail: '外层 compute 需保持 BF16（不能改用 FP16）。' },
      {
        value: 'w8a8_jetfire',
        when: 'Block INT8（Jetfire）按 32×32 分块量化，默认前向与输入梯度均使用 INT8。',
        detail: '切换到 Jetfire 通常会开启融合非线性。Anima 和 Z-Image 在未编译且已启用 DiT 归一化融合时保留原选择。Linux 上的 SM75 和 SM80+ 设备在编译工具链可用时默认加载原生 CUDA 扩展。扩展无法加载时自动回退到 Triton。',
      },
      {
        value: 'composable_int8',
        when: '逐行 INT8（Hadamard-32 + 随机舍入）组合路径，零手写 INT8 CUDA 内核。',
        detail: 'SM80+ 默认选择 Triton 逐行融合 GEMM，SM75 默认选择 cuBLASLt TN INT8 + Triton Epilogue。支持 eager 模式下配合块交换（blocks_to_swap，传输精度需保持 bf16），禁用 torch_compile、DoRA 与 PP v0。MOSS 支持模型加载期间异步预编译与持久化预量化权重缓存。',
      },
      {
        value: 'w8a8_fp8',
        when: 'Ada（sm_89+）可试用 RowWise FP8。',
        detail: '权重与激活逐行量化，反向先把权重行 scale 乘入输出梯度，再逐行量化。',
      },
      {
        value: 'w8a8_mxfp8',
        when: 'Blackwell（sm_100 / sm_120）可试用 MXFP8。',
        detail: '每个 32×32 权重块共享一个 E8M0 scale，激活和梯度按 1×32 分组。',
      },
    ],
    guidance: [
      {
        title: '3-bit、4-bit 和 AQLoRA 怎么选',
        paragraphs: [
          '在基座量化工具中导出 QTIP 2 / 3 / 4-bit 权重。相同覆盖范围下，3-bit 比 4-bit 更省权重空间，量化误差风险更高。激活、优化器状态和未量化层仍占显存。',
          'AQLoRA 按量化误差与保留比例，把敏感层留在 BF16。保留越多，压缩收益越小。训练加载器通过权重清单识别格式，导出位数在转换时确定。',
          'QTIP 和混合 NF4 文件建议从普通 LoRA、底模与混合精度 BF16、完整重算开始。关闭选择性重算、激活卸载、自适应精度、OOM 重试和编译，交换精度保持 BF16。QTIP 还需关闭流水线并行。',
        ],
      },
      {
        title: 'W8A16 与 Block INT8',
        paragraphs: [
          'W 表示权重，A 表示激活。W8A16 ConvRot 将权重压到 8 位，激活保留 16 位。Jetfire 默认将权重和激活都分块量化为 8 位。两条路径在底模计算中任选其一。',
          '完整重算主要节省激活，块交换主要减少 GPU 常驻权重。可先开重算，再逐步加交换块。Jetfire 叠加块交换时用 BF16 原样搬运，避免重复压缩。',
        ],
      },
      {
        title: 'Block INT8 配置',
        paragraphs: [
          'CLI 和 TOML 接受 blockint8、block_int8、jetfire 三种别名，保存时统一使用 w8a8_jetfire。',
          '默认使用 bidirectional_int8、main_blocks 和 fp32 反向缩放。长程微调可开启反向随机舍入。五个模型族均可开启融合非线性。',
        ],
      },
    ],
    constraints: [
      '运行期 nf4 仅限 Krea-2，ConvRot 仅限 Anima / Krea-2；预量化 mixed-NF4 与 QTIP 1MAD 权重均须保持 base_compute=bf16（不要改选 nf4）。',
      { text: '离线 QTIP 1MAD 预量化权重（python tasks.py convert-qtip 导出）支持 Krea-2 / Z-Image / Qwen Image 2.1 / MOSS-Image 的训练与 inference.py 独立推理（Anima 仍拦截；四族均已通过 GA102 完整权重真机冒烟，其中 Krea-2 已过 400 步质量对照、blocks_to_swap=12 与独立推理出图验证），训练要求 base_compute=bf16、mixed_precision=bf16、torch_compile=false 与 plain LoRA；启用 blocks_to_swap 时须保持 block_swap_transfer_dtype=bf16（拒绝 int8/fp8），Qwen 2.1 须关闭 qwen_fused_projections 与分段训练。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image'] },
      'w8a8_jetfire 与 DoRA 和 PP v0 互斥。SM75（如 T10、T4）要求 jetfire_mode=bidirectional_int8，混合精度仍须符合模型族要求。',
      'FP8 / MXFP8 要求冻结底模、mixed_precision=bf16、full_fp16=false。使用 eager 训练，关闭 torch_compile、流水线并行和 DoRA，不叠加其他底模量化。',
      '两种 FP8 路径都要求 dit_triton_fusion 和 moss_triton_fusion 为 off，同时检查 DRAGON_DIT_TRITON_FUSION 和 MOSS_TRITON_FUSION 环境变量。硬件未达门槛或 scaled_mm 正反向探测失败会直接报错，不自动回退。',
      'Jetfire、FP8 和 MXFP8 在 blocks_to_swap > 0 时须用 block_swap_transfer_dtype=bf16 原样搬运打包权重，不支持 int8 或 fp8_e4m3。',
      { text: '常驻 Jetfire 层的 custom_op 已在 Anima 上实测 torch_compile 零图断，预热后较 eager 提速；交换层不走该路径。', families: ['anima'] },
      { text: 'qwen_fused_projections 仅支持 base_compute=bf16，不能与 Jetfire、FP8 或 MXFP8 同用。', families: ['qwen_image_2_1'] },
      { text: 'Z-Image 暂不支持 torch_compile；MOSS-Image 已接入块级 compile（默认关闭）。', families: ['z_image', 'moss_image'] },
    ],
    advanced: [
      {
        title: 'GA102 上的历史 Triton 版本实测',
        paragraphs: [
          'Anima 2B（400 步长训质量对照，torch_compile=true）：Jetfire 融合非线性 + 反向随机舍入稳态 0.963 s/step、峰值 3.92 GiB、留出 MSE 0.097567（五臂最低），相对 BF16（1.178s / 5.09 GiB）提速 18.3% 且峰值降 23.0%；相对同口径最新版 w8a8_convrot（1.418s / 4.17 GiB / MSE 0.097603）提速 47.3%（1.473×）且显存更低。',
          'MOSS-Image 42 层（1024×1024）：叠加热路径融合后稳态 2.113 s/step（累计较纯 BF16 提速 1.61×），峰值显存由 11.90 GB 降至 6.95 GB（-41.6%）。',
          'Krea-2 13B（eager）：swap=0 稳态 8.599 s/step（+3.88%）、峰值 15.52 GiB；swap=8 峰值 12.5 GiB 可稳定跑通（同档 BF16 OOM）。Z-Image 与 Qwen Image 2.1 已通过整模 5 步功能短训，长训出图评测待补。',
        ],
      },
    ],
    relatedKeys: ['gradient_checkpointing', 'blocks_to_swap', 'mixed_precision', 'convrot_scope', 'jetfire_mode', 'jetfire_scope', 'jetfire_backward_scale', 'jetfire_stochastic_rounding', 'jetfire_fused_nonlinear', 'block_swap_transfer_dtype', 'torch_compile'],
  },
  jetfire_mode: {
    version: 2,
    summary: '选择冻结线性层的 Jetfire 前向与反向计算路径。SM75 仅支持双向 INT8。',
    recommendation: '保持默认 bidirectional_int8。仅在 SM80 及以上显卡上排查反向精度问题时，才切换为 forward_int8_backward_bf16 做对照。',
    options: [
      { value: 'bidirectional_int8', when: '前向和输入梯度均走 INT8 矩阵乘法（默认推荐，省激活显存且速度更快）。' },
      { value: 'forward_int8_backward_bf16', when: '保留 INT8 前向，用反量化后的 BF16 权重计算输入梯度（排查误差对照用）。' },
    ],
    cautions: [
      'BF16 反向仍使用量化载荷恢复的权重，不等同于原始 BF16 底模。',
    ],
    constraints: ['仅在 Block INT8（Jetfire）底模计算路径下生效。'],
    relatedKeys: ['base_compute', 'jetfire_backward_scale', 'jetfire_stochastic_rounding', 'jetfire_fused_nonlinear', 'jetfire_dx_transpose_cache'],
  },
  jetfire_scope: {
    version: 2,
    summary: '选择参与 Jetfire 量化的冻结线性层范围。',
    recommendation: '主力推荐 main_blocks（覆盖注意力与 MLP 主干线性层并避开敏感输出与时间嵌入）；想极端保守只压大矩阵时切 mlp。',
    options: [
      { value: 'main_blocks', when: '量化主块中符合条件的线性层，排除归一化、嵌入、时间与输出层（默认推荐）。' },
      { value: 'mlp', when: '仅量化主块内的 MLP 投影，保留注意力层原路径（更保守）。' },
      { value: 'all', when: '扩大到主块外，不按层名筛选。' },
    ],
    cautions: [
      '前向直接读取稠密权重的路径不宜使用 all，例如 Anima 的 FP32 residual 输出投影。',
    ],
    constraints: ['仅在 Block INT8（Jetfire）下生效。目标必须为冻结线性层，输入和输出维度均至少为 32。'],
    relatedKeys: ['base_compute', 'jetfire_mode'],
  },
  jetfire_backward_scale: {
    version: 2,
    summary: '设置 Jetfire INT8 反向的梯度缩放格式。',
    recommendation: '主力推荐保持 fp32（在极小梯度 1e-9–1e-7 区间最稳、无额外量化误差）；仅做 2 的幂硬件缩放对比时切 e8m0。',
    options: [
      { value: 'fp32', when: '使用单精度梯度量化缩放因子（默认推荐，数值更稳）。' },
      { value: 'e8m0', when: '用 2 的幂表示梯度量化缩放因子（微调/实验对照）。' },
    ],
    constraints: ['仅影响 Jetfire 的 bidirectional_int8 反向；不改变前向的 E8M0 缩放。'],
    relatedKeys: ['base_compute', 'jetfire_mode', 'jetfire_stochastic_rounding'],
  },
  jetfire_stochastic_rounding: {
    version: 2,
    summary: '仅在 Jetfire 双向 INT8 反向量化 dY 时启用无状态 Philox 随机舍入（默认关闭）。',
    recommendation: '长程微调建议开启：以极低步时开销消除 RTN 后段收敛停滞与权重范数膨胀，让长训质量对齐 BF16。',
    constraints: [
      '仅在 jetfire_mode=bidirectional_int8 时生效，BF16 反向模式忽略此项。',
      '前向激活与静态权重仍使用 RTN（舍入到最近值）。',
    ],
    advanced: [
      {
        title: 'GA102 400 步长训对比收益',
        paragraphs: [
          'Anima 2B 400 步长训质量对照实测：步时仅增加 +0.77%（1.124 → 1.132 s/step），48 用例留出速度 MSE 从 RTN 停滞水平（0.09818）单调收敛至 0.09769，追平 BF16（0.09769），权重范数相对 BF16 的膨胀由 +7.3% 收窄至 +1.8%。',
        ],
      },
    ],
    relatedKeys: ['base_compute', 'jetfire_mode', 'jetfire_backward_scale', 'jetfire_fused_nonlinear'],
  },
  jetfire_fused_nonlinear: {
    version: 2,
    summary: '五族均可将归一化、调制和 MLP 激活融合为 32×32 Block-INT8。',
    recommendation: '切换到 Jetfire 或应用显存预设时通常自动开启。Anima 和 Z-Image 在未编译且 DiT 选择 auto、all 或含 norm 的组合时保留原选择（默认关闭）。可手动开启 INT8 直供，重新打开配置时沿用保存值。\nAnima 关闭此项可让 DiT 合并残差门控与后续归一化，开启后符合条件的 Down 可免重算。Anima 长训建议同时开启反向随机舍入。训练日志中的 fused_producers 表示实际启用的融合算子数量。',
    constraints: [
      { text: 'Z-Image 在 SM86 上的 5 步短训中（eager、DiT auto、换块 0 或 3），开启此项后中位步时增加 17–30 ms，峰值 allocated 增加约 84.5 MiB。', families: ['z_image'] },
      'Z-Image 支持按噪声掩码调制，Qwen Image 2.1 支持按目标 token 掩码调制。',
      '两种 jetfire_mode 均可用。需要浮点激活的 LoRA 分支会保留相应输入。',
    ],
    advanced: [
      {
        title: 'GA102 端到端与 400 步实测收益',
        paragraphs: [
          'Anima 2B（400 步长训对比，torch_compile=true + 反向随机舍入）：稳态步时 0.963 s/step（比 BF16 快 18.3%、比未融合 SR 再快 14.9%）、峰值显存 3.92 GiB（比 BF16 省 23.0%）、留出 MSE 0.097567（五臂最低）。',
          'MOSS-Image 1024（叠加 Triton 激活融合）：2.151 → 2.113 s/step（+1.77%）；Krea-2 13B（eager）：8.946 → 8.599 s/step（+3.88%），峰值显存 15.69 → 15.52 GiB。',
        ],
      },
    ],
    relatedKeys: ['base_compute', 'jetfire_mode', 'jetfire_stochastic_rounding', 'torch_compile', 'dit_triton_fusion'],
  },
  jetfire_dx_transpose_cache: {
    version: 2,
    summary: '计算输入梯度（dX）时，跨分块复用已转置的 INT8 权重，默认开启（true）。',
    recommendation: '分块反向时建议保留开启。显存紧张时可降低缓存上限或关闭此项。',
    constraints: [
      '原生 CUDA 的双向 INT8 反向可复用转置结果。BF16 反向和 Triton 回退路径不使用该缓存。',
      '使用 w8a8_jetfire 时，此开关对应 JETFIRE_DX_TRANSPOSE_CACHE。使用 QTIP + Block INT8 时，训练端需单独传递该设置。',
      { text: 'Krea-2 单层 FFN 分成 8 块时，反向计算实测提速 1.31×（T10）和 1.36×（GA102）。整步收益取决于分块和缓存命中情况。', families: ['krea2_raw'] },
    ],
    relatedKeys: ['jetfire_dx_transpose_cache_max_mib', 'jetfire_mode', 'qtip_jetfire'],
  },
  jetfire_dx_transpose_cache_max_mib: {
    version: 2,
    summary: '每张 GPU 的 dX 转置缓存上限，默认 384 MiB。请输入 0..4096 的整数，填 0 禁用缓存。',
    recommendation: '按单层估算预算。Krea-2 一层的 3 个 FFN 权重转置合计约 288.28 MiB，默认上限即可容纳。',
    constraints: [
      '每张 GPU 最多保留 3 份转置结果，按需占用显存。关闭转置缓存后，此预算不生效。',
      '表单单位为 MiB，训练端会将其换算为字节传给 JETFIRE_DX_TRANSPOSE_CACHE_MAX_BYTES。',
      'QTIP 解包缓存由 qtip_jetfire_cache_mib 单独控制，两项缓存会分别占用显存。',
    ],
    relatedKeys: ['jetfire_dx_transpose_cache', 'qtip_jetfire_cache_mib'],
  },
  qtip_jetfire: {
    version: 2,
    summary: '对 QTIP 预量化权重在旋转域执行 Block INT8 计算，默认关闭（false）。',
    recommendation: '选择 convert-qtip 导出的 qtip_1mad_v1 权重，保持 base_compute=bf16，再开启此项。',
    constraints: [
      '支持 Krea-2、Z-Image、Qwen Image 2.1 和 MOSS-Image。使用普通 LoRA、mixed_precision=bf16 和 torch_compile=false。',
      { text: 'MOSS-Image 4-bit 在 GA102 上训练 1000 步，峰值已分配 / 预留显存为 7.78 / 9.37 GiB。', families: ['moss_image'] },
    ],
    relatedKeys: ['pretrained_model_name_or_path', 'base_compute', 'qtip_jetfire_scale', 'qtip_jetfire_backward_scale', 'qtip_jetfire_stochastic_rounding', 'qtip_jetfire_shared_qkv', 'qtip_jetfire_cache_mib'],
  },
  qtip_jetfire_scale: {
    version: 2,
    summary: '设置 QTIP 权重和前向激活的 INT8 分块尺度格式，默认 e8m0。',
    recommendation: '通常保留 e8m0。需要对比缩放精度时可选 fp32。',
    options: [
      { value: 'e8m0', when: '每个 32×32 块使用 2 的幂作为尺度。' },
      { value: 'fp32', when: '用单精度浮点数保存尺度。' },
      { value: 'e8m0_k128', when: '沿 K 维让相邻四个块共享一个 E8M0 尺度（32×128）。' },
    ],
    relatedKeys: ['qtip_jetfire', 'qtip_jetfire_backward_scale'],
  },
  qtip_jetfire_backward_scale: {
    version: 2,
    summary: '设置 QTIP 反向梯度的 INT8 分块尺度格式，默认 fp32。',
    recommendation: '建议保留 fp32，前向尺度可单独设置。',
    options: [
      { value: 'fp32', when: '用单精度浮点数保存梯度尺度。' },
      { value: 'e8m0', when: '将梯度尺度限制为 2 的幂。' },
    ],
    relatedKeys: ['qtip_jetfire', 'qtip_jetfire_scale', 'qtip_jetfire_stochastic_rounding'],
  },
  qtip_jetfire_stochastic_rounding: {
    version: 2,
    summary: '量化 QTIP 前向激活和反向梯度时使用随机舍入，默认关闭（false）。',
    recommendation: '需要减小舍入偏差时可开启。MOSS 的 qtip_4b_jetfire 档位会自动开启此项。',
    relatedKeys: ['qtip_jetfire', 'qtip_jetfire_backward_scale', 'moss_compute_profile'],
  },
  qtip_jetfire_shared_qkv: {
    version: 2,
    summary: '让兼容的 QKV 或 QKV + Gate 投影共享一次输入旋转，默认开启（true）。',
    recommendation: '保持开启可减少重复计算。需要对比各投影独立旋转的结果时再关闭。',
    relatedKeys: ['qtip_jetfire'],
  },
  qtip_jetfire_cache_mib: {
    version: 2,
    summary: '设置从前向保留到反向的已解包 INT8 权重缓存预算，默认 0 MiB（关闭）。',
    recommendation: '显存紧张时保留 0。有余量时可按 64 MiB 逐步增加预算，减少反向重复解包。',
    constraints: ['预算必须是非负整数，单位为 MiB。'],
    relatedKeys: ['qtip_jetfire', 'jetfire_dx_transpose_cache_max_mib'],
  },
  dit_triton_fusion: {
    version: 2,
    summary: '在五个模型族的 Eager 训练和推理中融合支持的 DiT 算子，主要用于未开启 torch_compile 的路径（默认关闭）。',
    recommendation: '先选 auto。需要合并冻结的线性投影时，再在未启用块交换和编译的环境中尝试 all。',
    options: [
      { value: 'off', when: '关闭配置级开关，仍读取环境变量 DRAGON_DIT_TRITON_FUSION。' },
      { value: 'auto', when: '自动融合支持的归一化、激活和 RoPE，保留拆分投影。' },
      { value: 'all', when: '在 auto 基础上尝试打包冻结投影。' },
      { value: 'norm', when: '融合归一化、调制及相关残差计算。' },
      { value: 'act', when: '融合激活函数与门控计算。' },
      { value: 'rope', when: '融合旋转位置编码及支持的 Q/K 归一化。' },
      { value: 'pack', when: '仅打包受支持的冻结投影，减少线性层调用。' },
    ],
    constraints: [
      '实际生效的算子取决于模型族、精度和适配器。CLI 或 TOML 可用英文逗号组合子项，例如 norm,rope。',
      'MOSS 训练启用专属融合时，由 moss_triton_fusion 接管 norm/act 并排除 pack。显式选择 rope、auto、all 或含 rope 的组合会保留 RoPE，仅设置 DRAGON_DIT_TRITON_FUSION 不会补入 RoPE。',
    ],
    relatedKeys: ['torch_compile', 'blocks_to_swap', 'moss_triton_fusion', 'jetfire_fused_nonlinear'],
  },
  moss_compute_profile: {
    version: 2,
    summary: 'MOSS-Image 默认使用 8-bit Jetfire + SR + 融合。显存紧张时可选 QTIP-4b + Block INT8。',
    recommendation: '日常训练默认选 jetfire_fused_sr。已有 4-bit 权重且显存紧张时，推荐选 qtip_4b_jetfire。',
    options: [
      { value: 'jetfire_fused_sr', when: '默认推荐的 8-bit 档位使用 w8a8_jetfire + bidirectional_int8 + main_blocks + fp32 + Philox SR + 融合非线性 + moss_triton_fusion=all。' },
      { value: 'qtip_4b_jetfire', when: 'QTIP-4b + Block INT8 需预先通过 convert-qtip 生成 4-bit 权重，并将 pretrained_model_name_or_path 指向生成的 .safetensors 文件。GA102 上训练 MOSS-Image-heal 1000 步，峰值 7.78 / 预留 9.37 GiB，比同用 retain_attention 的 8-bit Jetfire 省 1.18 / 2.07 GiB。' },
      { value: 'jetfire_pure', when: '纯净 INT8：w8a8_jetfire + 关闭 Philox SR、融合非线性与 moss_triton_fusion。' },
      { value: 'bf16', when: '未量化基准：base_compute=bf16 + 关闭 Jetfire 与 moss_triton_fusion。' },
      { value: 'custom', when: '保留当前参数，按需单独调整各项设置。' },
    ],
    constraints: [
      { text: '仅用于 MOSS-Image（model_family=moss_image）；其他模型族报错拦截。', families: ['moss_image'] },
      '切换档位不会更改权重路径。从 QTIP-4b 切回 8-bit Jetfire 或 BF16 时，请重新选择未量化的 MOSS-Image 权重。',
      { text: '使用 AUTO 块交换时请选择 bf16 档位，并将块交换传输精度设为 bf16。', families: ['moss_image'] },
      '流水线并行（pipeline_parallel=true）固定走非量化路径，不使用该档位预设。',
    ],
    relatedKeys: ['pretrained_model_name_or_path', 'base_compute', 'jetfire_stochastic_rounding', 'jetfire_fused_nonlinear', 'moss_triton_fusion', 'gradient_checkpointing', 'selective_checkpoint'],
  },
  moss_triton_fusion: {
    version: 2,
    summary: 'MOSS-Image 专属融合控制 SiTU-GLU 与 RMSNorm/AdaLN，可与显式 dit_triton_fusion=rope 组合，启用时排除 pack。',
    recommendation: '训练 MOSS-Image 时建议选 all：在 GA102 20GB（1024×1024、bs=2）下实测步时降低约 22%、峰值显存降 1.53 GiB，并可与 w8a8_jetfire 或 QTIP 1MAD 叠加生效。',
    options: [
      { value: 'off', when: '默认读取环境变量 MOSS_TRITON_FUSION，专属模式仍为 off 时继承 dit_triton_fusion。' },
      { value: 'all', when: '同时融合 SiTU-GLU 与 RMSNorm / AdaLN 调制（推荐）。' },
      { value: 'situ', when: '仅融合 MLP 的 SiTU-GLU 门控激活，归一化与调制保持 PyTorch 路径。' },
      { value: 'norm', when: '仅融合 RMSNorm 与 AdaLN 调制，MLP 保持 PyTorch 路径。' },
    ],
    constraints: [
      { text: '仅用于 MOSS-Image（model_family=moss_image）；其他模型族报错拦截。', families: ['moss_image'] },
      'all、situ 和 norm 均可叠加显式 rope（含 auto、all）。专属模式生效时会排除 pack，并忽略共享环境变量 DRAGON_DIT_TRITON_FUSION。要继承全部共享设置，请同时关闭此项和 MOSS_TRITON_FUSION。',
      '与 BF16、w8a8_jetfire 及 QTIP 1MAD 兼容；若已开启 jetfire_fused_nonlinear，由 Jetfire 融合路径接管对应调制/FFN 计算。',
    ],
    relatedKeys: ['dit_triton_fusion', 'base_compute', 'jetfire_fused_nonlinear', 'moss_te_quantization', 'blocks_to_swap'],
  },
  convrot_group_size: {
    version: 2,
    summary: 'ConvRot 旋转量化的每组元素数量，需能整除输入维度（默认 256）。',
    recommendation: '通常保持默认 256；想稍微提升量化保真度改 64，想追求更高吞吐改 1024。',
    options: [
      { value: '64', when: '分组最细，量化保真度最高、额外元数据略多。' },
      { value: '256', when: '保真度与性能平衡（默认）。' },
      { value: '1024', when: '大分组，元数据最少但需层维度可被 1024 整除。' },
    ],
    relatedKeys: ['base_compute', 'convrot_hadamard'],
  },
  convrot_scope: {
    version: 2,
    summary: '指定哪些线性层模块应用 ConvRot 量化计算。',
    recommendation: '日常用 mlp（前馈层体积最大、收益最高且最稳）；想进一步压显存再切 all 或 mlp,attn。',
    options: [
      { value: 'mlp', when: '只量化前馈网络层（默认，性价比最高）。' },
      { value: 'all', when: '同时量化前馈与注意力全部线性层（最省显存）。' },
      { value: 'mlp,attn', when: '显式组合前馈和注意力层。' },
      { value: 'attn', when: '只量化注意力层。' },
      { value: 'attention_out', when: '仅量化注意力输出投影层。' },
    ],
    advanced: [{ title: '作用域说明', paragraphs: ['按模块名匹配 Linear 层：MLP 为前馈块，其余对应注意力 QKV 与输出投影。'] }],
    relatedKeys: ['base_compute', 'convrot_min_in_features', 'convrot_largest_in_features_only'],
  },
  convrot_hadamard: {
    version: 2,
    summary: 'ConvRot 正交旋转矩阵的 Hadamard 构造方式（默认 sylvester）。',
    recommendation: '保持 sylvester 即可（快且支持常用 2 的幂分组）；只有做特定分组对照且已按该类型导出权重时切 regular。',
    options: [
      { value: 'sylvester', when: '默认快速变换路径，兼容 2 的幂分组。' },
      { value: 'regular', when: '非 2 的幂常规 Hadamard 矩阵构造。' },
    ],
    advanced: [{ title: '用途简述', paragraphs: ['用于量化前打散特征离群点，降低 8-bit 截断误差，不改变 LoRA 结构。'] }],
    relatedKeys: ['convrot_group_size', 'base_compute'],
  },
  convrot_min_in_features: {
    version: 2,
    summary: '跳过输入维度小于该值的 Linear 层，不做 ConvRot 量化；0 表示不过滤。',
    recommendation: '默认 0；如果发现小通道层量化后损失过大，可填 1024 或 2048 只量化大矩阵。',
    examples: [
      { value: '0', label: '不限制，范围内匹配层全部量化（默认）' },
      { value: '2048', label: '只量化输入维度 >= 2048 的大线性层' },
    ],
    relatedKeys: ['convrot_scope', 'convrot_largest_in_features_only'],
  },
  convrot_largest_in_features_only: {
    version: 2,
    summary: '在 ConvRot 范围内，是否只保留输入维度最大的那类层做量化。',
    recommendation: '一般保持关闭；只想动最大一层（例如 MLP down_proj）来折中显存和精度时开启。',
    relatedKeys: ['convrot_scope', 'convrot_min_in_features'],
  },
  convrot_large_layer_mode: {
    version: 2,
    summary: '对超过大层维度阈值的层单独覆盖 ConvRot 计算模式，留空则统一跟随 base_compute。',
    recommendation: '一般留空；例如全局用 w8a8 时嫌最大层掉精度，可配合阈值把大层改成 w8a16 混合量化。',
    options: [
      { value: '', when: '全部命中层统一跟随 base_compute（默认）。' },
      { value: 'w8a16', when: '大层用 8-bit 权重 + 16-bit 激活（更稳）。' },
      { value: 'w8a8', when: '大层用 8-bit 权重 + 8-bit 激活（最省）。' },
      { value: 'w8a16_convrot', when: '同 w8a16 的完整模式名。' },
      { value: 'w8a8_convrot', when: '同 w8a8 的完整模式名。' },
    ],
    relatedKeys: ['convrot_large_min_in_features', 'base_compute'],
  },
  convrot_large_min_in_features: {
    version: 2,
    summary: '触发大层覆盖模式的输入维度门槛（例如 4096 或 8192）。',
    recommendation: '仅在设置了 convrot_large_layer_mode 时填写，通常按当前模型 MLP 中间维度设在 4096–10240。',
    examples: [
      { value: '0', label: '不启用阈值过滤（默认）' },
      { value: '6144', label: '仅对输入维度 >= 6144 的大投影层切换模式' },
    ],
    relatedKeys: ['convrot_large_layer_mode'],
  },
  nf4_dir1: {
    version: 2,
    summary: '实验开关：让 NF4 底模的 Linear 内层 GEMM 走 FP16（仅旧卡 sm<80 受益）。',
    recommendation: 'RTX 30/40/50 系等新卡保持关闭；仅在 V100 / T4 等 sm<80 显卡跑 Krea-2 NF4 且想加速时开启。',
    guidance: [{ title: '为什么只给旧卡用', paragraphs: ['内层 GEMM 换成 FP16 配合反向 frexp/ldexp 缩放防止下溢，外层 compute_dtype 仍保 BF16。对缺少原生 BF16 核心的 sm70/sm75 提速明显，但新架构卡不需要此开关。'] }],
    cautions: [
      '必须配合 base_compute=nf4；在 sm80 及以上显卡开启会在预检直接报错拦截。',
    ],
    advanced: [{ title: '实现细节', paragraphs: ['实验路径：通过幂次缩放保住小梯度不掉入 FP16 次正规数，目前已覆盖 V100 验证。'] }],
    constraints: [
      { text: '仅面向 sm<80 上运行 Krea-2 NF4 的实验路径。', families: ['krea2_raw'] },
    ],
    relatedKeys: ['base_compute', 'mixed_precision', 'blocks_to_swap'],
  },
  krea2_attn_fp16: {
    version: 2,
    summary: '实验开关：Krea-2 注意力内层改走 FP16（仅 sm<80 且 attn_mode=torch/sdpa 时有效，attn_mode=flash 下不起作用）。',
    recommendation: 'RTX 30/40/50 系等新卡保持关闭；仅 V100/T4 等旧卡跑 Krea-2 BF16 且用 torch/sdpa 注意力时开启提速。',
    guidance: [
      { title: '生效前置条件', paragraphs: ['需在 Krea-2 下搭配 torch 或 sdpa 后端（含 cudnn 别名），且外层 compute 为 BF16 才会把注意力转为 FP16 内存高效内核；使用 FlashAttention 时不会走这条路径。'] },
    ],
    cautions: [
      '选择 flash 时该开关不生效，不会加速也不会把 FlashAttention 转为 FP16；sm80 及以上启用会直接报错。',
    ],
    constraints: [
      { text: '仅面向 sm<80 的 Krea-2 BF16 实验路径。', families: ['krea2_raw'] },
    ],
    relatedKeys: ['attn_mode', 'mixed_precision', 'base_compute', 'blocks_to_swap'],
  },
  block_swap_restore_mode: {
    version: 2,
    summary: '块交换权重从 CPU 搬回 GPU 的组织方式（slab 整块连续搬运 / foreach 逐张量搬运）。',
    recommendation: '日常用默认 slab 即可（更快）；只有开 adaptive_precision=fp16_fp32 或排查兼容报错时切 foreach。',
    options: [
      { value: 'slab', when: '将槽位内多个权重合并做连续内存传输（默认）。' },
      { value: 'foreach', when: '逐张量独立恢复（自适应精度岛屿模式要求用此项）。' },
    ],
    relatedKeys: ['block_swap_transfer_dtype', 'block_swap_disk_slab_dir'],
  },
  block_swap_int8_restore_mode: {
    version: 2,
    summary: 'int8 传输模式下从 CPU 恢复并反量化回 GPU 的内核路径（默认 fused）。',
    recommendation: '保持默认 fused（无额外临时显存且最快）；仅在瞬时峰值吃紧或排查对照时换 reuse_storage / copy。',
    options: [
      { value: 'fused', when: '单内核原地反量化进槽位，显存最低速度最快（推荐）。' },
      { value: 'reuse_storage', when: '按行分块写入常驻槽位，极度压低瞬时峰值。' },
      { value: 'copy', when: '经过 FP32 中转张量的旧恢复路径（显存开销高）。' },
      { value: 'direct_bind', when: '直接重绑槽位存储的对照路径。' },
    ],
    cautions: [
      '仅在 block_swap_transfer_dtype=int8 时生效。',
    ],
    relatedKeys: ['block_swap_transfer_dtype', 'block_swap_int8_staging_ring', 'block_swap_int8_dual_stream', 'block_swap_int8_restore_chunk_rows'],
  },
  block_swap_int8_staging_ring: {
    version: 2,
    summary: 'int8 fused 恢复的中转缓冲区数量（0=最快 / 2=平衡默认 / 1=最省显存）。',
    recommendation: '默认 2（固定 96 MiB）；显存极其紧张改 1（48 MiB）；显存富裕想跑最快速度设 0（每交换块占 48 MiB）。',
    options: [
      { value: '2', when: '双缓冲环形复用（固定 96 MiB，默认推荐）。' },
      { value: '1', when: '单缓冲（固定 48 MiB，最省显存，恢复略微串行化）。' },
      { value: '0', when: '不共用缓冲，每交换块独占 48 MiB，速度最快。' },
    ],
    relatedKeys: ['block_swap_int8_restore_mode'],
  },
  block_swap_int8_dual_stream: {
    version: 2,
    summary: '为 int8 fused 恢复拆出独立 DMA 与高优反量化双流，显著稳住单步耗时波动。',
    recommendation: '追求平滑单步耗时和准确 ETA 时开启（机器有后台抢卡尤佳）；默认关闭即可。',
    cautions: [
      '仅 int8 + fused 模式生效；开启后固定使用 2 份 48 MiB 缓冲并忽略 staging_ring 设置。',
    ],
    relatedKeys: ['block_swap_int8_restore_mode'],
  },
  block_swap_int8_restore_chunk_rows: {
    version: 2,
    summary: 'reuse_storage 模式下每次切片处理的权重行数；0 表示整块处理。',
    recommendation: '保持 0；仅在选了 reuse_storage 且仍然爆显存时试填 256 或 512。',
    examples: [
      { value: '0', label: '整张权重一次处理（默认）' },
      { value: '256 ~ 512', label: '仅在 reuse_storage 模式下分块降峰值' },
    ],
    relatedKeys: ['block_swap_int8_restore_mode'],
  },
  block_swap_disk_slab_dir: {
    version: 2,
    summary: '[实验] 把 CPU 侧静态 block-swap 块卸载到磁盘，并用固定大小的锁页内存环形缓冲按步顺向 pread 预取（推荐填 source 零写入直读原 .safetensors）。',
    recommendation: '仅在主机内存不够常驻整套 DiT 权重且底模位于高带宽 NVMe 时使用：优先填 source（零写入直读原文件，省掉 20+ GB 启动写盘与 SSD 磨损）；或填目录路径作为不匹配块的惰性兜底；内存充足时留空关闭。',
    examples: [
      { value: '（留空 / off）', label: '关闭硬盘卸载，保留常规主机内存/锁页内存 slab（默认）' },
      { value: 'source', label: '零写入直读原 .safetensors（推荐，免 20+ GB 启动写盘与 SSD 磨损）' },
      { value: '/mnt/nvme/slab_tmp', label: '优先零写入直读原文件，不匹配块惰性落盘到指定 NVMe 目录' },
    ],
    cautions: [
      '仅兼容 block_swap_restore_mode=slab 与 block_swap_transfer_dtype=bf16，不支持动态换块。',
      '直读需要系统支持 os.pread，启动时逐块比对完整权重。训练期间请勿修改源文件。source 模式下不匹配的块会保留在内存中。',
      '留空会读取环境变量 ANIMA_BLOCK_SWAP_DISK_SLAB_DIR。显式填 off 可强制关闭。',
    ],
    relatedKeys: ['blocks_to_swap', 'block_swap_restore_mode', 'block_swap_disk_ring_size', 'block_swap_disk_evict_page_cache'],
  },
  block_swap_disk_ring_size: {
    version: 2,
    summary: '[实验] 从硬盘向固定内存预取块权重时使用的环形缓冲槽位数（须 ≥ 2）。',
    recommendation: '保持默认 2（足够支撑顺向接力预取；以 Krea-2 13B 为例仅占约 1.62 GiB 锁页内存）；仅在 NVMe 抖动明显且内存有余时尝试 3 或 4。',
    examples: [
      { value: '2', label: '双槽乒乓预取（默认，最低锁页内存开销）' },
      { value: '3 ~ 4', label: '增大环形跑道吸收盘读波动，代价是成倍增加锁页缓冲体积' },
    ],
    cautions: [
      '环境变量兜底：ANIMA_BLOCK_SWAP_DISK_RING_SIZE。',
    ],
    relatedKeys: ['block_swap_disk_slab_dir', 'block_swap_disk_evict_page_cache'],
  },
  block_swap_disk_evict_page_cache: {
    version: 2,
    summary: '[实验] 写入或读取块 slab 后调用 posix_fadvise(POSIX_FADV_DONTNEED) 提示内核释放页缓存，避免系统内存被临时文件占满。',
    recommendation: '主机物理内存较宽裕且希望 OS 帮忙缓存热块时保持关闭（false）；小内存主机必须限制页缓存膨胀时开启（true）。',
    cautions: [
      '开启后每次步进都需真实穿过盘读，若目录位于慢盘会进一步放大瓶颈。',
      '环境变量兜底：ANIMA_BLOCK_SWAP_DISK_EVICT_CACHE。',
    ],
    relatedKeys: ['block_swap_disk_slab_dir', 'block_swap_disk_ring_size'],
  },
  selective_checkpoint: {
    version: 2,
    summary: '选择性激活重算模式：只重算部分层或部分计算，在完整重算与不重算之间折中提速。',
    recommendation: '显存够关闭全重算，显存紧先开 full gradient_checkpointing；Anima 显存差一点不想全开重算时可试 adapter_aware 或 mlp_only。',
    options: [
      { value: 'off', when: '关闭选择性重算（默认；使用 gradient_checkpointing 开关控制）。' },
      { value: 'every_other', when: '每隔一个块做一次完整重算，减少反向传播时的计算量。' },
      { value: 'retain_attention', when: 'MOSS-Image 使用 BF16、Jetfire 或 QTIP + Jetfire 时可选。保留每层注意力输出与 FP32 logsumexp（约 +1 GiB），反向免重算前向注意力。SM75 FP16 请搭配 attn_mode=mem_efficient。' },
      { value: 'adapter_aware', when: '缓存较小的 adapter 中间态、重算底模大激活（Anima 推荐）。' },
      { value: 'split_attention', when: 'Anima 全层重算时缓存自注意力结果。需关闭编译和换块，使用 torch 或 mem_efficient 的融合 SDPA，未命中会报错。' },
      { value: 'mlp_only', when: '仅重算 MLP 层激活。' },
      { value: 'mlp_layer1_only', when: '仅重算 MLP 第一层扩展激活。' },
      { value: 'peak_blocks_adapter_aware', when: '只对指定峰值块使用 adapter_aware。' },
      { value: 'peak_blocks_mlp', when: '只对指定峰值块重算 MLP。' },
      { value: 'peak_blocks_mlp_layer1', when: '只对指定峰值块重算 MLP 第一层。' },
    ],
    cautions: [
      '与完整 gradient_checkpointing 互斥；选择非 off 前需关闭 gradient_checkpointing。',
    ],
    constraints: [
      { text: 'MOSS-Image 可选 off、every_other 或 retain_attention。every_other 较完整重算实测提速约 11%，但显存占用大幅增加，20 GiB 卡上约占 18.7 GiB，推荐 32 GiB 及以上显卡；retain_attention 仅额外保留注意力输出与 LSE（约 +1 GiB），即可免去注意力重算。开启块交换或 PP v0 时请选择 off。', families: ['moss_image'] },
      { text: 'Krea-2 仅支持 off 与 every_other。Z-Image 与 Qwen 2.1 仅支持 off。', families: ['krea2_raw', 'z_image', 'qwen_image_2_1'] },
    ],
    relatedKeys: ['selective_checkpoint_blocks', 'gradient_checkpointing', 'peak_probe_jsonl'],
  },
  selective_checkpoint_blocks: {
    version: 2,
    summary: '仅在 peak_blocks_* 模式下指定重算块编号或范围，留空默认选最后 3 块。',
    recommendation: '使用峰值重算时可留空或填 auto，也可用峰值探针定位后填写范围，如 24-27。',
    examples: [
      { value: '留空 / auto', label: '自动选最后三个块（默认）' },
      { value: '24,25,26', label: '指定离散编号块启用峰值重算' },
      { value: '22-27', label: '使用区间写法指定连续块' },
    ],
    constraints: [
      { text: 'MOSS-Image 不支持显式块编号，请留空。every_other 自动重算索引为 0、2、4 等的联合块；retain_attention 自动作用于全部联合块。', families: ['moss_image'] },
    ],
    relatedKeys: ['selective_checkpoint', 'peak_probe_jsonl'],
  },
  block_swap_profile_jsonl: {
    version: 2,
    summary: '输出块交换搬运与等待耗时的 JSONL 诊断日志（off 关闭 / auto 自动路径 / 或手填路径）。',
    recommendation: '平时保持 off；排查是否因为 PCIe 块交换拖慢训练时设为 auto，定位完即关。',
    options: [
      { value: 'off', when: '不记录交换耗时（默认）。' },
      { value: 'auto', when: '自动在输出目录生成分析 JSONL（也可手动填 .jsonl 路径）。' },
    ],
    relatedKeys: ['blocks_to_swap', 'block_swap_transfer_dtype'],
  },
  disable_block_swap_for_eval: {
    version: 2,
    summary: '验证与训练预览出图期间临时暂停块交换，加速采样。',
    recommendation: '一般保持关闭（避免出预览图时显存暴涨 OOM）；确定完整底模能放进显存再开启提速。',
    relatedKeys: ['blocks_to_swap', 'qwen_sample_swap_mode'],
  },
  memory_probe_jsonl: {
    version: 2,
    summary: '记录 CUDA 显存分配明细与适配器/优化器状态摘要到 JSONL。',
    recommendation: '正常训练保持 off；遇到难以判断的 OOM 时设 auto，配合 memory_probe_max_steps 抓前几步诊断。',
    options: [
      { value: 'off', when: '关闭显存诊断（默认）。' },
      { value: 'auto', when: '自动写入 JSONL 诊断日志（也可手动填自定义 .jsonl 路径）。' },
    ],
    relatedKeys: ['memory_probe_max_steps', 'peak_probe_jsonl'],
  },
  memory_probe_max_steps: {
    version: 2,
    summary: '显存探针详细记录的步数上限（默认 2 步；0 表示全程每步记录）。',
    recommendation: '排查启动后 OOM 保持 2–5 步即可；切勿在长训里设为 0（日志文件会暴涨且拖慢每步）。',
    examples: [
      { value: '2', label: '仅记录前 2 步详单（默认）' },
      { value: '5', label: '覆盖前几次采样/更新波动' },
    ],
    cautions: [
      '0 不是关闭探针，而是“每步都记”；要关闭请把 memory_probe_jsonl 设为 off。',
    ],
    relatedKeys: ['memory_probe_jsonl'],
  },
  peak_probe_jsonl: {
    version: 2,
    summary: '追踪各模型块或内部算子级 CUDA 显存峰值的 JSONL 探针。',
    recommendation: '正常训练保持 off；需要给 selective_checkpoint_blocks 找峰值块时设 auto 短跑 2 步。',
    options: [
      { value: 'off', when: '关闭峰值探针（默认）。' },
      { value: 'auto', when: '自动写入 JSONL 峰值记录（也可填自定义路径）。' },
    ],
    relatedKeys: ['peak_probe_max_steps', 'peak_probe_level'],
  },
  peak_probe_max_steps: {
    version: 2,
    summary: '峰值探针记录详细事件的步数上限（默认 2 步；0 表示全程记录）。',
    recommendation: '保持 2 步（或 3–5 步）；确认块号后直接关掉探针。',
    examples: [
      { value: '2', label: '仅分析前 2 步显存峰值（默认）' },
    ],
    cautions: [
      '0 表示全程每步记录而非关闭；关闭探针请把 peak_probe_jsonl 设为 off。',
    ],
    relatedKeys: ['peak_probe_jsonl', 'peak_probe_level'],
  },
  peak_probe_level: {
    version: 2,
    summary: '峰值探针追踪的颗粒度（从粗到细：block → ops → lokr → full）。',
    recommendation: '查哪一块显存最高选 block 即可；只在研究内部算子或 LoKr 峰值时切到更细粒度。',
    options: [
      { value: 'block', when: '按模型块粒度统计峰值，几乎不干扰编译（默认）。' },
      { value: 'ops', when: '细化到块内注意力与前馈网络算子。' },
      { value: 'lokr', when: '专门观测 LoKr 增量路径的峰值。' },
      { value: 'full', when: '完整事件级标记（仅限极短排查，干扰测速）。' },
    ],
    relatedKeys: ['peak_probe_jsonl'],
  },
  gradient_flow_probe_jsonl: {
    version: 2,
    summary: '按块追踪梯度范数与实际参数更新量，排查哪一层学不动或梯度消失。',
    recommendation: '平时保持 off；怀疑适配器没收到梯度或某些块不更新时设为 auto 观察前几十步。',
    options: [
      { value: 'off', when: '关闭梯度流诊断（默认）。' },
      { value: 'auto', when: '自动输出梯度流 JSONL 到 logs 目录（也可填自定义路径）。' },
    ],
    cautions: [
      '会保存参数历史快照并带来显著观测开销，正常训练勿开启。',
    ],
    relatedKeys: ['gradient_flow_probe_every_n_steps', 'gradient_flow_probe_dense_steps'],
  },
  gradient_flow_probe_every_n_steps: {
    version: 2,
    summary: '密集期过后，每隔多少次优化器更新采集一次梯度流（默认 10）。',
    recommendation: '短跑排障保持 10；超长训练不想记录太密改 50–100。',
    examples: [
      { value: '10', label: '密集窗口结束后每 10 次更新记录一次（默认）' },
      { value: '50', label: '稀疏采样观察中后期梯度趋势' },
    ],
    cautions: [
      '填 0 会按 1 处理，不能用来关闭探针。',
    ],
    relatedKeys: ['gradient_flow_probe_jsonl', 'gradient_flow_probe_dense_steps'],
  },
  gradient_flow_probe_dense_steps: {
    version: 2,
    summary: '训练启动初期连续每步记录梯度流的更新步数窗口（默认 20；0 跳过密集期）。',
    recommendation: '想看开局梯度变化保持 20；只需要周期采样设为 0。',
    examples: [
      { value: '20', label: '前 20 次参数更新逐次记录（默认）' },
      { value: '0', label: '跳过密集期，直接按间隔记录' },
    ],
    relatedKeys: ['gradient_flow_probe_every_n_steps', 'gradient_flow_probe_jsonl'],
  },
  qwen_text_encoder_cache_policy: {
    version: 2,
    summary: 'Qwen3-VL 文本编码器在预处理建缓存时的设备驻留模式。',
    recommendation: '日常选 auto 即可；缓存阶段显存爆了改 cpu_offload 或 cpu，显存富裕选 gpu 最快。',
    options: [
      { value: 'auto', when: '按显存自动决策（默认）。' },
      { value: 'cpu_offload', when: 'GPU 显存不足以全驻留 Qwen3-VL，折中卸载到 CPU。' },
      { value: 'gpu', when: '显存宽裕（如 24 GB+），全程 GPU 驻留加速缓存生成。' },
      { value: 'cpu', when: '几乎没有多余显存，完全放 CPU 慢速编码。' },
    ],
    cautions: [
      '只作用于文本预处理阶段；如果已有有效缓存被命中复用，改动这里不会重复重算。',
    ],
    constraints: [
      { text: '主要面向 qwen_image_2_1 缓存策略。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['preprocess_text_cache_batch_size'],
  },
  qwen_sample_swap_mode: {
    version: 2,
    summary: 'Qwen-Image 2.1 训练预览出图时是否单独指定块交换数量。',
    recommendation: '默认选 inherit 跟随训练交换数；如果训练不交换但预览出图 OOM，改成 custom 并加大预览交换数。',
    options: [
      { value: 'inherit', when: '直接沿用训练的 blocks_to_swap（默认）。' },
      { value: 'custom', when: '仅为预览阶段使用 qwen_sample_blocks_to_swap 指定交换数。' },
    ],
    constraints: [
      { text: '仅用于 qwen_image_2_1；custom 模式要求传输格式为 bf16。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['qwen_sample_blocks_to_swap', 'block_swap_transfer_dtype'],
  },
  qwen_sample_blocks_to_swap: {
    version: 2,
    summary: 'qwen_sample_swap_mode=custom 时预览出图使用的交换块数（0–30）。',
    recommendation: '预览爆显存时从训练值往上加（如设 24–30）；确认显存够再往下减提速。',
    examples: [
      { value: '0', label: '预览期间不交换模型块（速度最快）' },
      { value: '24', label: '中等显存预览安全挡位' },
    ],
    constraints: [
      { text: '仅在 qwen_image_2_1 且 qwen_sample_swap_mode=custom 时生效（范围 0–30）。', families: ['qwen_image_2_1'] },
    ],
    relatedKeys: ['qwen_sample_swap_mode', 'blocks_to_swap'],
  },
  preprocess_memory_profile: {
    version: 2,
    summary: '预处理生成 VAE 与文本缓存的显存 / 吞吐预设策略。',
    recommendation: '日常用 auto（自动探测并在 OOM 时退避）；12 GB 以下低显存卡直接选 low_vram 更省事。',
    options: [
      { value: 'auto', when: '自动从小探测并随显存适配（默认）。' },
      { value: 'low_vram', when: '保守小批量，尽量压低缓存阶段显存。' },
      { value: 'balanced', when: '中等固定批量预设。' },
      { value: 'speed', when: '高显存机器追求更快预处理吞吐。' },
    ],
    relatedKeys: ['preprocess_vae_cache_batch_size', 'preprocess_text_cache_batch_size'],
  },
  preprocess_vae_cache_batch_size: {
    version: 2,
    summary: '预处理 VAE 编码 latent 缓存时每次处理几张图（auto 或正整数）。',
    recommendation: '保持 auto 即可；遇到特定分辨率 OOM 且想跳过探测直接跑稳时改成 1。',
    examples: [
      { value: 'auto', label: '按策略与分辨率自动调整并带 OOM 回退（默认）' },
      { value: '1', label: '单张依次编码（最稳，OOM 风险最低）' },
      { value: '4', label: '高显存批量编码提速' },
    ],
    relatedKeys: ['preprocess_memory_profile'],
  },
  preprocess_text_cache_batch_size: {
    version: 2,
    summary: '预处理文本编码缓存时每批编码几条标注（auto 或正整数）。',
    recommendation: '保持 auto 即可；显存吃紧或 MOSS 文本较长时改成 1 或 2，高显存短 tag 可试 8–16。',
    examples: [
      { value: 'auto', label: '自动探测并带 OOM 退避（默认）' },
      { value: '1 ~ 2', label: '显存偏紧或长描述安全值' },
      { value: '8 ~ 16', label: '短 tag + 大显存加速编码' },
    ],
    relatedKeys: ['preprocess_memory_profile', 'qwen_text_encoder_cache_policy'],
  },
  preprocess_precision_preference: {
    version: 2,
    summary: '预处理编码阶段优先选用的计算精度，与训练期 mixed_precision 相互独立。',
    recommendation: '支持 BF16 的卡保持 bf16；V100 等旧卡预处理选 fp16（需要全精度排查时选 fp32）。',
    options: [
      { value: 'bf16', when: '30/40/50 系及以上显卡优先选择（默认）。' },
      { value: 'fp16', when: 'V100 等无原生 BF16 核心显卡使用。' },
      { value: 'fp32', when: '需要最高缓存精度且显存足够时。' },
    ],
    relatedKeys: ['mixed_precision', 'preprocess_memory_profile'],
  },
};
