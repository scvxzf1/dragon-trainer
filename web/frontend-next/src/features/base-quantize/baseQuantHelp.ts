export type BaseQuantHelpKey =
  | "saved_model"
  | "format"
  | "family"
  | "source"
  | "presets"
  | "bits"
  | "L"
  | "encoder_mode"
  | "hessian_dir"
  | "hessian_collect"
  | "keep_bf16_ratio"
  | "policy"
  | "aqlora_scope"
  | "aqlora_metric"
  | "aqlora_budget_mode"
  | "alpha_attn"
  | "score_quant_format"
  | "seq_len"
  | "seed"
  | "scale_refit_iters"
  | "hessian_damp"
  | "cache_dir"
  | "score_device"
  | "quantize_device"
  | "gpu_selector"
  | "cpu_resources"
  | "threads"
  | "interop_threads"
  | "cpu_priority"
  | "output"
  | "auto_verify";

export type BaseQuantHelpContent = {
  summary: string;
  recommendation: string;
  options?: { label: string; value: string; when: string }[];
  note?: string;
  technicalKey?: string;
  nextStep?: string;
};

export const BASE_QUANT_HELP: Record<BaseQuantHelpKey, BaseQuantHelpContent> = {
  saved_model: {
    summary: "从「模型配置」已保存条目一键带入模型族和 DiT 源路径，避免手输长路径出错。",
    recommendation: "优先选择已验证的普通 BF16 / FP32 底模；若源权重不在列表里，可直接在下方手动输入路径。",
    note: "只支持未量化的原始底模；如果所选模型族与当前量化格式不兼容，会自动切换到兼容格式。",
  },
  format: {
    summary: "决定导出的离线底模格式与配套压缩算法，直接影响显存上限与画质保真。",
    recommendation: "Krea-2 / Z-Image / Qwen 2.1 / MOSS 优先选 QTIP 1MAD × AQLoRA；训练 Anima 或需要 NF4 运行时兼容时切 Mixed NF4。",
    options: [
      { label: "QTIP 1MAD", value: "qtip_1mad", when: "2/3/4-bit 网格编码 + AQLoRA 敏感层保护，压缩率与保真更优。" },
      { label: "Mixed NF4", value: "mixed_nf4", when: "4-bit NF4 与 BF16 混合权重，覆盖 Anima 且转换快。" },
    ],
    nextStep: "导出后先在训练配置中选择量化文件，再到显存优化应用「离线量化权重适配」并运行预检。",
  },
  family: {
    summary: "指定源底模所属架构族，用来匹配层命名规范、支持策略与候选保护模块。",
    recommendation: "务必与 DiT 源权重真实架构一致；切错模型族会在预检或转换前直接拦截。",
    technicalKey: "family",
  },
  source: {
    summary: "待量化的原始 DiT 底模本地路径（普通 BF16 / FP32 权重，不可重复量化已压缩文件）。",
    recommendation: "参考输入框下方支持形态：单文件模型填 .safetensors 路径，Diffusers 目录模型填模型根目录或 transformer 子目录。",
    technicalKey: "source",
  },
  presets: {
    summary: "一键填入所选格式的参数组合。可在应用后调整各项参数。",
    recommendation: "先选择预设，再核对位宽、编码模式和 BF16 保留比例。",
    note: "切换预设仅更新量化参数，不会改动你填好的源路径、输出路径或设备选择。",
  },
  bits: {
    summary: "QTIP 网格编码的目标位宽（不含按 AQLoRA 保留为 BF16 的敏感层）。",
    recommendation: "可从 4-bit 预设开始，用分层计划对比不同位宽下的预计体积。Hessian 目录由编码模式决定。",
    options: [
      { label: "4-bit（推荐）", value: "4", when: "使用默认 base 编码时可直接导出。" },
      { label: "3-bit（省显存）", value: "3", when: "适合缩小权重体积，可配合 scale_refit 或 Hessian 校准。" },
      { label: "2-bit（极限）", value: "2", when: "适合探索低位宽压缩，内置的两个预设均需 Hessian 校准。" },
    ],
    technicalKey: "bits",
  },
  L: {
    summary: "QTIP 网格码本状态数指数（状态数为 2^L），越大检索越精细但转换明显变慢。",
    recommendation: "常规保持 auto（4-bit 自动取 10，3-bit / 2-bit 自动取 8）；仅在 2-bit 追求更高保真时尝试 L=10。",
    technicalKey: "L",
  },
  encoder_mode: {
    summary: "决定离线编码阶段如何加权并补偿量化误差，是 3-bit / 2-bit 能否保住画质的关键。",
    recommendation: "4-bit 选 base 即可；无校准数据时 3-bit 选 scale_refit；有 Hessian 侧车时首选 block_ldlq（次选 diag_h）。",
    options: [
      { label: "基础编码", value: "base", when: "无需校准输入，转换速度最快，适合 4-bit 日常导出。" },
      { label: "尺度重拟合", value: "scale_refit", when: "无 Hessian 时的轻量迭代精修，适合 3-bit 快速导出。" },
      { label: "对角 Hessian", value: "diag_h", when: "需填 Hessian 目录，按激活方差加权，体积小、收益稳。" },
      { label: "Block-LDLQ", value: "block_ldlq", when: "需完整旋转 Hessian 侧车，跨块误差补偿最强，适合 2/3-bit。" },
    ],
    note: "选择 diag_h 或 block_ldlq 后，需要在下方填写或在线采集 Hessian 目录才能开始量化。",
    technicalKey: "encoder_mode",
  },
  hessian_dir: {
    summary: "存放激活旋转域 Hessian 侧车文件（*.safetensors）的本地目录。",
    recommendation: "已有校准目录直接粘贴路径；首次使用先点「自动建议目录」，再展开「在线采集 Hessian」生成。",
    technicalKey: "hessian_dir",
  },
  hessian_collect: {
    summary: "采集激活二阶矩。采集设备单独设置，选择 CUDA 时使用下方选中的 GPU。",
    recommendation: "有预处理数据集缓存优先选「真实缓存目录」；快速跑通流程可选「合成探针 (--synthetic)」。20 GiB 显卡采大模型请保持勾选「分块流式」。",
    note: "勾选「断点续传」可在中断后接着采未完成层；block_ldlq 每层保存 FP64 方阵，体积远大于 diag_h，建议设每轮模块上限 4–8 并先查剩余空间。",
  },
  keep_bf16_ratio: {
    summary: "按 AQLoRA 敏感度打分保留为原始 BF16 精度的模块预算比例，用来守住关键注意力/输出层画质。",
    recommendation: "QTIP 推荐 0.103（约 10% 关键权重保持 BF16）；Mixed NF4 AQLoRA 推荐 0.15。调高更稳但体积略增，设 0 表示不保留。",
    note: "建议先点「预估分层 (Plan)」看实际保留模块清单和有效位宽，再正式导出。",
    technicalKey: "keep_bf16_ratio",
  },
  policy: {
    summary: "决定 Mixed NF4 要压缩哪些线性层，以及是否启用 AQLoRA 自适应敏感层保护。",
    recommendation: "追求速度与稳定选 main-mlp；想在相近体积下更高保真选 aqlora；极度缺显存再考虑 all-linear。",
    options: [
      { label: "Main-MLP", value: "main-mlp", when: "仅量化主干 MLP 层，静态计划最快、风险最低。" },
      { label: "AQLoRA", value: "aqlora", when: "按层误差打分自适应保留高敏感层为 BF16，画质更稳。" },
      { label: "All-Linear", value: "all-linear", when: "量化全部支持架构的线性层，压缩率最高。" },
    ],
    technicalKey: "policy",
  },
  aqlora_scope: {
    summary: "限制参与 AQLoRA 敏感度评分与量化的模块范围。",
    recommendation: "默认 main-blocks 覆盖主干注意力与 MLP 且自动跳过首尾敏感层；保守压缩可选 main-mlp。",
    technicalKey: "aqlora_scope",
  },
  aqlora_metric: {
    summary: "评估单层代理量化误差时使用的范数指标。",
    recommendation: "默认 rel_l2（相对 L2 误差）对不同尺度层更公平，常规保持默认。",
    technicalKey: "aqlora_metric",
  },
  aqlora_budget_mode: {
    summary: "解释「保留 BF16 比例」的统计口径：按参数量占比或按模块数量占比。",
    recommendation: "QTIP 默认 param_ratio（控制最终文件体积更准）；Mixed NF4 默认 layer_ratio。",
    technicalKey: "aqlora_budget_mode",
  },
  alpha_attn: {
    summary: "AQLoRA 评分阶段对注意力线性层施加的额外敏感度加权倍数。",
    recommendation: "保持默认 2.0，让高影响注意力投影在有限 BF16 预算下优先获得保护。",
    technicalKey: "alpha_attn",
  },
  score_quant_format: {
    summary: "AQLoRA 分层排序阶段使用的快速代理量化格式（仅用于排序，不改变最终 QTIP 码本）。",
    recommendation: "保持默认 nf4 即可，评分速度快且排序稳定。",
    technicalKey: "score_quant_format",
  },
  seq_len: {
    summary: "QTIP Viterbi 网格编码每次处理的列序列切片长度（需与核对齐）。",
    recommendation: "保持默认 256，仅在特定内核对齐实验时修改。",
    technicalKey: "seq_len",
  },
  seed: {
    summary: "控制 Hadamard 随机符号与编码流程的随机种子，保证导出可复现。",
    recommendation: "常规保持 0；做同条件方案对比时保持相同 seed。",
    technicalKey: "seed",
  },
  scale_refit_iters: {
    summary: "scale_refit / diag_h / block_ldlq 模式下闭式尺度迭代更新的轮数。",
    recommendation: "默认 2 轮即可拿到大部分精度收益，设太高会明显拖慢编码耗时。",
    technicalKey: "scale_refit_iters",
  },
  hessian_damp: {
    summary: "Block-LDLQ 矩阵分解时对对角线加入的相对阻尼系数。",
    recommendation: "保持默认 0.01，确保样本数不多时分解数值稳定。",
    technicalKey: "hessian_damp",
  },
  cache_dir: {
    summary: "可选的本地数据集校准缓存目录，供底层编码流程按需读取。",
    recommendation: "已使用预采集 Hessian 时留空即可，仅填写「Hessian 目录」。",
    technicalKey: "cache_dir",
  },
  score_device: {
    summary: "执行 AQLoRA 各层敏感度打分时的计算设备。",
    recommendation: "主机内存充足时选 cpu 稳妥不抢显存；显卡空闲且想加速评分可切 cuda。",
    technicalKey: "score_device",
  },
  quantize_device: {
    summary: "执行 QTIP 编码或 NF4 权重打包时的计算设备。",
    recommendation: "空闲独显上选 cuda 导出明显更快；正在跑训练或追求零显存占用时保持 cpu。",
    technicalKey: "quantize_device",
  },
  gpu_selector: {
    summary: "当评分或量化设备设为 cuda 时，按 PCI 总线序指定本次量化独占的物理显卡。",
    recommendation: "多卡机器优先选显存大且空闲的卡，避免和训练任务或桌面显示抢占同一张卡。",
    note: "评分、量化和 Hessian 采集各自选择设备。选择 CUDA 的步骤使用这张卡。",
  },
  cpu_resources: {
    summary: "限制底模加载与 CPU 量化时的并发线程与进程优先级，防止网页量化打满 CPU 导致卡顿。",
    recommendation: "边量化边操作主机选「后台省资源」或「均衡」；空闲主机纯 CPU 赶工选「高性能」。",
    note: "会同步作用于 PyTorch 线程与 OMP / MKL 环境变量，对 QTIP 1MAD 与 Mixed NF4 均生效。",
  },
  threads: {
    summary: "PyTorch 计算核与 BLAS 并行线程数。",
    recommendation: "留空由系统自动管理；手动限制建议取物理核数的 50%–75%。",
    technicalKey: "threads",
  },
  interop_threads: {
    summary: "PyTorch 跨算子调度线程池大小。",
    recommendation: "留空自动管理；后台限流场景设为 1–2 即可。",
    technicalKey: "interop_threads",
  },
  cpu_priority: {
    summary: "量化子进程的操作系统调度优先级（POSIX 下对应 nice +10 降权）。",
    recommendation: "主机同时在跑训练或日常办公时选「后台低优先级」可明显减少抢占卡顿。",
    technicalKey: "cpu_priority",
  },
  output: {
    summary: "导出量化后 .safetensors 权重的保存路径（出于安全策略拒绝覆盖已存在文件）。",
    recommendation: "先点右侧「自动建议路径」确认规范命名与磁盘剩余空间，再按需调整目录。",
    nextStep: "导出校验完成后，把该路径填到「模型配置」底模路径，再在「训练配置 → 显存优化」套用「离线量化权重适配」。",
    technicalKey: "output",
  },
  auto_verify: {
    summary: "导出结束后自动执行一次 --verify-only 完整性与源哈希核验。",
    recommendation: "强烈建议保持勾选，确保权重头信息、分片载荷与源校验哈希完全一致。",
    technicalKey: "auto_verify",
  },
};
