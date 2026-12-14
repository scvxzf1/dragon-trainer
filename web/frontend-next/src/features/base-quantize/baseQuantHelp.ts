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
};

export const BASE_QUANT_HELP: Record<BaseQuantHelpKey, BaseQuantHelpContent> = {
  saved_model: {
    summary: "从已保存的模型配置中一键回填模型族和 DiT 源路径，避免手输长路径出错。",
    recommendation: "优先从已有模型配置导入，再核对底模是否为未量化的普通 BF16 / FP32 权重。",
  },
  format: {
    summary: "决定导出产物的底模量化格式及配套的离线压缩管线。",
    recommendation: "支持 QTIP 的 4 族模型首选 QTIP 1MAD × AQLoRA；训练 Anima 或需要 NF4 运行时兼容时切 Mixed NF4。",
    options: [
      { label: "QTIP 1MAD", value: "qtip_1mad", when: "2/3/4-bit 网格编码 + AQLoRA BF16 保留，支持 Krea-2 / Z-Image / Qwen 2.1 / MOSS。" },
      { label: "Mixed NF4", value: "mixed_nf4", when: "4-bit NF4 与 BF16 混合权重，支持 Anima / Krea-2 / Z-Image / Qwen 2.1。" },
    ],
  },
  family: {
    summary: "指定源底模所属的模型架构族，用于校对目录结构、层命名规范和可量化候选模块。",
    recommendation: "务必与 DiT 源权重真实架构一致；切错模型族会在预检或转换前直接拦截。",
  },
  source: {
    summary: "待量化原始底模的本地路径（普通 BF16 / FP32 权重，不支持再次量化已压缩权重）。",
    recommendation: "输入表单下方提示允许的类型：单文件模型填 .safetensors 路径，Diffusers 目录模型填模型根目录或 transformer 目录。",
  },
  presets: {
    summary: "一键填充经过实测验证的参数组合，覆盖位宽、分层 L、编码器模式和默认保留策略。",
    recommendation: "首次导出建议选「4-bit 平衡推荐」；需要更高压缩率或 Hessian 校准时再切 3-bit / 2-bit 预设。",
    note: "预设只修改核心量化参数，不会覆盖你手动选择的源路径、输出路径与设备配置。",
  },
  bits: {
    summary: "QTIP 网格编码的目标平均位宽（不含按 AQLoRA 保留的 BF16 模块）。",
    recommendation: "通用画质首选 4-bit；显存极紧可选 3-bit；2-bit 建议配合 diag_h 或 block_ldlq Hessian 校准。",
    options: [
      { label: "4-bit", value: "4", when: "默认推荐，离线体积与出图还原最稳。" },
      { label: "3-bit", value: "3", when: "更低显存/磁盘占用，建议搭配 scale_refit 或 Hessian。" },
      { label: "2-bit", value: "2", when: "极限压缩探索，需配合 block_ldlq / diag_h。" },
    ],
  },
  L: {
    summary: "QTIP 网格码本状态数指数（状态数为 2^L），L 越大编码检索越精细但转换耗时明显增加。",
    recommendation: "推荐保持 auto（4-bit 自动取 10，3-bit/2-bit 自动取 8）；追求极限 2-bit 精度可试 L=10。",
  },
  encoder_mode: {
    summary: "离线 QTIP 编码阶段如何加权与补偿量化误差。",
    recommendation: "无校准数据时选 base 或 scale_refit；已采集激活二阶矩时首选 block_ldlq（次选 diag_h）。",
    options: [
      { label: "基础编码", value: "base", when: "无需校准输入，转换速度最快。" },
      { label: "尺度重拟合", value: "scale_refit", when: "无 Hessian 时的轻量迭代精修。" },
      { label: "对角 Hessian", value: "diag_h", when: "需填 Hessian 目录，按激活方差加权。" },
      { label: "Block-LDLQ", value: "block_ldlq", when: "需完整 h_rot 侧车，跨块误差补偿效果最强。" },
    ],
  },
  hessian_dir: {
    summary: "存放离线采集好的激活旋转域 Hessian 侧车文件（*.safetensors）的目录。",
    recommendation: "可填入已有 Hessian 目录，或直接点击右侧「自动建议目录」+「在线采集 Hessian」在网页内生成。",
  },
  hessian_collect: {
    summary: "直接调用后端 collect_qtip_hessian 采集激活二阶矩；自动沿用页面所选 GPU 与 CPU 资源配置，并在右侧任务状态实时输出逐样本日志。",
    recommendation: "有预处理数据集缓存优先选「真实缓存目录」；快速测试可先用「合成探针 (--synthetic)」。20 GiB 显卡采大模型时建议保持勾选「分块流式 (--stream-blocks)」。",
    note: "开启「断点续传 (--resume)」可在中断后接着采未完成层；block_ldlq 会为每层写入 FP64 方阵（体积较大，可设每轮模块上限并留意磁盘剩余空间）。",
  },
  keep_bf16_ratio: {
    summary: "按 AQLoRA 敏感度评分保留为原始 BF16 精度的模块预算比例，防止关键注意力/输出层崩坏。",
    recommendation: "QTIP 推荐保持 0.103，Mixed NF4 AQLoRA 推荐 0.15；设为 0 表示全量化候选层。",
  },
  policy: {
    summary: "Mixed NF4 的量化范围与分层保护策略。",
    recommendation: "通用场景选 main-mlp；需要更高保真且愿意付出较短评分耗时可选 aqlora。",
    options: [
      { label: "Main-MLP", value: "main-mlp", when: "仅量化主干 MLP 层，静态计划最快。" },
      { label: "All-Linear", value: "all-linear", when: "量化全部支持架构的线性层。" },
      { label: "AQLoRA", value: "aqlora", when: "按层误差打分自适应保留 BF16。" },
    ],
  },
  aqlora_scope: {
    summary: "限制参与 AQLoRA 敏感度评分和量化的模块层级范围。",
    recommendation: "默认 main-blocks 已覆盖注意力与 MLP 主干并跳过敏感首尾层；保守压缩可选 main-mlp。",
  },
  aqlora_metric: {
    summary: "计算单层代理量化误差时使用的范数指标。",
    recommendation: "默认 rel_l2（相对 L2 误差）对各层量纲更均衡，一般无需改动。",
  },
  aqlora_budget_mode: {
    summary: "解释「保留 BF16 比例」的统计口径：按参数量比例或按模块数量比例。",
    recommendation: "QTIP 默认 param_ratio（控制最终总体积更精准）；Mixed NF4 默认 layer_ratio。",
  },
  alpha_attn: {
    summary: "AQLoRA 评分阶段对注意力线性层赋予的额外敏感度加权倍数。",
    recommendation: "保持默认 2.0，确保 wo/wq 等高影响注意力投影在短预算下优先保留 BF16。",
  },
  score_quant_format: {
    summary: "QTIP 分层排序阶段使用的快速代理量化格式（仅用于评分排序，不影响最终 QTIP 码本）。",
    recommendation: "保持默认 nf4 即可，评分速度快且排序稳定。",
  },
  seq_len: {
    summary: "QTIP Viterbi 网格编码每次处理的列序列切片长度（需与输入维度匹配对齐）。",
    recommendation: "保持默认 256，仅与运行时核格式及特定实验对齐。",
  },
  seed: {
    summary: "控制离线 Hadamard 随机符号与编码过程的随机种子，保证导出可复现。",
    recommendation: "常规导出保持 0 即可；对比不同编码变体时保持同 seed。",
  },
  scale_refit_iters: {
    summary: "scale_refit / diag_h / block_ldlq 模式下闭式尺度迭代更新的次数。",
    recommendation: "默认 2 次即可收敛大部分尺度收益，过高会成倍拉长编码时间。",
  },
  hessian_damp: {
    summary: "Block-LDLQ 进行块 Cholesky/LDLT 分解时对对角线加入的相对阻尼系数。",
    recommendation: "保持默认 0.01，确保低样本校准下矩阵正定且数值稳定。",
  },
  cache_dir: {
    summary: "可选的本地数据集校准缓存目录，供底层编码流程按需读取。",
    recommendation: "使用预采集 Hessian 时通常留空，仅填「Hessian 目录」即可。",
  },
  score_device: {
    summary: "执行 AQLoRA 各层敏感度评分时的计算设备。",
    recommendation: "内存充足时选 cpu 稳定无显存争抢；无训练占用且想提速时可切 cuda。",
  },
  quantize_device: {
    summary: "执行 QTIP Viterbi/Block-LDLQ 或 NF4 权重打包时的计算设备。",
    recommendation: "显卡空闲且单层规模大时推荐 cuda；有训练任务或追求零显存占用时选 cpu。",
  },
  gpu_selector: {
    summary: "当评分或量化设备选择 CUDA 时，通过 PCI 总线序指定本次量化子进程独占的物理显卡。",
    recommendation: "多卡主机请挑选空闲且显存充足的显卡，避免与训练或桌面主卡撞车。",
    note: "仅在评分设备或量化设备选择 cuda 时生效；全 CPU 模式下会自动忽略。",
  },
  cpu_resources: {
    summary: "限制底模加载、CPU 评分及 CPU 量化的线程并发与系统调度优先级，防止网页量化打满 CPU 导致主机卡顿。",
    recommendation: "边量化边用电脑选「后台省资源」或「均衡」；显卡空载只跑纯 CPU 导出可切「高性能」或「全核」。",
    note: "会同时作用到 PyTorch 线程与 OMP/MKL 环境变量，并同时支持 QTIP 1MAD 与 Mixed NF4。",
  },
  threads: {
    summary: "控制 PyTorch 计算内核（torch.set_num_threads）与 BLAS（OMP/MKL）的并行线程数。",
    recommendation: "留空沿用系统默认；建议控制在物理核心数的 50%–75%，避免高并发上下文切换。",
  },
  interop_threads: {
    summary: "控制 PyTorch 跨算子调度线程池大小（torch.set_num_interop_threads）。",
    recommendation: "留空由 PyTorch 自动管理；限制后台占用时可设为 1–2。",
  },
  cpu_priority: {
    summary: "控制量化子进程的操作系统 CPU 调度优先级（POSIX 下对应 nice +10 降权）。",
    recommendation: "主机同时还有训练、桌面交互或编译任务时选「后台低优先级」可明显减少抢占卡顿。",
  },
  output: {
    summary: "导出量化后 .safetensors 权重的保存路径（出于安全策略拒绝覆盖已存在文件）。",
    recommendation: "先点右侧「自动建议路径」核对命名与磁盘剩余空间，再按需微调目录。",
  },
  auto_verify: {
    summary: "量化导出完成后自动执行一次 `--verify-only` 载荷与源哈希完整性校验。",
    recommendation: "强烈建议保持勾选，确保生成权重头信息、分片与源校验哈希完全一致。",
  },
};
