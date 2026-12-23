import { CONFIG_FIELD_CATALOG } from "./domain/config-field-catalog.js";
import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { FIELD_LABEL_ZH, FIELD_OPTION_LABELS } from "./domain/labels-options.js";
import {
  isFp8BaseCompute,
  isJetfireBaseCompute,
  modelFamilyCapability,
  modelFamilyOptionSupported,
  normalizeModelFamily,
} from "./domain/model-family.js";
import { networkArgOptions, parseBooleanNetworkArg } from "./domain/network-args.js";
import { fieldAvailability, resolveEffectiveTrainingMethod } from "./fieldCatalog";
import { groupResourceFields, resourceSummary } from "./resourceGroups";
import { stageSummary } from "./stageGroups";
import { jetfireFusionDefault, linkedTrainingPatch, sameTrainingValue, type TrainingDraft, type TrainingFieldSpec } from "./trainingForm";

export type MemoryGroupId =
  | "compute"
  | "activation"
  | "residency"
  | "compile"
  | "batch"
  | "adaptive_precision"
  | "oom_retry"
  | "preprocess"
  | "cache"
  | "preview"
  | "qwen"
  | "diagnostics"
  | "topology"
  | "other";

export type MemoryGroupSpec = {
  id: string;
  title: string;
  tier: "core" | "extended";
  tagline: string;
  fields: TrainingFieldSpec[];
};

const EXTRA_GROUPS = [
  {
    id: "batch",
    title: "批量与优化器",
    tier: "core" as const,
    tagline: "单步批量、梯度累积与优化器状态显存",
    keys: ["train_batch_size", "gradient_accumulation_steps", "optimizer_type", "optimizer_args"],
  },
  {
    id: "preprocess",
    title: "预处理与数据加载",
    tier: "extended" as const,
    tagline: "离线编码显存、文本长度上限与 DataLoader 内存",
    keys: ["moss_te_quantization", "max_token_length"],
  },
  {
    id: "cache",
    title: "缓存策略",
    tier: "extended" as const,
    tagline: "VAE / 文本缓存开关决定训练期是否卸载编码器",
    keys: [],
  },
  {
    id: "preview",
    title: "预览与解码",
    tier: "extended" as const,
    tagline: "训练中采样的换块覆盖与 VAE 分块解码",
    keys: ["qwen_sample_swap_mode", "qwen_sample_blocks_to_swap", "sample_vae_decode"],
  },
  {
    id: "qwen",
    title: "Qwen 投影与分段训练",
    tier: "extended" as const,
    tagline: "Qwen 2.1 专属投影显存预算与分段执行",
    keys: [
      "qwen_fused_projections",
      "qwen_saved_projection_blocks",
      "qwen_projection_budget_mib",
      "qwen_segmented_training",
    ],
  },
] as const;

const GROUP_META: Record<string, { tier: "core" | "extended"; tagline: string; order: number }> = {
  compute: { tier: "core", tagline: "底模量化（BF16 / Jetfire / NF4 / FP8）与精度后端", order: 10 },
  activation: { tier: "core", tagline: "完整重算、选择性重算与激活 CPU 卸载（互相排斥）", order: 20 },
  residency: { tier: "core", tagline: "CPU/GPU 块交换、AUTO 校准与压缩传输精度", order: 30 },
  compile: { tier: "core", tagline: "torch.compile 加速与激活预算（按模型族限制）", order: 40 },
  batch: { tier: "core", tagline: "单步批量、梯度累积与优化器状态显存", order: 50 },
  oom_retry: { tier: "extended", tagline: "遇 OOM 自动递增块交换重试", order: 60 },
  adaptive_precision: { tier: "extended", tagline: "FP16 溢出保护与模块级 FP32 岛屿", order: 70 },
  preprocess: { tier: "extended", tagline: "离线编码显存、文本长度上限与 DataLoader 内存", order: 80 },
  cache: { tier: "extended", tagline: "VAE / 文本缓存开关决定训练期是否卸载编码器", order: 90 },
  preview: { tier: "extended", tagline: "训练中采样的换块覆盖与 VAE 分块解码", order: 100 },
  qwen: { tier: "extended", tagline: "Qwen 2.1 专属投影显存预算与分段执行", order: 110 },
  topology: { tier: "extended", tagline: "双卡 1F1B 流水线并行底层拓扑参数", order: 120 },
  diagnostics: { tier: "extended", tagline: "显存/峰值/梯度探针与有限值检查（测速时关闭）", order: 130 },
  other: { tier: "extended", tagline: "其他资源与审计参数", order: 140 },
};

const CORE_DEFAULT_OPEN = new Set(["compute", "activation", "residency"]);

function extraGroup({ key }: TrainingFieldSpec) {
  return EXTRA_GROUPS.find(
    ({ id, keys }) =>
      (keys as readonly string[]).includes(key) ||
      (["preprocess", "cache"].includes(id) && CONFIG_FIELD_CATALOG[key]?.cluster === id),
  );
}

export function isMemoryField(field: TrainingFieldSpec) {
  return field.group === "resources" || Boolean(extraGroup(field));
}

export function memoryFieldSearch(search: string) {
  const term = search.trim().toLowerCase().replace(/[\s_-]/g, "");
  if (["qtip", "aqlora", "nf4", "2bit", "3bit", "4bit", "blockint8", "jetfire", "w8a16", "w8a8", "fp8", "mxfp8", "量化"].includes(term)) {
    return "base_compute";
  }
  if (["块交换精度", "交换精度", "传输精度"].includes(term)) return "block_swap_transfer_dtype";
  if (["重算", "检查点"].includes(term)) return "gradient_checkpointing";
  return search;
}

export function memoryGroups(fields: TrainingFieldSpec[]): MemoryGroupSpec[] {
  const resources = fields.filter((field) => field.group === "resources");
  const extras = EXTRA_GROUPS.map((group) => ({
    id: group.id,
    title: group.title,
    fields: fields.filter((field) => field.group !== "resources" && extraGroup(field) === group),
  }));
  const combined = [...groupResourceFields(resources), ...extras.filter((group) => group.fields.length)];
  return combined
    .map((group) => {
      const meta = GROUP_META[group.id] || GROUP_META.other;
      return {
        ...group,
        tier: meta.tier,
        tagline: meta.tagline,
      };
    })
    .sort((a, b) => (GROUP_META[a.id]?.order ?? 999) - (GROUP_META[b.id]?.order ?? 999));
}

export function memoryGroupDefaultOpen(groupId: string) {
  return CORE_DEFAULT_OPEN.has(groupId);
}

export function formatMemoryFieldValue(key: string, value: unknown): string {
  if (value === undefined || value === null || value === "") return "未设置";
  if (typeof value === "boolean") return value ? "开启" : "关闭";
  const optionLabels = (FIELD_OPTION_LABELS as Record<string, Record<string, string> | undefined>)[key];
  const raw = String(value);
  if (optionLabels?.[raw]) {
    const label = optionLabels[raw];
    // Keep concise display in status chips / diffs while preserving recognition.
    return label.replace(/（[^）]*）/g, "").replace(/\s*\([^)]*\)\s*/g, "").trim() || label;
  }
  if (key === "blocks_to_swap") return `${raw} 块`;
  return raw;
}

export function memoryGroupSummary(id: string, draft: TrainingDraft): string {
  switch (id) {
    case "batch": {
      const batch = Number(draft.train_batch_size || 1);
      const accum = Number(draft.gradient_accumulation_steps || 1);
      const opt = String(draft.optimizer_type || "AdamW");
      return `batch ${batch}×${accum} · ${opt}`;
    }
    case "cache":
      return stageSummary("input", "cache", draft);
    case "preview":
      return `VAE ${formatMemoryFieldValue("sample_vae_decode", draft.sample_vae_decode || "tiled")}`;
    case "qwen": {
      const parts: string[] = [];
      const projections = String(draft.qwen_fused_projections || "off").toLowerCase();
      if (projections !== "off") parts.push("融合投影 " + projections.toUpperCase());
      if (normalizeBooleanConfigValue("qwen_segmented_training", draft.qwen_segmented_training)) {
        parts.push("分段训练");
      }
      return parts.length ? parts.join(" · ") : "默认关闭";
    }
    default:
      return resourceSummary(id, draft);
  }
}

export type MemoryPipelineNode = {
  id: string;
  key: string;
  groupId: string;
  role: string;
  label: string;
  value: string;
  detail: string;
  status: "active" | "muted" | "warning";
};

export function memoryPipelineNodes(draft: TrainingDraft, warnings: MemoryWarningItem[]): MemoryPipelineNode[] {
  const family = normalizeModelFamily(draft.model_family || "anima");
  const capability = modelFamilyCapability(family);
  const enabled = (key: string) => normalizeBooleanConfigValue(key, draft[key]);
  const warnKeys = new Set(warnings.map((item) => item.key));

  const compute = String(draft.base_compute || "bf16");
  const computeLower = compute.toLowerCase();
  const mixed = String(draft.mixed_precision || "bf16");
  const checkpoint = enabled("gradient_checkpointing");
  const selective = String(draft.selective_checkpoint || "off");
  const offload = enabled("cpu_offload_checkpointing")
    ? "CPU 卸载"
    : enabled("unsloth_offload_checkpointing")
      ? "Unsloth 卸载"
      : "";
  const autoSwap = enabled("auto_block_swap");
  const blocks = Number(draft.blocks_to_swap || 0);
  const transfer = String(draft.block_swap_transfer_dtype || "bf16");
  const compile = enabled("torch_compile");
  const compileUnsupported = capability?.ui_constraints?.torch_compile === false;
  const batch = Number(draft.train_batch_size || 1);
  const accum = Number(draft.gradient_accumulation_steps || 1);
  const optimizer = String(draft.optimizer_type || "AdamW");
  const pipeline = enabled("pipeline_parallel");

  const computeStatus: MemoryPipelineNode["status"] =
    warnKeys.has("base_compute") || warnKeys.has("mixed_precision")
      ? "warning"
      : computeLower !== "bf16"
        ? "active"
        : "muted";

  const activationValue = checkpoint
    ? offload
      ? `完整 + ${offload}`
      : "完整重算"
    : selective !== "off"
      ? formatMemoryFieldValue("selective_checkpoint", selective)
      : "未开启";
  const activationStatus: MemoryPipelineNode["status"] =
    warnKeys.has("gradient_checkpointing") ||
    warnKeys.has("selective_checkpoint") ||
    warnKeys.has("cpu_offload_checkpointing")
      ? "warning"
      : checkpoint || selective !== "off"
        ? "active"
        : "muted";

  const swapKey = autoSwap ? "auto_block_swap" : "blocks_to_swap";
  const swapValue = pipeline
    ? "PP 接管"
    : autoSwap
      ? `AUTO · ${String(draft.auto_block_swap_mode || "startup")}`
      : blocks > 0
        ? `手动 ${blocks} 块`
        : "全常驻";
  const swapDetail = pipeline
    ? `双卡流水线${family === "krea2_raw" && Number(draft.pipeline_parallel_blocks_to_swap || 0) > 0 ? ` · 阶段交换 ${draft.pipeline_parallel_blocks_to_swap} 块` : ""}`
    : autoSwap || blocks > 0
      ? `传输 ${formatMemoryFieldValue("block_swap_transfer_dtype", transfer)}`
      : "无 CPU↔GPU 搬运";
  const swapStatus: MemoryPipelineNode["status"] =
    warnKeys.has("blocks_to_swap") ||
    warnKeys.has("auto_block_swap") ||
    warnKeys.has("block_swap_transfer_dtype") ||
    warnKeys.has("pipeline_parallel")
      ? "warning"
      : autoSwap || blocks > 0 || pipeline
        ? "active"
        : "muted";

  const compileValue = compile ? "已开启" : compileUnsupported ? "该族不支持" : "关闭";
  const compileDetail = compile
    ? `范围 ${String(draft.compile_block_scope || "resident")}`
    : compileUnsupported
      ? `${capability?.display_name || family} 固定 Eager`
      : "Eager 执行";
  const compileStatus: MemoryPipelineNode["status"] =
    warnKeys.has("torch_compile") ? "warning" : compile ? "active" : "muted";

  return [
    {
      id: "compute",
      key: "base_compute",
      groupId: "compute",
      role: "1 · 底模权重",
      label: "底模量化与精度",
      value: formatMemoryFieldValue("base_compute", compute),
      detail: `训练精度 ${mixed.toUpperCase()}`,
      status: computeStatus,
    },
    {
      id: "activation",
      key: "gradient_checkpointing",
      groupId: "activation",
      role: "2 · 激活显存",
      label: "重算与卸载",
      value: activationValue,
      detail: checkpoint ? "优先压低前向激活峰值" : "保留前向激活，耗显存换速度",
      status: activationStatus,
    },
    {
      id: "residency",
      key: swapKey,
      groupId: "residency",
      role: "3 · 权重驻留",
      label: "块交换与传输",
      value: swapValue,
      detail: swapDetail,
      status: swapStatus,
    },
    {
      id: "compile",
      key: "torch_compile",
      groupId: "compile",
      role: "4 · 执行编译",
      label: "图编译加速",
      value: compileValue,
      detail: compileDetail,
      status: compileStatus,
    },
    {
      id: "batch",
      key: "train_batch_size",
      groupId: "batch",
      role: "5 · 批量与优化器",
      label: "有效批量",
      value: `${batch} × ${accum}`,
      detail: `${optimizer} · 有效批量 ${batch * accum}`,
      status: batch > 1 ? "active" : "muted",
    },
  ];
}

export type MemoryRelationHint = {
  parentKey: string;
  targetKey: string;
  targetLabel: string;
  relation: "requires" | "excludes" | "paired" | "caution";
  text: string;
};

/** Contextual cross-field coupling rules surfaced directly inside active groups & presets. */
export function memoryRelationHints(draft: TrainingDraft): Record<string, MemoryRelationHint[]> {
  const family = normalizeModelFamily(draft.model_family || "anima");
  const enabled = (key: string) => normalizeBooleanConfigValue(key, draft[key]);
  const compute = String(draft.base_compute || "bf16").toLowerCase();
  const transfer = String(draft.block_swap_transfer_dtype || "bf16").toLowerCase();
  const autoSwap = enabled("auto_block_swap");
  const swapCount = Number(draft.blocks_to_swap || 0);
  const swapActive = autoSwap || swapCount > 0;
  const jetfire = isJetfireBaseCompute(compute);
  const fp8 = isFp8BaseCompute(compute);
  const convrot = compute.includes("convrot");
  const pipeline = enabled("pipeline_parallel");

  const byGroup: Record<string, MemoryRelationHint[]> = {};
  const add = (groupId: string, hint: MemoryRelationHint) => {
    (byGroup[groupId] ||= []).push(hint);
  };

  if (jetfire) {
    add("compute", {
      parentKey: "base_compute",
      targetKey: "block_swap_transfer_dtype",
      targetLabel: FIELD_LABEL_ZH.block_swap_transfer_dtype,
      relation: "requires",
      text: "Block INT8（Jetfire）叠加块交换时须保持 BF16 原样搬运，避免与 INT8/FP8 传输二次压缩冲突。",
    });
    if (jetfireFusionDefault(draft.model_family, compute) && !enabled("jetfire_fused_nonlinear")) {
      add("compute", {
        parentKey: "base_compute",
        targetKey: "jetfire_fused_nonlinear",
        targetLabel: FIELD_LABEL_ZH.jetfire_fused_nonlinear,
        relation: "paired",
        text: "当前模型族支持 Jetfire 融合非线性，开启可省略中间 BF16 往返，进一步降峰值显存并提速。",
      });
    }
    if (enabled("dora_wd") || pipeline) {
      add("compute", {
        parentKey: "base_compute",
        targetKey: pipeline ? "pipeline_parallel" : "dora_wd",
        targetLabel: pipeline ? FIELD_LABEL_ZH.pipeline_parallel : FIELD_LABEL_ZH.dora_wd,
        relation: "excludes",
        text: "Block INT8 与流水线并行及 DoRA 互斥。",
      });
    }
  }

  if (fp8) {
    add("compute", {
      parentKey: "base_compute",
      targetKey: "torch_compile",
      targetLabel: FIELD_LABEL_ZH.torch_compile,
      relation: "excludes",
      text: "FP8 / MXFP8 要求 BF16 Eager 模式，须关闭 torch.compile、Triton 融合与流水线并行。",
    });
  }

  if (convrot) {
    add("compute", {
      parentKey: "base_compute",
      targetKey: "block_swap_transfer_dtype",
      targetLabel: FIELD_LABEL_ZH.block_swap_transfer_dtype,
      relation: "excludes",
      text: "ConvRot 与 INT8 传输互斥，即使块交换为 0 也应将传输精度保持 BF16。",
    });
  }

  if (swapActive) {
    add("residency", {
      parentKey: autoSwap ? "auto_block_swap" : "blocks_to_swap",
      targetKey: "cpu_offload_checkpointing",
      targetLabel: FIELD_LABEL_ZH.cpu_offload_checkpointing,
      relation: "excludes",
      text: "块交换与 CPU / Unsloth 激活卸载二选一，同时开启会触发预检拦截。",
    });
    if (transfer === "int8" && !jetfire && !fp8 && !convrot) {
      add("residency", {
        parentKey: "block_swap_transfer_dtype",
        targetKey: "block_swap_int8_restore_mode",
        targetLabel: FIELD_LABEL_ZH.block_swap_int8_restore_mode,
        relation: "paired",
        text: "INT8 压缩传输减半 PCIe 流量与主机内存，建议保持 fused 恢复模式；约带来轻微量化偏移。",
      });
    }
    if (family === "qwen_image_2_1") {
      add("residency", {
        parentKey: "blocks_to_swap",
        targetKey: "gradient_checkpointing",
        targetLabel: FIELD_LABEL_ZH.gradient_checkpointing,
        relation: "requires",
        text: "Qwen 2.1 开启块交换时必须同时开启完整梯度检查点。",
      });
    }
  } else if (enabled("cpu_offload_checkpointing") || enabled("unsloth_offload_checkpointing")) {
    add("activation", {
      parentKey: enabled("cpu_offload_checkpointing") ? "cpu_offload_checkpointing" : "unsloth_offload_checkpointing",
      targetKey: "blocks_to_swap",
      targetLabel: FIELD_LABEL_ZH.blocks_to_swap,
      relation: "excludes",
      text: "已启用激活卸载，普通块交换须保持 0 且关闭 AUTO。",
    });
  }

  if (enabled("gradient_checkpointing") && modelFamilyOptionSupported("selective_checkpoint", family, "every_other")) {
    add("activation", {
      parentKey: "gradient_checkpointing",
      targetKey: "selective_checkpoint",
      targetLabel: FIELD_LABEL_ZH.selective_checkpoint,
      relation: "excludes",
      text: "完整重算与选择性重算互斥：显存紧张用完整重算，显存充裕可关完整重算再试选择性重算。",
    });
  }

  if (enabled("torch_compile") && swapActive && family === "krea2_raw") {
    add("compile", {
      parentKey: "torch_compile",
      targetKey: "compile_block_scope",
      targetLabel: FIELD_LABEL_ZH.compile_block_scope,
      relation: "paired",
      text: "Krea-2 叠加块交换与编译时仅常驻块走编译图，建议保持 compile_block_scope=resident。",
    });
  }

  return byGroup;
}

const fullCheckpoint: TrainingDraft = {
  gradient_checkpointing: true,
  selective_checkpoint: "off",
  cpu_offload_checkpointing: false,
  unsloth_offload_checkpointing: false,
};

export type PresetUndo = {
  label: string;
  baseline: TrainingDraft;
  before: TrainingDraft;
  applied: TrainingDraft;
};

export type MemoryPresetDiff = {
  key: string;
  label: string;
  from: string;
  to: string;
};

export type MemoryPresetItem = {
  id: string;
  label: string;
  badge: string;
  vramLevel: "high" | "medium" | "low" | "quant";
  detail: string;
  values: TrainingDraft;
  applied: TrainingDraft;
  diffs: MemoryPresetDiff[];
  matched: boolean;
  reason?: string;
};

function buildPresetDiffs(draft: TrainingDraft, applied: TrainingDraft): MemoryPresetDiff[] {
  return Object.entries(applied).map(([key, nextValue]) => ({
    key,
    label: FIELD_LABEL_ZH[key] || key,
    from: formatMemoryFieldValue(key, draft[key]),
    to: formatMemoryFieldValue(key, nextValue),
  }));
}

// Imported files can carry audit-only options. Presets may only clear existing conflicts.
function quantizationResets(draft: TrainingDraft, family: string) {
  const resets: TrainingDraft = {};
  if (draft.precision_preference) resets.precision_preference = "bf16";
  if (normalizeBooleanConfigValue("full_fp16", draft.full_fp16)) resets.full_fp16 = false;
  if (normalizeBooleanConfigValue("adaptive_oom_retry_resume", draft.adaptive_oom_retry_resume)) {
    resets.adaptive_oom_retry_resume = false;
  }
  if (family === "qwen_image_2_1") {
    if (draft.qwen_fused_projections && draft.qwen_fused_projections !== "off") {
      resets.qwen_fused_projections = "off";
    }
    for (const key of ["qwen_saved_projection_blocks", "qwen_projection_budget_mib"]) {
      if (Number(draft[key]) > 0) resets[key] = 0;
    }
    for (const key of ["qwen_segmented_training", "qwen_nf4_compile_experiment"]) {
      if (normalizeBooleanConfigValue(key, draft[key])) resets[key] = false;
    }
  }
  return resets;
}

function offlineQuantizationIssue(draft: TrainingDraft) {
  if (draft.nf4_prequantized_path) return "请先清除独立的 nf4_prequantized_path，改用底模路径加载离线权重";
  const args = networkArgOptions(draft.network_args);
  if (!args) return "请先修正 network_args 的 JSON 格式";
  // The runtime merges network_args over top-level options before checking plain LoRA.
  const values = { ...draft, ...args };
  const nonPlain = resolveEffectiveTrainingMethod(values) !== "lora"
    || (values.network_module && values.network_module !== "networks.lora_anima")
    || (draft.lora_adapter_kind && draft.lora_adapter_kind !== "lora")
    || ["use_ip_adapter", "use_easycontrol", "use_byg", "dora_wd", "train_adaln", "train_llm_adapter"]
      .some((key) => parseBooleanNetworkArg(values[key]))
    || ["use_lokr", "use_loha", "use_glora", "use_vera"].some((key) => parseBooleanNetworkArg(args[key]))
    || (values.router_source && values.router_source !== "none")
    || Number(args.step_expert_k ?? draft.step_expert_K) > 1;
  if (nonPlain) return "离线量化训练仅支持普通 LoRA，请先检查适配器和路由设置";
}

export function memoryPresets(draft: TrainingDraft, method: string, maxSwap?: number): MemoryPresetItem[] {
  const family = normalizeModelFamily(draft.model_family || "anima");
  const suggested = ["moss_image", "qwen_image_2_1"].includes(family) ? 20 : 8;
  const blocks = Math.min(suggested, maxSwap ?? suggested);
  const pipeline = normalizeBooleanConfigValue("pipeline_parallel", draft.pipeline_parallel);
  const supportsJetfire = modelFamilyOptionSupported("base_compute", family, "w8a8_jetfire");
  const supportsFusedNonlinear = jetfireFusionDefault(draft.model_family, "w8a8_jetfire");
  const doraActive = normalizeBooleanConfigValue("dora_wd", draft.dora_wd);

  const resets = quantizationResets(draft, family);
  const quantizationDefaults = {
    ...resets,
    ...fullCheckpoint,
    mixed_precision: "bf16",
    block_swap_transfer_dtype: "bf16",
    adaptive_precision: "off",
    adaptive_oom_retry: false,
  };
  const offlineFormat = family === "anima" ? "混合 NF4" : family === "moss_image" ? "QTIP" : "QTIP / 混合 NF4";
  const jetfireValues: TrainingDraft = {
    ...quantizationDefaults,
    auto_block_swap: false,
    jetfire_mode: "bidirectional_int8",
    base_compute: "w8a8_jetfire",
    ...(supportsFusedNonlinear ? { jetfire_fused_nonlinear: true } : {}),
  };

  const offlineQuantValues = linkedTrainingPatch(draft, {
    ...quantizationDefaults,
    base_compute: "bf16",
    torch_compile: false,
    ...(pipeline ? { pipeline_parallel: false } : {}),
    ...(draft.adaptive_fp32_modules ? { adaptive_fp32_modules: "[]" } : {}),
  });

  const rawPresets: {
    id: string;
    label: string;
    badge: string;
    vramLevel: MemoryPresetItem["vramLevel"];
    detail: string;
    values: TrainingDraft;
    reason?: string;
  }[] = [
    {
      id: "full-checkpoint",
      label: "完整重算",
      badge: "先省激活",
      vramLevel: "medium",
      detail: "开启完整梯度检查点压低激活峰值，同时自动关闭互斥的选择性重算与两种激活卸载。",
      values: fullCheckpoint,
    },
    {
      id: "checkpoint-swap",
      label: "重算 + 块交换",
      badge: "中小显存主力",
      vramLevel: "low",
      detail: `完整重算叠加手动交换 ${blocks} 块，自动关闭 AUTO 与激活卸载，锁定 BF16 无损传输。`,
      values: {
        ...fullCheckpoint,
        auto_block_swap: false,
        blocks_to_swap: blocks,
        block_swap_transfer_dtype: "bf16",
      },
      reason: pipeline ? "流水线并行使用专属交换参数" : blocks <= 0 ? "模型没有可交换块" : undefined,
    },
    {
      id: "resident-first",
      label: "常驻优先",
      badge: "大显存提速",
      vramLevel: "high",
      detail: "关闭 AUTO 与普通块交换，全模型常驻 GPU 减少 PCIe 搬运等待，需要更多显存。",
      values: { auto_block_swap: false, blocks_to_swap: 0 },
    },
    {
      id: "jetfire-int8",
      label: "Block INT8（Jetfire）",
      badge: "运行期量化",
      vramLevel: "quant",
      detail: supportsFusedNonlinear
        ? "启用双向 INT8、融合非线性和完整重算，关闭 AUTO 和自适应精度，使用 BF16 传输。"
        : "启用双向 INT8 和完整重算，关闭 AUTO 和自适应精度，使用 BF16 传输。",
      values: jetfireValues,
      reason: !supportsJetfire
        ? "当前模型族未开放 Block INT8"
        : pipeline
          ? "Block INT8 与流水线并行互斥"
          : doraActive
            ? "Block INT8 与 DoRA 互斥"
            : undefined,
    },
    {
      id: "offline-quant-safe",
      label: "离线量化权重适配",
      badge: offlineFormat,
      vramLevel: "quant",
      detail: "选择离线权重后使用。切换到 BF16 计算和传输，开启完整重算，关闭编译和自动重试。",
      values: offlineQuantValues,
      reason: offlineQuantizationIssue(draft),
    },
  ];

  return rawPresets.map(({ id, label, badge, vramLevel, detail, values, reason }) => {
    const applied = Object.fromEntries(
      Object.entries(values).filter(([key, value]) => {
        const current = draft[key];
        const kind = typeof value === "boolean" ? "boolean" : typeof value === "number" ? "number" : "select";
        return !sameTrainingValue(current, value, kind);
      }),
    );
    // Evaluate dependent fields with the preset's switches, but let fixed values be corrected.
    const next = { ...draft, ...applied };
    for (const key of Object.keys(applied)) {
      const availability = fieldAvailability(key, { ...next, [key]: draft[key] }, method);
      if (key === "jetfire_fused_nonlinear" && applied[key] === false) continue;
      if (availability.code === "audit-only" && Object.hasOwn(resets, key)) continue;
      if (availability.code === "block-swap-disabled" && key === "block_swap_transfer_dtype"
        && applied[key] === "bf16") continue;
      if (!availability.enabled) reason ||= availability.reason || "当前配置不支持该组合";
    }
    const diffs = buildPresetDiffs(draft, applied);
    return {
      id,
      label,
      badge,
      vramLevel,
      detail,
      values,
      applied,
      diffs,
      matched: diffs.length === 0 && !reason,
      reason,
    };
  });
}

export function restorePreset(draft: TrainingDraft, undo: PresetUndo) {
  const next = { ...draft };
  for (const [key, value] of Object.entries(undo.applied)) {
    if (draft[key] !== value) continue;
    if (Object.hasOwn(undo.before, key)) next[key] = undo.before[key];
    else delete next[key];
  }
  return next;
}

export type MemoryWarningFix = {
  label: string;
  patch: TrainingDraft;
};

export type MemoryWarningItem = {
  key: string;
  message: string;
  fix?: MemoryWarningFix;
};

export function memoryWarningDetails(draft: TrainingDraft): MemoryWarningItem[] {
  const family = normalizeModelFamily(draft.model_family || "anima");
  const enabled = (key: string) => normalizeBooleanConfigValue(key, draft[key]);
  const compute = String(draft.base_compute || "bf16").toLowerCase();
  const transfer = String(draft.block_swap_transfer_dtype || "bf16").toLowerCase();
  const auto = enabled("auto_block_swap");
  const swap = auto || Number(draft.blocks_to_swap) > 0;
  const checkpoint = enabled("gradient_checkpointing");
  const cpuOffload = enabled("cpu_offload_checkpointing");
  const unslothOffload = enabled("unsloth_offload_checkpointing");
  const offload = cpuOffload || unslothOffload;
  const selective = (draft.selective_checkpoint || "off") !== "off";
  const jetfire = isJetfireBaseCompute(compute);
  const fp8 = isFp8BaseCompute(compute);
  const int8 = ["int8", "i8", "int8_linear"].includes(transfer);
  const warnings: MemoryWarningItem[] = [];

  if (
    (swap && (jetfire || fp8) && !["bf16", "bfloat16"].includes(transfer)) ||
    (int8 && (jetfire || compute.includes("convrot")))
  ) {
    warnings.push({
      key: "block_swap_transfer_dtype",
      message: "底模量化与传输压缩冲突，请改用 BF16 传输。",
      fix: { label: "改为 BF16 传输", patch: { block_swap_transfer_dtype: "bf16" } },
    });
  }
  if (selective && (checkpoint || offload)) {
    warnings.push({
      key: "selective_checkpoint",
      message: "选择性重算与完整重算、激活卸载互斥。",
      fix: { label: "关闭选择性重算", patch: { selective_checkpoint: "off" } },
    });
  }
  if (auto && !["bf16", "nf4"].includes(compute)) {
    warnings.push({
      key: "auto_block_swap",
      message: "AUTO 仅支持 BF16 或 NF4 底模，其他计算路径请使用手动交换。",
      fix: { label: "关闭 AUTO", patch: { auto_block_swap: false } },
    });
  }
  if (auto && transfer !== "bf16" && !warnings.some((item) => item.key === "block_swap_transfer_dtype")) {
    warnings.push({
      key: "block_swap_transfer_dtype",
      message: "AUTO 块交换要求 BF16 传输。",
      fix: { label: "改为 BF16 传输", patch: { block_swap_transfer_dtype: "bf16" } },
    });
  }
  if (swap && offload) {
    warnings.push({
      key: auto ? "auto_block_swap" : "blocks_to_swap",
      message: "块交换和激活卸载只能选一种，先关闭其中一项。",
      fix: {
        label: "关闭激活卸载（保留块交换）",
        patch: { cpu_offload_checkpointing: false, unsloth_offload_checkpointing: false },
      },
    });
  }
  if (cpuOffload && unslothOffload) {
    warnings.push({
      key: "cpu_offload_checkpointing",
      message: "标准 CPU 卸载和 Unsloth 卸载只能选一种。",
      fix: { label: "保留 Unsloth 卸载", patch: { cpu_offload_checkpointing: false } },
    });
  }
  if (!checkpoint && (family === "moss_image" || (family === "qwen_image_2_1" && swap) || offload)) {
    warnings.push({
      key: "gradient_checkpointing",
      message: "当前组合需要开启完整梯度检查点。",
      fix: {
        label: "开启完整重算",
        patch: { gradient_checkpointing: true, selective_checkpoint: "off" },
      },
    });
  }
  if (compute === "nf4" && family !== "krea2_raw") {
    warnings.push({
      key: "base_compute",
      message: "运行期 NF4 仅支持 Krea-2，请改用 BF16。",
      fix: { label: "改用 BF16 底模", patch: { base_compute: "bf16" } },
    });
  }
  if (enabled("pipeline_parallel") && (swap || compute !== "bf16")) {
    warnings.push({
      key: "pipeline_parallel",
      message: "流水线并行需关闭普通块交换和底模量化。",
      fix: {
        label: "关闭交换与底模量化",
        patch: { auto_block_swap: false, blocks_to_swap: 0, base_compute: "bf16" },
      },
    });
  }
  if (fp8 && enabled("torch_compile")) {
    warnings.push({
      key: "torch_compile",
      message: "FP8 / MXFP8 底模要求关闭 torch.compile。",
      fix: { label: "关闭 torch.compile", patch: { torch_compile: false } },
    });
  }
  return warnings;
}

/** Legacy tuple helper preserved for existing callers and tests. */
export function memoryWarnings(draft: TrainingDraft): [string, string][] {
  return memoryWarningDetails(draft).map(({ key, message }) => [key, message]);
}
