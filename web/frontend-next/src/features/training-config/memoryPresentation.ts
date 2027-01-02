import { CONFIG_FIELD_CATALOG } from "./domain/config-field-catalog.js";
import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { FIELD_LABEL_ZH, FIELD_OPTION_LABELS } from "./domain/labels-options.js";
import {
  isComposableInt8BaseCompute,
  isFp8BaseCompute,
  isJetfireBaseCompute,
  modelFamilyCapability,
  modelFamilyOptionSupported,
  modelFamilyPipelineCapability,
  normalizeModelFamily,
} from "./domain/model-family.js";
import { groupResourceFields, resourceSummary } from "./resourceGroups";
import { stageSummary } from "./stageGroups";
import type { MemoryWarningItem } from "./memoryWarnings";
import { jetfireFusionDefault, type TrainingDraft, type TrainingFieldSpec } from "./trainingForm";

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
  if (["qtip", "aqlora", "nf4", "2bit", "3bit", "4bit", "blockint8", "jetfire", "composable", "composableint8", "w8a16", "w8a8", "fp8", "mxfp8", "量化"].includes(term)) {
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
  const family = normalizeModelFamily(draft.model_family ?? "anima");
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
  const unknownFamily = !capability;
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
  const supportsStageSwap = modelFamilyPipelineCapability(family)?.supports_stage_block_swap === true;
  const swapDetail = pipeline
    ? `双卡流水线${supportsStageSwap && Number(draft.pipeline_parallel_blocks_to_swap || 0) > 0 ? ` · 阶段交换 ${draft.pipeline_parallel_blocks_to_swap} 块` : ""}`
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

  const compileValue = unknownFamily ? "能力未知" : compile ? "已开启" : compileUnsupported ? "该族不支持" : "关闭";
  const compileDetail = unknownFamily
    ? "未注册模型族，无法确认 torch.compile 支持"
    : compile
    ? `范围 ${String(draft.compile_block_scope || "resident")}`
    : compileUnsupported
      ? `${capability?.display_name || family} 固定 Eager`
      : "Eager 执行";
  const compileStatus: MemoryPipelineNode["status"] =
    warnKeys.has("torch_compile") || unknownFamily ? "warning" : compile ? "active" : "muted";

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
  const family = normalizeModelFamily(draft.model_family ?? "anima");
  const capability = modelFamilyCapability(family);
  const enabled = (key: string) => normalizeBooleanConfigValue(key, draft[key]);
  const compute = String(draft.base_compute || "bf16").toLowerCase();
  const transfer = String(draft.block_swap_transfer_dtype || "bf16").toLowerCase();
  const autoSwap = enabled("auto_block_swap");
  const swapCount = Number(draft.blocks_to_swap || 0);
  const swapActive = autoSwap || swapCount > 0;
  const jetfire = isJetfireBaseCompute(compute);
  const composableInt8 = isComposableInt8BaseCompute(compute);
  const fp8 = isFp8BaseCompute(compute);
  const convrot = compute.includes("convrot");
  const pipeline = enabled("pipeline_parallel");
  const compileUsesResidentBlocksOnly = capability?.ui_constraints?.torch_compile === true
    && capability?.ui_constraints?.compile_dynamic_seq === false
    && capability?.ui_constraints?.compile_seq_bands === false;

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
    if (jetfireFusionDefault(draft) && !enabled("jetfire_fused_nonlinear")) {
      add("compute", {
        parentKey: "base_compute",
        targetKey: "jetfire_fused_nonlinear",
        targetLabel: FIELD_LABEL_ZH.jetfire_fused_nonlinear,
        relation: "paired",
        text: "Jetfire 可将归一化或激活直接量化为 INT8，实际收益取决于模型和融合配置。",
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

  if (composableInt8) {
    add("compute", {
      parentKey: "base_compute",
      targetKey: "blocks_to_swap",
      targetLabel: FIELD_LABEL_ZH.blocks_to_swap,
      relation: "excludes",
      text: "Composable INT8 要求常驻块 Eager 模式，须关闭块交换、torch.compile、DoRA 与流水线并行。",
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
    if (capability?.name === "qwen_image_2_1") {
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

  if (enabled("torch_compile") && swapActive && compileUsesResidentBlocksOnly) {
    add("compile", {
      parentKey: "torch_compile",
      targetKey: "compile_block_scope",
      targetLabel: FIELD_LABEL_ZH.compile_block_scope,
      relation: "paired",
      text: `${capability?.display_name || family} 叠加块交换与编译时仅常驻块走编译图，建议保持 compile_block_scope=resident。`,
    });
  }

  return byGroup;
}
