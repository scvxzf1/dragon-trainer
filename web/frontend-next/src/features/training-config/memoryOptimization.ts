import { CONFIG_FIELD_CATALOG } from "./domain/config-field-catalog.js";
import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { isFp8BaseCompute, isJetfireBaseCompute, normalizeModelFamily } from "./domain/model-family.js";
import { fieldAvailability } from "./fieldCatalog";
import { groupResourceFields } from "./resourceGroups";
import type { TrainingDraft, TrainingFieldSpec } from "./trainingForm";

const extraGroups = [
  { id: "batch", title: "批量与优化器", keys: ["train_batch_size", "gradient_accumulation_steps", "optimizer_type", "optimizer_args"] },
  { id: "preprocess", title: "预处理与数据加载", keys: ["moss_te_quantization", "max_token_length"] },
  { id: "cache", title: "缓存策略", keys: [] },
  { id: "preview", title: "预览与解码", keys: ["qwen_sample_swap_mode", "qwen_sample_blocks_to_swap", "sample_vae_decode"] },
  { id: "qwen", title: "Qwen 投影与分段训练", keys: ["qwen_fused_projections", "qwen_saved_projection_blocks", "qwen_projection_budget_mib", "qwen_segmented_training"] },
];

function extraGroup({ key }: TrainingFieldSpec) {
  return extraGroups.find(({ id, keys }) => keys.includes(key) || (["preprocess", "cache"].includes(id) && CONFIG_FIELD_CATALOG[key]?.cluster === id));
}

export function isMemoryField(field: TrainingFieldSpec) {
  return field.group === "resources" || Boolean(extraGroup(field));
}

export function memoryFieldSearch(search: string) {
  const term = search.trim().toLowerCase().replace(/[\s_-]/g, "");
  if (["qtip", "aqlora", "nf4", "2bit", "3bit", "4bit", "blockint8", "jetfire", "w8a16", "w8a8", "量化"].includes(term)) return "base_compute";
  if (["块交换精度", "交换精度"].includes(term)) return "block_swap_transfer_dtype";
  return search;
}

export function memoryGroups(fields: TrainingFieldSpec[]) {
  const resources = fields.filter((field) => field.group === "resources");
  const extras = extraGroups.map((group) => ({
    ...group,
    fields: fields.filter((field) => field.group !== "resources" && extraGroup(field) === group),
  }));
  return [...groupResourceFields(resources), ...extras.filter((group) => group.fields.length)];
}

const fullCheckpoint = {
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

export function memoryPresets(draft: TrainingDraft, method: string, maxSwap?: number) {
  const family = normalizeModelFamily(draft.model_family || "anima");
  const suggested = ["moss_image", "qwen_image_2_1"].includes(family) ? 20 : 8;
  const blocks = Math.min(suggested, maxSwap ?? suggested);
  const pipeline = normalizeBooleanConfigValue("pipeline_parallel", draft.pipeline_parallel);
  const presets: { label: string; detail: string; values: TrainingDraft; reason?: string }[] = [
    {
      label: "完整重算",
      detail: "用反向重算节省激活显存，关闭选择性重算和两种激活卸载。",
      values: fullCheckpoint,
    },
    {
      label: "重算 + 块交换",
      detail: `开启完整重算，关闭激活卸载与 AUTO，手动交换 ${blocks} 块，使用 BF16 传输。`,
      values: { ...fullCheckpoint, auto_block_swap: false, blocks_to_swap: blocks, block_swap_transfer_dtype: "bf16" },
      reason: pipeline ? "流水线并行使用专属交换参数" : blocks <= 0 ? "模型没有可交换块" : undefined,
    },
    {
      label: "常驻优先",
      detail: "关闭 AUTO 和普通块交换，减少传输等待，需要更多显存。",
      values: { auto_block_swap: false, blocks_to_swap: 0 },
    },
  ];
  return presets.map(({ label, detail, values, reason }) => {
    const applied = Object.fromEntries(Object.entries(values).filter(([key, value]) => draft[key] !== value));
    // Evaluate dependent fields with the preset's switches, but let fixed values be corrected.
    const next = { ...draft, ...applied };
    for (const key of Object.keys(applied)) {
      const availability = fieldAvailability(key, { ...next, [key]: draft[key] }, method);
      if (!availability.enabled) reason ||= availability.reason || "当前配置不支持该组合";
    }
    return { label, detail, applied, reason };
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

export function memoryWarnings(draft: TrainingDraft) {
  const family = normalizeModelFamily(draft.model_family || "anima");
  const enabled = (key: string) => normalizeBooleanConfigValue(key, draft[key]);
  const compute = String(draft.base_compute || "bf16").toLowerCase();
  const transfer = String(draft.block_swap_transfer_dtype || "bf16").toLowerCase();
  const auto = enabled("auto_block_swap");
  const swap = auto || Number(draft.blocks_to_swap) > 0;
  const checkpoint = enabled("gradient_checkpointing");
  const offload = enabled("cpu_offload_checkpointing") || enabled("unsloth_offload_checkpointing");
  const selective = (draft.selective_checkpoint || "off") !== "off";
  const jetfire = isJetfireBaseCompute(compute);
  const int8 = ["int8", "i8", "int8_linear"].includes(transfer);
  const warnings: [string, string][] = [];
  if ((swap && (jetfire || isFp8BaseCompute(compute)) && !["bf16", "bfloat16"].includes(transfer)) ||
      (int8 && (jetfire || compute.includes("convrot")))) {
    warnings.push(["block_swap_transfer_dtype", "底模量化与传输压缩冲突，请改用 BF16 传输。"]);
  }
  if (selective && (checkpoint || offload)) warnings.push(["selective_checkpoint", "选择性重算与完整重算、激活卸载互斥。"]);
  if (auto && !["bf16", "nf4"].includes(compute)) {
    warnings.push(["auto_block_swap", "AUTO 仅支持 BF16 或 NF4 底模，其他计算路径请使用手动交换。"]);
  }
  if (auto && transfer !== "bf16" && !warnings.some(([key]) => key === "block_swap_transfer_dtype")) {
    warnings.push(["block_swap_transfer_dtype", "AUTO 块交换要求 BF16 传输。"]);
  }
  if (swap && offload) warnings.push([auto ? "auto_block_swap" : "blocks_to_swap", "块交换和激活卸载只能选一种，先关闭其中一项。"]);
  if (enabled("cpu_offload_checkpointing") && enabled("unsloth_offload_checkpointing")) {
    warnings.push(["cpu_offload_checkpointing", "标准 CPU 卸载和 Unsloth 卸载只能选一种。"]);
  }
  if (!checkpoint && (family === "moss_image" || (family === "qwen_image_2_1" && swap) || offload)) {
    warnings.push(["gradient_checkpointing", "当前组合需要开启完整梯度检查点。"]);
  }
  if (compute === "nf4" && family !== "krea2_raw") warnings.push(["base_compute", "运行期 NF4 仅支持 Krea-2，请改用 BF16。"]);
  if (enabled("pipeline_parallel") && (swap || compute !== "bf16")) {
    warnings.push(["pipeline_parallel", "流水线并行需关闭普通块交换和底模量化。"]);
  }
  return warnings;
}
