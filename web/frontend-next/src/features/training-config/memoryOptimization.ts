import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { FIELD_LABEL_ZH } from "./domain/labels-options.js";
import {
  modelFamilyCapability,
  modelFamilyOptionSupported,
  normalizeModelFamily,
} from "./domain/model-family.js";
import { networkArgOptions, parseBooleanNetworkArg } from "./domain/network-args.js";
import { fieldAvailability, resolveEffectiveTrainingMethod } from "./fieldCatalog";
import { formatMemoryFieldValue } from "./memoryPresentation";
import { jetfireFusionDefault, linkedTrainingPatch, sameTrainingValue, type TrainingDraft } from "./trainingForm";

export {
  formatMemoryFieldValue,
  isMemoryField,
  memoryFieldSearch,
  memoryGroupDefaultOpen,
  memoryGroups,
  memoryGroupSummary,
  memoryPipelineNodes,
  memoryRelationHints,
  type MemoryGroupId,
  type MemoryGroupSpec,
  type MemoryPipelineNode,
  type MemoryRelationHint,
} from "./memoryPresentation";
export {
  memoryWarningDetails,
  memoryWarnings,
  type MemoryWarningFix,
  type MemoryWarningItem,
} from "./memoryWarnings";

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
  // These fields are Qwen-only controls. The capability catalog has no
  // generic projection-reset contract, so keep this runtime-specific cleanup.
  if (modelFamilyCapability(family)?.name === "qwen_image_2_1") {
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
  const family = normalizeModelFamily(draft.model_family ?? "anima");
  const capability = modelFamilyCapability(family);
  // Keep the existing 20/8 experience default, while using catalog capacity
  // so a future large family follows the large-model recommendation safely.
  const suggested = Number(capability?.max_blocks_to_swap) >= 30 ? 20 : 8;
  const blocks = Math.min(suggested, maxSwap ?? suggested);
  const pipeline = normalizeBooleanConfigValue("pipeline_parallel", draft.pipeline_parallel);
  const supportsJetfire = modelFamilyOptionSupported("base_compute", family, "w8a8_jetfire");
  const enableFusedNonlinear = jetfireFusionDefault({ ...draft, base_compute: "w8a8_jetfire" });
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
  // Offline format names describe family-specific weight artifacts and are not
  // represented by a generic capability field yet.
  const offlineFormat = capability?.name === "anima"
    ? "混合 NF4"
    : capability?.name === "moss_image"
      ? "QTIP"
      : "QTIP / 混合 NF4";
  const jetfireValues: TrainingDraft = {
    ...quantizationDefaults,
    auto_block_swap: false,
    jetfire_mode: "bidirectional_int8",
    base_compute: "w8a8_jetfire",
    ...(enableFusedNonlinear ? { jetfire_fused_nonlinear: true } : {}),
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
      detail: enableFusedNonlinear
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
