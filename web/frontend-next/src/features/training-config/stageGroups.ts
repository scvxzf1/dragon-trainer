import { CONFIG_FIELD_CATALOG, CONFIG_STAGE_META } from "./domain/config-field-catalog.js";
import { FIELD_OPTION_LABELS } from "./domain/labels-options.js";
import { resolveConfigAdapterKind } from "./domain/config-field-availability.js";
import { modelFamilyCapability, normalizeModelFamily } from "./domain/model-family.js";
import type { TrainingDraft, TrainingFieldSpec } from "./trainingForm";
import { groupResourceFields, resourceSummary } from "./resourceGroups";

const OVERRIDES: Record<string, string> = {
  caption_extension: "captions",
  output_dir: "output",
  save_every_n_steps: "output",
};

const TITLES: Record<string, string> = {
  models: "模型与编码器",
  dataset: "数据集配置",
  captions: "标注与遮罩",
  filters: "输入筛选",
  cache: "缓存策略",
  contract: "网络架构与变体",
  capacity: "容量与训练目标",
  "warm-start": "权重热启动",
  adapter: "变体专属参数",
  orthogonal: "正交与时间步扩展 (OrthoLoRA / T-LoRA)",
  routing: "MoE 与专家路由 (HydraLoRA)",
  reft: "表示微调扩展 (ReFT)",
  raw: "网络额外参数",
  identity: "任务与输出名称",
  volume: "训练量与批次",
};

const CLUSTER_ORDER_OVERRIDES: Record<string, string[]> = {
  input: ["models", "dataset", "captions", "cache", "filters", "preprocess", "other"],
  // Keep contract -> capacity -> adapter -> warm-start first (also guarded by unit tests).
  method: [
    "contract",
    "capacity",
    "adapter",
    "warm-start",
    "orthogonal",
    "routing",
    "fei",
    "reft",
    "chimera",
    "ip-adapter",
    "easycontrol",
    "soft-tokens",
    "raw",
    "spd-audit",
    "other",
  ],
  training: [
    "identity",
    "volume",
    "optimizer",
    "loss",
    "preview",
    "output",
    "regularization",
    "observability",
    "other",
  ],
};

/** Curated visual field order inside each cluster so compact pairs sit together and wide text fields sit cleanly at the top or bottom. */
const CLUSTER_FIELD_ORDER: Record<string, string[]> = {
  models: [
    "model_family",
    "qwen_image_2_1_task",
    "moss_te_quantization",
    "pretrained_model_name_or_path",
    "qwen3",
    "vae",
    "vocab_pack_path",
  ],
  captions: [
    "caption_extension",
    "caption_dropout_rate",
    "caption_tag_dropout_rate",
    "masked_loss",
    "use_shuffled_caption_variants",
  ],
  filters: ["drop_lowres_images", "min_pixels", "path_pattern"],
  preprocess: [
    "preprocess_memory_profile",
    "max_data_loader_n_workers",
    "qwen_text_encoder_cache_policy",
    "preprocess_vae_cache_batch_size",
    "preprocess_text_cache_batch_size",
    "preprocess_precision_preference",
    "dataloader_pin_memory",
    "persistent_data_loader_workers",
    "vae_chunk_size",
    "vae_disable_cache",
  ],
  contract: ["network_module", "lora_adapter_kind", "max_token_length"],
  capacity: ["network_dim", "network_alpha", "lora_target_preset", "network_train_unet_only", "train_adaln"],
  adapter: [
    "dora_wd",
    "lokr_factor",
    "lokr_full_factor",
    "lokr_decompose_w2",
    "lokr_use_einsum",
    "lokr_allow_legacy_dim",
    "lokr_factor_group_size",
    "lokr_project_chunk_bytes",
    "lokr_grouped_delta_backend",
    "lokr_grouped_delta_backward_backend",
    "vera_d_initial",
    "vera_projection_prng_key",
    "vera_save_projection",
  ],
  orthogonal: [
    "use_ortho",
    "use_timestep_mask",
    "min_rank",
    "alpha_rank_scale",
    "channel_scaling_alpha",
    "layer_start",
  ],
  routing: [
    "use_moe_style",
    "num_experts",
    "router_source",
    "route_per_layer",
    "balance_loss_weight",
    "network_router_lr_scale",
    "balance_loss_warmup_ratio",
    "router_targets",
    "sigma_feature_dim",
    "num_sigma_buckets",
    "specialize_experts_by_sigma_buckets",
    "per_bucket_balance_weight",
    "router_hidden_dim",
    "router_tau",
    "sigma_bucket_boundaries",
  ],
  volume: [
    "max_train_epochs",
    "max_train_steps",
    "train_batch_size",
    "gradient_accumulation_steps",
    "sample_ratio",
  ],
  optimizer: [
    "optimizer_type",
    "learning_rate",
    "lr_scheduler",
    "lr_warmup_steps",
    "max_grad_norm",
    "weight_decay",
    "optimizer_args",
  ],
  preview: [
    "sample_prompts",
    "sample_every_n_steps",
    "sample_every_n_epochs",
    "sample_at_first",
    "seed",
    "sample_sampler",
    "sample_vae_decode",
    "qwen_sample_swap_mode",
    "qwen_sample_blocks_to_swap",
  ],
  output: [
    "output_dir",
    "save_model_as",
    "save_precision",
    "save_every_n_epochs",
    "save_every_n_steps",
    "save_last_n_epochs",
    "save_last_n_steps",
    "checkpointing_epochs",
    "checkpointing_last_n_epochs",
  ],
  observability: [
    "log_with",
    "log_every_n_steps",
    "use_cmmd",
    "ip_diagnostics_epochs",
    "logging_dir",
  ],
};

function shortStem(pathValue: unknown): string {
  const raw = String(pathValue ?? "").trim();
  if (!raw) return "";
  const base = raw.split(/[\\/]/).pop() || raw;
  return base.replace(/\.(safetensors|ckpt|pt)$/i, "");
}

function isOn(value: unknown): boolean {
  return value === true || value === "true" || value === 1;
}

function formatLearningRate(value: unknown): string {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) return String(value ?? "未设置");
  return num < 0.001 ? num.toExponential(1).replace(/\.0e/, "e") : String(num);
}

function fieldOrderRank(clusterId: string, key: string): number {
  const custom = CLUSTER_FIELD_ORDER[clusterId];
  if (custom) {
    const idx = custom.indexOf(key);
    if (idx >= 0) return idx * 10;
  }
  return (CONFIG_FIELD_CATALOG[key]?.siblingOrder ?? 999) + 1000;
}

export function groupStageFields(stage: string, fields: TrainingFieldSpec[]) {
  if (stage === "resources") return groupResourceFields(fields);
  const declaredClusters = [
    ...(CONFIG_STAGE_META.find((item) => item.id === stage)?.clusters || []),
    ...(stage === "input" ? [{ id: "preprocess", label: "预处理与数据加载" }] : []),
  ];
  const order = CLUSTER_ORDER_OVERRIDES[stage];
  const clusters = order
    ? [...declaredClusters].sort((left, right) => {
        const leftIndex = order.indexOf(left.id);
        const rightIndex = order.indexOf(right.id);
        return (
          (leftIndex < 0 ? order.length : leftIndex) -
          (rightIndex < 0 ? order.length : rightIndex)
        );
      })
    : declaredClusters;
  const owner = (key: string) => {
    const id = OVERRIDES[key] || CONFIG_FIELD_CATALOG[key]?.cluster;
    return clusters.some((cluster) => cluster.id === id) ? id : "other";
  };
  return [...clusters, { id: "other", label: "其他配置与审计" }]
    .map(({ id, label }) => ({
      id,
      title: TITLES[id] || label,
      fields: fields
        .filter((field) => owner(field.key) === id)
        .sort((a, b) => fieldOrderRank(id, a.key) - fieldOrderRank(id, b.key)),
    }))
    .filter((group) => group.fields.length > 0);
}

export function stageSummary(stage: string, id: string, draft: TrainingDraft): string {
  if (stage === "resources" || id === "preprocess") return resourceSummary(id, draft);
  const family = normalizeModelFamily(draft.model_family || "anima");
  const adapterKind = resolveConfigAdapterKind(draft);
  switch (id) {
    case "models": {
      const capability = modelFamilyCapability(family);
      const familyLabel = FIELD_OPTION_LABELS.model_family?.[family] || String(draft.model_family || "Anima");
      const taskKey = capability?.training_task_key;
      const supportsTaskSummary = Boolean(taskKey && capability?.supported_tasks?.includes("edit"));
      const taskPart = supportsTaskSummary
        ? ` · ${String(draft[taskKey!] || "t2i").toLowerCase() === "edit" ? "Edit" : "T2I"}`
        : "";
      const modelStem = shortStem(draft.pretrained_model_name_or_path);
      return `${familyLabel}${taskPart}${modelStem ? ` · ${modelStem}` : ""}`;
    }
    case "dataset":
      return shortStem(draft.dataset_config) ? String(draft.dataset_config).split(/[\\/]/).pop()! : "未选择数据集";
    case "captions": {
      const parts = [String(draft.caption_extension || ".txt")];
      if (isOn(draft.masked_loss)) parts.push("遮罩损失");
      if (Number(draft.caption_dropout_rate) > 0) parts.push(`丢弃 ${draft.caption_dropout_rate}`);
      return parts.join(" · ");
    }
    case "filters": {
      const parts: string[] = [];
      if (String(draft.path_pattern ?? "").trim() && String(draft.path_pattern) !== "*") {
        parts.push(`匹配 ${draft.path_pattern}`);
      }
      if (isOn(draft.drop_lowres_images)) parts.push(`≥ ${draft.min_pixels || 0} px`);
      return parts.length ? parts.join(" · ") : "默认不过滤";
    }
    case "cache": {
      const parts = [
        `VAE缓存${isOn(draft.use_vae_cache) ? "开启" : "关闭"}`,
        `文本缓存${isOn(draft.use_text_cache) ? "开启" : "关闭"}`,
      ];
      if (isOn(draft.force_rebuild_preprocess_cache)) parts.push("强制重建");
      return parts.join(" · ");
    }
    case "contract": {
      const mod = String(draft.network_module || "networks.lora_anima");
      if (mod !== "networks.lora_anima") return FIELD_OPTION_LABELS.network_module?.[mod] || mod.split(".").pop() || mod;
      return FIELD_OPTION_LABELS.lora_adapter_kind?.[adapterKind] || `${adapterKind.toUpperCase()} 适配器`;
    }
    case "capacity": {
      if (isOn(draft.dim_from_weights) && String(draft.network_weights ?? "").trim()) {
        return "从热启动权重读取维度";
      }
      const parts = [`rank ${draft.network_dim ?? 16}`, `alpha ${draft.network_alpha ?? 16}`];
      const targetPreset = String(draft.lora_target_preset ?? "attn_mlp").trim().toLowerCase();
      if (targetPreset !== "attn_mlp") {
        const targetPresetLabel = {
          attn: "仅注意力",
          all: "注意力 + MLP/调制",
        }[targetPreset] || targetPreset;
        parts.push(`目标 ${targetPresetLabel}`);
      }
      if (isOn(draft.train_adaln)) parts.push("AdaLN");
      return parts.join(" · ");
    }
    case "adapter": {
      if (adapterKind === "lokr") return `LoKr · factor ${draft.lokr_factor ?? 8}`;
      if (adapterKind === "vera") return `VeRA · d=${draft.vera_d_initial ?? 0.1}`;
      return isOn(draft.dora_wd) ? "DoRA 已启用" : "DoRA 关闭";
    }
    case "orthogonal": {
      const active: string[] = [];
      if (isOn(draft.use_ortho)) active.push("OrthoLoRA");
      if (isOn(draft.use_timestep_mask)) active.push("T-LoRA");
      return active.length ? `已启用 ${active.join(" + ")}` : "未启用";
    }
    case "routing": {
      const moe = String(draft.use_moe_style ?? "false");
      if (["", "false", "none", "off", "0"].includes(moe.toLowerCase())) return "未启用 MoE";
      return `${moe} · ${draft.num_experts ?? 4} 专家 · ${draft.router_source ?? "sigma"}`;
    }
    case "reft":
      return isOn(draft.add_reft) ? `已启用 · dim ${draft.reft_dim ?? 32}` : "未启用";
    case "chimera":
      return isOn(draft.use_chimera_hydra) ? "已启用双池路由" : "未启用";
    case "warm-start": {
      const stem = shortStem(draft.network_weights);
      return stem ? `继续自 ${stem}` : "从零初始化";
    }
    case "raw": {
      const raw = String(draft.network_args ?? "").trim();
      if (!raw || raw === "[]") return "无额外参数";
      return "含自定义参数";
    }
    case "identity":
      return String(draft.output_name || "未命名输出");
    case "volume": {
      const epochs = Number(draft.max_train_epochs || 0);
      const steps = Number(draft.max_train_steps || 0);
      const batch = Number(draft.train_batch_size || 1);
      const accum = Number(draft.gradient_accumulation_steps || 1);
      const lengthPart = epochs > 0 ? `${epochs} 轮` : `${steps} 步`;
      const batchPart = accum > 1 ? `batch ${batch}×${accum}` : `batch ${batch}`;
      return `${lengthPart} · ${batchPart}`;
    }
    case "optimizer": {
      const opt = String(draft.optimizer_type || "AdamW");
      const lr = formatLearningRate(draft.learning_rate);
      const sched = String(draft.lr_scheduler || "");
      return [opt, `lr ${lr}`, sched].filter(Boolean).join(" · ");
    }
    case "loss": {
      const sampling = String(draft.timestep_sampling || "sigmoid");
      const scheme = String(draft.weighting_scheme || "none");
      return scheme && scheme !== "none" && scheme !== "uniform"
        ? `${sampling} · 加权 ${scheme}`
        : `${sampling} · 均匀加权`;
    }
    case "regularization": {
      const active =
        Number(draft.prior_preservation_weight || 0) > 0 ||
        isOn(draft.blank_prompt_preservation) ||
        String(draft.diff_output_preservation_trigger ?? "").trim() !== "" ||
        Number(draft.inverted_mask_prior_weight || 0) > 0;
      return active ? "已启用先验保护" : "未启用先验正则";
    }
    case "preview": {
      const steps = Number(draft.sample_every_n_steps || 0);
      const epochs = Number(draft.sample_every_n_epochs || 0);
      const parts: string[] = [];
      if (steps > 0) parts.push(`每 ${steps} 步`);
      if (epochs > 0) parts.push(`每 ${epochs} 轮`);
      if (isOn(draft.sample_at_first)) parts.push("首步采样");
      return parts.length ? parts.join(" · ") : "未开启采样预览";
    }
    case "output": {
      const fmt = String(draft.save_model_as || "safetensors");
      const prec = String(draft.save_precision || "bf16");
      const everyEpochs = Number(draft.save_every_n_epochs || 0);
      const everySteps = Number(draft.save_every_n_steps || 0);
      const cadence = everySteps > 0 ? `每 ${everySteps} 步` : everyEpochs > 0 ? `每 ${everyEpochs} 轮` : "";
      return [fmt, prec, cadence].filter(Boolean).join(" · ");
    }
    case "observability": {
      const logger = String(draft.log_with || "本地日志");
      const interval = Number(draft.log_every_n_steps || 0);
      const parts = [logger];
      if (interval > 0) parts.push(`每 ${interval} 步`);
      if (isOn(draft.use_cmmd)) parts.push("CMMD");
      return parts.join(" · ");
    }
    default:
      return "";
  }
}

export function stageGroupDefaultOpen(stage: string, id: string) {
  return (
    (
      {
        input: ["models", "dataset", "captions"],
        method: ["contract", "capacity", "adapter", "ip-adapter", "easycontrol", "soft-tokens"],
        training: ["identity", "volume", "optimizer"],
        resources: ["compute"],
      } as Record<string, string[]>
    )[stage]?.includes(id) || false
  );
}
