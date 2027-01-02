import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import {
  isComposableInt8BaseCompute,
  isFp8BaseCompute,
  isJetfireBaseCompute,
  modelFamilyCapability,
  normalizeModelFamily,
} from "./domain/model-family.js";
import type { TrainingDraft } from "./trainingForm";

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
  const family = normalizeModelFamily(draft.model_family ?? "anima");
  const capability = modelFamilyCapability(family);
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
  const composableInt8 = isComposableInt8BaseCompute(compute);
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
  // The Qwen swap requirement and MOSS baseline requirement are runtime
  // contracts that the current capability schema does not encode.
  if (!checkpoint && (capability?.name === "moss_image"
    || (capability?.name === "qwen_image_2_1" && swap)
    || offload)) {
    warnings.push({
      key: "gradient_checkpointing",
      message: "当前组合需要开启完整梯度检查点。",
      fix: {
        label: "开启完整重算",
        patch: { gradient_checkpointing: true, selective_checkpoint: "off" },
      },
    });
  }
  const runtimeBaseCompute = capability?.ui_constraints?.runtime_base_compute;
  // An unknown family has no runtime compute contract, so NF4 fails closed.
  const nf4Supported = Array.isArray(runtimeBaseCompute) && runtimeBaseCompute.includes("nf4");
  if (compute === "nf4" && !nf4Supported) {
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
  if (composableInt8 && swap) {
    warnings.push({
      key: auto ? "auto_block_swap" : "blocks_to_swap",
      message: "Composable INT8 要求全部主干块常驻显存，须关闭块交换。",
      fix: { label: "关闭块交换", patch: { auto_block_swap: false, blocks_to_swap: 0 } },
    });
  }
  if (composableInt8 && enabled("torch_compile")) {
    warnings.push({
      key: "torch_compile",
      message: "Composable INT8 底模要求关闭 torch.compile。",
      fix: { label: "关闭 torch.compile", patch: { torch_compile: false } },
    });
  }
  return warnings;
}

/** Legacy tuple helper preserved for existing callers and tests. */
export function memoryWarnings(draft: TrainingDraft): [string, string][] {
  return memoryWarningDetails(draft).map(({ key, message }) => [key, message]);
}
