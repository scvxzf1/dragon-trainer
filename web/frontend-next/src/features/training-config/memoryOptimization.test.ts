import { expect, it } from "vitest";
import { fieldsForConfig, filterTrainingFields } from "./fieldCatalog";
import {
  isMemoryField,
  memoryFieldSearch,
  memoryGroups,
  memoryPipelineNodes,
  memoryPresets,
  memoryRelationHints,
  memoryWarningDetails,
  memoryWarnings,
  restorePreset,
} from "./memoryOptimization";
import { draftFromMerged, type TrainingDraft } from "./trainingForm";

it.each(["anima", "moss_image", "krea2_raw", "qwen_image_2_1", "z_image"])(
  "builds a bounded manual swap preset for %s and respects fixed switches",
  (model_family) => {
    const source = { model_family, blocks_to_swap: 0, selective_checkpoint: "off", gradient_checkpointing: true };
    const draft = draftFromMerged(source, fieldsForConfig(source));
    const preset = memoryPresets(draft, "lora", 5)[1];
    expect(preset.reason).toBeUndefined();
    expect(preset.applied.blocks_to_swap).toBe(5);
    expect(preset.applied).not.toHaveProperty("gradient_checkpointing");
    expect(preset.diffs.some((item) => item.key === "blocks_to_swap" && item.to === "5 块")).toBe(true);
    expect(memoryPresets({ ...draft, pipeline_parallel: true }, "lora")[1].reason).toBeTruthy();
    expect(memoryPresets(draft, "lora", 0)[1].reason).toBeTruthy();
  },
);

it("switches AUTO off before checking manual swap and preserves later edits on undo", () => {
  const before: TrainingDraft = { model_family: "anima", auto_block_swap: true, gradient_checkpointing: false };
  const { label, applied, reason } = memoryPresets(before, "lora")[1];
  expect(reason).toBeUndefined();
  expect(applied).toMatchObject({ auto_block_swap: false, blocks_to_swap: 8 });
  const undo = { label, applied, before, baseline: before };
  expect(restorePreset({ ...before, ...applied }, undo)).toEqual(before);
  const manual = { blocks_to_swap: 4, train_batch_size: 2 };
  expect(restorePreset({ ...before, ...applied, ...manual }, undo)).toEqual({ ...before, ...manual });
});

it("offers Jetfire and offline-quant presets with accurate family-specific diffs", () => {
  const animaDraft = draftFromMerged(
    { model_family: "anima", base_compute: "bf16", mixed_precision: "bf16", gradient_checkpointing: true },
    fieldsForConfig({ model_family: "anima" }),
  );
  const jetfireAnima = memoryPresets(animaDraft, "lora").find((item) => item.id === "jetfire-int8")!;
  expect(jetfireAnima.reason).toBeUndefined();
  expect(jetfireAnima.applied).toMatchObject({ base_compute: "w8a8_jetfire", jetfire_fused_nonlinear: true });

  const qwenDraft = draftFromMerged(
    {
      model_family: "qwen_image_2_1",
      base_compute: "w8a8_jetfire",
      torch_compile: true,
      qwen_fused_projections: true,
    },
    fieldsForConfig({ model_family: "qwen_image_2_1" }),
  );
  const jetfireQwen = memoryPresets(qwenDraft, "lora").find((item) => item.id === "jetfire-int8")!;
  expect(jetfireQwen.values).not.toHaveProperty("jetfire_fused_nonlinear");
  const offlineQwen = memoryPresets(qwenDraft, "lora").find((item) => item.id === "offline-quant-safe")!;
  expect(offlineQwen.applied).toMatchObject({
    base_compute: "bf16",
    torch_compile: false,
    qwen_fused_projections: false,
  });
});

it("groups each filtered parameter once with core vs extended tiers", () => {
  const fields = fieldsForConfig({}).filter(isMemoryField);
  const groups = memoryGroups(fields);
  const keys = groups.flatMap((group) => group.fields.map(({ key }) => key));
  expect(new Set(keys).size).toBe(fields.length);
  expect(keys).toEqual(expect.arrayContaining(["base_compute", "preprocess_memory_profile", "sample_vae_decode", "use_vae_cache"]));
  expect(keys).not.toContain("sample_prompts");
  expect(groups.filter((g) => g.tier === "core").map((g) => g.id)).toEqual([
    "compute",
    "activation",
    "residency",
    "compile",
    "batch",
  ]);
  const found = filterTrainingFields(fields, {}, {}, memoryFieldSearch("3-bit"), "all", "lora");
  expect(memoryGroups(found)[0].fields.map(({ key }) => key)).toEqual(["base_compute"]);
});

it("flags compression conflicts with one-click fixes and builds linked pipeline nodes", () => {
  const draft: TrainingDraft = {
    model_family: "anima",
    base_compute: "blockint8",
    block_swap_transfer_dtype: "int8",
    blocks_to_swap: 0,
    gradient_checkpointing: true,
  };
  expect(memoryWarnings({ ...draft, auto_block_swap: true, block_swap_transfer_dtype: "bf16" })[0][0]).toBe("auto_block_swap");
  expect(memoryWarnings(draft)[0][0]).toBe("block_swap_transfer_dtype");
  expect(memoryWarnings({ ...draft, block_swap_transfer_dtype: "bf16", auto_block_swap: "false" })).toEqual([]);
  expect(memoryWarnings({ blocks_to_swap: 1, cpu_offload_checkpointing: true, gradient_checkpointing: true })[0][0]).toBe("blocks_to_swap");

  const details = memoryWarningDetails(draft);
  expect(details[0].fix?.patch).toEqual({ block_swap_transfer_dtype: "bf16" });

  const nodes = memoryPipelineNodes(draft, details);
  expect(nodes.find((node) => node.id === "residency")?.status).toBe("warning");
  expect(nodes.find((node) => node.id === "activation")?.value).toBe("完整重算");

  const hints = memoryRelationHints({ ...draft, block_swap_transfer_dtype: "bf16", blocks_to_swap: 8 });
  expect(hints.compute?.some((hint) => hint.targetKey === "block_swap_transfer_dtype")).toBe(true);
  expect(hints.residency?.some((hint) => hint.targetKey === "cpu_offload_checkpointing")).toBe(true);
});
