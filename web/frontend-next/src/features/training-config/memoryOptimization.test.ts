import { expect, it } from "vitest";
import { fieldsForConfig, filterTrainingFields } from "./fieldCatalog";
import { isMemoryField, memoryFieldSearch, memoryGroups, memoryPresets, memoryWarnings, restorePreset } from "./memoryOptimization";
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

it("groups each filtered parameter once, including cache and preview options", () => {
  const fields = fieldsForConfig({}).filter(isMemoryField);
  const keys = memoryGroups(fields).flatMap((group) => group.fields.map(({ key }) => key));
  expect(new Set(keys).size).toBe(fields.length);
  expect(keys).toEqual(expect.arrayContaining(["base_compute", "preprocess_memory_profile", "sample_vae_decode", "use_vae_cache"]));
  expect(keys).not.toContain("sample_prompts");
  const found = filterTrainingFields(fields, {}, {}, memoryFieldSearch("3-bit"), "all", "lora");
  expect(memoryGroups(found)[0].fields.map(({ key }) => key)).toEqual(["base_compute"]);
});

it("flags compression conflicts even with zero manual swap and recognizes boolean literals", () => {
  const draft = { base_compute: "blockint8", block_swap_transfer_dtype: "int8", blocks_to_swap: 0 };
  expect(memoryWarnings({ ...draft, auto_block_swap: true, block_swap_transfer_dtype: "bf16" })[0][0]).toBe("auto_block_swap");
  expect(memoryWarnings(draft)[0][0]).toBe("block_swap_transfer_dtype");
  expect(memoryWarnings({ ...draft, block_swap_transfer_dtype: "bf16", auto_block_swap: "false" })).toEqual([]);
  expect(memoryWarnings({ blocks_to_swap: 1, cpu_offload_checkpointing: true, gradient_checkpointing: true })[0][0]).toBe("blocks_to_swap");
});
