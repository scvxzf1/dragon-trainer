import { describe, expect, it } from "vitest";
import { availableFieldOptions, fieldAvailability, fieldsForConfig } from "../fieldCatalog";
import { modelFamilyOptionSupported } from "../domain/model-family.js";
import { draftFromMerged, trainingPatchValues } from "../trainingForm";

const field = (key: string) => {
  const spec = fieldsForConfig({}).find((candidate) => candidate.key === key);
  if (!spec) throw new Error(`Missing training field: ${key}`);
  return spec;
};

describe("Jetfire family constraints", () => {
  it.each(["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])("offers the canonical Jetfire option for %s", (family) => {
    const baseCompute = field("base_compute");
    expect(availableFieldOptions(baseCompute, family)).toContain("w8a8_jetfire");
    expect(availableFieldOptions(baseCompute, family)).not.toContain("jetfire");
    expect(baseCompute.optionLabels?.w8a8_jetfire).toMatch(/Block INT8.*Jetfire.*CUDA.*Triton/);
  });

  it.each(["blockint8", "block_int8", "jetfire"])("maps %s to the canonical Block INT8 option", (alias) => {
    const baseline = draftFromMerged({});
    const imported = draftFromMerged({ base_compute: alias });
    expect(baseline.base_compute).toBe("bf16");
    expect(imported.base_compute).toBe("w8a8_jetfire");
    expect(trainingPatchValues(imported, baseline)).toEqual({ base_compute: "w8a8_jetfire" });
  });

  it.each(["z_image", "qwen_image_2_1", "moss_image"])("offers %s only the shared compute paths", (family) => {
    expect(availableFieldOptions(field("base_compute"), family)).toEqual(["bf16", "w8a8_jetfire", "w8a8_fp8", "w8a8_mxfp8"]);
  });

  it("does not offer Jetfire without a registered model-family capability", () => {
    expect(availableFieldOptions(field("base_compute"), "future_family")).not.toContain("w8a8_jetfire");
    expect(fieldAvailability("jetfire_mode", { model_family: "future_family", base_compute: "w8a8_jetfire" }, "lora"))
      .toMatchObject({ enabled: false, code: "jetfire-model-family" });
  });
});

describe("FP8 frozen-base training", () => {
  const recipes = ["w8a8_fp8", "w8a8_mxfp8"];

  it.each(["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])("offers both labeled recipes on %s", (family) => {
    const compute = field("base_compute");
    const choices = availableFieldOptions(compute, family);
    expect(choices).toEqual(expect.arrayContaining(recipes));
    expect(choices).not.toContain("fp8");
    expect(choices).not.toContain("mxfp8");
    expect(compute.optionLabels?.w8a8_fp8).toContain("RowWise");
    expect(compute.optionLabels?.w8a8_mxfp8).toContain("Blackwell");
  });

  it.each(recipes)("saves %s by canonical name and requires explicit family support", (base_compute) => {
    expect(availableFieldOptions(field("base_compute"), "future_family")).not.toContain(base_compute);
    const baseline = draftFromMerged({ base_compute: "bf16", torch_compile: true });
    const changes = { base_compute, torch_compile: false };
    expect(trainingPatchValues({ ...baseline, ...changes }, baseline)).toEqual(changes);
  });

  it.each([...recipes, "fp8", "mxfp8"])("locks valid %s values and allows correcting imported conflicts", (base_compute) => {
    const values = { model_family: "moss_image", base_compute, blocks_to_swap: 2 };
    const cases = [
      ["mixed_precision", "bf16", "fp16"], ["mixed_precision", "bf16", "no"],
      ["precision_preference", "bf16", "fp32"],
      ["torch_compile", false, true], ["pipeline_parallel", false, "true"],
      ["dit_triton_fusion", "off", "auto"], ["moss_triton_fusion", "off", "all"],
      ["block_swap_transfer_dtype", "bf16", "int8"], ["block_swap_transfer_dtype", "bf16", "fp8_e4m3"],
      ["nf4_dir1", false, true],
    ] as const;
    for (const [key, valid, invalid] of cases) {
      const conflict = Object.freeze({ ...values, [key]: invalid });
      expect(fieldAvailability(key, conflict, "lora"), key).toMatchObject({ enabled: true, reason: expect.stringContaining("FP8") });
      expect(fieldAvailability(key, { ...values, [key]: valid }, "lora"), key).toMatchObject({
        enabled: false, code: `fp8-${key.replaceAll("_", "-")}`, reason: expect.stringContaining("FP8"),
      });
      if (typeof valid === "string") expect(availableFieldOptions(field(key), "moss_image", conflict)).toEqual([valid]);
    }
    expect(fieldAvailability("base_compute", values, "lora").enabled).toBe(true);
    const imported = { ...values, full_fp16: true, train_base: true, nf4_prequantized_path: "nf4.safetensors" };
    expect(fieldAvailability("base_compute", imported, "lora")).toMatchObject({
      enabled: true, code: "fp8-config-conflict", reason: expect.stringMatching(/full_fp16.*train_base.*nf4_prequantized_path/),
    });
    expect(fieldAvailability("full_fp16", imported, "lora").code).toBe("audit-only");
    const network_args = JSON.stringify(["use_dora=true", "train_base=1", "unfrozen=false"]);
    expect(fieldAvailability("base_compute", { ...values, network_args }, "lora").reason)
      .toContain("network_args.use_dora、network_args.train_base");
  });

  it.each(recipes)("keeps %s swap restrictions conditional and leaves BF16 unchanged", (base_compute) => {
    const values = { model_family: "anima", base_compute, blocks_to_swap: 0 };
    expect(fieldAvailability("block_swap_transfer_dtype", values, "lora").code).toBe("block-swap-disabled");
    expect(availableFieldOptions(field("block_swap_transfer_dtype"), "anima", values)).toContain("int8");
    expect(fieldAvailability("moss_triton_fusion", values, "lora").visible).toBe(false);
    expect(fieldAvailability("dora_wd", values, "lora").enabled).toBe(false);
    expect(fieldAvailability("dora_wd", { ...values, dora_wd: true }, "lora").enabled).toBe(true);
    expect(fieldAvailability("torch_compile", { ...values, base_compute: "bf16" }, "lora").enabled).toBe(true);
  });
});

describe("legacy Krea-2 field constraints", () => {
  it("keeps the Krea-2 attention and selective-checkpoint choices", () => {
    expect(availableFieldOptions(field("attn_mode"), "krea2_raw")).toEqual([
      "torch",
      "flash",
      "sdpa",
    ]);
    expect(availableFieldOptions(field("selective_checkpoint"), "krea2")).toEqual([
      "off",
      "every_other",
    ]);
  });

  it("filters Krea-2 compile and V100 diagnostic options without affecting other families", () => {
    expect(availableFieldOptions(field("compile_inductor_mode"), "krea2_raw")).toEqual([
      "default",
    ]);
    expect(availableFieldOptions(field("v100_flash_stability"), "krea2_raw")).toEqual([
      "off",
    ]);
    expect(availableFieldOptions(field("compile_inductor_mode"), "anima")).toEqual(
      field("compile_inductor_mode").options,
    );
    expect(availableFieldOptions(field("selective_checkpoint"), "z_image")).toEqual(["off"]);
    expect(availableFieldOptions(field("base_compute"), "anima")).not.toContain("nf4");
    expect(availableFieldOptions(field("base_compute"), "krea2_raw")).toContain("nf4");
    expect(fieldAvailability("dora_wd", { model_family: "anima", use_moe_style: "shared_A" }, "hydralora").visible).toBe(false);
    expect(fieldAvailability("dora_wd", { model_family: "z_image" }, "lora").visible).toBe(true);
    expect(modelFamilyOptionSupported("dora_wd", "qwen_image_2_1", "true")).toBe(false);
  });

  it("keeps unsupported Krea-2 values editable until corrected without mutating the draft", () => {
    const values = {
      model_family: "krea2_raw",
      torch_compile: true,
      compile_dynamic_seq: true,
      compile_seq_bands: true,
      compile_inductor_mode: "reduce-overhead",
      selective_checkpoint: "mlp_only",
      v100_flash_stability: "safe",
    };
    const original = structuredClone(values);

    for (const key of ["compile_dynamic_seq", "compile_seq_bands", "compile_inductor_mode", "selective_checkpoint", "v100_flash_stability"]) {
      expect(fieldAvailability(key, values, "lora").enabled, key).toBe(true);
    }
    expect(availableFieldOptions(field("compile_inductor_mode"), "krea2_raw")).toEqual(["default"]);
    expect(availableFieldOptions(field("v100_flash_stability"), "krea2_raw")).toEqual(["off"]);
    expect(availableFieldOptions(field("selective_checkpoint"), "krea2_raw")).toEqual(["off", "every_other"]);

    const correctedValues = {
      ...values,
      compile_dynamic_seq: false,
      compile_seq_bands: false,
      compile_inductor_mode: "default",
      selective_checkpoint: "every_other",
      v100_flash_stability: "off",
    };
    for (const [key, code] of [
      ["compile_dynamic_seq", "krea2-compile-dynamic-seq"],
      ["compile_seq_bands", "krea2-compile-seq-bands"],
      ["compile_inductor_mode", "krea2-compile-inductor-mode"],
      ["v100_flash_stability", "krea2-v100-flash-stability"],
    ]) {
      expect(fieldAvailability(key, correctedValues, "lora")).toMatchObject({ enabled: false, code });
    }
    expect(fieldAvailability("selective_checkpoint", correctedValues, "lora").enabled).toBe(true);
    expect(values).toEqual(original);
    expect(availableFieldOptions(field("selective_checkpoint"), "krea2_raw")).not.toContain("mlp_only");
  });

  it("keeps corrective Krea-2 compile choices available when torch.compile is off", () => {
    const values = {
      model_family: "krea2_raw",
      torch_compile: false,
      compile_dynamic_seq: true,
      compile_seq_bands: true,
      compile_inductor_mode: "reduce-overhead",
    };
    expect(fieldAvailability("compile_dynamic_seq", values, "lora").enabled).toBe(true);
    expect(fieldAvailability("compile_seq_bands", values, "lora").enabled).toBe(true);
    expect(fieldAvailability("compile_inductor_mode", values, "lora").enabled).toBe(true);
  });

  it("keeps unknown-family attention fail-closed without imposing Krea-2 rules elsewhere", () => {
    expect(fieldAvailability("attn_mode", { model_family: "future_family" }, "lora")).toMatchObject({
      enabled: false,
      code: "model-family-unknown",
    });
    expect(fieldAvailability("compile_dynamic_seq", { model_family: "anima" }, "lora").enabled).toBe(true);
    expect(fieldAvailability("compile_inductor_mode", { model_family: "z_image" }, "lora").enabled).toBe(true);
  });
});
