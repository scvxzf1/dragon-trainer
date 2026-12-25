import { describe, expect, it } from "vitest";
import type { ModelCapability } from "../../api/modelCapabilities";
import { FALLBACK_MODEL_FAMILIES } from "../training-config/domain/model-family.js";
import {
  buildImageTestStartPayload, resolveImageTestConfigDefaults, resolveImageTestFamilyRules,
  resolveImageTestOptions, validateImageTestDraft,
} from "./familyRules";
import { IMAGE_TEST_DEFAULT_DRAFT } from "./storage";

const catalog: ModelCapability[] = [...FALLBACK_MODEL_FAMILIES];
const draft = { ...IMAGE_TEST_DEFAULT_DRAFT, attn_mode: "torch" };
const sixth: ModelCapability = {
  name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"],
  supported_inference_modes: ["single"], supported_inference_samplers: ["euler"],
  supported_attention_modes: ["torch"],
  ui_constraints: { supports_quantized_text_cache: true, text_cache_quantization_variants: ["bf16", "w4a8"] },
};

describe("image-test text encoder quantization", () => {
  it("uses the sixth family's declared manual choices for defaults, validation and submission", () => {
    const rules = resolveImageTestFamilyRules(" SIXTH-ALIAS ", [...catalog, sixth]);
    const defaults = resolveImageTestConfigDefaults({}, rules);
    expect(defaults.moss_te_quantization).toBe("bf16");
    const valid = { ...draft, ...defaults };
    expect(validateImageTestDraft(valid, rules)).toEqual([]);
    expect(resolveImageTestOptions(valid, rules)).toMatchObject({ moss_te_quantization: "bf16" });
    expect(buildImageTestStartPayload(valid, {}, rules.normalizedFamily, rules))
      .toHaveProperty("moss_te_quantization", "bf16");
    for (const value of ["nf4", "auto", "w4a8"]) {
      const imported = { ...valid, moss_te_quantization: value };
      expect(resolveImageTestOptions(imported, rules).moss_te_quantization).toBe(value);
      expect(validateImageTestDraft(imported, rules)).toEqual([expect.stringContaining("允许值：bf16。")]);
    }
  });

  it("keeps the five catalog families' request fields and MOSS manual choices unchanged", () => {
    for (const name of ["anima", "krea2_raw", "z_image", "qwen_image_2_1"]) {
      const rules = resolveImageTestFamilyRules(name, catalog);
      expect(validateImageTestDraft({ ...draft, moss_te_quantization: "invalid" }, rules)).toEqual([]);
      expect(buildImageTestStartPayload(draft, {}, name, rules)).not.toHaveProperty("moss_te_quantization");
    }
    const rules = resolveImageTestFamilyRules("moss", catalog);
    for (const value of ["nf4", "bf16", "auto"]) {
      const selected = { ...draft, moss_te_quantization: value };
      expect(validateImageTestDraft(selected, rules)).toEqual([]);
      expect(buildImageTestStartPayload(selected, {}, "moss", rules)).toHaveProperty("moss_te_quantization", value);
    }
    expect(validateImageTestDraft({ ...draft, moss_te_quantization: "w4a8" }, rules))
      .toEqual([expect.stringContaining("允许值：nf4、bf16、auto。")]);
  });

  it("honors explicit opt-out even for MOSS and never leaks the field for an unregistered family", () => {
    const disabled = { ...sixth, name: "moss_image", ui_constraints: {
      supports_quantized_text_cache: false, text_cache_quantization_variants: ["nf4"],
    } };
    const rules = resolveImageTestFamilyRules("moss_image", [disabled]);
    expect(validateImageTestDraft({ ...draft, moss_te_quantization: "invalid" }, rules)).toEqual([]);
    expect(buildImageTestStartPayload(draft, {}, "moss_image", rules)).not.toHaveProperty("moss_te_quantization");

    const unknown = resolveImageTestFamilyRules("moss_image", catalog.filter(({ name }) => name !== "moss_image"));
    expect(unknown).toMatchObject({ status: "unknown_family", samplers: [], attentionModes: [] });
    expect(validateImageTestDraft(draft, unknown)).toEqual([expect.stringContaining("moss_image")]);
    expect(buildImageTestStartPayload(draft, {}, "moss_image", unknown)).not.toHaveProperty("moss_te_quantization");
  });

  it("does not infer legacy defaults for a new family without usable manual options", () => {
    for (const variants of [undefined, [], ["w4a8"]]) {
      const rules = resolveImageTestFamilyRules("sixth_image", [{ ...sixth, ui_constraints: {
        supports_quantized_text_cache: true, text_cache_quantization_variants: variants,
      } }]);
      expect(validateImageTestDraft(draft, rules)).toEqual([expect.stringContaining("允许值：无")]);
    }
  });
});
