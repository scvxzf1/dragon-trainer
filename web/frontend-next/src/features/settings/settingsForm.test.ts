import { afterEach, describe, expect, it, vi } from "vitest";
import { jsonResponse } from "../../test/renderInApp";
import {
  applySettingsDefaults,
  SETTINGS_GROUPS,
  settingsDraft,
  settingsPatch,
} from "./settingsForm";
import {
  addModel,
  deleteModel,
  isModelItemIncomplete,
  moveModel,
  reorderModel,
  validateModelLibrary,
} from "./modelLibrary";
import { readCachedHideScrollbars, saveGlobalSettings, type ModelConfigResponse } from "./api";

describe("global settings draft", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    localStorage.removeItem("dragon-next-ui-v1-hide-scrollbars");
  });
  it("keeps revision out of editable defaults and field patches", () => {
    const baseline = settingsDraft({ revision: "r1", ui_scale: 100 });
    const draft = applySettingsDefaults(baseline, { revision: "defaults", ui_scale: 110 });
    expect(draft.revision).toBe("r1");
    expect(settingsPatch({ ...draft, revision: "r2" }, baseline)).toEqual({ ui_scale: 110 });
  });
  it("caches scrollbar changes only on PUT success and prefers the server value", async () => {
    const fetcher = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ error: "版本冲突" }, 409))
      .mockResolvedValueOnce(jsonResponse({ ok: true }))
      .mockResolvedValueOnce(jsonResponse({ ok: true, dragon_hide_scrollbars: false }));
    vi.stubGlobal("fetch", fetcher);
    const payload = { dragon_hide_scrollbars: true };
    const pending = saveGlobalSettings(payload);
    expect(readCachedHideScrollbars()).toBeUndefined();
    await expect(pending).rejects.toMatchObject({ status: 409 });
    expect(readCachedHideScrollbars()).toBeUndefined();
    await expect(saveGlobalSettings(payload)).resolves.toMatchObject(payload);
    expect(readCachedHideScrollbars()).toBe(true);
    await saveGlobalSettings(payload);
    expect(readCachedHideScrollbars()).toBe(false);
  });
  it("exposes the tagging retention limit with the backend range", () => {
    const field = SETTINGS_GROUPS.flatMap((group) => group.fields).find(
      ({ key }) => key === "tagging_max_retained_jobs",
    );
    expect(field).toMatchObject({ label: "打标任务保留数量", kind: "number", min: 1, max: 500 });
  });
  it("exposes the hide-scrollbars boolean preference under display settings", () => {
    const displayGroup = SETTINGS_GROUPS.find((group) => group.title === "界面显示");
    const field = displayGroup?.fields.find(({ key }) => key === "dragon_hide_scrollbars");
    expect(field).toMatchObject({ label: "隐藏滚动条", kind: "boolean" });
    const baseline = settingsDraft({});
    expect(baseline.dragon_hide_scrollbars).toBe(false);
    expect(settingsPatch({ ...baseline, dragon_hide_scrollbars: true }, baseline)).toEqual({
      dragon_hide_scrollbars: true,
    });
  });
  it("edits raw overrides, never effective paths, and sends only changed keys", () => {
    const baseline = settingsDraft({
      configs_root: "wrong",
      path_overrides: { configs_root: "", history_root: "", queue_root: "" },
      effective_paths: { configs_root: "/effective" },
      ui_scale: 100,
      output_root: "output/runs",
    });
    expect(baseline.configs_root).toBe("");
    expect(settingsPatch({ ...baseline, ui_scale: 125 }, baseline)).toEqual({
      ui_scale: 125,
    });
  });
  it("does not erase fields missing from a partial defaults response", () => {
    const draft = {
      output_root: "runs",
      ui_scale: 125,
      dragon_motion_enabled: true,
    };
    expect(applySettingsDefaults(draft, undefined)).toEqual(draft);
    expect(applySettingsDefaults(draft, { ui_scale: 100 })).toEqual({
      ...draft,
      ui_scale: 100,
    });
  });
});

describe("model library membership", () => {
  const library: ModelConfigResponse = {
    revision: "revision-1",
    default_id: "a",
    items: ["a", "b"].map((id) => ({
      id,
      name: id,
      model_family: "anima",
      pretrained_model_name_or_path: "dit",
      qwen3: "te",
      vae: "vae",
    })),
    groups: [
      { id: "g1", label: "G1", item_ids: ["a", "b"] },
      { id: "g2", label: "G2", item_ids: [] },
    ],
  };
  it("preserves revision and exactly one group membership through mutations", () => {
    const added = addModel(library);
    const moved = moveModel(added, "b", "g2");
    const ordered = reorderModel(moved, "a", 1);
    expect(ordered.revision).toBe("revision-1");
    expect(ordered.groups?.find((group) => group.id === "g2")?.item_ids).toEqual(["b"]);
    expect(reorderModel(library, "a", 1).groups?.find((group) => group.id === "g1")?.item_ids).toEqual(["b", "a"]);
    const membership = ordered.groups!.flatMap((group) => group.item_ids);
    expect(membership.length).toBe(ordered.items.length);
    expect(new Set(membership).size).toBe(ordered.items.length);
    expect(library.groups![0].item_ids).toEqual(["a", "b"]);
  });
  it("protects default entries and refuses missing target groups", () => {
    expect(deleteModel(library, "a")).toBe(library);
    expect(moveModel(library, "b", "missing")).toBe(library);
  });
  it("detects incomplete items, missing names, duplicate names, and missing model paths", () => {
    const missingDit = {
      ...library,
      items: [
        { ...library.items[0], name: "Anima 默认配置", pretrained_model_name_or_path: "" },
        library.items[1],
      ],
    };
    expect(isModelItemIncomplete(missingDit.items[0])).toBe(true);
    expect(isModelItemIncomplete(missingDit.items[1])).toBe(false);
    expect(validateModelLibrary(missingDit)).toEqual({
      itemId: "a",
      itemName: "Anima 默认配置",
      fieldKey: "pretrained_model_name_or_path",
      fieldLabel: "DiT 模型",
      message: "模型配置“Anima 默认配置”缺少DiT 模型，请补全后再保存",
    });

    const missingName = {
      ...library,
      items: [{ ...library.items[0], name: "   " }],
    };
    expect(validateModelLibrary(missingName)).toMatchObject({
      itemId: "a",
      fieldKey: "name",
      fieldLabel: "名称",
    });

    const duplicateNames = {
      ...library,
      items: [
        { ...library.items[0], name: "Same" },
        { ...library.items[1], name: "same" },
      ],
    };
    expect(validateModelLibrary(duplicateNames)).toMatchObject({
      itemId: "b",
      fieldKey: "name",
      message: "模型配置名称“same”重复，请修改后再保存",
    });
    expect(validateModelLibrary(library)).toBeNull();
  });
});

it('patches changed bindings only and resets shortcuts with server defaults', () => {
  const draft = settingsDraft({ ui_shortcuts: { 'mask_editor.save': '' } });
  expect(settingsPatch(structuredClone(draft), draft)).toEqual({});
  expect(settingsPatch(applySettingsDefaults(draft, { ui_shortcuts: {} }), draft)).toEqual({ ui_shortcuts: {} });
});
