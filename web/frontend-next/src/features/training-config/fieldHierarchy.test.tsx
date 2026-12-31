import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, renderHook, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { partitionClusterFields } from "./fieldHierarchy";
import { configureModelFamilyCapabilities, FALLBACK_MODEL_FAMILIES } from "./domain/model-family.js";
import { fieldAvailability, fieldsForConfig, filterTrainingFields, resolveEffectiveTrainingMethod } from "./fieldCatalog";
import { groupStageFields, stageSummary } from "./stageGroups";
import { resourceSummary } from "./resourceGroups";
import { TrainingStageFields } from "./TrainingResourceGroups";
import { draftFromMerged, type TrainingDraft } from "./trainingForm";
import { ppWiredForFamily } from "./distributedDiagnosis";
import { TrainingDistributedCard } from "./TrainingDistributedCard";
import { useDistributedCard } from "./useDistributedCard";

afterEach(cleanup);

function card(draft: TrainingDraft, mergedConfig: Record<string, unknown> = {}) {
  type CardState = Parameters<typeof useDistributedCard>[0]["state"];
  const devices = [{ id: "0", name: "A" }, { id: "1", name: "B" }];
  const deviceState = {
    gpuIds: ["0"], devices, selection: { mode: "single", devices: devices.slice(0, 1) }, query: { isFetching: false },
  };
  return {
    open: false,
    state: { draft, mergedConfig, context: { selectedPreset: "default" }, deviceState } as CardState,
  };
}

it("refreshes the PP hint from registered runtimes and resolves sparse drafts like the workspace", () => {
  const client = new QueryClient();
  client.setQueryData(["distributed-settings"], {});
  const sixth = { name: "sixth_image", pipeline_parallel: { runtime_available: true } };
  try {
    const { result, rerender } = renderHook(useDistributedCard, {
      initialProps: card({ model_family: "" }),
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    });
    expect(result.current).toMatchObject({ family: "anima", ppAvailable: true });
    configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
    rerender(card({ model_family: "" }, { model_family: "z_image" }));
    expect(result.current).toMatchObject({
      family: "z_image", ppAvailable: false,
      ppBlockedReason: "模型族 z_image 尚未接入流水线并行（仅 anima / krea2_raw / moss_image / sixth_image 支持）",
    });
    configureModelFamilyCapabilities([sixth, { name: "other", pipeline_parallel: { runtime_available: "true" } }]);
    rerender(card({ model_family: "unknown" }, { model_family: "anima" }));
    expect(result.current.ppBlockedReason).toBe("模型族 unknown 尚未接入流水线并行（仅 sixth_image 支持）");
    configureModelFamilyCapabilities([{ name: "other" }]);
    rerender(card({ model_family: "unknown" }));
    expect(result.current.ppBlockedReason).toBe("模型族 unknown 尚未接入流水线并行");
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    client.clear();
  }
});

it("uses the live PP catalog without a diagnosis and keeps imported swap counts when support changes", () => {
  const client = new QueryClient();
  client.setQueryData(["distributed-settings"], { pipeline_parallel_blocks_to_swap: 4 });
  const pipeline = { configurable: true, runtime_available: true, supports_stage_block_swap: true };
  const sixth = { name: "sixth_image", aliases: ["sixth_alias"], pipeline_parallel: pipeline };
  const family = " SIXTH-ALIAS ";
  const editor = (model_family: string) => (
    <QueryClientProvider client={client}>
      <TrainingDistributedCard state={card({ model_family, pipeline_parallel: true, pipeline_parallel_blocks_to_swap: 7 }).state} />
    </QueryClientProvider>
  );
  try {
    configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
    expect(ppWiredForFamily(family, [])).toBe(true);
    expect(ppWiredForFamily(family, [{
      family: sixth.name, display_name: "Sixth", wired: false, runtime_backend: null, stages: [2], schedules: ["1f1b"],
    }])).toBe(false);
    const view = render(editor(family));
    const swap = () => screen.getByRole("spinbutton", { name: "PP 块交换" });
    expect(screen.getByRole("button", { name: /流水线并行/ })).toBeEnabled();
    expect(swap()).toBeEnabled();
    expect(swap()).toHaveValue(7);

    configureModelFamilyCapabilities([
      { ...sixth, pipeline_parallel: { ...pipeline, supports_stage_block_swap: false } },
      { name: "krea2_raw", pipeline_parallel: { ...pipeline, runtime_available: false, supports_stage_block_swap: false } },
      { name: "other", pipeline_parallel: { ...pipeline, configurable: false } },
    ]);
    expect(ppWiredForFamily("krea2_raw")).toBe(false);
    expect(ppWiredForFamily("other")).toBe(false);
    expect(ppWiredForFamily("anima")).toBe(false);
    for (const name of [family, "krea2_raw", "unknown"]) {
      view.rerender(editor(name));
      expect(swap()).toBeDisabled();
      expect(swap()).toHaveValue(7);
      expect(swap().closest("label")).toHaveAttribute("title", "PP 块交换仅适用于 Krea-2 模型族");
    }
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    client.clear();
  }
});

it("requires declared NF4 and compile capabilities in applicable view, preserving corrections", () => {
  const sixth = {
    name: "sixth_image", aliases: ["sixth_alias"],
    ui_constraints: {
      runtime_base_compute: ["bf16", "nf4"], compile_dynamic_seq: true, compile_seq_bands: false,
      supports_quantized_text_cache: true,
    },
  };
  const defaults = {
    nf4_dir1: false, krea2_attn_fp16: false, compile_dynamic_seq: false, compile_seq_bands: false,
    cache_llm_adapter_outputs: true,
  };
  const fields = fieldsForConfig(defaults).filter(({ key }) => Object.hasOwn(defaults, key));
  const applicable = (model_family: string, overrides: TrainingDraft = {}) => {
    const draft = { model_family, ...defaults, ...overrides };
    return filterTrainingFields(fields, draft, draft, "", "applicable", "lora").map(({ key }) => key).sort();
  };
  try {
    configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
    expect(applicable(" SIXTH-ALIAS ")).toEqual(["compile_dynamic_seq", "krea2_attn_fp16", "nf4_dir1"]);
    expect(applicable("unknown")).toEqual([]);
    expect(applicable("unknown", { nf4_dir1: true, compile_seq_bands: true })).toEqual(["compile_seq_bands", "nf4_dir1"]);
    configureModelFamilyCapabilities([{ name: "krea2_raw" }]);
    expect(applicable("krea2_raw")).toEqual([]);
    expect(applicable("anima")).toEqual([]);
    expect(applicable("moss_image")).toEqual([]);
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
  }
});

it("keeps edited Qwen sample swap counts visible when preview returns to inherit", () => {
  const fields = fieldsForConfig({}).filter(({ key }) => ["qwen_sample_swap_mode", "qwen_sample_blocks_to_swap"].includes(key));
  const baseline = { model_family: "qwen_image_2_1", qwen_sample_swap_mode: "inherit", qwen_sample_blocks_to_swap: 0 };
  const draft = { ...baseline, qwen_sample_blocks_to_swap: 4 };
  const group = partitionClusterFields(fields, {
    draft, baseline, ownKeys: new Set(), getAvailability: (key) => fieldAvailability(key, draft, "lora"),
  });
  expect(group.items).toMatchObject([{
    field: { key: "qwen_sample_swap_mode" }, children: [{ key: "qwen_sample_blocks_to_swap" }],
  }]);
  expect(group.drawerFields).toEqual([]);
});

it.each(["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])("nests Jetfire fields under base compute only when Jetfire is active for %s", (model_family) => {
  const fields = fieldsForConfig({}).filter((field) =>
    field.key === "base_compute" || field.key.startsWith("jetfire_"),
  );
  const jetfireFields = fields.filter((field) => field.key !== "base_compute");
  const baseline: TrainingDraft = { ...draftFromMerged({ base_compute: "bf16" }, fields), model_family };
  const compute = (draft: TrainingDraft) => (
    <TrainingStageFields
      stage="resources"
      search=""
      view="applicable"
      expandedGroups={{ "resources\0\0applicable": { compute: true } }}
      fields={filterTrainingFields(fields, draft, baseline, "", "applicable", "lora")}
      draft={draft}
      baseline={baseline}
      ownKeys={new Set()}
      disabled={false}
      onChange={vi.fn()}
    />
  );

  const view = render(compute(baseline));
  expect(screen.getByLabelText("底模计算路径")).toBeEnabled();
  for (const field of jetfireFields) expect(screen.queryByLabelText(field.label)).not.toBeInTheDocument();

  for (const base_compute of ["w8a8_jetfire", "jetfire"]) {
    view.rerender(compute({ ...baseline, base_compute }));
    const panel = view.container.querySelector<HTMLElement>('.training-dependent-panel[data-parent-key="base_compute"]');
    expect(panel).not.toBeNull();
    for (const field of jetfireFields) expect(within(panel!).getByLabelText(field.label)).toBeEnabled();
    expect(within(panel!).getByRole("switch", { name: /反向随机舍入/ })).not.toBeChecked();
    expect(within(panel!).getByRole("switch", { name: /融合非线性/ })).not.toBeChecked();
    expect(within(panel!).getByRole("switch", { name: /dX 权重转置缓存/ })).toBeChecked();
    const limit = within(panel!).getByRole("spinbutton", { name: /dX 转置缓存上限/ });
    expect(limit).toHaveValue(384);
    expect(limit).toHaveAttribute("min", "0");
    expect(limit).toHaveAttribute("max", "4096");
    expect(limit).toHaveAttribute("step", "1");

    view.rerender(compute({ ...baseline, base_compute, jetfire_mode: "forward_int8_backward_bf16" }));
    expect(screen.getByLabelText("Jetfire 前反向模式")).toBeEnabled();
    expect(screen.getByLabelText("Jetfire 量化范围")).toBeEnabled();
    expect(screen.queryByLabelText("Jetfire 反向缩放格式")).not.toBeInTheDocument();
    expect(screen.queryByRole("switch", { name: /反向随机舍入/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("switch", { name: /dX 权重转置缓存/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("spinbutton", { name: /dX 转置缓存上限/ })).not.toBeInTheDocument();
    expect(screen.getByRole("switch", { name: /融合非线性/ })).toBeEnabled();
  }
});

it("hides cross-family and inactive topology noise in applicable view while surfacing invalid legacy values", () => {
  const cleanKrea2: TrainingDraft = {
    model_family: "krea2_raw",
    base_compute: "bf16",
    cache_llm_adapter_outputs: false,
    v100_flash_stability: "off",
    compile_dynamic_seq: false,
    compile_seq_bands: false,
    nf4_dir1: false,
    krea2_attn_fp16: false,
    pipeline_parallel: false,
    precision_preference: "bf16",
  };
  const allFields = fieldsForConfig(cleanKrea2);
  const applicable = filterTrainingFields(allFields, cleanKrea2, cleanKrea2, "", "applicable", "lora")
    .map((field) => field.key);

  expect(applicable).not.toContain("cache_llm_adapter_outputs");
  expect(applicable).not.toContain("v100_flash_stability");
  expect(applicable).not.toContain("compile_dynamic_seq");
  expect(applicable).not.toContain("pipeline_parallel_stages");
  expect(applicable).not.toContain("precision_preference");
  expect(applicable).toContain("krea2_attn_fp16");
  expect(applicable).toContain("nf4_dir1");

  // Krea-2 ignores cache_llm_adapter_outputs even if copied as true from Anima templates,
  // while compile_dynamic_seq=true on Krea-2 and cache_llm_adapter_outputs=true on MOSS stay visible for fixing.
  const dirtyLegacy: TrainingDraft = { ...cleanKrea2, compile_dynamic_seq: true, cache_llm_adapter_outputs: true };
  const legacyVisible = filterTrainingFields(allFields, dirtyLegacy, dirtyLegacy, "", "applicable", "lora")
    .map((field) => field.key);
  expect(legacyVisible).toContain("compile_dynamic_seq");
  expect(legacyVisible).not.toContain("cache_llm_adapter_outputs");

  const mossConflict: TrainingDraft = { ...cleanKrea2, model_family: "moss_image", cache_llm_adapter_outputs: true };
  expect(
    filterTrainingFields(allFields, mossConflict, mossConflict, "", "applicable", "lora").map((field) => field.key),
  ).toContain("cache_llm_adapter_outputs");
});

it("collapses inactive dependent children into the secondary drawer and expands them inline when parent activates", async () => {
  const user = userEvent.setup();
  const inactiveDraft: TrainingDraft = {
    model_family: "krea2_raw",
    auto_block_swap: false,
    blocks_to_swap: 0,
    block_swap_transfer_dtype: "bf16",
    block_swap_restore_mode: "foreach",
    disable_block_swap_for_eval: false,
  };
  const swapFields = filterTrainingFields(
    fieldsForConfig(inactiveDraft),
    inactiveDraft,
    inactiveDraft,
    "",
    "applicable",
    "lora",
  ).filter((field) => field.group === "resources");

  const view = render(
    <TrainingStageFields
      stage="resources"
      search=""
      view="applicable"
      expandedGroups={{ "resources\0\0applicable": { residency: true } }}
      fields={swapFields}
      draft={inactiveDraft}
      baseline={inactiveDraft}
      ownKeys={new Set()}
      disabled={false}
      onChange={vi.fn()}
    />,
  );

  const residency = document.querySelector('.training-resource-group[data-group="residency"]') as HTMLElement;
  expect(within(residency).getByLabelText("Block swap 数量")).toBeInTheDocument();
  expect(within(residency).queryByLabelText("块交换传输精度")).not.toBeInTheDocument();
  const drawerBtn = within(residency).getByRole("button", { name: /按需与高级选项/ });
  expect(drawerBtn).toHaveAttribute("aria-expanded", "false");

  await user.click(drawerBtn);
  expect(within(residency).getByLabelText("块交换传输精度")).toBeDisabled();

  // Once blocks_to_swap > 0, dependent children promote into an inline subpanel under the parent.
  const activeDraft: TrainingDraft = { ...inactiveDraft, blocks_to_swap: 16 };
  view.rerender(
    <TrainingStageFields
      stage="resources"
      search=""
      view="applicable"
      expandedGroups={{ "resources\0\0applicable": { residency: true } }}
      fields={swapFields}
      draft={activeDraft}
      baseline={inactiveDraft}
      ownKeys={new Set(["blocks_to_swap"])}
      disabled={false}
      onChange={vi.fn()}
    />,
  );
  const subpanel = residency.querySelector('.training-dependent-panel[data-parent-key="blocks_to_swap"]') as HTMLElement;
  expect(subpanel).not.toBeNull();
  expect(within(subpanel).getByLabelText("块交换传输精度")).toBeEnabled();
  expect(within(subpanel).queryByLabelText("硬盘 Slab 卸载目录（实验）")).not.toBeInTheDocument();

  // Switch restore_mode to slab + set disk dir -> disk slab parent & grandchildren mount under blocks_to_swap.
  const diskDraft: TrainingDraft = {
    ...activeDraft,
    block_swap_restore_mode: "slab",
    block_swap_disk_slab_dir: "/mnt/nvme/slabs",
  };
  view.rerender(
    <TrainingStageFields
      stage="resources"
      search=""
      view="applicable"
      expandedGroups={{ "resources\0\0applicable": { residency: true } }}
      fields={swapFields}
      draft={diskDraft}
      baseline={inactiveDraft}
      ownKeys={new Set(["blocks_to_swap", "block_swap_disk_slab_dir"])}
      disabled={false}
      onChange={vi.fn()}
    />,
  );
  const diskSubpanel = residency.querySelector('.training-dependent-panel[data-parent-key="blocks_to_swap"]') as HTMLElement;
  expect(within(diskSubpanel).getByLabelText("硬盘 Slab 卸载目录（实验）")).toBeEnabled();
  expect(within(diskSubpanel).getByLabelText("硬盘 Slab 环形缓冲槽数（实验）")).toBeEnabled();
  expect(within(diskSubpanel).getByLabelText("硬盘 Slab 驱逐页缓存（实验）")).toBeEnabled();
});

it("formats model-family and effective training summaries without cross-family bleed", () => {
  expect(
    stageSummary("input", "models", {
      model_family: "krea2_raw",
      qwen_image_2_1_task: "t2i",
      pretrained_model_name_or_path: "models/diffusion_models/krea2_raw_bf16.safetensors",
    }),
  ).toBe("Krea-2 Raw · krea2_raw_bf16");

  expect(
    stageSummary("input", "models", {
      model_family: "qwen_image_2_1",
      qwen_image_2_1_task: "edit",
    }),
  ).toBe("Qwen-Image 2.1 · Edit");

  expect(
    stageSummary("training", "volume", {
      max_train_epochs: 43,
      max_train_steps: 0,
      train_batch_size: 1,
      gradient_accumulation_steps: 2,
    }),
  ).toBe("43 轮 · batch 1×2");

  expect(
    resourceSummary("compute", {
      mixed_precision: "bf16",
      base_compute: "nf4",
      attn_mode: "flash",
    }),
  ).toBe("训练 bf16 · 底模 nf4 · flash");
});

it("exposes LoRA/LoKr/LoHa/VeRA/DoRA and extension switches on imported filenames and switches branches dynamically", () => {
  const rawImported = {
    model_family: "krea2_raw",
    network_module: "networks.lora_anima",
  };
  const allFields = fieldsForConfig(rawImported);
  const baseDraft = draftFromMerged(rawImported, allFields);

  // Arbitrary imported filenames like `8-17-测试` must resolve to `lora`, never hiding adapter switches.
  expect(resolveEffectiveTrainingMethod(baseDraft, "8-17-测试")).toBe("lora");
  const visibleLora = filterTrainingFields(allFields, baseDraft, baseDraft, "", "applicable", "8-17-测试")
    .map((field) => field.key);
  expect(visibleLora).toContain("lora_adapter_kind");
  expect(visibleLora).toContain("dora_wd");
  expect(visibleLora).toContain("use_moe_style");
  expect(visibleLora).toContain("use_ortho");
  expect(visibleLora).toContain("use_timestep_mask");
  expect(visibleLora).toContain("add_reft");

  // Switching adapter to LoKr reveals LoKr knobs even on imported filenames.
  const lokrDraft: TrainingDraft = { ...baseDraft, lora_adapter_kind: "lokr" };
  const visibleLokr = filterTrainingFields(allFields, lokrDraft, baseDraft, "", "applicable", "8-17-测试")
    .map((field) => field.key);
  expect(visibleLokr).toContain("lokr_factor");
  expect(visibleLokr).toContain("lokr_full_factor");
  expect(visibleLokr).not.toContain("dora_wd");

  // Switching network_module to IP-Adapter dynamically reveals IP-Adapter controls.
  const ipDraft: TrainingDraft = { ...baseDraft, model_family: "anima", network_module: "networks.methods.ip_adapter" };
  expect(resolveEffectiveTrainingMethod(ipDraft, "8-17-测试")).toBe("ip_adapter");
  const visibleIp = filterTrainingFields(allFields, ipDraft, baseDraft, "", "applicable", "8-17-测试")
    .map((field) => field.key);
  expect(visibleIp).toContain("use_ip_adapter");
  expect(visibleIp).not.toContain("lora_adapter_kind");
});

it("orders compact control pairs ahead of wide trailing expressions inside optimizer and output groups", () => {
  const allFields = fieldsForConfig({ output_dir: "output", save_every_n_steps: 200 });
  const trainingFields = allFields.filter((field) => field.group === "training");
  const groups = groupStageFields("training", trainingFields);

  const optimizerKeys = groups.find((group) => group.id === "optimizer")!.fields.map((field) => field.key);
  expect(optimizerKeys.slice(0, 4)).toEqual([
    "optimizer_type",
    "learning_rate",
    "lr_scheduler",
    "lr_warmup_steps",
  ]);
  expect(optimizerKeys.at(-1)).toBe("optimizer_args");

  const outputKeys = groups.find((group) => group.id === "output")!.fields.map((field) => field.key);
  expect(outputKeys.slice(0, 3)).toEqual(["output_dir", "save_model_as", "save_precision"]);
});
