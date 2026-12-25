import { cleanup, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { capabilityLabels, type ModelCapability } from "../../api/modelCapabilities";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { buildImageTestStartPayload, normalizeFamilyName, resolveImageTestFamilyRules, resolveImageTestConfigDefaults, resolveImageTestOptions, validateImageTestDraft } from "./familyRules";
import { ImageTestPage } from "./ImageTestPage";
import { IMAGE_TEST_DEFAULT_DRAFT, IMAGE_TEST_STORAGE_KEY, readImageTestState, type ImageTestDraft, type ImageTestStringField } from "./storage";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); });

function apiFetcher(
  config: Record<string, unknown> = { model_family: "anima", pretrained_model_name_or_path: "model.safetensors" },
  capabilities?: ModelCapability[] | Error,
) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input);
    if (path.includes("/api/config/file-groups")) return jsonResponse([{ id: "local", label: "Local", files: [{ path: "configs/gui-methods/test.toml", label: "Test", method: "lora", methods_subdir: "gui-methods" }] }]);
    if (path === "/api/presets") return jsonResponse(["default"]);
    if (path === "/api/config/model-families") {
      if (capabilities instanceof Error) throw capabilities;
      return jsonResponse({ items: capabilities ?? [modelCapability(String(config.model_family ?? "anima"))] });
    }
    if (path.includes("/api/config/merged")) return jsonResponse(config);
    if (path === "/api/image-test/status") return jsonResponse({ ok: true, status: "idle", running: false, output_count: 0 });
    if (path === "/api/image-test/start" && init?.method === "POST") return jsonResponse({ ok: true, status: "running", running: true });
    if (path === "/api/analysis/weights") return jsonResponse({ weights: [{ file: "lora.safetensors", abs_path: "/models/lora.safetensors", name: "LoRA" }] });
    if (path.startsWith("/api/preview/images")) return jsonResponse({ ok: true, images: [] });
    if (path === "/api/training/gpus") return jsonResponse({ gpus: [{ index: 2, name: "GPU 2" }] });
    throw new Error(`Unexpected ${path}`);
  });
}

function modelCapability(family: string): ModelCapability {
  const name = ({
    krea2: "krea2_raw",
    zimage: "z_image",
    "qwen21": "qwen_image_2_1",
    moss: "moss_image",
  } as Record<string, string>)[family] || family;
  const attention = name === "anima"
    ? ["flash", "torch", "mem_efficient", "sageattn", "flex", "xformers", "sdpa"]
    : name === "moss_image" ? ["torch", "sdpa"] : ["flash", "torch", "sdpa"];
  const qwen = name === "qwen_image_2_1";
  return {
    name,
    display_name: name,
    aliases: [],
    supported_inference_modes: ["single"],
    supported_inference_samplers: name === "anima" ? ["euler", "er_sde", "lcm"] : ["euler"],
    supported_attention_modes: attention,
    supported_preview_tasks: qwen ? ["t2i", "edit"] : ["t2i"],
    max_preview_references: qwen ? 4 : 0,
    supported_tasks: qwen ? ["t2i", "edit"] : ["t2i"],
    supported_network_specs: qwen ? ["lora", "loha", "lokr"] : null,
    supports_method_adapters: name === "anima",
    inference_lora_policy: name === "anima" || name === "krea2_raw" ? "existing" : "plain_single",
    automatic_flow_shift: name === "krea2_raw" || qwen,
    flash_runtime_dtypes: name === "krea2_raw"
      ? ["fp16", "bf16"]
      : name === "z_image" || qwen ? ["bf16"] : null,
  };
}

it("starts inference with a saved merged configuration", async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input);
    if (path === "/api/config/model-families") return jsonResponse({ items: [modelCapability("krea2_raw")] });
    if (path.includes("/api/config/file-groups")) return jsonResponse([{ id: "local", label: "Local", files: [{ path: "configs/gui-methods/test.toml", label: "Test", method: "lora", methods_subdir: "gui-methods" }] }]);
    if (path === "/api/presets") return jsonResponse(["default"]);
    if (path.includes("/api/config/merged")) return jsonResponse({ model_family: "krea2_raw", pretrained_model_name_or_path: "model.safetensors", attn_mode: "sdpa", sample_sampler: "er_sde", flow_shift: 3 });
    if (path === "/api/image-test/status") return jsonResponse({ ok: true, status: "idle", running: false, output_count: 0 });
    if (path === "/api/analysis/weights") return jsonResponse({ weights: [] });
    if (path.startsWith("/api/preview/images")) return jsonResponse({ ok: true, images: [] });
    if (path === "/api/training/gpus") return jsonResponse({ gpus: [] });
    if (path === "/api/image-test/start" && init?.method === "POST") return jsonResponse({ ok: true, status: "running", running: true });
    throw new Error(`Unexpected ${path}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  const user = userEvent.setup();
  await screen.findByRole("option", { name: "Test" }, { timeout: 10000 });
  await user.selectOptions(screen.getByLabelText("训练配置"), "configs/gui-methods/test.toml");
  await screen.findByRole("button", { name: "开始生成" });
  await waitFor(() => expect(screen.getByLabelText("注意力后端")).toHaveValue("sdpa"));
  expect(screen.getByLabelText("采样器")).toHaveValue("er_sde");
  expect(screen.getByRole("alert")).toHaveTextContent("采样器值“er_sde”");
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  const attention = screen.getByLabelText("注意力后端") as HTMLSelectElement;
  expect(Array.from(attention.options, (option) => option.value)).toEqual(["flash", "torch", "sdpa"]);
  await user.selectOptions(screen.getByLabelText("采样器"), "euler");
  await user.selectOptions(screen.getByLabelText("注意力后端"), "torch");
  expect(screen.getByLabelText("采样器")).toBeDisabled();
  expect(Array.from(attention.options, (option) => option.value)).toEqual(["flash", "torch", "sdpa"]);
  await user.type(screen.getByLabelText("正向提示词"), "test prompt");
  await user.click(screen.getByRole("button", { name: "开始生成" }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith("/api/image-test/start", expect.objectContaining({ method: "POST" })));
  const call = fetcher.mock.calls.find(([path]) => path === "/api/image-test/start")!;
  const body = JSON.parse(call[1]!.body as string);
  expect(body.config.model_family).toBe("krea2_raw");
  expect(body.sampler).toBe("euler");
  expect(body.attn_mode).toBe("torch");
  expect(body.flow_shift).toBe("");
  expect(body.prompt).toBe("test prompt");
});

it("restores draft and history range after a real page remount", async () => {
  vi.stubGlobal("fetch", apiFetcher({ model_family: "anima" }));
  const first = renderInApp(<ImageTestPage />);
  const user = userEvent.setup();
  await screen.findByRole("option", { name: "Test" });
  await user.selectOptions(screen.getByLabelText("训练配置"), "configs/gui-methods/test.toml");
  await user.type(screen.getByLabelText("正向提示词"), "persist me");
  await user.selectOptions(screen.getByLabelText("时间范围"), "30");
  await waitFor(() => expect(JSON.parse(localStorage.getItem(IMAGE_TEST_STORAGE_KEY)!).file_path).toBe("configs/gui-methods/test.toml"));
  await waitFor(() => expect(localStorage.getItem(IMAGE_TEST_STORAGE_KEY)).toContain('"history_range":"30"'));
  first.unmount();

  renderInApp(<ImageTestPage />);
  await screen.findByRole("option", { name: "Test" });
  expect(await screen.findByLabelText("正向提示词")).toHaveValue("persist me");
  expect(screen.getByLabelText("训练配置")).toHaveValue("configs/gui-methods/test.toml");
  expect(screen.getByLabelText("时间范围")).toHaveValue("30");
});

it("keeps restored inputs when configuration and option lists resolve later", async () => {
  localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({
    version: 2, file_path: "configs/gui-methods/test.toml", preset: "default", history_range: "14", dirty_fields: ["prompt"],
    draft: { prompt: "restored prompt", width: "768", gpu_index: "2", weight_path: "/models/lora.safetensors", sampler: "lcm", runtime_dtype: "bf16" },
  }));
  let resolveConfig!: (response: Response) => void;
  let resolveGpus!: (response: Response) => void;
  let resolveWeights!: (response: Response) => void;
  const fetcher = vi.fn((input: RequestInfo | URL) => {
    const path = String(input);
    if (path === "/api/config/model-families") return Promise.resolve(jsonResponse({ items: [modelCapability("anima")] }));
    if (path.includes("/api/config/merged")) return new Promise<Response>((resolve) => { resolveConfig = resolve; });
    if (path === "/api/training/gpus") return new Promise<Response>((resolve) => { resolveGpus = resolve; });
    if (path === "/api/analysis/weights") return new Promise<Response>((resolve) => { resolveWeights = resolve; });
    if (path.includes("/api/config/file-groups")) return Promise.resolve(jsonResponse([{ id: "local", files: [{ path: "configs/gui-methods/test.toml", label: "Test" }] }]));
    if (path === "/api/presets") return Promise.resolve(jsonResponse(["default"]));
    if (path === "/api/image-test/status") return Promise.resolve(jsonResponse({ ok: true, status: "idle", running: false }));
    if (path.startsWith("/api/preview/images")) return Promise.resolve(jsonResponse({ ok: true, images: [] }));
    throw new Error(`Unexpected ${path}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  await waitFor(() => expect(resolveConfig).toBeDefined());
  expect(screen.getByLabelText("正向提示词")).toHaveValue("restored prompt");
  expect(screen.getByLabelText("宽度")).toHaveValue(768);
  await waitFor(() => expect(resolveGpus).toBeDefined());
  await waitFor(() => expect(resolveWeights).toBeDefined());
  resolveConfig(jsonResponse({ model_family: "anima", resolution: 512, sample_steps: 40, sample_sampler: "euler", attn_mode: "torch", precision_preference: "fp16" }));
  resolveGpus(jsonResponse({ gpus: [{ index: 2, name: "GPU 2" }] }));
  resolveWeights(jsonResponse({ weights: [{ file: "lora.safetensors", abs_path: "/models/lora.safetensors", name: "LoRA" }] }));
  await screen.findByRole("option", { name: "Test" });
  await waitFor(() => expect(screen.getByLabelText("GPU")).toHaveValue("2"));
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(512));
  expect(screen.getByLabelText("正向提示词")).toHaveValue("restored prompt");
  expect(screen.getByLabelText("GPU")).toHaveValue("2");
  expect(screen.getByPlaceholderText("可选；从列表选择或输入路径")).toHaveValue("/models/lora.safetensors");
  expect(screen.getByLabelText("时间范围")).toHaveValue("14");
});

it("keeps a custom weight path when it is absent from the candidate list", async () => {
  localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({ version: 2, file_path: "configs/gui-methods/test.toml", draft: { prompt: "go", weight_path: "/custom/not-listed.safetensors" }, dirty_fields: ["prompt", "weight_path"] }));
  const fetcher = apiFetcher();
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  const weight = await screen.findByPlaceholderText("可选；从列表选择或输入路径");
  await waitFor(() => expect(weight).toHaveValue("/custom/not-listed.safetensors"));
  await waitFor(() => expect(screen.getByRole("button", { name: "开始生成" })).toBeEnabled());
});

it("applies the selected configuration defaults after remount when fields were never edited", async () => {
  const fetcher = apiFetcher({ model_family: "anima", resolution: 512, sample_steps: 50 });
  vi.stubGlobal("fetch", fetcher);
  const first = renderInApp(<ImageTestPage />);
  await screen.findByRole("option", { name: "Test" });
  await userEvent.setup().selectOptions(screen.getByLabelText("训练配置"), "configs/gui-methods/test.toml");
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(512));
  first.unmount();
  renderInApp(<ImageTestPage />);
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(512));
  expect(screen.getByLabelText("采样步数")).toHaveValue(50);
});

it("releases derived-field edits when switching configurations and restores the new defaults on remount", async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input);
    if (path === "/api/config/model-families") return jsonResponse({ items: [modelCapability("anima")] });
    if (path.includes("/api/config/file-groups")) return jsonResponse([{ id: "local", files: [
      { path: "configs/gui-methods/a.toml", label: "Config A" }, { path: "configs/gui-methods/b.toml", label: "Config B" },
    ] }]);
    if (path === "/api/presets") return jsonResponse(["default"]);
    if (path.includes("/api/config/merged")) return jsonResponse({ model_family: "anima", resolution: path.includes("b.toml") ? 768 : 512, sample_steps: path.includes("b.toml") ? 60 : 40 });
    if (path === "/api/image-test/status") return jsonResponse({ ok: true, status: "idle", running: false });
    if (path === "/api/analysis/weights") return jsonResponse({ weights: [] });
    if (path.startsWith("/api/preview/images")) return jsonResponse({ ok: true, images: [] });
    if (path === "/api/training/gpus") return jsonResponse({ gpus: [{ index: 2, name: "GPU 2" }] });
    throw new Error(`Unexpected ${path}`);
  });
  vi.stubGlobal("fetch", fetcher);
  const first = renderInApp(<ImageTestPage />);
  const user = userEvent.setup();
  await screen.findByRole("option", { name: "Config A" });
  await user.selectOptions(screen.getByLabelText("训练配置"), "configs/gui-methods/a.toml");
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(512));
  await user.clear(screen.getByLabelText("宽度"));
  await user.type(screen.getByLabelText("宽度"), "900");
  await user.selectOptions(screen.getByLabelText("训练配置"), "configs/gui-methods/b.toml");
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(768));
  expect(screen.getByLabelText("采样步数")).toHaveValue(60);
  first.unmount();
  renderInApp(<ImageTestPage />);
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(768));
});

it("does not overwrite a field edited while its configuration response is pending", async () => {
  localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({ version: 2, file_path: "configs/gui-methods/test.toml", draft: { prompt: "go" }, dirty_fields: ["prompt"] }));
  let resolveConfig!: (response: Response) => void;
  const fetcher = vi.fn((input: RequestInfo | URL) => {
    const path = String(input);
    if (path === "/api/config/model-families") return Promise.resolve(jsonResponse({ items: [modelCapability("anima")] }));
    if (path.includes("/api/config/merged")) return new Promise<Response>((resolve) => { resolveConfig = resolve; });
    if (path.includes("/api/config/file-groups")) return Promise.resolve(jsonResponse([{ id: "local", files: [{ path: "configs/gui-methods/test.toml", label: "Test" }] }]));
    if (path === "/api/presets") return Promise.resolve(jsonResponse(["default"]));
    if (path === "/api/image-test/status") return Promise.resolve(jsonResponse({ ok: true, status: "idle", running: false }));
    if (path === "/api/analysis/weights") return Promise.resolve(jsonResponse({ weights: [] }));
    if (path === "/api/training/gpus") return Promise.resolve(jsonResponse({ gpus: [{ index: 2, name: "GPU 2" }] }));
    if (path.startsWith("/api/preview/images")) return Promise.resolve(jsonResponse({ ok: true, images: [] }));
    throw new Error(`Unexpected ${path}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  await waitFor(() => expect(resolveConfig).toBeDefined());
  await userEvent.setup().clear(screen.getByLabelText("宽度"));
  await userEvent.setup().type(screen.getByLabelText("宽度"), "900");
  resolveConfig(jsonResponse({ model_family: "anima", resolution: 512, sample_steps: 50 }));
  await waitFor(() => expect(screen.getByLabelText("宽度")).toHaveValue(900));
});

it("preserves unavailable GPUs and cannot bypass lookup failure by selecting automatic", async () => {
  localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({ version: 2, file_path: "configs/gui-methods/test.toml", draft: { prompt: "go", gpu_index: "9" }, dirty_fields: ["prompt", "gpu_index"] }));
  const fetcher = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input);
    if (path === "/api/config/model-families") return jsonResponse({ items: [modelCapability("anima")] });
    if (path === "/api/training/gpus") throw new Error("offline");
    if (path.includes("/api/config/file-groups")) return jsonResponse([{ id: "local", files: [{ path: "configs/gui-methods/test.toml", label: "Test" }] }]);
    if (path === "/api/presets") return jsonResponse(["default"]);
    if (path.includes("/api/config/merged")) return jsonResponse({ model_family: "anima" });
    if (path === "/api/image-test/status") return jsonResponse({ ok: true, status: "idle", running: false });
    if (path === "/api/analysis/weights") return jsonResponse({ weights: [] });
    if (path.startsWith("/api/preview/images")) return jsonResponse({ ok: true, images: [] });
    throw new Error(`Unexpected ${path}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  expect(await screen.findByText(/GPU 列表读取失败/)).toBeInTheDocument();
  expect(screen.getByLabelText("GPU")).toHaveValue("9");
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.setup().selectOptions(screen.getByLabelText("GPU"), "");
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
});

it("retries a failed GPU lookup from the visible error", async () => {
  let gpuRequests = 0;
  const fetcher = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input);
    if (path === "/api/config/model-families") return jsonResponse({ items: [modelCapability("anima")] });
    if (path.startsWith("/api/training/gpus")) {
      gpuRequests++;
      if (gpuRequests === 1) throw new Error("temporary failure");
      expect(path).toBe("/api/training/gpus?refresh=1");
      return jsonResponse({ gpus: [{ index: 2, name: "GPU 2" }] });
    }
    if (path.includes("/api/config/file-groups")) return jsonResponse([{ id: "local", files: [{ path: "configs/gui-methods/test.toml", label: "Test" }] }]);
    if (path === "/api/presets") return jsonResponse(["default"]);
    if (path.includes("/api/config/merged")) return jsonResponse({ model_family: "anima" });
    if (path === "/api/image-test/status") return jsonResponse({ ok: true, status: "idle", running: false });
    if (path === "/api/analysis/weights") return jsonResponse({ weights: [] });
    if (path.startsWith("/api/preview/images")) return jsonResponse({ ok: true, images: [] });
    throw new Error(`Unexpected ${path}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  await screen.findByText(/GPU 列表读取失败/);
  await userEvent.setup().click(screen.getByRole("button", { name: "重试" }));
  await waitFor(() => expect(screen.getByLabelText("GPU").querySelectorAll("option")).toHaveLength(2));
  expect(gpuRequests).toBe(2);
});

it.each(["", "2"])("blocks stale HTTP-success GPU snapshots for selection %s until a fresh retry", async (gpuIndex) => {
  localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({ version: 2, file_path: "configs/gui-methods/test.toml", draft: { prompt: "go", gpu_index: gpuIndex }, dirty_fields: ["prompt", "gpu_index"] }));
  let gpuRequests = 0;
  const base = apiFetcher();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input).startsWith("/api/training/gpus")) {
      gpuRequests++;
      if (gpuRequests > 1) expect(String(input)).toBe("/api/training/gpus?refresh=1");
      return jsonResponse({ gpus: [{ index: 2, name: "GPU 2" }], stale: gpuRequests === 1 });
    }
    return base(input);
  }));
  renderInApp(<ImageTestPage />);
  await screen.findByText(/采样未更新/);
  expect(screen.getByLabelText("GPU")).toHaveValue(gpuIndex);
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.setup().selectOptions(screen.getByLabelText("GPU"), "");
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.setup().click(screen.getByRole("button", { name: "重试" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "开始生成" })).toBeEnabled());
  expect(gpuRequests).toBe(2);
});

const QWEN_CAPABILITY: ModelCapability = {
  name: "qwen_image_2_1", display_name: "Qwen Image 2.1", aliases: ["qwen21"],
  supported_inference_modes: ["single"], supported_inference_samplers: ["euler"],
  supported_attention_modes: ["flash", "torch", "sdpa"], supported_preview_tasks: ["t2i", "edit"],
  supported_tasks: ["t2i", "edit"], supported_network_specs: ["lora", "loha", "lokr"],
  inference_lora_policy: "plain_single", flash_runtime_dtypes: ["bf16"],
  automatic_flow_shift: true, max_preview_references: 3,
};
const MOSS_CAPABILITY: ModelCapability = {
  name: "moss_image", display_name: "MOSS-Image", aliases: ["moss"],
  supported_inference_modes: ["single"],
  supported_inference_samplers: ["euler"], supported_attention_modes: ["sdpa", "torch"],
  supported_preview_tasks: ["t2i"], supported_tasks: ["t2i"], supported_network_specs: ["lora"],
  inference_lora_policy: "plain_single", flash_runtime_dtypes: null,
  automatic_flow_shift: false, max_preview_references: 0,
};

it("keeps unknown families explicit and preserves option selections for validation", () => {
  expect(normalizeFamilyName(undefined)).toBe("");
  expect(normalizeFamilyName("future-family")).toBe("future_family");
  expect(resolveImageTestFamilyRules("anima").status).toBe("loading");
  expect(resolveImageTestFamilyRules("future-family", []).status).toBe("unknown_family");
  const unknown = resolveImageTestFamilyRules("future-family", []);
  expect(unknown.error).toContain("future_family");
  expect(unknown.samplers).toEqual([]);

  const mossRules = resolveImageTestFamilyRules("moss", [MOSS_CAPABILITY]);
  const draft = { ...IMAGE_TEST_DEFAULT_DRAFT, sampler: "lcm", attn_mode: "flash", runtime_dtype: "fp32", text_encoder_dtype: "fp16", moss_te_quantization: "int8" };
  expect(resolveImageTestOptions(draft, mossRules)).toMatchObject({
    sampler: "lcm", attn_mode: "flash", runtime_dtype: "fp32", text_encoder_dtype: "fp16", moss_te_quantization: "int8",
  });
  expect(validateImageTestDraft(draft, mossRules)).toEqual(expect.arrayContaining([
    expect.stringContaining("lcm"), expect.stringContaining("flash"), expect.stringContaining("fp32"),
    expect.stringContaining("fp16"), expect.stringContaining("int8"),
  ]));
  const defaults = resolveImageTestConfigDefaults({
    sample_sampler: "lcm", attn_mode: "flash", precision_preference: "fp32",
    text_encoder_dtype: "int8", moss_te_quantization: "int8",
  }, mossRules);
  expect(defaults).toMatchObject({
    sampler: "lcm", attn_mode: "flash", runtime_dtype: "fp32", text_encoder_dtype: "int8", moss_te_quantization: "int8",
  });
  const payload = buildImageTestStartPayload(draft, {}, mossRules.normalizedFamily, mossRules);
  expect(payload).toMatchObject({ sampler: "lcm", attn_mode: "flash", runtime_dtype: "fp32", text_encoder_dtype: "fp16", moss_te_quantization: "int8" });
});

it("derives rules for a newly registered family and validates Flash runtime dtypes", () => {
  const future: ModelCapability = {
    name: "future_image", display_name: "Future Image", aliases: ["future"],
    supported_inference_modes: ["single"], supported_inference_samplers: ["euler"],
    supported_attention_modes: ["flash", "mem_efficient"], supported_preview_tasks: ["t2i"],
    supported_tasks: ["t2i"], inference_lora_policy: "plain_single",
    flash_runtime_dtypes: ["bf16"],
  };
  const rules = resolveImageTestFamilyRules("future", [future]);
  expect(rules).toMatchObject({ status: "ready", normalizedFamily: "future_image", supportsLora: true });
  expect(rules.attentionModes).toEqual(["flash", "mem_efficient"]);
  expect(validateImageTestDraft({ ...IMAGE_TEST_DEFAULT_DRAFT, attn_mode: "flash", runtime_dtype: "fp16" }, rules))
    .toEqual(expect.arrayContaining([expect.stringContaining("FlashAttention"), expect.stringContaining("fp16")]));
});

it("resolves a sixth family's catalog alias and uses its own inference defaults", () => {
  const sixth: ModelCapability = {
    name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"],
    supported_inference_modes: ["single"], supported_inference_samplers: ["custom_sampler"],
    supported_attention_modes: ["custom_attention"],
  };
  const catalog = ["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"].map(modelCapability);
  catalog.push(sixth);
  const rules = resolveImageTestFamilyRules("  SIXTH-ALIAS  ", catalog);
  expect(rules).toEqual(resolveImageTestFamilyRules("sixth-image", catalog));
  expect(rules).toMatchObject({
    status: "ready", normalizedFamily: "sixth_image", supportsLora: false, supportsReferenceEdit: false,
    samplers: ["custom_sampler"], attentionModes: ["custom_attention"],
  });
  const defaults = resolveImageTestConfigDefaults({}, rules);
  expect(defaults).toMatchObject({ sampler: "custom_sampler", attn_mode: "custom_attention" });
  expect(validateImageTestDraft({ ...IMAGE_TEST_DEFAULT_DRAFT, ...defaults }, rules)).toEqual([]);
  expect(resolveImageTestFamilyRules(" ", catalog).status).toBe("unknown_family");
});

it("derives the experimental T2I label from tasks and network specs", () => {
  const expected = ["普通文生图", "编辑训练", "LoRA / LoHa / LoKr（仅 T2I 实验）"];
  expect(capabilityLabels(QWEN_CAPABILITY)).toEqual(expected);
  expect(capabilityLabels({ ...QWEN_CAPABILITY, name: "sixth_image" })).toEqual(expected);
  expect(capabilityLabels({ ...QWEN_CAPABILITY, supported_tasks: ["edit"] })).toEqual(["编辑训练"]);
  expect(capabilityLabels({ ...MOSS_CAPABILITY, plain_lora_only: true })).toEqual(["普通文生图", "仅支持 LoRA"]);
  for (const name of ["anima", "krea2_raw", "z_image"]) {
    expect(capabilityLabels(modelCapability(name))).toEqual(["普通文生图"]);
  }
});

it.each([
  { groups: [], preview: ["edit"], allowed: false },
  { groups: ["other"], preview: ["edit"], allowed: false },
  { groups: ["edit"], preview: ["t2i"], allowed: true },
  { groups: undefined, preview: ["edit"], allowed: true },
])("uses inference groups $groups before preview tasks $preview for reference editing", ({ groups, preview, allowed }) => {
  const rules = resolveImageTestFamilyRules("qwen21", [{
    ...QWEN_CAPABILITY, supported_inference_option_groups: groups, supported_preview_tasks: preview,
  }]);
  expect(rules.supportsReferenceEdit).toBe(allowed);
  expect(rules.maxReferences).toBe(allowed ? 3 : 0);
  const draft = { ...IMAGE_TEST_DEFAULT_DRAFT, qwen_image_2_1_task: "edit", reference_images: ["ref.png"] };
  const payload = buildImageTestStartPayload(draft, {}, rules.normalizedFamily, rules);
  expect(payload.reference_images).toEqual(allowed ? draft.reference_images : undefined);
});

it("fails closed for empty catalogs and explicit empty capability sets", () => {
  const emptyCatalog = resolveImageTestFamilyRules("anima", []);
  expect(emptyCatalog.status).toBe("unknown_family");
  expect(emptyCatalog.samplers).toEqual([]);
  expect(emptyCatalog.attentionModes).toEqual([]);

  const emptyCapability = resolveImageTestFamilyRules("anima", [{
    ...modelCapability("anima"), supported_inference_samplers: [], supported_attention_modes: [],
    flash_runtime_dtypes: [],
  }]);
  expect(emptyCapability.status).toBe("ready");
  expect(emptyCapability.samplers).toEqual([]);
  expect(emptyCapability.attentionModes).toEqual([]);
  expect(emptyCapability.flashRuntimeDtypes).toEqual([]);
  expect(validateImageTestDraft(IMAGE_TEST_DEFAULT_DRAFT, emptyCapability)).toEqual(expect.arrayContaining([
    expect.stringContaining("采样器"), expect.stringContaining("注意力后端"),
  ]));
});

it("requires the catalog to advertise single-image inference and its options", () => {
  const anima = modelCapability("anima");
  for (const modes of [undefined, [], ["batch"]]) {
    const rules = resolveImageTestFamilyRules("anima", [{ ...anima, supported_inference_modes: modes }]);
    expect(validateImageTestDraft(IMAGE_TEST_DEFAULT_DRAFT, rules)).toEqual([expect.stringContaining("尚未接入")]);
  }
  const incomplete = resolveImageTestFamilyRules("anima", [{
    ...anima, supported_inference_samplers: undefined, supported_attention_modes: undefined,
  }]);
  expect(incomplete.samplers).toEqual([]);
  expect(incomplete.attentionModes).toEqual([]);
});

it.each([
  ["supported_inference_samplers", "采样器"],
  ["supported_attention_modes", "注意力后端"],
])("blocks generation when only %s is explicitly empty", async (key, label) => {
  restoreSelectedDraft();
  const fetcher = apiFetcher(
    { model_family: "anima", sample_sampler: "euler", attn_mode: "torch" },
    [{ ...modelCapability("anima"), [key]: [] }],
  );
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(`${label}值`));
  const button = screen.getByRole("button", { name: "开始生成" });
  expect(button).toBeDisabled();
  await userEvent.click(button);
  expect(fetcher).not.toHaveBeenCalledWith("/api/image-test/start", expect.anything());
});

it("keeps Anima mem_efficient in the backend-derived attention choices", () => {
  const rules = resolveImageTestFamilyRules("anima", [modelCapability("anima")]);
  expect(rules.attentionModes).toContain("mem_efficient");
});

function restoreSelectedDraft(draft: Partial<ImageTestDraft> = {}, dirtyFields: ImageTestStringField[] = []) {
  localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({
    version: 2, file_path: "configs/gui-methods/test.toml",
    draft: { prompt: "go", ...draft }, dirty_fields: ["prompt", ...dirtyFields],
  }));
}

function selectValues(label: string) {
  return Array.from((screen.getByLabelText(label) as HTMLSelectElement).options, (option) => option.value);
}

async function submitImageTest(fetcher: ReturnType<typeof apiFetcher>) {
  const button = screen.getByRole("button", { name: "开始生成" });
  await waitFor(() => expect(button).toBeEnabled());
  await userEvent.click(button);
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith("/api/image-test/start", expect.objectContaining({ method: "POST" })));
  const call = fetcher.mock.calls.find(([path]) => path === "/api/image-test/start")!;
  return JSON.parse(call[1]!.body as string) as Record<string, unknown>;
}

it("preserves unsupported Qwen selections and blocks until the user corrects them", async () => {
  restoreSelectedDraft({ sampler: "lcm", runtime_dtype: "fp16", reference_images: ["/managed/old.png"] }, ["sampler", "runtime_dtype"]);
  const fetcher = apiFetcher({ model_family: "qwen21", flow_shift: 8, attn_mode: "flash" }, [QWEN_CAPABILITY]);
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);

  expect(await screen.findByLabelText("Qwen 任务")).toHaveValue("t2i");
  expect(screen.queryByLabelText("选择参考图文件")).not.toBeInTheDocument();
  expect(screen.getByLabelText("采样器")).toHaveValue("lcm");
  expect(selectValues("采样器")).toEqual(["lcm", "euler"]);
  expect(screen.getByLabelText("推理精度")).toHaveValue("fp16");
  expect(selectValues("推理精度")).toEqual(["fp16", "bf16"]);
  expect(screen.getByRole("alert")).toHaveTextContent("采样器值“lcm”");
  expect(screen.getByRole("alert")).toHaveTextContent("推理精度值“fp16”");
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.selectOptions(screen.getByLabelText("采样器"), "euler");
  await userEvent.selectOptions(screen.getByLabelText("推理精度"), "bf16");
  await waitFor(() => expect(selectValues("注意力后端")).toEqual(["flash", "torch", "sdpa"]));
  expect(screen.getByLabelText("注意力后端")).toHaveValue("flash");
  await userEvent.selectOptions(screen.getByLabelText("注意力后端"), "torch");

  const body = await submitImageTest(fetcher);
  expect(body).toMatchObject({ sampler: "euler", attn_mode: "torch", runtime_dtype: "bf16", flow_shift: "", qwen_image_2_1_task: "t2i" });
  expect(body).not.toHaveProperty("reference_images");
  expect(body).not.toHaveProperty("moss_te_quantization");
});

it("loads Qwen edit from the config and submits both imported references in order", async () => {
  restoreSelectedDraft();
  const base = apiFetcher({ model_family: "qwen_image_2_1", qwen_image_2_1_task: "edit" }, [QWEN_CAPABILITY]);
  const references = ["/managed/front.png", "/managed/side.png"];
  const importResponse = (index: number) => jsonResponse({
    ok: true, reference_image: references[index], width: 512, height: 768,
    url: `/api/config/sample-references/${["a", "b"][index].repeat(64)}`,
  });
  let finishSecondImport!: (response: Response) => void;
  const pendingImport = new Promise<Response>((resolve) => { finishSecondImport = resolve; });
  const uploadedNames: string[] = [];
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (input === "/api/config/sample-references" && init?.method === "POST") {
      uploadedNames.push(((init.body as FormData).get("file") as File).name);
      return uploadedNames.length === 1 ? importResponse(0) : pendingImport;
    }
    return base(input, init);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  const input = await screen.findByLabelText("选择参考图文件");
  expect(screen.getByLabelText("Qwen 任务")).toHaveValue("edit");
  await screen.findByText("参考图 (0/3)");
  expect(screen.getByText("参考图编辑至少需要一张参考图。")).toBeInTheDocument();
  const button = screen.getByRole("button", { name: "开始生成" });
  expect(button).toBeDisabled();

  await userEvent.upload(input, [
    new File(["front"], "front.png", { type: "image/png" }),
    new File(["side"], "side.png", { type: "image/png" }),
  ]);
  await screen.findByText("参考图 (1/3)");
  expect(button).toBeDisabled();
  expect(screen.getByText("请先完成参考图载入。")).toBeInTheDocument();
  expect(uploadedNames).toEqual(["front.png", "side.png"]);
  finishSecondImport(importResponse(1));
  await screen.findByText("参考图 (2/3)");

  const body = await submitImageTest(fetcher);
  expect(body).toMatchObject({ sampler: "euler", flow_shift: "", qwen_image_2_1_task: "edit", reference_images: references });
  expect(readImageTestState().draft.reference_images).toEqual(references);
});

it("limits a sixth family's quantization choices and blocks imported W4A8 until corrected", async () => {
  restoreSelectedDraft();
  const sixth = {
    ...modelCapability("sixth_image"), aliases: ["sixth_alias"],
    ui_constraints: { supports_quantized_text_cache: true, text_cache_quantization_variants: ["bf16", "auto", "w4a8"] },
  };
  const fetcher = apiFetcher({ model_family: "sixth-alias", moss_te_quantization: "w4a8" }, [sixth]);
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);

  const field = await screen.findByLabelText("文本编码器量化");
  await waitFor(() => expect(field).toHaveValue("w4a8"));
  expect(screen.getByRole("option", { name: "w4a8" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.selectOptions(field, "auto");
  expect(selectValues("文本编码器量化")).toEqual(["bf16", "auto"]);
  expect(await submitImageTest(fetcher)).toHaveProperty("moss_te_quantization", "auto");
});

it("hides the MOSS quantization control when the catalog disables it", async () => {
  restoreSelectedDraft();
  const fetcher = apiFetcher({ model_family: "moss_image" }, [{
    ...MOSS_CAPABILITY, ui_constraints: { supports_quantized_text_cache: false },
  }]);
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  expect(await submitImageTest(fetcher)).not.toHaveProperty("moss_te_quantization");
  expect(screen.queryByLabelText(/文本编码器量化|MOSS 文本编码器精度/)).not.toBeInTheDocument();
});

it("submits a selected plain MOSS LoRA without Anima layer controls", async () => {
  restoreSelectedDraft();
  const fetcher = apiFetcher({ model_family: "moss_image" }, [MOSS_CAPABILITY]);
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  await screen.findByLabelText("MOSS 文本编码器量化");
  expect(selectValues("MOSS 文本编码器量化")).toEqual(["nf4", "bf16", "auto"]);
  const weight = screen.getByLabelText(/LoRA 权重路径/) as HTMLInputElement;
  await waitFor(() => expect(weight.list?.options).toHaveLength(1));
  const path = weight.list!.options[0].value;
  expect(path).toBe("/models/lora.safetensors");
  await userEvent.type(weight, path);
  expect(screen.queryByText(/分层/)).not.toBeInTheDocument();
  expect(screen.queryByLabelText(/分层/)).not.toBeInTheDocument();
  const body = await submitImageTest(fetcher);
  expect(body).toMatchObject({ weight_path: path, config: { model_family: "moss_image" } });
  expect(body).not.toHaveProperty("anima_selective_lora");
});

it.each(["nf4", "bf16"])("preserves unsupported MOSS selections until corrected, then submits %s", async (quantization) => {
  restoreSelectedDraft({
    attn_mode: "flash", text_encoder_dtype: "fp16", runtime_dtype: "fp32", weight_path: "/models/lora.safetensors",
  }, ["attn_mode", "text_encoder_dtype", "runtime_dtype", "weight_path"]);
  const configuredQuantization = quantization === "nf4" ? "bf16" : undefined;
  const fetcher = apiFetcher({ model_family: "moss-image", sample_sampler: "lcm", moss_te_quantization: configuredQuantization }, [MOSS_CAPABILITY]);
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);

  const field = await screen.findByLabelText("MOSS 文本编码器量化");
  await waitFor(() => expect(field).toHaveValue(configuredQuantization ?? "nf4"));
  expect(selectValues("注意力后端")).toEqual(["flash", "sdpa", "torch"]);
  expect(screen.getByLabelText("注意力后端")).toHaveValue("flash");
  expect(selectValues("采样器")).toEqual(["lcm", "euler"]);
  expect(screen.getByLabelText("采样器")).toBeEnabled();
  expect(selectValues("文本编码器精度")).toEqual(["fp16", "same", "bf16"]);
  expect(screen.getByLabelText("文本编码器精度")).toHaveValue("fp16");
  expect(screen.getByLabelText("推理精度")).toHaveValue("fp32");
  expect(screen.getByLabelText("推理精度")).toBeEnabled();
  expect(screen.getByRole("alert")).toHaveTextContent("注意力后端值“flash”");
  expect(screen.getByRole("alert")).toHaveTextContent("文本编码器精度值“fp16”");
  expect(screen.getByRole("alert")).toHaveTextContent("推理精度值“fp32”");
  const weight = screen.getByLabelText(/LoRA 权重路径/);
  expect(weight).toBeEnabled();
  expect(weight).toHaveValue("/models/lora.safetensors");
  await userEvent.selectOptions(screen.getByLabelText("注意力后端"), "torch");
  await userEvent.selectOptions(screen.getByLabelText("文本编码器精度"), "same");
  await userEvent.selectOptions(screen.getByLabelText("推理精度"), "bf16");
  await userEvent.selectOptions(screen.getByLabelText("采样器"), "euler");
  await userEvent.selectOptions(field, quantization);

  const body = await submitImageTest(fetcher);
  expect(body).toMatchObject({
    attn_mode: "torch", sampler: "euler", flow_shift: "", weight_path: "/models/lora.safetensors",
    runtime_dtype: "bf16", text_encoder_dtype: "same", moss_te_quantization: quantization,
  });
  expect(body).not.toHaveProperty("qwen_image_2_1_task");
  expect(body).not.toHaveProperty("reference_images");
});

it.each(["qwen-image-21", "moss"])("blocks $family while the capabilities API fails", async (family) => {
  restoreSelectedDraft();
  const fetcher = apiFetcher({ model_family: family, attn_mode: "sageattn" }, new Error("model capabilities offline"));
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);

  expect(await screen.findByText(/model capabilities offline/)).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledWith("/api/config/model-families", expect.anything());
  expect(screen.getByText(/正在读取模型能力/)).toBeInTheDocument();
  await waitFor(() => expect(screen.getByLabelText("注意力后端")).toHaveValue("sageattn"));
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.type(screen.getByLabelText("正向提示词"), "must remain blocked");
  await userEvent.click(screen.getByRole("button", { name: "开始生成" }));
  expect(fetcher).not.toHaveBeenCalledWith("/api/image-test/start", expect.anything());
});

it.each([undefined, ["", "/managed/side.png"], ["/a", "/b", "/c", "/d", "/e"]])(
  "preserves unsupported option values while validating family fields (%j)", (referenceImages) => {
    localStorage.setItem(IMAGE_TEST_STORAGE_KEY, JSON.stringify({
      version: 2, draft: { reference_images: referenceImages, qwen_image_2_1_task: "unknown", moss_te_quantization: "fp16" },
    }));
    expect(readImageTestState().draft).toMatchObject({
      qwen_image_2_1_task: "unknown", reference_images: [], moss_te_quantization: "fp16",
    });
  },
);

it("blocks an unknown configured model family without using Anima options", async () => {
  restoreSelectedDraft({ sampler: "future_sampler" });
  const fetcher = apiFetcher({ model_family: "future-family" }, []);
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<ImageTestPage />);
  expect(await screen.findByText(/模型族“future_family”未知/)).toBeInTheDocument();
  expect(screen.getByLabelText("采样器")).toHaveValue("future_sampler");
  expect(selectValues("采样器")).toEqual(["future_sampler"]);
  expect(screen.getByRole("button", { name: "开始生成" })).toBeDisabled();
  await userEvent.click(screen.getByRole("button", { name: "开始生成" }));
  expect(fetcher).not.toHaveBeenCalledWith("/api/image-test/start", expect.anything());
});

it.each([[undefined, ""], [null, ""], ["  ", ""], [7, "7"]])(
  "uses the backend Z-Image flow shift default unless configured (%s)", (flowShift, expected) => {
    const rules = resolveImageTestFamilyRules("z-image", [modelCapability("z_image")]);
    const payload = buildImageTestStartPayload(IMAGE_TEST_DEFAULT_DRAFT, { flow_shift: flowShift }, rules.normalizedFamily, rules);
    expect(payload.flow_shift).toBe(expected);
  },
);
