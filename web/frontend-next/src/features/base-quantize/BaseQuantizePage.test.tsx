import { cleanup, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { BaseQuantizePage } from "./BaseQuantizePage";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const qtip = { id: "qtip_1mad", label: "QTIP 1MAD", description: "QTIP", supported_families: ["qwen_image_2_1", "krea2_raw"], family_capabilities: { qwen_image_2_1: { source_kinds: ["diffusers"], policies: ["main-mlp", "aqlora", "all-linear"] }, krea2_raw: { source_kinds: ["single_file"] } }, presets: [{ id: "qtip_4b_base", label: "4-bit 平衡", description: "", params: { bits: 4, encoder_mode: "base" } }, { id: "qtip_3b_base", label: "3-bit 显存", description: "", params: { bits: 3, encoder_mode: "base" } }, { id: "qtip_3b_scale_refit", label: "3-bit Scale Refit", description: "", params: { bits: 3, encoder_mode: "scale_refit" } }, { id: "qtip_2b_diag_h", label: "2-bit Diag-H 探索", description: "", params: { bits: 2, encoder_mode: "diag_h" }, requires_hessian_dir: true }, { id: "qtip_2b_block_ldlq", label: "2-bit Block-LDLQ", description: "", params: { bits: 2, encoder_mode: "block_ldlq" }, requires_hessian_dir: true }], defaults: { bits: 4, L: "auto", encoder_mode: "base", score_device: "cpu", quantize_device: "cpu" }, options: { aqlora_scopes: ["attention", "mlp"], aqlora_metrics: ["hessian"], aqlora_budget_modes: ["ratio"], score_quant_formats: ["int8"] } };
const mixed = { ...qtip, id: "mixed_nf4", label: "Mixed NF4", supported_families: ["qwen_image_2_1", "krea2_raw", "anima"], family_capabilities: { qwen_image_2_1: { source_kinds: ["diffusers"], policies: ["main-mlp", "aqlora", "all-linear"] }, krea2_raw: { source_kinds: ["single_file"], policies: ["main-mlp", "aqlora"] }, anima: { source_kinds: ["file"], policies: ["main-mlp", "aqlora"] } }, presets: [{ id: "nf4_main_mlp", label: "Main-MLP", description: "", params: { policy: "main-mlp" } }, { id: "nf4_aqlora", label: "AQLoRA", description: "", params: { policy: "aqlora" } }, { id: "nf4_all_linear", label: "All-Linear", description: "", params: { policy: "all-linear" } }], defaults: { policy: "main-mlp" } };
const catalog = { ok: true, formats: [qtip, mixed], families: [{ id: "qwen_image_2_1", label: "Qwen Image 2.1" }, { id: "krea2_raw", label: "Krea-2" }, { id: "anima", label: "Anima" }, { id: "moss_image", label: "MOSS" }], gpu_busy: false, gpu_busy_reason: null };
const idle = { ok: true, status: "idle", running: false, action: null, format: null, family: null, error: null, started_at_text: "", finished_at_text: "", elapsed_sec: 0, logs: [], last_request: {}, plan_report: null, result: null, verify_result: null, history: [] };
function setup(initialRunning = false, response = catalog) {
  const calls: { url: string; body?: Record<string, unknown> }[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input); const body = init?.body ? JSON.parse(String(init.body)) as Record<string, unknown> : undefined; calls.push({ url, body });
    if (url === "/api/base-quantize/catalog") return jsonResponse(response);
    if (url === "/api/base-quantize/status") return jsonResponse({ ...idle, running: initialRunning, status: initialRunning ? "running" : "idle" });
    if (url === "/api/settings/model-configs") return jsonResponse({ ok: true, items: [{ id: "saved", name: "Saved Qwen", model_family: "qwen_image_2_1", pretrained_model_name_or_path: "/models/qwen" }, { id: "saved-anima", name: "Saved Anima", model_family: "anima", pretrained_model_name_or_path: "/models/anima.safetensors" }], default_id: "saved", revision: "1" });
    if (url.endsWith("suggest-output")) return jsonResponse({ ok: true, output: "/models/qwen-qtip", filename: "qwen-qtip", source_bytes: 100, estimated_bytes: 50, free_bytes: 1000, enough_space: true, exists: false });
    if (url.endsWith("/plan")) return jsonResponse({ ...idle, status: "completed", action: "plan", plan_report: { quantized_count: 10, kept_bf16_count: 2 }, logs: ["plan done"] });
    if (url.endsWith("/start")) return jsonResponse({ ...idle, status: "completed", action: "convert", result: { quantized_count: 10 }, logs: ["converted"] });
    if (url.endsWith("/verify")) return jsonResponse({ ...idle, status: "completed", action: "verify", verify_result: { verified: true }, logs: ["verified"] });
    if (url.endsWith("/stop")) return jsonResponse({ ...idle, status: "stopped" });
    throw new Error(`Unexpected ${url}`);
  }));
  renderInApp(<BaseQuantizePage />); return calls;
}

it("loads catalog and saved configs with defaults", async () => {
  setup();
  expect(await screen.findByRole("heading", { name: "基座量化" })).toBeInTheDocument();
  await screen.findByLabelText("量化格式");
  expect(screen.getByRole("option", { name: /Saved Qwen/ })).toBeInTheDocument();
  expect(screen.getByLabelText("DiT 源路径")).toHaveValue("");
  await userEvent.setup().selectOptions(screen.getByRole("combobox", { name: "已保存模型快速填入" }), "saved");
  expect(screen.getByLabelText("DiT 源路径")).toHaveValue("/models/qwen");
});

it("filters families and policy options by format and family", async () => {
  const calls = setup(); await screen.findByLabelText("量化格式");
  const user = userEvent.setup();
  expect(screen.queryByRole("option", { name: "Anima" })).not.toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText("量化格式"), "mixed_nf4");
  expect(screen.queryByRole("option", { name: "MOSS" })).not.toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText("模型族"), "krea2_raw");
  expect(screen.queryByRole("option", { name: "all-linear" })).not.toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText("模型族"), "qwen_image_2_1");
  expect(screen.getByRole("option", { name: "all-linear" })).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "All-Linear" }));
  expect(screen.getByLabelText("量化策略")).toHaveValue("all-linear");
  await user.type(screen.getByLabelText("DiT 源路径"), "/models/qwen.safetensors");
  await user.click(screen.getByRole("button", { name: "预估分层 (Plan)" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/plan"))).toBe(true));
  const planParams = calls.find(({ url }) => url.endsWith("/plan"))?.body?.params as Record<string, unknown>;
  expect(planParams).toMatchObject({ policy: "all-linear" });
  expect(planParams).not.toHaveProperty("bits");
  expect(planParams).not.toHaveProperty("encoder_mode");
  await user.selectOptions(screen.getByLabelText("量化格式"), "qtip_1mad");
  await user.selectOptions(screen.getByRole("combobox", { name: "已保存模型快速填入" }), "saved-anima");
  expect(screen.getByLabelText("量化格式")).toHaveValue("mixed_nf4");
  expect(screen.getByLabelText("模型族")).toHaveValue("anima");
});

it("shows Hessian requirement and applies presets", async () => {
  setup(); await screen.findByLabelText("量化格式"); const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "2-bit Diag-H 探索" }));
  expect(screen.getByLabelText(/Hessian 目录/)).toBeRequired();
  await user.type(screen.getByLabelText(/Hessian 目录/), "/data/hessian");
  await user.click(screen.getByRole("button", { name: "4-bit 平衡" }));
  expect(screen.queryByLabelText(/Hessian 目录/)).not.toBeInTheDocument();
});

it("uses fallback chips for synthetic catalogs", async () => {
  const syntheticCatalog = { ...catalog, formats: [{ ...qtip, presets: [] }, mixed] };
  setup(false, syntheticCatalog); await screen.findByLabelText("量化格式");
  await userEvent.setup().click(screen.getByRole("button", { name: "2-bit Diag-H" }));
  expect(screen.getByLabelText("位宽")).toHaveValue("2");
  expect(screen.getByLabelText("编码模式")).toHaveValue("diag_h");
});

it("calls suggestion, plan, start, verify and stop endpoints", async () => {
  const calls = setup(); await screen.findByLabelText("量化格式"); const user = userEvent.setup();
  await user.type(screen.getByLabelText("DiT 源路径"), "/models/source");
  await user.click(screen.getByRole("button", { name: "自动建议路径" }));
  await waitFor(() => expect(screen.getByLabelText("输出路径")).toHaveValue("/models/qwen-qtip"));
  await user.click(screen.getByText("高级参数"));
  await user.type(screen.getByLabelText("seq len"), "2048");
  await user.type(screen.getByLabelText("alpha attn"), "0.5");
  await user.click(screen.getByRole("button", { name: "预估分层 (Plan)" }));
  expect(await screen.findByRole("heading", { name: "分层计划" })).toBeInTheDocument(); expect(screen.getByText("plan done")).toBeInTheDocument();
  expect(calls.find(({ url }) => url.endsWith("/plan"))?.body?.params).toMatchObject({ bits: 4, L: null, seq_len: 2048, alpha_attn: 0.5 });
  expect(calls.find(({ url }) => url.endsWith("/plan"))?.body?.params).not.toHaveProperty("cache_dir");
  await user.click(screen.getByRole("button", { name: "2-bit Diag-H 探索" }));
  await user.type(screen.getByLabelText(/Hessian 目录/), "/data/hessian");
  await user.click(screen.getByRole("button", { name: "开始量化" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/start"))).toBe(true));
  expect(calls.find(({ url }) => url.endsWith("/start"))?.body?.params).toMatchObject({ bits: 2, L: null, encoder_mode: "diag_h", hessian_dir: "/data/hessian" });
  await user.click(screen.getByRole("button", { name: "仅校验输出 (Verify)" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/verify"))).toBe(true));
  expect(calls.find(({ url }) => url.endsWith("/verify"))?.body).toMatchObject({ output: "/models/qwen-qtip", source: "/models/source" });
});

it("stops an active task", async () => {
  const calls = setup(true); await screen.findByLabelText("量化格式");
  await userEvent.setup().click(screen.getByRole("button", { name: "停止任务" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/stop"))).toBe(true));
});
