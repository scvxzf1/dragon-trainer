import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { useTrainingContextStore } from "../../app/trainingContextStore";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { TrainingVramPlanner } from "./TrainingVramPlanner";
import { TrainingWorkspace } from "./TrainingWorkspace";
import { plannerWorkload, type VramPlanResponse, type VramRecommendation } from "./vramPlannerApi";

const endpoint = "/api/config/vram-plan";
const profile: VramRecommendation = {
  id: "bf16_eager", label: "BF16 Eager", tier: "recommended_fastest", quant_mode: "bf16",
  prequantized_format: null, fits_vram: true, estimated_peak_vram_gib: 18.4,
  headroom_gib: 3.2, estimated_relative_speed: 1.3,
  breakdown: { resident_weights_gib: 12, activations_and_state_gib: 6.4, per_block_resident_gib: 0.5, resident_blocks: 22 },
  config_patch: { model_family: "qwen_image_2_1", mixed_precision: "bf16", torch_compile: false, blocks_to_swap: 4 },
  notes: ["建议启用梯度检查点。"], compat: { ok: true, warnings: ["compat_warning"], relaxed: ["relaxed_check"] },
};
const plan: VramPlanResponse = {
  ok: true, model_family: "qwen_image_2_1", display_name: "Qwen Image 2.1", num_blocks: 26, max_swappable_blocks: 24,
  hardware: { vram_gib: 24, usable_vram_gib: 21.6, reserve_gib: 2.4, sm: [8, 6], supports_bf16: true },
  workload: { resolution: 768, batch_size: 2, lora_rank: 32, task: "edit" },
  recommendations: [profile], rejected_count: 1, rejected: [{ id: "prequant_qtip_3bit", reason: "量化组合不兼容" }],
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  useTrainingContextStore.setState(useTrainingContextStore.getInitialState());
  localStorage.clear();
});

function openPlanner(locked = false) {
  const mergedConfig = { model_family: "anima", resolution: 1024, train_batch_size: 1, network_dim: 32 };
  const changes = { model_family: "qwen_image_2_1", qwen_image_2_1_task: "edit", resolution: 768, train_batch_size: 2 };
  const draft = { ...changes, mixed_precision: "fp16", blocks_to_swap: 0, torch_compile: true, output_name: "keep" };
  const state = {
    draft, mergedConfig, changes, locked, busy: false, patch: { values: changes, error: "" },
    setDraft: vi.fn(), setNotice: vi.fn(),
  };
  const onClose = vi.fn();
  const { client } = renderInApp(<TrainingVramPlanner state={state} onClose={onClose} />);
  return { state, onClose, client, user: userEvent.setup() };
}

it.each(["anima", "krea2_raw", "z_image", "moss_image"])("omits Qwen task for %s and reads inline datasets", (family) => {
  expect(plannerWorkload({ model_family: family, qwen_image_2_1_task: "edit", network_dim: "64" }, {
    datasets: [{ resolution: 512 }, { resolution: 768 }], train_batch_size: 3,
  })).toEqual({ model_family: family, resolution: 768, batch_size: 3, lora_rank: 64 });
});

it("plans from unsaved values, shows hardware, differences and rejections, and merges only typed patch keys", async () => {
  const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(jsonResponse(plan));
  vi.stubGlobal("fetch", fetch);
  const { state, user, onClose } = openPlanner();
  expect(fetch).not.toHaveBeenCalled();
  await user.click(screen.getByRole("button", { name: "生成推荐方案" }));
  const card = await screen.findByRole("article", { name: profile.label });
  const [url, init] = fetch.mock.calls[0];
  expect(url).toBe(endpoint);
  expect(init?.method).toBe("POST");
  expect(JSON.parse(String(init?.body))).toEqual({
    model_family: "qwen_image_2_1", resolution: 768, batch_size: 2, lora_rank: 32, task: "edit",
    include_prequantized: true, include_experimental: false, base_config: { ...state.mergedConfig, ...state.changes },
  });
  expect(screen.getByRole("region", { name: "硬件与预算" })).toHaveTextContent(/24 GiB.*21.6 GiB.*SM8.6.*BF16支持/);
  expect(card).toHaveTextContent(/速度优先.*18.4 GiB.*3.2 GiB.*1.3×/);
  expect(card).toHaveTextContent("fp16 → bf16");
  expect(card).not.toHaveTextContent("model_family");
  expect(card).toHaveTextContent(profile.notes[0]);
  expect(card).toHaveTextContent(/compat_warning.*relaxed_check/);
  await user.click(within(card).getByText(/显存构成/));
  expect(within(card).getByText(/常驻权重 12 GiB/)).toBeVisible();
  await user.click(screen.getByText("被拒候选（1）"));
  expect(screen.getByText(/量化组合不兼容/)).toBeVisible();
  await user.click(within(card).getByRole("button", { name: "应用到草稿" }));
  const update = state.setDraft.mock.calls[0][0];
  expect(update(state.draft)).toEqual({ ...state.draft, ...profile.config_patch });
  expect(state.setNotice).toHaveBeenCalledWith(expect.stringContaining("未保存配置，未启动训练"));
  expect(onClose).toHaveBeenCalledOnce();
  expect(fetch).toHaveBeenCalledOnce();
});

it("omits unsupported Jetfire fusion from both the Qwen plan preview and the applied patch", async () => {
  const jetfire = { ...profile, config_patch: { base_compute: "w8a8_jetfire", jetfire_fused_nonlinear: true } };
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ ...plan, recommendations: [jetfire] })));
  const { state, user } = openPlanner();
  await user.click(screen.getByRole("button", { name: "生成推荐方案" }));
  const card = await screen.findByRole("article");
  expect(card).toHaveTextContent("w8a8_jetfire");
  expect(card).not.toHaveTextContent("jetfire_fused_nonlinear");
  await user.click(within(card).getByRole("button", { name: "应用到草稿" }));
  expect(state.setDraft.mock.calls[0][0](state.draft)).toEqual({ ...state.draft, base_compute: "w8a8_jetfire" });
});

it("surfaces the backend 400 without retry and accepts manual VRAM and both switches", async () => {
  const error = "vram_gib 未提供且当前无可用本地 GPU 探测结果";
  const fetch = vi.fn<typeof globalThis.fetch>()
    .mockResolvedValueOnce(jsonResponse({ ok: false, error }, 400))
    .mockResolvedValueOnce(jsonResponse({ ...plan, recommendations: [] }));
  vi.stubGlobal("fetch", fetch);
  const { user, client } = openPlanner();
  const generate = screen.getByRole("button", { name: "生成推荐方案" });
  await user.click(generate);
  expect(await screen.findByRole("alert")).toHaveTextContent(error);
  expect(fetch).toHaveBeenCalledOnce();
  expect(client.getMutationCache().getAll()[0].options.retry).toBe(false);
  await user.type(screen.getByRole("spinbutton", { name: /总显存/ }), "12.5");
  await user.click(screen.getByLabelText("包含预量化方案"));
  await user.click(screen.getByLabelText("包含实验方案"));
  await user.click(generate);
  expect(await screen.findByRole("status")).toHaveTextContent("没有通过兼容检查的方案");
  expect(JSON.parse(String(fetch.mock.calls[1][1]?.body))).toMatchObject({
    vram_gib: 12.5, include_prequantized: false, include_experimental: true,
  });
  expect(screen.queryByRole("alert")).toBeNull();
});

it("flags over-budget and prequantized profiles, protects locked files and clears stale results", async () => {
  const recommendations: VramRecommendation[] = [profile, {
    ...profile, id: "qtip", label: "QTIP", prequantized_format: "qtip_1mad_v1_4bit", quant_mode: "qtip_4bit",
    fits_vram: false, tier: "best_effort_exceeds_budget", headroom_gib: -1, estimated_peak_vram_gib: 22.6,
  }];
  vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ ...plan, recommendations })));
  const { user } = openPlanner(true);
  await user.click(screen.getByRole("button", { name: "生成推荐方案" }));
  const card = await screen.findByRole("article", { name: "QTIP" });
  expect(card).toHaveTextContent(/超出预算.*-1 GiB.*qtip_1mad_v1_4bit/);
  expect(within(card).getByRole("button", { name: "应用到草稿" })).toBeDisabled();
  await user.click(screen.getByLabelText("包含预量化方案"));
  expect(screen.queryByRole("article")).toBeNull();
});

it("opens from the workspace toolbar and returns a dirty draft without saving or launching", async () => {
  const file = { path: "configs/imported/train.toml", label: "train.toml", method: "lora", methods_subdir: "imported", trainable: true };
  const writes: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input).split("?")[0];
    if (init?.method && init.method !== "GET") writes.push(path);
    if (path === endpoint) return jsonResponse(plan);
    if (path === "/api/config/file-groups") return jsonResponse([{ id: "imported", label: "导入配置", files: [file] }]);
    if (path === "/api/presets") return jsonResponse(["default"]);
    if (path === "/api/config/model-families") return jsonResponse({ items: [{ name: plan.model_family }] });
    if (path === "/api/config/raw") return jsonResponse({ file: file.path, content: "blocks_to_swap = 0", meta: file });
    if (path === "/api/config/merged") return jsonResponse({ model_family: plan.model_family, blocks_to_swap: 0 });
    if (path === "/api/training/gpus") return jsonResponse({ gpus: [] });
    return jsonResponse({ items: [], groups: [], presets: [] });
  }));
  useTrainingContextStore.setState({ configFile: file.path, preset: "default" });
  const user = userEvent.setup();
  renderInApp(<TrainingWorkspace />);
  const trigger = screen.getByRole("button", { name: "显存规划" });
  await waitFor(() => expect(trigger).toBeEnabled());
  await user.click(trigger);
  const dialog = screen.getByRole("dialog", { name: "显存规划" });
  await user.click(within(dialog).getByRole("button", { name: "生成推荐方案" }));
  await user.click(await within(dialog).findByRole("button", { name: "应用到草稿" }));
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(screen.getByText(/已将「BF16 Eager」应用到草稿/)).toBeVisible();
  expect(screen.getByRole("button", { name: "保存配置" })).toBeEnabled();
  expect(writes).toEqual([endpoint]);
});
