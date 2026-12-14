import { cleanup, fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import type { AnalysisDraft, CompareResult, WeightResult } from "./api";
import { WeightAnalysisPage } from "./WeightAnalysisPage";

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

function weight(name = "a&b.safetensors"): WeightResult {
  const spectral = { effective_rank: 2.75, stable_rank: 2, rank_90: 3, rank_95: 4, top1_energy_ratio: 0.4,
    rank_utilization: 0.625, singular_values_top8: [3, 2, 1] };
  const attention = { name: "main.q", branch: "main", block: 2, component: "attention", fro_norm: 2, rms: 0.5,
    shape: [4, 8], rank: 4, alpha: 8, spectral, contribution: 0.6, energy_contribution: 0.25 };
  return {
    ok: true, file: { name, path: "runs/a", abs_path: "/secret/model.safetensors" }, model_family: "anima",
    adapter_type: "DoRA", analysis_level: "partial", metadata: { dataset: "/secret/images", ss_output_name: "C:\\private\\output" },
    adapter_details: {
      dora: { kind: "dora", layer_count: 1, scale_stats: { count: 2, mean: 1.25, std: 0.25, min: 1, max: 1.5 },
        direction_norm_summary: { total_fro_norm: 3, mean_fro_norm: 3,
          top_layers: [{ name: "direction.q", block: 2, component: "attention", direction_fro_norm: 3, scale_mean: 1.25 }] } },
      moe: { kind: "moe", layer_count: 1, expert_count: 2, mean_expert_cosine: 0.82,
        experts: [{ index: 0, fro_norm: 2, layer_count: 1 }, { index: 1, fro_norm: 4, layer_count: 1 }],
        router_summary: { key_count: 0, router_keys_sample: [] } },
      vera: { kind: "vera", layer_count: 1, lambda_b_count: 1, lambda_d_count: 1, lambda_b_mean_abs: 0.25, lambda_d_mean_abs: 0.5 },
      reft: { kind: "reft", tensor_count: 2 },
    },
    summary: { depth_profile: { total_blocks: 28 }, block_count: 2, spectral_summary: { layer_count: 2, mean_effective_rank: 2.5,
      mean_stable_rank: 1.8, mean_rank_utilization: 0.625, mean_top1_energy_ratio: 0.4, median_rank_90: 3 } },
    layers: [attention, { ...attention, block: 20, name: "other.q", fro_norm: 8, rms: 2 },
      { ...attention, branch: "llm_adapter", name: "adapter.q", fro_norm: 7, rms: 3 },
      { ...attention, branch: "refiner", block: null, refiner_block: 1, name: "refiner.q", fro_norm: 5 },
      { block: 2, name: "main.zero", component: "mlp", status: "zero", fro_norm: 0, rms: 0 },
      { block: 2, name: "main.bad", component: "bad", status: "invalid_shape", error: "shape mismatch /secret/input" }],
    heatmap: { blocks: [2, 20], components: ["attention", "mlp"], matrix: [[2, 0], [8, 0]], max_value: 8, cells: [],
      branch_heatmaps: { llm_adapter: { blocks: [2], components: ["attention"], matrix: [[7]], max_value: 7, cells: [] } } },
    branch_heatmaps: { refiner: { blocks: [1], components: ["attention"], matrix: [[5]], max_value: 5, cells: [] } },
    block_summary: [{ block: 2, label: "2" }, { block: 20, label: "20" }], component_summary: [{ label: "attention" }],
    style_top20: [], character_top20: [],
  };
}

function comparison(): CompareResult {
  const pair = { name: "main.q", branch: "main", block: 2, component: "attention", match_status: "matched" as const,
    fro_a: 2, fro_b: 1, norm_delta: -1, delta_distance: 2.5, cosine_similarity: -0.5, rms_a: 1, rms_b: 2,
    relative_distance: 1.25, energy_share_delta: -0.3, reason: "" };
  return {
    ok: true, primary: weight(), comparison: weight("b.safetensors"),
    compatibility: { comparable: true, same_family: true, same_architecture: true, reason: "", base_model_match: "matched" },
    coverage: { matched: 2, only_a: 0, only_b: 0, incompatible: 0 },
    summary: { global_norm_a: 2, global_norm_b: 1, global_norm_delta: -1, global_distance: 2.5, global_cosine: -0.5,
      relative_distance: 1.25, mean_cosine: -0.5, flipped_layer_count: 1 },
    layers: [pair, { ...pair, name: "other.q", block: 20, cosine_similarity: 0.25 }], block_diff: [], component_diff: [],
    heatmap: { blocks: [2, 20], components: ["attention"], norm_delta_matrix: [[-1], [1]], distance_matrix: [[2.5], [2]],
      cosine_matrix: [[-0.5], [0.25]], status_matrix: [["matched"], ["matched"]], max_distance: 2.5, max_abs_norm_delta: 1 },
  };
}

const draft: AnalysisDraft = {
  ok: true, selective_lora: { supported: true, preset_name: "ablated", blocks: ["2"], strength: 0.5,
    scaling_note: "上下矩阵同时缩放，实际为平方缩放", cli_snippet: "--selective_lora ablated" },
  training_override: { toml_snippet: "network_reg_dims = [8]\nnetwork_reg_lrs = [0.0002]", notes: ["仅供实验"] },
};

async function setup(kind: "inspect" | "inspect-upload" | "compare" | "compare-upload" = "inspect") {
  const user = userEvent.setup();
  const posts = new Map<string, RequestInit>();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
    if (url === "/api/analysis/weights") return jsonResponse({ weights: [{ file: "a", name: "a", task_id: "job A" }], count: 1 });
    if (init.method === "POST") posts.set(url, init);
    if (url === "/api/analysis/draft") return jsonResponse(draft);
    if (url === `/api/analysis/${kind}`) return jsonResponse(kind.startsWith("compare") ? comparison() : weight());
    throw new Error(url);
  }));
  renderInApp(<WeightAnalysisPage />);
  await user.click(await screen.findByRole("button", { name: /设为 A/ }));
  await user.click(screen.getByLabelText(/深度谱分析/));
  if (kind.startsWith("compare")) await user.click(screen.getByLabelText("A/B 对比"));
  if (kind.endsWith("upload")) {
    const label = kind === "compare-upload" ? "上传权重 B文件" : "上传权重 A文件";
    await user.upload(screen.getByLabelText(label), new File(["data"], "local.safetensors"));
  } else if (kind === "compare") await user.type(screen.getByLabelText("权重 B路径"), "b");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await screen.findByRole("tab", { name: "热力图" });
  return { user, posts, body: posts.get(`/api/analysis/${kind}`)?.body };
}

const cell = (address: string) => screen.getByRole("cell", { name: new RegExp(`^Block ${address}`) });

it("requests spectral inspection, reports partial adapters and links to the source history", async () => {
  const { body } = await setup();
  expect(JSON.parse(String(body))).toEqual({ mode: "spectral", task_id: "job A", path: "a" });
  expect(screen.getByRole("link", { name: "查看训练历史" })).toHaveAttribute("href", "/history/job%20A");
  for (const [title, value] of [["平均有效秩", "2.5"], ["平均稳定秩", "1.8"], ["秩利用率", "62.5%"]]) {
    expect(screen.getByText(title).parentElement).toHaveTextContent(value);
  }
  const details = screen.getByRole("region", { name: "Adapter 分级详情" });
  for (const text of ["不代表完整 ΔW", "DoRA", "dora_scale", "1.25", "direction.q", "Hydra-MoE", "专家 1", "冗余度 0.82", "lambda_b", "ReFT"]) {
    expect(details).toHaveTextContent(text);
  }
});

it.each(["inspect-upload", "compare-upload"] as const)("sends spectral mode with %s multipart data", async kind => {
  const { body } = await setup(kind);
  expect((body as FormData).get("mode")).toBe("spectral");
});

it("distinguishes missing, zero and failed cells and switches metric, scale and nested branches", async () => {
  const { user } = await setup();
  expect(cell("2 / mlp")).toHaveClass("weight-heatmap-zero");
  expect(cell("2 / mlp")).toHaveTextContent("0");
  expect(cell("20 / mlp")).toHaveClass("weight-heatmap-missing");
  expect(cell("2 / bad")).toHaveClass("weight-heatmap-failed");
  await user.click(cell("2 / bad"));
  expect(screen.getByRole("dialog")).toHaveTextContent("shape mismatch");
  await user.keyboard("{Escape}");
  const metric = screen.getByLabelText("热力图指标");
  await user.selectOptions(metric, "rms");
  expect(cell("2 / attention")).toHaveTextContent("0.5");
  await user.selectOptions(screen.getByLabelText("热力图色阶"), "log1p");
  const intensity = Math.log1p(0.5) / Math.log1p(2);
  expect(cell("2 / attention").getAttribute("style")).toContain(`var(--primary) ${Math.round(10 + intensity * 48)}%`);
  await user.selectOptions(metric, "energy");
  expect(cell("2 / attention")).toHaveTextContent("25%");
  await user.selectOptions(metric, "有效秩");
  expect(cell("2 / attention")).toHaveTextContent("2.75");
  await user.selectOptions(metric, "norm");
  await user.selectOptions(screen.getByLabelText("热力图分支"), "llm_adapter");
  expect(cell("2 / attention")).toHaveTextContent("7");
  await user.selectOptions(screen.getByLabelText("热力图分支"), "refiner");
  await user.click(cell("1 / attention"));
  expect(screen.getByRole("dialog")).toHaveTextContent("refiner.q");
});

it("uses unsigned distance, signed delta and a fixed signed cosine scale and opens filtered differences", async () => {
  const { user, body } = await setup("compare");
  expect(JSON.parse(String(body)).mode).toBe("spectral");
  expect(cell("2 / attention").getAttribute("style")).toContain("var(--primary) 58%");
  const metric = screen.getByLabelText("差异热图指标");
  await user.selectOptions(metric, "delta");
  expect(cell("2 / attention").getAttribute("style")).toContain("var(--danger) 58%");
  await user.selectOptions(metric, "cosine");
  expect(cell("2 / attention").getAttribute("style")).toContain("var(--danger) 34%");
  expect(cell("20 / attention").getAttribute("style")).toContain("var(--primary) 22%");
  await user.selectOptions(screen.getByLabelText("热力图色阶"), "log1p");
  expect(cell("2 / attention").getAttribute("style")).toContain("var(--danger) 38%");
  await user.click(cell("2 / attention"));
  expect(screen.getByRole("dialog")).toHaveTextContent("真实距离 2.5");
  await user.click(screen.getByRole("button", { name: "在全部层中查看" }));
  expect(screen.getByLabelText("搜索差异层")).toHaveValue("Block 2 / attention / main");
  expect(screen.queryByText(/Block 20 · other.q/)).not.toBeInTheDocument();
  expect(screen.getByText(/Block 2 · main.q/)).toBeInTheDocument();
});

it("drills into matching layers, keeps Block selections in sync and generates editable CLI and TOML drafts", async () => {
  const { user, posts } = await setup();
  await user.click(cell("2 / attention"));
  const drawer = screen.getByRole("dialog");
  for (const text of ["main.q", "4 × 8", "4 / 8", "有效秩 2.75", "rank_90 3", "rank_95 4", "top1_energy_ratio 40%"])
    expect(drawer).toHaveTextContent(text);
  await user.click(within(drawer).getByLabelText("勾选加入实验草稿"));
  await user.click(within(drawer).getByText("在全部层中查看"));
  expect(screen.getByRole("tab", { name: "全部层" })).toHaveAttribute("aria-selected", "true");
  expect(screen.getByLabelText("搜索层名或组件")).toHaveValue("Block 2 / attention / main");
  expect(screen.getByText(/rank_95 4/)).toBeInTheDocument();
  expect(screen.queryByText(/adapter.q|main.zero|other.q/)).not.toBeInTheDocument();
  await user.click(screen.getByRole("tab", { name: "Block" }));
  expect(screen.getByLabelText("Block 2")).toBeChecked();
  await user.click(screen.getByLabelText("Block 20"));
  await user.click(screen.getByRole("tab", { name: "组件" }));
  await user.click(screen.getByText(/选择 Block/));
  await user.click(screen.getByLabelText("Block 20"));
  expect(screen.getByText(/已选 1 个 Block/)).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "生成消融 / 调参草稿" }));
  for (const [key, value] of [["strength", "0.5"], ["target_dim", "8"], ["target_lr", "0.0002"]]) {
    fireEvent.change(screen.getByLabelText(new RegExp(key)), { target: { value } });
  }
  await user.click(screen.getByRole("button", { name: "生成草稿" }));
  expect(await screen.findByText("--selective_lora ablated")).toBeInTheDocument();
  expect(JSON.parse(String(posts.get("/api/analysis/draft")?.body))).toEqual({ model_family: "anima", num_blocks: 28,
    selected_blocks: [2], branches: ["main"], strength: 0.5, target_dim: 8, target_lr: 0.0002 });
  expect(screen.getByRole("dialog")).toHaveTextContent("平方缩放");
  expect(screen.getByRole("dialog")).toHaveTextContent("network_reg_dims = [8] network_reg_lrs = [0.0002]");
  vi.spyOn(navigator.clipboard, "writeText").mockRejectedValue(new Error("unavailable"));
  await user.click(screen.getByRole("button", { name: "复制 CLI" }));
  expect(await screen.findByText(/手动复制/)).toBeInTheDocument();
});

it("downloads escaped SVG, current heatmap and filtered CSV without private paths", async () => {
  const { user } = await setup();
  const blobs: Blob[] = [];
  vi.spyOn(URL, "createObjectURL").mockImplementation(blob => { blobs.push(blob as Blob); return "blob:test"; });
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
  await user.selectOptions(screen.getByLabelText("热力图指标"), "rms");
  await user.click(screen.getByText("导出热力图 SVG"));
  await user.click(screen.getByText("导出筛选 CSV"));
  await user.click(screen.getByRole("tab", { name: "全部层" }));
  await user.type(screen.getByLabelText("搜索层名或组件"), "main.q");
  await user.click(screen.getByText("导出筛选 CSV"));
  await user.click(screen.getByText("导出分享 JSON"));
  await user.click(screen.getByLabelText("完整原始 JSON"));
  await user.click(screen.getByText("导出完整原始 JSON"));
  const [svg, heatmap, layers, share, raw] = await Promise.all(blobs.map(blob => blob.text()));
  expect(share).not.toMatch(/abs_path|\/secret\/|private/);
  expect(JSON.parse(raw).primary.file.abs_path).toBe("/secret/model.safetensors");
  const doc = new DOMParser().parseFromString(svg, "image/svg+xml");
  expect(doc.documentElement.tagName).toBe("svg");
  expect(doc.documentElement.textContent).toContain("a&b.safetensors");
  expect(doc.documentElement.textContent).toContain("RMS · 线性");
  expect(doc.querySelectorAll("rect").length).toBeGreaterThan(4);
  expect(heatmap).toContain('"attention","rms",0.5');
  expect(layers.split("\r\n")).toHaveLength(2);
  expect(layers).toContain("effective_rank");
  expect(layers).toContain("main.q");
  for (const content of [svg, heatmap, layers]) expect(content).not.toMatch(/abs_path|\/secret\/|other.q/);
});
