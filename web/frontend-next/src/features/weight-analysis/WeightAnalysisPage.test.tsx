import { act, cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { WeightAnalysisPage } from "./WeightAnalysisPage";
import type { CompareResult, WeightResult } from "./api";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("inspects a selected safetensors file through the analysis API", async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [{ file: "output/a.safetensors", name: "a.safetensors" }], count: 1 });
    if (String(input) === "/api/analysis/inspect" && init?.method === "POST") return jsonResponse({ ok: true, file: { name: "a.safetensors", path: "output/a.safetensors" }, adapter_type: "lora", summary: { layer_count: 2, block_count: 1, total_energy: 1.5 }, layers: [{ block: 2 }, { block: null }], component_summary: [{ label: "attention", layer_count: 2, fro_norm: 1.2 }], block_summary: [], style_top20: [], character_top20: [], heatmap: { blocks: [2], components: ["attention"], matrix: [[1.2]], max_value: 1.2, cells: [{ block: 2, component: "attention", fro_norm: 1.2, layer_count: 1, top_layer: "layers_2_attention", intensity: 1 }] } });
    throw new Error(`Unexpected ${input}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await screen.findByText("a.safetensors", {}, { timeout: 10000 });
  await user.click(screen.getByRole("button", { name: "权重 A选择已有权重" }));
  expect(screen.getByRole("dialog", { name: "权重 A权重列表" })).toBeInTheDocument();
  await user.type(screen.getByRole("textbox", { name: "搜索权重 A权重" }), "a.safe");
  await user.click(within(screen.getByRole("dialog", { name: "权重 A权重列表" })).getByRole("button", { name: /a.safetensors/ }));
  expect(screen.getByRole("textbox", { name: "权重 A路径" })).toHaveValue("output/a.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  const heatmap = await screen.findByRole("region", { name: "区块 × 组件热力图" });
  expect(within(heatmap).getByRole("columnheader", { name: "attention" })).toBeInTheDocument();
  expect(within(heatmap).getByRole("cell", { name: /Block 2.*范数: 1.2/ })).toBeInTheDocument();
  expect(screen.getByText(/纳入 1\/2 层/)).toBeInTheDocument();
  await user.click(screen.getByRole("tab", { name: "组件" }));
  expect(screen.getByText("attention")).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledWith("/api/analysis/inspect", expect.objectContaining({ method: "POST" }));
});

it.each(["safetensors", "pt", "pth", "bin", "ckpt"])("accepts a local .%s weight file without exposing the native file input", async (extension) => {
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
    if (String(input) === "/api/analysis/inspect-upload" && init?.body instanceof FormData) {
      const name = (init.body.get("file") as File).name;
      return jsonResponse({ ok: true, file: { name, path: `uploaded://${name}` }, adapter_type: "lora", summary: { layer_count: 1 }, layers: [], component_summary: [], block_summary: [], style_top20: [], character_top20: [], heatmap: { blocks: [], components: [], matrix: [], max_value: 0, cells: [] } });
    }
    throw new Error(`Unexpected ${input}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  const name = `local.${extension}`;
  const input = screen.getByLabelText("上传权重 A文件");
  expect(input).toHaveAttribute("accept", ".safetensors,.pt,.pth,.bin,.ckpt");
  await user.upload(input, new File(["test"], name));
  expect(screen.getByRole("textbox", { name: "权重 A路径" })).toHaveValue(name);
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith("/api/analysis/inspect-upload", expect.objectContaining({ method: "POST" })));
  expect(await screen.findByText(/没有识别到带编号的 Block/)).toBeInTheDocument();
});

it("reports unsupported local weight extensions before sending", async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL) => String(input) === "/api/analysis/weights" ? jsonResponse({ weights: [], count: 0 }) : jsonResponse(resultPayload()));
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<WeightAnalysisPage />);
  await userEvent.setup({ applyAccept: false }).upload(screen.getByLabelText("上传权重 A文件"), new File(["test"], "unsupported.gguf"));
  expect(screen.getByRole("alert")).toHaveTextContent("不支持扩展名 .gguf");
  expect(screen.getByRole("alert")).toHaveTextContent(".safetensors、.pt、.pth、.bin、.ckpt");
  expect(screen.getByRole("textbox", { name: "权重 A路径" })).toHaveValue("");
  expect(fetcher).not.toHaveBeenCalledWith("/api/analysis/inspect-upload", expect.anything());
});

it("uses a shared color scale for both weights in comparison mode", async () => {
  const result = (name: string, value: number) => ({
    ok: true,
    file: { name, path: `output/${name}` },
    adapter_type: "LoRA",
    summary: { layer_count: 1, block_count: 1, total_energy: value ** 2 },
    layers: [{ block: 2 }],
    component_summary: [], block_summary: [], style_top20: [], character_top20: [],
    heatmap: { blocks: [2], components: ["attention"], matrix: [[value]], max_value: value, cells: [{ block: 2, component: "attention", fro_norm: value, layer_count: 1, top_layer: name, intensity: 1 }] },
  });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
    if (String(input) === "/api/analysis/compare" && init?.body) {
      return jsonResponse({ ...comparePayload(), primary: result("a.safetensors", 2), comparison: result("b.safetensors", 4) });
    }
    throw new Error(`Unexpected ${input}`);
  }));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "output/a.safetensors");
  await user.click(screen.getByRole("checkbox", { name: "A/B 对比" }));
  await user.type(screen.getByRole("textbox", { name: "权重 B路径" }), "output/b.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));

  await user.click(await screen.findByRole("button", { name: "并列" }));
  const first = await screen.findByRole("region", { name: "权重 A热力图" });
  const second = screen.getByRole("region", { name: "权重 B热力图" });
  expect(screen.getAllByText(/A\/B 共同最大值归一化/)).toHaveLength(2);
  expect(within(first).getByRole("cell").getAttribute("style")).toBe("background-color: color-mix(in srgb, var(--primary) 34%, var(--surface));");
  expect(within(second).getByRole("cell").getAttribute("style")).toBe("background-color: color-mix(in srgb, var(--primary) 58%, var(--surface));");
});

function resultPayload(name = "a.safetensors", overrides: Partial<WeightResult> = {}): WeightResult {
  return {
    ok: true, file: { name, path: `output/${name}`, abs_path: `/secret/${name}` }, adapter_type: "LoRA", model_family: "z_image",
    summary: { layer_count: 2, block_count: 1, total_energy: 1, global_fro_norm: 1, valid_layer_count: 1, zero_layer_count: 1, failed_layer_count: 0, heuristic_supported: false },
    layers: [{ name: "transformer.block.2.attention", block: 2, component: "attention", status: "valid", fro_norm: 1, rms: 0.5, contribution: 0.8, rank: 4, alpha: 8, shape: [4, 4] }, { name: "transformer.block.2.mlp", block: 2, component: "mlp", status: "zero", fro_norm: 0, rms: 0, contribution: 0.2 }],
    component_summary: [{ label: "attention", fro_norm: 1, contribution: 0.8 }], block_summary: [], style_top20: [{ rank: 1, name: "attention", block: 2, component: "attention", fro_norm: 1, contribution: 0.8, score: 0.7, reason: "high attention" }], character_top20: [],
    heatmap: { blocks: [2], components: ["attention"], matrix: [[1]], max_value: 1, cells: [] }, metadata: { ss_output_name: "test", private_dataset_path: "/secret/data" },
    export_safe_metadata: { ss_output_name: "test" }, ...overrides,
  };
}

it("passes selected task identity and clears it when path is edited", async () => {
  let inspectBody: Record<string, unknown> = {};
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [{ file: "output/a.safetensors", abs_path: "/weights/a.safetensors", name: "a.safetensors", task_id: "task-42" }], count: 1 });
    if (String(input) === "/api/analysis/inspect") { inspectBody = JSON.parse(String(init?.body)); return jsonResponse(resultPayload()); }
    throw new Error(`Unexpected ${input}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await screen.findByText("a.safetensors");
  await user.click(screen.getByRole("button", { name: "权重 A选择已有权重" }));
  await user.click(within(screen.getByRole("dialog", { name: "权重 A权重列表" })).getByRole("button", { name: /a.safetensors/ }));
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await screen.findByRole("tab", { name: "全部层" });
  expect(inspectBody).toEqual({ path: "/weights/a.safetensors", task_id: "task-42" });
  await user.clear(screen.getByRole("textbox", { name: "权重 A路径" }));
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "manual.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await waitFor(() => expect(inspectBody).toEqual({ path: "manual.safetensors" }));
});

it("rejects local uploads larger than 512 MiB before sending", async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL) => String(input) === "/api/analysis/weights" ? jsonResponse({ weights: [], count: 0 }) : jsonResponse(resultPayload()));
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<WeightAnalysisPage />);
  const file = new File(["x"], "large.safetensors");
  Object.defineProperty(file, "size", { value: 512 * 1024 * 1024 + 1 });
  await userEvent.setup().upload(screen.getByLabelText("上传权重 A文件"), file);
  expect(screen.getByRole("alert")).toHaveTextContent("超过 512 MiB");
  expect(screen.getByRole("textbox", { name: "权重 A路径" })).toHaveValue("");
  expect(fetcher).not.toHaveBeenCalledWith("/api/analysis/inspect-upload", expect.anything());
});

it("renders a numbered all-zero heatmap", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => String(input) === "/api/analysis/weights" ? jsonResponse({ weights: [], count: 0 }) : jsonResponse(resultPayload("zero.safetensors", { layers: [{ block: 0, status: "zero", fro_norm: 0 }], heatmap: { blocks: [0], components: ["attention"], matrix: [[0]], max_value: 0, cells: [] } }))));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "zero.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  expect(await screen.findByRole("region", { name: "区块 × 组件热力图" })).toBeInTheDocument();
  expect(screen.getByText(/检测到有效零值格子（全零 ΔW）/)).toBeInTheDocument();
});

it("keeps A when compare returns 404 and B inspection fails", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
    if (String(input) === "/api/analysis/compare") return jsonResponse({ error: "Not found" }, 404);
    const path = JSON.parse(String(init?.body)).path;
    return path.startsWith("b") ? jsonResponse({ ok: false, error: "B failed" }, 400) : jsonResponse(resultPayload());
  }));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "a.safetensors");
  await user.click(screen.getByRole("checkbox", { name: "A/B 对比" }));
  await user.type(screen.getByRole("textbox", { name: "权重 B路径" }), "b.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("权重 B 分析失败：B failed");
  expect(screen.getByText(/对比接口返回 404/)).toBeInTheDocument();
  expect(screen.getByText("z_image")).toBeInTheDocument();
  expect(screen.queryByText("B - A 总能量")).not.toBeInTheDocument();
});

it("shows B when A fails in a comparison after a 404 fallback", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
    if (String(input) === "/api/analysis/compare") return jsonResponse({ error: "Not found" }, 404);
    const path = JSON.parse(String(init?.body)).path;
    return path.startsWith("a") ? jsonResponse({ ok: false, error: "A failed" }, 400) : jsonResponse(resultPayload("b.safetensors"));
  }));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "a.safetensors");
  await user.click(screen.getByRole("checkbox", { name: "A/B 对比" }));
  await user.type(screen.getByRole("textbox", { name: "权重 B路径" }), "b.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("权重 A 分析失败：A failed");
  expect(screen.getByText(/权重 B · b.safetensors/)).toBeInTheDocument();
  expect(screen.getByRole("region", { name: "权重 B热力图" })).toBeInTheDocument();
});

it("discards an outdated result after source changes", async () => {
  let resolveFirst: ((response: Response) => void) | undefined;
  vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return Promise.resolve(jsonResponse({ weights: [], count: 0 }));
    if (JSON.parse(String(init?.body)).path === "old.safetensors") return new Promise<Response>(resolve => { resolveFirst = resolve; });
    return Promise.resolve(jsonResponse(resultPayload("new.safetensors")));
  }));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  const input = screen.getByRole("textbox", { name: "权重 A路径" });
  await user.type(input, "old.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await user.clear(input);
  await user.type(input, "new.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await screen.findByText(/权重 A · new.safetensors/);
  resolveFirst?.(jsonResponse(resultPayload("old.safetensors")));
  await waitFor(() => expect(screen.queryByText("old.safetensors", { selector: "h3" })).not.toBeInTheDocument());
});

it("filters layers and shows candidate details and non-Anima notice", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => String(input) === "/api/analysis/weights" ? jsonResponse({ weights: [], count: 0 }) : jsonResponse(resultPayload())));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "a.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await user.click(await screen.findByRole("tab", { name: "全部层" }));
  await user.type(screen.getByRole("textbox", { name: "搜索层名或组件" }), "attention");
  expect(screen.getByText("Block 2 · transformer.block.2.attention")).toBeInTheDocument();
  expect(screen.queryByText("Block 2 · transformer.block.2.mlp")).not.toBeInTheDocument();
  await user.click(screen.getByRole("tab", { name: "风格候选(启发式)" }));
  expect(screen.getByText(/仅基于 Anima 28 层经验/)).toBeInTheDocument();
  expect(screen.getByRole("columnheader", { name: "名次" })).toBeInTheDocument();
  expect(screen.getByRole("cell", { name: "high attention" })).toBeInTheDocument();
  expect(screen.getByRole("cell", { name: "0.7" })).toBeInTheDocument();
});

it("exports a share JSON without absolute paths or private metadata", async () => {
  let exported: Blob | undefined;
  vi.spyOn(URL, "createObjectURL").mockImplementation(blob => { exported = blob as Blob; return "blob:test"; });
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  const originalClick = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = vi.fn();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => String(input) === "/api/analysis/weights" ? jsonResponse({ weights: [], count: 0 }) : jsonResponse(resultPayload())));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "a.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await user.click(await screen.findByRole("button", { name: "导出分享 JSON" }));
  const text = await exported!.text();
  expect(text).not.toContain("/secret/");
  expect(text).not.toContain("private_dataset_path");
  expect(text).toContain("ss_output_name");
  HTMLAnchorElement.prototype.click = originalClick;
});

function comparePayload(): CompareResult {
  const group = { matched_count: 2, only_a: 1, only_b: 1, fro_a: 4, fro_b: 3, norm_delta: -1, delta_distance: 4.5, cosine_similarity: 0.2 };
  const matched = { name: "reverse", branch: "main", block: 2, component: "attn", match_status: "matched" as const,
    fro_a: 3, fro_b: 2, rms_a: 1, rms_b: 1, norm_delta: -1, delta_distance: 4, cosine_similarity: -0.25,
    relative_distance: 1.33, energy_share_delta: -0.1, reason: "" };
  const unmatched = { ...matched, delta_distance: null, cosine_similarity: null, relative_distance: null };
  return {
    ok: true, primary: resultPayload(), comparison: resultPayload("b.safetensors", { layers: [{ name: "layer-b" }] }),
    compatibility: { comparable: true, same_family: true, same_architecture: true, reason: "", base_model_match: "matched" },
    coverage: { matched: 2, only_a: 1, only_b: 1, incompatible: 1 },
    summary: { global_norm_a: 4, global_norm_b: 3, global_norm_delta: -1, global_distance: 4.5,
      global_cosine: 0.2, relative_distance: 1.125, mean_cosine: 0.25, flipped_layer_count: 1 },
    layers: [matched, { ...matched, name: "aligned", cosine_similarity: 0.75, delta_distance: 2, relative_distance: 2 },
      { ...unmatched, name: "left", match_status: "only_a", fro_b: null },
      { ...unmatched, name: "right", match_status: "only_b", fro_a: null },
      { ...unmatched, name: "invalid", match_status: "incompatible", reason: "shape mismatch" }],
    component_diff: [{ ...group, component: "attn", label: "Attention diff" }],
    block_diff: [{ ...group, block: 2, label: "Block 2 diff" }],
    heatmap: { blocks: [2], components: ["attn", "mlp"], norm_delta_matrix: [[-1, null]], distance_matrix: [[4.5, null]],
      cosine_matrix: [[0.2, null]], status_matrix: [["matched", "only_a"]], max_abs_norm_delta: 1, max_distance: 4.5 },
  };
}

const singleQuery = "/?task_a=job%20A&file_a=run%2Fa.safetensors";
const pairQuery = `${singleQuery}&task_b=job-B&file_b=b.safetensors`;

function setupAnalysis(response = () => jsonResponse(comparePayload())) {
  const weights = [
    { name: "a.safetensors", file: "run/a.safetensors", abs_path: "/private/a.safetensors", scope_label: "本任务", task_id: "job A" },
    { name: "b.safetensors", file: "b.safetensors", output_name: "输出 B", task_id: "job-B" },
  ];
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (input === "/api/analysis/weights") return jsonResponse({ weights, count: 2, truncated: true });
    if (input === "/api/analysis/inspect") return jsonResponse(resultPayload());
    if (input === "/api/analysis/compare" || input === "/api/analysis/compare-upload") return response();
    throw new Error(`Unexpected ${init?.method} ${input}`);
  });
  vi.stubGlobal("fetch", fetcher);
  const { router } = renderInApp(<WeightAnalysisPage />);
  const navigate = (query: string) => act(async () => { await router.navigate(query); });
  const posts = () => fetcher.mock.calls.filter(([, init]) => init?.method === "POST");
  return { navigate, posts, user: userEvent.setup() };
}

it("inspects A then compares once per history URL without substituting local paths", async () => {
  const { navigate, posts } = setupAnalysis();
  await navigate(singleQuery);
  await screen.findByRole("region", { name: "区块 × 组件热力图" });
  const first = { task_id: "job A", path: "run/a.safetensors" };
  expect(posts()[0][0]).toBe("/api/analysis/inspect");
  expect(JSON.parse(String(posts()[0][1]?.body))).toEqual(first);
  await navigate(pairQuery);
  const summary = within(await screen.findByRole("region", { name: "对比摘要" }));
  expect(screen.getByRole("checkbox", { name: "A/B 对比" })).toBeChecked();
  expect(screen.getByLabelText("权重 A路径")).toHaveValue(first.path);
  expect(screen.getByLabelText("权重 B路径")).toHaveValue("b.safetensors");
  expect(posts()).toHaveLength(2);
  expect(posts()[1][0]).toBe("/api/analysis/compare");
  expect(JSON.parse(String(posts()[1][1]?.body))).toEqual({ a: first, b: { task_id: "job-B", path: "b.safetensors" }, mode: "basic" });
  for (const [label, value] of [["全局真实距离", "4.5"], ["全局余弦", "0.2"], ["匹配覆盖率", "40%"], ["相对距离", "112.5%"], ["方向反转层数", "1"]]) {
    expect(summary.getByText(label).parentElement).toHaveTextContent(value);
  }
  expect(summary.getByText("2 / 1 / 1 / 1")).toBeInTheDocument();
});

it("shares A, B, difference and parallel views across heatmap, layers, components and blocks", async () => {
  const { navigate, user } = setupAnalysis();
  await navigate(pairQuery);
  const toolbar = within(await screen.findByRole("group", { name: "对比视图" }));
  const view = (name: string) => user.click(toolbar.getByRole("button", { name }));
  const tab = (name: string) => user.click(screen.getByRole("tab", { name }));
  expect(toolbar.getByRole("button", { name: "差异" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("cell", { name: /attn.*真实距离 4.5/ })).toHaveTextContent("4.5");
  expect(screen.getByRole("cell", { name: /mlp.*仅 A/ })).toHaveTextContent("—");
  await user.selectOptions(screen.getByLabelText("差异热图指标"), "delta");
  expect(screen.getByRole("cell", { name: /attn.*范数差值/ })).toHaveTextContent("-1");
  await view("A");
  expect(screen.getByRole("region", { name: "权重 A热力图" })).toBeInTheDocument();
  expect(screen.queryByRole("region", { name: "权重 B热力图" })).not.toBeInTheDocument();
  await view("B");
  await tab("全部层");
  expect(screen.getByText(/layer-b/)).toBeInTheDocument();
  await view("并列");
  expect(screen.getAllByRole("table")).toHaveLength(2);
  await view("差异");
  expect(screen.getAllByRole("row")[1]).toHaveTextContent("reverse");
  await user.selectOptions(screen.getByLabelText("差异层排序"), "relative_distance");
  expect(screen.getAllByRole("row")[1]).toHaveTextContent("aligned");
  await user.click(screen.getByRole("button", { name: /方向反转/ }));
  expect(screen.getAllByRole("row")).toHaveLength(2);
  expect(screen.getByText(/Block 2 · reverse/)).toBeInTheDocument();
  for (const [name, layer] of [["仅 A", "left"], ["仅 B", "right"], ["不兼容", "invalid"]]) {
    await user.click(screen.getByRole("button", { name }));
    expect(screen.getAllByRole("row")[1]).toHaveTextContent(layer);
  }
  await tab("组件");
  expect(screen.getByText("Attention diff")).toBeInTheDocument();
  await tab("Block");
  expect(screen.getByText("Block 2 diff")).toBeInTheDocument();
});

it("keeps recent choices and grouped search available and swaps task identities", async () => {
  const { user, posts } = setupAnalysis();
  await user.click(screen.getByRole("checkbox", { name: "A/B 对比" }));
  const recent = within(screen.getByRole("complementary", { name: "最近权重" }));
  await user.click(await recent.findByRole("button", { name: /a.safetensors.*设为 A/ }));
  await user.click(recent.getAllByRole("button", { name: "设为 B" })[1]);
  await user.click(screen.getByLabelText("权重 A选择已有权重"));
  const dialog = within(screen.getByRole("dialog"));
  expect(dialog.getByRole("group", { name: "本任务 · job A" })).toBeInTheDocument();
  expect(dialog.getByRole("group", { name: "输出 B · job-B" })).toBeInTheDocument();
  expect(dialog.getByText(/列表已截断/)).toBeInTheDocument();
  await user.keyboard("{Enter}{Escape}");
  expect(posts()).toHaveLength(0);
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await screen.findByText("全局真实距离");
  await user.click(screen.getByRole("button", { name: /交换 A\/B/ }));
  expect(screen.queryByText("全局真实距离")).not.toBeInTheDocument();
  expect(screen.getByLabelText("权重 A路径")).toHaveValue("b.safetensors");
  expect(screen.getByLabelText("权重 B路径")).toHaveValue("/private/a.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  expect(JSON.parse(String(posts()[1][1]?.body))).toMatchObject({ a: { task_id: "job-B" }, b: { task_id: "job A" } });
});

it("posts mixed uploads as multipart in either direction and warns on incompatible families", async () => {
  const payload = comparePayload();
  payload.compatibility = { comparable: false, reason: "family mismatch", same_family: false, same_architecture: false, base_model_match: "mismatch" };
  const { navigate, user, posts } = setupAnalysis(() => jsonResponse(payload));
  await navigate(singleQuery);
  await user.click(screen.getByRole("checkbox", { name: "A/B 对比" }));
  const file = new File(["test"], "upload.safetensors");
  await user.upload(screen.getByLabelText("上传权重 B文件"), file);
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  expect(await screen.findByRole("alert")).toHaveTextContent(/不可比.*跨模型族.*底座模型不匹配.*family mismatch/);
  expect(screen.getByRole("button", { name: "差异" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "并列" })).toHaveAttribute("aria-pressed", "true");
  expect(posts()[1][0]).toBe("/api/analysis/compare-upload");
  expect(Object.fromEntries(posts()[1][1]?.body as FormData)).toEqual({ path_a: "run/a.safetensors", task_id_a: "job A", file_b: file, mode: "basic" });
  await user.click(screen.getByRole("button", { name: /交换 A\/B/ }));
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  expect(Object.fromEntries(posts()[2][1]?.body as FormData)).toEqual({ file_a: file, path_b: "run/a.safetensors", task_id_b: "job A", mode: "basic" });
});

it.each([400, 500])("surfaces compare HTTP %s without inspecting either side", async status => {
  const { navigate, posts } = setupAnalysis(() => jsonResponse({ error: "compare failed" }, status));
  await navigate(pairQuery);
  expect(await screen.findByRole("alert")).toHaveTextContent("A/B 对比失败：compare failed");
  expect(posts().map(([url]) => url)).toEqual(["/api/analysis/compare"]);
});
