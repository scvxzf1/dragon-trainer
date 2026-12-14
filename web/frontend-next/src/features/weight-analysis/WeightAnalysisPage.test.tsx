import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { WeightAnalysisPage } from "./WeightAnalysisPage";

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

it("accepts a local safetensors file without exposing the native file input", async () => {
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
    if (String(input) === "/api/analysis/inspect-upload" && init?.body instanceof FormData) return jsonResponse({ ok: true, file: { name: "local.safetensors", path: "uploaded://local.safetensors" }, adapter_type: "lora", summary: { layer_count: 1 }, layers: [], component_summary: [], block_summary: [], style_top20: [], character_top20: [], heatmap: { blocks: [], components: [], matrix: [], max_value: 0, cells: [] } });
    throw new Error(`Unexpected ${input}`);
  });
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.upload(screen.getByLabelText("上传权重 A文件"), new File(["test"], "local.safetensors"));
  expect(screen.getByRole("textbox", { name: "权重 A路径" })).toHaveValue("local.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith("/api/analysis/inspect-upload", expect.objectContaining({ method: "POST" })));
  expect(await screen.findByText(/没有识别到带编号的 Block/)).toBeInTheDocument();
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
    if (String(input) === "/api/analysis/inspect" && init?.body) {
      const path = JSON.parse(String(init.body)).path as string;
      return jsonResponse(path === "output/a.safetensors" ? result("a.safetensors", 2) : result("b.safetensors", 4));
    }
    throw new Error(`Unexpected ${input}`);
  }));
  renderInApp(<WeightAnalysisPage />);
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "权重 A路径" }), "output/a.safetensors");
  await user.click(screen.getByRole("checkbox", { name: "A/B 对比" }));
  await user.type(screen.getByRole("textbox", { name: "权重 B路径" }), "output/b.safetensors");
  await user.click(screen.getByRole("button", { name: "开始分析" }));

  const first = await screen.findByRole("region", { name: "权重 A热力图" });
  const second = screen.getByRole("region", { name: "权重 B热力图" });
  expect(screen.getAllByText(/A\/B 共同最大值归一化/)).toHaveLength(2);
  expect(within(first).getByRole("cell").getAttribute("style")).toBe("background-color: color-mix(in srgb, var(--primary) 34%, var(--surface));");
  expect(within(second).getByRole("cell").getAttribute("style")).toBe("background-color: color-mix(in srgb, var(--primary) 58%, var(--surface));");
});

function resultPayload(name = "a.safetensors", overrides: Record<string, unknown> = {}) {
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

it("keeps a successful side when the comparison request fails", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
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
  expect(screen.getByText("z_image")).toBeInTheDocument();
  expect(screen.queryByText("B - A 总能量")).not.toBeInTheDocument();
});

it("shows B when A fails in a comparison", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/analysis/weights") return jsonResponse({ weights: [], count: 0 });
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
