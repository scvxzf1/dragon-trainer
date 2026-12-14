import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { CacheGovernanceDrawer } from "./CacheGovernanceDrawer";
import { DataManagementPage } from "./DataManagementPage";
import type { CacheAuditResult, CacheCleanupPlan, CacheItem } from "./cacheAuditTypes";
import type { DataRoot } from "./dataManagementTypes";

const root: DataRoot = {
  id: "postprocessed-dataset", label: "后处理数据集", path: "post_image_dataset", access: "cleanup",
  size_state: "ready", size_bytes: 4096, file_count: 2, directory_count: 1,
};
const roots: DataRoot[] = [
  { ...root, id: "models", label: "模型", path: "models", access: "read_only" },
  { ...root, id: "dataset-cache", size_state: "unavailable" },
  { ...root, id: "project-output", label: "项目输出", path: "output", access: "cleanup" },
  { ...root, id: "image-dataset", label: "原始数据集", path: "image_dataset", access: "read_only" },
  root,
];
const item: CacheItem = {
  path: "leaf_anima_te.safetensors", status: "schema_drifted", reason: "corrupt_safetensors_header",
  kind: "te", family: "anima", size_bytes: 1024,
};
const plan: CacheCleanupPlan = {
  ok: true, root_id: root.id, path: "", cache_dir: root.path, active_family: "anima",
  plan_revision: "cache-v1:abc", categories: ["schema_drifted"], delete_count: 1,
  reclaimable_bytes: 1024, items: [item], expected_items: [item.path], blocked: [],
};
const mossItem: CacheItem = {
  ...item, family: "moss_image", path: "leaf_moss_image_te_nf4.safetensors", reason: "moss_quant_mismatch_nf4_expected_bf16",
};
const report: CacheAuditResult = {
  ok: true, root_id: root.id, path: "train", active_family: "moss_image", cache_dir: "train", image_dir: "source",
  total_cache_files: 2, total_cache_bytes: 4096, reclaimable_count: 1, reclaimable_bytes: 1024,
  by_status: {
    valid_active: { count: 1, bytes: 3072 }, schema_drifted: { count: 1, bytes: 1024 },
    foreign_family: { count: 0, bytes: 0 }, orphan_no_image: { count: 0, bytes: 0 },
  },
  by_family: { moss_image: { count: 2, bytes: 4096 } }, items: [mossItem], truncated: true,
};
const mossRequest = {
  root_id: root.id, path: "train", model_family: "moss_image", image_root_id: "image-dataset", image_path: "source",
  moss_te_quantization: "bf16", moss_max_token_length: 512,
};
const confirmedLabel = "我已核对并确认永久删除缓存";
const fetchMock = vi.fn<typeof fetch>();
const button = (name: string) => screen.getByRole("button", { name });
const checkbox = (name: string) => screen.getByRole("checkbox", { name });
const change = (label: RegExp, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

function setup() {
  const client = new QueryClient();
  const onClose = vi.fn();
  const onCompleted = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  render(<QueryClientProvider client={client}>
    <CacheGovernanceDrawer roots={roots} onClose={onClose} onCompleted={onCompleted} />
  </QueryClientProvider>);
  return { onClose, onCompleted };
}

function configureMoss() {
  change(/缓存相对子路径/, "train");
  change(/当前模型族/, "moss_image");
  change(/MOSS 文本编码器量化/, "bf16");
  change(/MOSS 最大 Token 长度/, "512");
  change(/源图对照目录/, "image-dataset");
  change(/源图相对子路径/, "source");
}

function expectPost(index: number, endpoint: string, request: object) {
  const [url, init] = fetchMock.mock.calls[index];
  expect(url).toBe(`/api/data-management/${endpoint}`);
  expect(init?.method).toBe("POST");
  expect(JSON.parse(String(init?.body))).toEqual(request);
}

async function preview(overrides: Partial<CacheCleanupPlan> = {}) {
  fetchMock.mockResolvedValueOnce(Response.json({ ...plan, ...overrides }));
  fireEvent.click(checkbox("格式或参数不匹配"));
  fireEvent.click(button("预览清理计划"));
  await screen.findByText(plan.plan_revision);
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  fetchMock.mockReset();
});

it("过滤不可用和非数据根，按 MOSS 参数巡检并展示统计和截断明细", async () => {
  setup();
  const select = screen.getByLabelText(/缓存根目录/);
  expect(select).toHaveValue(root.id);
  expect(within(select).getAllByRole("option")).toHaveLength(3);
  expect(within(screen.getByLabelText(/当前模型族/)).getAllByRole("option")).toHaveLength(5);
  expect(screen.queryByLabelText(/MOSS 最大 Token 长度/)).toBeNull();
  configureMoss();
  change(/MOSS 最大 Token 长度/, "0");
  expect(button("开始巡检")).toBeDisabled();
  change(/MOSS 最大 Token 长度/, "512");
  fetchMock.mockResolvedValueOnce(Response.json(report));
  fireEvent.click(button("开始巡检"));
  expect(await screen.findByText("共 2 个文件 · 4 KB")).toBeVisible();
  expectPost(0, "cache-audit", mossRequest);
  expect(screen.getByText("可清理 1 个 · 1 KB")).toBeVisible();
  expect(screen.getByLabelText("按状态分布")).toHaveTextContent("当前族有效1 个 · 3 KB");
  expect(screen.getByLabelText("按模型族分布")).toHaveTextContent("MOSS-Image2 个 · 4 KB");
  expect(screen.getByText(/巡检明细已截断/)).toBeVisible();
  expect(screen.getByLabelText("巡检文件")).toHaveTextContent(mossItem.path);
  change(/缓存根目录/, "image-dataset");
  expect(screen.queryByLabelText("巡检文件")).toBeNull();
  expect(button("开始巡检")).toBeEnabled();
  expect(screen.queryByText("预览清理计划")).toBeNull();
});

it("列出待删文件和活跃任务阻止项，禁止确认和删除", async () => {
  setup();
  expect(button("预览清理计划")).toBeDisabled();
  await preview({ blocked: [{ relative_path: "train", reason: "训练正在使用该目录" }] });
  expectPost(0, "cache-cleanup/preview", { root_id: root.id, path: "", model_family: "anima", categories: ["schema_drifted"] });
  expect(screen.getByText("待删除 1 个文件")).toBeVisible();
  expect(screen.getByText("预计释放 1 KB")).toBeVisible();
  expect(screen.getByLabelText("待删除文件")).toHaveTextContent(item.path);
  expect(screen.getByLabelText("清理阻止项")).toHaveTextContent("train · 训练正在使用该目录");
  expect(checkbox(confirmedLabel)).toBeDisabled();
  expect(button("确认永久删除缓存")).toBeDisabled();
});

it("空计划不可删除", async () => {
  setup();
  await preview({ delete_count: 0, reclaimable_bytes: 0, items: [], expected_items: [] });
  expect(checkbox(confirmedLabel)).toBeDisabled();
  expect(button("确认永久删除缓存")).toBeDisabled();
});

it("仅在确认后提交预览范围、类别、版本与完整路径列表", async () => {
  const { onCompleted, onClose } = setup();
  configureMoss();
  fireEvent.click(checkbox("其他模型族"));
  const categories = ["foreign_family", "schema_drifted"] as const;
  const expected = [item.path, mossItem.path];
  await preview({
    active_family: "moss_image", path: "train", categories: [...categories], expected_items: expected,
    items: [{ ...item, status: "foreign_family" }, mossItem], delete_count: 2, reclaimable_bytes: 2048,
  });
  expectPost(0, "cache-cleanup/preview", { ...mossRequest, categories });
  expect(button("确认永久删除缓存")).toBeDisabled();
  fireEvent.click(checkbox(confirmedLabel));
  expect(button("确认永久删除缓存")).toBeEnabled();
  fetchMock.mockResolvedValueOnce(Response.json({ ok: true, deleted_count: 2, freed_bytes: 2048, deleted_paths: expected }));
  fireEvent.click(button("确认永久删除缓存"));
  await vi.waitFor(() => expect(onClose).toHaveBeenCalledOnce());
  expectPost(1, "cache-cleanup", {
    ...mossRequest, categories, confirmed: true, plan_revision: plan.plan_revision, expected_items: expected,
  });
  expect(onCompleted).toHaveBeenCalledWith("已删除 2 个缓存文件，释放 2 KB");
});

it("修改范围或类别后丢弃预览，重新预览同一版本也须再次确认", async () => {
  setup();
  await preview();
  fireEvent.click(checkbox(confirmedLabel));
  fireEvent.click(checkbox("格式或参数不匹配"));
  expect(screen.queryByText(plan.plan_revision)).toBeNull();
  await preview();
  expect(checkbox(confirmedLabel)).not.toBeChecked();
  fireEvent.click(checkbox(confirmedLabel));
  change(/缓存相对子路径/, "another");
  expect(screen.queryByText(plan.plan_revision)).toBeNull();
  expect(screen.queryByRole("checkbox", { name: confirmedLabel })).toBeNull();
});

it("切换参数后忽略迟到的预览响应", async () => {
  setup();
  let resolveDeferred!: (value: Response) => void;
  const deferredPromise = new Promise<Response>((resolve) => { resolveDeferred = resolve; });
  fetchMock.mockReturnValueOnce(deferredPromise);
  fireEvent.click(checkbox("缺少源图"));
  fireEvent.click(button("预览清理计划"));
  await screen.findByText("正在预览");
  change(/当前模型族/, "z_image");
  await act(async () => resolveDeferred(Response.json(plan)));
  expect(screen.queryByText(plan.plan_revision)).toBeNull();
  expect(button("预览清理计划")).toBeEnabled();
});

it("清理冲突时展示错误，旧确认失效且不自动重试", async () => {
  setup();
  await preview();
  fireEvent.click(checkbox(confirmedLabel));
  fetchMock.mockResolvedValueOnce(Response.json({ ok: false, error: "计划已变更" }, { status: 409 }));
  fireEvent.click(button("确认永久删除缓存"));
  expect(await screen.findByRole("alert")).toHaveTextContent("计划已变更");
  expect(screen.queryByText(plan.plan_revision)).toBeNull();
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it("从数据管理页打开并完成清理，刷新目录并更新页面提示", async () => {
  const client = new QueryClient();
  const invalidate = vi.spyOn(client, "invalidateQueries");
  client.setQueryData(["data-management", "roots"], { ok: true, roots: [root] });
  client.setQueryData(["data-management", "root-scan", root.id], { ok: true, entries: [] });
  vi.stubGlobal("fetch", fetchMock);
  render(<QueryClientProvider client={client}><DataManagementPage /></QueryClientProvider>);
  fireEvent.click(button("五族缓存体检"));
  await preview();
  fireEvent.click(checkbox(confirmedLabel));
  fetchMock.mockResolvedValueOnce(Response.json({ ok: true, deleted_count: 1, freed_bytes: 1024 }))
    .mockImplementation(async () => Response.json({ ok: true, roots: [root], entries: [] }));
  fireEvent.click(button("确认永久删除缓存"));
  expect(await screen.findByText("已删除 1 个缓存文件，释放 1 KB")).toBeVisible();
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(invalidate).toHaveBeenCalledWith({ queryKey: ["data-management"] });
});
