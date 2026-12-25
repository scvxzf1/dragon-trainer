import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { jsonResponse } from "../../test/renderInApp";
import { HistoryPage } from "./HistoryPage";
import { HistoryDetailPage } from "./HistoryDetailPage";
import { rememberHistoryTask, resetHistorySelection } from "./historyNavigation";
import { runHistoryDragConfirmation } from "./HistoryDrag";
import { batchUpdateHistoryTasks } from "./api";

const originalScrollIntoView = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "scrollIntoView");
const originalVisibilityState = Object.getOwnPropertyDescriptor(document, "visibilityState");

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  resetHistorySelection();
  vi.restoreAllMocks();
  if (originalVisibilityState) Object.defineProperty(document, "visibilityState", originalVisibilityState);
  else Reflect.deleteProperty(document, "visibilityState");
  if (originalScrollIntoView) Object.defineProperty(HTMLElement.prototype, "scrollIntoView", originalScrollIntoView);
  else delete (HTMLElement.prototype as Partial<HTMLElement>).scrollIntoView;
  vi.unstubAllGlobals();
});

it("rechecks cached history on mount while it is still inside the stale window", async () => {
  const fetcher = vi.fn(async () => jsonResponse({
    tasks: [{ id: "fresh", name: "Fresh from server", job: "training", state: "idle", archived: false }],
    total: 1,
    next_cursor: null,
  }));
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (String(input).startsWith("/api/training/history?")) return fetcher();
    throw new Error(`Unexpected request: ${String(input)}`);
  }));
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 15_000 } },
  });
  client.setQueryData(["training-history", "list", 200, ""], {
    pages: [{ tasks: [{ id: "cached", name: "Cached history", job: "training", state: "idle", archived: false }], total: 1, next_cursor: null }],
    pageParams: [""],
  });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);

  expect(await screen.findByRole("link", { name: /Fresh from server/ })).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledTimes(1);
});

it("refreshes active history only while visible and stops after the task terminates", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  let historyCalls = 0;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (url.startsWith("/api/training/history?")) {
      historyCalls += 1;
      const active = historyCalls === 1;
      return jsonResponse({
        tasks: [{
          id: "active-task",
          name: active ? "Active task" : "Completed task",
          job: "training",
          state: active ? "running" : "idle",
          archived: false,
          log_count: active ? 3 : 8,
          metric_count: active ? 1 : 4,
        }, ...(active ? [{ id: "gone", name: "Removed task", job: "training", state: "idle" }] : [])],
        total: active ? 2 : 1,
        next_cursor: null,
      });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  expect(await screen.findByRole("link", { name: /Active task/ })).toBeInTheDocument();

  expect(screen.getByText(/3 日志/)).toBeInTheDocument();
  expect(screen.getByText(/1 指标/)).toBeInTheDocument();
  fireEvent.click(screen.getByLabelText("选择 Active task"));
  fireEvent.click(screen.getByLabelText("选择 Removed task"));
  expect(screen.getByText("已选 2 项")).toBeInTheDocument();

  Object.defineProperty(document, "visibilityState", { configurable: true, value: "hidden" });
  act(() => document.dispatchEvent(new Event("visibilitychange")));
  expect(historyCalls).toBe(1);
  act(() => { vi.advanceTimersByTime(15_000); });
  expect(historyCalls).toBe(1);

  Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
  act(() => document.dispatchEvent(new Event("visibilitychange")));
  act(() => { vi.advanceTimersByTime(14_999); });
  expect(historyCalls).toBe(1);
  act(() => { vi.advanceTimersByTime(1); });
  await waitFor(() => expect(historyCalls).toBe(2));
  expect(await screen.findByRole("link", { name: /Completed task/ })).toBeInTheDocument();
  expect(screen.getByText("已选 1 项")).toBeInTheDocument();
  expect(screen.getByLabelText("选择 Completed task")).toBeChecked();
  expect(screen.queryByText("已刷新历史记录，当前列表已核对。")).not.toBeInTheDocument();
  expect(screen.getByText(/8 日志/)).toBeInTheDocument();
  expect(screen.getByText(/4 指标/)).toBeInTheDocument();
  expect(historyCalls).toBe(2);
  act(() => { vi.advanceTimersByTime(15_000); });
  expect(historyCalls).toBe(2);
});

it("pauses automatic refresh for batch confirmation and runtime delete preview", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  const activeTask = { id: "active-task", name: "Active task", job: "training", state: "running", archived: false };
  let historyCalls = 0;
  const batchPayloads: Record<string, unknown>[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      return jsonResponse({ ok: true, dry_run: true, task_count: 1, runtime_dir_count: 0, tasks: [activeTask], runtime_dirs: [], blocked: [] });
    }
    if (url.startsWith("/api/training/history?")) {
      historyCalls += 1;
      return jsonResponse({ tasks: [activeTask], total: 1, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Active task" }));
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  act(() => { vi.advanceTimersByTime(15_000); });
  expect(historyCalls).toBe(1);
  expect(screen.getByRole("dialog", { name: "归档历史记录" })).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "取消" }));
  await user.click(screen.getByRole("button", { name: "删除记录及运行目录" }));
  await within(await screen.findByRole("dialog", { name: "彻底删除历史与运行目录" })).findByText("Active task", { selector: "strong" });
  expect(batchPayloads).toEqual([{ action: "delete", task_ids: ["active-task"], delete_runtime_dirs: true, dry_run: true }]);

  act(() => { vi.advanceTimersByTime(15_000); });
  expect(historyCalls).toBe(1);
  expect(screen.getByRole("button", { name: "确认彻底删除" })).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "取消" }));
  act(() => { vi.advanceTimersByTime(15_000); });
  await waitFor(() => expect(historyCalls).toBe(2));
});

it("keeps individual cleanup failures through invalidation until the result is dismissed", async () => {
  const task = { id: "one", name: "Run one", job: "training", state: "idle" };
  const refreshed = deferred<Response>();
  let reads = 0;
  let confirmations = 0;
  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("collections/settings")) return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url.includes("history?")) return ++reads === 1 ? jsonResponse({ tasks: [task] }) : refreshed.promise;
    if (url.endsWith("history/batch")) {
      if (JSON.parse(String(init?.body)).dry_run) return jsonResponse({
        ok: true, dry_run: true, tasks: [task], task_count: 1, blocked: [],
        runtime_dirs: [{ path: "runs/one", status: "ready" }], runtime_dir_count: 1,
      });
      confirmations++;
      return jsonResponse({
        ok: true, deleted_task_ids: ["one"], runtime_cleanup_errors: { "runs/one": "目录占用" },
        cleanup_errors: { "history/one": "历史清理失败" },
      });
    }
    throw new Error(`Unexpected request: ${url}`);
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  fireEvent.click(await screen.findByLabelText("选择 Run one"));
  fireEvent.click(screen.getByText("删除记录及运行目录"));
  await screen.findByText("runs/one");
  fireEvent.click(screen.getByLabelText("我已核对上述列表，并确认永久删除"));
  fireEvent.click(screen.getByText("确认彻底删除"));
  await screen.findByText("刷新中");
  expect(screen.getByText("目录占用")).toBeInTheDocument();
  await act(async () => refreshed.resolve(jsonResponse({ tasks: [] })));
  await screen.findByText("没有匹配的历史记录。");
  const result = screen.getByRole("region", { name: "删除结果" });
  expect(result).toHaveTextContent("runs/one目录占用");
  expect(result).toHaveTextContent("history/one历史清理失败");
  expect(confirmations).toBe(1);
  fireEvent.click(screen.getByRole("button", { name: "完成" }));
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
});

it("rejects a captured drag confirmation after its selection scope changes", async () => {
  const batchPayloads: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    throw new Error(`Unexpected request: ${String(input)}`);
  }));

  const capturedScope = "client:alpha";
  const currentScope = "client:beta";
  const staleConfirmation = () =>
    runHistoryDragConfirmation(capturedScope, currentScope, false, () => {
      void batchUpdateHistoryTasks({ action: "set_group", task_ids: ["alpha"], group: "target" });
    });

  expect(staleConfirmation()).toBe(false);
  await Promise.resolve();
  expect(batchPayloads).toEqual([]);
});

it("returns from a task detail to the filtered list and restores its task anchor", async () => {
  const task = {
    id: "task-1",
    name: "Needle training",
    job: "training",
    state: "error",
    archived: false,
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (url === "/api/training/history/task-1") {
      return jsonResponse({ task, metrics: [] });
    }
    if (url.startsWith("/api/training/history?")) {
      return jsonResponse({ tasks: [task], total: 1, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));

  const scrollIntoView = vi.fn();
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
    configurable: true,
    value: scrollIntoView,
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    { path: "/history", element: <HistoryPage /> },
    { path: "/history/:taskId", element: <HistoryDetailPage /> },
  ], { initialEntries: ["/history?q=needle&state=error&layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);

  await userEvent.setup().click(await screen.findByRole("checkbox", { name: "选择 Needle training" }));
  await userEvent.setup().click(screen.getByRole("link", { name: /Needle training/ }));
  expect(await screen.findByRole("heading", { name: "Needle training" })).toBeInTheDocument();
  await userEvent.setup().click(screen.getByRole("link", { name: "返回历史" }));

  await waitFor(() => expect(router.state.location.pathname).toBe("/history"));
  expect(router.state.location.search).toContain("q=needle");
  expect(router.state.location.search).toContain("state=error");
  expect(router.state.location.search).toContain("anchor=task-1");
  await waitFor(() => expect(scrollIntoView).toHaveBeenCalled());
  expect(screen.getByRole("link", { name: /Needle training/ })).toBeInTheDocument();
  expect(screen.getByRole("combobox", { name: "状态" })).toHaveValue("error");
  expect(screen.getByRole("checkbox", { name: "选择 Needle training" })).toBeChecked();
});

it("keeps cross-page selection during refresh and disables batch actions while fetching", async () => {
  const tasks = [
    { id: "task-1", name: "First training", job: "training", state: "idle", archived: false },
    { id: "task-2", name: "Second training", job: "training", state: "idle", archived: false },
  ];
  const refreshedSecond = deferred<Response>();
  let firstPageReads = 0;
  const batchPayloads: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    if (url.startsWith("/api/training/history?")) {
      const parsed = new URL(url, "http://localhost");
      if (parsed.searchParams.get("cursor") === "next") {
        if (firstPageReads > 1) return refreshedSecond.promise;
        return jsonResponse({ tasks: [tasks[1]], total: 2, next_cursor: null });
      }
      firstPageReads += 1;
      return jsonResponse({ tasks: [tasks[0]], total: 2, next_cursor: "next" });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 First training" }));
  await user.click(screen.getByRole("button", { name: "载入更多记录" }));
  await screen.findByRole("checkbox", { name: "选择 Second training" });
  await user.click(screen.getByRole("checkbox", { name: "选择 Second training" }));
  expect(screen.getByText("已选 2 项")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "刷新" }));
  await waitFor(() => expect(firstPageReads).toBe(2));
  expect(screen.getByRole("button", { name: "归档已选" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "刷新中" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "刷新中" }));
  expect(firstPageReads).toBe(2);
  expect(screen.queryByText("已刷新历史记录，当前列表已核对。")).not.toBeInTheDocument();
  await act(async () => refreshedSecond.resolve(jsonResponse({ tasks: [tasks[1]], total: 2, next_cursor: null })));
  await waitFor(() => expect(screen.getByRole("button", { name: "归档已选" })).toBeEnabled());
  expect(screen.getByText("已刷新历史记录，当前列表已核对。")).toBeInTheDocument();
  expect(screen.getByText("已选 2 项")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(batchPayloads).toEqual([{ action: "archive", task_ids: ["task-1", "task-2"] }]));
});

it("clears unverified selection after refresh failure and allows a retry", async () => {
  const task = { id: "task-1", name: "Retriable task", job: "training", state: "idle", archived: false };
  const failedRefresh = deferred<Response>();
  const batchPayloads: unknown[] = [];
  let reads = 0;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    if (url.startsWith("/api/training/history?")) {
      reads += 1;
      if (reads === 2) return failedRefresh.promise;
      return jsonResponse({ tasks: [task], total: 1, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Retriable task" }));
  await user.click(screen.getByRole("button", { name: "刷新" }));
  await waitFor(() => expect(reads).toBe(2));
  await act(async () => failedRefresh.resolve(new Response("failure", { status: 500 })));
  await waitFor(() => expect(screen.queryByText("已选 1 项")).not.toBeInTheDocument());
  expect(screen.getByText(/已清除无法核对的选择/)).toBeInTheDocument();
  expect(screen.queryByText("已刷新历史记录，当前列表已核对。")).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: "刷新" })).toBeEnabled();
  await user.click(screen.getByRole("button", { name: "刷新" }));
  await waitFor(() => expect(reads).toBe(3));
  await user.click(await screen.findByRole("checkbox", { name: "选择 Retriable task" }));
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(batchPayloads).toEqual([{ action: "archive", task_ids: ["task-1"] }]));
});

it("clears selection when the refreshed second page fails", async () => {
  const first = { id: "first", name: "First page task", job: "training", state: "idle", archived: false };
  const second = { id: "second", name: "Second page task", job: "training", state: "idle", archived: false };
  const failedPage = deferred<Response>();
  let rootReads = 0;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url.startsWith("/api/training/history?")) {
      const cursor = new URL(url, "http://localhost").searchParams.get("cursor");
      if (cursor === "next") return rootReads > 1 ? failedPage.promise : jsonResponse({ tasks: [second], total: 2, next_cursor: null });
      rootReads += 1;
      return jsonResponse({ tasks: [first], total: 2, next_cursor: "next" });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 First page task" }));
  await user.click(screen.getByRole("button", { name: "载入更多记录" }));
  await user.click(await screen.findByRole("checkbox", { name: "选择 Second page task" }));
  await user.click(screen.getByRole("button", { name: "刷新" }));
  await waitFor(() => expect(rootReads).toBe(2));
  expect(screen.getByRole("button", { name: "刷新中" })).toBeDisabled();
  await act(async () => failedPage.resolve(new Response("failure", { status: 500 })));
  await waitFor(() => expect(screen.queryByText("已选 2 项")).not.toBeInTheDocument());
  expect(screen.getByText(/已清除无法核对的选择/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "刷新" })).toBeEnabled();
});

it("does not apply an old refresh result after switching server search", async () => {
  const alpha = { id: "alpha", name: "Alpha task", job: "training", state: "idle", archived: false };
  const beta = { id: "beta", name: "Beta task", job: "training", state: "idle", archived: false };
  const oldRefresh = deferred<Response>();
  const batchPayloads: unknown[] = [];
  let alphaReads = 0;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    if (url.startsWith("/api/training/history?")) {
      if (new URL(url, "http://localhost").searchParams.get("q") === "alpha") {
        alphaReads += 1;
        return alphaReads === 2 ? oldRefresh.promise : jsonResponse({ tasks: [alpha], total: 1, next_cursor: null });
      }
      return jsonResponse({ tasks: [beta], total: 1, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?q=alpha&layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Alpha task" }));
  await user.click(screen.getByRole("button", { name: "刷新" }));
  await waitFor(() => expect(alphaReads).toBe(2));
  fireEvent.change(screen.getByRole("searchbox", { name: "搜索历史记录" }), { target: { value: "beta" } });
  await user.click(await screen.findByRole("checkbox", { name: "选择 Beta task" }));
  await act(async () => oldRefresh.resolve(jsonResponse({ tasks: [alpha], total: 1, next_cursor: null })));
  expect(screen.getByRole("checkbox", { name: "选择 Beta task" })).toBeChecked();
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(batchPayloads).toEqual([{ action: "archive", task_ids: ["beta"] }]));
});

it("reconciles selection when refresh ends before the previously loaded page depth", async () => {
  const tasks = [
    { id: "task-1", name: "Still here", job: "training", state: "idle", archived: false },
    { id: "task-2", name: "Middle task", job: "training", state: "idle", archived: false },
    { id: "task-3", name: "Removed task", job: "training", state: "idle", archived: false },
  ];
  let refreshed = false;
  let releaseRefresh!: () => void;
  const batchPayloads: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    if (url.startsWith("/api/training/history?")) {
      const cursor = new URL(url, "http://localhost").searchParams.get("cursor");
      if (!cursor && refreshed) await new Promise<void>((resolve) => { releaseRefresh = resolve; });
      if (cursor === "third") return jsonResponse({ tasks: [tasks[2]], total: 3, next_cursor: null });
      if (cursor === "second") return jsonResponse({ tasks: [tasks[1]], total: refreshed ? 2 : 3, next_cursor: refreshed ? null : "third" });
      return jsonResponse({ tasks: [tasks[0]], total: refreshed ? 2 : 3, next_cursor: "second" });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Still here" }));
  await user.click(screen.getByRole("button", { name: "载入更多记录" }));
  await screen.findByRole("checkbox", { name: "选择 Middle task" });
  await user.click(screen.getByRole("checkbox", { name: "选择 Middle task" }));
  await user.click(screen.getByRole("button", { name: "载入更多记录" }));
  await user.click(await screen.findByRole("checkbox", { name: "选择 Removed task" }));
  refreshed = true;
  await user.click(screen.getByRole("button", { name: "刷新" }));
  expect(screen.getByRole("button", { name: "归档已选" })).toBeDisabled();
  await waitFor(() => expect(releaseRefresh).toBeDefined());
  releaseRefresh();
  await waitFor(() => expect(screen.getByText("已选 2 项")).toBeInTheDocument());
  expect(screen.getByRole("checkbox", { name: "选择 Still here" })).toBeChecked();
  expect(screen.getByRole("checkbox", { name: "选择 Middle task" })).toBeChecked();
  expect(screen.getByRole("button", { name: "归档已选" })).toBeEnabled();
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(batchPayloads).toEqual([{ action: "archive", task_ids: ["task-1", "task-2"] }]));
});

it("clears selected tasks when switching config groups", async () => {
  const tasks = [
    { id: "task-a", name: "Alpha task", job: "training", state: "idle", archived: false, group: "project", history_group_key: "alpha", history_group_label: "Alpha config with a very long name that should stay on one line" },
    { id: "task-b", name: "Beta task", job: "training", state: "idle", archived: false, group: "project", history_group_key: "beta", history_group_label: "Beta config" },
  ];
  const batchPayloads: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: ["project"], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    if (url.startsWith("/api/training/history?")) return jsonResponse({ tasks, total: 2, next_cursor: null });
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?layout=list&collection=project"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await screen.findByRole("button", { name: "Beta config" });
  expect(screen.queryByRole("button", { name: /上移集合|下移集合|上移配置分组|下移配置分组/ })).not.toBeInTheDocument();
  expect(document.querySelector(".object-library .history-drag-handle, .history-config-groups .history-drag-handle")).toBeNull();
  expect(screen.getByTitle("Alpha config with a very long name that should stay on one line")).toBeInTheDocument();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Alpha task" }));
  await user.click(screen.getByRole("button", { name: "Beta config" }));
  expect(screen.queryByText("已选 1 项")).not.toBeInTheDocument();
  await user.click(screen.getByRole("checkbox", { name: "选择 Beta task" }));
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(batchPayloads).toEqual([{ action: "archive", task_ids: ["task-b"] }]));
});

it("keeps the active collection and selection through a same-scope SPA detail round trip", async () => {
  const task = { id: "task-back", name: "Back navigation", job: "training", state: "idle", archived: false, group: "project" };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: ["project"], config_group_order: {} });
    if (url === "/api/training/history/task-back") return jsonResponse({ task, metrics: [] });
    if (url.startsWith("/api/training/history?")) return jsonResponse({ tasks: [task], total: 1, next_cursor: null });
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    { path: "/history", element: <HistoryPage /> },
    { path: "/history/:taskId", element: <HistoryDetailPage /> },
  ], { initialEntries: ["/history?layout=list&collection=project"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Back navigation" }));
  await user.click(screen.getByRole("link", { name: /Back navigation/ }));
  await screen.findByRole("heading", { name: "Back navigation" });
  await router.navigate(-1);
  expect(await screen.findByRole("checkbox", { name: "选择 Back navigation" })).toBeChecked();
  expect(router.state.location.search).toContain("collection=project");
  expect(screen.getByRole("combobox", { name: "任务集合" })).toHaveValue("project");
  expect(screen.getByRole("button", { name: "重命名集合" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "移除集合" })).toBeInTheDocument();
});

it("waits for the restored batch depth before pruning missing IDs on remount", async () => {
  const first = { id: "first", name: "First", job: "training", state: "idle" };
  const second = { ...first, id: "second", name: "Second" };
  let returning = false;
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("collections/settings")) return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url.includes("cursor=next")) return jsonResponse({ tasks: [second], next_cursor: null });
    return jsonResponse({ tasks: returning ? [] : [first], next_cursor: "next" });
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    { path: "/history", element: <HistoryPage /> },
    { path: "/away", element: <p>Away</p> },
  ], { initialEntries: ["/history?layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  fireEvent.click(await screen.findByLabelText("选择 First"));
  fireEvent.click(screen.getByText("载入更多记录"));
  fireEvent.click(await screen.findByLabelText("选择 Second"));
  expect(screen.getByText("已选 2 项")).toBeInTheDocument();
  await act(async () => { await router.navigate("/away"); });
  client.removeQueries({ queryKey: ["training-history"] });
  returning = true;
  await act(async () => { await router.navigate("/history?layout=list&depth=2"); });
  expect(await screen.findByLabelText("选择 Second")).toBeChecked();
  expect(screen.getByText("已选 1 项")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "归档已选" })).toBeEnabled();
});

it("clears remembered return anchors on reset and counts all 25 visible tasks in a single stack", async () => {
  const tasks = Array.from({ length: 26 }, (_, index) => ({
    id: String(index + 1), name: `Run ${index + 1}`, job: "training", state: "idle", history_group_key: "group",
  }));
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => String(input).endsWith("collections/settings")
    ? jsonResponse({ collection_order: [], config_group_order: {} })
    : jsonResponse({ tasks }));
  const scroll = vi.fn();
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: scroll });
  rememberHistoryTask("layout=stack", "11");
  resetHistorySelection();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=stack"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  fireEvent.click(await screen.findByLabelText("选择 Run 11"));
  fireEvent.click(screen.getByLabelText("选择 Run 25"));
  expect(screen.getByText("其中 0 项不在当前展开页")).toBeInTheDocument();
  await new Promise(requestAnimationFrame);
  expect(scroll).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("下一页任务"));
  fireEvent.click(await screen.findByLabelText("选择 Run 26"));
  expect(screen.getByText("已选 3 项")).toBeInTheDocument();
  expect(screen.getByText("其中 2 项不在当前展开页")).toBeInTheDocument();
});

it("drops selection across mounted search scopes and does not restore it on browser back", async () => {
  const alpha = { id: "alpha", name: "Alpha task", job: "training", state: "idle", archived: false };
  const beta = { id: "beta", name: "Beta task", job: "training", state: "idle", archived: false };
  const batchPayloads: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      batchPayloads.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }
    if (url.startsWith("/api/training/history?")) {
      const task = new URL(url, "http://localhost").searchParams.get("q") === "alpha" ? alpha : beta;
      return jsonResponse({ tasks: [task], total: 1, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    { path: "/history", element: <HistoryPage /> },
    { path: "/outside", element: <p>Outside history</p> },
  ], { initialEntries: ["/history?q=alpha&layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Alpha task" }));
  await act(async () => { await router.navigate("/outside"); });
  await screen.findByText("Outside history");
  await act(async () => { await router.navigate("/history?q=beta&layout=list"); });
  expect(await screen.findByRole("checkbox", { name: "选择 Beta task" })).not.toBeChecked();
  expect(screen.queryByText("已选 1 项")).not.toBeInTheDocument();
  await user.click(screen.getByRole("checkbox", { name: "选择 Beta task" }));
  await user.click(screen.getByRole("button", { name: "归档已选" }));
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(batchPayloads).toEqual([{ action: "archive", task_ids: ["beta"] }]));
  await act(async () => { await router.navigate(-1); });
  await act(async () => { await router.navigate(-1); });
  expect(await screen.findByRole("checkbox", { name: "选择 Alpha task" })).not.toBeChecked();
});

it.each(["refresh", "filter"])("closes an open runtime delete preview on %s before old IDs can submit", async (change) => {
  const alpha = { id: "alpha", name: "Alpha task", job: "training", state: "idle", archived: false };
  const beta = { id: "beta", name: "Beta task", job: "training", state: "idle", archived: false };
  const batchPayloads: Record<string, unknown>[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/training/history/collections/settings") return jsonResponse({ collection_order: [], config_group_order: {} });
    if (url === "/api/training/history/batch") {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      batchPayloads.push(body);
      return jsonResponse({ ok: true, dry_run: true, task_count: 1, runtime_dir_count: 0, tasks: [alpha], runtime_dirs: [], blocked: [] });
    }
    if (url.startsWith("/api/training/history?")) {
      const task = new URL(url, "http://localhost").searchParams.get("q") === "beta" ? beta : alpha;
      return jsonResponse({ tasks: [task], total: 1, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?q=alpha&layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("checkbox", { name: "选择 Alpha task" }));
  await user.click(screen.getByRole("button", { name: "删除记录及运行目录" }));
  await within(await screen.findByRole("dialog", { name: "彻底删除历史与运行目录" })).findByText("Alpha task", { selector: "strong" });
  await user.click(screen.getByRole("checkbox", { name: "我已核对上述列表，并确认永久删除" }));
  expect(screen.getByRole("button", { name: "确认彻底删除" })).toBeEnabled();
  if (change === "refresh") await user.click(screen.getByRole("button", { name: "刷新" }));
  else fireEvent.change(screen.getByRole("searchbox", { name: "搜索历史记录" }), { target: { value: "beta" } });
  await waitFor(() => expect(screen.queryByRole("button", { name: "确认彻底删除" })).not.toBeInTheDocument());
  expect(batchPayloads).toEqual([{ action: "delete", task_ids: ["alpha"], delete_runtime_dirs: true, dry_run: true }]);
});

it("searches history on the server and resets pagination without clearing other filters", async () => {
  const requests: URL[] = [];
  const matchingTask = {
    id: "portrait-match",
    name: "Portrait training",
    job: "training",
    state: "error",
    archived: false,
    history_group_label: "portrait",
  };
  const unrelatedTask = {
    id: "landscape-unrelated",
    name: "Landscape training",
    job: "training",
    state: "error",
    archived: false,
    history_group_label: "landscape",
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://localhost");
    if (url.pathname === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (url.pathname === "/api/training/history") {
      requests.push(url);
      const tasks = url.searchParams.get("q")?.trim()
        ? [matchingTask]
        : [matchingTask, unrelatedTask];
      return jsonResponse({ tasks, total: tasks.length, next_cursor: null });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([
    { path: "/history", element: <HistoryPage /> },
  ], { initialEntries: ["/history?state=error&layout=list&page=3&anchor=task-old"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);

  await screen.findByRole("combobox", { name: "状态" });
  await userEvent.setup().type(screen.getByRole("searchbox", { name: "搜索历史记录" }), " portrait ");

  await waitFor(() => {
    expect(requests.some((url) => url.searchParams.get("q") === "portrait")).toBe(true);
  });
  expect(await screen.findByRole("link", { name: /Portrait training/ })).toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /Landscape training/ })).not.toBeInTheDocument();
  const params = new URLSearchParams(router.state.location.search);
  expect(params.get("q")).toBe(" portrait ");
  expect(params.get("state")).toBe("error");
  expect(params.has("page")).toBe(false);
  expect(params.has("anchor")).toBe(false);
});

const advancedFilterCases = [
  { label: "训练变体", param: "variant", field: "training_variant", value: "lora", other: "loha" },
  { label: "预处理精度", param: "preprocess_precision", field: "preprocess_precision", value: "bf16", other: "fp16" },
  { label: "块交换精度", param: "swap", field: "block_swap_precision", value: "bf16", other: "fp16" },
  { label: "底模计算路径", param: "compute", field: "base_compute", value: "nf4", other: "bf16" },
  { label: "精度倾向", param: "precision", field: "precision_preference", value: "bf16", other: "fp16" },
] as const;

it.each(advancedFilterCases)("filters loaded tasks by $label and writes its URL parameter", async ({ label, param, field, value, other }) => {
  const tasks = [
    { id: "match", name: "Matching snapshot", job: "training", state: "idle", archived: false, [field]: value },
    { id: "other", name: "Other snapshot", job: "training", state: "idle", archived: false, [field]: other },
    { id: "missing", name: "Missing snapshot", job: "training", state: "idle", archived: false },
  ];
  const requests: URL[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://localhost");
    if (url.pathname === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (url.pathname === "/api/training/history") {
      requests.push(url);
      return jsonResponse({ tasks, total: 30, next_cursor: "more" });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);

  await userEvent.setup().click(await screen.findByText("高级筛选"));
  const select = await screen.findByRole("combobox", { name: label });
  await userEvent.setup().selectOptions(select, value);

  expect(await screen.findByRole("link", { name: /Matching snapshot/ })).toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /Other snapshot/ })).not.toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /Missing snapshot/ })).not.toBeInTheDocument();
  expect(new URLSearchParams(router.state.location.search).get(param)).toBe(value);
  expect(screen.getByText(/状态、集合及高级筛选仅作用于已读取记录/)).toBeInTheDocument();
  expect(requests).toHaveLength(1);
  expect(requests[0].searchParams.has("cursor")).toBe(false);
});

it("restores advanced filter selections from URL and does not match tasks without snapshot fields", async () => {
  const completeSnapshot = {
    id: "complete",
    name: "Complete snapshot",
    job: "training",
    state: "idle",
    archived: false,
    model_family: "krea2_raw",
    training_variant: "lora",
    preprocess_precision: "bf16",
    block_swap_precision: "bf16",
    base_compute: "nf4",
    precision_preference: "bf16",
  };
  const missingSnapshot = {
    id: "missing",
    name: "No snapshot fields",
    job: "training",
    state: "idle",
    archived: false,
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://localhost");
    if (url.pathname === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (url.pathname === "/api/training/history") {
      return jsonResponse({ tasks: [completeSnapshot, missingSnapshot], total: 20, next_cursor: "more" });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list&base=krea2_raw&variant=lora&preprocess_precision=bf16&swap=bf16&compute=nf4&precision=bf16"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);

  await userEvent.setup().click(await screen.findByText("高级筛选"));
  for (const { label, param } of [
    { label: "基座模型", param: "base" },
    { label: "训练变体", param: "variant" },
    { label: "预处理精度", param: "preprocess_precision" },
    { label: "块交换精度", param: "swap" },
    { label: "底模计算路径", param: "compute" },
    { label: "精度倾向", param: "precision" },
  ]) {
    expect(screen.getByRole("combobox", { name: label })).toHaveValue(new URLSearchParams(router.state.location.search).get(param));
  }
  expect(await screen.findByRole("link", { name: /Complete snapshot/ })).toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /No snapshot fields/ })).not.toBeInTheDocument();
  expect(screen.getByText(/状态、集合及高级筛选仅作用于已读取记录/)).toBeInTheDocument();
});

it("keeps an unloaded URL filter visible and deduplicates it when a later page contains the value", async () => {
  const firstPageTask = { id: "first", name: "First page", job: "training", state: "idle", archived: false, training_variant: "loha" };
  const laterTask = { id: "later", name: "Later match", job: "training", state: "idle", archived: false, training_variant: "lora" };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://localhost");
    if (url.pathname === "/api/training/history/collections/settings") {
      return jsonResponse({ collection_order: [], config_group_order: {} });
    }
    if (url.pathname === "/api/training/history") {
      return url.searchParams.get("cursor") === "more"
        ? jsonResponse({ tasks: [laterTask], total: 2, next_cursor: null })
        : jsonResponse({ tasks: [firstPageTask], total: 2, next_cursor: "more" });
    }
    throw new Error(`Unexpected request: ${url}`);
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], {
    initialEntries: ["/history?layout=list&variant=lora"],
  });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);

  await userEvent.setup().click(await screen.findByText("高级筛选"));
  const select = screen.getByRole("combobox", { name: "训练变体" });
  await waitFor(() => expect(select).toHaveValue("lora"));
  expect(screen.getByRole("option", { name: "lora（当前条件，尚未在已加载记录中出现）" })).toHaveValue("lora");
  expect(screen.getByText("已加载结果中没有符合筛选条件的记录，仍有结果未加载。")).toBeInTheDocument();
  expect(screen.getByText(/高级筛选仅作用于已读取记录/)).toBeInTheDocument();

  await userEvent.setup().click(screen.getByRole("button", { name: "载入更多记录" }));
  expect(await screen.findByRole("link", { name: /Later match/ })).toBeInTheDocument();
  expect(select).toHaveValue("lora");
  expect(screen.getAllByRole("option", { name: "lora" })).toHaveLength(1);
  expect(screen.queryByRole("option", { name: "lora（当前条件，尚未在已加载记录中出现）" })).not.toBeInTheDocument();
});

it("filters config filenames locally, opens the selected stack and removes just its filter", async () => {
  const paths = ["configs/imported/alpha.toml", "configs/imported/beta.toml"];
  const tasks = paths.map((path, i) => ({ id: `t${i}`, name: `Run ${i}`, group: "project", job: "training", state: "idle", history_group_key: `source:${path}`, history_source_config_file: path }));
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => String(input).includes("collections/settings")
    ? jsonResponse({ collection_order: ["project"], config_group_order: {} }) : jsonResponse({ tasks, total: 2 })));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?collection=project"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  const search = await screen.findByRole("searchbox", { name: "筛选配置分组" });
  await user.type(search, "beta");
  expect(screen.queryByRole("button", { name: "alpha.toml" })).not.toBeInTheDocument();
  const beta = screen.getByRole("button", { name: "beta.toml" });
  expect(beta.querySelector("span")).toHaveAttribute("title", paths[1]);
  expect(beta.querySelector("small")).toHaveTextContent("1");
  await user.click(beta);
  expect(screen.getByRole("link", { name: /Run 1/ })).toBeInTheDocument();
  const toggle = screen.getByRole("button", { expanded: true });
  await user.click(toggle);
  expect(screen.queryByRole("link", { name: /Run 1/ })).not.toBeInTheDocument();
  const chip = screen.getByRole("button", { name: "移除配置组筛选" });
  expect(chip.textContent).not.toContain("source:");
  await user.click(chip);
  expect(new URLSearchParams(router.state.location.search).get("collection")).toBe("project");
  expect(new URLSearchParams(router.state.location.search).has("config")).toBe(false);
});

it("shows group counts across collections and scopes error cleanup to the named group", async () => {
  const tasks = [
    { id: "err", name: "Failed experiment", group: "studio", state: "error", job: "training", history_group_key: "a", history_group_label: "Experiment A" },
    { id: "prep", name: "Prepare images", group: "studio", state: "idle", job: "preprocess", history_group_key: "a", history_group_label: "Experiment A" },
    { id: "old", name: "Archived run", group: "studio", archived: true, state: "idle", job: "training", history_group_key: "a", history_group_label: "Experiment A" },
    { id: "other", archived: true, job: "training", state: "error", history_group_key: "b", history_group_label: "Experiment B" },
  ];
  const writes: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method === "POST") { writes.push(JSON.parse(String(init.body))); return jsonResponse({ ok: true }); }
    if (String(input).includes("collections/settings")) return jsonResponse({ collection_order: [], config_group_order: {} });
    return jsonResponse({ tasks, total: tasks.length });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  const group = await screen.findByRole("button", { name: "Experiment A" });
  expect(group.querySelector("small")).toHaveAttribute("title", "当前筛选 2 条 / 已加载共 3 条");
  await user.click(screen.getByRole("button", { name: "显示 1 个无匹配分组" }));
  expect(screen.getByRole("button", { name: "Experiment B" })).toHaveAttribute("data-empty", "true");
  await user.click(group);
  await user.click(screen.getByRole("button", { name: "仅预处理 (1)" }));
  expect(screen.queryByRole("link", { name: /Failed experiment/ })).toBeNull();
  expect(screen.getByRole("link", { name: /Prepare images/ })).toBeVisible();
  fireEvent.contextMenu(group);
  await user.click(screen.getByRole("menuitem", { name: /清理本组异常记录/ }));
  expect(screen.getByRole("dialog")).toHaveTextContent("涉及 1 条已加载记录");
  expect(writes).toEqual([]);
  await user.click(screen.getByRole("button", { name: "确定" }));
  await waitFor(() => expect(writes).toEqual([{ action: "delete", task_ids: ["err"] }]));
});

it("switches collections via compact dropdown and exposes rename/remove for custom collections", async () => {
  const tasks = [
    { id: "t1", name: "Run 1", group: "studio", state: "idle", job: "training" },
    { id: "t2", name: "Run 2", group: "", state: "idle", job: "training" },
  ];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
    String(input).includes("collections/settings")
      ? jsonResponse({ collection_order: ["studio"], config_group_order: {} })
      : jsonResponse({ tasks, total: 2, next_cursor: null })));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history?layout=list"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();
  const select = await screen.findByRole("combobox", { name: "任务集合" });
  await screen.findByRole("link", { name: /Run 1/ });
  expect(select).toHaveValue("all");
  expect(screen.getByRole("button", { name: "新建集合" })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "重命名集合" })).not.toBeInTheDocument();

  await user.selectOptions(select, "studio");
  expect(select).toHaveValue("studio");
  expect(screen.getByRole("button", { name: "重命名集合" })).toBeEnabled();
  expect(screen.getByRole("button", { name: "移除集合" })).toBeEnabled();
  expect(screen.getByRole("link", { name: /Run 1/ })).toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /Run 2/ })).not.toBeInTheDocument();

  await user.selectOptions(select, "");
  expect(select).toHaveValue("");
  expect(screen.queryByRole("button", { name: "重命名集合" })).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: /Run 2/ })).toBeInTheDocument();
});

it('selects arbitrary config groups and visible ranges, and scopes the list and built-in actions together', async () => {
  const tasks = ['a','b','c','d','e','f'].map(key => ({ id: key, name: `Run ${key}`, job: 'training', state: 'idle', history_group_label: `${key}.toml`, history_group_key: key }));
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => String(input).includes('collections/settings')
    ? jsonResponse({ collection_order: [], config_group_order: {} }) : jsonResponse({ tasks, total: tasks.length })));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: '/history', element: <HistoryPage /> }], { initialEntries: ['/history?layout=list&config=b'] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const group = (key: string) => screen.getByRole('button', { name: `${key}.toml` });
  const check = await screen.findByRole('checkbox', { name: '勾选配置分组 a.toml' });
  expect(check.closest('.history-config-groups')?.querySelector('input[type=checkbox]')).toBeNull();
  fireEvent.click(check);
  expect(check).toBeChecked();
  fireEvent.click(group('c'), { shiftKey: true });
  fireEvent.click(group('b'), { ctrlKey: true });
  fireEvent.click(group('f'), { ctrlKey: true });
  fireEvent.click(group('e'), { ctrlKey: true, shiftKey: true });
  expect(screen.getByText('已选 4 个配置组')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /Run e/ })).toBeInTheDocument();
  expect(screen.queryByRole('link', { name: /Run b/ })).toBeNull();
  fireEvent.contextMenu(group('c'));
  expect(screen.getByText('已选 4 个配置组 · 已加载 4 条')).toBeInTheDocument();
  await userEvent.click(screen.getByRole('menuitem', { name: /归档所选分组已加载记录/ }));
  expect(screen.getByRole('dialog', { name: '归档历史记录' })).toHaveTextContent('涉及 4 条已加载记录');
  await userEvent.click(screen.getByRole('button', { name: '取消' }));
  await userEvent.click(screen.getByRole('button', { name: '操作' }));
  await userEvent.click(screen.getByRole('menuitem', { name: /移动所选分组到集合/ }));
  expect(screen.getByRole('dialog')).toHaveTextContent('4');
  await userEvent.click(screen.getByRole('button', { name: '取消' }));
  fireEvent.keyDown(window, { key: 'Escape' });
  expect(check).not.toBeChecked();
  expect(screen.getByRole('link', { name: /Run b/ })).toBeInTheDocument();
  fireEvent.click(check);
  fireEvent.click(screen.getByRole('button', { name: '清空多选' }));
  expect(check).not.toBeChecked();
  fireEvent.click(check);
  fireEvent.click(screen.getByRole('button', { name: '全部配置' }));
  expect(check).not.toBeChecked();
  expect(screen.getAllByRole('link', { name: /Run / })).toHaveLength(6);
});

it("collapses and expands the history sidebar and persists the state", async () => {
  window.localStorage.removeItem("dragon-next.history-sidebar-open");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) =>
    String(input).includes("collections/settings")
      ? jsonResponse({ collection_order: [], config_group_order: {} })
      : jsonResponse({ tasks: [{ id: "1", name: "Run 1", job: "training", state: "idle" }], total: 1 }),
  ));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history"] });
  const { unmount } = render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  const user = userEvent.setup();

  const toggle = await screen.findByRole("button", { name: "收起分组栏" });
  expect(toggle).toHaveAttribute("aria-pressed", "true");
  expect(document.getElementById("history-sidebar-panel")).not.toHaveAttribute("hidden");

  await user.click(toggle);
  expect(screen.getByRole("button", { name: "展开分组栏" })).toHaveAttribute("aria-pressed", "false");
  expect(document.getElementById("history-sidebar-panel")).toHaveAttribute("hidden");
  expect(window.localStorage.getItem("dragon-next.history-sidebar-open")).toBe("false");
  unmount();

  const router2 = createMemoryRouter([{ path: "/history", element: <HistoryPage /> }], { initialEntries: ["/history"] });
  render(<QueryClientProvider client={client}><RouterProvider router={router2} /></QueryClientProvider>);
  expect(await screen.findByRole("button", { name: "展开分组栏" })).toHaveAttribute("aria-pressed", "false");
  expect(document.getElementById("history-sidebar-panel")).toHaveAttribute("hidden");
  window.localStorage.removeItem("dragon-next.history-sidebar-open");
});
