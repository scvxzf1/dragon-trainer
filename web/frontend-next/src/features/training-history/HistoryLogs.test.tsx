import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { HistoryLogs } from "./HistoryLogs";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("retries a failed page and then repeats a failed backward search without refreshing pages", async () => {
  const searches: string[] = [];
  let pages = 0;
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/logs/search")) {
      searches.push(url);
      if (searches.length === 1) return jsonResponse({ error: "搜索失败" }, 503);
      return jsonResponse({ match_index: 0, match_ordinal: 1, matches_total: 1, total: 2 });
    }
    if (url.includes("offset=") && ++pages === 1) return jsonResponse({ error: "分页失败" }, 503);
    return jsonResponse({ total: 2, offset: 0, logs: [{ line: "needle row" }, { line: "last" }] });
  });
  renderInApp(<HistoryLogs taskId="fixture-run" />);
  await screen.findByText("分页失败");
  fireEvent.click(screen.getByText("重试"));
  await screen.findByText("needle row");
  expect(pages).toBe(2);
  expect(searches).toHaveLength(0);

  fireEvent.change(screen.getByLabelText("搜索全部日志"), { target: { value: "needle" } });
  fireEvent.click(screen.getByLabelText("上一匹配"));
  await screen.findByText("搜索失败");
  fireEvent.click(screen.getByLabelText("日志开头"));
  fireEvent.click(screen.getByText("重试"));
  await screen.findByText("1 / 1 匹配");
  expect(searches[0]).toContain("direction=backward");
  expect(searches[1]).toBe(searches[0]);
  expect(pages).toBe(2);
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

it("aborts an in-flight global search when the log viewer unmounts", async () => {
  let searchSignal: AbortSignal | undefined;
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.stubGlobal(
    "fetch",
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).includes("/logs/search")) {
        searchSignal = init?.signal ?? undefined;
        return new Promise<Response>(() => {});
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            total: 1,
            offset: 0,
            logs: [{ line: "needle row" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    }),
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const view = render(
    <QueryClientProvider client={client}>
      <HistoryLogs taskId="fixture-run" />
    </QueryClientProvider>,
  );

  await screen.findByText("needle row");
  fireEvent.change(screen.getByLabelText("搜索全部日志"), {
    target: { value: "needle" },
  });
  fireEvent.click(screen.getByLabelText("执行全局搜索"));
  await waitFor(() => expect(searchSignal).toBeDefined());

  view.unmount();
  expect(searchSignal?.aborted).toBe(true);
  client.clear();
});
