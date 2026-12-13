import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createMemoryRouter, Link, RouterProvider } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "./AppShell";

const { fetchSettings } = vi.hoisted(() => ({ fetchSettings: vi.fn() }));

vi.mock("../features/settings/api", () => ({
  fetchGlobalSettings: fetchSettings,
  readCachedHideScrollbars: () => false,
  settingsKeys: { global: ["settings", "global"] },
}));

vi.mock("./Topbar", () => ({
  Topbar: () => (
    <nav>
      <Link to="/settings">全局设置</Link>
      <Link to="/datasets">数据集</Link>
      <Link to="/queue">训练队列</Link>
      <Link to="/history">历史任务</Link>
      <Link to="/history/task-1">历史详情</Link>
    </nav>
  ),
}));

function renderShell() {
  const router = createMemoryRouter(
    [
      {
        element: <AppShell />,
        children: [
          { path: "/settings", element: <h1>全局设置</h1> },
          { path: "/training", element: <h1>训练</h1> },
          { path: "/datasets", element: <h1>数据集工作区</h1> },
          { path: "/queue", element: <h1>训练队列</h1> },
          { path: "/history", element: <h1>历史任务</h1> },
          { path: "/history/:taskId", element: <h1>历史详情</h1> },
        ],
      },
    ],
    { initialEntries: ["/training"] },
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

describe("AppShell UI scale", () => {
  afterEach(() => vi.unstubAllGlobals());

  beforeEach(() => {
    fetchSettings.mockResolvedValue({
      ui_scale: 150,
      ui_scale_config: 125,
      ui_scale_datasets: 80,
    });
    vi.stubGlobal("matchMedia", () => ({
      matches: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
  });

  it("applies global and route scales to rendered elements after navigation", async () => {
    renderShell();

    const layout = document.querySelector<HTMLElement>(".next-layout")!;
    const content = document.getElementById("workspace")!;
    await waitFor(() => expect(layout.style.zoom).toBe("1.5"));
    expect(content.style.zoom).toBe("0.8333333333333334");
    expect(layout.style.height).toBe("calc(66.6667dvh)");
    expect(layout.style.getPropertyValue("--ui-viewport-height")).toBe("calc(100dvh / 1.5)");
    expect(content.style.getPropertyValue("--content-viewport-height")).toBe("calc(100dvh / 1.25)");

    fireEvent.click(screen.getByRole("link", { name: "数据集" }));
    expect(
      await screen.findByRole("heading", { name: "数据集工作区" }),
    ).toBeInTheDocument();
    await waitFor(() => expect(content.style.zoom).toBe("0.5333333333333333"));
    expect(layout.style.zoom).toBe("1.5");
    expect(content.style.getPropertyValue("--content-viewport-height")).toBe("calc(100dvh / 0.8)");

    fireEvent.click(screen.getByRole("link", { name: "历史任务" }));
    expect(await screen.findByRole("heading", { name: "历史任务" })).toBeInTheDocument();
    expect(layout.style.height).toBe("calc(66.6667dvh)");
    expect(layout.dataset.historyWorkspace).toBe("true");
    expect(content.style.getPropertyValue("--content-viewport-height")).toBe("calc(100dvh / 1.5)");

    fireEvent.click(screen.getByRole("link", { name: "全局设置" }));
    expect(await screen.findByRole("heading", { name: "全局设置" })).toBeInTheDocument();
    expect(layout.dataset.settingsWorkspace).toBe("true");
    expect(layout.style.height).toBe("calc(66.6667dvh)");

    fireEvent.click(screen.getByRole("link", { name: "训练队列" }));
    expect(await screen.findByRole("heading", { name: "训练队列" })).toBeInTheDocument();
    expect(layout.dataset.queueWorkspace).toBe("true");
    expect(layout.style.height).toBe("calc(66.6667dvh)");

    fireEvent.click(screen.getByRole("link", { name: "历史详情" }));
    expect(await screen.findByRole("heading", { name: "历史详情" })).toBeInTheDocument();
    expect(layout.style.height).toBe("");
    expect(layout.dataset.settingsWorkspace).toBe("false");
    expect(layout.dataset.historyWorkspace).toBe("false");
    expect(layout.dataset.queueWorkspace).toBe("false");
    expect(layout.style.minHeight).toBe("calc(66.6667dvh)");
  });
});
