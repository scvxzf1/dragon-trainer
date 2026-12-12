import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { createMemoryRouter, Outlet, RouterProvider } from "react-router-dom";
import { afterEach, describe, expect, it } from "vitest";
import { GuideEntry } from "./GuideEntry";
import { OnboardingProvider } from "./OnboardingProvider";
import { onboardingKey } from "./storage";

function renderOnboarding(initialPath = "/training") {
  const router = createMemoryRouter(
    [
      {
        element: (
          <OnboardingProvider>
            <div data-guide="app-nav">
              <GuideEntry />
            </div>
            <main>
              <Outlet />
            </main>
          </OnboardingProvider>
        ),
        children: [
          {
            path: "/training",
            element: (
              <div>
                <div data-guide="training-library">library</div>
                <div data-guide="training-setup-header">header</div>
                <div data-guide="training-commands">commands</div>
                <div data-guide="training-stages">stages</div>
                <div data-guide="training-fields">fields</div>
                <div data-guide="training-launch">launch</div>
              </div>
            ),
          },
          {
            path: "/datasets",
            element: (
              <div>
                <div data-guide="dataset-topbar">dataset topbar</div>
                <div data-guide="dataset-library">dataset library</div>
                <div data-guide="dataset-commands">dataset commands</div>
                <div data-guide="dataset-defaults">dataset defaults</div>
                <div data-guide="dataset-images">dataset images</div>
              </div>
            ),
          },
          {
            path: "/models",
            element: (
              <div>
                <div data-guide="models-header">models header</div>
                <div data-guide="models-library">models library</div>
                <div data-guide="models-paths">models paths</div>
                <div data-guide="models-save">models save</div>
              </div>
            ),
          },
        ],
      },
    ],
    { initialEntries: [initialPath] },
  );
  return { router, ...render(<RouterProvider router={router} />) };
}

describe("OnboardingFlow component integration", () => {
  afterEach(() => {
    cleanup();
    localStorage.removeItem(onboardingKey);
  });

  it("shows welcome card on first visit, switches from global tour into local tour, and marks replay badges", async () => {
    const { router } = renderOnboarding("/datasets");

    const welcome = screen.getByRole("region", { name: "欢迎使用 Dragon Trainer" });
    expect(welcome).toBeInTheDocument();

    fireEvent.click(within(welcome).getByRole("button", { name: "全局快速引导" }));
    expect(router.state.location.pathname).toBe("/training");

    const globalDialog = await screen.findByRole("dialog", { name: "全局快速引导" });
    expect(globalDialog).toHaveTextContent("1 / 14");
    expect(within(globalDialog).queryByRole("button", { name: "深入本页" })).not.toBeInTheDocument();

    fireEvent.click(within(globalDialog).getByRole("button", { name: "下一步" }));
    expect(globalDialog).toHaveTextContent("2 / 14");
    fireEvent.click(within(globalDialog).getByRole("button", { name: "深入本页" }));

    const localDialog = await screen.findByRole("dialog", { name: "本页详细引导" });
    expect(localDialog).toHaveTextContent("1 / 6");

    // Step 5 (training-fields) highlights /models and /datasets as recommended related pages.
    for (let step = 0; step < 4; step += 1) {
      fireEvent.click(within(localDialog).getByRole("button", { name: "下一步" }));
    }
    expect(localDialog).toHaveTextContent("5 / 6");
    expect(within(localDialog).getByRole("button", { name: "模型配置" })).toHaveAttribute("data-recommended", "true");
    expect(within(localDialog).getByRole("button", { name: "数据集蓝图" })).toHaveAttribute("data-recommended", "true");
    expect(within(localDialog).getByRole("button", { name: "训练队列" })).not.toHaveAttribute("data-recommended");

    // Complete local guide and verify replay badge appears in mode menu.
    fireEvent.click(within(localDialog).getByRole("button", { name: "下一步" }));
    expect(localDialog).toHaveTextContent("6 / 6");
    expect(within(localDialog).getByRole("button", { name: "训练队列" })).toHaveAttribute("data-recommended", "true");
    fireEvent.click(within(localDialog).getByRole("button", { name: "完成" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "使用引导" }));
    const menu = screen.getByRole("menu", { name: "使用引导" });
    const localItem = within(menu).getByRole("menuitem", { name: /本页详细引导/ });
    expect(localItem).toHaveTextContent("已看过 · 可重播");
    expect(localItem).toBeEnabled();

    // Replay local guide and jump via related page into /datasets local guide.
    fireEvent.click(localItem);
    const replayed = await screen.findByRole("dialog", { name: "本页详细引导" });
    fireEvent.click(within(replayed).getByRole("button", { name: "数据集蓝图" }));
    expect(router.state.location.pathname).toBe("/datasets");
    expect(await screen.findByRole("dialog", { name: "本页详细引导" })).toHaveTextContent("1 / 5");
  });

  it("supports dismissing welcome card and visit-only related jump", async () => {
    const { router } = renderOnboarding("/training");
    fireEvent.click(screen.getByRole("button", { name: "暂不需要" }));
    expect(screen.queryByRole("region", { name: "欢迎使用 Dragon Trainer" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "使用引导" }));
    fireEvent.click(screen.getByRole("menuitem", { name: /本页详细引导/ }));
    const localDialog = await screen.findByRole("dialog", { name: "本页详细引导" });
    fireEvent.click(within(localDialog).getByLabelText("仅前往该页"));
    fireEvent.click(within(localDialog).getByRole("button", { name: "模型配置" }));

    expect(router.state.location.pathname).toBe("/models");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
