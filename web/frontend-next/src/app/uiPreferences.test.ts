import { createElement } from "react";
import { describe, expect, it, beforeEach, vi } from "vitest";
import { render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { pageScale, useUIPreferences, validScale } from "./uiPreferences";

function PreferencesProbe() {
  useUIPreferences("/datasets");
  return null;
}

describe("UI scale preferences", () => {
  beforeEach(() => {
    window.localStorage.clear();
    delete document.documentElement.dataset.nextScrollbar;
    vi.restoreAllMocks();
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      configurable: true,
      value: vi.fn().mockReturnValue({
        matches: false,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      }),
    });
  });

  it("validates legacy bounds and empty overrides", () => {
    expect(validScale("", 125)).toBe(125);
    expect(validScale("bad")).toBe(100);
    expect(validScale(0)).toBe(25);
    expect(validScale(500)).toBe(400);
  });
  it("uses absolute page overrides rather than multiplying scales", () => {
    const settings = { ui_scale: 150, ui_scale_config: 125 };
    expect(pageScale(settings, "/training")).toBe(125);
    expect(pageScale(settings, "/queue")).toBe(150);
  });
  it("sets slim scrollbars by default and hidden when dragon_hide_scrollbars is enabled", async () => {
    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: Infinity } },
    });
    qc.setQueryData(["settings", "global"], { dragon_hide_scrollbars: false });
    const tree = createElement(
      QueryClientProvider,
      { client: qc },
      createElement(PreferencesProbe),
    );
    const { rerender, unmount } = render(tree);
    await waitFor(() => {
      expect(document.documentElement.dataset.nextScrollbar).toBe("slim");
    });

    qc.setQueryData(["settings", "global"], { dragon_hide_scrollbars: true });
    rerender(tree);
    await waitFor(() => {
      expect(document.documentElement.dataset.nextScrollbar).toBe("hidden");
    });

    unmount();
    expect(document.documentElement.dataset.nextScrollbar).toBeUndefined();
  });
});
