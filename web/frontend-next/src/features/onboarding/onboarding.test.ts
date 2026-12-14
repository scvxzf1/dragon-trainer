import { afterEach, describe, expect, it, vi } from "vitest";
import { toolLinks, workspaceLinks } from "../../app/navigation";
import { placeCard, visibleBox } from "./placement";
import { onboardingKey, readProgress, saveProgress } from "./storage";
import { globalSteps } from "./tours/global";
import { localGuide } from "./tours/local";

describe("onboarding routes", () => {
  it("starts at training and covers every primary and auxiliary link in navigation order", () => {
    expect(globalSteps).toHaveLength(15);
    expect(globalSteps.map(({ path }) => path)).toEqual([
      "/training", ...[...workspaceLinks, ...toolLinks].map(([path]) => path),
    ]);
    expect(globalSteps.slice(0, 3).map(({ target }) => target))
      .toEqual(["app-nav", "training-setup-header", "dataset-topbar"]);
    expect(globalSteps[2].body).toMatch(/预览.*编辑蒙版.*打标/);
    expect(globalSteps[6].body).toMatch(/时间线.*详情/);
    expect(new Set(globalSteps.map(({ target }) => target)).size).toBe(15);
  });

  it.each([
    ["/training", 6], ["/datasets", 5], ["/data", 3], ["/queue", 4], ["/monitor", 3],
    ["/history", 4], ["/preview", 3], ["/models", 3], ["/captioning", 3], ["/settings", 3],
    ["/image-test", 3], ["/weight-analysis", 2], ["/base-quantize", 2], ["/environment", 2], ["/datasets/masks", 2],
    ["/datasets/workspace/preview", 2], ["/datasets/workspace/masks", 3],
    ["/datasets/workspace/tagging", 3], ["/datasets/workspace/tagging/prompts", 3],
    ["/history/aggregate", 2], ["/history/record", 2], ["/captioning/assets", 3],
    ["/captioning/prompts", 3], ["/captioning/providers", 3],
  ] as const)("has distinct steps and valid exits for %s", (path, length) => {
    const page = localGuide(`${path}/`)!;
    expect(page.steps).toHaveLength(length);
    expect(new Set(page.steps.map(({ target }) => target)).size).toBe(length);
    expect(page.related.length).toBeGreaterThan(1);
    for (const other of page.related) {
      expect(other).not.toBe(path);
      expect(localGuide(other)?.steps.length).toBeGreaterThan(1);
    }
    for (const item of page.steps) {
      for (const focused of item.focusRelated ?? []) {
        expect(page.related).toContain(focused);
      }
    }
  });

  it("distinguishes special views without retaining task IDs or dataset paths", () => {
    expect(localGuide("/history/aggregate")?.id).toBe("/history/aggregate");
    expect(localGuide("/history/task-3", "?view=logs")?.id).toBe("/history/:taskId");
    expect(localGuide("/datasets/workspace/tagging", "?job=abc&dataset=private")?.id)
      .toBe("/datasets/workspace/tagging/review");
    expect(localGuide("/captioning/providers", "?job=abc")?.id).toBe("/captioning/providers");
    expect(localGuide("/monitor", "?preview=running")?.name).toContain("运行态预览");
    expect(localGuide("/unregistered")).toBeNull();
  });
});

describe("onboarding storage", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    localStorage.removeItem(onboardingKey);
  });
  it.each(["invalid", "null", '{"version":2}', '{"version":1,"welcomeDismissed":true,"globalCompleted":false,"completedLocalPages":[42]}'])(
    "ignores malformed records %s", (raw) => {
      localStorage.setItem(onboardingKey, raw);
      expect(readProgress()).toEqual({
        version: 1, welcomeDismissed: false, globalCompleted: false, completedLocalPages: [],
      });
    },
  );
  it("keeps completed tours across replays and concurrent tab updates", () => {
    const initial = readProgress();
    saveProgress(initial);
    expect(readProgress()).toMatchObject({ welcomeDismissed: true, globalCompleted: false });
    saveProgress(initial, "/training");
    saveProgress(initial, "/training");
    saveProgress(initial, "global");
    expect(readProgress()).toMatchObject({
      version: 1, globalCompleted: true, completedLocalPages: ["/training"], updatedAt: expect.any(String),
    });
  });
  it("continues in memory when the browser denies storage", () => {
    const denied = () => { throw new DOMException("Denied", "SecurityError"); };
    vi.stubGlobal("localStorage", { getItem: denied, setItem: denied });
    const local = saveProgress(readProgress(), "/history/:taskId");
    expect(saveProgress(local, "global")).toMatchObject({
      welcomeDismissed: true, globalCompleted: true, completedLocalPages: ["/history/:taskId"],
    });
  });
});

describe("viewport placement", () => {
  const viewport = { width: 1280, height: 720 };
  const card = { width: 380, height: 320 };
  it("uses viewport coordinates without reapplying zoom", () => {
    expect(placeCard({ left: 0, top: 0, width: 306, height: 720 }, card, viewport))
      .toEqual({ left: 322, top: 200, side: "right" });
    expect(placeCard({ left: 0, top: 680, width: 1280, height: 40 }, card, viewport).side).toBe("top");
    expect(placeCard(null, card, viewport)).toEqual({ left: 450, top: 200, side: "center" });
  });
  it("clamps both axes for a nearly full-screen target", () => {
    const small = { width: 390, height: 350 };
    const position = placeCard({ left: 15, top: 20, ...small }, { width: 366, height: 326 }, small);
    expect(position).toMatchObject({ left: 12, top: 12 });
  });
  it("discards detached, collapsed and zero-size elements", () => {
    const element = document.createElement("div");
    expect(visibleBox(element, viewport)).toBeNull();
    document.body.append(element);
    expect(visibleBox(element, viewport)).toBeNull();
    element.hidden = true;
    expect(visibleBox(element, viewport)).toBeNull();
    element.remove();
  });
});
