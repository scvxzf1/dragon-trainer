import { expect, it, vi } from "vitest";
import { init } from "./metricsChartRuntime";
vi.mock("echarts/core", () => ({ use: vi.fn(), connect: vi.fn(), disconnect: vi.fn(), init: () => ({ dispose: vi.fn() }) }));

it.each([0.9, 1.25])("maps viewport pixels to chart coordinates at scale %s and cleans up", scale => {
  const node = document.createElement("div");
  Object.defineProperties(node, { clientWidth: { value: 1000 }, clientHeight: { value: 200 } });
  vi.spyOn(node, "getBoundingClientRect").mockReturnValue(new DOMRect(24, 36, 1000 * scale, 200 * scale));
  const move = () => {
    const event = new MouseEvent("mousemove", { clientX: 24 + 800 * scale, clientY: 36 + 100 * scale });
    node.dispatchEvent(event);
    return event;
  };
  const chart = init(node);
  expect(move()).toMatchObject({ zrX: 800, zrY: 100 });
  chart.dispose();
  expect(move()).not.toHaveProperty("zrX");
});
