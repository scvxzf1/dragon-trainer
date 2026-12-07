import { init as initChart, use } from "echarts/core";
import { LineChart } from "echarts/charts";
import { AxisPointerComponent, GridComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
export { connect, disconnect } from "echarts/core";
use([LineChart, GridComponent, AxisPointerComponent, MarkLineComponent, TooltipComponent, CanvasRenderer]);

const events = ["pointermove", "mousemove", "pointerdown", "mousedown", "pointerup", "mouseup", "pointerout", "mouseout", "click", "dblclick", "contextmenu", "wheel"];
function installZoomPointerCorrection(node: HTMLElement) {
  const correct = (nativeEvent: Event) => {
    const event = nativeEvent as MouseEvent & { zrX?: number; zrY?: number; zrDelta?: number };
    const rect = node.getBoundingClientRect();
    const width = node.clientWidth, height = node.clientHeight;
    if (!width || !height || !rect.width || !rect.height) return;
    const sx = rect.width / width, sy = rect.height / height;
    if (Math.abs(sx - 1) < 0.001 && Math.abs(sy - 1) < 0.001) return;
    // ZRender accepts normalized chart-local coordinates. Bitmap DPR is unrelated.
    event.zrX = (event.clientX - rect.left) / sx;
    event.zrY = (event.clientY - rect.top) / sy;
    if (event instanceof WheelEvent) {
      const delta = event.deltaY || event.deltaX;
      (event as WheelEvent & { zrDelta: number }).zrDelta = ((event as WheelEvent & { wheelDelta?: number }).wheelDelta ?? -3 * delta) / 120;
    }
  };
  events.forEach(name => node.addEventListener(name, correct, { passive: true, capture: true }));
  return () => events.forEach(name => node.removeEventListener(name, correct, true));
}

export function init(...args: Parameters<typeof initChart>) {
  const chart = initChart(...args);
  const node = args[0];
  if (node instanceof HTMLElement) {
    const cleanup = installZoomPointerCorrection(node);
    const dispose = chart.dispose.bind(chart);
    chart.dispose = () => { cleanup(); dispose(); };
  }
  return chart;
}
