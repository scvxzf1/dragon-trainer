import { useEffect, useRef, useState, type RefObject } from "react";
import type { ECharts } from "echarts/core";
import { chartAreaGradient, chartTooltipTheme, findNearestFiniteX, formatTimeAxisTick, isMultiDaySpan, readCssToken } from "./metricsChartTheme";

export type MetricsCanvasOptions = {
  colorToken?: string; areaFill?: boolean; yAxisMin?: number; yAxisMax?: number; yAxisMinInterval?: number;
  connectGroup?: string; selectedX?: number; onSelectX?: (x: number) => void; valueFormatter?: (value: number) => string;
};

function chartOptions(style: CSSStyleDeclaration, data: [number, number][], timeAxis: boolean, metricName: string, axis: string, valueVisible: boolean, options?: MetricsCanvasOptions) {
  const color = readCssToken(style, options?.colorToken ?? "--accent", "#3b82f6");
  const muted = style.getPropertyValue("--muted");
  const multiDay = timeAxis && isMultiDaySpan(data);
  return {
    animation: false, grid: { left: 58, right: 20, bottom: 35, top: 20 },
    tooltip: { ...chartTooltipTheme(style), trigger: "axis", renderMode: "html", confine: true,
      formatter: (items: { value?: unknown }[] | { value?: unknown }) => {
        const item = Array.isArray(items) ? items[0] : items;
        const value = Array.isArray(item?.value) ? item.value : [];
        const axisValue = value[0];
        const metricValue = value[1];
        const content = document.createElement("div");
        const axisRow = document.createElement("div");
        const metric = document.createElement("div");
        const axisName = axis === "time" ? "时间" : axis === "step" ? "STEP" : "采样序号";
        axisRow.textContent = `${axisName}: ${axis === "time" && typeof axisValue === "number" ? new Date(axisValue).toLocaleString() : String(axisValue ?? "")}`;
        metric.textContent = `${metricName}: ${typeof metricValue === "number" ? (options?.valueFormatter?.(metricValue) ?? metricValue.toPrecision(4)) : String(metricValue ?? "")}`;
        content.append(axisRow);
        if (valueVisible) content.append(metric);
        return content;
      },
    },
    xAxis: { type: timeAxis ? "time" : "value", axisLabel: { color: muted, hideOverlap: true,
      ...(timeAxis && { formatter: (value: number) => formatTimeAxisTick(value, multiDay) }) }, splitLine: { show: false } },
    yAxis: { type: "value", scale: options?.yAxisMin === undefined, min: options?.yAxisMin, max: options?.yAxisMax,
      minInterval: options?.yAxisMinInterval, axisLabel: { color: muted }, splitLine: { lineStyle: { color: style.getPropertyValue("--line") } } },
    series: [{ type: "line", data, connectNulls: false, lineStyle: { width: 2, color }, itemStyle: { color },
      showSymbol: Boolean(options?.areaFill && data.filter(([, y]) => Number.isFinite(y)).length <= 40), symbol: "circle", symbolSize: 5,
      ...(options?.areaFill && { areaStyle: { color: chartAreaGradient(color) } }),
      markLine: { silent: true, animation: false, symbol: ["none", "none"], label: { show: false },
        lineStyle: { color, type: "dashed", width: 1.5, opacity: 0.75 }, data: options?.selectedX === undefined ? [] : [{ xAxis: options.selectedX }] },
    }],
  };
}

export function useMetricsCanvas(ref: RefObject<HTMLDivElement | null>, data: [number, number][], timeAxis: boolean, metricName: string, axis: string, enabled = true, valueVisible = true, options?: MetricsCanvasOptions) {
  const chartRef = useRef<ECharts | null>(null);
  const latest = useRef({ data, onSelectX: options?.onSelectX });
  const [revision, refresh] = useState(0);
  const hasData = data.length > 0;
  const group = options?.connectGroup;
  useEffect(() => { latest.current = { data, onSelectX: options?.onSelectX }; }, [data, options?.onSelectX]);
  useEffect(() => {
    const node = ref.current;
    if (!enabled || !node?.clientWidth || !hasData) return;
    let disposed = false, cleanup: (() => void) | undefined;
    void import("./metricsChartRuntime").then(runtime => {
      if (disposed) return;
      const chart = runtime.init(node);
      chartRef.current = chart;
      if (group) { chart.group = group; runtime.connect(group); }
      chart.getZr?.().on("click", event => {
        const pixel = [event.offsetX, event.offsetY];
        if (!latest.current.onSelectX || !chart.containPixel("grid", pixel)) return;
        const [x] = chart.convertFromPixel({ seriesIndex: 0 }, pixel);
        const nearest = findNearestFiniteX(latest.current.data, x);
        if (nearest !== undefined) latest.current.onSelectX(nearest);
      });
      const resize = new ResizeObserver(() => { chart.dispatchAction?.({ type: "hideTip" }); chart.resize(); });
      resize.observe(node);
      const theme = new MutationObserver(() => refresh(n => n + 1));
      theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
      refresh(n => n + 1);
      cleanup = () => { resize.disconnect(); theme.disconnect(); chartRef.current = null; chart.dispose(); };
    });
    return () => { disposed = true; cleanup?.(); };
  }, [ref, enabled, hasData, group]);
  useEffect(() => {
    if (ref.current && chartRef.current) chartRef.current.setOption(chartOptions(getComputedStyle(ref.current), data, timeAxis, metricName, axis, valueVisible, options));
  }, [ref, revision, data, timeAxis, metricName, axis, valueVisible, options]);
}
