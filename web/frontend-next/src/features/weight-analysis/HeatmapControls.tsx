import { useMemo, useState } from "react";
import type { CompareResult, WeightResult } from "./api";
import { branchNames, differenceChart, diffMetrics, metrics, weightChart, type Scale } from "./heatmap";
import type { CompareView } from "./WeightComparison";

export function useCharts(primary: WeightResult, label: string, view: CompareView, comparison?: WeightResult, diff?: CompareResult) {
  const [branch, setBranch] = useState("main");
  const [scale, setScale] = useState<Scale>("linear");
  const [metric, setMetric] = useState<keyof typeof metrics>("norm");
  const [difference, setDifference] = useState<keyof typeof diffMetrics>("distance");
  const isDiff = view === "diff" && !!diff;
  const sources = useMemo(() => [
    ...view !== "b" ? [{ result: primary, label }] : [],
    ...comparison && view !== "a" ? [{ result: comparison, label: "权重 B" }] : [],
  ], [primary, comparison, label, view]);
  const branches = useMemo(() => branchNames(...sources.map(source => source.result), isDiff ? diff : undefined), [sources, diff, isDiff]);
  const activeBranch = branches.includes(branch) ? branch : "main";
  const spectral = sources.some(({ result }) => result.layers.some(layer => layer.spectral != null));
  const activeMetric = metric === "effective_rank" && !spectral ? "norm" : metric;
  const charts = useMemo(() => {
    if (isDiff) return [differenceChart(diff, activeBranch, difference)];
    const maps = sources.map(source => weightChart(source.result, source.label, activeBranch, activeMetric));
    const max = Math.max(...maps.map(chart => chart.max));
    return maps.map(chart => ({ ...chart, max }));
  }, [isDiff, diff, activeBranch, activeMetric, difference, sources]);
  return { sources, charts, isDiff, spectral, branches, branch: activeBranch, setBranch, scale, setScale,
    metric: isDiff ? difference : activeMetric,
    changeMetric: (value: string) => isDiff ? setDifference(value as keyof typeof diffMetrics) : setMetric(value as keyof typeof metrics) };
}

export function HeatmapControls({ controls }: { controls: ReturnType<typeof useCharts> }) {
  const { isDiff, metric, changeMetric, scale, setScale, branches, branch, setBranch, spectral } = controls;
  return <div className="tool-row weight-chart-controls" role="group" aria-label="热力图设置">
    <label>指标 <select aria-label={isDiff ? "差异热图指标" : "热力图指标"} value={metric} onChange={event => changeMetric(event.target.value)}>
      {Object.entries(isDiff ? diffMetrics : metrics).map(([key, label]) =>
        (key !== "effective_rank" || spectral) && <option key={key} value={key}>{label}</option>)}
    </select></label>
    <label>色阶 <select aria-label="热力图色阶" value={scale} onChange={event => setScale(event.target.value as Scale)}>
      <option value="linear">线性</option><option value="log1p">log1p</option>
    </select></label>
    {branches.length > 1 && <label>分支 <select aria-label="热力图分支" value={branch} onChange={event => setBranch(event.target.value)}>
      {branches.map(name => <option key={name} value={name}>{name === "main" ? "主干 (main)" : name}</option>)}
    </select></label>}
    <small className="tool-muted">点击数值查看层详情 · 斜纹为缺层 · ! 含失败层 · — 无可用数据</small>
  </div>;
}
