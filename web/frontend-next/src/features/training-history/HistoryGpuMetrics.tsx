import { ChevronLeft, ChevronRight } from "lucide-react";
import { metricWindows, METRIC_WINDOW_SIZE } from "../../components/metricWindows";
import { useId, useMemo, useState } from "react";
import { MetricsChart } from "../../components/MetricsChart";
import { finiteNumber } from "../../components/trainingNumbers";
import {
  formatHistoryGpuValue,
  HISTORY_GPU_METRICS,
  historyGpuChartPoints,
  historyGpuDevices,
  historyGpuInspectionIndices,
  historyGpuPointTimestampMs, historyGpuMetricStats, historyGpuPeakInspectionIndex,
  historyGpuSampleKey,
  historyGpuSampleTime,
  historyGpuSummary,
} from "./historyGpuMetrics";
import { useHistorySystem } from "./useHistorySystem";
import "./HistoryGpuMetrics.css";

const METRICS = [
  { key: "vram_used_gb", label: "显存 (GB)", unit: "GB", colorToken: "--accent", yAxisMin: 0 },
  { key: "gpu_util", label: "GPU 利用率 (%)", unit: "%", colorToken: "--success", yAxisMin: 0, yAxisMax: 100 },
  { key: "gpu_temp", label: "GPU 温度 (°C)", unit: "°C", colorToken: "--warning", yAxisMinInterval: 1 },
] as const;

export function HistoryGpuMetrics({ points, total, whitelist = [], taskId }: {
  points: Record<string, unknown>[]; total?: number; whitelist?: number[]; taskId?: string;
}) {
  const history = useHistorySystem(taskId, points, total);
  const recentPoints = history.points;
  const devices = useMemo(() => historyGpuDevices(recentPoints), [recentPoints]);
  const [selectedKey, setSelectedKey] = useState("");
  const [selectedSample, setSelectedSample] = useState("");
  const [hiddenMetrics, setHiddenMetrics] = useState<Set<string>>(() => new Set());
  const device = devices.find((item) => item.key === selectedKey);
  const chartPoints = useMemo(() => historyGpuChartPoints(recentPoints, device?.key), [recentPoints, device?.key]);
  const metrics = METRICS.filter(({ key }) => chartPoints.some((point) => finiteNumber(point[key]) !== undefined));
  const visibleMetrics = metrics.filter(({ key }) => !hiddenMetrics.has(key));
  const group = useId();
  const [requestedSegment, setSegment] = useState<number | null>(null);
  const segment = requestedSegment !== null && requestedSegment < chartPoints.length ? requestedSegment : null;
  const [smoothing, setSmoothing] = useState(0);
  const [anchor, setAnchor] = useState<number | null>(null);
  const windowPoints = useMemo(() => segment === null ? chartPoints : chartPoints.slice(segment, segment + METRIC_WINDOW_SIZE), [chartPoints, segment]);
  const summary = useMemo(() => historyGpuSummary(chartPoints), [chartPoints]);
  const hasSummary = HISTORY_GPU_METRICS.some(({ key }) => summary[key].latest !== undefined || summary[key].peak !== undefined);
  const indices = useMemo(() => historyGpuInspectionIndices(windowPoints), [windowPoints]);
  // Keep the dropdown bounded, including when the chart or peak shortcut selects older data.
  const end = anchor === null ? indices.length : Math.min(indices.length, Math.max(1000, anchor + 501));
  const inspectionIndices = indices.slice(Math.max(0, end - 1000), end);
  const requestedIndex = inspectionIndices.find(index => historyGpuSampleKey(windowPoints[index]) === selectedSample);
  const inspectionIndex = requestedIndex ?? inspectionIndices.at(-1);
  const inspectionPoint = inspectionIndex === undefined ? undefined : windowPoints[inspectionIndex];
  const position = inspectionIndex === undefined ? -1 : indices.indexOf(inspectionIndex);
  const peak = useMemo(() => historyGpuPeakInspectionIndex(windowPoints, indices), [windowPoints, indices]);
  const inspect = (index: number | undefined) => {
    if (index === undefined) return;
    if (!inspectionIndices.includes(index)) setAnchor(indices.indexOf(index));
    setSelectedSample(historyGpuSampleKey(windowPoints[index]));
  };
  const selectTimestamp = (x: number) => inspect(indices.find(index => historyGpuPointTimestampMs(windowPoints[index]) === x));
  const selectedX = inspectionPoint && historyGpuPointTimestampMs(inspectionPoint);
  const stats = useMemo(() => METRICS.map(({ key }) => historyGpuMetricStats(windowPoints, key)), [windowPoints]);
  const timestamps = useMemo(() => windowPoints.map(historyGpuPointTimestampMs).filter((ts): ts is number => ts !== undefined), [windowPoints]);
  const toggleMetric = (key: string, visible: boolean) => setHiddenMetrics((hidden) => {
    const next = new Set(hidden);
    if (visible) next.delete(key);
    else next.add(key);
    return next;
  });
  const scope = device
    ? whitelist.length ? whitelist.includes(device.index) ? "任务已选" : "未选用" : "参与状态未确认"
    : devices.length ? whitelist.length ? `任务已选 GPU ${whitelist.join("、")}` : "参与设备未确认" : "仅有汇总记录";

  return <section className="history-gpu-metrics" aria-label="GPU 资源历史">
    <div className="history-gpu-heading">
      <div className="history-gpu-heading-main">
        <div className="history-gpu-title-row">
          <h2>GPU 资源</h2>
          {taskId && <div className="history-gpu-loading" role="status">已读取 {history.read} / {history.total ?? "未知"} 点{history.loading ? <> · 正在读取 <button type="button" onClick={history.cancel}>取消读取</button></> : null}{history.error ? <><span role="alert"> · {history.error}</span> <button type="button" onClick={history.retry}>重新读取</button></> : null}</div>}
        </div>
        <p>{device ? `GPU ${device.index} · ${device.name} · ${scope}` : scope}</p>
      </div>
      {devices.length ? <div className="history-gpu-choices" role="group" aria-label="GPU 资源范围">
        <button type="button" aria-pressed={!device} onClick={() => { setSelectedKey(""); setSelectedSample(""); setAnchor(null); }}>汇总</button>
        {devices.map((item) => <button type="button" key={item.key} aria-pressed={device?.key === item.key}
          data-selected={whitelist.length ? whitelist.includes(item.index) : undefined}
          title={`${item.name} · ${item.key} · ${whitelist.length ? whitelist.includes(item.index) ? "任务已选" : "未选用" : "参与状态未确认"}`} onClick={() => { setSelectedKey(item.key); setSelectedSample(""); setAnchor(null); }}>
          {whitelist.includes(item.index) && <span className="history-gpu-choice-dot" aria-hidden="true" />}GPU {item.index}{devices.some((other) => other !== item && other.index === item.index) ? ` · ${item.key.slice(-8)}` : ""}
        </button>)}
      </div> : null}
    </div>
    {metrics.length || hasSummary ? <div className="history-gpu-metric-content">
      {inspectionIndices.length ? <div className="history-gpu-inspection" aria-label="GPU 联合采样检查">
        <label htmlFor="history-gpu-inspection-point">同一采样点</label>
        <div className="history-gpu-navigation"><select id="history-gpu-inspection-point" value={inspectionPoint ? historyGpuSampleKey(inspectionPoint) : ""}
          onChange={(event) => setSelectedSample(event.target.value)}>
          {inspectionIndices.map((index) => <option value={historyGpuSampleKey(windowPoints[index])} key={index}>
            {historyGpuSampleTime(windowPoints[index], index + (segment ?? 0))}
          </option>)}
        </select>
          <button type="button" aria-label="上一个采样点" disabled={position <= 0} onClick={() => inspect(indices[position - 1])}><ChevronLeft size={16} /></button>
          <button type="button" aria-label="下一个采样点" disabled={position >= indices.length - 1} onClick={() => inspect(indices[position + 1])}><ChevronRight size={16} /></button>
          {peak !== undefined && <button type="button" title="定位当前窗口的原始显存峰值" aria-pressed={peak === inspectionIndex} onClick={() => inspect(peak)}>显存峰值</button>}
        </div>
        {inspectionPoint ? <div className="history-gpu-kpi-wrap" aria-label="GPU 资源摘要">
          <dl className="history-gpu-kpis" aria-label="所选采样点 GPU 数值" role="group">
            {HISTORY_GPU_METRICS.map(({ key, label, unit }) => <div key={key}>
              <dt>{label}</dt><dd>{formatHistoryGpuValue(finiteNumber(inspectionPoint[key]), unit)}</dd>
              <small>已读取峰值 {formatHistoryGpuValue(summary[key].peak, unit)}</small>
            </div>)}
          </dl>
        </div> : null}
      </div> : null}
      {metrics.length > 0 && <div className="history-gpu-toolbar"><div className="history-gpu-metric-visibility" role="group" aria-label="GPU 指标显隐">
        {metrics.map(({ key, label }) => <label className="checkbox-row" key={key}>
          <input type="checkbox" checked={!hiddenMetrics.has(key)} onChange={(event) => toggleMetric(key, event.target.checked)} />
          {label}
        </label>)}
      </div>
        <div className="chart-controls">
          <label>窗口 <select aria-label="GPU 数据窗口" value={segment ?? "all"} onChange={e => { setSegment(e.target.value === "all" ? null : Number(e.target.value)); setSelectedSample(""); setAnchor(null); }}>
            <option value="all">全部已读取</option>{metricWindows(history.total ?? chartPoints.length).map(({ start, end }) => <option key={start} value={start} disabled={start >= chartPoints.length}>{start}–{end} 点{start >= chartPoints.length ? "（未读取）" : ""}</option>)}
          </select></label>
          <label>平滑 <input type="range" aria-label="GPU 曲线平滑" min="0" max="0.95" step="0.05" value={smoothing} onChange={e => setSmoothing(Number(e.target.value))} /> <output>{Math.round(smoothing * 100)}%</output></label>
        </div>
      </div>}
      {metrics.length > 0 && <p className="data-scope">{indices.length} 个有效点{timestamps.length > 0 && ` · ${new Date(timestamps[0]).toLocaleString()} – ${new Date(timestamps[timestamps.length - 1]).toLocaleString()}`}</p>}
      <div className="history-gpu-charts">
        {metrics.map(metric => {
          const stat = stats[METRICS.indexOf(metric)];
          const format = (v: number | undefined) => formatHistoryGpuValue(v, metric.unit);
          return <MetricsChart key={`${device?.key || "total"}-${metric.key}`} points={chartPoints} metric={metric.key} label={metric.label}
            timeAxis segmentedWindow total={history.total} hidden={hiddenMetrics.has(metric.key)} controlledSegment={segment} controlledSmoothing={smoothing}
            hideControls hideScope headerMeta={`峰值 ${format(stat.peak)} · 均值 ${format(stat.average)}`}
            canvasOptions={{ ...metric, areaFill: true, connectGroup: group, selectedX, valueFormatter: format, onSelectX: selectTimestamp }} />;
        })}
      </div>
      {metrics.length > 0 && !visibleMetrics.length ? <p className="history-detail-empty">已隐藏所有 GPU 指标</p> : null}
    </div> : <p className="history-detail-empty">暂无 GPU 资源记录</p>}
  </section>;
}
