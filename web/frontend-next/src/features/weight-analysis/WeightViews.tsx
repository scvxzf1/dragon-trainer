import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { AnalysisRow, CandidateRow, CompareResult, LayerRow, WeightResult } from "./api";
import { WeightHeatmap } from "./WeightHeatmap";
import { fmt, layerStatus, percent } from "./format";
import { ComparisonToolbar, WeightComparison, type CompareView } from "./WeightComparison";
import { GroupDiff, LayerDiff } from "./WeightDiff";
import { WeightResultSummary } from "./WeightResultSummary";
import { WeightExportButton } from "./WeightExportButton";
import { HeatmapControls, useCharts } from "./HeatmapControls";
import { HeatmapDrawer, SpectralInfo } from "./HeatmapDrawer";
import { addressText, blockOf, displayLayers, type HeatCell } from "./heatmap";
import { DraftAction, GroupChecks, useBlockSelection, type Selection } from "./DraftDialog";
import { useFilters, visibleDifferences, visibleLayers, type FilterProps } from "./layerFilters";
import { chartRows, diffRows, groupRows, layerRows } from "./exporters";

type Tab = "heatmap" | "layers" | "components" | "blocks" | "style" | "character" | "diagnostics" | "metadata";
const statusLabel: Record<string, string> = { valid: "正常", zero: "全零", missing_pair: "缺对", invalid_shape: "形状错误", nonfinite: "非有限", unsupported: "不支持", failed: "失败", unknown: "未知" };

function CandidateTable({ rows, title }: { rows: CandidateRow[]; title: string }) {
  return <div className="tool-table-wrap"><table className="tool-table"><caption>{title}</caption><thead><tr><th>名次</th><th>层名</th><th>Block & 组件</th><th>范数</th><th>贡献</th><th>评分</th><th>说明</th></tr></thead>
    <tbody>{rows.map((row, index) => <tr key={`${row.name}-${index}`}><td>{row.rank ?? index + 1}</td><td>{row.name || "—"}</td><td>{[row.block == null ? "—" : `Block ${row.block}`, row.component || "—"].join(" / ")}</td><td>{fmt(row.fro_norm)}</td><td>{percent(row.contribution)}</td><td>{fmt(row.score)}</td><td>{row.reason || "—"}</td></tr>)}</tbody>
  </table></div>;
}

function LayerTable({ rows: visible, state, update }: FilterProps & { rows: LayerRow[] }) {
  const { query, filter, sort } = state;
  const spectral = visible.some(layer => layer.spectral);
  return <>
    <div className="tool-row weight-layer-controls"><input aria-label="搜索层名或组件" value={query} onChange={event => update({ query: event.target.value })} placeholder="搜索层名或组件" />
      <select aria-label="层状态筛选" value={filter} onChange={event => update({ filter: event.target.value })}><option value="all">全部状态</option><option value="valid">正常</option><option value="zero">全零</option><option value="failed">失败</option></select>
      <select aria-label="层排序" value={sort} onChange={event => update({ sort: event.target.value })}><option value="name">层名</option><option value="fro_norm">范数</option><option value="rms">RMS</option><option value="contribution">贡献</option></select>
    </div>
    <div className="tool-table-wrap"><table className="tool-table"><thead><tr><th>逻辑层身份</th><th>组件 / 分支</th><th>状态</th><th>shape</th><th>rank / alpha</th><th>范数</th><th>RMS</th><th>贡献</th>{spectral && <th>谱指标</th>}<th>错误 / 备注</th></tr></thead>
      <tbody>{visible.map((layer, index) => <tr key={`${layer.name}-${index}`}>
        <td>{blockOf(layer) == null ? "—" : `Block ${blockOf(layer)}`} · {layer.name || layer.original_key || "未命名"}</td>
        <td>{layer.component || "—"}{layer.branch && ` / ${layer.branch}`}</td>
        <td><span className={`weight-status is-${layerStatus(layer)}`}>{statusLabel[layerStatus(layer)] || layerStatus(layer)}</span></td>
        <td>{layer.shape?.join(" × ") || "—"}</td><td>{[fmt(layer.rank), fmt(layer.alpha)].join(" / ")}</td>
        <td>{fmt(layer.fro_norm)}</td><td>{fmt(layer.rms)}</td><td>{percent(layer.contribution ?? layer.energy_contribution)}</td>
        {spectral && <td><SpectralInfo layer={layer} /></td>}
        <td>{[layer.error, ...(layer.notes || [])].filter(Boolean).join("；") || "—"}</td></tr>)}</tbody>
    </table></div>
    {!visible.length && <p className="tool-muted">没有匹配的层。</p>}
  </>;
}

function Diagnostics({ result }: { result: WeightResult }) {
  const diagnostics = result.diagnostics;
  const counts = diagnostics?.counts || {};
  const groups: [string, unknown[] | undefined][] = [["非有限层（NaN/Inf）", diagnostics?.nonfinite_layers], ["全零层", diagnostics?.zero_layers], ["缺对层", diagnostics?.missing_pair_layers], ["形状错误层", diagnostics?.invalid_shape_layers], ["离群层", diagnostics?.outlier_layers]];
  const countKeys = ["nonfinite", "zero", "missing_pair", "invalid_shape", "outlier"];
  return <div className="weight-diagnostics"><div className="tool-grid">{groups.map(([label, rows], index) => <div className="tool-metric" key={label}><strong>{fmt(rows?.length ?? counts[countKeys[index]])}</strong><span>{label}</span></div>)}</div>
    {groups.map(([label, rows]) => Boolean(rows?.length) && <details key={label}><summary>{label}明细</summary><ul>{rows?.map((row, index) => <li key={index}>{diagnosticText(row)}</li>)}</ul></details>)}
    {(result.summary.conclusion || []).map(text => <p key={text}>{text}</p>)}
  </div>;
}

function diagnosticText(value: unknown): string {
  if (typeof value === "string") return value;
  if (!value || typeof value !== "object") return String(value);
  const row = value as Record<string, unknown>;
  return [row.name || row.layer || "未命名层", row.error || row.reason || row.status].filter(Boolean).join(" · ");
}

function Metadata({ result }: { result: WeightResult }) {
  const [search, setSearch] = useState("");
  const safe = Object.entries(result.export_safe_metadata || {});
  const all = Object.entries(result.metadata || {}).filter(([key, value]) => `${key} ${value}`.toLowerCase().includes(search.toLowerCase()));
  return <div className="weight-metadata"><h3>可安全分享</h3>{safe.length ? <dl>{safe.map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl> : <p className="tool-muted">无安全元数据</p>}<details><summary>完整可读元数据</summary><input aria-label="搜索元数据" value={search} onChange={event => setSearch(event.target.value)} placeholder="搜索键或值" /><dl>{all.map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl></details></div>;
}

type Results = { result?: WeightResult; other?: WeightResult; diff?: CompareResult; taskA?: string; taskB?: string; compare: boolean };

function HistoryLinks({ result, other, taskA, taskB }: Results) {
  const tasks = [result && (taskA || result.task_id || result.taskId), other && (taskB || other.task_id || other.taskId)];
  return <>{tasks.map((task, index) => task && <Link key={index} to={`/history/${encodeURIComponent(task)}`}>
    查看训练历史{result && other && (index ? " B" : " A")}
  </Link>)}</>;
}

const tabs: [Tab, string][] = [["heatmap", "热力图"], ["layers", "全部层"], ["components", "组件"], ["blocks", "Block"], ["style", "风格候选(启发式)"], ["character", "角色候选(启发式)"], ["diagnostics", "诊断"], ["metadata", "元数据"]];

export function WeightViews(props: Results) {
  const { result, other, diff, compare } = props;
  const primary = result ?? other!;
  const comparison = result ? other : undefined;
  const label = compare ? result ? "权重 A" : "权重 B" : "区块 × 组件";
  const [tab, setTab] = useState<Tab>("heatmap");
  const [view, setView] = useState<CompareView>(diff?.compatibility.comparable ? "diff" : "side");
  useEffect(() => { setView(diff?.compatibility.comparable ? "diff" : "side"); }, [diff]);
  const [drawer, setDrawer] = useState<{ cell: HeatCell; index: number }>();
  const controls = useCharts(primary, label, view, comparison, diff);
  const { charts, sources, isDiff, scale } = controls;
  const selection = useBlockSelection();
  const left = useFilters("name"), right = useFilters("name"), differences = useFilters("delta_distance");
  const panels = sources.map(source => {
    const filters = source.result === primary ? left : right;
    const rows = tab === "layers" && !isDiff ? visibleLayers(displayLayers(source.result), filters.state) : [];
    const groups = tab === "components" ? source.result.component_summary : source.result.block_summary;
    return { ...source, filters, rows, groups };
  });
  const matches = isDiff && tab === "layers" ? visibleDifferences(diff!.layers, differences.state) : [];
  const grouped = tab === "components" ? diff?.component_diff : diff?.block_diff;
  const candidates = tab === "style" ? primary.style_top20 : primary.character_top20;
  const supportsDiff = ["heatmap", "layers", "components", "blocks"].includes(tab);
  function csv() {
    if (tab === "heatmap") return chartRows(charts);
    if (isDiff) return diffRows(tab === "layers" ? matches : grouped || []);
    return panels.flatMap(panel => tab === "layers" ? layerRows(panel.label, panel.rows) : groupRows(panel.label, panel.groups));
  }
  function showLayers() {
    if (!drawer) return;
    const filters = isDiff ? differences : panels[drawer.index].filters;
    filters.update({ query: addressText(drawer.cell), filter: "all" });
    if (charts.length > 1) setView(drawer.index ? "b" : "a");
    setTab("layers");
    setDrawer(undefined);
  }
  return <section className="tool-section" data-guide="weight-results">
    <div className="tool-section-head"><h2>分析结果</h2><HistoryLinks {...props} />
      <WeightExportButton primary={result} comparison={other} compareResult={diff} csv={supportsDiff ? csv : undefined} charts={charts} scale={scale} />
    </div>
    {diff ? <WeightComparison data={diff} /> : <>
      {result && <WeightResultSummary result={result} label="权重 A" />}
      {other && <WeightResultSummary result={other} label="权重 B" />}
    </>}
    <div className="tool-row"><DraftAction groups={selection.groups} /></div>
    <div className="weight-view-tabs"><div className="tool-row weight-tabs" role="tablist" aria-label="分析视图">{tabs.map(([key, title]) => <button type="button" role="tab" aria-selected={tab === key} key={key} onClick={() => setTab(key)}>{title}</button>)}</div>
    {supportsDiff && <>
      {comparison && <ComparisonToolbar view={view} onChange={setView} comparable={Boolean(diff?.compatibility.comparable)} />}
      {tab === "heatmap" && <HeatmapControls controls={controls} />}
      <div className={charts.length > 1 ? "weight-side-panels" : "weight-heatmap-view"}>
        {tab === "heatmap" ? charts.map((chart, index) => <WeightHeatmap key={chart.label} chart={chart} scale={scale} sharedScale={charts.length > 1} onOpen={cell => setDrawer({ cell, index })} />)
          : isDiff && diff ? tab === "layers" ? <LayerDiff rows={matches} diff={diff} {...differences} />
            : <GroupDiff rows={grouped || []} label={tab === "components" ? "组件" : "Block"} result={primary} selection={selection} />
          : panels.map(panel => <div key={panel.label}>{comparison && <h3>{panel.label}</h3>}
            {tab === "layers" ? <LayerTable rows={panel.rows} {...panel.filters} />
              : <SimpleRows result={panel.result} rows={panel.groups} component={tab === "components"} selection={selection} />}
          </div>)}
      </div>
      {drawer && <HeatmapDrawer cell={drawer.cell} metric={controls.metric} primary={primary} comparison={comparison} diff={diff}
        target={sources[drawer.index].result} selection={selection} onClose={() => setDrawer(undefined)} onLayers={showLayers} />}
    </>}
    {!supportsDiff && comparison && <h3>权重 A · {primary.file.name}</h3>}
    {(tab === "style" || tab === "character") && <>{primary.summary.heuristic_supported === false && <p role="alert" className="tool-error weight-heuristic-warning">当前模型族未提供专属启发式权重表；以下结果仅基于 Anima 28 层经验作顺序参考。</p>}<CandidateTable rows={candidates} title={tab === "style" ? "风格候选" : "角色候选"} /></>}
    {tab === "diagnostics" && <Diagnostics result={primary} />}
    {tab === "metadata" && <Metadata result={primary} />}
    </div></section>;
}

function SimpleRows({ rows, component, result, selection }: { rows: AnalysisRow[]; component: boolean; result: WeightResult; selection: Selection }) {
  return <div className="tool-table-wrap"><table className="tool-table">
    <thead><tr><th>{component ? "组件" : "Block"}</th><th>层数</th><th>范数</th><th>贡献</th><th>实验草稿</th></tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>
      <td>{row.label ?? row.component ?? row.block ?? "其他"}</td><td>{fmt(row.layer_count)}</td><td>{fmt(row.fro_norm)}</td><td>{fmt(row.contribution)}</td>
      <td><GroupChecks result={result} selection={selection} row={row} component={component} /></td>
    </tr>)}</tbody>
  </table></div>;
}
