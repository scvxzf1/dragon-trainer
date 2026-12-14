import { useEffect, useMemo, useState } from "react";
import type { CandidateRow, CompareResult, LayerRow, WeightResult } from "./api";
import { WeightHeatmap } from "./WeightHeatmap";
import { fmt, layerStatus, percent, statusGroup } from "./format";
import { ComparisonToolbar, type CompareView } from "./WeightComparison";
import { DiffHeatmap, GroupDiff, LayerDiff } from "./WeightDiff";

type Tab = "heatmap" | "layers" | "components" | "blocks" | "style" | "character" | "diagnostics" | "metadata";
const statusLabel: Record<string, string> = { valid: "正常", zero: "全零", missing_pair: "缺对", invalid_shape: "形状错误", nonfinite: "非有限", unsupported: "不支持", failed: "失败", unknown: "未知" };

function CandidateTable({ rows, title }: { rows: CandidateRow[]; title: string }) {
  return <div className="tool-table-wrap"><table className="tool-table"><caption>{title}</caption><thead><tr><th>名次</th><th>层名</th><th>Block & 组件</th><th>范数</th><th>贡献</th><th>评分</th><th>说明</th></tr></thead>
    <tbody>{rows.map((row, index) => <tr key={`${row.name}-${index}`}><td>{row.rank ?? index + 1}</td><td>{row.name || "—"}</td><td>{[row.block == null ? "—" : `Block ${row.block}`, row.component || "—"].join(" / ")}</td><td>{fmt(row.fro_norm)}</td><td>{percent(row.contribution)}</td><td>{fmt(row.score)}</td><td>{row.reason || "—"}</td></tr>)}</tbody>
  </table></div>;
}

function LayerTable({ rows }: { rows: LayerRow[] }) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [sort, setSort] = useState("name");
  const visible = useMemo(() => rows.filter(layer => {
    const text = `${layer.name || ""} ${layer.component || ""} ${layer.branch || ""}`.toLowerCase();
    return text.includes(query.toLowerCase()) && (filter === "all" || statusGroup(layer) === filter);
  }).sort((left, right) => {
    if (sort === "name") return (left.name || "").localeCompare(right.name || "");
    return (Number(right[sort as keyof LayerRow]) || 0) - (Number(left[sort as keyof LayerRow]) || 0);
  }), [rows, query, filter, sort]);
  return <>
    <div className="tool-row weight-layer-controls"><input aria-label="搜索层名或组件" value={query} onChange={event => setQuery(event.target.value)} placeholder="搜索层名或组件" />
      <select aria-label="层状态筛选" value={filter} onChange={event => setFilter(event.target.value)}><option value="all">全部状态</option><option value="valid">正常</option><option value="zero">全零</option><option value="failed">失败</option></select>
      <select aria-label="层排序" value={sort} onChange={event => setSort(event.target.value)}><option value="name">层名</option><option value="fro_norm">范数</option><option value="rms">RMS</option><option value="contribution">贡献</option></select>
    </div>
    <div className="tool-table-wrap"><table className="tool-table"><thead><tr><th>逻辑层身份</th><th>组件 / 分支</th><th>状态</th><th>shape</th><th>rank / alpha</th><th>范数</th><th>RMS</th><th>贡献</th><th>错误 / 备注</th></tr></thead>
      <tbody>{visible.map((layer, index) => <tr key={`${layer.name}-${index}`}><td>{layer.block == null ? "—" : `Block ${layer.block}`} · {layer.name || "未命名"}</td><td>{layer.component || "—"}{layer.branch && ` / ${layer.branch}`}</td><td><span className={`weight-status is-${layerStatus(layer)}`}>{statusLabel[layerStatus(layer)] || layerStatus(layer)}</span></td><td>{layer.shape?.join(" × ") || "—"}</td><td>{[fmt(layer.rank), fmt(layer.alpha)].join(" / ")}</td><td>{fmt(layer.fro_norm)}</td><td>{fmt(layer.rms)}</td><td>{percent(layer.contribution ?? layer.energy_contribution)}</td><td>{[layer.error, ...(layer.notes || [])].filter(Boolean).join("；") || "—"}</td></tr>)}</tbody>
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

function WeightPanel({ tab, result, label, sharedMax }: { tab: Tab; result: WeightResult; label: string; sharedMax?: number }) {
  if (tab === "heatmap") return <WeightHeatmap data={result.heatmap} label={label}
    maxValue={sharedMax ?? result.heatmap?.max_value ?? 0} sharedScale={sharedMax != null}
    mappedLayers={result.layers.filter(layer => typeof layer.block === "number").length} totalLayers={result.layers.length} />;
  if (tab === "layers") return <LayerTable rows={result.layers} />;
  if (tab === "components") return <SimpleRows rows={result.component_summary} columns={["组件", "层数", "范数", "贡献"]} />;
  return <SimpleRows rows={result.block_summary} columns={["Block", "层数", "范数", "贡献"]} />;
}

function DiffPanel({ tab, data }: { tab: Tab; data: CompareResult }) {
  if (tab === "heatmap") return <DiffHeatmap data={data.heatmap} />;
  if (tab === "layers") return <LayerDiff rows={data.layers} />;
  if (tab === "components") return <GroupDiff rows={data.component_diff} label="组件" />;
  return <GroupDiff rows={data.block_diff} label="Block" />;
}

export function WeightViews({ primary, comparison, diff, primaryLabel = "权重 A" }: { primary?: WeightResult; comparison?: WeightResult; diff?: CompareResult; primaryLabel?: string }) {
  const [tab, setTab] = useState<Tab>("heatmap");
  const [view, setView] = useState<CompareView>(diff?.compatibility.comparable ? "diff" : "side");
  useEffect(() => {
    if (diff?.compatibility.comparable) setView("diff");
    else setView(current => (current === "diff" ? "side" : current));
  }, [diff]);
  if (!primary) return null;
  const maxValue = Math.max(primary.heatmap?.max_value || 0, comparison?.heatmap?.max_value || 0);
  const tabs: [Tab, string][] = [["heatmap", "热力图"], ["layers", "全部层"], ["components", "组件"], ["blocks", "Block"], ["style", "风格候选(启发式)"], ["character", "角色候选(启发式)"], ["diagnostics", "诊断"], ["metadata", "元数据"]];
  const candidates = tab === "style" ? primary.style_top20 : primary.character_top20;
  const supportsDiff = ["heatmap", "layers", "components", "blocks"].includes(tab);
  const parallel = comparison && view === "side";
  return <div className="weight-view-tabs"><div className="tool-row weight-tabs" role="tablist" aria-label="分析视图">{tabs.map(([key, label]) => <button type="button" role="tab" aria-selected={tab === key} key={key} onClick={() => setTab(key)}>{label}</button>)}</div>
    {supportsDiff && <>
      {comparison && <ComparisonToolbar view={view} onChange={setView} comparable={Boolean(diff?.compatibility.comparable)} />}
      {diff && view === "diff" ? <DiffPanel tab={tab} data={diff} /> :
        <div className={parallel ? "weight-side-panels" : "weight-heatmap-view"}>
          {view !== "b" && <div>{comparison && tab !== "heatmap" && <h3>{primaryLabel}</h3>}
            <WeightPanel tab={tab} label={primaryLabel} result={primary} sharedMax={parallel ? maxValue : undefined} /></div>}
          {comparison && view !== "a" && <div>{tab !== "heatmap" && <h3>权重 B</h3>}
            <WeightPanel tab={tab} label="权重 B" result={comparison} sharedMax={parallel ? maxValue : undefined} /></div>}
        </div>}
    </>}
    {!supportsDiff && comparison && <h3>权重 A · {primary.file.name}</h3>}
    {(tab === "style" || tab === "character") && <>{primary.summary.heuristic_supported === false && <p role="alert" className="tool-error weight-heuristic-warning">当前模型族未提供专属启发式权重表；以下结果仅基于 Anima 28 层经验作顺序参考。</p>}<CandidateTable rows={candidates} title={tab === "style" ? "风格候选" : "角色候选"} /></>}
    {tab === "diagnostics" && <Diagnostics result={primary} />}
    {tab === "metadata" && <Metadata result={primary} />}
  </div>;
}

function SimpleRows({ rows, columns }: { rows: Array<Record<string, unknown>>; columns: string[] }) {
  const isComponent = columns[0] === "组件";
  const fields = isComponent ? ["label", "layer_count", "fro_norm", "contribution"] : ["block", "layer_count", "fro_norm", "contribution"];
  return <div className="tool-table-wrap"><table className="tool-table"><thead><tr>{columns.map(column => <th key={column}>{column}</th>)}</tr></thead><tbody>{rows.map((row, index) => <tr key={index}>{fields.map(field => {
    const value = field === "block" ? (row.label ?? row.block ?? "其他") : row[field];
    return <td key={field}>{typeof value === "number" ? fmt(value) : String(value ?? "—")}</td>;
  })}</tr>)}</tbody></table></div>;
}
