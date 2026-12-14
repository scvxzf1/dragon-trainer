import { useMemo, useState } from "react";
import type { CompareGroup, CompareLayerRow, CompareResult } from "./api";
import { fmt, percent } from "./format";

const statuses: Record<string, string> = { matched: "匹配", only_a: "仅 A", only_b: "仅 B", incompatible: "不兼容" };
const filters = [["all", "全部"], ["matched", "仅匹配"], ["only_a", "仅 A"], ["only_b", "仅 B"], ["incompatible", "不兼容"], ["flipped", "方向反转 (cosine < 0)"]] as const;
type SortKey = "delta_distance" | "relative_distance";

function DiffMetrics({ row }: { row: CompareLayerRow | CompareGroup }) {
  return <><td>{fmt(row.fro_a)}</td><td>{fmt(row.fro_b)}</td><td>{fmt(row.norm_delta)}</td>
    <td>{fmt(row.delta_distance)}</td><td>{fmt(row.cosine_similarity)}</td></>;
}

function DiffHeaders() {
  return <><th>A 范数</th><th>B 范数</th><th>范数 B − A</th><th>真实距离</th><th>余弦</th></>;
}

export function GroupDiff({ rows, label }: { rows: CompareGroup[]; label: string }) {
  if (!rows.length) return <p className="tool-muted">暂无{label}差异数据。</p>;
  return <div className="tool-table-wrap"><table className="tool-table weight-diff-table">
    <thead><tr><th>{label}</th><th>匹配 / 仅 A / 仅 B</th><DiffHeaders /></tr></thead>
    <tbody>{rows.map((row, index) => <tr key={`${row.label}-${index}`}>
      <td>{row.label}</td><td>{row.matched_count} / {row.only_a} / {row.only_b}</td><DiffMetrics row={row} />
    </tr>)}</tbody>
  </table></div>;
}

export function LayerDiff({ rows }: { rows: CompareLayerRow[] }) {
  const [filter, setFilter] = useState("all");
  const [sort, setSort] = useState<SortKey>("delta_distance");
  const [query, setQuery] = useState("");
  const visible = useMemo(() => rows.filter(row => {
    if (![row.name, row.component, row.branch].join(" ").toLowerCase().includes(query.trim().toLowerCase())) return false;
    if (filter === "flipped") return (row.cosine_similarity ?? 0) < 0;
    return filter === "all" || row.match_status === filter;
  }).sort((left, right) => {
    const a = left[sort], b = right[sort];
    if (a == null && b == null) return 0;
    if (a == null) return 1;
    if (b == null) return -1;
    return b - a;
  }), [rows, filter, sort, query]);
  return <>
    <div className="tool-row weight-layer-controls" role="group" aria-label="差异层筛选">
      <input aria-label="搜索差异层" placeholder="搜索层名、组件或分支" value={query} onChange={event => setQuery(event.target.value)} />
      {filters.map(([key, label]) => <button type="button" key={key} aria-pressed={filter === key} onClick={() => setFilter(key)}>{label}</button>)}
      <select aria-label="差异层排序" value={sort} onChange={event => setSort(event.target.value as SortKey)}>
        <option value="delta_distance">距离最大排序</option><option value="relative_distance">相对变化最大排序</option>
      </select>
    </div>
    <div className="tool-table-wrap"><table className="tool-table weight-diff-table">
      <thead><tr><th>逻辑层身份</th><th>组件 / 分支</th><th>状态</th><DiffHeaders /><th>相对距离</th><th>RMS A / B</th><th>能量占比变化</th><th>说明</th></tr></thead>
      <tbody>{visible.map((row, index) => <tr key={`${row.name}-${index}`}>
        <td>{row.block != null && `Block ${row.block} · `}{row.name}</td>
        <td>{[row.component, row.branch].filter(Boolean).join(" / ")}</td><td>{statuses[row.match_status]}</td>
        <DiffMetrics row={row} /><td>{percent(row.relative_distance ?? undefined)}</td>
        <td>{fmt(row.rms_a)} / {fmt(row.rms_b)}</td><td>{percent(row.energy_share_delta ?? undefined)}</td><td>{row.reason || "—"}</td>
      </tr>)}</tbody>
    </table></div>
    {!visible.length && <p className="tool-muted">没有匹配的层。</p>}
  </>;
}

export function DiffHeatmap({ data }: { data: CompareResult["heatmap"] }) {
  const [metric, setMetric] = useState("distance");
  const distance = metric === "distance";
  const matrix = distance ? data.distance_matrix : data.norm_delta_matrix;
  const max = distance ? data.max_distance : data.max_abs_norm_delta;
  const label = distance ? "真实距离" : "范数差值 (B − A)";
  if (!data.blocks.length || !data.components.length) return <p className="weight-heatmap-empty">没有可绘制的 Block 差异，请查看全部层或组件。</p>;
  return <div className="weight-heatmap">
    <div className="tool-row">
      <select aria-label="差异热图指标" value={metric} onChange={event => setMetric(event.target.value)}>
        <option value="distance">真实距离</option><option value="delta">范数差值 (B − A)</option>
      </select>
      <span className="tool-muted">{distance ? "颜色越深，距离越大" : "主色表示增加，红色表示减少"} · 色标上限 {fmt(max)} · — 无数据</span>
    </div>
    <div className="weight-heatmap-scroll" role="region" aria-label={`${label}热力图`} tabIndex={0}>
      <table className="weight-heatmap-table">
        <thead><tr><th scope="col">Block</th>{data.components.map(component => <th scope="col" key={component}>{component}</th>)}</tr></thead>
        <tbody>{data.blocks.map((block, row) => <tr key={block}><th scope="row">{block}</th>
          {data.components.map((component, column) => {
            const value = matrix[row]?.[column];
            const status = data.status_matrix[row]?.[column];
            const detail = `Block ${block} / ${component} · ${statuses[status] || status || "—"} · ${label} ${fmt(value)} · 余弦 ${fmt(data.cosine_matrix[row]?.[column])}`;
            const level = value && max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
            const color = value != null && value < 0 ? "var(--danger)" : "var(--primary)";
            return <td key={component} title={detail} aria-label={detail} className={value == null ? "weight-heatmap-zero" : "weight-heatmap-value"}
              style={level ? { backgroundColor: `color-mix(in srgb, ${color} ${Math.round(10 + level * 48)}%, var(--surface))` } : undefined}>{fmt(value)}</td>;
          })}
        </tr>)}</tbody>
      </table>
    </div>
  </div>;
}
