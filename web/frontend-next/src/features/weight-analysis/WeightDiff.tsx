import type { CompareGroup, CompareLayerRow, CompareResult, LayerAddress, LayerRow, WeightResult } from "./api";
import { GroupChecks, type Selection } from "./DraftDialog";
import { addressText, blockOf } from "./heatmap";
import { SpectralInfo } from "./HeatmapDrawer";
import type { FilterProps } from "./layerFilters";
import { fmt, percent } from "./format";

const statuses: Record<string, string> = { matched: "匹配", only_a: "仅 A", only_b: "仅 B", incompatible: "不兼容" };
const filters = [["all", "全部"], ["matched", "仅匹配"], ["only_a", "仅 A"], ["only_b", "仅 B"], ["incompatible", "不兼容"], ["flipped", "方向反转 (cosine < 0)"]] as const;

function DiffMetrics({ row }: { row: CompareLayerRow | CompareGroup }) {
  return <><td>{fmt(row.fro_a)}</td><td>{fmt(row.fro_b)}</td><td>{fmt(row.norm_delta)}</td>
    <td>{fmt(row.delta_distance)}</td><td>{fmt(row.cosine_similarity)}</td></>;
}

function DiffHeaders() {
  return <><th>A 范数</th><th>B 范数</th><th>范数 B − A</th><th>真实距离</th><th>余弦</th></>;
}

export function GroupDiff({ rows, label, result, selection }: {
  rows: (CompareGroup & LayerAddress)[]; label: string; result: WeightResult; selection: Selection;
}) {
  if (!rows.length) return <p className="tool-muted">暂无{label}差异数据。</p>;
  return <div className="tool-table-wrap"><table className="tool-table weight-diff-table">
    <thead><tr><th>{label}</th><th>匹配 / 仅 A / 仅 B</th><DiffHeaders /><th>实验草稿（A）</th></tr></thead>
    <tbody>{rows.map((row, index) => <tr key={`${row.label}-${index}`}>
      <td>{row.label}</td><td>{row.matched_count} / {row.only_a} / {row.only_b}</td><DiffMetrics row={row} />
      <td><GroupChecks selection={selection} result={result} row={row} component={label === "组件"} /></td>
    </tr>)}</tbody>
  </table></div>;
}

function spectra(result: WeightResult) {
  const layers = new Map<string, LayerRow>();
  for (const layer of result.layers) {
    if (layer.spectral) layers.set(`${addressText(layer)}|${layer.name}`, layer);
  }
  return layers;
}

export function LayerDiff({ rows: visible, state, update, diff }: FilterProps & { rows: CompareLayerRow[]; diff: CompareResult }) {
  const { filter, sort, query } = state;
  const spectraBySide = [spectra(diff.primary), spectra(diff.comparison)];
  const spectral = spectraBySide.some(layers => layers.size);
  return <>
    <div className="tool-row weight-layer-controls" role="group" aria-label="差异层筛选">
      <input aria-label="搜索差异层" placeholder="搜索层名、组件或分支" value={query} onChange={event => update({ query: event.target.value })} />
      {filters.map(([key, label]) => <button type="button" key={key} aria-pressed={filter === key} onClick={() => update({ filter: key })}>{label}</button>)}
      <select aria-label="差异层排序" value={sort} onChange={event => update({ sort: event.target.value })}>
        <option value="delta_distance">距离最大排序</option><option value="relative_distance">相对变化最大排序</option>
      </select>
    </div>
    <div className="tool-table-wrap"><table className="tool-table weight-diff-table">
      <thead><tr><th>逻辑层身份</th><th>组件 / 分支</th><th>状态</th><DiffHeaders /><th>相对距离</th><th>RMS A / B</th><th>能量占比变化</th>{spectral && <th>谱指标 A / B</th>}<th>说明</th></tr></thead>
      <tbody>{visible.map((row, index) => <tr key={`${row.name}-${index}`}>
        <td>{blockOf(row) != null && `Block ${blockOf(row)} · `}{row.name}</td>
        <td>{[row.component, row.branch].filter(Boolean).join(" / ")}</td><td>{statuses[row.match_status]}</td>
        <DiffMetrics row={row} /><td>{percent(row.relative_distance ?? undefined)}</td>
        <td>{fmt(row.rms_a)} / {fmt(row.rms_b)}</td><td>{percent(row.energy_share_delta ?? undefined)}</td>
        {spectral && <td>{spectraBySide.map((layers, side) => <div key={side}>
          {side ? "B" : "A"} · <SpectralInfo layer={layers.get(`${addressText(row)}|${row.name}`) ?? {}} />
        </div>)}</td>}
        <td>{row.reason || "—"}</td>
      </tr>)}</tbody>
    </table></div>
    {!visible.length && <p className="tool-muted">没有匹配的层。</p>}
  </>;
}
