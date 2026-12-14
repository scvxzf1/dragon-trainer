import { CommandDialog } from "../../components/CommandDialog";
import type { CompareResult, LayerAddress, LayerRow, WeightResult } from "./api";
import { fmt, layerStatus, percent } from "./format";
import { addressText, displayLayers, metricNames, valueText, type HeatCell, type MetricKey } from "./heatmap";
import { BlockCheckbox, type Selection } from "./DraftDialog";

export function SpectralInfo({ layer }: { layer: LayerRow }) {
  const data = layer.spectral;
  if (!data) return <>—</>;
  return <>有效秩 {fmt(data.effective_rank)} · rank_90 {fmt(data.rank_90)} · rank_95 {fmt(data.rank_95)} · top1_energy_ratio {percent(data.top1_energy_ratio)}</>;
}

function LayerDetails({ layer }: { layer: LayerRow }) {
  return <article>
    <strong>{layer.original_key || layer.name || layer.label || "未命名层"}</strong>
    <p>shape {layer.shape?.join(" × ") || "—"} · rank / alpha {fmt(layer.rank)} / {fmt(layer.alpha)}</p>
    <p>范数 {fmt(layer.fro_norm)} · RMS {fmt(layer.rms)} · 能量占比 {percent(layer.energy_contribution)}</p>
    {layer.spectral && <p><SpectralInfo layer={layer} /></p>}
    <p className={layer.error ? "tool-error" : "tool-muted"}>{[layerStatus(layer), layer.error, ...layer.notes || []].filter(Boolean).join(" · ")}</p>
  </article>;
}

export function HeatmapDrawer({ cell, metric, primary, comparison, diff, target, selection, onClose, onLayers }: {
  cell: HeatCell; metric: MetricKey; primary: WeightResult; comparison?: WeightResult; diff?: CompareResult;
  target: WeightResult; selection: Selection; onClose: () => void; onLayers: () => void;
}) {
  const matches = (layer: LayerAddress) => addressText(layer) === addressText(cell);
  const differences = diff?.layers.filter(matches) || [];
  return <CommandDialog title={addressText(cell)} backdropClassName="weight-drawer" onClose={onClose}>
    <p>{metricNames[metric]} {valueText(metric, cell.value)} · {cell.status}</p>
    <div className="tool-row">
      <button type="button" onClick={onLayers}>在全部层中查看</button>
      <BlockCheckbox result={target} row={cell} selection={selection} label="勾选加入实验草稿" />
    </div>
    {[primary, comparison].map((result, index) => {
      if (!result) return null;
      const layers = displayLayers(result).filter(matches);
      return <section key={index}>
        <h3>{comparison && (index ? "B · " : "A · ")}{result.file.name}</h3>
        {layers.map((layer, position) => <LayerDetails key={position} layer={layer} />)}
        {!layers.length && <p className="tool-muted">无对应层明细{result === target && cell.top && ` · 最高层 ${cell.top}`}</p>}
      </section>;
    })}
    {differences.length > 0 && <h3>A/B 差异</h3>}
    {differences.map((row, index) => <article key={index}>
      <strong>{row.name}</strong><p>A / B 范数 {fmt(row.fro_a)} / {fmt(row.fro_b)} · 范数差值 {fmt(row.norm_delta)}</p>
      <p>真实距离 {fmt(row.delta_distance)} · 余弦相似度 {fmt(row.cosine_similarity)}</p>
      <p>{row.match_status} {row.reason}</p>
    </article>)}
  </CommandDialog>;
}
