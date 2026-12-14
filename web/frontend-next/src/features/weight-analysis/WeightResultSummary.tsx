import type { AnalysisRow, WeightResult, WeightSummary } from "./api";
import { fmt, percent, statusGroup } from "./format";

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="tool-metric"><strong>{value}</strong><span>{label}</span></div>;
}

function distribution(summary: WeightSummary["rank_summary"]) {
  if (summary?.unique?.length) return summary.unique.map(fmt).join(" / ");
  if (summary?.min === summary?.max) return fmt(summary?.min);
  return `${fmt(summary?.min)} – ${fmt(summary?.max)}`;
}

export function WeightResultSummary({ result, label }: { result: WeightResult; label: string }) {
  const { summary, layers } = result;
  const count = (group: string) => layers.length ? layers.filter(layer => statusGroup(layer) === group).length : undefined;
  const ratio = summary.mid_late_vs_early_ratio;
  return <article className="weight-summary">
    <h3>{label} · {result.file.name}</h3>
    {result.disclaimer && <p className="tool-muted">{result.disclaimer}</p>}
    {result.unsupported?.unsupported ? <p role="alert" className="tool-error">{label}：{result.unsupported.reason || "此权重不支持 ΔW 分析"}</p>
      : <div className="tool-grid">
        <Metric label="模型族" value={result.model_family || "未识别"} />
        <Metric label="Adapter" value={result.adapter_type || "未识别"} />
        <Metric label="层数" value={fmt(summary.layer_count ?? summary.recognized_layer_count ?? layers.length)} />
        <Metric label="有效 / 全零 / 失败" value={[summary.valid_layer_count ?? count("valid"), summary.zero_layer_count ?? count("zero"), summary.failed_layer_count ?? count("failed")].map(fmt).join(" / ")} />
        <Metric label="Block" value={fmt(summary.block_count)} />
        <Metric label="Rank 分布" value={distribution(summary.rank_summary)} />
        <Metric label="Alpha 分布" value={distribution(summary.alpha_summary)} />
        <Metric label="覆盖率" value={percent(summary.coverage_ratio)} />
        {summary.global_fro_norm == null ? <Metric label="总能量" value={fmt(summary.total_energy)} />
          : <Metric label="全局范数" value={fmt(summary.global_fro_norm)} />}
        <Metric label="平均 RMS" value={fmt(summary.mean_rms)} />
        <Metric label="中后段 / 早段（相对深度）" value={fmt(ratio)} />
      </div>}
  </article>;
}

function difference(primary?: number, comparison?: number) {
  return primary == null || comparison == null ? "—" : fmt(comparison - primary);
}

function componentNorms(rows: AnalysisRow[]) {
  return new Map(rows.map(row => [row.label || row.component || "其他", row.fro_norm]));
}

export function WeightComparison({ primary, comparison }: { primary: WeightResult; comparison: WeightResult }) {
  if (primary.unsupported?.unsupported || comparison.unsupported?.unsupported) return null;
  const first = primary.summary;
  const second = comparison.summary;
  if (!first.layer_count || !second.layer_count) return null;
  const left = componentNorms(primary.component_summary);
  const right = componentNorms(comparison.component_summary);
  const components = [...new Set([...left.keys(), ...right.keys()])];
  return <section className="weight-comparison">
    <div className="tool-grid">
      <Metric label="B - A 层数" value={difference(first.layer_count, second.layer_count)} />
      {first.global_fro_norm != null && second.global_fro_norm != null
        ? <Metric label="B - A 全局范数" value={difference(first.global_fro_norm, second.global_fro_norm)} />
        : <Metric label="B - A 总能量" value={difference(first.total_energy, second.total_energy)} />}
    </div>
    {components.length > 0 && <><h3>组件差值 · B - A</h3>
      <div className="tool-table-wrap"><table className="tool-table">
        <thead><tr><th>组件</th><th>A 范数</th><th>B 范数</th><th>差值</th></tr></thead>
        <tbody>{components.map(name => <tr key={name}><td>{name}</td><td>{fmt(left.get(name))}</td><td>{fmt(right.get(name))}</td>
          <td>{difference(left.get(name), right.get(name))}</td></tr>)}</tbody>
      </table></div></>}
  </section>;
}
