import type { WeightResult, WeightSummary } from "./api";
import { fmt, percent, statusGroup } from "./format";
import { AdapterDetailsPanel, hasAdapterDetails } from "./AdapterDetailsPanel";

export function Metric({ label, value }: { label: string; value: string }) {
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
  const spectral = summary.spectral_summary;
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
        {spectral && <>
          <Metric label="平均有效秩" value={fmt(spectral.mean_effective_rank)} />
          <Metric label="平均稳定秩" value={fmt(spectral.mean_stable_rank)} />
          <Metric label="秩利用率" value={percent(spectral.mean_rank_utilization)} />
        </>}
        <Metric label="中后段 / 早段（相对深度）" value={fmt(ratio)} />
      </div>}
    {hasAdapterDetails(result) && <AdapterDetailsPanel details={result.adapter_details} />}
  </article>;
}
