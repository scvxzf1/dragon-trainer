import type { CompareResult } from "./api";
import { fmt, percent } from "./format";
import { Metric, WeightResultSummary } from "./WeightResultSummary";
import { hasAdapterDetails } from "./AdapterDetailsPanel";

export type CompareView = "a" | "b" | "diff" | "side";
const views = [["a", "A"], ["b", "B"], ["diff", "差异"], ["side", "并列"]] as const;

export function ComparisonToolbar({ view, onChange, comparable }: {
  view: CompareView; onChange: (view: CompareView) => void; comparable: boolean;
}) {
  return <div className="weight-compare-toolbar" role="group" aria-label="对比视图">
    {views.map(([value, label]) => <button type="button" key={value} aria-pressed={view === value}
      disabled={value === "diff" && !comparable} onClick={() => onChange(value)}>{label}</button>)}
  </div>;
}

export function WeightComparison({ data }: { data: CompareResult }) {
  const { compatibility, coverage, summary } = data;
  const counts = [coverage.matched, coverage.only_a, coverage.only_b, coverage.incompatible];
  const total = counts.reduce((sum, count) => sum + count, 0);
  const warnings = [
    !compatibility.comparable && "权重不可比，已禁用差异视图",
    !compatibility.same_family && "跨模型族",
    !compatibility.same_architecture && "架构不同",
    compatibility.base_model_match === "mismatch" && "底座模型不匹配",
    compatibility.base_model_match === "unknown" && "底座模型未确认",
  ].filter(Boolean);
  return <section className="weight-comparison" aria-label="对比摘要">
    {warnings.length > 0 && <p role="alert" className="tool-error">{[...warnings, compatibility.reason].filter(Boolean).join(" · ")}</p>}
    <div className="tool-grid">
      {compatibility.comparable && <>
        <Metric label="全局真实距离" value={fmt(summary.global_distance)} />
        <Metric label="全局余弦" value={fmt(summary.global_cosine)} />
        <Metric label="相对距离" value={percent(summary.relative_distance ?? undefined)} />
        <Metric label="方向反转层数" value={fmt(summary.flipped_layer_count)} />
        <Metric label="全局范数差值 (B − A)" value={fmt(summary.global_norm_delta)} />
      </>}
      <Metric label="匹配覆盖率" value={total ? percent(coverage.matched / total) : "—"} />
      <Metric label="匹配 / 仅 A / 仅 B / 不兼容" value={counts.map(fmt).join(" / ")} />
    </div>
    {[data.primary, data.comparison].map((result, index) => {
      const label = index === 0 ? "权重 A" : "权重 B";
      return <details key={label} open={Boolean(result.unsupported?.unsupported || hasAdapterDetails(result) || result.summary.spectral_summary)}>
        <summary>{label} · {result.file.name} · {result.model_family || "未知模型族"} · 范数 {fmt(index === 0 ? summary.global_norm_a : summary.global_norm_b)}</summary>
        <WeightResultSummary result={result} label={label} />
      </details>;
    })}
  </section>;
}
