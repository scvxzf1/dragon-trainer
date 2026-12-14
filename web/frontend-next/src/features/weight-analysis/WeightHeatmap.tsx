import { fmt } from "./format";
import { diverges, intensity, metricNames, valueText, type Chart, type HeatCell, type Scale } from "./heatmap";
import "./WeightHeatmap.css";

const statuses: Record<string, string> = { matched: "匹配", only_a: "仅 A", only_b: "仅 B", incompatible: "不兼容", missing: "缺层", zero: "零范数" };
const descriptions = {
  norm: "静态 ΔW Frobenius 范数之和", energy: "各层能量占比之和", rms: "层平均 RMS", effective_rank: "有谱数据的层平均有效秩",
  distance: "颜色越深，真实距离越大", delta: "主色表示增加，红色表示减少", cosine: "主色表示同向，红色表示反向，固定范围 [-1, 1]",
};

function color(level: number) {
  const tone = level < 0 ? "var(--danger)" : "var(--primary)";
  return `color-mix(in srgb, ${tone} ${Math.round(10 + Math.abs(level) * 48)}%, var(--surface))`;
}

type Props = { chart: Chart; scale: Scale; sharedScale: boolean; onOpen: (cell: HeatCell) => void };

function GridCell({ chart, scale, onOpen, cell }: Omit<Props, "sharedScale"> & { cell: HeatCell }) {
  const { value, component, block, failed, status } = cell;
  const { metric, max } = chart;
  const missing = ["missing", "only_a", "only_b"].includes(status);
  const text = valueText(metric, value);
  const prefix = `Block ${block} / ${component}`;
  const info = chart.total == null
    ? `${prefix} · ${statuses[status] || status} · ${chart.label} ${text} · 余弦 ${fmt(cell.cosine)}`
    : `${prefix}\n${metricNames[metric]}: ${text}\n层数: ${cell.count}\n最高层: ${cell.top || "—"}${missing ? " · 缺层" : ""}`;
  const detail = info + (failed ? " · 含失败层" : "");
  const level = value && intensity(value, max, scale) * (diverges(metric) && value < 0 ? -1 : 1);
  const type = missing ? "missing" : value == null ? "unavailable" : value === 0 ? "zero" : "value";
  return <td className={`weight-heatmap-${type}${failed ? " weight-heatmap-failed" : ""}`}
    title={detail} aria-label={detail.replaceAll("\n", "，")} tabIndex={0} aria-haspopup="dialog"
    style={level ? { backgroundColor: color(level) } : undefined} onClick={() => onOpen(cell)}
    onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onOpen(cell); } }}>
    {failed && <strong>! </strong>}{text}
  </td>;
}

export function WeightHeatmap({ chart, scale, sharedScale, onOpen }: Props) {
  const { metric, rows, components, max, label, mapped, total } = chart;
  const signed = diverges(metric);
  const hasBlocks = rows.length > 0 && components.length > 0;
  const allZero = metric === "norm" && rows.some(row => row.some(cell => cell.value === 0)) && !rows.some(row => row.some(cell => cell.value));
  return <div className="weight-heatmap">
    <div className="weight-heatmap-heading"><h3>{label}</h3>
      <div className="weight-heatmap-legend" aria-label={`${metricNames[metric]}色阶`}>
        <span>{signed ? fmt(-max) : "0"}</span>
        {(signed ? [-1, -0.5, 0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]).map(level =>
          <i key={level} style={{ backgroundColor: level ? color(level) : "var(--surface)" }} />)}
        <span>{valueText(metric, max)}</span>
      </div>
    </div>
    <p className="tool-muted weight-heatmap-note">{descriptions[metric]}。
      {total != null && `颜色按${sharedScale ? "A/B 共同" : "本权重"}最大值归一化，非 prompt 激活。 纳入 ${mapped}/${total} 层。`}
      {allZero && " 检测到有效零值格子（全零 ΔW）"}
    </p>
    {hasBlocks ? <div className="weight-heatmap-scroll" role="region" aria-label={`${label}热力图`} tabIndex={0}>
      <table className="weight-heatmap-table">
        <thead><tr><th scope="col">Block</th>{components.map(component => <th scope="col" key={component}>{component}</th>)}</tr></thead>
        <tbody>{rows.map(row => <tr key={row[0].block}><th scope="row">{row[0].block}</th>
          {row.map(cell => <GridCell key={cell.component} chart={chart} cell={cell} scale={scale} onOpen={onOpen} />)}
        </tr>)}</tbody>
      </table>
    </div> : <p className="weight-heatmap-empty">没有识别到带编号的 Block，无法生成热图；组件视图仍可查看全部已分析层。</p>}
  </div>;
}
