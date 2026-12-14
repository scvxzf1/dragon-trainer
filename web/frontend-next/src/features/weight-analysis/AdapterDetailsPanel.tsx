import type { AdapterDetails, WeightResult } from "./api";
import { fmt } from "./format";

function DoraDetails({ data }: { data: NonNullable<AdapterDetails["dora"]> }) {
  const { scale_stats: scale, direction_norm_summary: direction } = data;
  return <>
    <h3>DoRA · {data.layer_count} 层</h3>
    <p>dora_scale · {scale.count} 项 · 均值 {fmt(scale.mean)} · 标准差 {fmt(scale.std)} · 范围 {fmt(scale.min)} – {fmt(scale.max)}</p>
    {direction && <div className="tool-table-wrap"><table className="tool-table">
      <caption>方向范数 · 总计 {fmt(direction.total_fro_norm)} · 平均 {fmt(direction.mean_fro_norm)}</caption>
      <thead><tr><th>层名</th><th>Block</th><th>组件</th><th>方向范数</th><th>平均 scale</th></tr></thead>
      <tbody>{direction.top_layers.map(row => <tr key={row.name}>
        <td>{row.name}</td><td>{fmt(row.block)}</td><td>{row.component}</td><td>{fmt(row.direction_fro_norm)}</td><td>{fmt(row.scale_mean)}</td>
      </tr>)}</tbody>
    </table></div>}
  </>;
}

export function hasAdapterDetails(result: WeightResult) {
  return result.analysis_level === "partial" || Object.values(result.adapter_details ?? {}).some(Boolean);
}

export function AdapterDetailsPanel({ details }: { details?: AdapterDetails | null }) {
  const { dora, moe, vera, reft } = details ?? {};
  return <section className="weight-adapter" aria-label="Adapter 分级详情">
    <strong>部分分析 · 以下统计不代表完整 ΔW</strong>
    {dora && <DoraDetails data={dora} />}
    {moe && <>
      <h3>Hydra-MoE · {moe.expert_count} 个专家</h3>
      <p>专家间平均余弦冗余度 {fmt(moe.mean_expert_cosine)} · 未计入动态路由</p>
      <div className="tool-table-wrap"><table className="tool-table">
        <thead><tr><th>专家</th><th>层数</th><th>范数</th></tr></thead>
        <tbody>{moe.experts.map(expert => <tr key={expert.index}>
          <td>专家 {expert.index}</td><td>{expert.layer_count}</td><td>{fmt(expert.fro_norm)}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
    {vera && <><h3>VeRA · {vera.layer_count} 层</h3>
      <p>lambda_b · {vera.lambda_b_count} 项 · 绝对值均值 {fmt(vera.lambda_b_mean_abs)}</p>
      <p>lambda_d · {vera.lambda_d_count} 项 · 绝对值均值 {fmt(vera.lambda_d_mean_abs)}</p></>}
    {reft && <h3>ReFT · {reft.tensor_count} 个张量</h3>}
  </section>;
}
