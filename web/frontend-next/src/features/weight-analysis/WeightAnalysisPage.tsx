import { useQuery } from "@tanstack/react-query";
import { FileSearch, GitCompare, Layers, RefreshCw, Search } from "lucide-react";
import { QueryFeedback } from "../../components/QueryFeedback";
import { fetchWeightCandidates } from "./api";
import { useWeightAnalysis } from "./useWeightAnalysis";
import { RecentWeights, WeightSource } from "./WeightSource";
import { WeightResultSummary } from "./WeightResultSummary";
import { WeightComparison } from "./WeightComparison";
import { WeightViews } from "./WeightViews";
import { WeightExportButton } from "./WeightExportButton";
import "../tools.css";
import "./WeightAnalysisPage.css";

function WeightGuide() {
  return <section className="tool-section weight-guide" aria-label="权重分析指南">
    <h2>从一份权重开始</h2>
    <div className="tool-grid">
      <article><FileSearch /><h3>单权重静态解析</h3><p>选择已有权重、输入路径，或拖入本地 .safetensors 文件（≤ 512 MiB）。只分析静态 ΔW，不占用 GPU。</p></article>
      <article><GitCompare /><h3>A/B 对比</h3><p>选择两份权重，查看匹配层的真实距离、方向反转和范数差值，也可并列查看共同色标热力图。</p></article>
      <article><Layers /><h3>5 个模型族的主干与分支识别</h3><p>支持 Anima、Krea-2、Z-Image、Qwen Image 2.1 和 MOSS-Image。可按层检查异常并导出分享报告。</p></article>
    </div>
  </section>;
}

export function WeightAnalysisPage() {
  const { first, second, compare, analysis, analyze, changeFirst, changeSecond, toggle, swap } = useWeightAnalysis();
  const { result, other, comparison, errorA, errorB, error, pending } = analysis;
  const candidates = useQuery({ queryKey: ["weight-analysis", "weights"], queryFn: ({ signal }) => fetchWeightCandidates(signal), retry: false });
  const options = { candidates: candidates.data?.weights ?? [], truncated: candidates.data?.truncated };

  return <main className="tool-page weight-analysis-page">
    <header className="tool-heading"><div><h1>权重分析</h1><p>静态读取 safetensors 权重</p></div>
      <button type="button" onClick={() => candidates.refetch()} disabled={candidates.isFetching}><RefreshCw size={16} />刷新列表</button>
    </header>
    <QueryFeedback query={candidates} label="权重列表" hasData={Boolean(candidates.data)} />
    <form className="tool-section" data-guide="weight-source" onSubmit={event => { event.preventDefault(); void analyze(); }}>
      <div className="weight-workspace">
        <div className="weight-sources">
          <WeightSource label="权重 A" source={first} {...options} onChange={changeFirst} />
          {compare && <WeightSource label="权重 B" source={second} {...options} onChange={changeSecond} />}
          <div className="tool-row weight-actions" data-guide={!result && !other ? "weight-results" : undefined}>
            <label><input type="checkbox" checked={compare} onChange={event => toggle(event.target.checked)} /> A/B 对比</label>
            {compare && <button type="button" onClick={swap}>⇅ 交换 A/B</button>}
            <button type="submit" disabled={!first.path.trim() || (compare && !second.path.trim())}><Search size={16} />{pending ? "分析中，重新分析" : "开始分析"}</button>
          </div>
        </div>
        <RecentWeights candidates={options.candidates} onChange={changeFirst} onSecond={compare ? changeSecond : undefined} />
      </div>
      {analysis.legacy && <p className="tool-muted">对比接口返回 404，已分别分析两份权重，无法计算匹配层差异。</p>}
      {error && <p role="alert" className="tool-error">A/B 对比失败：{error}</p>}
      {errorA && <p role="alert" className="tool-error">权重 A 分析失败：{errorA}</p>}
      {errorB && <p role="alert" className="tool-error">权重 B 分析失败：{errorB}</p>}
    </form>
    {pending && <p role="status">正在分析权重…</p>}
    {!pending && !result && !other && <WeightGuide />}
    {(result || other) && <section className="tool-section" data-guide="weight-results">
      <div className="tool-section-head"><h2>分析结果</h2><WeightExportButton primary={result} comparison={other} compareResult={comparison} /></div>
      {comparison && <WeightComparison data={comparison} />}
      {!comparison && result && <WeightResultSummary result={result} label="权重 A" />}
      {!comparison && other && <WeightResultSummary result={other} label="权重 B" />}
      <WeightViews primary={result ?? other} comparison={result ? other : undefined} diff={comparison} primaryLabel={compare ? result ? "权重 A" : "权重 B" : "区块 × 组件"} />
    </section>}
  </main>;
}
