import { useQuery } from "@tanstack/react-query";
import { FileSearch, GitCompare, Layers, RefreshCw, Search } from "lucide-react";
import { useRef, useState } from "react";
import { QueryFeedback } from "../../components/QueryFeedback";
import { fetchWeightCandidates, inspectWeight, inspectWeightFile, type WeightResult } from "./api";
import { RecentWeights, WeightSource, type WeightSourceValue } from "./WeightSource";
import { WeightResultSummary, WeightComparison } from "./WeightResultSummary";
import { WeightViews } from "./WeightViews";
import { WeightExportButton } from "./WeightExportButton";
import "../tools.css";
import "./WeightAnalysisPage.css";

const empty: WeightSourceValue = { path: "", file: null };
type Analysis = { result?: WeightResult; other?: WeightResult; errorA?: string; errorB?: string; pending?: boolean };

function inspect(source: WeightSourceValue) {
  return source.file ? inspectWeightFile(source.file) : inspectWeight(source.path.trim(), source.taskId);
}

function failure(response?: PromiseSettledResult<WeightResult>) {
  if (response?.status === "rejected") return response.reason?.message || String(response.reason);
}

function WeightGuide() {
  return <section className="tool-section weight-guide" aria-label="权重分析指南">
    <h2>从一份权重开始</h2>
    <div className="tool-grid">
      <article><FileSearch /><h3>单权重静态解析</h3><p>选择已有权重、输入路径，或拖入本地 .safetensors 文件（≤ 512 MiB）。只分析静态 ΔW，不占用 GPU。</p></article>
      <article><GitCompare /><h3>A/B 对比</h3><p>勾选对比并选择第二份权重，查看同一色标下的热力图和组件范数差值。</p></article>
      <article><Layers /><h3>5 个模型族的主干与分支识别</h3><p>支持 Anima、Krea-2、Z-Image、Qwen Image 2.1 和 MOSS-Image。可按层检查异常并导出分享报告。</p></article>
    </div>
  </section>;
}

export function WeightAnalysisPage() {
  const [first, setFirst] = useState(empty);
  const [second, setSecond] = useState(empty);
  const [compare, setCompare] = useState(false);
  const [analysis, setAnalysis] = useState<Analysis>({});
  const { result, other, errorA, errorB, pending } = analysis;
  const requestSeqRef = useRef(0);
  const candidates = useQuery({ queryKey: ["weight-analysis", "weights"], queryFn: ({ signal }) => fetchWeightCandidates(signal), retry: false });
  const options = { candidates: candidates.data?.weights ?? [], truncated: candidates.data?.truncated };

  function invalidate() {
    requestSeqRef.current++;
    setAnalysis({});
  }

  async function analyze() {
    if (!first.path.trim() || (compare && !second.path.trim())) return;
    const sequence = ++requestSeqRef.current;
    const comparing = compare;
    setAnalysis({ pending: true });
    const [primary, comparison] = await Promise.allSettled(comparing ? [inspect(first), inspect(second)] : [inspect(first)]);
    if (sequence !== requestSeqRef.current) return;
    setAnalysis({
      result: primary.status === "fulfilled" ? primary.value : undefined,
      other: comparison?.status === "fulfilled" ? comparison.value : undefined,
      errorA: failure(primary), errorB: failure(comparison),
    });
  }

  function changeFirst(value: WeightSourceValue) {
    invalidate();
    setFirst(value);
  }

  return <main className="tool-page weight-analysis-page">
    <header className="tool-heading"><div><h1>权重分析</h1><p>静态读取 safetensors 权重</p></div>
      <button type="button" onClick={() => candidates.refetch()} disabled={candidates.isFetching}><RefreshCw size={16} />刷新列表</button>
    </header>
    <QueryFeedback query={candidates} label="权重列表" hasData={Boolean(candidates.data)} />
    <form className="tool-section" data-guide="weight-source" onSubmit={event => { event.preventDefault(); void analyze(); }}>
      <div className={`weight-workspace${compare ? " is-comparing" : ""}`}>
        <div className="weight-sources">
          <WeightSource label="权重 A" source={first} {...options} onChange={changeFirst} />
          {compare && <WeightSource label="权重 B" source={second} {...options} onChange={value => { invalidate(); setSecond(value); }} />}
          <div className="tool-row weight-actions" data-guide={!result && !other ? "weight-results" : undefined}>
            <label><input type="checkbox" checked={compare} onChange={event => { invalidate(); setCompare(event.target.checked); }} /> A/B 对比</label>
            <button type="submit" disabled={!first.path.trim() || (compare && !second.path.trim())}><Search size={16} />{pending ? "分析中，重新分析" : "开始分析"}</button>
          </div>
        </div>
        {!compare && candidates.data && <RecentWeights candidates={options.candidates} onChange={changeFirst} />}
      </div>
      {errorA && <p role="alert" className="tool-error">权重 A 分析失败：{errorA}</p>}
      {errorB && <p role="alert" className="tool-error">权重 B 分析失败：{errorB}</p>}
    </form>
    {pending && <p role="status">正在分析权重…</p>}
    {!pending && !result && !other && <WeightGuide />}
    {(result || other) && <section className="tool-section" data-guide="weight-results">
      <div className="tool-section-head"><h2>分析结果</h2><WeightExportButton primary={result} comparison={other} /></div>
      {result && <WeightResultSummary result={result} label="权重 A" />}
      {other && <WeightResultSummary result={other} label="权重 B" />}
      {result && other && <WeightComparison primary={result} comparison={other} />}
      <WeightViews primary={result ?? other} comparison={result ? other : undefined} compare={Boolean(result && compare)} primaryLabel={result ? "权重 A" : "权重 B"} />
    </section>}
  </main>;
}
