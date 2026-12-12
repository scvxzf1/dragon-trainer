import { useQuery } from "@tanstack/react-query";
import { Link, useParams, useLocation, useSearchParams } from "react-router-dom";
import { lazy, Suspense, useState } from "react";
import { RotateCcw } from "lucide-react";
import { fetchHistoryTaskDetail, historyKeys, type HistoryTaskDetail } from "./api";
import { historyStateLabel, historyTaskName } from "./historySummary";
import { formatModelFamilyBadge } from "./historyDisplay";
import { finiteNumber } from "../../components/trainingNumbers";
import { HistorySnapshot } from "./HistorySnapshot";
import { HistoryNewTraining } from "./HistoryNewTraining";
import "./HistoryDetailPage.css";
import "./HistoryDetailHeader.css";
import "./HistoryMetrics.css";

const TrainingMetricsCharts = lazy(() => import("../../components/TrainingMetricsCharts").then((module) => ({ default: module.TrainingMetricsCharts })));
const HistoryGpuMetrics = lazy(() => import("./HistoryGpuMetrics").then((module) => ({ default: module.HistoryGpuMetrics })));
const HistoryLogs = lazy(() => import("./HistoryLogs").then((module) => ({ default: module.HistoryLogs })));
const HistoryResume = lazy(() => import("./HistoryResume").then((module) => ({ default: module.HistoryResume })));
const HistoryAssets = lazy(() => import("./HistoryAssets").then((module) => ({ default: module.HistoryAssets })));
const HistoryOverview = lazy(() => import("./HistoryOverview").then((module) => ({ default: module.HistoryOverview })));

const VIEWS = [["overview", "概览"], ["metrics", "指标"], ["artifacts", "产物"], ["logs", "日志"], ["config", "配置"]];

export function HistoryDetailPage({ taskId: embeddedTaskId, onBack }: { taskId?: string; onBack?: () => void } = {}) {
  const { taskId: routeTaskId = "" } = useParams();
  const embedded = embeddedTaskId !== undefined;
  const taskId = embeddedTaskId ?? routeTaskId;
  const [params] = useSearchParams();
  const location = useLocation();
  const [localTab, setLocalTab] = useState("overview");
  const tab = embedded ? localTab : VIEWS.some(([key]) => key === params.get("view")) ? params.get("view")! : "overview";
  const listSearch = params.get("from") || location.state?.listSearch || "";
  const [resumeOpen, setResumeOpen] = useState(false);
  const query = useQuery({
    queryKey: historyKeys.detail(taskId),
    queryFn: ({ signal }) => fetchHistoryTaskDetail(taskId, signal),
    enabled: Boolean(taskId),
  });
  const task = query.data?.task;
  const modelBadge = formatModelFamilyBadge(task?.model_family);
  return <div className="history-detail-shell">
    <main className="history-detail-page" data-view={tab}>
      <header className="history-detail-header" data-guide="history-detail">
        <div className="history-detail-topbar">
          {embedded ? <button type="button" className="history-back" onClick={onBack}>返回当前监控</button>
            : <Link to={`/history${listSearch ? `?${listSearch}` : ""}`} className="history-back">返回历史</Link>}
          {task && <div className="history-detail-commands">
            {!embedded && task.job === "training" && <button type="button" disabled={Boolean(query.error)} onClick={() => setResumeOpen(true)}>
              <RotateCcw size={15} />检查点续训
            </button>}
            {!embedded && task.job === "training" && <HistoryNewTraining key={taskId} detail={query.data!} disabled={Boolean(query.error)} />}
          </div>}
        </div>
        <div className="history-detail-title">
          <h1 title={historyTaskName(task)}>{historyTaskName(task)}</h1>
        </div>
        <div className="history-detail-meta">
          {task && <span className="history-detail-state" data-state={task.state}><i aria-hidden="true" />{historyStateLabel(task.state)}</span>}
          {modelBadge && <span className="history-detail-model" data-family={task?.model_family} title={`基座模型：${task?.model_family}`}>{modelBadge}</span>}
          <p>{task?.job === "preprocess" ? "数据预处理" : task?.job === "training" ? "模型训练" : "历史任务"} · {task?.started_at_text || taskId}</p>
        </div>
      </header>
      <nav className="page-tabs" data-guide="history-views" aria-label="历史详情视图">
        {VIEWS.map(([key, label]) => {
          if (embedded) return <button key={key} type="button" aria-pressed={tab === key} onClick={() => setLocalTab(key)}>{label}</button>;
          const next = new URLSearchParams(params);
          next.set("view", key);
          return <Link key={key} to={`?${next}`} state={location.state} replace aria-current={tab === key ? "page" : undefined}>{label}</Link>;
        })}
      </nav>
      {query.error && <section className="history-detail-error" role="alert">
        <h2>无法读取历史任务</h2><p>{query.error.message}</p>
        {query.data && <p>以下为上次成功读取的记录。</p>}
        <button type="button" disabled={query.isFetching} onClick={() => void query.refetch()}>重新读取</button>
      </section>}
      {query.isPending && <p role="status">正在读取历史任务</p>}
      {query.data && <Suspense fallback={<p role="status">正在加载视图</p>}>
        <HistoryDetailContent key={taskId} detail={query.data} taskId={taskId} tab={tab}
          onViewChange={embedded ? setLocalTab : undefined} onMonitor={embedded ? onBack : undefined} />
      </Suspense>}
    </main>
    {resumeOpen && <Suspense fallback={<p role="status">正在加载续训信息</p>}>
      <HistoryResume key={taskId} taskId={taskId} onClose={() => setResumeOpen(false)} />
    </Suspense>}
  </div>;
}

function HistoryDetailContent({ detail, taskId, tab, onViewChange, onMonitor }: {
  detail: HistoryTaskDetail; taskId: string; tab: string; onViewChange?: (view: string) => void; onMonitor?: () => void;
}) {
  switch (tab) {
    case "metrics": return <div className="history-metrics-stack">
      {detail.task?.job === "training" ? <section className="history-metrics-card" aria-label="训练指标趋势"><TrainingMetricsCharts points={detail.metrics || []} total={finiteNumber(detail.limits?.metrics_total)} /></section>
        : <p className="data-scope">此任务不适用训练 Loss。</p>}
      <section className="history-metrics-card" aria-label="GPU 资源"><HistoryGpuMetrics taskId={taskId} points={detail.system || []} total={finiteNumber(detail.limits?.system_total)}
        whitelist={detail.task?.gpu_whitelist} /></section>
    </div>;
    case "artifacts": return <HistoryAssets taskId={taskId} metrics={detail.metrics} />;
    case "logs": return <HistoryLogs taskId={taskId} running={detail.task?.state === "running"} />;
    case "config": return <HistorySnapshot detail={detail} taskId={taskId} />;
    default: return <HistoryOverview detail={detail} onViewChange={onViewChange} onMonitor={onMonitor} />;
  }
}
