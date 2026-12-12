import { Link } from "react-router-dom";
import type { HistoryTaskSummary } from "./api";
import { HistoryDragItem } from "./HistoryDrag";
import { historyStateLabel, historySummary, historyTaskName } from "./historySummary";
import { formatLoss, formatStep } from "../../components/trainingNumbers";
import { rememberHistoryTask } from "./historyNavigation";
import { historyReturnSearch } from "./useHistoryRestore";
import { formatCollectionBadge } from "./historyCollectionHierarchy";
import {
  formatCompactHistoryTime,
  formatHistoryConfigDisplay,
  formatModelFamilyBadge,
} from "./historyDisplay";
export { historyTaskName } from "./historySummary";

export type HistoryTaskCardProps = {
  task: HistoryTaskSummary;
  selected: string[];
  busy: boolean;
  inStack?: boolean;
  stackSource?: string;
  listSearch: string;
  activeCollection?: string;
  activeParentHasChildren?: boolean;
  onToggle: (id: string) => void;
};

function normalizeSourcePath(value: string | undefined): string {
  return String(value || "")
    .trim()
    .replace(/^(source|legacy|task):/, "")
    .replaceAll("\\", "/");
}

function buildInStackSubtitle(task: HistoryTaskSummary, rawSource: string, stackSource?: string): string {
  const normRaw = normalizeSourcePath(rawSource);
  const normStack = normalizeSourcePath(stackSource);
  if (rawSource !== "—" && (!normStack || normRaw !== normStack)) {
    return rawSource;
  }
  const tags = [
    task.training_variant || task.variant,
    task.precision_preference,
    task.base_compute,
  ]
    .map((item) => String(item || "").trim())
    .filter(Boolean);
  if (tags.length > 0) return tags.join(" · ");
  const runDir = normalizeSourcePath(task.run_dir);
  if (runDir && runDir !== normStack) {
    const tail = runDir.slice(runDir.lastIndexOf("/") + 1);
    if (tail && tail !== historyTaskName(task)) return tail;
  }
  return "";
}
export function HistoryTaskCard({
  task,
  selected,
  busy,
  listSearch,
  inStack,
  stackSource,
  activeCollection,
  activeParentHasChildren,
  onToggle,
}: HistoryTaskCardProps) {
  const name = historyTaskName(task);
  const summary = historySummary(task);
  const queueAttempt = task.queue_attempt;
  const hasQueueAttempt = Number.isInteger(queueAttempt) && Number(queueAttempt) > 0;
  const isQueueTask =
    task.from_queue === true ||
    Boolean(task.queue_item_id?.trim()) ||
    hasQueueAttempt;
  const rawTimestamp = task.started_at ?? task.started_at_text;
  const fullTimestamp = formatHistoryTimestamp(rawTimestamp);
  const displayTimestamp = inStack
    ? formatCompactHistoryTime(rawTimestamp) || fullTimestamp
    : fullTimestamp;
  const modelBadge = formatModelFamilyBadge(task.model_family);
  const rawSource =
    task.history_source_config_file ||
    task.run_dir ||
    task.output_dir ||
    "—";
  const sourceDisplay = inStack
    ? buildInStackSubtitle(task, rawSource, stackSource)
    : rawSource !== "—"
      ? formatHistoryConfigDisplay(rawSource).name
      : rawSource;
  const jobLabel =
    task.job === "preprocess"
      ? "预处理"
      : task.job === "training"
        ? "训练"
        : "任务类型未记录";
  const returnSearch = historyReturnSearch(listSearch, Number(new URLSearchParams(listSearch).get("depth")) || 1, String(task.id));
  return (
    <article className="history-card" data-history-task={task.id} data-in-stack={inStack || undefined} data-state={task.state || "unknown"}>
      <HistoryDragItem
        id={`task:${task.id}`}
        disabled={busy || !task.id}
        data={{
          kind: "task",
          collection: task.group || "",
          label: name,
          taskIds: task.id ? [task.id] : [],
        }}
      >
        <input
          type="checkbox"
          aria-label={`选择 ${name}`}
          checked={selected.includes(String(task.id))}
          disabled={busy || !task.id}
          onChange={() => onToggle(String(task.id))}
        />
      </HistoryDragItem>
      <Link
        to={`/history/${encodeURIComponent(String(task.id))}?${new URLSearchParams({ from: returnSearch })}`}
        state={{ listSearch: returnSearch }}
        onClick={() => rememberHistoryTask(returnSearch, String(task.id))}
        className="history-card-link"
        title={inStack && !sourceDisplay && rawSource !== "—" ? rawSource : undefined}
      >
        <div className="history-card-headline"><span className="history-state" data-state={task.state || "unknown"}>
          {historyStateLabel(task.state)}
        </span>
        {!inStack && modelBadge ? (
          <span
            className="history-model-badge"
            data-family={task.model_family}
            title={`基座模型：${task.model_family}`}
          >
            {modelBadge}
          </span>
        ) : null}
        {isQueueTask ? (
          <span
            className="history-state"
            data-state="unknown"
            title={hasQueueAttempt ? `队列尝试 ${queueAttempt}` : undefined}
          >
            来自队列
          </span>
        ) : null}
        <h3 title={name}>{name}</h3></div>
        {(!inStack || sourceDisplay) && (
          <p title={rawSource}>
            {!inStack && <span className="history-card-job-inline">{jobLabel}</span>}
            {sourceDisplay}
          </p>
        )}
      </Link>
      <div className="history-card-meta">
        {inStack && <span>{jobLabel}</span>}
        <div className="history-card-meta-top">
          {!inStack && (
            <span
              className="history-card-collection"
              title={task.group ? task.group.replace("/", " / ") : "未分类"}
            >
              {formatCollectionBadge(task.group, activeCollection, activeParentHasChildren)}
            </span>
          )}
          <time
            dateTime={historyTimestampDateTime(rawTimestamp)}
            title={
              inStack
                ? fullTimestamp
                : rawTimestamp == null
                  ? undefined
                  : String(rawTimestamp)
            }
          >
            {displayTimestamp}
          </time>
        </div>
        <div className="history-card-meta-bottom">
          {summary.step != null || summary.loss != null ? (
            <span className="history-card-metrics">
              {summary.step != null ? <b>STEP {formatStep(summary.step)}</b> : null}
              {summary.loss != null ? <b>LOSS {formatLoss(summary.loss)}</b> : null}
            </span>
          ) : (
            <span>
              {task.log_count ?? 0} 日志 · {task.metric_count ?? 0} 指标
            </span>
          )}
          {task.loss_preview?.length ? (
            <Sparkline values={task.loss_preview} />
          ) : null}
        </div>
      </div>
    </article>
  );
}

export function formatHistoryTimestamp(value: unknown) {
  if (value == null || value === "") return "—";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return String(value);
  const date = new Date(numeric > 1e12 ? numeric : numeric * 1000);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

function historyTimestampDateTime(value: unknown) {
  if (value == null || value === "") return undefined;
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return undefined;
  const date = new Date(numeric > 1e12 ? numeric : numeric * 1000);
  return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
}

function Sparkline({ values }: { values: number[] }) {
  const points = values.slice(-32);
  const min = Math.min(...points);
  const span = Math.max(...points) - min || 1;
  const polyline = points
    .map(
      (value, index) =>
        `${(index / Math.max(1, points.length - 1)) * 72},${20 - ((value - min) / span) * 16}`,
    )
    .join(" ");
  return (
    <svg
      className="history-task-sparkline"
      viewBox="0 0 72 20"
      role="img"
      aria-label={`损失趋势，${points.length} 个点`}
    >
      <polyline points={polyline} />
    </svg>
  );
}
