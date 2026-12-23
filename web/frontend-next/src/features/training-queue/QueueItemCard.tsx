import type { QueueItem, QueueSnapshot } from "./api";
import {
  ArrowDown,
  ArrowDownToLine,
  ArrowUp,
  ArrowUpToLine,
  Cpu,
  History,
  Layers,
  RotateCcw,
} from "lucide-react";
import { Link } from "react-router-dom";
import { formatModelFamilyBadge } from "../training-history/historyDisplay";

const STATE_LABELS: Record<string, string> = {
  queued: "等待",
  running: "运行中",
  done: "已完成",
  error: "异常",
  canceled: "已取消",
};

const STATE_NEXT_ACTION_HINT: Record<string, string> = {
  running: "正在执行；可点“停止”终止当前任务",
  queued: "排队等待中；可调整顺序或取消",
  error: "执行异常；可核对日志后点“重试”或“移出列表”",
  done: "已完成；可查看历史记录、重试或移出列表",
  canceled: "已取消；可点“重试”重新排队或移出列表",
};

function basename(path: string) {
  const clean = path.replace(/\\/g, "/");
  return clean.split("/").pop() || clean;
}

export function queueItemTitle(item: QueueItem) {
  const checkpoint = String(
    item.resume_info?.checkpoint_name || item.resume_info?.checkpoint || "",
  ).trim();
  if (checkpoint) return `续训 · ${basename(checkpoint)}`;
  const variant = String(item.variant || "").trim();
  const preset = String(item.preset || "").trim();
  const config = basename(
    String(item.source_config_file || item.runtime_config_file || ""),
  );
  return (
    [variant || config, preset].filter(Boolean).join(" · ") ||
    String(item.id || "未命名任务")
  );
}

function queueItemTime(item: QueueItem) {
  if (item.state === "running")
    return item.started_at_text || item.created_at_text || "";
  if (["done", "error", "canceled"].includes(String(item.state))) {
    return item.finished_at_text || item.started_at_text || "";
  }
  return item.created_at_text || "";
}

function queueItemTimeLabel(item: QueueItem) {
  if (item.state === "running") return "开始";
  if (["done", "error", "canceled"].includes(String(item.state))) return "结束";
  return "入队";
}

type Props = {
  disabled?: boolean;
  item: QueueItem;
  snapshot: QueueSnapshot;
  queuedPosition: number;
  queuedTotal: number;
  onAction: (action: string, item: QueueItem, direction?: string) => void;
};

export function QueueItemCard({
  item,
  snapshot,
  queuedPosition,
  queuedTotal,
  onAction,
  disabled,
}: Props) {
  const state = String(item.state || "unknown");
  const id = String(item.id || "");
  const current = id === String(snapshot.current_item_id || "");
  const attempt = Math.max(1, Number(item.attempt) || 1);
  const maxAttempts = Math.max(
    1,
    Number(item.max_attempts ?? snapshot.max_attempts ?? 1) || 1,
  );
  const gpu = item.gpu_whitelist?.length
    ? `GPU ${item.gpu_whitelist.join(", ")}`
    : "自动选择 GPU";
  const modelFamily = String(item.model_family || item.runtime_info?.model_family || "").trim();
  const modelBadge = formatModelFamilyBadge(modelFamily);
  const presetLabel = String(item.preset || "").trim();
  const message = String(item.message || "").trim();
  const historyIds = item.history_task_ids ?? [];
  const finished = ["done", "error", "canceled"].includes(state);
  const actionable = state === "queued" || state === "running";
  const timeText = queueItemTime(item);
  const nextHint =
    state === "queued" && snapshot.paused
      ? "队列已暂停；恢复队列后按顺位执行，当前可调序或取消"
      : STATE_NEXT_ACTION_HINT[state];

  return (
    <article
      className="queue-card"
      data-state={state}
      data-current={current}
      data-item-id={id}
    >
      <div className="queue-card-main">
        <div className="queue-card-heading">
          <span className="queue-state" data-state={state}>
            {STATE_LABELS[state] || state}
          </span>
          {state === "queued" && queuedPosition >= 0 ? (
            <span className="queue-order-badge" title={`当前等待队列第 ${queuedPosition + 1} 位`}>
              #{queuedPosition + 1}
            </span>
          ) : null}
          {modelBadge ? (
            <span
              className="queue-model-badge"
              data-family={modelFamily}
              title={`模型族：${modelFamily}`}
            >
              {modelBadge}
            </span>
          ) : null}
          <h3>{queueItemTitle(item)}</h3>
          {item.requires_preprocess ? (
            <span className="queue-chip" data-kind="preprocess">含预处理</span>
          ) : null}
          {item.retry_of ? (
            <span className="queue-chip" data-kind="retry">
              <RotateCcw size={11} aria-hidden="true" />
              重试任务
            </span>
          ) : null}
          {timeText ? (
            <time title={`${queueItemTimeLabel(item)}时间：${timeText}`}>
              {queueItemTimeLabel(item)} {timeText}
            </time>
          ) : null}
        </div>
        <div className="queue-card-meta">
          <span className="queue-meta-pill">
            <Layers size={12} aria-hidden="true" />
            {item.kind === "resume" ? "续训" : "训练"}
            {presetLabel ? ` · 预设 ${presetLabel}` : ""}
          </span>
          <span className="queue-meta-pill" data-kind="gpu">
            <Cpu size={12} aria-hidden="true" />
            {gpu}
          </span>
          <span className="queue-meta-pill" data-kind="attempt">
            尝试 {attempt} / {maxAttempts}
          </span>
          <span className="queue-meta-secondary" title="配置目录分组">
            {item.methods_subdir || "gui-methods"}
          </span>
        </div>
        {message ? (
          <p className="queue-card-message" data-state={state}>
            {message}
          </p>
        ) : null}
        {nextHint ? (
          <p className="queue-card-next-hint">{nextHint}</p>
        ) : null}
        {(item.runtime_config_file ||
          (item.source_config_file &&
            item.source_config_file !== item.runtime_config_file)) ? (
          <dl className="queue-card-paths">
            {item.runtime_config_file ? (
              <div>
                <dt>运行配置</dt>
                <dd title={item.runtime_config_file}>
                  {item.runtime_config_file}
                </dd>
              </div>
            ) : null}
            {item.source_config_file &&
            item.source_config_file !== item.runtime_config_file ? (
              <div>
                <dt>源配置</dt>
                <dd title={item.source_config_file}>{item.source_config_file}</dd>
              </div>
            ) : null}
          </dl>
        ) : null}
        {historyIds.length > 0 && (
          <div className="queue-card-history-links">
            {historyIds.map((taskId) => (
              <Link
                key={taskId}
                className="queue-history-link"
                title={taskId}
                to={`/history/${encodeURIComponent(taskId)}`}
              >
                <History size={12} aria-hidden="true" />
                历史记录{historyIds.length > 1 ? " · " + taskId : ""}
              </Link>
            ))}
          </div>
        )}
      </div>
      <fieldset
        className="queue-card-actions unframed-fieldset"
        disabled={disabled}
      >
        {state === "queued" ? (
          <div className="queue-move-group" aria-label="调整排队顺序">
            <button
              type="button"
              title="置顶"
              aria-label="置顶"
              disabled={queuedPosition === 0}
              onClick={() => onAction("move", item, "top")}
            >
              <ArrowUpToLine size={15} />
            </button>
            <button
              type="button"
              title="上移"
              aria-label="上移"
              disabled={queuedPosition === 0}
              onClick={() => onAction("move", item, "up")}
            >
              <ArrowUp size={15} />
            </button>
            <button
              type="button"
              title="下移"
              aria-label="下移"
              disabled={queuedPosition === queuedTotal - 1}
              onClick={() => onAction("move", item, "down")}
            >
              <ArrowDown size={15} />
            </button>
            <button
              type="button"
              title="置底"
              aria-label="置底"
              disabled={queuedPosition === queuedTotal - 1}
              onClick={() => onAction("move", item, "bottom")}
            >
              <ArrowDownToLine size={15} />
            </button>
          </div>
        ) : null}
        {finished ? (
          <button
            type="button"
            className="queue-action-retry"
            onClick={() => onAction("retry", item)}
          >
            重试
          </button>
        ) : null}
        <div className="queue-card-danger-slot">
          {actionable ? (
            <button
              type="button"
              className="queue-danger"
              onClick={() =>
                onAction(state === "running" ? "stop" : "cancel", item)
              }
            >
              {state === "running" ? "停止" : "取消"}
            </button>
          ) : (
            <button
              type="button"
              className="queue-action-remove"
              onClick={() => onAction("remove", item)}
            >
              移出列表
            </button>
          )}
        </div>
      </fieldset>
    </article>
  );
}
