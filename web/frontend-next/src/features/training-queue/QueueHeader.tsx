import type { QueueSnapshot } from "./api";

type Props = {
  snapshot?: QueueSnapshot;
  snapshotReady: boolean;
  hasError: boolean;
  running: boolean;
  busy: boolean;
  refreshing: boolean;
  onTogglePause: () => void;
  refreshQueue: () => void;
  runAction: (action: "force-abort" | "abort-after-current") => void;
};

export function QueueHeader({
  snapshot, snapshotReady, hasError, running, busy, refreshing, onTogglePause, refreshQueue, runAction,
}: Props) {
  const hasQueued = (snapshot?.summary?.queued ?? 0) > 0;
  return (
    <header className="queue-header" data-guide="queue-header">
      <div>
        <p className="eyebrow">TRAINING QUEUE</p>
        <h1>训练队列</h1>
        <p className="queue-header-subtitle">
          训练任务按队列顺序逐个执行。暂停调度后，当前任务会继续运行。
        </p>
      </div>
      <div className="queue-header-actions">
        <div className="queue-action-group" role="group" aria-label="常规调度控制">
          <span
            className="queue-badge"
            data-state={!snapshotReady ? "unknown" : snapshot?.paused ? "paused" : snapshot?.status}
          >
            {!snapshotReady ? (hasError ? "状态待确认" : "读取中") : snapshot?.paused
              ? "队列已暂停"
              : running
                ? "正在执行"
                : hasQueued
                  ? "等待调度"
                  : "队列空闲"}
          </span>
          <button
            type="button"
            disabled={busy || !snapshotReady}
            className={snapshot?.paused ? "primary-command" : ""}
            onClick={onTogglePause}
          >
            {snapshot?.paused ? "继续队列" : "暂停队列"}
          </button>
          <button
            type="button"
            disabled={busy || refreshing}
            onClick={refreshQueue}
          >
            刷新
          </button>
        </div>
        <div className="queue-danger-zone" role="group" aria-label="中止与急停操作">
          <button
            type="button"
            className="queue-caution-button"
            title="保留正在运行的任务直到完成，仅取消排在后面的等待项"
            disabled={busy || !snapshotReady || !hasQueued}
            onClick={() => runAction("abort-after-current")}
          >
            中止后续队列
          </button>
          <button
            type="button"
            title="立即终止当前运行任务并取消全部等待项（不会删除已有权重和历史）"
            disabled={busy || !snapshotReady || (!running && !hasQueued)}
            className="danger queue-danger-solid"
            onClick={() => runAction("force-abort")}
          >
            强制中止
          </button>
        </div>
      </div>
    </header>
  );
}
