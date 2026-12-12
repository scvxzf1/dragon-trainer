import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useRef, useState } from "react";
import { ArrowRight, Inbox } from "lucide-react";
import { Link, useInRouterContext } from "react-router-dom";
import {
  abortQueueAfterCurrent,
  cancelAllQueueItems,
  cancelQueueItem,
  cancelWaitingQueueItems,
  clearCanceledQueueItems,
  clearCompletedQueueItems,
  clearErrorQueueItems,
  fetchQueueSnapshot,
  forceAbortQueue,
  moveQueueItem,
  queueKeys,
  retryQueueItem,
  saveQueueSettings,
  type QueueItem,
  type QueueSettingsPayload,
  type QueueSnapshot,
} from "./api";
import { createPortal } from "react-dom";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import { QueueBulkMenu } from "./QueueBulkMenu";
import { QueueItemCard } from "./QueueItemCard";
import { QueuePolicyForm } from "./QueuePolicyForm";
import { QueryFeedback } from "../../components/QueryFeedback";
import "./QueuePage.css";
import "./QueueWorkspaceLayout.css";

const FILTERS = [
  ["active", "待处理"],
  ["all", "全部"],
  ["queued", "等待"],
  ["running", "运行"],
  ["error", "异常"],
  ["done", "完成"],
  ["canceled", "已取消"],
] as const;

function filterItems(items: QueueItem[], filter: string) {
  if (filter === "all") return items;
  if (filter === "active")
    return items.filter(
      (item) =>
        item.state === "queued" ||
        item.state === "running" ||
        item.state === "error",
    );
  return items.filter((item) => item.state === filter);
}

type ConfirmCopy = { title: string; confirmLabel: string; message: string };
type PendingQueueConfirm = ConfirmCopy & { danger: boolean; submit: () => void };

const bulkCommands = {
  "cancel-all": { title: "取消全部队列任务", confirmLabel: "确认取消", message: "确定取消全部队列任务吗？等待任务会转为已取消，当前运行任务会停止。", states: ["queued", "running"] },
  "abort-after-current": { title: "中止后续队列", confirmLabel: "确认中止", message: "当前任务完成后停止队列，并取消后续等待任务吗？", states: ["queued"] },
  "force-abort": { title: "强制中止", confirmLabel: "确认强制中止", message: "立即强制中止运行任务和等待任务吗？训练文件不会删除。", states: ["queued", "running"] },
  "cancel-waiting": { title: "取消全部等待", confirmLabel: "确认取消", message: "确定取消全部等待中的任务吗？", states: ["queued"] },
  "clear-completed": { title: "清理已完成", confirmLabel: "确认清理", message: "清理已完成队列记录吗？训练历史、运行目录和权重不会删除。", states: ["done"] },
  "clear-error": { title: "清理异常记录", confirmLabel: "确认清理", message: "清理异常队列记录吗？训练历史、运行目录和权重不会删除。", states: ["error"] },
  "clear-canceled": { title: "清理已取消", confirmLabel: "确认清理", message: "清理已取消队列记录吗？训练历史、运行目录和权重不会删除。", states: ["canceled"] },
};

const itemCommands: Record<string, ConfirmCopy> = {
  cancel: { title: "取消等待任务", confirmLabel: "确认取消", message: "确定取消这个等待任务吗？" },
  stop: { title: "停止运行任务", confirmLabel: "确认停止", message: "确定停止这个正在运行的任务吗？" },
  remove: { title: "移出队列列表", confirmLabel: "确认移出", message: "只从队列列表移除这条已结束记录吗？" },
  retry: { title: "创建重试任务", confirmLabel: "确认重试", message: "使用冻结配置创建重试任务？若队列未暂停，任务可能立即执行。" },
};

export function QueuePage() {
  const queryClient = useQueryClient();
  const inRouter = useInRouterContext();
  const commandLock = useRef(false);
  const [pendingConfirm, setPendingConfirm] = useState<PendingQueueConfirm | null>(null);
  const [filter, setFilter] = useState("active");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  const query = useQuery({
    queryKey: queueKeys.snapshot,
    queryFn: ({ signal }) => fetchQueueSnapshot(signal),
    refetchInterval: 5000,
    retry: false,
  });
  const snapshot = query.data;
  const snapshotReady = Boolean(snapshot) && !query.error;

  function applySnapshot(next: QueueSnapshot) {
    queryClient.setQueryData(queueKeys.snapshot, next);
    setNotice(next.message || "队列状态已更新。");
    setError("");
  }

  function applyFailure(message: string) {
    setError(message);
    setNotice("");
  }

  const policyMutation = useMutation({
    mutationFn: (payload: QueueSettingsPayload) => saveQueueSettings(payload),
    onSuccess: applySnapshot,
    onError: (err: Error) => applyFailure(err.message),
    onSettled: () => {
      commandLock.current = false;
    },
    retry: false,
  });

  const actionMutation = useMutation({
    mutationFn: async ({
      action,
      item,
      direction,
      revision,
    }: {
      action: string;
      item: QueueItem;
      direction?: string;
      revision?: string;
    }) => {
      const id = String(item.id || "");
      switch (action) {
        case "move":
          return moveQueueItem(
            id,
            direction as "up" | "down" | "top" | "bottom",
          );
        case "retry":
          return retryQueueItem(id);
        case "cancel":
          return cancelQueueItem(id, false);
        case "stop":
          return cancelQueueItem(id, false);
        case "remove":
          return cancelQueueItem(id, false);
        case "cancel-all":
          return cancelAllQueueItems(revision || "");
        case "abort-after-current":
          return abortQueueAfterCurrent(revision || "");
        case "force-abort":
          return forceAbortQueue(revision || "");
        case "cancel-waiting":
          return cancelWaitingQueueItems(revision || "");
        case "clear-completed":
          return clearCompletedQueueItems(revision || "");
        case "clear-error":
          return clearErrorQueueItems(revision || "");
        case "clear-canceled":
          return clearCanceledQueueItems(revision || "");
        default:
          throw new Error("未知队列操作");
      }
    },
    onSuccess: applySnapshot,
    onError: (err: Error) => applyFailure(err.message),
    onSettled: () => {
      commandLock.current = false;
    },
    retry: false,
  });

  const summary = snapshot?.summary || {};
  const visible = useMemo(
    () => filterItems(snapshot?.items || [], filter),
    [snapshot?.items, filter],
  );
  const queuedItems = useMemo(
    () => (snapshot?.items || []).filter((item) => item.state === "queued"),
    [snapshot?.items],
  );
  const queuedPositions = new Map(
    queuedItems.map((item, index) => [String(item.id || ""), index]),
  );
  const running = (summary.running || 0) > 0 || snapshot?.status === "running";

  function submitCommand(submit: () => void) {
    if (commandLock.current || !snapshotReady) return;
    commandLock.current = true;
    setPendingConfirm(null);
    submit();
  }

  function runAction(action: keyof typeof bulkCommands) {
    if (commandLock.current || !snapshotReady || pendingConfirm) return;
    const revision = snapshot?.revision;
    if (!revision) { applyFailure("缺少队列快照版本，请刷新队列后重试。"); return; }
    const { states, message, title, confirmLabel } = bulkCommands[action];
    const count = (snapshot.items || []).filter(item => states.includes(item.state || "")).length;
    const scope = `当前快照涉及 ${count} 条队列记录（包含筛选隐藏项）。`;
    const current = action === "force-abort" ? `当前任务：${snapshot.current_task_id || "未记录"}。` : "";
    setPendingConfirm({ title, confirmLabel, message: `${message}\n${scope}${current}`, danger: true,
      submit: () => actionMutation.mutate({ action, item: {}, revision }),
    });
  }

  function runItemAction(action: string, item: QueueItem, direction?: string) {
    if (commandLock.current || !snapshotReady || pendingConfirm || !item.id) return;
    const submit = () => actionMutation.mutate({ action, item, direction });
    if (action === "move") submitCommand(submit);
    else if (itemCommands[action]) setPendingConfirm({ ...itemCommands[action], danger: action !== "retry", submit });
  }

  function savePolicy(payload: QueueSettingsPayload) {
    if (commandLock.current || !snapshotReady || pendingConfirm) return;
    const submit = () => policyMutation.mutate(payload);
    if (payload.paused === false) {
      setPendingConfirm({ title: "继续队列调度", message: "继续队列调度？等待中的任务可能立即启动。",
        confirmLabel: "继续队列", danger: false, submit });
    } else submitCommand(submit);
  }

  function refreshQueue() {
    const hadActionError = Boolean(error);
    void query.refetch().then((result) => {
      if (!hadActionError || !result.isSuccess) return;
      setError("");
      setNotice("已刷新队列状态，当前快照已核对。");
    });
  }

  const busy = actionMutation.isPending || policyMutation.isPending;

  return (
    <div className="queue-shell">
      {pendingConfirm && createPortal(
        <InlineConfirmDialog title={pendingConfirm.title} message={pendingConfirm.message}
          confirmLabel={pendingConfirm.confirmLabel} danger={pendingConfirm.danger} busy={busy}
          confirmDisabled={!snapshotReady} onCancel={() => setPendingConfirm(null)}
          onConfirm={() => submitCommand(pendingConfirm.submit)} />,
        document.body,
      )}
      <main className="queue-page" inert={Boolean(pendingConfirm)}>
        <header className="queue-header" data-guide="queue-header">
          <div>
            <p className="eyebrow">TRAINING QUEUE</p>
            <h1>训练队列</h1>
          </div>
          <div className="queue-header-actions">
            <span
              className="queue-badge"
              data-state={!snapshotReady ? "unknown" : snapshot?.paused ? "paused" : snapshot?.status}
            >
              {!snapshotReady ? (query.error ? "状态待确认" : "读取中") : snapshot?.paused
                ? "队列已暂停"
                : running
                  ? "正在执行"
                  : (summary.queued || 0) > 0
                    ? "等待调度"
                    : "队列空闲"}
            </span>
            <button
              type="button"
              disabled={busy || !snapshotReady}
              className={snapshot?.paused ? "primary-command" : ""}
              onClick={() => savePolicy({ paused: !snapshot?.paused })}
            >
              {snapshot?.paused ? "继续队列" : "暂停队列"}
            </button>
            <button
              type="button"
              disabled={query.isFetching}
              onClick={refreshQueue}
            >
              刷新
            </button>
            <button
              type="button"
              disabled={busy || !snapshotReady || !(summary.queued! > 0)}
              onClick={() => runAction("abort-after-current")}
            >
              中止后续队列
            </button>
            <button
              type="button"
              disabled={busy || !snapshotReady || (!running && !(summary.queued! > 0))}
              className="danger"
              onClick={() => runAction("force-abort")}
            >
              强制中止
            </button>
          </div>
        </header>

        <QueryFeedback query={query} label="队列状态" hasData={Boolean(snapshot)} />
        {error ? (
          <section className="queue-error" role="alert">
            <h2>队列操作失败</h2>
            <p>{error}</p>
          </section>
        ) : null}
        {snapshot ? <>
        <section className="queue-stats" data-guide="queue-stats" aria-label="队列统计">
          <StatButton
            label="待处理"
            value={(summary.queued || 0) + (summary.running || 0) + (summary.error || 0)}
            filter={filter}
            target="active"
            onFilter={setFilter}
            tone="active"
          />
          <StatButton
            label="全部"
            value={summary.total}
            filter={filter}
            target="all"
            onFilter={setFilter}
          />
          <StatButton
            label="等待"
            value={summary.queued}
            filter={filter}
            target="queued"
            onFilter={setFilter}
          />
          <StatButton
            label="运行"
            value={summary.running}
            filter={filter}
            target="running"
            onFilter={setFilter}
          />
          <StatButton
            label="异常"
            value={summary.error}
            filter={filter}
            target="error"
            onFilter={setFilter}
          />
          <StatButton
            label="完成"
            value={summary.done}
            filter={filter}
            target="done"
            onFilter={setFilter}
          />
          <StatButton
            label="取消"
            value={summary.canceled}
            filter={filter}
            target="canceled"
            onFilter={setFilter}
          />
        </section>

        <div className="queue-layout">
          <section className="queue-worklist" data-guide="queue-list">
            <header>
              <div>
                <span className="eyebrow">任务列表</span>
                <h2>{FILTERS.find(([key]) => key === filter)?.[1]}</h2>
                <p>
                  显示 {visible.length} / {(snapshot.items || []).length} 个任务
                </p>
              </div>
              <QueueBulkMenu counts={summary} disabled={busy || !snapshotReady} onSelectAction={runAction} />
            </header>
            <div className="queue-list">
              {visible.length ? (
                visible.map((item, index) => (
                  <QueueItemCard
                    key={String(item.id || `${item.created_at}-${index}`)}
                    disabled={busy || !snapshotReady || !item.id}
                    item={item}
                    snapshot={snapshot}
                    queuedPosition={
                      queuedPositions.get(String(item.id || "")) ?? -1
                    }
                    queuedTotal={queuedItems.length}
                    onAction={runItemAction}
                  />
                ))
              ) : !(snapshot.items || []).length ? (
                <div className="queue-empty queue-empty-state">
                  <Inbox aria-hidden="true" size={28} />
                  <strong>当前没有排队的训练任务</strong>
                  <p>添加训练配置后，任务会显示在这里。</p>
                  {inRouter ? <Link to="/training">前往训练配置 <ArrowRight size={15} aria-hidden="true" /></Link> : <a href="/next/training">前往训练配置 <ArrowRight size={15} aria-hidden="true" /></a>}
                </div>
              ) : (
                <div className="queue-empty queue-empty-state">
                  <Inbox aria-hidden="true" size={26} />
                  <strong>当前筛选下没有任务</strong>
                  <p>队列中还有 {(snapshot.items || []).length} 条其他状态的记录。</p>
                  <button type="button" onClick={() => setFilter("all")}>查看全部任务 <ArrowRight size={15} aria-hidden="true" /></button>
                </div>
              )}
            </div>
          </section>
          <QueuePolicyForm
            key={`${snapshot.failure_policy}-${snapshot.auto_retry}-${snapshot.max_attempts}-${snapshot.retry_backoff_sec}`}
            snapshot={snapshot}
            onSave={savePolicy}
            disabled={busy || !snapshotReady}
          />
        </div>
        </> : null}
        {notice ? (
          <p className="queue-notice" role="status">
            {notice}
          </p>
        ) : null}
      </main>
    </div>
  );
}

function StatButton({
  label,
  value,
  filter,
  target,
  onFilter,
  tone,
}: {
  label: string;
  value?: number;
  filter: string;
  target: string;
  onFilter: (filter: string) => void;
  tone?: string;
}) {
  return (
    <button
      type="button"
      className="queue-stat"
      data-active={filter === target}
      data-tone={tone || target}
      aria-pressed={filter === target}
      onClick={() => onFilter(target)}
    >
      <span>{label}</span>
      <strong>{Number(value) || 0}</strong>
    </button>
  );
}
