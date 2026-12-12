import {
  formatCompactHistoryTime,
  formatHistoryConfigDisplay,
  formatModelFamilyBadge,
} from "./historyDisplay";
import { useRef, useEffect } from "react";
import type { CSSProperties } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { HistoryDragItem } from "./HistoryDrag";
import {
  formatHistoryTimestamp,
  HistoryTaskCard,
  type HistoryTaskCardProps,
} from "./HistoryTaskCard";
import type { historyStacks } from "./historyOrder";
import { formatLoss, formatStep } from "../../components/trainingNumbers";
import { historySummary } from "./historySummary";
import { useHistoryStackState } from "./historyNavigation";
import { formatCollectionBadge } from "./historyCollectionHierarchy";

type Props = Omit<HistoryTaskCardProps, "task"> & {
  stack: ReturnType<typeof historyStacks>[number];
  onOpenMenu?: (event: React.MouseEvent) => void;
  defaultOpen?: boolean;
  pageSize?: number;
  onToggleGroup: (ids: string[]) => void;
};
export function HistoryTaskStack({ stack, defaultOpen, pageSize = 10, onOpenMenu, onToggleGroup, ...props }: Props) {
  const { open, page, setPage, toggle } = useHistoryStackState(stack.id, defaultOpen);
  const display = formatHistoryConfigDisplay(stack.label);
  const checkbox = useRef<HTMLInputElement>(null);
  const ids = stack.tasks.flatMap((task) => (task.id ? [task.id] : []));
  const selectedCount = ids.filter((id) => props.selected.includes(id)).length;
  useEffect(() => {
    if (checkbox.current)
      checkbox.current.indeterminate =
        selectedCount > 0 && selectedCount < ids.length;
  }, [selectedCount, ids.length]);
  const perPage = Math.max(1, pageSize);
  const currentPage = Math.min(
    page,
    Math.max(0, Math.ceil(stack.tasks.length / perPage) - 1),
  );
  const training = stack.tasks.filter((task) => task.job === "training").length;
  const preprocess = stack.tasks.length - training;
  const errors = stack.tasks.filter((task) =>
    ["error", "interrupted", "failed", "stopped"].includes(task.state || ""),
  ).length;
  const statusCounts = [
    stack.tasks.filter((task) => task.state === "idle").length,
    stack.tasks.filter((task) => ["error", "failed"].includes(task.state || "")).length,
    stack.tasks.filter((task) => task.state === "running").length,
    stack.tasks.filter((task) => ["interrupted", "stopped"].includes(task.state || "")).length,
  ];
  const total = Math.max(1, stack.tasks.length);
  const statusGradient = `linear-gradient(to bottom, #2f9e62 0 ${statusCounts[0] / total * 100}%, #d34b4b ${statusCounts[0] / total * 100}% ${(statusCounts[0] + statusCounts[1]) / total * 100}%, #3d7edb ${(statusCounts[0] + statusCounts[1]) / total * 100}% ${(statusCounts[0] + statusCounts[1] + statusCounts[2]) / total * 100}%, #c99527 ${(statusCounts[0] + statusCounts[1] + statusCounts[2]) / total * 100}% 100%)`;
  const latest = stack.tasks.find(
    (task) => historySummary(task).step != null || historySummary(task).loss != null,
  );
  const summary = historySummary(latest);
  const modelFamily =
    stack.tasks.find((task) => task.model_family)?.model_family || "";
  const modelBadge = formatModelFamilyBadge(modelFamily);
  const latestRawTime = stack.tasks.reduce<unknown>((best, task) => {
    const candidate = task.started_at ?? task.started_at_text;
    if (candidate == null || candidate === "") return best;
    const bestNum = Number(best);
    const candNum = Number(candidate);
    if (Number.isFinite(candNum) && (!Number.isFinite(bestNum) || candNum > bestNum)) {
      return candidate;
    }
    return best ?? candidate;
  }, undefined);
  const latestTime = formatCompactHistoryTime(latestRawTime);
  const countLabel =
    training > 0 && preprocess > 0
      ? `${stack.tasks.length} 条 (${training}训/${preprocess}预)`
      : training > 0
        ? `${training} 训练`
        : preprocess > 0
          ? `${preprocess} 预处理`
          : `${stack.tasks.length} 条`;
  const countsTitle = `${stack.tasks.length} 条 · ${training} 训练 · ${preprocess} 预处理${errors ? ` · ${errors} 异常` : ""}`;
  const nonDefaultDir =
    display.dir && display.dir !== "configs/imported" ? display.dir : "";
  const hasMetrics =
    summary.step != null || summary.loss != null || Boolean(latest?.loss_preview?.length);
  return (
    <section className="history-task-stack" style={{ "--history-status-gradient": statusGradient } as CSSProperties}>
      <HistoryDragItem
        id={`config-stack:${stack.id}`}
        disabled={props.busy}
        data={{
          kind: "config",
          collection: stack.collection,
          key: stack.key,
          region: "stack",
          label: stack.label,
          taskIds: ids,
        }}
      >
        <input
          ref={checkbox}
          type="checkbox"
          aria-label={`选择配置组 ${stack.label}`}
          disabled={props.busy || !ids.length}
          checked={ids.length > 0 && selectedCount === ids.length}
          onChange={() => onToggleGroup(ids)}
        />
        <div className="history-stack-content">
          <div className="history-stack-row-top">
            <button
              className="history-stack-toggle"
              onContextMenu={onOpenMenu}
              type="button"
              aria-expanded={open}
              onClick={toggle}
              title={display.full}
            >
              {open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              <strong>{display.name}</strong>
              <span className="sr-only">（{countsTitle}）</span>
            </button>
            <div className="history-stack-tail">
              <span
                className="history-stack-collection"
                title={stack.collection ? stack.collection.replace("/", " / ") : "未分类"}
              >
                {formatCollectionBadge(
                  stack.collection,
                  props.activeCollection,
                  props.activeParentHasChildren,
                )}
              </span>
              {onOpenMenu && (
                <button
                  type="button"
                  className="history-stack-more"
                  aria-label="配置组操作"
                  aria-haspopup="menu"
                  onClick={onOpenMenu}
                >
                  ⋯
                </button>
              )}
            </div>
          </div>
          <div
            className="history-stack-row-bottom"
            onClick={toggle}
            onContextMenu={onOpenMenu}
          >
            <div className="history-stack-meta">
              {modelBadge && (
                <span
                  className="history-model-badge"
                  data-family={modelFamily}
                  title={`基座模型：${modelFamily}`}
                >
                  {modelBadge}
                </span>
              )}
              <span className="history-stack-counts" title={countsTitle}>
                {countLabel}
              </span>
              {errors > 0 && (
                <span className="history-stack-error-pill">{errors} 异常</span>
              )}
              {nonDefaultDir && (
                <span className="history-stack-dir" title={display.full}>
                  {nonDefaultDir}
                </span>
              )}
              {latestTime && (
                <time
                  className="history-stack-time"
                  title={formatHistoryTimestamp(latestRawTime)}
                >
                  {latestTime}
                </time>
              )}
            </div>
            {hasMetrics && (
              <span className="history-stack-metrics">
                {summary.step != null ? <b>STEP {formatStep(summary.step)}</b> : null}
                {summary.loss != null ? <b>LOSS {formatLoss(summary.loss)}</b> : null}
                {latest?.loss_preview?.length ? (
                  <MiniSparkline values={latest.loss_preview} />
                ) : null}
              </span>
            )}
          </div>
        </div>
      </HistoryDragItem>
      {open && (
        <div className="history-stack-tasks">
          {stack.tasks
            .slice(currentPage * perPage, (currentPage + 1) * perPage)
            .map((task) => (
              <HistoryTaskCard
                inStack
                stackSource={stack.label}
                key={task.id}
                {...props}
                task={task}
              />
            ))}
          {stack.tasks.length > perPage && (() => {
            const totalPages = Math.ceil(stack.tasks.length / perPage);
            const start = currentPage * perPage + 1;
            const end = Math.min(stack.tasks.length, (currentPage + 1) * perPage);
            return (
              <div className="toolbar history-stack-pager">
                <span className="history-stack-pager-info">
                  显示 {start}–{end} / 共 {stack.tasks.length} 条
                </span>
                <div className="history-stack-pager-actions">
                  <button
                    type="button"
                    disabled={currentPage === 0}
                    onClick={() => setPage(currentPage - 1)}
                  >
                    上一页任务
                  </button>
                  <span className="history-stack-pager-page">
                    {currentPage + 1} / {totalPages}
                  </span>
                  <button
                    type="button"
                    disabled={(currentPage + 1) * perPage >= stack.tasks.length}
                    onClick={() => setPage(currentPage + 1)}
                  >
                    下一页任务
                  </button>
                </div>
              </div>
            );
          })()}
        </div>
      )}
    </section>
  );
}

function MiniSparkline({ values }: { values: number[] }) {
  const points = values.slice(-24);
  const min = Math.min(...points);
  const span = Math.max(...points) - min || 1;
  const path = points
    .map(
      (value, index) =>
        `${(index / Math.max(1, points.length - 1)) * 64},${18 - ((value - min) / span) * 14}`,
    )
    .join(" ");
  return (
    <svg
      className="history-stack-sparkline"
      viewBox="0 0 64 18"
      role="img"
      aria-label={`配置组损失趋势，${points.length} 个点`}
    >
      <polyline points={path} />
    </svg>
  );
}
