import { ArrowRight, CheckCircle2, SlidersHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { BaseQuantStatusResponse } from "./api";
import { extractSummaryMetrics, formatBytes, formatDuration } from "./quantizeHelpers";

const STATUS_LABELS: Record<string, string> = {
  idle: "空闲",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  stopped: "已停止",
};

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="tool-metric">
      <strong>{value}</strong>
      <span>{label}</span>
    </div>
  );
}

export function QuantizeStatusPanel({ status }: { status?: BaseQuantStatusResponse }) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const summary =
    status?.result && status?.verify_result
      ? { ...status.result, ...status.verify_result }
      : status?.verify_result || status?.result || status?.plan_report;
  const metrics = extractSummaryMetrics(summary);
  const isHessianSummary =
    Boolean(summary && typeof summary.collected === "number" && typeof summary.total_modules === "number");

  useEffect(() => {
    if (!copiedId) return undefined;
    const timer = window.setTimeout(() => setCopiedId(null), 1500);
    return () => window.clearTimeout(timer);
  }, [copiedId]);

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard?.writeText(text);
    setCopiedId(id);
  };

  const summaryTitle =
    status?.action === "plan"
      ? "分层计划"
      : status?.action === "verify"
        ? "校验结果"
        : status?.action === "collect_hessian"
          ? "Hessian 采集结果"
          : "转换结果";
  const currentStatus = status?.status || "idle";
  const statusText = status?.status
    ? `${STATUS_LABELS[status.status] || status.status} (${status.status})`
    : "读取中";
  const completedOutput =
    status?.status === "completed" && !isHessianSummary && status?.action !== "plan"
      ? String(status.result?.output || status.history[0]?.output || "")
      : "";

  return (
    <section className="bq-card bq-status-card bq-status" data-tour="base-quantize-status">
      <div className="bq-card-head">
        <h2>任务状态</h2>
        <span className="bq-status-pill" data-status={currentStatus}>
          {statusText}
          {status?.running && ` · ${formatDuration(status.elapsed_sec)}`}
        </span>
      </div>

      <div className="bq-card-body">
        {status?.error && (
          <p role="alert" className="tool-error bq-status-alert">
            {status.error}
          </p>
        )}

        {completedOutput && (
          <div className="tool-callout bq-next-step-card" data-tone="success">
            <div className="tool-callout-head">
              <span className="tool-callout-title">
                <CheckCircle2 size={14} aria-hidden="true" />
                量化产物已就绪，可直接用于训练
              </span>
            </div>
            <p className="tool-callout-body">
              产物路径：<code className="tool-code-chip">{completedOutput}</code>
            </p>
            <p className="tool-callout-body">
              回到「训练配置 → 显存优化」套用 <strong>离线量化权重适配</strong> 预设，即可自动匹配 BF16 + 完整重算并关闭冲突编译。
            </p>
            <div className="tool-row bq-next-step-actions">
              <button
                type="button"
                onClick={() => void handleCopy("latest-output", completedOutput)}
              >
                {copiedId === "latest-output" ? "已复制路径" : "复制本次产物路径"}
              </button>
              <Link to="/training" className="bq-next-step-link">
                <SlidersHorizontal size={13} aria-hidden="true" />
                前往训练配置
                <ArrowRight size={13} aria-hidden="true" />
              </Link>
              <Link to="/models" className="bq-inline-link">
                前往模型配置
              </Link>
            </div>
          </div>
        )}

        {isHessianSummary && summary ? (
          <div className="bq-summary">
            <h3>{summaryTitle}</h3>
            <div className="tool-grid">
              <Metric label="已采集模块" value={String(summary.collected)} />
              <Metric label="跳过续传" value={String(summary.skipped ?? 0)} />
              <Metric label="总模块数" value={String(summary.total_modules)} />
              <Metric label="校准样本" value={String(summary.num_samples ?? "—")} />
              <Metric
                label="模式"
                value={`${String(summary.mode || "diag_h")}${summary.stream_blocks ? " · 流式" : ""}`}
              />
            </div>
          </div>
        ) : metrics ? (
          <div className="bq-summary">
            <h3>{summaryTitle}</h3>
            <div className="tool-grid">
              <Metric
                label="量化模块"
                value={metrics.quantizedCount != null ? String(metrics.quantizedCount) : "—"}
              />
              <Metric
                label="保留 BF16"
                value={metrics.keptCount != null ? String(metrics.keptCount) : "—"}
              />
              <Metric
                label="保留比例"
                value={metrics.keepRatio != null ? `${(metrics.keepRatio * 100).toFixed(1)}%` : "—"}
              />
              <Metric label="策略 / 配置" value={metrics.configLabel} />
              {metrics.effectiveBpw != null && (
                <Metric label="有效位宽" value={`${metrics.effectiveBpw.toFixed(2)} bpw`} />
              )}
              {metrics.sizeBytes != null && (
                <Metric label="权重体积" value={formatBytes(metrics.sizeBytes)} />
              )}
            </div>

            {metrics.keptModules.length > 0 && (
              <details className="bq-kept-details">
                <summary>保留的 BF16 模块 ({metrics.keptModules.length})</summary>
                <ul className="tool-list">
                  {metrics.keptModules.map((name) => (
                    <li key={name}>{name}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        ) : null}

        <div className="bq-panel-block">
          <h3>运行日志</h3>
          <pre className="tool-log bq-log" aria-label="运行日志">
            {status?.logs?.length ? status.logs.join("\n") : "暂无日志"}
          </pre>
        </div>

        <div className="bq-panel-block">
          <div className="bq-history-head">
            <h3>最近任务</h3>
            <div className="bq-history-links">
              <Link to="/training">前往训练配置</Link>
              <Link to="/models">前往模型配置</Link>
            </div>
          </div>

          {!status?.history.length && <p className="tool-muted">暂无历史记录</p>}

          <ul className="tool-list">
            {status?.history.map((entry) => (
              <li key={entry.id}>
                <strong>
                  {entry.family} · {entry.format}
                </strong>
                <small>
                  {entry.finished_at_text || entry.status}
                  {entry.output ? ` · ${entry.output}` : ""}
                </small>
                {entry.output && (
                  <button type="button" onClick={() => void handleCopy(entry.id, entry.output)}>
                    {copiedId === entry.id ? "已复制" : "复制输出路径"}
                  </button>
                )}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
