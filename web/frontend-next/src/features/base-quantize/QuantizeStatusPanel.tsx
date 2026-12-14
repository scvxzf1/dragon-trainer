import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { BaseQuantStatusResponse } from "./api";
import { extractSummaryMetrics, formatBytes, formatDuration } from "./quantizeHelpers";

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
    status?.action === "plan" ? "分层计划" : status?.action === "verify" ? "校验结果" : "转换结果";

  return (
    <section className="tool-section bq-status" data-tour="base-quantize-status">
      <div className="tool-section-head">
        <h2>任务状态</h2>
        <strong>
          {status?.status || "读取中"}
          {status?.running && ` · ${formatDuration(status.elapsed_sec)}`}
        </strong>
      </div>

      {status?.error && (
        <p role="alert" className="tool-error">
          {status.error}
        </p>
      )}

      {metrics && (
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
      )}

      <h3>运行日志</h3>
      <pre className="tool-log" aria-label="运行日志">
        {status?.logs?.length ? status.logs.join("\n") : "暂无日志"}
      </pre>

      <div className="bq-history-head">
        <h3>最近任务</h3>
        <Link to="/models">前往模型配置</Link>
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
    </section>
  );
}
