import { Link } from "react-router-dom";
import type { BaseQuantStatusResponse } from "./api";

export function QuantizeStatusPanel({ status }: { status?: BaseQuantStatusResponse }) {
  const summary = status?.verify_result || status?.result || status?.plan_report;
  const kept = listValue(summary ?? null, ["kept_bf16_modules", "kept_modules"]);
  return <section className="tool-section bq-status" data-tour="base-quantize-status">
    <div className="tool-section-head"><h2>任务状态</h2><strong>{status?.status || "读取中"}{status?.running && ` · ${formatTime(status.elapsed_sec)}`}</strong></div>
    {status?.error && <p role="alert" className="tool-error">{status.error}</p>}
    {summary && <div className="bq-summary"><h3>{status?.action === "plan" ? "分层计划" : status?.action === "verify" ? "校验结果" : "转换结果"}</h3><div className="tool-grid"><Metric label="量化模块" value={value(summary, ["quantized_count", "quantized_modules", "quantized"])}/><Metric label="保留 BF16" value={value(summary, ["kept_bf16_count", "kept_count", "kept_bf16"])}/><Metric label="保留比例" value={ratioValue(summary.keep_bf16_ratio)}/><Metric label="策略 / 配置" value={value(summary, ["policy", "encoder_mode", "format"])}/></div>{kept.length > 0 && <details><summary>保留的 BF16 模块 ({kept.length})</summary><ul className="tool-list">{kept.map((name) => <li key={name}>{name}</li>)}</ul></details>}</div>}
    <h3>运行日志</h3><pre className="tool-log" aria-label="运行日志">{status?.logs?.length ? status.logs.join("\n") : "暂无日志"}</pre>
    <div className="bq-history-head"><h3>最近任务</h3><Link to="/models">前往模型配置</Link></div>
    {!status?.history.length && <p className="tool-muted">暂无历史记录</p>}
    <ul className="tool-list">{status?.history.map((entry) => <li key={entry.id}><strong>{entry.family} · {entry.format}</strong><small>{entry.finished_at_text || entry.status} · {entry.output}</small><button type="button" onClick={() => void navigator.clipboard?.writeText(entry.output)}>复制输出路径</button></li>)}</ul>
  </section>;
}
function Metric({ label, value: content }: { label: string; value: string }) { return <div className="tool-metric"><strong>{content}</strong><span>{label}</span></div>; }
function value(source: Record<string, unknown>, keys: string[]) { for (const key of keys) if (source[key] !== undefined) return String(source[key]); return "—"; }
function ratioValue(value: unknown) { return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : value === undefined ? "—" : String(value); }
function listValue(source: Record<string, unknown> | null, keys: string[]) { if (!source) return []; for (const key of keys) if (Array.isArray(source[key])) return (source[key] as unknown[]).map(String); return []; }
function formatTime(seconds: number) { return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`; }
