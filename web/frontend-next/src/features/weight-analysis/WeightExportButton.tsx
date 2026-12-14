import { useState } from "react";
import { Download } from "lucide-react";
import type { CompareResult, WeightResult } from "./api";
import { download, exportCsv, exportSvg } from "./exporters";
import type { Chart, Scale } from "./heatmap";

const METADATA_ALLOWLIST = new Set([
  "ss_network_spec", "ss_output_name", "ss_epoch", "ss_steps", "ss_num_epochs",
  "ss_max_train_steps", "ss_network_dim", "ss_network_alpha", "modelspec.architecture",
  "modelspec.implementation", "ss_base_model_version",
]);

function redactPaths(key: string, value: unknown) {
  if (key === "abs_path" || key === "path") return undefined;
  if (typeof value === "string" && /(?:^|[\s'"=:（(])(?:[a-z]:[/\\]|\\\\|~?\/\S)/i.test(value)) return "[已隐藏路径]";
  return value;
}

function safeResult(result?: WeightResult) {
  if (!result) return null;
  const { abs_path: _absPath, path: _path, ...file } = result.file;
  const metadata = result.export_safe_metadata || Object.fromEntries(
    Object.entries(result.metadata || {}).filter(([key]) => METADATA_ALLOWLIST.has(key)),
  );
  return { ...result, file, metadata, export_safe_metadata: undefined };
}

function buildPayload(primary?: WeightResult, comparison?: WeightResult, compareResult?: CompareResult, full = false) {
  if (!compareResult) {
    return full ? { primary, comparison } : { primary: safeResult(primary), comparison: safeResult(comparison) };
  }
  return full
    ? { primary, comparison, compare: compareResult }
    : {
        ...compareResult,
        primary: safeResult(compareResult.primary),
        comparison: safeResult(compareResult.comparison),
      };
}

export function WeightExportButton({ primary, comparison, compareResult, csv, charts, scale }: {
  primary?: WeightResult; comparison?: WeightResult; compareResult?: CompareResult;
  csv?: () => Parameters<typeof exportCsv>[0]; charts: Chart[]; scale: Scale;
}) {
  const [full, setFull] = useState(false);
  const [empty, setEmpty] = useState(false);
  function json(raw: boolean) {
    const payload = buildPayload(primary, comparison, compareResult, raw);
    const content = raw ? JSON.stringify(payload, null, 2) : JSON.stringify(payload, redactPaths, 2);
    download(content, "application/json", raw ? "weight-analysis-full.json" : "weight-analysis-share.json");
  }
  function filtered() {
    const rows = csv?.();
    setEmpty(!rows?.length);
    if (rows?.length) download(exportCsv(rows), "text/csv;charset=utf-8", "weight-analysis.csv");
  }
  return <div className="weight-export">
    {primary && comparison && !compareResult && <small className="tool-muted">仅导出 A、B 各自的分析结果</small>}
    <button type="button" onClick={() => json(false)}><Download size={15} />导出分享 JSON</button>
    <button type="button" onClick={filtered} disabled={!csv}>导出筛选 CSV</button>
    <button type="button" disabled={!charts.some(chart => chart.rows.length)}
      onClick={() => download(exportSvg(charts, scale), "image/svg+xml", "weight-heatmap.svg")}>导出热力图 SVG</button>
    <label><input type="checkbox" checked={full} onChange={event => setFull(event.target.checked)} />完整原始 JSON</label>
    {full && <button type="button" onClick={() => json(true)}>导出完整原始 JSON</button>}
    {empty && <small role="status">筛选结果为空，未导出。</small>}
  </div>;
}
