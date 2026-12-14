import { useState } from "react";
import { Download } from "lucide-react";
import type { CompareResult, WeightResult } from "./api";

const METADATA_ALLOWLIST = new Set([
  "ss_network_spec", "ss_output_name", "ss_epoch", "ss_steps", "ss_num_epochs",
  "ss_max_train_steps", "ss_network_dim", "ss_network_alpha", "modelspec.architecture",
  "modelspec.implementation", "ss_base_model_version",
]);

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

function download(primary: WeightResult | undefined, comparison: WeightResult | undefined, compareResult: CompareResult | undefined, full: boolean) {
  const payload = buildPayload(primary, comparison, compareResult, full);
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = full ? "weight-analysis-full.json" : "weight-analysis-share.json";
  anchor.click();
  URL.revokeObjectURL(url);
}

export function WeightExportButton({ primary, comparison, compareResult }: { primary?: WeightResult; comparison?: WeightResult; compareResult?: CompareResult }) {
  const [full, setFull] = useState(false);
  return <div className="weight-export">
    {primary && comparison && !compareResult && <small className="tool-muted">仅导出 A、B 各自的分析结果</small>}
    <button type="button" onClick={() => download(primary, comparison, compareResult, false)}><Download size={15} />导出分享 JSON</button>
    <label><input type="checkbox" checked={full} onChange={event => setFull(event.target.checked)} />完整原始 JSON</label>
    {full && <button type="button" onClick={() => download(primary, comparison, compareResult, true)}>导出完整原始 JSON</button>}
  </div>;
}
