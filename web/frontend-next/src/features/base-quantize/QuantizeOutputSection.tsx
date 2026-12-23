import { ArrowRight, CheckCircle2, FolderOutput, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import type { SuggestOutputResponse } from "./api";
import { BaseQuantFieldHelp, QuantizeField } from "./BaseQuantFieldHelp";
import { formatBytes } from "./quantizeHelpers";

type Props = {
  output: string;
  onChangeOutput: (value: string) => void;
  autoVerify: boolean;
  onChangeAutoVerify: (checked: boolean) => void;
  sourceEmpty: boolean;
  outputEmpty: boolean;
  hessianMissing: boolean;
  running: boolean;
  busy: boolean;
  stopPending: boolean;
  suggestPending: boolean;
  suggestion: SuggestOutputResponse | null;
  onSuggest: () => void;
  onPlan: () => void;
  onVerify: () => void;
  onStop: () => void;
};

export function QuantizeOutputSection({
  output,
  onChangeOutput,
  autoVerify,
  onChangeAutoVerify,
  sourceEmpty,
  outputEmpty,
  hessianMissing,
  running,
  busy,
  stopPending,
  suggestPending,
  suggestion,
  onSuggest,
  onPlan,
  onVerify,
  onStop,
}: Props) {
  const blockedHints = [
    sourceEmpty && "请先在步骤 ① 填写 DiT 源路径",
    hessianMissing && "当前编码模式需要在步骤 ③ 填写或采集 Hessian 目录",
    outputEmpty && "请点击「自动建议路径」或填写目标 .safetensors 路径",
  ].filter(Boolean) as string[];

  return (
    <section className="bq-group bq-step" aria-label="步骤四：导出路径与执行">
      <div className="tool-step-head">
        <div className="tool-step-title-group">
          <span className="tool-step-index" aria-hidden="true">4</span>
          <div className="tool-step-copy">
            <h3>导出路径与执行</h3>
            <p>建议先预估分层确认保留清单与有效位宽，再执行正式量化与自动校验</p>
          </div>
        </div>
        <span className="tool-pill" data-tone={outputEmpty ? undefined : "success"}>
          <FolderOutput size={12} aria-hidden="true" />
          {outputEmpty ? "待设定导出文件" : "路径已就绪"}
        </span>
      </div>

      <QuantizeField
        id="bq-output"
        label="输出路径"
        helpKey="output"
        hint="拒绝覆盖已有文件；先点右侧按钮按规范自动命名并检查磁盘空间。"
        className="tool-field tool-field-wide"
      >
        <div className="bq-output">
          <input
            id="bq-output"
            value={output}
            placeholder="例如 /models/qwen_qtip_4b_l10.safetensors"
            onChange={(event) => onChangeOutput(event.target.value)}
            required
          />
          <button
            type="button"
            disabled={sourceEmpty || busy || suggestPending}
            onClick={onSuggest}
          >
            自动建议路径
          </button>
        </div>
      </QuantizeField>

      {suggestion && (
        <div
          className="tool-callout bq-disk-callout"
          data-tone={!suggestion.enough_space || suggestion.exists ? "warning" : "success"}
        >
          <p className="bq-disk-hint">
            预计 {formatBytes(suggestion.estimated_bytes)} / 可用 {formatBytes(suggestion.free_bytes)}
            {suggestion.enough_space ? " · 空间充足" : " · 空间不足"}
            {suggestion.exists && <strong className="bq-overwrite">目标已存在</strong>}
          </p>
        </div>
      )}

      <div className="bq-check-row">
        <label className="bq-check">
          <input
            type="checkbox"
            checked={autoVerify}
            onChange={(event) => onChangeAutoVerify(event.target.checked)}
          />
          <ShieldCheck size={14} aria-hidden="true" className="bq-check-icon" />
          转换完成后自动校验
        </label>
        <BaseQuantFieldHelp field="auto_verify" label="转换完成后自动校验" />
      </div>

      {blockedHints.length > 0 && !running && (
        <p className="bq-action-note">开始量化前：{blockedHints.join("；")}。</p>
      )}

      <div className="tool-row bq-actions">
        <button type="button" disabled={sourceEmpty || busy} onClick={onPlan}>
          预估分层 (Plan)
        </button>
        <button
          type="submit"
          className="bq-btn-primary"
          disabled={sourceEmpty || outputEmpty || busy || hessianMissing}
        >
          开始量化
        </button>
        <button type="button" disabled={outputEmpty || busy} onClick={onVerify}>
          仅校验输出 (Verify)
        </button>
        {running && (
          <button type="button" className="bq-btn-danger" disabled={stopPending} onClick={onStop}>
            停止任务
          </button>
        )}
      </div>

      <div className="tool-callout bq-training-handoff" data-tone="info">
        <div className="tool-callout-head">
          <span className="tool-callout-title">
            <CheckCircle2 size={14} aria-hidden="true" />
            导出后如何接入训练
          </span>
          <Link to="/training" state={{ trainingView: "memory" }} className="bq-inline-link">
            前往训练配置 · 显存优化
            <ArrowRight size={13} aria-hidden="true" />
          </Link>
        </div>
        <p className="tool-callout-body">
          先在<Link to="/models">模型配置</Link>将底模指向导出的量化文件，再到「训练配置 → 显存优化」一键套用
          <strong>「离线量化权重适配」</strong>方案（自动匹配 BF16 底模与传输、完整重算并关闭不兼容编译）。
        </p>
      </div>
    </section>
  );
}
