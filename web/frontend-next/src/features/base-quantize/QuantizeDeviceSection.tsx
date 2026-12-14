import { Cpu, RefreshCw } from "lucide-react";
import type { CpuPriority, SuggestOutputResponse } from "./api";
import { BaseQuantFieldHelp, QuantizeField } from "./BaseQuantFieldHelp";
import {
  buildCpuResourcePresets,
  formatBytes,
  isCpuResourcePresetActive,
  type QuantizeGpuDevice,
} from "./quantizeHelpers";

type Props = {
  devices: unknown[];
  params: Record<string, unknown>;
  updateParam: (key: string, value: unknown) => void;
  gpus: QuantizeGpuDevice[];
  gpuLoading: boolean;
  gpuError: string | null;
  gpuStale: boolean;
  selectedGpuIndex: number | null;
  onSelectGpu: (index: number) => void;
  onRefreshGpus: () => void;
  gpuBusy: boolean;
  busyReason: string | null;
  logicalCores: number;
  cpuPriority: CpuPriority;
  onChangeCpuPriority: (priority: CpuPriority) => void;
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

export function QuantizeDeviceSection({
  devices,
  params,
  updateParam,
  gpus,
  gpuLoading,
  gpuError,
  gpuStale,
  selectedGpuIndex,
  onSelectGpu,
  onRefreshGpus,
  gpuBusy,
  busyReason,
  logicalCores,
  cpuPriority,
  onChangeCpuPriority,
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
  const usingGpu = params.score_device === "cuda" || params.quantize_device === "cuda";
  const cpuPresets = buildCpuResourcePresets(logicalCores);

  return (
    <section className="bq-group">
      <div className="bq-group-head">
        <h3>设备、资源与输出</h3>
      </div>

      <div className="bq-form-grid">
        <QuantizeField id="bq-score_device" label="评分设备" helpKey="score_device">
          <select
            id="bq-score_device"
            value={String(params.score_device ?? "cpu")}
            onChange={(event) => updateParam("score_device", event.target.value)}
          >
            {devices.map((option) => (
              <option key={String(option)} value={String(option)}>
                {String(option)}
              </option>
            ))}
          </select>
        </QuantizeField>

        <QuantizeField id="bq-quantize_device" label="量化设备" helpKey="quantize_device">
          <select
            id="bq-quantize_device"
            value={String(params.quantize_device ?? "cpu")}
            onChange={(event) => updateParam("quantize_device", event.target.value)}
          >
            {devices.map((option) => (
              <option key={String(option)} value={String(option)}>
                {String(option)}
              </option>
            ))}
          </select>
        </QuantizeField>
      </div>

      <div className="bq-resource-card" data-active={usingGpu || undefined}>
        <div className="bq-resource-head">
          <div className="bq-resource-title">
            <Cpu size={14} aria-hidden="true" />
            <span>执行 GPU 选择</span>
            <BaseQuantFieldHelp field="gpu_selector" label="执行 GPU 选择" />
          </div>
          <div className="bq-resource-meta">
            {!usingGpu && gpus.length > 0 && <span className="bq-pill-muted">当前为纯 CPU 模式</span>}
            <button
              type="button"
              className="icon-button"
              aria-label="刷新 GPU 列表"
              title="刷新 GPU 列表"
              disabled={busy}
              onClick={onRefreshGpus}
            >
              <RefreshCw size={14} aria-hidden="true" />
            </button>
          </div>
        </div>

        {gpuLoading ? (
          <p className="bq-resource-note">正在读取 GPU 列表…</p>
        ) : gpuError || gpuStale ? (
          <p className="bq-resource-note bq-resource-warn">
            {gpuError ? `GPU 读取失败：${gpuError}` : "GPU 采样暂不可用，请点击右侧刷新。"}
          </p>
        ) : gpus.length === 0 ? (
          <p className="bq-resource-note">未检测到可用 NVIDIA GPU，可直接使用 CPU 量化。</p>
        ) : (
          <div className="bq-gpu-list" role="radiogroup" aria-label="选择量化 GPU">
            {gpus.map((gpu) => {
              const checked = selectedGpuIndex === gpu.index;
              return (
                <label key={gpu.index}>
                  <input
                    type="radio"
                    name="base-quantize-gpu"
                    aria-label={`GPU ${gpu.index} · ${gpu.name}`}
                    checked={checked}
                    disabled={busy}
                    onChange={() => onSelectGpu(gpu.index)}
                  />
                  <span>GPU {gpu.index} · {gpu.name}</span>
                  {gpu.memoryTotalGb != null && (
                    <small>
                      {gpu.memoryUsedGb != null ? `${gpu.memoryUsedGb.toFixed(1)} / ` : ""}
                      {gpu.memoryTotalGb.toFixed(1)} GB
                    </small>
                  )}
                </label>
              );
            })}
          </div>
        )}
      </div>

      {gpuBusy && usingGpu && (
        <p className="bq-warning" role="alert">
          GPU 正忙：{busyReason || "其他任务正在使用 GPU"}
        </p>
      )}

      <div className="bq-resource-card">
        <div className="bq-resource-head">
          <div className="bq-resource-title">
            <span>CPU 量化资源</span>
            <BaseQuantFieldHelp field="cpu_resources" label="CPU 量化资源" />
          </div>
          <span className="bq-pill-muted">主机 {logicalCores} 逻辑核</span>
        </div>

        <div className="bq-cpu-presets" aria-label="CPU 资源档位">
          {cpuPresets.map((preset) => (
            <button
              key={preset.id}
              type="button"
              title={preset.hint}
              aria-pressed={isCpuResourcePresetActive(
                preset,
                params.threads,
                params.interop_threads,
                cpuPriority,
              )}
              onClick={() => {
                updateParam("threads", preset.threads == null ? "" : String(preset.threads));
                updateParam(
                  "interop_threads",
                  preset.interop_threads == null ? "" : String(preset.interop_threads),
                );
                onChangeCpuPriority(preset.cpu_priority);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="bq-cpu-grid">
          <QuantizeField id="bq-threads" label="CPU 线程数" helpKey="threads">
            <input
              id="bq-threads"
              type="number"
              min={1}
              max={Math.max(1, logicalCores * 2)}
              placeholder="自动"
              value={String(params.threads ?? "")}
              onChange={(event) => updateParam("threads", event.target.value)}
            />
          </QuantizeField>

          <QuantizeField id="bq-interop_threads" label="算子间线程数" helpKey="interop_threads">
            <input
              id="bq-interop_threads"
              type="number"
              min={1}
              max={Math.max(1, logicalCores)}
              placeholder="自动"
              value={String(params.interop_threads ?? "")}
              onChange={(event) => updateParam("interop_threads", event.target.value)}
            />
          </QuantizeField>

          <QuantizeField id="bq-cpu_priority" label="CPU 调度优先级" helpKey="cpu_priority">
            <select
              id="bq-cpu_priority"
              value={cpuPriority}
              onChange={(event) => onChangeCpuPriority(event.target.value as CpuPriority)}
            >
              <option value="normal">正常 (Normal)</option>
              <option value="low">后台低优先级 (Nice +10)</option>
            </select>
          </QuantizeField>
        </div>
      </div>

      <QuantizeField id="bq-output" label="输出路径" helpKey="output" className="tool-field tool-field-wide">
        <div className="bq-output">
          <input
            id="bq-output"
            value={output}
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
        <p className="bq-disk-hint">
          预计 {formatBytes(suggestion.estimated_bytes)} / 可用 {formatBytes(suggestion.free_bytes)}
          {suggestion.enough_space ? " · 空间充足" : " · 空间不足"}
          {suggestion.exists && <strong className="bq-overwrite">目标已存在</strong>}
        </p>
      )}

      <div className="bq-check-row">
        <label className="bq-check">
          <input
            type="checkbox"
            checked={autoVerify}
            onChange={(event) => onChangeAutoVerify(event.target.checked)}
          />
          转换完成后自动校验
        </label>
        <BaseQuantFieldHelp field="auto_verify" label="转换完成后自动校验" />
      </div>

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
    </section>
  );
}
