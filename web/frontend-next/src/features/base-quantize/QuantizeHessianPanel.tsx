import { AlertTriangle, ChevronDown, ChevronRight, Sparkles } from "lucide-react";
import { useEffect, useState } from "react";
import type { CollectHessianRequest, CpuPriority, SuggestHessianResponse } from "./api";
import { BaseQuantFieldHelp, QuantizeField } from "./BaseQuantFieldHelp";
import { formatBytes } from "./quantizeHelpers";

type Props = {
  family: string;
  source: string;
  encoderMode: "diag_h" | "block_ldlq";
  params: Record<string, unknown>;
  updateParam: (key: string, value: unknown) => void;
  hasGpu: boolean;
  selectedGpuIndex: number | null;
  cpuPriority: CpuPriority;
  busy: boolean;
  suggestPending: boolean;
  suggestion: SuggestHessianResponse | null;
  onSuggestDir: (payload: { family: string; source: string; mode: "diag_h" | "block_ldlq"; module_filter?: string }) => void;
  onCollect: (payload: CollectHessianRequest) => void;
};

export function QuantizeHessianPanel({
  family,
  source,
  encoderMode,
  params,
  updateParam,
  hasGpu,
  selectedGpuIndex,
  cpuPriority,
  busy,
  suggestPending,
  suggestion,
  onSuggestDir,
  onCollect,
}: Props) {
  const [open, setOpen] = useState(false);
  const [sourceMode, setSourceMode] = useState<"cache" | "synthetic">("cache");
  const [cacheDir, setCacheDir] = useState(() => String(params.cache_dir || ""));
  const [collectDevice, setCollectDevice] = useState<"cuda" | "cpu">(hasGpu ? "cuda" : "cpu");
  const [numSamples, setNumSamples] = useState("12");
  const [timesteps, setTimesteps] = useState("0.2,0.5,0.8");
  const [maxModulesPerPass, setMaxModulesPerPass] = useState(() => (encoderMode === "block_ldlq" ? "8" : "0"));
  const [moduleFilter, setModuleFilter] = useState("");
  const [streamBlocks, setStreamBlocks] = useState(true);
  const [resume, setResume] = useState(true);

  useEffect(() => {
    setMaxModulesPerPass((prev) => {
      if (encoderMode === "block_ldlq" && prev === "0") return "8";
      if (encoderMode === "diag_h" && prev === "8") return "0";
      return prev;
    });
  }, [encoderMode]);

  useEffect(() => {
    if (suggestion?.output_dir) {
      updateParam("hessian_dir", suggestion.output_dir);
    }
  }, [suggestion]);

  const hessianDir = String(params.hessian_dir || "");
  const sourceEmpty = !source.trim();
  const canCollect =
    !busy &&
    !sourceEmpty &&
    Boolean(hessianDir.trim()) &&
    (sourceMode === "synthetic" || Boolean(cacheDir.trim()));

  const triggerCollect = () => {
    const numSamplesInt = Number.parseInt(numSamples, 10);
    const maxPassInt = Number.parseInt(maxModulesPerPass, 10);
    const coercedBits = Number(params.bits ?? 4);
    const rawL = params.L == null || params.L === "" || params.L === "auto" ? null : Number(params.L);
    const parsedThreads = params.threads != null && params.threads !== "" ? Number(params.threads) : null;
    const parsedInterop =
      params.interop_threads != null && params.interop_threads !== "" ? Number(params.interop_threads) : null;

    onCollect({
      family,
      source: source.trim(),
      output_dir: hessianDir.trim(),
      gpu_index: collectDevice === "cuda" ? selectedGpuIndex : null,
      cpu_priority: cpuPriority,
      params: {
        mode: encoderMode,
        synthetic: sourceMode === "synthetic",
        cache_dir: sourceMode === "cache" ? cacheDir.trim() : undefined,
        num_samples: Number.isFinite(numSamplesInt) && numSamplesInt > 0 ? numSamplesInt : 12,
        timesteps: timesteps.trim() || "0.2,0.5,0.8",
        aqlora_scope: String(params.aqlora_scope || "main-blocks"),
        bits: Number.isFinite(coercedBits) ? coercedBits : 4,
        L: rawL,
        seq_len: Number(params.seq_len || 256),
        seed: Number(params.seed || 0),
        max_modules_per_pass: Number.isFinite(maxPassInt) && maxPassInt >= 0 ? maxPassInt : 0,
        module_filter: moduleFilter.trim() || undefined,
        device: collectDevice,
        acc_device: collectDevice,
        stream_blocks: collectDevice === "cuda" ? streamBlocks : false,
        resume,
        threads: parsedThreads,
        interop_threads: parsedInterop,
      },
    });
  };

  return (
    <div className="tool-field tool-field-wide bq-hessian-box" data-missing={!hessianDir.trim() ? "true" : undefined}>
      <div className="bq-hessian-head">
        <div className="bq-field-label">
          <label htmlFor="bq-hessian_dir">Hessian 目录（必填）</label>
          <BaseQuantFieldHelp field="hessian_dir" label="Hessian 目录（必填）" />
        </div>
        <span className="tool-pill" data-tone={hessianDir.trim() ? "success" : "warning"}>
          {hessianDir.trim() ? `已填 · ${encoderMode}` : `待提供 · ${encoderMode}`}
        </span>
      </div>

      <p className="bq-field-inline-hint">
        当前模式 <code className="tool-code-chip">{encoderMode}</code> 需要激活 Hessian 侧车；已有目录直接填入，首次使用可点「自动建议目录」并展开在线采集。
      </p>

      <div className="bq-output">
        <input
          id="bq-hessian_dir"
          value={hessianDir}
          placeholder="填写已有 Hessian 目录，或点右侧自动建议并在线采集"
          onChange={(event) => updateParam("hessian_dir", event.target.value)}
          required
        />
        <button
          type="button"
          disabled={sourceEmpty || busy || suggestPending}
          onClick={() =>
            onSuggestDir({
              family,
              source: source.trim(),
              mode: encoderMode,
              module_filter: moduleFilter.trim() || undefined,
            })
          }
        >
          自动建议目录
        </button>
        <button
          type="button"
          className="bq-hessian-toggle"
          aria-expanded={open}
          onClick={() => setOpen((current) => !current)}
        >
          {open ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
          <span>在线采集 Hessian</span>
        </button>
      </div>

      {suggestion && (
        <p className="bq-disk-hint">
          预计 {formatBytes(suggestion.estimated_bytes)} / 可用 {formatBytes(suggestion.free_bytes)}
          {suggestion.enough_space ? " · 空间充足" : " · 空间不足"}
          {suggestion.existing_files > 0 && ` · 已有 ${suggestion.existing_files} 个文件（支持续传）`}
        </p>
      )}

      {open && (
        <div className="bq-hessian-drawer">
          <div className="bq-hessian-drawer-head">
            <div className="bq-resource-title">
              <Sparkles size={14} aria-hidden="true" />
              <span>在线采集配置 · {encoderMode}</span>
              <BaseQuantFieldHelp field="hessian_collect" label="在线采集 Hessian" />
            </div>
            <span className="bq-pill-muted">
              {collectDevice === "cuda"
                ? selectedGpuIndex != null
                  ? `使用 GPU ${selectedGpuIndex}`
                  : "使用 CUDA"
                : "仅使用 CPU"}
            </span>
          </div>

          <div className="bq-form-grid">
            <QuantizeField id="bq-collect-source-mode" label="校准来源">
              <select
                id="bq-collect-source-mode"
                value={sourceMode}
                onChange={(event) => setSourceMode(event.target.value as "cache" | "synthetic")}
              >
                <option value="cache">真实缓存目录 (--cache-dir)</option>
                <option value="synthetic">合成探针 (--synthetic)</option>
              </select>
            </QuantizeField>

            <QuantizeField id="bq-collect-device" label="采集设备">
              <select
                id="bq-collect-device"
                value={collectDevice}
                onChange={(event) => setCollectDevice(event.target.value as "cuda" | "cpu")}
              >
                <option value="cuda">cuda（推荐，配流式搬运控显存）</option>
                <option value="cpu">cpu（无显存占用，速度较慢）</option>
              </select>
            </QuantizeField>

            {sourceMode === "cache" && (
              <QuantizeField id="bq-collect-cache-dir" label="校准缓存目录" className="tool-field tool-field-wide">
                <input
                  id="bq-collect-cache-dir"
                  value={cacheDir}
                  placeholder="填入已完成预处理的缓存目录（含 .npz 与 _te.safetensors）"
                  onChange={(event) => setCacheDir(event.target.value)}
                />
              </QuantizeField>
            )}

            <QuantizeField id="bq-collect-samples" label="校准样本数">
              <input
                id="bq-collect-samples"
                type="number"
                min={1}
                value={numSamples}
                onChange={(event) => setNumSamples(event.target.value)}
              />
            </QuantizeField>

            <QuantizeField id="bq-collect-timesteps" label="时间步">
              <input
                id="bq-collect-timesteps"
                value={timesteps}
                onChange={(event) => setTimesteps(event.target.value)}
              />
            </QuantizeField>

            <QuantizeField id="bq-collect-max-pass" label="每轮模块上限">
              <input
                id="bq-collect-max-pass"
                type="number"
                min={0}
                value={maxModulesPerPass}
                onChange={(event) => setMaxModulesPerPass(event.target.value)}
              />
            </QuantizeField>

            <QuantizeField id="bq-collect-filter" label="模块过滤（可选）">
              <input
                id="bq-collect-filter"
                placeholder="如 blocks.0.*,blocks.14.*（留空采集全部）"
                value={moduleFilter}
                onChange={(event) => setModuleFilter(event.target.value)}
              />
            </QuantizeField>
          </div>

          <div className="bq-hessian-checks">
            <label className="bq-check">
              <input type="checkbox" checked={resume} onChange={(event) => setResume(event.target.checked)} />
              断点续传 (--resume)
            </label>
            {collectDevice === "cuda" && (
              <label className="bq-check">
                <input
                  type="checkbox"
                  checked={streamBlocks}
                  onChange={(event) => setStreamBlocks(event.target.checked)}
                />
                分块流式控显存 (--stream-blocks)
              </label>
            )}
          </div>

          {encoderMode === "block_ldlq" && (
            <div className="tool-callout" data-tone="warning">
              <span className="tool-callout-title">
                <AlertTriangle size={14} aria-hidden="true" />
                磁盘与内存占用提醒
              </span>
              <p className="tool-callout-body">
                block_ldlq 会为每层保存完整 FP64 旋转矩阵，磁盘与内存需求显著大于 diag_h；建议设置每轮模块上限（如 4–8）并先点击「自动建议目录」确认剩余空间。
              </p>
            </div>
          )}

          <div className="tool-row bq-hessian-actions">
            <button
              type="button"
              className="bq-btn-primary"
              disabled={!canCollect}
              onClick={triggerCollect}
            >
              开始采集 Hessian
            </button>
            {!hessianDir.trim() && (
              <span className="bq-resource-note">请先填写或生成上方的 Hessian 目录</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
