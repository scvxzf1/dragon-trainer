import { Calculator, FileSliders, Sliders } from "lucide-react";
import type { TrainingConfigFile, TrainingConfigGroup } from "../../api/trainingContext";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";

const PRESET_LABELS: Record<string, string> = {
  default: "default · 标准默认",
  low_vram: "low_vram · 低显存",
  low_vram_blockswap: "low_vram_blockswap · 低显存块交换",
  balanced_16g: "balanced_16g · 16GB 均衡",
  graft: "graft · 移植实验",
  half: "half · 50% 数据抽样",
  quarter: "quarter · 25% 数据抽样",
  tenth: "tenth · 10% 快速抽样",
  debug: "debug · 极速调测",
};

const PRESET_HINTS: Record<string, string> = {
  default: "标准硬件预设：不额外缩小样本比例或强制极限省显存",
  low_vram: "低显存预设：启用省显存策略适配中小显存显卡",
  low_vram_blockswap: "低显存 + 块交换预设：结合 CPU/GPU 块交换进一步压低峰值显存",
  balanced_16g: "针对 16GB 显存卡调优的吞吐与显存均衡档位",
  half: "按 50% 比例抽样训练数据，适合快速中期验证",
  quarter: "按 25% 比例抽样训练数据，适合超参探索",
  tenth: "按 10% 比例抽样训练数据，适合冒烟测试",
  debug: "极速调试预设：最小步数与高频日志用于排障",
};

function isTemplateGroup(group: TrainingConfigGroup): boolean {
  return Boolean(
    group.locked ||
    group.readonly ||
    group.system ||
    group.id === "gui_methods" ||
    group.id === "methods",
  );
}

function formatFileOption(file: TrainingConfigFile): string {
  const base = file.label || file.filename || file.path.split("/").pop() || file.path;
  return file.locked || file.readonly ? `${base}（只读）` : base;
}

export function TrainingSetupHeader({
  state,
  onOpenEstimate,
}: {
  state: ReturnType<typeof useTrainingWorkspace>;
  onOpenEstimate?: () => void;
}) {
  const { context, guardedContext, contextSelectionBusy, locked, dirty, changes } = state;
  const groups = context.groups || [];
  const userFiles = groups.filter((group) => !isTemplateGroup(group)).flatMap((group) => group.files);
  const templateFiles = groups.filter((group) => isTemplateGroup(group)).flatMap((group) => group.files);
  const hasGroupedOptions = groups.length > 0 && (userFiles.length > 0 || templateFiles.length > 0);
  const changeCount = Object.keys(changes).length;
  const presetHint = PRESET_HINTS[guardedContext.selectedPreset] || `当前叠加硬件预设：${guardedContext.selectedPreset}`;

  return (
    <header className="training-setup-header training-unified-topbar" data-guide="training-setup-header">
      <div className="training-header-brand">
        <h1>训练配置</h1>
      </div>

      <section className="training-header-context" aria-label="当前训练上下文">
        <label className="training-header-pill training-header-config-pill">
          <FileSliders size={14} aria-hidden="true" />
          <span className="training-pill-prefix">配置</span>
          <select
            aria-label="当前训练配置"
            value={guardedContext.selectedFileId || guardedContext.selectedFile?.path || ""}
            disabled={contextSelectionBusy || guardedContext.listsPending || !guardedContext.files.length}
            onChange={(event) => guardedContext.selectConfigFile(event.target.value)}
          >
            {!guardedContext.selectedFileAvailable && guardedContext.selectedFileId ? (
              <option value={guardedContext.selectedFileId} disabled>
                {guardedContext.selectedFile?.label || guardedContext.selectedFile?.filename || guardedContext.selectedFileId}（已不可用）
              </option>
            ) : null}
            {hasGroupedOptions ? (
              <>
                {userFiles.length > 0 && (
                  <optgroup label="我的配置">
                    {userFiles.map((file) => (
                      <option key={file.path} value={file.path}>
                        {formatFileOption(file)}
                      </option>
                    ))}
                  </optgroup>
                )}
                {templateFiles.length > 0 && (
                  <optgroup label="官方模板">
                    {templateFiles.map((file) => (
                      <option key={file.path} value={file.path}>
                        {formatFileOption(file)}
                      </option>
                    ))}
                  </optgroup>
                )}
              </>
            ) : (
              guardedContext.files.map((file) => (
                <option key={file.path} value={file.path}>
                  {formatFileOption(file)}
                </option>
              ))
            )}
          </select>
        </label>

        <label className="training-header-pill training-header-preset-pill" title={presetHint}>
          <Sliders size={14} aria-hidden="true" />
          <span className="training-pill-prefix">硬件预设</span>
          <select
            aria-label="当前硬件预设"
            value={guardedContext.selectedPreset}
            disabled={contextSelectionBusy || guardedContext.listsPending || !guardedContext.presets.length}
            onChange={(event) => guardedContext.selectPreset(event.target.value)}
          >
            {guardedContext.presets.map((preset) => (
              <option key={preset} value={preset}>
                {PRESET_LABELS[preset] || preset}
              </option>
            ))}
            {!guardedContext.presets.includes(guardedContext.selectedPreset) ? (
              <option value={guardedContext.selectedPreset} disabled>
                {guardedContext.selectedPreset}（已不可用）
              </option>
            ) : null}
          </select>
        </label>

        <button
          type="button"
          className="training-steps-pill"
          aria-label="训练量估算"
          title="点击查看样本构成、有效批量与分桶估算"
          onClick={onOpenEstimate}
        >
          <Calculator size={13} aria-hidden="true" />
          <span>
            {context.error
              ? "估算不可用"
              : context.isPending
                ? "同步中…"
                : `${context.maxTrainSteps || "—"} steps`}
          </span>
        </button>
      </section>

      <span
        className="training-readonly-badge"
        data-editable={!locked}
        data-dirty={dirty || undefined}
      >
        {locked ? (
          "系统只读 · 可另存"
        ) : dirty ? (
          <>
            <span>有未保存修改</span>
            {changeCount > 0 && <small className="training-dirty-count">{changeCount}</small>}
          </>
        ) : (
          "已同步"
        )}
      </span>
    </header>
  );
}
