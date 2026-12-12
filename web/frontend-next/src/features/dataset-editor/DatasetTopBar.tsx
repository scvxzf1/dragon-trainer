import { FileSliders, PanelLeftClose, PanelLeftOpen, Sliders } from 'lucide-react';
import type { TrainingConfigFile, TrainingConfigGroup } from '../../api/trainingContext';
import type { TrainingContextController } from '../../app/useTrainingContext';

const PRESET_LABELS: Record<string, string> = {
  default: 'default · 标准默认',
  low_vram: 'low_vram · 低显存',
  low_vram_blockswap: 'low_vram_blockswap · 低显存块交换',
  balanced_16g: 'balanced_16g · 16GB 均衡',
  graft: 'graft · 移植实验',
  half: 'half · 50% 抽样',
  quarter: 'quarter · 25% 抽样',
  tenth: 'tenth · 10% 抽样',
  debug: 'debug · 极速调测',
};

function isTemplateGroup(group: TrainingConfigGroup): boolean {
  return Boolean(
    group.locked
    || group.readonly
    || group.system
    || group.id === 'gui_methods'
    || group.id === 'methods',
  );
}

function formatFileOption(file: TrainingConfigFile): string {
  const base = file.label || file.filename || file.path.split('/').pop() || file.path;
  return file.locked || file.readonly ? `${base}（只读）` : base;
}

type Props = {
  presetCount: number;
  groupCount: number;
  subsetCount: number;
  libraryExpanded: boolean;
  onToggleLibrary: () => void;
  context: TrainingContextController;
};

export function DatasetTopBar({
  presetCount,
  groupCount,
  subsetCount,
  libraryExpanded,
  onToggleLibrary,
  context,
}: Props) {
  const groups = context.groups || [];
  const userFiles = groups.filter((group) => !isTemplateGroup(group)).flatMap((group) => group.files);
  const templateFiles = groups.filter((group) => isTemplateGroup(group)).flatMap((group) => group.files);
  const hasGroupedOptions = groups.length > 0 && (userFiles.length > 0 || templateFiles.length > 0);

  return (
    <header className="dataset-unified-topbar" data-guide="dataset-topbar">
      <div className="dataset-topbar-brand">
        <button
          type="button"
          className="dataset-library-toggle"
          aria-label={libraryExpanded ? '收起预设库' : '展开预设库'}
          title={libraryExpanded ? '收起预设库' : '展开预设库'}
          aria-expanded={libraryExpanded}
          onClick={onToggleLibrary}
        >
          {libraryExpanded ? <PanelLeftClose size={15} aria-hidden="true" /> : <PanelLeftOpen size={15} aria-hidden="true" />}
        </button>
        <h1>数据集蓝图</h1>
        <div className="dataset-metrics-pills" aria-label="数据集统计">
          <span><strong>{presetCount}</strong> 预设</span>
          <span><strong>{groupCount}</strong> 分组</span>
          <span><strong>{subsetCount}</strong> 子集</span>
        </div>
      </div>

      <section className="dataset-context-pills" aria-label="当前训练上下文">
        <label className="dataset-context-pill dataset-context-config">
          <FileSliders size={13} aria-hidden="true" />
          <span className="dataset-pill-prefix">目标训练配置</span>
          <select
            aria-label="当前训练配置"
            value={context.selectedFileId || context.selectedFile?.path || ''}
            disabled={context.listsPending || !context.files.length}
            onChange={(event) => context.selectConfigFile(event.target.value)}
          >
            {!context.selectedFileAvailable && context.selectedFileId ? (
              <option value={context.selectedFileId} disabled>
                {context.selectedFile?.label || context.selectedFile?.filename || context.selectedFileId}（已不可用）
              </option>
            ) : null}
            {hasGroupedOptions ? (
              <>
                {userFiles.length > 0 && (
                  <optgroup label="我的配置">
                    {userFiles.map((file) => (
                      <option key={file.path} value={file.path}>{formatFileOption(file)}</option>
                    ))}
                  </optgroup>
                )}
                {templateFiles.length > 0 && (
                  <optgroup label="官方模板">
                    {templateFiles.map((file) => (
                      <option key={file.path} value={file.path}>{formatFileOption(file)}</option>
                    ))}
                  </optgroup>
                )}
              </>
            ) : (
              context.files.map((file) => (
                <option key={file.path} value={file.path}>{formatFileOption(file)}</option>
              ))
            )}
          </select>
        </label>

        <label className="dataset-context-pill dataset-context-preset">
          <Sliders size={13} aria-hidden="true" />
          <span className="dataset-pill-prefix">硬件预设</span>
          <select
            aria-label="当前硬件预设"
            value={context.selectedPreset}
            disabled={context.listsPending || !context.presets.length}
            onChange={(event) => context.selectPreset(event.target.value)}
          >
            {context.presets.map((preset) => (
              <option key={preset} value={preset}>{PRESET_LABELS[preset] || preset}</option>
            ))}
            {!context.presets.includes(context.selectedPreset) ? (
              <option value={context.selectedPreset} disabled>{context.selectedPreset}（已不可用）</option>
            ) : null}
          </select>
        </label>

        <div className="dataset-steps-pill" data-tone={context.error ? 'danger' : 'neutral'}>
          {context.error
            ? `上下文读取失败：${context.error.message}`
            : context.isPending
              ? '正在同步训练上下文'
              : `${context.maxTrainSteps || '—'} steps`}
        </div>
      </section>
    </header>
  );
}
