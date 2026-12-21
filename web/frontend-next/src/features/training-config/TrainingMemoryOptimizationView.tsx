import { Link } from "react-router-dom";
import { Undo2, Zap } from "lucide-react";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import type { TrainingDraft, TrainingFieldSpec } from "./trainingForm";
import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { filterTrainingFields } from "./fieldCatalog";
import { isMemoryField, memoryFieldSearch, memoryGroups, memoryPresets, memoryWarnings, restorePreset, type PresetUndo } from "./memoryOptimization";
import { TrainingFieldEditor } from "./TrainingFieldEditor";
import { TrainingDistributedCard } from "./TrainingDistributedCard";
import "./TrainingMemoryOptimizationView.css";

type Props = {
  state: ReturnType<typeof useTrainingWorkspace>;
  fields: TrainingFieldSpec[];
  defaults?: TrainingDraft;
  maxSwap?: number;
  undo: PresetUndo | null;
  onUndoChange: (undo: PresetUndo | null) => void;
};

function Presets({ state, undo, maxSwap, onUndoChange }: Omit<Props, "fields" | "defaults">) {
  const { draft, baseline, selectedFile, restoreDefaultsBlocked, capabilities } = state;
  const presets = memoryPresets(draft, selectedFile?.method || "lora", maxSwap);
  const disabled = restoreDefaultsBlocked || Boolean(capabilities.error);
  function changePreset(next: TrainingDraft, snapshot: PresetUndo | null) {
    state.setDraft(next);
    state.preview.reset();
    state.preflight.reset();
    onUndoChange(snapshot);
  }
  return <section id="memory-presets" aria-label="显存优化预设">
    <header className="training-memory-intro">
      <h2><Zap size={16} aria-hidden="true" />组合预设</h2>
      <span role="status">{state.locked ? "请先派生可编辑配置" : undo ? "仅撤回最近一次预设，保留后续手动修改" : "应用到草稿，保存前可撤回"}</span>
      <button type="button" disabled={disabled || !undo} onClick={() => undo && changePreset(restorePreset(draft, undo), null)}>
        <Undo2 size={14} aria-hidden="true" />撤回{undo ? "「" + undo.label + "」" : "最近预设"}
      </button>
    </header>
    <div className="training-memory-presets">
      {presets.map(({ label, detail, applied, reason }) => {
        const count = Object.keys(applied).length;
        return <article key={label}>
          <strong>{label}</strong>
          <button type="button" disabled={disabled || !count || Boolean(reason)}
            aria-label={"应用预设「" + label + "」"}
            onClick={() => changePreset({ ...draft, ...applied }, { label, baseline, before: draft, applied })}>
            {reason ? "不可用" : count ? "应用 · " + count + " 项" : "已匹配"}
          </button>
          <p>{reason || detail}</p>
        </article>;
      })}
    </div>
  </section>;
}

function Guide({ expanded }: { expanded: boolean }) {
  return <details className="training-memory-explainer" open={expanded}>
    <summary>如何叠加？重算、块交换、QTIP / AQLoRA 与 Block INT8</summary>
    <p><strong>激活占用高</strong>　先减小单步批量，按比例增加梯度累积以保持有效批量。再试完整重算，用额外计算节省激活显存。</p>
    <p><strong>底模放不下</strong>　可在完整重算上叠加块交换。每次少量增加交换块，观察主机内存和每步耗时。激活卸载和普通块交换二选一。</p>
    <p><strong>交换精度</strong>　先用 BF16 原样搬运。普通 BF16 底模遇到带宽瓶颈时，可试 INT8 压缩传输，代价是量化误差和还原开销。显存有余时减少交换块，再按模型支持情况尝试编译。</p>
    <p><strong>运行期量化</strong>　Krea-2 可用 4-bit NF4，外层保持 BF16。Anima 和 Krea-2 的 W8A16 使用 8 位权重和 16 位激活。Jetfire（Block INT8）默认同时量化权重和激活，叠加块交换时用 BF16 传输。</p>
    <p><strong>离线量化</strong>　QTIP 的 2 / 3 / 4 bit 控制权重压缩程度，位数越低，误差风险越高。AQLoRA 按误差保留敏感层为 BF16。加载 QTIP 或混合 NF4 权重时选普通 LoRA、BF16 底模和混合精度、完整重算、BF16 传输，关闭编译和激活卸载。</p>
    <Link to="/base-quantize" target="_blank" rel="noopener noreferrer">打开基座量化工具 ↗</Link>
  </details>;
}

export function TrainingMemoryOptimizationView({ state, fields, defaults, ...presets }: Props) {
  const { draft, baseline, selectedFile, busy, fieldSearch, fieldView } = state;
  const method = selectedFile?.method || "lora";
  const warnings = memoryWarnings(draft);
  const targets = filterTrainingFields(state.fields.filter(isMemoryField), draft, baseline, "", "all", method);
  const fieldLinks = new Map(targets.map(({ key }) => [key, () => {
    if (!fields.some((field) => field.key === key)) {
      state.setFieldSearch("");
      state.setFieldView("all");
    }
    requestAnimationFrame(() => {
      const target = document.getElementById("training-field-" + key);
      target?.scrollIntoView({ block: "center" });
      target?.focus({ preventScroll: true });
    });
  }]));
  const auto = normalizeBooleanConfigValue("auto_block_swap", draft.auto_block_swap);
  const shortcuts = [
    ["base_compute", "底模", draft.base_compute || "bf16"],
    ["gradient_checkpointing", "重算", normalizeBooleanConfigValue("gradient_checkpointing", draft.gradient_checkpointing) ? "完整" : draft.selective_checkpoint || "off"],
    [auto ? "auto_block_swap" : "blocks_to_swap", "交换", auto ? "AUTO" : (draft.blocks_to_swap || 0) + " 块"],
    ["block_swap_transfer_dtype", "传输", draft.block_swap_transfer_dtype || "bf16"],
    ["torch_compile", "编译", normalizeBooleanConfigValue("torch_compile", draft.torch_compile) ? "开启" : "关闭"],
  ] as const;
  return <div className="training-memory-view">
    <Presets state={state} {...presets} />
    <div className="training-memory-links" aria-label="当前组合">
      {shortcuts.map(([key, label, value]) => fieldLinks.has(key) && (
        <button type="button" key={key} onClick={fieldLinks.get(key)}>{label} <strong>{value}</strong></button>
      ))}
    </div>
    {warnings.length > 0 && <section className="training-memory-warnings" aria-live="polite">
      {warnings.map(([key, warning]) => <p key={warning}>{warning} {fieldLinks.has(key) &&
        <button type="button" onClick={fieldLinks.get(key)}>定位参数</button>}</p>)}
    </section>}
    <Guide expanded={memoryFieldSearch(fieldSearch) === "base_compute" && fieldSearch !== "base_compute"} />
    {!fieldSearch && fieldView !== "changed" && <TrainingDistributedCard state={state} />}
    {!fields.length && <p role="status" className="training-stage-empty">没有符合筛选条件的优化参数。</p>}
    {memoryGroups(fields).map(({ id, title, fields: items }) => (
      <section className="training-memory-group" id={"memory-" + id} key={id}>
        <header><h3>{title}</h3><span>{items.length} 项</span></header>
        <TrainingFieldEditor fields={items} draft={draft} baseline={baseline} defaults={defaults}
          ownKeys={state.ownKeys} disabled={!selectedFile || state.context.isPending || state.rawQuery.isPending || busy}
          method={method} fieldLinks={fieldLinks} onChange={(key, value) => {
            state.setDraft((current) => ({ ...current, [key]: value }));
            state.preview.reset();
            state.preflight.reset();
          }} />
      </section>
    ))}
  </div>;
}
