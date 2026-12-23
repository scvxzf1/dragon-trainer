import { useState } from "react";
import { ArrowRight, Check, Sparkles, Undo2, Zap } from "lucide-react";
import { memoryPresets, restorePreset, type MemoryPresetItem, type PresetUndo } from "./memoryOptimization";
import type { TrainingDraft } from "./trainingForm";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";

export function MemoryPresetsBar({
  state,
  maxSwap,
  undo,
  onApplyDraft,
}: {
  state: ReturnType<typeof useTrainingWorkspace>;
  maxSwap?: number;
  undo: PresetUndo | null;
  onApplyDraft: (next: TrainingDraft, snapshot: PresetUndo | null) => void;
}) {
  const { draft, baseline, selectedFile, restoreDefaultsBlocked, capabilities } = state;
  const presets = memoryPresets(draft, selectedFile?.method || "lora", maxSwap);
  const disabled = restoreDefaultsBlocked || Boolean(capabilities.error);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const activePreset: MemoryPresetItem | undefined =
    presets.find((item) => item.id === selectedId) ?? presets.find((item) => !item.matched && !item.reason);

  return (
    <section id="memory-presets" className="training-memory-presets-shell" aria-label="显存优化预设">
      <header className="training-memory-presets-head">
        <div className="training-memory-presets-title">
          <Zap size={15} aria-hidden="true" />
          <h2>组合方案</h2>
          <span role="status">
            {state.locked
              ? "只读配置，请先另存派生后再应用"
              : undo
                ? `可撤回「${undo.label}」（保留后续手动改动）`
                : "仅写入草稿，按需叠加并可一键撤回"}
          </span>
        </div>
        <button
          type="button"
          className="training-memory-undo-btn"
          disabled={disabled || !undo}
          onClick={() => {
            if (!undo) return;
            onApplyDraft(restorePreset(draft, undo), null);
          }}
        >
          <Undo2 size={13} aria-hidden="true" />
          <span>撤回{undo ? `「${undo.label}」` : "最近方案"}</span>
        </button>
      </header>

      <div className="training-memory-presets-grid">
        {presets.map((preset) => {
          const count = preset.diffs.length;
          const isSelected = activePreset?.id === preset.id;
          return (
            <article
              key={preset.id}
              className="training-memory-preset-card"
              data-level={preset.vramLevel}
              data-matched={preset.matched || undefined}
              data-selected={isSelected || undefined}
              data-unavailable={Boolean(preset.reason) || undefined}
              onMouseEnter={() => setSelectedId(preset.id)}
              onFocus={() => setSelectedId(preset.id)}
            >
              <div className="training-memory-preset-top">
                <div className="training-memory-preset-name">
                  <strong>{preset.label}</strong>
                  <span className="training-memory-preset-badge">{preset.badge}</span>
                </div>
                <button
                  type="button"
                  className="training-memory-preset-apply"
                  disabled={disabled || !count || Boolean(preset.reason)}
                  aria-label={`应用预设「${preset.label}」`}
                  onClick={() =>
                    onApplyDraft(
                      { ...draft, ...preset.applied },
                      { label: preset.label, baseline, before: draft, applied: preset.applied },
                    )
                  }
                >
                  {preset.reason ? (
                    "不可用"
                  ) : preset.matched ? (
                    <>
                      <Check size={12} aria-hidden="true" />
                      <span>已匹配</span>
                    </>
                  ) : (
                    `应用 · ${count} 项`
                  )}
                </button>
              </div>
              <p className="training-memory-preset-desc">{preset.reason || preset.detail}</p>
            </article>
          );
        })}
      </div>

      {activePreset && (
        <div className="training-memory-preset-preview" aria-live="polite">
          <span className="training-memory-preview-title">
            <Sparkles size={13} aria-hidden="true" />
            <span>「{activePreset.label}」将修改：</span>
          </span>
          {activePreset.reason ? (
            <span className="training-memory-preview-empty">{activePreset.reason}</span>
          ) : activePreset.diffs.length === 0 ? (
            <span className="training-memory-preview-empty">当前草稿已完全满足该方案，无需改动。</span>
          ) : (
            <ul className="training-memory-preview-diffs">
              {activePreset.diffs.map((diff) => (
                <li key={diff.key}>
                  <span>{diff.label}</span>
                  <code>{diff.from}</code>
                  <ArrowRight size={11} aria-hidden="true" />
                  <strong>{diff.to}</strong>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
