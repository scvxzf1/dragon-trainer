import { useState, type ReactNode } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Gpu,
  Layers,
  Link2,
  SlidersHorizontal,
  Sparkles,
  Undo2,
  Wrench,
  Zap,
} from "lucide-react";
import { Link } from "react-router-dom";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import type { TrainingDraft } from "./trainingForm";
import {
  memoryPresets,
  type MemoryPipelineNode,
  type MemoryPresetItem,
  type MemoryRelationHint,
  type MemoryWarningItem,
  type PresetUndo,
  restorePreset,
} from "./memoryOptimization";

const RELATION_LABEL: Record<MemoryRelationHint["relation"], string> = {
  requires: "前置/必配",
  excludes: "互斥约束",
  paired: "协同建议",
  caution: "注意",
};

export function MemoryOverviewDeck({
  nodes,
  familyLabel,
  blockSummary,
  warningCount,
  activeGroupId,
  onOpenVramPlanner,
  plannerDisabled,
  onSelectNode,
}: {
  nodes: MemoryPipelineNode[];
  familyLabel: string;
  blockSummary: string | null;
  warningCount: number;
  activeGroupId: string | null;
  onOpenVramPlanner?: () => void;
  plannerDisabled?: boolean;
  onSelectNode: (node: MemoryPipelineNode) => void;
}) {
  return (
    <section className="training-memory-deck" aria-label="当前显存优化链路">
      <header className="training-memory-deck-header">
        <div className="training-memory-deck-title">
          <Layers size={15} aria-hidden="true" />
          <h2>当前显存链路</h2>
          <span className="training-memory-family-pill">{familyLabel}</span>
          {blockSummary && <span className="training-memory-inventory-pill">{blockSummary}</span>}
        </div>
        <div className="training-memory-deck-actions">
          <span
            className="training-memory-health-pill"
            data-tone={warningCount > 0 ? "danger" : "ok"}
            role="status"
          >
            {warningCount > 0 ? `${warningCount} 处冲突待处理` : "组合无明显冲突"}
          </span>
          {onOpenVramPlanner && (
            <button
              type="button"
              className="training-memory-planner-btn"
              disabled={plannerDisabled}
              onClick={onOpenVramPlanner}
            >
              <Gpu size={13} aria-hidden="true" />
              <span>显存规划测算</span>
            </button>
          )}
          <Link
            to="/base-quantize"
            target="_blank"
            rel="noopener noreferrer"
            className="training-memory-tool-link"
          >
            <span>离线基座量化</span>
            <ExternalLink size={12} aria-hidden="true" />
          </Link>
        </div>
      </header>
      <div className="training-memory-chain" aria-label="当前组合">
        {nodes.map((node, index) => (
          <div className="training-memory-chain-slot" key={node.id}>
            <button
              type="button"
              className="training-memory-node"
              data-status={node.status}
              data-active={activeGroupId === node.groupId || undefined}
              onClick={() => onSelectNode(node)}
            >
              <span className="training-memory-node-role">{node.role}</span>
              <strong className="training-memory-node-value">{node.value}</strong>
              <small className="training-memory-node-detail">{node.detail}</small>
            </button>
            {index < nodes.length - 1 && (
              <ArrowRight className="training-memory-chain-arrow" size={14} aria-hidden="true" />
            )}
          </div>
        ))}
      </div>
    </section>
  );
}

export function MemoryWarningsBanner({
  warnings,
  disabled,
  fieldLinks,
  onApplyFix,
}: {
  warnings: MemoryWarningItem[];
  disabled: boolean;
  fieldLinks: ReadonlyMap<string, () => void>;
  onApplyFix: (item: MemoryWarningItem) => void;
}) {
  if (!warnings.length) return null;
  return (
    <section className="training-memory-warnings" aria-label="组合冲突提醒" aria-live="polite">
      <div className="training-memory-warnings-head">
        <AlertTriangle size={15} aria-hidden="true" />
        <strong>检测到 {warnings.length} 项参数冲突（草稿可一键修正）</strong>
      </div>
      <ul>
        {warnings.map((item) => (
          <li key={`${item.key}:${item.message}`}>
            <span className="training-memory-warning-text">{item.message}</span>
            <span className="training-memory-warning-actions">
              {item.fix && (
                <button
                  type="button"
                  className="training-memory-fix-btn"
                  disabled={disabled}
                  onClick={() => onApplyFix(item)}
                >
                  <Wrench size={12} aria-hidden="true" />
                  <span>{item.fix.label}</span>
                </button>
              )}
              {fieldLinks.has(item.key) && (
                <button
                  type="button"
                  className="training-memory-locate-btn"
                  onClick={fieldLinks.get(item.key)}
                >
                  定位参数
                </button>
              )}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function MemoryPresetsBar({
  state,
  maxSwap,
  undo,
  onApplyDraft,
  onUndoChange,
}: {
  state: ReturnType<typeof useTrainingWorkspace>;
  maxSwap?: number;
  undo: PresetUndo | null;
  onApplyDraft: (next: TrainingDraft, snapshot: PresetUndo | null) => void;
  onUndoChange: (undo: PresetUndo | null) => void;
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
            onUndoChange(null);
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

export function MemoryRelationStrip({
  hints,
  fieldLinks,
}: {
  hints?: MemoryRelationHint[];
  fieldLinks: ReadonlyMap<string, () => void>;
}) {
  if (!hints?.length) return null;
  return (
    <div className="training-memory-relations" aria-label="关联联动提示">
      {hints.map((hint) => (
        <div
          key={`${hint.parentKey}->${hint.targetKey}`}
          className="training-memory-relation-item"
          data-relation={hint.relation}
        >
          <span className="training-memory-relation-tag">
            <Link2 size={11} aria-hidden="true" />
            <span>{RELATION_LABEL[hint.relation]}</span>
          </span>
          <span className="training-memory-relation-text">{hint.text}</span>
          {fieldLinks.has(hint.targetKey) && (
            <button
              type="button"
              className="training-memory-relation-jump"
              onClick={fieldLinks.get(hint.targetKey)}
            >
              前往「{hint.targetLabel}」
            </button>
          )}
        </div>
      ))}
    </div>
  );
}

export function MemoryGuideDrawer({ expanded }: { expanded: boolean }) {
  return (
    <details className="training-memory-explainer" open={expanded || undefined}>
      <summary>
        <span>叠加策略速查：重算、块交换、Block INT8 与离线 QTIP / AQLoRA</span>
      </summary>
      <div className="training-memory-explainer-grid">
        <p>
          <strong>① 激活占用高</strong>
          先减小单步批量并等比提高梯度累积；再开启完整重算，用额外计算换 50%–70% 激活显存。
        </p>
        <p>
          <strong>② 底模放不下</strong>
          在完整重算上叠加块交换，每次少量加块观察主机内存与步时；块交换与激活卸载二选一。
        </p>
        <p>
          <strong>③ 交换传输精度</strong>
          先用 BF16 原样搬运；普通 BF16 底模遇带宽瓶颈再试 INT8 压缩，量化底模须保持 BF16 传输。
        </p>
        <p>
          <strong>④ 运行期量化</strong>
          sm80+ 五族通用 Block INT8（Jetfire）；Krea-2 可选 4-bit NF4（外层 BF16）；Anima / Krea-2 支持 W8A16 ConvRot。
        </p>
        <p>
          <strong>⑤ 离线 QTIP / AQLoRA</strong>
          在基座量化工具导出 2/3/4-bit QTIP 或混合 NF4 后，选普通 LoRA、BF16 底模与传输、完整重算，关闭编译与卸载。
        </p>
      </div>
    </details>
  );
}

export function MemoryCollapsibleGroup({
  id,
  title,
  tagline,
  summary,
  fieldCount,
  ownCount,
  warningCount,
  open,
  onToggle,
  children,
}: {
  id: string;
  title: string;
  tagline: string;
  summary: string;
  fieldCount: number;
  ownCount: number;
  warningCount: number;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  const Icon = open ? ChevronDown : ChevronRight;
  return (
    <section
      className="training-resource-group training-memory-group"
      id={`memory-${id}`}
      data-memory-group={id}
      data-open={open || undefined}
      data-has-warning={warningCount > 0 || undefined}
    >
      <h3>
        <button
          type="button"
          id={`memory-heading-${id}`}
          aria-expanded={open}
          aria-controls={`memory-fields-${id}`}
          onClick={onToggle}
        >
          <Icon size={16} aria-hidden="true" />
          <span className="resource-title">
            <SlidersHorizontal size={14} aria-hidden="true" />
            <span>{title}</span>
          </span>
          <span className="training-memory-group-tagline">{tagline}</span>
          <span className="resource-meta">
            {warningCount > 0 && (
              <span className="training-memory-warn-chip">{warningCount} 冲突</span>
            )}
            {summary && <span className="resource-summary-badge">{summary}</span>}
            <span className="resource-field-count resource-chip">{fieldCount} 项</span>
            {ownCount > 0 && (
              <span className="resource-own-count resource-chip">当前文件 {ownCount} 项</span>
            )}
          </span>
        </button>
      </h3>
      <div
        id={`memory-fields-${id}`}
        hidden={!open}
        role="region"
        aria-labelledby={`memory-heading-${id}`}
      >
        {children}
      </div>
    </section>
  );
}
