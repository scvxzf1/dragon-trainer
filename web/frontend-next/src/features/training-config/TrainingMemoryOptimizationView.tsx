import { useMemo } from "react";
import { ChevronDown, ChevronRight, CornerDownRight } from "lucide-react";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import { linkedTrainingPatch, type TrainingDraft, type TrainingFieldSpec } from "./trainingForm";
import type { ModelBlockInventory } from "./useTrainingBlockInventory";
import { modelFamilyCapability, normalizeModelFamily } from "./domain/model-family.js";
import { fieldAvailability } from "./fieldCatalog";
import { partitionClusterFields } from "./fieldHierarchy";
import {
  memoryFieldSearch,
  memoryGroupDefaultOpen,
  memoryGroups,
  memoryGroupSummary,
  memoryPipelineNodes,
  memoryRelationHints,
  memoryWarningDetails,
  type MemoryGroupSpec,
  type MemoryWarningItem,
  type PresetUndo,
} from "./memoryOptimization";
import { useMemoryFieldNavigation, type MemoryJumpRequest } from "./useMemoryFieldNavigation";
import { MemoryPresetsBar } from "./TrainingMemoryPresetsBar";
import { TrainingFieldEditor } from "./TrainingFieldEditor";
import { TrainingDistributedCard } from "./TrainingDistributedCard";
import {
  MemoryCollapsibleGroup,
  MemoryGuideDrawer,
  MemoryOverviewDeck,
  MemoryRelationStrip,
  MemoryWarningsBanner,
} from "./TrainingMemorySections";
import "./TrainingResourceGroups.css";
import "./TrainingMemoryOptimizationView.css";

type Props = {
  state: ReturnType<typeof useTrainingWorkspace>;
  fields: TrainingFieldSpec[];
  defaults?: TrainingDraft;
  inventory?: ModelBlockInventory;
  jumpRequest?: MemoryJumpRequest | null;
  undo: PresetUndo | null;
  onUndoChange: (undo: PresetUndo | null) => void;
};

export function TrainingMemoryOptimizationView({
  state,
  fields,
  defaults,
  inventory,
  jumpRequest,
  undo,
  onUndoChange,
}: Props) {
  const { draft, baseline, selectedFile, busy, fieldSearch, fieldView } = state;
  const method = selectedFile?.method || "lora";
  const family = normalizeModelFamily(draft.model_family || "anima");
  const familyLabel = modelFamilyCapability(family)?.display_name || family;

  const navigation = useMemoryFieldNavigation(state, fields, jumpRequest);
  const { fieldLinks, groupByFieldKey } = navigation;

  const warnings = useMemo(() => memoryWarningDetails(draft), [draft]);
  const relationHints = useMemo(() => memoryRelationHints(draft), [draft]);
  const pipelineNodes = useMemo(() => memoryPipelineNodes(draft, warnings), [draft, warnings]);

  const displayedGroups = useMemo(() => memoryGroups(fields), [fields]);
  const warningCountByGroup = useMemo(() => {
    const counts = new Map<string, number>();
    for (const item of warnings) {
      const group = groupByFieldKey.get(item.key);
      if (group) counts.set(group.id, (counts.get(group.id) || 0) + 1);
    }
    return counts;
  }, [warnings, groupByFieldKey]);

  const applyDraft = (next: TrainingDraft, snapshot: PresetUndo | null) => {
    state.setDraft(next);
    state.preview.reset();
    state.preflight.reset();
    onUndoChange(snapshot);
  };

  const applyWarningFix = (item: MemoryWarningItem) => {
    if (!item.fix) return;
    const patch = linkedTrainingPatch(draft, item.fix.patch);
    applyDraft(
      { ...draft, ...patch },
      { label: `修正：${item.fix.label}`, baseline, before: draft, applied: patch },
    );
  };

  const coreGroups = displayedGroups.filter((group) => group.tier === "core");
  const extendedGroups = displayedGroups.filter((group) => group.tier === "extended");
  const extendedHasActivity = extendedGroups.some(
    (group) =>
      (warningCountByGroup.get(group.id) || 0) > 0 ||
      group.fields.some((field) => state.ownKeys.has(field.key)),
  );
  const extendedVisible = navigation.isGroupOpen("extended");
  const extendedFieldCount = extendedGroups.reduce((sum, group) => sum + group.fields.length, 0);
  const blockSummary = inventory
    ? `${inventory.block_count} 块 · 上限交换 ${inventory.max_swap}`
    : null;
  const disabled = !selectedFile || state.context.isPending || state.rawQuery.isPending || busy;
  const actionDisabled = state.restoreDefaultsBlocked || Boolean(state.capabilities.error);

  const renderGroup = (group: MemoryGroupSpec) => {
    const groupWarnings = warningCountByGroup.get(group.id) || 0;
    const defaultOpen = memoryGroupDefaultOpen(group.id) || groupWarnings > 0;
    const open = navigation.isGroupOpen(group.id, defaultOpen);
    const ownCount = group.fields.filter((field) => state.ownKeys.has(field.key)).length;
    const summary = memoryGroupSummary(group.id, draft);

    const partition = partitionClusterFields(group.fields, {
      draft,
      baseline,
      defaults,
      ownKeys: state.ownKeys,
      getAvailability: (key) => fieldAvailability(key, draft, method),
      flattenAll: navigation.flattenAll,
    });
    const promoteDrawer = partition.items.length === 0 && partition.drawerFields.length > 0;
    const mainFields = promoteDrawer ? partition.drawerFields : partition.items.map((item) => item.field);
    const childMap = new Map(
      partition.items.filter((item) => item.children.length > 0).map((item) => [item.field.key, item.children]),
    );
    const drawerFields = promoteDrawer ? [] : partition.drawerFields;
    const isDrawerOpen = Boolean(navigation.drawerOpen[group.id]);
    const DrawerIcon = isDrawerOpen ? ChevronDown : ChevronRight;

    const editorProps = {
      draft,
      baseline,
      defaults,
      ownKeys: state.ownKeys,
      disabled,
      method,
      fieldLinks,
      onChange: (key: string, value: string | number | boolean) => {
        state.setDraft((current) => ({ ...current, ...linkedTrainingPatch(current, { [key]: value }, baseline) }));
        state.preview.reset();
        state.preflight.reset();
      },
    };

    return (
      <MemoryCollapsibleGroup
        key={group.id}
        id={group.id}
        title={group.title}
        tagline={group.tagline}
        summary={summary}
        fieldCount={group.fields.length}
        ownCount={ownCount}
        warningCount={groupWarnings}
        open={open}
        onToggle={() => navigation.toggleGroup(group.id, open)}
      >
        <MemoryRelationStrip hints={relationHints[group.id]} fieldLinks={fieldLinks} />
        <TrainingFieldEditor
          {...editorProps}
          fields={mainFields}
          renderAfterField={(parentField) => {
            const children = childMap.get(parentField.key);
            if (!children?.length) return null;
            return (
              <div className="training-dependent-panel" data-parent-key={parentField.key}>
                <div className="training-dependent-heading">
                  <CornerDownRight size={13} aria-hidden="true" />
                  <span>{parentField.label} · 联动子参数</span>
                </div>
                <TrainingFieldEditor {...editorProps} fields={children} subgrid />
              </div>
            );
          }}
        />
        {drawerFields.length > 0 && (
          <div className="training-advanced-drawer" data-open={isDrawerOpen || undefined}>
            <button
              type="button"
              className="training-advanced-drawer-toggle"
              aria-expanded={isDrawerOpen}
              onClick={() => navigation.toggleDrawer(group.id)}
            >
              <DrawerIcon size={14} aria-hidden="true" />
              <span>按需与未激活子选项（{drawerFields.length} 项）</span>
              {partition.drawerOwnCount > 0 && (
                <span className="resource-own-count resource-chip">
                  当前文件 {partition.drawerOwnCount} 项
                </span>
              )}
            </button>
            {isDrawerOpen && (
              <div className="training-advanced-drawer-body">
                <TrainingFieldEditor {...editorProps} fields={drawerFields} subgrid />
              </div>
            )}
          </div>
        )}
      </MemoryCollapsibleGroup>
    );
  };

  return (
    <div className="training-memory-view">
      <MemoryOverviewDeck
        nodes={pipelineNodes}
        familyLabel={familyLabel}
        blockSummary={blockSummary}
        warningCount={warnings.length}
        activeGroupId={navigation.activeGroupId}
        onSelectNode={navigation.handleSelectNode}
      />

      <MemoryWarningsBanner
        warnings={warnings}
        disabled={actionDisabled}
        fieldLinks={fieldLinks}
        onApplyFix={applyWarningFix}
      />

      <MemoryPresetsBar
        state={state}
        maxSwap={inventory?.max_swap}
        undo={undo}
        onApplyDraft={applyDraft}
      />

      <MemoryGuideDrawer
        expanded={memoryFieldSearch(fieldSearch) === "base_compute" && fieldSearch !== "base_compute"}
      />

      {!fieldSearch && fieldView !== "changed" && <TrainingDistributedCard state={state} />}

      {!displayedGroups.length && (
        <p role="status" className="training-stage-empty">
          没有符合筛选条件的显存优化参数。
        </p>
      )}

      {coreGroups.length > 0 && (
        <div className="training-memory-tier" aria-label="核心显存调优分组">
          {coreGroups.map(renderGroup)}
        </div>
      )}

      {extendedGroups.length > 0 && (
        <section className="training-memory-extended" aria-label="扩展与工程选项">
          <button
            type="button"
            className="training-memory-extended-toggle"
            aria-expanded={extendedVisible}
            onClick={() => navigation.toggleGroup("extended", extendedVisible)}
          >
            {extendedVisible ? <ChevronDown size={15} aria-hidden="true" /> : <ChevronRight size={15} aria-hidden="true" />}
            <strong>扩展与工程调优</strong>
            <span className="training-memory-extended-meta">
              {extendedGroups.map((group) => group.title).join(" · ")}（共 {extendedFieldCount} 项）
            </span>
            {extendedHasActivity && !extendedVisible && (
              <span className="training-memory-extended-badge">含文件覆写或提醒</span>
            )}
          </button>
          {extendedVisible && (
            <div className="training-memory-tier training-memory-extended-body">
              {extendedGroups.map(renderGroup)}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
