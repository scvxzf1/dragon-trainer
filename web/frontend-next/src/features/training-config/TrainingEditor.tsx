import { useEffect, useState } from "react";
import { ArrowLeft, Search, X, Zap } from "lucide-react";
import { TrainingDisplayMenu } from "./TrainingDisplayMenu";
import { TrainingStageNav } from "./TrainingStageNav";
import { TrainingModelPicker } from "./TrainingExtras";
import { useTrainingStageNavigation } from "./useTrainingStageNavigation";
import type { TrainingEditorView } from "./useTrainingEditorView";
import type { useTrainingFieldNavigation } from "./useTrainingFieldNavigation";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import { TrainingStageFields } from "./TrainingResourceGroups";
import { GROUPS } from "./useTrainingWorkspace";
import { TrainingDistributedCard } from "./TrainingDistributedCard";
import { TrainingEditorScrollArea } from "./TrainingEditorScrollArea";
import { useTrainingInheritedDefaults } from "./useTrainingInheritedDefaults";
import { useTrainingBlockInventory } from "./useTrainingBlockInventory";
import { filterTrainingFields } from "./fieldCatalog";
import { isMemoryField, memoryFieldSearch, memoryGroups, type PresetUndo } from "./memoryOptimization";
import { TrainingMemoryOptimizationView } from "./TrainingMemoryOptimizationView";

export function TrainingEditor({
  state,
  groupProps,
  view = "groups",
  onViewChange,
  onOpenVramPlanner,
}: {
  state: ReturnType<typeof useTrainingWorkspace>;
  groupProps: ReturnType<typeof useTrainingFieldNavigation>["groupProps"];
  view?: TrainingEditorView;
  onViewChange?: (next: TrainingEditorView) => void;
  onOpenVramPlanner?: () => void;
}) {
  const [presetUndo, setPresetUndo] = useState<PresetUndo | null>(null);
  const [memoryJump, setMemoryJump] = useState<{ groupId: string; seq: number } | null>(null);
  useEffect(() => {
    if (view !== "memory") setMemoryJump(null);
  }, [view]);
  const {
    context,
    selectedFile,
    rawQuery,
    draft,
    baseline,
    setDraft,
    activeStage,
    setActiveStage,
    fieldSearch,
    setFieldSearch,
    fieldView,
    setFieldView,
    fields,
    ownKeys,
    preview,
    preflight,
    busy,
    visibleFields,
  } = state;
  const defaults = useTrainingInheritedDefaults(selectedFile, context.selectedPreset, fields);
  const selectStage = useTrainingStageNavigation(view, activeStage, setActiveStage);
  // Keep the shared model header query alive when its field is outside the current stage.
  const { inventory } = useTrainingBlockInventory(String(draft.model_family || "anima"), String(draft.pretrained_model_name_or_path || ""));

  const query = view === "memory" ? memoryFieldSearch(fieldSearch) : fieldSearch;
  const matched = query === fieldSearch ? visibleFields : filterTrainingFields(
    fields, draft, baseline, query, fieldView, selectedFile?.method || "lora",
  );
  const displayed = view === "memory" ? matched.filter(isMemoryField) : matched;
  const total = view === "memory" ? fields.filter(isMemoryField).length : fields.length;
  const showModelPicker = !context.error && !rawQuery.error;

  return (
    <div className="training-editor-column" data-editor-view={view}>
      <div className="training-editor-topbar" data-guide="training-stages">
        {view === "memory" ? (
          <nav className="training-stage-nav" aria-label="显存优化导航">
            <button
              type="button"
              className="training-memory-nav-return"
              onClick={() => onViewChange?.("groups")}
            >
              <ArrowLeft size={13} aria-hidden="true" />
              <span>返回常规配置</span>
            </button>
            <span className="training-memory-nav-divider" aria-hidden="true" />
            <button
              type="button"
              onClick={() => document.getElementById("memory-presets")?.scrollIntoView({ block: "start", behavior: "smooth" })}
            >
              组合方案
            </button>
            {memoryGroups(displayed)
              .filter((group) => group.tier === "core")
              .map(({ id, title }) => (
                <button
                  type="button"
                  key={id}
                  onClick={() => setMemoryJump((prev) => ({ groupId: id, seq: (prev?.seq ?? 0) + 1 }))}
                >
                  {title}
                </button>
              ))}
          </nav>
        ) : (
          <TrainingStageNav
            view={view}
            activeStage={activeStage}
            onSelect={selectStage}
            filtered={Boolean(fieldSearch || fieldView !== "applicable")}
            fields={visibleFields}
            extra={onViewChange ? (
              <button
                type="button"
                className="training-memory-entry-tab"
                aria-label="显存优化"
                title="集中调整底模量化、重算、块交换与组合方案"
                onClick={() => onViewChange("memory")}
              >
                <Zap size={13} aria-hidden="true" />
                <span>显存优化</span>
              </button>
            ) : undefined}
          />
        )}
        <div className="training-field-search">
          <div className="training-search-input-wrap">
            <Search size={14} aria-hidden="true" />
            <input
              aria-label="搜索参数"
              placeholder="搜索参数或键名…"
              value={fieldSearch}
              onChange={(e) => setFieldSearch(e.target.value)}
            />
            {fieldSearch && (
              <button
                type="button"
                className="training-search-clear"
                aria-label="清空参数搜索"
                title="清空搜索"
                onClick={() => setFieldSearch("")}
              >
                <X size={13} />
              </button>
            )}
          </div>
          <select
            aria-label="参数视图"
            value={fieldView}
            onChange={(e) => setFieldView(e.target.value)}
          >
            <option value="applicable">当前适用</option>
            <option value="changed">已修改</option>
            <option value="all">全部与审计</option>
          </select>
          <span className="training-field-counter">
            {displayed.length}/{total}
          </span>
          {onViewChange && <TrainingDisplayMenu view={view} onViewChange={onViewChange} />}
        </div>
      </div>

      <TrainingEditorScrollArea>
        {view === "memory" ? (
          <TrainingMemoryOptimizationView
            state={state}
            fields={displayed}
            defaults={defaults}
            inventory={inventory}
            jumpRequest={memoryJump}
            onOpenVramPlanner={onOpenVramPlanner}
            undo={presetUndo?.baseline === baseline && presetUndo.before.model_family === draft.model_family
              && presetUndo.before.pretrained_model_name_or_path === draft.pretrained_model_name_or_path ? presetUndo : null}
            onUndoChange={setPresetUndo}
          />
        ) : GROUPS.filter(([group]) => view === "stream" || group === activeStage).map(([group, title]) => (
          <section
            role={view === "stream" ? "region" : "tabpanel"}
            data-training-stage={group}
            hidden={view === "groups" && group !== activeStage}
            aria-labelledby={`training-tab-${group}`}
            tabIndex={0}
            className="training-edit-card"
            id={`training-stage-${group}`}
            key={group}
          >
            <header>
              <div>
                <p className="eyebrow">{String(group).toUpperCase()}</p>
                <h2>{title}</h2>
              </div>
              <span>
                {fields.filter((field) => field.group === group && ownKeys.has(field.key)).length} 当前文件
              </span>
            </header>
            {group === "resources" && !fieldSearch && <TrainingDistributedCard state={state} />}
            {!visibleFields.some((field) => field.group === group) && (
              <p role="status" className="training-stage-empty">当前分类没有符合筛选条件的配置项。</p>
            )}
            <TrainingStageFields
              onEditPrompts={() => state.beforeAction("prompts")}
              {...groupProps}
              stage={group}
              search={fieldSearch}
              view={fieldView}
              fields={visibleFields.filter((field) => field.group === group)}
              draft={draft}
              baseline={baseline}
              defaults={defaults}
              ownKeys={ownKeys}
              method={selectedFile?.method}
              disabled={!selectedFile || context.isPending || rawQuery.isPending || busy}
              groupToolbar={
                group === "input" && showModelPicker
                  ? (groupId) =>
                      groupId === "models" ? (
                        <div className="training-models-quickbar">
                          <TrainingModelPicker
                            disabled={busy || context.isPending}
                            onSelect={(item) => {
                              setDraft((current) => ({
                                ...current,
                                model_family: item.model_family,
                                pretrained_model_name_or_path: item.pretrained_model_name_or_path,
                                qwen3: item.qwen3,
                                vae: item.vae,
                              }));
                              preview.reset();
                              preflight.reset();
                            }}
                          />
                        </div>
                      ) : null
                  : undefined
              }
              onChange={(key, value) => {
                setDraft((current) => ({ ...current, [key]: value }));
                preview.reset();
                preflight.reset();
              }}
            />
          </section>
        ))}
      </TrainingEditorScrollArea>
    </div>
  );
}
