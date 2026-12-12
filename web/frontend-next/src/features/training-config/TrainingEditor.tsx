import { useState } from "react";
import { Search, X } from "lucide-react";
import { TrainingDisplayMenu } from "./TrainingDisplayMenu";
import { TrainingStageNav } from "./TrainingStageNav";
import { TrainingModelPicker } from "./TrainingExtras";
import { useTrainingStageNavigation } from "./useTrainingStageNavigation";
import type { TrainingEditorView } from "./useTrainingEditorView";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import { TrainingStageFields } from "./TrainingResourceGroups";
import { GROUPS } from "./useTrainingWorkspace";
import { TrainingDistributedCard } from "./TrainingDistributedCard";
import { TrainingEditorScrollArea } from "./TrainingEditorScrollArea";
import { useTrainingInheritedDefaults } from "./useTrainingInheritedDefaults";
import { useTrainingBlockInventory } from "./useTrainingBlockInventory";

export function TrainingEditor({
  state,
  view = "groups",
  onViewChange,
}: {
  state: ReturnType<typeof useTrainingWorkspace>;
  view?: TrainingEditorView;
  onViewChange?: (next: TrainingEditorView) => void;
}) {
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
  const [expandedGroups, setExpandedGroups] = useState<Record<string, Record<string, boolean>>>({});
  const defaults = useTrainingInheritedDefaults(selectedFile, context.selectedPreset, fields);
  const selectStage = useTrainingStageNavigation(view, activeStage, setActiveStage);
  // Keep the shared model header query alive when its field is outside the current stage.
  useTrainingBlockInventory(String(draft.model_family || "anima"), String(draft.pretrained_model_name_or_path || ""));

  const showModelPicker = !context.error && !rawQuery.error;

  return (
    <div className="training-editor-column" data-editor-view={view}>
      <div className="training-editor-topbar" data-guide="training-stages">
        <TrainingStageNav
          view={view}
          activeStage={activeStage}
          onSelect={selectStage}
          filtered={Boolean(fieldSearch || fieldView !== "applicable")}
          fields={visibleFields}
        />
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
            {visibleFields.length}/{fields.length}
          </span>
          {onViewChange && <TrainingDisplayMenu view={view} onViewChange={onViewChange} />}
        </div>
      </div>

      <TrainingEditorScrollArea>
        {GROUPS.filter(([group]) => view === "stream" || group === activeStage).map(([group, title]) => (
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
              expandedGroups={expandedGroups}
              onExpandedGroupsChange={setExpandedGroups}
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
