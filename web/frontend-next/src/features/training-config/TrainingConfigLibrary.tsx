import type {
  TrainingConfigFile,
  TrainingConfigGroup,
} from "../../api/trainingContext";
import { useMemo, useState } from "react";
import { LayoutGrid, PanelLeft, PanelTop, Plus, RefreshCw, Search, X } from "lucide-react";
import { useQueryClient, useIsFetching } from "@tanstack/react-query";
import { trainingContextKeys } from "../../api/trainingContext";
import { TrainingLibraryActions } from "./TrainingLibraryActions";
import { TrainingLibraryGroup } from "./TrainingLibraryGroup";
import { TrainingLibraryDrag } from "./TrainingLibraryDrag";
import { useTrainingLibraryLayout } from "./TrainingWorkspaceLayout";
import "./TrainingLibrary.css";

type Props = {
  expanded: boolean;
  files: TrainingConfigFile[];
  selectedPath?: string;
  disabled?: boolean;
  onSelect: (path: string) => void;
  onCreate: () => void;
  onCloneFile?: (file: TrainingConfigFile) => void;
  libraryGroups?: TrainingConfigGroup[];
  dirty?: boolean;
  preset: string;
  gpuIds: string[];
  deviceSummary: string;
  deviceIssue: string;
};

type LibraryTab = "mine" | "templates";

export const TRAINING_DETAILED_MANAGEMENT_KEY = "dragon-next:training-configs:detailed-management:v1";

function readDetailedManagement() {
  try { return localStorage.getItem(TRAINING_DETAILED_MANAGEMENT_KEY) === "true"; }
  catch { return false; }
}

export function isOfficialTemplateGroup(group: TrainingConfigGroup): boolean {
  return Boolean(
    group.locked ||
    group.readonly ||
    group.system ||
    group.id === "gui_methods" ||
    group.id === "methods",
  );
}

export function TrainingConfigLibrary({
  expanded,
  files,
  selectedPath,
  disabled,
  onSelect,
  onCreate,
  onCloneFile,
  libraryGroups = [],
  dirty,
  preset,
  gpuIds,
  deviceSummary,
  deviceIssue,
}: Props) {
  const [query, setQuery] = useState("");
  const [manualTab, setManualTab] = useState<LibraryTab | null>(null);
  const [detailedManagement, setDetailedManagement] = useState(readDetailedManagement);
  const layout = useTrainingLibraryLayout();
  const queryClient = useQueryClient();
  const refreshing = useIsFetching({ queryKey: trainingContextKeys.files() }) > 0;

  const baseGroups = useMemo<TrainingConfigGroup[]>(
    () =>
      libraryGroups.length
        ? libraryGroups
        : groupFiles(files).map(([label, entries]) => ({
            id: label,
            label,
            files: entries,
            readonly: true,
          })),
    [files, libraryGroups],
  );

  const mineCount = useMemo(
    () => baseGroups.filter((group) => !isOfficialTemplateGroup(group)).reduce((sum, group) => sum + group.files.length, 0),
    [baseGroups],
  );
  const templateCount = useMemo(
    () => baseGroups.filter((group) => isOfficialTemplateGroup(group)).reduce((sum, group) => sum + group.files.length, 0),
    [baseGroups],
  );

  const selectedInTemplates = useMemo(
    () =>
      Boolean(
        selectedPath &&
        baseGroups.some(
          (group) =>
            isOfficialTemplateGroup(group) &&
            group.files.some((file) => file.path === selectedPath),
        ),
      ),
    [baseGroups, selectedPath],
  );

  const hasBothBuckets = mineCount > 0 && templateCount > 0;
  const activeTab: LibraryTab = !hasBothBuckets
    ? (mineCount > 0 ? "mine" : "templates")
    : (manualTab ?? (selectedInTemplates ? "templates" : "mine"));
  const searchText = query.trim().toLowerCase();

  const visibleGroups = useMemo(() => {
    const scoped = searchText
      ? baseGroups
      : baseGroups.filter((group) =>
          !hasBothBuckets
            ? true
            : activeTab === "templates"
              ? isOfficialTemplateGroup(group)
              : !isOfficialTemplateGroup(group),
        );
    return scoped
      .map((group) => ({
        ...group,
        files: group.files.filter((file) => {
          if (!searchText) return true;
          return (
            group.label.toLowerCase().includes(searchText) ||
            `${file.label || ""} ${file.filename || ""} ${file.path}`.toLowerCase().includes(searchText)
          );
        }),
      }))
      .filter(
        (group) =>
          !searchText ||
          group.files.length > 0 ||
          group.label.toLowerCase().includes(searchText),
      );
  }, [baseGroups, searchText, hasBothBuckets, activeTab]);

  const duplicateLabels = useMemo(() => {
    const counts = new Map<string, number>();
    for (const group of baseGroups) {
      for (const file of group.files) {
        const label = file.label || file.filename || file.path.split("/").pop() || file.path;
        counts.set(label, (counts.get(label) || 0) + 1);
      }
    }
    return new Set(
      [...counts.entries()].filter(([, count]) => count > 1).map(([label]) => label),
    );
  }, [baseGroups]);

  return (
    <aside
      id="training-config-library"
      hidden={!expanded}
      className="training-config-library"
      aria-label="训练配置库"
      data-expanded={expanded}
      data-detailed-management={detailedManagement}
    >
      <header className="training-library-header">
        <h2>配置库</h2>
        <div className="training-library-head-tools">
          {layout && (
            <div className="training-library-layout-switch" role="group" aria-label="配置库位置">
              {([
                ["auto", LayoutGrid, "自动排列"],
                ["side", PanelLeft, "侧边排列"],
                ["top", PanelTop, "顶部排列"],
              ] as const).map(([mode, Icon, label]) => (
                <button
                  key={mode}
                  type="button"
                  className="icon-button"
                  aria-label={label}
                  title={label}
                  aria-pressed={layout.mode === mode}
                  onClick={() => layout.setMode(mode)}
                >
                  <Icon size={13} />
                </button>
              ))}
            </div>
          )}
          <button
            type="button"
            className="icon-button"
            aria-label="新建配置"
            title="新建配置"
            onClick={onCreate}
            disabled={disabled}
          >
            <Plus size={14} />
          </button>
          <button
            type="button"
            className="icon-button"
            title="刷新配置库"
            aria-label="刷新配置库"
            disabled={disabled || refreshing}
            onClick={() => queryClient.invalidateQueries({ queryKey: trainingContextKeys.files() })}
          >
            <RefreshCw size={13} />
          </button>
        </div>
      </header>

      {hasBothBuckets && (
        <div className="training-library-tabs" role="tablist" aria-label="配置库分类">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "mine"}
            onClick={() => setManualTab("mine")}
          >
            <span>我的配置</span>
            <small>{mineCount}</small>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "templates"}
            onClick={() => setManualTab("templates")}
          >
            <span>官方模板</span>
            <small>{templateCount}</small>
          </button>
        </div>
      )}

      <div className="training-library-search-row">
        <div className="training-library-search-box">
          <Search size={13} aria-hidden="true" />
          <input
            aria-label="搜索配置"
            placeholder="搜索配置名称…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
          {query && (
            <button
              type="button"
              className="training-search-clear"
              aria-label="清空配置搜索"
              onClick={() => setQuery("")}
            >
              <X size={13} />
            </button>
          )}
        </div>
      </div>

      {activeTab === "mine" && (
        <TrainingLibraryActions
          groups={libraryGroups}
          file={files.find((file) => file.path === selectedPath)}
          disabled={Boolean(disabled || dirty)}
          onRenamed={onSelect}
          detailedManagement={detailedManagement}
          onDetailedManagementChange={(enabled) => {
            setDetailedManagement(enabled);
            try { localStorage.setItem(TRAINING_DETAILED_MANAGEMENT_KEY, String(enabled)); }
            catch { /* Keep the setting for this session. */ }
          }}
        />
      )}

      <div className="training-library-groups">
        <TrainingLibraryDrag
          groups={libraryGroups}
          disabled={Boolean(disabled || dirty || searchText || activeTab === "templates")}
        >
          {(dragBusy) => (
            <>
              {visibleGroups.map((group) => (
                <TrainingLibraryGroup
                  key={group.id}
                  group={libraryGroups.find((entry) => entry.id === group.id) || group}
                  files={group.files}
                  selectedPath={selectedPath}
                  disabled={disabled || dragBusy}
                  dirty={dirty}
                  onSelect={onSelect}
                  onCloneFile={onCloneFile}
                  groups={libraryGroups}
                  searchActive={Boolean(searchText)}
                  duplicateLabels={duplicateLabels}
                  defaultExpanded={hasBothBuckets && activeTab === "templates" ? true : undefined}
                  detailedManagement={detailedManagement && activeTab === "mine"}
                  preset={preset}
                  gpuIds={gpuIds}
                  deviceSummary={deviceSummary}
                  deviceIssue={deviceIssue}
                />
              ))}
              {!visibleGroups.length ? (
                <p className="training-library-empty">
                  {searchText ? "没有匹配的配置" : "当前分类暂无配置"}
                </p>
              ) : null}
            </>
          )}
        </TrainingLibraryDrag>
      </div>
    </aside>
  );
}

function groupFiles(files: TrainingConfigFile[]) {
  const grouped = new Map<string, TrainingConfigFile[]>();
  files.forEach((file) => {
    const group = file.methods_subdir || "配置";
    grouped.set(group, [...(grouped.get(group) || []), file]);
  });
  return [...grouped.entries()];
}
