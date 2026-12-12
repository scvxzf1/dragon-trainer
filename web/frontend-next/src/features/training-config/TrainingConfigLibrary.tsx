import type {
  TrainingConfigFile,
  TrainingConfigGroup,
} from "../../api/trainingContext";
import { useCallback, useMemo, useState, type MouseEvent as ReactMouseEvent } from "react";
import {
  CheckSquare,
  LayoutGrid,
  MoreHorizontal,
  PanelLeft,
  PanelTop,
  Plus,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import { useQueryClient, useIsFetching } from "@tanstack/react-query";
import { trainingContextKeys } from "../../api/trainingContext";
import { TrainingLibraryActions } from "./TrainingLibraryActions";
import { TrainingLibraryGroup } from "./TrainingLibraryGroup";
import { TrainingLibraryDrag } from "./TrainingLibraryDrag";
import {
  TrainingLibraryContextMenu,
  type OpenContextMenuState,
} from "./TrainingLibraryContextMenu";
import { useTrainingLibraryLayout } from "./TrainingWorkspaceLayout";
import { useLibraryMultiSelect } from "../../components/useLibraryMultiSelect";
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
export const TRAINING_LIBRARY_GROUP_EXPANDED_KEY = "dragon-next:training-configs:group-expanded:v1";

function readDetailedManagement() {
  try { return localStorage.getItem(TRAINING_DETAILED_MANAGEMENT_KEY) === "true"; }
  catch { return false; }
}

function readGroupExpandedMap(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem(TRAINING_LIBRARY_GROUP_EXPANDED_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const next: Record<string, boolean> = {};
    for (const [key, value] of Object.entries(parsed)) {
      if (typeof value === "boolean") next[key] = value;
    }
    return next;
  } catch {
    return {};
  }
}

function writeGroupExpandedMap(map: Record<string, boolean>) {
  try {
    localStorage.setItem(TRAINING_LIBRARY_GROUP_EXPANDED_KEY, JSON.stringify(map));
  } catch {
    /* Storage may be unavailable. */
  }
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
  const [groupExpandedMap, setGroupExpandedMap] = useState<Record<string, boolean>>(readGroupExpandedMap);
  const handleToggleGroupExpanded = useCallback((groupId: string, nextOpen: boolean) => {
    setGroupExpandedMap((current) => {
      if (current[groupId] === nextOpen) return current;
      const next = { ...current, [groupId]: nextOpen };
      writeGroupExpandedMap(next);
      return next;
    });
  }, []);
  const [contextMenu, setContextMenu] = useState<OpenContextMenuState | null>(null);
  const [contextFeedback, setContextFeedback] = useState<{
    tone: "error" | "status";
    message: string;
  } | null>(null);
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

  const allFilePaths = useMemo(
    () => baseGroups.flatMap((group) => group.files.map((file) => file.path)),
    [baseGroups],
  );
  const visibleFilePaths = useMemo(
    () => visibleGroups.flatMap((group) => group.files.map((file) => file.path)),
    [visibleGroups],
  );

  const selection = useLibraryMultiSelect({
    allFilePaths,
    visibleFilePaths,
    selectedPath,
    menuOpen: Boolean(contextMenu),
    onSelect,
  });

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

  const handleItemContextMenu = useCallback(
    (file: TrainingConfigFile, event: ReactMouseEvent) => {
      const paths = selection.resolveContextTargets(file.path, event.shiftKey);
      setContextMenu({
        x: event.clientX,
        y: event.clientY,
        target: { kind: "file", paths, anchorPath: file.path },
      });
    },
    [selection],
  );

  const handleGroupContextMenu = useCallback(
    (group: TrainingConfigGroup, event: ReactMouseEvent) => {
      setContextMenu({
        x: event.clientX,
        y: event.clientY,
        target: { kind: "group", groupId: group.id },
      });
    },
    [],
  );

  const openSelectionMenuFromButton = (event: ReactMouseEvent<HTMLButtonElement>) => {
    if (!selection.multiSelectedPaths.length) return;
    const rect = event.currentTarget.getBoundingClientRect();
    setContextMenu({
      x: rect.left,
      y: rect.bottom + 4,
      target: {
        kind: "file",
        paths: selection.multiSelectedPaths,
        anchorPath: selection.multiSelectedPaths[0],
      },
    });
  };

  const contextTargetPaths = useMemo(
    () =>
      contextMenu?.target.kind === "file"
        ? new Set(contextMenu.target.paths)
        : undefined,
    [contextMenu],
  );
  const contextTargetGroupId =
    contextMenu?.target.kind === "group" ? contextMenu.target.groupId : null;

  return (
    <aside
      id="training-config-library"
      data-guide="training-library"
      hidden={!expanded}
      className="training-config-library"
      aria-label="训练配置库"
      data-expanded={expanded}
      data-detailed-management={detailedManagement}
      data-shift-selecting={selection.shiftPressed || undefined}
      data-multi-select={selection.isMultiSelectActive || undefined}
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
            onClick={() => {
              selection.clearSelection();
              setManualTab("mine");
            }}
          >
            <span>我的配置</span>
            <small>{mineCount}</small>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "templates"}
            onClick={() => {
              selection.clearSelection();
              setManualTab("templates");
            }}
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

      {selection.isMultiSelectActive && (
        <div className="training-library-selection-bar" role="status" aria-live="polite">
          <span className="training-library-selection-count">
            <CheckSquare size={12} aria-hidden="true" />
            已选 {selection.multiSelectedPaths.length} 项
          </span>
          <div className="training-library-selection-actions">
            <button
              type="button"
              aria-label="打开多选管理菜单"
              title="打开右键管理菜单"
              onClick={openSelectionMenuFromButton}
            >
              <MoreHorizontal size={12} aria-hidden="true" />
              管理
            </button>
            <button
              type="button"
              aria-label="全选当前配置"
              onClick={selection.selectAllVisible}
              disabled={selection.multiSelectedPaths.length >= visibleFilePaths.length}
            >
              全选
            </button>
            <button
              type="button"
              aria-label="取消多选"
              onClick={selection.clearSelection}
            >
              清空
            </button>
          </div>
        </div>
      )}

      {contextFeedback && (
        <p
          role={contextFeedback.tone === "error" ? "alert" : "status"}
          className={
            contextFeedback.tone === "error"
              ? "training-library-feedback form-error"
              : "training-library-feedback"
          }
        >
          <span>{contextFeedback.message}</span>
          <button
            type="button"
            className="training-library-feedback-close"
            aria-label="关闭提示"
            onClick={() => setContextFeedback(null)}
          >
            <X size={11} />
          </button>
        </p>
      )}

      <div className="training-library-groups">
        <TrainingLibraryDrag
          groups={libraryGroups}
          disabled={Boolean(disabled || dirty || searchText || activeTab === "templates" || selection.isMultiSelectActive)}
        >
          {(dragBusy) => (
            <>
              {visibleGroups.map((group) => (
                <TrainingLibraryGroup
                  key={group.id}
                  group={libraryGroups.find((entry) => entry.id === group.id) || group}
                  files={group.files}
                  selectedPath={selectedPath}
                  multiSelectedSet={selection.multiSelectedSet}
                  contextTargetPaths={contextTargetPaths}
                  contextTargetGroupId={contextTargetGroupId}
                  disabled={disabled || dragBusy}
                  dirty={dirty}
                  onSelect={onSelect}
                  onItemClick={selection.handleItemClick}
                  onItemContextMenu={handleItemContextMenu}
                  onGroupContextMenu={handleGroupContextMenu}
                  onCloneFile={onCloneFile}
                  groups={libraryGroups}
                  searchActive={Boolean(searchText)}
                  duplicateLabels={duplicateLabels}
                  expanded={groupExpandedMap[group.id]}
                  onToggleExpanded={(nextOpen) => handleToggleGroupExpanded(group.id, nextOpen)}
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

      <TrainingLibraryContextMenu
        menu={contextMenu}
        groups={baseGroups}
        selectedPath={selectedPath}
        disabled={Boolean(disabled)}
        dirty={Boolean(dirty)}
        searchActive={Boolean(searchText)}
        preset={preset}
        gpuIds={gpuIds}
        deviceSummary={deviceSummary}
        deviceIssue={deviceIssue}
        onClose={() => setContextMenu(null)}
        onRenamed={onSelect}
        onCloneFile={onCloneFile}
        onClearMultiSelect={selection.clearSelection}
        onFeedback={setContextFeedback}
      />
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
