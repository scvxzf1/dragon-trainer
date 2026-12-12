import { createPortal } from "react-dom";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import {
  useIsMutating,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useState } from "react";
import { CornerDownRight, FolderPlus, Pencil, Trash2 } from "lucide-react";
import {
  batchUpdateHistoryTasks,
  fetchHistoryCollections,
  historyKeys,
  saveHistoryCollections,
  type HistoryTaskSummary,
} from "./api";
import {
  HistoryCollectionDialog,
  type CollectionDialogState,
} from "./HistoryCollectionDialog";
import {
  buildCollectionTree,
  DIRECT_COLLECTION_PREFIX,
  parseCollectionFilter,
  remapCollectionPath,
  splitCollectionPath,
  updateCollectionSettingsForMutation,
} from "./historyCollectionHierarchy";

type ConfirmationState = {
  level: "parent" | "child";
  target: string;
  next: string | null;
};

export function HistoryCollections({
  tasks,
  current,
  onSelect,
  complete,
  hasMore,
  loadingMore,
  onLoadMore,
}: {
  tasks: HistoryTaskSummary[];
  current: string;
  onSelect: (value: string) => void;
  complete: boolean;
  hasMore?: boolean;
  loadingMore?: boolean;
  onLoadMore?: () => void;
}) {
  const [dialog, setDialog] = useState<CollectionDialogState | null>(null);
  const [confirmation, setConfirmation] = useState<ConfirmationState | null>(null);
  const qc = useQueryClient();
  const query = useQuery({
    queryKey: historyKeys.collections,
    queryFn: ({ signal }) => fetchHistoryCollections(signal),
  });
  const settings = query.data || { collection_order: [], config_group_order: {} };
  const names = [
    ...new Set([
      ...settings.collection_order,
      ...tasks.map((task) => task.group || "").filter(Boolean),
    ]),
  ];
  const tree = buildCollectionTree(names, tasks);
  const parentNames = tree.map((node) => node.name);
  const parsed = parseCollectionFilter(current);
  const activeParentNode = parsed.parent
    ? tree.find((node) => node.name === parsed.parent)
    : undefined;
  const activeParentValue =
    parsed.mode === "all"
      ? "all"
      : parsed.mode === "uncategorized"
        ? ""
        : parsed.parent;

  const mutation = useMutation({
    mutationKey: historyKeys.collections,
    mutationFn: (operation: () => Promise<unknown>) => operation(),
    retry: false,
    onSettled: async () => {
      await qc.invalidateQueries({ queryKey: historyKeys.collections });
      await qc.invalidateQueries({ queryKey: historyKeys.list });
    },
  });
  const pending = useIsMutating({ mutationKey: ["training-history"] }) > 0;
  const busy = query.isPending || Boolean(query.error) || pending;

  function applyMutation(level: "parent" | "child", target: string, next: string | null) {
    if (!complete || busy) return;
    const groupedIds = new Map<string, string[]>();
    for (const task of tasks) {
      if (!task.id || !task.group) continue;
      const remapped = remapCollectionPath(task.group, target, next, level);
      if (remapped === null || remapped === task.group) continue;
      const ids = groupedIds.get(remapped) ?? [];
      ids.push(task.id);
      groupedIds.set(remapped, ids);
    }
    const updated = updateCollectionSettingsForMutation(
      settings.collection_order,
      settings.config_group_order,
      target,
      next,
      level,
    );
    mutation.mutate(async () => {
      for (const [group, task_ids] of groupedIds) {
        if (task_ids.length) {
          await batchUpdateHistoryTasks({ action: "set_group", group, task_ids });
        }
      }
      await saveHistoryCollections(updated);
      if (next) onSelect(next);
      else if (level === "child") onSelect(splitCollectionPath(target).parent || "all");
      else onSelect("all");
    });
  }

  const customParentSelected = Boolean(activeParentNode);
  const customChildSelected =
    parsed.mode === "child" &&
    Boolean(activeParentNode?.children.some((item) => item.fullPath === current));
  const uncategorizedCount = tasks.filter((task) => !task.group).length;
  const showDirectOption =
    Boolean(activeParentNode) &&
    activeParentNode!.children.length > 0 &&
    activeParentNode!.directCount > 0;

  return (
    <aside className="object-library history-collections-compact" aria-label="任务集合">
      <div className="history-collection-bar">
        <select
          aria-label="任务集合"
          value={activeParentValue}
          onChange={(event) => onSelect(event.target.value)}
        >
          <option value="all">全部集合 ({tasks.length})</option>
          <option value="">未分类 ({uncategorizedCount})</option>
          {tree.map((node) => (
            <option key={node.name} value={node.name}>
              {node.name} ({node.totalCount})
            </option>
          ))}
          {parsed.parent && !activeParentNode && (
            <option value={parsed.parent}>{parsed.parent} (0)</option>
          )}
        </select>
        <div className="history-collection-actions">
          <button
            type="button"
            disabled={busy}
            title="新建集合"
            aria-label="新建集合"
            onClick={() =>
              setDialog({ kind: "new", level: "parent", parent: parsed.parent })
            }
          >
            <FolderPlus size={15} />
          </button>
          {customParentSelected && (
            <>
              <button
                type="button"
                disabled={busy || !complete}
                title={complete ? "重命名集合" : "加载完整列表后可重命名集合"}
                aria-label="重命名集合"
                onClick={() =>
                  setDialog({ kind: "rename", level: "parent", target: parsed.parent })
                }
              >
                <Pencil size={15} />
              </button>
              <button
                type="button"
                disabled={busy || !complete}
                title={complete ? "移除集合" : "加载完整列表后可移除集合"}
                aria-label="移除集合"
                onClick={() =>
                  setConfirmation({ level: "parent", target: parsed.parent, next: null })
                }
              >
                <Trash2 size={15} />
              </button>
            </>
          )}
        </div>
      </div>

      {customParentSelected && activeParentNode && (
        <div className="history-subcollection-bar">
          <CornerDownRight
            size={13}
            className="history-subcollection-icon"
            aria-hidden="true"
          />
          <select
            aria-label="二级子集合"
            value={current}
            onChange={(event) => onSelect(event.target.value)}
          >
            <option value={activeParentNode.name}>
              {activeParentNode.children.length
                ? `全部二级 (${activeParentNode.totalCount})`
                : `直属 (${activeParentNode.directCount})`}
            </option>
            {showDirectOption && (
              <option value={`${DIRECT_COLLECTION_PREFIX}${activeParentNode.name}`}>
                仅直属 ({activeParentNode.directCount})
              </option>
            )}
            {activeParentNode.children.map((child) => (
              <option key={child.fullPath} value={child.fullPath}>
                {child.name} ({child.count})
              </option>
            ))}
            {parsed.mode === "child" && !customChildSelected && (
              <option value={current}>{parsed.child} (0)</option>
            )}
          </select>
          <div className="history-collection-actions">
            <button
              type="button"
              disabled={busy}
              title="新建二级子集合"
              aria-label="新建二级子集合"
              onClick={() =>
                setDialog({ kind: "new", level: "child", parent: activeParentNode.name })
              }
            >
              <FolderPlus size={14} />
            </button>
            {customChildSelected && (
              <>
                <button
                  type="button"
                  disabled={busy || !complete}
                  title={complete ? "重命名二级子集合" : "加载完整列表后可重命名子集合"}
                  aria-label="重命名二级子集合"
                  onClick={() =>
                    setDialog({ kind: "rename", level: "child", target: current })
                  }
                >
                  <Pencil size={14} />
                </button>
                <button
                  type="button"
                  disabled={busy || !complete}
                  title={complete ? "移除二级子集合（记录退回所属一级）" : "加载完整列表后可移除子集合"}
                  aria-label="移除二级子集合"
                  onClick={() =>
                    setConfirmation({ level: "child", target: current, next: null })
                  }
                >
                  <Trash2 size={14} />
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {!complete && (
        <p className="muted history-collection-hint">
          <span>{hasMore ? "部分记录未加载，加载后可改名/移除" : "搜索模式下不可改名/移除"}</span>
          {hasMore && (
            <button
              type="button"
              className="history-collection-load-more"
              disabled={loadingMore || busy}
              onClick={onLoadMore}
            >
              继续加载
            </button>
          )}
        </p>
      )}
      {(query.error || mutation.error) && (
        <p role="alert" className="form-error">
          {(query.error || mutation.error)?.message}
        </p>
      )}

      {confirmation &&
        createPortal(
          <InlineConfirmDialog
            title={
              confirmation.next
                ? confirmation.level === "child"
                  ? "重命名二级子集合"
                  : "重命名集合"
                : confirmation.level === "child"
                  ? "移除二级子集合"
                  : "移除集合"
            }
            message={
              confirmation.next
                ? `将“${confirmation.target}”重命名为“${confirmation.next}”？${
                    confirmation.level === "parent" ? "其下所有二级子集合及" : ""
                  }同配置关联的历史记录会一起调整，文件和产物保留。`
                : confirmation.level === "child"
                  ? `移除二级子集合“${confirmation.target}”，其中的记录退回所属一级集合“${splitCollectionPath(confirmation.target).parent}”？同配置关联的历史记录会一起调整，文件和产物保留。`
                  : `移除集合“${confirmation.target}”，其本身及下属子集合中的记录将转入未分类？同配置关联的历史记录会一起调整，文件和产物保留。`
            }
            danger={!confirmation.next}
            confirmDisabled={busy || !complete}
            onCancel={() => setConfirmation(null)}
            onConfirm={() => {
              applyMutation(confirmation.level, confirmation.target, confirmation.next);
              setConfirmation(null);
            }}
          />,
          document.body,
        )}

      {dialog &&
        createPortal(
          <HistoryCollectionDialog
            dialog={dialog}
            parents={parentNames}
            existingNames={names}
            busy={mutation.isPending}
            onClose={() => !mutation.isPending && setDialog(null)}
            onCreate={(fullPath) => {
              mutation.mutate(async () => {
                await saveHistoryCollections({
                  ...settings,
                  collection_order: [...new Set([...names, fullPath])],
                });
                onSelect(fullPath);
              });
              setDialog(null);
            }}
            onRename={(level, target, nextTarget) => {
              setConfirmation({ level, target, next: nextTarget });
              setDialog(null);
            }}
          />,
          document.body,
        )}
    </aside>
  );
}
