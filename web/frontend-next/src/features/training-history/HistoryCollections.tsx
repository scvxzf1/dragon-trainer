import { createPortal } from "react-dom";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import {
  useIsMutating,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useRef, useState } from "react";
import { CommandDialog } from "../../components/CommandDialog";
import { FolderPlus, Pencil, Trash2 } from "lucide-react";
import {
  batchUpdateHistoryTasks,
  fetchHistoryCollections,
  historyKeys,
  saveHistoryCollections,
  type HistoryTaskSummary,
} from "./api";

export function HistoryCollections({
  tasks,
  current,
  onSelect,
  complete, hasMore, loadingMore, onLoadMore,
}: {
  tasks: HistoryTaskSummary[];
  current: string;
  onSelect: (value: string) => void;
  complete: boolean; hasMore?: boolean; loadingMore?: boolean; onLoadMore?: () => void;
}) {
  const [dialog, setDialog] = useState<"new" | { rename: string } | null>(null);
  const [confirmation, setConfirmation] = useState<{ name: string; next: string | null } | null>(null);
  const [draftName, setDraftName] = useState("");
  const nameInputRef = useRef<HTMLInputElement>(null);
  const qc = useQueryClient();
  const query = useQuery({
    queryKey: historyKeys.collections,
    queryFn: ({ signal }) => fetchHistoryCollections(signal),
  });
  const settings = query.data || {
    collection_order: [],
    config_group_order: {},
  };
  const names = [
    ...new Set([
      ...settings.collection_order,
      ...tasks.map((task) => task.group || "").filter(Boolean),
    ]),
  ];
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
  function change(name: string, next: string | null) {
    if (!complete || busy) return;
    if (!names.includes(name) || (next && (next.length > 48 || names.includes(next)))) return;
    const ids = tasks.flatMap(task => task.group === name && task.id ? [task.id] : []);
    mutation.mutate(async () => {
      if (ids.length)
        await batchUpdateHistoryTasks({
          action: "set_group",
          group: next || "",
          task_ids: ids,
        });
      const order = settings.collection_order.filter((entry) => entry !== name);
      const configOrder = { ...settings.config_group_order };
      const previous = configOrder[name];
      delete configOrder[name];
      if (next) {
        order.push(next);
        if (previous) configOrder[next] = previous;
      }
      await saveHistoryCollections({
        collection_order: [...new Set(order)],
        config_group_order: configOrder,
      });
      onSelect(next || "all");
    });
  }
  function submitName() {
    const next = draftName.trim();
    if (!next || next.length > 48 || names.includes(next)) return;
    if (dialog === "new")
      mutation.mutate(() =>
        saveHistoryCollections({
          ...settings,
          collection_order: [...new Set([...names, next])],
        }),
      );
    else if (dialog?.rename) setConfirmation({ name: dialog.rename, next });
    setDialog(null);
    setDraftName("");
  }
  const customSelected = Boolean(current && current !== "all" && names.includes(current));
  const uncategorizedCount = tasks.filter((task) => !task.group).length;
  return (
    <aside className="object-library history-collections-compact" aria-label="任务集合">
      <div className="history-collection-bar">
        <select
          aria-label="任务集合"
          value={current}
          onChange={(event) => onSelect(event.target.value)}
        >
          <option value="all">全部集合 ({tasks.length})</option>
          <option value="">未分类 ({uncategorizedCount})</option>
          {names.map((name) => (
            <option key={name} value={name}>
              {name} ({tasks.filter((task) => task.group === name).length})
            </option>
          ))}
          {current && current !== "all" && !names.includes(current) && (
            <option value={current}>{current} (0)</option>
          )}
        </select>
        <div className="history-collection-actions">
          <button
            type="button"
            disabled={busy}
            title="新建集合"
            aria-label="新建集合"
            onClick={() => {
              setDraftName("");
              setDialog("new");
            }}
          >
            <FolderPlus size={15} />
          </button>
          {customSelected && (
            <>
              <button
                type="button"
                disabled={busy || !complete}
                title={complete ? "重命名集合" : "加载完整列表后可重命名集合"}
                aria-label="重命名集合"
                onClick={() => {
                  setDraftName(current);
                  setDialog({ rename: current });
                }}
              >
                <Pencil size={15} />
              </button>
              <button
                type="button"
                disabled={busy || !complete}
                title={complete ? "移除集合" : "加载完整列表后可移除集合"}
                aria-label="移除集合"
                onClick={() => {
                  setConfirmation({ name: current, next: null });
                }}
              >
                <Trash2 size={15} />
              </button>
            </>
          )}
        </div>
      </div>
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
      {confirmation && createPortal(<InlineConfirmDialog title={confirmation.next ? "重命名集合" : "移除集合"}
        message={`${confirmation.next ? `将“${confirmation.name}”重命名为“${confirmation.next}”` : `移除集合“${confirmation.name}”，其中的记录转入未分类`}？同配置关联的历史记录会一起调整，文件和产物保留。`}
        danger={!confirmation.next} confirmDisabled={busy || !complete} onCancel={() => setConfirmation(null)}
        onConfirm={() => { change(confirmation.name, confirmation.next); setConfirmation(null); }} />, document.body)}
      {dialog && createPortal(
        <CommandDialog
          title={dialog === "new" ? "新建集合" : "重命名集合"}
          onClose={() => !mutation.isPending && setDialog(null)}
          busy={mutation.isPending}
          initialFocusRef={nameInputRef}
        >
          <form
            className="command-form"
            onSubmit={(event) => {
              event.preventDefault();
              submitName();
            }}
          >
            <label>
              集合名称
              <input
                ref={nameInputRef}
                value={draftName}
                maxLength={48}
                onChange={(event) => setDraftName(event.target.value)}
              />
            </label>
            {draftName.trim() && names.includes(draftName.trim()) && (
              <p className="form-error" role="alert">
                集合名称不能重复。
              </p>
            )}
            <div className="toolbar">
              <button
                type="button"
                onClick={() => setDialog(null)}
                disabled={mutation.isPending}
              >
                取消
              </button>
              <button
                type="submit"
                className="primary"
                disabled={
                  !draftName.trim() ||
                  names.includes(draftName.trim()) ||
                  mutation.isPending
                }
              >
                保存
              </button>
            </div>
          </form>
        </CommandDialog>, document.body
      )}
    </aside>
  );
}
