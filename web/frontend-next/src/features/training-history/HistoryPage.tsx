import { patchHistoryListCache } from "./historyCache";
import { ContextMenu } from "../../components/ContextMenu";
import { buildConfigGroupMenuItems, type GroupHandler } from "./buildConfigGroupMenuItems";
import { buildConfigGroupSummaries, mergeConfigGroupSummaries } from "./historyConfigGroupStats";
import { HistoryGroupFocusBar, matchesGroupView, type GroupView } from "./HistoryGroupFocusBar";
import { createPortal } from "react-dom";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import { HistoryMoveCollectionDialog } from "./HistoryMoveCollectionDialog";
import { SplitPaneResizer, useSplitPaneWidth } from "../../components/SplitPaneResizer";
import {
  formatConfigGroupFilterValue,
  formatHistoryConfigDisplay,
  formatHistoryDayGroup,
  historyArchivedFilterLabel,
  historyStateFilterLabel,
} from "./historyDisplay";
import {
  useIsMutating,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Layers, List, PanelLeftClose, PanelLeftOpen } from "lucide-react";
import {
  batchUpdateHistoryTasks,
  fetchHistoryTasks,
  fetchHistoryCollections,
  historyKeys,
  type HistoryTaskSummary,
} from "./api";
import { HistoryCollections } from "./HistoryCollections";
import { HistoryConfigGroups } from "./HistoryConfigGroups";
import { HistoryComparison } from "./HistoryComparison";
import { RuntimeDeleteDialog } from "./RuntimeDeleteDialog";
import {
  historyCollectionNames,
  historyConfigKey,
  historyStacks,
  historyTaskTimestampMs,
  orderedHistoryTasks,
  sortHistoryTasksByTime,
} from "./historyOrder";
import {
  formatCollectionFilterLabel,
  matchesCollectionFilter,
  parseCollectionFilter,
  splitCollectionPath,
} from "./historyCollectionHierarchy";
import { HistoryDrag } from "./HistoryDrag";
import { HistoryTaskCard } from "./HistoryTaskCard";
import { HistoryTaskStack } from "./HistoryTaskStack";
import { readStackPages, useHistoryAnchor, useHistorySelected } from "./historyNavigation";
import { historyPageSizes, renderedHistoryIds } from "./historySelectionScope";
import { historyReturnSearch, useHistoryRestore } from "./useHistoryRestore";
import "./HistoryPage.css";
import "./HistoryWorkspaceLayout.css";

const HISTORY_REFRESH_INTERVAL_MS = 15_000;
const HISTORY_SIDEBAR_OPEN_KEY = "dragon-next.history-sidebar-open";
const ACTIVE_HISTORY_STATES = new Set([
  "queued",
  "starting",
  "running",
  "training",
  "compiling",
  "caching",
  "saving",
]);

function filterTasks(
  tasks: HistoryTaskSummary[],
  state: string,
  archived: string,
  advanced: Record<string, string>,
) {
  return tasks.filter((task) => {
    if (state !== "all" && task.state !== state) return false;
    if (archived === "active" && task.archived) return false;
    if (archived === "archived" && !task.archived) return false;
    if (advanced.base && task.model_family !== advanced.base) return false;
    if (advanced.variant && (task.training_variant || task.variant) !== advanced.variant) return false;
    if (advanced.source && (task.history_source_config_file || "") !== advanced.source) return false;
    if (advanced.precision && (task.precision_preference || "") !== advanced.precision) return false;
    if (advanced.preprocess_precision && (task.preprocess_precision || "") !== advanced.preprocess_precision) return false;
    if (advanced.swap && (task.block_swap_precision || "") !== advanced.swap) return false;
    if (advanced.compute && (task.base_compute || "") !== advanced.compute) return false;
    return true;
  });
}

export function HistoryPage() {
  const workspaceRef = useRef<HTMLDivElement>(null);
  const sidebarWidth = useSplitPaneWidth(workspaceRef, {
    storageKey: "dragon-next.history-sidebar-percent", cssVar: "--history-sidebar-size", min: 16, max: 44,
  });
  type Action = "archive" | "unarchive" | "delete" | "set_group";
  const [command, setCommand] = useState<{ scope: string; ids: string[]; action: Action; groupMessage?: string } | null>(null);
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const search = params.get("q") || "";
  const state = params.get("state") || "all";
  const archived = params.get("archived") || "active";
  const collection = params.get("collection") ?? "all";
  const configGroup = params.get("config") || "";
  const [groupView, setGroupView] = useState<GroupView>("all");
  const [multiConfigGroups, setMultiConfigGroups] = useState<string[]>([]);
  const [groupMenu, setGroupMenu] = useState<{ keys: string[]; x: number; y: number } | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(HISTORY_SIDEBAR_OPEN_KEY) !== "false";
    } catch {
      return true;
    }
  });
  function toggleSidebar() {
    setSidebarOpen((current) => {
      const next = !current;
      try {
        window.localStorage.setItem(HISTORY_SIDEBAR_OPEN_KEY, String(next));
      } catch {
        /* Keep toggle usable when storage is unavailable. */
      }
      return next;
    });
  }
  useEffect(() => { setMultiConfigGroups([]); }, [configGroup, collection]);
  const advanced = {
    base: params.get("base") || "",
    variant: params.get("variant") || "",
    source: params.get("source") || "",
    precision: params.get("precision") || "",
    preprocess_precision: params.get("preprocess_precision") || "",
    swap: params.get("swap") || "",
    compute: params.get("compute") || "",
  };
  const stacked = params.get("layout") !== "list";
  const busy = useIsMutating({ mutationKey: ["training-history"] }) > 0;
  const [comparison, setComparison] = useState<string[]>([]);
  const [runtimeDeleteIds, setRuntimeDeleteIds] = useState<string[]>([]);
  const [runtimeDeleteScope, setRuntimeDeleteScope] = useState("");
  const refreshPaused = Boolean(command || runtimeDeleteIds.length);
  const [documentVisible, setDocumentVisible] = useState(
    () => document.visibilityState === "visible",
  );
  const collections = useQuery({
    queryKey: historyKeys.collections,
    queryFn: ({ signal }) => fetchHistoryCollections(signal),
  });
  const page = Math.max(0, Number(params.get("page")) || 0);
  const limit = Math.max(200, Math.min(100000, Math.floor(Number(params.get("limit")) || 200)));
  const commandLock = useRef(false);
  const verificationDepth = useRef(0);
  const verificationRun = useRef(0);
  const verificationPending = useRef(false);
  const [verifyingSelection, setVerifyingSelection] = useState(false);
  const queryScope = `${limit}\u0000${search}`;
  const historyQueryKey = useMemo(
    () => [...historyKeys.list, limit, search] as const,
    [limit, search],
  );
  const queryScopeRef = useRef(queryScope);
  const previousScope = useRef(queryScope);
  queryScopeRef.current = queryScope;
  useEffect(() => {
    if (previousScope.current === queryScope) return;
    previousScope.current = queryScope;
    verificationRun.current += 1;
    verificationPending.current = false;
    verificationDepth.current = 0;
    setVerifyingSelection(false);
  }, [queryScope]);
  useEffect(() => {
    const updateVisibility = () => setDocumentVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", updateVisibility);
    return () => document.removeEventListener("visibilitychange", updateVisibility);
  }, []);
  function filter(key: string, value: string | null) {
    setMultiConfigGroups([]);
    setGroupMenu(null);
    verificationRun.current += 1;
    verificationPending.current = false;
    verificationDepth.current = 0;
    setVerifyingSelection(false);
    setRuntimeDeleteScope("");
    setSelected([]);
    setParams(
      (current) => {
        if (value === null) current.delete(key);
        else current.set(key, value);
        if (key === "collection") current.delete("config");
        current.delete("page");
        current.delete("depth");
        current.delete("anchor");
        return current;
      },
      { replace: true },
    );
  }
  const [notice, setNotice] = useState("");

  const query = useInfiniteQuery({
    queryKey: historyQueryKey,
    queryFn: ({ signal, pageParam }) => fetchHistoryTasks(limit, signal, search, pageParam),
    initialPageParam: "" as string | number,
    getNextPageParam: (last) => last.next_cursor ?? undefined,
    refetchOnMount: "always",
    ...(refreshPaused && { refetchOnWindowFocus: false, refetchOnReconnect: false }),
    retry: false,
  });
  const tasks = useMemo(() => query.data?.pages.flatMap(pageData => pageData.tasks || []) ?? [], [query.data]);
  const hasActiveTasks = tasks.some((task) => ACTIVE_HISTORY_STATES.has(task.state || ""));
  useEffect(() => {
    if (!documentVisible || !hasActiveTasks || refreshPaused || busy) return;
    const timer = window.setInterval(() => {
      const fetching = queryClient.getQueryState(historyQueryKey)?.fetchStatus === "fetching";
      if (document.visibilityState !== "visible" || fetching) return;
      void query.refetch();
    }, HISTORY_REFRESH_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [busy, documentVisible, hasActiveTasks, historyQueryKey, query.refetch, queryClient, refreshPaused]);
  const restore = useHistoryRestore(query, params.toString());
  const selectionReady = Boolean(query.data) && !query.isFetching && !query.error && !restore.restoring && !verifyingSelection;
  const listSearch = historyReturnSearch(params.toString(), query.data?.pages.length || 1);
  const missingAnchor = useHistoryAnchor(params.toString(), Boolean(query.data) && !query.isFetching && !query.error && !restore.restoring);
  const filteredTasks = useMemo(() => filterTasks(tasks, state, archived, advanced),
    [tasks, state, archived, advanced.base, advanced.variant, advanced.source, advanced.precision, advanced.preprocess_precision, advanced.swap, advanced.compute]);
  const groups = useMemo(() => buildConfigGroupSummaries(tasks, filteredTasks, collection, collections.data), [tasks, filteredTasks, collection, collections.data]);
  const activeGroups = useMemo(() => groups.filter(group => multiConfigGroups.includes(group.key)), [groups, multiConfigGroups]);
  const activeKeys = useMemo(() => activeGroups.map(group => group.key), [activeGroups]);
  const activeKeysSignature = JSON.stringify(activeKeys);
  useEffect(() => { setGroupView("all"); }, [configGroup, collection, activeKeysSignature]);
  const selectionScope = JSON.stringify([
    limit, search, state, archived, collection, configGroup, groupView, activeKeys,
    advanced.base, advanced.variant, advanced.source, advanced.precision,
    advanced.preprocess_precision, advanced.swap, advanced.compute,
  ]);
  // Wait for the full restored depth before pruning selections from other pages.
  const refreshFailed = query.isError && !query.isFetching && !query.isFetchNextPageError;
  const { selected, setSelected } = useHistorySelected(selectionScope, selectionReady ? tasks : refreshFailed ? [] : undefined);
  const selectedTraining = selected.filter((id) =>
    tasks.some((task) => task.id === id && task.job === "training"),
  );
  const focusedGroup = useMemo(() => activeGroups.length ? mergeConfigGroupSummaries(activeGroups, tasks) : groups.find(group => group.key === configGroup), [activeGroups, tasks, groups, configGroup]);
  const activeSet = useMemo(() => new Set(activeKeys), [activeKeys]);
  const menuGroups = groups.filter(group => groupMenu?.keys.includes(group.key));
  const scoped = useMemo(() => {
    const matched = filteredTasks.filter(task => matchesCollectionFilter(task.group, collection) &&
      (activeSet.size ? activeSet.has(historyConfigKey(task)) : !configGroup || historyConfigKey(task) === configGroup));
    return stacked
      ? orderedHistoryTasks(matched, collections.data)
      : sortHistoryTasksByTime(matched);
  }, [filteredTasks, collection, configGroup, activeSet, collections.data, stacked]);
  const visible = useMemo(() => (configGroup || activeSet.size) ? scoped.filter(task => matchesGroupView(task, groupView)) : scoped, [scoped, configGroup, activeSet, groupView]);
  const openGroupMenu = (keys: string | string[], event: React.MouseEvent) => {
    event.preventDefault();
    const rect = event.currentTarget.getBoundingClientRect();
    setGroupMenu({ keys: typeof keys === "string" ? [keys] : keys, x: event.type === "contextmenu" && event.clientX ? event.clientX : rect.left, y: event.type === "contextmenu" && event.clientY ? event.clientY : rect.bottom });
  };
  useEffect(() => { setGroupMenu(null); }, [configGroup, collection, search, state, archived, groupView]);
  const runGroupAction: GroupHandler = (action, ids, label) => {
    if (!ids.length || !selectionReady || busy || commandLock.current) return;
    if (action === "select") { setSelected([...ids]); return; }
    if (action === "compare") { setComparison(ids.slice(0, 4)); return; }
    if (action === "timeline") {
      const target = new URLSearchParams(); ids.forEach(id => target.append("task", id)); target.set("from", listSearch);
      navigate(`/history/aggregate?${target}`); return;
    }
    if (action === "runtime") { setRuntimeDeleteScope(selectionScope); setRuntimeDeleteIds([...ids]); return; }
    const description = { cleanErrors: "清理异常记录", delete: "删除历史记录", archive: "归档记录", unarchive: "取消归档", set_group: "移动到集合" }[action];
    setCommand({ action: action === "cleanErrors" ? "delete" : action, ids: [...ids], scope: selectionScope,
      groupMessage: `${label.startsWith("已选 ") ? label : `配置组“${label}”`}将${description}，涉及 ${ids.length} 条已加载记录。${action === "cleanErrors" || action === "delete" ? "运行目录和权重保留。" : ""}` });
  };

  const options = (read: (task: HistoryTaskSummary) => string | undefined, selected: string) => {
    const loaded = new Set(tasks.map(read).filter(Boolean) as string[]);
    return [...new Set([...loaded, ...(selected ? [selected] : [])])]
      .sort()
      .map((value) => ({
        value,
        label: loaded.has(value) ? value : `${value}（当前条件，尚未在已加载记录中出现）`,
      }));
  };
  const advancedFields = [
    ["base", "基座模型", (task: HistoryTaskSummary) => task.model_family],
    ["variant", "训练变体", (task: HistoryTaskSummary) => task.training_variant || task.variant],
    ["source", "来源", (task: HistoryTaskSummary) => task.history_source_config_file],
    ["precision", "精度倾向", (task: HistoryTaskSummary) => task.precision_preference],
    ["preprocess_precision", "预处理精度", (task: HistoryTaskSummary) => task.preprocess_precision],
    ["swap", "块交换精度", (task: HistoryTaskSummary) => task.block_swap_precision],
    ["compute", "底模计算路径", (task: HistoryTaskSummary) => task.base_compute],
  ] as const;

  const activeParentHasChildren = useMemo(() => {
    const parsedCollection = parseCollectionFilter(collection);
    if (!parsedCollection.parent) return false;
    const allNames = historyCollectionNames(
      tasks,
      collections.data ?? { collection_order: [], config_group_order: {} },
    );
    return allNames.some((entry) => {
      const parts = splitCollectionPath(entry);
      return parts.parent === parsedCollection.parent && Boolean(parts.child);
    });
  }, [collection, tasks, collections.data]);
  const stacks = useMemo(() => historyStacks(visible), [visible]);
  const { pageSize, stackPageSize } = historyPageSizes(stacked, stacks.length);
  const itemCount = stacked ? stacks.length : visible.length;
  const currentPage = Math.min(
    page,
    Math.max(0, Math.ceil(itemCount / pageSize) - 1),
  );
  const defaultOpen = Boolean(configGroup || activeKeys.length) || stacks.length === 1;
  const renderedIds = renderedHistoryIds(visible, stacks, stacked, currentPage, readStackPages(params.get("stacks")), defaultOpen);
  const hiddenSelected = selected.filter((id) => !renderedIds.has(id)).length;
  const activeFilters = [
    ["q", "搜索", search], ["state", "状态", state === "all" ? "" : historyStateFilterLabel(state)],
    ["archived", "归档", archived === "active" ? "" : historyArchivedFilterLabel(archived)],
    ["collection", "集合", formatCollectionFilterLabel(collection)],
    [activeKeys.length ? "multiConfig" : "config", "配置组", activeKeys.length ? `已选 ${activeKeys.length} 组` : configGroup && formatConfigGroupFilterValue(configGroup, tasks)],
    ...advancedFields.map(([key, label]) => [key, label, key === "source" ? formatHistoryConfigDisplay(advanced[key]).name : advanced[key]]),
  ].filter(([, , value]) => value);

  function clearFilters() {
    setMultiConfigGroups([]);
    verificationRun.current += 1;
    verificationPending.current = false;
    verificationDepth.current = 0;
    setVerifyingSelection(false);
    setRuntimeDeleteScope("");
    setSelected([]);
    setParams((current) => {
      const next = new URLSearchParams();
      if (current.has("layout")) next.set("layout", current.get("layout")!);
      return next;
    }, { replace: true });
  }

  const batch = useMutation({
    mutationKey: historyKeys.list,
    mutationFn: batchUpdateHistoryTasks,
    onSuccess: async (result) => {
      patchHistoryListCache(queryClient, result);
      setSelected([]);
      setNotice(result.message || "历史任务已更新。");
      await queryClient.invalidateQueries({ queryKey: historyKeys.list });
    },
    onSettled: () => {
      commandLock.current = false;
    },
    retry: false,
  });

  function toggleSelected(taskId: string) {
    setSelected((current) =>
      current.includes(taskId)
        ? current.filter((id) => id !== taskId)
        : [...current, taskId],
    );
  }

  useEffect(() => { setCommand(null); }, [selectionScope, selectionReady]);
  function runBatch(action: Action) {
    if (selected.length && selectionReady && !commandLock.current && !busy)
      setCommand({ scope: selectionScope, ids: [...selected], action });
  }
  function confirmBatch(group?: string) {
    if (!command || command.scope !== selectionScope || !selectionReady || busy || commandLock.current) return;
    commandLock.current = true;
    setCommand(null);
    batch.mutate({ action: command.action, task_ids: command.ids, ...(command.action === "set_group" && { group }) });
  }

  async function refreshHistory() {
    if (verificationPending.current || query.isFetching || busy) return;
    verificationPending.current = true;
    setRuntimeDeleteScope("");
    const run = ++verificationRun.current;
    const scope = queryScope;
    const hadBatchError = Boolean(batch.error);
    verificationDepth.current = Math.max(verificationDepth.current, query.data?.pages.length || 0);
    setVerifyingSelection(true);
    const currentRun = () => verificationRun.current === run && queryScopeRef.current === scope;
    try {
      let result = await query.refetch();
      while (currentRun() && result.isSuccess && result.data && result.data.pages.length < verificationDepth.current && result.data.pages.at(-1)?.next_cursor != null) {
        result = await query.fetchNextPage();
      }
      if (!currentRun()) return;
      if (!result.isSuccess || !result.data) throw result.error || new Error("历史记录读取失败");
      if (hadBatchError) batch.reset();
      setNotice("已刷新历史记录，当前列表已核对。");
    } catch {
      if (!currentRun()) return;
      setSelected([]);
      setNotice("刷新失败，已清除无法核对的选择。请重试刷新历史记录。");
    } finally {
      if (currentRun()) {
        verificationDepth.current = 0;
        verificationPending.current = false;
        setVerifyingSelection(false);
      }
    }
  }

  const counts = useMemo(
    () => ({
      total: tasks.length,
      training: tasks.filter((task) => task.job === "training").length,
      preprocess: tasks.filter((task) => task.job === "preprocess").length,
      error: tasks.filter((task) => task.state === "error").length,
      archived: tasks.filter((task) => task.archived).length,
    }),
    [tasks],
  );

  return (
    <div className="history-shell">
      <main className="history-page">
        <header className="history-header history-topbar" data-guide="history-header">
          <div className="history-topbar-title">
            <h1>历史任务</h1>
            <section className="history-stats" aria-label="历史任务统计">
              <span><strong>{counts.total}</strong>已加载</span>
              <span><strong>{counts.training}</strong>训练</span>
              <span><strong>{counts.preprocess}</strong>预处理</span>
              <span><strong>{counts.error}</strong>异常</span>
              <span><strong>{counts.archived}</strong>归档</span>
            </section>
          </div>
          <div className="history-topbar-actions">
            <button
              type="button"
              className="history-sidebar-toggle"
              data-open={sidebarOpen}
              aria-pressed={sidebarOpen}
              aria-controls="history-sidebar-panel"
              aria-label={sidebarOpen ? "收起分组栏" : "展开分组栏"}
              title={sidebarOpen ? "收起集合与配置分组栏" : "展开集合与配置分组栏"}
              onClick={toggleSidebar}
            >
              {sidebarOpen ? (
                <PanelLeftClose size={15} aria-hidden="true" />
              ) : (
                <PanelLeftOpen size={15} aria-hidden="true" />
              )}
              <span>{sidebarOpen ? "收起分组" : "展开分组"}</span>
            </button>
            <button type="button" disabled={query.isFetching || busy || verifyingSelection} onClick={() => { void refreshHistory(); }}>
              {query.isFetching || verifyingSelection ? "刷新中" : "刷新"}
            </button>
          </div>
        </header>

        <div className="history-toolbar" data-guide="history-filters">
          <label className="history-search">
            <span className="sr-only">搜索历史记录</span>
            <input
              type="search"
              placeholder="搜索任务 / 配置 / 目录"
              value={search}
              onChange={(event) => filter("q", event.target.value)}
            />
          </label>
          <label className="history-inline-field">
            <span>状态</span>
            <select
              value={state}
              onChange={(event) => filter("state", event.target.value)}
            >
              <option value="all">全部</option>
              <option value="idle">完成</option>
              <option value="running">运行中</option>
              <option value="error">异常</option>
              <option value="interrupted">已中断</option>
            </select>
          </label>
          <label className="history-inline-field">
            <span>归档</span>
            <select
              value={archived}
              onChange={(event) => filter("archived", event.target.value)}
            >
              <option value="active">未归档</option>
              <option value="all">全部</option>
              <option value="archived">已归档</option>
            </select>
          </label>
          <details className="history-advanced-filter">
            <summary>高级筛选</summary>
            <div className="history-advanced-grid">
              {advancedFields.map(([key, label, read]) => (
                <label key={key}>
                  <span>{label}</span>
                  <select
                    value={advanced[key]}
                    onChange={(event) => filter(key, event.target.value)}
                  >
                    <option value="">全部</option>
                    {options(read, advanced[key]).map(({ value, label: optionLabel }) => (
                      <option key={value} value={value}>{optionLabel}</option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
          </details>
          <div
            className="history-layout-switch"
            role="group"
            aria-label="历史展示方式"
          >
            <button
              type="button"
              aria-label="按配置堆叠"
              title="按配置堆叠"
              aria-pressed={stacked}
              onClick={() => filter("layout", "stack")}
            >
              <Layers size={16} />
            </button>
            <button
              type="button"
              aria-label="平铺任务"
              title="按时间平铺（最新运行在前）"
              aria-pressed={!stacked}
              onClick={() => filter("layout", "list")}
            >
              <List size={16} />
            </button>
          </div>
          <div className="history-status-legend" aria-label="状态颜色说明">
            <span><i data-status="idle" />完成</span>
            <span><i data-status="error" />异常</span>
            <span><i data-status="running" />运行中</span>
            <span><i data-status="interrupted" />中断</span>
          </div>
          {selected.length ? (
            <div className="history-bulk-bar">
              <strong>已选 {selected.length} 项</strong>
              <span>其中 {hiddenSelected} 项不在当前展开页</span>
              <button type="button" disabled={busy} onClick={() => setSelected([])}>清除选择</button>
              <button
                type="button"
                disabled={!selectionReady || selected.length < 2 || selected.length > 4 || busy}
                onClick={() => setComparison([...selected])}
              >
                对比记录 (2-4)
              </button>
              <button
                type="button"
                disabled={!selectionReady || selectedTraining.length < 2 || busy}
                onClick={() => {
                  const target = new URLSearchParams();
                  selectedTraining.forEach((id) => target.append("task", id));
                  target.set("from", params.toString());
                  navigate(`/history/aggregate?${target}`);
                }}
              >
                合并训练 ({selectedTraining.length})
              </button>
              <button
                type="button"
                disabled={!selectionReady || busy}
                onClick={() => runBatch("archive")}
              >
                归档已选
              </button>
              <button
                type="button"
                disabled={!selectionReady || busy}
                onClick={() => runBatch("unarchive")}
              >
                取消归档
              </button>
              <button
                type="button"
                disabled={!selectionReady || busy}
                onClick={() => runBatch("set_group")}
              >
                移动到集合
              </button>
              <button
                type="button"
                disabled={!selectionReady || busy}
                className="history-danger"
                onClick={() => runBatch("delete")}
              >
                仅删除历史记录
              </button>
              <button
                type="button"
                disabled={!selectionReady || busy}
                className="history-danger"
                onClick={() => {
                  setRuntimeDeleteScope(selectionScope);
                  setRuntimeDeleteIds([...selected]);
                }}
              >
                删除记录及运行目录
              </button>
            </div>
          ) : null}
        </div>

        <div className="history-filter-scope">
          <p className="data-scope">服务端搜索{search.trim() ? `“${search.trim()}”` : "全部历史"} · 已读取 {tasks.length}{query.data?.pages[0]?.total !== undefined ? ` / ${query.data.pages[0].total}` : ""} 条 · 状态、集合及高级筛选仅作用于已读取记录。</p>
          {activeFilters.length > 0 && <div className="history-filter-chips">{activeFilters.map(([key, label, value]) => <button type="button" key={key} aria-label={`移除${label}筛选`} className="history-filter-chip" title={value} onClick={() => key === "multiConfig" ? setMultiConfigGroups([]) : filter(key, null)}>{label}：{value} <span aria-hidden="true">×</span></button>)}<button type="button" onClick={clearFilters}>清除筛选</button></div>}
        </div>
        {missingAnchor && <p className="history-notice" role="status">原任务已不在当前列表位置，可能已删除、移动或被筛选隐藏。<button type="button" onClick={() => setParams((current) => { const next = new URLSearchParams(current); next.delete("anchor"); return next; }, { replace: true })}>保留当前列表</button></p>}

        {batch.error ? (
          <p className="history-error" role="alert">
            {batch.error.message}
          </p>
        ) : null}
        {query.error && (
          <p className="history-error" role="alert">
            {query.error.message}
            {!restore.restoring && <button type="button" disabled={query.isFetching} onClick={() => query.refetch()}>重试读取历史</button>}
          </p>
        )}
        {notice ? (
          <p className="history-notice" role="status">
            {notice}
          </p>
        ) : null}

        <HistoryDrag
          tasks={tasks}
          settings={collections.error ? undefined : collections.data}
          selected={selected}
          selectionScope={selectionScope}
          disabled={!selectionReady}
          onMoved={() => setSelected([])}
        >
          <div
            className="model-workspace history-workspace"
            ref={workspaceRef}
            data-sidebar-collapsed={!sidebarOpen || undefined}
            style={sidebarOpen ? sidebarWidth.workspaceStyle : undefined}
          >
            <div id="history-sidebar-panel" className="history-sidebar" data-guide="history-groups" hidden={!sidebarOpen}>
              <HistoryCollections hasMore={Boolean(query.hasNextPage)} loadingMore={query.isFetching || restore.restoring} onLoadMore={() => { void query.fetchNextPage(); }}
                tasks={tasks}
                complete={
                  Boolean(query.data) &&
                  !query.isFetching &&
                  !query.error &&
                  !search.trim() &&
                  !query.hasNextPage
                }
                current={collection}
                onSelect={(value) => filter("collection", value)}
              />
              <HistoryConfigGroups key={collection}
                groups={groups} onMenu={openGroupMenu} multiSelected={activeKeys} onMultiSelectChange={setMultiConfigGroups}
                menuOpen={Boolean(groupMenu || command || runtimeDeleteIds.length || comparison.length)}
                collection={collection}
                selected={configGroup}
                onSelect={(value) => {
                  setSelected([]);
                  setParams((current) => {
                    if (value) current.set("config", value);
                    else current.delete("config");
                    current.delete("page");
                    current.delete("depth");
                    current.delete("anchor");
                    return current;
                  }, { replace: true });
                }}
              />
            </div>
            {sidebarOpen && <SplitPaneResizer controls={sidebarWidth} paneSelector=".history-sidebar" className="history-sidebar-resizer" ariaLabel="调整历史侧栏宽度" />}
            <section className="history-list" data-guide="history-list" aria-label="历史任务列表">
              {focusedGroup && <HistoryGroupFocusBar group={focusedGroup} groupKeys={activeKeys.length ? activeKeys : [configGroup]} onClearMulti={() => setMultiConfigGroups([])} tasks={scoped} view={groupView} setView={setGroupView} busy={!selectionReady || busy} run={runGroupAction} onMenu={openGroupMenu} />}
              {restore.restoring ? <div className="history-restore" role="status">
                <p>正在恢复列表位置：已读取 {restore.loaded} / {restore.target} 批</p>
                {restore.paused && !query.error ? <button type="button" onClick={restore.continueRestore}>继续恢复位置</button> : null}
                {query.error ? <button type="button" disabled={query.isFetching} onClick={() => query.fetchNextPage()}>重试恢复位置</button> : null}
              </div> : visible.length ? (
                stacked ? (
                  stacks
                    .slice(currentPage * pageSize, (currentPage + 1) * pageSize)
                    .map((stack) => (
                      <HistoryTaskStack
                        key={stack.id}
                        stack={stack}
                        onOpenMenu={event => openGroupMenu(stack.key, event)}
                        defaultOpen={defaultOpen}
                        pageSize={stackPageSize}
                        selected={selected}
                        busy={busy || !selectionReady}
                        listSearch={listSearch}
                        activeCollection={collection}
                        activeParentHasChildren={activeParentHasChildren}
                        onToggle={toggleSelected}
                        onToggleGroup={(ids) =>
                          setSelected((current) =>
                            ids.every((id) => current.includes(id))
                              ? current.filter((id) => !ids.includes(id))
                              : [...new Set([...current, ...ids])],
                          )
                        }
                      />
                    ))
                ) : (() => {
                  const pageTasks = visible.slice(currentPage * pageSize, (currentPage + 1) * pageSize);
                  let lastDayKey = "";
                  return pageTasks.map((task) => {
                    const day = formatHistoryDayGroup(historyTaskTimestampMs(task));
                    const showDivider = Boolean(day && day.key !== lastDayKey);
                    if (day) lastDayKey = day.key;
                    return (
                      <div key={task.id} className="history-timeline-item">
                        {showDivider && day && (
                          <div className="history-date-divider" role="separator">
                            <span>{day.label}</span>
                          </div>
                        )}
                        <HistoryTaskCard
                          task={task}
                          selected={selected}
                          busy={busy || !selectionReady}
                          listSearch={listSearch}
                          activeCollection={collection}
                          activeParentHasChildren={activeParentHasChildren}
                          onToggle={toggleSelected}
                        />
                      </div>
                    );
                  });
                })()
              ) : (
                <p className="history-empty">
                  {query.isFetching
                    ? "正在读取历史任务…"
                    : query.error ? "历史记录读取失败。"
                      : query.hasNextPage ? "已加载结果中没有符合筛选条件的记录，仍有结果未加载。"
                        : "没有匹配的历史记录。"}
                </p>
              )}
              {(() => {
                const totalPages = Math.max(1, Math.ceil(itemCount / pageSize));
                const showOuterPager = totalPages > 1;
                return (
                  <div className="toolbar history-list-pager">
                    {/* Commit pagination before another click can reuse a transition's old search params. */}
                    <span className="history-list-pager-info">
                      {visible.length} 条
                      {stacked ? ` · ${stacks.length} 个配置组` : ""}
                      {showOuterPager ? ` · 第 ${currentPage + 1} / ${totalPages} 页` : ""}
                    </span>
                    <div className="history-list-pager-actions">
                      {showOuterPager && (
                        <>
                          <button
                            type="button"
                            disabled={restore.restoring || currentPage === 0}
                            onClick={() =>
                              setParams((current) => {
                                const next = new URLSearchParams(current);
                                next.set("page", String(Math.max(0, (Number(current.get("page")) || 0) - 1)));
                                next.delete("anchor");
                                return next;
                              }, { flushSync: true })
                            }
                          >
                            上一页
                          </button>
                          <button
                            type="button"
                            disabled={restore.restoring || (currentPage + 1) * pageSize >= itemCount}
                            onClick={() =>
                              setParams((current) => {
                                const next = new URLSearchParams(current);
                                next.set("page", String(Math.min(Math.ceil(itemCount / pageSize) - 1, (Number(current.get("page")) || 0) + 1)));
                                next.delete("anchor");
                                return next;
                              }, { flushSync: true })
                            }
                          >
                            下一页
                          </button>
                        </>
                      )}
                      <button
                        type="button"
                        disabled={restore.restoring || query.isFetching || !query.hasNextPage}
                        onClick={() => query.fetchNextPage()}
                      >
                        载入更多记录
                      </button>
                    </div>
                  </div>
                );
              })()}
            </section>
          </div>
        </HistoryDrag>
      </main>
      {groupMenu && menuGroups.length > 0 && <ContextMenu open x={groupMenu.x} y={groupMenu.y} ariaLabel="配置组操作" items={buildConfigGroupMenuItems(menuGroups, runGroupAction, !selectionReady || busy, tasks)} onClose={() => setGroupMenu(null)} />}
      {command && command.scope === selectionScope && selectionReady && createPortal(command.action === "set_group"
        ? <HistoryMoveCollectionDialog count={command.ids.length} collections={historyCollectionNames(tasks, collections.data ?? { collection_order: [], config_group_order: {} })} busy={busy} onClose={() => setCommand(null)} onSubmit={confirmBatch} />
        : <InlineConfirmDialog title={{ archive: "归档历史记录", unarchive: "取消归档", delete: "删除历史记录" }[command.action]}
            message={command.groupMessage ?? (command.action === "delete" ? `确定删除已选 ${command.ids.length} 条历史记录吗？该操作不会删除运行目录和权重。` : `确定${command.action === "archive" ? "归档" : "取消归档"}已选 ${command.ids.length} 条历史记录吗？`)}
            danger={command.action === "delete"} busy={busy} onCancel={() => setCommand(null)} onConfirm={() => confirmBatch()} />, document.body)}
      {comparison.length > 0 && (
        <HistoryComparison ids={comparison} onClose={() => setComparison([])} />
      )}
      {runtimeDeleteIds.length > 0 && (
        <RuntimeDeleteDialog
          taskIds={runtimeDeleteIds}
          previewValid={runtimeDeleteScope === selectionScope && selectionReady}
          onClose={() => setRuntimeDeleteIds([])}
          onSuccess={(result) => {
            setSelected([]);
            setNotice(result.message || "历史与运行目录删除请求已处理，请核对结果。");
            void queryClient.invalidateQueries({ queryKey: ["training-history"] });
          }}
        />
      )}
    </div>
  );
}
