import { useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, ScanSearch, Search, SlidersHorizontal, Trash2 } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { DataRootSection, isReadOnly, knownSize, countLabel, type EntryFilter, type EntrySort } from "./DataRootSection";
import { QueryFeedback } from "../../components/QueryFeedback";
import { CommandDialog } from "../../components/CommandDialog";
import { fetchDataEntries, fetchDataRoots, fetchDataRootsMeta, cleanupData, previewCleanup } from "./dataManagementApi";
import type {
  CleanupBlockedItem,
  DataEntry,
  DataRoot,
} from "./dataManagementTypes";
import type { RetentionScopeOption } from "./retentionTypes";
import { RetentionDrawer } from "./RetentionDrawer";
import { CacheGovernanceDrawer } from "./CacheGovernanceDrawer";
import { formatBytes, formatDate } from "./format";
import "../tools.css";
import "./DataManagementPage.css";

const MAX_CLEANUP_ITEMS = 32;
const rootColors = ["#2878b5", "#d47732", "#39865b", "#a54862", "#8062a8", "#858d2f", "#278c91", "#a36c25"];
const rootColor = (index: number) => rootColors[index % rootColors.length];
const normalizedRootPath = (path: string) => path.replace(/[\\/]+$/, "").replace(/\\/g, "/");
const rootIsNested = (root: DataRoot, roots: DataRoot[]) => roots.some((other) => {
  if (other.id === root.id) return false;
  const path = normalizedRootPath(root.path);
  const parent = normalizedRootPath(other.path);
  return path !== parent && path.startsWith(`${parent}/`);
});
function blockedLabel(item: CleanupBlockedItem) {
  if (typeof item === "string") return item;
  return [item.name || item.relative_path || item.path || "清理项", item.reason].filter(Boolean).join("：");
}


export function DataManagementPage() {
  const queryClient = useQueryClient();
  const rootsMetaQuery = useQuery({
    queryKey: ["data-management", "roots"],
    queryFn: ({ signal }) => fetchDataRootsMeta(signal),
    staleTime: Infinity,
    retry: false,
  });
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<EntryFilter>("all");
  const [sort, setSort] = useState<EntrySort>("size-desc");
  const [selectedRootId, setSelectedRootId] = useState<string | null>(null);
  const [selectedItems, setSelectedItems] = useState<DataEntry[]>([]);
  const [plan, setPlan] = useState<Awaited<ReturnType<typeof previewCleanup>> | null>(null);
  const [cleanupSnapshot, setCleanupSnapshot] = useState<{ rootId: string; items: string[] } | null>(null);
  const previewGeneration = useRef(0);
  const [confirmed, setConfirmed] = useState(false);
  const [notice, setNotice] = useState("");
  const [resultError, setResultError] = useState("");
  const [retentionOpen, setRetentionOpen] = useState(false);
  const [cacheOpen, setCacheOpen] = useState(false);
  const [focusRoot, setFocusRoot] = useState<{ id: string; seq: number } | null>(null);
  const preview = useMutation({
    mutationFn: ({ rootId, items }: { rootId: string; items: string[]; generation: number }) => previewCleanup(rootId, items),
    retry: false,
    onSuccess: (response, variables) => {
      if (variables.generation !== previewGeneration.current) return;
      setPlan(response);
      setCleanupSnapshot({ rootId: variables.rootId, items: [...variables.items] });
      setConfirmed(false);
      setResultError("");
    },
    onError: (error, variables) => {
      if (variables.generation === previewGeneration.current)
        setResultError(`清理预览失败：${error.message}`);
    },
  });
  const cleanup = useMutation({
    mutationFn: ({ rootId, items, expectedItems, planRevision }: { rootId: string; items: string[]; expectedItems: string[]; planRevision: string }) => cleanupData(rootId, items, expectedItems, planRevision),
    retry: false,
    onSuccess: async (response) => {
      const details = [
        response.missing.length ? `缺少 ${response.missing.length} 项` : "",
        response.blocked.length ? `阻止 ${response.blocked.length} 项` : "",
        Object.keys(response.errors).length ? `失败 ${Object.keys(response.errors).length} 项` : "",
      ].filter(Boolean).join("，");
      setNotice(response.message || `已处理 ${response.deleted.length} 项${details ? `；${details}` : ""}`);
      setResultError(details ? `清理未完全完成：${details}` : "");
      previewGeneration.current += 1;
      setPlan(null);
      setCleanupSnapshot(null);
      setConfirmed(false);
      setSelectedItems([]);
      setSelectedRootId(null);
      await queryClient.invalidateQueries({ queryKey: ["data-management"] });
    },
    onError: (error) => setResultError(`清理请求失败：${error.message}`),
  });
  const refresh = useMutation({
    mutationFn: () => fetchDataRoots(undefined, true),
    retry: false,
    onSuccess: (response) => {
      queryClient.setQueryData(
        ["data-management", "roots"],
        (current: { ok: boolean; generated_at?: string; roots: DataRoot[] } | undefined) => (
          current ? { ...current, generated_at: response.generated_at } : current
        ),
      );
      for (const root of response.roots || []) {
        queryClient.setQueryData(["data-management", "root-scan", root.id], {
          ok: true,
          root_id: root.id,
          path: "",
          entries: root.entries || [],
          file_count: root.file_count,
          directory_count: root.directory_count,
          size_bytes: root.size_bytes,
          size_state: root.size_state,
          truncated: root.truncated,
        });
      }
      void queryClient.invalidateQueries({ queryKey: ["data-management", "entries"] });
      setPlan(null);
      setCleanupSnapshot(null);
      setConfirmed(false);
      setResultError("");
    },
    onError: (error) => {
      setNotice("");
      setResultError(`目录扫描失败：${error.message}`);
    },
  });
  const metaRoots = rootsMetaQuery.data?.roots || [];
  // Root cards paint from the metadata payload immediately; each root then
  // fills its own size through the entries endpoint, so a slow tree walk never
  // blocks first paint.
  const rootScans = useQueries({
    queries: metaRoots.map((root) => ({
      queryKey: ["data-management", "root-scan", root.id],
      queryFn: ({ signal }: { signal: AbortSignal }) => fetchDataEntries(root.id, "", signal),
      staleTime: Infinity,
      retry: false,
    })),
  });
  const roots: DataRoot[] = metaRoots.map((root, index) => {
    const scan = rootScans[index]?.data;
    if (!scan) return root;
    return {
      ...root,
      entries: scan.entries || [],
      file_count: scan.file_count ?? null,
      directory_count: scan.directory_count ?? null,
      size_bytes: scan.size_bytes ?? null,
      size_state: scan.size_state ?? "ready",
      truncated: scan.truncated,
    };
  });
  const selectedSize = selectedItems.every((entry) => typeof entry.size_bytes === "number")
    ? selectedItems.reduce((total, entry) => total + (entry.size_bytes as number), 0)
    : null;
  const countedRoots = roots.filter((root) => !rootIsNested(root, roots));
  const diskVolumes = [...new Map(countedRoots.filter((root) => root.disk).map((root) => [root.disk!.device_id, root.disk!])).values()];
  const summary = {
    roots: roots.length,
    totalSize: countedRoots.reduce((total, root) => total + (knownSize(root.size_bytes) ?? 0), 0),
    cleanableSize: countedRoots.reduce((total, root) => total + (root.entries || []).reduce((entryTotal, entry) => entry.cleanup_allowed ? entryTotal + (knownSize(entry.size_bytes) ?? 0) : entryTotal, 0), 0),
    protectedSize: countedRoots.reduce((total, root) => isReadOnly(root.access) ? total + (knownSize(root.size_bytes) ?? 0) : total, 0),
    pending: countedRoots.filter((root) => root.size_state === "pending").length,
    unknown: countedRoots.filter((root) => root.size_state !== "pending" && knownSize(root.size_bytes) === null).length,
    countedRoots,
  };

  const runRoot = roots.find((root) => root.id === "training-runs");
  const selectedDirectories = selectedItems.filter((entry) => entry.kind === "directory");
  const retentionOptions: RetentionScopeOption[] = [];
  if (selectedRootId === "project-output" && selectedDirectories.length) {
    retentionOptions.push({
      id: "selected",
      label: `当前勾选的 ${selectedDirectories.length} 个目录`,
      rootId: "project-output",
      dirs: selectedDirectories.map((entry) => entry.relative_path),
    });
  } else if (selectedRootId === "training-runs" && selectedDirectories.length) {
    retentionOptions.push({
      id: "selected",
      label: `当前勾选的 ${selectedDirectories.length} 个运行目录`,
      rootId: "training-runs",
      dirs: selectedDirectories.map((entry) => entry.relative_path),
    });
  }
  if (runRoot) {
    retentionOptions.push({
      id: "runs",
      label: "整个训练运行目录（按每个实验独立计算）",
      rootId: "training-runs",
      dirs: ["."],
    });
  }

  function toggleEntry(root: DataRoot, entry: DataEntry, checked: boolean) {
    setNotice("");
    setResultError("");
    previewGeneration.current += 1;
    setPlan(null);
    setCleanupSnapshot(null);
    setConfirmed(false);
    if (checked) {
      if (selectedRootId && selectedRootId !== root.id) return;
      setSelectedRootId(root.id);
      setSelectedItems((current) => current.some((item) => item.relative_path === entry.relative_path) ? current : [...current, entry]);
    } else {
      setSelectedItems((current) => {
        const next = current.filter((item) => item.relative_path !== entry.relative_path);
        if (!next.length) setSelectedRootId(null);
        return next;
      });
    }
  }

  function toggleDirectoryEntries(root: DataRoot, entries: DataEntry[], selectAll: boolean) {
    setNotice("");
    setPlan(null);
    setCleanupSnapshot(null);
    setConfirmed(false);
    previewGeneration.current += 1;
    const paths = new Set(entries.map((entry) => entry.relative_path));
    if (selectAll) {
      if (selectedRootId && selectedRootId !== root.id) return;
      const existing = selectedItems.filter((entry) => entry.relative_path && !paths.has(entry.relative_path));
      const candidates = entries.filter((entry) => !selectedItems.some((item) => item.relative_path === entry.relative_path));
      const combined = [...existing, ...candidates].slice(0, MAX_CLEANUP_ITEMS);
      if (existing.length + candidates.length > MAX_CLEANUP_ITEMS) setNotice("单次清理最多选择 32 项，已自动选取前 32 项");
      setSelectedItems(combined);
      setSelectedRootId(combined.length ? root.id : null);
      return;
    }
    const next = selectedItems.filter((entry) => !paths.has(entry.relative_path));
    setSelectedItems(next);
    if (!next.length) setSelectedRootId(null);
  }

  function openPreview() {
    if (!selectedRootId || !selectedItems.length || preview.isPending || retentionOpen) return;
    setNotice("");
    setResultError("");
    setRetentionOpen(false);
    const generation = ++previewGeneration.current;
    preview.mutate({ rootId: selectedRootId, items: selectedItems.map((entry) => entry.relative_path), generation });
  }

  function submitCleanup() {
    if (!plan || !cleanupSnapshot || !confirmed || plan.blocked.length || cleanup.isPending) return;
    cleanup.mutate({
      rootId: cleanupSnapshot.rootId,
      items: cleanupSnapshot.items,
      expectedItems: plan.items.map((item) => item.relative_path),
      planRevision: plan.plan_revision,
    });
  }

  return <main className="data-management-page">
    <header className="data-management-heading">
      <div><h1>数据管理</h1><p>查阅项目数据占用，仅清理明确的训练产物和缓存</p></div>
      <div className="data-management-heading-actions">
        <button type="button" onClick={() => setCacheOpen(true)} disabled={!roots.length || preview.isPending || cleanup.isPending}>
          <ScanSearch size={16} />五族缓存体检
        </button>
        <button type="button" className="data-management-retention-open" data-guide="data-retention" onClick={() => {
          previewGeneration.current += 1;
          setPlan(null);
          setCleanupSnapshot(null);
          setConfirmed(false);
          setNotice("");
          setResultError("");
          setRetentionOpen(true);
        }} disabled={!retentionOptions.length || preview.isPending || cleanup.isPending} title={retentionOptions.length ? "按检查点保留策略批量清理" : "先在下方勾选训练运行目录"}>
          <SlidersHorizontal size={16} />检查点与权重策略清理
        </button>
        <button type="button" onClick={() => {
          setNotice("");
          setResultError("");
          previewGeneration.current += 1;
          setPlan(null);
          setCleanupSnapshot(null);
          setConfirmed(false);
          refresh.mutate();
        }} disabled={refresh.isPending}>
          <RefreshCw size={16} />{refresh.isPending ? "扫描中" : "刷新"}
        </button>
      </div>
    </header>
    {(rootsMetaQuery.isPending || rootsMetaQuery.isError) && <QueryFeedback query={rootsMetaQuery} label="数据目录" hasData={Boolean(rootsMetaQuery.data)} />}
    <div className="data-management-toolbar" data-guide="data-roots">
      <label className="data-management-search">
        <Search size={16} aria-hidden="true" />
        <span className="sr-only">搜索目录或条目</span>
        <input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="搜索目录或条目名称" aria-label="搜索目录或条目" />
      </label>
      {rootsMetaQuery.data?.generated_at ? <span className="tool-muted">扫描于 {formatDate(rootsMetaQuery.data.generated_at)}</span> : null}
      <div className="data-management-view-controls" role="group" aria-label="条目筛选与排序">
        <div className="data-management-filter-group" role="group" aria-label="条目筛选">
          {(["all", "cleanable", "protected"] as const).map((value) => <button key={value} type="button" className={filter === value ? "is-active" : ""} onClick={() => setFilter(value)}>{value === "all" ? "全部" : value === "cleanable" ? "可清理" : "只读保护"}</button>)}
        </div>
        <label className="data-management-sort">排序
          <select value={sort} onChange={(event) => setSort(event.target.value as EntrySort)} aria-label="条目排序">
            <option value="size-desc">大小（从大到小）</option>
            <option value="time">修改时间</option>
            <option value="name">名称</option>
          </select>
        </label>
      </div>
    </div>
    {resultError && !plan ? <p className="data-management-result" role="alert">{resultError}</p> : null}
    {notice ? <p className="data-management-notice" role="status">{notice}</p> : null}
    <div className="data-management-summary" data-guide="data-storage" aria-label="数据管理摘要">
      <div className="data-management-storage-overview">
        <div className="data-management-storage-bar" role="img" aria-label={`已扫描总容量 ${formatBytes(summary.totalSize)}`}>
          {summary.countedRoots.map((root, index) => <span key={root.id} className="data-management-storage-segment" style={{ width: `${summary.totalSize > 0 ? (knownSize(root.size_bytes) ?? 0) / summary.totalSize * 100 : 0}%`, backgroundColor: rootColor(index) }} title={`${root.label}：${formatBytes(root.size_bytes)}`} />)}
        </div>
        <div className="data-management-storage-legend">
          {summary.countedRoots.map((root, index) => <button key={root.id} type="button" onClick={() => {
            setFocusRoot((current) => ({ id: root.id, seq: (current?.seq ?? 0) + 1 }));
          }}><i style={{ backgroundColor: rootColor(index) }} />{root.label} · {formatBytes(root.size_bytes)}</button>)}
        </div>
        <div className="data-management-disk-summary">
          {diskVolumes.length === 1
            ? <>所在磁盘剩余 {formatBytes(diskVolumes[0].free_bytes)} / {formatBytes(diskVolumes[0].total_bytes)}</>
            : diskVolumes.length > 1
              ? `${diskVolumes.length} 个磁盘 · 剩余 ${formatBytes(diskVolumes.reduce((sum, disk) => sum + disk.free_bytes, 0))} / ${formatBytes(diskVolumes.reduce((sum, disk) => sum + disk.total_bytes, 0))}`
              : "磁盘空间暂不可用"}
        </div>
      </div>
      <div className="data-management-metric"><strong>{formatBytes(summary.totalSize)}</strong><span>已扫描总容量{summary.pending ? "（统计中…）" : summary.unknown ? "（" + summary.unknown + " 项未统计）" : ""}</span></div>
      <div className="data-management-metric"><strong>{formatBytes(summary.cleanableSize)}</strong><span>可清理容量</span></div>
      <div className="data-management-metric"><strong>{formatBytes(summary.protectedSize)}</strong><span>只读保护容量</span></div>
    </div>
    {roots.map((root, index) => <DataRootSection key={root.id} root={root} search={search} filter={filter} sort={sort} color={rootColor(index)} selectedRootId={selectedRootId} selectedItems={selectedRootId === root.id ? selectedItems : []} onToggle={toggleEntry} onToggleDirectoryEntries={toggleDirectoryEntries} focusSeq={focusRoot?.id === root.id ? focusRoot.seq : 0} scanning={Boolean(rootScans[index]?.isPending)} scanError={rootScans[index]?.error?.message ?? null} />)}
    {rootsMetaQuery.data && !roots.length ? <p className="data-management-empty">没有可查看的数据目录。</p> : null}
    {selectedItems.length > 0 && selectedRootId ? <div className="data-management-selection-bar data-management-floating-bar" aria-label="清理选择">
      <p><strong>已选择 {selectedItems.length} 项</strong> · 预计释放 {formatBytes(selectedSize)}</p>
      <button type="button" onClick={() => {
        previewGeneration.current += 1;
        setSelectedItems([]);
        setSelectedRootId(null);
        setPlan(null);
        setCleanupSnapshot(null);
        setConfirmed(false);
      }}>取消选择</button>
      <button type="button" onClick={() => {
        previewGeneration.current += 1;
        setPlan(null);
        setCleanupSnapshot(null);
        setConfirmed(false);
        setNotice("");
        setResultError("");
        setRetentionOpen(true);
      }} disabled={!retentionOptions.length || preview.isPending || cleanup.isPending}>
        <SlidersHorizontal size={16} />检查点策略清理
      </button>
      <button type="button" className="data-management-danger" onClick={openPreview} disabled={preview.isPending}>
        <Trash2 size={16} />{preview.isPending ? "正在生成计划" : "预览并清理"}
      </button>
    </div> : null}
    {plan && <CommandDialog title="核对清理计划" onClose={() => {
      if (!cleanup.isPending) {
        setPlan(null);
        setCleanupSnapshot(null);
        setConfirmed(false);
      }
    }} busy={cleanup.isPending}>
      <div className="data-management-plan">
        <p className="data-management-plan-intro">以下条目将从所选数据目录永久删除。计划生成后目录状态若有变化，提交会被拒绝。</p>
        <div className="data-management-plan-summary"><strong>{plan.item_count} 项</strong><span>{formatBytes(plan.total_size_bytes)}</span><span>状态已锁定，提交前会再次核对</span></div>
        <ul className="data-management-plan-items" aria-label="待删除条目">
          {plan.items.map((item) => <li key={item.relative_path}><strong>{item.name}</strong><span className="data-management-plan-path">{item.path || item.relative_path}</span><small>{item.kind === "directory" ? "目录" : "文件"} · {formatBytes(item.size_bytes)} · {formatDate(item.modified_at)}</small></li>)}
        </ul>
        {plan.blocked.length > 0 && <><h3>阻止项（无法清理）</h3><ul className="data-management-plan-blocked" aria-label="清理阻止项">{plan.blocked.map((item, index) => <li key={`${blockedLabel(item)}-${index}`}>{blockedLabel(item)}</li>)}</ul></>}
        {resultError && <p className="data-management-plan-error" role="alert">{resultError}</p>}
        <label className="data-management-plan-confirm"><input type="checkbox" checked={confirmed} onChange={(event) => setConfirmed(event.target.checked)} disabled={cleanup.isPending || plan.blocked.length > 0} /><span>我已核对上述列表，并确认永久删除</span></label>
        <div className="data-management-plan-actions"><button type="button" onClick={() => {
          setPlan(null);
          setCleanupSnapshot(null);
          setConfirmed(false);
        }} disabled={cleanup.isPending}>取消</button><button type="button" className="data-management-danger" onClick={submitCleanup} disabled={!confirmed || Boolean(plan.blocked.length) || cleanup.isPending}><Trash2 size={16} />{cleanup.isPending ? "正在清理" : "确认永久删除"}</button></div>
      </div>
    </CommandDialog>}
    {cacheOpen && <CacheGovernanceDrawer roots={roots} onClose={() => setCacheOpen(false)} onCompleted={(message) => {
      setNotice(message);
      setResultError("");
      setSelectedItems([]);
      setSelectedRootId(null);
      void queryClient.invalidateQueries({ queryKey: ["data-management"] });
    }} />}
    {retentionOpen ? <RetentionDrawer options={retentionOptions} onClose={() => setRetentionOpen(false)} onCompleted={(message) => {
      setNotice(message);
      setResultError("");
      setSelectedItems([]);
      setSelectedRootId(null);
      void queryClient.invalidateQueries({ queryKey: ["data-management"] });
    }} /> : null}
  </main>;
}
