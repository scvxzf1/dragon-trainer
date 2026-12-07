import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ChevronRight, File, Folder, HardDrive, LockKeyhole, ShieldCheck } from "lucide-react";
import { fetchDataEntries } from "./dataManagementApi";
import type { DataEntry, DataRoot } from "./dataManagementTypes";
import { formatBytes, formatDate } from "./format";

export const isReadOnly = (access: string) => {
  const normalized = access.trim().toLowerCase().replace(/[-\s]/g, "_");
  return normalized === "read_only" || normalized === "readonly" || normalized === "ro"
    || normalized === "read" || normalized === "denied" || normalized === "forbidden"
    || normalized.includes("read_only") || normalized.includes("deny");
};

export const knownSize = (size: number | null | undefined) => typeof size === "number" && Number.isFinite(size) ? size : null;
export const countLabel = (value: number | null | undefined) => typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("zh-CN") : "—";
export type EntryFilter = "all" | "cleanable" | "protected";
export type EntrySort = "size-desc" | "time" | "name";

const accessLabel = (access: string) => isReadOnly(access) ? "仅查看" : "可清理";

const statusLabel = (entry: DataEntry) => {
  if (entry.cleanup_allowed) return "可清理";
  if (entry.status === "missing") return "已移除";
  if (entry.status === "unavailable") return "不可用";
  const reason = entry.cleanup_reason.toLocaleLowerCase();
  if (/busy|running|active|占用|任务/.test(reason)) return "任务占用";
  if (/unavailable|error|failed|不可用|失败/.test(reason)) return "不可用";
  return "只读";
};

const pathParent = (path: string) => {
  const normalized = path.replace(/[\\/]$/, "");
  const index = Math.max(normalized.lastIndexOf("/"), normalized.lastIndexOf("\\"));
  return index < 0 ? "" : normalized.slice(0, index);
};

export function DataRootSection({
  root,
  search,
  selectedRootId,
  selectedItems,
  onToggle,
  filter,
  sort,
  color,
  scanning,
  scanError,
  focusSeq,
  onToggleDirectoryEntries,
}: {
  root: DataRoot;
  search: string;
  selectedRootId: string | null;
  selectedItems: DataEntry[];
  onToggle: (root: DataRoot, entry: DataEntry, checked: boolean) => void;
  filter: EntryFilter;
  sort: EntrySort;
  color: string;
  scanning: boolean;
  scanError: string | null;
  focusSeq: number;
  onToggleDirectoryEntries: (root: DataRoot, entries: DataEntry[], selectAll: boolean) => void;
}) {
  const [currentPath, setCurrentPath] = useState("");
  const sectionRef = useRef<HTMLElement>(null);
  const [expanded, setExpanded] = useState(!isReadOnly(root.access));
  const nested = useQuery({
    queryKey: ["data-management", "entries", root.id, currentPath],
    queryFn: ({ signal }) => fetchDataEntries(root.id, currentPath, signal),
    enabled: Boolean(currentPath),
    staleTime: Infinity,
    retry: false,
  });
  const entries = currentPath ? nested.data?.entries || [] : root.entries || [];
  const loadingEntries = currentPath ? nested.isPending : scanning;
  const query = search.trim().toLocaleLowerCase();
  const rootMatches = !query || `${root.label} ${root.path}`.toLocaleLowerCase().includes(query);
  const visibleEntries = useMemo(() => [...entries].filter((entry) => {
    if (filter === "cleanable" && !entry.cleanup_allowed) return false;
    if (filter === "protected" && entry.cleanup_allowed) return false;
    return rootMatches || `${entry.name} ${entry.relative_path}`.toLocaleLowerCase().includes(query);
  }).sort((left, right) => {
    if (sort === "name") return left.name.localeCompare(right.name, "zh-CN");
    if (sort === "time") return (right.modified_at || "").localeCompare(left.modified_at || "") || left.name.localeCompare(right.name, "zh-CN");
    return (knownSize(right.size_bytes) ?? -1) - (knownSize(left.size_bytes) ?? -1) || left.name.localeCompare(right.name, "zh-CN");
  }), [entries, filter, query, rootMatches, sort]);
  const readOnly = isReadOnly(root.access);
  const selectedPaths = new Set(selectedItems.map((entry) => entry.relative_path));
  const directorySize = entries.reduce((total, entry) => total + (knownSize(entry.size_bytes) ?? 0), 0);
  const directoryCleanable = visibleEntries.filter((entry) => entry.cleanup_allowed);
  const selectedInDirectory = directoryCleanable.filter((entry) => selectedPaths.has(entry.relative_path)).length;
  const crossRootDisabled = Boolean(selectedRootId && selectedRootId !== root.id);
  const crossRootTitle = "已选择其他目录中的条目，请先清空当前选择";
  useEffect(() => {
    if (focusSeq <= 0) return;
    setExpanded(true);
    sectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [focusSeq]);

  return <section ref={sectionRef} className={`data-management-section${readOnly ? " is-readonly" : ""}`}  style={{ "--data-root-color": color } as CSSProperties} aria-labelledby={`data-root-${root.id}`}>
    <button type="button" className="data-management-section-heading" aria-expanded={expanded} aria-controls={`data-root-content-${root.id}`} onClick={() => setExpanded((value) => !value)}>
      <div>
        <h2 id={`data-root-${root.id}`}>{root.label}</h2>
        <p className="data-management-root-path">{root.path}</p>
      </div>
      <div className="data-management-root-meta">
        <span className={readOnly ? "data-management-access-readonly" : "data-management-access-write"}>
          {readOnly ? <ShieldCheck size={14} aria-hidden="true" /> : <HardDrive size={14} aria-hidden="true" />} {accessLabel(root.access)}
        </span>
        {scanning ? <span>统计中…</span> : <>
          {knownSize(root.size_bytes) === null ? <span>大小未知</span> : <span>{formatBytes(root.size_bytes)}</span>}
          <span>{countLabel(root.file_count)} 个文件</span>
          <span>{countLabel(root.directory_count)} 个目录</span>
        </>}
      </div>
      <ChevronRight className="data-management-root-chevron" size={18} aria-hidden="true" />
    </button>
    {expanded && <div id={`data-root-content-${root.id}`} className="data-management-root-content">
    {currentPath && <div className="data-management-pathbar">
      <button type="button" onClick={() => setCurrentPath(pathParent(currentPath))} aria-label="返回上级目录">
        <ArrowLeft size={15} /> 返回上级
      </button>
      <nav className="data-management-breadcrumbs" aria-label="当前目录路径">
        <button type="button" onClick={() => setCurrentPath("")}>{root.label}</button>
        {currentPath.split("/").map((part, index, parts) => {
          const prefix = parts.slice(0, index + 1).join("/");
          return <span key={prefix}><ChevronRight size={13} aria-hidden="true" />{index === parts.length - 1
            ? <strong>{part}</strong>
            : <button type="button" onClick={() => setCurrentPath(prefix)}>{part}</button>}</span>;
        })}
      </nav>
    </div>}
    {directoryCleanable.length > 0 && <div className="data-management-dir-actions">
      <span>本层共 {directoryCleanable.length} 项可清理</span>
      <button type="button" disabled={crossRootDisabled || selectedInDirectory === directoryCleanable.length}
        title={crossRootDisabled ? crossRootTitle : undefined}
        onClick={() => onToggleDirectoryEntries(root, directoryCleanable, true)}>全选本层可清理</button>
      <button type="button" disabled={selectedInDirectory === 0}
        onClick={() => onToggleDirectoryEntries(root, directoryCleanable, false)}>取消本层选择</button>
    </div>}
    {nested.error && <p role="alert" className="tool-error">目录读取失败：{nested.error.message}</p>}
    {scanError && <p role="alert" className="tool-error">目录统计失败：{scanError}</p>}
    {loadingEntries && <p role="status" className="data-management-empty">{currentPath ? "正在读取目录..." : "正在统计目录..."}</p>}
    {!loadingEntries && visibleEntries.length > 0 ? <ul className="data-management-entry-list" aria-label={`${root.label}条目`}>
      {visibleEntries.map((entry) => {
        const directory = entry.kind === "directory";
        const checked = selectedPaths.has(entry.relative_path);
        const disabled = !checked && selectedRootId !== null && selectedRootId !== root.id;
        const size = knownSize(entry.size_bytes);
        const percent = directorySize > 0 && size !== null ? Math.min(100, size / directorySize * 100) : 0;
        return <li className={`data-management-entry${entry.cleanup_allowed ? " is-cleanable" : " is-protected"}`} key={entry.relative_path}>
          <div className="data-management-entry-main">
            {entry.cleanup_allowed ? <label className="data-management-entry-check" title={disabled ? crossRootTitle : undefined}>
              <input type="checkbox" checked={checked} disabled={disabled} title={disabled ? crossRootTitle : undefined} aria-label={`选择 ${entry.name}`} onChange={(event) => onToggle(root, entry, event.target.checked)} />
            </label> : <span className="data-management-entry-lock" title={entry.cleanup_reason || "只读保护"}><LockKeyhole size={15} aria-label="只读保护" /></span>}
            {directory ? <Folder size={17} aria-hidden="true" /> : <File size={17} aria-hidden="true" />}
            <div className="data-management-entry-label">
              {directory ? <button type="button" className="data-management-entry-open" onClick={() => setCurrentPath(entry.relative_path)}>
                <strong>{entry.name}</strong><ChevronRight size={14} aria-hidden="true" />
              </button> : <strong>{entry.name}</strong>}
              {query ? <span className="data-management-entry-path">{entry.relative_path}</span> : null}
            </div>
          </div>
          <div className="data-management-entry-meta">
            <span className="data-management-entry-size">{formatBytes(entry.size_bytes)}<span className="data-management-entry-size-track" aria-hidden="true"><span style={{ width: `${percent}%` }} /></span></span>
            <span className="data-management-entry-kind">{entry.kind === "directory" ? "目录" : entry.kind === "file" ? "文件" : "特殊文件"}</span>
            <span className={`data-management-entry-status${entry.cleanup_allowed ? " is-cleanable" : " is-protected"}`} title={entry.cleanup_reason || "可清理"}>{statusLabel(entry)}</span>
            <span>{formatDate(entry.modified_at)}</span>
          </div>
        </li>;
      })}
    </ul> : !loadingEntries ? <p className="data-management-empty">{query ? "没有匹配的目录或条目" : "此目录暂无条目"}</p> : null}
    </div>}
  </section>;
}
