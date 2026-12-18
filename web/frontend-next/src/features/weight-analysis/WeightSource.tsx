import { ChevronDown, FileUp, Search, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { formatBytes } from "../data-management/format";
import type { WeightCandidate, WeightSourceValue } from "./api";

export const candidateSource = (item: WeightCandidate): WeightSourceValue => ({
  path: item.abs_path || item.file, file: null, taskId: item.task_id || item.taskId, name: item.name,
});

function scopeName(item: WeightCandidate) {
  return [item.scope_label || item.output_name || "默认输出", item.task_id].filter(Boolean).join(" · ");
}

type CandidateProps = { candidates: WeightCandidate[]; onChange: (value: WeightSourceValue) => void };

function CandidateGroups({ candidates, onChange }: CandidateProps) {
  const groups = new Map<string, WeightCandidate[]>();
  for (const item of candidates.slice(0, 60)) {
    const group = scopeName(item);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group)?.push(item);
  }
  return Array.from(groups, ([group, items]) => <div key={group} role="group" aria-label={group}>
    <strong>{group}</strong>
    {items.map(item => <button key={item.abs_path || item.file} type="button" title={item.abs_path || item.file} onClick={() => onChange(candidateSource(item))}>
      <span>{item.name}</span>
      <small>{formatBytes(item.size_bytes)}{item.mtime_text && ` · ${item.mtime_text}`}</small>
    </button>)}
  </div>);
}

export function RecentWeights({ candidates, onChange, onSecond }: CandidateProps & { onSecond?: CandidateProps["onChange"] }) {
  return <aside className="weight-recent" aria-label="最近权重"><h2>最近权重</h2>
    {candidates.slice(0, 6).map(item => <div className="weight-recent-row" key={`${item.task_id}:${item.abs_path || item.file}`}>
      <button type="button" title={`${item.name}\n${scopeName(item)}`} onClick={() => onChange(candidateSource(item))}>
        <span>{item.name}</span><small>{scopeName(item)}</small><span>设为 A</span>
      </button>
      {onSecond && <button type="button" title={`${item.name} 设为 B`} onClick={() => onSecond(candidateSource(item))}>设为 B</button>}
    </div>)}
    {!candidates.length && <p className="tool-muted">暂无可用权重</p>}
  </aside>;
}

export function WeightSource({ label, source, candidates, truncated, onChange }: CandidateProps & {
  label: string;
  source: WeightSourceValue;
  truncated?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [dragging, setDragging] = useState(false);
  const [rejected, setRejected] = useState<{ source: WeightSourceValue; message: string }>();
  const picker = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const selected = !source.file && source.name;
  const matches = candidates.filter(item => [item.name, item.file, item.abs_path, item.scope_label, item.output_name, item.task_id]
    .join(" ").toLowerCase().includes(search.trim().toLowerCase()));

  useEffect(() => {
    if (!open) return;
    searchInput.current?.focus();
    function dismiss(event: PointerEvent) {
      if (event.target instanceof Node && !picker.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [open]);

  function acceptFile(file?: File) {
    if (!file) return;
    const supportedExtensions = [".safetensors", ".pt", ".pth", ".bin", ".ckpt"];
    const extension = file.name.toLowerCase().match(/\.[^.]+$/)?.[0] || "（无扩展名）";
    const message = !supportedExtensions.includes(extension) ? `不支持扩展名 ${extension}；允许格式：${supportedExtensions.join("、")}`
      : file.size > 512 * 1024 * 1024 ? "文件超过 512 MiB，无法上传分析" : "";
    const next = { path: message ? "" : file.name, file: message ? null : file };
    setRejected(message ? { source: next, message } : undefined);
    onChange(next);
    setOpen(false);
  }

  return <div className="weight-source">
    <div className="weight-source-title"><strong>{label}</strong><span title={source.taskId}>{source.file ? "本地文件" : source.taskId || (selected ? "已保存权重" : source.path ? "服务端路径" : "未选择")}</span></div>
    <div className="weight-picker" ref={picker}>
      <button ref={trigger} type="button" className="weight-picker-trigger" aria-label={`${label}选择已有权重`} aria-expanded={open} aria-haspopup="dialog" onClick={() => setOpen(!open)}>
        <span>{selected || "选择已有权重"}</span><ChevronDown size={16} />
      </button>
      {open && <div className="weight-picker-panel" role="dialog" aria-label={`${label}权重列表`} onKeyDown={(event) => { if (event.key === "Escape") { setOpen(false); trigger.current?.focus(); } }}>
        {(truncated || matches.length > 60) && <p className="tool-muted">列表已截断，可搜索已加载的权重或直接输入路径。</p>}
        <div className="weight-picker-search"><Search size={16} /><input ref={searchInput} aria-label={`搜索${label}权重`} value={search}
          onKeyDown={event => { if (event.key === "Enter") event.preventDefault(); }}
          onChange={(event) => setSearch(event.target.value)} placeholder="搜索文件名或路径" /></div>
        <div className="weight-picker-options"><CandidateGroups candidates={matches} onChange={value => { onChange(value); setOpen(false); setSearch(""); }} />
          {!matches.length && <p>{candidates.length ? "没有匹配的权重" : "暂无可选权重"}</p>}
        </div>
      </div>}
    </div>
    <div className="weight-source-path"><input aria-label={`${label}路径`} value={source.path} onChange={event => onChange({ path: event.target.value, file: null })} placeholder="或输入服务端权重路径" />{source.path && <button type="button" className="weight-source-clear" title={`清除${label}`} aria-label={`清除${label}`} onClick={() => onChange({ path: "", file: null })}><X size={15} /></button>}</div>
    <div className={`weight-upload${dragging ? " is-dragging" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files[0]); }}>
      <input ref={input} className="weight-file-input" type="file" accept=".safetensors,.pt,.pth,.bin,.ckpt" aria-label={`上传${label}文件`} tabIndex={-1} onChange={(event) => { acceptFile(event.target.files?.[0]); event.target.value = ""; }} />
      <button type="button" title="选择或拖入 .safetensors、.pt、.pth、.bin 或 .ckpt 文件" onClick={() => input.current?.click()}><FileUp size={16} />选择本地文件</button>
    </div>
    {rejected?.source === source && <p role="alert" className="tool-error">{rejected.message}</p>}
  </div>;
}
