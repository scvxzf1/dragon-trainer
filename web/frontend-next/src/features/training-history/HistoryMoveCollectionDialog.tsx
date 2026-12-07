import { useRef, useState } from "react";
import { CommandDialog } from "../../components/CommandDialog";

export function HistoryMoveCollectionDialog({ count, collections, busy, onSubmit, onClose }: {
  count: number; collections: string[]; busy: boolean; onSubmit: (group: string) => void; onClose: () => void;
}) {
  const [name, setName] = useState("");
  const input = useRef<HTMLInputElement>(null);
  return <CommandDialog title="移动到集合" onClose={onClose} busy={busy} initialFocusRef={input}>
    <form className="command-form" onSubmit={event => { event.preventDefault(); if (!busy) onSubmit(name.trim()); }}>
      <label>目标集合<input ref={input} value={name} maxLength={48} placeholder="留空为未分类" onChange={event => setName(event.target.value)} /></label>
      <div className="history-move-collection-picks">{["", ...collections].map(group => <button type="button" key={group} aria-pressed={group === name} onClick={() => setName(group)}>{group || "未分类"}</button>)}</div>
      <p>已选 {count} 条记录。同配置关联的全部历史记录会一起调整。</p>
      <div className="toolbar"><button type="button" onClick={onClose}>取消</button><button type="submit" disabled={busy}>确认移动</button></div>
    </form>
  </CommandDialog>;
}
