import { ChevronDown } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import type { QueueSnapshot } from './api';

const commands = [
  ['clear-error', 'error', '清理异常记录'],
  ['cancel-waiting', 'queued', '取消全部等待'],
  ['clear-completed', 'done', '清理已完成'],
  ['clear-canceled', 'canceled', '清理已取消'],
] as const;

type Props = {
  counts: NonNullable<QueueSnapshot['summary']>;
  disabled: boolean;
  onSelectAction: (action: typeof commands[number][0]) => void;
};

export function QueueBulkMenu({ counts, disabled, onSelectAction }: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const id = useId();
  const unavailable = disabled || commands.every(([, state]) => !counts[state]);
  useEffect(() => {
    if (!open) return;
    if (unavailable) { setOpen(false); return; }
    panel.current?.querySelector<HTMLButtonElement>('button:enabled')?.focus();
    const outside = (event: PointerEvent) => {
      if (event.target instanceof Node && !root.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener('pointerdown', outside, true);
    return () => document.removeEventListener('pointerdown', outside, true);
  }, [open, unavailable]);

  function close() {
    setOpen(false);
    trigger.current?.focus();
  }

  return <div className="queue-bulk-menu" ref={root}
    onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false); }}
    onKeyDown={event => {
      if (open && event.key === 'Escape') { event.preventDefault(); close(); }
    }}>
    <button type="button" ref={trigger} className="queue-bulk-trigger" disabled={unavailable}
      aria-haspopup="menu" aria-expanded={open && !unavailable} aria-controls={open ? id : undefined}
      onClick={() => setOpen(!open)}
      onKeyDown={event => { if (event.key === 'ArrowDown') { event.preventDefault(); setOpen(true); } }}>
      批量操作 <ChevronDown size={14} aria-hidden="true" />
    </button>
    {open && !unavailable && <div id={id} ref={panel} className="queue-bulk-panel" role="menu" aria-label="队列批量操作"
      onKeyDown={event => {
        const items = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button:enabled'));
        const index = items.indexOf(document.activeElement as HTMLButtonElement);
        const next = { Home: 0, End: items.length - 1, ArrowDown: index + 1, ArrowUp: index - 1 }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        items[(next + items.length) % items.length]?.focus();
      }}>
      {commands.map(([action, state, label]) => <button key={action} type="button" role="menuitem" tabIndex={-1}
        disabled={!counts[state]} data-danger={state === 'error' || undefined}
        onClick={() => { close(); onSelectAction(action); }}>
        {label}<span>{counts[state] ?? 0}</span>
      </button>)}
    </div>}
  </div>;
}
