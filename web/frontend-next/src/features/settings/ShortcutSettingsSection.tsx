import { useEffect, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  SHORTCUT_DEFINITIONS, SHORTCUT_PAGES, countPageOverrides, findShortcutConflicts, formatShortcutText,
  recordShortcutFromEvent, resetShortcutItem, resetShortcutPage, resolveShortcutBinding, setShortcutOverride,
  type ShortcutId, type ShortcutOverrides,
} from '../../app/shortcuts';
import './ShortcutSettings.css';

export function ShortcutSettingsSection({ id, value, onChange }: {
  id: string; value: ShortcutOverrides; onChange: (next: ShortcutOverrides) => void;
}) {
  const [pageFilter, setPageFilter] = useState('');
  const [recording, setRecording] = useState<ShortcutId | null>(null);
  const conflicts = findShortcutConflicts(value);
  useEffect(() => {
    if (!recording) return;
    function capture(event: KeyboardEvent) {
      if (event.key === 'Tab') { setRecording(null); return; }
      event.preventDefault();
      event.stopPropagation();
      if (event.repeat || event.isComposing || !recording) return;
      if (event.key === 'Escape') { setRecording(null); return; }
      const binding = ['Backspace','Delete'].includes(event.key) ? '' : recordShortcutFromEvent(event);
      if (binding === null) return;
      onChange(setShortcutOverride(value, recording, binding));
      setRecording(null);
    }
    window.addEventListener('keydown', capture, true);
    return () => window.removeEventListener('keydown', capture, true);
  }, [recording, value, onChange]);
  const count = Object.keys(value).length;
  return <section className="settings-section settings-group-card shortcut-settings" id={id}>
    <header className="shortcut-section-head"><div><h2>快捷键</h2><small>点击按键即可重新录制。保存设置后生效。</small></div>
      <button type="button" disabled={!count} onClick={() => onChange({})}>恢复全部快捷键{count ? `（${count}）` : ''}</button>
    </header>
    <div className="shortcut-filters" role="group" aria-label="按页面筛选快捷键">
      {Object.entries({ '': '全部页面', ...SHORTCUT_PAGES }).map(([page, name]) => {
        const changed = countPageOverrides(value, page);
        return <button type="button" aria-pressed={pageFilter === page} key={page} onClick={() => setPageFilter(page)}>{name}{changed > 0 && ` · ${changed}`}</button>;
      })}
    </div>
    {Object.entries(SHORTCUT_PAGES).filter(([page]) => !pageFilter || page === pageFilter).map(([page, name]) => {
      const changed = countPageOverrides(value, page);
      return <div key={page} className="shortcut-page-group">
        <header><h3>{name}</h3>{changed > 0 && <small>已改 {changed} 项</small>}
          <button type="button" aria-label={`恢复「${name}」全部默认快捷键`} disabled={!changed} onClick={() => onChange(resetShortcutPage(value, page))}>恢复本页默认</button>
        </header>
        {SHORTCUT_DEFINITIONS.filter(item => item.page === page).map(item => <div key={item.id} className="shortcut-item">
          <div><span>{item.label}</span>{item.id in value && <small>已自定义</small>}
            {conflicts[item.id] && <strong className="shortcut-conflict">与「{conflicts[item.id].join('、')}」冲突，请更换按键后保存</strong>}
          </div>
          <button type="button" aria-label={`录制「${item.label}」快捷键`} aria-pressed={recording === item.id}
            onClick={() => setRecording(item.id)} onBlur={() => setRecording(null)}>
            {recording === item.id ? '请按键 · Esc 取消，退格禁用' : <kbd>{formatShortcutText(resolveShortcutBinding(item.id, value))}</kbd>}
          </button>
          <button type="button" aria-label={`恢复「${item.label}」默认快捷键`} title={`恢复默认（${formatShortcutText(item.binding)}）`}
            disabled={!(item.id in value)} onClick={() => onChange(resetShortcutItem(value, item.id))}><RotateCcw size={14} /></button>
        </div>)}
      </div>;
    })}
  </section>;
}
