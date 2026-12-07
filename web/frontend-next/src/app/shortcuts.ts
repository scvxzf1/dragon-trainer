import { useEffect, useRef, useSyncExternalStore } from "react";

export const SHORTCUT_PAGES = {
  mask_editor: "蒙版编辑", training_config: "训练配置", dataset_viewer: "数据集与预览",
  history: "历史任务与样张", monitor: "当前监控",
} as const;
type ShortcutPage = keyof typeof SHORTCUT_PAGES;
export type ShortcutOverrides = Record<string, string>;
const entries = [
  ["mask_editor.prev_image", "上一张图片", "ArrowLeft, ArrowUp"],
  ["mask_editor.next_image", "下一张图片", "ArrowRight, ArrowDown"],
  ["mask_editor.tool_brush", "切换画笔", "B"],
  ["mask_editor.tool_eraser", "切换橡皮擦", "E"],
  ["mask_editor.tool_pan", "切换平移", "H"],
  ["mask_editor.brush_smaller", "缩小笔刷", "["],
  ["mask_editor.brush_larger", "放大笔刷", "]"],
  ["mask_editor.undo", "撤销绘制", "Mod+Z"],
  ["mask_editor.redo", "重做绘制", "Mod+Shift+Z, Mod+Y"],
  ["mask_editor.save", "保存当前蒙版", "Mod+S"],
  ["mask_editor.fit_canvas", "适应画布", "0"],
  ["training_config.save", "保存配置", "Mod+S"],
  ["training_config.toggle_library", "展开或收起配置库", "Mod+B"],
  ["dataset_viewer.prev_image", "大图预览 · 上一张", "ArrowLeft, ArrowUp", "viewer"],
  ["dataset_viewer.next_image", "大图预览 · 下一张", "ArrowRight, ArrowDown", "viewer"],
  ["dataset_viewer.subset_move_up", "上移子集", "Alt+ArrowUp", "subset"],
  ["dataset_viewer.subset_move_down", "下移子集", "Alt+ArrowDown", "subset"],
  ["history.sample_prev_page", "样张列表 · 上一页", "ArrowLeft", "gallery"],
  ["history.sample_next_page", "样张列表 · 下一页", "ArrowRight", "gallery"],
  ["history.dialog_prev_sample", "样张大图 · 上一张", "ArrowLeft", "dialog"],
  ["history.dialog_next_sample", "样张大图 · 下一张", "ArrowRight", "dialog"],
  ["history.clear_selection", "退出分组多选", "Escape", "list"],
  ["monitor.sample_prev_page", "最新样张 · 上一页", "ArrowLeft"],
  ["monitor.sample_next_page", "最新样张 · 下一页", "ArrowRight"],
] as const;
export type ShortcutId = typeof entries[number][0];
export const SHORTCUT_DEFINITIONS = entries.map(([id, label, binding, scope]) => ({
  id, label, binding, scope, page: id.split(".")[0] as ShortcutPage,
}));
const defaults = Object.fromEntries(entries.map(([id, , binding]) => [id, binding]));
export function normalizeShortcutOverrides(raw: unknown): ShortcutOverrides {
  if (!raw || typeof raw !== "object") return {};
  return Object.fromEntries(Object.entries(raw).filter(([id, value]) =>
    Object.hasOwn(defaults, id) && typeof value === "string" && value !== defaults[id]).sort(([a], [b]) => a.localeCompare(b)));
}
export function resolveShortcutBinding(id: ShortcutId, overrides: ShortcutOverrides): string {
  return overrides[id] ?? defaults[id];
}
function resolveAllShortcuts(overrides: ShortcutOverrides) { return { ...defaults, ...overrides }; }
export function setShortcutOverride(overrides: ShortcutOverrides, id: ShortcutId, binding: string) {
  return normalizeShortcutOverrides({ ...overrides, [id]: binding });
}
export function resetShortcutItem(overrides: ShortcutOverrides, id: ShortcutId) {
  return setShortcutOverride(overrides, id, defaults[id]);
}
export function resetShortcutPage(overrides: ShortcutOverrides, page: string) {
  return Object.fromEntries(Object.entries(overrides).filter(([id]) => !id.startsWith(`${page}.`)));
}
export function countPageOverrides(overrides: ShortcutOverrides, page: string) {
  return Object.keys(overrides).filter(id => id.startsWith(`${page}.`)).length;
}
export function recordShortcutFromEvent(event: KeyboardEvent): string | null {
  if (event.isComposing || event.keyCode === 229 || ['Shift','Meta','Alt','Control','Dead','Unidentified','Process','AltGraph'].includes(event.key)) return null;
  let key = event.key;
  if (/^Key[A-Z]$/.test(event.code)) key = event.code.slice(3);
  else if (/^Digit\d$/.test(event.code)) key = event.code.slice(5);
  else if (event.code === 'BracketLeft') key = '[';
  else if (event.code === 'BracketRight') key = ']';
  else if (key.length === 1) key = key.toUpperCase();
  if (key === ',') key = 'Comma';
  if (key === '+') key = 'Plus';
  if (key === ' ') key = 'Space';
  if (!key || key === 'Tab') return null;
  return [event.ctrlKey || event.metaKey ? 'Mod' : '', event.altKey ? 'Alt' : '', event.shiftKey ? 'Shift' : '', key].filter(Boolean).join('+');
}
const chords = (binding: string) => binding.split(',').map(key => key.trim()).filter(Boolean);
export function matchesShortcutEvent(event: KeyboardEvent, binding: string) {
  const chord = recordShortcutFromEvent(event);
  return chord !== null && chords(binding).includes(chord);
}
export function isShortcutInput(target: EventTarget | null) {
  return target instanceof Element && Boolean(target.closest('input,textarea,select,[contenteditable]:not([contenteditable="false"]),[role="tab"]'));
}
function formatShortcutChords(binding: string) {
  const labels: Record<string,string> = { Mod: /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl', ArrowLeft:'←', ArrowRight:'→', ArrowUp:'↑', ArrowDown:'↓', Escape:'Esc', Comma:',', Plus:'+' };
  return chords(binding).map(chord => chord.split('+').map(key => labels[key] ?? key));
}
export function formatShortcutText(binding: string) { return formatShortcutChords(binding).map(parts => parts.join('+')).join(' / ') || '未绑定'; }
export function findShortcutConflicts(overrides: ShortcutOverrides) {
  const conflicts: Record<string, string[]> = {};
  for (const item of SHORTCUT_DEFINITIONS) {
    const keys = chords(resolveShortcutBinding(item.id, overrides));
    const others = SHORTCUT_DEFINITIONS.filter(other => other.id !== item.id && other.page === item.page && other.scope === item.scope && chords(resolveShortcutBinding(other.id, overrides)).some(key => keys.includes(key)));
    if (others.length) conflicts[item.id] = others.map(other => other.label);
  }
  return conflicts;
}
let active: ShortcutOverrides = {};
const listeners = new Set<() => void>();
function subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; }
const getActiveShortcutOverrides = () => active;
export function syncShortcutsFromSettings(raw: unknown) {
  const next = normalizeShortcutOverrides(raw);
  if (JSON.stringify(next) === JSON.stringify(active)) return;
  active = next;
  listeners.forEach(notify => notify());
}
const useActiveShortcuts = () => useSyncExternalStore(subscribe, getActiveShortcutOverrides);
export function useShortcutBinding(id: ShortcutId) { return resolveShortcutBinding(id, useActiveShortcuts()); }

/** A page owns its shortcuts only while interactive and outside modal dialogs. */
export function usePageShortcuts(actions: Partial<Record<ShortcutId, (() => void) | false>>) {
  const bindings = resolveAllShortcuts(useActiveShortcuts());
  const latest = useRef({ actions, bindings });
  latest.current = { actions, bindings };
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.defaultPrevented || document.querySelector('[role="dialog"], [role="alertdialog"], [role="menu"]')) return;
      const { actions, bindings } = latest.current;
      for (const [id, action] of Object.entries(actions)) {
        if (!action || !matchesShortcutEvent(event, bindings[id])) continue;
        if (isShortcutInput(event.target) && !(id.endsWith('.save') && (event.ctrlKey || event.metaKey))) continue;
        event.preventDefault();
        if (!event.repeat || !id.endsWith('.save')) action();
        return;
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  return bindings;
}
