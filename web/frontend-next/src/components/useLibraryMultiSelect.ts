import { isShortcutInput, matchesShortcutEvent, useShortcutBinding, type ShortcutId } from "../app/shortcuts";
import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent } from "react";

type Modifiers = Pick<MouseEvent, "shiftKey" | "ctrlKey" | "metaKey">;
export function isMultiSelectModifier(event: Modifiers) {
  return Boolean(event.shiftKey || event.ctrlKey || event.metaKey);
}

export function computeVisibleRange(visible: string[], anchor: string | null | undefined, target: string) {
  const start = anchor ? visible.indexOf(anchor) : -1;
  const end = visible.indexOf(target);
  return start < 0 || end < 0 ? [target] : visible.slice(Math.min(start, end), Math.max(start, end) + 1);
}

function useSelectionModifiers(onEscape: () => void, clearShortcutId?: ShortcutId) {
  const binding = useShortcutBinding(clearShortcutId ?? "history.clear_selection");
  const clearKey = clearShortcutId ? binding : "Escape";
  const [shiftPressed, setShift] = useState(false);
  const [modifierPressed, setModifier] = useState(false);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      setShift(event.shiftKey || (event.type === 'keydown' && event.key === 'Shift'));
      setModifier(isMultiSelectModifier(event) || (event.type === 'keydown' && ['Shift','Control','Meta'].includes(event.key)));
      if (event.type === 'keydown' && matchesShortcutEvent(event, clearKey) && !event.defaultPrevented && (event.key === 'Escape' || !isShortcutInput(event.target)) && !document.querySelector('[role="dialog"], [role="alertdialog"]')) onEscape();
    }
    const reset = () => { setShift(false); setModifier(false); };
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKey);
    window.addEventListener('blur', reset);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('keyup', onKey);
      window.removeEventListener('blur', reset);
    };
  }, [onEscape, clearKey]);
  return { shiftPressed, modifierPressed };
}

type SelectionOptions = {
  clearShortcutId?: ShortcutId;
  allFilePaths: string[]; visibleFilePaths: string[]; selectedPath?: string; menuOpen: boolean;
  onSelect: (path: string) => void; selectionMode?: 'toggle-only' | 'point-and-range';
  selectedPaths?: string[]; onSelectedPathsChange?: (paths: string[]) => void;
};

export function useLibraryMultiSelect({ allFilePaths, visibleFilePaths, selectedPath, menuOpen, onSelect,
  selectionMode = 'toggle-only', clearShortcutId, selectedPaths, onSelectedPathsChange }: SelectionOptions) {
  const ranges = selectionMode === 'point-and-range';
  const [localPaths, setLocal] = useState<string[]>([]);
  const all = useMemo(() => new Set(allFilePaths), [allFilePaths]);
  const visible = useMemo(() => new Set(visibleFilePaths), [visibleFilePaths]);
  const rawPaths = selectedPaths ?? localPaths;
  const multiSelectedPaths = useMemo(() => rawPaths.filter(p => all.has(p)), [rawPaths, all]);
  const multiSelectedSet = useMemo(() => new Set(multiSelectedPaths), [multiSelectedPaths]);
  const latest = useRef(multiSelectedPaths);
  latest.current = multiSelectedPaths;
  const [anchorPath, setAnchor] = useState<string | null>(null);
  const [hoveredPath, setHoveredPath] = useState<string | null>(null);
  const focus = selectedPath && visible.has(selectedPath) ? selectedPath : null;
  const effectiveAnchor = anchorPath && visible.has(anchorPath) ? anchorPath : focus ?? multiSelectedPaths.filter(p => visible.has(p)).at(-1);
  const write = useCallback((paths: string[]) => {
    latest.current = paths;
    if (selectedPaths === undefined) setLocal(paths);
    onSelectedPathsChange?.(paths);
    return paths;
  }, [selectedPaths, onSelectedPathsChange]);
  const clearSelection = useCallback(() => { setAnchor(null); write([]); }, [write]);
  const escape = useCallback(() => { if (!menuOpen && latest.current.length) clearSelection(); }, [menuOpen, clearSelection]);
  const modifiers = useSelectionModifiers(escape, clearShortcutId);
  const ordered = (paths: string[]) => { const set = new Set(paths); return allFilePaths.filter(key => set.has(key)); };
  const base = () => latest.current.length ? latest.current : focus ? [focus] : [];
  function togglePath(path: string, checkbox = false) {
    const current = latest.current;
    const next = current.includes(path) ? current.filter(p => p !== path) : [...current, path];
    if (ranges) setAnchor(path);
    if (!checkbox && !current.length && focus && focus !== path) return write([focus, path]);
    return write(!ranges && current.includes(path) && next.length === 1 && next[0] === selectedPath ? [] : next);
  }
  function selectRange(target: string, additive: boolean) {
    const range = computeVisibleRange(visibleFilePaths, effectiveAnchor, target);
    setAnchor(effectiveAnchor ?? target);
    return write(additive ? ordered([...base(), ...range]) : range);
  }
  function toggleCheckbox(path: string, event?: Modifiers) {
    return ranges && event?.shiftKey ? selectRange(path, event.ctrlKey || event.metaKey) : togglePath(path, true);
  }
  function handleItemClick(path: string, event: ReactMouseEvent<HTMLButtonElement>) {
    if (isMultiSelectModifier(event)) {
      event.preventDefault();
      if (ranges && event.shiftKey) selectRange(path, event.ctrlKey || event.metaKey);
      else togglePath(path);
    } else {
      if (latest.current.length) write([]);
      if (ranges) setAnchor(path);
      onSelect(path);
    }
  }
  function resolveContextTargets(path: string, additive: boolean | Modifiers = false) {
    if (multiSelectedSet.has(path) && (ranges || latest.current.length > 1)) return ordered(latest.current);
    if (typeof additive !== 'boolean' && ranges && additive.shiftKey) return selectRange(path, additive.ctrlKey || additive.metaKey);
    if (typeof additive === 'boolean' ? additive : isMultiSelectModifier(additive)) {
      const targets = ordered([...base(), path]);
      if (targets.length > 1) return write(targets);
    }
    if (latest.current.length) clearSelection();
    return [path];
  }
  const hoveredRangeSet = new Set(ranges && modifiers.shiftPressed && hoveredPath && visible.has(hoveredPath) && effectiveAnchor
    ? computeVisibleRange(visibleFilePaths, effectiveAnchor, hoveredPath) : []);
  return { multiSelectedPaths, multiSelectedSet, isMultiSelectActive: !!multiSelectedPaths.length, ...modifiers,
    effectiveAnchor, hoveredRangeSet, setHoveredPath, togglePath, toggleCheckbox, clearSelection, handleItemClick, resolveContextTargets,
    selectAllVisible: () => write([...visibleFilePaths]), invertVisible: () => write(visibleFilePaths.filter(p => !multiSelectedSet.has(p))),
    handleItemMouseDown: (event: ReactMouseEvent) => { if (isMultiSelectModifier(event)) event.preventDefault(); },
  };
}
