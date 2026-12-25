import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { create } from "zustand";
import type { HistoryTaskSummary } from "./api";

type HistorySelection = { scope: string | null; selected: string[] };
const useHistorySelection = create<HistorySelection>()(() => ({
  scope: null,
  selected: [],
}));

export function useHistorySelected(scope: string, verifiedTasks?: HistoryTaskSummary[]) {
  const state = useHistorySelection();
  const selected = useMemo(() => {
    if (state.scope !== scope) return [];
    if (!verifiedTasks || !state.selected.length) return state.selected;
    const loadedIds = new Set(verifiedTasks.map((task) => task.id));
    return state.selected.filter((id) => loadedIds.has(id));
  }, [scope, state, verifiedTasks]);

  useEffect(() => {
    if (state.scope === scope && selected.length === state.selected.length) return;
    useHistorySelection.setState((current) =>
      current === state ? { scope, selected } : current,
    );
  }, [scope, selected, state]);
  const setSelected = (value: string[] | ((current: string[]) => string[])) => {
    useHistorySelection.setState((current) => {
      if (current.scope !== scope) return current;
      return { selected: typeof value === "function" ? value(current.selected) : value };
    });
  };
  return { selected, setSelected };
}

export function resetHistorySelection() {
  useHistorySelection.setState({ scope: null, selected: [] });
  useHistoryAnchors.setState({ anchors: {} });
}

const useHistoryAnchors = create<{ anchors: Record<string, string> }>(() => ({ anchors: {} }));

export function rememberHistoryTask(search: string, id: string) {
  useHistoryAnchors.setState(({ anchors }) => ({
    anchors: Object.fromEntries([...Object.entries(anchors).filter(([key]) => key !== search), [search, id]].slice(-30)),
  }));
}

export function useHistoryAnchor(search: string, ready: boolean) {
  const restored = useRef("");
  const [missing, setMissing] = useState({ search: "", id: "" });
  useEffect(() => {
    const id = new URLSearchParams(search).get("anchor") || useHistoryAnchors.getState().anchors[search];
    if (!ready || !id || restored.current === search) return;
    const frame = requestAnimationFrame(() => {
      const row = Array.from(document.querySelectorAll<HTMLElement>("[data-history-task]")).find((node) => node.dataset.historyTask === id);
      if (!row) { setMissing({ search, id }); return; }
      setMissing({ search, id: "" });
      row.scrollIntoView?.({ block: "center" });
      restored.current = search;
      const anchors = { ...useHistoryAnchors.getState().anchors };
      delete anchors[search];
      useHistoryAnchors.setState({ anchors });
    });
    return () => cancelAnimationFrame(frame);
  }, [search, ready]);
  return ready && missing.search === search ? missing.id : "";
}

export function readStackPages(raw: string | null): Record<string, number> {
  try {
    const value: unknown = JSON.parse(raw || "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return {};
    return Object.fromEntries(Object.entries(value).filter(([, page]) => Number.isSafeInteger(page) && page >= -1));
  } catch { return {}; }
}

export function useHistoryStackState(id: string, defaultOpen = false) {
  const [params, setParams] = useSearchParams();
  const pages = readStackPages(params.get("stacks"));
  const open = Object.hasOwn(pages, id) ? pages[id] >= 0 : defaultOpen;
  const page = Math.max(0, pages[id] ?? 0);
  const update = (value: number | undefined) => setParams((current) => {
    const next = new URLSearchParams(current);
    next.delete("anchor");
    const values = readStackPages(current.get("stacks"));
    if (value === undefined) delete values[id];
    else values[id] = value;
    if (Object.keys(values).length) next.set("stacks", JSON.stringify(values));
    else next.delete("stacks");
    return next;
  }, { replace: true });
  return { open, page, toggle: () => update(open ? (defaultOpen ? -1 : undefined) : 0), setPage: (value: number) => update(value) };
}
