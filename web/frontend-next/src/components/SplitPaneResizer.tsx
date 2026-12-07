import { useLayoutEffect, useRef, useState, type CSSProperties, type RefObject } from "react";

type SplitPaneConfig = {
  storageKey: string;
  cssVar: string;
  min: number;
  max: number;
};

type SplitPaneControls = {
  workspace: RefObject<HTMLDivElement | null>;
  workspaceStyle: CSSProperties;
  update: (value: number | null) => void;
  persist: () => void;
  percent: number | null;
  config: SplitPaneConfig;
};

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, Math.round(value)));

export function useSplitPaneWidth(workspace: RefObject<HTMLDivElement | null>, config: SplitPaneConfig): SplitPaneControls {
  const [percent, setPercent] = useState<number | null>(() => {
    try {
      const saved = localStorage.getItem(config.storageKey);
      return saved?.trim() && Number.isFinite(Number(saved)) ? clamp(Number(saved), config.min, config.max) : null;
    } catch { return null; }
  });
  const latest = useRef(percent);
  const update = (value: number | null) => {
    latest.current = value === null ? null : clamp(value, config.min, config.max);
    setPercent(latest.current);
  };
  const persist = () => {
    try {
      if (latest.current === null) localStorage.removeItem(config.storageKey);
      else localStorage.setItem(config.storageKey, String(latest.current));
    } catch { /* Width still applies for the current session. */ }
  };
  const workspaceStyle = { [config.cssVar]: percent === null ? undefined : `${percent}%` } as CSSProperties;
  return { workspace, workspaceStyle, update, persist, percent, config };
}

export function SplitPaneResizer({
  controls,
  paneSelector,
  className,
  ariaLabel,
}: {
  controls: SplitPaneControls;
  paneSelector: string;
  className: string;
  ariaLabel: string;
}) {
  const { workspace, update, persist, percent, config } = controls;
  const [measured, setMeasured] = useState((config.min + config.max) / 2);
  useLayoutEffect(() => {
    const outer = workspace.current;
    const pane = outer?.querySelector<HTMLElement>(paneSelector);
    if (!outer || !pane) return;
    const measure = () => {
      const width = outer.getBoundingClientRect().width;
      if (width) setMeasured(clamp(100 * pane.getBoundingClientRect().width / width, config.min, config.max));
    };
    measure();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    observer?.observe(pane);
    observer?.observe(outer);
    window.addEventListener("resize", measure);
    return () => { observer?.disconnect(); window.removeEventListener("resize", measure); };
  }, [workspace, paneSelector, config.min, config.max]);
  const resize = (x: number) => {
    const rect = workspace.current?.getBoundingClientRect();
    if (rect?.width) update((x - rect.left) * 100 / rect.width);
  };
  return <div className={className} role="separator" aria-label={ariaLabel}
    aria-orientation="vertical" aria-valuemin={config.min} aria-valuemax={config.max} aria-valuenow={percent ?? measured}
    tabIndex={0} title="拖动调整宽度，双击恢复默认"
    onPointerDown={(event) => {
      if (event.button !== 0) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      resize(event.clientX);
    }}
    onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) resize(event.clientX); }}
    onPointerUp={persist} onPointerCancel={persist}
    onDoubleClick={() => { update(null); persist(); }}
    onKeyDown={(event) => {
      const step = event.shiftKey ? 5 : 1;
      const current = percent ?? measured;
      const next = { Home: config.min, End: config.max, ArrowLeft: current - step, ArrowRight: current + step }[event.key];
      if (next === undefined) return;
      event.preventDefault(); update(next); persist();
    }} />;
}
