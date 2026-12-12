import { ArrowLeft, ArrowRight, ArrowUpRight, Check, ChevronDown, Compass, List, MapPin } from "lucide-react";
import { useId, useLayoutEffect, useRef, useState } from "react";
import { pageNames, type PagePath } from "../../app/navigation";
import { isShortcutInput } from "../../app/shortcuts";
import { Button } from "../../components/ui/Button";
import { trapDialogFocus } from "../dataset-editor/trapDialogFocus";
import { globalSteps } from "./tours/global";
import type { LocalGuide, TourMode } from "./tours/types";
import { useGuidePosition } from "./useGuidePosition";

type Props = {
  mode: TourMode;
  page: LocalGuide;
  index: number;
  select: (index: number) => void;
  switchToLocal: () => void;
  close: (completed: boolean) => void;
  visit: (path: PagePath, continueGuide: boolean) => void;
};

function Directory({ index, select, canDiveLocal, switchToLocal }: Pick<Props, "index" | "select" | "switchToLocal"> & {
  canDiveLocal: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const id = useId();
  return <div className="guide-directory">
    <div className="guide-directory-bar">
      <button aria-expanded={expanded} aria-controls={expanded ? id : undefined} onClick={() => setExpanded(!expanded)}>
        <List size={15} />步骤目录<ChevronDown size={14} />
      </button>
      {canDiveLocal && (
        <button className="guide-dive-local" title="切换到当前页的详细引导" onClick={switchToLocal}>
          <MapPin size={14} aria-hidden="true" />深入本页
        </button>
      )}
    </div>
    {expanded && <ol id={id} aria-label="步骤目录">
      {globalSteps.map((item, position) => (
        <li key={item.target}>
          <button aria-current={position === index ? "step" : undefined} onClick={() => {
            setExpanded(false);
            select(position);
          }}>
            <span>{position + 1}</span>{item.title}
          </button>
        </li>
      ))}
    </ol>}
  </div>;
}

function RelatedPages({ page, focusRelated, visit }: Pick<Props, "page" | "visit"> & {
  focusRelated?: PagePath[];
}) {
  const [onlyVisit, setOnlyVisit] = useState(false);
  const recommended = new Set(focusRelated ?? []);
  return <section aria-label="关联界面" className="guide-related">
    <div className="guide-row">
      <strong>关联界面</strong>
      <label>
        <input type="checkbox" checked={onlyVisit} onChange={(event) => setOnlyVisit(event.target.checked)} />
        仅前往该页
      </label>
    </div>
    <div className="guide-chips">
      {page.related.map((path) => (
        <button
          key={path}
          aria-label={pageNames[path]}
          data-recommended={recommended.has(path) ? "true" : undefined}
          title={onlyVisit ? "仅前往该页" : "前往并继续引导"}
          onClick={() => visit(path, !onlyVisit)}
        >
          {pageNames[path]}<ArrowUpRight size={13} aria-hidden="true" />
        </button>
      ))}
    </div>
  </section>;
}

export function TourDialog({ mode, page, index, select, switchToLocal, close, visit }: Props) {
  const global = mode === "global";
  const steps = global ? globalSteps : page.steps;
  const { target: anchor, title, body, focusRelated } = steps[index];
  const { ref, style, target, side } = useGuidePosition(anchor);
  const ready = Boolean(side);
  const last = index === steps.length - 1;
  const name = global ? "全局快速引导" : "本页详细引导";
  const descriptionId = useId();
  const next = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    if (!ready || !ref.current) return;
    ref.current.scrollTop = 0;
    next.current?.focus({ preventScroll: true });
  }, [ref, anchor, ready]);
  useLayoutEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing || !ref.current?.getClientRects().length) return;
      if (event.key === "Tab") return trapDialogFocus(event, ref.current);
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        close(false);
        return;
      }
      if (isShortcutInput(event.target) || event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      event.stopPropagation();
      if (event.key === "ArrowLeft" && index > 0) select(index - 1);
      if (event.key === "ArrowRight" && !last) select(index + 1);
    }
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [ref, close, select, index, last]);
  return (
    <div className="guide-layer" data-guide-target={anchor} data-placement={side ?? "center"}>
      {target && <div className="guide-spotlight" data-guide-spotlight="" style={target} aria-hidden="true" />}
      <div className="guide-dialog guide-surface" role="dialog" aria-modal="true" tabIndex={-1}
        aria-label={name} aria-describedby={descriptionId} ref={ref} style={style}>
        <div className="guide-row guide-meta">
          <Compass size={17} aria-hidden="true" />
          <strong>{name}</strong>
          <span>{index + 1} / {steps.length}</span>
          <Button variant="ghost" aria-label="跳过" title="Esc" onClick={() => close(false)}>跳过</Button>
        </div>
        <div className="guide-progress" aria-hidden="true">
          <span style={{ width: `${100 * (index + 1) / steps.length}%` }} />
        </div>
        <div aria-live="polite" aria-atomic="true" id={descriptionId}>
          {!global && <p className="guide-page">{page.name}</p>}
          <h2>{title}</h2>
          <p>{body}</p>
        </div>
        {global ? <Directory key={index} index={index} select={select} canDiveLocal={index > 0} switchToLocal={switchToLocal} />
          : <RelatedPages key={page.id} page={page} focusRelated={focusRelated} visit={visit} />}
        <footer className="guide-row">
          <Button variant="outline" disabled={!index} onClick={() => select(index - 1)}><ArrowLeft size={15} />上一步</Button>
          <Button ref={next} onClick={() => last ? close(true) : select(index + 1)}>
            {last ? <>完成<Check size={15} /></> : <>下一步<ArrowRight size={15} /></>}
          </Button>
        </footer>
      </div>
    </div>
  );
}
