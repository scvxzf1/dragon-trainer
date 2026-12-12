import { ArrowRight, Compass, Map, MapPin } from "lucide-react";
import { useContext, useEffect, useId, useLayoutEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Button } from "../../components/ui/Button";
import { OnboardingContext } from "./context";
import type { Progress } from "./storage";
import { useGuidePosition } from "./useGuidePosition";
import type { LocalGuide, TourMode } from "./tours/types";

export function GuideEntry() {
  const guide = useContext(OnboardingContext);
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  const id = useId();
  if (!guide) return null;
  return <>
    <Button
      ref={guide.trigger}
      className="guide-trigger"
      variant="ghost"
      aria-label="使用引导"
      title="使用引导"
      aria-haspopup="menu"
      aria-expanded={Boolean(anchor)}
      aria-controls={anchor ? id : undefined}
      onClick={(event) => setAnchor(anchor ? null : event.currentTarget)}
      onKeyDown={(event) => {
        if (event.key === "ArrowDown") {
          event.preventDefault();
          setAnchor(event.currentTarget);
        }
      }}
    >
      <Compass size={17} aria-hidden="true" /><span>使用引导</span>
    </Button>
    {anchor && createPortal(
      <ModeMenu id={id} anchor={anchor} page={guide.page} progress={guide.progress} close={() => setAnchor(null)}
        start={(mode) => { setAnchor(null); guide.start(mode); }} />,
      document.body,
    )}
  </>;
}

function ModeMenu({ anchor, page, progress, close, start, id }: {
  anchor: HTMLButtonElement;
  page: LocalGuide | null;
  progress: Progress;
  close: () => void;
  start: (mode: TourMode) => void;
  id: string;
}) {
  const { ref, style, side } = useGuidePosition(anchor);
  const ready = Boolean(side);
  const localCompleted = Boolean(page && progress.completedLocalPages.includes(page.id));
  useLayoutEffect(() => {
    if (ready) ref.current?.querySelector("button")?.focus({ preventScroll: true });
  }, [ref, ready]);
  useEffect(() => {
    function outside(event: Event) {
      if (event.target instanceof Node && !anchor.contains(event.target) && !ref.current?.contains(event.target)) close();
    }
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape" || event.defaultPrevented || !ref.current?.getClientRects().length) return;
      event.preventDefault();
      close();
      anchor.focus({ preventScroll: true });
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [ref, anchor, close]);
  return (
    <div id={id} ref={ref} style={style} className="guide-menu guide-surface" role="menu" aria-label="使用引导"
      onKeyDown={(event) => {
        if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const items = event.currentTarget.querySelectorAll<HTMLButtonElement>("button:enabled");
        const last = event.key === "End" || (event.key !== "Home" && document.activeElement === items[0]);
        items[last ? items.length - 1 : 0]?.focus();
      }}>
      <button role="menuitem" onClick={() => start("global")}>
        <Map size={19} />
        <span>
          <span className="guide-menu-head">
            <strong>全局快速引导</strong>
            {progress.globalCompleted && <em className="guide-badge">已完成 · 可重播</em>}
          </span>
          <small>从训练配置开始 · 全部页面与子页面</small>
        </span>
        <ArrowRight size={15} />
      </button>
      <button role="menuitem" disabled={!page} onClick={() => start("local")}>
        <MapPin size={19} />
        <span>
          <span className="guide-menu-head">
            <strong>本页详细引导</strong>
            {localCompleted && <em className="guide-badge">已看过 · 可重播</em>}
          </span>
          <small>{page ? `${page.name} · ${page.steps.length} 步 · 含关联跳转` : "当前页面暂无引导"}</small>
        </span>
        <ArrowRight size={15} />
      </button>
    </div>
  );
}
