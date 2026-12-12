import { Compass } from "lucide-react";
import { useEffect, useRef } from "react";
import { Button } from "../../components/ui/Button";
import type { TourMode } from "./tours/types";

export function WelcomeCard({ start, dismiss }: {
  start: (mode: TourMode) => void;
  dismiss: () => void;
}) {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape" && !event.defaultPrevented && ref.current?.getClientRects().length) dismiss();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dismiss]);

  return (
    <section ref={ref} className="guide-welcome guide-surface" aria-label="欢迎使用 Dragon Trainer">
      <div className="guide-row">
        <Compass size={18} aria-hidden="true" />
        <strong>欢迎使用 Dragon Trainer</strong>
        <Button variant="ghost" onClick={dismiss}>暂不需要</Button>
      </div>
      <p>全局引导快速走览全部页面与子页，本页引导聚焦当前界面与关联跳转；随时可在导航栏「使用引导」重开。</p>
      <div className="guide-row">
        <Button onClick={() => start("global")}>全局快速引导</Button>
        <Button variant="outline" onClick={() => start("local")}>本页详细引导</Button>
      </div>
    </section>
  );
}
