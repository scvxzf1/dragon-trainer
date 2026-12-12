import { useLayoutEffect, useRef, useState } from "react";
import { placeCard, visibleBox, type Box } from "./placement";

type Layout = ReturnType<typeof placeCard> & { target: Box | null };

function sameBox(first: Box | null, second: Box | null) {
  return first?.left === second?.left && first?.top === second?.top &&
    first?.width === second?.width && first?.height === second?.height;
}

function findAnchor(anchor: string | HTMLElement) {
  if (typeof anchor !== "string") return anchor;
  const candidates = document.querySelectorAll<HTMLElement>(`[data-guide="${anchor}"]`);
  return Array.from(candidates).find((node) => node.getClientRects().length > 0 &&
    node.checkVisibility?.({ checkVisibilityCSS: true }) !== false) ?? null;
}

function viewportBox(card: HTMLElement) {
  const visual = window.visualViewport;
  const width = visual?.width ?? document.documentElement.clientWidth;
  const height = visual?.height ?? window.innerHeight;
  card.style.maxWidth = `${Math.max(0, width - 24)}px`;
  card.style.maxHeight = `${Math.max(0, height - 24)}px`;
  return { width, height, left: visual?.offsetLeft ?? 0, top: visual?.offsetTop ?? 0 };
}

export function useGuidePosition(anchor: string | HTMLElement) {
  const ref = useRef<HTMLDivElement>(null);
  const [layout, setLayout] = useState<Layout | null>(null);

  useLayoutEffect(() => {
    const card = ref.current;
    if (!card) return;
    let frame = 0;
    let allowScroll = typeof anchor === "string";
    let element: HTMLElement | null = null;
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(measure);
    };
    const resize = new ResizeObserver(schedule);
    const mutations = new MutationObserver(schedule);
    const workspace = document.getElementById("root") ?? document.body;
    mutations.observe(workspace, {
      childList: true, subtree: true, attributes: true,
      attributeFilter: ["class", "style", "hidden", "open", "data-guide", "data-expanded"],
    });
    resize.observe(card);
    resize.observe(workspace);

    function measure() {
      frame = 0;
      if (!card) return;
      const viewport = viewportBox(card);
      const found = findAnchor(anchor);
      if (found !== element) {
        if (element) resize.unobserve(element);
        element = found;
        if (element) resize.observe(element);
      }
      if (allowScroll && element && element.offsetWidth && element.offsetHeight) {
        allowScroll = false;
        element.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
      const target = element && visibleBox(element, viewport);
      const next = placeCard(target, card.getBoundingClientRect(), viewport);
      setLayout((old) => old && sameBox(old.target, target) && old.side === next.side &&
        old.top === next.top && old.left === next.left ? old : { ...next, target });
    }

    const deadline = window.setTimeout(() => { allowScroll = false; }, 800);
    window.addEventListener("resize", schedule);
    window.addEventListener("scroll", schedule, true);
    window.visualViewport?.addEventListener("resize", schedule);
    window.visualViewport?.addEventListener("scroll", schedule);
    workspace.addEventListener("animationend", schedule, true);
    workspace.addEventListener("transitionend", schedule, true);
    measure();
    schedule();
    return () => {
      clearTimeout(deadline);
      cancelAnimationFrame(frame);
      resize.disconnect();
      mutations.disconnect();
      window.removeEventListener("resize", schedule);
      window.removeEventListener("scroll", schedule, true);
      window.visualViewport?.removeEventListener("resize", schedule);
      window.visualViewport?.removeEventListener("scroll", schedule);
      workspace.removeEventListener("animationend", schedule, true);
      workspace.removeEventListener("transitionend", schedule, true);
    };
  }, [anchor]);

  const style = layout ? { left: layout.left, top: layout.top } : { visibility: "hidden" as const };
  return { ref, style, target: layout?.target, side: layout?.side };
}
