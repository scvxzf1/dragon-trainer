import { useEffect, useRef, useState, type MouseEvent } from "react";

function offsetInContainer(section: HTMLElement, container: HTMLElement) {
  let top = 0;
  for (let node: HTMLElement | null = section; node; node = node.offsetParent as HTMLElement | null) {
    if (node === container) return top;
    top += node.offsetTop;
  }
  return 0;
}

const isNarrow = () => window.matchMedia("(max-width: 800px)").matches;

export function useSettingsSectionSpy(sectionCount: number) {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const [activeIndex, setActiveIndex] = useState(0);
  const followingLink = useRef(false);

  useEffect(() => {
    const container = scrollContainerRef.current;
    if (!container || !sectionCount) return;
    const sections = Array.from(container.querySelectorAll<HTMLElement>(".settings-group-card"));
    const nav = container.closest(".settings-layout")?.querySelector(".settings-navigation");
    let frame = 0;
    function update() {
      frame = 0;
      if (!container || followingLink.current) return;
      const narrow = isNarrow();
      const root = narrow ? document.documentElement : container;
      let index = 0;
      if (root.scrollTop > 0 && root.scrollHeight - root.clientHeight - root.scrollTop <= 16) {
        index = sections.length - 1;
      } else {
        const line = narrow ? (nav?.getBoundingClientRect().bottom ?? 0) + 20 : root.scrollTop + 28;
        sections.forEach((section, i) => {
          const top = narrow ? section.getBoundingClientRect().top : offsetInContainer(section, root);
          if (top <= line) index = i;
        });
      }
      setActiveIndex(index);
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    // Two group links can reach the same clamped scroll position near the end.
    // Keep the clicked group current until the reader takes over scrolling.
    const unlock = () => { followingLink.current = false; };
    const onResize = () => { unlock(); schedule(); };
    container.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", onResize);
    const interrupts = ["wheel", "pointerdown", "touchstart", "keydown"];
    interrupts.forEach(type => window.addEventListener(type, unlock, { passive: true }));
    return () => {
      cancelAnimationFrame(frame);
      container.removeEventListener("scroll", schedule);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", onResize);
      interrupts.forEach(type => window.removeEventListener(type, unlock));
    };
  }, [sectionCount]);

  function jumpToSection(event: MouseEvent<HTMLAnchorElement>, index: number) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const container = scrollContainerRef.current;
    const target = container?.querySelector<HTMLElement>(`#settings-group-${index}`);
    if (!container || !target) return;
    event.preventDefault();
    setActiveIndex(index);
    followingLink.current = true;
    const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
    if (isNarrow() || !container.scrollTo) target.scrollIntoView?.({ block: "start", behavior });
    else container.scrollTo({ top: Math.max(0, offsetInContainer(target, container) - 14), behavior });
  }
  return { scrollContainerRef, activeIndex, jumpToSection };
}
