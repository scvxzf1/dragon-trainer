export type Size = { width: number; height: number };
export type Box = Size & { left: number; top: number };
type Viewport = Size & { left?: number; top?: number };
const margin = 12;
const gap = 16;

export function visibleBox(element: HTMLElement, viewport: Viewport): Box | null {
  if (!element.isConnected || element.closest("[hidden]") ||
    element.checkVisibility?.({ checkOpacity: true, checkVisibilityCSS: true }) === false) return null;
  const rect = element.getBoundingClientRect();
  const originX = viewport.left ?? 0;
  const originY = viewport.top ?? 0;
  let left = Math.max(originX, rect.left);
  let top = Math.max(originY, rect.top);
  let right = Math.min(originX + viewport.width, rect.right);
  let bottom = Math.min(originY + viewport.height, rect.bottom);
  for (let parent = element.parentElement; parent && parent !== document.body; parent = parent.parentElement) {
    const style = getComputedStyle(parent);
    if (style.overflowX === "visible" && style.overflowY === "visible") continue;
    const bounds = parent.getBoundingClientRect();
    if (style.overflowX !== "visible") {
      left = Math.max(left, bounds.left);
      right = Math.min(right, bounds.right);
    }
    if (style.overflowY !== "visible") {
      top = Math.max(top, bounds.top);
      bottom = Math.min(bottom, bounds.bottom);
    }
  }
  if (right <= left || bottom <= top) return null;
  return { left, top, width: right - left, height: bottom - top };
}

export function placeCard(target: Box | null, card: Size, viewport: Viewport) {
  const originX = viewport.left ?? 0;
  const originY = viewport.top ?? 0;
  const maxLeft = originX + viewport.width - margin - card.width;
  const maxTop = originY + viewport.height - margin - card.height;
  let left = originX + (viewport.width - card.width) / 2;
  let top = originY + (viewport.height - card.height) / 2;
  let side = "center";
  if (target) {
    const right = target.left + target.width;
    const bottom = target.top + target.height;
    const middleX = target.left + (target.width - card.width) / 2;
    const middleY = target.top + (target.height - card.height) / 2;
    const options: [string, number, number, number][] = [
      ["bottom", middleX, bottom + gap, maxTop - bottom - gap],
      ["top", middleX, target.top - gap - card.height, target.top - originY - gap - card.height - margin],
      ["right", right + gap, middleY, maxLeft - right - gap],
      ["left", target.left - gap - card.width, middleY, target.left - originX - gap - card.width - margin],
    ];
    [side, left, top] = options.reduce((best, option) => option[3] > best[3] ? option : best);
  }
  return {
    side,
    left: Math.max(originX + margin, Math.min(maxLeft, left)),
    top: Math.max(originY + margin, Math.min(maxTop, top)),
  };
}
