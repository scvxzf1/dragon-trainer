export type Point = { x: number; y: number };

const VIEWPORT_PADDING = 8;

function getViewportSize() {
  const doc = document.documentElement;
  return {
    width: doc?.clientWidth || window.innerWidth,
    height: doc?.clientHeight || window.innerHeight,
  };
}

export function clampMenuPosition(anchor: Point, width: number, height: number): Point {
  const { width: viewportWidth, height: viewportHeight } = getViewportSize();
  let x = anchor.x;
  let y = anchor.y;
  if (x + width > viewportWidth - VIEWPORT_PADDING) x = anchor.x - width;
  if (x + width > viewportWidth - VIEWPORT_PADDING) x = viewportWidth - width - VIEWPORT_PADDING;
  if (x < VIEWPORT_PADDING) x = VIEWPORT_PADDING;
  if (y + height > viewportHeight - VIEWPORT_PADDING) y = anchor.y - height;
  if (y + height > viewportHeight - VIEWPORT_PADDING) y = viewportHeight - height - VIEWPORT_PADDING;
  if (y < VIEWPORT_PADDING) y = VIEWPORT_PADDING;
  return { x: Math.round(x), y: Math.round(y) };
}

export function computeSubmenuPosition(triggerRect: DOMRect, subWidth: number, subHeight: number): Point {
  const { width: viewportWidth, height: viewportHeight } = getViewportSize();
  let x = triggerRect.right - 2;
  if (x + subWidth > viewportWidth - VIEWPORT_PADDING) {
    const flipped = triggerRect.left - subWidth + 2;
    x = flipped >= VIEWPORT_PADDING
      ? flipped
      : Math.max(VIEWPORT_PADDING, viewportWidth - subWidth - VIEWPORT_PADDING);
  }
  let y = triggerRect.top - 4;
  if (y + subHeight > viewportHeight - VIEWPORT_PADDING) {
    y = Math.max(VIEWPORT_PADDING, viewportHeight - subHeight - VIEWPORT_PADDING);
  }
  if (y < VIEWPORT_PADDING) y = VIEWPORT_PADDING;
  return { x: Math.round(x), y: Math.round(y) };
}
