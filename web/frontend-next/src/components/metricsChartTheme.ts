export function readCssToken(style: CSSStyleDeclaration, token: string, fallback: string) {
  return style.getPropertyValue(token).trim() || fallback;
}

export function chartTooltipTheme(style: CSSStyleDeclaration) {
  const borderColor = readCssToken(style, "--line-strong", "#64748b");
  return {
    backgroundColor: readCssToken(style, "--surface-elevated", readCssToken(style, "--surface", "#fff")),
    borderColor, borderWidth: 1, padding: [8, 12], transitionDuration: 0,
    textStyle: { color: readCssToken(style, "--ink", "#1a1d23"), fontSize: 12 },
    extraCssText: "border-radius:8px;box-shadow:0 8px 24px rgb(0 0 0 / 0.28)",
    axisPointer: { type: "line", lineStyle: { color: borderColor, width: 1, type: "dashed" } },
  };
}

export function chartAreaGradient(color: string) {
  const rgb = /^#[\da-f]{6}$/i.test(color) ? [1, 3, 5].map(start => parseInt(color.slice(start, start + 2), 16)).join(",") : color.match(/^rgb\(([\d.,\s]+)\)$/)?.[1] ?? "100,116,139";
  return { type: "linear", x: 0, y: 0, x2: 0, y2: 1, colorStops: [
    { offset: 0, color: `rgba(${rgb},0.22)` }, { offset: 1, color: `rgba(${rgb},0.02)` },
  ] };
}

export function isMultiDaySpan(data: [number, number][]) {
  return data.length > 1 && new Date(data[0][0]).toDateString() !== new Date(data[data.length - 1][0]).toDateString();
}
export function formatTimeAxisTick(value: number, multiDay: boolean) {
  const d = new Date(value), pad = (n: number) => String(n).padStart(2, "0");
  const time = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  return multiDay ? `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${time}` : `${time}:${pad(d.getSeconds())}`;
}
export function findNearestFiniteX(data: [number, number][], targetX: number) {
  let nearest: number | undefined, distance = Infinity;
  for (const [x, y] of data) {
    const diff = Math.abs(x - targetX);
    if (Number.isFinite(y) && diff < distance) { distance = diff; nearest = x; }
  }
  return nearest;
}
