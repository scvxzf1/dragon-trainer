import type { AnalysisRow, CompareGroup, CompareLayerRow, LayerAddress, LayerRow } from "./api";
import { blockOf, diverges, intensity, metricNames, valueText, type Chart, type Scale } from "./heatmap";
import { layerStatus } from "./format";

type CsvRow = Record<string, string | number | boolean | null | undefined>;

function safeLabel(text: string) {
  return text.split(/[/\\]/).pop() || "";
}

export function chartRows(charts: Chart[]): CsvRow[] {
  return charts.flatMap(chart => chart.rows.flat().map(cell => ({
    view: chart.label, branch: cell.branch, block: cell.block, component: cell.component,
    metric: chart.metric, value: cell.value, status: cell.status, failed: cell.failed, layer_count: cell.count,
  })));
}

export function layerRows(label: string, rows: LayerRow[]): CsvRow[] {
  return rows.map(row => ({
    view: label, name: row.original_key || row.name, branch: row.branch || "main", block: blockOf(row), component: row.component,
    status: layerStatus(row), shape: row.shape?.join("x"), rank: row.rank, alpha: row.alpha, fro_norm: row.fro_norm,
    rms: row.rms, contribution: row.contribution, energy_contribution: row.energy_contribution,
    effective_rank: row.spectral?.effective_rank, stable_rank: row.spectral?.stable_rank, rank_90: row.spectral?.rank_90,
    rank_95: row.spectral?.rank_95, top1_energy_ratio: row.spectral?.top1_energy_ratio, rank_utilization: row.spectral?.rank_utilization,
  }));
}

export function groupRows(label: string, rows: AnalysisRow[]): CsvRow[] {
  return rows.map(row => ({ view: label, label: row.label, block: row.block, component: row.component,
    layer_count: row.layer_count, fro_norm: row.fro_norm, contribution: row.contribution }));
}

export function diffRows(rows: (CompareLayerRow | (CompareGroup & LayerAddress))[]): CsvRow[] {
  return rows.map(row => ({
    branch: row.branch, block: blockOf(row), component: row.component, fro_a: row.fro_a, fro_b: row.fro_b,
    norm_delta: row.norm_delta, delta_distance: row.delta_distance, cosine_similarity: row.cosine_similarity,
    ..."match_status" in row ? { name: row.name, match_status: row.match_status, relative_distance: row.relative_distance,
      rms_a: row.rms_a, rms_b: row.rms_b, energy_share_delta: row.energy_share_delta }
      : { label: row.label, matched_count: row.matched_count, only_a: row.only_a, only_b: row.only_b },
  }));
}

function csvField(value: CsvRow[string]) {
  if (typeof value !== "string") return String(value ?? "");
  const text = safeLabel(value);
  const prefix = /^\s*[=+@-]/.test(text) ? "'" : "";
  return `"${prefix}${text.replaceAll('"', '""')}"`;
}

export function exportCsv(rows: CsvRow[]) {
  const keys = Object.keys(rows[0] || {});
  return [keys.join(","), ...rows.map(row => keys.map(key => csvField(row[key])).join(","))].join("\r\n");
}

function escapeXml(text: string) {
  return text.replace(/[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\u{10000}-\u{10ffff}]/gu, "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function svgGrid(chart: Chart, scale: Scale, offset: number, width: number) {
  const { metric, max, label, file, branch, components, rows } = chart;
  const signed = diverges(metric);
  const identity = file.split(" ↔ ").map(safeLabel).join(" ↔ ");
  const title = `${label}热力图 · ${identity} · ${safeLabel(branch)}`;
  const legend = `${metricNames[metric]} · ${scale === "linear" ? "线性" : scale} · ${signed ? valueText(metric, -max) : 0} 至 ${valueText(metric, max)}`;
  const parts = [`<g transform="translate(16 ${offset})">`,
    `<text y="24" font-size="16" font-weight="bold">${escapeXml(title)}</text>`,
    `<rect y="41" width="150" height="12" fill="url(#${signed ? "signed" : "positive"})"/>`,
    `<text x="162" y="52">${escapeXml(legend)} · — 无数据 · ! 失败</text>`,
    `<text y="80">Block</text>`];
  const start = 62;
  components.forEach((component, index) => parts.push(`<text x="${start + index * width + 6}" y="80">${escapeXml(safeLabel(component))}</text>`));
  rows.forEach((row, index) => {
    const top = 90 + index * 32;
    parts.push(`<text y="${top + 21}">${row[0].block}</text>`);
    row.forEach((cell, column) => {
      const left = start + column * width;
      const value = cell.value;
      const fill = value == null ? "#e2e8f0" : signed && value < 0 ? "#dc2626" : "#10b981";
      const opacity = value == null ? 1 : value === 0 ? 0 : (10 + intensity(value, max, scale) * 48) / 100;
      parts.push(`<rect x="${left}" y="${top}" width="${width - 2}" height="30" fill="${fill}" fill-opacity="${opacity}" stroke="${cell.failed ? "#dc2626" : "#cbd5e1"}"/>`,
        `<text x="${left + 6}" y="${top + 21}">${cell.failed ? "! " : ""}${valueText(metric, value)}</text>`);
    });
  });
  return parts.join("") + "</g>";
}

export function exportSvg(charts: Chart[], scale: Scale) {
  const cellWidth = Math.max(116, ...charts.flatMap(chart => chart.components.map(name => name.length * 13 + 16)));
  const width = Math.max(620, ...charts.map(chart => Math.max(100 + chart.components.length * cellWidth, 330 + chart.file.length * 16)));
  let height = 0;
  const content = charts.map(chart => {
    const grid = svgGrid(chart, scale, height, cellWidth);
    height += 116 + chart.rows.length * 32;
    return grid;
  }).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="sans-serif" font-size="13" fill="#172033">
    <title>权重分析热力图</title><defs>
      <linearGradient id="positive"><stop stop-color="white"/><stop offset="1" stop-color="#10b981" stop-opacity="0.58"/></linearGradient>
      <linearGradient id="signed"><stop stop-color="#dc2626" stop-opacity="0.58"/><stop offset="0.5" stop-color="white"/><stop offset="1" stop-color="#10b981" stop-opacity="0.58"/></linearGradient>
    </defs><rect width="100%" height="100%" fill="white"/>${content}</svg>`;
}

export function download(content: string, type: string, name: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
}
