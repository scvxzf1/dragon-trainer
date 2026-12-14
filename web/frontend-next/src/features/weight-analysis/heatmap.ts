import type { CompareLayerRow, CompareResult, LayerAddress, LayerRow, WeightResult } from "./api";
import { fmt, percent, statusGroup } from "./format";

export const metrics = { norm: "范数", rms: "RMS", energy: "能量占比", effective_rank: "有效秩" };
export const diffMetrics = { distance: "真实距离", delta: "范数差值 (B − A)", cosine: "余弦相似度" };
export const metricNames = { ...metrics, ...diffMetrics };
export type MetricKey = keyof typeof metricNames;
export type Scale = "linear" | "log1p";
export type Address = { block: number; component: string; branch: string };
export type HeatCell = Address & {
  value: number | null; failed: boolean; status: string; count: number; top?: string; cosine?: number | null;
};
export type Chart = {
  label: string; file: string; metric: MetricKey; max: number; branch: string;
  components: string[]; rows: HeatCell[][]; mapped?: number; total?: number;
};

export const blockOf = (row: LayerAddress) => row.branch === "refiner" ? row.refiner_block ?? row.block : row.block;
export const addressText = (row: LayerAddress) => `Block ${blockOf(row)} / ${row.component} / ${row.branch || "main"}`;
export const diverges = (metric: MetricKey) => metric === "delta" || metric === "cosine";
export const valueText = (metric: MetricKey, value: number | null) => metric === "energy" ? percent(value ?? undefined) : fmt(value);

function branchMap(result: WeightResult, branch: string) {
  return branch === "main" ? result.heatmap : result.branch_heatmaps?.[branch] ?? result.heatmap?.branch_heatmaps?.[branch];
}

export function displayLayers(result: WeightResult) {
  return result.layers.map(layer => {
    if (layer.component || blockOf(layer) == null) return layer;
    const columns = branchMap(result, layer.branch || "main")?.components;
    return columns?.length === 1 ? { ...layer, component: columns[0] } : layer;
  });
}

export function intensity(value: number, max: number, scale: Scale) {
  if (!max) return 0;
  const magnitude = Math.min(max, Math.abs(value));
  return scale === "log1p" ? Math.log1p(magnitude) / Math.log1p(max) : magnitude / max;
}

export function branchNames(...results: (WeightResult | CompareResult | undefined)[]) {
  const names = new Set(["main"]);
  for (const result of results) {
    if (!result) continue;
    for (const name of Object.keys({ ...result.heatmap?.branch_heatmaps, ...result.branch_heatmaps })) names.add(name);
    for (const layer of result.layers) if (layer.branch && blockOf(layer) != null) names.add(layer.branch);
  }
  return [...names];
}

function grid<Row extends LayerAddress>(layers: Row[], branch: string, data: { blocks: number[]; components: string[] } | undefined,
  getCell: (items: Row[], row: number, column: number, address: Address) => Omit<HeatCell, keyof Address>) {
  const blocks = new Map(data?.blocks.map((block, index) => [block, index]));
  const columns = new Map(data?.components.map((component, index) => [component, index]));
  const groups = new Map<string, Row[]>();
  let mapped = 0;
  for (const layer of layers) {
    const block = blockOf(layer);
    if ((layer.branch || "main") !== branch || block == null) continue;
    mapped++;
    const component = layer.component;
    if (!component) continue;
    if (!blocks.has(block)) blocks.set(block, -1);
    if (!columns.has(component)) columns.set(component, -1);
    const key = `${block}|${component}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(layer);
  }
  const components = [...columns.keys()];
  let max = 0;
  const rows = [...blocks.keys()].sort((left, right) => left - right).map(block => components.map(component => {
    const address = { block, component, branch };
    const cell = getCell(groups.get(`${block}|${component}`) || [], blocks.get(block)!, columns.get(component)!, address);
    max = Math.max(max, Math.abs(cell.value ?? 0));
    return { ...address, ...cell };
  }));
  return { components, rows, max, mapped, branch };
}

function aggregate(items: LayerRow[], metric: keyof typeof metrics, energy?: number) {
  const values = items.map(layer => {
    if (metric === "effective_rank") return layer.spectral?.effective_rank;
    if (metric === "rms") return layer.rms;
    if (metric === "energy") return layer.energy_contribution ?? (energy && layer.fro_norm != null
      ? layer.fro_norm ** 2 / energy : layer.fro_norm === 0 ? 0 : undefined);
    return layer.fro_norm ?? (layer.status === "zero" ? 0 : undefined);
  }).filter((value): value is number => Number.isFinite(value));
  if (!values.length) return null;
  const sum = values.reduce((total, value) => total + value, 0);
  return metric === "effective_rank" || metric === "rms" ? sum / values.length : sum;
}

export function weightChart(result: WeightResult, label: string, branch: string, metric: keyof typeof metrics): Chart {
  const data = branchMap(result, branch);
  const cells = new Map(data?.cells?.map(cell => [`${cell.block}|${cell.component}`, cell]));
  const chart = grid(displayLayers(result), branch, data, (items, row, column, address) => {
    const meta = cells.get(`${address.block}|${address.component}`);
    const valid = items.filter(layer => statusGroup(layer) !== "failed");
    const failed = valid.length < items.length;
    const norm = data?.matrix[row]?.[column] ?? meta?.fro_norm;
    const present = Boolean(valid.length || meta?.layer_count || norm);
    const value = !present ? null : metric === "norm" && norm != null ? norm : aggregate(valid, metric, result.summary.total_energy);
    const status = failed ? "failed" : !present ? "missing" : value == null ? "unavailable" : value === 0 ? "zero" : "valid";
    return { value, status, failed, count: meta?.layer_count ?? items.length, top: meta?.top_layer ?? items[0]?.name };
  });
  return { ...chart, label, file: result.file.name, metric, total: result.layers.length,
    max: metric === "norm" ? Math.max(chart.max, data?.max_value || 0) : chart.max };
}

function branchDiff(items: CompareLayerRow[]) {
  const pairs = items.filter(item => item.match_status === "matched");
  if (!pairs.length) return { status: items[0]?.match_status ?? "missing", distance: null, delta: null, cosine: null };
  const normA = Math.hypot(...pairs.map(pair => pair.fro_a ?? 0));
  const normB = Math.hypot(...pairs.map(pair => pair.fro_b ?? 0));
  const inner = pairs.reduce((sum, pair) => sum + (pair.cosine_similarity ?? 0) * (pair.fro_a ?? 0) * (pair.fro_b ?? 0), 0);
  const distance = Math.hypot(...pairs.map(pair => pair.delta_distance ?? 0));
  const cosine = normA && normB ? Math.min(1, Math.max(-1, inner / normA / normB)) : null;
  return { status: "matched", distance, delta: normB - normA, cosine };
}

export function differenceChart(result: CompareResult, branch: string, metric: keyof typeof diffMetrics): Chart {
  const data = branch === "main" ? result.heatmap : result.branch_heatmaps?.[branch] ?? result.heatmap.branch_heatmaps?.[branch];
  const chart = grid(result.layers, branch, data, (items, row, column) => {
    const stats = data && row >= 0 && column >= 0 ? {
      status: data.status_matrix[row]?.[column], distance: data.distance_matrix[row]?.[column],
      delta: data.norm_delta_matrix[row]?.[column], cosine: data.cosine_matrix[row]?.[column],
    } : branchDiff(items);
    const failed = ["failed", "incompatible"].includes(stats.status) || items.some(item => item.match_status === "incompatible");
    const value = stats[metric];
    return { value: value == null ? null : metric === "distance" ? Math.max(0, value) : value,
      status: stats.status, failed, cosine: stats.cosine, count: items.length };
  });
  const limit = metric === "distance" ? data?.max_distance : data?.max_abs_norm_delta;
  return { ...chart, label: diffMetrics[metric], file: `${result.primary.file.name} ↔ ${result.comparison.file.name}`,
    metric, max: metric === "cosine" ? 1 : Math.max(chart.max, limit || 0) };
}
