import type { LayerRow } from "./api";

export function fmt(value?: number | null) {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value !== 0 && Math.abs(value) < 0.0001) return value.toExponential(2);
  return value.toLocaleString("zh-CN", { maximumFractionDigits: 4 });
}

export function percent(value?: number) {
  return value == null || !Number.isFinite(value) ? "—" : `${fmt(value * 100)}%`;
}

export function layerStatus(layer: LayerRow) {
  if (layer.status) return layer.status;
  if (layer.error) return "failed";
  if (layer.fro_norm === 0) return "zero";
  return Number.isFinite(layer.fro_norm) ? "valid" : "unknown";
}

export function statusGroup(layer: LayerRow) {
  const status = layerStatus(layer);
  return status === "zero" || status === "valid" || status === "unknown" ? status : "failed";
}
