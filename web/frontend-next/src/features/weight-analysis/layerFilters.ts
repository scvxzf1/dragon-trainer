import { useState } from "react";
import type { CompareLayerRow, LayerRow } from "./api";
import { statusGroup } from "./format";
import { addressText } from "./heatmap";

type Filters = { query: string; filter: string; sort: string };
export type FilterProps = { state: Filters; update: (change: Partial<Filters>) => void };

export function useFilters(sort: string) {
  const [state, setState] = useState({ query: "", filter: "all", sort });
  const update = (change: Partial<Filters>) => setState(current => ({ ...current, ...change }));
  return { state, update };
}

function matches(row: LayerRow, query: string) {
  const address = addressText(row).toLowerCase();
  const text = query.trim().toLowerCase();
  if (/^block \d+ \/ .+ \/ .+$/.test(text)) return address === text;
  return [row.name, row.original_key, row.component, row.branch, address].join(" ").toLowerCase().includes(text);
}

export function visibleLayers(rows: LayerRow[], { query, filter, sort }: Filters) {
  return rows.filter(row => matches(row, query) && (filter === "all" || statusGroup(row) === filter)).sort((left, right) => {
    if (sort === "name") return (left.name || "").localeCompare(right.name || "");
    return (Number(right[sort as keyof LayerRow]) || 0) - (Number(left[sort as keyof LayerRow]) || 0);
  });
}

export function visibleDifferences(rows: CompareLayerRow[], { query, filter, sort }: Filters) {
  const key = sort === "relative_distance" ? sort : "delta_distance";
  return rows.filter(row => {
    if (!matches(row, query)) return false;
    if (filter === "flipped") return (row.cosine_similarity ?? 0) < 0;
    return filter === "all" || row.match_status === filter;
  }).sort((left, right) => (right[key] ?? -1) - (left[key] ?? -1));
}
