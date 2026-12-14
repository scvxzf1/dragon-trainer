import { apiRequest } from "../../api/client";

export type WeightCandidate = { file: string; abs_path?: string; name: string; task_id?: string; output_name?: string; scope_label?: string; kind?: string; steps?: number | null; epoch?: number | null; mtime_text?: string; size_bytes?: number };
export type WeightListing = { weights: WeightCandidate[]; count: number; total?: number; truncated?: boolean; task_count?: number; scanned_task_count?: number; message?: string; analysis_note?: string };
export type CandidateRow = { rank?: number; name?: string; block?: number | null; component?: string; fro_norm?: number; contribution?: number; score?: number; reason?: string };
export type LayerRow = { label?: string; name?: string; component?: string; block?: number | null; rank?: number; rms?: number; status?: "valid" | "zero" | "missing_pair" | "invalid_shape" | "nonfinite" | "unsupported"; branch?: string; error?: string; notes?: string[]; alpha?: number; param_count?: number; delta_param_count?: number; shape?: number[]; mean_abs?: number; max_abs?: number; energy_contribution?: number; fro_norm?: number; contribution?: number };
export type AnalysisRow = { label?: string; name?: string; component?: string; block?: number | null; fro_norm?: number; contribution?: number; score?: number; layer_count?: number; reason?: string };
export type WeightDepthBand = { avg_fro_norm?: number | null; covered_blocks?: number; total_blocks?: number | null; coverage_ratio?: number | null };
export type WeightDepthProfile = { depth_known?: boolean; total_blocks?: number | null; early?: WeightDepthBand; mid?: WeightDepthBand; late?: WeightDepthBand };
export type WeightSummary = { layer_count?: number; block_count?: number; total_energy?: number; global_fro_norm?: number; mean_rms?: number; recognized_layer_count?: number; valid_layer_count?: number; zero_layer_count?: number; failed_layer_count?: number; coverage_ratio?: number; heuristic_supported?: boolean; rank_summary?: { min?: number; max?: number; unique?: number[] }; alpha_summary?: { min?: number; max?: number; unique?: number[] }; depth_profile?: WeightDepthProfile; mid_late_vs_early_ratio?: number | null; conclusion?: string[]; total_param_count?: number; top_layer?: string };
export type WeightHeatmapData = {
  blocks: number[];
  components: string[];
  matrix: number[][];
  max_value: number;
  cells: { block: number; component: string; fro_norm: number; layer_count: number; top_layer: string; intensity: number }[];
  has_blocks?: boolean;
  zero_cells_count?: number;
  branch_heatmaps?: Record<string, WeightHeatmapData>;
};
export type WeightResult = { ok: boolean; schema_version?: number; model_family?: string; architecture?: string; file: { name: string; path: string; abs_path?: string }; adapter_type: string; unsupported?: { unsupported?: boolean; reason?: string }; disclaimer?: string; export_safe_metadata?: Record<string, string>; metadata?: Record<string, string>; summary: WeightSummary; layers: LayerRow[]; component_summary: AnalysisRow[]; block_summary: AnalysisRow[]; style_top20: CandidateRow[]; character_top20: CandidateRow[]; diagnostics?: { counts?: Record<string, number>; nonfinite_layers?: unknown[]; zero_layers?: unknown[]; missing_pair_layers?: unknown[]; invalid_shape_layers?: unknown[]; outlier_layers?: unknown[] }; heatmap?: WeightHeatmapData };
export const fetchWeightCandidates = (signal?: AbortSignal) => apiRequest<WeightListing>("/api/analysis/weights", { signal });
export const inspectWeight = (path: string, taskId?: string) => apiRequest<WeightResult>("/api/analysis/inspect", { method: "POST", body: JSON.stringify({ path, ...(taskId ? { task_id: taskId } : {}) }) });
export function inspectWeightFile(file: File) { const body = new FormData(); body.append("file", file); return apiRequest<WeightResult>("/api/analysis/inspect-upload", { method: "POST", body }); }

export type WeightSourceValue = { path: string; file: File | null; taskId?: string; name?: string };
type DiffMetrics = {
  fro_a: number | null; fro_b: number | null; norm_delta: number | null;
  delta_distance: number | null; cosine_similarity: number | null;
};
export type CompareLayerRow = DiffMetrics & {
  name: string; branch: string; block: number | null; component: string;
  match_status: "matched" | "only_a" | "only_b" | "incompatible";
  rms_a: number | null; rms_b: number | null; relative_distance: number | null;
  energy_share_delta: number | null; reason: string;
};
export type CompareGroup = DiffMetrics & {
  label: string; matched_count: number; only_a: number; only_b: number;
};
export type CompareResult = {
  ok: boolean; schema_version?: number; primary: WeightResult; comparison: WeightResult;
  compatibility: {
    comparable: boolean; reason: string; same_family: boolean; same_architecture: boolean;
    base_model_match: "matched" | "mismatch" | "unknown";
  };
  coverage: { matched: number; only_a: number; only_b: number; incompatible: number };
  summary: {
    global_norm_a: number; global_norm_b: number; global_norm_delta: number;
    global_distance: number | null; global_cosine: number | null; relative_distance: number | null;
    mean_cosine: number | null; flipped_layer_count: number;
  };
  layers: CompareLayerRow[];
  component_diff: (CompareGroup & { component: string })[];
  block_diff: (CompareGroup & { block: number | null })[];
  heatmap: {
    blocks: number[]; components: string[]; norm_delta_matrix: (number | null)[][];
    distance_matrix: (number | null)[][]; cosine_matrix: (number | null)[][];
    status_matrix: string[][]; max_abs_norm_delta: number; max_distance: number;
  };
};

function pathInput(source: WeightSourceValue) {
  return { path: source.path.trim(), ...(source.taskId ? { task_id: source.taskId } : {}) };
}

export function compareWeights(first: WeightSourceValue, second: WeightSourceValue) {
  const body = JSON.stringify({ a: pathInput(first), b: pathInput(second), mode: "basic" });
  return apiRequest<CompareResult>("/api/analysis/compare", { method: "POST", body });
}

export function compareWeightUploads(first: WeightSourceValue, second: WeightSourceValue) {
  const body = new FormData();
  function append(side: string, source: WeightSourceValue) {
    if (source.file) body.append(`file_${side}`, source.file);
    else {
      body.append(`path_${side}`, source.path.trim());
      if (source.taskId) body.append(`task_id_${side}`, source.taskId);
    }
  }
  append("a", first);
  append("b", second);
  body.append("mode", "basic");
  return apiRequest<CompareResult>("/api/analysis/compare-upload", { method: "POST", body });
}
