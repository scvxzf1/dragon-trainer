import { apiRequest } from "../../api/client";

export type WeightCandidate = { file: string; abs_path?: string; name: string; task_id?: string; taskId?: string; output_name?: string; scope_label?: string; kind?: string; steps?: number | null; epoch?: number | null; mtime_text?: string; size_bytes?: number };
export type WeightListing = { weights: WeightCandidate[]; count: number; total?: number; truncated?: boolean; task_count?: number; scanned_task_count?: number; message?: string; analysis_note?: string };
export type CandidateRow = { rank?: number; name?: string; block?: number | null; component?: string; fro_norm?: number; contribution?: number; score?: number; reason?: string };
export type SpectralMetrics = { effective_rank: number; stable_rank: number; rank_90: number; rank_95: number; top1_energy_ratio: number; rank_utilization: number; singular_values_top8: number[] };
export type LayerAddress = { branch?: string; block?: number | null; refiner_block?: number | null; component?: string };
export type LayerRow = LayerAddress & {
  label?: string; name?: string; original_key?: string; rank?: number; rms?: number;
  status?: "valid" | "zero" | "missing_pair" | "invalid_shape" | "nonfinite" | "unsupported" | "failed";
  error?: string; notes?: string[]; alpha?: number; param_count?: number; delta_param_count?: number;
  shape?: number[]; mean_abs?: number; max_abs?: number; energy_contribution?: number;
  fro_norm?: number; contribution?: number; spectral?: SpectralMetrics | null;
};
export type AnalysisRow = { label?: string; name?: string; component?: string; block?: number | null; fro_norm?: number; contribution?: number; score?: number; layer_count?: number; reason?: string };
export type WeightDepthBand = { avg_fro_norm?: number | null; covered_blocks?: number; total_blocks?: number | null; coverage_ratio?: number | null };
export type WeightDepthProfile = { depth_known?: boolean; total_blocks?: number | null; early?: WeightDepthBand; mid?: WeightDepthBand; late?: WeightDepthBand };
export type SpectralSummary = { layer_count: number; mean_effective_rank: number; mean_stable_rank: number; mean_rank_utilization: number; mean_top1_energy_ratio: number; median_rank_90: number };
export type WeightSummary = { layer_count?: number; block_count?: number; total_energy?: number; global_fro_norm?: number; mean_rms?: number; recognized_layer_count?: number; valid_layer_count?: number; zero_layer_count?: number; failed_layer_count?: number; coverage_ratio?: number; heuristic_supported?: boolean; rank_summary?: { min?: number; max?: number; unique?: number[] }; alpha_summary?: { min?: number; max?: number; unique?: number[] }; depth_profile?: WeightDepthProfile; mid_late_vs_early_ratio?: number | null; conclusion?: string[]; total_param_count?: number; top_layer?: string; spectral_summary?: SpectralSummary | null };
export type WeightHeatmapData = {
  blocks: number[];
  components: string[];
  matrix: (number | null)[][];
  max_value: number;
  cells: { block: number; component: string; fro_norm: number; layer_count: number; top_layer: string; intensity: number }[];
  has_blocks?: boolean;
  zero_cells_count?: number;
  branch_heatmaps?: Record<string, WeightHeatmapData>;
};
export type AdapterDetails = { dora?: { kind: string; layer_count: number; scale_stats: { count: number; mean: number; std: number; min: number; max: number }; direction_norm_summary?: { total_fro_norm: number; mean_fro_norm: number; top_layers: Array<{ name: string; block: number | null; component: string; direction_fro_norm: number; scale_mean: number }> } }; moe?: { kind: string; layer_count: number; expert_count: number; experts: Array<{ index: number; fro_norm: number; layer_count: number }>; mean_expert_cosine: number | null; router_summary: { key_count: number; router_keys_sample: string[] } }; vera?: { kind: string; layer_count: number; lambda_b_count: number; lambda_d_count: number; lambda_b_mean_abs: number | null; lambda_d_mean_abs: number | null }; reft?: { kind: string; tensor_count: number } };
export type WeightResult = { ok: boolean; schema_version?: number; model_family?: string; architecture?: string; file: { name: string; path: string; abs_path?: string }; adapter_type: string; analysis_level?: "full" | "partial" | "metadata_only"; adapter_details?: AdapterDetails; branch_heatmaps?: Record<string, WeightHeatmapData>; taskId?: string; task_id?: string; unsupported?: { unsupported?: boolean; reason?: string }; disclaimer?: string; export_safe_metadata?: Record<string, string>; metadata?: Record<string, string>; summary: WeightSummary; layers: LayerRow[]; component_summary: AnalysisRow[]; block_summary: AnalysisRow[]; style_top20: CandidateRow[]; character_top20: CandidateRow[]; diagnostics?: { counts?: Record<string, number>; nonfinite_layers?: unknown[]; zero_layers?: unknown[]; missing_pair_layers?: unknown[]; invalid_shape_layers?: unknown[]; outlier_layers?: unknown[] }; heatmap?: WeightHeatmapData };
export const fetchWeightCandidates = (signal?: AbortSignal) => apiRequest<WeightListing>("/api/analysis/weights", { signal });
export const inspectWeight = (path: string, taskId?: string, mode: "basic" | "spectral" = "basic") => apiRequest<WeightResult>("/api/analysis/inspect", { method: "POST", body: JSON.stringify({ path, ...(taskId ? { task_id: taskId } : {}), ...(mode === "spectral" ? { mode } : {}) }) });
export function inspectWeightFile(file: File, mode: "basic" | "spectral" = "basic") { const body = new FormData(); if (mode === "spectral") body.append("mode", mode); body.append("file", file); return apiRequest<WeightResult>("/api/analysis/inspect-upload", { method: "POST", body }); }

export type WeightSourceValue = { path: string; file: File | null; taskId?: string; name?: string };
type DiffMetrics = {
  fro_a: number | null; fro_b: number | null; norm_delta: number | null;
  delta_distance: number | null; cosine_similarity: number | null;
};
export type CompareLayerRow = DiffMetrics & LayerAddress & {
  name: string; branch: string; block: number | null; component: string;
  match_status: "matched" | "only_a" | "only_b" | "incompatible";
  rms_a: number | null; rms_b: number | null; relative_distance: number | null;
  energy_share_delta: number | null; reason: string;
};
export type CompareGroup = DiffMetrics & {
  label: string; matched_count: number; only_a: number; only_b: number;
};
export type DiffHeatmapData = {
  blocks: number[]; components: string[]; norm_delta_matrix: (number | null)[][];
  distance_matrix: (number | null)[][]; cosine_matrix: (number | null)[][];
  status_matrix: string[][]; max_abs_norm_delta: number; max_distance: number;
  branch_heatmaps?: Record<string, DiffHeatmapData>;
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
  heatmap: DiffHeatmapData;
  branch_heatmaps?: Record<string, DiffHeatmapData>;
};

export type DraftRequest = {
  model_family: string; num_blocks?: number | null; selected_blocks: number[];
  branches?: string[]; strength?: number; target_dim?: number; target_lr?: number;
};
export type AnalysisDraft = {
  ok: true;
  selective_lora: {
    supported: boolean; preset_name?: string; blocks?: string[]; strength?: number;
    scaling_note?: string; cli_snippet?: string; cli_note?: string; explicit_cli_snippet?: string;
    reason?: string;
  };
  training_override: { supported?: boolean; toml_snippet?: string; notes: string[] };
};

export function generateAnalysisDraft(request: DraftRequest) {
  return apiRequest<AnalysisDraft>("/api/analysis/draft", { method: "POST", body: JSON.stringify(request) });
}

function pathInput(source: WeightSourceValue) {
  return { path: source.path.trim(), ...(source.taskId ? { task_id: source.taskId } : {}) };
}

export function compareWeights(first: WeightSourceValue, second: WeightSourceValue, mode: "basic" | "spectral" = "basic") {
  const body = JSON.stringify({ a: pathInput(first), b: pathInput(second), mode });
  return apiRequest<CompareResult>("/api/analysis/compare", { method: "POST", body });
}

export function compareWeightUploads(first: WeightSourceValue, second: WeightSourceValue, mode: "basic" | "spectral" = "basic") {
  const body = new FormData();
  body.append("mode", mode);
  function append(side: string, source: WeightSourceValue) {
    if (source.file) body.append(`file_${side}`, source.file);
    else {
      body.append(`path_${side}`, source.path.trim());
      if (source.taskId) body.append(`task_id_${side}`, source.taskId);
    }
  }
  append("a", first);
  append("b", second);
  return apiRequest<CompareResult>("/api/analysis/compare-upload", { method: "POST", body });
}
