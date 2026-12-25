import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { configFieldAvailability } from "./domain/config-field-availability.js";
import { modelFamilyCapabilities, normalizeModelFamily } from "./domain/model-family.js";
import {
  fetchDistributedDiagnosis,
  fetchDistributedSettings,
  saveDistributedSettings,
} from "./distributedApi";
import type { DistributedSettingsPayload } from "./distributedApi";
import {
  distributedDiagnosisOverrides, effectiveDistributedSettings, pipelineSettingsOnEnable, supportsPipelineSwap,
} from "./distributedDraft";
import {
  normalizeDistributedMode,
  ppWiredForFamily,
  type DistributedMode,
} from "./distributedDiagnosis";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import { useGuideActive } from "../onboarding/context";

type Props = {
  state: ReturnType<typeof useTrainingWorkspace>;
  /** Popover 展开时才拉取诊断（只读端点）。 */
  open: boolean;
};

function unwiredPipelineReason(family: string) {
  const supported = modelFamilyCapabilities()
    .filter((item) => item.pipeline_parallel?.runtime_available === true)
    .map((item) => item.name);
  const reason = `模型族 ${family} 尚未接入流水线并行`;
  // A negative wiring diagnosis takes precedence over an advertised runtime.
  if (!supported.length || supported.includes(normalizeModelFamily(family))) return reason;
  return `${reason}（仅 ${supported.join(" / ")} 支持）`;
}

export function useDistributedCard({ state, open }: Props) {
  const guiding = useGuideActive();
  const queryClient = useQueryClient();
  const device = state.deviceState;
  const file = state.selectedFile;
  const draft = state.draft;
  const pipeline = draft.pipeline_parallel === true || draft.pipeline_parallel === "true";
  const mode: DistributedMode = pipeline ? "pp" : normalizeDistributedMode(device.selection.mode);
  // Sparse legacy drafts hydrate a missing family as "". Match useTrainingWorkspace.
  const family = String(draft.model_family || state.mergedConfig?.model_family || "anima");

  const settingsQuery = useQuery({
    queryKey: ["distributed-settings"],
    queryFn: ({ signal }) => fetchDistributedSettings(signal),
    staleTime: 30_000,
  });

  const settings = effectiveDistributedSettings(draft, state.mergedConfig, settingsQuery.data);
  const configOverrides = distributedDiagnosisOverrides(draft, state.mergedConfig);

  const diagnosisQuery = useQuery({
    queryKey: [
      "distributed-diagnosis",
      file?.path || "",
      state.context.selectedPreset,
      mode,
      device.gpuIds.join(","),
      JSON.stringify(configOverrides),
    ],
    queryFn: ({ signal }) => fetchDistributedDiagnosis({
      variant: file?.method || "lora",
      preset: state.context.selectedPreset,
      methods_subdir: file?.methods_subdir || "gui-methods",
      config_file: file?.path,
      gpu_whitelist: device.gpuIds,
      mode,
      config_overrides: configOverrides,
    }, signal),
    enabled: !guiding && open && Boolean(file) && !device.query.isPending && !state.rawQuery.isPending,
  });

  const settingsSave = useMutation({
    mutationFn: (values: DistributedSettingsPayload) => saveDistributedSettings(values),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["distributed-settings"] });
    },
  });

  const wiredFamilies = diagnosisQuery.data?.wired_families;
  const ppBlockedReason = !ppWiredForFamily(family, wiredFamilies)
    ? unwiredPipelineReason(family)
    : device.devices.length < 2
      ? "流水线并行至少需要两张 GPU"
      : configFieldAvailability("pipeline_parallel", { values: draft, modelFamily: family }).reason;
  const ppAvailable = !ppBlockedReason;

  function changeMode(next: DistributedMode) {
    if (next === mode) return;
    if (next === "pp") {
      if (!ppAvailable) return;
      device.setMode("ddp");
      const initial = pipelineSettingsOnEnable(
        draft, state.baseline, state.mergedConfig, settingsQuery.data,
      );
      state.setDraft((current) => ({
        ...current,
        pipeline_parallel: true,
        pipeline_parallel_stages: initial.pipeline_parallel_stages,
        pipeline_parallel_microbatches: initial.pipeline_parallel_microbatches,
        pipeline_parallel_schedule: initial.pipeline_parallel_schedule,
        pipeline_parallel_split: initial.pipeline_parallel_split,
        ...(supportsPipelineSwap(family)
          ? { pipeline_parallel_blocks_to_swap: initial.pipeline_parallel_blocks_to_swap }
          : {}),
      }));
      settingsSave.mutate({
        mode: "pp",
        gpu_whitelist: device.gpuIds.map((id) => Number(id)),
      });
    } else {
      device.setMode(next);
      if (pipeline) {
        state.setDraft((current) => ({ ...current, pipeline_parallel: false }));
      }
      settingsSave.mutate({
        mode: next,
        gpu_whitelist: next === "single"
          ? device.gpuIds.slice(0, 1).map((id) => Number(id))
          : device.gpuIds.map((id) => Number(id)),
      });
    }
    state.preflight.reset();
  }

  function updatePpNumber(
    key:
      | "pipeline_parallel_stages"
      | "pipeline_parallel_microbatches"
      | "pipeline_parallel_blocks_to_swap",
    raw: string,
  ) {
    if (key === "pipeline_parallel_blocks_to_swap" && !supportsPipelineSwap(family)) return;
    const value = Number.parseInt(raw, 10);
    // The swap count accepts 0; stage/microbatch counts must stay >= 1.
    const min = key === "pipeline_parallel_blocks_to_swap" ? 0 : 1;
    if (!Number.isFinite(value) || value < min) return;
    state.setDraft((current) => ({ ...current, [key]: value }));
    settingsSave.mutate({ [key]: value });
    state.preflight.reset();
  }

  function selectDevice(gpu: Parameters<typeof device.selectDevice>[0]) {
    device.selectDevice(gpu);
    state.preflight.reset();
  }

  return {
    mode,
    family,
    pipeline,
    devices: device.devices,
    selection: device.selection,
    selectDevice,
    summary: device.summary,
    issue: device.issue,
    refreshDevices: device.refreshDevices,
    busy: state.busy,
    settings,
    diagnosis: diagnosisQuery.data,
    diagnosisPending: diagnosisQuery.isFetching,
    diagnosisError: diagnosisQuery.error instanceof Error ? diagnosisQuery.error.message : "",
    ppAvailable,
    ppBlockedReason,
    wiredFamilies,
    changeMode,
    updatePpNumber,
    settingsSaving: settingsSave.isPending,
    settingsError: settingsSave.error instanceof Error ? settingsSave.error.message : "",
  };
}
