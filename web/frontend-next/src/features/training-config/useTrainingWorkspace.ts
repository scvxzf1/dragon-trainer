import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { trainingContextKeys } from "../../api/trainingContext";
import type { TrainingConfigGroup } from "../../api/trainingContext";
import { useTrainingContext } from "../../app/useTrainingContext";
import { useTrainingContextStore } from "../../app/trainingContextStore";
import { useGuideActive } from "../onboarding/context";
import { datasetKeys } from "../dataset-editor/api";
import { useTrainingDevices } from "./useTrainingDevices";
import { ppWiredForFamily } from "./distributedDiagnosis";
import { useUnsavedChangesGuard } from "../dataset-editor/useUnsavedChangesGuard";
import { useAppDialog } from "../../components/app-dialog/AppDialogContext";
import { ApiError } from "../../api/client";
import {
  configureModelCapabilities,
  fetchModelCapabilities,
  modelCapabilitiesQueryKey,
} from "../../api/modelCapabilities";
import type { ModelCapability } from "../../api/modelCapabilities";
import {
  fetchRawTrainingConfig,
  previewTrainingConfigPatch,
  runTrainingPreflight,
  saveTrainingConfigAs,
  saveTrainingConfigPatch,
  trainingConfigKeys,
  type RawTrainingConfigResponse,
} from "./api";
import {
  fieldsForConfig,
  filterTrainingFields,
  fieldAvailability,
} from "./fieldCatalog";
import { modelFamilyCapability, modelFamilyFromValues } from "./domain/model-family.js";
import {
  draftFromMerged,
  importedTrainingPath,
  inspectRawConfigOwnKeys,
  trainingPatchValues,
  sameTrainingValue,
  restoreKnownFormDefaults,
  type TrainingDraft,
} from "./trainingForm";

const UNSAVED_MESSAGE =
  "当前训练配置有未保存修改，离开会丢失这些修改。是否继续？";
type ContextSwitchTarget =
  | {
      kind: "config";
      value: string;
    }
  | {
      kind: "preset";
      value: string;
    };
type PendingContextSwitch = ContextSwitchTarget & {
  sourceFile: string | undefined;
  sourcePreset: string;
};
type ContextRefresh = {
  key: string;
  rawUpdateCount: number;
  mergedUpdateCount: number;
};
type TrainingSource = {
  file: string;
  preset: string;
};
type TrainingSnapshot = {
  source: TrainingSource;
  raw: RawTrainingConfigResponse;
  mergedConfig: Record<string, unknown>;
  baseline: TrainingDraft;
};

export const GROUPS = [
  ["input", "输入准备"],
  ["method", "方法配置"],
  ["training", "训练计划"],
  ["resources", "设备与性能"],
] as const;

export function useTrainingWorkspace() {
  const { confirm } = useAppDialog();
  const guiding = useGuideActive();
  const queryClient = useQueryClient();
  const context = useTrainingContext({ deferFallback: true });
  const legacyCapabilities = queryClient.getQueryData<{ items: ModelCapability[] }>([
    "training-config",
    "capabilities",
  ]);
  const capabilities = useQuery({
    queryKey: modelCapabilitiesQueryKey,
    queryFn: ({ signal }) => fetchModelCapabilities(signal),
    initialData: legacyCapabilities,
    staleTime: Infinity,
  });
  useEffect(() => {
    if (!capabilities.data?.items?.length) return;
    configureModelCapabilities(capabilities.data);
  }, [capabilities.data]);
  const selectedFile = context.selectedFile;
  const rawQuery = useQuery({
    queryKey: trainingConfigKeys.raw(selectedFile?.path || ""),
    queryFn: ({ signal }) => fetchRawTrainingConfig(selectedFile!.path, signal),
    enabled: Boolean(selectedFile),
  });
  const [snapshot, setSnapshot] = useState<TrainingSnapshot | null>(null);
  const activeSnapshot = useRef<TrainingSnapshot | null>(null);
  const baseline = snapshot?.baseline ?? {};
  const [draft, setDraft] = useState<TrainingDraft>({});
  const pipelineRequested = draft.pipeline_parallel === true || draft.pipeline_parallel === "true";
  const deviceState = useTrainingDevices(pipelineRequested);
  const [hydratedKey, setHydratedKey] = useState("");
  const [saveAsOpen, setSaveAsOpen] = useState(false);
  const [notice, setNotice] = useState("");
  const [activeStage, setActiveStage] = useState("input");
  const [launchMode, setLaunchMode] = useState<"start" | "queue" | null>(null);
  const [rawMode, setRawMode] = useState<"edit" | "new" | null>(null);
  const [fieldSearch, setFieldSearch] = useState("");
  const [fieldView, setFieldView] = useState("applicable");
  const [promptsOpen, setPromptsOpen] = useState(false);
  const [pendingContextSwitch, setPendingContextSwitch] =
    useState<PendingContextSwitch | null>(null);
  const pendingContextSwitchRef = useRef<PendingContextSwitch | null>(null);
  const fallbackProtectionRef = useRef<{ config?: string; preset?: string }>({});
  const validatingContextSwitchRef = useRef(false);
  const [validatingContextSwitch, setValidatingContextSwitch] = useState(false);
  const [contextRefresh, setContextRefresh] = useState<ContextRefresh | null>(null);
  const hydrationKey = `${selectedFile?.path || ""}\0${context.selectedPreset}`;
  const hydrated = hydratedKey === hydrationKey;
  const mergedConfig = (hydrated && snapshot ? snapshot.mergedConfig : context.mergedConfig) || {};
  const fields = useMemo(() => fieldsForConfig(mergedConfig), [mergedConfig]);
  const mergedModelFamily = modelFamilyFromValues(mergedConfig);
  const activeModelFamily = modelFamilyFromValues(draft, mergedModelFamily);
  const pipelineUnavailable = pipelineRequested
    && (!modelFamilyCapability(activeModelFamily) || !ppWiredForFamily(activeModelFamily));
  const pipelineField = pipelineRequested
    ? fieldAvailability("pipeline_parallel", draft, selectedFile?.method || "lora") : null;
  const pipelineConflict = pipelineField?.code === "nf4-pipeline-parallel" ? pipelineField.reason : "";

  useLayoutEffect(() => {
    activeSnapshot.current = hydrated ? snapshot : null;
    return () => { activeSnapshot.current = null; };
  }, [hydrated, snapshot]);

  // A new hydration gets a distinct source even when switching away and back.
  function isCurrentSource(source: TrainingSource) {
    const { configFile, preset } = useTrainingContextStore.getState();
    return activeSnapshot.current?.source === source && configFile === source.file && preset === source.preset;
  }

  function isCurrentSnapshot(submitted: TrainingSnapshot) {
    return activeSnapshot.current === submitted && isCurrentSource(submitted.source);
  }

  const rawState = queryClient.getQueryState(trainingConfigKeys.raw(selectedFile?.path || ""));
  const mergedState = queryClient.getQueryState(
    trainingContextKeys.merged(selectedFile?.path || "", context.selectedPreset),
  );
  const contextRefreshPending = Boolean(
    contextRefresh?.key === hydrationKey &&
      (!rawState || rawState.status !== "success" || rawState.fetchStatus !== "idle" ||
        rawState.dataUpdateCount <= contextRefresh.rawUpdateCount ||
        !mergedState || mergedState.status !== "success" || mergedState.fetchStatus !== "idle" ||
        mergedState.dataUpdateCount <= contextRefresh.mergedUpdateCount),
  );
  const patch = useMemo(() => {
    try {
      return {
        values: trainingPatchValues(draft, baseline, fields, mergedConfig),
        error: "",
      };
    } catch (error) {
      return {
        values: {},
        error: error instanceof Error ? error.message : "结构化字段格式错误",
      };
    }
  }, [draft, baseline, fields, mergedConfig]);
  const changes = patch.values;
  const dirty = !sameTrainingValue(draft.resume, baseline.resume, "text") || fields.some(
    (field) =>
      !sameTrainingValue(draft[field.key], baseline[field.key], field.kind),
  );
  const sourceUnavailable =
    Boolean(context.selectedFileId && !context.selectedFileAvailable) ||
    (!context.listsPending &&
      !context.presets.includes(context.selectedPreset));
  const rawConfigOwnership = useMemo(
    () => inspectRawConfigOwnKeys(snapshot?.raw.content || ""),
    [snapshot],
  );
  const ownKeys = useMemo(
    () => rawConfigOwnership.status === "parse-error"
      ? new Set(fields.map((field) => field.key))
      : rawConfigOwnership.keys,
    [fields, rawConfigOwnership],
  );
  useUnsavedChangesGuard(
    dirty || Boolean(rawMode) || promptsOpen || saveAsOpen,
    UNSAVED_MESSAGE,
  );

  useEffect(() => {
    if (
      !selectedFile ||
      !context.selectedFileAvailable ||
      !rawQuery.data ||
      rawQuery.error ||
      context.mergedConfigError ||
      context.isPending ||
      context.mergedConfigIsFetching ||
      rawQuery.isFetching ||
      contextRefreshPending ||
      context.listsRefetching ||
      hydratedKey === hydrationKey
    )
      return;
    const next = draftFromMerged(mergedConfig, fields);
    setSnapshot({
      source: { file: selectedFile.path, preset: context.selectedPreset },
      raw: rawQuery.data,
      mergedConfig,
      baseline: next,
    });
    setDraft(next);
    setHydratedKey(hydrationKey);
    setNotice("");
  }, [
    context.isPending,
    context.mergedConfigError,
    context.mergedConfigIsFetching,
    contextRefreshPending,
    context.listsRefetching,
    context.selectedFileAvailable,
    context.selectedPreset,
    fields,
    hydratedKey,
    hydrationKey,
    mergedConfig,
    rawQuery.data,
    rawQuery.error,
    rawQuery.isFetching,
    selectedFile,
  ]);

  useEffect(() => {
    if (
      contextRefresh?.key === hydrationKey &&
      !contextRefreshPending &&
      hydratedKey === hydrationKey
    ) {
      setContextRefresh(null);
    }
  }, [contextRefresh, contextRefreshPending, hydratedKey, hydrationKey]);

  useEffect(() => {
    if (guiding || context.listsPending || context.listsRefetching || dirty || pendingContextSwitch) return;
    if (!context.selectedFileAvailable && !context.files.length) return;
    if (
      !context.selectedFileAvailable &&
      fallbackProtectionRef.current.config !== context.selectedFileId
    ) {
      const fallback = context.files.find(
        (file) => file.path === "configs/imported/lora.toml" && !file.locked,
      ) || context.files.find((file) => !file.locked) ||
        context.files.find((file) => file.path === "configs/gui-methods/lora.toml") ||
        context.files[0];
      if (fallback) context.selectConfigFile(fallback.path);
    } else if (context.selectedFileAvailable) {
      fallbackProtectionRef.current.config = undefined;
    }
    if (!context.presets.includes(context.selectedPreset)) {
      if (fallbackProtectionRef.current.preset !== context.selectedPreset) {
        context.selectPreset(
          context.presets.includes("default") ? "default" : context.presets[0] || "default",
        );
      }
    } else {
      fallbackProtectionRef.current.preset = undefined;
    }
  }, [
    guiding,
    context.files,
    context.isPending,
    context.listsRefetching,
    context.listsPending,
    context.presets,
    context.selectConfigFile,
    context.selectPreset,
    context.selectedFile?.path,
    context.selectedFileId,
    context.selectedFileAvailable,
    context.selectedPreset,
    dirty,
    pendingContextSwitch,
  ]);

  const preview = useMutation({
    mutationFn: () => previewTrainingConfigPatch(selectedFile!.path, changes),
  });
  const save = useMutation({
    mutationFn: async (submitted: TrainingDraft) => {
      if (!snapshot || !isCurrentSnapshot(snapshot)) throw new Error("配置已切换，请重新保存");
      const values = trainingPatchValues(submitted, snapshot.baseline, fields, snapshot.mergedConfig);
      const result = await saveTrainingConfigPatch(snapshot.source.file, values, snapshot.raw.revision);
      return { result, snapshot, values };
    },
    onSuccess: async ({ result, snapshot, values }, submitted) => {
      const { file, preset } = snapshot.source;
      if (!isCurrentSnapshot(snapshot) || result.file !== file) return;
      setNotice(result.message || "训练配置已保存");
      preview.reset();
      preflight.reset();
      const rawKey = trainingConfigKeys.raw(file);
      const raw = {
        ...snapshot.raw, content: result.content, revision: result.revision ?? snapshot.raw.revision,
      };
      queryClient.setQueryData(rawKey, raw);
      await invalidateTrainingQueries(queryClient, file, preset);
      if (!isCurrentSnapshot(snapshot)) return;

      // An external edit may have landed between PATCH and the normalization fetch.
      const refreshed = queryClient.getQueryState<RawTrainingConfigResponse>(rawKey);
      const merged = queryClient.getQueryState<Record<string, unknown>>(
        trainingContextKeys.merged(file, preset),
      );
      const normalized = refreshed?.status === "success" && refreshed.data?.revision === raw.revision
        && merged?.status === "success" ? merged.data : undefined;
      const next = normalized ? draftFromMerged(normalized, fieldsForConfig(normalized)) : submitted;
      setSnapshot({
        ...snapshot, raw, baseline: next,
        mergedConfig: normalized ?? { ...snapshot.mergedConfig, ...values },
      });
      setDraft((current) => JSON.stringify(current) === JSON.stringify(submitted) ? next : current);
    },
    retry: false,
  });
  const saveConflict = save.error instanceof ApiError && save.error.status === 409;
  async function reloadConflictedConfig() {
    if (!snapshot) return;
    if (!(await confirm({
      title: "重新加载配置？",
      message: "重新加载会放弃当前未保存的配置修改。是否继续？",
      confirmLabel: "放弃并重新加载",
      danger: true,
    }))) return;
    if (!isCurrentSnapshot(snapshot)) return;
    const { file, preset } = snapshot.source;
    await Promise.all([
      queryClient.refetchQueries({ queryKey: trainingConfigKeys.raw(file) }),
      queryClient.refetchQueries({ queryKey: trainingContextKeys.merged(file, preset) }),
    ]);
    if (!isCurrentSnapshot(snapshot)) return;
    setHydratedKey("");
    save.reset();
  }
  const saveAs = useMutation({
    mutationFn: async (name: string) => {
      if (patch.error) throw new Error(patch.error);
      if (!snapshot || !isCurrentSnapshot(snapshot)) throw new Error("配置已切换，请重新另存");
      const target = importedTrainingPath(name);
      if (!target) throw new Error("请输入有效配置名称");
      const patched = await previewTrainingConfigPatch(
        snapshot.source.file,
        changes,
      );
      const saved = await saveTrainingConfigAs(target, patched.content);
      return { ...saved, file: target, snapshot };
    },
    onSuccess: async (result) => {
      if (!isCurrentSnapshot(result.snapshot)) return;
      setSaveAsOpen(false);
      setNotice(result.message || "训练配置已另存");
      await queryClient.invalidateQueries({
        queryKey: trainingContextKeys.files(),
      });
      if (!isCurrentSnapshot(result.snapshot)) return;
      context.selectConfigFile(result.file);
      setHydratedKey("");
    },
    retry: false,
  });
  const preflight = useMutation({
    mutationFn: () =>
      runTrainingPreflight(selectedFile!, context.selectedPreset, deviceState.gpuIds),
  });

  useEffect(() => { preflight.reset(); }, [JSON.stringify(deviceState.gpuIds), deviceState.selection.mode]);

  useEffect(() => {
    save.reset();
    saveAs.reset();
    preview.reset();
    preflight.reset();
  }, [hydrationKey]);

  async function confirmDiscard(label: string) {
    return (
      !dirty ||
      confirm({
        title: "放弃未保存修改？",
        message: `当前训练配置有未保存修改。${label}会丢失这些修改，是否继续？`,
        confirmLabel: "放弃修改并继续",
        cancelLabel: "继续编辑",
        danger: true,
      })
    );
  }

  async function restorePageDefaults() {
    if (restoreDefaultsBlocked || !selectedFile) return;
    if (!(await confirm({
      title: "恢复页面默认值？",
      message: "恢复当前可编辑字段的页面默认值？这只会修改未保存草稿，恢复后仍需保存才生效。",
      confirmLabel: "恢复默认值",
    }))) return;
    const editableKeys = new Set(
      fields
        .filter((field) =>
          fieldAvailability(field.key, draft, selectedFile.method || "lora").enabled,
        )
        .map((field) => field.key),
    );
    setDraft((current) => restoreKnownFormDefaults(current, fields, editableKeys));
    preview.reset();
    preflight.reset();
  }

  async function beforeAction(
    action: "preflight" | "start" | "queue" | "prompts",
  ) {
    if (busy || saveConflict || patch.error || (dirty && locked)) return;
    if (action !== "prompts" && deviceState.issue) return;
    if ((action === "start" || action === "queue") && (pipelineUnavailable || pipelineConflict)) return;
    try {
      if (dirty) {
        const { snapshot, result } = await save.mutateAsync({ ...draft });
        if (!isCurrentSource(snapshot.source) || result.file !== snapshot.source.file) return;
      }
      if (action === "preflight") preflight.mutate();
      else if (action === "prompts") setPromptsOpen(true);
      else setLaunchMode(action);
    } catch {
      /* Save errors remain visible; never continue to execution. */
    }
  }

  function commitContextSwitch(target: ContextSwitchTarget) {
    setHydratedKey("");
    const file = target.kind === "config" ? target.value : selectedFile?.path || "";
    const preset = target.kind === "preset" ? target.value : context.selectedPreset;
    const rawKey = trainingConfigKeys.raw(file);
    const mergedKey = trainingContextKeys.merged(file, preset);
    setContextRefresh({
      key: `${file}\0${preset}`,
      rawUpdateCount: queryClient.getQueryState(rawKey)?.dataUpdateCount || 0,
      mergedUpdateCount: queryClient.getQueryState(mergedKey)?.dataUpdateCount || 0,
    });
    if (target.kind === "config") {
      fallbackProtectionRef.current.config = target.value;
      context.selectConfigFile(target.value);
    } else {
      fallbackProtectionRef.current.preset = target.value;
      context.selectPreset(target.value);
    }
    void Promise.all([
      queryClient.invalidateQueries({ queryKey: rawKey, exact: true, refetchType: "all" }),
      queryClient.invalidateQueries({ queryKey: mergedKey, exact: true, refetchType: "all" }),
    ]);
  }

  function requestContextSwitch(target: ContextSwitchTarget) {
    if (contextSelectionBusy || pendingContextSwitchRef.current) return;
    const currentValue =
      target.kind === "config"
        ? selectedFile?.path
        : context.selectedPreset;
    if (target.value === currentValue) return;
    if (!dirty) {
      commitContextSwitch(target);
      return;
    }
    const pending = {
      ...target,
      sourceFile: selectedFile?.path,
      sourcePreset: context.selectedPreset,
    };
    pendingContextSwitchRef.current = pending;
    setPendingContextSwitch(pending);
  }

  function cancelContextSwitch() {
    pendingContextSwitchRef.current = null;
    setPendingContextSwitch(null);
  }

  function confirmContextSwitch() {
    const target = pendingContextSwitchRef.current;
    if (!target || context.listsRefetching || validatingContextSwitchRef.current) return;
    validatingContextSwitchRef.current = true;
    setValidatingContextSwitch(true);
    const listKey = target.kind === "config"
      ? trainingContextKeys.files()
      : trainingContextKeys.presets();
    void (async () => {
      try {
        await queryClient.invalidateQueries({ queryKey: listKey, exact: true });
        if (pendingContextSwitchRef.current !== target) return;
        const state = queryClient.getQueryState(listKey);
        const refreshed = Boolean(
          state && state.status === "success" && !state.isInvalidated && state.fetchStatus === "idle",
        );
        const groups = target.kind === "config"
          ? queryClient.getQueryData<TrainingConfigGroup[]>(listKey)
          : undefined;
        const files = groups?.flatMap((group) =>
          (group.files || [])
            .filter((file) => file.trainable !== false)
            .map((file) => ({ ...file, methods_subdir: file.methods_subdir || group.methods_subdir })),
        ) || [];
        const presets = target.kind === "preset"
          ? queryClient.getQueryData<string[]>(listKey) || []
          : [];
        const targetStillAvailable = target.kind === "config"
          ? files.some((file) => file.path === target.value)
          : presets.includes(target.value);
        const sourceUnchanged =
          useTrainingContextStore.getState().configFile === target.sourceFile &&
          useTrainingContextStore.getState().preset === target.sourcePreset;
        pendingContextSwitchRef.current = null;
        setPendingContextSwitch(null);
        if (refreshed && sourceUnchanged && targetStillAvailable) commitContextSwitch(target);
      } finally {
        validatingContextSwitchRef.current = false;
        setValidatingContextSwitch(false);
      }
    })();
  }

  const guardedContext = {
    ...context,
    selectConfigFile: (file: string) =>
      requestContextSwitch({ kind: "config", value: file }),
    selectPreset: (preset: string) =>
      requestContextSwitch({ kind: "preset", value: preset }),
  };
  const locked = Boolean(selectedFile?.locked || selectedFile?.readonly);
  const actionBusy =
    preview.isPending ||
    save.isPending ||
    saveAs.isPending ||
    saveAsOpen ||
    preflight.isPending ||
    Boolean(pendingContextSwitch) ||
    Boolean(launchMode) ||
    Boolean(rawMode) ||
    promptsOpen;
  const contextRefreshFailed =
    Boolean(rawQuery.error || context.mergedConfigError) &&
    !rawQuery.isFetching &&
    !context.mergedConfigIsFetching;
  const contextSelectionBusy =
    actionBusy || (!contextRefreshFailed &&
      (contextRefreshPending || (hydratedKey !== hydrationKey && !sourceUnavailable)));
  const busy =
    actionBusy ||
    sourceUnavailable ||
    contextRefreshPending ||
    hydratedKey !== hydrationKey;
  const restoreDefaultsBlocked =
    !selectedFile ||
    sourceUnavailable ||
    locked ||
    busy ||
    context.isPending ||
    rawQuery.isPending ||
    capabilities.isPending ||
    hydratedKey !== hydrationKey;
  const visibleFields = filterTrainingFields(
    fields,
    draft,
    baseline,
    fieldSearch,
    fieldView,
    selectedFile?.method || "lora",
  );
  const commandBlocked =
    !selectedFile ||
    sourceUnavailable ||
    busy ||
    context.isPending ||
    rawQuery.isPending ||
    capabilities.isPending ||
    Boolean(capabilities.error) ||
    Boolean(patch.error) ||
    saveConflict ||
    (dirty && locked);

  return {
    queryClient,
    deviceState,
    pipelineUnavailable,
    pipelineConflict,
    context,
    capabilities,
    selectedFile,
    rawQuery,
    baseline,
    draft,
    setDraft,
    hydratedKey,
    setHydratedKey,
    saveAsOpen,
    setSaveAsOpen,
    notice,
    setNotice,
    activeStage,
    setActiveStage,
    launchMode,
    setLaunchMode,
    rawMode,
    setRawMode,
    fieldSearch,
    setFieldSearch,
    fieldView,
    setFieldView,
    promptsOpen,
    setPromptsOpen,
    mergedConfig,
    fields,
    patch,
    changes,
    dirty,
    ownKeys,
    rawConfigOwnership,
    preview,
    save,
    saveConflict,
    reloadConflictedConfig,
    saveAs,
    preflight,
    confirmDiscard,
    pendingContextSwitch,
    validatingContextSwitch,
    contextSwitchConfirmDisabled: context.listsRefetching || validatingContextSwitch,
    confirmContextSwitch,
    cancelContextSwitch,
    restorePageDefaults,
    restoreDefaultsBlocked,
    beforeAction,
    guardedContext,
    contextSelectionBusy,
    locked,
    busy,
    visibleFields,
    commandBlocked,
  };
}

export async function invalidateTrainingQueries(
  queryClient: ReturnType<typeof useQueryClient>,
  file: string,
  preset: string,
) {
  await Promise.all([
    queryClient.invalidateQueries({
      queryKey: trainingContextKeys.merged(file, preset),
    }),
    queryClient.invalidateQueries({ queryKey: trainingConfigKeys.raw(file) }),
    queryClient.invalidateQueries({ queryKey: ["training-config", "inherited"] }),
    queryClient.invalidateQueries({ queryKey: datasetKeys.library() }),
    queryClient.invalidateQueries({
      queryKey: ["training-config", "estimate", file, preset],
    }),
  ]);
}
