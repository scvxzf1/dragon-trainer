import { useTrainingFieldNavigation } from "./useTrainingFieldNavigation";
import { useTrainingEditorView } from "./useTrainingEditorView";
import { TrainingFieldHelpProvider } from "./TrainingFieldHelpPreference";
import "./TrainingBrickStream.css";
import { useState } from "react";
import { useLocation } from "react-router-dom";
import { TrainingEditor } from "./TrainingEditor";
import { TrainingCommands } from "./TrainingCommands";
import { trainingContextKeys } from "../../api/trainingContext";
import { TrainingSetupHeader } from "./TrainingSetupHeader";
import { TrainingTools, type TrainingToolModal } from "./TrainingTools";
import { TrainingSaveAsDialog } from "./TrainingSaveAsDialog";
import { TrainingConfigLibrary } from "./TrainingConfigLibrary";
import { TrainingWorkspaceLayout } from "./TrainingWorkspaceLayout";
import { TrainingLaunchDialog } from "./TrainingLaunchDialog";
import { TrainingRawEditor } from "./TrainingRawEditor";
import { TrainingSamplePrompts } from "./TrainingExtras";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import { useTrainingHotstart } from "./useTrainingHotstart";
import { useTrainingCloneFile } from "./useTrainingCloneFile";
import {
  invalidateTrainingQueries,
  useTrainingWorkspace,
} from "./useTrainingWorkspace";
import "./TrainingWorkspace.css";
import "./TrainingWorkspaceLayout.css";
import "./TrainingButtons.css";
import "./TrainingFormEnhancements.css";
import "./TrainingAnimations.css";
import "./TrainingColors.css";
import "./TrainingResponsive.css";
import "./TrainingMicroInteractions.css";
import "./TrainingEditorRefinements.css";
import "./TrainingAutoLayout.css";
import "./TrainingFieldCards.css";
import "./TrainingCompactHeader.css";

export function TrainingWorkspace() {
  const state = useTrainingWorkspace();
  const location = useLocation();
  const editorView = useTrainingEditorView(
    state.activeStage,
    state.setActiveStage,
    location.state?.trainingView === "memory" ? "memory" : undefined,
  );
  const fieldNavigation = useTrainingFieldNavigation(state, editorView);
  const [libraryExpanded, setLibraryExpanded] = useState(() => {
    try {
      const saved = localStorage.getItem("dragon-next.training-library-expanded");
      return saved === null
        ? !window.matchMedia("(max-width: 800px)").matches
        : saved !== "false";
    } catch {
      return true;
    }
  });
  const toggleLibrary = () => {
    setLibraryExpanded(!libraryExpanded);
    try {
      localStorage.setItem("dragon-next.training-library-expanded", String(!libraryExpanded));
    } catch {
      // Keep the toggle usable when storage is unavailable.
    }
  };
  const {
    queryClient,
    context,
    selectedFile,
    rawQuery,
    setHydratedKey,
    saveAsOpen,
    setSaveAsOpen,
    launchMode,
    setLaunchMode,
    rawMode,
    setRawMode,
    promptsOpen,
    setPromptsOpen,
    mergedConfig,
    changes,
    dirty,
    ownKeys,
    saveAs,
    confirmDiscard,
    pendingContextSwitch,
    contextSwitchConfirmDisabled,
    confirmContextSwitch,
    cancelContextSwitch,
    guardedContext,
    locked,
    busy,
  } = state;
  const [toolModal, setToolModal] = useState<TrainingToolModal>(null);
  const hotstart = useTrainingHotstart({
    file: selectedFile,
    preset: context.selectedPreset,
    hydrated: state.hydratedKey === `${selectedFile?.path || ""}\0${context.selectedPreset}` && !context.isPending && !rawQuery.isFetching && !context.mergedConfigIsFetching,
    unavailable: !context.selectedFileAvailable || locked || Boolean(context.error || rawQuery.error),
    busy,
    dirty,
    mergedConfig,
    draft: state.draft,
    setDraft: state.setDraft,
  });
  const clone = useTrainingCloneFile({
    queryClient,
    selectedFile,
    onSelectFile: context.selectConfigFile,
    onHydrateReset: () => setHydratedKey(""),
    onNotice: state.setNotice,
    saveCurrentAs: (name) => saveAs.mutateAsync(name),
  });
  return (
    <TrainingFieldHelpProvider>
    <div className="training-config-shell">
      <main className="training-config-page">
        <TrainingSetupHeader state={state} onOpenEstimate={() => setToolModal("estimate")} />

        {context.error || rawQuery.error ? (
          <section className="training-config-error" role="alert">
            <h2>无法读取训练配置</h2>
            <p>{(context.error || rawQuery.error)?.message}</p>
            <button
              type="button"
              disabled={queryClient.isFetching({ queryKey: trainingContextKeys.all }) > 0 || rawQuery.isFetching}
              onClick={() => {
                if (context.error) void queryClient.refetchQueries({ queryKey: trainingContextKeys.all });
                if (rawQuery.error) void rawQuery.refetch();
              }}
            >
              重试读取
            </button>
          </section>
        ) : (
          <>
            <section
              className="training-config-source"
              aria-busy={
                context.isPending ||
                context.mergedConfigIsFetching ||
                rawQuery.isPending ||
                rawQuery.isFetching ||
                busy
              }
            >
              <div>
                <span>方法文件</span>
                <strong title={selectedFile?.path || context.selectedFileId || "—"}>
                  {selectedFile?.path || context.selectedFileId || "—"}
                </strong>
              </div>
              <div>
                <span>硬件预设</span>
                <strong title={context.selectedPreset}>
                  {context.selectedPreset}
                </strong>
              </div>
              <div>
                <span>文件自有字段</span>
                <strong>{ownKeys.size}</strong>
              </div>
              <div>
                <span>待保存</span>
                <strong>{Object.keys(changes).length}</strong>
              </div>
            </section>

            <TrainingCommands editorView={editorView} state={state} libraryExpanded={libraryExpanded} onToggleLibrary={toggleLibrary}>
              <TrainingTools state={state} preflightLinks={fieldNavigation.preflightLinks} open={toolModal} onOpenChange={setToolModal} />
            </TrainingCommands>
            <TrainingWorkspaceLayout>
              <TrainingConfigLibrary
                expanded={libraryExpanded}
                files={context.files}
                libraryGroups={context.groups}
                preset={context.selectedPreset}
                gpuIds={state.deviceState.gpuIds}
                deviceSummary={state.deviceState.summary}
                deviceIssue={state.deviceState.issue}
                dirty={dirty}
                selectedPath={selectedFile?.path}
                disabled={context.isPending || rawQuery.isPending || busy}
                onSelect={guardedContext.selectConfigFile}
                onCloneFile={clone.openClone}
                onCreate={() => {
                  void confirmDiscard("新建配置").then((ok) => {
                    if (ok) setRawMode("new");
                  });
                }}
              />
              <TrainingEditor
                groupProps={fieldNavigation.groupProps}
                state={state}
                view={editorView.view}
                onViewChange={editorView.changeView}
                onOpenVramPlanner={() => setToolModal("vram")}
              />
            </TrainingWorkspaceLayout>
          </>
        )}
      </main>
      {promptsOpen && selectedFile && (
        <TrainingSamplePrompts
          file={selectedFile}
          promptFile={String(
            mergedConfig.sample_prompts || "",
          )}
          configRevision={rawQuery.data?.revision}
          modelFamily={String(state.draft.model_family ?? mergedConfig.model_family ?? "anima")}
          trainingTask={String(state.draft.qwen_image_2_1_task ?? mergedConfig.qwen_image_2_1_task ?? "t2i")}
          onClose={() => setPromptsOpen(false)}
          onSaved={async () => {
            await invalidateTrainingQueries(
              queryClient,
              selectedFile.path,
              context.selectedPreset,
            );
            setHydratedKey("");
          }}
        />
      )}
      {rawMode && (
        <TrainingRawEditor
          file={rawMode === "edit" ? selectedFile?.path : undefined}
          content={rawMode === "edit" ? rawQuery.data?.content || "" : ""}
          revision={rawMode === "edit" ? rawQuery.data?.revision : undefined}
          locked={rawMode === "edit" && locked}
          onClose={() => setRawMode(null)}
          onReload={async () => {
            await invalidateTrainingQueries(queryClient, selectedFile!.path, context.selectedPreset);
            setHydratedKey("");
            setRawMode(null);
          }}
          onSaved={async (file) => {
            await queryClient.invalidateQueries({
              queryKey: trainingContextKeys.files(),
            });
            await invalidateTrainingQueries(
              queryClient,
              file,
              context.selectedPreset,
            );
            context.selectConfigFile(file);
            setHydratedKey("");
            setRawMode(null);
          }}
        />
      )}
      {launchMode && selectedFile && (
        <TrainingLaunchDialog
          file={selectedFile}
          preset={context.selectedPreset}
          mode={launchMode}
          gpuIds={state.deviceState.gpuIds}
          deviceSummary={state.deviceState.summary}
          deviceIssue={state.deviceState.issue}
          onClose={() => setLaunchMode(null)}
        />
      )}
      {saveAsOpen && selectedFile ? (
        <TrainingSaveAsDialog
          initialName={`${selectedFile.filename?.replace(/\.toml$/i, "") || selectedFile.method || "training"}_copy`}
          busy={saveAs.isPending}
          error={saveAs.error?.message}
          onCancel={() => {
            if (!saveAs.isPending) setSaveAsOpen(false);
          }}
          onConfirm={(name) => saveAs.mutate(name)}
        />
      ) : null}
      {clone.sourceFile ? (
        <TrainingSaveAsDialog
          initialName={`${(clone.sourceFile.filename || clone.sourceFile.label || clone.sourceFile.method || "training").replace(/\.toml$/i, "")}_custom`}
          busy={clone.isPending}
          error={clone.error}
          onCancel={clone.closeClone}
          onConfirm={clone.confirmClone}
        />
      ) : null}
      {pendingContextSwitch ? (
        <InlineConfirmDialog
          title="放弃未保存修改？"
          message={`当前训练配置有未保存修改。${pendingContextSwitch.kind === "config" ? "切换配置" : "切换硬件预设"}会丢失这些修改，是否继续？`}
          confirmLabel="切换并放弃修改"
          danger
          confirmDisabled={contextSwitchConfirmDisabled}
          onCancel={cancelContextSwitch}
          onConfirm={confirmContextSwitch}
        />
      ) : null}
      {hotstart.intent && hotstart.status === "ready" && <InlineConfirmDialog
        title="应用热启动权重到草稿？"
        message={`${hotstart.intent.configFile} / ${hotstart.intent.preset}：只设置权重路径，从 step 0 开始，不恢复优化器、调度器或训练步数。兼容性检查基于已保存配置。${hotstart.dirty ? "当前其它未保存草稿修改会保留，但不属于此次兼容性检查范围。" : ""}不会自动保存或启动。`}
        confirmLabel="应用到草稿"
        onCancel={hotstart.cancel}
        onConfirm={hotstart.apply}
      />}
      {hotstart.intent && hotstart.status === "checking" && <p role="status">正在重新检查热启动权重</p>}
      {hotstart.status === "error" && <p role="alert">{hotstart.error} {hotstart.intent && <><button type="button" onClick={hotstart.retry}>重试检查</button><button type="button" onClick={hotstart.cancel}>取消热启动</button></>}</p>}
    </div>
    </TrainingFieldHelpProvider>
  );
}
