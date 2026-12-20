import { useEffect, useState } from "react";
import { ClipboardCheck, Gpu } from "lucide-react";
import { CommandDialog } from "../../components/CommandDialog";
import { TrainingEstimate } from "./TrainingEstimate";
import { TrainingPatchPreview } from "./TrainingPatchPreview";
import { TrainingPreflightPanel } from "./TrainingPreflightPanel";
import { TrainingVramPlanner } from "./TrainingVramPlanner";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";

export type TrainingToolModal = "estimate" | "validation" | "vram" | null;

export function TrainingTools({
  state,
  open: controlledOpen,
  onOpenChange,
}: {
  state: ReturnType<typeof useTrainingWorkspace>;
  open?: TrainingToolModal;
  onOpenChange?: (next: TrainingToolModal) => void;
}) {
  const [localOpen, setLocalOpen] = useState<TrainingToolModal>(null);
  const open = controlledOpen !== undefined ? controlledOpen : localOpen;
  const setOpen = onOpenChange ?? setLocalOpen;
  const { preview, preflight } = state;

  useEffect(() => {
    if (preview.submittedAt) setOpen("validation");
  }, [preview.submittedAt]);
  useEffect(() => {
    if (preflight.submittedAt) setOpen("validation");
  }, [preflight.submittedAt]);

  return (
    <>
      <button
        type="button"
        className="compact-tool training-vram-command"
        title="显存规划"
        aria-label="显存规划"
        disabled={!state.selectedFile || state.busy}
        onClick={() => setOpen("vram")}
      >
        <Gpu size={16} />
        <span>显存规划</span>
      </button>
      <button
        type="button"
        className="compact-tool training-validation-command"
        title="查看变更对比与兼容预检结果"
        aria-label="预览与预检"
        onClick={() => setOpen("validation")}
      >
        <ClipboardCheck size={16} />
        <span>变更与预检</span>
      </button>
      {open === "vram" && <TrainingVramPlanner state={state} onClose={() => setOpen(null)} />}
      {open && open !== "vram" && (
        <CommandDialog
          title={open === "estimate" ? "训练量估算" : "预览与预检"}
          onClose={() => setOpen(null)}
        >
          {open === "estimate" ? (
            <TrainingEstimate
              file={state.selectedFile}
              preset={state.context.selectedPreset}
              dirty={state.dirty}
            />
          ) : (
            <>
              <div className="toolbar">
                <button
                  type="button"
                  disabled={!state.dirty || state.busy || Boolean(state.patch.error)}
                  onClick={() => preview.mutate()}
                >
                  预览变更
                </button>
                <button
                  type="button"
                  disabled={state.commandBlocked || Boolean(state.deviceState.issue)}
                  onClick={() => state.beforeAction("preflight")}
                >
                  {state.dirty ? "保存并预检" : "运行预检测"}
                </button>
              </div>
              <TrainingPatchPreview
                preview={preview.data}
                pending={preview.isPending}
                error={preview.error?.message}
              />
              <TrainingPreflightPanel
                result={preflight.data}
                pending={preflight.isPending}
                error={preflight.error?.message}
                onLocate={(key) => {
                  const directTarget = state.fields.find((field) => field.key === key);
                  const datasetSourceKey = key === "source_image_dir"
                    || key === "datasets"
                    || /^dataset_\d+_(source_dir|image_dir)$/.test(key);
                  const target = state.fields.find((field) => field.key === "dataset_config");
                  const locateKey = datasetSourceKey && target && (!directTarget || key === "source_image_dir" || key === "datasets")
                    ? "dataset_config"
                    : key;
                  const locateField = locateKey === "dataset_config" && datasetSourceKey
                    ? target
                    : directTarget;
                  if (locateField) state.setActiveStage(locateField.group);
                  setOpen(null);
                  if (locateKey === "dataset_config" && datasetSourceKey) {
                    state.setFieldView("applicable");
                  } else {
                    state.setFieldView("all");
                  }
                  state.setFieldSearch(locateKey);
                  requestAnimationFrame(() => {
                    const field = document.getElementById(`training-field-${locateKey}`);
                    if (field && typeof field.scrollIntoView === "function") {
                      field.scrollIntoView({ block: "center" });
                    }
                    const control = field?.querySelector<HTMLElement>("input, select, textarea");
                    if (control && !control.matches(":disabled")) control.focus({ preventScroll: true });
                    else field?.focus({ preventScroll: true });
                  });
                }}
              />
            </>
          )}
        </CommandDialog>
      )}
    </>
  );
}
