import { useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ContextMenu } from "../../components/ContextMenu";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import {
  trainingContextKeys,
  type TrainingConfigFile,
  type TrainingConfigGroup,
} from "../../api/trainingContext";
import { downloadTrainingGroup } from "./downloadTrainingGroup";
import { TrainingGroupQueueDialog } from "./TrainingGroupQueueDialog";
import {
  TrainingLibraryNameDialog,
  type LibraryNameAction,
} from "./TrainingLibraryNameDialog";
import {
  buildTrainingContextMenuItems,
  type TrainingLibraryMenuTarget,
} from "./buildTrainingContextMenuItems";
import {
  createTrainingGroup,
  deleteTrainingConfigFiles,
  deleteTrainingGroup,
  fileDisplayLabel,
  formatBatchFailureMessage,
  moveTrainingFilesToGroup,
  renameTrainingConfigFile,
  renameTrainingGroup,
  reorderTrainingFilesInGroup,
  reorderTrainingGroup,
} from "./trainingLibraryOperations";

export type OpenContextMenuState = {
  x: number;
  y: number;
  target: TrainingLibraryMenuTarget;
};

type ConfirmDialogState =
  | { kind: "delete-files"; files: TrainingConfigFile[] }
  | { kind: "delete-group"; group: TrainingConfigGroup };

type QueueDialogState = {
  group: TrainingConfigGroup;
  filesOverride?: TrainingConfigFile[];
  scopeLabel?: string;
};

function formatDeleteConfirmMessage(confirmState: ConfirmDialogState | null): string {
  if (!confirmState) return "";
  if (confirmState.kind === "delete-group") {
    return `删除分组“${confirmState.group.label}”？组内的配置文件会保留并归回默认分组。`;
  }
  const { files } = confirmState;
  if (files.length === 1) {
    return `确认永久删除配置文件“${fileDisplayLabel(files[0])}”？此操作不可撤销。`;
  }
  const preview = files.slice(0, 5).map(fileDisplayLabel).join("、");
  const extra = files.length > 5 ? ` 等 ${files.length} 个配置` : "";
  return `确认永久删除已选的 ${files.length} 个配置文件（${preview}${extra}）？此操作不可撤销。`;
}

export function TrainingLibraryContextMenu({
  menu,
  groups,
  selectedPath,
  disabled,
  dirty,
  searchActive,
  preset,
  gpuIds,
  deviceSummary,
  deviceIssue,
  onClose,
  onRenamed,
  onCloneFile,
  onClearMultiSelect,
  onFeedback,
}: {
  menu: OpenContextMenuState | null;
  groups: TrainingConfigGroup[];
  selectedPath?: string;
  disabled: boolean;
  dirty: boolean;
  searchActive: boolean;
  preset: string;
  gpuIds: string[];
  deviceSummary: string;
  deviceIssue: string;
  onClose: () => void;
  onRenamed: (path: string) => void;
  onCloneFile?: (file: TrainingConfigFile) => void;
  onClearMultiSelect: () => void;
  onFeedback: (feedback: { tone: "error" | "status"; message: string } | null) => void;
}) {
  const qc = useQueryClient();
  const [nameAction, setNameAction] = useState<LibraryNameAction | null>(null);
  const [confirmState, setConfirmState] = useState<ConfirmDialogState | null>(null);
  const [queueState, setQueueState] = useState<QueueDialogState | null>(null);

  const refreshFiles = () =>
    qc.invalidateQueries({ queryKey: trainingContextKeys.files() });

  const actionMutation = useMutation({
    mutationFn: (operation: () => Promise<{ file?: string; notice?: string; error?: string }>) =>
      operation(),
    retry: false,
    onMutate: () => onFeedback(null),
    onSuccess: async (result) => {
      await refreshFiles();
      if (result.file) onRenamed(result.file);
      setNameAction(null);
      setConfirmState(null);
      if (result.error) {
        onFeedback({ tone: "error", message: result.error });
      } else if (result.notice) {
        onFeedback({ tone: "status", message: result.notice });
      }
    },
    onError: (error) => {
      onFeedback({
        tone: "error",
        message: error instanceof Error ? error.message : String(error),
      });
    },
  });

  const exportGroupMutation = useMutation({
    mutationFn: downloadTrainingGroup,
    retry: false,
    onMutate: () => onFeedback(null),
    onError: (error) => {
      onFeedback({
        tone: "error",
        message: error instanceof Error ? error.message : String(error),
      });
    },
  });

  const resetActionFeedback = () => {
    actionMutation.reset();
    onFeedback(null);
  };

  const busy =
    disabled ||
    actionMutation.isPending ||
    exportGroupMutation.isPending ||
    Boolean(nameAction) ||
    Boolean(confirmState) ||
    Boolean(queueState);

  const openNameAction = (action: LibraryNameAction) => {
    resetActionFeedback();
    setNameAction(action);
  };

  const items = useMemo(() => {
    if (!menu) return [];
    return buildTrainingContextMenuItems({
      target: menu.target,
      groups,
      disabled: busy,
      dirty,
      searchActive,
      handlers: {
        onRenameFile: (file) => {
          const source = file.path;
          openNameAction({
            title: "重命名文件",
            filename: true,
            initialName: file.filename || source.split("/").pop() || "",
            submit: async (name) => {
              const res = await renameTrainingConfigFile(source, name);
              return {
                file: source === selectedPath ? res.file : undefined,
              };
            },
          });
        },
        onCloneFile,
        onMoveFiles: (paths, targetGroupId) => {
          actionMutation.mutate(async () => {
            const result = await moveTrainingFilesToGroup(paths, targetGroupId);
            if (paths.length > 1 && result.succeeded.length) {
              onClearMultiSelect();
            }
            if (result.failures.length) {
              return { error: formatBatchFailureMessage("移动", result) };
            }
            return {
              notice:
                paths.length > 1 ? `已移动 ${result.succeeded.length} 个配置` : undefined,
            };
          });
        },
        onReorderFiles: (paths, group, direction) => {
          actionMutation.mutate(async () => {
            const result = await reorderTrainingFilesInGroup(paths, group, direction);
            if (result.failures.length) {
              return { error: formatBatchFailureMessage("调整顺序", result) };
            }
            return {};
          });
        },
        onDeleteFiles: (files) => {
          resetActionFeedback();
          setConfirmState({ kind: "delete-files", files });
        },
        onEnqueueFiles: (files, group, scopeLabel) => {
          setQueueState({ group, filesOverride: files, scopeLabel });
        },
        onClearMultiSelect,
        onCreateGroup: (movePathsAfterCreate) => {
          openNameAction({
            title: movePathsAfterCreate?.length ? "新建分组并移入" : "新建分组",
            initialName: "",
            submit: async (label) => {
              const created = await createTrainingGroup(label);
              const newGroupId = created?.group?.id;
              if (movePathsAfterCreate?.length && newGroupId) {
                const moved = await moveTrainingFilesToGroup(
                  movePathsAfterCreate,
                  newGroupId,
                );
                if (movePathsAfterCreate.length > 1 && moved.succeeded.length) {
                  onClearMultiSelect();
                }
                if (moved.failures.length) {
                  throw new Error(formatBatchFailureMessage("移入新建分组", moved));
                }
              }
              return {};
            },
          });
        },
        onRenameGroup: (group) => {
          openNameAction({
            title: "重命名分组",
            initialName: group.label,
            submit: (label) => renameTrainingGroup(group.id, label),
          });
        },
        onDeleteGroup: (group) => {
          resetActionFeedback();
          setConfirmState({ kind: "delete-group", group });
        },
        onReorderGroup: (group, direction) => {
          actionMutation.mutate(async () => {
            await reorderTrainingGroup(group.id, direction);
            return {};
          });
        },
        onExportGroup: (group) => exportGroupMutation.mutate(group.id),
        onEnqueueGroup: (group) => setQueueState({ group }),
      },
    });
  }, [
    menu,
    groups,
    busy,
    dirty,
    searchActive,
    selectedPath,
    onCloneFile,
    onClearMultiSelect,
    onFeedback,
  ]);

  const confirmMessage = formatDeleteConfirmMessage(confirmState);

  const handleConfirmAction = () => {
    if (!confirmState) return;
    if (confirmState.kind === "delete-group") {
      const groupId = confirmState.group.id;
      actionMutation.mutate(async () => {
        await deleteTrainingGroup(groupId);
        return { notice: `已删除分组“${confirmState.group.label}”` };
      });
      return;
    }
    const paths = confirmState.files.map((entry) => entry.path);
    actionMutation.mutate(async () => {
      const result = await deleteTrainingConfigFiles(paths);
      onClearMultiSelect();
      if (result.failures.length) {
        return { error: formatBatchFailureMessage("删除", result) };
      }
      return {
        notice:
          result.succeeded.length > 1
            ? `已删除 ${result.succeeded.length} 个配置`
            : "已删除配置文件",
      };
    });
  };

  return (
    <>
      <ContextMenu
        open={Boolean(menu && items.length)}
        x={menu?.x ?? 0}
        y={menu?.y ?? 0}
        items={items}
        ariaLabel="配置库快捷菜单"
        onClose={onClose}
      />
      {nameAction &&
        createPortal(
          <TrainingLibraryNameDialog
            action={nameAction}
            busy={actionMutation.isPending}
            error={actionMutation.error?.message}
            onClose={() => {
              if (!actionMutation.isPending) setNameAction(null);
            }}
            onSubmit={(name) => {
              if (!actionMutation.isPending) {
                actionMutation.mutate(() => nameAction.submit(name));
              }
            }}
          />,
          document.body,
        )}
      {confirmState &&
        createPortal(
          <InlineConfirmDialog
            title={
              confirmState.kind === "delete-group"
                ? "删除分组"
                : confirmState.files.length > 1
                  ? `删除 ${confirmState.files.length} 个配置`
                  : "删除配置"
            }
            message={confirmMessage}
            confirmLabel="确认删除"
            danger
            busy={actionMutation.isPending}
            onCancel={() => {
              if (!actionMutation.isPending) setConfirmState(null);
            }}
            onConfirm={handleConfirmAction}
          />,
          document.body,
        )}
      {queueState &&
        createPortal(
          <TrainingGroupQueueDialog
            group={queueState.group}
            filesOverride={queueState.filesOverride}
            scopeLabel={queueState.scopeLabel}
            preset={preset}
            gpuIds={gpuIds}
            deviceSummary={deviceSummary}
            deviceIssue={deviceIssue}
            onClose={() => setQueueState(null)}
          />,
          document.body,
        )}
    </>
  );
}
