import {
  ArrowDown,
  ArrowUp,
  Copy,
  Download,
  FolderInput,
  FolderPlus,
  ListPlus,
  Pencil,
  Trash2,
  X,
} from "lucide-react";
import type { ContextMenuEntry } from "../../components/ContextMenu";
import type { TrainingConfigFile, TrainingConfigGroup } from "../../api/trainingContext";
import { isQueueableTrainingFile, queueableTrainingFiles } from "./trainingGroupQueue";
import {
  fileDisplayLabel,
  isFileEditable,
  isGroupLocked,
} from "./trainingLibraryOperations";

export type TrainingLibraryMenuTarget =
  | { kind: "file"; paths: string[]; anchorPath: string }
  | { kind: "group"; groupId: string };

type TrainingContextMenuHandlers = {
  onRenameFile: (file: TrainingConfigFile) => void;
  onCloneFile?: (file: TrainingConfigFile) => void;
  onMoveFiles: (paths: string[], targetGroupId: string) => void;
  onReorderFiles: (
    paths: string[],
    group: TrainingConfigGroup,
    direction: "up" | "down",
  ) => void;
  onDeleteFiles: (files: TrainingConfigFile[]) => void;
  onEnqueueFiles: (
    files: TrainingConfigFile[],
    group: TrainingConfigGroup,
    scopeLabel: string,
  ) => void;
  onClearMultiSelect: () => void;
  onCreateGroup: (movePathsAfterCreate?: string[]) => void;
  onRenameGroup: (group: TrainingConfigGroup) => void;
  onDeleteGroup: (group: TrainingConfigGroup) => void;
  onReorderGroup: (group: TrainingConfigGroup, direction: "up" | "down") => void;
  onExportGroup: (group: TrainingConfigGroup) => void;
  onEnqueueGroup: (group: TrainingConfigGroup) => void;
};

type BuildMenuParams = {
  target: TrainingLibraryMenuTarget;
  groups: TrainingConfigGroup[];
  disabled: boolean;
  dirty: boolean;
  searchActive: boolean;
  handlers: TrainingContextMenuHandlers;
};

function findFileWithGroup(groups: TrainingConfigGroup[], path: string) {
  for (const group of groups) {
    const file = group.files.find((entry) => entry.path === path);
    if (file) return { file, group };
  }
  return null;
}

function buildMoveSubmenu(
  groups: TrainingConfigGroup[],
  editablePaths: string[],
  currentGroupId: string | null,
  disabled: boolean,
  onMoveFiles: (paths: string[], targetGroupId: string) => void,
  onCreateGroup: (movePathsAfterCreate?: string[]) => void,
): ContextMenuEntry[] {
  const destinationGroups = groups.filter((entry) => !isGroupLocked(entry));
  const entries: ContextMenuEntry[] = destinationGroups.map((entry) => {
    const isCurrent = Boolean(currentGroupId && entry.id === currentGroupId);
    return {
      type: "item",
      id: `move-to-${entry.id}`,
      label: entry.label,
      hint: isCurrent ? "当前" : `${entry.files.length}`,
      checked: isCurrent,
      disabled: disabled || isCurrent,
      onSelect: () => onMoveFiles(editablePaths, entry.id),
    };
  });
  if (entries.length) {
    entries.push({ type: "separator", id: "move-sep" });
  }
  entries.push({
    type: "item",
    id: "move-create-group",
    label: "新建分组…",
    icon: <FolderPlus size={13} />,
    disabled,
    onSelect: () => onCreateGroup(editablePaths),
  });
  return entries;
}

function buildGroupMenuItems(
  group: TrainingConfigGroup,
  groups: TrainingConfigGroup[],
  mutateDisabled: boolean,
  queueDisabled: boolean,
  searchActive: boolean,
  handlers: TrainingContextMenuHandlers,
): ContextMenuEntry[] {
  const locked = isGroupLocked(group);
  const queueableCount = queueableTrainingFiles(group).length;
  const exportable = group.files.some((entry) =>
    entry.path.toLowerCase().endsWith(".toml"),
  );
  const editableGroups = groups.filter((entry) => !isGroupLocked(entry));
  const editableIndex = editableGroups.findIndex((entry) => entry.id === group.id);

  const items: ContextMenuEntry[] = [
    {
      type: "header",
      id: "group-header",
      label: `${group.label}（${group.files.length} 个配置）`,
    },
    {
      type: "item",
      id: "group-enqueue",
      label: "整组加入队列…",
      hint: queueableCount ? `${queueableCount} 项` : undefined,
      icon: <ListPlus size={13} />,
      disabled: queueDisabled || !queueableCount,
      onSelect: () => handlers.onEnqueueGroup(group),
    },
    {
      type: "item",
      id: "group-export",
      label: "导出分组 (.zip)",
      icon: <Download size={13} />,
      disabled: queueDisabled || !exportable,
      onSelect: () => handlers.onExportGroup(group),
    },
  ];

  if (!locked) {
    items.push(
      { type: "separator", id: "group-sep-manage" },
      {
        type: "item",
        id: "group-rename",
        label: "重命名分组…",
        icon: <Pencil size={13} />,
        disabled: mutateDisabled,
        onSelect: () => handlers.onRenameGroup(group),
      },
      {
        type: "item",
        id: "group-move-up",
        label: "上移分组",
        icon: <ArrowUp size={13} />,
        disabled: mutateDisabled || searchActive || editableIndex <= 0,
        onSelect: () => handlers.onReorderGroup(group, "up"),
      },
      {
        type: "item",
        id: "group-move-down",
        label: "下移分组",
        icon: <ArrowDown size={13} />,
        disabled:
          mutateDisabled ||
          searchActive ||
          editableIndex < 0 ||
          editableIndex >= editableGroups.length - 1,
        onSelect: () => handlers.onReorderGroup(group, "down"),
      },
      {
        type: "item",
        id: "group-create",
        label: "新建分组…",
        icon: <FolderPlus size={13} />,
        disabled: mutateDisabled,
        onSelect: () => handlers.onCreateGroup(),
      },
      { type: "separator", id: "group-sep-danger" },
      {
        type: "item",
        id: "group-delete",
        label: "删除分组…",
        icon: <Trash2 size={13} />,
        danger: true,
        disabled: mutateDisabled,
        onSelect: () => handlers.onDeleteGroup(group),
      },
    );
  }
  return items;
}

function resolveFileSelectionContext(target: Extract<TrainingLibraryMenuTarget, { kind: "file" }>, groups: TrainingConfigGroup[], searchActive: boolean) {
  const resolved = target.paths
    .map((path) => findFileWithGroup(groups, path))
    .filter((entry): entry is { file: TrainingConfigFile; group: TrainingConfigGroup } =>
      Boolean(entry),
    );
  if (!resolved.length) return null;

  const isMulti = resolved.length > 1;
  const editableResolved = resolved.filter(({ file, group }) =>
    isFileEditable(file, group),
  );
  const editableFiles = editableResolved.map(({ file }) => file);
  const editablePaths = editableFiles.map((file) => file.path);
  const readonlyCount = resolved.length - editableResolved.length;
  const queueableFiles = resolved
    .map(({ file }) => file)
    .filter(isQueueableTrainingFile);

  const uniqueEditableGroupIds = new Set(
    editableResolved.map(({ group }) => group.id),
  );
  const sharedGroup =
    uniqueEditableGroupIds.size === 1 ? editableResolved[0].group : null;
  const sharedGroupLocked = sharedGroup ? isGroupLocked(sharedGroup) : true;

  let canMoveUp = false;
  let canMoveDown = false;
  if (sharedGroup && !sharedGroupLocked && editablePaths.length > 0 && !searchActive) {
    const indices = editablePaths
      .map((path) => sharedGroup.files.findIndex((entry) => entry.path === path))
      .filter((idx) => idx >= 0);
    if (indices.length === editablePaths.length) {
      canMoveUp = Math.min(...indices) > 0;
      canMoveDown = Math.max(...indices) < sharedGroup.files.length - 1;
    }
  }

  return { resolved, isMulti, editableResolved, editableFiles, editablePaths, readonlyCount, queueableFiles, sharedGroup, canMoveUp, canMoveDown };
}

export function buildTrainingContextMenuItems({
  target,
  groups,
  disabled,
  dirty,
  searchActive,
  handlers,
}: BuildMenuParams): ContextMenuEntry[] {
  const mutateDisabled = disabled || dirty;

  if (target.kind === "group") {
    const group = groups.find((entry) => entry.id === target.groupId);
    if (!group) return [];
    return buildGroupMenuItems(
      group,
      groups,
      mutateDisabled,
      disabled || dirty,
      searchActive,
      handlers,
    );
  }

  const context = resolveFileSelectionContext(target, groups, searchActive);
  if (!context) return [];
  return buildFileMenuItems({ ...context, groups, mutateDisabled, handlers });
}

function buildFileMenuItems({
  resolved, isMulti, editableResolved, editableFiles, editablePaths, readonlyCount,
  queueableFiles, sharedGroup, canMoveUp, canMoveDown, groups, mutateDisabled, handlers,
}: NonNullable<ReturnType<typeof resolveFileSelectionContext>> & {
  groups: TrainingConfigGroup[];
  mutateDisabled: boolean;
  handlers: TrainingContextMenuHandlers;
}): ContextMenuEntry[] {
  const headerLabel = isMulti
    ? readonlyCount > 0
      ? `已选择 ${resolved.length} 个配置（含 ${readonlyCount} 个只读）`
      : `已选择 ${resolved.length} 个配置`
    : editableResolved.length === 0
      ? `${fileDisplayLabel(resolved[0].file)}（只读）`
      : fileDisplayLabel(resolved[0].file);

  const items: ContextMenuEntry[] = [
    { type: "header", id: "file-header", label: headerLabel },
  ];

  if (!isMulti) {
    const single = resolved[0];
    const singleEditable = editableResolved.length === 1;
    if (singleEditable) {
      items.push({
        type: "item",
        id: "file-rename",
        label: "重命名…",
        icon: <Pencil size={13} />,
        disabled: mutateDisabled,
        onSelect: () => handlers.onRenameFile(single.file),
      });
    }
    if (handlers.onCloneFile) {
      items.push({
        type: "item",
        id: "file-clone",
        label: singleEditable ? "复制配置…" : "基于模板派生副本…",
        icon: <Copy size={13} />,
        disabled: mutateDisabled,
        onSelect: () => handlers.onCloneFile!(single.file),
      });
    }
  }

  if (editablePaths.length > 0) {
    items.push({
      type: "submenu",
      id: "file-move-group",
      label: isMulti ? `移动到分组（${editablePaths.length} 项）` : "移动到分组",
      icon: <FolderInput size={13} />,
      disabled: mutateDisabled,
      items: buildMoveSubmenu(
        groups,
        editablePaths,
        sharedGroup?.id ?? null,
        mutateDisabled,
        handlers.onMoveFiles,
        handlers.onCreateGroup,
      ),
    });

    items.push(
      {
        type: "item",
        id: "file-move-up",
        label: isMulti ? "所选上移" : "上移配置",
        icon: <ArrowUp size={13} />,
        disabled: mutateDisabled || !canMoveUp,
        onSelect: () =>
          sharedGroup && handlers.onReorderFiles(editablePaths, sharedGroup, "up"),
      },
      {
        type: "item",
        id: "file-move-down",
        label: isMulti ? "所选下移" : "下移配置",
        icon: <ArrowDown size={13} />,
        disabled: mutateDisabled || !canMoveDown,
        onSelect: () =>
          sharedGroup && handlers.onReorderFiles(editablePaths, sharedGroup, "down"),
      },
    );
  }

  if (queueableFiles.length > 0) {
    const anchorGroup = resolved[0].group;
    items.push(
      { type: "separator", id: "file-sep-queue" },
      {
        type: "item",
        id: "file-enqueue",
        label: isMulti ? `加入训练队列（${queueableFiles.length} 项）…` : "加入训练队列…",
        icon: <ListPlus size={13} />,
        disabled: mutateDisabled,
        onSelect: () =>
          handlers.onEnqueueFiles(
            queueableFiles,
            anchorGroup,
            isMulti ? `已选 ${queueableFiles.length} 个配置` : fileDisplayLabel(queueableFiles[0]),
          ),
      },
    );
  }

  if (isMulti) {
    items.push(
      { type: "separator", id: "file-sep-select" },
      {
        type: "item",
        id: "file-clear-selection",
        label: "取消多选",
        hint: "Esc",
        icon: <X size={13} />,
        onSelect: handlers.onClearMultiSelect,
      },
    );
  }

  if (editableFiles.length > 0) {
    items.push(
      { type: "separator", id: "file-sep-danger" },
      {
        type: "item",
        id: "file-delete",
        label: isMulti ? `删除所选配置（${editableFiles.length} 项）…` : "删除配置…",
        icon: <Trash2 size={13} />,
        danger: true,
        disabled: mutateDisabled,
        onSelect: () => handlers.onDeleteFiles(editableFiles),
      },
    );
  }

  return items;
}
