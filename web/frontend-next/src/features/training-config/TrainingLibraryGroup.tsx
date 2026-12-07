import { useEffect, useState, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";
import { useTrainingDragFeedback } from "./trainingDragFeedback";
import { TrainingLibraryActions } from "./TrainingLibraryActions";
import { useDroppable } from "@dnd-kit/core";
import { groupDropId } from "./trainingLibraryDrag";
import {
  SortableContext,
  useSortable,
  verticalListSortingStrategy,
} from "@dnd-kit/sortable";
import { Check, ChevronDown, ChevronRight, Copy, GripVertical } from "lucide-react";
import {
  type TrainingConfigFile,
  type TrainingConfigGroup,
} from "../../api/trainingContext";
import { isMultiSelectModifier } from "../../components/useLibraryMultiSelect";

type Props = {
  group: TrainingConfigGroup;
  files: TrainingConfigFile[];
  selectedPath?: string;
  multiSelectedSet?: ReadonlySet<string>;
  contextTargetPaths?: ReadonlySet<string>;
  contextTargetGroupId?: string | null;
  disabled?: boolean;
  dirty?: boolean;
  onSelect: (path: string) => void;
  onItemClick?: (path: string, event: ReactMouseEvent<HTMLButtonElement>) => void;
  onItemContextMenu?: (file: TrainingConfigFile, event: ReactMouseEvent) => void;
  onGroupContextMenu?: (group: TrainingConfigGroup, event: ReactMouseEvent) => void;
  onCloneFile?: (file: TrainingConfigFile) => void;
  groups: TrainingConfigGroup[];
  searchActive: boolean;
  duplicateLabels?: ReadonlySet<string>;
  expanded?: boolean;
  onToggleExpanded?: (nextOpen: boolean) => void;
  defaultExpanded?: boolean;
  detailedManagement: boolean;
  preset: string;
  gpuIds: string[];
  deviceSummary: string;
  deviceIssue: string;
};

export function TrainingLibraryGroup({
  group,
  files,
  selectedPath,
  multiSelectedSet,
  contextTargetPaths,
  contextTargetGroupId,
  disabled,
  dirty,
  onSelect,
  onItemClick,
  onItemContextMenu,
  onGroupContextMenu,
  onCloneFile,
  groups,
  searchActive,
  duplicateLabels,
  expanded,
  onToggleExpanded,
  defaultExpanded,
  detailedManagement,
  preset,
  gpuIds,
  deviceSummary,
  deviceIssue,
}: Props) {
  const [localOpen, setLocalOpen] = useState(
    () =>
      defaultExpanded ??
      (!group.locked &&
        !group.readonly &&
        group.id !== "gui_methods" &&
        !group.files.every((file) => file.locked || file.readonly)),
  );
  const open = expanded ?? localOpen;
  const setOpen = (nextOpen: boolean) => {
    setLocalOpen(nextOpen);
    onToggleExpanded?.(nextOpen);
  };
  const locked = Boolean(
    disabled ||
    dirty ||
    searchActive ||
    group.locked ||
    group.readonly ||
    (multiSelectedSet && multiSelectedSet.size > 0),
  );
  const feedback = useTrainingDragFeedback();
  useEffect(() => {
    if (feedback.pendingGroup === group.id) {
      setLocalOpen(true);
      onToggleExpanded?.(true);
    }
  }, [feedback.pendingGroup, group.id, onToggleExpanded]);
  const { setNodeRef, isOver } = useDroppable({
    id: groupDropId(group.id),
    disabled: locked,
  });

  return (
    <section
      className="training-library-group"
      ref={setNodeRef}
      data-drop-over={isOver && Boolean(feedback.target?.placement)}
      data-drop-end={
        feedback.target?.over === groupDropId(group.id) &&
        Boolean(feedback.target?.placement)
      }
    >
      <header
        className="training-library-group-heading"
        data-context-target={contextTargetGroupId === group.id || undefined}
        onContextMenu={(event) => {
          if (!onGroupContextMenu) return;
          event.preventDefault();
          event.stopPropagation();
          onGroupContextMenu(group, event);
        }}
      >
        <button
          type="button"
          className="training-library-group-toggle"
          aria-expanded={open || searchActive}
          onClick={() => setOpen(!open)}
        >
          {open || searchActive ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <span className="training-library-group-title">
            <strong>{group.label}</strong>
            <small>{files.length}</small>
          </span>
        </button>
        <TrainingLibraryActions
          scope="group"
          groups={groups}
          targetGroup={group}
          detailedManagement={detailedManagement}
          preset={preset}
          gpuIds={gpuIds}
          deviceSummary={deviceSummary}
          deviceIssue={deviceIssue}
          disabled={Boolean(disabled || dirty || searchActive)}
          onRenamed={onSelect}
        />
      </header>
      {(open || searchActive) && (
        <SortableContext
          items={files.map((file) => file.path)}
          strategy={verticalListSortingStrategy}
        >
          {files.map((file) => (
            <SortableFile
              key={file.path}
              file={file}
              selected={file.path === selectedPath}
              multiSelected={Boolean(multiSelectedSet?.has(file.path))}
              contextTarget={Boolean(contextTargetPaths?.has(file.path))}
              disabled={Boolean(disabled)}
              dragDisabled={locked || Boolean(file.locked || file.readonly)}
              onSelect={onSelect}
              onItemClick={onItemClick}
              onItemContextMenu={onItemContextMenu}
              onCloneFile={onCloneFile}
              groups={groups}
              group={group}
              searchActive={searchActive}
              showPath={Boolean(
                searchActive ||
                duplicateLabels?.has(
                  file.label || file.filename || file.path.split("/").pop() || file.path,
                ),
              )}
              actionsDisabled={Boolean(disabled || dirty || searchActive)}
              detailedManagement={detailedManagement}
            />
          ))}
        </SortableContext>
      )}
    </section>
  );
}

function SortableFile({
  file,
  selected,
  multiSelected,
  contextTarget,
  disabled,
  dragDisabled,
  onSelect,
  onItemClick,
  onItemContextMenu,
  onCloneFile,
  groups,
  group,
  showPath,
  actionsDisabled,
  detailedManagement,
}: {
  file: TrainingConfigFile;
  selected: boolean;
  multiSelected: boolean;
  contextTarget: boolean;
  disabled: boolean;
  dragDisabled: boolean;
  onSelect: (path: string) => void;
  onItemClick?: (path: string, event: ReactMouseEvent<HTMLButtonElement>) => void;
  onItemContextMenu?: (file: TrainingConfigFile, event: ReactMouseEvent) => void;
  onCloneFile?: (file: TrainingConfigFile) => void;
  groups: TrainingConfigGroup[];
  group: TrainingConfigGroup;
  searchActive: boolean;
  showPath: boolean;
  actionsDisabled: boolean;
  detailedManagement: boolean;
}) {
  const { setNodeRef, setActivatorNodeRef, attributes, listeners, isDragging } =
    useSortable({ id: file.path, disabled: dragDisabled });
  const feedback = useTrainingDragFeedback();
  const drop =
    feedback.target?.over === file.path && feedback.target.placement
      ? feedback.target.after
        ? "after"
        : "before"
      : undefined;
  const label = file.label || file.filename || file.path.split("/").pop() || file.path;
  const isReadonly = Boolean(file.locked || file.readonly || group.locked || group.readonly);
  const useItemHoldDrag = !detailedManagement && !dragDisabled;

  const itemDragProps = useItemHoldDrag
    ? {
        ...attributes,
        ...listeners,
        onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => {
          // Do not arm drag when multi-selecting with modifier keys or right-clicking.
          if (event.button !== 0 || isMultiSelectModifier(event)) return;
          listeners?.onPointerDown?.(event);
        },
      }
    : {};

  const handleRowContextMenu = (event: ReactMouseEvent) => {
    if (!onItemContextMenu) return;
    event.preventDefault();
    event.stopPropagation();
    onItemContextMenu(file, event);
  };

  return (
    <div
      ref={setNodeRef}
      className="training-library-row"
      data-dragging={isDragging}
      data-drop-position={drop}
      data-multi-selected={multiSelected || undefined}
      data-context-target={contextTarget || undefined}
      onContextMenu={handleRowContextMenu}
    >
      {detailedManagement && !dragDisabled && (
        <button
          type="button"
          className="training-library-drag"
          ref={setActivatorNodeRef}
          {...attributes}
          {...listeners}
          aria-label={`拖动排序 ${label}`}
          title={`拖动排序 ${label}`}
        >
          <GripVertical size={13} />
        </button>
      )}
      <button
        ref={useItemHoldDrag ? setActivatorNodeRef : undefined}
        type="button"
        className="training-library-item"
        data-selected={selected}
        data-multi-selected={multiSelected || undefined}
        data-context-target={contextTarget || undefined}
        data-hold-drag={useItemHoldDrag}
        disabled={disabled}
        title={file.path}
        onMouseDown={(event) => {
          if (isMultiSelectModifier(event)) event.preventDefault();
        }}
        onClick={(event) => {
          if (onItemClick) onItemClick(file.path, event);
          else onSelect(file.path);
        }}
        {...itemDragProps}
      >
        <span className="training-library-file-copy">
          <strong>{label}</strong>
          {showPath && <small>{file.path}</small>}
        </span>
        {multiSelected ? (
          <span
            className="training-library-multi-badge"
            aria-hidden="true"
            title="已加入多选（Shift+点击可取消）"
          >
            <Check size={11} />
          </span>
        ) : isReadonly && !onCloneFile ? (
          <small className="training-library-readonly-tag">只读</small>
        ) : null}
      </button>
      {onCloneFile && !detailedManagement && (
        <button
          type="button"
          className="training-library-clone-btn"
          disabled={actionsDisabled}
          title={isReadonly ? `基于模板 ${label} 创建可编辑配置` : `复制 ${label}`}
          aria-label={`复制配置 ${label}`}
          onClick={() => onCloneFile(file)}
        >
          <Copy size={12} aria-hidden="true" />
          {isReadonly && <span>派生</span>}
        </button>
      )}
      {detailedManagement && !(file.locked || file.readonly) && (
        <TrainingLibraryActions
          scope="file"
          groups={groups}
          targetGroup={group}
          file={file}
          disabled={actionsDisabled}
          onRenamed={onSelect}
        />
      )}
    </div>
  );
}
