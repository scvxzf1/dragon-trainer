import { patchHistoryListCache } from "./historyCache";
import {
  createContext,
  cloneElement,
  isValidElement,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type ComponentPropsWithRef,
  type ReactElement,
} from "react";
import { createPortal } from "react-dom";
import {
  DndContext,
  DragOverlay,
  PointerSensor,
  KeyboardSensor,
  useDraggable,
  useDroppable,
  useSensor,
  useSensors,
  type DragEndEvent,
} from "@dnd-kit/core";
import {
  useIsMutating,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query";
import { GripVertical } from "lucide-react";
import { InlineConfirmDialog } from "../../components/InlineConfirmDialog";
import {
  batchUpdateHistoryTasks,
  historyKeys,
  saveHistoryCollections,
  type HistoryCollections,
  type HistoryTaskSummary,
} from "./api";
import {
  historyCollectionNames,
  historyConfigOrder,
  historyDragSelection,
  moveHistoryOrder,
} from "./historyOrder";
import {
  historyCollision,
  acceptsHistoryDrop,
  historyKeyboardCoordinates,
  type HistoryDragData,
} from "./historyDrag";

type DragCommand =
  | { kind: 'reorder'; settings: HistoryCollections }
  | { kind: 'move'; ids: string[]; collection: string };

const DragBusy = createContext(false);

class HistoryKeyboardSensor extends KeyboardSensor {
  static activators = KeyboardSensor.activators.map((activator) => ({
    ...activator,
    handler: (...args: Parameters<typeof activator.handler>) => {
      const [event, options, context] = args;
      const sidebar = event.target instanceof Element &&
        Boolean(event.target.closest(".history-sidebar-activator"));
      const code = event.nativeEvent.code;
      if (sidebar ? code !== "F2" : code !== "Space" && code !== "Enter")
        return false;
      return activator.handler(event, {
        ...options,
        keyboardCodes: {
          start: ["F2", "Space", "Enter"],
          end: ["Space", "Enter"],
          cancel: ["Escape"],
        },
      }, context);
    },
  }));
}

export function runHistoryDragConfirmation(
  capturedScope: string,
  currentScope: string,
  disabled: boolean,
  command: () => void,
) {
  if (disabled || capturedScope !== currentScope) return false;
  command();
  return true;
}

export function HistoryDrag({
  children,
  tasks,
  settings,
  selected,
  selectionScope,
  disabled,
  onMoved,
}: {
  children: ReactNode;
  tasks: HistoryTaskSummary[];
  settings?: HistoryCollections;
  selected: string[];
  selectionScope: string;
  disabled: boolean;
  onMoved: () => void;
}) {
  const qc = useQueryClient();
  const lock = useRef(false);
  const selectionScopeRef = useRef(selectionScope);
  selectionScopeRef.current = selectionScope;
  const pending = useIsMutating({ mutationKey: ["training-history"] }) > 0;
  const [active, setActive] = useState<HistoryDragData>();
  const [confirmation, setConfirmation] = useState<{
    message: string;
    command: DragCommand;
    scope: string;
    danger?: boolean;
  }>();
  useEffect(() => {
    if (disabled) {
      setActive(undefined);
      setConfirmation(undefined);
    }
  }, [disabled]);
  useEffect(() => {
    setActive(undefined);
    setConfirmation(undefined);
  }, [selectionScope]);
  const mutation = useMutation({
    mutationKey: historyKeys.collections,
    mutationFn: async (command: DragCommand) => command.kind === 'reorder'
      ? { kind: 'reorder' as const, settings: await saveHistoryCollections(command.settings) }
      : { kind: 'move' as const, result: await batchUpdateHistoryTasks({ action: 'set_group', task_ids: command.ids, group: command.collection }) },
    retry: false,
    onMutate: async command => {
      if (command.kind !== 'reorder') return;
      await qc.cancelQueries({ queryKey: historyKeys.collections });
      const previous = qc.getQueryData<HistoryCollections>(historyKeys.collections);
      qc.setQueryData(historyKeys.collections, command.settings);
      return previous;
    },
    onSuccess: data => {
      if (data.kind === 'reorder') {
        if (data.settings?.collection_order) qc.setQueryData(historyKeys.collections, data.settings);
      } else {
        patchHistoryListCache(qc, data.result);
        onMoved();
      }
    },
    onError: (_error, command, previous) => {
      if (command.kind === 'reorder' && previous) qc.setQueryData(historyKeys.collections, previous);
    },
    onSettled: async (_result, _error, command) => {
      try {
        if (command.kind === 'move') await Promise.all([
          qc.invalidateQueries({ queryKey: historyKeys.collections }),
          qc.invalidateQueries({ queryKey: historyKeys.list }),
        ]);
      } finally { lock.current = false; }
    },
  });
  const sensors = useSensors(
    useSensor(PointerSensor, {
      activationConstraint: { delay: 200, tolerance: 24 },
      bypassActivationConstraint: ({ event }) =>
        event.target instanceof Element && Boolean(event.target.closest(".history-drag-handle")),
    }),
    useSensor(HistoryKeyboardSensor, { coordinateGetter: historyKeyboardCoordinates }),
  );
  function drop({ active, over }: DragEndEvent) {
    setActive(undefined);
    if (!over || active.id === over.id || disabled || pending || lock.current || !settings)
      return;
    const source = active.data.current as HistoryDragData;
    const target = over.data.current as HistoryDragData;
    if (!acceptsHistoryDrop(source, target)) return;
    let command: DragCommand | undefined;
    if (source.kind === "collection" && target.kind === "collection") {
      command = { kind: "reorder", settings: {
          ...settings,
          collection_order: moveHistoryOrder(
            historyCollectionNames(tasks, settings),
            source.collection,
            target.collection,
          ),
        } };
    } else if (source.kind === "config" && target.kind === "config") {
      command = { kind: "reorder", settings: {
          ...settings,
          config_group_order: {
            ...settings.config_group_order,
            [source.collection]: moveHistoryOrder(
              historyConfigOrder(tasks, source.collection, settings),
              source.key!,
              target.key!,
            ),
          },
        } };
    } else if (target.kind === "collection") {
      const ids = historyDragSelection(source.taskIds || [], selected);
      if (
        !ids.length ||
        tasks
          .filter((task) => ids.includes(task.id || ""))
          .every((task) => (task.group || "") === target.collection)
      )
        return;
      command = { kind: 'move', ids, collection: target.collection };
    }
    if (command) {
      if (target.kind === "collection" && source.kind !== "collection") {
        setConfirmation({
          message: `将 ${source.taskIds?.length || 0} 条已加载记录移到“${target.collection || "未分类"}”？同配置关联的全部历史记录会一起调整，训练文件保持不变。`,
          command,
          scope: selectionScope,
        });
        return;
      }
      lock.current = true;
      mutation.mutate(command);
    }
  }
  return (
    <DragBusy.Provider value={disabled || pending || !settings}>
      {mutation.error && (
        <p className="history-error" role="alert">
          {mutation.error.message}
        </p>
      )}
      <DndContext
        sensors={sensors}
        collisionDetection={historyCollision}
        onDragStart={({ active }) =>
          setActive(active.data.current as HistoryDragData)
        }
        onDragCancel={() => setActive(undefined)}
        onDragEnd={drop}
      >
        {children}
        {createPortal(
          <DragOverlay dropAnimation={null}>
            {active && (
              <div className="history-drag-overlay">{active.label}</div>
            )}
          </DragOverlay>,
          document.body,
        )}
      </DndContext>
      {confirmation && (
        <InlineConfirmDialog
          title="移动历史记录"
          message={confirmation.message}
          onCancel={() => setConfirmation(undefined)}
          onConfirm={() => {
            const current = runHistoryDragConfirmation(
              confirmation.scope,
              selectionScopeRef.current,
              disabled,
              () => {
                const command = confirmation.command;
                setConfirmation(undefined);
                lock.current = true;
                mutation.mutate(command);
              },
            );
            if (!current) {
              setConfirmation(undefined);
            }
          }}
        />
      )}
    </DragBusy.Provider>
  );
}

export function HistoryDragItem({
  id,
  data,
  children,
  disabled = false,
  handle = true,
  rowActivator = false,
  leading, rowProps,
}: {
  id: string;
  data: HistoryDragData;
  children: ReactNode;
  disabled?: boolean;
  handle?: boolean;
  rowActivator?: boolean;
  leading?: ReactNode;
  rowProps?: React.HTMLAttributes<HTMLDivElement> & Record<`data-${string}`, boolean | undefined>;
}) {
  const busy = useContext(DragBusy) || disabled;
  const drag = useDraggable({ id, data, disabled: busy || (!handle && !rowActivator) });
  const drop = useDroppable({
    id,
    data,
    disabled: busy || data.kind === "task",
  });
  const setNodeRef = useCallback(
    (node: HTMLDivElement | null) => {
      drag.setNodeRef(node);
      drop.setNodeRef(node);
    },
    [drag.setNodeRef, drop.setNodeRef],
  );
  return (
    <div
      ref={setNodeRef}
      {...rowProps}
      className="history-drag-row"
      data-history-drag={id}
      data-over={drop.isOver}
      data-dragging={drag.isDragging}
    >
      {leading}
      {rowActivator && isValidElement(children)
        ? cloneElement(children as ReactElement<ComponentPropsWithRef<"button">>, {
            ref: drag.setActivatorNodeRef,
            ...drag.attributes,
            ...drag.listeners,
            onPointerDown: (event) => {
              (children as ReactElement<ComponentPropsWithRef<"button">>).props.onPointerDown?.(event);
              if (!event.defaultPrevented && !event.shiftKey && !event.ctrlKey && !event.metaKey) drag.listeners?.onPointerDown?.(event);
            },
            className: `${(children as ReactElement<ComponentPropsWithRef<"button">>).props.className || ""} history-sidebar-activator`,
            "aria-keyshortcuts": "F2",
            title: `按 F2 拖动${data.kind === "collection" ? "集合" : "配置组"} ${data.label}`,
          })
        : null}
      {handle && !rowActivator && (
        <button
          type="button"
          className="history-drag-handle"
          disabled={busy}
          ref={drag.setActivatorNodeRef}
          {...drag.attributes}
          {...drag.listeners}
          aria-label={`拖动${data.kind === "collection" ? "集合" : data.kind === "config" ? "配置组" : "任务"} ${data.label}`}
          title={`拖动${data.kind === "collection" ? "集合" : data.kind === "config" ? "配置组" : "任务"} ${data.label}`}
        >
          <GripVertical size={16} />
        </button>
      )}
      {!rowActivator && children}
    </div>
  );
}
