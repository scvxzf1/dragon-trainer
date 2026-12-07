import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { createPortal } from "react-dom";
import { Check, ChevronRight } from "lucide-react";
import "./ContextMenu.css";
import { clampMenuPosition, computeSubmenuPosition, type Point } from "./contextMenuPosition";

type ContextMenuHeaderEntry = {
  type: "header";
  id: string;
  label: string;
};

type ContextMenuSeparatorEntry = {
  type: "separator";
  id: string;
};

export type ContextMenuActionEntry = {
  type: "item";
  id: string;
  label: string;
  hint?: string;
  icon?: ReactNode;
  danger?: boolean;
  disabled?: boolean;
  checked?: boolean;
  onSelect: () => void;
};

type ContextMenuSubmenuEntry = {
  type: "submenu";
  id: string;
  label: string;
  icon?: ReactNode;
  disabled?: boolean;
  items: ContextMenuEntry[];
};

export type ContextMenuEntry =
  | ContextMenuHeaderEntry
  | ContextMenuSeparatorEntry
  | ContextMenuActionEntry
  | ContextMenuSubmenuEntry;

type InteractiveEntry = ContextMenuActionEntry | ContextMenuSubmenuEntry;

function isInteractive(entry: ContextMenuEntry): entry is InteractiveEntry {
  return (entry.type === "item" || entry.type === "submenu") && !entry.disabled;
}

function ContextMenuEntryList({
  items, activeId, openSubmenuId, submenuMode = false, triggerRefs,
  onActivate, onExecute, onOpenSubmenu, onScheduleClose,
}: {
  items: ContextMenuEntry[];
  activeId: string | null;
  openSubmenuId?: string | null;
  submenuMode?: boolean;
  triggerRefs?: RefObject<Map<string, HTMLButtonElement>>;
  onActivate: (id: string) => void;
  onExecute: (entry: ContextMenuActionEntry) => void;
  onOpenSubmenu?: (id: string) => void;
  onScheduleClose?: () => void;
}) {
  return <>{items.map((entry) => {
    if (entry.type === "header") return <div key={entry.id} className="web-context-menu-header" role="presentation" title={entry.label}>{entry.label}</div>;
    if (entry.type === "separator") return <div key={entry.id} className="web-context-menu-separator" role="separator" />;
    if (entry.type === "submenu") {
      if (submenuMode) return null;
      const isOpen = openSubmenuId === entry.id;
      return <button key={entry.id} ref={(node) => {
        if (node) triggerRefs?.current.set(entry.id, node);
        else triggerRefs?.current.delete(entry.id);
      }} type="button" role="menuitem" aria-haspopup="menu" aria-expanded={isOpen}
        aria-disabled={entry.disabled || undefined} disabled={entry.disabled}
        data-active={activeId === entry.id || isOpen} className="web-context-menu-item"
        onMouseEnter={() => { if (entry.disabled) return; onActivate(entry.id); onOpenSubmenu?.(entry.id); }}
        onMouseLeave={onScheduleClose}
        onClick={() => { if (entry.disabled) return; onActivate(entry.id); onOpenSubmenu?.(entry.id); }}>
        <span className="web-context-menu-icon" aria-hidden="true">{entry.icon}</span>
        <span className="web-context-menu-label">{entry.label}</span>
        <ChevronRight size={13} className="web-context-menu-chevron" aria-hidden="true" />
      </button>;
    }
    return <button key={entry.id} type="button" role="menuitem" aria-disabled={entry.disabled || undefined}
      disabled={entry.disabled} data-danger={entry.danger || undefined} data-active={activeId === entry.id}
      className="web-context-menu-item" onMouseEnter={() => { if (!entry.disabled) onActivate(entry.id); if (openSubmenuId) onScheduleClose?.(); }}
      onClick={() => onExecute(entry)}>
      <span className="web-context-menu-icon" aria-hidden="true">{entry.checked ? <Check size={13} /> : entry.icon}</span>
      <span className="web-context-menu-label">{entry.label}</span>
      {entry.hint && <span className="web-context-menu-hint">{entry.hint}</span>}
    </button>;
  })}</>;
}

export function ContextMenu({
  open,
  x,
  y,
  items,
  ariaLabel = "快捷操作菜单",
  onClose,
}: {
  open: boolean;
  x: number;
  y: number;
  items: ContextMenuEntry[];
  ariaLabel?: string;
  onClose: () => void;
}) {
  const menuRef = useRef<HTMLDivElement>(null);
  const submenuRef = useRef<HTMLDivElement>(null);
  const triggerRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const closeSubmenuTimerRef = useRef<number | null>(null);
  const [position, setPosition] = useState<Point>({ x, y });
  const [positioned, setPositioned] = useState(false);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [openSubmenuId, setOpenSubmenuId] = useState<string | null>(null);
  const [submenuPosition, setSubmenuPosition] = useState<Point | null>(null);
  const [submenuActiveId, setSubmenuActiveId] = useState<string | null>(null);

  const interactiveItems = useMemo(
    () => items.filter(isInteractive),
    [items],
  );

  const activeSubmenu = useMemo(() => {
    if (!openSubmenuId) return null;
    const found = items.find(
      (entry): entry is ContextMenuSubmenuEntry =>
        entry.type === "submenu" && entry.id === openSubmenuId && !entry.disabled,
    );
    return found || null;
  }, [items, openSubmenuId]);

  const submenuInteractiveItems = useMemo(
    () => (activeSubmenu ? activeSubmenu.items.filter(isInteractive) : []),
    [activeSubmenu],
  );

  const clearSubmenuTimer = useCallback(() => {
    if (closeSubmenuTimerRef.current !== null) {
      window.clearTimeout(closeSubmenuTimerRef.current);
      closeSubmenuTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    if (!open) {
      clearSubmenuTimer();
      setOpenSubmenuId(null);
      setSubmenuPosition(null);
      setActiveId(null);
      setSubmenuActiveId(null);
      setPositioned(false);
    }
  }, [open, clearSubmenuTimer]);

  useEffect(() => clearSubmenuTimer, [clearSubmenuTimer]);

  useLayoutEffect(() => {
    if (!open) return;
    const node = menuRef.current;
    if (!node) return;
    const rect = node.getBoundingClientRect();
    setPosition(clampMenuPosition({ x, y }, rect.width, rect.height));
    setPositioned(true);
    setOpenSubmenuId(null);
    setSubmenuPosition(null);
    setActiveId(null);
    setSubmenuActiveId(null);
    node.focus({ preventScroll: true });
  }, [open, x, y, items]);

  useLayoutEffect(() => {
    if (!open || !activeSubmenu) {
      setSubmenuPosition(null);
      return;
    }
    const trigger = triggerRefs.current.get(activeSubmenu.id);
    const panel = submenuRef.current;
    if (!trigger || !panel) return;
    const triggerRect = trigger.getBoundingClientRect();
    const panelRect = panel.getBoundingClientRect();
    setSubmenuPosition(
      computeSubmenuPosition(triggerRect, panelRect.width, panelRect.height),
    );
  }, [open, activeSubmenu, position]);

  useEffect(() => {
    if (!open) return;

    const isInsideMenu = (target: EventTarget | null) => {
      if (!(target instanceof Node)) return false;
      return Boolean(
        menuRef.current?.contains(target) || submenuRef.current?.contains(target),
      );
    };

    const handlePointerDown = (event: PointerEvent | MouseEvent) => {
      if (isInsideMenu(event.target)) return;
      onClose();
    };

    const handleScroll = (event: Event) => {
      if (isInsideMenu(event.target)) return;
      onClose();
    };

    const handleWindowDismiss = () => onClose();

    const handleDocumentKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        onClose();
      }
    };

    // PointerEvent covers mouse/touch/pen across Chrome, Firefox, Safari and Edge.
    const pointerEventName =
      typeof window !== "undefined" && "PointerEvent" in window
        ? "pointerdown"
        : "mousedown";
    document.addEventListener(pointerEventName, handlePointerDown as EventListener, true);
    document.addEventListener("keydown", handleDocumentKeyDown, true);
    window.addEventListener("scroll", handleScroll, true);
    window.addEventListener("resize", handleWindowDismiss);
    window.addEventListener("blur", handleWindowDismiss);
    return () => {
      document.removeEventListener(pointerEventName, handlePointerDown as EventListener, true);
      document.removeEventListener("keydown", handleDocumentKeyDown, true);
      window.removeEventListener("scroll", handleScroll, true);
      window.removeEventListener("resize", handleWindowDismiss);
      window.removeEventListener("blur", handleWindowDismiss);
    };
  }, [open, onClose]);

  const executeEntry = useCallback(
    (entry: ContextMenuActionEntry) => {
      if (entry.disabled) return;
      onClose();
      entry.onSelect();
    },
    [onClose],
  );

  const scheduleCloseSubmenu = useCallback(() => {
    clearSubmenuTimer();
    closeSubmenuTimerRef.current = window.setTimeout(() => {
      setOpenSubmenuId(null);
      setSubmenuActiveId(null);
    }, 120);
  }, [clearSubmenuTimer]);

  const openSubmenu = useCallback(
    (id: string, focusFirst = false) => {
      clearSubmenuTimer();
      setOpenSubmenuId(id);
      if (focusFirst) {
        const sub = items.find(
          (entry): entry is ContextMenuSubmenuEntry =>
            entry.type === "submenu" && entry.id === id && !entry.disabled,
        );
        const first = sub?.items.find(isInteractive);
        setSubmenuActiveId(first?.id ?? null);
      } else {
        setSubmenuActiveId(null);
      }
    },
    [clearSubmenuTimer, items],
  );

  const moveSelection = useCallback(
    (list: InteractiveEntry[], currentId: string | null, delta: 1 | -1) => {
      if (!list.length) return null;
      const index = currentId ? list.findIndex((item) => item.id === currentId) : -1;
      const nextIndex =
        index < 0
          ? delta > 0
            ? 0
            : list.length - 1
          : (index + delta + list.length) % list.length;
      return list[nextIndex]?.id ?? null;
    },
    [],
  );

  const handleMenuKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const inSubmenu = Boolean(activeSubmenu && submenuActiveId !== null);
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const delta: 1 | -1 = event.key === "ArrowDown" ? 1 : -1;
      if (inSubmenu) {
        setSubmenuActiveId((current) =>
          moveSelection(submenuInteractiveItems, current, delta),
        );
      } else {
        const nextId = moveSelection(interactiveItems, activeId, delta);
        setActiveId(nextId);
        if (nextId !== openSubmenuId) {
          setOpenSubmenuId(null);
          setSubmenuActiveId(null);
        }
      }
      return;
    }
    if (event.key === "ArrowRight") {
      const current = interactiveItems.find((item) => item.id === activeId);
      if (current?.type === "submenu") {
        event.preventDefault();
        openSubmenu(current.id, true);
      }
      return;
    }
    if (event.key === "ArrowLeft") {
      if (activeSubmenu) {
        event.preventDefault();
        setOpenSubmenuId(null);
        setSubmenuActiveId(null);
      }
      return;
    }
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (inSubmenu) {
        const target = submenuInteractiveItems.find(
          (item) => item.id === submenuActiveId,
        );
        if (target?.type === "item") executeEntry(target);
        return;
      }
      const target = interactiveItems.find((item) => item.id === activeId);
      if (!target) return;
      if (target.type === "submenu") {
        openSubmenu(target.id, true);
      } else {
        executeEntry(target);
      }
    }
  };

  if (!open || typeof document === "undefined") return null;

  const menuStyle: CSSProperties = {
    left: `${position.x}px`,
    top: `${position.y}px`,
    visibility: positioned ? "visible" : "hidden",
  };

  const submenuStyle: CSSProperties = submenuPosition
    ? { left: `${submenuPosition.x}px`, top: `${submenuPosition.y}px` }
    : { left: `${position.x}px`, top: `${position.y}px`, visibility: "hidden" };

  return createPortal(
    <>
      <div
        ref={menuRef}
        className="web-context-menu"
        role="menu"
        aria-label={ariaLabel}
        tabIndex={-1}
        style={menuStyle}
        onKeyDown={handleMenuKeyDown}
        onContextMenu={(event) => event.preventDefault()}
      >
        <ContextMenuEntryList items={items} activeId={activeId} openSubmenuId={openSubmenuId}
          triggerRefs={triggerRefs} onActivate={setActiveId} onExecute={executeEntry}
          onOpenSubmenu={(id) => openSubmenu(id, false)} onScheduleClose={scheduleCloseSubmenu} />
      </div>

      {activeSubmenu && (
        <div
          ref={submenuRef}
          className="web-context-menu web-context-submenu"
          role="menu"
          aria-label={activeSubmenu.label}
          style={submenuStyle}
          onMouseEnter={clearSubmenuTimer}
          onMouseLeave={scheduleCloseSubmenu}
          onContextMenu={(event) => event.preventDefault()}
        >
          <ContextMenuEntryList items={activeSubmenu.items} activeId={submenuActiveId} submenuMode
            onActivate={setSubmenuActiveId} onExecute={executeEntry} />
        </div>
      )}
    </>,
    document.body,
  );
}
