import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ContextMenu, type ContextMenuEntry } from "./ContextMenu";

afterEach(() => {
  cleanup();
});

describe("ContextMenu", () => {
  it("renders into document.body, executes item actions, and supports submenus", () => {
    const onClose = vi.fn();
    const onRename = vi.fn();
    const onMove = vi.fn();
    const items: ContextMenuEntry[] = [
      { type: "header", id: "hdr", label: "a.toml" },
      { type: "item", id: "rename", label: "重命名…", onSelect: onRename },
      {
        type: "submenu",
        id: "move",
        label: "移动到分组",
        items: [
          { type: "item", id: "g1", label: "分组 A", onSelect: onMove },
          { type: "item", id: "g2", label: "当前分组", disabled: true, checked: true, onSelect: vi.fn() },
        ],
      },
    ];

    render(
      <ContextMenu open x={120} y={80} items={items} onClose={onClose} />,
    );

    const menu = screen.getByRole("menu", { name: "快捷操作菜单" });
    expect(menu.parentElement).toBe(document.body);

    const submenuTrigger = within(menu).getByRole("menuitem", { name: "移动到分组" });
    fireEvent.mouseEnter(submenuTrigger);

    const submenu = screen.getByRole("menu", { name: "移动到分组" });
    expect(within(submenu).getByRole("menuitem", { name: "当前分组" })).toBeDisabled();

    fireEvent.click(within(submenu).getByRole("menuitem", { name: "分组 A" }));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onMove).toHaveBeenCalledTimes(1);
    expect(onRename).not.toHaveBeenCalled();
  });

  it("supports keyboard navigation and dismisses on Escape or outside pointerdown", () => {
    const onClose = vi.fn();
    const onFirst = vi.fn();
    const onSub = vi.fn();
    const items: ContextMenuEntry[] = [
      { type: "item", id: "first", label: "第一项", onSelect: onFirst },
      {
        type: "submenu",
        id: "more",
        label: "更多",
        items: [{ type: "item", id: "sub1", label: "子项一", onSelect: onSub }],
      },
    ];

    render(<ContextMenu open x={40} y={40} items={items} onClose={onClose} />);
    const menu = screen.getByRole("menu");

    fireEvent.keyDown(menu, { key: "ArrowDown" });
    fireEvent.keyDown(menu, { key: "ArrowDown" });
    fireEvent.keyDown(menu, { key: "ArrowRight" });
    expect(screen.getByRole("menu", { name: "更多" })).toBeInTheDocument();

    fireEvent.keyDown(menu, { key: "Enter" });
    expect(onSub).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);

    fireEvent.keyDown(document, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(2);

    fireEvent.pointerDown(document.body);
    expect(onClose).toHaveBeenCalledTimes(3);
  });

  it("clamps coordinates inside viewport and blocks native contextmenu on itself", () => {
    const onClose = vi.fn();
    render(
      <ContextMenu
        open
        x={9999}
        y={9999}
        items={[{ type: "item", id: "a", label: "操作", onSelect: vi.fn() }]}
        onClose={onClose}
      />,
    );
    const menu = screen.getByRole("menu");
    const evt = new MouseEvent("contextmenu", { bubbles: true, cancelable: true });
    menu.dispatchEvent(evt);
    expect(evt.defaultPrevented).toBe(true);
    expect(parseInt(menu.style.left, 10)).toBeLessThanOrEqual(window.innerWidth);
    expect(parseInt(menu.style.top, 10)).toBeLessThanOrEqual(window.innerHeight);
  });
});
