import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderInApp } from "../../test/renderInApp";
import { TrainingConfigLibrary } from "./TrainingConfigLibrary";
import type { TrainingConfigFile, TrainingConfigGroup } from "../../api/trainingContext";

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
});

const fileA: TrainingConfigFile = {
  path: "configs/imported/a.toml",
  label: "a.toml",
  filename: "a.toml",
  method: "lora",
  methods_subdir: "imported",
  trainable: true,
};
const fileB: TrainingConfigFile = {
  path: "configs/imported/b.toml",
  label: "b.toml",
  filename: "b.toml",
  method: "lora",
  methods_subdir: "imported",
  trainable: true,
};
const fileC: TrainingConfigFile = {
  path: "configs/imported/c.toml",
  label: "c.toml",
  filename: "c.toml",
  method: "lora",
  methods_subdir: "imported",
  trainable: true,
};
const templateFile: TrainingConfigFile = {
  path: "configs/gui-methods/lora.toml",
  label: "LoRA 官方模板",
  filename: "lora.toml",
  method: "lora",
  methods_subdir: "gui-methods",
  locked: true,
  readonly: true,
  trainable: true,
};

const groups: TrainingConfigGroup[] = [
  { id: "imported", label: "导入配置", files: [fileA, fileB, fileC] },
  { id: "custom", label: "实验分组", files: [] },
  { id: "gui_methods", label: "官方方法模板", readonly: true, files: [templateFile] },
];

function renderLibrary(overrides: Partial<Parameters<typeof TrainingConfigLibrary>[0]> = {}) {
  const onSelect = overrides.onSelect ?? vi.fn();
  const onCloneFile = overrides.onCloneFile ?? vi.fn();
  const view = renderInApp(
    <TrainingConfigLibrary
      expanded
      files={[fileA, fileB, fileC, templateFile]}
      libraryGroups={groups}
      selectedPath={fileA.path}
      preset="default"
      gpuIds={["0"]}
      deviceSummary="GPU 0"
      deviceIssue=""
      onSelect={onSelect}
      onCreate={() => {}}
      onCloneFile={onCloneFile}
      {...overrides}
    />,
  );
  return { ...view, onSelect, onCloneFile };
}

describe("TrainingConfigLibrary Shift multi-select and Web context menu", () => {
  it("supports Shift+click multi-point selection from an existing selection without switching active editor", async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init?: RequestInit) =>
        new Response(JSON.stringify({ ok: true })),
    );
    vi.stubGlobal("fetch", fetchMock);
    const { onSelect } = renderLibrary();

    const itemA = screen.getByRole("button", { name: "a.toml" });
    const itemB = screen.getByRole("button", { name: "b.toml" });
    const itemC = screen.getByRole("button", { name: "c.toml" });

    // Hold Shift and click non-contiguous item C while A is already active
    fireEvent.click(itemC, { shiftKey: true });
    expect(onSelect).not.toHaveBeenCalled();
    expect(itemA).toHaveAttribute("data-multi-selected", "true");
    expect(itemB).not.toHaveAttribute("data-multi-selected");
    expect(itemC).toHaveAttribute("data-multi-selected", "true");
    expect(screen.getByText("已选 2 项")).toBeInTheDocument();

    // Continue Shift+click to add B (multi-point additive)
    fireEvent.click(itemB, { shiftKey: true });
    expect(screen.getByText("已选 3 项")).toBeInTheDocument();
    expect(itemB).toHaveAttribute("data-multi-selected", "true");

    // Shift+click B again to deselect only B
    fireEvent.click(itemB, { shiftKey: true });
    expect(screen.getByText("已选 2 项")).toBeInTheDocument();
    expect(itemB).not.toHaveAttribute("data-multi-selected");

    // Right-click one of the selected items to open batch menu
    const ctxEvent = new MouseEvent("contextmenu", {
      bubbles: true,
      cancelable: true,
      clientX: 140,
      clientY: 160,
    });
    fireEvent(itemC, ctxEvent);
    expect(ctxEvent.defaultPrevented).toBe(true);

    const menu = screen.getByRole("menu", { name: "配置库快捷菜单" });
    expect(within(menu).getByText("已选择 2 个配置")).toBeInTheDocument();

    // Batch move both A and C to 实验分组
    fireEvent.mouseEnter(within(menu).getByRole("menuitem", { name: "移动到分组（2 项）" }));
    const submenu = screen.getByRole("menu", { name: "移动到分组（2 项）" });
    fireEvent.click(within(submenu).getByRole("menuitem", { name: /实验分组/ }));

    await waitFor(() => {
      const moveCalls = fetchMock.mock.calls.filter(
        ([url]) => url === "/api/config/file-groups/move-file",
      );
      expect(moveCalls).toHaveLength(2);
      expect(moveCalls[0][1]).toEqual(
        expect.objectContaining({
          body: JSON.stringify({ file: fileA.path, group: "custom" }),
        }),
      );
      expect(moveCalls[1][1]).toEqual(
        expect.objectContaining({
          body: JSON.stringify({ file: fileC.path, group: "custom" }),
        }),
      );
    });
  });

  it("clears multi-selection on plain click and switches active config", () => {
    const { onSelect } = renderLibrary();
    const itemB = screen.getByRole("button", { name: "b.toml" });
    const itemC = screen.getByRole("button", { name: "c.toml" });

    fireEvent.click(itemC, { shiftKey: true });
    expect(screen.getByText("已选 2 项")).toBeInTheDocument();

    fireEvent.click(itemB);
    expect(screen.queryByText(/已选 \d+ 项/)).not.toBeInTheDocument();
    expect(onSelect).toHaveBeenCalledWith(fileB.path);
  });

  it("supports single-item rename and web-based delete confirmation via context menu", async () => {
    const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
      if (url === "/api/config/raw/rename") {
        return new Response(
          JSON.stringify({ ok: true, file: "configs/imported/b_new.toml" }),
        );
      }
      return new Response(JSON.stringify({ ok: true }));
    });
    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup();
    const { onSelect } = renderLibrary();

    const itemB = screen.getByRole("button", { name: "b.toml" });
    fireEvent.contextMenu(itemB, { clientX: 90, clientY: 120 });

    const menu = screen.getByRole("menu", { name: "配置库快捷菜单" });
    await user.click(within(menu).getByRole("menuitem", { name: "重命名…" }));

    const renameDialog = screen.getByRole("dialog", { name: "重命名文件" });
    const input = within(renameDialog).getByRole("textbox");
    await user.clear(input);
    await user.type(input, "b_new.toml");
    await user.click(within(renameDialog).getByRole("button", { name: "确认" }));

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/config/raw/rename",
        expect.objectContaining({
          body: JSON.stringify({
            source: fileB.path,
            target: "configs/imported/b_new.toml",
          }),
        }),
      ),
    );
    // Renaming a non-active file should not force switching the active editor
    expect(onSelect).not.toHaveBeenCalled();

    // Batch delete two selected items using Web InlineConfirmDialog (no window.confirm)
    const nativeConfirm = vi.spyOn(window, "confirm");
    fireEvent.click(screen.getByRole("button", { name: "c.toml" }), { shiftKey: true });
    fireEvent.contextMenu(screen.getByRole("button", { name: "a.toml" }), {
      clientX: 100,
      clientY: 100,
    });
    const batchMenu = screen.getByRole("menu", { name: "配置库快捷菜单" });
    await user.click(
      within(batchMenu).getByRole("menuitem", { name: "删除所选配置（2 项）…" }),
    );

    const deleteDialog = screen.getByRole("dialog", { name: "删除 2 个配置" });
    await user.click(within(deleteDialog).getByRole("button", { name: "确认删除" }));

    await waitFor(() => {
      const deleteCalls = fetchMock.mock.calls.filter(
        ([url, init]) =>
          String(url).startsWith("/api/config/raw?") && init?.method === "DELETE",
      );
      expect(deleteCalls).toHaveLength(2);
    });
    expect(nativeConfirm).not.toHaveBeenCalled();
  });

  it("opens group context menu with non-native delete confirmation and disables mutations while dirty", async () => {
    const fetchMock = vi.fn(
      async (_url: string, _init?: RequestInit) =>
        new Response(JSON.stringify({ ok: true })),
    );
    vi.stubGlobal("fetch", fetchMock);
    const nativeConfirm = vi.spyOn(window, "confirm");
    const user = userEvent.setup();

    renderLibrary();
    const customHeading = screen.getByText("实验分组").closest("header")!;
    fireEvent.contextMenu(customHeading, { clientX: 60, clientY: 200 });

    const groupMenu = screen.getByRole("menu", { name: "配置库快捷菜单" });
    expect(within(groupMenu).getByText("实验分组（0 个配置）")).toBeInTheDocument();
    await user.click(within(groupMenu).getByRole("menuitem", { name: "删除分组…" }));

    const confirmDialog = screen.getByRole("dialog", { name: "删除分组" });
    await user.click(within(confirmDialog).getByRole("button", { name: "确认删除" }));

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/config/file-groups/custom",
        expect.objectContaining({ method: "DELETE" }),
      ),
    );
    expect(nativeConfirm).not.toHaveBeenCalled();

    // Dirty workspace disables mutating items in file context menu
    cleanup();
    renderLibrary({ dirty: true });
    fireEvent.contextMenu(screen.getByRole("button", { name: "a.toml" }), {
      clientX: 80,
      clientY: 80,
    });
    const dirtyMenu = screen.getByRole("menu", { name: "配置库快捷菜单" });
    expect(within(dirtyMenu).getByRole("menuitem", { name: "重命名…" })).toBeDisabled();
    expect(within(dirtyMenu).getByRole("menuitem", { name: "删除配置…" })).toBeDisabled();
  });
});
