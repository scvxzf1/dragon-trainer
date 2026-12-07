import { cleanup, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderInApp } from "../../test/renderInApp";
import {
  TRAINING_LIBRARY_GROUP_EXPANDED_KEY,
  TrainingConfigLibrary,
} from "./TrainingConfigLibrary";

afterEach(() => {
  cleanup();
  localStorage.clear();
});

describe("TrainingConfigLibrary dual-tab separation and template derivation", () => {
  const userFile = {
    path: "configs/imported/my_portrait.toml",
    label: "my_portrait.toml",
    filename: "my_portrait.toml",
    method: "lora",
    methods_subdir: "imported",
  };
  const templateFile = {
    path: "configs/gui-methods/lokr.toml",
    label: "LoKr 官方变体",
    filename: "lokr.toml",
    method: "lokr",
    methods_subdir: "gui-methods",
    locked: true,
    readonly: true,
  };
  const groups = [
    { id: "imported", label: "导入配置", files: [userFile] },
    { id: "gui_methods", label: "官方方法模板", readonly: true, files: [templateFile] },
  ];

  it("separates user configs from official templates, searches across both, and clones templates", async () => {
    const onSelect = vi.fn();
    const onClone = vi.fn();
    const user = userEvent.setup();

    renderInApp(
      <TrainingConfigLibrary
        expanded
        files={[userFile, templateFile]}
        libraryGroups={groups}
        selectedPath={userFile.path}
        preset="default"
        gpuIds={["0"]}
        deviceSummary="GPU 0"
        deviceIssue=""
        onSelect={onSelect}
        onCreate={() => {}}
        onCloneFile={onClone}
      />,
    );

    const library = screen.getByRole("complementary", { name: "训练配置库" });
    const mineTab = within(library).getByRole("tab", { name: /我的配置/ });
    const tplTab = within(library).getByRole("tab", { name: /官方模板/ });
    expect(mineTab).toHaveAttribute("aria-selected", "true");
    expect(within(library).getByText("my_portrait.toml")).toBeInTheDocument();
    expect(within(library).queryByText("LoKr 官方变体")).not.toBeInTheDocument();

    // Switch to official templates tab and derive a copy
    await user.click(tplTab);
    expect(tplTab).toHaveAttribute("aria-selected", "true");
    expect(within(library).getByText("LoKr 官方变体")).toBeInTheDocument();
    await user.click(within(library).getByRole("button", { name: "复制配置 LoKr 官方变体" }));
    expect(onClone).toHaveBeenCalledWith(templateFile);

    // Switch back to user configs and verify cross-bucket search finds official templates too
    await user.click(mineTab);
    await user.type(within(library).getByLabelText("搜索配置"), "LoKr");
    expect(within(library).getByText("LoKr 官方变体")).toBeInTheDocument();
  });

  it("persists group expand/collapse state across remounts and tab switches", async () => {
    const user = userEvent.setup();
    const renderLibrary = () =>
      renderInApp(
        <TrainingConfigLibrary
          expanded
          files={[userFile, templateFile]}
          libraryGroups={groups}
          selectedPath={userFile.path}
          preset="default"
          gpuIds={["0"]}
          deviceSummary="GPU 0"
          deviceIssue=""
          onSelect={() => {}}
          onCreate={() => {}}
        />,
      );

    const first = renderLibrary();
    const library = screen.getByRole("complementary", { name: "训练配置库" });
    const groupToggle = within(library).getByRole("button", { name: /^导入配置/ });
    expect(groupToggle).toHaveAttribute("aria-expanded", "true");
    expect(within(library).getByText("my_portrait.toml")).toBeInTheDocument();

    // Collapse the group and verify localStorage persistence
    await user.click(groupToggle);
    expect(groupToggle).toHaveAttribute("aria-expanded", "false");
    expect(within(library).queryByText("my_portrait.toml")).not.toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem(TRAINING_LIBRARY_GROUP_EXPANDED_KEY) || "{}")).toEqual({
      imported: false,
    });

    // Remount (simulating reload / server restart) and verify collapsed state persists
    first.unmount();
    renderLibrary();
    const remounted = screen.getByRole("complementary", { name: "训练配置库" });
    expect(within(remounted).getByRole("button", { name: /^导入配置/ })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(within(remounted).queryByText("my_portrait.toml")).not.toBeInTheDocument();
  });
});
