import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CommandDialog } from "../CommandDialog";
import { AppDialogProvider, useAppDialog } from "./AppDialogContext";

function Harness() {
  const { confirm, prompt } = useAppDialog();
  const [result, setResult] = useState("idle");
  const [parentOpen, setParentOpen] = useState(false);

  return (
    <div>
      <p data-testid="result">{result}</p>
      <button
        type="button"
        onClick={() => {
          void confirm({
            title: "放弃未保存修改？",
            message: "离开将丢失修改。",
            confirmLabel: "放弃并离开",
            cancelLabel: "继续编辑",
            danger: true,
          }).then((ok) => setResult(ok ? "confirmed" : "canceled"));
        }}
      >
        打开确认
      </button>
      <button
        type="button"
        onClick={() => {
          void prompt({
            title: "新建模型分组",
            label: "分组名称",
            confirmLabel: "创建",
          }).then((value) => setResult(value ?? "prompt-canceled"));
        }}
      >
        打开输入
      </button>
      <button type="button" onClick={() => setParentOpen(true)}>
        打开父弹窗
      </button>
      {parentOpen && (
        <CommandDialog title="父弹窗" onClose={() => setParentOpen(false)}>
          <button
            type="button"
            onClick={() => {
              void confirm({
                title: "确认关闭？",
                message: "放弃父弹窗修改？",
                confirmLabel: "放弃",
              }).then((ok) => {
                if (ok) setParentOpen(false);
              });
            }}
          >
            触发嵌套确认
          </button>
        </CommandDialog>
      )}
    </div>
  );
}

describe("AppDialogProvider", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("handles confirm accept and cancel without native window.confirm", async () => {
    const nativeConfirm = vi.spyOn(window, "confirm");
    render(
      <AppDialogProvider>
        <Harness />
      </AppDialogProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "打开确认" }));
    const dialog = screen.getByRole("dialog", { name: "放弃未保存修改？" });
    expect(dialog).toHaveTextContent("离开将丢失修改。");
    fireEvent.click(within(dialog).getByRole("button", { name: "继续编辑" }));
    await waitFor(() => expect(screen.getByTestId("result")).toHaveTextContent("canceled"));

    fireEvent.click(screen.getByRole("button", { name: "打开确认" }));
    const dialog2 = screen.getByRole("dialog", { name: "放弃未保存修改？" });
    fireEvent.click(within(dialog2).getByRole("button", { name: "放弃并离开" }));
    await waitFor(() => expect(screen.getByTestId("result")).toHaveTextContent("confirmed"));
    expect(nativeConfirm).not.toHaveBeenCalled();
  });

  it("handles built-in prompt submission and cancellation without native window.prompt", async () => {
    const nativePrompt = vi.spyOn(window, "prompt");
    render(
      <AppDialogProvider>
        <Harness />
      </AppDialogProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "打开输入" }));
    const dialog = screen.getByRole("dialog", { name: "新建模型分组" });
    const submit = within(dialog).getByRole("button", { name: "创建" });
    expect(submit).toBeDisabled();
    fireEvent.change(within(dialog).getByLabelText("分组名称"), { target: { value: "角色模型" } });
    expect(submit).toBeEnabled();
    fireEvent.click(submit);
    await waitFor(() => expect(screen.getByTestId("result")).toHaveTextContent("角色模型"));
    expect(nativePrompt).not.toHaveBeenCalled();
  });

  it("closes only the topmost nested dialog on Escape", async () => {
    render(
      <AppDialogProvider>
        <Harness />
      </AppDialogProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "打开父弹窗" }));
    expect(screen.getByRole("dialog", { name: "父弹窗" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "触发嵌套确认" }));
    expect(screen.getByRole("dialog", { name: "确认关闭？" })).toBeInTheDocument();

    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "确认关闭？" })).not.toBeInTheDocument());
    expect(screen.getByRole("dialog", { name: "父弹窗" })).toBeInTheDocument();

    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "父弹窗" })).not.toBeInTheDocument());
  });
});
