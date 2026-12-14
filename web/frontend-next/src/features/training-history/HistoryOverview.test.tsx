import { cleanup, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { renderInApp } from "../../test/renderInApp";
import type { HistoryTaskSummary } from "./api";
import { HistoryOverview } from "./HistoryOverview";

describe("history validation summary", () => {
  afterEach(cleanup);

  it("shows the latest and best validation loss without changing training loss or step", () => {
    renderInApp(<HistoryOverview detail={{ task: { job: "training", state: "idle" }, metrics: [
      { step: 8, loss: 0.5 },
      { kind: "val", step: 10, loss: 0.4, val_loss: 0.4 },
      { ev: "val", step: 20, loss: 0, val_loss: 0, val_mode: "fm_mse" },
      { kind: "val", step: 30, loss: 0.25, val_loss: 0.25, val_mode: "fm_mse" },
      { kind: "val", step: 40, loss: 0.1, cmmd: 0.1, val_mode: "cmmd" },
    ] }} />);
    const stats = screen.getByLabelText("训练摘要");
    const label = screen.getByText("验证 Loss（最佳 @ step 20）");
    expect(stats).toContainElement(label);
    expect(label).toHaveTextContent("fm_mse");
    expect(label.nextElementSibling).toHaveTextContent("最新 0.2500 · 最佳 0.0000");
    expect(screen.getByText("末次有效 Loss").nextElementSibling).toHaveTextContent("0.5000");
    expect(screen.getByText("最后步数").nextElementSibling).toHaveTextContent(/^8$/);
  });

  it("omits missing validation metadata instead of inventing a step or mode", () => {
    renderInApp(<HistoryOverview detail={{ task: { job: "training" }, metrics: [{ val_loss: 0.3 }] }} />);
    expect(screen.getByText("验证 Loss").nextElementSibling).toHaveTextContent("最新 0.3000 · 最佳 0.3000");
    expect(screen.getByLabelText("训练摘要")).not.toHaveTextContent(/@ step|fm_mse/);
  });

  it("retains the three original stats without a finite validation loss", () => {
    renderInApp(<HistoryOverview detail={{ task: { job: "training" }, metrics: [
      { kind: "val", val_loss: NaN, val_divergence: 0, val_mode: "fm_mse" },
    ] }} />);
    const stats = screen.getByLabelText("训练摘要");
    expect(stats.children).toHaveLength(3);
    expect(stats).not.toHaveTextContent(/验证 Loss|fm_mse/);
  });
});

describe("history overview checkpoint source", () => {
  afterEach(cleanup);

  it("copies available task paths and reports clipboard failures accessibly", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    renderInApp(<HistoryOverview detail={{ task: {
      job: "training", state: "idle", run_dir_abs: "/runs/task-1", project_root_abs: "/project",
      runtime_config_file: "config.runtime.toml", history_dir_abs: "/external/history/task-1",
      logs_path: "configs/web-training-history/task-1/logs.jsonl",
      config_snapshot: "configs/web-training-history/task-1/config.snapshot.toml",
      absolute_paths: {
        run_dir_abs: "/runs/task-1",
        history_dir_abs: "/external/history/task-1",
        runtime_config_file: "/custom-output/runs/task-1/config.runtime.toml",
        logs_path: "/external/history/task-1/logs.jsonl",
        config_snapshot: "/external/history/task-1/config.snapshot.toml",
      },
    } as HistoryTaskSummary & Record<string, unknown> }} />);

    await user.click(screen.getByRole("button", { name: "复制基础目录" }));
    expect(writeText).toHaveBeenCalledWith("/runs/task-1");
    expect(screen.getByRole("status")).toHaveTextContent("基础目录已复制");

    await user.click(screen.getByRole("button", { name: "复制实际运行配置" }));
    expect(writeText).toHaveBeenLastCalledWith("/custom-output/runs/task-1/config.runtime.toml");

    writeText.mockRejectedValueOnce(new Error("permission denied"));
    await user.click(screen.getByRole("button", { name: "复制历史日志文件" }));
    expect(writeText).toHaveBeenLastCalledWith("/external/history/task-1/logs.jsonl");
    expect(screen.getByRole("status")).toHaveTextContent("无法复制历史日志文件");
    await user.click(screen.getByRole("button", { name: "复制历史 TOML 快照" }));
    expect(writeText).toHaveBeenLastCalledWith("/external/history/task-1/config.snapshot.toml");
  });

  it("copies only the absolute path supplied by the history API", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    renderInApp(<HistoryOverview detail={{ task: {
      job: "training", state: "idle", project_root_abs: "/project", run_dir_abs: "/project/output/runs/task-1",
      runtime_config_file: "output/runs/task-1/config.runtime.toml",
      absolute_paths: { runtime_config_file: "/custom-output/task-1/config.runtime.toml" },
    } as HistoryTaskSummary & Record<string, unknown> }} />);

    await user.click(screen.getByRole("button", { name: "复制实际运行配置" }));
    expect(writeText).toHaveBeenCalledWith("/custom-output/task-1/config.runtime.toml");
  });

  it("does not offer copying for a relative path with no known base", () => {
    renderInApp(<HistoryOverview detail={{ task: {
      job: "training", state: "idle", runtime_config_file: "config.runtime.toml",
    } as HistoryTaskSummary & Record<string, unknown> }} />);

    expect(screen.getByText("config.runtime.toml")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "复制实际运行配置" })).toBeDisabled();
  });

  it("still copies an absolute path from an older history API response", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    renderInApp(<HistoryOverview detail={{ task: {
      job: "training", state: "idle", runtime_config_file: "/external/run/config.runtime.toml",
    } as HistoryTaskSummary & Record<string, unknown> }} />);

    await user.click(screen.getByRole("button", { name: "复制实际运行配置" }));
    expect(writeText).toHaveBeenCalledWith("/external/run/config.runtime.toml");
  });

  it.each<[HistoryTaskSummary["resume_from"], string]>([
    [{}, "未记录"],
    [undefined, "未记录"],
    [null, "未记录"],
    ["", "未记录"],
    ["output/legacy-state", "output/legacy-state"],
    [{ checkpoint_name: "epoch-2-state", checkpoint: "output/epoch-2-state", checkpoint_step: 42 }, "epoch-2-state · step 42"],
    [{ checkpoint: "output/step-0-state", checkpoint_step: 0 }, "output/step-0-state · step 0"],
    [{ checkpoint_step: 12 }, "step 12"],
    [{ checkpoint_name: "epoch-2-state", checkpoint_step: null }, "epoch-2-state"],
  ])("renders resume metadata %j without passing objects to React", (resume_from, expected) => {
    renderInApp(<HistoryOverview detail={{
      task: { job: "training", state: "idle", message: "训练完成", resume_from, returncode: 0 },
    }} />);
    expect(screen.getByRole("heading", { name: "配置指纹" })).toBeInTheDocument();
    expect(screen.getByText("来源检查点").nextElementSibling).toHaveTextContent(expected);
    expect(screen.getByText("退出码").nextElementSibling).toHaveTextContent("0");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
