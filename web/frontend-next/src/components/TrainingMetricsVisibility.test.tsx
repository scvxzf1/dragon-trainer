import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TrainingMetricsCharts } from "./TrainingMetricsCharts";

const useMetricsCanvas = vi.hoisted(() => vi.fn());
const useCombinedTrainingCanvas = vi.hoisted(() => vi.fn());
vi.mock("./useMetricsCanvas", () => ({ useMetricsCanvas }));
vi.mock("./useCombinedTrainingCanvas", () => ({ useCombinedTrainingCanvas }));

afterEach(() => {
  cleanup();
  useMetricsCanvas.mockClear();
  useCombinedTrainingCanvas.mockClear();
});

it("preserves a real MetricsChart's window, smoothing, and keyboard inspection while hidden", () => {
  const points = [
    { step: 1, loss: 0.8, lr: 0.001, cmmd: 0.4 },
    { step: 2, loss: 0.6, lr: 0.0005, cmmd: 0.3 },
  ];
  render(<TrainingMetricsCharts points={points} />);

  const section = document.querySelector<HTMLElement>('section[aria-label="验证 CMMD"]')!;
  const controls = within(section);
  const cmmdCanvasCall = () => useMetricsCanvas.mock.calls.filter((call) => call[3] === "验证 CMMD").at(-1);
  fireEvent.change(controls.getByLabelText("验证 CMMD数据窗口"), { target: { value: "0" } });
  fireEvent.change(controls.getByLabelText("平滑"), { target: { value: "0.5" } });
  fireEvent.keyDown(screen.getByRole("group", { name: "验证 CMMD，2 个点" }), { key: "ArrowRight" });
  expect(screen.getByText("检查点 1/2 · STEP: 1 · 验证 CMMD: 0.4000")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("checkbox", { name: "验证 CMMD" }));
  expect(section).toHaveAttribute("hidden");
  expect(document.querySelector('section[aria-label="验证 CMMD"]')).toBe(section);
  expect(cmmdCanvasCall()?.[5]).toBe(false);

  fireEvent.click(screen.getByRole("checkbox", { name: "验证 CMMD" }));
  expect(section).not.toHaveAttribute("hidden");
  expect(controls.getByLabelText("验证 CMMD数据窗口")).toHaveValue("0");
  expect(controls.getByLabelText("平滑")).toHaveValue("0.5");
  expect(screen.getByText("检查点 1/2 · STEP: 1 · 验证 CMMD: 0.4000")).toBeInTheDocument();
  expect(cmmdCanvasCall()?.[5]).toBe(true);
});

it("keeps Loss and LR values independently inspectable from their curves", () => {
  const points = [
    { step: 1, loss: 0.8, lr: 0.001 },
    { step: 2, loss: 0.6, lr: 0.0005 },
  ];
  render(<TrainingMetricsCharts points={points} />);

  expect(screen.getByText("最新 Loss: 0.6000")).toBeInTheDocument();
  expect(screen.getByText("最新 学习率: 5.000e-4")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("checkbox", { name: "Loss 趋势" }));
  const combinedSection = document.querySelector<HTMLElement>('section[aria-label="Loss 与学习率趋势"]')!;
  expect(combinedSection).not.toHaveAttribute("hidden");
  expect(useCombinedTrainingCanvas.mock.calls.at(-1)?.[3]).toEqual([false, true]);
  expect(screen.getByText("最新 Loss: 0.6000")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("checkbox", { name: "Loss 数值" }));
  expect(screen.queryByText("最新 Loss: 0.6000")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("checkbox", { name: "学习率数值" }));

  const chart = within(combinedSection).getByRole("group", { name: "Loss 与学习率趋势，2 个点" });
  fireEvent.keyDown(chart, { key: "ArrowRight" });
  expect(screen.getByText("检查点 1/2 · STEP: 1")).toBeInTheDocument();
  expect(screen.queryByText(/检查点 1\/2.*学习率:/)).not.toBeInTheDocument();
  expect(useCombinedTrainingCanvas.mock.calls.at(-1)?.[4]).toEqual([false, false]);

  fireEvent.click(screen.getByRole("checkbox", { name: "学习率数值" }));
  expect(screen.getByText("最新 学习率: 5.000e-4")).toBeInTheDocument();
  expect(screen.getByText("检查点 1/2 · STEP: 1 · 学习率: 1.000e-3")).toBeInTheDocument();
  expect(useCombinedTrainingCanvas.mock.calls.at(-1)?.[4]).toEqual([false, true]);
});

it("does not show fabricated latest values when a metric has no drawable samples", () => {
  render(<TrainingMetricsCharts points={[{ step: 1 }, { step: 2, loss: Number.NaN }]} />);
  expect(screen.queryByText(/最新 Loss:/)).not.toBeInTheDocument();
  expect(screen.queryByText(/最新 学习率:/)).not.toBeInTheDocument();
  expect(screen.getByRole("checkbox", { name: "Loss 数值" })).toBeInTheDocument();
  expect(screen.queryByRole("checkbox", { name: "学习率数值" })).not.toBeInTheDocument();
});
