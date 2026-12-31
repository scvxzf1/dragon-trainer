import { render, screen, cleanup } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { MonitorSummary } from "./MonitorSummary";

afterEach(cleanup);
afterEach(() => vi.useRealTimers());

it("shows a read-only Jetfire summary only for the task with counters", () => {
  const { rerender } = render(<MonitorSummary status={{}} />);
  const card = () => screen.queryByRole("region", { name: "Jetfire 遥测" });
  expect(card()).toBeNull();
  rerender(<MonitorSummary status={{ jetfire_telemetry: {
    epoch: 2, global_step: 42,
    dispatch: { available: true, tier_hits: { native_sm75_champion: 8, triton_int8: 2 }, fallback_count: 2 },
    breaker_open: true, dx_cache: { available: true, hit_rate: 0.75, bytes_saved_mib: 1.5 },
  } }} />);
  expect(card()).toHaveTextContent("第 2 轮");
  expect(card()).toHaveTextContent("第 42 步");
  expect(card()).toHaveTextContent("native_sm75_champion × 8 · triton_int8 × 2");
  expect(screen.getByTitle("fallback_count")).toHaveTextContent("回退次数2");
  expect(card()).toHaveTextContent("已熔断");
  expect(card()).toHaveTextContent("dX 缓存命中率75.0%");
  expect(card()).toHaveTextContent("估算节省1.50 MiB");
  rerender(<MonitorSummary status={{ jetfire_telemetry: {
    dispatch: { available: false }, breaker_open: false, dx_cache: { available: false },
  } }} />);
  expect(card()).toHaveTextContent("正常");
  expect(card()).not.toHaveTextContent(/dX|Tier|回退次数/);
  rerender(<MonitorSummary status={{ jetfire_telemetry: {
    dispatch: { available: false }, breaker_open: null, dx_cache: { available: false },
  } }} />);
  expect(card()).toBeNull();
  rerender(<MonitorSummary status={{ job: "training" }} />);
  expect(card()).toBeNull();
});

it("shows the latest validation event separately from the training progress loss", () => {
  const { rerender } = render(<MonitorSummary status={{
    job: "training",
    latest_progress: { current: 8, loss: 0.2 },
    latest_metric: { kind: "val", step: 8, loss: 0.35, val_loss: 0.35, val_mode: "fm_mse" },
  }} />);
  const metrics = screen.getByRole("region", { name: "实时指标" });
  expect(metrics).toContainElement(screen.getByText("验证 Loss"));
  expect(screen.getByText("验证 Loss").parentElement).toHaveTextContent("0.3500 · fm_mse");
  expect(screen.getByText("Loss").parentElement).toHaveTextContent("0.2000");

  rerender(<MonitorSummary status={{ job: "training", latest_metric: { kind: "train", val_loss: 0 } }} />);
  expect(screen.getByText("验证 Loss").nextElementSibling).toHaveTextContent(/^0\.0000$/);
  expect(metrics).not.toHaveTextContent("fm_mse");
});

it("keeps live metrics unchanged without a finite validation loss", () => {
  const { rerender } = render(<MonitorSummary status={{ job: "training" }} />);
  const metrics = screen.getByRole("region", { name: "实时指标" });
  const original = metrics.innerHTML;
  expect(metrics).not.toHaveTextContent("验证 Loss");
  rerender(<MonitorSummary status={{ job: "training", latest_metric: {
    kind: "val", loss: 0.9, val_loss: Infinity, val_mode: "fm_mse", val_divergence: 0,
  } }} />);
  expect(metrics.innerHTML).toBe(original);
});

it("does not display validation CMMD as live loss", () => {
  const { rerender } = render(<MonitorSummary status={{ job: "training", latest_metric: { kind: "val", loss: 0.91 } }} />);
  expect(screen.getByText("Loss").parentElement).toHaveTextContent("未记录");
  rerender(<MonitorSummary status={{ job: "training", latest_metric: { kind: "val", loss: 0.91 }, latest_progress: { loss: 0.2 } }} />);
  expect(screen.getByText("Loss").parentElement).toHaveTextContent("0.2000");
});

it.each([{}, null])("falls back to the latest training metric when progress is %s", (progress) => {
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: progress as never,
    latest_metric: { kind: "train", step: 6, total: 10, loss: 0.24, lr: 0.00003 },
  }} />);

  expect(screen.getByRole("progressbar", { name: "任务进度" })).toHaveAttribute("aria-valuenow", "60");
  expect(screen.getByText("步数").parentElement).toHaveTextContent("6 / 10");
  expect(screen.getByText("Loss").parentElement).toHaveTextContent("0.2400");
  expect(screen.getByText("学习率").parentElement).toHaveTextContent("3.00e-5");
});

it("does not expose training metrics for preprocessing", () => {
  render(<MonitorSummary status={{ job: "preprocess", latest_metric: { loss: 0.91 } }} />);
  expect(screen.queryByText("Loss")).not.toBeInTheDocument();
});

it("shows current training steps, percentage, and sampled rate", () => {
  render(<MonitorSummary status={{
    job: "training",
    latest_progress: { current: 4, total: 10, rate: "2it/s" },
  }} />);

  expect(screen.getByRole("progressbar", { name: "任务进度" })).toHaveAttribute("aria-valuenow", "40");
  expect(screen.getByText("40.0%")).toBeInTheDocument();
  expect(screen.getByText("步数").parentElement).toHaveTextContent("4 / 10");
  expect(screen.getByText("最近采样速度").parentElement).toHaveTextContent("2it/s");
});

it("shows no ETA until a valid running rate is available", () => {
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 4, total: 10 },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("待计算");
});

it("estimates completion time on the same day", () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(2026, 0, 1, 12, 0, 0));
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 4, total: 10, rate: "2it/s" },
  }} />);

  const eta = screen.getByText("预计完成").parentElement?.querySelector("strong");
  expect(eta).toHaveTextContent("12:00");
  expect(eta).toHaveAttribute("title", "按当前速度估算，剩余约 3 秒。");
});

it("labels an ETA that crosses midnight as tomorrow", () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(2026, 0, 1, 23, 59, 58));
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 4, total: 10, rate: "2it/s" },
  }} />);

  expect(screen.getByText("预计完成").parentElement?.querySelector("strong")).toHaveTextContent("明日 00:00");
});

it("shows a calendar date for an ETA beyond tomorrow", () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(2026, 0, 1, 12, 0, 0));
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 0, total: 172800, rate: "1s/it" },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("2026-01-03 12:00");
});

it.each([
  ["500ms/it", "3 秒"],
  ["2s/step", "12 秒"],
])("estimates the remaining time from %s", (rate, remaining) => {
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 4, total: 10, rate },
  }} />);

  expect(screen.getByText("预计完成").parentElement?.querySelector("strong")).toHaveAttribute("title", `按当前速度估算，剩余约 ${remaining}。`);
});

it("marks reached progress as imminent while the job is still running", () => {
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 10, total: 10, rate: "2it/s" },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("即将完成");
});

it.each(["running", "training", "compiling", "caching", "saving"])("estimates ETA for the %s state", (status) => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(2026, 0, 1, 12, 0, 0));
  render(<MonitorSummary status={{
    status,
    job: "training",
    latest_progress: { current: 4, total: 10, rate: "2it/s" },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("12:00");
});

it.each(["idle", "error", "failed", "interrupted", "unavailable"])("does not estimate ETA for the %s state", (status) => {
  render(<MonitorSummary status={{
    status,
    job: "training",
    latest_progress: { current: 4, total: 10, rate: "2it/s" },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("待计算");
});

it("does not report an errored task as complete when its target was reached", () => {
  render(<MonitorSummary status={{
    status: "error",
    job: "training",
    latest_progress: { current: 10, total: 10 },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("已达目标步数");
});

it("uses the displayed metric rate when progress has no rate", () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(2026, 0, 1, 12, 0, 0));
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 4, total: 10 },
    latest_metric: { kind: "train", rate: "2it/s" },
  }} />);

  expect(screen.getByText("最近采样速度").parentElement).toHaveTextContent("2it/s");
  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("12:00");
});

it("falls back when a finite ETA timestamp exceeds the Date range", () => {
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 0, total: Number.MAX_VALUE, rate: "1s/it" },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("待计算");
});

it("does not estimate completion from an invalid rate", () => {
  render(<MonitorSummary status={{
    status: "running",
    job: "training",
    latest_progress: { current: 4, total: 10, rate: "0it/s" },
  }} />);

  expect(screen.getByText("预计完成").parentElement).toHaveTextContent("待计算");
});

it.each([
  [79, false],
  [80, true],
  [95, true],
  [Number.NaN, false],
])("marks GPU temperature %s with warning=%s", (temperature, warning) => {
  render(<MonitorSummary status={{ job: "training", latest_system: { gpu_temp: temperature } }} />);
  const metric = screen.getByText("采样最高温度").parentElement;
  if (warning) {
    expect(metric).toHaveTextContent("高温预警");
    expect(metric?.querySelector('[data-tone="warning"]')).toBeInTheDocument();
  } else {
    expect(metric).not.toHaveTextContent("高温预警");
    expect(metric?.querySelector('[data-tone="warning"]')).not.toBeInTheDocument();
  }
});
