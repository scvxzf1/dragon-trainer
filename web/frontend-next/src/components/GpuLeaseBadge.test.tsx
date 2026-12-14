import { act, cleanup, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import type { GpuLease } from "../api/gpuLeases";
import { jsonResponse, renderInApp } from "../test/renderInApp";
import { GpuLeaseBadge } from "./GpuLeaseBadge";

const training: GpuLease = {
  lease_id: "lease-1", gpu_indices: [0, 2], job_type: "training", job_id: "train-42",
  pid: 1234, phase: "running", started_at: 100,
};

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("refreshes the idle badge after eight seconds", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  const fetcher = vi.fn()
    .mockResolvedValueOnce(jsonResponse({ ok: true, leases: [] }))
    .mockResolvedValueOnce(jsonResponse({ ok: true, leases: [training] }));
  vi.stubGlobal("fetch", fetcher);
  renderInApp(<GpuLeaseBadge />);
  expect(await screen.findByText("GPU 空闲")).toBeVisible();
  expect(fetcher).toHaveBeenCalledWith("/api/gpu/leases", expect.anything());
  await act(async () => { await vi.advanceTimersByTimeAsync(7999); });
  expect(fetcher).toHaveBeenCalledTimes(1);
  await act(async () => { await vi.advanceTimersByTimeAsync(1); });
  expect(await screen.findByRole("button", { name: "GPU 占用 · 1" })).toBeVisible();
});

it("toggles per-job details for active leases", async () => {
  const other = { ...training, lease_id: "lease-2", gpu_indices: [1], job_type: "image_test",
    job_id: "image-7", phase: "reserved", pid: null };
  vi.stubGlobal("fetch", async () => jsonResponse({ ok: true, leases: [training, other] }));
  renderInApp(<GpuLeaseBadge />);
  const button = await screen.findByRole("button", { name: "GPU 占用 · 2" });
  expect(button).toHaveAttribute("aria-expanded", "false");
  await userEvent.click(button);
  const [first, second] = screen.getAllByRole("listitem");
  expect(first).toHaveTextContent("training · train-42");
  expect(first).toHaveTextContent("GPU 0, 2");
  expect(first).toHaveTextContent("running · PID 1234");
  expect(second).toHaveTextContent("image_test · image-7");
  expect(second).toHaveTextContent("GPU 1");
  expect(second).toHaveTextContent("reserved · PID —");
  await userEvent.click(button);
  expect(screen.queryByRole("list")).not.toBeInTheDocument();
});

it("labels a lease covering all GPUs", async () => {
  vi.stubGlobal("fetch", async () => jsonResponse({ ok: true, leases: [{ ...training, gpu_indices: null }] }));
  renderInApp(<GpuLeaseBadge />);
  await userEvent.click(await screen.findByRole("button"));
  expect(screen.getByText("全部 GPU")).toBeVisible();
  await userEvent.keyboard("{Escape}");
  expect(screen.queryByRole("list")).not.toBeInTheDocument();
});

it.each([404, 500])("hides the badge on HTTP %i", async (status) => {
  vi.stubGlobal("fetch", async () => jsonResponse({ error: "unavailable" }, status));
  const { client, container } = renderInApp(<GpuLeaseBadge />);
  await waitFor(() => expect(client.getQueryState(["gpu", "leases"])?.status).toBe("error"));
  expect(container).toBeEmptyDOMElement();
});
