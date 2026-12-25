import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { trainingContextKeys } from "../../api/trainingContext";
import { useTrainingContextStore } from "../../app/trainingContextStore";
import { AppDialogProvider } from "../../components/app-dialog/AppDialogContext";
import { liveMonitorKeys } from "../live-monitor/api";
import { trainingConfigKeys } from "./api";
import { TrainingDevices } from "./TrainingDevices";
import { TrainingDistributedCard } from "./TrainingDistributedCard";
import { DEVICE_STORAGE_KEY } from "./trainingDevices";
import { useTrainingWorkspace } from "./useTrainingWorkspace";

async function renderDevices(model_family: string, pipeline_parallel: boolean, base_compute = "bf16") {
  const file = "configs/imported/devices.toml";
  useTrainingContextStore.setState({ configFile: file, preset: "default" });
  localStorage.setItem(DEVICE_STORAGE_KEY, JSON.stringify({
    mode: "single", devices: [{ id: "0", name: "A" }],
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  client.setQueryData(trainingContextKeys.files(), [{ files: [{ path: file }] }]);
  client.setQueryData(trainingContextKeys.presets(), ["default"]);
  client.setQueryData(trainingContextKeys.merged(file, "default"), {
    model_family, pipeline_parallel, base_compute, seed: 42,
  });
  client.setQueryData(trainingConfigKeys.raw(file), { file, revision: "r1", content: "", meta: { path: file } });
  client.setQueryData(["training-config", "capabilities"], { items: [] });
  client.setQueryData(liveMonitorKeys.gpus, {
    gpus: [{ index: 0, name: "A" }, { index: 1, name: "B" }, { index: 2, name: "C" }],
  });
  const settings = { pipeline_parallel_blocks_to_swap: 4 };
  client.setQueryData(["distributed-settings"], settings);
  const requests = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (input === "/api/training/distributed/diagnosis") {
      return Response.json({ checks: [], hardware: { gpus: [], risks: [] } });
    }
    if (input === "/api/settings/distributed") return Response.json(settings);
    throw new Error(`Unexpected ${init?.method} ${input}`);
  });
  vi.stubGlobal("fetch", requests);
  let state: ReturnType<typeof useTrainingWorkspace>;
  function Devices() {
    state = useTrainingWorkspace();
    return <><TrainingDistributedCard state={state} /><TrainingDevices state={state} /></>;
  }
  const router = createMemoryRouter([{ path: "/", element: <Devices /> }]);
  render(
    <QueryClientProvider client={client}>
      <AppDialogProvider><RouterProvider router={router} /></AppDialogProvider>
    </QueryClientProvider>,
  );
  await waitFor(() => expect(state.draft.model_family).toBe(model_family));
  return {
    current: () => state,
    requests,
    card: within(screen.getByRole("region", { name: "设备与并行设置" })),
    quick: within(screen.getByRole("region", { name: "训练设备快捷选择" })),
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  useTrainingContextStore.setState({ configFile: "", preset: "default" });
  localStorage.clear();
});

it.each(["anima", "moss_image", "krea2_raw"])(
  "hydrates %s PP with explicit two-GPU selection in both controls", async (family) => {
    const { current, requests, card, quick } = await renderDevices(family, true);
    expect(card.getByRole("button", { name: /流水线并行/ })).toHaveAttribute("aria-pressed", "true");
    expect(quick.queryByText(/尚未接入/)).toBeNull();
    expect(current().deviceState.gpuIds).toEqual(["0"]);
    expect(current().deviceState.issue).toContain("流水线并行");
    expect(current().deviceState.selection.mode).toBe("ddp");
    await userEvent.click(card.getByRole("checkbox", { name: /GPU 1/ }));
    expect(quick.getByRole("checkbox", { name: /GPU 0/ })).toBeChecked();
    expect(quick.getByRole("checkbox", { name: /GPU 1/ })).toBeChecked();
    expect(current().deviceState.gpuIds).toEqual(["0", "1"]);
    expect(current().deviceState.summary).toMatch(/流水线并行.*GPU 0.*GPU 1/);
    expect(current().deviceState.issue).toBe("");
    expect(current().dirty).toBe(false);
    expect(requests.mock.calls.some(([, init]) => init?.method === "PUT")).toBe(false);
    await userEvent.click(quick.getByRole("checkbox", { name: /GPU 2/ }));
    expect(current().deviceState.issue).toContain("两张 GPU");
    await userEvent.click(card.getByRole("button", { name: "单卡" }));
    expect(current().draft.pipeline_parallel).toBe(false);
    expect(current().deviceState.gpuIds).toEqual(["0"]);
    expect(quick.getByRole("radio", { name: /GPU 0/ })).toBeChecked();
  },
);

it.each(["anima", "moss_image", "krea2_raw"])("scopes the machine swap default on %s PP enable", async (family) => {
  const { card, current } = await renderDevices(family, false);
  await userEvent.click(card.getByRole("button", { name: /流水线并行/ }));
  expect(current().changes).toMatchObject({ pipeline_parallel: true, seed: 42 });
  if (family === "krea2_raw") {
    expect(current().changes).toHaveProperty("pipeline_parallel_blocks_to_swap", 4);
  } else {
    expect(current().changes).not.toHaveProperty("pipeline_parallel_blocks_to_swap");
  }
});

it("shows a launch refusal for an unwired family", async () => {
  const { quick, card } = await renderDevices("z_image", true);
  expect(quick.getByText(/尚未接入/)).toBeInTheDocument();
  expect(card.getByRole("button", { name: /流水线并行/ })).toBeDisabled();
});

it("blocks Krea-2 PP from the card when NF4 is selected", async () => {
  const { card } = await renderDevices("krea2_raw", false, "nf4");
  const button = card.getByRole("button", { name: /流水线并行/ });
  expect(button).toBeDisabled();
  expect(button.title).toContain("NF4");
});

it("blocks launch and queue for imported PP with NF4 until the user corrects it", async () => {
  const { card, current } = await renderDevices("krea2_raw", true, "nf4");
  await userEvent.click(card.getByRole("checkbox", { name: /GPU 1/ }));
  expect(current().deviceState.issue).toBe("");
  expect(current().pipelineConflict).toContain("NF4");
  await act(async () => {
    await current().beforeAction("start");
    await current().beforeAction("queue");
  });
  expect(current().launchMode).toBeNull();
  await userEvent.click(card.getByRole("button", { name: "单卡" }));
  expect(current().pipelineConflict).toBe("");
  expect(current().draft.base_compute).toBe("nf4");
});
