import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { trainingContextKeys } from "../../api/trainingContext";
import { useTrainingContextStore } from "../../app/trainingContextStore";
import { AppDialogProvider } from "../../components/app-dialog/AppDialogContext";
import { liveMonitorKeys } from "../live-monitor/api";
import { trainingConfigKeys } from "./api";
import { TrainingCommands } from "./TrainingCommands";
import { TrainingFieldEditor } from "./TrainingFieldEditor";
import type { TrainingDraft } from "./trainingForm";
import { useTrainingWorkspace } from "./useTrainingWorkspace";

const file = "configs/imported/first.toml";
const otherFile = "configs/imported/second.toml";
const initial = { model_family: "anima", output_name: "initial", network_args: ["extra=keep"] };

function raw(path: string, revision: string) {
  return { file: path, revision, content: 'output_name = "initial"', meta: { path } };
}

async function renderCommands() {
  useTrainingContextStore.setState({ configFile: file, preset: "default" });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  client.setQueryData(trainingContextKeys.files(), [{ files: [{ path: file }, { path: otherFile }] }]);
  client.setQueryData(trainingContextKeys.presets(), ["default", "other"]);
  client.setQueryData(trainingContextKeys.merged(file, "default"), initial);
  client.setQueryData(trainingContextKeys.merged(file, "other"), { ...initial, output_name: "preset" });
  client.setQueryData(trainingContextKeys.merged(otherFile, "default"), { ...initial, output_name: "second" });
  client.setQueryData(trainingConfigKeys.raw(file), raw(file, "r1"));
  client.setQueryData(trainingConfigKeys.raw(otherFile), raw(otherFile, "other-r1"));
  client.setQueryData(["training-config", "capabilities"], { items: [] });
  client.setQueryData(liveMonitorKeys.gpus, { gpus: [{ index: 0, name: "Test" }] });
  const requests = vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    throw new Error(`Unexpected ${init?.method || "GET"} ${input}`);
  });
  vi.stubGlobal("fetch", requests);
  let state: ReturnType<typeof useTrainingWorkspace>;
  function Commands() {
    state = useTrainingWorkspace();
    return (
      <>
        <TrainingCommands state={state} libraryExpanded onToggleLibrary={() => {}} />
        <TrainingFieldEditor
          fields={state.fields.filter((field) => field.key === "use_vae_cache")}
          draft={state.draft}
          baseline={state.baseline}
          ownKeys={state.ownKeys}
          disabled={state.busy}
          onChange={(key, value) => state.setDraft((current) => ({ ...current, [key]: value }))}
        />
      </>
    );
  }
  const router = createMemoryRouter([{ path: "/", element: <Commands /> }]);
  render(
    <QueryClientProvider client={client}>
      <AppDialogProvider><RouterProvider router={router} /></AppDialogProvider>
    </QueryClientProvider>,
  );
  await waitFor(() => expect(state.draft.output_name).toBe("initial"));
  const edit = (values: TrainingDraft) =>
    act(() => state.setDraft((current) => ({ ...current, ...values })));
  return { client, requests, edit, current: () => state };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  useTrainingContextStore.setState({ configFile: "", preset: "default" });
  localStorage.clear();
});

it("saves an explicit false when the user turns off an implicitly enabled VAE cache", async () => {
  const { requests, current } = await renderCommands();
  requests.mockImplementation(async (input, init) => {
    if (init?.method === "PATCH") return Response.json({ ...raw(file, "r2"), ok: true });
    if (String(input).startsWith("/api/config/raw?")) return Response.json(raw(file, "r2"));
    return Response.json({ ...initial, use_vae_cache: false });
  });
  const toggle = screen.getByRole("switch", { name: "使用 VAE 缓存" });
  expect(toggle).toBeChecked();
  expect(current().dirty).toBe(false);
  await userEvent.click(toggle);
  await userEvent.click(screen.getByRole("button", { name: "保存配置" }));
  await waitFor(() => expect(current().baseline.use_vae_cache).toBe(false));
  expect(JSON.parse(String(requests.mock.calls[0][1]?.body))).toEqual({
    file, revision: "r1", values: { use_vae_cache: false },
  });
  expect(toggle).not.toBeChecked();
  expect(current().dirty).toBe(false);
});

const invalidDrafts: TrainingDraft[] = [
  { network_args: "[" },
  { pipeline_parallel: true, seed: "" },
];

it.each(invalidDrafts)("blocks both save-as entry points and retains invalid edits %j", async (invalid) => {
  const { current, requests, edit } = await renderCommands();
  edit({ output_name: "keep", ...invalid });
  expect(current().patch.error).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "保存菜单" }));
  expect(screen.getByRole("menuitem", { name: "另存配置" })).toBeDisabled();
  await act(async () => {
    await expect(current().saveAs.mutateAsync("copy")).rejects.toThrow(current().patch.error);
  });
  expect(requests).not.toHaveBeenCalled();
  expect(current().draft).toMatchObject({ output_name: "keep", ...invalid });
  expect(current().dirty).toBe(true);
});

it("keeps the hydrated revision and network args across background updates and a 409", async () => {
  const { current, requests, edit, client } = await renderCommands();
  edit({ output_name: "local", resampler_heads: 16 });
  act(() => {
    client.setQueryData(trainingConfigKeys.raw(file), raw(file, "r2"));
    client.setQueryData(trainingContextKeys.merged(file, "default"), {
      ...initial, output_name: "external", network_args: ["extra=external"],
    });
  });
  await waitFor(() => expect(current().rawQuery.data?.revision).toBe("r2"));
  requests.mockResolvedValueOnce(Response.json({ ok: false, error: "conflict" }, { status: 409 }));
  await userEvent.click(screen.getByRole("button", { name: "保存配置" }));
  await screen.findByRole("button", { name: "重新加载配置" });
  expect(requests).toHaveBeenCalledTimes(1);
  const [url, init] = requests.mock.calls[0];
  expect([url, init?.method]).toEqual(["/api/config/raw", "PATCH"]);
  expect(JSON.parse(String(init?.body))).toEqual({
    file, revision: "r1", values: { output_name: "local", network_args: ["extra=keep", "resampler_heads=16"] },
  });
  expect(current().baseline.output_name).toBe("initial");
  expect(current().draft.output_name).toBe("local");
});

it("advances only to the PATCH revision if another writer wins the following refetch", async () => {
  const { current, requests, edit } = await renderCommands();
  const revisions: string[] = [];
  requests.mockImplementation(async (input, init) => {
    if (init?.method === "PATCH") {
      revisions.push(JSON.parse(String(init.body)).revision);
      return Response.json({ ...raw(file, "r2"), ok: true });
    }
    if (String(input).startsWith("/api/config/raw?")) return Response.json(raw(file, "r3"));
    return Response.json({ ...initial, output_name: "external" });
  });
  edit({ output_name: "first" });
  await userEvent.click(screen.getByRole("button", { name: "保存配置" }));
  await waitFor(() => expect(current().baseline.output_name).toBe("first"));
  expect(current().draft.output_name).toBe("first");
  edit({ output_name: "second" });
  await userEvent.click(screen.getByRole("button", { name: "保存配置" }));
  await waitFor(() => expect(revisions).toEqual(["r1", "r2"]));
});

it.each(["file", "preset", "round-trip"])("ignores a late success after a %s switch", async (target) => {
  const { current, requests, edit } = await renderCommands();
  let finish!: (response: Response) => void;
  const delayed = new Promise<Response>((resolve) => { finish = resolve; });
  requests.mockImplementation(async (input, init) => {
    if (init?.method === "PATCH") {
      if (target !== "preset") return delayed;
      return Response.json({ ...raw(file, "r2"), ok: true });
    }
    return String(input).startsWith("/api/config/merged?") ? delayed : Response.json(raw(file, "r2"));
  });
  edit({ output_name: "old-draft" });
  let pending!: Promise<unknown>;
  act(() => { pending = current().beforeAction("start"); });
  await waitFor(() => expect(requests).toHaveBeenCalledTimes(target === "preset" ? 3 : 1));
  act(() => {
    if (target === "preset") useTrainingContextStore.getState().selectPreset("other");
    else useTrainingContextStore.getState().selectConfigFile(otherFile);
  });
  let expected = target === "preset" ? "preset" : "second";
  await waitFor(() => expect(current().baseline.output_name).toBe(expected));
  if (target === "round-trip") {
    act(() => useTrainingContextStore.getState().selectConfigFile(file));
    expected = "initial";
    await waitFor(() => expect(current().baseline.output_name).toBe(expected));
  }
  edit({ output_name: "new-draft" });
  await act(async () => {
    finish(Response.json(target === "preset" ? initial : { ...raw(file, "r2"), ok: true }));
    await pending;
  });
  expect(current().draft.output_name).toBe("new-draft");
  expect(current().baseline.output_name).toBe(expected);
  expect(current().notice).toBe("");
  expect(current().launchMode).toBeNull();
});
