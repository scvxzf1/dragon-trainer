import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { resetHistorySelection, useHistorySelected } from "../training-history/historyNavigation";
import { settingsKeys } from "./api";
import { SettingsPage } from "./SettingsPage";
import { SETTINGS_GROUPS } from "./settingsForm";

const settings = {
  revision: "r1",
  ...Object.fromEntries(SETTINGS_GROUPS.flatMap(({ fields }) =>
    fields.map(field => [field.key, field.kind === "boolean" ? false : field.kind === "text" ? "" : 100]))),
};

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  vi.stubGlobal("fetch", async () => jsonResponse(settings));
});
afterEach(() => {
  cleanup();
  resetHistorySelection();
  vi.unstubAllGlobals();
});

it("jumps within the form and tracks manual scrolling after an anchor jump", async () => {
  const router = createMemoryRouter([{ path: "/", element: <SettingsPage /> }]);
  render(<QueryClientProvider client={new QueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  const nav = await screen.findByRole("navigation", { name: "设置分组" });
  const links = within(nav).getAllByRole("link");
  expect(links).toHaveLength(5);
  expect(links[0]).toHaveAttribute("aria-current", "location");
  expect(links[0]).toHaveAttribute("data-active", "true");
  const root = screen.getByRole("region", { name: "设置内容" });
  root.scrollTo = vi.fn();
  Object.defineProperties(root, { clientHeight: { value: 300 }, scrollHeight: { value: 1200 } });
  root.querySelectorAll("section").forEach((section, i) => Object.defineProperties(section, {
    offsetParent: { value: root }, offsetTop: { value: 14 + 300 * i },
  }));
  fireEvent.click(links[3]);
  expect(root.scrollTo).toHaveBeenCalledWith({ top: 900, behavior: "smooth" });
  expect(links[3]).toHaveAttribute("aria-current", "location");
  fireEvent.wheel(root);
  root.scrollTop = 320;
  fireEvent.scroll(root);
  await waitFor(() => expect(links[1]).toHaveAttribute("aria-current", "location"));
  expect(links[3]).not.toHaveAttribute("aria-current");
});

it('records a shortcut and restores a single action or its page in the draft', async () => {
  const router = createMemoryRouter([{ path: '/', element: <SettingsPage /> }]);
  render(<QueryClientProvider client={new QueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  const record = await screen.findByRole('button', { name: '录制「切换画笔」快捷键' });
  for (const label of ['恢复「切换画笔」默认快捷键', '恢复「蒙版编辑」全部默认快捷键']) {
    fireEvent.click(record);
    fireEvent.keyDown(window, { key: 'q' });
    expect(record).toHaveTextContent('Q');
    expect(screen.getByText('未保存')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: label }));
    expect(record).toHaveTextContent('B');
    expect(screen.getByText('已同步')).toBeInTheDocument();
  }
});

it("saves the edited revision and keeps the draft and conflict until a fresh reload succeeds", async () => {
  const writes: unknown[] = [];
  let reads = 0;
  vi.stubGlobal("fetch", async (_: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method === "PUT") {
      writes.push(JSON.parse(String(init.body)));
      return writes.length === 1
        ? jsonResponse({ error: "版本冲突" }, 409)
        : jsonResponse({ ...settings, ui_scale: 110, revision: "r4" });
    }
    reads++;
    if (reads === 1) return jsonResponse(settings);
    if (reads === 2) return jsonResponse({ error: "读取中断" }, 503);
    return jsonResponse({ ...settings, ui_scale: 90, revision: "r3" });
  });
  const { client } = renderInApp(<SettingsPage />);
  const scale = await screen.findByLabelText("全局缩放 (%)");
  const submit = screen.getByRole("button", { name: "保存设置" });
  fireEvent.change(scale, { target: { value: "125" } });
  act(() => {
    client.setQueryData(settingsKeys.global, {
      ...settings, revision: "r2", ui_scale: 80, effective_paths: { history_root: "other" },
    });
  });
  await screen.findByText("other");
  fireEvent.click(submit);
  const reload = await screen.findByRole("button", { name: "重新读取设置" });
  expect(writes).toEqual([{ ui_scale: 125, revision: "r1" }]);

  fireEvent.click(reload);
  fireEvent.click(await screen.findByRole("button", { name: "放弃并重新读取" }));
  await screen.findByText(/设置读取失败：读取中断/);
  expect(scale).toHaveValue(125);
  expect(reload).toBeInTheDocument();
  expect(submit).toBeDisabled();

  fireEvent.click(reload);
  fireEvent.click(await screen.findByRole("button", { name: "放弃并重新读取" }));
  await waitFor(() => expect(scale).toHaveValue(90));
  expect(reload).not.toBeInTheDocument();
  fireEvent.change(scale, { target: { value: "110" } });
  fireEvent.click(submit);
  await screen.findByText("全局设置已保存");
  expect(writes[1]).toEqual({ ui_scale: 110, revision: "r3" });
});

it.each([
  ["历史目录", "history_root", false, true],
  ["配置根目录", "configs_root", true, true],
  ["生图保存目录", "image_test_save_root", false, false],
] as const)("confirms %s and resets history only after a successful root switch", async (label, key, requiresReload, resetsHistory) => {
  const selection = renderHook(() => useHistorySelected("list"));
  act(() => selection.result.current.setSelected(["same-id"]));
  const writes: unknown[] = [];
  vi.stubGlobal("fetch", async (_: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method !== "PUT") return jsonResponse(settings);
    writes.push(JSON.parse(String(init.body)));
    if (writes.length === 1) return jsonResponse({ error: "目录保存失败" }, 400);
    return jsonResponse({ ...settings, [key]: "new-root", revision: "r2", requires_reload: requiresReload });
  });
  const { client } = renderInApp(<SettingsPage />);
  const listKey = ["training-history", "list", 200, ""];
  client.setQueryData(listKey, { pages: [] });
  fireEvent.change(await screen.findByLabelText(label), { target: { value: "new-root" } });
  const submit = screen.getByRole("button", { name: "保存设置" });
  fireEvent.click(submit);
  expect(writes).toEqual([]);
  fireEvent.click(await screen.findByRole("button", { name: "确认保存" }));
  await screen.findByText("目录保存失败");
  expect(selection.result.current.selected).toEqual(["same-id"]);
  expect(client.getQueryData(listKey)).toBeDefined();
  fireEvent.click(submit);
  fireEvent.click(await screen.findByRole("button", { name: "确认保存" }));
  await screen.findByText(requiresReload ? /配置根已切换/ : "全局设置已保存");
  expect(writes[1]).toEqual({ [key]: "new-root", revision: "r1" });
  expect(selection.result.current.selected).toEqual(resetsHistory ? [] : ["same-id"]);
  expect(client.getQueryData(listKey)).toEqual(resetsHistory ? undefined : { pages: [] });
});
