import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { SettingsPage } from "./SettingsPage";
import { SETTINGS_GROUPS } from "./settingsForm";

vi.mock("./api", async (importOriginal) => ({
  ...await importOriginal<typeof import("./api")>(),
  fetchGlobalSettings: async () => Object.fromEntries(SETTINGS_GROUPS.flatMap(({ fields }) =>
    fields.map(field => [field.key, field.kind === "boolean" ? false : field.kind === "text" ? "" : 100]))),
}));
afterEach(() => vi.unstubAllGlobals());

it("jumps within the form and tracks manual scrolling after an anchor jump", async () => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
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
  vi.stubGlobal('matchMedia', () => ({ matches: false }));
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
