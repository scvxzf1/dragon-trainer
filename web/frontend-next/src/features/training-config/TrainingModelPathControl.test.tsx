import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TrainingModelPathControl } from "./TrainingModelPathControl";
import type { ModelFilesPage } from "./modelFilesApi";

const page: ModelFilesPage = {
  ok: true,
  roots: [{ name: "项目模型", path: "/srv/models" }],
  directory: "/srv/models",
  parent: null,
  offset: 0,
  next_offset: null,
  total: 2,
  entries: [
    { name: "Diffusers", path: "/srv/models/Diffusers", kind: "directory" },
    {
      name: "weights.safetensors",
      path: "/srv/models/weights.safetensors",
      kind: "file",
    },
  ],
};
const clients: QueryClient[] = [];
afterEach(() => {
  cleanup();
  clients.forEach((client) => client.clear());
  clients.length = 0;
  vi.unstubAllGlobals();
});
function setup(payload: ModelFilesPage = page, initialValue = "unchanged") {
  const fetchMock = vi
    .fn()
    .mockResolvedValue(new Response(JSON.stringify(payload), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  clients.push(client);
  const onChange = vi.fn();
  render(
    <QueryClientProvider client={client}>
      <TrainingModelPathControl
        fieldKey="vae"
        label="VAE"
        value={initialValue}
        disabled={false}
        onChange={onChange}
      />
    </QueryClientProvider>,
  );
  return { fetchMock, onChange };
}
async function open() {
  fireEvent.click(screen.getByRole("button", { name: "浏览VAE服务器路径" }));
  await screen.findByRole("button", { name: /weights.safetensors/ });
}
it("loads only when opened and only applies a confirmed server file to the draft", async () => {
  const { fetchMock, onChange } = setup();
  expect(fetchMock).not.toHaveBeenCalled();
  await open();
  expect(fetchMock.mock.calls[0][0]).toBe(
    "/api/settings/model-files?offset=0&limit=100",
  );
  fireEvent.click(screen.getByRole("button", { name: /weights.safetensors/ }));
  expect(onChange).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "使用所选文件" }));
  expect(onChange).toHaveBeenCalledExactlyOnceWith(
    "/srv/models/weights.safetensors",
  );
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
});
it("navigates directories without changing the draft and permits selecting a Diffusers directory", async () => {
  const { fetchMock, onChange } = setup();
  await open();
  fetchMock.mockResolvedValueOnce(
    new Response(
      JSON.stringify({
        ...page,
        directory: "/srv/models/Diffusers",
        parent: "/srv/models",
        entries: [],
        total: 0,
      }),
      { status: 200 },
    ),
  );
  fireEvent.click(screen.getByRole("button", { name: /Diffusers/ }));
  await screen.findByText("此目录没有可选模型文件或子目录。");
  expect(fetchMock.mock.calls[1][0]).toContain(
    "directory=%2Fsrv%2Fmodels%2FDiffusers",
  );
  expect(onChange).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "选择当前目录" }));
  expect(onChange).toHaveBeenCalledExactlyOnceWith("/srv/models/Diffusers");
});
it("Escape cancels selection and restores focus to the browse button", async () => {
  const { onChange } = setup();
  const browse = screen.getByRole("button", { name: "浏览VAE服务器路径" });
  browse.focus();
  await open();
  fireEvent.click(screen.getByRole("button", { name: /weights.safetensors/ }));
  fireEvent.keyDown(document, { key: "Escape" });
  await waitFor(() => expect(browse).toHaveFocus());
  expect(onChange).not.toHaveBeenCalled();
});
it("explains old backend support and supports retry", async () => {
  const { fetchMock } = setup();
  fetchMock.mockResolvedValueOnce(
    new Response(JSON.stringify({ error: "Not found" }), { status: 404 }),
  );
  fireEvent.click(screen.getByRole("button", { name: "浏览VAE服务器路径" }));
  await screen.findByText("目录浏览暂不可用，可手动填写路径或从模型库选择。");
  expect(screen.getByRole("button", { name: "选择当前目录" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "重试读取目录" }));
  await screen.findByRole("button", { name: /weights.safetensors/ });
});
it("paginates using the server cursor and clears prior file selection", async () => {
  const { fetchMock } = setup({ ...page, next_offset: 100, total: 101 });
  await open();
  fireEvent.click(screen.getByRole("button", { name: /weights.safetensors/ }));
  fetchMock.mockResolvedValueOnce(
    new Response(
      JSON.stringify({ ...page, offset: 100, total: 101, entries: [] }),
      { status: 200 },
    ),
  );
  fireEvent.click(screen.getByRole("button", { name: "下一页" }));
  await screen.findByText("此目录没有可选模型文件或子目录。");
  expect(fetchMock.mock.calls[1][0]).toBe(
    "/api/settings/model-files?offset=100&limit=100",
  );
  expect(screen.getByRole("button", { name: "使用所选文件" })).toBeDisabled();
});

it("auto-locates initial path, supports address bar & breadcrumbs, and handles drop completion", async () => {
  const initialPage: ModelFilesPage = {
    ...page,
    directory: "/srv/models",
    parent: "/srv",
    selected_file: "/srv/models/weights.safetensors",
  };
  const { fetchMock, onChange } = setup(
    initialPage,
    "/srv/models/weights.safetensors",
  );
  await open();
  expect(fetchMock.mock.calls[0][0]).toContain(
    "directory=%2Fsrv%2Fmodels%2Fweights.safetensors",
  );
  expect(screen.getByRole("button", { name: "使用所选文件" })).toBeEnabled();

  fetchMock.mockResolvedValueOnce(
    new Response(
      JSON.stringify({
        ...page,
        directory: "/mnt/custom",
        parent: "/mnt",
        selected_file: null,
        entries: [],
        total: 0,
      }),
      { status: 200 },
    ),
  );
  const pathInput = screen.getByLabelText("目录路径");
  fireEvent.change(pathInput, { target: { value: "/mnt/custom" } });
  fireEvent.click(screen.getByRole("button", { name: "跳转" }));
  await screen.findByText("此目录没有可选模型文件或子目录。");
  expect(fetchMock.mock.calls[1][0]).toContain("directory=%2Fmnt%2Fcustom");

  fetchMock.mockResolvedValueOnce(
    new Response(
      JSON.stringify({
        ...page,
        directory: "/mnt",
        parent: "/",
        selected_file: null,
      }),
      { status: 200 },
    ),
  );
  fireEvent.click(screen.getByRole("button", { name: "mnt" }));
  await screen.findByRole("button", { name: /weights.safetensors/ });
  expect(fetchMock.mock.calls[2][0]).toContain("directory=%2Fmnt");
  fireEvent.click(screen.getByRole("button", { name: "取消" }));

  const textInput = screen.getByLabelText("VAE");
  fireEvent.drop(textInput, {
    dataTransfer: {
      files: [],
      getData: (type: string) =>
        type === "text/uri-list" ? "file:///mnt/nvme/dit.safetensors" : "",
    },
  });
  expect(onChange).toHaveBeenCalledWith("/mnt/nvme/dit.safetensors");

  fetchMock.mockResolvedValueOnce(
    new Response(
      JSON.stringify({
        ok: true,
        matches: [
          {
            path: "/mnt/models/qwen.safetensors",
            size_bytes: 12,
            exact_size: true,
          },
        ],
        searched_roots: ["/mnt/models"],
      }),
      { status: 200 },
    ),
  );
  const droppedFile = new File(["123456789012"], "qwen.safetensors");
  fireEvent.drop(textInput, {
    dataTransfer: {
      files: [droppedFile],
      getData: () => "",
    },
  });
  await waitFor(() =>
    expect(onChange).toHaveBeenCalledWith("/mnt/models/qwen.safetensors"),
  );

  fetchMock.mockResolvedValueOnce(
    new Response(
      JSON.stringify({
        ok: true,
        matches: [
          { path: "/mnt/a/dup.safetensors", size_bytes: 10, exact_size: false },
          { path: "/mnt/b/dup.safetensors", size_bytes: 20, exact_size: false },
        ],
        searched_roots: ["/mnt"],
      }),
      { status: 200 },
    ),
  );
  fireEvent.drop(textInput, {
    dataTransfer: {
      files: [new File(["x"], "dup.safetensors")],
      getData: () => "",
    },
  });
  await screen.findByRole("region", { name: "拖入文件匹配结果" });
  fireEvent.click(screen.getByText("/mnt/b/dup.safetensors"));
  expect(onChange).toHaveBeenCalledWith("/mnt/b/dup.safetensors");
});
