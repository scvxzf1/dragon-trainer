import { expect, it } from "vitest";
import {
  buildBreadcrumbs,
  extractParentDirectory,
  looksLikeServerPath,
  normalizePastedPath,
  parseDroppedModelPath,
} from "./modelPathDrop";

function fakeTransfer({
  files = [],
  data = {},
}: {
  files?: (File & { path?: string })[];
  data?: Record<string, string>;
}): DataTransfer {
  return {
    files: files as unknown as FileList,
    getData: (type: string) => data[type] ?? "",
  } as unknown as DataTransfer;
}

it("normalizes quoted paths and file:// URIs including CJK and Windows drive paths", () => {
  expect(normalizePastedPath(' "/mnt/ssd/模型/dit.safetensors" ')).toBe(
    "/mnt/ssd/模型/dit.safetensors",
  );
  expect(
    normalizePastedPath(
      "file:///mnt/ssd/%E6%A8%A1%E5%9E%8B/dit.safetensors",
    ),
  ).toBe("/mnt/ssd/模型/dit.safetensors");
  expect(normalizePastedPath("file:///C:/models/vae.safetensors")).toBe(
    "C:/models/vae.safetensors",
  );
});

it("identifies server paths and parent directories", () => {
  expect(looksLikeServerPath("unchanged")).toBe(false);
  expect(looksLikeServerPath("/srv/models/a.pt")).toBe(true);
  expect(looksLikeServerPath("~/models/a.pt")).toBe(true);
  expect(looksLikeServerPath("C:\\models\\a.pt")).toBe(true);
  expect(extractParentDirectory("/srv/models/a.pt")).toBe("/srv/models");
  expect(extractParentDirectory("/a.pt")).toBe("/");
  expect(extractParentDirectory("C:\\models\\a.pt")).toBe("C:\\models");
  expect(extractParentDirectory("unchanged")).toBeUndefined();
});

it("extracts direct path from file.path, text/uri-list, text/plain, or falls back to file hint", () => {
  const withFilePath = Object.assign(new File(["x"], "dit.safetensors"), {
    path: "/mnt/models/dit.safetensors",
  });
  expect(parseDroppedModelPath(fakeTransfer({ files: [withFilePath] }))).toEqual({
    directPath: "/mnt/models/dit.safetensors",
    fileHint: null,
  });

  expect(
    parseDroppedModelPath(
      fakeTransfer({
        data: { "text/uri-list": "# comment\nfile:///srv/vae/ae.safetensors\n" },
      }),
    ),
  ).toEqual({
    directPath: "/srv/vae/ae.safetensors",
    fileHint: null,
  });

  expect(
    parseDroppedModelPath(
      fakeTransfer({
        data: { "text/plain": "'/mnt/nvme/text_encoders/qwen.safetensors'" },
      }),
    ),
  ).toEqual({
    directPath: "/mnt/nvme/text_encoders/qwen.safetensors",
    fileHint: null,
  });

  const browserFile = new File(["12345"], "qwen.safetensors");
  expect(parseDroppedModelPath(fakeTransfer({ files: [browserFile] }))).toEqual({
    directPath: null,
    fileHint: { name: "qwen.safetensors", size: 5 },
  });
});

it("builds breadcrumbs for POSIX and Windows paths", () => {
  expect(buildBreadcrumbs("/mnt/ssd/models")).toEqual([
    { label: "/", path: "/" },
    { label: "mnt", path: "/mnt" },
    { label: "ssd", path: "/mnt/ssd" },
    { label: "models", path: "/mnt/ssd/models" },
  ]);
  expect(buildBreadcrumbs("C:\\models\\vae")).toEqual([
    { label: "C:\\", path: "C:\\" },
    { label: "models", path: "C:\\models" },
    { label: "vae", path: "C:\\models\\vae" },
  ]);
});
