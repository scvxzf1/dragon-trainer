export type DroppedModelPath = {
  directPath: string | null;
  fileHint: { name: string; size?: number } | null;
};

export type PathBreadcrumb = {
  label: string;
  path: string;
};

function stripOuterQuotes(value: string): string {
  const trimmed = value.trim();
  if (
    trimmed.length >= 2 &&
    trimmed[0] === trimmed[trimmed.length - 1] &&
    (trimmed[0] === "'" || trimmed[0] === '"')
  ) {
    return trimmed.slice(1, -1).trim();
  }
  return trimmed;
}

function decodeFileUri(uri: string): string {
  const stripped = uri.replace(/^file:\/\//i, "");
  let rawPath = stripped;
  if (rawPath.toLowerCase().startsWith("localhost/")) {
    rawPath = rawPath.slice("localhost".length);
  }
  if (/^\/[A-Za-z]:\//.test(rawPath)) {
    rawPath = rawPath.slice(1);
  }
  try {
    return decodeURIComponent(rawPath);
  } catch {
    return rawPath;
  }
}

export function normalizePastedPath(raw: string): string {
  const cleaned = stripOuterQuotes(raw);
  if (!cleaned) return "";
  if (/^file:\/\//i.test(cleaned)) {
    return decodeFileUri(cleaned).trim();
  }
  return cleaned;
}

export function looksLikeServerPath(value: string): boolean {
  const s = normalizePastedPath(value);
  if (!s) return false;
  return (
    s.startsWith("/") ||
    s === "~" ||
    s.startsWith("~/") ||
    s.startsWith("~\\") ||
    s.startsWith("$") ||
    /^[A-Za-z]:[/\\]/.test(s) ||
    s.startsWith("\\\\") ||
    s.includes("/") ||
    s.includes("\\")
  );
}

export function extractParentDirectory(pathValue: string): string | undefined {
  const s = normalizePastedPath(pathValue);
  if (!looksLikeServerPath(s)) return undefined;
  const trimmed =
    s.length > 1 && !/^[A-Za-z]:[/\\]$/.test(s)
      ? s.replace(/[/\\]+$/, "")
      : s;
  const lastSlash = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  if (lastSlash < 0) return undefined;
  if (lastSlash === 0) return trimmed[0] === "/" ? "/" : undefined;
  if (lastSlash === 2 && /^[A-Za-z]:/.test(trimmed)) {
    return trimmed.slice(0, 3);
  }
  return trimmed.slice(0, lastSlash);
}

function firstNonCommentLine(text: string): string {
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    return line;
  }
  return "";
}

export function parseDroppedModelPath(
  dataTransfer: DataTransfer | null,
): DroppedModelPath {
  if (!dataTransfer) return { directPath: null, fileHint: null };
  const files = dataTransfer.files;
  const firstFile = files && files.length > 0
    ? (files[0] as File & { path?: string })
    : undefined;
  if (firstFile && typeof firstFile.path === "string" && firstFile.path.trim()) {
    const direct = normalizePastedPath(firstFile.path);
    if (direct) return { directPath: direct, fileHint: null };
  }

  for (const mime of ["text/uri-list", "text/x-moz-url"]) {
    const raw = dataTransfer.getData(mime);
    if (!raw) continue;
    const line = firstNonCommentLine(raw);
    if (/^file:\/\//i.test(line)) {
      const direct = normalizePastedPath(line);
      if (direct) return { directPath: direct, fileHint: null };
    }
  }

  const plain = dataTransfer.getData("text/plain");
  if (plain) {
    const line = firstNonCommentLine(plain);
    if (/^file:\/\//i.test(line) || looksLikeServerPath(line)) {
      const direct = normalizePastedPath(line);
      if (direct) return { directPath: direct, fileHint: null };
    }
  }

  if (firstFile && firstFile.name.trim()) {
    const size =
      Number.isFinite(firstFile.size) && firstFile.size >= 0
        ? firstFile.size
        : undefined;
    return {
      directPath: null,
      fileHint: { name: firstFile.name.trim(), size },
    };
  }
  return { directPath: null, fileHint: null };
}

export function buildBreadcrumbs(directory: string): PathBreadcrumb[] {
  const dir = directory.trim();
  if (!dir) return [];
  if (/^[A-Za-z]:(?:[/\\]|$)/.test(dir)) {
    const sep = dir.includes("/") && !dir.includes("\\") ? "/" : "\\";
    const parts = dir.split(/[/\\]+/).filter(Boolean);
    if (!parts.length) return [];
    const rootPath = `${parts[0]}${sep}`;
    const crumbs: PathBreadcrumb[] = [{ label: rootPath, path: rootPath }];
    let current = parts[0];
    for (let i = 1; i < parts.length; i += 1) {
      current = `${current}${sep}${parts[i]}`;
      crumbs.push({ label: parts[i], path: current });
    }
    return crumbs;
  }
  if (dir.startsWith("/")) {
    const crumbs: PathBreadcrumb[] = [{ label: "/", path: "/" }];
    const parts = dir.split("/").filter(Boolean);
    let current = "";
    for (const part of parts) {
      current = `${current}/${part}`;
      crumbs.push({ label: part, path: current });
    }
    return crumbs;
  }
  return [{ label: dir, path: dir }];
}

export function formatFileSize(bytes: number | undefined): string {
  if (bytes === undefined || !Number.isFinite(bytes)) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 10 || unit === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`;
}
