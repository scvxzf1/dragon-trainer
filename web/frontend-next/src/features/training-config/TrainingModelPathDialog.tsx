import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowUp, File, Folder } from "lucide-react";
import { ApiError } from "../../api/client";
import { CommandDialog } from "../../components/CommandDialog";
import { loadModelFiles, modelFilesError } from "./modelFilesApi";
import {
  buildBreadcrumbs,
  extractParentDirectory,
  formatFileSize,
  looksLikeServerPath,
  normalizePastedPath,
} from "./modelPathDrop";
import { useModelPathDrop } from "./useModelPathDrop";

function matchedRootPath(
  roots: { path: string }[],
  currentDir: string,
): string {
  const exact = roots.find((root) => root.path === currentDir);
  if (exact) return exact.path;
  const prefixMatches = roots
    .filter(
      (root) =>
        currentDir.startsWith(`${root.path}/`) ||
        currentDir.startsWith(`${root.path}\\`),
    )
    .sort((a, b) => b.path.length - a.path.length);
  return prefixMatches[0]?.path ?? "";
}

export function TrainingModelPathDialog({
  label,
  initialPath,
  disabled,
  onClose,
  onSelect,
}: {
  label: string;
  initialPath?: string;
  disabled: boolean;
  onClose: () => void;
  onSelect: (path: string) => void;
}) {
  const initialNormalized =
    initialPath && looksLikeServerPath(initialPath)
      ? normalizePastedPath(initialPath)
      : undefined;
  const [directory, setDirectory] = useState<string | undefined>(
    initialNormalized,
  );
  const [fallbackLevel, setFallbackLevel] = useState<0 | 1 | 2>(
    initialNormalized ? 0 : 2,
  );
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState("");
  const [pathInput, setPathInput] = useState(initialNormalized ?? "");
  const query = useQuery({
    queryKey: ["training-model-files", directory, offset],
    queryFn: ({ signal }) => loadModelFiles(directory, offset, signal),
    retry: false,
    staleTime: 0,
  });

  const navigate = (path: string | undefined) => {
    setFallbackLevel(2);
    setDirectory(path);
    setOffset(0);
    setSelected("");
    if (path) setPathInput(path);
  };

  useEffect(() => {
    if (
      fallbackLevel < 2 &&
      query.error instanceof ApiError &&
      query.error.status === 404
    ) {
      if (fallbackLevel === 0 && initialNormalized) {
        const parent = extractParentDirectory(initialNormalized);
        if (parent && parent !== directory) {
          setFallbackLevel(1);
          setDirectory(parent);
          setOffset(0);
          setSelected("");
          setPathInput(parent);
          return;
        }
      }
      setFallbackLevel(2);
      setDirectory(undefined);
      setOffset(0);
      setSelected("");
    }
  }, [directory, fallbackLevel, initialNormalized, query.error]);

  const page = query.data;
  useEffect(() => {
    if (page?.directory) {
      setPathInput(page.directory);
    }
    if (page?.selected_file) {
      setSelected(page.selected_file);
    }
  }, [page?.directory, page?.selected_file]);

  const drop = useModelPathDrop({
    hintDir: page?.directory,
    disabled: disabled || query.isFetching,
    onResolved: (path) => navigate(path),
  });
  const breadcrumbs = page?.directory ? buildBreadcrumbs(page.directory) : [];

  return createPortal(
    <div
      className="training-model-browser"
      onClick={(event) => event.stopPropagation()}
    >
      <CommandDialog title={`选择${label}服务器路径`} onClose={onClose}>
        <div
          className={
            drop.dragOver
              ? "training-model-browser-body is-drag-over"
              : "training-model-browser-body"
          }
          {...drop.dragProps}
        >
          <p className="training-model-browser-note">
            选择服务器上的模型文件或 Diffusers 目录，支持输入/粘贴路径或直接拖入模型文件。
          </p>
          {page && (
            <>
              <label className="training-model-root">
                模型位置
                <select
                  aria-label="模型位置"
                  value={matchedRootPath(page.roots, page.directory)}
                  onChange={(event) => {
                    if (event.target.value) navigate(event.target.value);
                  }}
                >
                  <option value="" disabled>
                    常用模型位置（点击快速切换）
                  </option>
                  {page.roots.map((root) => (
                    <option key={root.path} value={root.path}>
                      {root.name} · {root.path}
                    </option>
                  ))}
                </select>
              </label>
              <div className="training-model-directory">
                <button
                  type="button"
                  aria-label="返回上级目录"
                  disabled={!page.parent || query.isFetching}
                  onClick={() => {
                    if (page.parent) navigate(page.parent);
                  }}
                >
                  <ArrowUp size={16} />
                  上级
                </button>
                <form
                  className="training-model-path-form"
                  onSubmit={(event) => {
                    event.preventDefault();
                    const next = normalizePastedPath(pathInput);
                    if (next) navigate(next);
                  }}
                >
                  <input
                    type="text"
                    aria-label="目录路径"
                    value={pathInput}
                    placeholder="输入或粘贴服务器目录/文件路径，回车跳转"
                    onChange={(event) => setPathInput(event.target.value)}
                  />
                  <button
                    type="submit"
                    disabled={query.isFetching || !pathInput.trim()}
                  >
                    跳转
                  </button>
                </form>
                <code className="sr-only" aria-label="当前目录">
                  {page.directory}
                </code>
              </div>
              {breadcrumbs.length > 0 && (
                <nav
                  className="training-model-breadcrumbs"
                  aria-label="路径导航"
                >
                  {breadcrumbs.map((crumb, index) => (
                    <span key={crumb.path}>
                      {index > 0 && (
                        <span
                          className="training-model-breadcrumb-sep"
                          aria-hidden="true"
                        >
                          /
                        </span>
                      )}
                      <button
                        type="button"
                        disabled={
                          query.isFetching || crumb.path === page.directory
                        }
                        onClick={() => navigate(crumb.path)}
                      >
                        {crumb.label}
                      </button>
                    </span>
                  ))}
                </nav>
              )}
            </>
          )}
          {drop.status && (
            <p className="training-model-drop-status" role="status">
              {drop.status.text}
            </p>
          )}
          {drop.candidates.length > 0 && (
            <div
              className="training-model-drop-candidates"
              role="region"
              aria-label="拖入文件匹配结果"
            >
              <div className="training-model-drop-candidates-head">
                <span>点击匹配项跳转到所在目录：</span>
                <button type="button" onClick={drop.clearDropFeedback}>
                  关闭
                </button>
              </div>
              {drop.candidates.map((candidate) => (
                <button
                  type="button"
                  key={candidate.path}
                  className="training-model-drop-candidate"
                  onClick={() => drop.selectCandidate(candidate.path)}
                >
                  <code>{candidate.path}</code>
                  <small>{formatFileSize(candidate.size_bytes)}</small>
                </button>
              ))}
            </div>
          )}
          {query.isFetching && <p role="status">正在读取服务器目录…</p>}
          {query.error && (
            <div role="alert">
              <p>{modelFilesError(query.error, Boolean(directory))}</p>
              <button type="button" onClick={() => void query.refetch()}>
                重试读取目录
              </button>
            </div>
          )}
          {page && !query.error && (
            <>
              <div className="training-model-entries" aria-label="服务器模型文件">
                {!page.entries.length && (
                  <p>此目录没有可选模型文件或子目录。</p>
                )}
                {page.entries.map((entry) => (
                  <button
                    type="button"
                    key={`${entry.path}\0${entry.name}`}
                    disabled={query.isFetching}
                    className="training-model-entry"
                    title={entry.path}
                    aria-pressed={
                      entry.kind === "file"
                        ? selected === entry.path
                        : undefined
                    }
                    onClick={() =>
                      entry.kind === "directory"
                        ? navigate(entry.path)
                        : setSelected(entry.path)
                    }
                    onDoubleClick={() => {
                      if (!disabled && entry.kind === "file") {
                        onSelect(entry.path);
                      }
                    }}
                  >
                    {entry.kind === "directory" ? (
                      <Folder size={18} aria-hidden="true" />
                    ) : (
                      <File size={18} aria-hidden="true" />
                    )}
                    <span>{entry.name}</span>
                    <small>
                      {entry.kind === "directory"
                        ? "打开目录"
                        : entry.size_bytes !== undefined
                          ? `${formatFileSize(entry.size_bytes)} · 模型文件`
                          : "模型文件"}
                    </small>
                  </button>
                ))}
              </div>
              <div className="training-model-pagination">
                <span>
                  共 {page.total} 项 · 第 {Math.floor(offset / 100) + 1} 页
                  {page.truncated ? "（部分结果）" : ""}
                </span>
                <button
                  type="button"
                  disabled={offset === 0 || query.isFetching}
                  onClick={() => {
                    setOffset(Math.max(0, offset - 100));
                    setSelected("");
                  }}
                >
                  上一页
                </button>
                <button
                  type="button"
                  disabled={page.next_offset === null || query.isFetching}
                  onClick={() => {
                    if (page.next_offset !== null) {
                      setOffset(page.next_offset);
                      setSelected("");
                    }
                  }}
                >
                  下一页
                </button>
              </div>
              {selected && (
                <p className="training-model-selection">
                  已选择：<code>{selected}</code>
                </p>
              )}
            </>
          )}
          <footer className="training-model-browser-footer">
            <button type="button" onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              disabled={
                disabled ||
                !page?.directory ||
                query.isFetching ||
                Boolean(query.error)
              }
              onClick={() => {
                if (page?.directory) onSelect(page.directory);
              }}
            >
              选择当前目录
            </button>
            <button
              type="button"
              disabled={
                disabled || !selected || query.isFetching || Boolean(query.error)
              }
              onClick={() => onSelect(selected)}
            >
              使用所选文件
            </button>
          </footer>
        </div>
      </CommandDialog>
    </div>,
    document.body,
  );
}
