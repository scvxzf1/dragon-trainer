import { useEffect, useRef, useState, type DragEvent } from "react";
import { locateModelFile, type LocatedModelMatch } from "./modelFilesApi";
import { parseDroppedModelPath } from "./modelPathDrop";

export type DropStatus = {
  text: string;
  showBrowse?: boolean;
};

export function pickSingleLocateMatch(
  matches: LocatedModelMatch[],
): LocatedModelMatch | null {
  if (!matches.length) return null;
  const exact = matches.filter((match) => match.exact_size);
  if (exact.length === 1) return exact[0];
  if (matches.length === 1) return matches[0];
  return null;
}

export function useModelPathDrop({
  hintDir,
  disabled,
  onResolved,
}: {
  hintDir?: string;
  disabled: boolean;
  onResolved: (path: string) => void;
}) {
  const [dragOver, setDragOver] = useState(false);
  const [status, setStatus] = useState<DropStatus | null>(null);
  const [candidates, setCandidates] = useState<LocatedModelMatch[]>([]);
  const dragDepthRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  function clearDropFeedback() {
    abortRef.current?.abort();
    setCandidates([]);
    setStatus(null);
  }

  function selectCandidate(path: string) {
    setCandidates([]);
    setStatus({ text: `已选择：${path}` });
    onResolved(path);
  }

  function onDragEnter(event: DragEvent<HTMLElement>) {
    if (disabled) return;
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current += 1;
    setDragOver(true);
  }

  function onDragOver(event: DragEvent<HTMLElement>) {
    if (disabled) return;
    event.preventDefault();
    event.stopPropagation();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = "copy";
    }
    if (!dragOver) setDragOver(true);
  }

  function onDragLeave(event: DragEvent<HTMLElement>) {
    if (disabled) return;
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDragOver(false);
  }

  async function onDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current = 0;
    setDragOver(false);
    if (disabled) return;

    const parsed = parseDroppedModelPath(event.dataTransfer);
    if (parsed.directPath) {
      abortRef.current?.abort();
      setCandidates([]);
      setStatus({ text: `已识别路径：${parsed.directPath}` });
      onResolved(parsed.directPath);
      return;
    }

    if (!parsed.fileHint) {
      setCandidates([]);
      setStatus({
        text: "未能从拖入内容识别出文件路径，请拖入模型文件或路径文本。",
        showBrowse: true,
      });
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setCandidates([]);
    setStatus({ text: `正在服务器匹配「${parsed.fileHint.name}」…` });

    try {
      const response = await locateModelFile({
        filename: parsed.fileHint.name,
        sizeBytes: parsed.fileHint.size,
        hintDir,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;

      const single = pickSingleLocateMatch(response.matches);
      if (single) {
        setStatus({ text: `已自动补全：${single.path}` });
        onResolved(single.path);
        return;
      }

      if (response.matches.length > 1) {
        setCandidates(response.matches);
        setStatus({
          text: `找到 ${response.matches.length} 个同名文件，请选择：`,
        });
        return;
      }

      setStatus({
        text: `未在常用模型目录找到「${parsed.fileHint.name}」（浏览器仅提供了文件名），请手动输入或浏览目录。`,
        showBrowse: true,
      });
    } catch (error) {
      if (controller.signal.aborted) return;
      const message = error instanceof Error ? error.message : "未知错误";
      setStatus({
        text: `自动匹配失败：${message}`,
        showBrowse: true,
      });
    }
  }

  return {
    dragOver,
    status,
    candidates,
    clearDropFeedback,
    selectCandidate,
    dragProps: { onDragEnter, onDragOver, onDragLeave, onDrop },
  };
}
