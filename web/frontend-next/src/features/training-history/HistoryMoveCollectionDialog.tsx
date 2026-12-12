import { useMemo, useRef, useState } from "react";
import { CommandDialog } from "../../components/CommandDialog";
import {
  buildCollectionTree,
  joinCollectionPath,
  MAX_COLLECTION_LENGTH,
  sanitizeCollectionSegment,
  splitCollectionPath,
} from "./historyCollectionHierarchy";

export function HistoryMoveCollectionDialog({
  count,
  collections,
  busy,
  onSubmit,
  onClose,
}: {
  count: number;
  collections: string[];
  busy: boolean;
  onSubmit: (group: string) => void;
  onClose: () => void;
}) {
  const [parent, setParent] = useState("");
  const [child, setChild] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const tree = useMemo(() => buildCollectionTree(collections, []), [collections]);
  const parsedParent = splitCollectionPath(parent);
  const effectiveParent = parsedParent.parent;
  const effectiveChild = parsedParent.child || sanitizeCollectionSegment(child);
  const target = effectiveParent ? joinCollectionPath(effectiveParent, effectiveChild) : "";
  const tooLong = target.length > MAX_COLLECTION_LENGTH;
  const activeNode = tree.find((node) => node.name === effectiveParent);

  return (
    <CommandDialog title="移动到集合" onClose={onClose} busy={busy} initialFocusRef={input}>
      <form
        className="command-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (!busy && !tooLong) onSubmit(target);
        }}
      >
        <label>
          目标集合
          <input
            ref={input}
            value={parent}
            maxLength={MAX_COLLECTION_LENGTH}
            placeholder="留空为未分类，可直接输入 一级/二级"
            onChange={(event) => setParent(event.target.value)}
          />
        </label>
        <div className="history-move-collection-picks" aria-label="一级集合快捷选择">
          <button
            type="button"
            aria-pressed={!effectiveParent}
            onClick={() => {
              setParent("");
              setChild("");
            }}
          >
            未分类
          </button>
          {tree.map((node) => (
            <button
              type="button"
              key={node.name}
              aria-pressed={effectiveParent === node.name && !effectiveChild}
              onClick={() => {
                setParent(node.name);
                setChild("");
              }}
            >
              {node.name}
            </button>
          ))}
        </div>

        {effectiveParent && !parsedParent.child && (
          <>
            <label>
              二级子集合（可选）
              <input
                value={child}
                maxLength={MAX_COLLECTION_LENGTH}
                placeholder="留空则归入一级直属"
                onChange={(event) => setChild(event.target.value)}
              />
            </label>
            {activeNode && activeNode.children.length > 0 && (
              <div className="history-move-collection-picks" aria-label="二级子集合快捷选择">
                <button
                  type="button"
                  aria-pressed={!effectiveChild}
                  onClick={() => setChild("")}
                >
                  一级直属
                </button>
                {activeNode.children.map((sub) => (
                  <button
                    type="button"
                    key={sub.fullPath}
                    aria-pressed={effectiveChild === sub.name}
                    onClick={() => setChild(sub.name)}
                  >
                    {sub.name}
                  </button>
                ))}
              </div>
            )}
          </>
        )}

        {tooLong && (
          <p className="form-error" role="alert">
            完整集合路径不能超过 {MAX_COLLECTION_LENGTH} 个字符。
          </p>
        )}
        <p>
          目标位置：<strong>{target ? target.replace("/", " / ") : "未分类"}</strong>。已选{" "}
          {count} 条记录，同配置关联的全部历史记录会一起调整。
        </p>
        <div className="toolbar">
          <button type="button" onClick={onClose}>
            取消
          </button>
          <button type="submit" disabled={busy || tooLong}>
            确认移动
          </button>
        </div>
      </form>
    </CommandDialog>
  );
}
