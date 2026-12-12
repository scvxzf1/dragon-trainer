import { useRef, useState } from "react";
import { CommandDialog } from "../../components/CommandDialog";
import {
  joinCollectionPath,
  MAX_COLLECTION_LENGTH,
  sanitizeCollectionSegment,
  splitCollectionPath,
} from "./historyCollectionHierarchy";

export type CollectionDialogState =
  | { kind: "new"; level: "parent" | "child"; parent: string }
  | { kind: "rename"; level: "parent" | "child"; target: string };

export function HistoryCollectionDialog({
  dialog,
  parents,
  existingNames,
  busy,
  onClose,
  onCreate,
  onRename,
}: {
  dialog: CollectionDialogState;
  parents: string[];
  existingNames: string[];
  busy: boolean;
  onClose: () => void;
  onCreate: (fullPath: string) => void;
  onRename: (level: "parent" | "child", target: string, nextTarget: string) => void;
}) {
  const initialParts = dialog.kind === "rename" ? splitCollectionPath(dialog.target) : null;
  const [level, setLevel] = useState<"parent" | "child">(dialog.level);
  const [parent, setParent] = useState(
    dialog.kind === "new" ? dialog.parent || parents[0] || "" : initialParts?.parent || "",
  );
  const [draftName, setDraftName] = useState(
    dialog.kind === "rename"
      ? dialog.level === "child"
        ? initialParts?.child || ""
        : initialParts?.parent || ""
      : "",
  );
  const nameInputRef = useRef<HTMLInputElement>(null);

  const segment = sanitizeCollectionSegment(draftName);
  const candidate =
    level === "child" ? joinCollectionPath(parent, segment) : segment;
  const hasSlash = /[/\\]/.test(draftName);
  const tooLong = candidate.length > MAX_COLLECTION_LENGTH;
  const unchanged = dialog.kind === "rename" && candidate === dialog.target;
  const duplicateParent =
    level === "parent" &&
    Boolean(segment) &&
    !unchanged &&
    parents.includes(segment);
  const duplicateFull =
    Boolean(candidate) &&
    !unchanged &&
    (existingNames.includes(candidate) || duplicateParent);
  const parentOverflow =
    dialog.kind === "rename" &&
    dialog.level === "parent" &&
    Boolean(segment) &&
    existingNames.some((entry) => {
      const parts = splitCollectionPath(entry);
      return (
        parts.parent === dialog.target &&
        parts.child &&
        joinCollectionPath(segment, parts.child).length > MAX_COLLECTION_LENGTH
      );
    });

  const error = hasSlash
    ? "名称中不能包含斜杠（/ 或 \\）。"
    : tooLong || parentOverflow
      ? `完整集合路径不能超过 ${MAX_COLLECTION_LENGTH} 个字符。`
      : duplicateFull
        ? "集合名称不能重复。"
        : "";
  const canSubmit =
    Boolean(segment) &&
    (level === "parent" || Boolean(parent)) &&
    !unchanged &&
    !error &&
    !busy;

  const title =
    dialog.kind === "new"
      ? level === "child"
        ? "新建二级子集合"
        : "新建集合"
      : dialog.level === "child"
        ? "重命名二级子集合"
        : "重命名集合";

  return (
    <CommandDialog
      title={title}
      onClose={onClose}
      busy={busy}
      initialFocusRef={nameInputRef}
    >
      <form
        className="command-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (!canSubmit) return;
          if (dialog.kind === "new") onCreate(candidate);
          else onRename(dialog.level, dialog.target, candidate);
        }}
      >
        {dialog.kind === "new" && parents.length > 0 && (
          <div className="history-collection-level-switch" role="radiogroup" aria-label="集合层级">
            <button
              type="button"
              role="radio"
              aria-checked={level === "parent"}
              onClick={() => setLevel("parent")}
            >
              一级集合
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={level === "child"}
              onClick={() => {
                setLevel("child");
                if (!parent && parents[0]) setParent(parents[0]);
              }}
            >
              二级子集合
            </button>
          </div>
        )}
        {dialog.kind === "new" && level === "child" && (
          <label>
            所属一级集合
            <select
              aria-label="所属一级集合"
              value={parent}
              onChange={(event) => setParent(event.target.value)}
            >
              {parents.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>
        )}
        <label>
          {level === "child" ? "二级子集合名称" : "集合名称"}
          <input
            ref={nameInputRef}
            value={draftName}
            maxLength={MAX_COLLECTION_LENGTH}
            placeholder={level === "child" ? "例如：Anima / FP16" : "例如：角色实验"}
            onChange={(event) => setDraftName(event.target.value)}
          />
        </label>
        {level === "child" && parent && segment && !error && (
          <p className="muted history-collection-preview">
            保存为：{parent} / {segment}
          </p>
        )}
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
        <div className="toolbar">
          <button type="button" onClick={onClose} disabled={busy}>
            取消
          </button>
          <button type="submit" className="primary" disabled={!canSubmit}>
            保存
          </button>
        </div>
      </form>
    </CommandDialog>
  );
}
