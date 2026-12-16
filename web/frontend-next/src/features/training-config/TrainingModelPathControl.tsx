import { FolderOpen } from "lucide-react";
import { useState } from "react";
import { extractParentDirectory, formatFileSize } from "./modelPathDrop";
import { TrainingModelPathDialog } from "./TrainingModelPathDialog";
import { useModelPathDrop } from "./useModelPathDrop";
import "./TrainingModelPath.css";

export function isTrainingModelPath(key: string) {
  return ["pretrained_model_name_or_path", "qwen3", "vae"].includes(key);
}

export function TrainingModelPathControl({
  fieldKey,
  label,
  value,
  disabled,
  required = false,
  onChange,
}: {
  fieldKey: string;
  label: string;
  value: string;
  disabled: boolean;
  required?: boolean;
  onChange: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const drop = useModelPathDrop({
    hintDir: extractParentDirectory(value),
    disabled,
    onResolved: (path) => {
      if (!disabled) onChange(path);
    },
  });

  return (
    <div className="training-model-path-field">
      <span
        className={
          drop.dragOver
            ? "training-model-path-control is-drag-over"
            : "training-model-path-control"
        }
        {...drop.dragProps}
      >
        <input
          id={`training-control-${fieldKey}`}
          type="text"
          aria-label={label}
          title="可输入路径、点击浏览，或拖入模型文件自动识别"
          value={value}
          disabled={disabled}
          required={required}
          onChange={(event) => {
            if (drop.status || drop.candidates.length) drop.clearDropFeedback();
            onChange(event.target.value);
          }}
        />
        <button
          type="button"
          className="training-model-browse"
          aria-label={`浏览${label}服务器路径`}
          title="浏览服务器模型文件或目录"
          disabled={disabled}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            setOpen(true);
          }}
        >
          <FolderOpen size={17} aria-hidden="true" />
        </button>
      </span>
      {drop.status && (
        <p className="training-model-drop-status" role="status">
          <span>{drop.status.text}</span>
          {drop.status.showBrowse && !disabled && (
            <button type="button" onClick={() => setOpen(true)}>
              浏览目录
            </button>
          )}
        </p>
      )}
      {drop.candidates.length > 0 && (
        <div
          className="training-model-drop-candidates"
          role="region"
          aria-label="拖入文件匹配结果"
        >
          <div className="training-model-drop-candidates-head">
            <span>请选择匹配的服务器文件：</span>
            <button type="button" onClick={drop.clearDropFeedback}>
              取消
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
      {open && (
        <TrainingModelPathDialog
          label={label}
          initialPath={value}
          disabled={disabled}
          onClose={() => setOpen(false)}
          onSelect={(path) => {
            if (!disabled) onChange(path);
            setOpen(false);
          }}
        />
      )}
    </div>
  );
}
