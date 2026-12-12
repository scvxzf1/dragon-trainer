import { useRef, useState } from "react";
import { CommandDialog } from "../CommandDialog";

export type PromptOptions = {
  title: string;
  label?: string;
  message?: string;
  placeholder?: string;
  defaultValue?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  required?: boolean;
};

export function InlinePromptDialog({
  title,
  label,
  message,
  placeholder,
  defaultValue = "",
  confirmLabel = "确定",
  cancelLabel = "取消",
  required = true,
  backdropClassName,
  onSubmit,
  onCancel,
}: PromptOptions & {
  backdropClassName?: string;
  onSubmit: (value: string) => void;
  onCancel: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState(defaultValue);
  const trimmed = value.trim();
  const submitDisabled = required && !trimmed;

  return (
    <CommandDialog
      title={title}
      onClose={onCancel}
      initialFocusRef={inputRef}
      backdropClassName={backdropClassName}
    >
      <form
        className="inline-confirm-body"
        onSubmit={(event) => {
          event.preventDefault();
          if (submitDisabled) return;
          onSubmit(value);
        }}
      >
        {message && <p>{message}</p>}
        <label>
          {label && <span>{label}</span>}
          <input
            ref={inputRef}
            type="text"
            value={value}
            placeholder={placeholder}
            required={required}
            onChange={(event) => setValue(event.target.value)}
          />
        </label>
        <div className="toolbar inline-confirm-actions">
          <button type="button" onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            type="submit"
            className="button-primary"
            disabled={submitDisabled}
          >
            {confirmLabel}
          </button>
        </div>
      </form>
    </CommandDialog>
  );
}
