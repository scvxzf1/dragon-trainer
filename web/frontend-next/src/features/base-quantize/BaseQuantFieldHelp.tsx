import { HelpCircle, X } from "lucide-react";
import { useId, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useDatasetFieldHelp } from "../dataset-editor/useDatasetFieldHelp";
import { BASE_QUANT_HELP, type BaseQuantHelpKey } from "./baseQuantHelp";
import "../dataset-editor/DatasetFieldHelp.css";

type HelpProps = {
  field: BaseQuantHelpKey;
  label?: string;
};

export function BaseQuantFieldHelp({ field, label }: HelpProps) {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLElement>(null);
  const contentId = useId();
  const help = BASE_QUANT_HELP[field];
  const accessibleLabel = label || field;
  const position = useDatasetFieldHelp(open, triggerRef, popoverRef, setOpen);

  return (
    <span className="dataset-field-help bq-field-help">
      <button
        ref={triggerRef}
        type="button"
        className="dataset-field-help-trigger bq-help-trigger"
        aria-label={`查看${accessibleLabel}帮助`}
        aria-expanded={open}
        aria-controls={open ? contentId : undefined}
        title={`查看${accessibleLabel}帮助`}
        onClick={(event) => {
          event.preventDefault();
          event.stopPropagation();
          setOpen((current) => !current);
        }}
      >
        <HelpCircle size={14} aria-hidden="true" />
      </button>
      {open
        ? createPortal(
            <section
              ref={popoverRef}
              id={contentId}
              className="dataset-field-help-popover"
              role="note"
              aria-label={`${accessibleLabel}说明`}
              style={position}
            >
              <header>
                <strong>{accessibleLabel}</strong>
                <button
                  type="button"
                  className="dataset-field-help-close"
                  aria-label="关闭字段帮助"
                  onClick={() => {
                    setOpen(false);
                    triggerRef.current?.focus();
                  }}
                >
                  <X size={16} aria-hidden="true" />
                </button>
              </header>
              <p>{help.summary}</p>
              <div className="dataset-field-help-recommendation">
                <strong>建议</strong>
                <p>{help.recommendation}</p>
              </div>
              {help.options?.length ? (
                <table>
                  <thead>
                    <tr>
                      <th>选项</th>
                      <th>什么时候选</th>
                    </tr>
                  </thead>
                  <tbody>
                    {help.options.map((option) => (
                      <tr key={option.value}>
                        <td>
                          <strong>{option.label}</strong>
                          <code>{option.value}</code>
                        </td>
                        <td>{option.when}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : null}
              {help.note ? (
                <div className="dataset-field-help-note">
                  <strong>注意</strong>
                  <p>{help.note}</p>
                </div>
              ) : null}
            </section>,
            document.body,
          )
        : null}
    </span>
  );
}

type FieldProps = {
  id: string;
  label: string;
  helpKey?: BaseQuantHelpKey;
  className?: string;
  children: ReactNode;
};

export function QuantizeField({ id, label, helpKey, className = "tool-field", children }: FieldProps) {
  return (
    <div className={className}>
      <div className="bq-field-label">
        <label htmlFor={id}>{label}</label>
        {helpKey && <BaseQuantFieldHelp field={helpKey} label={label} />}
      </div>
      {children}
    </div>
  );
}
