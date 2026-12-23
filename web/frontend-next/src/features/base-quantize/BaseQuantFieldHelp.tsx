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
              className="dataset-field-help-popover bq-help-popover"
              role="note"
              aria-label={`${accessibleLabel}说明`}
              style={position}
            >
              <header className="bq-help-popover-head">
                <div className="bq-help-popover-title">
                  <strong>{accessibleLabel}</strong>
                  {help.technicalKey && <code className="tool-code-chip">{help.technicalKey}</code>}
                </div>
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
              <p className="bq-help-summary">{help.summary}</p>
              <div className="dataset-field-help-recommendation bq-help-block" data-tone="info">
                <strong>推荐做法</strong>
                <p>{help.recommendation}</p>
              </div>
              {help.options?.length ? (
                <table className="bq-help-options">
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
                          <code className="tool-code-chip">{option.value}</code>
                        </td>
                        <td>{option.when}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : null}
              {help.note ? (
                <div className="dataset-field-help-note bq-help-block" data-tone="warning">
                  <strong>约束提醒</strong>
                  <p>{help.note}</p>
                </div>
              ) : null}
              {help.nextStep ? (
                <div className="bq-help-block" data-tone="success">
                  <strong>训练联动</strong>
                  <p>{help.nextStep}</p>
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
  hint?: string;
  className?: string;
  children: ReactNode;
};

export function QuantizeField({ id, label, helpKey, hint, className = "tool-field", children }: FieldProps) {
  return (
    <div className={className}>
      <div className="bq-field-label">
        <label htmlFor={id}>{label}</label>
        {helpKey && <BaseQuantFieldHelp field={helpKey} label={label} />}
      </div>
      {children}
      {hint && <p className="bq-field-inline-hint">{hint}</p>}
    </div>
  );
}
