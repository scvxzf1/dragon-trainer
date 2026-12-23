import { HelpCircle, X } from 'lucide-react';
import { useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

import { DATASET_FIELD_HELP, type DatasetFieldHelpKey, type DatasetHelpContent } from './field-help';
import { useDatasetFieldHelp } from './useDatasetFieldHelp';
import './DatasetFieldHelp.css';

const fieldPaths: Partial<Record<DatasetFieldHelpKey, string>> = {
  nl_tag_mix_enabled: 'nl_tag_mix.enabled',
  tag_ratio: 'nl_tag_mix.tag_ratio',
  trigger_clone_enabled: 'trigger_clone.enabled',
  trigger_clone_prompt: 'trigger_clone.prompt',
  trigger_clone_num_repeats: 'trigger_clone.num_repeats',
  stage_name: 'stage_schedule[].name',
  stage_subset_index: 'stage_schedule[].subset_index',
  stage_start_pct: 'stage_schedule[].start_pct',
  stage_end_pct: 'stage_schedule[].end_pct',
};

type Props = {
  field: DatasetFieldHelpKey;
  label?: string;
};

export function DatasetFieldHelp({ field, label }: Props) {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLElement>(null);
  const contentId = useId();
  const help: DatasetHelpContent = DATASET_FIELD_HELP[field];
  const fieldPath = fieldPaths[field] ?? field;
  const accessibleLabel = label || fieldPath;
  const position = useDatasetFieldHelp(open, triggerRef, popoverRef, setOpen);
  const portalRoot = triggerRef.current?.closest('[role="dialog"]') ?? document.body;

  return (
    <span className="dataset-field-help">
      <button
        ref={triggerRef}
        type="button"
        className="dataset-field-help-trigger"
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
        <HelpCircle size={15} aria-hidden="true" />
      </button>
      {open ? createPortal(
        <section ref={popoverRef} id={contentId} className="dataset-field-help-popover" role="note" aria-label={`${accessibleLabel}说明`} style={position}>
          <header className="dataset-field-help-header">
            <div className="dataset-field-help-title">
              <strong>{accessibleLabel}</strong>
              {label && label !== fieldPath ? <code className="dataset-field-help-key">{fieldPath}</code> : null}
            </div>
            <button type="button" className="dataset-field-help-close" aria-label="关闭字段帮助" onClick={() => {
              setOpen(false);
              triggerRef.current?.focus();
            }}><X size={16} aria-hidden="true" /></button>
          </header>
          <p className="dataset-field-help-summary">{help.summary}</p>
          <div className="dataset-field-help-recommendation">
            <strong>建议</strong>
            <p>{help.recommendation}</p>
          </div>
          {help.options?.length ? <table className="dataset-field-help-options">
            <thead><tr><th>选项</th><th>什么时候选</th></tr></thead>
            <tbody>{help.options.map((option) => <tr key={option.value}>
              <td><strong>{option.label}</strong><code>{option.value}</code></td><td>{option.when}</td>
            </tr>)}</tbody>
          </table> : null}
          {help.note ? <div className="dataset-field-help-note"><strong>注意</strong><p>{help.note}</p></div> : null}
          {help.advanced?.length ? <details className="dataset-field-help-advanced">
            <summary>进阶</summary>
            <div className="dataset-field-help-advanced-body">
              {help.advanced.map((paragraph) => <p key={paragraph}>{paragraph}</p>)}
            </div>
          </details> : null}
        </section>, portalRoot,
      ) : null}
    </span>
  );
}
