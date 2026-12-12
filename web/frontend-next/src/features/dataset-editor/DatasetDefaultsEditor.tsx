import { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import { useWatch, type Control, type UseFormReturn } from 'react-hook-form';

import type { DatasetFormValues } from './datasetForm';
import { DatasetSettingsFields } from './DatasetSettingsFields';

function DefaultsSummaryChips({ control }: { control: Control<DatasetFormValues> }) {
  const defaults = useWatch({ control, name: 'defaults' });
  if (!defaults) return null;
  return (
    <div className="dataset-defaults-chips">
      <span>{defaults.resolution}px</span>
      <span>批大小 {defaults.batch_size}</span>
      <span>
        {defaults.enable_bucket
          ? `分桶 ${defaults.min_bucket_reso}–${defaults.max_bucket_reso}`
          : '分桶关闭'}
      </span>
      <span>{defaults.caption_extension || '.txt'}</span>
      {defaults.keep_tokens_separator ? <span>分隔符 {defaults.keep_tokens_separator}</span> : null}
    </div>
  );
}

export function DatasetDefaultsEditor({
  form,
  disabled,
}: {
  form: UseFormReturn<DatasetFormValues>;
  disabled: boolean;
}) {
  const [open, setOpen] = useState(true);

  return (
    <fieldset className="dataset-default-fields" data-guide="dataset-defaults" data-collapsed={!open || undefined}>
      <legend className="sr-only">默认训练参数</legend>
      <div className="dataset-defaults-header">
        <button
          type="button"
          className="dataset-defaults-toggle"
          aria-expanded={open}
          onClick={() => setOpen((prev) => !prev)}
        >
          {open ? <ChevronDown size={15} aria-hidden="true" /> : <ChevronRight size={15} aria-hidden="true" />}
          <strong>默认训练参数</strong>
        </button>
        <DefaultsSummaryChips control={form.control} />
      </div>
      <div className="dataset-defaults-body" hidden={!open}>
        <DatasetSettingsFields form={form} prefix="defaults" disabled={disabled} />
      </div>
    </fieldset>
  );
}
