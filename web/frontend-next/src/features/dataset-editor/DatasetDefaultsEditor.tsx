import { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import { useWatch, type Control, type UseFormReturn } from 'react-hook-form';

import {
  pickSubsetSettings,
  syncDefaultsToFollowingSubsets,
} from './datasetAdvancedRules';
import type { DatasetFormValues, DatasetSettingsValues } from './datasetForm';
import { DatasetSettingsFields } from './DatasetSettingsFields';

const DEFAULTS_OPEN_STORAGE_KEY = 'dragon-next.dataset-defaults-open';

function readDefaultsOpenPreference(): boolean {
  try {
    return window.localStorage.getItem(DEFAULTS_OPEN_STORAGE_KEY) !== 'false';
  } catch {
    return true;
  }
}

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
  syncAllSubsets = false,
}: {
  form: UseFormReturn<DatasetFormValues>;
  disabled: boolean;
  syncAllSubsets?: boolean;
}) {
  const [open, setOpen] = useState<boolean>(readDefaultsOpenPreference);
  const prevDefaultsRef = useRef<DatasetSettingsValues>(pickSubsetSettings(form.getValues('defaults')));
  const syncAllRef = useRef(syncAllSubsets);
  syncAllRef.current = syncAllSubsets;

  useEffect(() => {
    prevDefaultsRef.current = pickSubsetSettings(form.getValues('defaults'));
    const subscription = form.watch((values, info) => {
      if (!values.defaults) return;
      const next = pickSubsetSettings(values.defaults as DatasetSettingsValues);
      if (info.name && info.name.startsWith('defaults.') && info.type === 'change') {
        prevDefaultsRef.current = syncDefaultsToFollowingSubsets(form, prevDefaultsRef.current, next, syncAllRef.current);
      } else if (!info.type) {
        prevDefaultsRef.current = next;
      }
    });
    return () => subscription.unsubscribe();
  }, [form]);

  function toggleOpen() {
    setOpen((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(DEFAULTS_OPEN_STORAGE_KEY, String(next));
      } catch {
        /* optional preference */
      }
      return next;
    });
  }

  return (
    <fieldset className="dataset-default-fields" data-guide="dataset-defaults" data-collapsed={!open || undefined}>
      <legend className="sr-only">默认训练参数</legend>
      <div className="dataset-defaults-header">
        <button
          type="button"
          className="dataset-defaults-toggle"
          aria-expanded={open}
          onClick={toggleOpen}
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
