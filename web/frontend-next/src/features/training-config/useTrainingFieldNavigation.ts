import { useEffect, useMemo, useState } from "react";
import { filterTrainingFields } from "./fieldCatalog";
import { groupStageFields } from "./stageGroups";
import type { useTrainingEditorView } from "./useTrainingEditorView";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";

export function useTrainingFieldFocus() {
  const [request, setRequest] = useState<{ key: string } | null>(null);
  useEffect(() => {
    if (!request) return;
    let target: HTMLElement | null = null;
    let timer: number | undefined;
    const frame = requestAnimationFrame(() => {
      target = document.getElementById(`training-field-${request.key}`);
      if (!target) return;
      target.scrollIntoView?.({ block: "center" });
      const control = target.querySelector<HTMLElement>("input:enabled, select:enabled, textarea:enabled, [role=switch]:enabled");
      (control ?? target).focus({ preventScroll: true });
      target.dataset.locatePulse = "true";
      timer = window.setTimeout(() => target?.removeAttribute("data-locate-pulse"), 1500);
    });
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(timer);
      target?.removeAttribute("data-locate-pulse");
    };
  }, [request]);
  return (key: string) => setRequest({ key });
}

function preflightField(key: string) {
  if (/^(source_image_dir(?:_.*)?|dataset_\d+_.*|dataset_bucket.*|datasets|training_images|captions)$/.test(key)) {
    return "dataset_config";
  }
  if (key === "preview_text_cache") return "use_text_cache";
  if (key === "sample_schedule") return "sample_every_n_steps";
  return key;
}

export function useTrainingFieldNavigation(
  state: ReturnType<typeof useTrainingWorkspace>,
  editor: ReturnType<typeof useTrainingEditorView>,
) {
  const [expandedGroups, setExpandedGroups] = useState<Record<string, Record<string, boolean>>>({});
  const [drawerOpen, setDrawerOpen] = useState<Record<string, boolean>>({});
  const focusField = useTrainingFieldFocus();
  const { fields, draft, baseline, selectedFile } = state;
  const available = useMemo(() => filterTrainingFields(
    fields, draft, baseline, "", "all", selectedFile?.method || "lora",
  ), [fields, draft, baseline, selectedFile?.method]);

  function locate(key: string, filter: string, search: string) {
    const field = available.find((item) => item.key === key);
    if (!field) return;
    if (editor.view === "memory") editor.changeView("groups");
    state.setFieldSearch(search);
    state.setFieldView(filter);
    state.setActiveStage(field.group);
    const group = groupStageFields(field.group, [field])[0];
    if (group) {
      const scope = `${field.group}\0${search}\0${filter}`;
      setExpandedGroups((prev) => ({ ...prev, [scope]: { ...prev[scope], [group.id]: true } }));
      if (!search && filter === "applicable") {
        setDrawerOpen((prev) => ({ ...prev, [`${field.group}:${group.id}`]: true }));
      }
    }
    focusField(key);
  }

  const fieldLinks = new Map(available.map(({ key }) => [key, () => {
    const visible = state.visibleFields.some((field) => field.key === key);
    locate(key, visible ? state.fieldView : "all", visible ? state.fieldSearch : "");
  }]));
  const preflightLinks = new Map<string, () => void>();
  for (const check of state.preflight.data?.checks ?? []) {
    const target = preflightField(check.key);
    if (!fieldLinks.has(target)) continue;
    preflightLinks.set(check.key, () => locate(target, target === "dataset_config" ? "applicable" : "all", target));
  }
  return {
    preflightLinks,
    groupProps: {
      expandedGroups, onExpandedGroupsChange: setExpandedGroups,
      drawerOpen, onDrawerOpenChange: setDrawerOpen, fieldLinks,
    },
  };
}
