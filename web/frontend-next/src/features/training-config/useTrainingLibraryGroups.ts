import { useMemo } from "react";
import type { TrainingConfigFile, TrainingConfigGroup } from "../../api/trainingContext";

export const TRAINING_LIBRARY_GROUP_EXPANDED_KEY = "dragon-next:training-configs:group-expanded:v1";

export type LibraryTab = "mine" | "templates";

type GroupOptions = {
  files: TrainingConfigFile[];
  libraryGroups: TrainingConfigGroup[];
  selectedPath?: string;
  manualTab: LibraryTab | null;
  query: string;
};

export function readGroupExpandedMap(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem(TRAINING_LIBRARY_GROUP_EXPANDED_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const next: Record<string, boolean> = {};
    for (const [key, value] of Object.entries(parsed)) {
      if (typeof value === "boolean") next[key] = value;
    }
    return next;
  } catch {
    return {};
  }
}

export function writeGroupExpandedMap(map: Record<string, boolean>) {
  try {
    localStorage.setItem(TRAINING_LIBRARY_GROUP_EXPANDED_KEY, JSON.stringify(map));
  } catch {
    /* Storage may be unavailable. */
  }
}

export function isOfficialTemplateGroup(group: TrainingConfigGroup): boolean {
  return Boolean(
    group.locked ||
    group.readonly ||
    group.system ||
    group.id === "gui_methods" ||
    group.id === "methods",
  );
}

function groupFiles(files: TrainingConfigFile[]) {
  const grouped = new Map<string, TrainingConfigFile[]>();
  files.forEach((file) => {
    const group = file.methods_subdir || "配置";
    grouped.set(group, [...(grouped.get(group) || []), file]);
  });
  return [...grouped.entries()];
}

function useLibraryTabs(
  baseGroups: TrainingConfigGroup[],
  selectedPath: string | undefined,
  manualTab: LibraryTab | null,
) {
  const mineCount = useMemo(
    () => baseGroups.filter((group) => !isOfficialTemplateGroup(group)).reduce((sum, group) => sum + group.files.length, 0),
    [baseGroups],
  );
  const templateCount = useMemo(
    () => baseGroups.filter((group) => isOfficialTemplateGroup(group)).reduce((sum, group) => sum + group.files.length, 0),
    [baseGroups],
  );

  const selectedInTemplates = useMemo(
    () =>
      Boolean(
        selectedPath &&
        baseGroups.some(
          (group) =>
            isOfficialTemplateGroup(group) &&
            group.files.some((file) => file.path === selectedPath),
        ),
      ),
    [baseGroups, selectedPath],
  );

  const hasBothBuckets = mineCount > 0 && templateCount > 0;
  const activeTab: LibraryTab = !hasBothBuckets
    ? (mineCount > 0 ? "mine" : "templates")
    : (manualTab ?? (selectedInTemplates ? "templates" : "mine"));
  return { mineCount, templateCount, hasBothBuckets, activeTab };
}

export function useTrainingLibraryGroups({
  files, libraryGroups, selectedPath, manualTab, query,
}: GroupOptions) {
  const baseGroups = useMemo<TrainingConfigGroup[]>(
    () =>
      libraryGroups.length
        ? libraryGroups
        : groupFiles(files).map(([label, entries]) => ({
            id: label,
            label,
            files: entries,
            readonly: true,
          })),
    [files, libraryGroups],
  );

  const { mineCount, templateCount, hasBothBuckets, activeTab } = useLibraryTabs(baseGroups, selectedPath, manualTab);
  const searchText = query.trim().toLowerCase();

  const visibleGroups = useMemo(() => {
    const scoped = searchText
      ? baseGroups
      : baseGroups.filter((group) =>
          !hasBothBuckets
            ? true
            : activeTab === "templates"
              ? isOfficialTemplateGroup(group)
              : !isOfficialTemplateGroup(group),
        );
    return scoped
      .map((group) => ({
        ...group,
        files: group.files.filter((file) => {
          if (!searchText) return true;
          return (
            group.label.toLowerCase().includes(searchText) ||
            `${file.label || ""} ${file.filename || ""} ${file.path}`.toLowerCase().includes(searchText)
          );
        }),
      }))
      .filter(
        (group) =>
          !searchText ||
          group.files.length > 0 ||
          group.label.toLowerCase().includes(searchText),
      );
  }, [baseGroups, searchText, hasBothBuckets, activeTab]);

  const allFilePaths = useMemo(
    () => baseGroups.flatMap((group) => group.files.map((file) => file.path)),
    [baseGroups],
  );
  const visibleFilePaths = useMemo(
    () => visibleGroups.flatMap((group) => group.files.map((file) => file.path)),
    [visibleGroups],
  );

  return {
    baseGroups, mineCount, templateCount, hasBothBuckets, activeTab, searchText,
    visibleGroups, allFilePaths, visibleFilePaths,
  };
}

export function useDuplicateLabels(baseGroups: TrainingConfigGroup[]) {
  return useMemo(() => {
    const counts = new Map<string, number>();
    for (const group of baseGroups) {
      for (const file of group.files) {
        const label = file.label || file.filename || file.path.split("/").pop() || file.path;
        counts.set(label, (counts.get(label) || 0) + 1);
      }
    }
    return new Set(
      [...counts.entries()].filter(([, count]) => count > 1).map(([label]) => label),
    );
  }, [baseGroups]);
}
