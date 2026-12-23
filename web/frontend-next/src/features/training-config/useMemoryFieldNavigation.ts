import { useEffect, useMemo, useState } from "react";
import { filterTrainingFields } from "./fieldCatalog";
import { isMemoryField, memoryGroups, type MemoryGroupSpec, type MemoryPipelineNode } from "./memoryOptimization";
import type { TrainingFieldSpec } from "./trainingForm";
import { useTrainingFieldFocus } from "./useTrainingFieldNavigation";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";

export type MemoryJumpRequest = { groupId: string; seq: number };

function useGroupExpansion(filter: string) {
  const [groups, setGroups] = useState<Record<string, boolean>>({});
  const [filteredGroups, setFilteredGroups] = useState({ filter, values: {} as Record<string, boolean> });
  const matchingGroups = filteredGroups.filter === filter ? filteredGroups.values : {};
  const expandedGroups = filter ? matchingGroups : groups;

  function setGroupOpen(id: string, open: boolean, scope = filter) {
    if (scope) {
      setFilteredGroups((prev) => ({
        filter: scope,
        values: { ...(prev.filter === scope ? prev.values : {}), [id]: open },
      }));
    } else {
      setGroups((prev) => ({ ...prev, [id]: open }));
    }
  }

  return { expandedGroups, setGroupOpen };
}

export function useMemoryFieldNavigation(
  state: ReturnType<typeof useTrainingWorkspace>,
  fields: TrainingFieldSpec[],
  jumpRequest?: MemoryJumpRequest | null,
) {
  const { draft, baseline, fieldSearch, fieldView, selectedFile } = state;
  const method = selectedFile?.method || "lora";
  const [drawerOpen, setDrawerOpen] = useState<Record<string, boolean>>({});
  const [activeGroupId, setActiveGroupId] = useState<string | null>("compute");
  const focusField = useTrainingFieldFocus();
  const hasSearch = Boolean(fieldSearch.trim());
  const filtered = hasSearch || fieldView === "changed";
  const flattenAll = hasSearch || fieldView !== "applicable";
  const filter = filtered ? fieldView + ":" + fieldSearch : "";
  const { expandedGroups, setGroupOpen } = useGroupExpansion(filter);

  const groupByFieldKey = useMemo(() => {
    const available = filterTrainingFields(state.fields.filter(isMemoryField), draft, baseline, "", "all", method);
    const map = new Map<string, MemoryGroupSpec>();
    for (const group of memoryGroups(available)) {
      for (const field of group.fields) map.set(field.key, group);
    }
    return map;
  }, [state.fields, draft, baseline, method]);

  const locateField = (key: string) => {
    const group = groupByFieldKey.get(key);
    if (!group) return;
    const clearFilter = !fields.some((field) => field.key === key);
    const scope = clearFilter ? "" : filter;
    if (clearFilter) {
      state.setFieldSearch("");
      state.setFieldView("all");
    }
    setActiveGroupId(group.id);
    if (group.tier === "extended") setGroupOpen("extended", true, scope);
    setGroupOpen(group.id, true, scope);
    setDrawerOpen((prev) => ({ ...prev, [group.id]: true }));
    focusField(key);
  };

  const fieldLinks = new Map<string, () => void>();
  for (const key of groupByFieldKey.keys()) fieldLinks.set(key, () => locateField(key));

  function jumpToGroup(groupId: string) {
    setActiveGroupId(groupId);
    setGroupOpen(groupId, true);
    return requestAnimationFrame(() => {
      document.getElementById(`memory-${groupId}`)?.scrollIntoView({ block: "start", behavior: "smooth" });
    });
  }

  useEffect(() => {
    if (!jumpRequest) return;
    const frame = jumpToGroup(jumpRequest.groupId);
    return () => cancelAnimationFrame(frame);
  }, [jumpRequest]);

  function handleSelectNode(node: MemoryPipelineNode) {
    const locate = fieldLinks.get(node.key);
    if (locate) locate();
    else jumpToGroup(node.groupId);
  }

  function toggleGroup(id: string, open: boolean) {
    if (id !== "extended") setActiveGroupId(id);
    setGroupOpen(id, !open);
  }

  function toggleDrawer(id: string) {
    setDrawerOpen((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  return {
    flattenAll, groupByFieldKey, fieldLinks, handleSelectNode, activeGroupId,
    isGroupOpen: (id: string, defaultOpen = false) => expandedGroups[id] ?? (filtered || defaultOpen),
    toggleGroup, drawerOpen, toggleDrawer,
  };
}
