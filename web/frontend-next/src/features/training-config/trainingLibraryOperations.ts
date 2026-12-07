import { apiRequest } from "../../api/client";
import type { TrainingConfigFile, TrainingConfigGroup } from "../../api/trainingContext";

type BatchOperationResult = {
  succeeded: string[];
  failures: { path: string; error: string }[];
};

const postJson = (path: string, body?: unknown, method = "POST") =>
  apiRequest<{ file?: string; message?: string }>(path, {
    method,
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });

export function isFileEditable(
  file: TrainingConfigFile,
  group?: TrainingConfigGroup,
): boolean {
  return !(file.locked || file.readonly || group?.locked || group?.readonly);
}

export function isGroupLocked(group?: TrainingConfigGroup): boolean {
  return Boolean(group?.locked || group?.readonly || group?.system);
}

export function fileDisplayLabel(file: TrainingConfigFile): string {
  return file.label || file.filename || file.path.split("/").pop() || file.path;
}

export async function renameTrainingConfigFile(
  source: string,
  newName: string,
): Promise<{ file?: string }> {
  const target =
    source.slice(0, source.lastIndexOf("/") + 1) +
    newName.replace(/\.toml$/i, "") +
    ".toml";
  return postJson("/api/config/raw/rename", { source, target });
}

export async function createTrainingGroup(label: string) {
  return apiRequest<{ group?: { id?: string }; message?: string }>(
    "/api/config/file-groups",
    {
      method: "POST",
      body: JSON.stringify({ label, kind: "training" }),
    },
  );
}

export async function renameTrainingGroup(groupId: string, label: string) {
  return postJson(
    `/api/config/file-groups/${encodeURIComponent(groupId)}`,
    { label },
    "PATCH",
  );
}

export async function deleteTrainingGroup(groupId: string) {
  return postJson(
    `/api/config/file-groups/${encodeURIComponent(groupId)}`,
    undefined,
    "DELETE",
  );
}

export async function reorderTrainingGroup(
  groupId: string,
  direction: "up" | "down",
) {
  return postJson("/api/config/file-groups/reorder-group", {
    group: groupId,
    direction,
  });
}

export async function moveTrainingFilesToGroup(
  paths: string[],
  targetGroupId: string,
): Promise<BatchOperationResult> {
  const succeeded: string[] = [];
  const failures: { path: string; error: string }[] = [];
  for (const path of paths) {
    try {
      await postJson("/api/config/file-groups/move-file", {
        file: path,
        group: targetGroupId,
      });
      succeeded.push(path);
    } catch (error) {
      failures.push({
        path,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }
  return { succeeded, failures };
}

export async function reorderTrainingFilesInGroup(
  paths: string[],
  group: TrainingConfigGroup,
  direction: "up" | "down",
): Promise<BatchOperationResult> {
  const indexMap = new Map(group.files.map((item, idx) => [item.path, idx]));
  const ordered = [...paths].sort((a, b) => {
    const ai = indexMap.get(a) ?? 0;
    const bi = indexMap.get(b) ?? 0;
    return direction === "up" ? ai - bi : bi - ai;
  });
  const succeeded: string[] = [];
  const failures: { path: string; error: string }[] = [];
  for (const path of ordered) {
    try {
      await postJson("/api/config/file-groups/reorder-file", {
        file: path,
        group: group.id,
        direction,
      });
      succeeded.push(path);
    } catch (error) {
      failures.push({
        path,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }
  return { succeeded, failures };
}

export async function deleteTrainingConfigFiles(
  paths: string[],
): Promise<BatchOperationResult> {
  const succeeded: string[] = [];
  const failures: { path: string; error: string }[] = [];
  for (const path of paths) {
    try {
      await apiRequest(
        `/api/config/raw?${new URLSearchParams({ file: path }).toString()}`,
        { method: "DELETE" },
      );
      succeeded.push(path);
    } catch (error) {
      failures.push({
        path,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }
  return { succeeded, failures };
}

export function formatBatchFailureMessage(
  actionLabel: string,
  result: BatchOperationResult,
): string {
  const first = result.failures[0];
  if (!first) return "";
  const firstName = first.path.split("/").pop() || first.path;
  const prefix = result.succeeded.length
    ? `已${actionLabel} ${result.succeeded.length} 项，`
    : "";
  const suffix =
    result.failures.length > 1
      ? `（另有 ${result.failures.length - 1} 项失败）`
      : "";
  return `${prefix}${firstName} 失败：${first.error}${suffix}`;
}
