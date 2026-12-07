import { deleteDatasetPreset, fetchDatasetPreset, placeDatasetPreset, saveDatasetPresetAs } from './api';
import { datasetFormFromPreset, datasetWritePayload } from './datasetForm';
import { insertPath, movePath } from './datasetOrdering';
import type { DatasetLibraryGroup } from './types';

type BatchDatasetResult = { succeeded: string[]; failures: { path: string; error: string }[] };

async function runBatch(paths: string[], operation: (path: string) => Promise<unknown>) {
  const result: BatchDatasetResult = { succeeded: [], failures: [] };
  for (const path of paths) {
    try {
      await operation(path);
      result.succeeded.push(path);
    } catch (error) {
      result.failures.push({ path, error: error instanceof Error ? error.message : String(error) });
      break; // Subsequent placements depend on the last confirmed order.
    }
  }
  return result;
}

export function formatDatasetBatchFailure(label: string, result: BatchDatasetResult) {
  const first = result.failures[0];
  return first ? `已${label} ${result.succeeded.length} 项。处理 ${first.path} 时停止：${first.error}` : `已${label} ${result.succeeded.length} 项`;
}

export function moveDatasetPresetsToGroup(paths: string[], target: DatasetLibraryGroup) {
  let order = target.files.map(file => file.path);
  return runBatch(paths.filter(path => !order.includes(path)), async path => {
    const next = insertPath(order, path);
    await placeDatasetPreset(path, target.id, next);
    order = next;
  });
}

export function reorderDatasetPresetsInGroup(paths: string[], group: DatasetLibraryGroup, direction: 'up' | 'down') {
  let order = group.files.map(file => file.path);
  const selected = order.filter(path => paths.includes(path));
  if (direction === 'down') selected.reverse();
  return runBatch(selected, async path => {
    const next = movePath(order, path, order.indexOf(path) + (direction === 'up' ? -1 : 1));
    await placeDatasetPreset(path, group.id, next);
    order = next;
  });
}

export const deleteDatasetPresets = (paths: string[]) => runBatch(paths, deleteDatasetPreset);

export async function duplicateDatasetPresetFile(source: string, name: string) {
  const preset = await fetchDatasetPreset(source);
  return saveDatasetPresetAs(name, datasetWritePayload(datasetFormFromPreset(preset)));
}

export async function renameDatasetPresetFile(source: string, name: string) {
  const copy = await duplicateDatasetPresetFile(source, name);
  try { await deleteDatasetPreset(source); }
  catch (error) { throw new Error(`已创建 ${copy.file}，删除旧预设失败：${error instanceof Error ? error.message : String(error)}`); }
  return copy;
}
