import { apiRequest } from '../../api/client';

export type MaskPage = {
  ok: true;
  file: string;
  dataset_index: number;
  source: 'source';
  directory: string;
  directory_exists: boolean;
  images: Array<{ file: string; name: string; url: string; thumbnail_url: string; has_mask: boolean }>;
  count: number;
  total: number;
  limit: number;
  returned: number;
  has_more_before: boolean;
  message: string;
  mask_dir: string;
  mask_mode: string;
  config_revision: string;
  readonly: boolean;
  offset: number;
  next_offset: number;
  has_more_after: boolean;
};
export type MaskImage = {
  ok: true; revision: string; width: number; height: number;
  image_url: string; mask_url: string; has_mask: boolean; readonly: boolean;
  basis: 'training' | 'projected'; mask_dir: string; mask_file: string;
};
export function maskUrl(file: string, index: number, modelFamily: string, suffix = '', extra: Record<string, string> = {}) {
  return `/api/config/dataset-masks${suffix}?${new URLSearchParams({ file, dataset_index: String(index), model_family: modelFamily, ...extra })}`;
}
export function maskPageQueryKey(file: string, index: number, modelFamily: string, offset: number) {
  return ['dataset-masks', file, index, offset, modelFamily];
}
export function fetchMasks(file: string, index: number, modelFamily: string, offset: number, signal?: AbortSignal) {
  return apiRequest<MaskPage>(maskUrl(file, index, modelFamily, '', { offset: String(offset) }), { signal });
}
export function fetchMask(file: string, index: number, modelFamily: string, image: string, signal?: AbortSignal) {
  return apiRequest<MaskImage>(maskUrl(file, index, modelFamily, '/image', { image, binary: '1' }), { signal });
}
export function saveMask(file: string, index: number, modelFamily: string, image: string, revision: string, body: Blob) {
  return apiRequest<{ ok: true; revision: string }>(maskUrl(file, index, modelFamily, '/image', { image }), {
    method: 'PUT', headers: { 'Content-Type': 'image/png', 'If-Match': revision }, body,
  });
}
export function applyMasks(
  file: string,
  index: number,
  modelFamily: string,
  revision: string,
  indices: number[] = [index],
) {
  return apiRequest<{ ok: true; message: string }>(maskUrl(file, index, modelFamily, '/apply'), {
    method: 'POST', headers: { 'If-Match': revision },
    body: JSON.stringify({ indices }),
  });
}
