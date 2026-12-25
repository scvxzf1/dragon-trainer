import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { maskPageQueryKey } from './api';
import { MaskEditorPage } from './MaskEditorPage';
import { evictMaskImageCache } from './useMaskImage';

const file = 'configs/datasets/paint.toml';
const family = 'moss_image';
const state = { returnTo: '/datasets?origin=library' };

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
  const reads: string[] = [];
  const writes: string[] = [];
  let revision = 'v1';
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), window.location.origin);
    if (url.pathname.endsWith('/dataset-presets/read')) {
      return Response.json({ ok: true, file, name: 'paint', datasets: [{ source_dir: 'one' }, { source_dir: 'two' }] });
    }
    if (url.pathname.endsWith('/dataset-masks')) {
      const names = revision === 'v1' ? ['a.png', 'b.png'] : ['b.png', 'a.png'];
      return Response.json({
        ok: true, total: 2, offset: 0, config_revision: revision,
        images: names.map(name => ({ name, file: name, url: `/images/${name}` })),
      });
    }
    const image = url.searchParams.get('image')!;
    if (init?.method === 'PUT') {
      writes.push(image);
      return Response.json({ ok: true, revision: 'saved' });
    }
    reads.push(image);
    return Response.json({
      ok: true, revision, has_mask: false, width: 1, height: 1, basis: 'training', image_url: `/images/${image}`,
    });
  }));
  vi.stubGlobal('Image', class {
    naturalWidth = 1;
    naturalHeight = 1;
    async decode() {}
  });
  const context = Object.fromEntries(['setTransform', 'clearRect', 'scale', 'translate', 'beginPath', 'moveTo',
    'lineTo', 'arc', 'stroke', 'fill', 'fillRect', 'drawImage', 'putImageData'].map(name => [name, vi.fn()]));
  // A fresh white mask is initialized by MaskCanvas. The stroke paints the single pixel black.
  context.getImageData = vi.fn(() => ({ data: new Uint8ClampedArray([0, 0, 0, 255]) }));
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(callback => callback(new Blob()));
  const search = new URLSearchParams({ dataset: file, subset: '0', model_family: family, source: 'training' });
  const router = createMemoryRouter([
    { path: '/masks', element: <MaskEditorPage /> },
    { path: '/datasets', element: <div>数据集</div> },
  ], { initialEntries: [{ pathname: '/masks', search: `?${search}`, state }] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return {
    router, reads, writes,
    async refresh() {
      revision = 'v2';
      await act(async () => { await client.refetchQueries({ queryKey: maskPageQueryKey(file, 0, family, 0) }); });
    },
  };
}

afterEach(() => {
  cleanup();
  evictMaskImageCache(file, 0, family);
  evictMaskImageCache(file, 1, family);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it.each(['during', 'after'])('retains the active image when the config and first image change %s a stroke', async when => {
  const { refresh, reads, writes } = renderPage();
  const canvas = await screen.findByLabelText('蒙版编辑画布');
  canvas.setPointerCapture = vi.fn();
  canvas.hasPointerCapture = vi.fn(() => false);
  fireEvent.pointerDown(canvas, { pointerId: 1, button: 0, clientX: 1, clientY: 1 });
  expect(screen.getByText('绘制中')).toBeInTheDocument();
  for (const label of ['下一张图片', '蒙版子集', '保存', '重新加载蒙版', '应用到子集']) {
    expect(screen.getByLabelText(label)).toBeDisabled();
  }
  expect(screen.getByRole('button', { name: 'b.png' })).toBeDisabled();
  fireEvent.keyDown(window, { key: 'ArrowRight' });
  fireEvent.keyDown(window, { key: 's', ctrlKey: true });
  if (when === 'after') fireEvent.pointerUp(canvas, { pointerId: 1 });
  await refresh();
  await screen.findByText(/数据集配置已变化/);
  if (when === 'during') fireEvent.pointerUp(canvas, { pointerId: 1 });
  expect(screen.getByText('未保存')).toBeInTheDocument();
  expect(screen.getByLabelText('蒙版编辑画布')).toBe(canvas);
  expect(screen.getByRole('button', { name: 'a.png' })).toHaveAttribute('aria-current', 'true');
  expect(screen.getByLabelText('保存')).toBeDisabled();
  expect(writes).toEqual([]);
  expect(reads.filter(image => image === 'a.png')).toHaveLength(1);
  fireEvent.click(screen.getByLabelText('重新加载蒙版'));
  fireEvent.click(await screen.findByText('继续编辑'));
  expect(screen.getByLabelText('蒙版编辑画布')).toBe(canvas);
  fireEvent.click(screen.getByLabelText('重新加载蒙版'));
  fireEvent.click(await screen.findByText('放弃修改并继续'));
  await waitFor(() => expect(reads.filter(image => image === 'a.png')).toHaveLength(2));
  await screen.findByLabelText('蒙版编辑画布');
  expect(screen.queryByText(/数据集配置已变化/)).toBeNull();
  expect(screen.getByLabelText('保存')).toBeEnabled();
});

it('allows saving after the stroke ends, then refreshes clean masks on a new configuration', async () => {
  const { refresh, reads, writes } = renderPage();
  const canvas = await screen.findByLabelText('蒙版编辑画布');
  canvas.setPointerCapture = vi.fn();
  canvas.hasPointerCapture = vi.fn(() => false);
  fireEvent.pointerDown(canvas, { pointerId: 2, button: 0 });
  fireEvent.lostPointerCapture(canvas, { pointerId: 2 });
  fireEvent.click(screen.getByLabelText('保存'));
  await screen.findByText('蒙版已保存');
  expect(writes).toEqual(['a.png']);
  await refresh();
  await waitFor(() => expect(reads.filter(image => image === 'a.png')).toHaveLength(2));
  await screen.findByLabelText('蒙版编辑画布');
  expect(screen.queryByText(/数据集配置已变化/)).toBeNull();
});

it('preserves the model family and return context on subset change and standalone return', async () => {
  const { router } = renderPage();
  await screen.findByLabelText('蒙版编辑画布');
  fireEvent.change(screen.getByLabelText('蒙版子集'), { target: { value: '1' } });
  await waitFor(() => expect(router.state.location.search).toContain('subset=1'));
  expect(router.state.location.state).toEqual(state);
  fireEvent.click(screen.getByLabelText('返回数据集'));
  await waitFor(() => expect(router.state.location.pathname).toBe('/datasets'));
  expect(router.state.location.search).toContain('model_family=moss_image');
  expect(router.state.location.search).toContain('source=training');
  expect(router.state.location.state).toEqual(state);
});
