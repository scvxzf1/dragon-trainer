import { syncShortcutsFromSettings } from "../../app/shortcuts";
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { forwardRef } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { MaskPage } from './api';
import { MaskEditorPage } from './MaskEditorPage';

let mockDirty = false;

vi.mock('./useMaskImage', () => ({
  prefetchMaskImage: vi.fn(),
  evictMaskImageCache: vi.fn(),
  useMaskImage: (_file: string, _index: number, _modelFamily: string, image: string) => ({
    engine: image ? ({ canUndo: false, canRedo: false, dirty: mockDirty } as unknown) : null,
    meta: image
      ? {
          ok: true,
          revision: 'rev-1',
          width: 1024,
          height: 1024,
          image_url: `/img/${image}`,
          mask_url: `/mask/${image}`,
          has_mask: false,
          readonly: false,
          basis: 'training',
          mask_dir: 'post_image_dataset/masks',
          mask_file: `post_image_dataset/masks/${image}`,
        }
      : null,
    error: '',
    loading: false,
    saving: false,
    notice: '',
    save: vi.fn(),
    changed: vi.fn(),
    reload: vi.fn(),
    dirty: mockDirty,
  }),
}));

vi.mock('./MaskViewport', () => ({
  MaskViewport: forwardRef(function MockMaskViewport() {
    return <canvas aria-label="蒙版编辑画布" />;
  }),
}));

function buildMaskPage(total: number, offset: number): MaskPage {
  const count = Math.max(0, Math.min(48, total - offset));
  const images = Array.from({ length: count }, (_, idx) => {
    const n = offset + idx + 1;
    return {
      file: `images/img-${n}.png`,
      name: `img-${n}.png`,
      url: `/img/${n}.png`,
      thumbnail_url: `/thumb/${n}.png`,
      has_mask: n % 2 === 0,
    };
  });
  return {
    ok: true,
    file: 'configs/datasets/colorize.toml',
    dataset_index: 0,
    source: 'source',
    directory: 'image_dataset/colorize',
    directory_exists: true,
    images,
    count: images.length,
    total,
    limit: 48,
    returned: images.length,
    has_more_before: offset > 0,
    has_more_after: offset + images.length < total,
    next_offset: offset + images.length,
    offset,
    message: '',
    mask_dir: 'post_image_dataset/masks',
    mask_mode: 'external',
    config_revision: 'cfg-1',
    readonly: false,
  };
}

function renderMaskEditor(total = 3) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost');
      if (url.pathname === '/api/config/dataset-presets/read') {
        return new Response(
          JSON.stringify({
            ok: true,
            file: 'configs/datasets/colorize.toml',
            name: 'colorize',
            readonly: false,
            datasets: [{ source_dir: 'image_dataset/colorize' }],
          }),
          { status: 200 },
        );
      }
      if (url.pathname === '/api/config/dataset-masks') {
        const offset = Number(url.searchParams.get('offset') || 0);
        return new Response(JSON.stringify(buildMaskPage(total, offset)), { status: 200 });
      }
      throw new Error(`Unexpected request: ${url}`);
    }),
  );

  const router = createMemoryRouter(
    [
      {
        path: '/datasets/workspace/masks',
        element: <MaskEditorPage embedded />,
      },
    ],
    {
      initialEntries: ['/datasets/workspace/masks?dataset=configs%2Fdatasets%2Fcolorize.toml&subset=0&model_family=anima'],
    },
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

describe('MaskEditorPage arrow-key image switching', () => {
  afterEach(() => {
    syncShortcutsFromSettings({});
    mockDirty = false;
    cleanup();
    vi.unstubAllGlobals();
  });

  it('switches images with ArrowRight, ArrowDown, ArrowLeft, and ArrowUp unless a form control is focused', async () => {
    renderMaskEditor(3);

    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-1.png'));
    expect(document.querySelector('.mask-counter')).toHaveTextContent('1 / 3');

    fireEvent.keyDown(window, { key: 'ArrowRight' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-2.png'));
    expect(document.querySelector('.mask-counter')).toHaveTextContent('2 / 3');

    fireEvent.keyDown(window, { key: 'ArrowDown' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-3.png'));
    expect(document.querySelector('.mask-counter')).toHaveTextContent('3 / 3');

    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-2.png'));

    fireEvent.keyDown(window, { key: 'ArrowUp' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-1.png'));

    const slider = screen.getByRole('slider', { name: '笔刷大小' });
    slider.focus();
    fireEvent.keyDown(slider, { key: 'ArrowRight', bubbles: true });
    expect(document.querySelector('.mask-filename')).toHaveTextContent('img-1.png');
  });

  it('uses the saved image and tool bindings', async () => {
    syncShortcutsFromSettings({ 'mask_editor.next_image': 'D', 'mask_editor.tool_brush': 'P' });
    renderMaskEditor(3);
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-1.png'));
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    expect(document.querySelector('.mask-filename')).toHaveTextContent('img-1.png');
    fireEvent.keyDown(window, { key: 'd' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-2.png'));
    fireEvent.click(screen.getByRole('button', { name: '平移' }));
    fireEvent.keyDown(window, { key: 'p' });
    expect(screen.getByRole('button', { name: '画笔（涂色忽略）' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('steps across 48-image pagination boundaries and guards dirty masks', async () => {
    const user = userEvent.setup();
    renderMaskEditor(50);

    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-1.png'));
    await user.click(screen.getByRole('button', { name: /img-48\.png/ }));
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-48.png'));

    fireEvent.keyDown(window, { key: 'ArrowRight' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-49.png'));
    expect(document.querySelector('.mask-counter')).toHaveTextContent('49 / 50');

    fireEvent.keyDown(window, { key: 'ArrowUp' });
    await waitFor(() => expect(document.querySelector('.mask-filename')).toHaveTextContent('img-48.png'));
    expect(document.querySelector('.mask-counter')).toHaveTextContent('48 / 50');

    mockDirty = true;
    await user.click(screen.getByRole('button', { name: '画笔（涂色忽略）' }));
    fireEvent.keyDown(window, { key: 'ArrowDown' });
    expect(await screen.findByRole('dialog', { name: '放弃未保存修改？' })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '继续编辑' }));
    expect(document.querySelector('.mask-filename')).toHaveTextContent('img-48.png');
  });
});
