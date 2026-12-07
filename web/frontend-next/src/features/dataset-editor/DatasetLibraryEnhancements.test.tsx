import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { jsonResponse, renderInApp } from '../../test/renderInApp';
import { DatasetWorkspace } from './DatasetWorkspace';
import { DATASET_LIBRARY_SIDE_SIZE_KEY } from './DatasetWorkspace';

const files = ['a', 'b', 'c', 'd'].map(name => ({ path: `configs/datasets/${name}.toml`, label: `${name}.toml` }));
function show() {
  const group = { kind: 'dataset', movable: true, deletable: true, renamable: true };
  const groups = [{ ...group, id: 'one', label: '甲组', files: files.slice(0, 3) }, { ...group, id: 'two', label: '乙组', files: files.slice(3) }];
  const writes: { url: string; body: Record<string, unknown> }[] = [];
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), 'http://localhost');
    if (init?.method && init.method !== 'GET') {
      writes.push({ url: url.pathname, body: JSON.parse(String(init.body || '{}')) });
      return jsonResponse({ ok: true, file: 'configs/datasets/new.toml' });
    }
    if (url.pathname.endsWith('/dataset-presets')) return jsonResponse({ ok: true, groups, presets: files });
    if (url.pathname.endsWith('/read')) return jsonResponse({ ok: true, file: url.searchParams.get('file'), datasets: [], defaults: {}, summary: {}, content: '', readonly: false });
    if (url.pathname.endsWith('/file-groups')) return jsonResponse([]);
    if (url.pathname.endsWith('/presets')) return jsonResponse(['default']);
    return jsonResponse({ ok: true, image: null });
  }));
  const view = renderInApp(<DatasetWorkspace />);
  return { writes, ...view };
}
const row = (name: string) => screen.findByRole('button', { name: new RegExp(`${name}\\.toml`) });
afterEach(() => { cleanup(); localStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

it('resizes by pointer and keyboard, persists and resets the sidebar', async () => {
  const view = show();
  const bar = await screen.findByRole('separator', { name: '调整预设库宽度' });
  vi.spyOn(bar.parentElement!, 'getBoundingClientRect').mockReturnValue(new DOMRect(50, 0, 1000, 700));
  bar.setPointerCapture = vi.fn();
  bar.hasPointerCapture = () => true;
  fireEvent.pointerDown(bar, { button: 0, pointerId: 1, clientX: 340 });
  fireEvent.pointerMove(bar, { pointerId: 1, clientX: 370 });
  fireEvent.pointerUp(bar);
  expect(localStorage.getItem(DATASET_LIBRARY_SIDE_SIZE_KEY)).toBe('32');
  fireEvent.keyDown(bar, { key: 'ArrowRight', shiftKey: true });
  expect(localStorage.getItem(DATASET_LIBRARY_SIDE_SIZE_KEY)).toBe('37');
  view.unmount(); show();
  const restored = await screen.findByRole('separator');
  expect(restored).toHaveAttribute('aria-valuenow', '37');
  fireEvent.keyDown(restored, { key: 'End' });
  fireEvent.keyDown(restored, { key: 'ArrowRight' });
  expect(restored).toHaveAttribute('aria-valuenow', '48');
  fireEvent.doubleClick(restored);
  expect(localStorage.getItem(DATASET_LIBRARY_SIDE_SIZE_KEY)).toBeNull();
});

it('toggles disjoint presets and appends them to the full destination order', async () => {
  const { writes } = show();
  const a = await row('a'); const b = await row('b'); const c = await row('c');
  await waitFor(() => expect(a).toHaveAttribute('data-selected', 'true'));
  fireEvent.click(c, { shiftKey: true });
  fireEvent.click(b, { shiftKey: true }); fireEvent.click(b, { shiftKey: true });
  expect(b).toHaveAttribute('aria-pressed', 'false');
  expect(a).toHaveAttribute('data-selected', 'true');
  expect(screen.getByText('已选 2 项')).toBeVisible();
  expect(fireEvent.contextMenu(c)).toBe(false);
  fireEvent.click(screen.getByRole('menuitem', { name: /移动到分组/ }));
  fireEvent.click(screen.getByRole('menuitem', { name: '乙组' }));
  await waitFor(() => expect(writes.map(w => w.body.order)).toEqual([
    [files[3].path, files[0].path], [files[3].path, files[0].path, files[2].path],
  ]));
  await waitFor(() => expect(screen.queryByText('已选 2 项')).toBeNull());
  fireEvent.click(c, { shiftKey: true }); fireEvent.click(b);
  expect(screen.queryByText('已选 2 项')).toBeNull();
});

it('renames the targeted preset and requires confirmation for deletion', async () => {
  const { writes } = show();
  const c = await row('c'); fireEvent.contextMenu(c);
  fireEvent.click(screen.getByRole('menuitem', { name: '重命名…' }));
  fireEvent.change(screen.getByLabelText('预设名称'), { target: { value: 'new' } });
  fireEvent.click(screen.getByRole('button', { name: '确认' }));
  await waitFor(() => expect(writes.map(w => w.url)).toEqual(['/api/config/dataset-presets/save-as', '/api/config/dataset-presets']));
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
  fireEvent.contextMenu(c); fireEvent.click(screen.getByRole('menuitem', { name: '删除预设…' }));
  const dialog = screen.getByRole('dialog');
  expect(dialog).toHaveTextContent(files[2].path);
  expect(writes).toHaveLength(2);
  fireEvent.click(within(dialog).getByRole('button', { name: '确认删除' }));
  await waitFor(() => expect(writes).toHaveLength(3));
});

it('routes group management to the clicked group and guards ordering boundaries', async () => {
  const { writes } = show();
  const heading = await screen.findByRole('heading', { name: '乙组' });
  fireEvent.contextMenu(heading);
  expect(screen.getByRole('menuitem', { name: '下移分组' })).toBeDisabled();
  fireEvent.click(screen.getByRole('menuitem', { name: '重命名分组…' }));
  let dialog = screen.getByRole('dialog');
  expect(within(dialog).getByRole('textbox')).toHaveValue('乙组');
  fireEvent.click(within(dialog).getByRole('button', { name: '取消' }));
  fireEvent.contextMenu(heading); fireEvent.click(screen.getByRole('menuitem', { name: '删除分组…' }));
  dialog = screen.getByRole('alertdialog'); expect(dialog).toHaveTextContent('乙组');
  fireEvent.click(within(dialog).getByRole('button', { name: '取消' }));
  fireEvent.contextMenu(heading); fireEvent.click(screen.getByRole('menuitem', { name: '上移分组' }));
  await waitFor(() => expect(writes[0]?.body).toEqual({ target: 'group', group: 'two', scope: 'dataset', index: 0 }));
});
