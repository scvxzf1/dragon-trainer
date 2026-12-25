import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';

import type { TrainingContextController } from '../../app/useTrainingContext';
import { datasetKeys } from './api';
import { DatasetDiscardDialog } from './DatasetDiscardDialog';
import { DatasetPresetEditor } from './DatasetPresetEditor';
import { applyStageTemplate } from './stageSchedule';
import type { DatasetPresetResponse } from './types';
import { useDatasetPresetEditor } from './useDatasetPresetEditor';

const first = 'configs/datasets/first.toml';
const second = 'configs/datasets/second.toml';

function preset(file: string, revision: string): DatasetPresetResponse {
  return {
    ok: true, file, name: file, revision, content: revision, readonly: false,
    defaults: {}, summary: {}, datasets: [{ source_dir: `images/${revision}` }],
  };
}

function Editor({ paths }: { paths: string[] }) {
  const editor = useDatasetPresetEditor(paths.map(path => ({ path })));
  return <>
    <button onClick={() => editor.selectFile(second)}>切到第二个文件</button>
    <DatasetPresetEditor editor={editor} exporting={false} trainingContext={{} as TrainingContextController}
      onEnsureMergedConfig={vi.fn()} onExport={vi.fn()} onOpenWorkbench={vi.fn()} />
    {editor.discardDialog && <DatasetDiscardDialog {...editor.discardDialog} />}
  </>;
}

function renderEditor(paths = [first, second], data = preset(first, 'v1'), failRead = false) {
  const writes: Array<{ revision: string; stage_schedule: Array<{ subset_index: number }> }> = [];
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), window.location.origin);
    if (url.pathname.endsWith('/dataset-presets/read')) {
      if (failRead) return Response.json({ error: '读取失败' }, { status: 500 });
      return Response.json(url.searchParams.get('file') === first ? data : preset(second, 'other'));
    }
    if (init?.method === 'PUT') {
      writes.push(JSON.parse(String(init.body)));
      return Response.json({ error: '版本冲突' }, { status: 409 });
    }
    return Response.json({ ok: true, count: 0 });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
  const router = createMemoryRouter([{ path: '/', element: <Editor paths={paths} /> }]);
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return {
    writes,
    setReadFailure(value: boolean) { failRead = value; },
    async refresh(revision: string) {
      data = preset(first, revision);
      await act(async () => { await client.refetchQueries({ queryKey: datasetKeys.preset(first) }); });
    },
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('refreshes clean data, pins dirty edits to their original revision and clears 409 on file switch', async () => {
  const user = userEvent.setup();
  const { refresh, writes } = renderEditor();
  await screen.findByDisplayValue('images/v1');
  await refresh('v2');
  fireEvent.change(await screen.findByDisplayValue('images/v2'), { target: { value: 'images/local' } });
  await refresh('v3');
  expect(await screen.findByText(/远端预设已变化/)).toBeInTheDocument();
  expect(screen.getByLabelText('原始图片目录')).toHaveValue('images/local');
  await user.click(screen.getByRole('button', { name: '保存' }));
  await screen.findByText(/版本冲突/);
  expect(writes[0].revision).toBe('v2');
  await user.click(screen.getByText('切到第二个文件'));
  await user.click(screen.getByText('放弃修改并继续'));
  fireEvent.change(await screen.findByDisplayValue('images/other'), { target: { value: 'images/other-edit' } });
  expect(screen.queryByText(/版本冲突|远端预设已变化/)).toBeNull();
  expect(screen.getByRole('button', { name: '保存' })).toBeEnabled();
});

it('retains the draft if a confirmed reload fails and accepts a successful reload', async () => {
  const user = userEvent.setup();
  const { refresh, setReadFailure } = renderEditor();
  fireEvent.change(await screen.findByDisplayValue('images/v1'), { target: { value: 'images/local' } });
  await refresh('v2');
  setReadFailure(true);
  await user.click(screen.getByText('重新读取'));
  await user.click(screen.getByText('放弃修改并继续'));
  await screen.findByText(/刷新预设失败/);
  expect(screen.getByLabelText('原始图片目录')).toHaveValue('images/local');
  setReadFailure(false);
  await user.click(screen.getByText('重新读取'));
  await user.click(screen.getByText('放弃修改并继续'));
  await screen.findByDisplayValue('images/v2');
  expect(screen.queryByText(/远端预设已变化/)).toBeNull();
});

it('shows the empty library and allows a new preset', async () => {
  renderEditor([]);
  expect(await screen.findByText('暂无可用的数据集预设')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: '新建预设' })).toBeEnabled();
});

it('offers retry on initial detail failure', async () => {
  const { setReadFailure } = renderEditor([first], preset(first, 'v1'), true);
  await screen.findByText('无法读取数据集详情');
  setReadFailure(false);
  await userEvent.click(screen.getByText('重试'));
  await screen.findByDisplayValue('images/v1');
});

it('protects disabled schedules, blocks referenced deletion and shifts later bindings on save', async () => {
  const data = preset(first, 'v1');
  data.datasets = ['one', 'two', 'three'].map(source_dir => ({ source_dir }));
  data.stage_schedule_enabled = false;
  data.stage_schedule = applyStageTemplate(3, 3).map((stage, i) => ({ ...stage, subset_index: i ? 2 : 0 }));
  const { writes } = renderEditor([first], data);
  await screen.findByDisplayValue('one');
  fireEvent.click(screen.getAllByText('删除子集')[2]);
  expect(screen.getByRole('alert')).toHaveTextContent(/无法删除子集 3.*阶段2、阶段3/);
  expect(screen.getAllByText('删除子集')).toHaveLength(3);
  fireEvent.click(screen.getByLabelText('下移子集 1'));
  fireEvent.click(screen.getAllByText('删除子集')[0]);
  expect(screen.getAllByText('删除子集')).toHaveLength(2);
  expect(screen.queryByDisplayValue('two')).toBeNull();
  fireEvent.click(screen.getByText('保存'));
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0].stage_schedule.map(stage => stage.subset_index)).toEqual([0, 1, 1]);
});
