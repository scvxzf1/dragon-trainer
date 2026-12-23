import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { QueuePage } from "./QueuePage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("keeps the last queue snapshot readable after a failed refresh", async () => {
  const snapshot = {
    ok: true,
    revision: "revision-1",
    status: "running",
    paused: true,
    failure_policy: "continue",
    auto_retry: true,
    max_attempts: 3,
    retry_backoff_sec: 45,
    summary: { total: 4, queued: 1, running: 1, done: 1, canceled: 1 },
    items: [
      { id: "run-1", state: "running", variant: "lora", preset: "default" },
      { id: "queue-2", state: "queued", variant: "loha", preset: "default" },
      { id: "done-3", state: "done", variant: "lokr", preset: "default" },
      { id: "cancel-4", state: "canceled", variant: "vera", preset: "default" },
    ],
  };
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(
      new Response(JSON.stringify(snapshot), { status: 200 }),
    )
    .mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: false, error: "backend offline" }), {
        status: 200,
      }),
    );
  vi.stubGlobal("fetch", fetchMock);
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const view = render(
    <QueryClientProvider client={client}>
      <QueuePage />
    </QueryClientProvider>,
  );

  await screen.findByText("lora · default");
  fireEvent.click(screen.getByRole("button", { name: "刷新" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("backend offline");
  expect(screen.getByText(/保留上次数据/)).toBeInTheDocument();
  expect(screen.getByText("状态待确认")).toBeInTheDocument();
  expect(screen.getByText("lora · default")).toBeInTheDocument();
  expect(screen.getByText("loha · default")).toBeInTheDocument();
  expect(screen.getByLabelText("任务失败后")).toHaveValue("continue");
  expect(screen.getByLabelText(/自动重试可恢复异常/)).toBeChecked();
  expect(screen.getByLabelText("最大尝试次数")).toHaveValue(3);
  expect(screen.getByLabelText("重试等待（秒）")).toHaveValue(45);
  expect(screen.getByRole("button", { name: "继续队列" })).toBeDisabled();

  fireEvent.click(screen.getByRole("button", { name: /^完成\s*1$/ }));
  const worklist = screen
    .getByRole("heading", { name: "完成" })
    .closest("section")!;
  expect(within(worklist).getByText("lokr · default")).toBeInTheDocument();
  expect(
    within(worklist).queryByText("lora · default"),
  ).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: /^取消\s*1$/ }));
  const canceledWorklist = screen
    .getByRole("heading", { name: "已取消" })
    .closest("section")!;
  expect(within(canceledWorklist).getByText("vera · default")).toBeInTheDocument();
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
  view.unmount();
  client.clear();
});

it('opens bulk commands, counts hidden errors, and clears only after confirmation', async () => {
  const snapshot = {
    revision: 'queue-1', paused: true, summary: { total: 2, done: 1, error: 1 },
    items: [{ id: 'done', state: 'done' }, { id: 'failed', state: 'error' }],
  };
  const fetchMock = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify(snapshot)))
    .mockResolvedValueOnce(new Response(JSON.stringify({ ...snapshot, revision: 'queue-2',
      summary: { total: 1, done: 1 }, items: [snapshot.items[0]], message: '已清理 1 条异常记录' })));
  vi.stubGlobal('fetch', fetchMock);
  const confirm = vi.fn();
  vi.stubGlobal('confirm', confirm);
  const client = new QueryClient();
  const view = render(<QueryClientProvider client={client}><QueuePage /></QueryClientProvider>);
  const trigger = await screen.findByRole('button', { name: '批量操作' });
  fireEvent.click(screen.getByRole('button', { name: '继续队列' }));
  const resumeDialog = screen.getByRole('dialog', { name: '继续队列调度' });
  fireEvent.click(within(resumeDialog).getByRole('button', { name: '取消' }));
  expect(fetchMock).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: /^完成\s*1$/ }));
  fireEvent.click(trigger);
  expect(screen.getAllByRole('menuitem')).toHaveLength(4);
  expect(screen.getByRole('menuitem', { name: /取消全部等待\s*0/ })).toBeDisabled();
  expect(screen.getByRole('menuitem', { name: /清理已取消\s*0/ })).toBeDisabled();
  expect(screen.getByRole('menuitem', { name: /清理已完成\s*1/ })).toBeEnabled();
  const errors = () => screen.getByRole('menuitem', { name: /清理异常记录\s*1/ });
  fireEvent.keyDown(errors(), { key: 'Escape' });
  expect(trigger).toHaveFocus();
  fireEvent.click(trigger);
  fireEvent.pointerDown(document.body);
  expect(screen.queryByRole('menu')).toBeNull();
  fireEvent.click(trigger); fireEvent.click(errors());
  const dialog = () => screen.getByRole('dialog', { name: '清理异常记录' });
  expect(dialog()).toHaveTextContent('当前快照涉及 1 条队列记录（包含筛选隐藏项）');
  fireEvent.click(within(dialog()).getByRole('button', { name: '取消' }));
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(fetchMock).toHaveBeenCalledTimes(1);
  fireEvent.click(trigger); fireEvent.click(errors());
  fireEvent.click(within(dialog()).getByRole('button', { name: '确认清理' }));
  expect(confirm).not.toHaveBeenCalled();
  await screen.findByText('已清理 1 条异常记录');
  expect(fetchMock).toHaveBeenCalledWith('/api/training/queue/clear-error', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ expected_revision: 'queue-1' }),
  }));
  fireEvent.click(trigger);
  expect(screen.getByRole('menuitem', { name: /清理异常记录\s*0/ })).toBeDisabled();
  view.unmount(); client.clear();
});

function renderSnapshot(snapshot: object) {
  const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify(snapshot))));
  vi.stubGlobal('fetch', fetchMock);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(<QueryClientProvider client={client}><QueuePage /></QueryClientProvider>);
  return { fetchMock, dispose: () => { view.unmount(); client.clear(); } };
}

it('cancels a pending queue refresh before applying a confirmed pause', async () => {
  const snapshot = { revision: 'queue-1', paused: false, summary: {}, items: [] };
  const view = renderSnapshot(snapshot);
  const pause = await screen.findByRole('button', { name: '暂停队列' });
  await waitFor(() => expect(pause).toBeEnabled());
  let finishRead: (response: Response) => void;
  const staleRead = new Promise<Response>((resolve) => { finishRead = resolve; });
  view.fetchMock.mockReturnValueOnce(staleRead).mockResolvedValueOnce(
    new Response(JSON.stringify({ ...snapshot, revision: 'queue-2', paused: true })),
  );
  fireEvent.click(screen.getByRole('button', { name: '刷新' }));
  await waitFor(() => expect(view.fetchMock).toHaveBeenCalledTimes(2));
  const signal = view.fetchMock.mock.calls[1][1].signal as AbortSignal;
  fireEvent.click(pause);
  expect(await screen.findByRole('button', { name: '继续队列' })).toBeEnabled();
  expect(signal.aborted).toBe(true);
  finishRead!(new Response(JSON.stringify(snapshot)));
  await staleRead;
  expect(screen.getByText('队列已暂停')).toBeVisible();
  view.dispose();
});

it('lets users return to the active filter and recover from an empty filter', async () => {
  const view = renderSnapshot({
    revision: 'queue-filter', paused: true,
    summary: { total: 1, done: 1 },
    items: [{ id: 'finished', state: 'done', variant: 'lora', preset: 'finished' }],
  });
  const active = await screen.findByRole('button', { name: /^待处理\s*0$/ });
  expect(active).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByText('当前筛选下没有任务')).toBeInTheDocument();
  expect(screen.queryByRole('link', { name: '前往训练配置' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: '查看全部任务' }));
  expect(screen.getByRole('button', { name: /^全部\s*1$/ })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByText('lora · finished')).toBeInTheDocument();
  fireEvent.click(active);
  expect(active).toHaveAttribute('aria-pressed', 'true');
  expect(screen.queryByText('lora · finished')).toBeNull();
  expect(view.fetchMock).toHaveBeenCalledTimes(1);
  view.dispose();
});

it('guides an empty queue to training configuration without requiring a router', async () => {
  const view = renderSnapshot({ revision: 'queue-empty', paused: true, summary: { total: 0 }, items: [] });
  expect(await screen.findByText('当前没有排队的训练任务')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: '前往训练配置' })).toHaveAttribute('href', '/next/training');
  expect(screen.queryByRole('button', { name: '查看全部任务' })).toBeNull();
  view.dispose();
});

it('links retry fields to the switch and restores the local policy draft without a request', async () => {
  const view = renderSnapshot({
    revision: 'queue-policy', paused: true, failure_policy: 'pause', auto_retry: false,
    max_attempts: 3, retry_backoff_sec: 45, summary: { total: 0 }, items: [],
  });
  const retry = await screen.findByRole('checkbox');
  const attempts = screen.getByLabelText('最大尝试次数');
  const backoff = screen.getByLabelText('重试等待（秒）');
  const save = screen.getByRole('button', { name: '保存策略' });
  const restore = screen.getByRole('button', { name: '还原' });
  expect(attempts).toBeDisabled();
  expect(backoff).toBeDisabled();
  expect(restore).toBeDisabled();
  expect(save).toBeEnabled();
  expect(save).not.toHaveClass('primary-command');
  fireEvent.click(retry);
  expect(attempts).toBeEnabled();
  expect(backoff).toBeEnabled();
  fireEvent.change(attempts, { target: { value: '' } });
  fireEvent.change(backoff, { target: { value: '0.5' } });
  expect(attempts).toBeInvalid();
  expect(backoff).toBeValid();
  fireEvent.click(retry);
  expect(attempts).toHaveValue(3);
  expect(backoff).toHaveValue(0.5);
  fireEvent.click(retry);
  fireEvent.change(attempts, { target: { value: '5' } });
  fireEvent.change(backoff, { target: { value: '90' } });
  fireEvent.change(screen.getByLabelText('任务失败后'), { target: { value: 'continue' } });
  expect(screen.getByText('未保存')).toBeInTheDocument();
  expect(save).toHaveClass('primary-command');
  expect(restore).toBeEnabled();
  fireEvent.click(restore);
  expect(retry).not.toBeChecked();
  expect(attempts).toHaveValue(3);
  expect(backoff).toHaveValue(45);
  expect(screen.getByLabelText('任务失败后')).toHaveValue('pause');
  expect(attempts).toBeDisabled();
  expect(screen.getByText('已同步')).toBeInTheDocument();
  expect(restore).toBeDisabled();
  expect(save).not.toHaveClass('primary-command');
  expect(view.fetchMock).toHaveBeenCalledTimes(1);
  view.dispose();
});
