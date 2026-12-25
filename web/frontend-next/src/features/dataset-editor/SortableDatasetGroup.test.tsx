import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { SortableDatasetGroup } from './SortableDatasetGroup';

vi.mock('./DatasetCover', () => ({ DatasetCover: () => null }));

afterEach(cleanup);

it('shares path and destination lookups across rows and reuses them when selection changes', () => {
  const files = Array.from({ length: 20 }, (_, i) => ({ path: `item-${i}.toml` }));
  const group = { id: 'source', label: '来源', kind: 'dataset', movable: true, files };
  const target = { ...group, id: 'other', label: '目标', files: [{ path: 'existing.toml' }] };
  const groups = [group, target];
  const paths = vi.spyOn(files, 'map');
  const targets = vi.spyOn(groups, 'filter');
  const client = new QueryClient();
  const onPlacePreset = vi.fn();
  function view(selectedFile: string) {
    return <QueryClientProvider client={client}>
      <SortableDatasetGroup group={group} groups={groups} selectedFile={selectedFile}
        searchActive={false} detailedManagement ordering={false} sortableGroupIndex={0}
        sortableGroupCount={2} presetDragging={false} collapsed={false} temporaryExpanded={false}
        collapseDisabled={false} onToggle={vi.fn()} dropTarget={null} onSelect={vi.fn()}
        onGroupAction={vi.fn()} onPlaceGroup={vi.fn()} onPlacePreset={onPlacePreset} />
    </QueryClientProvider>;
  }
  const { rerender } = render(view(files[0].path));
  expect(paths.mock.calls.length).toBeLessThan(files.length);
  expect(targets).toHaveBeenCalledTimes(1);
  paths.mockClear();
  rerender(view(files[1].path));
  expect(paths).not.toHaveBeenCalled();
  expect(targets).toHaveBeenCalledTimes(1);
  fireEvent.change(screen.getByLabelText('移动 item-1.toml 到分组'), { target: { value: target.id } });
  expect(onPlacePreset).toHaveBeenCalledWith(files[1].path, target.id, ['existing.toml', files[1].path]);
});
