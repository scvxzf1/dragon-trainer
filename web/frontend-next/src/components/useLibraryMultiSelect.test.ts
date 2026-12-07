import { act, cleanup, fireEvent, renderHook } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { MouseEvent } from 'react';
import { computeVisibleRange, useLibraryMultiSelect } from './useLibraryMultiSelect';

afterEach(cleanup);
const paths = ['a', 'b', 'c', 'd', 'e', 'f'];
const props = { allFilePaths: paths, visibleFilePaths: paths, selectedPath: 'b', menuOpen: false, onSelect: vi.fn() };
const event = (keys: Partial<MouseEvent<HTMLButtonElement>>) => ({ preventDefault: vi.fn(), ...keys }) as MouseEvent<HTMLButtonElement>;
it('uses filtered display order and keeps the existing toggle-only Shift behavior', () => {
  expect(computeVisibleRange(['d','e','a'], 'a', 'd')).toEqual(['d','e','a']);
  expect(computeVisibleRange(['e','a'], 'b', 'a')).toEqual(['a']);
  const { result } = renderHook(() => useLibraryMultiSelect(props));
  act(() => result.current.handleItemClick('f', event({ shiftKey: true })));
  expect(result.current.multiSelectedPaths).toEqual(['b','f']);
});
it('uses one anchor for preview, forward/backward replacement and additive ranges', () => {
  const { result } = renderHook(() => useLibraryMultiSelect({ ...props, selectionMode: 'point-and-range' }));
  act(() => result.current.toggleCheckbox('c'));
  expect(result.current.multiSelectedPaths).toEqual(['c']);
  act(() => { result.current.setHoveredPath('e'); fireEvent.keyDown(window, { key: 'Shift', shiftKey: true }); });
  expect([...result.current.hoveredRangeSet]).toEqual(['c','d','e']);
  act(() => result.current.handleItemClick('e', event({ shiftKey: true })));
  expect(result.current.multiSelectedPaths).toEqual(['c','d','e']);
  act(() => result.current.handleItemClick('b', event({ shiftKey: true })));
  expect(result.current.multiSelectedPaths).toEqual(['b','c']);
  act(() => result.current.handleItemClick('f', event({ metaKey: true })));
  act(() => result.current.handleItemClick('e', event({ metaKey: true, shiftKey: true })));
  expect(result.current.resolveContextTargets('b')).toEqual(['b','c','e','f']);
  act(() => result.current.invertVisible());
  expect(result.current.multiSelectedPaths).toEqual(['a','d']);
  act(() => result.current.selectAllVisible());
  expect(result.current.multiSelectedPaths).toEqual(paths);
  act(() => fireEvent.keyDown(window, { key: 'Escape' }));
  expect(result.current.multiSelectedPaths).toEqual([]);
});
