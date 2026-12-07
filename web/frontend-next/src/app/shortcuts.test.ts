import { expect, it } from 'vitest';
import { findShortcutConflicts, matchesShortcutEvent, normalizeShortcutOverrides, recordShortcutFromEvent, resetShortcutItem, resetShortcutPage } from './shortcuts';

it('records platform modifiers and matches only the exact chord', () => {
  const event = new KeyboardEvent('keydown', { key: 'z', metaKey: true, shiftKey: true });
  expect(recordShortcutFromEvent(event)).toBe('Mod+Shift+Z');
  expect(matchesShortcutEvent(event, 'Mod+Shift+Z, Mod+Y')).toBe(true);
  expect(matchesShortcutEvent(event, 'Mod+Z')).toBe(false);
  expect(matchesShortcutEvent(event, '')).toBe(false);
});
it('resets overrides at the selected scope and identifies overlapping bindings', () => {
  const bindings = normalizeShortcutOverrides({ 'mask_editor.tool_brush': 'E', 'monitor.sample_next_page': '', 'history.clear_selection': 'Escape' });
  expect(bindings).not.toHaveProperty('history.clear_selection');
  expect(findShortcutConflicts(bindings)['mask_editor.tool_brush']).toEqual(['切换橡皮擦']);
  expect(findShortcutConflicts({})).toEqual({});
  expect(resetShortcutItem(bindings, 'monitor.sample_next_page')).toEqual({ 'mask_editor.tool_brush': 'E' });
  expect(resetShortcutPage(bindings, 'mask_editor')).toEqual({ 'monitor.sample_next_page': '' });
});
