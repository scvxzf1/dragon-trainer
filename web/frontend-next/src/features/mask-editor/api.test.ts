import { describe, expect, it } from 'vitest';

import { maskPageQueryKey, maskUrl } from './api';

describe('mask page query key', () => {
  it('changes when the model family changes so the cached page cannot leak', () => {
    expect(maskPageQueryKey('configs/a.toml', 0, 'anima', 0)).not.toEqual(
      maskPageQueryKey('configs/a.toml', 0, 'qwen_image_2_1', 0),
    );
  });

  it('carries the model family on every mask endpoint', () => {
    expect(maskUrl('configs/a.toml', 0, 'anima')).toContain('model_family=anima');
    expect(maskUrl('configs/a.toml', 0, 'anima', '/image', { image: 'photo.png' }))
      .toContain('model_family=anima');
    expect(maskUrl('configs/a.toml', 0, 'qwen_image_2_1', '/apply'))
      .toContain('model_family=qwen_image_2_1');
  });
});
