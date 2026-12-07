import { useEffect, useRef, useState } from 'react';
import { fetchMask, saveMask, type MaskImage } from './api';
import { loadBitmap, MaskCanvas } from './maskCanvas';

type DecodedMaskEntry = {
  meta: MaskImage;
  original: HTMLImageElement;
  mask: HTMLImageElement | null;
};

const MAX_DECODED_CACHE = 24;
const decodedCache = new Map<string, DecodedMaskEntry>();
const inflightLoads = new Map<string, Promise<DecodedMaskEntry>>();

function makeCacheKey(configRevision: string, file: string, index: number, modelFamily: string, image: string) {
  return `${configRevision}\0${file}\0${index}\0${modelFamily}\0${image}`;
}

function getCachedEntry(key: string): DecodedMaskEntry | undefined {
  const hit = decodedCache.get(key);
  if (!hit) return undefined;
  decodedCache.delete(key);
  decodedCache.set(key, hit);
  return hit;
}

function putCachedEntry(key: string, entry: DecodedMaskEntry) {
  decodedCache.delete(key);
  decodedCache.set(key, entry);
  // Bound decoded RGBA memory as well as item count for large training images.
  const pixels = (item: DecodedMaskEntry) => item.meta.width * item.meta.height * (item.mask ? 2 : 1);
  let totalPixels = [...decodedCache.values()].reduce((sum, item) => sum + pixels(item), 0);
  while (decodedCache.size > MAX_DECODED_CACHE || totalPixels > 32 * 1024 * 1024) {
    const oldest = decodedCache.keys().next().value;
    if (oldest === undefined) break;
    totalPixels -= pixels(decodedCache.get(oldest)!);
    decodedCache.delete(oldest);
  }
}

export function evictMaskImageCache(file: string, index: number, modelFamily: string, image?: string) {
  const suffix = image !== undefined ? `\0${file}\0${index}\0${modelFamily}\0${image}` : `\0${file}\0${index}\0${modelFamily}\0`;
  for (const key of queued.keys()) {
    if (image !== undefined ? key.endsWith(suffix) : key.includes(suffix)) queued.delete(key);
  }
  for (const key of [...decodedCache.keys()]) {
    if (image !== undefined ? key.endsWith(suffix) : key.includes(suffix)) {
      decodedCache.delete(key);
    }
  }
  for (const key of [...inflightLoads.keys()]) {
    if (image !== undefined ? key.endsWith(suffix) : key.includes(suffix)) {
      inflightLoads.delete(key);
    }
  }
}

async function fetchAndDecodeMask(file: string, index: number, modelFamily: string, image: string, signal?: AbortSignal, priority: 'high' | 'low' = 'high'): Promise<DecodedMaskEntry> {
  const result = await fetchMask(file, index, modelFamily, image, signal);
  const [original, mask] = await Promise.all([
    loadBitmap(result.image_url, priority),
    result.mask_url ? loadBitmap(result.mask_url, priority) : Promise.resolve(null),
  ]);
  return { meta: result, original, mask };
}

const queued = new Map<string, () => Promise<DecodedMaskEntry>>();
let warming = 0;

function drainQueue() {
  while (warming < 2 && queued.size) {
    const [key, load] = queued.entries().next().value!;
    queued.delete(key);
    warming++;
    const task = load().then(entry => {
      if (inflightLoads.get(key) === task) putCachedEntry(key, entry);
      return entry;
    }).finally(() => {
      if (inflightLoads.get(key) === task) inflightLoads.delete(key);
      warming--;
      drainQueue();
    });
    inflightLoads.set(key, task);
    void task.catch(() => undefined);
  }
}

export function prefetchMaskImage(file: string, index: number, modelFamily: string, image: string, configRevision: string) {
  if (!file || !modelFamily || !image || !configRevision) return;
  const key = makeCacheKey(configRevision, file, index, modelFamily, image);
  if (decodedCache.has(key) || inflightLoads.has(key)) return;
  queued.set(key, () => fetchAndDecodeMask(file, index, modelFamily, image, undefined, 'low'));
  // Prioritize recent navigation intent over stale speculative work.
  if (queued.size > 3) queued.delete(queued.keys().next().value!);
  drainQueue();
}

export function useMaskImage(
  file: string,
  index: number,
  modelFamily: string,
  image: string,
  onSaved: () => void,
  configRevision = '',
) {
  const [engine, setEngine] = useState<MaskCanvas | null>(null);
  const [meta, setMeta] = useState<MaskImage | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  const [, changed] = useState(0);
  const pending = useRef(false);
  const loadedScopeRef = useRef('');
  const lastReloadRef = useRef(0);

  useEffect(() => {
    const scope = `${file}\0${index}\0${modelFamily}\0${configRevision}`;
    const reloadTriggered = lastReloadRef.current !== reload;
    lastReloadRef.current = reload;

    setError('');
    setNotice('');

    if (!image || !modelFamily) {
      loadedScopeRef.current = scope;
      setEngine(null);
      setMeta(null);
      setLoading(false);
      return;
    }

    const sameScope = Boolean(configRevision) && loadedScopeRef.current === scope && !reloadTriggered;
    const key = configRevision ? makeCacheKey(configRevision, file, index, modelFamily, image) : '';
    const cached = key && !reloadTriggered ? getCachedEntry(key) : undefined;
    if (cached) {
      loadedScopeRef.current = scope;
      setEngine(new MaskCanvas(cached.original, cached.mask));
      setMeta(cached.meta);
      setLoading(false);
      return;
    }

    if (!sameScope) {
      setEngine(null);
      setMeta(null);
    }
    setLoading(true);

    let cancelled = false;
    const controller = new AbortController();
    queued.delete(key);
    const sharedPromise = key && !reloadTriggered ? inflightLoads.get(key) : undefined;

    void (async () => {
      try {
        const entry = sharedPromise
          ? await sharedPromise
          : await fetchAndDecodeMask(file, index, modelFamily, image, controller.signal);
        if (cancelled || controller.signal.aborted) return;
        if (key) putCachedEntry(key, entry);
        loadedScopeRef.current = scope;
        setEngine(new MaskCanvas(entry.original, entry.mask));
        setMeta(entry.meta);
      } catch (reason) {
        if (!cancelled && !controller.signal.aborted) {
          setEngine(null);
          setMeta(null);
          setError(reason instanceof Error ? reason.message : String(reason));
        }
      } finally {
        if (!cancelled && !controller.signal.aborted) setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [configRevision, file, image, index, modelFamily, reload]);

  async function save() {
    if (loading || !modelFamily || !engine || !meta || pending.current || meta.readonly) return;
    pending.current = true;
    setSaving(true);
    setError('');
    setNotice('');
    const version = engine.version;
    const snapshot = engine.snapshot();
    try {
      const result = await saveMask(file, index, modelFamily, image, meta.revision, await engine.toBlob());
      engine.markSaved(version, snapshot);
      evictMaskImageCache(file, index, modelFamily, image);
      setMeta({ ...meta, revision: result.revision, has_mask: true });
      setNotice('蒙版已保存');
      onSaved();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      pending.current = false;
      setSaving(false);
    }
  }

  return {
    engine,
    meta,
    error,
    loading,
    saving,
    notice,
    save,
    changed: () => {
      changed((value) => value + 1);
      setNotice('');
    },
    reload: () => {
      evictMaskImageCache(file, index, modelFamily, image);
      setReload((value) => value + 1);
    },
    dirty: engine?.dirty ?? false,
  };
}
