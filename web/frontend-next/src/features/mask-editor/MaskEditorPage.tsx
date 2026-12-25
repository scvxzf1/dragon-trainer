import { formatShortcutText, usePageShortcuts } from "../../app/shortcuts";
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Images,
  RefreshCw,
  Save,
  SlidersHorizontal,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link, useLocation, useSearchParams } from 'react-router-dom';
import { CommandDialog } from '../../components/CommandDialog';
import { datasetKeys, datasetPresetQuery } from '../dataset-editor/api';
import { DatasetDiscardDialog } from '../dataset-editor/DatasetDiscardDialog';
import { useDatasetDiscardGuard } from '../dataset-editor/useDatasetDiscardGuard';
import { applyMasks, fetchMasks, maskPageQueryKey } from './api';
import { MaskImageList } from './MaskImageList';
import { IconCommand, MaskTools } from './MaskTools';
import { MaskViewport, type ViewportHandle } from './MaskViewport';
import type { Tool, View } from './maskCanvas';
import { prefetchMaskImage, useMaskImage } from './useMaskImage';
import './MaskEditor.css';

function defaultDesktopImagesOpen() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return true;
  return !window.matchMedia('(max-width: 900px)').matches;
}

export function MaskEditorPage({ embedded = false }: { embedded?: boolean }) {
  const [params, setParams] = useSearchParams();
  const location = useLocation();
  const file = params.get('dataset') || '';
  const modelFamily = params.get('model_family') || '';
  const urlIndex = Math.max(0, Number(params.get('subset')) || 0);
  const [index, setIndex] = useState(urlIndex);
  const pendingUrlIndex = useRef<number | null>(null);
  const pendingEdgeSelect = useRef<'first' | 'last' | null>(null);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState('');
  const [drawing, setDrawing] = useState(false);
  const [tool, setTool] = useState<Tool>('brush');
  const [view, setView] = useState<View>('overlay');
  const [size, setSize] = useState(48);
  const [opacity, setOpacity] = useState(0.35);
  const [zoom, setZoom] = useState(1);
  const [showImages, setShowImages] = useState(defaultDesktopImagesOpen);
  const [showTools, setShowTools] = useState(false);
  const [applyDialog, setApplyDialog] = useState(false);
  const [applyTargets, setApplyTargets] = useState<number[]>([index]);
  const viewport = useRef<ViewportHandle>(null);
  const client = useQueryClient();
  const preset = useQuery({ ...datasetPresetQuery(file), enabled: Boolean(file) });
  const page = useQuery({
    queryKey: maskPageQueryKey(file, index, modelFamily, offset),
    queryFn: ({ signal }) => fetchMasks(file, index, modelFamily, offset, signal),
    enabled: Boolean(file && modelFamily),
    retry: false,
  });
  const images = page.data?.images ?? [];
  const configRevision = page.data?.config_revision ?? '';
  const imageFile = selected || images[0]?.file || '';
  const editor = useMaskImage(
    file,
    index,
    modelFamily,
    imageFile,
    () => {
      void page.refetch();
    },
    configRevision,
    drawing,
  );

  // The implicit first image can change when the server refreshes the list.
  useEffect(() => {
    if (!selected && imageFile && !editor.loading && (drawing || editor.dirty || editor.saving)) {
      setSelected(imageFile);
    }
  }, [drawing, editor.dirty, editor.loading, editor.saving, imageFile, selected]);

  useEffect(() => {
    if (drawing || editor.saving) return;
    if (pendingUrlIndex.current !== null) {
      if (editor.dirty || editor.loading || index !== pendingUrlIndex.current) return;
      const frame = requestAnimationFrame(() => {
        pendingUrlIndex.current = null;
        setParams((current) => {
          const next = new URLSearchParams(current);
          next.set('subset', String(index));
          return next;
        }, { replace: true, state: location.state });
      });
      return () => cancelAnimationFrame(frame);
    }
    if (index !== urlIndex) {
      pendingEdgeSelect.current = null;
      setIndex(urlIndex);
      setOffset(0);
      setSelected('');
    }
  }, [drawing, editor.dirty, editor.loading, editor.saving, index, location.state, setParams, urlIndex]);

  useEffect(() => {
    if (drawing || editor.dirty || editor.saving || !page.data || page.isFetching || pendingEdgeSelect.current === null) return;
    if (page.data.offset !== offset) return;
    const edge = pendingEdgeSelect.current;
    pendingEdgeSelect.current = null;
    if (edge === 'last') {
      setSelected(page.data.images.at(-1)?.file || '');
    }
  }, [drawing, editor.dirty, editor.saving, offset, page.data, page.isFetching]);

  const apply = useMutation({
    mutationFn: () => applyMasks(file, index, modelFamily, page.data!.config_revision, applyTargets),
    onSuccess: async () => {
      setApplyDialog(false);
      await client.invalidateQueries({ queryKey: datasetKeys.all });
      await page.refetch();
      editor.reload();
    },
  });
  const busy = drawing || editor.saving || apply.isPending;
  const guard = useDatasetDiscardGuard(editor.dirty || drawing, busy);
  const canvasDisabled = editor.saving || apply.isPending || editor.loading || !editor.engine
    || Boolean(page.data?.readonly || editor.meta?.readonly);
  const disabled = drawing || canvasDisabled;
  const canApply = !busy && !editor.dirty && !editor.configChanged && page.data && !page.data.readonly;

  async function switchTo(action: () => void, label: string) {
    if (await guard.confirmDiscard(label)) {
      apply.reset();
      action();
    }
  }

  const currentIdx = images.findIndex((item) => item.file === imageFile);
  const pageOffset = page.data?.offset ?? 0;
  const totalImages = page.data?.total ?? 0;
  const globalPosition = currentIdx >= 0 ? pageOffset + currentIdx + 1 : 0;
  const canStepPrev = !busy && !page.isFetching && (currentIdx > 0 || pageOffset > 0);
  const canStepNext =
    !busy &&
    !page.isFetching &&
    ((currentIdx >= 0 && currentIdx < images.length - 1) || Boolean(page.data?.has_more_after));

  const lastStepDir = useRef<1 | -1>(1);
  const ready = Boolean(editor.engine) && !editor.loading && !editor.configChanged;
  useEffect(() => {
    if (!ready || currentIdx < 0 || !configRevision || !page.data) return;
    let cancelled = false;
    const currentPage = page.data;
    const direction = lastStepDir.current;
    function warm() {
      for (const step of [direction, 2 * direction, -direction]) {
        const item = currentPage.images[currentIdx + step];
        if (item) prefetchMaskImage(file, index, modelFamily, item.file, configRevision);
      }
      if (currentIdx >= currentPage.images.length - 3 && currentPage.has_more_after) {
        const next = currentPage.next_offset;
        void client.fetchQuery({ queryKey: maskPageQueryKey(file, index, modelFamily, next), staleTime: 30_000,
          queryFn: ({ signal }) => fetchMasks(file, index, modelFamily, next, signal),
        }).then(page => {
          if (!cancelled && page.config_revision === configRevision) {
            for (const item of page.images.slice(0, 2)) prefetchMaskImage(file, index, modelFamily, item.file, configRevision);
          }
        }).catch(() => undefined);
      }
    }
    const timer = window.setTimeout(warm, 80);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [ready, currentIdx, configRevision, page.data, client, file, index, modelFamily]);

  function stepImage(delta: -1 | 1) {
    if (busy || page.isFetching || !images.length) return;
    const baseIdx = currentIdx >= 0 ? currentIdx : 0;
    const targetIdx = baseIdx + delta;
    if (targetIdx >= 0 && targetIdx < images.length) {
      const nextFile = images[targetIdx].file;
      if (nextFile && nextFile !== imageFile) {
        void switchTo(() => {
          setSelected(nextFile);
          lastStepDir.current = delta;
        }, '切换图片');
      }
      return;
    }
    if (delta > 0 && page.data?.has_more_after) {
      void switchTo(() => {
        pendingEdgeSelect.current = 'first';
        setOffset(page.data!.next_offset);
        setSelected('');
      }, '切换图片');
    } else if (delta < 0 && pageOffset > 0) {
      void switchTo(() => {
        pendingEdgeSelect.current = 'last';
        setOffset(Math.max(0, pageOffset - 48));
        setSelected('');
      }, '切换图片');
    }
  }

  const canSave = !disabled && !editor.configChanged && (editor.dirty || !editor.meta?.has_mask);
  const bindings = usePageShortcuts({
    'mask_editor.prev_image': canStepPrev && (() => stepImage(-1)),
    'mask_editor.next_image': canStepNext && (() => stepImage(1)),
    'mask_editor.tool_brush': !disabled && (() => setTool('brush')),
    'mask_editor.tool_eraser': !disabled && (() => setTool('eraser')),
    'mask_editor.tool_pan': () => setTool('pan'),
    'mask_editor.brush_smaller': !disabled && (() => setSize(value => Math.max(1, value - 1))),
    'mask_editor.brush_larger': !disabled && (() => setSize(value => Math.min(512, value + 1))),
    'mask_editor.undo': !disabled && !!editor.engine?.canUndo && (() => { editor.engine!.undo(); editor.changed(); }),
    'mask_editor.redo': !disabled && !!editor.engine?.canRedo && (() => { editor.engine!.redo(); editor.changed(); }),
    'mask_editor.save': canSave && (() => void editor.save()),
    'mask_editor.fit_canvas': () => viewport.current?.fit(),
  });
  const prevKeys = formatShortcutText(bindings['mask_editor.prev_image']);
  const nextKeys = formatShortcutText(bindings['mask_editor.next_image']);

  const name = images.find((image) => image.file === imageFile)?.name || imageFile;

  return (
    <main className="mask-editor" data-embedded={embedded || undefined} data-images-open={showImages} data-tools-open={showTools}>
      <header className="mask-toolbar" data-guide="mask-toolbar">
        <div className="mask-toolbar-left">
          {!embedded && (
            <Link className="mask-back" to={`/datasets?${params}`} state={location.state} title="返回数据集" aria-label="返回数据集">
              <ArrowLeft size={18} />
            </Link>
          )}
          <div className="mask-heading">
            <h1>蒙版编辑</h1>
            {!embedded && <span title={file}>{preset.data?.name || file || '未选择数据集'}</span>}
          </div>
          <IconCommand
            icon={Images}
            label="展开或收起图片列表"
            active={showImages}
            className="icon-button mask-list-toggle"
            onClick={() => setShowImages((value) => !value)}
          />
          <label className="mask-subset-label">
            <span>子集</span>
            <select
              aria-label="蒙版子集"
              value={index}
              disabled={busy}
              onChange={(event) => {
                const value = Number(event.target.value);
                void switchTo(() => {
                  pendingUrlIndex.current = value;
                  pendingEdgeSelect.current = null;
                  setIndex(value);
                  setOffset(0);
                  setSelected('');
                }, '切换子集');
              }}
            >
              {preset.data?.datasets.map((row, i) => (
                <option key={i} value={i}>
                  {i + 1}. {row.source_dir}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="mask-image-stepper" role="group" aria-label="图片快速切换">
          <button
            type="button"
            className="icon-button mask-step-btn"
            aria-label="上一张图片"
            title={`上一张图片（${prevKeys}）`}
            disabled={!canStepPrev}
            onClick={() => stepImage(-1)}
          >
            <ChevronLeft size={16} />
          </button>
          <div className="mask-current-meta">
            <span className="mask-filename" title={name}>{name}</span>
            {totalImages > 0 && (
              <span className="mask-counter">
                {globalPosition} / {totalImages}
              </span>
            )}
          </div>
          <button
            type="button"
            className="icon-button mask-step-btn"
            aria-label="下一张图片"
            title={`下一张图片（${nextKeys}）`}
            disabled={!canStepNext}
            onClick={() => stepImage(1)}
          >
            <ChevronRight size={16} />
          </button>
          {editor.meta && (
            <span className="mask-dimensions">
              {editor.meta.width} × {editor.meta.height} · {editor.meta.basis === 'training' ? '训练图' : '预处理预览'}
            </span>
          )}
        </div>

        <div className="mask-toolbar-actions">
          <span className="mask-save-state" data-dirty={editor.dirty || undefined} role="status">
            {drawing ? '绘制中' : editor.saving ? '保存中' : editor.dirty ? '未保存' : editor.notice || (editor.meta?.has_mask ? '已保存' : '尚无蒙版')}
          </span>
          <IconCommand icon={RefreshCw} label="重新加载蒙版" disabled={busy || !imageFile} onClick={() => void switchTo(editor.reload, '重新加载')} />
          <IconCommand
            icon={SlidersHorizontal}
            label="展开或收起蒙版工具"
            active={showTools}
            className="icon-button mask-tools-toggle"
            onClick={() => setShowTools((value) => !value)}
          />
          <button
            className="primary-command mask-save-btn"
            aria-label="保存"
            title={`保存蒙版（${formatShortcutText(bindings['mask_editor.save'])}）`}
            disabled={!canSave}
            onClick={() => void editor.save()}
          >
            <Save size={15} />
            <span>{editor.saving ? '保存中' : !editor.dirty && editor.meta?.has_mask ? '已保存' : '保存'}</span>
          </button>
          <button
            className="mask-apply"
            aria-label="应用到子集"
            title="应用到子集"
            disabled={!canApply}
            onClick={() => {
              setApplyTargets([index]);
              apply.reset();
              setApplyDialog(true);
            }}
          >
            <Check size={15} />
            <span>应用到子集</span>
          </button>
        </div>
      </header>

      {(page.error || preset.error || editor.error || apply.error) && (
        <div className="mask-error" role="alert">
          {editor.error || apply.error?.message || page.error?.message || preset.error?.message}
          <button
            disabled={busy}
            onClick={() => void switchTo(() => {
              void page.refetch();
              void preset.refetch();
              editor.reload();
            }, '重新加载')}
          >
            重试加载
          </button>
        </div>
      )}
      {editor.configChanged && (
        <p className="mask-error" role="alert">数据集配置已变化，已保留当前画布并暂停保存。请核对后重新加载蒙版，重新加载会丢弃未保存的修改。</p>
      )}
      {page.data?.readonly && <p className="mask-error" role="status">此数据集已锁定或只读</p>}

      <div className="mask-workspace" data-guide="mask-workspace">
        {page.data && showImages && (
          <MaskImageList
            page={page.data}
            selected={imageFile}
            disabled={busy}
            onSelect={(value) => {
              if (value !== imageFile) {
                const nextIdx = images.findIndex((item) => item.file === value);
                void switchTo(() => {
                  setSelected(value);
                  lastStepDir.current = nextIdx >= currentIdx ? 1 : -1;
                }, '切换图片');
              }
            }}
            onPage={(value) => void switchTo(() => {
              pendingEdgeSelect.current = null;
              setOffset(value);
              setSelected('');
            }, '翻页')}
          />
        )}
        <section className="mask-canvas-area" aria-label="编辑区域" aria-busy={editor.loading}>
          {editor.engine && editor.loading ? (
            <span className="mask-switching-badge" aria-hidden="true">切换中…</span>
          ) : null}
          {editor.engine ? (
            <MaskViewport
              ref={viewport}
              engine={editor.engine}
              tool={tool}
              size={size}
              view={view}
              opacity={opacity}
              disabled={canvasDisabled}
              onDrawingChange={setDrawing}
              onChange={editor.changed}
              onZoom={setZoom}
            />
          ) : (
            <div className="mask-empty" role="status">
              {editor.loading || page.isFetching ? '正在加载图片' : !file ? '未选择数据集' : !modelFamily ? '缺少模型族（model_family），请从训练配置的工作台进入' : page.data?.message || '暂无可编辑图片'}
            </div>
          )}
        </section>
        <MaskTools
          engine={editor.engine}
          tool={tool}
          setTool={setTool}
          size={size}
          setSize={setSize}
          view={view}
          setView={setView}
          opacity={opacity}
          setOpacity={setOpacity}
          disabled={disabled}
          changed={editor.changed}
          viewport={viewport}
          zoom={zoom}
        />
      </div>

      <footer className="mask-footer">
        <span className="mask-mode">{page.data?.mask_mode === 'external' ? '外部蒙版已启用' : '外部蒙版未启用'}</span>
        <span title={page.data?.mask_dir}>{page.data?.mask_dir}</span>
        {apply.isSuccess && <span role="status">已应用，后续启动的训练生效</span>}
        <span className="mask-shortcut-hint">上一张 {prevKeys} · 下一张 {nextKeys}</span>
      </footer>

      {guard.discardDialog && <DatasetDiscardDialog {...guard.discardDialog} />}
      {applyDialog && (
        <CommandDialog title="应用蒙版到此子集？" onClose={() => { if (!apply.isPending) setApplyDialog(false); }}>
          <p>将当前目录中的蒙版应用到选中的子集。所有引用此数据集的训练配置都会受影响，已运行的训练不会实时更新。</p>
          <fieldset className="unframed-fieldset settings-grid" disabled={apply.isPending}>
            <legend>目标子集（蒙版目录：{page.data?.mask_dir}）</legend>
            {preset.data?.datasets.map((row, targetIndex) => (
              <label key={targetIndex} className="checkbox-row">
                <input
                  type="checkbox"
                  checked={applyTargets.includes(targetIndex)}
                  onChange={(event) => setApplyTargets((current) => event.target.checked
                    ? [...current, targetIndex].sort((a, b) => a - b)
                    : current.filter((value) => value !== targetIndex))}
                />
                <span>{targetIndex + 1}. {row.source_dir}</span>
              </label>
            ))}
          </fieldset>
          <p>选中的子集共用上述目录；仅同名图片使用已有蒙版，未匹配蒙版的图片按整图训练。原有图像 Alpha 模式会被替换。</p>
          <p className="effective-path">{page.data?.mask_dir}</p>
          {apply.error && <p role="alert">{apply.error.message}</p>}
          <footer className="toolbar">
            <button disabled={apply.isPending} onClick={() => setApplyDialog(false)}>取消</button>
            <button className="primary-command" disabled={!canApply || applyTargets.length === 0} onClick={() => apply.mutate()}>
              确认应用到 {applyTargets.length} 个子集
            </button>
          </footer>
        </CommandDialog>
      )}
    </main>
  );
}
