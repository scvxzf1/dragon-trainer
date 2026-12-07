import { formatShortcutText, matchesShortcutEvent, useShortcutBinding, isShortcutInput } from "../../app/shortcuts";
import { ChevronLeft, ChevronRight, Copy, ImageOff, RefreshCw, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

import { copyText } from './copyText';
import { trapDialogFocus } from './trapDialogFocus';
import type { DatasetPreviewImage } from './types';

type Props = {
  image: DatasetPreviewImage;
  returnFocus: HTMLElement | null;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  indexLabel?: string;
  adjacentUrls?: string[];
};

export function DatasetImageViewer({
  image,
  returnFocus,
  onClose,
  onPrev,
  onNext,
  indexLabel,
  adjacentUrls,
}: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  const onCloseRef = useRef(onClose);
  const navRef = useRef({ onPrev, onNext });
  navRef.current = { onPrev, onNext };
  const [copyStatus, setCopyStatus] = useState('');
  const [imageFailed, setImageFailed] = useState(false);
  const [imageLoading, setImageLoading] = useState(true);
  const [reloadIndex, setReloadIndex] = useState(0);

  useEffect(() => {
    setImageFailed(false);
    setImageLoading(true);
    setCopyStatus('');
  }, [image.url]);

  useEffect(() => {
    if (imageLoading || !adjacentUrls?.length) return;
    for (const nextUrl of adjacentUrls) {
      const preload = new Image();
      preload.decoding = 'async';
      preload.src = nextUrl;
    }
  }, [adjacentUrls, imageLoading]);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  const prev = useShortcutBinding('dataset_viewer.prev_image');
  const next = useShortcutBinding('dataset_viewer.next_image');
  useEffect(() => {
    closeRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      trapDialogFocus(event, dialogRef.current);
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.defaultPrevented || isShortcutInput(event.target)) return;
      if (matchesShortcutEvent(event, prev) && navRef.current.onPrev) {
        event.preventDefault();
        navRef.current.onPrev();
      } else if (matchesShortcutEvent(event, next) && navRef.current.onNext) {
        event.preventDefault();
        navRef.current.onNext();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      returnFocus?.focus();
    };
  }, [returnFocus, prev, next]);

  async function copyCaption() {
    try {
      await copyText(image.caption.text);
      setCopyStatus('标注已复制');
    } catch (error) {
      setCopyStatus(error instanceof Error ? error.message : '复制失败');
    }
  }

  const showStepper = Boolean(onPrev || onNext);

  return createPortal(
    <div
      className="dataset-image-viewer-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section ref={dialogRef} className="dataset-image-viewer" role="dialog" aria-modal="true" aria-labelledby="dataset-image-viewer-title">
        <header>
          <div className="dataset-image-viewer-heading">
            <p className="eyebrow">图片详情</p>
            <div className="dataset-image-viewer-title-row">
              <h3 id="dataset-image-viewer-title">{image.name}</h3>
              {indexLabel ? <span className="dataset-image-viewer-counter">{indexLabel}</span> : null}
            </div>
          </div>
          <button ref={closeRef} type="button" className="dataset-icon-button" aria-label="关闭大图" title="关闭" onClick={onClose}>
            <X aria-hidden="true" size={18} />
          </button>
        </header>
        <div className="dataset-image-viewer-body">
          <div className="dataset-image-viewer-canvas" aria-busy={imageLoading}>
            {showStepper ? (
              <button
                type="button"
                className="dataset-viewer-nav dataset-viewer-nav-prev"
                aria-label="上一张图片"
                title={`上一张图片（${formatShortcutText(prev)}）`}
                disabled={!onPrev}
                onClick={onPrev}
              >
                <ChevronLeft aria-hidden="true" size={20} />
              </button>
            ) : null}
            {imageFailed ? (
              <div className="dataset-image-viewer-error" role="alert">
                <ImageOff aria-hidden="true" size={30} />
                <strong>图片加载失败</strong>
                <button
                  type="button"
                  onClick={() => {
                    setImageFailed(false);
                    setImageLoading(true);
                    setReloadIndex((current) => current + 1);
                  }}
                >
                  <RefreshCw aria-hidden="true" size={15} />
                  重试
                </button>
              </div>
            ) : (
              <>
                {imageLoading && image.thumbnail_url ? (
                  <div
                    className="dataset-image-viewer-thumb-backdrop"
                    style={{ backgroundImage: `url("${image.thumbnail_url.replace(/"/g, '\\"')}")` }}
                    aria-hidden="true"
                  />
                ) : null}
                {imageLoading ? <p className="dataset-image-viewer-loading" role="status" aria-live="polite">正在读取图片</p> : null}
                <img
                  key={`${image.url}\0${reloadIndex}`}
                  src={image.url}
                  alt={image.name}
                  decoding="async"
                  onLoad={() => setImageLoading(false)}
                  onError={() => {
                    setImageLoading(false);
                    setImageFailed(true);
                  }}
                />
              </>
            )}
            {showStepper ? (
              <button
                type="button"
                className="dataset-viewer-nav dataset-viewer-nav-next"
                aria-label="下一张图片"
                title={`下一张图片（${formatShortcutText(next)}）`}
                disabled={!onNext}
                onClick={onNext}
              >
                <ChevronRight aria-hidden="true" size={20} />
              </button>
            ) : null}
          </div>
          <aside>
            <dl className="dataset-preview-details">
              <Detail label="图片路径" value={image.file} />
              <Detail label="尺寸" value={image.width && image.height ? `${image.width} x ${image.height}` : '未知'} />
              <Detail label="像素" value={formatPixels(image.total_pixels)} />
              <Detail label="文件大小" value={formatBytes(image.size_bytes)} />
              <Detail label="修改时间" value={image.mtime_text || '未知'} />
              <Detail label="标注文件" value={image.caption.file || '未找到'} />
            </dl>
            <section className="dataset-viewer-caption" aria-label="图片标注">
              <header>
                <strong>{image.caption.ok ? image.caption.format_label || '标注' : '无标注'}</strong>
                {image.caption.ok ? (
                  <button type="button" onClick={copyCaption}>
                    <Copy aria-hidden="true" size={15} />
                    复制
                  </button>
                ) : null}
              </header>
              <pre>{image.caption.ok ? image.caption.text : '未按当前标注来源找到 caption 文件'}</pre>
              {copyStatus ? <p role="status">{copyStatus}</p> : null}
            </section>
          </aside>
        </div>
      </section>
    </div>,
    document.body,
  );
}

function Detail({ label, value }: { label: string; value: string }) {
  return <div><dt>{label}</dt><dd>{value}</dd></div>;
}

function formatBytes(value?: number) {
  if (!value) return '未知';
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 ** 2).toFixed(1)} MB`;
}

function formatPixels(value?: number) {
  if (!value) return '未知';
  return value >= 1_000_000 ? `${(value / 1_000_000).toFixed(2)} MP` : value.toLocaleString();
}
