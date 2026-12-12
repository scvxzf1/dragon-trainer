import { useEffect, useRef, useState, type PointerEventHandler } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Images } from 'lucide-react';
import { apiRequest } from '../../api/client';
import { datasetKeys } from './api';
import './DatasetCover.css';

type Props = {
  file: string;
  onPointerDown?: PointerEventHandler<HTMLSpanElement>;
};

export function DatasetCover({ file, onPointerDown }: Props) {
  const ref = useRef<HTMLSpanElement>(null);
  const [visible, setVisible] = useState(false);
  const [broken, setBroken] = useState(false);
  useEffect(() => {
    if (!ref.current) return;
    if (typeof IntersectionObserver === 'undefined') { setVisible(true); return; }
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setVisible(true);
        observer.disconnect();
      }
    }, { rootMargin: '200px 0px' });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  const cover = useQuery({
    queryKey: [...datasetKeys.all, 'cover', file],
    queryFn: ({ signal, client, queryKey }) => apiRequest<{ image: string | null; reason: string }>(
      `/api/config/dataset-presets/cover?${new URLSearchParams({ file })}`,
      { signal, cache: client.getQueryState(queryKey)?.isInvalidated ? 'no-cache' : 'default' },
    ),
    enabled: visible,
    staleTime: 5 * 60_000,
    gcTime: 30 * 60_000,
    retry: false,
    refetchOnWindowFocus: false,
  });
  useEffect(() => setBroken(false), [cover.data]);
  const failed = broken || cover.isError || (cover.isSuccess && !cover.data.image);
  const reason = broken ? '缩略图读取失败' : cover.isError ? '数据集检测失败' : cover.data?.reason;
  return (
    <span ref={ref} className="dataset-cover" data-drag-enabled={onPointerDown ? 'true' : undefined}
      title={failed ? reason : onPointerDown ? '长按拖动排序预设' : '数据集封面'}
      aria-label={failed ? `无图像：${reason}` : onPointerDown ? '数据集封面，长按拖动排序' : '数据集封面'}
      onPointerDown={onPointerDown}>
      {cover.data?.image && !failed ? (
        <img src={cover.data.image} alt="" width={32} height={32} decoding="async"
          draggable={false}
          onDragStart={(event) => event.preventDefault()}
          onError={() => setBroken(true)} />
      ) : (
        <>
          <Images size={15} strokeWidth={1.6} aria-hidden="true" />
          {failed ? <small className="sr-only">无图像</small> : null}
        </>
      )}
      {failed && <span className="dataset-cover-tooltip" role="tooltip">{reason}</span>}
    </span>
  );
}
