import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { ResilientImage } from "../../components/ResilientImage";
import { useArrowKeyPaging } from "../../components/useArrowKeyPaging";
import { AssetPagination } from "./AssetPagination";
import { HistoryImageDialog } from "./HistoryImageDialog";
import { fetchHistoryImages, historyAssetUrl, type HistoryImage } from "./api";
import { groupHistorySamples, sampleStep } from "./historyAssetPresentation";

const PAGE_SIZE = 60;
const SAMPLE_DENSITY_KEY = "dragon-next.history-sample-density";
type SampleDensity = "compact" | "comfortable";

function readSampleDensity(): SampleDensity {
  try {
    return window.localStorage.getItem(SAMPLE_DENSITY_KEY) === "comfortable" ? "comfortable" : "compact";
  } catch {
    return "compact";
  }
}

export function HistorySampleGallery({ taskId }: { taskId: string }) {
  const [offset, setOffset] = useState(0);
  const [view, setView] = useState("recent");
  const [density, setDensity] = useState<SampleDensity>(readSampleDensity);
  const [selectedFile, setSelectedFile] = useState<string>();
  const query = useQuery({
    queryKey: ["history-images", taskId, offset],
    queryFn: ({ signal }) => fetchHistoryImages(taskId, signal, PAGE_SIZE, offset),
  });
  const images = query.data?.images || [];
  const total = query.data?.total ?? 0;
  const groups = view === "grouped" ? groupHistorySamples(images) : [];
  const orderedImages = view === "grouped" ? groups.flatMap((group) => group.images) : images;
  const selectedIndex = orderedImages.findIndex((image) => image.file === selectedFile);
  const nextOffset = query.data?.next_offset === undefined
    ? (offset + PAGE_SIZE < total ? offset + PAGE_SIZE : null)
    : query.data.next_offset;
  const changeOffset = (next: number) => {
    setSelectedFile(undefined);
    setOffset(next);
  };
  const updateDensity = (next: SampleDensity) => {
    setDensity(next);
    try {
      window.localStorage.setItem(SAMPLE_DENSITY_KEY, next);
    } catch {
      /* optional preference */
    }
  };
  useEffect(() => {
    if (selectedFile && query.isSuccess && selectedIndex < 0) setSelectedFile(undefined);
  }, [query.isSuccess, selectedFile, selectedIndex]);
  // Arrow keys flip sample pages only while the viewer dialog is closed; the
  // dialog handles the same keys to move between individual samples.
  const pagingKeys = useArrowKeyPaging({
    prevShortcutId: "history.sample_prev_page", nextShortcutId: "history.sample_next_page",
    enabled: selectedIndex < 0,
    canPrev: !query.isFetching && offset > 0,
    canNext: !query.isFetching && nextOffset !== null,
    onPrev: () => changeOffset(Math.max(0, offset - PAGE_SIZE)),
    onNext: () => { if (nextOffset !== null) changeOffset(nextOffset); },
  });
  const thumbnail = (image: HistoryImage) => <SampleThumbnail key={image.file} taskId={taskId} image={image} onSelect={setSelectedFile} />;
  const pagination = (compact: boolean) => <AssetPagination label="样张" offset={offset} count={images.length} total={total}
    size={PAGE_SIZE} next={nextOffset} pending={query.isFetching} compact={compact} onChange={changeOffset} />;
  return <section className="history-asset-section" aria-label="训练样张">
    <header className="history-asset-heading">
      <div className="history-asset-heading-main">
        <div className="history-asset-title-row">
          <h2>训练样张</h2>
          {total > 0 && <span className="history-asset-count">{total} 项</span>}
        </div>
        <p>{view === "grouped" ? "按 Prompt / Seed 分组，步数从早到晚" : "最新文件优先"}{total > PAGE_SIZE ? ` · ${pagingKeys} 翻页` : ""}</p>
      </div>
      <div className="history-asset-controls">
        {total > PAGE_SIZE ? pagination(true) : null}
        <div className="history-sample-density" role="group" aria-label="样张尺寸">
          <button type="button" aria-pressed={density === "compact"} onClick={() => updateDensity("compact")}>紧凑</button>
          <button type="button" aria-pressed={density === "comfortable"} onClick={() => updateDensity("comfortable")}>大图</button>
        </div>
        <label>浏览方式 <select value={view} onChange={(event) => setView(event.target.value)}>
          <option value="recent">最新样张</option><option value="grouped">Prompt / Seed 演进</option>
        </select></label>
      </div>
    </header>
    {query.isPending && <p role="status">正在读取样张</p>}
    {query.error && <p role="alert">{query.error.message} <button type="button" onClick={() => query.refetch()}>重试样张</button></p>}
    {view === "grouped" ? groups.map((group) => <section className="history-sample-group" key={group.key}>
      <h3>{group.label}</h3>{group.prompt && <p title={group.prompt}>{group.prompt}</p>}
      <div className="history-image-grid history-sample-evolution" data-density={density}>{group.images.map(thumbnail)}</div>
    </section>) : <div className="history-image-grid" data-density={density}>{images.map(thumbnail)}</div>}
    {query.data?.images.length === 0 && <p>{query.data.message || "本页暂无样张"}</p>}
    {total > PAGE_SIZE ? pagination(false) : null}
    {selectedIndex >= 0 && <HistoryImageDialog image={orderedImages[selectedIndex]} images={orderedImages} index={selectedIndex}
      taskId={taskId} onIndexChange={(index) => setSelectedFile(orderedImages[index]?.file)} onClose={() => setSelectedFile(undefined)} />}
  </section>;
}

function SampleThumbnail({ taskId, image, onSelect }: { taskId: string; image: HistoryImage; onSelect: (file: string) => void }) {
  const step = sampleStep(image);
  const label = step !== undefined ? `Step ${step}` : image.name;
  const accessibleLabel = label === image.name ? image.name : `${label} ${image.name}`;
  const rawPrompt = typeof image.sample?.prompt === "string" ? image.sample.prompt.trim() : "";
  const caption = rawPrompt || image.name;
  return <button type="button" aria-label={`查看 ${accessibleLabel} 的生成参数`} title={image.name} onClick={() => onSelect(image.file)}>
    <ResilientImage className="history-thumbnail" src={historyAssetUrl(taskId, image.file)} alt={image.name} loading="lazy" />
    <span className="history-sample-step">{label}</span>
    <em className="history-sample-caption" aria-hidden="true">{caption}</em>
  </button>;
}
