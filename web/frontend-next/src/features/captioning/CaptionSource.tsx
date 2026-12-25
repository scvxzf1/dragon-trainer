import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Images, Play, Search, ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { datasetLibraryQuery, datasetPresetQuery } from "../dataset-editor/api";
import type { DatasetPreviewImage } from "../dataset-editor/types";
import { useGuideActive } from "../onboarding/context";
import { useAppDialog } from "../../components/app-dialog/AppDialogContext";
import {
  captioningKeys,
  fetchCaptionPrompts,
  scanCaptionImages,
  createCaptionJob,
  captionImageUrl,
  type Profiles,
} from "./api";
import {
  CAPTION_WRITE_POLICIES,
  buildCaptionJobPayload,
  useCaptionDraft,
} from "./captionDraft";

const profileStatuses: Record<string, string> = {
  needs_runtime: "需安装运行环境", needs_model: "需下载模型", ready: "可用", available: "可用",
  missing_key: "缺少密钥", unconfigured: "未配置", disabled: "已停用",
};
function formatProfileStatus(status: string) {
  return profileStatuses[status] ?? status;
}

function SourceThumbnail({ image }: { image: DatasetPreviewImage }) {
  const [src, setSrc] = useState(() =>
    (image.thumbnail_url && captionImageUrl(image.thumbnail_url)) || captionImageUrl(image.url),
  );
  if (!src) return <span role="img" aria-label={image.name}>图片不可用</span>;
  return (
    <img
      src={src}
      loading="lazy"
      decoding="async"
      alt={image.name}
      onError={() => {
        const original = captionImageUrl(image.url);
        setSrc(src === original ? "" : original);
      }}
    />
  );
}

export function CaptionSource({
  library,
  onCreated,
  onSourceChange,
}: {
  library?: Profiles;
  onCreated: (id: string) => void;
  onSourceChange?: (file: string, index: number, source?: string) => void;
}) {
  const { confirm } = useAppDialog();
  const { search } = useLocation();
  const guiding = useGuideActive();
  const params = new URLSearchParams(search);
  const [file, setFile] = useState(params.get("dataset") || "");
  const [index, setIndex] = useState(() => Math.max(0, Number(params.get("subset")) || 0));
  const [source, setSource] = useState(params.get("source") || "source");
  const { draft, update } = useCaptionDraft({
    dataset: file,
    subset: index,
    source,
  });
  const [offset, setOffset] = useState(0);
  const [scanned, setScanned] = useState(() => draft.selected.length > 0);
  const previousScope = useRef(JSON.stringify([file, index, source]));
  const selected = draft.selected;
  const setSelected = (next: string[] | ((current: string[]) => string[])) =>
    update((current) => ({ selected: typeof next === "function" ? next(current.selected) : next }));
  const profileId = draft.profileId;
  const prompt = draft.prompt;
  const systemPrompt = draft.systemPrompt;
  const datasets = useQuery(datasetLibraryQuery);
  const preset = useQuery({
    ...datasetPresetQuery(file),
    enabled: Boolean(file),
  });
  const prompts = useQuery({
    queryKey: captioningKeys.prompts,
    queryFn: ({ signal }) => fetchCaptionPrompts(signal),
  });
  const images = useQuery({
    queryKey: ["captioning", "images", file, index, source, offset],
    queryFn: ({ signal }) =>
      scanCaptionImages(file, index, source, offset, signal),
    enabled: scanned && Boolean(file),
  });
  const qc = useQueryClient();
  useEffect(() => {
    const nextFile = params.get("dataset") || "";
    const nextIndex = Math.max(0, Number(params.get("subset")) || 0);
    const nextSource = params.get("source") || "source";
    setFile(nextFile);
    setIndex(nextIndex);
    setSource(nextSource);
  }, [search]);
  useEffect(() => {
    const nextScope = JSON.stringify([file, index, source]);
    if (previousScope.current !== nextScope) {
      previousScope.current = nextScope;
      setScanned(draft.selected.length > 0);
      setOffset(0);
    }
  }, [file, index, source, draft.selected.length]);
  const profile = library?.profiles.find(
    (p) => p.id === (profileId === null ? library.active_profile_id : profileId),
  );
  useEffect(() => {
    if (guiding || !library || profileId === null || profileId === "") return;
    const restored = library.profiles.find((item) => item.id === profileId);
    if (!restored?.available) update({ profileId: "" });
  }, [guiding, library, profileId, update]);
  const create = useMutation({
    mutationFn: async (payload: Parameters<typeof createCaptionJob>[0]) => {
      const data = await createCaptionJob(payload);
      if (!data?.job?.id) {
        throw new Error("打标任务响应缺少任务 ID");
      }
      return data;
    },
    retry: false,
    onSuccess: (data) => {
      qc.invalidateQueries({ queryKey: captioningKeys.jobs });
      onCreated(data.job.id);
    },
  });
  async function submit() {
    if (
      !profile?.available ||
      !selected.length ||
      selected.length > 500 ||
      create.isPending
    )
      return;
    const target =
      profile.kind === "external"
        ? `将 ${selected.length} 张图片及提示词发送至 ${String(profile.config.base_url || profile.name)}。可能产生费用。`
        : `使用本地 ${profile.name} 处理 ${selected.length} 张图片，会占用计算资源。`;
    const policyHint =
      draft.onExisting === "skip"
        ? "已有 caption 的图片会被跳过。"
        : draft.onExisting === "append"
          ? "结果会追加到已有 caption。"
          : "已有 caption 会被覆盖。";
    if (!(await confirm({
      title: "确认开始打标？",
      message: `${target}${policyHint}确认开始打标吗？`,
      confirmLabel: "开始打标",
    }))) return;
    create.mutate(
      buildCaptionJobPayload({
        datasetFile: file,
        datasetIndex: index,
        source,
        profileId: profile.id,
        prompt,
        systemPrompt,
        onExisting: draft.onExisting,
        triggerWord: draft.triggerWord,
        items: selected,
      }),
    );
  }
  return (
    <section className="caption-source-card">
      <h2>图片来源</h2>
      {selected.length > 500 && (
        <p role="alert" className="form-error">
          单个任务最多处理 500 张图片，当前已选 {selected.length} 张。
        </p>
      )}
      <fieldset disabled={create.isPending} className="unframed-fieldset">
        <section className="caption-form-section">
          <h3>来源范围</h3>
          <div className="caption-source-grid-3">
          <label>
            <span>数据集预设</span>
            <select
              value={file}
              onChange={(e) => {
                const nextFile = e.target.value;
                setFile(nextFile);
                setIndex(0);
                onSourceChange?.(nextFile, 0, source);
              }}
            >
              <option value="">选择数据集</option>
              {datasets.data?.presets.map((p) => (
                <option key={p.path} value={p.path}>
                  {p.label || p.filename || p.path}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>图片组</span>
            <select
              value={preset.data?.datasets.length ? index : 0}
              disabled={!file || !preset.data?.datasets.length}
              onChange={(e) => {
                const nextIndex = Number(e.target.value);
                setIndex(nextIndex);
                onSourceChange?.(file, nextIndex, source);
              }}
            >
              {!preset.data?.datasets.length && <option value="0" disabled>{!file ? "请先选择数据集" : preset.isPending ? "加载图片组…" : "暂无图片组"}</option>}
              {preset.data?.datasets.map((row, i) => (
                <option key={i} value={i}>
                  {i + 1} · {row.source_dir || row.image_dir}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>目录类型</span>
            <select
              value={source}
              onChange={(e) => {
                const nextSource = e.target.value;
                setSource(nextSource);
                onSourceChange?.(file, index, nextSource);
              }}
            >
              <option value="source">原始图</option>
              <option value="training">训练图</option>
            </select>
          </label>
          </div>
        </section>
        <section className="caption-form-section">
          <h3>打标配置</h3>
          <div className="caption-source-grid-2">
          <label>
            <span>接入预设</span>
            <select
              title={profile && `${profile.name} · ${formatProfileStatus(profile.status)}`}
              value={profile?.id || ""}
              onChange={(e) => update({ profileId: e.target.value })}
            >
              <option value="">选择接入预设</option>
              {library?.profiles.map((p) => (
                <option value={p.id} key={p.id}>
                  {p.name} · {formatProfileStatus(p.status)}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>提示词预设</span>
            <select
              value={prompts.data?.presets.some((p) => p.id === draft.promptPresetId) ? draft.promptPresetId : ""}
              onChange={(e) => {
                const value = prompts.data?.presets.find(
                  (p) => p.id === e.target.value,
                );
                update({ promptPresetId: e.target.value });
                if (value) {
                  update({ prompt: value.user_prompt, systemPrompt: value.system_prompt });
                }
              }}
            >
              <option value="">自定义</option>
              {prompts.data?.presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>已有 caption</span>
            <select
              value={draft.onExisting}
              onChange={(e) => update({ onExisting: e.target.value })}
            >
              {CAPTION_WRITE_POLICIES.map((policy) => (
                <option key={policy.value} value={policy.value}>
                  {policy.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>触发词</span>
            <input
              type="text"
              maxLength={200}
              placeholder="可留空；写回时作为第一个 tag"
              value={draft.triggerWord}
              onChange={(e) => update({ triggerWord: e.target.value })}
            />
          </label>
          </div>
          {prompts.error && (
            <p className="form-error full-width" role="alert">
              {prompts.error.message}
              <button
                type="button"
                onClick={() => void prompts.refetch()}
                disabled={prompts.isFetching}
              >
                重试提示词
              </button>
            </p>
          )}
          {profile?.kind !== "local" && (
            <div className="caption-prompt-pair full-width">
              <label>
                <span>系统提示词</span>
                <textarea
                  rows={3}
                  value={systemPrompt}
                  onChange={(e) => update({ systemPrompt: e.target.value, promptPresetId: "" })}
                />
              </label>
              <label>
                <span>用户提示词</span>
                <textarea
                  rows={3}
                  value={prompt}
                  onChange={(e) => update({ prompt: e.target.value, promptPresetId: "" })}
                />
              </label>
            </div>
          )}
        </section>
        <div className="caption-action-bar">
          <p className="caption-action-status" data-warning={Boolean(profile && !profile.available)}>
            {profile && !profile.available ? `当前接入预设「${profile.name}」暂不可用（${formatProfileStatus(profile.status)}）`
              : !file ? "请先选择数据集预设，再扫描图片"
              : images.data ? `已扫描 ${images.data.total} 张 · 已选 ${selected.length} 张` : "扫描目录后，勾选需要打标的图片"}
          </p>
          <div className="caption-action-buttons">
          <button
            type="button"
            disabled={!file || preset.isPending || images.isFetching}
            onClick={() => {
              setScanned(true);
              if (scanned) images.refetch();
            }}
          >
            <Search size={16} />
            扫描图片
          </button>
          <button
            type="button"
            className="primary-command"
            disabled={
              !selected.length ||
              selected.length > 500 ||
              !profile?.available ||
              create.isPending
            }
            onClick={submit}
          >
            <Play size={16} />
            {create.isPending ? "正在提交" : `开始打标 (${selected.length})`}
          </button>
          </div>
        </div>
        {!images.data && !images.error && <div className="caption-scan-empty">
          <Images size={22} aria-hidden="true" />
          <strong>{images.isFetching ? "正在扫描图片…" : "尚未扫描图片"}</strong>
          <span>扫描结果将在这里按页展示</span>
        </div>}
        {images.data && (
          <>
            <div className="toolbar caption-selection-bar">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={
                    images.data.images.length > 0 &&
                    images.data.images.every((image) =>
                      selected.includes(image.file),
                    )
                  }
                  onChange={(e) => {
                    const page = images.data!.images.map((image) => image.file);
                    setSelected((ids) =>
                      e.target.checked
                        ? [...new Set([...ids, ...page])]
                        : ids.filter((id) => !page.includes(id)),
                    );
                  }}
                />
                全选本页
              </label>
              <span>
                {images.data.total} 张 · 已选 {selected.length}
              </span>
              <button
                type="button"
                aria-label="上一页图片"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - 60))}
              >
                <ChevronLeft size={16} />
              </button>
              <button
                type="button"
                aria-label="下一页图片"
                disabled={offset + 60 >= images.data.total}
                onClick={() => setOffset(offset + 60)}
              >
                <ChevronRight size={16} />
              </button>
              <button
                type="button"
                disabled={!selected.length}
                onClick={() => setSelected([])}
              >
                清空选择
              </button>
            </div>
            <div className="caption-image-grid">
              {images.data.images.map((image) => (
                <label key={image.file}>
                  <SourceThumbnail key={`${image.thumbnail_url}:${image.url}`} image={image} />
                  <span>
                    <input
                      type="checkbox"
                      checked={selected.includes(image.file)}
                      onChange={(e) =>
                        setSelected((ids) =>
                          e.target.checked
                            ? [...ids, image.file]
                            : ids.filter((id) => id !== image.file),
                        )
                      }
                    />
                    <b title={image.name}>{image.name}</b>
                  </span>
                </label>
              ))}
            </div>
            {images.data.images.length === 0 && <p>此目录没有图片</p>}
          </>
        )}
      </fieldset>
      {(datasets.error ||
        preset.error ||
        images.error ||
        create.error) && (
        <p className="form-error" role="alert">
          {
            (
              datasets.error ||
              preset.error ||
              images.error ||
              create.error
            )?.message
          }
        </p>
      )}
    </section>
  );
}
