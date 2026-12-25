import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Play, RefreshCw, Square, Trash2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useModelCapabilities } from "../../api/modelCapabilities";
import { fetchMergedTrainingConfig, fetchTrainingConfigGroups, fetchTrainingPresets } from "../../api/trainingContext";
import { QueryFeedback } from "../../components/QueryFeedback";
import { SampleReferenceInput } from "../training-config/SampleReferenceInput";
import { useAppDialog } from "../../components/app-dialog/AppDialogContext";
import { useGuideActive } from "../onboarding/context";
import { deleteImages, fetchImages, fetchImageStatus, fetchImageWeights, imageKeys, startImage, stopImage } from "./api";
import {
  buildImageTestStartPayload, resolveImageTestConfigDefaults, resolveImageTestFamilyRules, resolveImageTestOptions, resolveImageTestQwenTask, validateImageTestDraft,
} from "./familyRules";
import {
  IMAGE_TEST_CONFIG_FIELDS, IMAGE_TEST_HISTORY_RANGES, IMAGE_TEST_RUNTIME_DTYPES, readImageTestState, writeImageTestState,
  type ImageTestHistoryRange, type ImageTestStringField,
} from "./storage";
import "../tools.css";

export function ImageTestPage() {
  const { confirm } = useAppDialog();
  const guiding = useGuideActive();
  const client = useQueryClient();
  const [stored] = useState(readImageTestState);
  const [filePath, setFilePath] = useState(stored.file_path);
  const [preset, setPreset] = useState(stored.preset);
  const [draft, setDraft] = useState(stored.draft);
  const [days, setDays] = useState<ImageTestHistoryRange>(stored.history_range);
  const protectedFields = useRef(new Set(stored.dirty_fields));
  const forceGpuRefresh = useRef(false);
  const [notice, setNotice] = useState("");
  const [refBusy, setRefBusy] = useState(false);
  const wasRunning = useRef(false);
  const capabilities = useModelCapabilities();
  const groups = useQuery({ queryKey: ["image-test", "configs"], queryFn: ({ signal }) => fetchTrainingConfigGroups(signal), retry: false });
  const presets = useQuery({ queryKey: ["image-test", "presets"], queryFn: ({ signal }) => fetchTrainingPresets(signal), retry: false });
  const files = groups.data?.flatMap((group) => group.files).filter((file) => file.trainable !== false) || [];
  useEffect(() => {
    if (guiding || !presets.data) return;
    if (!presets.data.includes(preset)) setPreset(presets.data.includes("default") ? "default" : "");
  }, [guiding, presets.data, preset]);
  function changeConfiguration(nextPath: string) {
    for (const key of IMAGE_TEST_CONFIG_FIELDS) protectedFields.current.delete(key);
    setFilePath(nextPath);
  }
  function changePreset(nextPreset: string) {
    for (const key of IMAGE_TEST_CONFIG_FIELDS) protectedFields.current.delete(key);
    setPreset(nextPreset);
  }
  const selected = files.find((item) => item.path === filePath);
  const config = useQuery({ queryKey: ["image-test", "config", filePath, preset], queryFn: ({ signal }) => fetchMergedTrainingConfig(selected!, preset, signal), enabled: Boolean(selected), retry: false });
  const family = config.data?.model_family ?? "";
  const capabilityItems = config.data ? capabilities.data?.items : undefined;
  const rules = useMemo(() => resolveImageTestFamilyRules(family, capabilityItems), [family, capabilityItems]);
  const { normalizedFamily, textEncoderQuantization } = rules;
  const effectiveOptions = resolveImageTestOptions(draft, rules);
  const runtimeDtypes = rules.requiresBf16 ? ["bf16"] : IMAGE_TEST_RUNTIME_DTYPES;
  const draftIssues = validateImageTestDraft(draft, rules);
  const optionsWithCurrent = (allowed: readonly string[], value: string) => allowed.includes(value) || !value ? allowed : [value, ...allowed];
  const effectiveQwenTask = resolveImageTestQwenTask(draft.qwen_image_2_1_task);
  const isReferenceEdit = rules.supportsReferenceEdit && effectiveQwenTask === "edit";
  const referenceIssue = !isReferenceEdit ? ""
    : refBusy ? "请先完成参考图载入。"
    : !draft.reference_images.length ? "参考图编辑至少需要一张参考图。"
    : draft.reference_images.length > rules.maxReferences ? `参考图最多 ${rules.maxReferences} 张。` : "";
  useEffect(() => {
    if (guiding || !config.data) return;
    const values = resolveImageTestConfigDefaults(config.data, rules);
    const configPresent: Partial<Record<keyof typeof values, boolean>> = {
      width: config.data.resolution !== undefined,
      height: config.data.resolution !== undefined,
      infer_steps: config.data.sample_steps !== undefined || config.data.infer_steps !== undefined,
      guidance_scale: config.data.guidance_scale !== undefined || config.data.cfg_scale !== undefined,
      sampler: config.data.sample_sampler !== undefined,
      attn_mode: config.data.attn_mode !== undefined,
      runtime_dtype: config.data.precision_preference !== undefined,
      text_encoder_dtype: config.data.text_encoder_dtype !== undefined,
      qwen_image_2_1_task: config.data.qwen_image_2_1_task !== undefined,
      moss_te_quantization: config.data.moss_te_quantization !== undefined,
    };
    setDraft((current) => {
      const next = { ...current };
      let changed = false;
      for (const key of Object.keys(values) as (keyof typeof values)[]) {
        if (protectedFields.current.has(key) || current[key] === values[key]) continue;
        if (rules.status !== "ready" && !configPresent[key]) continue;
        next[key] = values[key];
        changed = true;
      }
      return changed ? next : current;
    });
  }, [guiding, config.data, rules]);
  const status = useQuery({ queryKey: imageKeys.status, queryFn: ({ signal }) => fetchImageStatus(signal), refetchInterval: (query) => query.state.data?.running ? 3000 : false, retry: false });
  useEffect(() => {
    if (!status.data) return;
    if (wasRunning.current && !status.data.running) void client.invalidateQueries({ queryKey: ["image-test", "images"] });
    wasRunning.current = status.data.running;
  }, [client, status.data]);
  const weights = useQuery({ queryKey: imageKeys.weights, queryFn: ({ signal }) => fetchImageWeights(signal), retry: false });
  const images = useQuery({ queryKey: imageKeys.images(days), queryFn: ({ signal }) => fetchImages(days, signal), retry: false });
  const gpus = useQuery({ queryKey: ["image-test", "gpus"], queryFn: ({ signal }) => import("../live-monitor/api").then((module) => module.fetchGpus(signal, forceGpuRefresh.current)), retry: false });
  const selectedGpuExists = Boolean(gpus.data?.gpus?.some((gpu, index) => String(gpu.index ?? index) === draft.gpu_index));
  const gpuListVerified = gpus.isSuccess && gpus.data?.stale !== true;
  const gpuBlocked = !gpuListVerified || (Boolean(draft.gpu_index) && !selectedGpuExists);
  useEffect(() => {
    if (guiding) return;
    writeImageTestState({ file_path: filePath, preset, draft, history_range: days, dirty_fields: [...protectedFields.current] });
  }, [filePath, preset, draft, days]);
  function update(key: ImageTestStringField, value: string) {
    protectedFields.current.add(key);
    setDraft((current) => ({ ...current, [key]: value }));
  }
  function refreshGpus() { forceGpuRefresh.current = true; return gpus.refetch(); }
  async function refresh() { await Promise.all([status.refetch(), images.refetch(), weights.refetch(), refreshGpus()]); }
  const start = useMutation({ mutationFn: startImage, retry: false, onSuccess: async () => { setNotice("生图测试已启动"); await client.invalidateQueries({ queryKey: imageKeys.status }); } });
  const stop = useMutation({ mutationFn: stopImage, retry: false, onSuccess: async () => { setNotice("停止请求已发送"); await client.invalidateQueries({ queryKey: imageKeys.status }); } });
  const remove = useMutation({ mutationFn: deleteImages, retry: false, onSuccess: async (result) => { setNotice(`已删除 ${result.deleted_count} 张图片`); await Promise.all([client.invalidateQueries({ queryKey: imageKeys.images(days) }), client.invalidateQueries({ queryKey: imageKeys.status })]); } });
  const startBlocked = !config.data || Boolean(config.error) || Boolean(status.error) || status.data?.running
    || rules.status !== "ready" || draftIssues.length > 0 || gpuBlocked || Boolean(referenceIssue) || start.isPending;
  function submit(event: React.FormEvent) {
    event.preventDefault(); setNotice("");
    if (!config.data || !selected || startBlocked || !draft.prompt.trim()) return;
    start.mutate(buildImageTestStartPayload(draft, config.data, normalizedFamily, rules));
  }
  return <main className="tool-page">
    <header className="tool-heading"><div><h1>生图测试</h1><p>独立推理任务</p></div><button type="button" onClick={refresh} disabled={status.isFetching || images.isFetching}><RefreshCw size={16} />刷新</button></header>
    <QueryFeedback query={status} label="生图状态" hasData={Boolean(status.data)} />
    {rules.status === "loading" && <p role="status" className="tool-muted">正在读取模型能力，读取完成前无法启动生图测试。</p>}
    {capabilities.error && <p role="alert" className="tool-error">模型能力读取失败：{capabilities.error.message}</p>}
    {notice && <p role="status" className="tool-notice">{notice}</p>}
    {[start.error, stop.error, remove.error].filter(Boolean).map((error, index) => <p role="alert" className="tool-error" key={index}>{error!.message}</p>)}
    <section className="tool-section" data-guide="image-status"><div className="tool-section-head"><h2>任务状态</h2><strong>{status.data?.status || "读取中"}</strong></div>
      {status.data?.error && <p role="alert" className="tool-error">{status.data.error}</p>}
      <div className="tool-grid"><div className="tool-metric"><strong>{status.data?.output_count ?? 0}</strong><span>输出图片</span></div><div className="tool-metric"><strong>{status.data?.started_at_text || "—"}</strong><span>开始时间</span></div><div className="tool-metric"><strong>{status.data?.output_dir || "—"}</strong><span>输出目录</span></div></div>
      {status.data?.logs?.length ? <details><summary>运行日志</summary><pre className="tool-log">{status.data.logs.join("\n")}</pre></details> : null}
    </section>
    <section className="tool-section" data-guide="image-parameters"><h2>生成参数</h2><form onSubmit={submit}>
      {draftIssues.length > 0 && <div role="alert" className="tool-error">{draftIssues.map((issue) => <p key={issue}>{issue}</p>)}</div>}
      <div className="tool-grid">
        <label className="tool-field">训练配置<select value={filePath} onChange={(event) => changeConfiguration(event.target.value)} required><option value="">选择已保存配置</option>{filePath && !files.some((file) => file.path === filePath) && <option value={filePath}>{filePath}</option>}{files.map((file) => <option key={file.path} value={file.path}>{file.label || file.path}</option>)}</select></label>
        <label className="tool-field">预设<select value={preset} onChange={(event) => changePreset(event.target.value)}>{(presets.data?.length ? presets.data : ["default"]).map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="tool-field tool-field-wide">正向提示词<textarea rows={3} value={draft.prompt} onChange={(event) => update("prompt", event.target.value)} required /></label>
        <label className="tool-field tool-field-wide">负向提示词<textarea rows={2} value={draft.negative_prompt} onChange={(event) => update("negative_prompt", event.target.value)} /></label>
        {([ ["width", "宽度"], ["height", "高度"], ["infer_steps", "采样步数"], ["guidance_scale", "CFG"], ["seed", "种子"], ["lora_multiplier", "LoRA 强度"] ] as const).map(([key, label]) => <label className="tool-field" key={key}>{label}<input type="number" min={key === "seed" ? undefined : 0} step={["guidance_scale", "lora_multiplier"].includes(key) ? "0.1" : "1"} value={draft[key]} onChange={(event) => update(key, event.target.value)} /></label>)}
        <label className="tool-field">采样器<select value={effectiveOptions.sampler} disabled={rules.status !== "ready" || (rules.samplers.length <= 1 && rules.samplers.includes(effectiveOptions.sampler))} onChange={(event) => update("sampler", event.target.value)}>{optionsWithCurrent(rules.samplers, effectiveOptions.sampler).map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="tool-field">注意力后端<select value={effectiveOptions.attn_mode} disabled={rules.status !== "ready"} onChange={(event) => update("attn_mode", event.target.value)}>{optionsWithCurrent(rules.attentionModes, effectiveOptions.attn_mode).map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="tool-field">推理精度<select value={effectiveOptions.runtime_dtype} disabled={rules.status !== "ready" || (runtimeDtypes.length <= 1 && (runtimeDtypes as readonly string[]).includes(effectiveOptions.runtime_dtype))} onChange={(event) => update("runtime_dtype", event.target.value)}>{optionsWithCurrent(runtimeDtypes, effectiveOptions.runtime_dtype).map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="tool-field">文本编码器精度<select value={effectiveOptions.text_encoder_dtype} disabled={rules.status !== "ready"} onChange={(event) => update("text_encoder_dtype", event.target.value)}>{optionsWithCurrent(rules.supportedTextEncoderDtypes, effectiveOptions.text_encoder_dtype).map((value) => <option key={value}>{value}</option>)}</select></label>
        {rules.supportsReferenceEdit && <label className="tool-field">Qwen 任务<select value={effectiveQwenTask} onChange={(event) => update("qwen_image_2_1_task", event.target.value)}>
          <option value="t2i">文生图</option><option value="edit">参考图编辑</option>
        </select></label>}
        {isReferenceEdit && <div className="tool-field-wide">
          <SampleReferenceInput value={draft.reference_images} disabled={Boolean(status.data?.running)}
            onChange={(paths) => setDraft((current) => ({ ...current, reference_images: paths }))}
            onBusyChange={setRefBusy} maxReferences={rules.maxReferences} />
          {referenceIssue && <p role="alert" className="tool-error">{referenceIssue}</p>}
        </div>}
        {textEncoderQuantization && <label className="tool-field">{textEncoderQuantization.label}<select value={draft.moss_te_quantization} onChange={(event) => update("moss_te_quantization", event.target.value)}>
          {optionsWithCurrent(textEncoderQuantization.options, draft.moss_te_quantization).map((value) => (
            <option key={value} disabled={!textEncoderQuantization.options.includes(value)}>{value}</option>
          ))}
        </select></label>}
        <label className="tool-field">GPU<select value={draft.gpu_index} onChange={(event) => update("gpu_index", event.target.value)}><option value="">自动</option>{draft.gpu_index && !selectedGpuExists && <option value={draft.gpu_index}>GPU {draft.gpu_index}（不可用）</option>}{gpus.data?.gpus?.map((gpu, index) => <option key={index} value={String(gpu.index ?? index)}>{String(gpu.name || `GPU ${index}`)}</option>)}</select></label>
        <label className="tool-field tool-field-wide">LoRA 权重路径<input list="image-test-weights" disabled={!rules.supportsLora} value={rules.supportsLora ? draft.weight_path : ""} onChange={(event) => update("weight_path", event.target.value)} placeholder={rules.supportsLora ? "可选；从列表选择或输入路径" : "当前模型族暂不支持加载 LoRA"} /><datalist id="image-test-weights">{weights.data?.weights?.map((weight) => <option value={weight.abs_path || weight.file} key={weight.file}>{weight.name}</option>)}</datalist></label>
      </div><div className="tool-row" style={{ marginTop: 16 }}><button type="submit" disabled={startBlocked}><Play size={16} />{start.isPending ? "启动中" : "开始生成"}</button><button type="button" disabled={!status.data?.running || stop.isPending} onClick={() => stop.mutate()}><Square size={16} />停止</button></div>
      {(gpus.error || gpus.data?.stale) && <p role="alert" className="tool-error">GPU 列表读取失败：{gpus.error?.message || "采样未更新"} <button type="button" disabled={gpus.isFetching} onClick={() => void refreshGpus()}>重试</button></p>}{gpuBlocked && !gpus.error && <p role="alert" className="tool-error">GPU 状态未验证或所选 GPU 不可用；请刷新 GPU 列表后选择有效 GPU 或自动模式。</p>}
      {config.error && <p role="alert" className="tool-error">配置读取失败：{config.error.message}</p>}{groups.error && <p role="alert" className="tool-error">配置列表读取失败：{groups.error.message}</p>}
    </form></section>
    <section className="tool-section" data-guide="image-output"><div className="tool-section-head"><h2>输出图片</h2><label className="tool-field">时间范围<select value={days} onChange={(event) => setDays(event.target.value as ImageTestHistoryRange)}>{IMAGE_TEST_HISTORY_RANGES.map((value) => <option key={value} value={value}>{value === "all" ? "全部" : `近 ${value} 天`}</option>)}</select></label></div>
      <QueryFeedback query={images} label="输出图片" hasData={Boolean(images.data)} />{images.data && !images.data.images.length && <p className="tool-muted">{images.data.message || "暂无图片"}</p>}
      <div className="tool-gallery">{images.data?.images?.map((image) => <figure key={image.file}><a href={image.url} target="_blank" rel="noreferrer"><img src={image.url} alt={image.name} loading="lazy" /></a><figcaption>{image.name}<small>{image.mtime_text}</small><button type="button" title="删除图片" aria-label={`删除 ${image.name}`} disabled={remove.isPending} onClick={() => { void confirm({ title: "永久删除图片？", message: `永久删除 ${image.name}？`, confirmLabel: "确认删除", danger: true }).then((ok) => { if (ok) remove.mutate([image.file]); }); }}><Trash2 size={14} /></button></figcaption></figure>)}</div>
    </section>
  </main>;
}
