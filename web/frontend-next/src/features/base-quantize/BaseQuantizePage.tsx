import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, RefreshCw, SlidersHorizontal } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { QueryFeedback } from "../../components/QueryFeedback";
import {
  baseQuantizeKeys,
  collectHessian,
  fetchBaseQuantCatalog,
  fetchBaseQuantStatus,
  fetchGpus,
  fetchQuantizeModelConfigs,
  planQuantization,
  startQuantization,
  stopQuantization,
  suggestHessianDir,
  suggestQuantizeOutput,
  verifyQuantization,
  type BaseQuantStatusResponse,
} from "./api";
import { QuantizeForm, type QuantizeDraft } from "./QuantizeForm";
import { QuantizeStatusPanel } from "./QuantizeStatusPanel";
import { normalizeQuantizeGpus } from "./quantizeHelpers";
import "../tools.css";
import "./BaseQuantizePage.css";

const GPU_STORAGE_KEY = "dragon-next.base-quantize-gpu.v1";

function readSavedGpuIndex(): number | null {
  try {
    const raw = localStorage.getItem(GPU_STORAGE_KEY);
    if (raw == null || raw === "" || !/^\d+$/.test(raw)) return null;
    return Number.parseInt(raw, 10);
  } catch {
    return null;
  }
}

export function BaseQuantizePage() {
  const queryClient = useQueryClient();
  const [selectedGpuIndex, setSelectedGpuIndex] = useState<number | null>(readSavedGpuIndex);
  const forceGpuRefresh = useRef(false);

  const catalog = useQuery({
    queryKey: baseQuantizeKeys.catalog,
    queryFn: ({ signal }) => fetchBaseQuantCatalog(signal),
    retry: false,
  });

  const configs = useQuery({
    queryKey: baseQuantizeKeys.models,
    queryFn: ({ signal }) => fetchQuantizeModelConfigs(signal),
    retry: false,
  });

  const gpusQuery = useQuery({
    queryKey: baseQuantizeKeys.gpus,
    queryFn: ({ signal }) => {
      const force = forceGpuRefresh.current;
      forceGpuRefresh.current = false;
      return fetchGpus(signal, force);
    },
    retry: false,
  });

  const status = useQuery({
    queryKey: baseQuantizeKeys.status,
    queryFn: ({ signal }) => fetchBaseQuantStatus(signal),
    refetchInterval: (query) => (query.state.data?.running ? 1500 : 10000),
    retry: false,
  });

  const gpus = useMemo(
    () => (gpusQuery.error || gpusQuery.data?.stale ? [] : normalizeQuantizeGpus(gpusQuery.data?.gpus)),
    [gpusQuery.data, gpusQuery.error],
  );

  useEffect(() => {
    if (!gpus.length) return;
    if (selectedGpuIndex != null && gpus.some((gpu) => gpu.index === selectedGpuIndex)) return;
    const best = gpus.reduce((a, b) => ((b.memoryTotalGb ?? 0) > (a.memoryTotalGb ?? 0) ? b : a), gpus[0]);
    setSelectedGpuIndex(best.index);
  }, [gpus, selectedGpuIndex]);

  useEffect(() => {
    if (selectedGpuIndex == null) return;
    try {
      localStorage.setItem(GPU_STORAGE_KEY, String(selectedGpuIndex));
    } catch {
      /* Storage may be unavailable. */
    }
  }, [selectedGpuIndex]);

  const applyStatusSnapshot = (data: BaseQuantStatusResponse) => {
    queryClient.setQueryData(baseQuantizeKeys.status, data);
    void queryClient.invalidateQueries({ queryKey: baseQuantizeKeys.catalog });
  };

  const plan = useMutation({
    mutationFn: planQuantization,
    onSuccess: applyStatusSnapshot,
  });

  const start = useMutation({
    mutationFn: (draft: QuantizeDraft) =>
      startQuantization({
        format: draft.format,
        family: draft.family,
        source: draft.source,
        params: draft.params,
        output: draft.output,
        auto_verify: draft.auto_verify,
        gpu_index: draft.gpu_index,
        cpu_priority: draft.cpu_priority,
      }),
    onSuccess: applyStatusSnapshot,
  });

  const verify = useMutation({
    mutationFn: (draft: QuantizeDraft) =>
      verifyQuantization({
        format: draft.format,
        family: draft.family,
        output: draft.output,
        source: draft.source || null,
      }),
    onSuccess: applyStatusSnapshot,
  });

  const stop = useMutation({
    mutationFn: stopQuantization,
    onSuccess: applyStatusSnapshot,
  });

  const suggest = useMutation({ mutationFn: suggestQuantizeOutput, retry: false });
  const suggestHessian = useMutation({ mutationFn: suggestHessianDir, retry: false });
  const suggestion = suggest.data ?? null;
  const hessianSuggestion = suggestHessian.data ?? null;

  const collectHessianJob = useMutation({
    mutationFn: collectHessian,
    onSuccess: applyStatusSnapshot,
  });

  const refreshGpus = () => {
    forceGpuRefresh.current = true;
    void gpusQuery.refetch();
  };

  const running = Boolean(status.data?.running);
  const busy =
    running ||
    plan.isPending ||
    start.isPending ||
    verify.isPending ||
    stop.isPending ||
    collectHessianJob.isPending;

  const errors = [
    configs.error,
    suggest.error,
    suggestHessian.error,
    collectHessianJob.error,
    plan.error,
    start.error,
    verify.error,
    stop.error,
    status.error,
  ].filter(Boolean);

  return (
    <main className="tool-page bq-page">
      <header className="tool-heading" data-tour="base-quantize-header">
        <div>
          <h1>基座量化</h1>
          <p>离线压缩原始 BF16 底模并做完整性校验，导出后回到「训练配置 → 显存优化」配合离线量化预设使用</p>
        </div>
        <div className="tool-row">
          <Link to="/training" state={{ trainingView: "memory" }} className="bq-header-link">
            <SlidersHorizontal size={14} aria-hidden="true" />
            <span>显存优化配置</span>
            <ArrowRight size={13} aria-hidden="true" />
          </Link>
          <button
            type="button"
            className="bq-refresh-btn"
            onClick={() => {
              void catalog.refetch();
              void status.refetch();
              void configs.refetch();
              refreshGpus();
            }}
          >
            <RefreshCw size={15} aria-hidden="true" />
            刷新
          </button>
        </div>
      </header>

      <QueryFeedback query={catalog} label="量化目录" hasData={Boolean(catalog.data)} />

      {catalog.data && (
        <div className="bq-columns">
          <QuantizeForm
            formats={catalog.data.formats}
            families={catalog.data.families}
            configs={
              configs.data?.items.map((item) => ({
                id: item.id,
                name: item.name,
                model_family: item.model_family,
                pretrained_model_name_or_path: item.pretrained_model_name_or_path,
              })) || []
            }
            gpus={gpus}
            gpuLoading={gpusQuery.isPending}
            gpuError={gpusQuery.error ? gpusQuery.error.message : null}
            gpuStale={Boolean(gpusQuery.data?.stale)}
            selectedGpuIndex={selectedGpuIndex}
            onSelectGpu={setSelectedGpuIndex}
            onRefreshGpus={refreshGpus}
            logicalCores={catalog.data.cpu_info?.logical_cores || 8}
            gpuBusy={catalog.data.gpu_busy}
            busyReason={catalog.data.gpu_busy_reason}
            running={running}
            busy={busy}
            stopPending={stop.isPending}
            suggestPending={suggest.isPending}
            suggestion={suggestion}
            hessianSuggestPending={suggestHessian.isPending}
            hessianSuggestion={hessianSuggestion}
            onClearSuggestion={(target) => {
              if (target !== "hessian") suggest.reset();
              if (target !== "output") suggestHessian.reset();
            }}
            onSuggest={(draft) =>
              suggest.mutate({
                format: draft.format,
                family: draft.family,
                source: draft.source,
                params: draft.params,
              })
            }
            onSuggestHessian={(payload) => suggestHessian.mutate(payload)}
            onCollectHessian={(payload) => collectHessianJob.mutate(payload)}
            onPlan={(draft) =>
              plan.mutate({
                format: draft.format,
                family: draft.family,
                source: draft.source,
                params: draft.params,
                gpu_index: draft.gpu_index,
                cpu_priority: draft.cpu_priority,
              })
            }
            onStart={(draft) => start.mutate(draft)}
            onVerify={(draft) => verify.mutate(draft)}
            onStop={() => stop.mutate()}
          />
          <QuantizeStatusPanel status={status.data} />
        </div>
      )}

      {errors.map((error, index) => (
        <p role="alert" className="tool-error" key={index}>
          {error!.message}
        </p>
      ))}

      {suggestion && !suggestion.enough_space && (
        <p role="alert" className="tool-error">
          估算空间不足，请确认目标磁盘容量。
        </p>
      )}

      {hessianSuggestion && !hessianSuggestion.enough_space && (
        <p role="alert" className="tool-error">
          Hessian 采集目录磁盘可用空间不足，请切换磁盘或过滤模块。
        </p>
      )}
    </main>
  );
}
