import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { QueryFeedback } from "../../components/QueryFeedback";
import { baseQuantizeKeys, fetchBaseQuantCatalog, fetchBaseQuantStatus, fetchQuantizeModelConfigs, planQuantization, startQuantization, stopQuantization, suggestQuantizeOutput, verifyQuantization } from "./api";
import { QuantizeForm, type QuantizeDraft } from "./QuantizeForm";
import { QuantizeStatusPanel } from "./QuantizeStatusPanel";
import "../tools.css";
import "./BaseQuantizePage.css";

export function BaseQuantizePage() {
  const [suggestion, setSuggestion] = useState<Awaited<ReturnType<typeof suggestQuantizeOutput>> | null>(null);
  const catalog = useQuery({ queryKey: baseQuantizeKeys.catalog, queryFn: ({ signal }) => fetchBaseQuantCatalog(signal), retry: false });
  const configs = useQuery({ queryKey: baseQuantizeKeys.models, queryFn: ({ signal }) => fetchQuantizeModelConfigs(signal), retry: false });
  const status = useQuery({ queryKey: baseQuantizeKeys.status, queryFn: ({ signal }) => fetchBaseQuantStatus(signal), refetchInterval: (query) => query.state.data?.running ? 1500 : 10000, retry: false });
  const plan = useMutation({ mutationFn: planQuantization, onSuccess: () => void status.refetch() });
  const start = useMutation({ mutationFn: (draft: QuantizeDraft) => startQuantization({ ...draft, output: draft.output, auto_verify: draft.auto_verify }), onSuccess: () => void status.refetch() });
  const verify = useMutation({ mutationFn: (draft: QuantizeDraft) => verifyQuantization({ format: draft.format, family: draft.family, output: draft.output, source: draft.source || null }), onSuccess: () => void status.refetch() });
  const stop = useMutation({ mutationFn: stopQuantization, onSuccess: () => void status.refetch() });
  const suggest = useMutation({ mutationFn: suggestQuantizeOutput, onSuccess: (data) => { setSuggestion(data); } });
  const visibleStatus = status.data?.running ? status.data : [stop.data, verify.data, start.data, plan.data].find((item) => item?.running) || [stop.data, verify.data, start.data, plan.data].find(Boolean) || status.data;
  return <main className="tool-page bq-page">
    <header className="tool-heading" data-tour="base-quantize-header"><div><h1>基座量化</h1><p>生成并校验模型量化权重</p></div><button type="button" onClick={() => { void catalog.refetch(); void status.refetch(); void configs.refetch(); }}>刷新</button></header>
    <QueryFeedback query={catalog} label="量化目录" hasData={Boolean(catalog.data)} />
    {catalog.data && <div className="bq-columns"><QuantizeForm formats={catalog.data.formats} families={catalog.data.families} configs={configs.data?.items.map((item) => ({ id: item.id, name: item.name, model_family: item.model_family, pretrained_model_name_or_path: item.pretrained_model_name_or_path })) || []} gpuBusy={catalog.data.gpu_busy} busyReason={catalog.data.gpu_busy_reason} running={Boolean(status.data?.running)} suggestion={suggestion} onSuggest={(draft) => suggest.mutate({ format: draft.format, family: draft.family, source: draft.source, params: draft.params })} onPlan={(draft) => plan.mutate({ format: draft.format, family: draft.family, source: draft.source, params: draft.params })} onStart={(draft) => start.mutate(draft)} onVerify={(draft) => verify.mutate({ ...draft, output: draft.output })} onStop={() => stop.mutate()} /><QuantizeStatusPanel status={visibleStatus} /></div>}
    {[configs.error, suggest.error, plan.error, start.error, verify.error, stop.error, status.error].filter(Boolean).map((error, index) => <p role="alert" className="tool-error" key={index}>{error!.message}</p>)}
    {suggestion && !suggestion.enough_space && <p role="alert" className="tool-error">估算空间不足，请确认目标磁盘容量。</p>}
  </main>;
}
