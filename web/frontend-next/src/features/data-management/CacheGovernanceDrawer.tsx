import { useMutation } from "@tanstack/react-query";
import { ScanSearch, Trash2 } from "lucide-react";
import { useState } from "react";
import { CommandDialog } from "../../components/CommandDialog";
import { auditCache, cleanupCache, previewCacheCleanup } from "./cacheAuditApi";
import {
  CACHE_STATUSES, type CacheAuditRequest, type CacheAuditResult,
  type CacheCleanupPlan, type CacheFamily, type CacheItem, type CleanupCategory,
} from "./cacheAuditTypes";
import type { DataRoot } from "./dataManagementTypes";
import { formatBytes } from "./format";
import {
  modelFamilyCacheConstraints,
  modelFamilyCapabilities,
  modelFamilyCapability,
} from "../training-config/domain/model-family.js";
import "./CacheGovernanceDrawer.css";

const allowedCacheRoots = new Set(["project-output", "training-runs"]);
const preferredRoots = ["postprocessed-dataset", "dataset-cache", "post-image-dataset", "image-dataset", "project-output"];
const categories: CleanupCategory[] = ["schema_drifted", "foreign_family", "orphan_no_image"];

type Draft = {
  rootId: string;
  path: string;
  family: CacheFamily;
  imageRoot: string;
  imagePath: string;
  quantization: NonNullable<CacheAuditRequest["moss_te_quantization"]>;
  tokenLimit: string;
};

function cacheFamilyOptions() {
  return modelFamilyCapabilities()
    .map((capability) => ({
      id: capability.name,
      label: capability.display_name || capability.name,
    }))
    .filter(({ id }) => id);
}

function cacheFamilyLabel(family: string) {
  const capability = modelFamilyCapability(family);
  return capability?.display_name || family;
}

function cacheControlFamilyLabel(family: string) {
  return cacheFamilyLabel(family).replace(/-Image$/, "");
}

function initialDraft(roots: DataRoot[]): Draft {
  const preferred = preferredRoots.find((id) => roots.some((root) => root.id === id));
  return {
    rootId: preferred ?? roots[0]?.id ?? "", path: "", family: cacheFamilyOptions()[0]?.id ?? "",
    imageRoot: "", imagePath: "", quantization: "nf4", tokenLimit: "",
  };
}

function buildRequest(draft: Draft): CacheAuditRequest {
  const request: CacheAuditRequest = {
    root_id: draft.rootId, path: draft.path.trim(), model_family: draft.family,
  };
  if (draft.imageRoot) {
    request.image_root_id = draft.imageRoot;
    request.image_path = draft.imagePath.trim();
  }
  const cacheConstraints = modelFamilyCacheConstraints(draft.family);
  if (
    cacheConstraints.supportsTextCacheQuantization
    && cacheConstraints.textCacheQuantizationVariants.length > 0
  ) {
    request.moss_te_quantization = draft.quantization;
  }
  if (cacheConstraints.supportsTextCacheTokenLimit && draft.tokenLimit) {
    request.moss_max_token_length = Number(draft.tokenLimit);
  }
  return request;
}

function ScopeFields({ roots, draft, update, invalidLimit }: {
  roots: DataRoot[];
  draft: Draft;
  update: (patch: Partial<Draft>) => void;
  invalidLimit: boolean;
}) {
  const familyCapability = modelFamilyCapability(draft.family);
  const cacheConstraints = modelFamilyCacheConstraints(draft.family);
  const quantizationOptions = cacheConstraints.textCacheQuantizationVariants;
  const familyLabel = cacheControlFamilyLabel(familyCapability?.name || draft.family || "未知模型族");
  const options = roots.map((root) => <option key={root.id} value={root.id}>
    {root.label} · {root.path}
  </option>);
  return <fieldset className="cache-scope">
    <legend>巡检范围</legend>
    <label>缓存根目录
      <select value={draft.rootId} onChange={(event) => update({ rootId: event.target.value, path: "" })}>
        {!roots.some((root) => root.id === draft.rootId) && <option value={draft.rootId}>请选择可用目录</option>}
        {options}
      </select>
    </label>
    <label>缓存相对子路径（可选）
      <input value={draft.path} placeholder="留空巡检整个目录" maxLength={1024}
        onChange={(event) => update({ path: event.target.value })} />
    </label>
    <label>当前模型族
      <select value={draft.family} onChange={(event) => update({ family: event.target.value as CacheFamily })}>
        {cacheFamilyOptions().map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
      </select>
    </label>
    {quantizationOptions.length > 0 && <>
      <label>{familyLabel} 文本编码器量化
        <select value={draft.quantization} onChange={(event) => update({ quantization: event.target.value as Draft["quantization"] })}>
          {quantizationOptions.map((option) => <option key={option} value={option}>{option === "w4a8" ? "ComfyUI W4A8" : option.toUpperCase()}</option>)}
        </select>
      </label>
    </>}
    {cacheConstraints.supportsTextCacheTokenLimit && <>
      <label>{familyLabel} 最大 Token 长度（可选）
        <input inputMode="numeric" value={draft.tokenLimit} aria-invalid={invalidLimit} placeholder="留空不校验长度"
          onChange={(event) => update({ tokenLimit: event.target.value })} />
      </label>
      {invalidLimit && <p role="alert">最大 Token 长度须为正整数。</p>}
    </>}
    <label>源图对照目录（可选）
      <select value={draft.imageRoot} onChange={(event) => update({ imageRoot: event.target.value, imagePath: "" })}>
        <option value="">不检查源图是否缺失</option>
        {options}
      </select>
    </label>
    {draft.imageRoot && <label>源图相对子路径（可选）
      <input value={draft.imagePath} placeholder="留空使用整个源图目录" maxLength={1024}
        onChange={(event) => update({ imagePath: event.target.value })} />
    </label>}
  </fieldset>;
}

function CacheFiles({ items, label }: { items: CacheItem[]; label: string }) {
  if (!items.length) return <p>没有匹配的缓存文件。</p>;
  return <ul className="cache-files" aria-label={label}>
    {items.map((item) => <li key={item.path}>
      <strong>{item.path}</strong>
      <span>{formatBytes(item.size_bytes)}</span>
      <small>{cacheFamilyLabel(item.family)} · {item.kind} · {CACHE_STATUSES[item.status]}
        {item.reason !== "ok" && ` · ${item.reason}`}</small>
    </li>)}
  </ul>;
}

function AuditReport({ result }: { result: CacheAuditResult }) {
  return <section aria-label="巡检结果">
    <h3>巡检结果</h3>
    <div className="cache-summary" role="status">
      <strong>共 {result.total_cache_files} 个文件 · {formatBytes(result.total_cache_bytes)}</strong>
      <span>可清理 {result.reclaimable_count} 个 · {formatBytes(result.reclaimable_bytes)}</span>
    </div>
    <div className="cache-distribution">
      <dl aria-label="按状态分布">
        {Object.entries(result.by_status).map(([status, bucket]) => <div key={status}>
          <dt>{CACHE_STATUSES[status as keyof typeof CACHE_STATUSES]}</dt>
          <dd>{bucket.count} 个 · {formatBytes(bucket.bytes)}</dd>
        </div>)}
      </dl>
      <dl aria-label="按模型族分布">
        {Object.entries(result.by_family).map(([family, bucket]) => bucket ? <div key={family}>
          <dt>{cacheFamilyLabel(family)}</dt>
          <dd>{bucket.count} 个 · {formatBytes(bucket.bytes)}</dd>
        </div> : null)}
      </dl>
    </div>
    {result.truncated && <p role="status">巡检明细已截断，仅显示前 {result.items.length} 项。清理预览覆盖整个巡检范围。</p>}
    <CacheFiles items={result.items} label="巡检文件" />
  </section>;
}

function CleanupPreview({ plan, confirmed, setConfirmed, pending, submit }: {
  plan: CacheCleanupPlan;
  confirmed: boolean;
  setConfirmed: (value: boolean) => void;
  pending: boolean;
  submit: () => void;
}) {
  const ready = !pending && plan.delete_count > 0 && plan.blocked.length === 0
    && Boolean(plan.plan_revision) && plan.expected_items.length === plan.delete_count
    && plan.items.length === plan.delete_count && plan.items.every((item, index) => item.path === plan.expected_items[index]);
  return <section aria-label="清理计划">
    <h3>清理计划</h3>
    <div className="cache-summary" role="status">
      <strong>待删除 {plan.delete_count} 个文件</strong>
      <span>预计释放 {formatBytes(plan.reclaimable_bytes)}</span>
    </div>
    <small>计划版本 <code>{plan.plan_revision}</code></small>
    {plan.blocked.length > 0 && <div role="alert">
      <strong>阻止清理（{plan.blocked.length} 项）</strong>
      <ul className="cache-blockers" aria-label="清理阻止项">
        {plan.blocked.map((item, index) => <li key={index}>{typeof item === "string" ? item
          : `${item.relative_path || item.name || item.path || "根目录"} · ${item.reason}`}</li>)}
      </ul>
    </div>}
    <CacheFiles items={plan.items} label="待删除文件" />
    <div className="cache-confirm">
      <label><input type="checkbox" checked={confirmed} disabled={!ready}
        onChange={(event) => setConfirmed(event.target.checked)} />我已核对并确认永久删除缓存</label>
      <button type="button" className="data-management-danger" disabled={!ready || !confirmed} onClick={submit}>
        <Trash2 size={16} />{pending ? "正在清理" : "确认永久删除缓存"}
      </button>
    </div>
  </section>;
}

export function CacheGovernanceDrawer({ roots, onClose, onCompleted }: {
  roots: DataRoot[];
  onClose: () => void;
  onCompleted: (message: string) => void;
}) {
  const available = roots.filter((root) => root.path && root.size_state !== "unavailable"
    && (/dataset|cache/.test(root.id) || allowedCacheRoots.has(root.id)));
  const [draft, setDraft] = useState(() => initialDraft(available));
  const [selected, setSelected] = useState<CleanupCategory[]>([]);
  const [confirmed, setConfirmed] = useState(false);
  const audit = useMutation({ mutationFn: auditCache, retry: false });
  const preview = useMutation({ mutationFn: previewCacheCleanup, retry: false });
  const cleanup = useMutation({
    mutationFn: cleanupCache,
    retry: false,
    onSuccess: (result) => {
      onCompleted(`已删除 ${result.deleted_count} 个缓存文件，释放 ${formatBytes(result.freed_bytes)}`);
      onClose();
    },
    onError: () => {
      setConfirmed(false);
      preview.reset();
    },
  });
  const root = available.find((item) => item.id === draft.rootId);
  const cacheConstraints = modelFamilyCacheConstraints(draft.family);
  const knownFamily = Boolean(modelFamilyCapability(draft.family));
  const invalidLimit = cacheConstraints.supportsTextCacheTokenLimit && draft.tokenLimit !== ""
    && (!/^[1-9]\d*$/.test(draft.tokenLimit) || !Number.isSafeInteger(Number(draft.tokenLimit)));
  const valid = Boolean(root && knownFamily && !invalidLimit
    && (!draft.imageRoot || available.some((item) => item.id === draft.imageRoot)));
  const busy = audit.isPending || preview.isPending || cleanup.isPending;
  const error = audit.error ?? preview.error ?? cleanup.error;

  function resetPlan() {
    preview.reset();
    cleanup.reset();
    setConfirmed(false);
  }

  return <CommandDialog title="模型族缓存体检" size="wide" onClose={onClose} busy={cleanup.isPending}>
    <div className="cache-governance">
      <fieldset className="cache-controls" disabled={cleanup.isPending}>
        <ScopeFields roots={available} draft={draft} invalidLimit={invalidLimit} update={(patch) => {
          resetPlan();
          audit.reset();
          setDraft({ ...draft, ...patch });
        }} />
        {!available.length && <p role="status">没有可用的数据集或缓存目录。</p>}
        <button type="button" disabled={!valid || busy} onClick={() => { resetPlan(); audit.mutate(buildRequest(draft)); }}>
          <ScanSearch size={16} />{audit.isPending ? "正在巡检" : "开始巡检"}
        </button>
        {root?.access === "cleanup" ? <fieldset className="cache-categories">
          <legend>可清理类别</legend>
          {categories.map((category) => <label key={category}>
            <input type="checkbox" checked={selected.includes(category)} onChange={(event) => {
              resetPlan();
              setSelected(event.target.checked ? [...selected, category] : selected.filter((item) => item !== category));
            }} />{CACHE_STATUSES[category]}
          </label>)}
          <p>其他模型族的缓存可能仍在使用。选择「缺少源图」前请核对源图目录。</p>
          <button type="button" disabled={!valid || !selected.length || busy} onClick={() => {
            resetPlan();
            preview.mutate({ ...buildRequest(draft), categories: selected });
          }}>{preview.isPending ? "正在预览" : "预览清理计划"}</button>
        </fieldset> : root && <p>该目录只读，仅支持巡检。</p>}
      </fieldset>
      <div className="cache-results">
        {error && <p role="alert">{error.message}</p>}
        {!error && !audit.data && !preview.data && <p role="status">{busy ? "正在扫描缓存文件…" : "选择目录和模型族后，开始巡检预处理缓存。"}</p>}
        {valid && root?.access === "cleanup" && preview.data && <CleanupPreview plan={preview.data} confirmed={confirmed}
          setConfirmed={setConfirmed} pending={cleanup.isPending}
          submit={() => cleanup.mutate({ request: preview.variables, plan: preview.data })} />}
        {audit.data && <AuditReport result={audit.data} />}
      </div>
    </div>
  </CommandDialog>;
}
