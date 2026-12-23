import { useMutation } from "@tanstack/react-query";
import { useEffect, type FormEvent } from "react";
import { createPortal } from "react-dom";
import { CommandDialog } from "../../components/CommandDialog";
import { linkedTrainingPatch, sameTrainingValue, type TrainingDraft } from "./trainingForm";
import type { useTrainingWorkspace } from "./useTrainingWorkspace";
import { plannerWorkload, planVram, type VramPlanResponse, type VramRecommendation } from "./vramPlannerApi";
import "./TrainingVramPlanner.css";

type PlannerState = Pick<ReturnType<typeof useTrainingWorkspace>,
  "draft" | "mergedConfig" | "changes" | "setDraft" | "setNotice" | "locked" | "busy" | "patch"
>;

const tiers = {
  recommended_fastest: "速度优先",
  balanced: "均衡",
  low_vram_prequantized: "低显存预量化",
  best_effort_exceeds_budget: "超出预算",
};

function VramCard({ profile, current, disabled, onApply }: {
  profile: VramRecommendation;
  current: Record<string, unknown>;
  disabled: boolean;
  onApply: (profile: VramRecommendation) => void;
}) {
  const { breakdown, compat, config_patch: patch } = profile;
  const differences = Object.entries(patch).filter(([key, value]) =>
    !sameTrainingValue(current[key] as TrainingDraft[string], value, typeof value === "number" ? "number" : undefined),
  );
  return (
    <article className="vram-card" data-fits={profile.fits_vram} aria-label={profile.label}>
      <header>
        <span className="vram-tier">{tiers[profile.tier]}</span>
        <h3>{profile.label}</h3>
      </header>
      <dl className="vram-metrics">
        <div><dt>预计峰值</dt><dd>{profile.estimated_peak_vram_gib} GiB</dd></div>
        <div><dt>预算余量</dt><dd>{profile.headroom_gib} GiB</dd></div>
        <div><dt>相对速度</dt><dd>{profile.estimated_relative_speed}×</dd></div>
      </dl>
      {!profile.fits_vram && <p className="vram-warning">预计超出可用预算，训练可能显存不足。</p>}
      <details>
        <summary>显存构成 · {profile.quant_mode}</summary>
        <p>常驻权重 {breakdown.resident_weights_gib} GiB，激活与状态 {breakdown.activations_and_state_gib} GiB。</p>
        <p>常驻 {breakdown.resident_blocks} 个块，每块 {breakdown.per_block_resident_gib} GiB。</p>
      </details>
      <div className="vram-diff">
        <strong>{differences.length ? `草稿差异（${differences.length}）` : "与当前草稿一致"}</strong>
        {differences.map(([key, value]) => (
          <div key={key}>
            <code>{key}</code>
            <span>{current[key] == null || current[key] === "" ? "未设置" : String(current[key])} → <b>{String(value)}</b></span>
          </div>
        ))}
      </div>
      {profile.prequantized_format && <p>需自行选择 {profile.prequantized_format} 权重文件。</p>}
      {profile.notes.map((note) => <p key={note}>{note}</p>)}
      {compat.warnings.length > 0 && <p>兼容警告码：{compat.warnings.join("、")}</p>}
      {compat.relaxed.length > 0 && <p>已放宽的检查：{compat.relaxed.join("、")}</p>}
      <button type="button" disabled={disabled || !compat.ok} onClick={() => onApply(profile)}>应用到草稿</button>
    </article>
  );
}

function HardwareSummary({ plan, manual }: { plan: VramPlanResponse; manual: boolean }) {
  const { hardware, workload } = plan;
  return (
    <section className="vram-hardware" aria-label="硬件与预算">
      <strong>{manual ? "手动指定显存" : "本机 GPU 探测"} · {plan.display_name} · {workload.resolution} px · 批量 {workload.batch_size} · LoRA Rank {workload.lora_rank}{workload.task && ` · ${workload.task}`}</strong>
      <dl className="vram-metrics">
        <div><dt>总显存</dt><dd>{hardware.vram_gib} GiB</dd></div>
        <div><dt>预留显存</dt><dd>{hardware.reserve_gib} GiB</dd></div>
        <div><dt>可用预算</dt><dd>{hardware.usable_vram_gib} GiB</dd></div>
        <div><dt>SM</dt><dd>{hardware.sm.join(".")}</dd></div>
        <div><dt>BF16</dt><dd>{hardware.supports_bf16 ? "支持" : "不支持"}</dd></div>
      </dl>
      {manual && <p>无法探测本机 GPU 时，后端按 SM 8.6 估算。</p>}
    </section>
  );
}

export function TrainingVramPlanner({ state, onClose }: { state: PlannerState; onClose: () => void }) {
  const { draft, mergedConfig, changes, locked, busy, patch } = state;
  const workload = plannerWorkload(draft, mergedConfig);
  const { mutate, reset, data, error, isPending, variables } = useMutation({ mutationFn: planVram, retry: false });
  useEffect(() => reset(), [draft, mergedConfig, reset]);

  function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const vram = form.get("vram_gib");
    mutate({
      ...workload,
      vram_gib: vram ? Number(vram) : undefined,
      include_prequantized: form.has("include_prequantized"),
      include_experimental: form.has("include_experimental"),
      base_config: { ...mergedConfig, ...changes },
    });
  }

  function apply(profile: VramRecommendation) {
    state.setDraft((previous) => ({ ...previous, ...profile.config_patch }));
    state.setNotice(`已将「${profile.label}」应用到草稿，未保存配置，未启动训练。`);
    onClose();
  }

  const current = { ...mergedConfig, ...draft };
  return createPortal(
    <CommandDialog title="显存规划" onClose={onClose} backdropClassName="vram-backdrop">
      <div className="vram-planner">
        <p>当前草稿 · {workload.model_family} · {workload.resolution} px · 批量 {workload.batch_size} · LoRA Rank {workload.lora_rank}{workload.task && ` · ${workload.task}`}</p>
        <form onSubmit={generate} onChange={reset}>
          <fieldset disabled={isPending || busy || Boolean(patch.error)}>
            <label>总显存（GiB）<input type="number" name="vram_gib" min="0.01" step="any" placeholder="留空自动探测" /></label>
            <label><input type="checkbox" name="include_prequantized" defaultChecked />包含预量化方案</label>
            <label><input type="checkbox" name="include_experimental" />包含实验方案</label>
            <button type="submit" className="primary-command">{isPending ? "正在测算…" : "生成推荐方案"}</button>
          </fieldset>
        </form>
        <p>{locked ? "配置只读，可测算。请克隆为可编辑配置后再应用。" : "方案仅供估算。应用只更新草稿，不会自动保存或启动训练。"}</p>
        {(patch.error || error) && <p className="form-error" role="alert">{patch.error || error?.message}</p>}
        {data && <>
          <HardwareSummary plan={data} manual={variables.vram_gib !== undefined} />
          {data.recommendations.length === 0 && <p role="status">没有通过兼容检查的方案。</p>}
          <div className="vram-cards">
            {data.recommendations.map((profile) => (
              <VramCard key={profile.id} current={current}
                profile={{ ...profile, config_patch: linkedTrainingPatch(draft, profile.config_patch) }}
                disabled={locked || busy || Boolean(patch.error)} onApply={apply} />
            ))}
          </div>
          {data.rejected_count > 0 && <details>
            <summary>被拒候选（{data.rejected_count}）</summary>
            {data.rejected.map(({ id, reason }) => <p key={id}><code>{id}</code> · {reason}</p>)}
          </details>}
        </>}
      </div>
    </CommandDialog>, document.body,
  );
}
