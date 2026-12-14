import { useState, type FormEvent } from "react";
import { CommandDialog } from "../../components/CommandDialog";
import { generateAnalysisDraft, type AnalysisDraft, type LayerAddress, type WeightResult } from "./api";
import { blockOf } from "./heatmap";

type Group = { result: WeightResult; branch: string; blocks: number[] };
export type Selection = { groups: Group[]; toggle: (result: WeightResult, branch: string, block: number) => void };

export function useBlockSelection(): Selection {
  const [groups, setGroups] = useState<Group[]>([]);
  function toggle(result: WeightResult, branch: string, block: number) {
    setGroups(current => {
      const group = current.find(item => item.result === result && item.branch === branch);
      if (!group) return [...current, { result, branch, blocks: [block] }];
      const blocks = group.blocks.includes(block) ? group.blocks.filter(value => value !== block)
        : [...group.blocks, block].sort((left, right) => left - right);
      return current.map(item => item === group ? { ...group, blocks } : item).filter(item => item.blocks.length);
    });
  }
  return { groups, toggle };
}

export function BlockCheckbox({ selection, result, row, label }: {
  selection: Selection; result: WeightResult; row: LayerAddress; label?: string;
}) {
  const block = blockOf(row);
  const branch = row.branch || "main";
  if (block == null) return null;
  const checked = selection.groups.some(group => group.result === result && group.branch === branch && group.blocks.includes(block));
  return <label className="weight-block-check"><input type="checkbox" checked={checked}
    onChange={() => selection.toggle(result, branch, block)} />{label || `${branch === "main" ? "" : `${branch} `}Block ${block}`}</label>;
}

export function GroupChecks({ selection, result, row, component }: {
  selection: Selection; result: WeightResult; row: LayerAddress & { label?: string }; component: boolean;
}) {
  if (!component) return <BlockCheckbox selection={selection} result={result} row={row} />;
  const blocks = new Map<string, LayerAddress>();
  for (const layer of result.layers) {
    if (layer.component === (row.component || row.label) && blockOf(layer) != null) blocks.set(`${layer.branch || "main"}-${blockOf(layer)}`, layer);
  }
  if (!blocks.size) return null;
  return <details><summary>选择 Block ({blocks.size})</summary>
    {Array.from(blocks, ([key, layer]) => <BlockCheckbox key={key} selection={selection} result={result} row={layer} />)}
  </details>;
}

function Snippet({ title, text }: { title: string; text: string }) {
  const [feedback, setFeedback] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setFeedback("已复制");
    } catch {
      setFeedback("剪贴板不可用，请选中上方片段手动复制。");
    }
  }
  if (!text) return null;
  return <><pre className="tool-log">{text}</pre><div className="tool-row">
    <button type="button" onClick={copy}>复制 {title}</button><span role="status">{feedback}</span>
  </div></>;
}

function DraftPreview({ draft }: { draft: AnalysisDraft }) {
  const { selective_lora: preset, training_override: override } = draft;
  return <>
    <h3>selective_lora · {preset.supported ? preset.preset_name : "当前模型不支持"}</h3>
    {(preset.scaling_note || preset.reason) && <p>{preset.scaling_note || preset.reason}</p>}
    {preset.supported && preset.cli_note && <p>{preset.cli_note}</p>}
    {preset.supported && <Snippet title="CLI" text={preset.explicit_cli_snippet || preset.cli_snippet || ""} />}
    <h3>训练覆盖 · TOML</h3>
    {override.notes.map((note, index) => <p key={index}>{note}</p>)}
    {override.toml_snippet && <Snippet title="TOML" text={override.toml_snippet} />}
  </>;
}

function DraftDialog({ groups, onClose }: { groups: Group[]; onClose: () => void }) {
  const [index, setIndex] = useState(0);
  const [draft, setDraft] = useState<AnalysisDraft>();
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const { result, branch, blocks } = groups[index];
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!result.model_family || pending) return;
    const fields = new FormData(event.currentTarget);
    setError("");
    setDraft(undefined);
    setPending(true);
    try {
      setDraft(await generateAnalysisDraft({
        model_family: result.model_family, num_blocks: result.summary.depth_profile?.total_blocks ?? null,
        selected_blocks: blocks, branches: [branch], strength: Number(fields.get("strength")),
        target_dim: Number(fields.get("target_dim")), target_lr: Number(fields.get("target_lr")),
      }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setPending(false);
    }
  }
  return <CommandDialog title="生成消融 / 调参草稿" onClose={onClose}>
    <form onSubmit={submit} onChange={() => { setDraft(undefined); setError(""); }}>
      {groups.length > 1 && <label>按权重和分支分别生成<select disabled={pending} value={index} onChange={event => setIndex(Number(event.target.value))}>
        {groups.map((group, position) => <option key={position} value={position}>{group.result.file.name} · {group.branch} · Block {group.blocks.join(", ")}</option>)}
      </select></label>}
      <p>{result.file.name} · {result.model_family || "模型族未知，无法生成草稿"} · {branch} · Block {blocks.join(", ")}</p>
      <fieldset className="tool-grid" disabled={pending}>
        <label className="tool-field">强度 strength<input name="strength" type="number" required min="0" max="2" step="any" defaultValue="1" /></label>
        <label className="tool-field">目标秩 target_dim<input name="target_dim" type="number" required min="1" defaultValue="16" /></label>
        <label className="tool-field">学习率 target_lr<input name="target_lr" type="number" required min="0" step="any" defaultValue="0.0001" /></label>
      </fieldset>
      <div className="tool-row weight-actions"><button type="submit" disabled={pending || !result.model_family}>{pending ? "生成中…" : "生成草稿"}</button>
        <small>仅预览配置，不会修改权重或启动训练。</small></div>
    </form>
    {error && <p role="alert" className="tool-error">{error}</p>}
    {draft && <DraftPreview draft={draft} />}
  </CommandDialog>;
}

export function DraftAction({ groups }: { groups: Group[] }) {
  const [open, setOpen] = useState(false);
  const count = groups.reduce((sum, group) => sum + group.blocks.length, 0);
  return <>
    <button type="button" disabled={!count} onClick={() => setOpen(true)}>生成消融 / 调参草稿</button>
    <small className="tool-muted">已选 {count} 个 Block{!count && "，可从热力图、Block 或组件表勾选"}</small>
    {open && count > 0 && <DraftDialog groups={groups} onClose={() => setOpen(false)} />}
  </>;
}
