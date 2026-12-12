import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Save,
  FileCheck2,
  Square,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { useState } from "react";
import { ApiError } from "../../api/client";
import { CaptionBatchConflict } from "./CaptionBatchConflict";
import { CaptionBatchToolbar } from "./CaptionBatchToolbar";
import { CaptionSnapshots } from "./CaptionSnapshots";
import { applyDeltas, filterCandidates } from "./captionBatch";
import { useReviewDrafts } from "./useReviewDrafts";
import { CaptionTranslation } from "./CaptionTranslation";
import { CaptionTagEditor } from "./CaptionTagEditor";
import { CaptionReviewContext } from "./CaptionReviewContext";
import { captionJobStateLabel } from "./captionJobState";
import { CaptionPreviewImage } from "./CaptionPreviewImage";
import { QueryFeedback } from "../../components/QueryFeedback";
import { snapshotKeys } from "./snapshotApi";
import { ResilientImage } from "../../components/ResilientImage";
import { useUnsavedChangesGuard } from "../dataset-editor/useUnsavedChangesGuard";
import { useAppDialog } from "../../components/app-dialog/AppDialogContext";
import {
  captioningKeys,
  captionActive,
  captionImageUrl,
  fetchCaptionJob,
  fetchCaptionLogs,
  updateCaptionItem,
  updateCaptionItems,
  type CaptionBatchUpdate,
  commitCaptionJob,
  cancelCaptionJob,
  rerunCaptionJob,
} from "./api";

export function CaptionReview({ jobId }: { jobId: string }) {
  return <CaptionReviewJob key={jobId} jobId={jobId} />;
}

function CaptionReviewJob({ jobId }: { jobId: string }) {
  const { confirm } = useAppDialog();
  const qc = useQueryClient();
  const query = useQuery({
    queryKey: captioningKeys.job(jobId),
    queryFn: ({ signal }) => fetchCaptionJob(jobId, signal),
    retry: false,
    refetchInterval: (q) =>
      captionActive(q.state.data?.job.state) ? 2000 : false,
  });
  const logs = useQuery({
    queryKey: ["captioning", "logs", jobId],
    queryFn: ({ signal }) => fetchCaptionLogs(jobId, signal),
    retry: false,
    refetchInterval: 5000,
  });
  const [selectedId, setSelectedId] = useState("");
  const [checked, setChecked] = useState<string[]>([]);
  const draftState = useReviewDrafts(query.data?.job.items || []);
  const { drafts, setDrafts } = draftState;
  const [tagFilter, setTagFilter] = useState("");
  const [batchConflict, setBatchConflict] = useState(false);
  const [pendingBatch, setPendingBatch] = useState<CaptionBatchUpdate[]>([]);
  const [page, setPage] = useState(0);
  const [mobileView, setMobileView] = useState<"editor" | "items">("editor");
  const [needsReconcile, setNeedsReconcile] = useState(false);
  const [reconcileNotice, setReconcileNotice] = useState("");
  const dirty = Object.keys(drafts).length > 0;
  useUnsavedChangesGuard(
    dirty,
    "候选文本有未保存修改，离开会丢失这些修改。是否继续？",
  );
  const job = query.data?.job;
  const item =
    job?.items.find((entry) => entry.id === selectedId) || job?.items[0];
  const filteredItems = filterCandidates(job?.items || [], drafts, tagFilter);
  const currentPage = Math.min(page, Math.max(0, Math.ceil(filteredItems.length / 50) - 1));
  const pageItems = filteredItems.slice(currentPage * 50, (currentPage + 1) * 50);
  const selectedIds = checked.filter((id) => job?.items.some((item) => item.id === id));
  const writableIds = (job?.items || []).filter((entry) =>
    ["ready", "failed", "committed"].includes(entry.state) && entry.proposed_caption.trim(),
  ).map((entry) => entry.id);
  function locate(id: string) {
    let index = filteredItems.findIndex((entry) => entry.id === id);
    if (index < 0) { setTagFilter(""); index = job?.items.findIndex((entry) => entry.id === id) ?? -1; }
    if (index < 0) return;
    setSelectedId(id);
    setPage(Math.floor(index / 50));
    setMobileView("editor");
  }
  const running = captionActive(job?.state);
  const save = useMutation({
    mutationFn: ({ id, text }: { id: string; text: string }) =>
      updateCaptionItem(jobId, id, text),
    retry: false,
    onSuccess: (data, submitted) => {
      qc.setQueryData(captioningKeys.job(jobId), data);
      draftState.acknowledge({ [submitted.id]: submitted.text });
    },
  });
  const batchSave = useMutation({
    mutationFn: (updates: CaptionBatchUpdate[]) => updateCaptionItems(jobId, updates),
    retry: false,
    onSuccess: (data, submitted) => {
      qc.setQueryData(captioningKeys.job(jobId), data);
      draftState.acknowledge(Object.fromEntries(submitted.map((entry) => [entry.id, entry.proposed_caption])));
      setPendingBatch([]); setBatchConflict(false);
    },
    onError: (error) => {
      if (error instanceof ApiError && [0, 409].includes(error.status)) setNeedsReconcile(true);
    },
  });
  function saveAll() {
    if (!job || running || busy || query.isError || Object.keys(drafts).some((id) => !job.items.some((item) => item.id === id))) return;
    const updates = Object.entries(drafts).map(([id, proposed_caption]) => ({ id, proposed_caption,
      expected_caption: draftState.expected[id] ?? job!.items.find((entry) => entry.id === id)!.proposed_caption }));
    if (!updates.length || updates.some((entry) => !entry.proposed_caption.trim())) return;
    setPendingBatch(updates); batchSave.mutate(updates);
  }
  const commit = useMutation({
    mutationFn: (ids: string[]) => commitCaptionJob(jobId, ids),
    retry: false,
    onSuccess: (data) => {
      setReconcileNotice("");
      qc.setQueryData(captioningKeys.job(jobId), { ok: true, job: data.job });
      // The write-back just stored a restore point; show it without a reload.
      const datasetFile = data.job?.dataset_file;
      if (datasetFile) {
        void qc.invalidateQueries({
          queryKey: snapshotKeys.list(datasetFile, data.job.dataset_index ?? 0),
        });
      }
    },
    onError: (error) => {
      // A transport-level failure (status 0) means the captions may or may
      // not have been written; the page must reconcile before allowing any
      // further write-back instead of just re-enabling the buttons.
      if (error instanceof ApiError && error.status === 0) setNeedsReconcile(true);
    },
  });
  const control = useMutation({
    mutationFn: (action: "cancel" | "rerun") =>
      action === "cancel"
        ? cancelCaptionJob(jobId)
        : rerunCaptionJob(jobId, job!.profile_id, selectedIds),
    retry: false,
    onSuccess: (data) => {
      qc.setQueryData(captioningKeys.job(jobId), data);
      qc.invalidateQueries({ queryKey: captioningKeys.jobs });
      setNeedsReconcile(false);
    },
    onError: async (error) => {
      if (error instanceof ApiError && error.status === 409) {
        await query.refetch();
      } else if (error instanceof ApiError && error.status === 0) {
        setNeedsReconcile(true);
      }
    },
  });
  const busy = batchConflict || batchSave.isPending || save.isPending || commit.isPending || control.isPending || needsReconcile;
  async function reconcileUnknown() {
    const result = await query.refetch();
    if (result.isError || !result.data) return;
    // Tell the user what the server actually holds, so an unknown write-back
    // result is resolved instead of guessed.
    const items = result.data.job.items;
    const written = items.filter((item) => item.state === "committed").length;
    const failed = items.filter((item) => item.commit_status === "failed").length;
    setReconcileNotice(`已核对服务器状态：${written} 项已写回，${failed} 项写回失败`);
    if (pendingBatch.length) {
      const confirmed = pendingBatch.filter((entry) => result.data.job.items.find((item) => item.id === entry.id)?.proposed_caption === entry.proposed_caption);
      draftState.acknowledge(Object.fromEntries(confirmed.map((entry) => [entry.id, entry.proposed_caption])));
      setPendingBatch([]);
      setBatchConflict(confirmed.length !== pendingBatch.length);
      // Remaining drafts retain their original expected values and require deliberate conflict resolution.
      batchSave.reset();
    }
    setNeedsReconcile(false);
    control.reset();
    // Drop a superseded "result unknown" error; real failures keep theirs.
    if (commit.error instanceof ApiError && commit.error.status === 0) commit.reset();
    await qc.invalidateQueries({ queryKey: captioningKeys.jobs });
  }
  async function write(ids: string[]) {
    if (
      !ids.length ||
      dirty ||
      query.isError ||
      !(await confirm({
        title: "确认写回 TXT？",
        message: `将任务 ${jobId} 的 ${ids.length} 项已保存候选写入图片同名 TXT，包含其他页勾选项，已有文本可能被替换。确认写回吗？`,
        confirmLabel: "确认写回",
        danger: true,
      }))
    )
      return;
    commit.mutate(ids);
  }
  if (!job)
    return (
      <QueryFeedback query={query} label="打标任务" hasData={false} />
    );
  return (
    <section>
      <header className="review-heading">
        <div>
          <h2>{job.profile_name}</h2>
          <p>
            {captionJobStateLabel(job.state, job)} · {job.completed}/{job.total} · 失败 {job.failed}
            {job.on_existing && job.on_existing !== "overwrite"
              ? ` · ${job.on_existing === "skip" ? "跳过已有" : "追加已有"}`
              : ""}
            {job.trigger_word ? ` · 触发词 ${job.trigger_word}` : ""}
          </p>
        </div>
        <div className="toolbar">
          <button
            type="button"
            disabled={!running || busy || needsReconcile}
            onClick={() => {
              void confirm({
                title: "取消打标任务？",
                message: "取消此打标任务？已生成候选会保留。",
                confirmLabel: "取消任务",
                danger: true,
              }).then((ok) => {
                if (ok) control.mutate("cancel");
              });
            }}
          >
            <Square size={15} />
            取消任务
          </button>
          <button
            type="button"
            disabled={running || busy || dirty || query.isError || needsReconcile || (checked.length > 0 && !selectedIds.length)}
            onClick={() => {
              void confirm({
                title: "确认重新打标？",
                message: "重新打标会重新使用此任务接入处理图片，并替换所选项的候选；外部接入可能产生费用。确认继续吗？",
                confirmLabel: "重新打标",
              }).then((ok) => {
                if (ok) control.mutate("rerun");
              });
            }}
          >
            <RefreshCw size={15} />
            重新打标
          </button>
        </div>
      </header>
      {needsReconcile && (
        <div className="toolbar">
          <p role="status">操作结果尚未确认。核对服务器任务状态后再继续。</p>
          <button
            type="button"
            disabled={query.isFetching}
            onClick={() => void reconcileUnknown()}
          >
            <RefreshCw size={15} />
            {query.isFetching ? "正在核对" : "核对任务状态"}
          </button>
        </div>
      )}
      {reconcileNotice && (
        <p className="caption-commit-note" role="status">
          {reconcileNotice}
        </p>
      )}
      {batchConflict && <CaptionBatchConflict items={job.items} drafts={drafts} disabled={query.isError || query.isFetching || needsReconcile}
        onRebase={() => { draftState.rebase(); setBatchConflict(false); }} />}
      <div className="toolbar">
        <button
          type="button"
          disabled={running || busy || dirty || query.isError || !selectedIds.length}
          onClick={() => write(selectedIds)}
        >
          <FileCheck2 size={16} />
          写回选中 ({selectedIds.length})
        </button>
        <button
          type="button"
          disabled={running || busy || dirty || query.isError || !writableIds.length}
          onClick={() => write(writableIds)}
        >
          写回全部候选 ({writableIds.length})
        </button>
      </div>
      <CaptionSnapshots
        datasetFile={job.dataset_file}
        datasetIndex={job.dataset_index}
        source={job.source || "source"}
        onRestored={() => void qc.invalidateQueries({ queryKey: captioningKeys.job(jobId) })}
      />
      <CaptionBatchToolbar items={job.items} drafts={drafts} checked={selectedIds} filtered={filteredItems}
        filter={tagFilter} onFilter={(tag) => { setTagFilter(tag); setPage(0); }}
        allowed={["cltagger", "wd14"].includes(job.settings?.provider || "")} disabled={running || busy || query.isError}
        onApply={(deltas) => setDrafts(applyDeltas(job.items, drafts, deltas))} onSave={saveAll}
        undo={draftState.undo} redo={draftState.redo} canUndo={draftState.canUndo} canRedo={draftState.canRedo} />
      <CaptionReviewContext items={job.items} visibleItems={filteredItems} current={item} page={currentPage} drafts={drafts} checked={selectedIds}
        onLocate={locate} mobileView={mobileView} onView={setMobileView} />
      <div className="caption-review-layout" data-mobile-view={mobileView}>
        <div className="review-items">
          <div className="toolbar">
            <button
              type="button"
              title="上一页"
              aria-label="上一页候选"
              disabled={!currentPage}
              onClick={() => setPage(currentPage - 1)}
            >
              <ChevronLeft size={16} />
            </button>
            <span>
              {currentPage + 1} / {Math.max(1, Math.ceil(filteredItems.length / 50))}
            </span>
            <button
              type="button"
              title="下一页"
              aria-label="下一页候选"
              disabled={(currentPage + 1) * 50 >= filteredItems.length}
              onClick={() => setPage(currentPage + 1)}
            >
              <ChevronRight size={16} />
            </button>
          </div>
          {pageItems.map((entry) => (
            <div
              key={entry.id}
              className="review-item"
              data-selected={entry.id === item?.id}
            >
              <input
                type="checkbox"
                aria-label={`选择 ${entry.name}`}
                checked={checked.includes(entry.id)}
                disabled={busy}
                onChange={(e) =>
                  setChecked((ids) =>
                    e.target.checked
                      ? [...ids, entry.id]
                      : ids.filter((id) => id !== entry.id),
                  )
                }
              />
              <button type="button" onClick={() => locate(entry.id)}>
                <ResilientImage className="caption-thumbnail"
                  src={captionImageUrl(entry.thumbnail_url || entry.url) || undefined}
                  loading="lazy"
                  alt=""
                />
                <span>
                  {entry.name}
                  <small>
                    {entry.state}
                    {drafts[entry.id] !== undefined ? " · 未保存" : ""}
                  </small>
                </span>
              </button>
            </div>
          ))}
        </div>
        {item && (
          <div className="caption-inspector">
            <CaptionPreviewImage key={item.id}
              src={captionImageUrl(item.url)}
              name={item.name}
            />
            <div className="caption-editor">
              <label>
                <span>原有标注</span>
                <textarea rows={4} value={item.caption} readOnly />
              </label>
              <CaptionTagEditor
                key={`tags:${item.id}`}
                itemId={item.id}
                value={drafts[item.id] ?? item.proposed_caption}
                tagModeAllowed={["cltagger", "wd14"].includes(job.settings?.provider || "")}
                disabled={running || busy}
                onChange={(text) =>
                  setDrafts((current) => {
                    const next = { ...current };
                    if (text === item.proposed_caption) delete next[item.id];
                    else next[item.id] = text;
                    return next;
                  })
                }
              />
              <button
                type="button"
                disabled={running || busy || query.isError || drafts[item.id] === undefined}
                onClick={() =>
                  save.mutate({ id: item.id, text: drafts[item.id] })
                }
              >
                <Save size={16} />
                保存候选
              </button>
              <CaptionTranslation
                key={`translation:${item.id}`}
                value={drafts[item.id] ?? item.proposed_caption}
                disabled={running || busy}
                onApply={(text) =>
                  setDrafts((current) => ({ ...current, [item.id]: text }))
                }
              />
              {item.error && (
                <p className="form-error" role="alert">
                  {item.error}
                </p>
              )}
              {item.commit_error && (
                <p
                  className={
                    item.commit_status === "skipped"
                      ? "caption-commit-note"
                      : "form-error"
                  }
                  role={item.commit_status === "skipped" ? "status" : "alert"}
                >
                  {item.commit_error}
                </p>
              )}
            </div>
          </div>
        )}
      </div>
      {(batchSave.error || save.error || commit.error || (!needsReconcile && control.error) || query.error) && (
        <p className="form-error" role="alert">
          {
            (batchSave.error || save.error || commit.error || (!needsReconcile && control.error) || query.error)
              ?.message
          }
        </p>
      )}
      {commit.data && (
        <div role="status">
          <p>
            写入 {commit.data.written} · 冲突 {commit.data.conflicts} · 跳过{" "}
            {commit.data.skipped}
            {commit.data.failed ? ` · 失败 ${commit.data.failed}` : ""}
          </p>
          {commit.data.snapshot_error ? (
            <p className="form-error" role="alert">
              本次写回没有还原点：{commit.data.snapshot_error}
            </p>
          ) : commit.data.snapshot ? (
            <p className="caption-commit-note">
              已创建还原点 {commit.data.snapshot.id}
            </p>
          ) : null}
          {commit.data.errors.map((error, index) => (
            <p key={index} className="form-error">
              {error.file}: {error.error}
            </p>
          ))}
        </div>
      )}
      <details className="caption-logs">
        <summary>任务日志</summary>
        <QueryFeedback query={logs} label="打标日志" hasData={Boolean(logs.data)} />
        {logs.data && <pre>
          {logs.data?.lines
            .map((line) => `[${line.level}] ${line.message}`)
            .join("\n") || "暂无日志"}
        </pre>}
      </details>
    </section>
  );
}
