import { useState } from 'react';
import { useInRouterContext } from 'react-router-dom';
import { useUnsavedChangesGuard } from '../dataset-editor/useUnsavedChangesGuard';
import type { QueueSettingsPayload, QueueSnapshot } from './api';

type Props = {
  snapshot: QueueSnapshot;
  onSave: (payload: QueueSettingsPayload) => void;
  disabled?: boolean;
};

type PolicyDraft = {
  failurePolicy: string;
  autoRetry: boolean;
  maxAttempts: string;
  retryBackoff: string;
};

function fromSnapshot(snapshot: QueueSnapshot): PolicyDraft {
  return {
    failurePolicy: snapshot.failure_policy || 'pause',
    autoRetry: Boolean(snapshot.auto_retry),
    maxAttempts: String(snapshot.max_attempts ?? 1),
    retryBackoff: String(snapshot.retry_backoff_sec ?? 0),
  };
}

function PolicyGuard() {
  useUnsavedChangesGuard(true, "队列策略有未保存修改，离开会丢失这些修改。是否继续？");
  return null;
}

export function QueuePolicyForm({ snapshot, onSave, disabled = false }: Props) {
  const inRouter = useInRouterContext();
  const baseline = fromSnapshot(snapshot);
  const [failurePolicy, setFailurePolicy] = useState(baseline.failurePolicy);
  const [autoRetry, setAutoRetry] = useState(baseline.autoRetry);
  const [maxAttempts, setMaxAttempts] = useState(baseline.maxAttempts);
  const [retryBackoff, setRetryBackoff] = useState(baseline.retryBackoff);
  const draft = { failurePolicy, autoRetry, maxAttempts, retryBackoff };
  const dirty = Object.keys(baseline).some((key) => draft[key as keyof PolicyDraft] !== baseline[key as keyof PolicyDraft]);

  function restore() {
    setFailurePolicy(baseline.failurePolicy);
    setAutoRetry(baseline.autoRetry);
    setMaxAttempts(baseline.maxAttempts);
    setRetryBackoff(baseline.retryBackoff);
  }

  return (
    <form
      className="queue-policy"
      data-guide="queue-policy"
      data-dirty={dirty}
      onSubmit={(event) => {
        event.preventDefault();
        onSave({
          failure_policy: failurePolicy,
          auto_retry: autoRetry,
          max_attempts: Number(maxAttempts),
          retry_backoff_sec: Number(retryBackoff),
        });
      }}
    >
      {inRouter && dirty && <PolicyGuard />}
      <header>
        <div><span className="eyebrow">调度策略</span><h2>失败与重试</h2><p className="queue-policy-scope">仅覆盖当前队列</p></div>
        <span className="queue-policy-status" data-dirty={dirty}>{dirty ? '未保存' : '已同步'}</span>
      </header>
      <label className="queue-field">
        <span>任务失败后</span>
        <select value={failurePolicy} onChange={(event) => setFailurePolicy(event.target.value)}>
          <option value="pause">暂停队列，等待处理</option>
          <option value="continue">继续执行后续任务</option>
        </select>
      </label>
      <label className="queue-check">
        <input className="queue-switch-input" type="checkbox" checked={autoRetry} onChange={(event) => setAutoRetry(event.target.checked)} />
        <span><strong>自动重试可恢复异常</strong><small>最大次数包含首次运行；失败策略为“暂停”时，重试任务会等待手动继续。</small></span>
      </label>
      <div className="queue-policy-grid" data-inactive={!autoRetry}>
        <label className="queue-field">
          <span>最大尝试次数</span>
          <input type="number" min="1" max="10" step="1" value={maxAttempts} disabled={disabled || !autoRetry} onChange={(event) => setMaxAttempts(event.target.value)} />
        </label>
        <label className="queue-field">
          <span>重试等待（秒）</span>
          <input type="number" min="0" max="3600" step="1" value={retryBackoff} disabled={disabled || !autoRetry} onChange={(event) => setRetryBackoff(event.target.value)} />
        </label>
      </div>
      {!autoRetry ? <p className="queue-policy-hint">开启自动重试后生效</p> : null}
      <div className="queue-policy-actions">
        <button type="button" className="queue-policy-restore" disabled={!dirty || disabled} onClick={restore}>还原</button>
        <button type="submit" className={dirty ? 'primary-command' : 'queue-policy-save-idle'} disabled={disabled}>保存策略</button>
      </div>
    </form>
  );
}
