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
  const attemptsValid = Number.isInteger(Number(maxAttempts)) && Number(maxAttempts) >= 1 && Number(maxAttempts) <= 10;
  const backoffValid = retryBackoff !== '' && Number(retryBackoff) >= 0 && Number(retryBackoff) <= 3600;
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
        <div>
          <span className="eyebrow">调度策略</span>
          <h2>失败与重试</h2>
          <p className="queue-policy-scope">仅影响当前队列调度行为，不修改任务自身的训练参数。</p>
        </div>
        <span className="queue-policy-status" data-dirty={dirty}>{dirty ? '未保存' : '已同步'}</span>
      </header>
      <div className="queue-policy-section">
        <label className="queue-field">
          <span>任务失败后</span>
          <select value={failurePolicy} disabled={disabled} onChange={(event) => setFailurePolicy(event.target.value)}>
            <option value="pause">暂停队列，等待处理</option>
            <option value="continue">继续执行后续任务</option>
          </select>
        </label>
        <p className="queue-policy-explain" data-tone={failurePolicy === 'pause' ? 'tip' : 'caution'}>
          {failurePolicy === 'pause'
            ? '保守策略：任意任务异常后自动暂停后续排队项，方便排查显存或配置问题，避免连续失败。'
            : '连续策略：异常任务标记为失败后直接跳过并启动下一个任务，适合无人值守批量跑实验。'}
        </p>
      </div>
      <div className="queue-policy-section">
        <label className="queue-check">
          <input className="queue-switch-input" type="checkbox" checked={autoRetry} disabled={disabled} onChange={(event) => {
            setAutoRetry(event.target.checked);
            if (!attemptsValid) setMaxAttempts(baseline.maxAttempts);
            if (!backoffValid) setRetryBackoff(baseline.retryBackoff);
          }} />
          <span>
            <strong>自动重试可恢复异常</strong>
            <small>遇到临时性可恢复异常时自动重新排队；不会重试配置校验错误。</small>
          </span>
        </label>
        <div className="queue-policy-grid" data-inactive={!autoRetry}>
          <label className="queue-field">
            <span>最大尝试次数</span>
            <input type="number" min="1" max="10" step="1" required value={maxAttempts} disabled={disabled || !autoRetry} onChange={(event) => setMaxAttempts(event.target.value)} />
          </label>
          <label className="queue-field">
            <span>重试等待（秒）</span>
            <input type="number" min="0" max="3600" step="any" required value={retryBackoff} disabled={disabled || !autoRetry} onChange={(event) => setRetryBackoff(event.target.value)} />
          </label>
        </div>
        {autoRetry ? (
          <p className="queue-policy-explain" data-tone="tip">
            最大次数包含首次运行。按当前设置最多重试 {Math.max(0, (Number(maxAttempts) || 1) - 1)} 次，每次至少等待 {Math.max(0, Number(retryBackoff) || 0)} 秒。
            {failurePolicy === 'pause' ? ' 注意：失败策略为“暂停”时，生成的重试任务会等待你手动点击「继续队列」。' : ''}
          </p>
        ) : (
          <p className="queue-policy-hint">开启自动重试后生效（当前失败仅记录异常，需手动点“重试”）。</p>
        )}
      </div>
      <div className="queue-policy-actions">
        <button type="button" className="queue-policy-restore" disabled={!dirty || disabled} onClick={restore}>还原</button>
        <button type="submit" className={dirty ? 'primary-command' : 'queue-policy-save-idle'} disabled={disabled}>保存策略</button>
      </div>
    </form>
  );
}
