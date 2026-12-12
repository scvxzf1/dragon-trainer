import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, Cpu, Eye, ImageIcon, Square, Terminal } from 'lucide-react';
import { TrainingMetricsCharts } from '../../components/TrainingMetricsCharts';
import { LogViewer } from '../../components/LogViewer';
import { MonitorHistoryWorkspace } from './MonitorHistoryWorkspace';
import { GpuDetails, MonitorSummary } from './MonitorSummary';
import { buildMonitorPreviewRunning } from './monitorPreviewFixture';
import './MonitorSamplePreview.css';
import './LiveMonitorPage.css';

export function MonitorPreviewPage() {
  const preview = useMemo(buildMonitorPreviewRunning, []);
  const [view, setView] = useState<'overview' | 'logs'>('overview');
  const latestLog = preview.logs.at(-1)?.line || '暂无日志';
  return <MonitorHistoryWorkspace>{(recentToggle) => <main className="monitor-page">
    <header className="monitor-header" data-guide="monitor-header">
      <div className="monitor-header-main">
        <div className="monitor-title-row"><h1>当前监控</h1><span className="monitor-telemetry-tag">Preview</span></div>
        <p className="monitor-identity">{preview.status.task_id} · lora · anima_default · Epoch 6 / 10</p>
      </div>
      <div className="monitor-header-actions">
        <span className="monitor-state" data-state="running">运行中</span>
        <button type="button" className="monitor-stop" disabled><Square size={14} />停止训练</button>
        {recentToggle}
      </div>
    </header>
    <div className="monitor-connection-row" data-guide="monitor-connection"><p>布局预览示例（非真实训练任务）</p><Link to="/monitor">退出预览</Link></div>
    <MonitorSummary status={preview.status} />
    <div className="monitor-view-bar">
      <nav className="monitor-view-tabs" role="tablist" aria-label="监控视图">
        <button type="button" role="tab" aria-selected={view === 'overview'} onClick={() => setView('overview')}>总览</button>
        <button type="button" role="tab" aria-selected={view === 'logs'} onClick={() => setView('logs')}>实时日志 <span>{preview.logs.length}</span></button>
      </nav>
      {view === 'overview' ? <section className="monitor-log-strip" aria-label="实时日志">
        <Terminal size={14} aria-hidden="true" /><span className="monitor-log-latest" title={latestLog}>{latestLog}</span>
        <button type="button" onClick={() => setView('logs')}>展开实时日志</button>
      </section> : null}
    </div>
    {view === 'overview' ? <>
      <div className="monitor-workspace" data-guide="monitor-views" data-has-charts="true">
        <section className="monitor-chart-panel" aria-label="训练趋势">
          <header className="monitor-panel-header"><div className="monitor-panel-title"><Activity size={15} className="monitor-panel-icon" /><h2>训练趋势</h2></div></header>
          <TrainingMetricsCharts points={preview.metrics} total={preview.metrics.length} />
        </section>
        <div className="monitor-side-column">
          <section className="monitor-gpu-panel" aria-label="设备信息">
            <header className="monitor-panel-header"><div className="monitor-panel-title"><Cpu size={15} className="monitor-panel-icon" /><h2>设备信息</h2></div>
              <span>采样于 {preview.sampledAtText}</span></header>
            <div className="monitor-gpu-list"><GpuDetails gpu={preview.gpu} participation="当前任务已选" /></div>
          </section>
          <section className="monitor-sample-panel" aria-label="最新样张">
            <header className="monitor-panel-header"><div className="monitor-panel-title"><ImageIcon size={15} className="monitor-panel-icon" /><h2>最新样张</h2></div>
              <span className="monitor-sample-count">共 {preview.samples.length} 张</span></header>
            <div className="monitor-sample-strip">{preview.samples.map((sample) => <div className="monitor-sample-card" key={sample.id}>
              <img className="monitor-sample-thumbnail" src={sample.src} alt={`${sample.label} 布局示例图`} />
              <span className="monitor-sample-step">{sample.label}</span>
            </div>)}</div>
          </section>
        </div>
      </div>
    </> : <section className="monitor-log-panel monitor-log-full" data-guide="monitor-views" aria-label="实时日志">
      <header className="monitor-panel-header"><div className="monitor-panel-title"><Terminal size={16} className="monitor-panel-icon" /><h2>实时日志</h2></div></header>
      <LogViewer lines={preview.logs} total={preview.logs.length} filename="monitor-preview.log" />
    </section>}
  </main>}</MonitorHistoryWorkspace>;
}
