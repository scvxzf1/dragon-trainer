import type { GpuInfo, LogRecord, TrainingStatus } from './api';

export function buildMonitorPreviewRunning() {
  const now = Date.now() / 1000;
  const metrics = Array.from({ length: 120 }, (_, index) => {
    const step = (index + 1) * 10;
    const loss = 0.07 + 0.29 * Math.exp(-step / 390) + Math.sin(index * 1.7) * 0.008;
    const lr = step < 100 ? 0.0001 * step / 100 : 0.0001 * (0.5 + 0.5 * Math.cos((step - 100) / 3800 * Math.PI));
    return { step, total: 2000, loss, lr, ts: now - (1200 - step) * 1.42, rate: '1.42s/it' };
  });
  metrics[119] = { ...metrics[119], loss: 0.0842, lr: 8.5e-5 };
  const status: TrainingStatus = {
    task_id: 'preview-anima-lora-001', status: 'running', job: 'training',
    variant: 'lora', preset: 'anima_default', output_dir: 'output/preview-anima-lora-001',
    gpu_whitelist: [0], metric_count: metrics.length, log_count: 24,
    latest_progress: { current: 1200, total: 2000, loss: 0.0842, lr: 8.5e-5, rate: '1.42s/it', label: 'Epoch 6 / 10' },
    latest_metric: metrics[119],
    latest_system: { vram_used_gb: 14.6, vram_total_gb: 20, gpu_temp: 68, gpu_util: 96 },
  };
  const lines = [
    '[INFO] Loading Anima DiT weights (BF16)',
    '[INFO] Latent and text encoder caches ready: 240 images',
    '[INFO] Applying LoRA: rank=32, alpha=16',
    '[INFO] Optimizer: AdamW · learning_rate=1.0e-4',
    '[INFO] Training started: 2000 steps, 10 epochs',
    ...Array.from({ length: 16 }, (_, index) => {
      const step = (index + 1) * 75;
      const point = metrics[Math.min(119, Math.floor(step / 10) - 1)];
      return `[TRAIN] step=${step}/2000 loss=${point.loss.toFixed(4)} lr=${point.lr.toExponential(3)} rate=1.42s/it`;
    }),
    '[INFO] Sample images saved at step 1200',
    '[INFO] Checkpoint saved: preview-anima-lora-001-step001200.safetensors',
    '[INFO] Continuing epoch 6 / 10',
  ];
  const logs: LogRecord[] = lines.map((line, index) => ({ id: index + 1, line, type: 'stdout', ts: now - (lines.length - index) * 5 }));
  const gpu: GpuInfo = {
    index: 0, name: 'NVIDIA Graphics Device', memory_used_gb: 14.6,
    memory_total_gb: 20, gpu_util: 96, gpu_temp: 68,
  };
  const colors = ['#6598b5', '#bc927d', '#839e8b', '#9b8ab2'];
  const samples = [300, 600, 900, 1200].map((step, index) => {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 384"><defs><linearGradient id="sky" x2="0" y2="1"><stop stop-color="${colors[index]}"/><stop offset="1" stop-color="#e8e0cf"/></linearGradient></defs><rect width="384" height="384" fill="url(#sky)"/><circle cx="284" cy="100" r="39" fill="#fff1cc"/><path d="M0 280L100 155L218 286L310 198L384 280V384H0Z" fill="#334655" opacity=".7"/><path d="M0 322L150 242L270 334L384 271V384H0Z" fill="#253b40"/><text x="24" y="40" fill="white" font-family="sans-serif" font-size="17">SAMPLE PREVIEW · ${step}</text><text x="24" y="356" fill="#ffffff" font-family="sans-serif" font-size="13">布局示例图</text></svg>`;
    return { id: `step_${step}`, label: `Step ${step}`, src: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}` };
  });
  return { status, metrics, logs, gpu, samples, sampledAtText: new Date(now * 1000).toLocaleTimeString() };
}
