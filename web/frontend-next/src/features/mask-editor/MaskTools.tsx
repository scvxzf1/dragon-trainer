import {
  Brush,
  Contrast,
  Eraser,
  Hand,
  Image,
  Layers,
  Maximize,
  Redo2,
  Scan,
  Square,
  SquareDashed,
  Undo2,
  ZoomIn,
  ZoomOut,
  type LucideIcon,
} from 'lucide-react';
import type { MaskCanvas, Tool, View } from './maskCanvas';
import type { ViewportHandle } from './MaskViewport';

export function IconCommand({
  icon: Icon,
  label,
  shortLabel,
  active,
  className = 'icon-button',
  ...props
}: {
  icon: LucideIcon;
  label: string;
  shortLabel?: string;
  active?: boolean;
} & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      className={shortLabel ? `${className} mask-labeled-tool` : className}
      title={label}
      aria-label={label}
      aria-pressed={active}
      {...props}
    >
      <Icon size={16} />
      {shortLabel ? <span>{shortLabel}</span> : null}
    </button>
  );
}

export function MaskTools({
  engine,
  tool,
  setTool,
  size,
  setSize,
  view,
  setView,
  opacity,
  setOpacity,
  disabled,
  changed,
  viewport,
  zoom,
}: {
  engine: MaskCanvas | null;
  tool: Tool;
  setTool: (tool: Tool) => void;
  size: number;
  setSize: (value: number) => void;
  view: View;
  setView: (view: View) => void;
  opacity: number;
  setOpacity: (value: number) => void;
  disabled: boolean;
  changed: () => void;
  viewport: React.RefObject<ViewportHandle | null>;
  zoom: number;
}) {
  const command = (action: () => void) => {
    action();
    changed();
  };
  return (
    <aside className="mask-tools" aria-label="蒙版工具">
      <section className="mask-tool-section">
        <span className="mask-tool-section-title">绘制与导航</span>
        <div className="mask-tool-group mask-tool-grid-3" role="group" aria-label="绘制工具">
          <IconCommand icon={Brush} label="画笔（涂色忽略）" shortLabel="画笔" active={tool === 'brush'} onClick={() => setTool('brush')} disabled={disabled} />
          <IconCommand icon={Eraser} label="橡皮擦（恢复训练区域）" shortLabel="橡皮" active={tool === 'eraser'} onClick={() => setTool('eraser')} disabled={disabled} />
          <IconCommand icon={Hand} label="平移" shortLabel="平移" active={tool === 'pan'} onClick={() => setTool('pan')} />
        </div>
        <label className="mask-slider-label">
          <span>笔刷大小</span>
          <output>{size} px</output>
          <input aria-label="笔刷大小" type="range" min="1" max="512" value={size} onChange={(event) => setSize(+event.target.value)} />
        </label>
      </section>

      <section className="mask-tool-section">
        <span className="mask-tool-section-title">历史与填充</span>
        <div className="mask-tool-group mask-tool-grid-2">
          <IconCommand icon={Undo2} label="撤销" shortLabel="撤销" disabled={disabled || !engine?.canUndo} onClick={() => command(() => engine?.undo())} />
          <IconCommand icon={Redo2} label="重做" shortLabel="重做" disabled={disabled || !engine?.canRedo} onClick={() => command(() => engine?.redo())} />
        </div>
        <div className="mask-tool-group mask-tool-grid-3">
          <IconCommand icon={Square} label="全部忽略" shortLabel="全遮" disabled={disabled} onClick={() => command(() => engine?.fill(0))} />
          <IconCommand icon={SquareDashed} label="清空忽略区域" shortLabel="清空" disabled={disabled} onClick={() => command(() => engine?.fill(255))} />
          <IconCommand icon={Contrast} label="反选" shortLabel="反选" disabled={disabled} onClick={() => command(() => engine?.invert())} />
        </div>
      </section>

      <section className="mask-tool-section">
        <span className="mask-tool-section-title">预览与透明度</span>
        <div className="mask-tool-group mask-tool-grid-3" role="group" aria-label="预览模式">
          <IconCommand icon={Layers} label="叠加预览" shortLabel="叠加" active={view === 'overlay'} onClick={() => setView('overlay')} />
          <IconCommand icon={Scan} label="黑白蒙版" shortLabel="黑白" active={view === 'mask'} onClick={() => setView('mask')} />
          <IconCommand icon={Image} label="原图预览" shortLabel="原图" active={view === 'image'} onClick={() => setView('image')} />
        </div>
        <label className="mask-slider-label">
          <span>叠加透明度</span>
          <output>{Math.round(opacity * 100)}%</output>
          <input aria-label="叠加透明度" type="range" min="0" max="1" step="0.05" value={opacity} onChange={(event) => setOpacity(+event.target.value)} />
        </label>
      </section>

      <section className="mask-tool-section">
        <div className="mask-tool-section-head">
          <span className="mask-tool-section-title">画布缩放</span>
          <output className="mask-zoom" aria-live="polite" aria-label="画布缩放">
            {Math.round(zoom * 100)}%
          </output>
        </div>
        <div className="mask-tool-group mask-tool-grid-3">
          <IconCommand icon={ZoomOut} label="缩小" shortLabel="缩小" onClick={() => viewport.current?.zoom(0.8)} />
          <IconCommand icon={ZoomIn} label="放大" shortLabel="放大" onClick={() => viewport.current?.zoom(1.25)} />
          <IconCommand icon={Maximize} label="适应画布" shortLabel="适应" onClick={() => viewport.current?.fit()} />
        </div>
      </section>
    </aside>
  );
}
