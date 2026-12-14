import { toolLinks, workspaceLinks, type PagePath } from "../../../app/navigation";
import { step, type Step } from "./types";

const overview: Record<PagePath, [target: string, description: string]> = {
  "/training": ["training-setup-header",
    "选用自己的配置或从官方模板派生，搭配硬件预设。按四个阶段编辑参数，预检通过后再决定加入队列或立即启动。"],
  "/datasets": ["dataset-topbar",
    "预设把多组图片和训练规则放在一起。保存后，从子集的「图片工作台」进入预览，切到「编辑蒙版」手绘范围，或在「打标」中审阅标注。"],
  "/data": ["data-storage",
    "按根目录查看数据占用与只读范围。「检查点与权重策略清理」会打开抽屉，先选保留规则并核对清理预览。"],
  "/queue": ["queue-header",
    "把多次训练排成队列，按需暂停或继续调度。列表里可以调整等待顺序、重试异常任务，也有批量操作。"],
  "/monitor": ["monitor-header",
    "训练时跟踪 Loss、学习率（LR）、样张和实时日志。空闲时可看「运行态预览」，右侧「最近训练」能在原页查阅历史详情。"],
  "/history": ["history-header",
    "按条件筛选、按配置分组，勾选记录可对比。「合并训练」会串接多次训练的时间线。打开单条详情可查看产物、日志和配置，训练任务还可检查续训条件。"],
  "/preview": ["preview-controls",
    "按训练任务或配置分组浏览样张，核对保存的权重、步数和路径。也可以切换到推理输出或自定义目录。"],
  "/models": ["models-header",
    "将基础模型（DiT）、文本编码器（TE）和 VAE 登记为模型组合。检查路径就绪状态，按普通文生图或编辑训练筛选组合。"],
  "/captioning": ["caption-tabs",
    "先检查接入预设、提示词预设和本地资源，再到「图片与任务」批量打标。选中任务可审阅候选标注，确认后再写入 TXT。"],
  "/settings": ["settings-nav",
    "管理配置、输出、历史和队列根目录。还可设置界面动效、全局与分页面缩放，按页面覆盖快捷键。"],
  "/image-test": ["image-status",
    "用已保存的配置独立推理，验证提示词、采样参数和权重效果。支持参考图编辑的 Qwen 配置还能用多张参考图验证编辑效果。"],
  "/weight-analysis": ["weight-source",
    "静态分析 safetensors 权重。通过热力图、组件和 Block 视图了解 LoRA 结构，或开启 A/B 对比查看两份权重的差异。"],
  "/base-quantize": ["base-quantize-header",
    "为已登记的基础模型生成量化权重。先预估分层并确认输出空间，再启动转换；完成后可自动或手动校验。"],
  "/environment": ["environment-header",
    "检查 Web 服务的 Python 依赖、PyTorch 和 GPU / CUDA 环境。遇到错误时查看分组提示，也可复制报告协助排查。"],
};

function overviewStep(path: PagePath, title: string) {
  const [target, body] = overview[path];
  return { path, ...step(target, title, body) };
}

export const globalSteps: (Step & { path: PagePath })[] = [
  {
    path: "/training",
    ...step("app-nav", "工作台导航",
      "主导航连接十个工作空间，「辅助工具」里还有四项工具。可用「步骤目录」跳到任意页，或按 Esc 退出。引导只带你浏览，不会保存配置或启动任务。"),
  },
  ...workspaceLinks.map(([path, name]) => overviewStep(path, name)),
  ...toolLinks.map(([path, name]) => overviewStep(path, `辅助工具 · ${name}`)),
];
