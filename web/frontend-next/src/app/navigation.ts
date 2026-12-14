import {
  Activity, Box, Captions, Cpu, Database, FolderTree, History, Image,
  Images, Layers, ListTodo, Monitor, ScanSearch, Settings,
} from "lucide-react";

export const workspaceLinks = [
  ["/training", "训练配置", Box],
  ["/datasets", "数据集蓝图", Database],
  ["/data", "数据管理", FolderTree],
  ["/queue", "训练队列", ListTodo],
  ["/monitor", "当前监控", Monitor],
  ["/history", "历史任务", History],
  ["/preview", "预览工作区", Images],
  ["/models", "模型配置", Cpu],
  ["/captioning", "打标工作台", Captions],
  ["/settings", "全局设置", Settings],
] as const;

export const toolLinks = [
  ["/image-test", "生图测试", Image],
  ["/weight-analysis", "权重分析", ScanSearch],
  ["/base-quantize", "基座量化", Layers],
  ["/environment", "环境检测", Activity],
] as const;

export type PagePath = (typeof workspaceLinks | typeof toolLinks)[number][0];

export const pageNames = Object.fromEntries(
  [...workspaceLinks, ...toolLinks].map(([path, name]) => [path, name]),
) as Record<PagePath, string>;
