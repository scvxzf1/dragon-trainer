import { step, type LocalGuide, type Step } from "./types";
import { workspaces } from "./workspaces";

const captionTabs = step("caption-tabs", "切换打标视图",
  "在「图片与任务」选择来源或审阅结果。其他三个视图分别管理接入预设、提示词预设和本地资源。");
const captionViews: Record<string, [string, Step, Step]> = {
  tasks: [
    "图片与任务",
    step("caption-main", "从图片创建批量任务",
      "选择数据集预设、子集和图片来源，核对接入与提示词预设。扫描后勾选图片，再根据需要发起打标。"),
    step("caption-jobs", "按任务查看结果",
      "从「打标任务」选择记录查看进度和候选标注。窄屏可用同名按钮打开列表，「新任务」返回图片选择。"),
  ],
  review: [
    "候选标注审阅",
    step("caption-jobs", "核对任务与进度",
      "在打标任务列表核对接入名称和完成数量。选中记录查看候选，切到其他任务前先处理未保存的修改。"),
    step("caption-main", "审阅候选，再决定写回",
      "对照原图检查候选标注，按需筛选和编辑。保存候选后还要单独确认写入 TXT，先核对差异与范围。"),
  ],
  providers: [
    "接入预设",
    step("providers-header", "登记打标接入", "通过「新建接入」配置打标服务。凭据由服务端保管，返回列表检查接入状态。"),
    step("caption-providers", "核对可用状态", "已有接入可编辑或测试连接。选择可用预设「设为当前」，再到「图片与任务」核对选择。"),
  ],
  prompts: [
    "提示词预设",
    step("prompts-header", "新建提示词", "用「新建提示词」整理可复用的打标要求，按任务类型给预设命名。"),
    step("caption-prompts", "复用已有提示词", "内置预设可「复制编辑」，自定义预设可以直接编辑。回到「图片与任务」选用预设并核对提示词。"),
  ],
  assets: [
    "本地资源",
    step("assets-header", "刷新资源状态", "「刷新状态」重新读取本地模型和标签翻译词典的安装情况。"),
    step("caption-assets", "检查资源是否就绪", "核对模型来源、许可、大小与安装状态。若有认证提示，先处理认证，再决定是否下载。"),
  ],
};

const imagesTopbar = step("images-topbar", "确认预设与子集",
  "面包屑标明当前预设和子集。用「预览」「编辑蒙版」「打标」切换工作区，点击「返回数据集」回到蓝图。");
const maskWorkspace = step("mask-workspace", "手绘与保存蒙版",
  "图片加载且可写时，用画笔、橡皮擦和缩放工具调整蒙版。切图前先保存当前图片，启用外部蒙版另用「应用到子集」。");
export const monitorHistoryGuide: LocalGuide = {
  id: "/monitor/recent", name: "当前监控 · 最近训练",
  related: ["/queue", "/history", "/preview"],
  steps: [
    step("history-detail", "查看最近的训练记录", "在「最近训练」选择任务后，详情会在当前页打开。「返回当前监控」回到实时工作区。"),
    step("history-views", "切换历史视图", "在概览、指标、产物、日志和配置之间切换。要检查续训条件，请从「历史任务」进入独立详情页。"),
  ],
};

export function captionGuide(path: string, params: URLSearchParams, embedded = false): LocalGuide {
  const section = path.split("/").at(-1) || "";
  const key = ["providers", "prompts", "assets"].includes(section) ? section : params.get("job") ? "review" : "tasks";
  const [name, setup, content] = captionViews[key];
  const base = embedded ? "/datasets/workspace/tagging" : "/captioning";
  return {
    id: key === "tasks" ? base : `${base}/${key}`,
    name: `${embedded ? "图片工作台 · 打标" : "打标工作台"} · ${name}`,
    steps: embedded ? [imagesTopbar, captionTabs, content.target === "caption-jobs" ? setup : content]
      : [captionTabs, setup, content],
    related: ["/datasets", "/training", "/settings"],
  };
}

export function imageGuide(path: string, params: URLSearchParams): LocalGuide {
  if (path === "/datasets/masks") {
    return {
      id: path, name: "蒙版编辑", related: ["/datasets", "/captioning", "/training"],
      steps: [
        step("mask-toolbar", "选择蒙版子集和图片",
          "这里是独立蒙版编辑器。顶栏可切换子集和上下张图片。缺少数据集或模型族时，请从蓝图的「图片工作台」进入「编辑蒙版」。"),
        maskWorkspace,
      ],
    };
  }
  if (path.startsWith("/datasets/workspace/tagging")) return captionGuide(path, params, true);
  const masks = path.startsWith("/datasets/workspace/masks");
  return {
    id: `/datasets/workspace/${masks ? "masks" : "preview"}`,
    name: `图片工作台 · ${masks ? "编辑蒙版" : "预览"}`,
    related: ["/datasets", "/captioning", "/data"],
    steps: masks ? [
      imagesTopbar,
      step("mask-toolbar", "核对当前图片", "顶栏显示子集和当前图片，支持切换前后张。若缺少模型族，请从已关联训练配置的蓝图重新进入。"),
      maskWorkspace,
    ] : [
      imagesTopbar,
      step("images-panel", "筛选图片与标注", "有图片时可按文件名或标注筛选已加载的图片。打开缩略图看大图，用左右方向键切换。"),
    ],
  };
}

export function historyGuide(aggregate: boolean): LocalGuide {
  const related = workspaces["/history"].related;
  return aggregate ? {
    id: "/history/aggregate", name: "历史任务 · 合并查看", related,
    steps: [
      step("timeline-header", "按顺序合并训练", "从历史列表选择至少两个不同的训练任务，按选中顺序串接阶段。用「关闭合并查看」返回历史列表。"),
      step("history-timeline", "阅读汇总时间线", "核对各阶段的指标与日志数量，再看串接的 Loss 和聚合日志。留意记录数限制提示，单次训练的产物与配置请回详情查看。"),
    ],
  } : {
    id: "/history/:taskId", name: "历史任务 · 任务详情", related,
    steps: [
      step("history-views", "切换详情视图", "在「概览」确认任务，在「指标」看趋势，在「产物」找样张和权重。排查异常时可对照「日志」和「配置」。"),
      step("history-detail", "核对任务与续训条件", "先看任务类型和状态。训练任务可通过「检查点续训」核对可用检查点，预处理任务没有此入口。「返回历史」回到任务列表。"),
    ],
  };
}
