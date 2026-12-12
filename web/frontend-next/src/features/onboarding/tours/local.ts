import { pageNames } from "../../../app/navigation";
import { captionGuide, historyGuide, imageGuide } from "./subpages";
import { step, type LocalGuide } from "./types";
import { workspaces } from "./workspaces";

export function localGuide(pathname: string, search = ""): LocalGuide | null {
  const path = pathname.replace(/\/+$/, "");
  const params = new URLSearchParams(search);
  if (/^\/datasets\/(?:workspace(?:\/|$)|masks$)/.test(path)) return imageGuide(path, params);
  if (/^\/captioning(?:\/|$)/.test(path)) return captionGuide(path, params);
  if (/^\/history\/[^/]+$/.test(path)) return historyGuide(path === "/history/aggregate");
  if (path === "/monitor" && params.get("preview") === "running") {
    const monitor = workspaces["/monitor"];
    return {
      id: "/monitor?preview=running", name: "当前监控 · 运行态预览", related: monitor.related,
      steps: [
        step("monitor-header", "熟悉运行态布局", "这是示例任务，停止按钮不可用。右侧「最近训练」仍可查看历史记录。"),
        step("monitor-connection", "区分预览与实时监控", "预览使用示例数据。点击「退出预览」后再核对真实任务的实时连接和快照时间。"),
        monitor.steps[2],
      ],
    };
  }
  if (!Object.hasOwn(workspaces, path)) return null;
  const id = path as keyof typeof workspaces;
  return { id, name: pageNames[id], ...workspaces[id] };
}
