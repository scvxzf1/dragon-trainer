import { Outlet, useRouteError, Link, useLocation } from "react-router-dom";
import { useEffect, type CSSProperties } from "react";
import { Topbar } from "./Topbar";
import { useUIPreferences } from "./uiPreferences";

export function AppShell() {
  const location = useLocation();
  const scale = useUIPreferences(location.pathname + location.search);
  useEffect(() => {
    if (location.hash === "#workspace") {
      document.getElementById("workspace")?.focus();
    }
  }, [location.pathname, location.hash]);
  const uiViewportHeight = `calc(100dvh / ${scale.global})`;
  const contentViewportHeight = `calc(100dvh / ${scale.global * scale.content})`;
  const fixedHeight = ["/training", "/datasets", "/datasets/masks", "/monitor", "/history", "/settings", "/queue"].includes(location.pathname)
    || location.pathname.startsWith("/datasets/workspace");
  return (
    <div
      className="next-layout"
      data-training-workspace={location.pathname === "/training"}
      data-monitor-workspace={location.pathname === "/monitor"}
      data-dataset-workspace={location.pathname === "/datasets"}
      data-settings-workspace={location.pathname === "/settings"}
      data-history-workspace={location.pathname === "/history"}
      data-mask-workspace={location.pathname === "/datasets/masks"}
      data-queue-workspace={location.pathname === "/queue"}
      data-dataset-image-workspace={location.pathname.startsWith("/datasets/workspace")}
      style={{
        zoom: scale.global,
        "--ui-viewport-height": uiViewportHeight,
        minHeight: uiViewportHeight,
        height: fixedHeight ? uiViewportHeight : undefined,
      } as CSSProperties}
    >
      <Link
        className="skip-link"
        to={{
          pathname: location.pathname,
          search: location.search,
          hash: "#workspace",
        }}
      >
        跳到工作区
      </Link>
      <Topbar />
      <div
        id="workspace"
        className="next-content"
        tabIndex={-1}
        style={{
          zoom: scale.content,
          "--content-viewport-height": contentViewportHeight,
        } as CSSProperties}
      >
        <Outlet />
      </div>
    </div>
  );
}
export function RouteError() {
  const error = useRouteError();
  return (
    <main className="error-panel" role="alert">
      <h1>工作区未能加载</h1>
      <p>
        {error instanceof Error
          ? error.message
          : "页面不存在或资源暂时不可用。"}
      </p>
      <div className="toolbar">
        <Link to="/training">训练配置</Link>
      </div>
    </main>
  );
}
