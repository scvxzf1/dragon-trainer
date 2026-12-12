import { expect, test as base, type Locator, type Page } from "@playwright/test";
import { configFile, mockWorkspace } from "./fixtures";

const key = "dragon-next:onboarding:v1";
const imageDraft = "dragon-next:image-test:draft:v2";
const workspaceQuery = "?dataset=configs%2Fdatasets%2Fstudio.toml&subset=0&model_family=anima";
const local = "本页详细引导";
const global = "全局快速引导";

const getResponses: Record<string, unknown> = {
  "/api/data-management/roots": { ok: true, roots: [
    { id: "training-runs", label: "训练运行目录", path: "output/runs", access: "cleanup", size_state: "pending" },
  ] },
  "/api/data-management/entries": { ok: true, entries: [], size_bytes: 1024, size_state: "ready" },
  "/api/settings/distributed": { mode: "single" },
  "/api/preview/settings": { training_dir: "output", inference_dir: "images", custom_dir: "" },
  "/api/analysis/weights": { weights: [] },
  "/api/image-test/status": { status: "idle", running: false },
  "/api/environment/check": { ok: true, platform: {}, summary: { checks: 1 }, checks: [
    { level: "ok", group: "runtime", key: "python", message: "Python" },
  ] },
  "/api/training/history/config-group/timeline": {
    ok: true, tasks: [{ id: "first" }, { id: "second" }],
    segments: [{ task: { id: "first" } }, { task: { id: "second" } }],
    metrics: [{ loss: 1, source_task_id: "first" }, { loss: 0.5, source_task_id: "second" }],
  },
  "/api/config/dataset-masks": { ok: true, images: [], total: 0, offset: 0, config_revision: "revision" },
};

const test = base.extend<{ readonlyWorkspace: void }>({
  readonlyWorkspace: [async ({ page }, use) => {
    const errors: string[] = [];
    const writes: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (request) => {
      if (request.method() !== "GET") writes.push(`${request.method()} ${request.url()}`);
    });
    const mocks = await mockWorkspace(page);
    await page.route((url) => Object.hasOwn(getResponses, url.pathname), (route) =>
      route.request().method() === "GET"
        ? route.fulfill({ json: getResponses[new URL(route.request().url()).pathname] })
        : route.fallback());
    await use();
    expect.soft(errors).toEqual([]);
    expect.soft(writes).toEqual([]);
    expect.soft(mocks.writes).toEqual([]);
    expect.soft(mocks.unhandled).toEqual([]);
  }, { auto: true }],
});

const welcome = (page: Page) => page.getByRole("region", { name: "欢迎使用 Dragon Trainer" });
const dialog = (page: Page, name = local) => page.getByRole("dialog", { name, exact: true });
const button = (root: Locator, name: string) => root.getByRole("button", { name, exact: true });
const progress = (page: Page) => page.evaluate((name) => JSON.parse(localStorage.getItem(name)!), key);

async function openMenu(page: Page) {
  const trigger = page.getByRole("button", { name: "使用引导" });
  if (!await trigger.isVisible() && await page.getByRole("button", { name: "切换导航" }).isVisible()) {
    await page.getByRole("button", { name: "切换导航" }).click();
  }
  await trigger.click();
  const menu = page.getByRole("menu", { name: "使用引导" });
  await expect(menu).toBeVisible();
  return menu;
}

async function inViewport(card: Locator) {
  await expect.poll(() => card.evaluate((element) => {
    const rect = element.getBoundingClientRect();
    return rect.left >= 11 && rect.top >= 11 && rect.right <= innerWidth - 11 &&
      rect.bottom <= innerHeight - 11 && document.documentElement.scrollWidth <= innerWidth;
  })).toBe(true);
}

async function spotlight(page: Page, target: string) {
  const layer = page.locator(`[data-guide-target="${target}"]`);
  await expect(layer.locator("[data-guide-spotlight]")).toBeVisible();
  await expect(page.locator(`[data-guide="${target}"]:visible`)).toBeVisible();
}

test("first visit leaves forms and shortcuts available, Escape and dismissal persist", async ({ page }) => {
  await page.goto("/next/training");
  await expect(welcome(page)).toBeVisible();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "跳到工作区" })).toBeFocused();
  await page.getByRole("tab", { name: "训练计划" }).click();
  await expect(page.getByLabel("输出名称", { exact: true })).toHaveValue("studio-portrait");
  await page.keyboard.press("Escape");
  await expect(welcome(page)).toBeHidden();
  expect(await progress(page)).toMatchObject({
    version: 1, welcomeDismissed: true, globalCompleted: false, completedLocalPages: [],
  });
  await page.reload();
  await expect(page.getByRole("heading", { name: "训练配置", exact: true })).toBeVisible();
  await expect(welcome(page)).toBeHidden();
  await page.evaluate((name) => localStorage.setItem(name, "broken"), key);
  await page.reload();
  await button(welcome(page), "暂不需要").click();
  const menu = await openMenu(page);
  await expect(menu.getByRole("menuitem", { name: /训练配置 · 6 步/ })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(menu).toBeHidden();
  await expect(page.getByRole("button", { name: "使用引导" })).toBeFocused();
  await openMenu(page);
  await page.getByRole("heading", { name: "训练配置", exact: true }).click();
  await expect(menu).toBeHidden();
});

const globalRoute = [
  ["training", "app-nav"], ["training", "training-setup-header"], ["datasets", "dataset-topbar"],
  ["data", "data-storage"], ["queue", "queue-header"], ["monitor", "monitor-header"],
  ["history", "history-header"], ["preview", "preview-controls"], ["models", "models-header"],
  ["captioning", "caption-tabs"], ["settings", "settings-nav"], ["image-test", "image-status"],
  ["weight-analysis", "weight-source"], ["environment", "environment-header"],
];

test("global tour visits all 14 steps, describes subpages and replays from the directory", async ({ page }, info) => {
  const draft = JSON.stringify({ version: 2, file_path: configFile.path, draft: { prompt: "keep" } });
  const context = JSON.stringify({ version: 0, state: { configFile: configFile.path, preset: "low_vram" } });
  await page.addInitScript(({ name, draft, context }) => {
    localStorage.setItem(name, draft);
    localStorage.setItem("dragon-next.training-editor-view.v1", "stream");
    localStorage.setItem("dragon-next-training-context", context);
  }, { name: imageDraft, draft, context });
  await page.route((url) => url.pathname === "/api/training/gpus", (route) => route.fulfill({ json: { gpus: [] } }));
  await page.goto("/next/settings");
  await button(welcome(page), global).click();
  const card = dialog(page, global);
  for (const [index, [route, target]] of globalRoute.entries()) {
    await expect(page).toHaveURL(new RegExp(`/next/${route}$`));
    await expect(card).toContainText(`${index + 1} / 14`);
    await spotlight(page, target);
    await inViewport(card);
    if (route === "datasets") await expect(card).toContainText(/预览.*编辑蒙版.*打标/);
    if (route === "history") await expect(card).toContainText(/时间线.*单条详情/);
    if (route === "captioning") await expect(card).toContainText(/接入预设.*提示词预设.*本地资源.*候选标注/);
    if (index === 1) {
      await expect(page.getByLabel("当前硬件预设")).toHaveValue("low_vram");
      await expect(page.getByLabel("设备与并行设置")).toHaveAttribute("data-expanded", "true");
      await page.screenshot({ path: info.outputPath("global.png") });
    }
    await button(card, index === 13 ? "完成" : "下一步").click();
  }
  await expect(card).toBeHidden();
  expect((await progress(page)).globalCompleted).toBe(true);
  expect(await page.evaluate((name) => localStorage.getItem(name), imageDraft)).toBe(draft);
  expect(await page.evaluate(() => localStorage.getItem("dragon-next-training-context"))).toBe(context);
  const menu = await openMenu(page);
  await menu.getByRole("menuitem", { name: /全局快速引导/ }).click();
  await expect(page).toHaveURL(/\/training$/);
  await button(card, "步骤目录").click();
  await expect(card.getByRole("listitem")).toHaveCount(14);
  await card.getByRole("button", { name: /历史任务/ }).click();
  await expect(page).toHaveURL(/\/history$/);
  await button(card, "上一步").click();
  await expect(page).toHaveURL(/\/monitor$/);
  await expect(card).toContainText("6 / 14");
  await page.keyboard.press("ArrowRight");
  await expect(page).toHaveURL(/\/history$/);
  await expect(card).toContainText("7 / 14");
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/\/monitor$/);
  await button(card, "跳过").click();
  await expect(card).toBeHidden();
});

const localRoutes: [string, string[]][] = [
  ["training", ["training-library", "training-setup-header", "training-commands", "training-stages", "training-fields", "training-launch"]],
  ["datasets", ["dataset-topbar", "dataset-library", "dataset-commands", "dataset-defaults", "dataset-images"]],
  ["data", ["data-roots", "data-storage", "data-retention"]],
  ["queue", ["queue-header", "queue-stats", "queue-list", "queue-policy"]],
  ["monitor", ["monitor-header", "monitor-connection", "monitor-views"]],
  ["monitor?preview=running", ["monitor-header", "monitor-connection", "monitor-views"]],
  ["history", ["history-header", "history-filters", "history-groups", "history-list"]],
  ["history/aggregate?task=first&task=second", ["timeline-header", "history-timeline"]],
  ["history/fixture-run?view=config", ["history-views", "history-detail"]],
  ["preview", ["preview-controls", "preview-images", "preview-weights"]],
  ["models", ["models-library", "models-paths", "models-save"]],
  ["captioning", ["caption-tabs", "caption-main", "caption-jobs"]],
  ["captioning?job=caption-1", ["caption-tabs", "caption-jobs", "caption-main"]],
  ["captioning/providers", ["caption-tabs", "providers-header", "caption-providers"]],
  ["captioning/prompts", ["caption-tabs", "prompts-header", "caption-prompts"]],
  ["captioning/assets", ["caption-tabs", "assets-header", "caption-assets"]],
  ["settings", ["settings-nav", "settings-scale", "settings-save"]],
  ["image-test", ["image-parameters", "image-status", "image-output"]],
  ["weight-analysis", ["weight-source", "weight-results"]],
  ["environment", ["environment-header", "environment-summary"]],
  [`datasets/workspace/preview${workspaceQuery}`, ["images-topbar", "images-panel"]],
  [`datasets/workspace/masks${workspaceQuery}`, ["images-topbar", "mask-toolbar", "mask-workspace"]],
  [`datasets/masks${workspaceQuery}`, ["mask-toolbar", "mask-workspace"]],
  [`datasets/workspace/tagging${workspaceQuery}`, ["images-topbar", "caption-tabs", "caption-main"]],
  [`datasets/workspace/tagging/providers${workspaceQuery}`, ["images-topbar", "caption-tabs", "caption-providers"]],
  [`datasets/workspace/tagging/prompts${workspaceQuery}`, ["images-topbar", "caption-tabs", "caption-prompts"]],
  [`datasets/workspace/tagging/assets${workspaceQuery}`, ["images-topbar", "caption-tabs", "caption-assets"]],
  [`datasets/workspace/tagging${workspaceQuery}&job=caption-1`, ["images-topbar", "caption-tabs", "caption-main"]],
];

for (const [route, targets] of localRoutes) {
  test(`local guide covers ${route}`, async ({ page }) => {
    await page.goto(`/next/${route}`);
    await button(welcome(page), local).click();
    const card = dialog(page);
    for (const [index, target] of targets.entries()) {
      await expect(card).toContainText(`${index + 1} / ${targets.length}`);
      await spotlight(page, target);
      await expect(card.getByRole("region", { name: "关联界面" })).toBeVisible();
      await inViewport(card);
      await button(card, index === targets.length - 1 ? "完成" : "下一步").click();
    }
    await expect(card).toBeHidden();
    expect(new URL(page.url()).pathname + new URL(page.url()).search).toBe(`/next/${route}`);
    const saved = await progress(page);
    expect(saved.completedLocalPages).toHaveLength(1);
    expect(saved.globalCompleted).toBe(false);
  });
}

test("local replay, related guide and visit-only navigation", async ({ page }) => {
  await page.goto("/next/queue");
  await button(welcome(page), local).click();
  await button(dialog(page), "当前监控").click();
  await expect(page).toHaveURL(/\/monitor$/);
  await expect(dialog(page)).toContainText("1 / 3");
  await spotlight(page, "monitor-header");
  await page.keyboard.press("Escape");
  const menu = await openMenu(page);
  await menu.getByRole("menuitem", { name: /当前监控 · 3 步/ }).click();
  await dialog(page).getByLabel("仅前往该页").check();
  await button(dialog(page), "历史任务").click();
  await expect(page).toHaveURL(/\/history$/);
  await expect(dialog(page)).toBeHidden();
  expect((await progress(page)).completedLocalPages).toEqual([]);
  await page.goBack();
  await expect(page).toHaveURL(/\/monitor$/);
  await expect(dialog(page)).toBeHidden();
});

test("first visit from another page displays the default training config without persisting it", async ({ page }) => {
  await page.goto("/next/queue");
  await button(welcome(page), local).click();
  await button(dialog(page), "训练配置").click();
  await spotlight(page, "training-library");
  await expect(page.getByLabel("当前训练配置", { exact: true })).toHaveValue(configFile.path);
  await expect(page.getByLabel("当前训练配置", { exact: true })).toBeEnabled();
  expect(await page.evaluate(() => localStorage.getItem("dragon-next-training-context"))).toBeNull();
  expect(await page.evaluate(() => localStorage.getItem("dragon-next.training-devices.v1"))).toBeNull();
});

test("embedded recent training has its own replayable guide without changing the monitor URL", async ({ page }) => {
  await page.goto("/next/monitor");
  await page.getByRole("button", { name: "最近训练", exact: true }).click();
  await page.getByRole("button", { name: /Studio portrait/ }).click();
  await expect(page.getByRole("button", { name: "返回当前监控" })).toBeVisible();
  await button(welcome(page), local).click();
  await spotlight(page, "history-detail");
  await button(dialog(page), "下一步").click();
  await spotlight(page, "history-views");
  await button(dialog(page), "完成").click();
  expect((await progress(page)).completedLocalPages).toEqual(["/monitor/recent"]);
  const menu = await openMenu(page);
  await menu.getByRole("menuitem", { name: /最近训练 · 2 步/ }).click();
  await expect(dialog(page)).toContainText("1 / 2");
  await page.keyboard.press("Escape");
  await expect(page).toHaveURL(/\/monitor$/);
  await page.getByRole("button", { name: "返回当前监控" }).click();
  await expect((await openMenu(page)).getByRole("menuitem", { name: /当前监控 · 3 步/ })).toBeVisible();
});

test("canceling global start keeps the queue policy and cannot start a tour on a later visit", async ({ page }) => {
  await page.goto("/next/queue");
  const policy = page.getByLabel("任务失败后");
  await policy.selectOption("continue");
  await button(welcome(page), global).click();
  const guard = dialog(page, "放弃未保存修改？");
  await expect(guard).toContainText("队列策略");
  await button(guard, "继续编辑").click();
  await expect(page).toHaveURL(/\/queue$/);
  await expect(policy).toHaveValue("continue");
  await expect(dialog(page, global)).toBeHidden();
  await page.getByRole("button", { name: "还原", exact: true }).click();
  await page.getByRole("navigation", { name: "主导航" }).getByRole("link", { name: "训练配置" }).click();
  await expect(page).toHaveURL(/\/training$/);
  await expect(dialog(page, global)).toBeHidden();
});

test("icon-only navigation opens the mode menu with the keyboard", async ({ page }) => {
  await page.setViewportSize({ width: 900, height: 800 });
  await page.goto("/next/captioning");
  await page.locator('[data-guide="app-nav"]').evaluate((nav) =>
    nav.parentElement!.style.setProperty("--sidebar-width", "110px"));
  const trigger = page.getByRole("button", { name: "使用引导" });
  await expect(trigger.locator("span")).toBeHidden();
  await trigger.press("ArrowDown");
  const menu = page.getByRole("menu", { name: "使用引导" });
  await inViewport(menu);
  await page.keyboard.press("ArrowDown");
  await expect(menu.getByRole("menuitem", { name: /本页详细引导/ })).toBeFocused();
  await page.keyboard.press("Enter");
  await spotlight(page, "caption-tabs");
  await button(dialog(page), "下一步").click();
  await button(dialog(page), "下一步").click();
  await spotlight(page, "caption-jobs");
});

test("canceling the built-in unsaved guard preserves the draft and step", async ({ page }) => {
  await page.goto("/next/training");
  await page.getByRole("tab", { name: "训练计划" }).click();
  const output = page.getByLabel("输出名称", { exact: true });
  await expect(output).toHaveValue("studio-portrait");
  await output.fill("onboarding-unsaved");
  await button(welcome(page), local).click();
  await expect(dialog(page)).toBeVisible();
  await page.keyboard.press("Shift+Tab");
  expect(await dialog(page).evaluate((card) => card.contains(document.activeElement))).toBe(true);
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Control+b");
  await expect(page.getByLabel("训练配置库")).toBeVisible();
  await button(dialog(page), "训练队列").click();
  const guard = dialog(page, "放弃未保存修改？");
  await expect(guard).toContainText("未保存");
  await button(guard, "继续编辑").click();
  await expect(page).toHaveURL(/\/training$/);
  await expect(dialog(page)).toContainText("2 / 6");
  await expect(output).toHaveValue("onboarding-unsaved");
  await page.keyboard.press("Escape");
  await expect(dialog(page)).toBeHidden();
});

test("the dataset discard dialog takes priority and can cancel or continue", async ({ page }) => {
  await page.goto("/next/datasets");
  const source = page.getByLabel("原始图片目录", { exact: true });
  await source.fill("images/onboarding-draft");
  await button(welcome(page), local).click();
  await button(dialog(page), "训练配置").click();
  const guard = page.getByRole("dialog", { name: "放弃未保存修改？" });
  await button(guard, "继续编辑").click();
  await expect(dialog(page)).toContainText("1 / 5");
  await expect(source).toHaveValue("images/onboarding-draft");
  await button(dialog(page), "训练配置").click();
  await button(guard, "放弃修改并继续").click();
  await expect(page).toHaveURL(/\/training$/);
  await expect(dialog(page)).toContainText("1 / 6");
});

test("missing or collapsed targets center the card and steps stay usable", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("dragon-next.training-library-expanded", "false"));
  await page.goto("/next/training");
  await expect(page.locator('[data-guide="training-library"]')).toBeHidden();
  await button(welcome(page), local).click();
  const card = dialog(page);
  await expect(card).toBeVisible();
  await expect(page.locator("[data-guide-target]")).toHaveAttribute("data-placement", "center");
  await page.locator('[data-guide="training-setup-header"]').evaluate((element) => element.removeAttribute("data-guide"));
  await button(card, "下一步").click();
  await expect(card).toContainText("2 / 6");
  await page.waitForTimeout(850);
  await expect(page.locator("[data-guide-spotlight]")).toHaveCount(0);
  const offsets = await card.evaluate((element) => {
    const rect = element.getBoundingClientRect();
    return [rect.x + rect.width / 2 - innerWidth / 2, rect.y + rect.height / 2 - innerHeight / 2];
  });
  for (const offset of offsets) expect(Math.abs(offset)).toBeLessThan(1);
  await button(card, "下一步").click();
  await spotlight(page, "training-commands");
});

test("zoomed topbar and mobile layouts track the viewport without double scaling", async ({ page }, info) => {
  await page.route((url) => url.pathname === "/api/settings/global", (route) =>
    route.fulfill({ json: { ui_scale: 150, ui_scale_config: 200, dragon_motion_enabled: false } }));
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.goto("/next/training");
  await page.getByRole("button", { name: "切换为顶部栏" }).click();
  const menu = await openMenu(page);
  await inViewport(menu);
  await menu.getByRole("menuitem", { name: /全局快速引导/ }).click();
  await spotlight(page, "app-nav");
  const card = dialog(page, global);
  await button(card, "下一步").click();
  await spotlight(page, "training-setup-header");
  await expect.poll(async () => {
    const header = await page.locator('[data-guide="training-setup-header"]').boundingBox();
    const ring = await page.locator("[data-guide-spotlight]").boundingBox();
    return header && ring ? Math.abs(header.x - ring.x) + Math.abs(header.y - ring.y) + Math.abs(header.width - ring.width) : 100;
  }).toBeLessThan(2);
  await inViewport(card);
  await button(card, "步骤目录").click();
  for (const width of [768, 390]) {
    await page.setViewportSize({ width, height: 844 });
    await inViewport(card);
  }
  await page.keyboard.press("Escape");
  await expect(card).toBeHidden();
  await inViewport(await openMenu(page));
  await menu.getByRole("menuitem", { name: /本页详细引导/ }).click();
  await expect(page.getByRole("button", { name: "切换导航" })).toHaveAttribute("aria-expanded", "false");
  await inViewport(dialog(page));
  await page.screenshot({ path: info.outputPath("mobile.png") });
});

test("global tour can dive into current local guide, highlights step recommendations, and shows replay badges", async ({ page }) => {
  await page.goto("/next/training");
  await button(welcome(page), global).click();
  const globalCard = dialog(page, global);
  await expect(button(globalCard, "深入本页")).toHaveCount(0);
  await button(globalCard, "下一步").click();
  await expect(globalCard).toContainText("2 / 14");
  await button(globalCard, "下一步").click();
  await expect(page).toHaveURL(/\/datasets$/);
  await expect(globalCard).toContainText("3 / 14");

  // Dive directly from global tour into datasets local guide.
  await button(globalCard, "深入本页").click();
  const localCard = dialog(page);
  await expect(localCard).toContainText("1 / 5");
  await spotlight(page, "dataset-topbar");

  // Step 3 (dataset-commands) highlights 训练配置; complete all 5 steps.
  await button(localCard, "下一步").click();
  await button(localCard, "下一步").click();
  await expect(localCard).toContainText("3 / 5");
  await expect(button(localCard, "训练配置")).toHaveAttribute("data-recommended", "true");
  await button(localCard, "下一步").click();
  await button(localCard, "下一步").click();
  await expect(button(localCard, "打标工作台")).toHaveAttribute("data-recommended", "true");
  await button(localCard, "完成").click();
  await expect(localCard).toBeHidden();

  // Replay badge appears on /datasets local guide and remains repeatable.
  const menu = await openMenu(page);
  const localItem = menu.getByRole("menuitem", { name: /本页详细引导/ });
  await expect(localItem).toContainText("已看过 · 可重播");
  await localItem.click();
  await expect(dialog(page)).toContainText("1 / 5");
  await button(dialog(page), "跳过").click();
});
