import { test, expect, type Page } from "@playwright/test";
import { mockWorkspace } from "./fixtures";

async function fixture(page: Page) {
  const mocks = await mockWorkspace(page);
  const datasets = [
    {
      source_dir: "images/studio",
      image_dir: "cache/studio",
      num_repeats: 2,
      settings: { keep_tokens: 1 },
    },
    {
      source_dir: "images/reference",
      image_dir: "cache/reference",
      num_repeats: 3,
      is_reg: true,
      settings: {},
    },
  ];
  await page.route("**/api/config/dataset-presets/read?*", (route) =>
    route.fulfill({
      json: {
        ok: true,
        file: "configs/datasets/studio.toml",
        name: "studio",
        content: "",
        datasets,
        defaults: { resolution: 1024, batch_size: 1 },
        readonly: false,
        summary: { dataset_count: 2 },
      },
    }),
  );
  return mocks;
}

for (const width of [1440, 390]) {
  test(`dataset modal preview and multi-subset drafts ${width}`, async ({
    page,
  }, info) => {
    await page.setViewportSize({ width, height: 900 });
    const mocks = await fixture(page);
    await page.goto("/next/training");
    const trigger = page.getByRole("button", {
      name: "选择与配置数据集",
      exact: true,
    });
    await trigger.click();
    const dialog = page.getByRole("dialog", { name: "选择与配置数据集" });
    await expect(dialog).toBeVisible();
    await expect(page.getByLabel("子集 2 重复次数")).toHaveValue("3");
    await expect(
      dialog.locator(".training-dataset-thumbnails img").first(),
    ).toBeVisible();
    expect(
      await dialog
        .locator(".training-dataset-thumbnails img")
        .first()
        .evaluate((node) => (node as HTMLImageElement).naturalWidth),
    ).toBeGreaterThan(0);
    await expect(dialog.getByText("3 张", { exact: true })).toHaveCount(2);
    await page.screenshot({
      path: info.outputPath(`dataset-dialog-${width}.png`),
    });
    expect(
      await dialog.evaluate((node) => node.scrollWidth <= node.clientWidth),
    ).toBe(true);
    await dialog.locator(".training-dataset-thumbnails button").first().click();
    await expect(dialog.getByLabel("图像详情")).toBeVisible();
    await dialog.getByRole("button", { name: "收起图像" }).click();
    await page.getByLabel("子集 2 重复次数").fill("6");
    await expect(
      dialog.getByRole("button", { name: "使用此数据集" }),
    ).toBeDisabled();
    await dialog.getByRole("button", { name: "取消", exact: true }).click();
    const cancelDiscard = page.getByRole("dialog", { name: "放弃未保存修改？" });
    await cancelDiscard.getByRole("button", { name: "继续编辑" }).click();
    await expect(dialog).toBeVisible();
    await expect(page.getByLabel("子集 2 重复次数")).toHaveValue("6");
    await dialog.getByRole("button", { name: "取消", exact: true }).click();
    const acceptDiscard = page.getByRole("dialog", { name: "放弃未保存修改？" });
    await acceptDiscard.getByRole("button", { name: "放弃修改" }).click();
    await expect(dialog).not.toBeVisible();
    await expect(trigger).toBeFocused();
    await expect(page.getByLabel("数据集配置", { exact: true })).toHaveValue(
      "configs/datasets/studio.toml",
    );
    expect(mocks.writes).toEqual([]);
  });
}

test("saves blueprint parameters separately from applying the reference", async ({
  page,
}) => {
  await fixture(page);
  const writes: Record<string, unknown>[] = [];
  await page.route(
    (url) => url.pathname === "/api/config/dataset-presets",
    async (route) => {
      if (route.request().method() !== "PUT") return route.fallback();
      const body = route.request().postDataJSON();
      writes.push(body);
      await route.fulfill({
        json: { ok: true, ...body, content: "", summary: { dataset_count: 2 } },
      });
    },
  );
  await page.goto("/next/training");
  await page.getByRole("button", { name: "选择与配置数据集" }).click();
  await page.getByLabel("子集 1 重复次数").fill("5");
  await page.getByRole("button", { name: "保存蓝图参数" }).click();
  await page.getByRole("dialog", { name: "保存共享数据集蓝图？" }).getByRole("button", { name: "确认保存" }).click();
  await expect(page.getByText("蓝图参数已保存")).toBeVisible();
  expect(writes).toHaveLength(1);
  expect(writes[0]).toMatchObject({
    datasets: [
      { num_repeats: 5, settings: { keep_tokens: 1 } },
      { num_repeats: 3, is_reg: true },
    ],
  });
  await page.getByRole("button", { name: "使用此数据集" }).click();
  await expect(page.getByRole("dialog")).not.toBeVisible();
});

test("dataset management validates the initial deep link against the library", async ({
  page,
}) => {
  const mocks = await mockWorkspace(page);
  const reads: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (url.pathname === "/api/config/dataset-presets/read")
      reads.push(url.searchParams.get("file") || "");
  });
  await page.goto("/next/datasets?dataset=missing.toml");
  await expect(
    page.getByRole("heading", { name: "studio.toml", exact: true }),
  ).toBeVisible();
  expect(reads).not.toContain("missing.toml");
  expect(mocks.writes).toEqual([]);
});

test("dataset library recovers from an offline response into a confirmed empty state", async ({ page }) => {
  const mocks = await mockWorkspace(page);
  const attempts: string[] = [];
  let recovered = false;
  await page.route((url) => url.pathname === "/api/config/dataset-presets", async (route) => {
    attempts.push(route.request().method());
    if (!recovered) {
      return route.fulfill({ status: 503, json: { error: "dataset library unavailable" } });
    }
    return route.fulfill({ json: { ok: true, presets: [], groups: [] } });
  });

  await page.goto("/next/datasets");
  await expect(page.getByRole("alert")).toContainText("dataset library unavailable");
  const attemptsBeforeManualRetry = attempts.length;
  expect(attemptsBeforeManualRetry).toBeGreaterThan(0);
  recovered = true;
  await page.getByRole("button", { name: "重试", exact: true }).click();
  await expect(page.locator(".dataset-library")).toContainText("没有匹配的数据集预设");
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(attempts).toHaveLength(attemptsBeforeManualRetry + 1);
  expect(attempts.every((method) => method === "GET")).toBe(true);
  expect(mocks.writes).toEqual([]);
  expect(mocks.unhandled).toEqual([]);
});

test("dataset library keeps its workspace in a loading gate until presets arrive", async ({ page }) => {
  const mocks = await mockWorkspace(page);
  let announceStarted = () => {};
  let releaseResponse = () => {};
  const started = new Promise<void>(resolve => { announceStarted = resolve; });
  const responseGate = new Promise<void>(resolve => { releaseResponse = resolve; });
  await page.route(
    url => url.pathname === "/api/config/dataset-presets",
    async route => {
      if (route.request().method() !== "GET") return route.fallback();
      announceStarted();
      await responseGate;
      return route.fallback();
    },
  );

  await page.goto("/next/datasets");
  await started;
  await expect(page.locator(".dataset-workspace")).toHaveAttribute("aria-busy", "true");
  await expect(page.getByText("正在读取预设库", { exact: true })).toBeVisible();

  releaseResponse();
  await expect(page.locator(".dataset-workspace")).toHaveAttribute("aria-busy", "false");
  await expect(page.locator(".dataset-library")).toContainText("Studio");
  expect(mocks.writes).toEqual([]);
  expect(mocks.unhandled).toEqual([]);
});

test("training dataset picker preserves group order while filtering by path", async ({ page }) => {
  const mocks = await mockWorkspace(page);
  const alpha = { path: "configs/datasets/a.toml", label: "Alpha", summary: { source_dir: "images/alpha" } };
  const beta = { path: "configs/datasets/b.toml", label: "Beta", summary: { source_dir: "images/beta" } };
  await page.route((url) => url.pathname === "/api/config/dataset-presets", (route) =>
    route.fulfill({ json: {
      presets: [alpha, beta],
      groups: [
        { id: "second", label: "第二组", files: [beta] },
        { id: "first", label: "第一组", files: [alpha] },
      ],
    } }),
  );
  await page.goto("/next/training");
  await page.getByRole("button", { name: "选择与配置数据集", exact: true }).click();
  const library = page.getByRole("complementary", { name: "数据集蓝图库" });
  await expect(library.locator("section h3")).toHaveText(["第二组", "第一组"]);
  await library.getByRole("searchbox", { name: "搜索数据集蓝图" }).fill("alpha");
  await expect(library.locator("section h3")).toHaveText(["第一组"]);
  await expect(library.getByRole("button", { name: /Alpha/ })).toContainText("configs/datasets/a.toml");
  await expect(library.getByText("Beta", { exact: true })).toHaveCount(0);
  expect(mocks.writes).toEqual([]);
  expect(mocks.unhandled).toEqual([]);
});
