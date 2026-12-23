import { expect, test, type Page } from "@playwright/test";
import { mockWorkspace } from "./fixtures";

async function followSwapHelp(page: Page) {
  await page.locator("#training-field-base_compute .training-field-help-trigger").click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("button", { name: /blocks_to_swap/ }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.locator("#training-control-blocks_to_swap")).toBeFocused();
  await expect(page.locator("#training-field-blocks_to_swap")).toHaveAttribute("data-locate-pulse", "true");
}

for (const width of [1440, 390]) {
  test(`memory presets, field links and filtered groups at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    const mocks = await mockWorkspace(page);
    await page.goto("/next/training");
    await page.getByRole("button", { name: "暂不需要" }).click();
    await page.getByRole("button", { name: "显存优化", exact: true }).click();
    const deck = page.getByRole("region", { name: "当前显存优化链路" });
    await expect(deck.locator(".training-memory-node")).toHaveCount(5);
    await expect(deck).toContainText("56 块 · 上限交换 54");
    const presets = page.getByRole("region", { name: "显存优化预设" });
    const swap = presets.getByRole("button", { name: "应用预设「重算 + 块交换」" });
    await expect(swap).toBeEnabled();
    await swap.hover();
    await expect(presets).toContainText("「重算 + 块交换」将修改");
    await page.screenshot({ path: info.outputPath("presets.png") });
    await swap.click();
    await expect(deck).toContainText("手动 8 块");
    await followSwapHelp(page);
    const blocks = page.locator("#training-control-blocks_to_swap");
    await blocks.fill("4");
    await blocks.press("Enter");
    await presets.getByRole("button", { name: "撤回「重算 + 块交换」" }).click();
    await expect(deck).toContainText("手动 4 块");
    await expect(presets.getByRole("button", { name: "撤回最近方案" })).toBeDisabled();

    await page.getByLabel("搜索参数").fill("preprocess_memory_profile");
    const extended = page.getByRole("button", { name: /扩展与工程调优/ });
    const profile = page.locator("#training-field-preprocess_memory_profile");
    await expect(profile).toBeVisible();
    await extended.click();
    await expect(profile).toBeHidden();
    await extended.click();
    await expect(profile).toBeVisible();
    await page.getByRole("button", { name: "清空参数搜索" }).click();
    await expect(extended).toHaveAttribute("aria-expanded", "false");
    await page.getByRole("button", { name: "返回常规配置" }).click();
    await page.getByRole("tab", { name: /设备与性能/ }).click();
    await followSwapHelp(page);
    await expect(blocks).toHaveValue("4");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    expect(mocks.writes).toEqual([]);
    expect(mocks.unhandled).toEqual([]);
  });

  test(`offline quantization links to memory without replacing layout preference at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    const mocks = await mockWorkspace(page);
    await page.route("**/api/base-quantize/catalog", (route) => route.fulfill({ json: {
      ok: true, families: [{ id: "krea2_raw", label: "Krea-2" }],
      formats: [{
        id: "mixed_nf4", label: "Mixed NF4", supported_families: ["krea2_raw"],
        family_capabilities: { krea2_raw: { policies: ["main-mlp", "aqlora"], source_kinds: ["file"] } },
        defaults: { policy: "main-mlp", score_device: "cpu", quantize_device: "cpu" },
        options: { devices: ["cpu", "cuda"], aqlora_scopes: ["main-blocks", "main-mlp"] },
        presets: [{ id: "nf4_main_mlp", label: "Main-MLP", params: { policy: "main-mlp" } }],
      }],
    } }));
    await page.route("**/api/base-quantize/status", (route) => route.fulfill({
      json: { ok: true, status: "idle", running: false, logs: [], history: [] },
    }));
    await page.goto("/next/base-quantize");
    await page.getByRole("button", { name: "暂不需要" }).click();
    await expect(page.getByRole("heading", { name: "选择量化格式与预设" })).toBeVisible();
    await page.screenshot({ path: info.outputPath("quantize.png") });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.getByRole("link", { name: "显存优化配置" }).click();
    await expect(page.getByRole("region", { name: "当前显存优化链路" })).toContainText("56 块", { timeout: 15000 });
    await page.screenshot({ path: info.outputPath("memory.png") });
    expect(await page.evaluate(() => localStorage.getItem("dragon-next.training-editor-view.v1"))).toBeNull();
    expect(mocks.writes).toEqual([]);
    expect(mocks.unhandled).toEqual([]);
  });
}
