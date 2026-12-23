import { expect, test } from "@playwright/test";
import { mockWorkspace } from "./fixtures";

for (const width of [1440, 390]) {
  test(`preflight locates fields across categories ${width}`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 900 });
    const mocks = await mockWorkspace(page);
    await page.route("**/api/training/preflight", (route) => route.fulfill({
      json: {
        ok: true,
        summary: { errors: 0, warnings: 5, checks: 5 },
        checks: ["compile_dynamic_seq", "base_compute", "dataset_1_cache_dir", "preview_text_cache", "runtime_only_check"].map((key) => ({
          level: "warning", key, message: `Check ${key}`,
        })),
      },
    }));
    await page.goto("/next/training");
    await page.getByRole("button", { name: "显存优化", exact: true }).click();
    await expect(page.getByRole("region", { name: "当前显存优化链路" })).toBeVisible();
    await page.getByRole("button", { name: "预检", exact: true }).click();
    const targets = [
      ["compile_dynamic_seq", "compile_dynamic_seq", /设备与性能/],
      ["base_compute", "base_compute", /设备与性能/],
      ["dataset_1_cache_dir", "dataset_config", /输入准备/],
      ["preview_text_cache", "use_text_cache", /输入准备/],
    ] as const;
    await expect(page.getByText("Check runtime_only_check", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "定位 runtime_only_check" })).toHaveCount(0);
    for (const [key, target, stage] of targets) {
      await page.getByRole("button", { name: `定位 ${key}`, exact: true }).click();
      await expect(page.getByRole("dialog")).toHaveCount(0);
      await expect(page.getByRole("tab", { name: stage })).toHaveAttribute("aria-selected", "true");
      await expect(page.getByLabel("搜索参数")).toHaveValue(target);
      await expect(page.getByLabel("参数视图")).toHaveValue(target === "dataset_config" ? "applicable" : "all");
      const field = page.locator(`#training-field-${target}`);
      await expect(field).toBeVisible();
      const control = field.locator("input, select, textarea, [role=switch]");
      if (await control.isDisabled()) await expect(field).toBeFocused();
      else await expect(control).toBeFocused();
      await expect(page.getByRole("tabpanel").getByText("当前分类没有符合筛选条件的配置项。")).toHaveCount(0);
      await page.screenshot({ path: info.outputPath(`${key}.png`) });
      await page.getByRole("tab", { name: /输入准备/ }).click();
      await page.getByLabel("参数视图").selectOption("changed");
      await page.getByRole("button", { name: "预览与预检", exact: true }).click();
    }
    expect(mocks.writes).toEqual([]);
    expect(mocks.unhandled).toEqual([]);
  });
}
