import { chromium, expect } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';

const target = process.env.MASK_HOT_URL || 'http://127.0.0.1:20541';
const output = process.env.MASK_HOT_OUTPUT || '/tmp/dragon-mask-hot-check';
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(target)) throw new Error('Loopback fixture required');
const fixture = await fetch(`${target}/api/mask-hot-fixture`).then(response => response.json());
if (fixture.isolated !== true) throw new Error('Refusing writes outside the isolated fixture');
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome' });
const errors = [];
const checks = [];
const file = 'configs/datasets/mask-hot-test.toml';
const url = `${target}/next/datasets?${new URLSearchParams({ dataset: file })}`;
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
page.on('pageerror', error => errors.push(error.message));
async function command(name) { await page.getByRole('button', { name, exact: true }).click(); }
async function ensureImageList() {
  if (await page.getByRole('button', { name: /^garment-01\.png/ }).count() === 0) {
    await command('展开或收起图片列表');
  }
}
async function strokePixel() {
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  return page.getByLabel('蒙版编辑画布').evaluate(canvas => [...canvas.getContext('2d')
    .getImageData(Math.floor(canvas.width * .42), Math.floor(canvas.height * .45), 1, 1).data]);
}
async function draw() {
  const canvas = page.getByLabel('蒙版编辑画布');
  const box = await canvas.boundingBox();
  await page.mouse.move(box.x + box.width * .42, box.y + box.height * .45);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * .60, box.y + box.height * .6, { steps: 12 });
  await page.mouse.up();
}
try {
  await page.goto(url);
  await page.getByRole('button', { name: '打开子集 1 图片工作台' }).click();
  await expect(page.getByRole('heading', { name: '图片工作台' })).toBeVisible();
  await expect(page.getByRole('tab', { name: '预览' })).toHaveAttribute('aria-selected', 'true');
  await page.getByRole('tab', { name: '编辑蒙版' }).click();
  await expect(page.getByRole('button', { name: '清空忽略区域', exact: true })).toBeEnabled();
  await command('清空忽略区域');
  const transparent = await strokePixel();
  await command('原图预览');
  expect(await strokePixel()).toEqual(transparent);
  await command('叠加预览');
  await draw();
  expect(await strokePixel()).not.toEqual(transparent);
  await command('黑白蒙版');
  expect(await strokePixel()).toEqual([0, 0, 0, 255]);
  await command('叠加预览');
  await expect(page.getByText('未保存', { exact: true })).toBeVisible();
  await command('橡皮擦（恢复训练区域）');
  await draw();
  expect(await strokePixel()).toEqual(transparent);
  await command('黑白蒙版');
  expect(await strokePixel()).toEqual([255, 255, 255, 255]);
  await command('叠加预览');
  checks.push('transparent=training; tinted=ignored; brush black and eraser white pixels');
  await command('撤销');
  await command('重做');
  await command('撤销');
  await command('反选');
  await command('撤销');
  await command('放大');
  await command('缩小');
  await command('平移');
  await draw();
  await command('适应画布');
  checks.push('brush/eraser/undo/redo/invert/zoom/pan');
  await ensureImageList();
  await page.getByRole('button', { name: /^garment-02\.png/ }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await command('继续编辑');
  await expect(page.getByText('未保存', { exact: true })).toBeVisible();
  await page.getByRole('tab', { name: '预览' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await command('继续编辑');
  checks.push('dirty edit blocks workbench tab changes until confirmed');
  const saved = page.waitForResponse(response => response.url().includes('/dataset-masks/image') && response.request().method() === 'PUT');
  await command('保存');
  expect((await saved).status()).toBe(200);
  await expect(page.getByText('蒙版已保存', { exact: true })).toBeVisible();
  await command('重新加载蒙版');
  await expect(page.getByRole('button', { name: '保存', exact: true })).toHaveText('已保存');
  await command('黑白蒙版');
  const pixels = await page.getByLabel('蒙版编辑画布').evaluate(canvas => {
    const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let black = 0, white = 0;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] && data[i] === 0) black++;
      if (data[i + 3] && data[i] === 255) white++;
    }
    return { black, white };
  });
  expect(pixels.black).toBeGreaterThan(1000);
  expect(pixels.white).toBeGreaterThan(100);
  checks.push({ savedReloadCanvasPixels: pixels });
  await command('叠加预览');
  await command('应用到子集');
  const applied = page.waitForResponse(response => response.url().includes('/dataset-masks/apply'));
  await command('确认应用到 1 个子集');
  expect((await applied).status()).toBe(200);
  await expect(page.getByText('外部蒙版已启用', { exact: true })).toBeVisible();
  checks.push('real HTTP mask save/reload and subset apply');
  await expect(page.getByRole('button', { name: '清空忽略区域', exact: true })).toBeEnabled();
  await command('画笔（涂色忽略）');
  await page.screenshot({ path: `${output}/desktop.png` });
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  const peer = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  peer.on('pageerror', error => errors.push(error.message));
  await peer.goto(`${target}/next/datasets/workspace/masks?${new URLSearchParams({
    dataset: file, model_family: 'anima',
  })}`);
  await expect(peer.getByLabel('蒙版编辑画布')).toBeVisible({ timeout: 15000 });
  await expect(peer.getByRole('button', { name: '反选', exact: true })).toBeEnabled({ timeout: 15000 });
  await peer.getByRole('button', { name: '反选', exact: true }).click();
  await command('反选'); await command('保存');
  await expect(page.getByRole('button', { name: '保存', exact: true })).toHaveText('已保存');
  const conflict = peer.waitForResponse(response => response.url().includes('/dataset-masks/image') && response.request().method() === 'PUT');
  await peer.getByRole('button', { name: '保存', exact: true }).click();
  expect((await conflict).status()).toBe(409);
  await expect(peer.getByRole('alert')).toContainText('已变化');
  await expect(peer.getByText('未保存', { exact: true })).toBeVisible();
  await peer.close();
  await command('反选'); await command('保存');
  await expect(page.getByRole('button', { name: '保存', exact: true })).toHaveText('已保存');
  checks.push('two-tab stale write rejected; unsaved edit retained');
  await ensureImageList();
  await page.getByRole('button', { name: /^garment-02\.png/ }).click();
  await expect(page.getByRole('button', { name: '全部忽略', exact: true })).toBeEnabled();
  await command('全部忽略');
  await page.getByRole('button', { name: /^garment-03\.png/ }).click();
  await command('放弃修改并继续');
  await expect(page.locator('.mask-filename')).toHaveText('garment-03.png');
  await expect(page.getByRole('button', { name: '清空忽略区域', exact: true })).toBeEnabled();
  checks.push('discard and continue');
  await page.setViewportSize({ width: 390, height: 844 });
  await command('展开或收起蒙版工具');
  await command('适应画布');
  await page.waitForTimeout(150);
  await page.screenshot({ path: `${output}/mobile.png`, fullPage: true });
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  await command('清空忽略区域');
  await draw();
  await command('保存');
  await expect(page.getByRole('button', { name: '保存', exact: true })).toHaveText('已保存');
  await command('展开或收起蒙版工具');
  await page.screenshot({ path: `${output}/mobile-canvas.png`, fullPage: true });
  await ensureImageList();
  await page.screenshot({ path: `${output}/mobile-images.png`, fullPage: true });
  await page.getByRole('button', { name: /^garment-01\.png/ }).click();
  await expect(page.locator('.mask-filename')).toHaveText('garment-01.png');
  checks.push('mobile canvas draw/save/image list; no horizontal overflow');
  await page.getByRole('tab', { name: '预览' }).click();
  await expect(page.getByRole('region', { name: '子集 1 图片与标注' })).toBeVisible();
  await expect(page.getByRole('img', { name: 'garment-01.png' })).toBeVisible();
  await page.screenshot({ path: `${output}/mobile-workbench-preview.png`, fullPage: true });
  await page.getByRole('tab', { name: '打标' }).click();
  await expect(page.getByLabel('数据集预设')).toHaveValue(file);
  await expect(page.getByLabel('图片组')).toHaveValue('0');
  await expect(page.getByText('图片来源')).toBeVisible();
  await page.getByLabel('图片组').selectOption('1');
  await expect(page.getByLabel('图片组')).toHaveValue('1');
  await expect(page.getByText('mask-hot-test · 子集 2')).toBeVisible();
  await page.getByRole('tab', { name: '预览' }).click();
  await expect(page.getByRole('region', { name: '子集 2 图片与标注' })).toBeVisible();
  await page.getByRole('tab', { name: '打标' }).click();
  await expect(page.getByLabel('图片组')).toHaveValue('1');
  await page.screenshot({ path: `${output}/mobile-workbench-tagging.png`, fullPage: true });
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  checks.push('preview and tagging tabs retain the active dataset and subset');
  const secondSubset = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  secondSubset.on('pageerror', error => errors.push(error.message));
  await secondSubset.goto(`${target}/next/datasets/workspace/tagging?${new URLSearchParams({ dataset: file, subset: '1' })}`);
  await expect(secondSubset.getByLabel('图片组')).toHaveValue('1');
  await expect(secondSubset.getByText('mask-hot-test · 子集 2')).toBeVisible();
  await secondSubset.close();
  checks.push('direct tagging link preselects the requested nonzero subset');
  await page.getByRole('button', { name: '返回数据集' }).click();
  await expect(page).toHaveURL(/\/next\/datasets\?dataset=/);
  checks.push('workbench returns to the dataset editor entry');
  const browserBack = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  browserBack.on('pageerror', error => errors.push(error.message));
  await browserBack.goto(url);
  await browserBack.getByRole('button', { name: '打开子集 1 图片工作台' }).click();
  await expect(browserBack.getByRole('heading', { name: '图片工作台' })).toBeVisible();
  await browserBack.getByRole('tab', { name: '打标' }).click();
  await browserBack.goBack();
  await expect(browserBack).toHaveURL(/\/next\/datasets\?dataset=/);
  await expect(browserBack.getByRole('heading', { name: 'mask-hot-test.toml' })).toBeVisible();
  await browserBack.close();
  checks.push('browser back returns from a workbench tab to the source dataset page');
  expect(errors).toEqual([]);
} catch (error) {
  await page.screenshot({ path: `${output}/failure.png`, fullPage: true });
  console.log(await page.locator('body').innerText());
  throw error;
} finally {
  await writeFile(`${output}/report.json`, JSON.stringify({ fixture, checks, errors }, null, 2));
  await browser.close();
  console.log(JSON.stringify({ output, checks, errors }, null, 2));
}
