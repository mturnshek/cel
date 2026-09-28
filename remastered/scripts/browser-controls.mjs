import { chromium, expect } from '@playwright/test';
import { PNG } from 'pngjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
await mkdir('test-results', { recursive: true });
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: [],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1200, height: 1200 },
    deviceScaleFactor: 1,
  });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  await page.goto(process.env.BASE_URL || 'http://127.0.0.1:5173/');
  await expect(
    page.getByRole('button', { name: 'Play', exact: true }),
  ).toBeEnabled({ timeout: 30000 });
  await expect(page.locator('.frame-number')).toHaveText('Step 0');
  await expect(page.locator('.frame small')).toHaveText('Paused');
  await expect(page.locator('header,.meta,.help,.engine-status')).toHaveCount(
    0,
  );
  const initial = PNG.sync.read(await page.locator('canvas').screenshot());
  assert.deepEqual(
    Array.from(
      initial.data.subarray((360 * 720 + 360) * 4, (360 * 720 + 360) * 4 + 4),
    ),
    [0, 3, 255, 255],
    'Center seed is visible on initial load',
  );
  const frame = () =>
    page
      .locator('output')
      .innerText()
      .then((v) => Number(v.replaceAll(',', '')));
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('output')).toHaveText('1');
  await page.keyboard.press('ArrowLeft');
  await expect(page.locator('output')).toHaveText('0');
  await page.waitForTimeout(100);
  const shot = PNG.sync.read(await page.locator('canvas').screenshot());
  console.log(
    'canvas pixels',
    Array.from(shot.data.subarray(0, 4)),
    Array.from(
      shot.data.subarray((360 * 720 + 360) * 4, (360 * 720 + 360) * 4 + 4),
    ),
  );
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save PNG' }).click();
  const download = await downloadPromise;
  assert.match(
    download.suggestedFilename(),
    /^cel-snowflakes_flashing-frame-000000-/,
  );
  await download.saveAs('test-results/export-test.png');
  const fs = await import('node:fs/promises');
  const png = PNG.sync.read(await fs.readFile('test-results/export-test.png'));
  assert.equal(png.width, 720);
  assert.equal(png.height, 720);
  assert.deepEqual(Array.from(png.data.subarray(0, 4)), [0, 3, 30, 255]);
  assert.deepEqual(
    Array.from(
      png.data.subarray((360 * 720 + 360) * 4, (360 * 720 + 360) * 4 + 4),
    ),
    [0, 3, 255, 255],
  );
  assert.deepEqual(
    shot.data,
    png.data,
    'Rendered canvas must equal exported pixels',
  );
  await page.keyboard.press('Space');
  await expect(
    page.getByRole('button', { name: 'Pause', exact: true }),
  ).toBeEnabled();
  await expect(page.locator('.frame small')).toHaveText('Playing · 60 fps');
  await page.waitForTimeout(250);
  assert.ok((await frame()) > 5);
  await page.keyboard.press('ArrowLeft');
  await expect(
    page.getByRole('button', { name: 'Play', exact: true }),
  ).toBeEnabled();
  await page.waitForTimeout(40);
  const stopped = await frame();
  await page.waitForTimeout(100);
  assert.equal(await frame(), stopped);
  await expect(
    page
      .getByRole('combobox', { name: 'Preset', exact: true })
      .locator('option'),
  ).toHaveCount(5);
  await page
    .getByRole('combobox', { name: 'Engine', exact: true })
    .selectOption('false');
  await expect(
    page
      .getByRole('combobox', { name: 'Preset', exact: true })
      .locator('option'),
  ).toHaveCount(9);
  await page.getByRole('combobox', { name: 'Preset', exact: true }).focus();
  await page
    .getByRole('combobox', { name: 'Preset', exact: true })
    .selectOption('4');
  await expect(page.locator('output')).toHaveText('0');
  await expect(
    page
      .getByRole('combobox', { name: 'Engine', exact: true })
      .locator('option:checked'),
  ).toHaveText('CPU');
  await expect
    .poll(() => page.locator('canvas').evaluate((c) => c.width))
    .toBe(400);
  await expect
    .poll(() => page.locator('canvas').evaluate((c) => c.height))
    .toBe(400);
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('output')).toHaveText('1');
  await page
    .getByRole('combobox', { name: 'Engine', exact: true })
    .selectOption('true');
  await expect(
    page.getByRole('combobox', { name: 'Preset', exact: true }),
  ).toHaveValue('0');
  await expect(
    page
      .getByRole('combobox', { name: 'Preset', exact: true })
      .locator('option'),
  ).toHaveCount(5);
  await page
    .getByRole('combobox', { name: 'Preset', exact: true })
    .selectOption('2');
  await expect(
    page
      .getByRole('combobox', { name: 'Engine', exact: true })
      .locator('option:checked'),
  ).toHaveText('GPU');
  await expect
    .poll(() => page.locator('canvas').evaluate((c) => c.width))
    .toBe(960);
  await expect
    .poll(() => page.locator('canvas').evaluate((c) => c.height))
    .toBe(640);
  await page.locator('body').click({ position: { x: 10, y: 10 } });
  await page.keyboard.down('ArrowRight');
  await page.waitForTimeout(70);
  const early = await frame();
  assert.equal(early, 1);
  await page.waitForTimeout(250);
  const middle = await frame();
  assert.ok(middle >= 10 && middle <= 20, `middle ${middle}`);
  await page.waitForTimeout(350);
  const fast = await frame();
  assert.ok(fast >= 55 && fast <= 90, `fast ${fast}`);
  await page.keyboard.up('ArrowRight');
  await page.waitForTimeout(40);
  const released = await frame();
  await page.waitForTimeout(100);
  assert.equal(await frame(), released);
  await page
    .getByRole('combobox', { name: 'Preset', exact: true })
    .selectOption('0');
  await page.locator('body').click({ position: { x: 10, y: 10 } });
  await page.keyboard.down('ArrowRight');
  await page.waitForTimeout(1800);
  await page.keyboard.up('ArrowRight');
  await page.waitForTimeout(40);
  assert.ok(
    (await frame()) > 100,
    'Continued hold advances the displayed frame counter',
  );
  await page.screenshot({
    path: 'test-results/browser-playing.png',
    fullPage: true,
  });
  // Pointer holds must share every keyboard acceleration tier and pause playback.
  await page
    .getByRole('combobox', { name: 'Preset', exact: true })
    .selectOption('0');
  await expect(
    page.getByRole('button', { name: 'Play', exact: true }),
  ).toBeEnabled();
  await page.keyboard.press('Space');
  const next = page.getByRole('button', { name: 'Next step', exact: true });
  await next.hover();
  await page.mouse.down();
  await expect(
    page.getByRole('button', { name: 'Play', exact: true }),
  ).toBeEnabled();
  await expect(page.locator('.frame small')).toHaveText('Stepping · 60 fps');
  await page.waitForTimeout(550);
  await expect(page.locator('.frame small')).toHaveText('Stepping · 240 fps');
  await page.waitForTimeout(4500);
  await expect(page.locator('.frame small')).toHaveText('Stepping · 2400 fps');
  await page.mouse.up();
  await expect(page.locator('.frame small')).toHaveText('Paused');
  await page.waitForTimeout(100);
  const pointerStopped = await frame();
  await page.waitForTimeout(100);
  assert.equal(await frame(), pointerStopped);
  assert.deepEqual(errors, []);
  console.log(
    'PASS controls, preset engines, resizing, timing, PNG, and display pixels',
    { early, middle, fast },
  );
  await writeFile(
    'test-results/browser-controls.json',
    JSON.stringify({ passed: true, early, middle, fast, errors }, null, 2) +
      '\n',
  );
} finally {
  await browser.close();
}
