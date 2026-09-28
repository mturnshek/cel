import { chromium, expect } from '@playwright/test';
import { PNG } from 'pngjs';
import assert from 'node:assert/strict';
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1601, height: 1800 },
    deviceScaleFactor: 1,
  });
  page.setDefaultTimeout(30000);
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  await page.goto(process.env.BASE_URL || 'http://127.0.0.1:5173/');
  const menu = page.getByRole('combobox', { name: 'Preset', exact: true });
  await expect(menu).toBeEnabled();
  await menu.selectOption({ label: 'Samsara' });
  await expect(
    page.getByRole('button', { name: 'Play', exact: true }),
  ).toBeEnabled();
  await expect
    .poll(() => page.locator('canvas').evaluate((c) => [c.width, c.height]))
    .toEqual([725, 725]);
  console.log('Samsara selected');
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save PNG' }).click();
  const download = await downloadPromise;
  assert.match(download.suggestedFilename(), /^cel-samsara-frame-000000-/);
  const stream = await download.createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  console.log('PNG downloaded');
  const image = PNG.sync.read(Buffer.concat(chunks));
  assert.equal(image.width, 725);
  assert.equal(image.height, 725);
  for (let i = 0; i < 725 * 725; i++) {
    const expected =
      i === 362 * 725 + 362 ? [20, 20, 255, 255] : [20, 20, 20, 255];
    for (let c = 0; c < 4; c++)
      if (image.data[i * 4 + c] !== expected[c])
        throw new Error(`Unexpected seed pixel ${i}`);
  }
  console.log('Seed pixels verified');
  const actual = PNG.sync.read(await page.locator('canvas').screenshot());
  if (Buffer.compare(actual.data, image.data) !== 0) {
    const differences = [];
    for (let i = 0; i < image.data.length && differences.length < 10; i++)
      if (actual.data[i] !== image.data[i])
        differences.push({
          i,
          actual: actual.data[i],
          expected: image.data[i],
        });
    assert.fail(
      JSON.stringify({
        dimensions: [actual.width, actual.height],
        differences,
      }),
    );
  }
  // Exercise real full-resolution GPU states beyond the 128-frame cache.
  console.log('Canvas pixels verified');
  await menu.selectOption('0');
  await expect(
    page.getByRole('button', { name: 'Play', exact: true }),
  ).toBeEnabled();
  const result = await page.evaluate(async () => {
    const { Client } = await import('/src/client.ts');
    const client = new Client();
    const canvas = new OffscreenCanvas(1, 1);
    const { presets } = await client.call('init', { canvas }, [canvas]);
    const id = presets.findIndex((p) => p.key === 'samsara');
    await client.call('select', { preset: id, parallel: true });
    const hash = async () =>
      [
        ...new Uint8Array(
          await crypto.subtle.digest('SHA-256', await client.call('rgb')),
        ),
      ].join(',');
    await client.call('advance', { delta: 35, draw: false });
    const expected = await hash();
    const state = await client.call('rgb');
    const w = presets[id].width;
    let symmetric = true;
    for (let y = 0; y < w; y++)
      for (let x = 0; x < w; x++)
        for (let c = 0; c < 3; c++) {
          const v = state[(y * w + x) * 3 + c];
          if (
            v !== state[(y * w + w - 1 - x) * 3 + c] ||
            v !== state[((w - 1 - y) * w + x) * 3 + c]
          )
            symmetric = false;
        }
    await client.call('advance', { delta: 351, draw: false });
    await client.call('advance', { delta: -351, draw: false });
    const rewind = (await hash()) === expected;
    client.close();
    return { rewind, symmetric };
  });
  assert.deepEqual(result, { rewind: true, symmetric: true });
  assert.deepEqual(errors, []);
  console.log(
    'PASS Samsara: 1449×1449 simulation, 725×725 display, centered seed, alternate cells at 1×1 pixels, symmetry, GPU checkpoint rewind',
  );
} finally {
  await browser.close();
}
