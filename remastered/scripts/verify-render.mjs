import { chromium } from '@playwright/test';
import { PNG } from 'pngjs';
import assert from 'node:assert/strict';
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
  await page.goto(process.env.BASE_URL || 'http://127.0.0.1:5173/');
  await page.evaluate(async () => {
    const { Client } = await import('/src/client.ts');
    window.renderClient = new Client();
    const canvas = document.createElement('canvas');
    canvas.id = 'test-render';
    canvas.style.cssText = 'position:absolute;left:0;top:0;z-index:100;';
    document.body.append(canvas);
    const offscreen = canvas.transferControlToOffscreen();
    window.renderPresets = (
      await window.renderClient.call('init', { canvas: offscreen }, [offscreen])
    ).presets;
  });
  const count = await page.evaluate(() => window.renderPresets.length);
  for (let preset = 0; preset < count; preset++) {
    const expected = await page.evaluate(async (preset) => {
      const c = window.renderClient;
      await c.call('select', {
        preset,
        parallel: !window.renderPresets[preset].ordered,
      });
      await c.call('advance', { delta: 300 });
      await c.call('sync');
      const img = await c.call('image');
      return Array.from(img);
    }, preset);
    await page.evaluate(
      () =>
        new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)),
        ),
    );
    const actual = PNG.sync.read(
      await page.locator('#test-render').screenshot(),
    );
    assert.deepEqual(
      actual.data,
      Buffer.from(expected),
      `Preset ${preset} rendered bytes`,
    );
    console.log('Render/export palettes and scale match:', preset);
  }
} finally {
  await browser.close();
}
