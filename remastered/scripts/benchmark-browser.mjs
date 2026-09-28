import { chromium } from '@playwright/test';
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
  });
  const errors = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(process.env.BASE_URL || 'http://127.0.0.1:5173/');
  await page.evaluate(async () => {
    const { Client } = await import('/src/client.ts');
    window.benchClient = new Client();
    const canvas = new OffscreenCanvas(720, 720);
    window.benchInfo = await window.benchClient.call('init', { canvas }, [
      canvas,
    ]);
  });
  const info = await page.evaluate(async () => {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    const i = adapter.info;
    return {
      ...window.benchInfo,
      adapter: {
        vendor: i.vendor,
        architecture: i.architecture,
        device: i.device,
        description: i.description,
        isFallbackAdapter: i.isFallbackAdapter,
      },
    };
  });
  console.log('Adapter', info.adapter);
  const results = [];
  const baselines = await page.evaluate(
    async () => await (await fetch('/benchmarks/python_baseline.json')).json(),
  );
  const choices = info.presets
    .map((p, preset) => ({
      p,
      preset,
      baseline: baselines.find((b) => b.preset === p.key),
    }))
    .filter((x) => x.baseline);
  // Large new presets have their own browser checks; this suite compares saved migration baselines.
  const filtered = choices.filter(
    ({ p, preset }) =>
      !process.env.PRESET ||
      process.env.PRESET === p.key ||
      process.env.PRESET === String(preset),
  );
  assert.ok(filtered.length, 'No matching baseline preset');
  for (const { p, preset, baseline } of filtered)
    for (const parallel of p.ordered ? [false] : [true, false]) {
      const result = await page.evaluate(
        async ({ preset, parallel, baseline }) => {
          const c = window.benchClient;
          const p = window.benchInfo.presets[preset];
          const marks = [0, 1, 2, 10, 60, 300, 1000, 3600];
          await c.call('select', { preset, parallel });
          let at = 0;
          const accuracy = [];
          for (const frame of marks) {
            if (frame > at)
              await c.call('advance', { delta: frame - at, draw: false });
            at = frame;
            const bytes = await c.call('rgb');
            const digest = [
              ...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
            ]
              .map((x) => x.toString(16).padStart(2, '0'))
              .join('');
            const ref = new Uint8Array(
              await (
                await fetch(`/benchmarks/reference/${p.key}-${frame}.rgb`)
              ).arrayBuffer(),
            );
            let abs = 0,
              max = 0,
              different = 0;
            for (let i = 0; i < bytes.length; i++) {
              const d = Math.abs(bytes[i] - ref[i]);
              abs += d;
              max = Math.max(max, d);
              different += d !== 0 ? 1 : 0;
            }
            accuracy.push({
              frame,
              exact: digest === baseline.hashes[String(frame)],
              mae: abs / bytes.length,
              max,
              differentFraction: different / bytes.length,
            });
          }
          // Every frame across multiple checkpoint boundaries, including cache eviction.
          await c.call('select', { preset, parallel });
          const hashes = [];
          async function hash() {
            return [
              ...new Uint8Array(
                await crypto.subtle.digest('SHA-256', await c.call('rgb')),
              ),
            ].join(',');
          }
          hashes.push(await hash());
          for (let i = 1; i <= 386; i++) {
            await c.call('advance', { delta: 1, draw: false });
            hashes.push(await hash());
          }
          let rewindExact = true;
          for (let i = 385; i >= 0; i--) {
            await c.call('advance', { delta: -1, draw: false });
            if ((await hash()) !== hashes[i]) rewindExact = false;
          }
          for (let i = 1; i <= 386; i++) {
            await c.call('advance', { delta: 1, draw: false });
            if ((await hash()) !== hashes[i]) rewindExact = false;
          }
          const samples = [];
          for (let repeat = 0; repeat < 5; repeat++) {
            await c.call('select', { preset, parallel });
            await c.call('advance', { delta: 64, draw: false });
            await c.call('sync');
            const start = performance.now();
            await c.call('advance', { delta: 512, draw: false });
            await c.call('sync');
            samples.push((performance.now() - start) / 512);
          }
          // Four steps plus rendering and a completion fence: conservative interactive latency.
          await c.call('select', { preset, parallel });
          await c.call('advance', { delta: 1024, draw: false });
          await c.call('sync');
          const forward = [],
            rewind = [];
          for (const [delta, times] of [
            [4, forward],
            [-4, rewind],
          ])
            for (let i = 0; i < 128; i++) {
              const start = performance.now();
              await c.call('advance', { delta, draw: true });
              await c.call('sync');
              times.push(performance.now() - start);
            }
          const percentile = (v, q) =>
            [...v].sort((a, b) => a - b)[
              Math.min(v.length - 1, Math.floor(v.length * q))
            ];
          const state = await c.call('sync');
          return {
            preset: p.key,
            engine: parallel ? 'parallel-gpu' : 'ordered-wasm',
            accuracy,
            rewindExact,
            step_ms: percentile(samples, 0.5),
            samples,
            python_step_ms: baseline.step_ms,
            speedup: baseline.step_ms / percentile(samples, 0.5),
            forward_4_render_median_ms: percentile(forward, 0.5),
            forward_4_render_p99_ms: percentile(forward, 0.99),
            rewind_4_render_median_ms: percentile(rewind, 0.5),
            rewind_4_render_p99_ms: percentile(rewind, 0.99),
            history_bytes: state.memory,
          };
        },
        { preset, parallel, baseline },
      );
      results.push(result);
      console.log(
        result.preset,
        result.engine,
        'ms',
        result.step_ms.toFixed(4),
        'speedup',
        result.speedup.toFixed(2),
        'exact',
        result.accuracy.every((x) => x.exact),
        'rewind',
        result.rewindExact,
      );
      await writeFile(
        process.env.PRESET
          ? 'test-results/partial_results.json'
          : 'test-results/rust_webgpu_results.json',
        JSON.stringify(
          {
            browser: await browser.version(),
            adapter: info.adapter,
            date: new Date().toISOString(),
            results,
          },
          null,
          2,
        ) + '\n',
      );
      assert.ok(
        result.accuracy.every((x) => x.exact),
        `${result.preset} ${result.engine}: accuracy mismatch`,
      );
      assert.ok(
        result.rewindExact,
        `${result.preset} ${result.engine}: rewind mismatch`,
      );
      assert.deepEqual(errors, [], 'Browser errors');
    }
} finally {
  await browser.close();
}
