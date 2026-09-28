import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Playback } from './playback.js';
for (const source of ['key', 'pointer']) {
  for (const direction of [-1, 1]) {
    for (const refreshRate of [30, 60, 120]) {
      test(`${source} ${direction}: 2,400 fps after 5s at ${refreshRate} Hz`, () => {
        const p = new Playback();
        p.press(source, direction, 0);
        for (let t = 0; t < 5000; t += 16) p.update(t);
        p.update(4999.999);
        assert.equal(p.interval(4999.999), 1000 / 240);
        assert.equal(p.update(5000), direction);
        assert.equal(p.interval(5000), 1000 / 2400);
        assert.equal(p.update(5000), 0);
        let steps = 0;
        for (let frame = 1; frame <= refreshRate; frame++)
          steps += p.update(5000 + (frame * 1000) / refreshRate);
        assert.equal(steps, 2400 * direction);
        assert.equal(p.update(9000), 80 * direction);
        assert.equal(p.update(9000), 0);
        p.release(source, 9000);
        assert.equal(p.update(10000), 0);
        p.press(source, direction, 10000);
        assert.equal(p.interval(10000), 1000 / 60);
        assert.equal(p.update(10099), 0);
        assert.equal(p.update(10100), direction);
      });
    }
    test(`${source} timing ${direction}: immediate, 100ms, 500ms`, () => {
      const p = new Playback();
      assert.equal(p.press(source, direction, 0), direction);
      assert.equal(p.press(source, direction, 80), 0);
      assert.equal(p.update(99.999), 0);
      assert.equal(p.update(100), direction);
      let count = 0;
      for (let t = 101; t < 500; t++) count += p.update(t);
      assert.equal(count, 23 * direction);
      assert.equal(p.update(500), direction);
      assert.equal(p.update(500 + 1000 / 60), 4 * direction);
      p.release(source, 520);
      assert.equal(p.update(900), 0);
    });
  }
}
test('space, mouse, competing holds, blur, and catch-up', () => {
  const p = new Playback();
  p.toggle(0);
  assert.equal(p.update(1000 / 60), 1);
  assert.equal(p.press('left', -1, 20), -1);
  assert.equal(p.playing, false);
  p.press('right', 1, 30);
  assert.equal(p.update(130), 1);
  p.release('right', 140);
  assert.equal(p.update(160), -1);
  p.clear();
  assert.equal(p.update(1000), 0);
  p.press('mouse', 1, 1000);
  assert.equal(p.update(1099), 0);
  assert.equal(p.update(1100), 1);
  assert.equal(p.interval(7000), 1000 / 2400);
  p.toggle(1100);
  assert.equal(p.holds.size, 0);
  assert.equal(p.update(1200), 6);
  assert.equal(p.update(9000), 8);
  assert.equal(p.update(9000), 0);
});
