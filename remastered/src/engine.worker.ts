import init, { Viewer, presets } from './wasm/cel_engine';
let viewer: Viewer;
let selected = 0;
let all: ReturnType<typeof JSON.parse>;
function status() {
  return {
    index: viewer.index(),
    latest: viewer.latest(),
    memory: viewer.memory_bytes(),
  };
}
async function handle(message: any) {
  const { type } = message;
  switch (type) {
    case 'init':
      await init();
      all = JSON.parse(presets());
      viewer = await Viewer.create(message.canvas);
      viewer.advance(0, true);
      await viewer.sync();
      return { presets: all, adapter: viewer.adapter(), ...status() };
    case 'select':
      selected = message.preset;
      viewer.select(selected, message.parallel);
      return status();
    case 'advance':
      viewer.advance(message.delta, message.draw !== false);
      return status();
    case 'sync':
      await viewer.sync();
      return status();
    case 'rgb':
      return await viewer.rgb();
    case 'image':
      return await viewer.image();
    case 'export': {
      const p = all[selected];
      const frame = viewer.index();
      const bytes = await viewer.image();
      const canvas = new OffscreenCanvas(
        Math.ceil(p.width / p.stride) * p.sample_scale,
        Math.ceil(p.height / p.stride) * p.sample_scale,
      );
      canvas
        .getContext('2d')!
        .putImageData(
          new ImageData(
            new Uint8ClampedArray(bytes),
            canvas.width,
            canvas.height,
          ),
          0,
          0,
        );
      return {
        blob: await canvas.convertToBlob({ type: 'image/png' }),
        frame,
        key: p.key,
      };
    }
    default:
      throw new Error(`Unknown operation: ${type}`);
  }
}
// Serialize messages, including asynchronous maps, so WASM never has overlapping borrows.
let sequence = Promise.resolve();
self.onmessage = ({ data }) => {
  sequence = sequence.then(async () => {
    try {
      const result = await handle(data);
      self.postMessage({ id: data.id, result });
    } catch (error) {
      self.postMessage({ id: data.id, error: String(error) });
    }
  });
};
