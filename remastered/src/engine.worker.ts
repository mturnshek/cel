import init, { Viewer, presets } from './wasm/cel_engine';
import type {
  Handlers,
  Operation,
  Operations,
  Preset,
  Request,
  Response,
  Status,
} from './protocol';
let viewer: Viewer;
let selected = 0;
let all: Preset[];
function status(): Status {
  return {
    index: viewer.index(),
    latest: viewer.latest(),
    memory: viewer.memory_bytes(),
  };
}
const handlers: Handlers = {
  async init({ canvas }) {
    await init();
    all = JSON.parse(presets()) as Preset[];
    viewer = await Viewer.create(canvas);
    viewer.advance(0, true);
    await viewer.sync();
    return { presets: all, adapter: viewer.adapter(), ...status() };
  },
  select({ preset, parallel }) {
    viewer.select(preset, parallel);
    selected = preset;
    return status();
  },
  advance({ delta, draw }) {
    viewer.advance(delta, draw !== false);
    return status();
  },
  async sync() {
    await viewer.sync();
    return status();
  },
  rgb: () => viewer.rgb(),
  image: () => viewer.image(),
  async export() {
    const p = all[selected];
    const frame = viewer.index();
    const bytes = await viewer.image();
    const canvas = new OffscreenCanvas(
      Math.ceil(p.width / p.stride) * p.sample_scale,
      Math.ceil(p.height / p.stride) * p.sample_scale,
    );
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Could not create PNG export canvas');
    context.putImageData(
      new ImageData(new Uint8ClampedArray(bytes), canvas.width, canvas.height),
      0,
      0,
    );
    return {
      blob: await canvas.convertToBlob({ type: 'image/png' }),
      frame,
      key: p.key,
    };
  },
};
function handle<K extends Operation>(message: Request<K>) {
  if (!Object.hasOwn(handlers, message.type))
    throw new Error(`Unknown operation: ${message.type}`);
  const handler = handlers[message.type] as Handlers[K];
  return handler(message.args as Operations[K]['args']);
}
// Serialize asynchronous readbacks too, so WASM never has overlapping borrows.
let sequence = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<Request>) => {
  sequence = sequence.then(async () => {
    let response: Response;
    try {
      response = { id: data.id, result: await handle(data) };
    } catch (error) {
      response = { id: data.id, error: String(error) };
    }
    self.postMessage(response);
  });
};
