import type { Operation, Operations, Response } from './protocol';
export type { Preset, Status } from './protocol';

export class Client {
  private readonly worker: Worker;
  private serial = 0;
  private failure: Error | null = null;
  private pending = new Map<
    number,
    {
      resolve: (value: unknown) => void;
      reject: (reason: Error) => void;
    }
  >();

  constructor(
    worker = new Worker(new URL('./engine.worker.ts', import.meta.url), {
      type: 'module',
    }),
  ) {
    this.worker = worker;
    worker.onmessage = ({ data }: MessageEvent<Response>) => {
      const pending = this.pending.get(data.id);
      if (!pending) return;
      this.pending.delete(data.id);
      if ('error' in data) pending.reject(new Error(data.error));
      else pending.resolve(data.result);
    };
    worker.onerror = (event) =>
      this.stop(new Error(event.message || 'Simulation worker stopped'));
    worker.onmessageerror = () =>
      this.stop(new Error('Could not read simulation worker response'));
  }

  call<K extends Operation>(
    type: K,
    ...parameters: Operations[K]['args'] extends undefined
      ? [args?: undefined, transfer?: Transferable[]]
      : [args: Operations[K]['args'], transfer?: Transferable[]]
  ): Promise<Operations[K]['result']> {
    if (this.failure) return Promise.reject(this.failure);
    const [args, transfer = []] = parameters;
    const id = ++this.serial;
    return new Promise((resolve, reject) => {
      // Each request ID retains the result type of its operation at this boundary.
      this.pending.set(id, {
        resolve: (value) => resolve(value as Operations[K]['result']),
        reject,
      });
      try {
        this.worker.postMessage({ id, type, args }, transfer);
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  private stop(error: Error) {
    if (this.failure) return;
    this.failure = error;
    this.worker.terminate();
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }

  close() {
    this.stop(new Error('Viewer closed'));
  }
}
