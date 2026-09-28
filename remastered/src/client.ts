export type Preset = {
  key: string;
  name: string;
  width: number;
  height: number;
  blend: number;
  ordered: boolean;
  fixed_edges: boolean;
  entropic: boolean;
  palette: number;
  stride: number;
  sample_scale: number;
};
export type Status = { index: number; latest: number; memory: number };
export class Client {
  worker = new Worker(new URL('./engine.worker.ts', import.meta.url), {
    type: 'module',
  });
  serial = 0;
  pending = new Map<
    number,
    { resolve: (value: any) => void; reject: (reason: any) => void }
  >();
  constructor() {
    this.worker.onmessage = ({ data }) => {
      const pending = this.pending.get(data.id);
      if (!pending) return;
      this.pending.delete(data.id);
      data.error
        ? pending.reject(new Error(data.error))
        : pending.resolve(data.result);
    };
    this.worker.onerror = (event) => {
      for (const p of this.pending.values())
        p.reject(new Error(event.message || 'Simulation worker stopped'));
      this.pending.clear();
    };
  }
  call<T = any>(
    type: string,
    args: any = {},
    transfer: Transferable[] = [],
  ): Promise<T> {
    const id = ++this.serial;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, ...args }, transfer);
    });
  }
  close() {
    this.worker.terminate();
    for (const p of this.pending.values()) p.reject(new Error('Viewer closed'));
    this.pending.clear();
  }
}
