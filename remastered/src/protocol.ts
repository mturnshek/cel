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
export type Operations = {
  init: {
    args: { canvas: OffscreenCanvas };
    result: Status & { presets: Preset[]; adapter: string };
  };
  select: { args: { preset: number; parallel: boolean }; result: Status };
  advance: { args: { delta: number; draw?: boolean }; result: Status };
  sync: { args: undefined; result: Status };
  rgb: { args: undefined; result: Uint8Array };
  image: { args: undefined; result: Uint8Array };
  export: {
    args: undefined;
    result: { blob: Blob; frame: number; key: string };
  };
};
export type Operation = keyof Operations;
export type Request<K extends Operation = Operation> = {
  [P in K]: { id: number; type: P; args: Operations[P]['args'] };
}[K];
export type Response =
  | { id: number; result: Operations[Operation]['result'] }
  | { id: number; error: string };
export type Handlers = {
  [K in Operation]: (
    args: Operations[K]['args'],
  ) => Operations[K]['result'] | Promise<Operations[K]['result']>;
};
