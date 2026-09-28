# Cel remastered

A local Svelte/Vite viewer with a Rust/WebAssembly simulation core and wgpu/WebGPU
rendering. All changes live here; the top-level JAX implementation and original
JavaScript repository are untouched. The former Python/Pygame viewer is removed.

## Run

Requires Node 22.12+ (or 24+), Rust, `wasm32-unknown-unknown`, and `wasm-pack`.

```sh
cd remastered
rustup target add wasm32-unknown-unknown
cargo install wasm-pack --locked # only if not already installed
npm ci
npm run dev
```

Open **http://127.0.0.1:5173/** in a WebGPU-capable browser. `npm run dev`
automatically builds the Rust release WASM first. After editing Rust or WGSL,
run `npm run wasm` and reload. Svelte/TypeScript changes use Vite hot reload.

No desktop app, browser extension, Python, or remote service is required.
WebGPU and OffscreenCanvas support are required for both engines. Tested with
Chrome on an Apple M3 Max, using its Metal GPU (no software fallback or special
browser flags). `npm run build` creates the standalone static site in `dist/`.

## Controls

The app opens **Snowflakes flashing**, paused, with **GPU** selected.

- **Space** or the middle button: play/pause at 60 simulation frames/second.
- **Arrow keys or left/right buttons**: pause and step once immediately; no further step before
  100 ms; repeat at 60 fps from 100 ms; accelerate to 240 fps at 500 ms,
  then 2,400 fps at 5 seconds. These are target simulation rates; achieved
  speed depends on the engine and hardware.
- **1–9** or the preset menu (**P** opens it): select from the presets available for the current engine, reset to step zero, and resize
  the canvas and surrounding viewer. The browser window itself stays under
  your control. Narrow windows scroll rather than shrink the 4×4 cell scale.
- **Save PNG**: download the displayed grid with palette, sampling, and pixel
  scaling, without controls. Filename includes preset, frame, and timestamp.
  Playback is unaffected. The browser controls the download location.
- Losing focus or hiding the tab pauses playback and releases held controls.

The original presets use 4×4 CSS pixels per cell position. Samsara displays alternate rows and columns at 1×1 pixel per retained sample. All original presets except Entropic Decay
sample alternate rows and columns and expand each sample into an 8×8 block.
Entropic displays every cell. Every cell is simulated in all cases.

## Engines and presets

| Preset | Grid | Supported engines |
| --- | --- | --- |
| Snowflakes flashing | 180×180 | Parallel GPU, Ordered CPU |
| Shiva's locket | 180×180 | Parallel GPU, Ordered CPU |
| Shiva appears | 240×160 | Parallel GPU, Ordered CPU |
| Sketch | 120×160 | Parallel GPU, Ordered CPU |
| Solenoidic whirls | 100×100 | Ordered CPU only |
| Whirlpools brain | 180×180 | Ordered CPU only |
| Entropic decay | 100×100 | Ordered CPU only |
| Brainwaves (notes) | 180×180 | Ordered CPU only |
| Samsara | 1449×1449 | Parallel GPU, Ordered CPU |

Samsara uses Shiva's locket's blend, RGB colors, centered blue seed, and wrapping
boundaries. Its 1449×1449 simulation is sampled every other row and column,
producing a 725×725 canvas at one pixel per retained sample. The central seed
at (724,724) is retained and appears exactly in the center at (362,362).
All cells still participate in the simulation.

The preset menu shows only presets supported by the selected engine, using the
engine's preset metadata. Engine changes keep the current preset when supported
or select the first available preset, and reset history to step zero.
The independent presets retain simultaneous-update semantics even when
executed by the Ordered CPU engine.

**GPU (parallel):** WGSL assigns one invocation per cell, reading the previous state
and writing the next. Rust/wgpu batches updates and renders directly from the
GPU state. A quotient refinement before flooring avoids GPU division rounding
across integer boundaries. No normal playback or rewind readback is needed.

**CPU (ordered):** Rust/WASM preserves the original x-then-y scan. Earlier cells write
raw, unnormalized values into a scratch grid; later cells read those updates.
Entropic includes its subtract-minimum operation in that mutation. Rust stores
scratch cells in scan order and precomputes neighbor indices. The final byte
state is uploaded only when rendered. No ordered preset is reinterpreted as a
parallel algorithm.

Both engines and rendering live in a worker, leaving the Svelte UI responsive.
State uses 8 bits per RGB channel packed into a `u32` with an unused alpha byte
(4 bytes per cell, for WebGPU alignment); calculations use float32. Temporary
ordered scratch uses float32. Seeds, palettes, tie breaking, boundaries, and
original rule differences are described in [preset rules](benchmarks/preset_rules.md).
Brainwaves remains explicitly a reconstruction of incomplete original notes.

## Rewind and memory

Keep a checkpoint every **64 steps** and at most **128 reconstructed steps**.
Parallel checkpoints and the reconstruction ring stay in GPU memory. Ordered
checkpoints and two reconstruction blocks stay in WASM memory. Missing frames
are recomputed forward; the preceding block is prefetched incrementally while
rewinding. Returning forward reuses the same history before extending it.
For Samsara, the 128-state GPU cache alone reserves about 1 GiB. CPU mode
allocates one GPU display buffer and keeps all simulation history in WASM memory.

For a 180×180 grid, one packed checkpoint is 129,600 bytes. Permanent history
grows by about 7.0 MiB/min at 60 fps, 27.8 MiB/min at 240 fps, or
278 MiB/min at 2,400 fps. The GPU cache
reserves about 15.8 MiB. Checkpoints are retained until changing the preset or
engine, reloading, or closing the page. These figures exclude engine scratch, renderer resources, browser overhead,
and driver allocations.

GPU readback occurs for PNG export and explicit benchmark verification only.
Normal rendering reads GPU buffers directly. Both engines' intermediate frames
remain reachable; 63 of every 64 are reconstructed rather than permanently saved.

## Validation and benchmarks

```sh
npm test                 # worker lifecycle/timing tests, native Rust accuracy/history tests
npm run check            # Svelte/TypeScript
npm run build            # release WASM + production web bundle
# With npm run dev running and Google Chrome installed:
npm run test:browser      # real controls, timing, resizing, PNG, rendering
npm run bench            # browser WASM/GPU accuracy, rewind, and speed
```

The separate test browser uses a temporary profile; no browser extension is
needed. Browser scripts use Chrome's normal WebGPU settings, without enabling
unsafe WebGPU or overriding the GPU blocklist.

[Migration benchmark report](benchmarks/rust_webgpu_report.md) includes measured
speedups, interactive latency, accuracy, methodology, and limitations. Its historical
measurements used 32-step checkpoints and a 64-step cache; the current settings
are 64 and 128 respectively. Saved
Python baseline RGB fixtures at frames 0, 1, 2, 10, 60, 300, 1000, and 3600 are in
`benchmarks/reference/`; hashes and baseline timings are in
`benchmarks/python_baseline.json`. The old application is not needed to run them.

The completed float16/BF16 experiment, its tools, and the original JavaScript
reference generator are archived together in `benchmarks/archive/precision/`.
They are not part of the application or current test suite. See the archived
[precision report](benchmarks/archive/precision/precision_report.md).
To rerun it, install NumPy and Pygame and run
`python benchmarks/archive/precision/run_precision.py`. Regenerating its original
JavaScript hashes requires the old repository:
`node benchmarks/archive/precision/generate_reference.js /path/to/cellular_automata_color_mixing`.

Browser screenshots, downloads, and new benchmark results go to ignored
`test-results/`. Saved migration reports remain historical records. The benchmark
selects engines from preset metadata and fails on accuracy or rewind mismatches.
Use `PRESET=snowflakes_flashing npm run bench` for one baseline preset (both
supported engines); all browser scripts accept `BASE_URL`.
