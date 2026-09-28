# Rust/WebGPU migration benchmark

Measured on Apple M3 Max, macOS, Chrome 154.0.8037.58. Browser adapter:
Apple Metal 3, `isFallbackAdapter=false`. No browser GPU override flags.
Recorded 2026-09-27T12:18:39.532Z.

## Results

All **12 supported preset/engine combinations** matched the saved float32/uint8
Python baseline **byte-for-byte at every sampled frame**: 0, 1, 2, 10, 60, 300,
1000, and 3600. This is 96 comparisons. The ordered Rust native tests match the
same references. This establishes equality on this hardware at these samples,
not a guarantee of bit-identical WGSL floating-point results on every GPU.

All combinations also passed forward 130 frames, rewind all the way to zero,
then replay forward, comparing every state and crossing checkpoint/cache
boundaries. The four ordered-only presets preserve the original raw mutation
and scan order; they have no GPU reinterpretation.

Times are milliseconds. Forward and rewind p99 include **four** simulation
steps, GPU rendering, worker round trips, and a GPU completion fence.

| Preset | Engine | Python / step | New / step | Simulation speedup | Forward 4 + draw p99 | Rewind 4 + draw p99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| snowflakes_flashing | parallel-gpu | 0.4393 | 0.0080 | 54.86× | 0.80 | 0.70 |
| snowflakes_flashing | ordered-wasm | 0.4393 | 0.4084 | 1.08× | 3.00 | 4.50 |
| shivas_locket | parallel-gpu | 0.4632 | 0.0070 | 65.87× | 0.80 | 0.70 |
| shivas_locket | ordered-wasm | 0.4632 | 0.3965 | 1.17× | 3.00 | 4.50 |
| shiva_appears1 | parallel-gpu | 0.5534 | 0.0076 | 72.65× | 0.70 | 0.70 |
| shiva_appears1 | ordered-wasm | 0.5534 | 0.4539 | 1.22× | 3.40 | 5.40 |
| sketch | parallel-gpu | 0.2757 | 0.0064 | 42.78× | 1.00 | 1.00 |
| sketch | ordered-wasm | 0.2757 | 0.2268 | 1.22× | 2.30 | 4.30 |
| solenoidic_whirls | ordered-wasm | 0.2360 | 0.1633 | 1.45× | 2.00 | 2.80 |
| whirlpools_brain | ordered-wasm | 0.8939 | 0.5877 | 1.52× | 3.80 | 6.30 |
| entropic_decay | ordered-wasm | 0.2498 | 0.2127 | 1.17× | 1.80 | 3.00 |
| brainwaves | ordered-wasm | 0.9159 | 0.5887 | 1.56× | 3.90 | 6.10 |

Parallel simulation is **42.78–72.65× faster** than the captured Python baseline.
The four ordered-only presets are **1.17–1.56× faster**. Independent presets
also support ordered execution, but their GPU path is the intended default.
These are simulation-throughput ratios, not claims that visible playback is
that many times faster: playback remains 60 fps, or 240 simulation steps/s when
holding an arrow. The display draws on the browser's animation clock.

## Method

The removed Python viewer used Numba-compiled float32 updates, uint8 state,
precomputed neighbor indices, and strict arithmetic. Compilation was warmed
before measurement. Its `Preset.step` was timed in five batches of 512 frames;
the median is the baseline. Source state snapshots were captured independently
through 3600 frames before removing that viewer. The previous checkpoint/draw
results remain in `archive/checkpoint_performance.json` for historical context.

Each browser engine is reset, warmed for 64 steps, and drained before timing.
Five batches of 512 steps are run; the reported time per step is the median.
The new implementation includes its history maintenance in these batches, while
the old forward baseline times the simulator alone. GPU batches are fenced
with `onSubmittedWorkDone`, so results measure completed work rather than only
command submission. They do not read state back during timed batches.

Interactive measurements run 128 batches of four forward steps and 128 batches
of four reverse steps, including rendering and a completion fence. The p99 is
the 99th-percentile observed batch. This is a conservative work-latency measure;
it excludes screen scan-out and is not an input-to-photon benchmark.

The benchmark uses the same worker, Rust/WASM build, wgpu pipeline, history,
and renderer as the app. Raw samples, accuracy errors, history sizes, browser
version, and adapter details are in `rust_webgpu_results.json`. Python timings
and SHA-256 hashes are in `python_baseline.json`; raw RGB fixtures are in
`reference/`. All fixtures are 8-bit RGB, without packed GPU alpha padding.

GPU division was initially slightly different for Sketch after hundreds of
steps. The final shader precomputes the increment in Rust and refines the
hardware quotient with a fused-multiply-add residual before flooring. The
reported results are for this corrected shader, with all samples exact.

## Functional checks

- Arrow tap advances exactly once; repeat begins at 100 ms and accelerates at
  500 ms. Deterministic clock tests cover both directions, OS repeat, competing
  holds, release, mouse hold, play/pause, and bounded catch-up.
- Browser control tests cover Space, arrows, pause-on-step, preset/engine
  switching, canvas resize, PNG download, and the live hold-rate transitions.
- All eight presets' rendered canvas pixels at frame 300 match their exported
  palette/sampling/scaling bytes exactly. PNG contains only the grid.
- The GPU cache has 64 slots; permanent snapshots are every 32nd frame. Ordered
  history uses at most two blocks. Rewind checks compare actual state bytes.

## Reproduce

From `remastered`, run `npm run dev`, then `npm run bench` in another terminal.
Run `npm test` and `npm run test:browser` for the behavioral checks. Google Chrome
must be installed for these browser scripts; they launch an isolated temporary
profile and close it afterward. No extension or desktop-app integration is used.

The historical original-double/float16/BF16 experiments remain separate in
`archive/precision/precision_report.md`. This migration compares against the subsequently agreed
float32/8-bit viewer, not the original JavaScript's double-precision trajectory.
