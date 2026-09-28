# Precision experiment

CPU: Apple M3 Max. Compiler: Apple clang version 17.0.0 (clang-1700.6.3.2).
Horizon: 3600 steps per preset, equivalent to 60 seconds at 60fps.
This is an isolated benchmark; the viewer and its backend are unchanged.

## Findings

- FP32 exactly matches every tested frame of Snowflakes, Shiva's Locket,
  Shiva Appears, and Sketch through 3,600 steps.
- Solenoidic Whirls differs slightly at frame 2 (1.29% of cells, visible RGB
  MAE 0.0043), but matches the reference again at the sampled frames 60, 300,
  1,000, and 3,600. It is not bit-exact throughout the trajectory.
- Entropic Decay is sensitive to FP32 rounding: visible RGB MAE grows from
  0.0802 at frame 1 to 120.96 at frame 3,600. Its overall texture can remain
  similar while pixel-level correspondence is lost.
- Byte storage alone changes Whirlpools and Brainwaves substantially because
  it quantizes their initial fractional gradients and fixed borders. FP32
  introduces additional divergence beyond that storage-only effect.
- FP16 produces nonfinite intermediate results in seven of the eight presets.
  Dividing before multiplying eliminates those failures in this run, but the
  resulting patterns still differ substantially. It has no consistent speed
  advantage over FP32 in this sequential CPU kernel.
- BF16 changes all presets and is slower than FP32 for every preset here.
  The limited precision and scalar conversion overhead make it a poor fit for
  faithful execution on this CPU, even though other GPU/matrix workloads can
  have very different BF16 performance.
- FP32 is only modestly faster than the same byte-storage FP64 kernel here,
  roughly 0–10% by preset. These precision changes do not produce the 2–4×
  improvement previously measured from eliminating per-cell allocation.

## Method

All requested variants store every frame channel in uint8 (three bytes/cell).
The FP64 control uses the same byte storage. A separate original FP64 engine
preserves the original fractional initial values and fixed borders.
Converting the Whirlpools/Brainwaves gradient to uint8 floors it at frame 0;
this is a deliberate storage-only difference isolated by the FP64 control.

All formats use the same C++ template, x-then-y scan order, precomputed neighbor
indices, and preallocated buffers. Work buffers and arithmetic use the selected
type. No fast-math or fused multiply-add. Coefficients and every arithmetic
operation round to the selected format, including sums and normalization.
The sqrt(2) constant is rounded to the selected type before deriving Entropic's
diagonal weight. Frame outputs are floored, then stored as bytes.

FP16 uses native half-precision arithmetic on this Apple M3 Max. BF16 uses
float32 arithmetic plus hardware conversion back to BF16 after each operation;
it is not a benchmark of hypothetical native scalar BF16 arithmetic. The
assembly probes in precision.cpp verify this distinction. Apple Clang requires
BF16 constant conversions to pass through float32.

Accuracy compares complete RGB simulation grids, plus the actual palettes and
sampling used for display, against the original FP64 trajectory. Display error
is mean absolute RGB channel error on a 0–255 scale; it is not a perceptual or
structural-similarity score. A tiny early rounding difference can amplify over
thousands of steps. "Different cells" means at least one channel differs, even
by one unit. We do not align frames or patterns before comparison.

FP16's original multiply-then-divide normalization can overflow. To make continued
rollouts well-defined, nonfinite outputs map NaN/-inf to 0 and +inf to 255;
finite out-of-range outputs are clamped. `out_of_range_total` counts finite
values outside 0–255 *before flooring*, including harmless tiny overshoots
such as 255.00000000000003 that floor to 255. It is a diagnostic count, not a
count of changed output bytes. Counts of nonfinite results are reported,
so a saturated trajectory is not presented as valid faithful arithmetic.
"FP16 divide first" is an extra experiment using `(raw / divisor) * 255` rather
than `(255 * raw) / divisor`; this avoids that intermediate overflow but changes
operation order. It is not mixed-precision accumulation.

Speed is median milliseconds per simulation step over nine batches of 200
evolving steps. Each batch starts from the same original frame-300 state, rounded
to the selected storage format, with ten untimed warmup steps. Variant order is
randomized per round. Timings include byte-to-work conversion, update, diagnostics,
and byte output. They exclude compilation, buffer allocation, Python/FFI per-step
calls, drawing, history, and GPU work. These results describe this CPU kernel,
not GPU throughput or every possible implementation of these types. Raw timing
samples and per-frame metrics are in precision_results.json.

The FP64 reference matches the recorded original JavaScript at frames 0,1,2,10,60.
An independent scalar arithmetic oracle checks 120 small-grid steps across all
presets and all five byte-storage variants.

## Speed: milliseconds per simulation step (lower is faster)

| Preset | FP64 control | FP32 | FP16 | BF16 | FP16 divide first |
| --- | --- | --- | --- | --- | --- |
| Snowflakes | 0.483 | 0.458 | 0.475 | 0.704 | 0.489 |
| Shiva’s Locket | 0.486 | 0.461 | 0.466 | 0.677 | 0.485 |
| Shiva Appears | 0.576 | 0.556 | 0.559 | 0.815 | 0.579 |
| Sketch | 0.287 | 0.273 | 0.277 | 0.405 | 0.288 |
| Solenoidic Whirls | 0.198 | 0.182 | 0.188 | 0.233 | 0.177 |
| Whirlpools Brain | 0.629 | 0.628 | 0.665 | 0.873 | 0.643 |
| Entropic Decay | 0.179 | 0.170 | 0.171 | 0.389 | 0.171 |
| Brainwaves (notes) | 0.689 | 0.618 | 0.664 | 0.889 | 0.641 |

## Accuracy: differing cells at frame 3600 versus the original (lower is closer)

| Preset | FP64 control | FP32 | FP16 | BF16 | FP16 divide first |
| --- | --- | --- | --- | --- | --- |
| Snowflakes | 0.00% | 0.00% | 99.73% | 99.99% | 100.00% |
| Shiva’s Locket | 0.00% | 0.00% | 99.75% | 99.98% | 99.81% |
| Shiva Appears | 0.00% | 0.00% | 99.92% | 99.97% | 99.84% |
| Sketch | 0.00% | 0.00% | 99.45% | 99.96% | 99.45% |
| Solenoidic Whirls | 0.00% | 0.00% | 99.83% | 99.95% | 99.80% |
| Whirlpools Brain | 98.73% | 98.73% | 98.82% | 98.84% | 98.86% |
| Entropic Decay | 0.00% | 99.95% | 99.91% | 99.90% | 99.98% |
| Brainwaves (notes) | 98.89% | 98.89% | 98.89% | 98.88% | 98.71% |

## Visible RGB mean absolute error at frame 3600 (0–255, lower is closer)

| Preset | FP64 control | FP32 | FP16 | BF16 | FP16 divide first |
| --- | --- | --- | --- | --- | --- |
| Snowflakes | 0.00 | 0.00 | 10.12 | 25.39 | 14.64 |
| Shiva’s Locket | 0.00 | 0.00 | 89.17 | 92.29 | 89.47 |
| Shiva Appears | 0.00 | 0.00 | 88.01 | 89.79 | 85.58 |
| Sketch | 0.00 | 0.00 | 36.71 | 52.46 | 36.71 |
| Solenoidic Whirls | 0.00 | 0.00 | 53.19 | 47.06 | 38.29 |
| Whirlpools Brain | 71.40 | 71.21 | 63.42 | 71.71 | 74.11 |
| Entropic Decay | 0.00 | 120.96 | 123.87 | 122.42 | 121.63 |
| Brainwaves (notes) | 50.13 | 51.15 | 53.06 | 36.68 | 27.79 |

## First differing frame versus original FP64

Zero means initial-state quantization; none means exact through 3600 steps.

| Preset | FP64 control | FP32 | FP16 | BF16 | FP16 divide first |
| --- | --- | --- | --- | --- | --- |
| Snowflakes | none | none | 1 | 1 | 3 |
| Shiva’s Locket | none | none | 1 | 3 | 3 |
| Shiva Appears | none | none | 1 | 1 | 1 |
| Sketch | none | none | 1 | 1 | 25 |
| Solenoidic Whirls | none | 2 | 1 | 1 | 1 |
| Whirlpools Brain | 0 | 0 | 0 | 0 | 0 |
| Entropic Decay | none | 1 | 1 | 1 | 1 |
| Brainwaves (notes) | 0 | 0 | 0 | 0 | 0 |

## First differing frame versus FP64 with the same byte storage

This isolates calculation precision from the initial/border storage change.

| Preset | FP64 control | FP32 | FP16 | BF16 | FP16 divide first |
| --- | --- | --- | --- | --- | --- |
| Snowflakes | none | none | 1 | 1 | 3 |
| Shiva’s Locket | none | none | 1 | 3 | 3 |
| Shiva Appears | none | none | 1 | 1 | 1 |
| Sketch | none | none | 1 | 1 | 25 |
| Solenoidic Whirls | none | 2 | 1 | 1 | 1 |
| Whirlpools Brain | none | 1 | 1 | 1 | 1 |
| Entropic Decay | none | 1 | 1 | 1 | 1 |
| Brainwaves (notes) | none | 2 | 1 | 1 | 1 |

## Nonfinite channel outputs over the full rollout

| Preset | FP64 control | FP32 | FP16 | BF16 | FP16 divide first |
| --- | --- | --- | --- | --- | --- |
| Snowflakes | 0 | 0 | 1 | 0 | 0 |
| Shiva’s Locket | 0 | 0 | 609,470 | 0 | 0 |
| Shiva Appears | 0 | 0 | 811,033 | 0 | 0 |
| Sketch | 0 | 0 | 145,165 | 0 | 0 |
| Solenoidic Whirls | 0 | 0 | 208 | 0 | 0 |
| Whirlpools Brain | 0 | 0 | 0 | 0 | 0 |
| Entropic Decay | 0 | 0 | 5,777,128 | 0 | 0 |
| Brainwaves (notes) | 0 | 0 | 25,187 | 0 | 0 |

## Visual comparisons

Columns: original FP64, uint8+FP64, uint8+FP32, uint8+FP16, uint8+BF16,
uint8+FP16 with divide-first normalization. Rows follow the preset selector.
Colors use each original preset's display palette and subsampling.

- [Frame 300](precision_comparison_300.png)
- [Frame 3600](precision_comparison.png)

## Reproduce

From the cel repository root, with Clang supporting `_Float16` and `__bf16`:

```sh
remastered/.venv/bin/python remastered/benchmarks/check_precision.py
remastered/.venv/bin/python remastered/benchmarks/run_precision.py --frames 3600
remastered/.venv/bin/python remastered/benchmarks/report_precision.py
```

Compiler flags:

```
-std=c++17 -O3 -mcpu=native -fno-fast-math -ffp-contract=off -Xclang -ffloat16-excess-precision=none -Xclang -fbfloat16-excess-precision=none
```

Native support and emulation semantics: [Clang floating-point type documentation](https://clang.llvm.org/docs/LanguageExtensions.html#half-precision-floating-point).
