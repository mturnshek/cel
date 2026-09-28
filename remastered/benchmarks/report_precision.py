"""Generate readable tables and a full report from run_precision.py results."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {'snowflakes_flashing':'Snowflakes', 'shivas_locket':"Shiva’s Locket", 'shiva_appears1':'Shiva Appears', 'sketch':'Sketch', 'solenoidic_whirls':'Solenoidic Whirls', 'whirlpools_brain':'Whirlpools Brain', 'entropic_decay':'Entropic Decay', 'brainwaves':'Brainwaves (notes)'}
VARIANTS = ['u8_f64','u8_f32','u8_f16','u8_bf16','u8_f16_safe']
LABELS = ['FP64 control','FP32','FP16','BF16','FP16 divide first']


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] + ['| ' + ' | '.join(map(str,row)) + ' |' for row in rows])


def main():
    data = json.loads((HERE/'precision_results.json').read_text())
    frame = str(data['frames'])
    presets = data['presets']
    speed_rows = []
    different_rows = []
    mae_rows = []
    first_rows = []
    storage_rows = []
    relative_rows = []
    overflow_rows = []
    for key, p in presets.items():
        v = p['variants']
        speed_rows.append([NAMES[key]] + [f"{v[n]['speed_ms']['median']:.3f}" for n in VARIANTS])
        different_rows.append([NAMES[key]] + [f"{v[n]['accuracy'][frame]['vs_original']['different_cells_pct']:.2f}%" for n in VARIANTS])
        mae_rows.append([NAMES[key]] + [f"{v[n]['accuracy'][frame]['vs_original']['display_mae']:.2f}" for n in VARIANTS])
        first_rows.append([NAMES[key]] + [str(v[n]['first_difference_original']) if v[n]['first_difference_original'] is not None else 'none' for n in VARIANTS])
        relative_rows.append([NAMES[key]] + [str(v[n]['first_difference_u8_f64']) if v[n]['first_difference_u8_f64'] is not None else 'none' for n in VARIANTS])
        overflow_rows.append([NAMES[key]] + [f"{v[n]['accuracy'][frame]['nonfinite_total']:,}" for n in VARIANTS])
    speed = table(['Preset', *LABELS], speed_rows)
    errors = table(['Preset', *LABELS], different_rows)
    mae = table(['Preset', *LABELS], mae_rows)
    first = table(['Preset', *LABELS], first_rows)
    relative = table(['Preset', *LABELS], relative_rows)
    overflow = table(['Preset', *LABELS], overflow_rows)
    report = f'''# Precision experiment

CPU: {data['cpu']}. Compiler: {data['compiler']}.
Horizon: {frame} steps per preset, equivalent to {int(frame)/60:g} seconds at 60fps.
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

{speed}

## Accuracy: differing cells at frame {frame} versus the original (lower is closer)

{errors}

## Visible RGB mean absolute error at frame {frame} (0–255, lower is closer)

{mae}

## First differing frame versus original FP64

Zero means initial-state quantization; none means exact through {frame} steps.

{first}

## First differing frame versus FP64 with the same byte storage

This isolates calculation precision from the initial/border storage change.

{relative}

## Nonfinite channel outputs over the full rollout

{overflow}

## Visual comparisons

Columns: original FP64, uint8+FP64, uint8+FP32, uint8+FP16, uint8+BF16,
uint8+FP16 with divide-first normalization. Rows follow the preset selector.
Colors use each original preset's display palette and subsampling.

- [Frame 300](precision_comparison_300.png)
- [Frame {frame}](precision_comparison.png)

## Reproduce

From the cel repository root, with Clang supporting `_Float16` and `__bf16`:

```sh
remastered/.venv/bin/python remastered/benchmarks/check_precision.py
remastered/.venv/bin/python remastered/benchmarks/run_precision.py --frames 3600
remastered/.venv/bin/python remastered/benchmarks/report_precision.py
```

Compiler flags:

```
{' '.join(data['compiler_flags'])}
```

Native support and emulation semantics: [Clang floating-point type documentation](https://clang.llvm.org/docs/LanguageExtensions.html#half-precision-floating-point).
'''
    (HERE/'precision_report.md').write_text(report)
    with (HERE/'precision_summary.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['preset','variant','median_ms','different_cells_pct','channel_mae','display_mae','first_difference_original','first_difference_u8_f64','nonfinite_total','out_of_range_total'])
        for key,p in presets.items():
            for name in VARIANTS:
                v=p['variants'][name]
                m=v['accuracy'][frame]
                writer.writerow([key,name,v['speed_ms']['median'],m['vs_original']['different_cells_pct'],m['vs_original']['channel_mae'],m['vs_original']['display_mae'],v['first_difference_original'],v['first_difference_u8_f64'],m['nonfinite_total'],m['out_of_range_total']])
    print('SPEED (ms)\n'+speed+'\n\nDIFFERING CELLS\n'+errors+'\n\nDISPLAY MAE\n'+mae+'\n\nFIRST DIFFERENCE\n'+first+'\n\nPRECISION-ONLY FIRST DIFFERENCE\n'+relative+'\n\nNONFINITE\n'+overflow)

if __name__ == '__main__':
    main()
