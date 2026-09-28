"""Small independent scalar oracle for the compiled precision variants."""
from dataclasses import replace
import math
import struct
import warnings
import numpy as np
from run_precision import Engine, PRESETS, load_library


def bf16(value):
    value = np.float32(value)
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    if math.isnan(float(value)):
        return value
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def oracle(preset, grid, quantize, safe=False):
    q = quantize
    work = np.array([float(q(value)) for value in grid.flat]).reshape(grid.shape)
    result = np.empty_like(grid)
    h, w, _ = grid.shape
    offsets = [(1,0),(-1,0),(0,1),(0,-1),(1,-1),(1,1),(-1,-1),(-1,1),(2,0),(-2,0),(0,-2),(0,2)]
    coefficient = q(preset.blend)
    for x in range(w):
        for y in range(h):
            if preset.fixed_edges and (x == 0 or y == 0 or x == w-1 or y == h-1):
                result[y,x] = grid[y,x]
                continue
            sums = [q(0), q(0), q(0)]
            for i, (dx,dy) in enumerate(offsets[:12 if preset.entropic else 4]):
                weight = q(1) if not preset.entropic else q(.5) if i < 4 else q(q(.5)/q(math.sqrt(2))) if i < 8 else q(.25)
                for c in range(3):
                    sums[c] = q(sums[c] + q(weight * q(work[(y+dy)%h,(x+dx)%w,c])))
            raw = [q(value) for value in work[y,x]]
            if preset.entropic:
                raw = [q(raw[c] + q(coefficient * sums[(c+2)%3])) for c in range(3)]
                minimum = min(raw)
                raw = [q(value - minimum) for value in raw]
                divisor = max(raw)
            else:
                dominant = max(range(3), key=lambda c: sums[c])
                c = (dominant + preset.cycle)%3
                raw[c] = q(raw[c] + q(coefficient * q(255)))
                divisor = q(q(raw[0]+raw[1])+raw[2])
            if preset.in_place:
                work[y,x] = raw
            for c in range(3):
                value = q(q(raw[c]/divisor)*q(255)) if safe else q(q(q(255)*raw[c])/divisor)
                value = float(value)
                result[y,x,c] = 0 if math.isnan(value) or value <= 0 else 255 if value >= 255 else math.floor(value)
    return result


def main():
    lib = load_library()
    rng = np.random.default_rng(197)
    checked = 0
    for preset in PRESETS:
        small = replace(preset, width=5, height=5)
        for variant, quantize, safe in [(1, np.float64, False), (2, np.float32, False), (3, np.float16, False), (4, bf16, False), (5, np.float16, True)]:
            seed = rng.integers(0,256,(5,5,3),dtype=np.uint8)
            engine = Engine(lib, small, variant, seed)
            expected = seed
            for _ in range(3):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    expected = oracle(small, expected, quantize, safe)
                lib.advance_engine(engine.pointer)
                np.testing.assert_array_equal(engine.snapshot(), expected, err_msg=f'{preset.key}: variant {variant}')
                checked += 1
            engine.close()
    print(f'{checked} small-grid steps match the independent precision oracle.')

if __name__ == '__main__':
    main()
