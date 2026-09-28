"""Reproducible CPU precision experiment; does not change the viewer backend."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from precision_presets import PRESETS

HERE = Path(__file__).resolve().parent
VARIANTS = ("original_f64", "u8_f64", "u8_f32", "u8_f16", "u8_bf16", "u8_f16_safe")
FLAGS = ["-std=c++17", "-O3", "-mcpu=native", "-fno-fast-math", "-ffp-contract=off",
         "-Xclang", "-ffloat16-excess-precision=none",
         "-Xclang", "-fbfloat16-excess-precision=none"]


class Settings(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("width", "height", "cycle", "in_place", "fixed_edges", "entropic")] + [("blend", ct.c_double)]


def load_library():
    output = HERE / "precision.dylib"
    subprocess.run(["clang++", *FLAGS, "-shared", "-fPIC", str(HERE / "precision.cpp"), "-o", str(output)], check=True)
    subprocess.run(["clang++", *FLAGS, "-S", str(HERE / "precision.cpp"), "-o", str(HERE / "precision.s")], check=True)
    lib = ct.CDLL(str(output))
    lib.create_engine.argtypes = [ct.c_int, ct.POINTER(ct.c_double), Settings]
    lib.create_engine.restype = ct.c_void_p
    for name in ("destroy_engine", "advance_engine", "nonfinite_count", "out_of_range_count"):
        getattr(lib, name).argtypes = [ct.c_void_p]
    lib.destroy_engine.restype = None
    lib.advance_engine.restype = None
    lib.nonfinite_count.restype = ct.c_uint64
    lib.out_of_range_count.restype = ct.c_uint64
    lib.copy_state.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double)]
    lib.copy_state.restype = None
    lib.time_steps.argtypes = [ct.c_void_p, ct.c_int]
    lib.time_steps.restype = ct.c_double
    return lib


class Engine:
    def __init__(self, lib, preset, variant, seed=None):
        self.lib = lib
        seed = np.ascontiguousarray(original_seed(preset) if seed is None else seed, dtype=np.float64)
        settings = Settings(*(getattr(preset, name) for name, _ in Settings._fields_))
        self.pointer = lib.create_engine(variant, seed.ctypes.data_as(ct.POINTER(ct.c_double)), settings)
        self.array = np.empty_like(seed)

    def snapshot(self):
        self.lib.copy_state(self.pointer, self.array.ctypes.data_as(ct.POINTER(ct.c_double)))
        return self.array

    def close(self):
        self.lib.destroy_engine(self.pointer)


def original_seed(preset):
    """Keep the historical reference independent of the viewer's byte seeds."""
    if preset.seed == "gradient":
        y, x = np.indices((preset.height, preset.width))
        return np.stack([(x * y * 0.000879 * (c + 1)) % 255 for c in range(3)], axis=2)
    return preset.initial_grid().astype(np.float64)


def display(preset, grid):
    stride = preset.stride
    return preset.colors(grid[::stride, ::stride]).repeat(stride, axis=0).repeat(stride, axis=1)


def metrics(grid, reference, preset):
    delta = np.abs(grid - reference)
    visible_delta = np.abs(display(preset, grid).astype(float) - display(preset, reference))
    return {"different_cells_pct": float(np.any(delta != 0, axis=2).mean() * 100),
            "channel_mae": float(delta.mean()), "max_channel_error": float(delta.max()),
            "display_mae": float(visible_delta.mean()),
            "different_display_pixels_pct": float(np.any(visible_delta != 0, axis=2).mean() * 100)}


def contact_sheet(snapshots, frame, destination):
    import pygame
    pygame.font.init()
    columns = ("Original f64", "8-bit + f64", "8-bit + f32", "8-bit + f16", "8-bit + bf16", "f16 safe normalize")
    card_w, card_h = 250, 230
    canvas = pygame.Surface((card_w * 6, card_h * len(PRESETS) + 48))
    canvas.fill((24, 27, 33))
    font = pygame.font.Font(None, 22)
    for col, title in enumerate(columns):
        canvas.blit(font.render(title, True, (240, 240, 240)), (col * card_w + 8, 15))
    for row, preset in enumerate(PRESETS):
        for col, variant in enumerate(VARIANTS):
            rgb = display(preset, snapshots[preset.key][variant])
            surface = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
            w, h = surface.get_size()
            # Preserve aspect and original pixels; fit without interpolation.
            canvas.blit(surface, (col * card_w + (card_w - w) // 2, row * card_h + 78))
            text = f"{preset.key} / {frame}"
            canvas.blit(font.render(text, True, (205, 213, 223)), (col * card_w + 8, row * card_h + 52))
    pygame.image.save(canvas, str(destination))
    pygame.font.quit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=3600)
    args = parser.parse_args()
    lib = load_library()
    reference_hashes = json.loads((ROOT / "remastered/original_reference.json").read_text())
    selected_frames = sorted({0, 1, 2, 10, 60, 300, 1000, args.frames} & set(range(args.frames + 1)))
    report = {"machine": platform.platform(), "cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
              "compiler": subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0],
              "compiler_flags": FLAGS, "frames": args.frames, "presets": {}}
    final_snapshots = {}
    first_snapshots = {}
    rng = np.random.default_rng(7123)
    for preset in PRESETS:
        start = time.perf_counter()
        engines = [Engine(lib, preset, i) for i in range(len(VARIANTS))]
        entries = {name: {"first_difference_original": None, "first_difference_u8_f64": None,
                          "first_nonfinite": None, "first_out_of_range": None, "accuracy": {}} for name in VARIANTS}
        record = {"width": preset.width, "height": preset.height, "variants": entries}
        for frame in range(args.frames + 1):
            grids = [engine.snapshot() for engine in engines]
            # Validate the reference engine against the recorded original JS.
            expected = reference_hashes[preset.key]["frames"].get(str(frame))
            if expected:
                assert hashlib.sha256(grids[0].astype("<f8").tobytes()).hexdigest() == expected["state"], (preset.key, frame, "reference mismatch")
            for index, name in enumerate(VARIANTS):
                entry = entries[name]
                for target, reference in (("original", grids[0]), ("u8_f64", grids[1])):
                    key = "first_difference_" + target
                    if entry[key] is None and not np.array_equal(grids[index], reference):
                        entry[key] = frame
                nonfinite = int(lib.nonfinite_count(engines[index].pointer))
                out_of_range = int(lib.out_of_range_count(engines[index].pointer))
                if nonfinite and entry["first_nonfinite"] is None:
                    entry["first_nonfinite"] = frame
                if out_of_range and entry["first_out_of_range"] is None:
                    entry["first_out_of_range"] = frame
                if frame in selected_frames:
                    entry["accuracy"][str(frame)] = {"vs_original": metrics(grids[index], grids[0], preset),
                                                    "vs_u8_f64": metrics(grids[index], grids[1], preset),
                                                    "nonfinite_total": nonfinite, "out_of_range_total": out_of_range}
            if frame == 300:
                first_snapshots[preset.key] = {name: grid.copy() for name, grid in zip(VARIANTS, grids)}
            if frame == args.frames:
                final_snapshots[preset.key] = {name: grid.copy() for name, grid in zip(VARIANTS, grids)}
            else:
                for engine in engines:
                    lib.advance_engine(engine.pointer)
        for engine in engines:
            engine.close()
        # Same frame-300 seed for all formats, with no intervening Python calls,
        # display, history, compilation, or allocation in the timed batch.
        seed = first_snapshots.get(preset.key, final_snapshots[preset.key])["original_f64"]
        samples = {name: [] for name in VARIANTS}
        for repeat in range(9):
            for index in rng.permutation(len(VARIANTS)):
                engine = Engine(lib, preset, int(index), seed)
                lib.time_steps(engine.pointer, 10)  # Warm caches and execution paths.
                samples[VARIANTS[index]].append(lib.time_steps(engine.pointer, 200) * 1000)
                engine.close()
        for name in VARIANTS:
            entries[name]["speed_ms"] = {"median": statistics.median(samples[name]),
                                          "min": min(samples[name]), "max": max(samples[name]),
                                          "samples": samples[name]}
        report["presets"][preset.key] = record
        (HERE / "precision_results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{preset.key}: {args.frames} steps + timing in {time.perf_counter() - start:.1f}s", flush=True)
        print("  ms/step: " + ", ".join(f"{name}={entries[name]['speed_ms']['median']:.3f}" for name in VARIANTS), flush=True)
        print("  first difference: " + ", ".join(f"{name}={entries[name]['first_difference_original']}" for name in VARIANTS[1:]), flush=True)
    contact_sheet(final_snapshots, args.frames, HERE / "precision_comparison.png")
    if first_snapshots:
        contact_sheet(first_snapshots, 300, HERE / "precision_comparison_300.png")


if __name__ == "__main__":
    main()
