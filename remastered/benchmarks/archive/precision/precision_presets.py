"""Frozen preset metadata for the historical precision experiment only."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Preset:
    key: str
    name: str
    width: int
    height: int
    blend: float
    seed: str
    cycle: int = 2
    in_place: bool = False
    fixed_edges: bool = False
    entropic: bool = False
    palette: str = "rgb"
    stride: int = 2

    def initial_grid(self):
        grid = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        y, x = np.indices((self.height, self.width))
        if self.seed in ("locket", "snowflakes"):
            grid[:] = 20 if self.seed == "locket" else 30
            grid[self.height // 2, self.width // 2, 2] = 255
        elif self.seed == "face":
            grid[self.height // 2, self.width // 3, 2] = 255
            grid[self.height // 2, 2 * self.width // 3, 2] = 255
            grid[self.height // 4, self.width // 2, 1] = 255
        elif self.seed == "single_red":
            grid[self.height // 2, self.width // 2, 0] = 255
        elif self.seed == "gradient":
            for c in range(3):
                grid[:, :, c] = (x.astype(np.float32) * y.astype(np.float32) * np.float32(0.000879) * np.float32(c + 1)) % np.float32(255)
        elif self.seed == "red_ramp":
            grid[:, :, 0] = x
        elif self.seed == "red_blue_ramp":
            grid[:, :, 0] = x
            grid[:, :, 2] = y
        return grid

    def colors(self, grid):
        """The original canvas palettes affect display, never simulation state."""
        rgb = grid.astype(np.float32)
        if self.palette == "snowflakes":
            rgb[:, :, 0] = 0
            rgb[:, :, 1] /= 10
        elif self.palette == "purple":
            rgb[:, :, 1] = 2.5 * rgb[:, :, 0] / 4
            rgb[:, :, 2] = 3 * rgb[:, :, 0] / 4
        elif self.palette == "gold":
            rgb[:, :, 1] = 2 * rgb[:, :, 0] / 3
            rgb[:, :, 2] = 2 * rgb[:, :, 0] / 10
        return np.floor(np.clip(rgb, 0, 255) + 0.5).astype(np.uint8)


PRESETS = (
    Preset("snowflakes_flashing", "Snowflakes flashing", 180, 180, 0.1, "snowflakes", palette="snowflakes"),
    Preset("shivas_locket", "Shiva's locket", 180, 180, 0.008, "locket"),
    Preset("shiva_appears1", "Shiva appears", 240, 160, 0.008, "face"),
    Preset("sketch", "Sketch", 120, 160, 0.009, "single_red", palette="gold"),
    Preset("solenoidic_whirls", "Solenoidic whirls", 100, 100, 0.04, "red_ramp", cycle=1, in_place=True),
    Preset("whirlpools_brain", "Whirlpools brain", 180, 180, 0.004, "gradient", cycle=1, in_place=True, fixed_edges=True, palette="purple"),
    Preset("entropic_decay", "Entropic decay", 100, 100, 0.008, "red_blue_ramp", cycle=1, in_place=True, entropic=True, stride=1),
    # presets.txt supplies only a coefficient and gradient. Use the runnable
    # Whirlpools preset (which already has that gradient) as the explicit base.
    Preset("brainwaves", "Brainwaves (notes)", 180, 180, 0.04, "gradient", cycle=1, in_place=True, fixed_edges=True, palette="purple"),
)
