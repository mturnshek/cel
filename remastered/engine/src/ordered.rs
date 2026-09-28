use crate::preset::{Preset, pack, unpack};

/// x-major scratch layout matches the original x-then-y traversal. Only raw,
/// unnormalized values are written back; output bytes never feed the same pass.
pub struct Ordered {
    preset: Preset,
    work: Vec<[f32; 3]>,
    neighbors: Vec<[usize; 12]>,
}
impl Ordered {
    pub fn new(preset: Preset) -> Self {
        let w = preset.width;
        let h = preset.height;
        let offsets = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, -1),
            (1, 1),
            (-1, -1),
            (-1, 1),
            (2, 0),
            (-2, 0),
            (0, -2),
            (0, 2),
        ];
        let mut neighbors = Vec::with_capacity(w * h);
        for x in 0..w {
            for y in 0..h {
                neighbors.push(offsets.map(|(dx, dy)| {
                    ((x as isize + dx).rem_euclid(w as isize) as usize) * h
                        + (y as isize + dy).rem_euclid(h as isize) as usize
                }));
            }
        }
        Self {
            preset,
            work: vec![[0.0; 3]; w * h],
            neighbors,
        }
    }
    pub fn step(&mut self, input: &[u32]) -> Vec<u32> {
        let p = self.preset;
        let w = p.width;
        let h = p.height;
        for x in 0..w {
            for y in 0..h {
                self.work[x * h + y] = unpack(input[y * w + x]);
            }
        }
        let mut output = vec![0u32; w * h];
        let diagonal = 0.5f32 / 2.0f32.sqrt();
        for x in 0..w {
            for y in 0..h {
                let i = x * h + y;
                let out = y * w + x;
                if p.fixed_edges && (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
                    output[out] = input[out];
                    continue;
                }
                let mut sums = [0.0f32; 3];
                for n in 0..if p.entropic { 12 } else { 4 } {
                    let weight = if !p.entropic {
                        1.0
                    } else if n < 4 {
                        0.5
                    } else if n < 8 {
                        diagonal
                    } else {
                        0.25
                    };
                    let v = self.work[self.neighbors[i][n]];
                    sums[0] += weight * v[0];
                    sums[1] += weight * v[1];
                    sums[2] += weight * v[2];
                }
                let mut raw = self.work[i];
                let divisor;
                if p.entropic {
                    raw[0] += p.blend * sums[2];
                    raw[1] += p.blend * sums[0];
                    raw[2] += p.blend * sums[1];
                    let low = raw[0].min(raw[1]).min(raw[2]);
                    raw[0] -= low;
                    raw[1] -= low;
                    raw[2] -= low;
                    divisor = raw[0].max(raw[1]).max(raw[2]);
                } else {
                    let mut dominant = 0;
                    if sums[1] > sums[dominant] {
                        dominant = 1;
                    }
                    if sums[2] > sums[dominant] {
                        dominant = 2;
                    }
                    raw[(dominant + if p.ordered { 1 } else { 2 }) % 3] += p.blend * 255.0;
                    divisor = (raw[0] + raw[1]) + raw[2];
                }
                if p.ordered {
                    self.work[i] = raw;
                }
                // Rust float-to-byte casts saturate, truncate positive values, and map NaN to 0.
                output[out] = pack(raw.map(|v| (255.0 * v / divisor) as u8));
            }
        }
        output
    }
}
