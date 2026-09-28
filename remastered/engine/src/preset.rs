use serde::Serialize;

#[derive(Clone, Copy, Serialize)]
pub struct Preset {
    pub key: &'static str,
    pub name: &'static str,
    pub width: usize,
    pub height: usize,
    pub blend: f32,
    pub ordered: bool,
    pub fixed_edges: bool,
    pub entropic: bool,
    pub palette: u32,
    pub stride: usize,
    /// Display pixels per retained sample, independent of skipped cells.
    pub sample_scale: usize,
}
pub const PRESETS: [Preset; 9] = [
    Preset {
        key: "snowflakes_flashing",
        name: "Snowflakes flashing",
        width: 180,
        height: 180,
        blend: 0.1,
        ordered: false,
        fixed_edges: false,
        entropic: false,
        palette: 1,
        stride: 2,
        sample_scale: 8,
    },
    Preset {
        key: "shivas_locket",
        name: "Shiva's locket",
        width: 180,
        height: 180,
        blend: 0.008,
        ordered: false,
        fixed_edges: false,
        entropic: false,
        palette: 0,
        stride: 2,
        sample_scale: 8,
    },
    Preset {
        key: "shiva_appears1",
        name: "Shiva appears",
        width: 240,
        height: 160,
        blend: 0.008,
        ordered: false,
        fixed_edges: false,
        entropic: false,
        palette: 0,
        stride: 2,
        sample_scale: 8,
    },
    Preset {
        key: "sketch",
        name: "Sketch",
        width: 120,
        height: 160,
        blend: 0.009,
        ordered: false,
        fixed_edges: false,
        entropic: false,
        palette: 2,
        stride: 2,
        sample_scale: 8,
    },
    Preset {
        key: "solenoidic_whirls",
        name: "Solenoidic whirls",
        width: 100,
        height: 100,
        blend: 0.04,
        ordered: true,
        fixed_edges: false,
        entropic: false,
        palette: 0,
        stride: 2,
        sample_scale: 8,
    },
    Preset {
        key: "whirlpools_brain",
        name: "Whirlpools brain",
        width: 180,
        height: 180,
        blend: 0.004,
        ordered: true,
        fixed_edges: true,
        entropic: false,
        palette: 3,
        stride: 2,
        sample_scale: 8,
    },
    Preset {
        key: "entropic_decay",
        name: "Entropic decay",
        width: 100,
        height: 100,
        blend: 0.008,
        ordered: true,
        fixed_edges: false,
        entropic: true,
        palette: 0,
        stride: 1,
        sample_scale: 4,
    },
    Preset {
        key: "brainwaves",
        name: "Brainwaves (notes)",
        width: 180,
        height: 180,
        blend: 0.04,
        ordered: true,
        fixed_edges: true,
        entropic: false,
        palette: 3,
        stride: 2,
        sample_scale: 8,
    },
    // Odd dimensions keep the seed exactly centered.
    Preset {
        key: "samsara",
        name: "Samsara",
        width: 1449,
        height: 1449,
        blend: 0.008,
        ordered: false,
        fixed_edges: false,
        entropic: false,
        palette: 0,
        stride: 2,
        sample_scale: 1,
    },
];
#[inline]
pub fn pack(c: [u8; 3]) -> u32 {
    c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16 | 0xff000000
}
#[inline]
pub fn unpack(c: u32) -> [f32; 3] {
    [
        (c & 255) as f32,
        ((c >> 8) & 255) as f32,
        ((c >> 16) & 255) as f32,
    ]
}
impl Preset {
    pub fn display_width(&self) -> usize {
        self.width.div_ceil(self.stride) * self.sample_scale
    }
    pub fn display_height(&self) -> usize {
        self.height.div_ceil(self.stride) * self.sample_scale
    }
    pub fn initial(&self) -> Vec<u32> {
        let mut result = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let mut c = [0u8; 3];
                match self.key {
                    "snowflakes_flashing" | "shivas_locket" | "samsara" => {
                        c.fill(if self.palette == 1 { 30 } else { 20 });
                        if x == self.width / 2 && y == self.height / 2 {
                            c[2] = 255;
                        }
                    }
                    "shiva_appears1" => {
                        if y == self.height / 2 && (x == self.width / 3 || x == 2 * self.width / 3)
                        {
                            c[2] = 255;
                        }
                        if y == self.height / 4 && x == self.width / 2 {
                            c[1] = 255;
                        }
                    }
                    "sketch" => {
                        if x == self.width / 2 && y == self.height / 2 {
                            c[0] = 255;
                        }
                    }
                    "solenoidic_whirls" => c[0] = x as u8,
                    "entropic_decay" => {
                        c[0] = x as u8;
                        c[2] = y as u8;
                    }
                    _ => {
                        for (i, v) in c.iter_mut().enumerate() {
                            *v = ((x as f32 * y as f32 * 0.000879 * (i + 1) as f32) % 255.0) as u8;
                        }
                    }
                }
                result.push(pack(c));
            }
        }
        result
    }
    pub fn rgb(&self, state: &[u32]) -> Vec<u8> {
        state
            .iter()
            .flat_map(|&p| [p as u8, (p >> 8) as u8, (p >> 16) as u8])
            .collect()
    }
    pub fn image(&self, state: &[u32]) -> Vec<u8> {
        let w = self.display_width();
        let h = self.display_height();
        let mut image = vec![0; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let cell = (y / self.sample_scale * self.stride) * self.width
                    + x / self.sample_scale * self.stride;
                let [r, g, b] = unpack(state[cell]);
                let rgb = match self.palette {
                    1 => [0.0, g / 10.0, b],
                    2 => [r, 2.0 * r / 3.0, 2.0 * r / 10.0],
                    3 => [r, 2.5 * r / 4.0, 3.0 * r / 4.0],
                    _ => [r, g, b],
                };
                let i = (y * w + x) * 4;
                for c in 0..3 {
                    image[i + c] = (rgb[c] + 0.5).floor() as u8;
                }
                image[i + 3] = 255;
            }
        }
        image
    }
}
