#[cfg(target_arch = "wasm32")]
mod browser;
#[cfg(target_arch = "wasm32")]
mod gpu;
pub mod history;
pub mod ordered;
pub mod preset;
#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    #[test]
    fn matches_python_all_presets() {
        let refs: serde_json::Value =
            serde_json::from_str(include_str!("../../benchmarks/python_baseline.json")).unwrap();
        for reference in refs.as_array().unwrap() {
            let p = preset::PRESETS
                .iter()
                .find(|p| p.key == reference["preset"].as_str().unwrap())
                .unwrap();
            let mut engine = ordered::Ordered::new(*p);
            let mut state = p.initial();
            for frame in 0..=3600 {
                if let Some(expected) = reference["hashes"][frame.to_string()].as_str() {
                    assert_eq!(
                        format!("{:x}", Sha256::digest(p.rgb(&state))),
                        expected,
                        "{} frame {}",
                        p.key,
                        frame
                    );
                }
                if frame < 3600 {
                    state = engine.step(&state);
                }
            }
        }
    }
    #[test]
    fn rewind_and_replay_all_presets() {
        for mut p in preset::PRESETS {
            // Exercise the large preset's history on a small grid; its full-size
            // rendering and checkpoint reconstruction are covered in the browser.
            if p.key == "samsara" {
                p.width = 33;
                p.height = 33;
            }
            let mut h = history::CpuHistory::new(p);
            let mut frames = vec![h.frame(0)];
            let steps = 3 * history::STRIDE + 2;
            for _ in 0..steps {
                frames.push(h.advance(1));
            }
            for i in (0..steps).rev() {
                assert_eq!(h.advance(-1), frames[i]);
            }
            for expected in frames.iter().skip(1) {
                assert_eq!(&h.advance(1), expected);
            }
            assert!(
                h.memory_bytes()
                    <= (steps / history::STRIDE + 1 + history::CACHE_FRAMES)
                        * p.width
                        * p.height
                        * 4
            );
        }
    }
    #[test]
    fn samsara_is_centered_unscaled_and_uses_shivas_rule() {
        let p = *preset::PRESETS.iter().find(|p| p.key == "samsara").unwrap();
        assert_eq!(
            (p.width, p.height, p.sample_scale, p.stride),
            (1449, 1449, 1, 2)
        );
        assert_eq!((p.display_width(), p.display_height()), (725, 725));
        let initial = p.initial();
        let center = (p.height / 2) * p.width + p.width / 2;
        for (i, &cell) in initial.iter().enumerate() {
            assert_eq!(
                cell,
                preset::pack(if i == center {
                    [20, 20, 255]
                } else {
                    [20, 20, 20]
                })
            );
        }
        assert_eq!(
            p.image(&initial),
            initial
                .chunks_exact(p.width)
                .step_by(2)
                .flat_map(|row| row.iter().step_by(2))
                .flat_map(|c| c.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let small = preset::Preset {
            width: 181,
            height: 181,
            ..p
        };
        let shiva = preset::Preset {
            width: 181,
            height: 181,
            ..preset::PRESETS[1]
        };
        let mut engine = ordered::Ordered::new(small);
        let mut reference = ordered::Ordered::new(shiva);
        let mut state = small.initial();
        let mut expected = shiva.initial();
        for _ in 0..64 {
            state = engine.step(&state);
            expected = reference.step(&expected);
            assert_eq!(state, expected);
        }
        for y in 0..181 {
            for x in 0..181 {
                assert_eq!(state[y * 181 + x], state[y * 181 + (180 - x)]);
                assert_eq!(state[y * 181 + x], state[(180 - y) * 181 + x]);
            }
        }
    }
}
