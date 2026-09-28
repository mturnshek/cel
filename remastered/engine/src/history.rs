use crate::{ordered::Ordered, preset::Preset};
use std::{collections::VecDeque, rc::Rc};
pub const STRIDE: usize = 128;
pub const CACHE_FRAMES: usize = 2 * STRIDE;
pub struct CpuHistory {
    pub index: usize,
    pub latest: usize,
    checkpoints: Vec<Rc<Vec<u32>>>,
    blocks: VecDeque<(usize, Vec<Rc<Vec<u32>>>)>,
    engine: Ordered,
}
impl CpuHistory {
    pub fn new(p: Preset) -> Self {
        let initial = Rc::new(p.initial());
        Self {
            index: 0,
            latest: 0,
            checkpoints: vec![initial.clone()],
            blocks: VecDeque::from([(0, vec![initial])]),
            engine: Ordered::new(p),
        }
    }
    fn block(&mut self, start: usize) -> usize {
        if let Some(i) = self.blocks.iter().position(|(s, _)| *s == start) {
            let b = self.blocks.remove(i).unwrap();
            self.blocks.push_back(b);
        } else {
            self.blocks
                .push_back((start, vec![self.checkpoints[start / STRIDE].clone()]));
        }
        while self.blocks.len() > CACHE_FRAMES / STRIDE {
            self.blocks.pop_front();
        }
        self.blocks.len() - 1
    }
    pub fn frame(&mut self, index: usize) -> Rc<Vec<u32>> {
        if index > self.latest {
            assert_eq!(index, self.latest + 1);
            let last = self.frame(self.latest);
            let next = Rc::new(self.engine.step(&last));
            self.latest = index;
            if index.is_multiple_of(STRIDE) {
                self.checkpoints.push(next.clone());
            }
            let b = self.block(index / STRIDE * STRIDE);
            if !index.is_multiple_of(STRIDE) {
                self.blocks[b].1.push(next.clone());
            }
            return next;
        }
        let b = self.block(index / STRIDE * STRIDE);
        while self.blocks[b].1.len() <= index % STRIDE {
            let next = Rc::new(self.engine.step(self.blocks[b].1.last().unwrap()));
            self.blocks[b].1.push(next);
        }
        self.blocks[b].1[index % STRIDE].clone()
    }
    pub fn advance(&mut self, delta: i32) -> Rc<Vec<u32>> {
        for _ in 0..delta.unsigned_abs() {
            self.index = if delta < 0 {
                self.index.saturating_sub(1)
            } else {
                self.index + 1
            };
            self.frame(self.index);
            if delta < 0 && self.index >= STRIDE {
                let b = self.block(self.index / STRIDE * STRIDE - STRIDE);
                for _ in 0..2 {
                    if self.blocks[b].1.len() == STRIDE {
                        break;
                    }
                    let next = Rc::new(self.engine.step(self.blocks[b].1.last().unwrap()));
                    self.blocks[b].1.push(next);
                }
            }
        }
        self.frame(self.index)
    }
    pub fn memory_bytes(&self) -> usize {
        let mut count = self.checkpoints.len();
        for (_, block) in &self.blocks {
            count += block.len() - 1;
        }
        count * self.checkpoints[0].len() * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoints_every_128_steps() {
        let mut p = crate::preset::PRESETS[0];
        p.width = 9;
        p.height = 9;
        let mut h = CpuHistory::new(p);
        for step in 1..=386 {
            h.advance(1);
            assert_eq!(h.checkpoints.len(), step / 128 + 1);
            assert!(h.blocks.len() <= 2);
        }
        h.advance(-386);
        assert_eq!(h.checkpoints.len(), 4);
        assert_eq!(*h.frame(0), p.initial());
    }
}
