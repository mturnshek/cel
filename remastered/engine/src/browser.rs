use crate::{
    gpu::Gpu,
    history::CpuHistory,
    preset::{PRESETS, Preset},
};
use wasm_bindgen::prelude::*;
#[wasm_bindgen]
pub fn presets() -> String {
    serde_json::to_string(&PRESETS).unwrap()
}
#[wasm_bindgen]
pub struct Viewer {
    gpu: Gpu,
    cpu: Option<CpuHistory>,
    preset: Preset,
}
#[wasm_bindgen]
impl Viewer {
    pub async fn create(canvas: web_sys::OffscreenCanvas) -> Result<Viewer, JsValue> {
        console_error_panic_hook::set_once();
        let preset = PRESETS[0];
        Ok(Self {
            gpu: Gpu::new(canvas, preset).await?,
            cpu: None,
            preset,
        })
    }
    pub fn select(&mut self, id: usize, parallel: bool) -> Result<(), JsValue> {
        let p = *PRESETS
            .get(id)
            .ok_or_else(|| JsValue::from_str("Unknown preset"))?;
        if parallel && p.ordered {
            return Err(JsValue::from_str("This preset requires ordered execution"));
        }
        self.preset = p;
        self.gpu.reset(p, parallel);
        self.cpu = if parallel {
            None
        } else {
            Some(CpuHistory::new(p))
        };
        self.advance(0, true)
    }
    pub fn advance(&mut self, delta: i32, draw: bool) -> Result<(), JsValue> {
        if delta.unsigned_abs() > 4096 {
            return Err(JsValue::from_str("Batch too large"));
        }
        if let Some(cpu) = &mut self.cpu {
            let state = cpu.advance(delta);
            if draw {
                self.gpu.upload_draw(&state, true)?;
            }
            Ok(())
        } else {
            self.gpu.advance(delta, draw)
        }
    }
    pub fn index(&self) -> usize {
        self.cpu.as_ref().map_or(self.gpu.index, |c| c.index)
    }
    pub fn latest(&self) -> usize {
        self.cpu.as_ref().map_or(self.gpu.latest, |c| c.latest)
    }
    pub fn memory_bytes(&self) -> usize {
        self.cpu
            .as_ref()
            .map_or(self.gpu.memory_bytes(), |c| c.memory_bytes())
    }
    pub fn adapter(&self) -> String {
        self.gpu.adapter_name.clone()
    }
    pub async fn sync(&self) -> Result<(), JsValue> {
        self.gpu.sync().await
    }
    async fn state(&mut self) -> Result<Vec<u32>, JsValue> {
        if let Some(cpu) = &mut self.cpu {
            Ok((*cpu.frame(cpu.index)).clone())
        } else {
            self.gpu.state().await
        }
    }
    pub async fn rgb(&mut self) -> Result<Vec<u8>, JsValue> {
        let state = self.state().await?;
        Ok(self.preset.rgb(&state))
    }
    pub async fn image(&mut self) -> Result<Vec<u8>, JsValue> {
        let state = self.state().await?;
        Ok(self.preset.image(&state))
    }
}
