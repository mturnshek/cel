use crate::{
    history::{CACHE_FRAMES, STRIDE},
    preset::Preset,
};
use std::sync::{Arc, Mutex};
use wasm_bindgen::JsValue;
use wgpu::util::DeviceExt;

/// Packed RGBA8 state, a two-block ring, and permanent checkpoints every STRIDE steps.
/// All simulation history stays on the GPU. CPU readback is explicit only.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    canvas: web_sys::OffscreenCanvas,
    config: wgpu::SurfaceConfiguration,
    compute: Option<wgpu::ComputePipeline>,
    renderer: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    buffers: Vec<wgpu::Buffer>,
    compute_groups: Vec<wgpu::BindGroup>,
    render_groups: Vec<wgpu::BindGroup>,
    tags: [Option<usize>; CACHE_FRAMES],
    checkpoints: Vec<wgpu::Buffer>,
    pub index: usize,
    pub latest: usize,
    pub preset: Preset,
    pub adapter_name: String,
    failure: Arc<Mutex<Option<String>>>,
}
impl Gpu {
    pub async fn new(canvas: web_sys::OffscreenCanvas, preset: Preset) -> Result<Self, JsValue> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas.clone()))
            .map_err(err)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(err)?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Cel WebGPU"),
                ..Default::default()
            })
            .await
            .map_err(err)?;
        let failure = Arc::new(Mutex::new(None));
        let lost = failure.clone();
        device.set_device_lost_callback(move |reason, message| {
            *lost.lock().unwrap() = Some(format!("WebGPU device lost ({reason:?}): {message}"));
        });
        let invalid = failure.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            *invalid.lock().unwrap() = Some(e.to_string());
        }));
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let caps = surface.get_capabilities(&adapter);
        // An unorm (not sRGB) attachment preserves the original canvas byte colors.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .ok_or_else(|| JsValue::from_str("No unorm canvas format"))?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: (preset.display_width()) as u32,
            height: (preset.display_height()) as u32,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            color_space: Default::default(),
        };
        let shader = device.create_shader_module(wgpu::include_wgsl!("render.wgsl"));
        let renderer = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Original palettes"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Preset parameters"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut gpu = Self {
            device,
            queue,
            surface,
            canvas,
            config,
            compute: None,
            renderer,
            uniform,
            buffers: vec![],
            compute_groups: vec![],
            render_groups: vec![],
            tags: [None; CACHE_FRAMES],
            checkpoints: vec![],
            index: 0,
            latest: 0,
            preset,
            adapter_name: format!("{} {}", info.name, info.driver),
            failure,
        };
        gpu.reset(preset, true);
        if let Some(error) = scope.pop().await {
            return Err(err(error));
        }
        Ok(gpu)
    }
    fn buffer(&self, label: &str) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: self.bytes(),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn bytes(&self) -> u64 {
        (self.preset.width * self.preset.height * 4) as u64
    }
    pub fn reset(&mut self, p: Preset, parallel: bool) {
        self.preset = p;
        self.index = 0;
        self.latest = 0;
        self.tags = [None; CACHE_FRAMES];
        self.checkpoints.clear();
        self.compute_groups.clear();
        self.render_groups.clear();
        self.buffers.clear();
        self.canvas.set_width((p.display_width()) as u32);
        self.canvas.set_height((p.display_height()) as u32);
        self.config.width = (p.display_width()) as u32;
        self.config.height = (p.display_height()) as u32;
        self.surface.configure(&self.device, &self.config);
        self.queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::cast_slice(&[
                p.width as u32,
                p.height as u32,
                p.palette,
                p.stride as u32,
                (p.blend * 255.0).to_bits(),
                p.sample_scale as u32,
                0,
                0,
            ]),
        );
        // CPU execution only needs a single display buffer. Compute pipelines,
        // bindings, and checkpoints belong exclusively to GPU execution.
        self.compute = if parallel {
            let shader = self
                .device
                .create_shader_module(wgpu::include_wgsl!("parallel.wgsl"));
            Some(
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("Parallel update"),
                        layout: None,
                        module: &shader,
                        entry_point: Some("step"),
                        compilation_options: Default::default(),
                        cache: None,
                    }),
            )
        } else {
            None
        };
        let slots = if parallel { CACHE_FRAMES } else { 1 };
        for _ in 0..slots {
            self.buffers.push(self.buffer("Reconstruction cache"));
        }
        for i in 0..slots {
            if let Some(compute) = &self.compute {
                self.compute_groups.push(self.device.create_bind_group(
                    &wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &compute.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.buffers[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.buffers[(i + 1) % slots].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.uniform.as_entire_binding(),
                            },
                        ],
                    },
                ));
            }
            self.render_groups
                .push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.renderer.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.buffers[i].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.uniform.as_entire_binding(),
                        },
                    ],
                }));
        }
        if !parallel {
            return;
        }
        let initial = p.initial();
        self.queue
            .write_buffer(&self.buffers[0], 0, bytemuck::cast_slice(&initial));
        self.tags[0] = Some(0);
        self.checkpoints.push(
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Checkpoint 0"),
                    contents: bytemuck::cast_slice(&initial),
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                }),
        );
    }
    fn step(&mut self, encoder: &mut wgpu::CommandEncoder, from: usize) {
        debug_assert_eq!(self.tags[from % CACHE_FRAMES], Some(from));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(self.compute.as_ref().expect("GPU execution pipeline"));
            pass.set_bind_group(0, &self.compute_groups[from % CACHE_FRAMES], &[]);
            pass.dispatch_workgroups(
                (self.preset.width * self.preset.height).div_ceil(64) as u32,
                1,
                1,
            );
        }
        let next = from + 1;
        self.tags[next % CACHE_FRAMES] = Some(next);
        if next > self.latest {
            self.latest = next;
            if next.is_multiple_of(STRIDE) {
                let checkpoint = self.buffer("Permanent checkpoint");
                encoder.copy_buffer_to_buffer(
                    &self.buffers[next % CACHE_FRAMES],
                    0,
                    &checkpoint,
                    0,
                    self.bytes(),
                );
                self.checkpoints.push(checkpoint);
            }
        }
    }
    fn ensure(&mut self, encoder: &mut wgpu::CommandEncoder, index: usize) {
        if self.tags[index % CACHE_FRAMES] == Some(index) {
            return;
        }
        let start = index / STRIDE * STRIDE;
        if self.tags[start % CACHE_FRAMES] != Some(start) {
            encoder.copy_buffer_to_buffer(
                &self.checkpoints[start / STRIDE],
                0,
                &self.buffers[start % CACHE_FRAMES],
                0,
                self.bytes(),
            );
            self.tags[start % CACHE_FRAMES] = Some(start);
        }
        for i in start..index {
            if self.tags[(i + 1) % CACHE_FRAMES] != Some(i + 1) {
                self.step(encoder, i);
            }
        }
    }
    fn prefetch(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.index < STRIDE {
            return;
        }
        let start = self.index / STRIDE * STRIDE - STRIDE;
        self.ensure(encoder, start);
        let mut budget = 2;
        for i in start..start + STRIDE - 1 {
            if self.tags[(i + 1) % CACHE_FRAMES] != Some(i + 1) {
                self.step(encoder, i);
                budget -= 1;
                if budget == 0 {
                    break;
                }
            }
        }
    }
    pub fn advance(&mut self, delta: i32, draw: bool) -> Result<(), JsValue> {
        self.check()?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for _ in 0..delta.unsigned_abs() {
            let next = if delta < 0 {
                self.index.saturating_sub(1)
            } else {
                self.index + 1
            };
            if next > self.latest {
                self.ensure(&mut encoder, self.index);
                self.step(&mut encoder, self.index);
            } else {
                self.ensure(&mut encoder, next);
            }
            self.index = next;
            if delta < 0 {
                self.prefetch(&mut encoder);
            }
        }
        if draw {
            self.draw(encoder, self.index % CACHE_FRAMES)
        } else {
            self.queue.submit([encoder.finish()]);
            Ok(())
        }
    }
    pub fn upload_draw(&mut self, state: &[u32]) -> Result<(), JsValue> {
        self.check()?;
        self.queue
            .write_buffer(&self.buffers[0], 0, bytemuck::cast_slice(state));
        self.draw(self.device.create_command_encoder(&Default::default()), 0)
    }
    fn draw(&self, mut encoder: wgpu::CommandEncoder, slot: usize) -> Result<(), JsValue> {
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(output)
            | wgpu::CurrentSurfaceTexture::Suboptimal(output) => output,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                self.queue.submit([encoder.finish()]);
                return Ok(());
            }
            _ => {
                self.queue.submit([encoder.finish()]);
                return Err(JsValue::from_str(
                    "WebGPU surface lost; reload to restart the viewer",
                ));
            }
        };
        let view = output.texture.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Display"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.renderer);
            pass.set_bind_group(0, &self.render_groups[slot], &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        self.queue.present(output);
        Ok(())
    }
    fn check(&self) -> Result<(), JsValue> {
        if let Some(message) = &*self.failure.lock().unwrap() {
            Err(JsValue::from_str(message))
        } else {
            Ok(())
        }
    }
    pub async fn sync(&self) -> Result<(), JsValue> {
        self.check()?;
        let (tx, rx) = futures_channel::oneshot::channel();
        self.queue.on_submitted_work_done(move || {
            let _ = tx.send(());
        });
        rx.await.map_err(err)
    }
    pub async fn state(&self) -> Result<Vec<u32>, JsValue> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Explicit readback"),
            size: self.bytes(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.buffers[self.index % CACHE_FRAMES],
            0,
            &staging,
            0,
            self.bytes(),
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = futures_channel::oneshot::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        rx.await.map_err(err)?.map_err(err)?;
        let result =
            bytemuck::cast_slice::<u8, u32>(&staging.slice(..).get_mapped_range().map_err(err)?)
                .to_vec();
        staging.unmap();
        Ok(result)
    }
    pub fn memory_bytes(&self) -> usize {
        (self.checkpoints.len() + CACHE_FRAMES) * self.bytes() as usize
    }
}
fn err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}
