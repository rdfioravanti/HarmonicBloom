use bytemuck::{Pod, Zeroable};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use wgpu::util::DeviceExt;

const FALLBACK_SHADER: &str = include_str!("shader.wgsl");
const MAX_RIBBONS: u32 = 8;
const POINTS_PER_RIBBON: u32 = 160;
const SAMPLE_COUNT: u32 = MAX_RIBBONS * POINTS_PER_RIBBON;
const SEGMENT_INSTANCES: u32 = MAX_RIBBONS * (POINTS_PER_RIBBON - 1);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    time: f32,
    width: f32,
    height: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    intensity: f32,
    melodic: f32,
    energy: f32,
    tempo: f32,
    beat_pulse: f32,
    balance: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RibbonSample {
    x: f32,
    y: f32,
    half_w: f32,
    alpha: f32,
    r: f32,
    g: f32,
    b: f32,
    _pad: f32,
}

struct MotionState {
    phase_time: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    energy: f32,
    intensity: f32,
    melodic: f32,
    prev_flux_energy: f32,
    beat_pulse: f32,
    estimated_tempo: f32,
    last_beat_time: f32,
    beat_intervals: [f32; 4],
    beat_idx: usize,
    balance: f32,
    last_wall_time: f32,
}

struct Pipelines {
    compute: wgpu::ComputePipeline,
    feedback: wgpu::RenderPipeline,
    ribbon: wgpu::RenderPipeline,
    present: wgpu::RenderPipeline,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    shader_path: PathBuf,
    last_modified: Option<SystemTime>,
    pipelines: Pipelines,
    group0_layout: wgpu::BindGroupLayout,
    group1_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    _trail_textures: [wgpu::Texture; 2],
    trail_views: [wgpu::TextureView; 2],
    samples_write_buffer: wgpu::Buffer,
    _samples_read_buffer: wgpu::Buffer,
    sample_byte_size: u64,
    group0_bind_groups: [wgpu::BindGroup; 2],
    group1_bind_group: wgpu::BindGroup,
    ping_pong: usize,
    uniform_buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    motion: MotionState,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: wgpu::Surface<'static>,
        adapter: &wgpu::Adapter,
        size: winit::dpi::PhysicalSize<u32>,
    ) -> Self {
        let caps = surface.get_capabilities(adapter);
        let format = caps.formats[0];
        let width = size.width.max(1);
        let height = size.height.max(1);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(device, &config);

        let shader_path = PathBuf::from("src/shader.wgsl");
        let (source, modified) = load_shader_source(&shader_path);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("single_shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                time: 0.0,
                width: width as f32,
                height: height as f32,
                bass: 0.0,
                mid: 0.0,
                treble: 0.0,
                intensity: 0.0,
                melodic: 0.0,
                energy: 0.0,
                tempo: 0.85,
                beat_pulse: 0.0,
                balance: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sample_byte_size = (SAMPLE_COUNT as usize * std::mem::size_of::<RibbonSample>()) as u64;

        let samples_write_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ribbon_samples_write"),
            size: sample_byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let samples_read_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ribbon_samples_read"),
            size: sample_byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("trail_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("group0_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("group1_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout"),
            bind_group_layouts: &[&group0_layout, &group1_layout],
            push_constant_ranges: &[],
        });

        let pipelines = build_pipelines(device, &pipeline_layout, &shader, format);

        let (trail_textures, trail_views, group0_bind_groups, group1_bind_group) =
            create_trail_resources(
                device,
                &group0_layout,
                &group1_layout,
                &uniform_buffer,
                &sampler,
                &samples_write_buffer,
                &samples_read_buffer,
                format,
                width,
                height,
            );

        Self {
            surface,
            device: device.clone(),
            queue: queue.clone(),
            config,
            shader_path,
            last_modified: modified,
            pipelines,
            group0_layout,
            group1_layout,
            pipeline_layout,
            sampler,
            _trail_textures: trail_textures,
            trail_views,
            samples_write_buffer,
            _samples_read_buffer: samples_read_buffer,
            sample_byte_size,
            group0_bind_groups,
            group1_bind_group,
            ping_pong: 0,
            uniform_buffer,
            width,
            height,
            motion: MotionState {
                phase_time: 0.0,
                bass: 0.0,
                mid: 0.0,
                treble: 0.0,
                energy: 0.0,
                intensity: 0.0,
                melodic: 0.0,
                prev_flux_energy: 0.0,
                beat_pulse: 0.0,
                estimated_tempo: 0.85,
                last_beat_time: 0.0,
                beat_intervals: [0.55; 4],
                beat_idx: 0,
                balance: 0.0,
                last_wall_time: 0.0,
            },
        }
    }

    fn reload_shader_if_changed(&mut self) {
        let Ok(meta) = fs::metadata(&self.shader_path) else {
            return;
        };
        let Ok(mod_time) = meta.modified() else {
            return;
        };
        if Some(mod_time) == self.last_modified {
            return;
        }
        self.last_modified = Some(mod_time);

        let Ok(source) = fs::read_to_string(&self.shader_path) else {
            return;
        };

        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hot_reloaded_shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let next = build_pipelines(&self.device, &self.pipeline_layout, &module, self.config.format);

        if let Some(err) = pollster::block_on(self.device.pop_error_scope()) {
            eprintln!("Shader hot-reload error (keeping previous shader): {:?}", err);
        } else {
            self.pipelines = next;
            println!("Reloaded {}", self.shader_path.display());
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.width = width;
        self.height = height;
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);

        let (trail_textures, trail_views, group0_bind_groups, group1_bind_group) =
            create_trail_resources(
                &self.device,
                &self.group0_layout,
                &self.group1_layout,
                &self.uniform_buffer,
                &self.sampler,
                &self.samples_write_buffer,
                &self._samples_read_buffer,
                self.config.format,
                width,
                height,
            );
        self._trail_textures = trail_textures;
        self.trail_views = trail_views;
        self.group0_bind_groups = group0_bind_groups;
        self.group1_bind_group = group1_bind_group;
    }

    pub fn render(&mut self, spectrum: &[f32], wall_time: f32) {
        self.reload_shader_if_changed();

        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(e) => {
                eprintln!("Surface error: {:?}", e);
                return;
            }
        };

        let surface_view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let dt = if self.motion.last_wall_time == 0.0 {
            1.0 / 60.0
        } else {
            (wall_time - self.motion.last_wall_time).clamp(0.0, 0.1)
        };
        self.motion.last_wall_time = wall_time;

        let (raw_bass, raw_mid, raw_treble) = extract_bands(spectrum);
        let raw_energy = ((raw_bass * 0.42 + raw_mid * 0.35 + raw_treble * 0.23) - 0.004)
            .max(0.0)
            / 0.996;
        let active_energy = (raw_energy * 1.35).clamp(0.0, 1.5);

        let flux_now = raw_bass * 0.7 + raw_mid * 0.3;
        let rise = (flux_now - self.motion.prev_flux_energy).max(0.0);
        self.motion.prev_flux_energy = flux_now;

        if rise > 0.045 && active_energy > 0.08 && (wall_time - self.motion.last_beat_time) > 0.22 {
            let interval = (wall_time - self.motion.last_beat_time).clamp(0.24, 1.5);
            self.motion.last_beat_time = wall_time;
            let idx = self.motion.beat_idx % self.motion.beat_intervals.len();
            self.motion.beat_intervals[idx] = interval;
            self.motion.beat_idx += 1;

            let avg_interval =
                self.motion.beat_intervals.iter().sum::<f32>() / self.motion.beat_intervals.len() as f32;
            let target_tempo = (0.55 / avg_interval).clamp(0.45, 1.75);
            self.motion.estimated_tempo =
                smooth_toward(self.motion.estimated_tempo, target_tempo, 0.35, 0.25);
            self.motion.beat_pulse = 1.0;
        } else {
            self.motion.beat_pulse = (self.motion.beat_pulse - dt * 2.8).max(0.0);
        }

        let denom_bt = (raw_bass + raw_treble).max(0.0001);
        let target_balance = ((raw_treble - raw_bass) / denom_bt).clamp(-1.0, 1.0)
            * active_energy.min(1.0);
        self.motion.balance = smooth_toward(self.motion.balance, target_balance, 0.14, 0.08);

        self.motion.energy = smooth_toward(self.motion.energy, active_energy, 0.09, 0.045);
        self.motion.bass =
            smooth_toward(self.motion.bass, raw_bass * active_energy.min(1.0), 0.11, 0.05);
        self.motion.mid =
            smooth_toward(self.motion.mid, raw_mid * active_energy.min(1.0), 0.09, 0.045);
        self.motion.treble = smooth_toward(
            self.motion.treble,
            raw_treble * active_energy.min(1.0),
            0.12,
            0.055,
        );

        let target_intensity = ((self.motion.bass * 0.55
            + self.motion.mid * 0.35
            + self.motion.treble * 0.50)
            * 1.35)
            .clamp(0.0, 1.5);
        let total_band = (self.motion.bass + self.motion.mid + self.motion.treble).max(0.0001);
        let mid_share = self.motion.mid / total_band;
        let target_melodic = (mid_share
            * (1.0 - target_intensity * 0.45).max(0.0)
            * self.motion.energy.min(1.0)
            * 1.35)
            .clamp(0.0, 1.0);

        self.motion.intensity =
            smooth_toward(self.motion.intensity, target_intensity, 0.075, 0.035);
        self.motion.melodic = smooth_toward(self.motion.melodic, target_melodic, 0.07, 0.035);

        let speed_mult = if self.motion.energy > 0.004 {
            (0.10 + 0.45 * self.motion.intensity + 0.05 * self.motion.melodic)
                * (0.65 + 0.45 * self.motion.estimated_tempo)
        } else {
            0.03
        };
        self.motion.phase_time += dt * speed_mult;

        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&Uniforms {
                time: self.motion.phase_time,
                width: self.width as f32,
                height: self.height as f32,
                bass: self.motion.bass,
                mid: self.motion.mid,
                treble: self.motion.treble,
                intensity: self.motion.intensity,
                melodic: self.motion.melodic,
                energy: self.motion.energy,
                tempo: self.motion.estimated_tempo,
                beat_pulse: self.motion.beat_pulse,
                balance: self.motion.balance,
            }),
        );

        let write_idx = self.ping_pong;
        let read_bg0 = &self.group0_bind_groups[self.ping_pong];
        let write_view = &self.trail_views[write_idx];
        let workgroups = SAMPLE_COUNT.div_ceil(64);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ribbon_compute"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.compute);
            cpass.set_bind_group(0, read_bg0, &[]);
            cpass.set_bind_group(1, &self.group1_bind_group, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.samples_write_buffer,
            0,
            &self._samples_read_buffer,
            0,
            self.sample_byte_size,
        );

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("trail_and_ribbon_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: write_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.pipelines.feedback);
            rpass.set_bind_group(0, read_bg0, &[]);
            rpass.set_bind_group(1, &self.group1_bind_group, &[]);
            rpass.draw(0..3, 0..1);

            rpass.set_pipeline(&self.pipelines.ribbon);
            rpass.set_bind_group(0, read_bg0, &[]);
            rpass.set_bind_group(1, &self.group1_bind_group, &[]);
            rpass.draw(0..6, 0..SEGMENT_INSTANCES);
        }

        {
            let present_bg0 = if write_idx == 0 {
                &self.group0_bind_groups[1]
            } else {
                &self.group0_bind_groups[0]
            };
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.pipelines.present);
            rpass.set_bind_group(0, present_bg0, &[]);
            rpass.set_bind_group(1, &self.group1_bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();

        self.ping_pong = 1 - self.ping_pong;
    }
}

fn load_shader_source(path: &Path) -> (String, Option<SystemTime>) {
    let modified = fs::metadata(path).ok().and_then(|m| m.modified().ok());
    let src = fs::read_to_string(path).unwrap_or_else(|_| FALLBACK_SHADER.to_string());
    (src, modified)
}

fn build_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> Pipelines {
    let compute = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ribbon_compute_pipeline"),
        layout: Some(layout),
        module: shader,
        entry_point: Some("cs_ribbons"),
        compilation_options: Default::default(),
        cache: None,
    });

    let feedback = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("feedback_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_quad"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_feedback"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let ribbon = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ribbon_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_ribbon"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_ribbon"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let present = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("present_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_quad"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_present"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    Pipelines {
        compute,
        feedback,
        ribbon,
        present,
    }
}

fn create_trail_resources(
    device: &wgpu::Device,
    group0_layout: &wgpu::BindGroupLayout,
    group1_layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    samples_write_buffer: &wgpu::Buffer,
    samples_read_buffer: &wgpu::Buffer,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (
    [wgpu::Texture; 2],
    [wgpu::TextureView; 2],
    [wgpu::BindGroup; 2],
    wgpu::BindGroup,
) {
    let make_tex = |label| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };

    let t0 = make_tex("trail_tex_0");
    let t1 = make_tex("trail_tex_1");
    let v0 = t0.create_view(&wgpu::TextureViewDescriptor::default());
    let v1 = t1.create_view(&wgpu::TextureViewDescriptor::default());

    let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("trail_bg_0"),
        layout: group0_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&v1),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: samples_write_buffer.as_entire_binding(),
            },
        ],
    });

    let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("trail_bg_1"),
        layout: group0_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&v0),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: samples_write_buffer.as_entire_binding(),
            },
        ],
    });

    let bg_samples_ro = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("samples_ro_bg"),
        layout: group1_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: samples_read_buffer.as_entire_binding(),
        }],
    });

    ([t0, t1], [v0, v1], [bg0, bg1], bg_samples_ro)
}

fn extract_bands(spectrum: &[f32]) -> (f32, f32, f32) {
    if spectrum.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let len = spectrum.len();

    let band_metric = |start: usize, end: usize, gain: f32| -> f32 {
        let s = start.min(len);
        let e = end.max(s).min(len);
        if e <= s {
            return 0.0;
        }
        let slice = &spectrum[s..e];
        let avg = slice.iter().sum::<f32>() / slice.len() as f32;
        let peak = slice.iter().copied().fold(0.0_f32, f32::max);
        ((avg * 0.45 + peak * 0.55) * gain).clamp(0.0, 1.5)
    };

    let bass = band_metric(1, (len / 12).max(2), 1.15 * 2.4);
    let mid = band_metric(len / 12, (len / 3).max(4), 1.15 * 2.4);
    let treble = band_metric(len / 3, (len * 3 / 4).max(6), 1.15 * 2.4);
    (bass, mid, treble)
}

fn smooth_toward(current: f32, target: f32, attack: f32, release: f32) -> f32 {
    let alpha = if target > current { attack } else { release };
    current + (target - current) * alpha
}