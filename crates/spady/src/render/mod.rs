//! wgpu renderer for independently uploaded terrain columns.
//!
//! Each visible column gets one draw call after conservative frustum culling.
//! A static geometry upload remains available for the screenshot harness.
//! Pipelines, hand depth behaviour and HUD are shared by both paths.
//!
//! # Surface lifetime
//!
//! The window surface is *not* owned for the renderer's whole life. Android
//! destroys the native window when the app is backgrounded, and a surface that
//! outlives it crashes the process on resume. So the surface lives in an
//! [`Option`] that [`Renderer::suspend`] clears and [`Renderer::resume`]
//! refills, while the device, pipeline, and world buffers survive both, making
//! a resume one surface configuration rather than a reload.
//!
//! # Geometry arrives later
//!
//! The renderer is created before the world has finished loading, so it starts
//! with no vertex buffers and draws nothing but the clear colour. When the
//! background loader hands the mesh over, [`Renderer::set_geometry`] uploads it
//! into fresh buffers, and [`Renderer::set_view`] then takes the camera matrix
//! that [`crate::player::Player`] rebuilds every frame.
//!
//! # The first-person hand
//!
//! After the world, a second pass clears the depth buffer and draws the arm from
//! [`crate::hand`] over everything else; the arm writes depth within that pass
//! so its own faces sort. Clearing depth is what keeps the hand in front of a
//! wall the player is touching, and
//! drawing it in its own pass means it shares no transform or projection with
//! the world.
//!
//! # Frame rate
//!
//! The surface presents without waiting for vertical sync, so the frame rate is
//! limited by the device rather than by the display's refresh, and the current
//! rate is drawn in the corner by [`hud`].

pub mod benchmark_ui;
mod gpu_timing;
mod hand;
mod hud;
mod scale;
pub mod terrain_batches;
mod ui;
mod vertex_arena;
use vertex_arena::{VertexAllocation, VertexArena};

use std::collections::HashMap;
use std::error::Error;
use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

use self::hand::HandPass;
use crate::benchmark::{single_line, CpuPhases, DrawStats};
use crate::hand::{HandAssets, HandPose};
use crate::sweep::SweepSettings;
use hud::Hud;

use glam::{Mat4, Vec3};
use spady_world::{mesh::PackedMeshVertex, MeshVertex};
use winit::dpi::PhysicalSize;
use winit::window::Window;

/// Depth buffer format; `Depth32Float` needs no feature request.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Sky colour, also the colour every frame is cleared to.
///
/// A flat dark grey, so the window has something to show while the world is
/// still loading and so an unmapped block is not mistaken for a broken frame.
/// The values are linear, which is a mid grey on an sRGB surface.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.08,
    g: 0.08,
    b: 0.09,
    a: 1.0,
};

/// Axis-aligned box that contains every uploaded vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldBounds {
    /// Minimum corner.
    pub min: Vec3,
    /// Maximum corner.
    pub max: Vec3,
}

impl WorldBounds {
    /// The bounds used when there is no geometry to measure: a point at the
    /// origin, so the camera falls back to a fixed view of empty space.
    pub const EMPTY: Self = Self {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
    };

    /// Bounding box of `vertices`, or [`Self::EMPTY`] if there are none.
    #[must_use]
    pub fn of(vertices: &[MeshVertex]) -> Self {
        let Some(first) = vertices.first() else {
            return Self::EMPTY;
        };
        let mut min = first.position;
        let mut max = first.position;
        for vertex in &vertices[1..] {
            min = min.min(vertex.position);
            max = max.max(vertex.position);
        }
        Self { min, max }
    }

    /// Conservative positive-vertex AABB test against the six wgpu clip
    /// planes. Near is Z >= 0 (not OpenGL's Z >= -W); planes need no normalizing.
    #[must_use]
    pub fn in_frustum(&self, view_projection: Mat4) -> bool {
        let m = view_projection.transpose();
        let rows = [m.x_axis, m.y_axis, m.z_axis, m.w_axis];
        let planes = [
            rows[3] + rows[0],
            rows[3] - rows[0],
            rows[3] + rows[1],
            rows[3] - rows[1],
            rows[2],
            rows[3] - rows[2],
        ];
        planes.iter().all(|p| {
            let v = Vec3::new(
                if p.x >= 0.0 { self.max.x } else { self.min.x },
                if p.y >= 0.0 { self.max.y } else { self.min.y },
                if p.z >= 0.0 { self.max.z } else { self.min.z },
            );
            p.truncate().dot(v) + p.w >= 0.0
        })
    }

    /// Centre of the box.
    #[must_use]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Radius of a sphere centred on [`Self::center`] that contains the box.
    #[must_use]
    pub fn radius(&self) -> f32 {
        ((self.max - self.min) * 0.5).length()
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

impl CameraUniform {
    fn from_view_projection(view_proj: Mat4) -> Self {
        Self {
            view_proj: view_proj.to_cols_array_2d(),
        }
    }
}

/// The window-attached half of the renderer: everything that dies with the
/// native window.
struct SurfaceState {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,
}

/// World geometry living in GPU buffers.
struct Geometry {
    bounds: WorldBounds,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_bytes: u64,
    allocation: Option<VertexAllocation>,
    /// None uses the renderer's shared canonical quad indices.
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    origin_buffer: Option<wgpu::Buffer>,
    batches: Option<Box<ColumnBatches>>,
}

/// Experimental ordering must never change the default path's primitive order.
/// Keep its CPU vertices for future trials, but allocate its extra GPU buffer
/// only between trials and release it when original settings are restored.
struct ColumnBatches {
    ranges: terrain_batches::TerrainBatches,
    vertices: Vec<PackedMeshVertex>,
    buffer: Option<wgpu::Buffer>,
}

impl ColumnBatches {
    fn enable(&mut self, device: &wgpu::Device, enabled: bool) {
        if !enabled {
            self.buffer = None;
        } else if self.buffer.is_none() {
            self.buffer = Some(wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("experimental face-batch vertices"),
                    contents: bytemuck::cast_slice(&self.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                },
            ));
        }
    }
}

/// The colour format used when drawing without a window.
///
/// sRGB because a frame that looks right here should look the same on the
/// phone's sRGB surface.
pub const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A rendered frame as plain RGBA bytes, ready to be written to a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes, row-major, top row first.
    pub pixels: Vec<u8>,
}

/// Colour and depth targets for drawing without a window.
///
/// This is what makes the renderer testable off-device: the same pipeline, HUD
/// and draw code runs, only the place the pixels land differs.
struct Offscreen {
    colour_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    width: u32,
    height: u32,
}

/// Everything a draw needs that depends on the colour format, but not on where
/// the frame is going.
struct FrameTargets {
    pipeline: wgpu::RenderPipeline,
    packed_pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    hud: Hud,
}

/// Everything needed to draw the world into one window surface.
pub struct Renderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    packed_pipeline: wgpu::RenderPipeline,
    /// `None` until the world finishes loading; the frame is then sky only.
    geometry: Option<Geometry>,
    columns: HashMap<(i32, i32), Geometry>,
    vertex_arena: Option<VertexArena>,
    visible_columns: Vec<((i32, i32), f32)>,
    quad_indices: Option<wgpu::Buffer>,
    quad_index_capacity: usize,
    view_projection: Mat4,
    stream_start: Option<Instant>,
    drew_column: bool,
    camera_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    surface: Option<SurfaceState>,
    /// Set when drawing without a window, for tests and screenshots.
    offscreen: Option<Offscreen>,
    /// The arm, drawn in front of everything.
    hand: HandPass,
    /// The crosshair and corner readout, and the rate the readout last showed.
    hud: Hud,
    fps: f32,
    last_draw: DrawStats,
    presented: u64,
    last_cpu: CpuPhases,
    gpu_timing: Option<gpu_timing::GpuTiming>,
    settings: SweepSettings,
    scale_pass: Option<scale::ScalePass>,
    scaled: Option<scale::ScaledFrame>,
    camera_eye: Option<Vec3>,
    surface_epoch: u64,
}

impl Renderer {
    /// Creates the instance, device, pipeline, and camera buffer for `window`,
    /// and configures the surface.
    ///
    /// No geometry is uploaded here: the world is still loading on a background
    /// thread, and arrives later through [`Self::set_geometry`].
    ///
    /// # Errors
    ///
    /// Returns an error if the window cannot provide a surface, no adapter can
    /// present to it, or the device cannot be created.
    pub fn new(window: Arc<Window>, hand_assets: &HandAssets) -> Result<Self, Box<dyn Error>> {
        let size = window.inner_size();
        // Vulkan is the fast path on Snapdragon and Mali, and GLES is the
        // fallback for devices whose Vulkan driver is missing or rejected. Both
        // are requested explicitly so a driver that fails to initialise leaves
        // the other backend to try instead of ending adapter selection.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            // Everything else stays at the instance defaults, including the
            // absent display handle: the surface takes its display from the
            // window it is created for.
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        // Adapter selection needs a surface that can present to this window, but
        // this one only lives until the format is known; the long-lived surface
        // is created in `resume`.
        let probe = instance.create_surface(window.clone())?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&probe),
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        log::info!("GPU: {} ({:?})", info.name, info.backend);

        let format = probe
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("the selected adapter cannot present to this window")?
            .format;
        drop(probe);

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("spady device"),
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            }))?;

        let FrameTargets {
            pipeline,
            packed_pipeline,
            camera_buffer,
            bind_group,
            hud,
        } = create_frame_targets(&device, format);
        let hand = HandPass::new(&device, &queue, format, hand_assets);
        let gpu_timing = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| gpu_timing::GpuTiming::new(&device, &queue));
        let mut renderer = Self {
            vertex_arena: VertexArena::new(&device),
            instance,
            adapter,
            device,
            queue,
            pipeline,
            packed_pipeline,
            geometry: None,
            columns: HashMap::new(),
            visible_columns: Vec::new(),
            quad_indices: None,
            quad_index_capacity: 0,
            view_projection: Mat4::IDENTITY,
            stream_start: None,
            drew_column: false,
            camera_buffer,
            bind_group,
            surface: None,
            offscreen: None,
            hand,
            hud,
            fps: 0.0,
            last_draw: DrawStats::default(),
            presented: 0,
            last_cpu: CpuPhases::default(),
            gpu_timing,
            settings: default_settings(),
            scale_pass: None,
            scaled: None,
            camera_eye: None,
            surface_epoch: 0,
        };
        renderer.resume(&window)?;
        Ok(renderer)
    }

    /// Creates a renderer that draws into an offscreen `width` x `height`
    /// texture instead of a window.
    ///
    /// This is how the game can be looked at without a device, a display or a
    /// GPU: the same pipeline, camera uniforms, HUD and draw code run, and
    /// [`Self::render_to_rgba`] hands back the pixels. Nothing here needs a
    /// window, so it works under a software Vulkan driver such as lavapipe.
    ///
    /// # Errors
    ///
    /// Returns an error if no adapter is available or the device cannot be
    /// created.
    pub fn new_headless(
        width: u32,
        height: u32,
        hand_assets: &HandAssets,
    ) -> Result<Self, Box<dyn Error>> {
        let width = width.max(1);
        let height = height.max(1);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        log::info!("headless GPU: {} ({:?})", info.name, info.backend);

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("spady headless device"),
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            }))?;

        let FrameTargets {
            pipeline,
            packed_pipeline,
            camera_buffer,
            bind_group,
            hud,
        } = create_frame_targets(&device, OFFSCREEN_FORMAT);
        let hand = HandPass::new(&device, &queue, OFFSCREEN_FORMAT, hand_assets);
        let gpu_timing = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| gpu_timing::GpuTiming::new(&device, &queue));

        let colour = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen colour"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OFFSCREEN_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        Ok(Self {
            vertex_arena: VertexArena::new(&device),
            instance,
            adapter,
            device,
            queue,
            pipeline,
            packed_pipeline,
            geometry: None,
            columns: HashMap::new(),
            visible_columns: Vec::new(),
            quad_indices: None,
            quad_index_capacity: 0,
            view_projection: Mat4::IDENTITY,
            stream_start: None,
            drew_column: false,
            camera_buffer,
            bind_group,
            surface: None,
            offscreen: Some(Offscreen {
                colour_view: colour.create_view(&wgpu::TextureViewDescriptor::default()),
                depth_view: depth.create_view(&wgpu::TextureViewDescriptor::default()),
                width,
                height,
            }),
            hand,
            hud,
            fps: 0.0,
            last_draw: DrawStats::default(),
            presented: 0,
            last_cpu: CpuPhases::default(),
            gpu_timing,
            settings: default_settings(),
            scale_pass: None,
            scaled: None,
            camera_eye: None,
            surface_epoch: 0,
        })
    }

    /// Creates (or recreates) the window surface and its depth buffer.
    ///
    /// Called from `resumed`, because Android only hands out a valid native
    /// window then. Any surface from a previous session is dropped first.
    ///
    /// # Errors
    ///
    /// Returns an error if the window cannot provide a surface or the adapter
    /// cannot present to it. The renderer stays usable; [`Self::is_ready`] then
    /// reports `false` and draws are skipped.
    pub fn resume(&mut self, window: &Arc<Window>) -> Result<(), String> {
        // Release the old native-window swapchain BEFORE creating another.
        self.surface = None;
        self.scaled = None;
        // `wgpu::Instance` and `wgpu::Adapter` are cheap handles; cloning them
        // keeps the borrow checker out of reconfiguring `self.surface`.
        let instance = self.instance.clone();
        let adapter = self.adapter.clone();

        let surface = instance
            .create_surface(window.clone())
            .map_err(|error| format!("failed to create a surface: {error}"))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| "the selected adapter cannot present to this window".to_string())?;
        // Uncapped: `AutoNoVsync` uses immediate or mailbox presentation when
        // the driver has it, so the frame rate is not pinned to the display's
        // refresh. wgpu falls back to fifo when neither is available.
        config.present_mode = self.settings.present_mode;
        config.desired_maximum_frame_latency = self.settings.max_frame_latency;
        log::info!("present_mode = {:?}", config.present_mode);
        surface.configure(&self.device, &config);
        let depth_view = create_depth_view(&self.device, &config);

        self.surface = Some(SurfaceState {
            surface,
            config,
            depth_view,
        });
        self.surface_epoch = self.surface_epoch.wrapping_add(1);
        self.rebuild_scaled();
        Ok(())
    }

    /// Equal presentation-resource reset before EVERY sweep trial and restore.
    ///
    /// Wait only between trials, never in a measured frame. Release the old
    /// surface/swapchain, scaled targets/pipeline and query ring, not merely
    /// reconfigure an existing swapchain. Instance, device, world and external
    /// compositor/power state remain: this is not a fresh process/clock reset.
    pub fn reset_benchmark_surface(
        &mut self,
        window: &Arc<Window>,
        settings: SweepSettings,
    ) -> Result<(), String> {
        self.validate_sweep_settings(settings)?;
        if window.inner_size().width == 0 || window.inner_size().height == 0 {
            return Err("surface_reset_zero_size".into());
        }
        self.surface = None;
        self.scaled = None;
        self.scale_pass = None;
        self.gpu_timing = None;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("surface_reset_drain: {e}"))?;
        self.settings = settings;
        self.resume(window)?;
        self.gpu_timing = self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| gpu_timing::GpuTiming::new(&self.device, &self.queue));
        for geometry in self.columns.values_mut() {
            if let Some(batches) = &mut geometry.batches {
                batches.enable(&self.device, settings.terrain_batches);
            }
        }
        log::info!(
            "Benchmark surface reset epoch {}: {:?}",
            self.surface_epoch,
            settings
        );
        Ok(())
    }

    /// Drops the window surface and its depth buffer.
    ///
    /// Called from `suspended`: on Android the native window is about to be
    /// destroyed, and a surface holding it would crash the next resume.
    pub fn suspend(&mut self) {
        self.surface = None;
        self.scaled = None;
    }

    /// Whether a configured surface exists, i.e. whether [`Self::render`] would
    /// draw anything.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.surface.is_some()
    }

    /// Reconfigures the surface and depth buffer after a window resize.
    /// `size` is the window's physical size, cutout and all: the surface must
    /// cover every pixel the display gives us, not an inset safe area.
    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if let Some(state) = self.surface.as_mut() {
            if state.config.width == size.width && state.config.height == size.height {
                return;
            }
            state.config.width = size.width;
            state.config.height = size.height;
            state.surface.configure(&self.device, &state.config);
            state.depth_view = create_depth_view(&self.device, &state.config);
        }
        self.rebuild_scaled();
    }

    pub fn sweep_settings(&self) -> SweepSettings {
        self.settings
    }

    /// Changes are temporary, between trials, never persisted as defaults.
    /// Unsupported explicit present modes are rejected rather than substituted.
    pub fn apply_sweep_settings(&mut self, settings: SweepSettings) -> Result<(), String> {
        self.validate_sweep_settings(settings)?;
        if let Some(state) = &mut self.surface {
            // Offscreen scale, batching and a CPU cap do not change swapchain
            // parameters. Avoid needless driver/compositor transitions.
            if swapchain_settings_changed(
                state.config.present_mode,
                state.config.desired_maximum_frame_latency,
                settings,
            ) {
                state.config.present_mode = settings.present_mode;
                state.config.desired_maximum_frame_latency = settings.max_frame_latency;
                state.surface.configure(&self.device, &state.config);
            }
        }
        self.settings = settings;
        for geometry in self.columns.values_mut() {
            if let Some(batches) = &mut geometry.batches {
                batches.enable(&self.device, settings.terrain_batches);
            }
        }
        self.rebuild_scaled();
        Ok(())
    }

    fn validate_sweep_settings(&self, settings: SweepSettings) -> Result<(), String> {
        // Reduced-resolution trials use the surface's upscale/native HUD path.
        // Refuse them headless instead of silently omitting that work.
        if self.surface.is_none() && settings.scale_percent != 100 {
            return Err("render_scale_requires_surface".into());
        }
        if !(1..=100).contains(&settings.scale_percent)
            || !(1..=3).contains(&settings.max_frame_latency)
        {
            return Err("invalid_sweep_settings".into());
        }
        if let Some(state) = &self.surface {
            let modes = state.surface.get_capabilities(&self.adapter).present_modes;
            if !matches!(
                settings.present_mode,
                wgpu::PresentMode::AutoVsync | wgpu::PresentMode::AutoNoVsync
            ) && !modes.contains(&settings.present_mode)
            {
                return Err("present_mode_unsupported".into());
            }
        }
        Ok(())
    }

    fn rebuild_scaled(&mut self) {
        if self.settings.scale_percent == 100 {
            self.scaled = None;
            return;
        }
        let (w, h, format) = if let Some(s) = &self.surface {
            (s.config.width, s.config.height, s.config.format)
        } else if let Some(o) = &self.offscreen {
            (o.width, o.height, OFFSCREEN_FORMAT)
        } else {
            return;
        };
        let (w, h) = scale::scaled_dimensions(w, h, self.settings.scale_percent);
        if self
            .scaled
            .as_ref()
            .is_some_and(|s| s.width == w && s.height == h)
        {
            return;
        }
        let pass = self
            .scale_pass
            .get_or_insert_with(|| scale::ScalePass::new(&self.device, format));
        self.scaled = Some(scale::ScaledFrame::new(&self.device, pass, w, h, format));
    }

    pub fn set_camera_eye(&mut self, eye: Vec3) {
        self.camera_eye = Some(eye);
    }

    /// Uploads `vertices` and `indices`, replacing any previous geometry.
    ///
    /// Called once, when the background loader hands the meshed world over.
    /// `create_buffer_init` rejects empty contents, so a world with no geometry
    /// gets one padding element and a draw range of zero.
    pub fn set_geometry(&mut self, vertices: &[MeshVertex], indices: &[u32]) {
        let vertex_bytes: &[u8] = if vertices.is_empty() {
            &[0_u8; 32]
        } else {
            bytemuck::cast_slice(vertices)
        };
        let index_bytes: &[u8] = if indices.is_empty() {
            &[0_u8; 4]
        } else {
            bytemuck::cast_slice(indices)
        };
        let vertex_buffer = wgpu::util::DeviceExt::create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world vertices"),
                contents: vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            },
        );
        let index_buffer = wgpu::util::DeviceExt::create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world indices"),
                contents: index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            },
        );
        log::debug!(
            "Uploaded {} vertices and {} indices to the GPU",
            vertices.len(),
            indices.len()
        );
        self.geometry = Some(Geometry {
            bounds: WorldBounds::of(vertices),
            vertex_bytes: vertex_buffer.size(),
            vertex_buffer: Some(vertex_buffer),
            allocation: None,
            index_buffer: Some(index_buffer),
            index_count: indices.len() as u32,
            origin_buffer: None,
            batches: None,
        });
    }

    /// Uploads one independently disposable column. Empty columns consume no
    /// GPU buffers but remain marked resident by the streamer/collision map.
    pub fn set_column(&mut self, column: (i32, i32), vertices: &[MeshVertex], indices: &[u32]) {
        // Uploads run before frame encoding; every previous use is submitted.
        // Release the old token first so remeshing can reuse its bounded space.
        self.remove_column(column);
        if indices.is_empty() {
            return;
        }
        let packed: Option<Vec<_>> = vertices
            .iter()
            .map(|&v| PackedMeshVertex::pack(v, column))
            .collect();
        let Some(mut packed) = packed else {
            // Public tool callers may supply non-integer or non-column geometry.
            // Keep that supported, never silently truncate a coordinate.
            let static_geometry = self.geometry.take();
            self.set_geometry(vertices, indices);
            let geometry = self.geometry.take().unwrap();
            self.geometry = static_geometry;
            self.columns.insert(column, geometry);
            return;
        };
        // Both face windings become the same index sequence by swapping two
        // uploaded vertices, not by changing triangles or the mesh's public API.
        // A tool's arbitrary triangle mesh retains its private index buffer.
        let shared = canonical_quad_vertices(&mut packed, indices);
        let batches = if shared {
            let mut sorted = packed.clone();
            terrain_batches::TerrainBatches::build(&mut sorted, column).map(|ranges| {
                let mut batches = ColumnBatches {
                    ranges,
                    vertices: sorted,
                    buffer: None,
                };
                batches.enable(&self.device, self.settings.terrain_batches);
                Box::new(batches)
            })
        } else {
            None
        };
        if shared && indices.len() > self.quad_index_capacity {
            let quads = (indices.len() / 6).next_power_of_two();
            let data = quad_indices(quads);
            self.quad_indices = Some(wgpu::util::DeviceExt::create_buffer_init(
                &self.device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("shared quad indices"),
                    contents: bytemuck::cast_slice(&data),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ));
            self.quad_index_capacity = data.len();
        }
        let buffer = |label, bytes: &[u8]| {
            wgpu::util::DeviceExt::create_buffer_init(
                &self.device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::VERTEX,
                },
            )
        };
        let origin = [column.0 as f32 * 16.0, 0.0, column.1 as f32 * 16.0];
        let allocation = self
            .vertex_arena
            .as_mut()
            .and_then(|a| a.allocate(&self.device, &self.queue, &packed, origin));
        let geometry = Geometry {
            bounds: WorldBounds::of(vertices),
            batches,
            vertex_bytes: (packed.len() * size_of::<PackedMeshVertex>()) as u64,
            allocation,
            vertex_buffer: allocation
                .is_none()
                .then(|| buffer("packed column vertices", bytemuck::cast_slice(&packed))),
            origin_buffer: allocation
                .is_none()
                .then(|| buffer("column origin", bytemuck::cast_slice(&origin))),
            index_buffer: (!shared).then(|| {
                wgpu::util::DeviceExt::create_buffer_init(
                    &self.device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("column indices"),
                        contents: bytemuck::cast_slice(indices),
                        usage: wgpu::BufferUsages::INDEX,
                    },
                )
            }),
            index_count: indices.len() as u32,
        };
        self.columns.insert(column, geometry);
    }

    /// Returns pooled storage (or drops private buffers) when a column leaves
    /// the hysteresis radius. Previous frame commands are already submitted.
    pub fn remove_column(&mut self, column: (i32, i32)) {
        if let Some(g) = self.columns.remove(&column) {
            if let (Some(arena), Some(allocation)) = (&mut self.vertex_arena, g.allocation) {
                let freed = arena.free(allocation);
                debug_assert!(freed);
            }
        }
    }

    /// Measures first presented terrain from the start of database opening.
    pub fn measure_stream_start(&mut self, started: Instant) {
        self.stream_start = Some(started);
    }

    /// Records the rate the corner readout should show.
    ///
    /// The app measures it, because only the app knows when a frame began; the
    /// renderer just draws whatever number it was last given.
    pub fn set_fps(&mut self, fps: f32) {
        self.fps = fps;
    }

    /// The same panel is used on-device and by the offscreen proof harness.
    pub fn set_benchmark_overlay(&mut self, overlay: benchmark_ui::Overlay) {
        self.hud.panel.overlay = overlay;
    }
    /// Uploads the game UI's sprite atlas; call again to switch packs.
    pub fn set_ui_atlas(&mut self, image: &crate::ui::sprites::Image) {
        self.hud.ui.set_atlas(&self.device, &self.queue, image);
    }

    /// Replaces the game UI's triangles. Only call when they changed: the
    /// upload is skipped on every other frame. The game UI brings its own
    /// crosshair, so the plain one is dropped from then on.
    pub fn set_ui(&mut self, mesh: &crate::ui::UiMesh) {
        self.hud.crosshair = false;
        self.hud.ui.set_vertices(&self.device, &self.queue, mesh);
    }

    /// Puts a block in the first-person hand, or empties it.
    pub fn set_held_block(&mut self, id: Option<u16>) {
        self.hand.set_held(id);
    }

    pub fn set_benchmark_scale_factor(&mut self, scale: f32) {
        self.hud.panel.scale = scale;
    }

    /// Number of queue presents, not redraw requests or physical display flips.
    pub fn presented_frames(&self) -> u64 {
        self.presented
    }

    pub fn last_draw_stats(&self) -> DrawStats {
        self.last_draw
    }

    /// Snapshot actual surface/adapter state at the end of warmup. Requested
    /// Auto modes are resolved by wgpu, so list the supported modes too rather
    /// than pretending the request is the actual physical display cadence.
    pub fn benchmark_metadata(&self) -> String {
        let info = self.adapter.get_info();
        let (width, height, present, modes, resolved, latency) = if let Some(s) = &self.surface {
            let supported = s.surface.get_capabilities(&self.adapter).present_modes;
            let resolved = resolve_present_mode(s.config.present_mode, &supported);
            (
                s.config.width,
                s.config.height,
                format!("{:?}", s.config.present_mode),
                format!("{supported:?}"),
                format!("{resolved:?}"),
                s.config.desired_maximum_frame_latency,
            )
        } else {
            let o = self.offscreen.as_ref().unwrap();
            (
                o.width,
                o.height,
                "offscreen-no-present".into(),
                "none".into(),
                "none".into(),
                0,
            )
        };
        let resident_bytes: u64 = self.columns.values().map(|g| g.vertex_bytes).sum();
        let resident_triangles: u64 = self
            .columns
            .values()
            .map(|g| u64::from(g.index_count) / 3)
            .sum();
        let settings = self.settings;
        let (internal_w, internal_h) = self
            .scaled
            .as_ref()
            .map_or((width, height), |s| (s.width, s.height));
        format!(
            "gpu_adapter={}\ngpu_backend={:?}\ngpu_device_type={:?}\n\
             gpu_vendor_device={:04x}:{:04x}\ngpu_driver={}\ngpu_driver_info={}\n\
             resolution_px={}x{}\nrender_distance_columns={}\npresent_mode_requested={}\n\
             present_modes_supported={}\npresent_mode_resolved={}\nmax_frame_latency_requested={}\n\
             resident_nonempty_columns={}\nresident_vertex_bytes={}\nresident_triangles={}\n\
             render_scale_percent={}\ninternal_resolution_px={}x{}\nfps_cap={:?}\nterrain_face_batches={}\n\
             resident_batch_cpu_vertex_bytes={}\nresident_batch_gpu_vertex_bytes={}\n\
             surface_epoch={}\nswapchain_image_count=unavailable_safe_wgpu_api\n\
             terrain_arena_vertex_capacity_bytes={}\nterrain_arena_vertex_limit_bytes={}\n\
             terrain_arena_origin_capacity={}\nterrain_arena_origin_limit={}\n\
             terrain_early_z=opaque no-discard replace-blend depth-write Less MSAA1\n",
            single_line(&info.name),
            info.backend,
            info.device_type,
            info.vendor,
            info.device,
            single_line(&info.driver),
            single_line(&info.driver_info),
            width,
            height,
            crate::streaming::render_distance(),
            present,
            modes,
            resolved,
            latency,
            self.columns.len(),
            resident_bytes,
            resident_triangles,
            settings.scale_percent, internal_w, internal_h, settings.fps_cap, settings.terrain_batches,
            self.columns.values().filter_map(|g|g.batches.as_ref()).map(|b|b.vertices.len()*8).sum::<usize>(),
            self.columns.values().filter_map(|g|g.batches.as_ref()).filter_map(|b|b.buffer.as_ref()).map(|b|b.size()).sum::<u64>(),
            self.surface_epoch,
            self.vertex_arena.as_ref().map_or(0,VertexArena::vertex_capacity_bytes),
            self.vertex_arena.as_ref().map_or(0,VertexArena::max_vertex_capacity_bytes),
            self.vertex_arena.as_ref().map_or(0,VertexArena::origin_capacity_slots),
            self.vertex_arena.as_ref().map_or(0,VertexArena::max_origin_capacity_slots),
        )
    }

    /// Uploads the arm's projection and pose for the frame about to be drawn.
    ///
    /// `projection` is [`crate::hand::hand_projection`], not the world camera's
    /// matrix: the hand is already in camera space and has its own field of view
    /// and near plane. `motion` is the walk bob.
    pub fn set_hand(&mut self, projection: Mat4, pose: HandPose, motion: Mat4) {
        self.hand.set(&self.queue, projection, pose, motion);
    }

    /// Uploads the view-projection matrix for the frame about to be drawn.
    ///
    /// The app calls this every frame, because the player moves and turns
    /// continuously rather than per input event.
    pub fn set_view(&mut self, view_proj: Mat4) {
        self.view_projection = view_proj;
        self.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&CameraUniform::from_view_projection(view_proj)),
        );
    }

    /// Draws one frame, or does nothing when the surface is suspended.
    ///
    /// # Errors
    ///
    /// Returns an error only when the surface reports a validation failure. The
    /// recoverable acquisition states (a stale surface, a timeout, or an
    /// occluded window) reconfigure as needed and report success so the loop can
    /// simply try the next frame.
    pub fn render(&mut self) -> Result<(), String> {
        self.last_cpu = CpuPhases::default();
        let readback_start = Instant::now();
        if let Some(gpu) = &mut self.gpu_timing {
            gpu.poll(&self.device);
        }
        self.last_cpu.gpu_readback = readback_start.elapsed().as_secs_f64() * 1000.0;
        let acquire_start = Instant::now();
        let Some(state) = self.surface.as_mut() else {
            return Ok(());
        };

        let frame = match state.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                state.surface.configure(&self.device, &state.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err("surface validation error".to_string());
            }
        };
        let colour = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // Cloned so the surface borrow ends before `draw`, which needs all of
        // `self`; views are refcounted handles.
        let depth = state.depth_view.clone();
        self.last_cpu.surface_acquire = acquire_start.elapsed().as_secs_f64() * 1000.0;

        let scaled = self.scaled.is_some();
        if let Some(gpu) = &mut self.gpu_timing {
            gpu.begin_frame(scaled);
        }
        let encode_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        let (draw_colour, draw_depth) = self.scaled.as_ref().map_or_else(
            || (colour.clone(), depth.clone()),
            |s| (s.colour_view.clone(), s.depth_view.clone()),
        );
        self.draw(&mut encoder, &draw_colour, &draw_depth);
        if let (Some(pass), Some(target)) = (&self.scale_pass, &self.scaled) {
            let mut output = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sweep upscale pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &colour,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.gpu_timing.as_ref().and_then(|g| g.writes(2)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.draw(&mut output, target);
        }
        if scaled {
            self.draw_hud(&mut encoder, &colour);
        }
        if let Some(gpu) = &self.gpu_timing {
            gpu.resolve(&mut encoder);
        }
        let finish_start = Instant::now();
        let commands = encoder.finish();
        self.last_cpu.encode_finish = finish_start.elapsed().as_secs_f64() * 1000.0;
        self.last_cpu.encode = encode_start.elapsed().as_secs_f64() * 1000.0;
        let submit_start = Instant::now();
        self.queue.submit(Some(commands));
        // wgpu 30 presents through the queue rather than `SurfaceTexture`.
        self.queue.present(frame);
        self.last_cpu.submit_present = submit_start.elapsed().as_secs_f64() * 1000.0;
        let readback_start = Instant::now();
        if let Some(gpu) = &mut self.gpu_timing {
            gpu.submitted();
        }
        self.last_cpu.gpu_readback += readback_start.elapsed().as_secs_f64() * 1000.0;
        self.presented = self.presented.wrapping_add(1);
        if self.drew_column {
            if let Some(started) = self.stream_start.take() {
                log::info!("First visible column submitted/presented after {:.3} ms (display latency excluded)", started.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Ok(())
    }

    pub fn last_cpu_phases(&self) -> CpuPhases {
        self.last_cpu
    }

    /// Enabled only for benchmark intervals, never ordinary gameplay.
    pub fn start_gpu_timing(&mut self) {
        if let Some(gpu) = &mut self.gpu_timing {
            gpu.start();
        }
    }

    /// Retire completed maps without waiting. App may keep drawing a results
    /// placeholder briefly after measurement; timeout is explicit in report.
    pub fn stop_gpu_timing(&mut self) -> bool {
        self.gpu_timing.as_mut().is_none_or(|gpu| {
            gpu.stop();
            gpu.poll(&self.device);
            gpu.pending() == 0
        })
    }

    pub fn gpu_timing_report(&self) -> String {
        self.gpu_timing
            .as_ref()
            .map_or_else(gpu_timing::unavailable, |g| g.report())
    }

    /// CPU-only encode/submit timing using the shipping draw path, without
    /// readback. GPU completion is waited for AFTER the measured phases, so
    /// successive samples cannot build up an unbounded software-driver queue.
    /// No surface/present exists here; those fields stay zero, not estimates.
    pub fn measure_headless_frame(&mut self) -> Result<CpuPhases, String> {
        self.last_cpu = CpuPhases::default();
        let readback_start = Instant::now();
        if let Some(gpu) = &mut self.gpu_timing {
            gpu.poll(&self.device);
            gpu.begin_frame(false);
        }
        self.last_cpu.gpu_readback = readback_start.elapsed().as_secs_f64() * 1000.0;
        let offscreen = self
            .offscreen
            .as_ref()
            .ok_or("headless renderer required")?;
        let colour = offscreen.colour_view.clone();
        let depth = offscreen.depth_view.clone();
        let start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CPU benchmark encoder"),
            });
        self.draw(&mut encoder, &colour, &depth);
        if let Some(gpu) = &self.gpu_timing {
            gpu.resolve(&mut encoder);
        }
        let finish_start = Instant::now();
        let commands = encoder.finish();
        self.last_cpu.encode_finish = finish_start.elapsed().as_secs_f64() * 1000.0;
        let encode = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        self.queue.submit(Some(commands));
        let submit_present = start.elapsed().as_secs_f64() * 1000.0;
        let readback_start = Instant::now();
        if let Some(gpu) = &mut self.gpu_timing {
            gpu.submitted();
        }
        self.last_cpu.gpu_readback += readback_start.elapsed().as_secs_f64() * 1000.0;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        Ok(CpuPhases {
            encode,
            submit_present,
            ..self.last_cpu
        })
    }

    /// Draws one frame into an offscreen target and returns its pixels.
    ///
    /// The same code path as [`Self::render`] minus the surface, so a screenshot
    /// taken here shows what the phone would show: world, depth, the arm, and
    /// the crosshair and corner readout on top.
    ///
    /// # Errors
    ///
    /// Returns an error when this renderer was built for a window, or when the
    /// readback buffer cannot be mapped.
    pub fn render_to_rgba(&mut self) -> Result<RgbaImage, String> {
        let Some(offscreen) = self.offscreen.as_ref() else {
            return Err("this renderer draws to a surface, not offscreen".to_string());
        };
        let width = offscreen.width;
        let height = offscreen.height;
        let colour = offscreen.colour_view.clone();
        let depth = offscreen.depth_view.clone();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("offscreen encoder"),
            });
        self.draw(&mut encoder, &colour, &depth);

        // `copy_texture_to_buffer` requires 256-byte aligned rows, so the copy
        // is padded and the padding stripped afterwards.
        let unpadded = width * 4;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: colour.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("the device failed while reading pixels back: {error}"))?;
        receiver
            .recv()
            .map_err(|error| format!("the readback callback never ran: {error}"))?
            .map_err(|error| format!("mapping the readback buffer failed: {error}"))?;

        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|error| format!("the readback buffer is not readable: {error}"))?;
        let mut pixels = Vec::with_capacity((unpadded * height) as usize);
        for row in 0..height {
            let start = (row * padded) as usize;
            pixels.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        drop(mapped);
        readback.unmap();

        Ok(RgbaImage {
            width,
            height,
            pixels,
        })
    }

    /// Records the world and HUD passes into `encoder`.
    ///
    /// Split out of [`Self::render`] so the surface and offscreen paths cannot
    /// drift apart.
    fn draw(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        colour: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) {
        let world_start = Instant::now();
        // Clip W is positive view depth for the perspective camera. Sorting
        // visible column centres front-to-back improves early depth rejection;
        // coordinate tie-breaking keeps coplanar ordering deterministic.
        self.visible_columns.clear();
        self.visible_columns.extend(
            self.columns
                .iter()
                .filter(|(_, g)| g.bounds.in_frustum(self.view_projection))
                .map(|(&key, g)| {
                    (
                        key,
                        (self.view_projection * g.bounds.center().extend(1.0)).w,
                    )
                }),
        );
        self.visible_columns.sort_unstable_by(front_to_back);
        self.last_draw = DrawStats::default();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: colour,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        // Hand clears this depth attachment before using it.
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.gpu_timing.as_ref().and_then(|g| g.writes(0)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            // Before the world arrives there is nothing to bind; the pass still
            // clears the colour and depth targets, which is the sky.
            self.drew_column = false;
            let mut pipeline_packed = None;
            let mut shared_indices_bound = false;
            let mut arena_bound = false;
            for geometry in self
                .geometry
                .iter()
                .filter(|g| g.bounds.in_frustum(self.view_projection))
                .chain(
                    self.visible_columns
                        .iter()
                        .map(|(key, _)| &self.columns[key]),
                )
            {
                let packed = geometry.origin_buffer.is_some() || geometry.allocation.is_some();
                if pipeline_packed != Some(packed) {
                    pass.set_pipeline(if packed {
                        &self.packed_pipeline
                    } else {
                        &self.pipeline
                    });
                    pipeline_packed = Some(packed);
                }
                let batches = if self.settings.terrain_batches && self.camera_eye.is_some() {
                    geometry.batches.as_ref().filter(|b| b.buffer.is_some())
                } else {
                    None
                };
                let origin_slot = geometry.allocation.map_or(0, |a| a.origin_slot());
                if let Some(allocation) = geometry.allocation {
                    let arena = self.vertex_arena.as_ref().unwrap();
                    if !arena_bound {
                        pass.set_vertex_buffer(0, arena.vertex_buffer().slice(..));
                        pass.set_vertex_buffer(1, arena.origin_buffer().slice(..));
                        arena_bound = true;
                    }
                    debug_assert_eq!(
                        u64::from(allocation.vertex_count()) * 8,
                        geometry.vertex_bytes
                    );
                    if let Some(b) = batches {
                        pass.set_vertex_buffer(0, b.buffer.as_ref().unwrap().slice(..));
                        arena_bound = false;
                    }
                } else {
                    if let Some(origin) = &geometry.origin_buffer {
                        pass.set_vertex_buffer(1, origin.slice(..));
                    }
                    let vertices = batches.map_or_else(
                        || geometry.vertex_buffer.as_ref().unwrap(),
                        |b| b.buffer.as_ref().unwrap(),
                    );
                    pass.set_vertex_buffer(0, vertices.slice(..));
                    arena_bound = false;
                }
                if let Some(indices) = &geometry.index_buffer {
                    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                    shared_indices_bound = false;
                } else if !shared_indices_bound {
                    pass.set_index_buffer(
                        self.quad_indices
                            .as_ref()
                            .expect("quad buffer uploaded")
                            .slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    shared_indices_bound = true;
                }
                if let (Some(batches), Some(eye)) = (batches, self.camera_eye) {
                    let mut drew = false;
                    for range in batches.ranges.visible_ranges(eye, self.view_projection) {
                        let vertices = u64::from(range.end - range.start);
                        pass.draw_indexed(
                            0..((range.end - range.start) / 4 * 6),
                            range.start as i32,
                            origin_slot..origin_slot + 1,
                        );
                        self.last_draw.draw_calls += 1;
                        self.last_draw.vertices += vertices;
                        self.last_draw.triangles += vertices / 2;
                        self.last_draw.vertex_bytes += vertices * 8;
                        drew = true;
                    }
                    self.last_draw.columns += u64::from(drew);
                    self.drew_column |= drew;
                    continue;
                }
                pass.draw_indexed(
                    0..geometry.index_count,
                    geometry.allocation.map_or(0, |a| a.vertex_start() as i32),
                    origin_slot..origin_slot + 1,
                );
                self.last_draw.draw_calls += 1;
                self.last_draw.columns += 1;
                self.last_draw.triangles += u64::from(geometry.index_count) / 3;
                self.last_draw.vertex_bytes += geometry.vertex_bytes;
                let stride = if packed { 8 } else { 28 };
                self.last_draw.vertices += geometry.vertex_bytes / stride;
                self.drew_column |= geometry.index_count > 0;
            }
        }
        self.last_cpu.encode_world = world_start.elapsed().as_secs_f64() * 1000.0;

        // The arm is drawn after the world, with the depth buffer cleared and
        // its own depth writes enabled, so world blocks cannot hide the arm
        // and the arm's nearer faces still hide its farther faces.
        let arm_start = Instant::now();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hand pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: colour,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        // HUD has no depth attachment; next frame clears it.
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.gpu_timing.as_ref().and_then(|g| g.writes(1)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.hand.draw(&mut pass);
        }
        self.last_cpu.encode_arm = arm_start.elapsed().as_secs_f64() * 1000.0;
        if self.scaled.is_none() {
            self.draw_hud(encoder, colour);
        }
    }

    /// UI stays native-resolution even in opt-in reduced-world trials. This
    /// preserves text sharpness, touch target alignment and HUD workload.
    fn draw_hud(&mut self, encoder: &mut wgpu::CommandEncoder, colour: &wgpu::TextureView) {
        // The overlay is a separate pass so it can ignore depth and blend over
        // the finished frame instead of being occluded by the world. Its size
        // is the frame's, so the crosshair can stay square in pixels.
        let hud_start = Instant::now();
        let (frame_width, frame_height) = self
            .surface
            .as_ref()
            .map(|state| (state.config.width, state.config.height))
            .or_else(|| {
                self.offscreen
                    .as_ref()
                    .map(|offscreen| (offscreen.width, offscreen.height))
            })
            .unwrap_or((1, 1));
        self.hud.prepare(
            &self.device,
            &self.queue,
            self.fps,
            frame_width,
            frame_height,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hud pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: colour,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self
                    .gpu_timing
                    .as_ref()
                    .and_then(|g| g.writes(if self.scaled.is_some() { 3 } else { 2 })),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.hud.draw(&mut pass);
        }
        self.last_cpu.encode_hud = hud_start.elapsed().as_secs_f64() * 1000.0;
    }
}

fn default_settings() -> SweepSettings {
    SweepSettings {
        scale_percent: 100,
        max_frame_latency: 2,
        present_mode: wgpu::PresentMode::AutoNoVsync,
        fps_cap: None,
        terrain_batches: false,
    }
}

/// Recognize block-mesh's two windings before mutating anything. Negative
/// winding becomes positive by swapping vertices 1/2; the second triangle is
/// cyclically rotated, preserving its winding and exact interpolation.
fn canonical_quad_vertices(vertices: &mut [PackedMeshVertex], indices: &[u32]) -> bool {
    if !vertices.len().is_multiple_of(4) || vertices.len() / 4 * 6 != indices.len() {
        return false;
    }
    let positive = |b| [b, b + 1, b + 2, b + 1, b + 3, b + 2];
    let negative = |b| [b, b + 2, b + 1, b + 1, b + 2, b + 3];
    let (quads, _) = indices.as_chunks::<6>();
    if !quads.iter().enumerate().all(|(q, i)| {
        let b = (q * 4) as u32;
        *i == positive(b) || *i == negative(b)
    }) {
        return false;
    }
    for (q, i) in quads.iter().enumerate() {
        if i[1] == (q * 4 + 2) as u32 {
            vertices.swap(q * 4 + 1, q * 4 + 2);
        }
    }
    true
}

fn quad_indices(quads: usize) -> Vec<u32> {
    (0..quads)
        .flat_map(|q| {
            let b = (q * 4) as u32;
            [b, b + 1, b + 2, b + 1, b + 3, b + 2]
        })
        .collect()
}

/// wgpu's documented Auto fallback, not an estimate of display refresh rate.
fn resolve_present_mode(
    requested: wgpu::PresentMode,
    supported: &[wgpu::PresentMode],
) -> wgpu::PresentMode {
    use wgpu::PresentMode::*;
    let candidates: &[wgpu::PresentMode] = match requested {
        AutoNoVsync => &[Immediate, Mailbox, Fifo],
        AutoVsync => &[FifoRelaxed, Fifo],
        _ => return requested,
    };
    candidates
        .iter()
        .copied()
        .find(|p| supported.contains(p))
        .unwrap_or(Fifo)
}

/// Builds the window-independent drawing state for one colour format.
///
/// Shared by [`Renderer::new`] (surface) and [`Renderer::new_headless`]
/// (offscreen), so screenshots exercise exactly the pipeline the game uses.
fn create_frame_targets(device: &wgpu::Device, format: wgpu::TextureFormat) -> FrameTargets {
    let camera_buffer = wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("camera uniform"),
            contents: bytemuck::bytes_of(&CameraUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        },
    );

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("camera bind group layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("camera bind group"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: camera_buffer.as_entire_binding(),
        }],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("spady pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("spady shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
    });

    // Layout must match `MeshVertex`: three `f32` position, three `f32`
    // normal, then one `u32` block id.
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Uint32];
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<MeshVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    };

    const PACKED_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Uint32, 1 => Uint32];
    const ORIGIN_ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![2 => Float32x3];
    let packed_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<PackedMeshVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &PACKED_ATTRIBUTES,
    };
    let origin_layout = wgpu::VertexBufferLayout {
        array_stride: 12,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ORIGIN_ATTRIBUTES,
    };
    let legacy_buffers = [Some(vertex_layout)];
    let packed_buffers = [Some(packed_layout), Some(origin_layout)];
    // Both layouts share fragment/depth/culling state. Only the input decoder
    // changes, so the screenshot/tool fallback cannot drift visually.
    let make_pipeline = |packed| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spady pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if packed { "vs_packed" } else { "vs_main" }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: if packed {
                    &packed_buffers
                } else {
                    &legacy_buffers
                },
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                // Every quad is emitted winding counter-clockwise around its
                // outward normal, which `every_triangle_winds_outwards_around_its_normal`
                // in `spady-world` checks. So the half of the world that faces away
                // from the camera can be dropped before it is rasterised, instead of
                // being shaded only to fail the depth test.
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };

    let pipeline = make_pipeline(false);
    let packed_pipeline = make_pipeline(true);
    let hud = Hud::new(device, format);
    FrameTargets {
        pipeline,
        packed_pipeline,
        camera_buffer,
        bind_group,
        hud,
    }
}

/// View-depth ordering, with stable spatial ties independent of HashMap seeds.
fn front_to_back(a: &((i32, i32), f32), b: &((i32, i32), f32)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

/// Only these settings belong to the native swapchain; offscreen targets and
/// pacing must not quietly trigger a compositor transition.
fn swapchain_settings_changed(mode: wgpu::PresentMode, latency: u32, next: SweepSettings) -> bool {
    mode != next.present_mode || latency != next.max_frame_latency
}

fn create_depth_view(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_cap_batches_and_identical_settings_do_not_reconfigure_swapchain() {
        let base = SweepSettings {
            scale_percent: 100,
            max_frame_latency: 2,
            present_mode: wgpu::PresentMode::AutoNoVsync,
            fps_cap: None,
            terrain_batches: false,
        };
        let changed = |s| swapchain_settings_changed(base.present_mode, base.max_frame_latency, s);
        assert!(!changed(base));
        for scale_percent in [70, 85, 100] {
            assert!(!changed(SweepSettings {
                scale_percent,
                fps_cap: Some(120),
                terrain_batches: true,
                ..base
            }));
        }
        assert!(changed(SweepSettings {
            present_mode: wgpu::PresentMode::Fifo,
            ..base
        }));
        assert!(changed(SweepSettings {
            max_frame_latency: 1,
            ..base
        }));
        assert!(changed(SweepSettings {
            max_frame_latency: 3,
            ..base
        }));
    }

    /// Optional real GPU proof: arena/default/fallback/static/batch draws must
    /// keep their origins and primitive order after replacement and slot reuse.
    #[test]
    #[ignore = "requires a headless GPU; run explicitly on the proof worker"]
    fn arena_columns_match_legacy_after_replacement_removal_and_mixed_bindings() {
        use spady_world::{ChunkData, SubchunkLayer};
        let assets = HandAssets::embedded();
        let mut pooled = Renderer::new_headless(320, 180, &assets).unwrap();
        let mut legacy = Renderer::new_headless(320, 180, &assets).unwrap();
        legacy.vertex_arena = None;
        let eye = Vec3::new(8.0, 50.0, 80.0);
        let view = Mat4::perspective_rh(70_f32.to_radians(), 16.0 / 9.0, 0.1, 300.0)
            * Mat4::look_at_rh(eye, Vec3::new(8.0, 0.0, -30.0), Vec3::Y);
        let mut mesher = spady_world::mesh::ColumnMesher::default();
        for r in [&mut pooled, &mut legacy] {
            r.set_view(view);
            r.set_camera_eye(eye);
            r.set_fps(0.0);
        }
        for pass in 0..2 {
            for z in -5..5 {
                for x in -4..4 {
                    let column = (x, z);
                    let chunks = [ChunkData {
                        x,
                        z,
                        index: 0,
                        layers: vec![SubchunkLayer {
                            bits_per_index: 1,
                            palette_type: 0,
                            palette: vec![],
                            block_grid: vec![if pass == 0 { 1 } else { 3 }; 4096],
                        }],
                    }];
                    let mesh = mesher.mesh_with_neighbors(&chunks, &[]);
                    // Force several legacy fallbacks among arena columns.
                    let arena = if x == 0 {
                        pooled.vertex_arena.take()
                    } else {
                        None
                    };
                    pooled.set_column(column, &mesh.vertices, &mesh.indices);
                    if let Some(arena) = arena {
                        pooled.vertex_arena = Some(arena);
                    }
                    legacy.set_column(column, &mesh.vertices, &mesh.indices);
                }
            }
            assert_eq!(
                pooled.render_to_rgba().unwrap(),
                legacy.render_to_rgba().unwrap()
            );
            assert_eq!(
                pooled.last_draw_stats().vertex_bytes,
                legacy.last_draw_stats().vertex_bytes
            );
            for z in -5..5 {
                pooled.remove_column((1, z));
                legacy.remove_column((1, z));
            }
            assert_eq!(
                pooled.render_to_rgba().unwrap(),
                legacy.render_to_rgba().unwrap()
            );
            for r in [&mut pooled, &mut legacy] {
                let mut s = r.sweep_settings();
                s.terrain_batches = true;
                r.apply_sweep_settings(s).unwrap();
            }
            assert_eq!(
                pooled.render_to_rgba().unwrap(),
                legacy.render_to_rgba().unwrap()
            );
            for r in [&mut pooled, &mut legacy] {
                let mut s = r.sweep_settings();
                s.terrain_batches = false;
                r.apply_sweep_settings(s).unwrap();
            }
        }
        assert!(pooled.columns.values().any(|g| g.allocation.is_some()));
        assert!(pooled.columns.values().any(|g| g.allocation.is_none()));
    }

    fn vertex(position: Vec3) -> MeshVertex {
        MeshVertex {
            position,
            normal: Vec3::Y,
            block_id: 1,
        }
    }

    /// The sample world spans this far from the origin, so a spawn at the
    /// origin would sit in empty space next to it.
    fn sample_bounds() -> WorldBounds {
        WorldBounds::of(&[
            vertex(Vec3::new(240.0, 60.0, 720.0)),
            vertex(Vec3::new(896.0, 100.0, 1520.0)),
            vertex(Vec3::new(500.0, 64.0, 1000.0)),
        ])
    }

    #[test]
    fn shader_parses_and_validates() {
        // There is no GPU in CI, so the shader is checked with the same front end
        // wgpu uses at pipeline creation time.
        let source = include_str!("shader.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("shader parses as WGSL");
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("shader passes naga validation");
    }

    #[test]
    fn vertex_layout_matches_the_vertex_shader() {
        // The shader reads three f32, three f32, then a u32 at these offsets.
        assert_eq!(size_of::<MeshVertex>(), 28);
        assert_eq!(std::mem::offset_of!(MeshVertex, position), 0);
        assert_eq!(std::mem::offset_of!(MeshVertex, normal), 12);
        assert_eq!(std::mem::offset_of!(MeshVertex, block_id), 24);
    }

    #[test]
    fn camera_uniform_is_one_mat4() {
        assert_eq!(size_of::<CameraUniform>(), 64);
    }

    #[test]
    fn bounds_cover_every_vertex() {
        let bounds = sample_bounds();
        assert_eq!(bounds.min, Vec3::new(240.0, 60.0, 720.0));
        assert_eq!(bounds.max, Vec3::new(896.0, 100.0, 1520.0));
        assert_eq!(bounds.center(), Vec3::new(568.0, 80.0, 1120.0));
        // Half the box diagonal of a 656 x 40 x 800 span.
        assert!(
            (bounds.radius() - 517.67).abs() < 0.01,
            "{:?}",
            bounds.radius()
        );
    }

    #[test]
    fn empty_world_falls_back_to_the_origin() {
        let bounds = WorldBounds::of(&[]);
        assert_eq!(bounds, WorldBounds::EMPTY);
        assert_eq!(bounds.center(), Vec3::ZERO);
        assert_eq!(bounds.radius(), 0.0);
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;

    #[test]
    fn shared_quad_indices_preserve_both_windings_on_all_six_faces() {
        let mut layer = vec![0; 4096];
        layer[0] = 1;
        let chunks = [spady_world::ChunkData {
            x: 0,
            z: 0,
            index: 0,
            layers: vec![spady_world::SubchunkLayer {
                bits_per_index: 1,
                palette_type: 0,
                palette: Vec::new(),
                block_grid: layer,
            }],
        }];
        let mesh = spady_world::mesh::ColumnMesher::default().mesh_with_neighbors(&chunks, &[]);
        let mut packed: Vec<_> = mesh
            .vertices
            .iter()
            .map(|v| PackedMeshVertex::pack(*v, (0, 0)).unwrap())
            .collect();
        let original = packed.clone();
        assert_eq!(mesh.indices.len(), 36);
        assert!(canonical_quad_vertices(&mut packed, &mesh.indices));
        let shared = quad_indices(packed.len() / 4);
        assert_eq!(mesh.indices.len(), shared.len());
        for (before, after) in mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .zip(shared.as_chunks::<3>().0)
        {
            let a = before.map(|i| original[i as usize]);
            let b = after.map(|i| packed[i as usize]);
            assert!((0..3).any(|r| (0..3)
                .all(|j| bytemuck::bytes_of(&a[j]) == bytemuck::bytes_of(&b[(j + r) % 3]))));
        }
    }

    #[test]
    fn arbitrary_tool_indices_do_not_partially_reorder_the_mesh() {
        let v = PackedMeshVertex::pack(vertex_for_quad_test(), (0, 0)).unwrap();
        let mut vertices = vec![v; 8];
        let before = vertices.clone();
        let mut indices = quad_indices(2);
        indices[1] = 2;
        indices[2] = 1;
        indices[3..6].copy_from_slice(&[1, 2, 3]);
        indices[11] = 100;
        assert!(!canonical_quad_vertices(&mut vertices, &indices));
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&vertices),
            bytemuck::cast_slice::<_, u8>(&before)
        );
        assert!(!canonical_quad_vertices(&mut vertices, &[0, 1, 2]));
    }

    fn vertex_for_quad_test() -> MeshVertex {
        MeshVertex {
            position: Vec3::ZERO,
            normal: Vec3::Y,
            block_id: 1,
        }
    }

    #[test]
    fn reported_present_mode_follows_wgpu_auto_fallbacks() {
        use wgpu::PresentMode::*;
        assert_eq!(
            resolve_present_mode(AutoNoVsync, &[Fifo, Mailbox, Immediate]),
            Immediate
        );
        assert_eq!(resolve_present_mode(AutoNoVsync, &[Fifo, Mailbox]), Mailbox);
        assert_eq!(resolve_present_mode(AutoNoVsync, &[Fifo]), Fifo);
        assert_eq!(
            resolve_present_mode(AutoVsync, &[Fifo, FifoRelaxed]),
            FifoRelaxed
        );
        assert_eq!(resolve_present_mode(Fifo, &[Immediate, Fifo]), Fifo);
    }

    #[test]
    fn visible_columns_sort_near_to_far_with_deterministic_ties() {
        let mut columns = [
            ((2, 3), 20.0),
            ((1, 3), 2.0),
            ((-1, 3), 2.0),
            ((0, 0), -1.0),
        ];
        columns.sort_unstable_by(front_to_back);
        assert_eq!(
            columns.map(|(key, _)| key),
            [(0, 0), (-1, 3), (1, 3), (2, 3)]
        );
    }

    #[test]
    fn column_bounds_are_culled_against_wgpu_clip_planes() {
        let matrix = Mat4::perspective_rh(70_f32.to_radians(), 1.0, 0.1, 256.0);
        let bounds = |min, max| WorldBounds { min, max };
        assert!(bounds(Vec3::new(-1.0, -1.0, -10.0), Vec3::new(1.0, 1.0, -8.0)).in_frustum(matrix));
        assert!(!bounds(Vec3::new(-1.0, -1.0, 1.0), Vec3::new(1.0, 1.0, 2.0)).in_frustum(matrix));
        assert!(
            !bounds(Vec3::new(100.0, -1.0, -10.0), Vec3::new(116.0, 1.0, -8.0)).in_frustum(matrix)
        );
        assert!(
            !bounds(Vec3::new(-1.0, -1.0, -300.0), Vec3::new(1.0, 1.0, -280.0)).in_frustum(matrix)
        );
        // A box straddling the near plane is retained, not point-tested away.
        assert!(bounds(Vec3::splat(-1.0), Vec3::splat(1.0)).in_frustum(matrix));
    }
}
