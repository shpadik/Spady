//! wgpu renderer for one uploaded world mesh.
//!
//! This is deliberately one static draw call: the whole world is flattened into
//! a single vertex/index pair and drawn with a flat-colour shader. There is no
//! chunk streaming, culling, or texture atlas yet.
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
//! # Camera
//!
//! The camera is derived from the bounding box of the uploaded vertices: it sits
//! above the centre of the world and looks down at 45 degrees, far enough back
//! that the whole box fits inside the field of view. The world in Spady's test
//! saves is several hundred blocks away from the origin, so a hardcoded position
//! would frame empty sky.

use std::error::Error;
use std::mem::size_of;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use spady_world::MeshVertex;
use winit::dpi::PhysicalSize;
use winit::window::Window;

/// Depth buffer format; `Depth32Float` needs no feature request.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Sky colour, also used as the depth-clear frame colour.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.07,
    b: 0.10,
    a: 1.0,
};

/// Vertical field of view in degrees.
const FIELD_OF_VIEW_DEGREES: f32 = 70.0;

/// How far below the horizon the camera looks.
const LOOK_DOWN_DEGREES: f32 = 45.0;

/// Extra distance beyond the tightest fit, so the terrain is not edge to edge
/// against the window border.
const FRAMING_MARGIN: f32 = 1.15;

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

/// A fixed camera framing one box of world space.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Camera {
    eye: Vec3,
    direction: Vec3,
    near: f32,
    far: f32,
}

impl Camera {
    /// Places the camera above the centre of `bounds`, looking down at
    /// [`LOOK_DOWN_DEGREES`] and back far enough for the whole box to fit in the
    /// view frustum for a window of `size`.
    fn framing(bounds: &WorldBounds, size: PhysicalSize<u32>) -> Self {
        let aspect = size.width.max(1) as f32 / size.height.max(1) as f32;
        let half_vertical = 0.5 * FIELD_OF_VIEW_DEGREES.to_radians();
        let half_horizontal = (half_vertical.tan() * aspect).atan();
        // The enclosing sphere has to fit in the narrower of the two angles,
        // otherwise the box is cropped along the wider axis.
        let half_angle = half_vertical.min(half_horizontal);

        let radius = bounds.radius().max(1.0);
        let distance = radius / half_angle.sin() * FRAMING_MARGIN;

        // From the +Z side and pitched down, i.e. `sin`/`cos` of the look-down
        // angle with the horizontal component on -Z.
        let pitch = LOOK_DOWN_DEGREES.to_radians();
        let direction = Vec3::new(0.0, -pitch.sin(), -pitch.cos());
        let eye = bounds.center() - direction * distance;

        Self {
            eye,
            direction,
            // Nothing is nearer than `distance - radius`; starting the depth
            // range halfway there keeps precision without clipping terrain.
            near: ((distance - radius) * 0.5).max(0.1),
            far: distance + radius * 2.0 + 64.0,
        }
    }

    /// View-projection matrix for a window of `size`.
    fn view_projection(&self, size: PhysicalSize<u32>) -> Mat4 {
        let aspect = size.width.max(1) as f32 / size.height.max(1) as f32;
        let view = Mat4::look_to_rh(self.eye, self.direction, Vec3::Y);
        // `perspective_rh` maps depth to wgpu's 0..1 clip range, unlike the
        // OpenGL variant which expects -1..1.
        let projection = Mat4::perspective_rh(
            FIELD_OF_VIEW_DEGREES.to_radians(),
            aspect,
            self.near,
            self.far,
        );
        projection * view
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

impl CameraUniform {
    fn new(camera: &Camera, size: PhysicalSize<u32>) -> Self {
        Self {
            view_proj: camera.view_projection(size).to_cols_array_2d(),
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

/// Everything needed to draw the world into one window surface.
pub struct Renderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    camera_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bounds: WorldBounds,
    surface: Option<SurfaceState>,
}

impl Renderer {
    /// Creates the instance, device, pipeline, and buffers for `window`,
    /// uploading `vertices` and `indices` once, and configures the surface.
    ///
    /// # Errors
    ///
    /// Returns an error if the window cannot provide a surface, no adapter can
    /// present to it, or the device cannot be created.
    pub fn new(
        window: Arc<Window>,
        vertices: &[MeshVertex],
        indices: &[u32],
    ) -> Result<Self, Box<dyn Error>> {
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
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            }))?;

        let camera_buffer = wgpu::util::DeviceExt::create_buffer_init(
            &device,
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

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spady pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                // Back-face culling stays off until the quad winding has been
                // confirmed on screen; depth testing already hides the interior
                // faces of a closed mesh.
                cull_mode: None,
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
        });

        // `create_buffer_init` rejects empty contents, so a world with no
        // geometry gets one padding element and a draw range of zero.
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
            &device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world vertices"),
                contents: vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            },
        );
        let index_buffer = wgpu::util::DeviceExt::create_buffer_init(
            &device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world indices"),
                contents: index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            },
        );

        let mut renderer = Self {
            instance,
            adapter,
            device,
            queue,
            pipeline,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            camera_buffer,
            bind_group,
            bounds: WorldBounds::of(vertices),
            surface: None,
        };
        renderer.resume(&window)?;
        Ok(renderer)
    }

    /// Creates (or recreates) the window surface, its depth buffer, and the
    /// camera for the current window size.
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
        // `Fifo` is the only present mode every backend guarantees.
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&self.device, &config);
        let depth_view = create_depth_view(&self.device, &config);

        self.write_camera(size);
        self.surface = Some(SurfaceState {
            surface,
            config,
            depth_view,
        });
        Ok(())
    }

    /// Drops the window surface and its depth buffer.
    ///
    /// Called from `suspended`: on Android the native window is about to be
    /// destroyed, and a surface holding it would crash the next resume.
    pub fn suspend(&mut self) {
        self.surface = None;
    }

    /// Whether a configured surface exists, i.e. whether [`Self::render`] would
    /// draw anything.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.surface.is_some()
    }

    /// Reconfigures the surface and depth buffer after a window resize.
    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if let Some(state) = self.surface.as_mut() {
            state.config.width = size.width;
            state.config.height = size.height;
            state.surface.configure(&self.device, &state.config);
            state.depth_view = create_depth_view(&self.device, &state.config);
        }
        self.write_camera(size);
    }

    /// Rebuilds the camera for `size` and uploads it.
    fn write_camera(&mut self, size: PhysicalSize<u32>) {
        let uniform = CameraUniform::new(&Camera::framing(&self.bounds, size), size);
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));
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
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &state.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        // wgpu 30 presents through the queue rather than `SurfaceTexture`.
        self.queue.present(frame);
        Ok(())
    }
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

    fn vertex(position: Vec3) -> MeshVertex {
        MeshVertex {
            position,
            normal: Vec3::Y,
            block_id: 1,
        }
    }

    /// The eight corners of a box, in any order.
    fn corners(bounds: &WorldBounds) -> [Vec3; 8] {
        let mut corners = [Vec3::ZERO; 8];
        for (index, corner) in corners.iter_mut().enumerate() {
            *corner = Vec3::new(
                if index & 1 == 0 {
                    bounds.min.x
                } else {
                    bounds.max.x
                },
                if index & 2 == 0 {
                    bounds.min.y
                } else {
                    bounds.max.y
                },
                if index & 4 == 0 {
                    bounds.min.z
                } else {
                    bounds.max.z
                },
            );
        }
        corners
    }

    /// The sample world spans this far from the origin; a fixed camera at
    /// `(0, 100, 0)` sees none of it.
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
        // A degenerate box still yields a finite camera rather than NaNs.
        let camera = Camera::framing(&bounds, PhysicalSize::new(1280, 720));
        assert!(camera.eye.is_finite() && camera.far > camera.near);
    }

    #[test]
    fn camera_sits_above_the_centre_and_looks_down_45_degrees() {
        let bounds = sample_bounds();
        let camera = Camera::framing(&bounds, PhysicalSize::new(1280, 720));
        let to_eye = camera.eye - bounds.center();

        // Above the world's centre, on the +Z side.
        assert!(to_eye.y > 0.0, "camera is not elevated: {to_eye:?}");
        assert!(to_eye.z > 0.0, "camera is not on the +Z side: {to_eye:?}");
        // Equal rise and run across the vertical plane => 45 degrees.
        assert!(
            (to_eye.y - to_eye.z).abs() < 1e-3,
            "camera is not 45 degrees above: {to_eye:?}"
        );
        // X is centred so the view is straight on the Z axis.
        assert!(to_eye.x.abs() < 1e-6);

        // The distance is enough for the sphere radius at the framing angle.
        let half_angle = 0.5 * FIELD_OF_VIEW_DEGREES.to_radians();
        assert!(to_eye.length() >= bounds.radius() / half_angle.sin());
    }

    #[test]
    fn the_whole_world_fits_in_the_view_frustum() {
        let bounds = sample_bounds();
        let size = PhysicalSize::new(1280, 720);
        let camera = Camera::framing(&bounds, size);
        let uniform = CameraUniform::new(&camera, size);
        let view_proj = Mat4::from_cols_array_2d(&uniform.view_proj);

        for corner in corners(&bounds) {
            let clip = view_proj * corner.extend(1.0);
            assert!(clip.w > 0.0, "corner {corner:?} is behind the camera");
            let ndc = clip.truncate() / clip.w;
            assert!(
                ndc.abs().cmple(Vec3::splat(1.0)).all(),
                "corner {corner:?} projects to {ndc:?}, outside the frame"
            );
            assert!(
                (0.0..=1.0).contains(&ndc.z),
                "corner {corner:?} has depth {} outside wgpu's 0..1 range",
                ndc.z
            );
        }

        // The centre of the world is what the camera is aimed at.
        let clip = view_proj * bounds.center().extend(1.0);
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4, "{ndc:?}");
    }

    #[test]
    fn a_tall_window_still_frames_the_world() {
        // The horizontal half-angle is the narrow one here, so this checks the
        // fit is not derived from the vertical field of view alone.
        let bounds = sample_bounds();
        let size = PhysicalSize::new(720, 1600);
        let camera = Camera::framing(&bounds, size);
        let view_proj = camera.view_projection(size);
        for corner in corners(&bounds) {
            let clip = view_proj * corner.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.abs().cmple(Vec3::splat(1.0)).all(), "{ndc:?}");
        }
    }
}
