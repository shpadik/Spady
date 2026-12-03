//! The first-person arm: skin texture, pipeline and the draw call.
//!
//! The hand is drawn in its own pass, after the world, with the depth buffer
//! cleared first. That is what puts it in front of everything: an arm that
//! clipped against a wall the player is standing against would disappear into
//! the blockwork. Inside the pass the arm writes and tests depth like any other
//! solid: faces are not culled, so without depth writes the far side of the box
//! would be painted over the near side in index order and the arm would be
//! drawn inside out.
//!
//! The vertices arrive already posed. [`Mesh::pose_into`] runs the shoulder's
//! swing and the camera placement on the CPU - there are only forty-eight
//! vertices - and this module just uploads them. Nothing here knows what an arm
//! is: the shader sees camera-space positions and the hand projection, and the
//! boxes, the skin's UVs and the Bedrock rules stay in [`crate::hand`].

use std::mem::size_of;

use crate::hand::rig::held_block_mesh;
use crate::hand::{arm_pose, camera, HandAssets, HandPose, HandVertex, Mesh, Rig, TextureData};
use glam::{Mat4, Vec3};

/// Where a held block sits in the arm bone's space, in model units: just past
/// the fist at the end of the 12-unit arm box, a little forward of it.
const HELD_BLOCK_CENTRE: Vec3 = Vec3::new(-6.0, 10.5, -1.5);

/// Edge of a held block, in model units (Bedrock draws a held block at
/// roughly 0.4 of a block in first person).
const HELD_BLOCK_SIZE: f32 = 4.0;

/// Columns of the held-block colour strip; one per block id.
const HELD_COLOURS: u32 = 16;

/// A texture coordinate at the centre of block `id`'s texel in `row`.
fn held_uv(id: u16, row: u32) -> [f32; 2] {
    [
        (f32::from(id.min(HELD_COLOURS as u16 - 1)) + 0.5) / HELD_COLOURS as f32,
        (row as f32 + 0.5) / 2.0,
    ]
}

/// The held block's mesh in bone space: top in row 0, sides in row 1.
fn held_mesh(arm: usize, id: u16) -> Mesh {
    held_block_mesh(
        arm,
        HELD_BLOCK_CENTRE,
        HELD_BLOCK_SIZE,
        held_uv(id, 0),
        held_uv(id, 1),
    )
}

/// The colour strip: block colours exactly as the terrain shader outputs
/// them (linear texture, so sampling returns the stored value), grass with
/// dirt sides as Bedrock's item shows it.
fn held_colours() -> Vec<u8> {
    let mut pixels = Vec::with_capacity((HELD_COLOURS * 2 * 4) as usize);
    for row in 0..2 {
        for id in 0..HELD_COLOURS as u16 {
            let id = if row == 1 && id == 3 { 2 } else { id };
            let [r, g, b] = crate::ui::block_color(id);
            pixels.extend([r, g, b].map(|c| (c * 255.0).round() as u8));
            pixels.push(255);
        }
    }
    pixels
}

/// The hand projection, rewritten every frame.
///
/// There is no model matrix: the arm is posed into camera space on the CPU, so
/// the only transform left to apply is the projection.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HandUniform {
    view_proj: [[f32; 4]; 4],
}

/// The skin, uploaded once and sampled by nearest neighbour.
///
/// Nearest keeps the pixel art of a skin crisp; linear filtering would blur a
/// 64x64 texture into mush across the half of the screen the arm covers.
///
/// wgpu resources are reference counted, so the bind group keeps the texture and
/// sampler alive after this value is dropped; it exists to do the upload once.
pub(crate) struct Texture {
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

impl Texture {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, data: &TextureData) -> Self {
        let width = data.width.max(1);
        let height = data.height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hand texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // sRGB, because a skin is painted in display space and the surface
            // will convert back on the way out.
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // `write_texture` wants rows on the 256-byte copy alignment, so a
        // 64-wide texture (256 bytes) is already aligned but an arbitrary one is
        // padded and re-strided here.
        let unpadded = width as usize * 4;
        let aligned = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let mut pixels = Vec::with_capacity(aligned * height as usize);
        for row in 0..height as usize {
            let start = row * unpadded;
            let end = start + unpadded;
            match data.pixels.get(start..end) {
                Some(texels) => pixels.extend_from_slice(texels),
                // A short file must not become a validation error; fill the rest
                // with the fallback colour.
                None => pixels.extend(std::iter::repeat_n(0xFF_u8, unpadded)),
            }
            pixels.resize(pixels.len() + aligned - unpadded, 0);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(aligned as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("hand sampler"),
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                // Clamped, so the last row of a skin does not bleed into the
                // wrapping one.
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                ..Default::default()
            }),
        }
    }
}

/// The hand's pipeline, buffers and bind group.
pub(crate) struct HandPass {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Rewritten every frame with the posed vertices, in camera space.
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// The arm and sleeve, kept so a frame's pose can be evaluated here.
    rig: Rig,
    /// The arm's rest mesh, in model space.
    mesh: Mesh,
    /// Scratch for the posed vertices, reused so a frame does not allocate.
    posed: Mesh,
    /// Camera rotation does not change camera-space arm vertices. Especially
    /// during a stationary panorama, do not allocate two queue staging writes
    /// for the exact same projection/pose/bob every frame.
    last_state: Option<(Mat4, HandPose, Mat4)>,
    /// The block in the hand, if the selected hotbar slot holds one.
    held: Option<u16>,
    held_mesh: Mesh,
    held_posed: Mesh,
    held_bind_group: wgpu::BindGroup,
    held_vertices: wgpu::Buffer,
    held_indices: wgpu::Buffer,
}

impl HandPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        assets: &HandAssets,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hand shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hand.wgsl").into()),
        });

        let uniform = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("hand uniform"),
                contents: bytemuck::bytes_of(&HandUniform {
                    view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            },
        );
        let texture = Texture::new(device, queue, &assets.texture);

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hand bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hand bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&texture.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&texture.sampler),
                },
            ],
        });
        let held_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("held block colours"),
            size: wgpu::Extent3d {
                width: HELD_COLOURS,
                height: 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &held_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &held_colours(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(HELD_COLOURS * 4),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: HELD_COLOURS,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
        let held_view = held_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let held_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("held block bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&held_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&texture.sampler),
                },
            ],
        });
        let held_mesh = held_mesh(assets.rig.arm, 1);
        let held_vertices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("held block vertices"),
            size: (held_mesh.vertices.len() * size_of::<HandVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let held_indices = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("held block indices"),
                contents: bytemuck::cast_slice(&held_mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            },
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hand pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<HandVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRIBUTES,
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hand pipeline"),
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
                // A hand seen from inside a swing shows its far faces; culling
                // either set would put a hole in it at some angles.
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(depth_state()),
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

        // The buffer is sized for the arm's subtree and rewritten per frame, so
        // a pose that moves the arm costs one small copy rather than a new
        // buffer.
        let vertex_bytes = (assets.mesh.vertices.len().max(1) * size_of::<HandVertex>()) as u64;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hand vertices"),
            size: vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indices: &[u8] = if assets.mesh.indices.is_empty() {
            &[0_u8; 4]
        } else {
            bytemuck::cast_slice(&assets.mesh.indices)
        };
        let index_buffer = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("hand indices"),
                contents: indices,
                usage: wgpu::BufferUsages::INDEX,
            },
        );

        log::info!(
            "Hand uploaded: {} vertices, {} triangles, skin {}x{}",
            assets.mesh.vertices.len(),
            assets.mesh.indices.len() / 3,
            assets.texture.width,
            assets.texture.height
        );

        Self {
            pipeline,
            uniform,
            bind_group,
            vertex_buffer,
            index_buffer,
            index_count: assets.mesh.indices.len() as u32,
            rig: assets.rig.clone(),
            mesh: assets.mesh.clone(),
            posed: Mesh::default(),
            last_state: None,
            held: None,
            held_mesh,
            held_posed: Mesh::default(),
            held_bind_group,
            held_vertices,
            held_indices,
        }
    }

    /// Puts block `id` in the hand, or empties it. Takes effect at the next
    /// [`Self::set`].
    pub(crate) fn set_held(&mut self, id: Option<u16>) {
        if self.held == id {
            return;
        }
        self.held = id;
        if let Some(id) = id {
            self.held_mesh = held_mesh(self.rig.arm, id);
        }
        self.last_state = None;
    }

    /// Poses the arm for this frame and uploads the result.
    ///
    /// `projection` is [`crate::hand::hand_projection`], not the world camera's
    /// matrix: the hand has its own field of view and near plane. `motion` is
    /// the walk bob.
    pub(crate) fn set(
        &mut self,
        queue: &wgpu::Queue,
        projection: Mat4,
        pose: HandPose,
        motion: Mat4,
    ) {
        let state = (projection, pose, motion);
        if self.last_state == Some(state) {
            return;
        }
        self.last_state = Some(state);
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&HandUniform {
                view_proj: projection.to_cols_array_2d(),
            }),
        );

        // Pose into camera space, then copy. Only the arm and its sleeve are in
        // the mesh, so no other part of the player enters the frame.
        self.mesh
            .pose_into(&self.rig, camera(motion), arm_pose(pose), &mut self.posed);
        if !self.posed.vertices.is_empty() {
            queue.write_buffer(
                &self.vertex_buffer,
                0,
                bytemuck::cast_slice(&self.posed.vertices),
            );
        }
        if self.held.is_some() {
            self.held_mesh.pose_into(
                &self.rig,
                camera(motion),
                arm_pose(pose),
                &mut self.held_posed,
            );
            queue.write_buffer(
                &self.held_vertices,
                0,
                bytemuck::cast_slice(&self.held_posed.vertices),
            );
        }
    }

    /// Draws the hand into an already-started pass.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
        if self.held.is_some() {
            pass.set_bind_group(0, &self.held_bind_group, &[]);
            pass.set_vertex_buffer(0, self.held_vertices.slice(..));
            pass.set_index_buffer(self.held_indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..36, 0, 0..1);
        }
    }
}

/// Depth for the hand pass.
///
/// The pass clears depth first, so the world never hides the arm, but the arm
/// must still *write* depth: a comparison against a buffer nothing writes to
/// passes every fragment, and the box's far faces would then cover its near
/// faces wherever they happen to be drawn later.
fn depth_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: super::DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arm_writes_depth_so_its_far_faces_stay_hidden() {
        let depth = depth_state();
        assert_eq!(depth.depth_write_enabled, Some(true));
        assert_eq!(depth.depth_compare, Some(wgpu::CompareFunction::Less));
    }

    #[test]
    fn the_hand_shader_parses_and_validates() {
        // No GPU in CI, so the shader goes through the same front end wgpu uses
        // at pipeline creation time.
        let source = include_str!("hand.wgsl");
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
    fn the_hand_uniform_is_one_matrix() {
        assert_eq!(size_of::<HandUniform>(), 64);
        assert_eq!(size_of::<HandVertex>(), 32);
    }
}
