//! The first-person arm: skin texture, pipeline and the draw call.
//!
//! The hand is drawn in its own pass, after the world, with the depth buffer
//! cleared first and depth writes off. That is what puts it in front of
//! everything: an arm that clipped against a wall the player is standing
//! against would disappear into the blockwork. Depth testing stays on, so the
//! arm's own faces still sort against each other.
//!
//! Its vertices are in model space and the shader places them with a matrix
//! built on the CPU ([`model_matrix`]) and the hand's own projection
//! ([`crate::hand::hand_projection`]) - no view matrix, because the arm is
//! attached to the camera rather than to the world.

use std::mem::size_of;

use crate::hand::{model_matrix, HandAssets, HandVertex, Pose, TextureData, UNIT};
use glam::Mat4;

/// Model matrix plus the hand projection, rebuilt every frame.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HandUniform {
    model: [[f32; 4]; 4],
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
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// The arm's rotation origin, in blocks, so a pose turns the arm about its
    /// shoulder instead of about the corner of its box.
    pivot: glam::Vec3,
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
                    model: Mat4::IDENTITY.to_cols_array_2d(),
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
            depth_stencil: Some(wgpu::DepthStencilState {
                format: super::DEPTH_FORMAT,
                // The pass clears depth and nothing else is drawn after the
                // hand, so writing it back would be work with no effect. The
                // comparison still keeps the arm's own faces sorted.
                depth_write_enabled: Some(false),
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

        let vertices: &[u8] = if assets.mesh.vertices.is_empty() {
            &[0_u8; size_of::<HandVertex>()]
        } else {
            bytemuck::cast_slice(&assets.mesh.vertices)
        };
        let indices: &[u8] = if assets.mesh.indices.is_empty() {
            &[0_u8; 4]
        } else {
            bytemuck::cast_slice(&assets.mesh.indices)
        };
        let vertex_buffer = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("hand vertices"),
                contents: vertices,
                usage: wgpu::BufferUsages::VERTEX,
            },
        );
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
            pivot: assets.arm.pivot * UNIT,
        }
    }

    /// Uploads the pose for this frame.
    pub(crate) fn set(&self, queue: &wgpu::Queue, projection: Mat4, pose: &Pose) {
        let model = model_matrix(pose, self.pivot);
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&HandUniform {
                model: model.to_cols_array_2d(),
                view_proj: projection.to_cols_array_2d(),
            }),
        );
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_hand_uniform_is_two_matrices() {
        assert_eq!(size_of::<HandUniform>(), 128);
        assert_eq!(size_of::<HandVertex>(), 32);
    }
}
