//! Optional offscreen rendering followed by a single linear upscale.
//!
//! Keep this state only for a reduced-resolution trial: the 100% path should
//! render directly to its existing target without constructing or drawing it.
//! One `ScalePass` is cached per output format; `ScaledFrame` is rebuilt only
//! when the reduced dimensions or format change. No resources are created by
//! `draw`. The caller owns render passes, including their GPU timestamp writes.

const SHADER: &str = include_str!("scale.wgsl");

/// Floor each percentage-scaled dimension, keeping both nonzero.
///
/// Percentages outside 1..=100 are clamped. Widen before multiplying so even
/// `u32::MAX` dimensions cannot overflow. This does not check device limits:
/// callers must still skip rendering a zero-sized surface and use valid sizes.
pub(super) fn scaled_dimensions(width: u32, height: u32, percent: u32) -> (u32, u32) {
    let percent = u64::from(percent.clamp(1, 100));
    let scale = |value| ((u64::from(value) * percent / 100) as u32).max(1);
    (scale(width), scale(height))
}

/// Cached fullscreen pipeline, layout and linear clamp sampler.
///
/// Input and output must have the same filterable colour format (normally the
/// surface's BGRA/RGBA8 format), and all attachments must be single-sampled.
pub(super) struct ScalePass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    format: wgpu::TextureFormat,
}

/// Reusable reduced-resolution colour/depth attachments and sampling binding.
pub(super) struct ScaledFrame {
    pub(super) colour_view: wgpu::TextureView,
    pub(super) depth_view: wgpu::TextureView,
    pub(super) width: u32,
    pub(super) height: u32,
    bind_group: wgpu::BindGroup,
}

impl ScalePass {
    pub(super) fn new(device: &wgpu::Device, output_format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scale bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scale linear clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scale shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scale pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scale pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            sampler,
            format: output_format,
        }
    }

    /// Draw into a fresh full-destination pass with no depth attachment.
    ///
    /// Use a frame created from this pass, finish every write to its colour
    /// attachment first, and do not also attach that colour view here. A fresh
    /// render pass supplies the full viewport/scissor. Do not use a previously
    /// restricted viewport/scissor or this triangle will not fill the target.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame: &ScaledFrame) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &frame.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl ScaledFrame {
    /// Allocate once per size/format change; sizes must fit device limits.
    ///
    /// A zero extent is defensively clamped to one, not a signal to render a
    /// minimized surface. Both views retain their textures' GPU resources.
    pub(super) fn new(
        device: &wgpu::Device,
        scale: &ScalePass,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        assert_eq!(
            format, scale.format,
            "scale input/output formats must match"
        );
        let width = width.max(1);
        let height = height.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let colour_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("scaled colour"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("scaled depth"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scaled colour bind group"),
            layout: &scale.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&colour_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&scale.sampler),
                },
            ],
        });
        Self {
            colour_view,
            depth_view,
            width,
            height,
            bind_group,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_parses_and_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(SHADER).expect("scale shader parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("scale shader validates");
    }

    #[test]
    fn trial_dimensions_floor_the_requested_percentage() {
        assert_eq!(scaled_dimensions(1920, 1080, 85), (1632, 918));
        assert_eq!(scaled_dimensions(1920, 1080, 70), (1344, 756));
        assert_eq!(scaled_dimensions(101, 99, 85), (85, 84));
        assert_eq!(scaled_dimensions(101, 99, 70), (70, 69));
        assert_eq!(scaled_dimensions(1920, 1080, 100), (1920, 1080));
    }

    #[test]
    fn tiny_and_zero_dimensions_remain_nonzero() {
        for percent in [0, 1, 70, 85, 100, u32::MAX] {
            assert_eq!(scaled_dimensions(0, 1, percent), (1, 1));
            assert_eq!(scaled_dimensions(1, 0, percent), (1, 1));
        }
    }

    #[test]
    fn large_dimensions_cannot_overflow_or_exceed_the_input() {
        for percent in [0, 1, 70, 85, 100, u32::MAX] {
            let (width, height) = scaled_dimensions(u32::MAX, u32::MAX - 1, percent);
            let clamped = u64::from(percent.clamp(1, 100));
            assert_eq!(width, (u64::from(u32::MAX) * clamped / 100) as u32);
            assert_eq!(height, (u64::from(u32::MAX - 1) * clamped / 100) as u32);
            assert!(height < u32::MAX);
        }
    }
}
