//! Frames-per-second readout drawn in the top-right corner.
//!
//! The app has no text rendering, and pulling in a font atlas for four digits
//! would be far more machinery than the readout is worth. Seven-segment digits
//! are instead emitted as rectangles straight into clip space, which needs one
//! tiny pipeline, one vertex buffer, and no texture at all.
//!
//! The overlay is drawn after the world with the colour target loaded rather
//! than cleared, and with no depth attachment, so it always sits on top.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

/// Vertex capacity: 24 characters of seven segments, six vertices each, which is
/// more than the readout can ever use.
const MAX_VERTICES: usize = 24 * 7 * 6;

/// Height of a character cell in clip space (2.0 is the full screen height).
const CELL_HEIGHT: f32 = 0.07;

/// Width of a character cell.
const CELL_WIDTH: f32 = 0.042;

/// Thickness of one segment.
const THICKNESS: f32 = 0.009;

/// Horizontal space between characters.
const GAP: f32 = 0.014;

/// Distance from the top and right edges of the screen.
const MARGIN: f32 = 0.04;

/// White, slightly transparent so the world stays visible behind it.
const COLOR: [f32; 4] = [1.0, 1.0, 1.0, 0.9];

// Segment bits, named as on a real seven-segment display:
//   aaa
//  f   b
//   ggg
//  e   c
//   ddd
const A: u8 = 1 << 0;
const B: u8 = 1 << 1;
const C: u8 = 1 << 2;
const D: u8 = 1 << 3;
const E: u8 = 1 << 4;
const F: u8 = 1 << 5;
const G: u8 = 1 << 6;

/// A single coloured vertex, positioned directly in clip space.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudVertex {
    position: [f32; 2],
    color: [f32; 4],
}

/// Which segments a character lights up.
///
/// Only the digits and the three letters of "FPS" are needed; anything else
/// draws blank rather than a wrong glyph.
fn segments(character: char) -> u8 {
    match character {
        '0' => A | B | C | D | E | F,
        '1' => B | C,
        '2' => A | B | G | E | D,
        '3' => A | B | G | C | D,
        '4' => F | G | B | C,
        '5' => A | F | G | C | D,
        '6' => A | F | G | E | C | D,
        '7' => A | B | C,
        '8' => A | B | C | D | E | F | G,
        '9' => A | B | C | D | F | G,
        'F' => A | F | G | E,
        'P' => A | B | E | F | G,
        'S' => A | F | G | C | D,
        _ => 0,
    }
}

/// The overlay pipeline plus the CPU-side vertex list it redraws each frame.
pub(crate) struct Hud {
    pipeline: wgpu::RenderPipeline,
    buffer: wgpu::Buffer,
    vertices: Vec<HudVertex>,
    vertex_count: u32,
}

impl Hud {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hud shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hud.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud pipeline layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });

        const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<HudVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRIBUTES,
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud pipeline"),
            layout: Some(&layout),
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
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            // No depth: the overlay is drawn on top of whatever is there.
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud vertices"),
            size: (MAX_VERTICES * size_of::<HudVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            buffer,
            vertices: Vec::with_capacity(MAX_VERTICES),
            vertex_count: 0,
        }
    }

    /// Rebuilds the "[fps] FPS" readout and uploads it.
    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, fps: f32) {
        self.vertices.clear();
        let text = format!("{} FPS", fps.round().clamp(0.0, 9999.0) as u32);
        layout_text(&text, &mut self.vertices);

        if !self.vertices.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.vertices));
        }
        self.vertex_count = self.vertices.len() as u32;
    }

    /// Draws the readout into an already-started pass.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

/// Lays `text` out right-aligned against the top-right corner.
///
/// Clip space here is `-1..=1` with `y` up, so the top-right corner is
/// `(1.0, 1.0)`; both the margin and the cell size are a fraction of the screen,
/// which keeps the readout the same size at any resolution.
fn layout_text(text: &str, out: &mut Vec<HudVertex>) {
    let count = text.chars().count() as f32;
    if count == 0.0 {
        return;
    }
    let width = count * CELL_WIDTH + (count - 1.0) * GAP;
    let mut x = 1.0 - MARGIN - width;
    let top = 1.0 - MARGIN;

    for character in text.chars() {
        push_character(character, x, top - CELL_HEIGHT, out);
        x += CELL_WIDTH + GAP;
    }
}

/// Emits every lit segment of `character` in the cell whose bottom-left corner
/// is `(x, y)`.
fn push_character(character: char, x: f32, y: f32, out: &mut Vec<HudVertex>) {
    let lit = segments(character);
    let thickness = THICKNESS;
    let half = CELL_HEIGHT * 0.5;
    let horizontal_width = CELL_WIDTH - thickness;
    let vertical_height = half - thickness * 0.5;

    if lit & A != 0 {
        push_rect(
            x + thickness * 0.5,
            y + CELL_HEIGHT - thickness,
            horizontal_width,
            thickness,
            out,
        );
    }
    if lit & G != 0 {
        push_rect(
            x + thickness * 0.5,
            y + half - thickness * 0.5,
            horizontal_width,
            thickness,
            out,
        );
    }
    if lit & D != 0 {
        push_rect(x + thickness * 0.5, y, horizontal_width, thickness, out);
    }
    if lit & F != 0 {
        push_rect(x, y + half, thickness, vertical_height, out);
    }
    if lit & B != 0 {
        push_rect(
            x + CELL_WIDTH - thickness,
            y + half,
            thickness,
            vertical_height,
            out,
        );
    }
    if lit & E != 0 {
        push_rect(x, y + thickness * 0.5, thickness, vertical_height, out);
    }
    if lit & C != 0 {
        push_rect(
            x + CELL_WIDTH - thickness,
            y + thickness * 0.5,
            thickness,
            vertical_height,
            out,
        );
    }
}

/// Appends one coloured rectangle as two triangles.
fn push_rect(x: f32, y: f32, width: f32, height: f32, out: &mut Vec<HudVertex>) {
    if out.len() + 6 > MAX_VERTICES {
        return;
    }
    let (x0, y0) = (x, y);
    let (x1, y1) = (x + width, y + height);
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]];
    for position in corners {
        out.push(HudVertex {
            position,
            color: COLOR,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertices_for(text: &str) -> Vec<HudVertex> {
        let mut vertices = Vec::new();
        layout_text(text, &mut vertices);
        vertices
    }

    #[test]
    fn the_overlay_shader_parses_and_validates() {
        // No GPU in CI, so the shader goes through the same front end wgpu uses.
        let source = include_str!("hud.wgsl");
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
    fn every_digit_lights_a_visible_number_of_segments() {
        for digit in '0'..='9' {
            let lit = segments(digit).count_ones();
            assert!((2..=7).contains(&lit), "{digit} lights {lit} segments");
        }
    }

    #[test]
    fn the_readout_letters_are_drawable() {
        for letter in ['F', 'P', 'S'] {
            assert!(segments(letter).count_ones() >= 4, "{letter}");
        }
    }

    #[test]
    fn a_character_emits_six_vertices_per_lit_segment() {
        let vertices = vertices_for("8 FPS");
        assert_eq!(vertices.len() % 6, 0);
        // "8" lights all seven segments, "FPS" lights four, five, and five.
        assert_eq!(vertices.len() / 6, 7 + 4 + 5 + 5);
    }

    #[test]
    fn the_readout_stays_inside_the_top_right_corner() {
        for vertex in vertices_for("60 FPS") {
            assert!(
                (0.0..=1.0).contains(&vertex.position[0]),
                "{:?}",
                vertex.position
            );
            assert!(
                (0.0..=1.0).contains(&vertex.position[1]),
                "{:?}",
                vertex.position
            );
        }
    }

    #[test]
    fn the_readout_grows_leftwards_from_the_corner() {
        let short = vertices_for("9");
        let long = vertices_for("9999 FPS");
        let left = |vertices: &[HudVertex]| {
            vertices
                .iter()
                .map(|vertex| vertex.position[0])
                .fold(f32::MAX, f32::min)
        };
        assert!(left(&long) < left(&short));
        let right = |vertices: &[HudVertex]| {
            vertices
                .iter()
                .map(|vertex| vertex.position[0])
                .fold(f32::MIN, f32::max)
        };
        assert!((right(&short) - right(&long)).abs() < 1e-6);
    }
}
