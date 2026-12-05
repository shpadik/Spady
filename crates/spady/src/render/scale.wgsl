// No vertex buffer: one oversized triangle covers every destination pixel.
// Texture coordinates have their origin at the top left, unlike clip-space Y.
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var colour: texture_2d<f32>;
@group(0) @binding(1) var linear_clamp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var output: VertexOutput;
    output.position = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    output.uv = uv;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // sRGB textures are decoded by sampling; an sRGB output attachment encodes
    // again. No manual gamma operation: filtering stays in linear light.
    return textureSample(colour, linear_clamp, input.uv);
}
