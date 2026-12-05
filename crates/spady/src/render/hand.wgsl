// First-person hand shader. Vertices arrive already posed in camera space, in
// blocks, so the only transform left is the hand's own projection: there is no
// model or view matrix here, and the arm follows the eye without one.

struct Hand {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> hand: Hand;
@group(0) @binding(1)
var hand_skin: texture_2d<f32>;
@group(0) @binding(2)
var hand_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) shade: f32,
};

// Direction *towards* the light, in camera space: up, slightly to the left,
// and from behind the eye (`+Z` points back at the viewer), so the faces the
// player sees are the lit ones. Fixed to the view, so turning does not repaint
// the arm. The CPU-side screenshot rasteriser in `examples/shot.rs` uses the
// same vector.
const LIGHT_DIRECTION: vec3<f32> = vec3<f32>(-0.35, 0.55, 0.75);
// A hand is close to the eye and mostly lit by the sky; keeping the ambient term
// high stops the underside from going black.
const AMBIENT: f32 = 0.62;

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = hand.view_proj * vec4<f32>(in.position, 1.0);
    out.uv = in.uv;

    // The normal is in camera space too, already posed by the CPU, and points
    // out of the arm.
    let normal = normalize(in.normal);
    let lambert = max(dot(normal, normalize(LIGHT_DIRECTION)), 0.0);
    out.shade = AMBIENT + (1.0 - AMBIENT) * lambert;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(hand_skin, hand_sampler, in.uv);
    // Untextured parts of a skin are fully transparent; dropping them keeps the
    // world visible through the gaps rather than punching a black hole in it.
    if (texel.a < 0.1) {
        discard;
    }
    return vec4<f32>(texel.rgb * in.shade, 1.0);
}
