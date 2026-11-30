// First-person hand shader. Vertices are in model space (sixteenths of a block,
// +Y up, player facing -Z); `model` places them in camera space and `view_proj`
// is the camera projection alone, so the arm follows the view without a world
// transform of its own.

struct Hand {
    model: mat4x4<f32>,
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

// Light arriving from up and slightly to the left of the camera, in camera
// space. Fixed to the view, so turning does not repaint the arm.
const LIGHT_DIRECTION: vec3<f32> = vec3<f32>(-0.35, 0.55, -0.75);
// A hand is close to the eye and mostly lit by the sky; keeping the ambient term
// high stops the underside from going black.
const AMBIENT: f32 = 0.62;

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let model_position = hand.model * vec4<f32>(in.position, 1.0);
    out.clip_position = hand.view_proj * model_position;
    out.uv = in.uv;

    let normal = normalize((hand.model * vec4<f32>(in.normal, 0.0)).xyz);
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
