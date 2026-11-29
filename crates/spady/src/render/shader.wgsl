// Flat-colour rendering for Spady: one colour per block ID plus a fixed
// directional light so the block shapes read as 3D.

struct Camera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: Camera;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) block_id: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
};

// Direction the sunlight travels from, in world space.
const LIGHT_DIRECTION: vec3<f32> = vec3<f32>(0.35, 0.9, 0.25);
// Fraction of the light a surface receives when facing away from the sun.
const AMBIENT: f32 = 0.25;

fn block_color(id: u32) -> vec3<f32> {
    if (id == 1u) {
        return vec3<f32>(0.55, 0.55, 0.55); // stone
    }
    if (id == 2u) {
        return vec3<f32>(0.45, 0.30, 0.18); // dirt
    }
    if (id == 3u) {
        return vec3<f32>(0.25, 0.65, 0.25); // grass block
    }
    if (id == 4u) {
        return vec3<f32>(0.20, 0.45, 0.85); // water
    }
    return vec3<f32>(1.0, 0.0, 1.0); // anything unmapped
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.normal = in.normal;
    out.color = block_color(in.block_id);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let light = normalize(LIGHT_DIRECTION);
    let lambert = max(dot(normalize(in.normal), light), 0.0);
    let shade = AMBIENT + (1.0 - AMBIENT) * lambert;
    return vec4<f32>(in.color * shade, 1.0);
}
