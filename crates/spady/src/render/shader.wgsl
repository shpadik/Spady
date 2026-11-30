// Flat-colour rendering for Spady: one colour per block ID plus a fixed
// directional light so the block shapes read as 3D.
//
// Lighting is evaluated per vertex, not per fragment. A greedy quad has one
// normal and one block colour, so every fragment of it would repeat exactly the
// same arithmetic; doing it once per corner instead leaves the fragment shader
// with nothing but a write, which is what a phone's fill rate wants.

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
    @location(0) color: vec3<f32>,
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
    if (id == 5u) {
        return vec3<f32>(0.30, 0.30, 0.35); // deepslate
    }
    if (id == 6u) {
        return vec3<f32>(0.70, 0.70, 0.70); // andesite
    }
    if (id == 7u) {
        return vec3<f32>(0.40, 0.25, 0.10); // oak log
    }
    if (id == 8u) {
        return vec3<f32>(0.10, 0.40, 0.10); // oak leaves
    }
    // Anything unmapped: neutral grey rather than magenta, so an unknown block
    // reads as a normal surface instead of flooding the screen with a colour
    // that looks like a rendering bug.
    return vec3<f32>(0.5, 0.5, 0.5);
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4<f32>(in.position, 1.0);
    // Normals arrive unit length from the mesher; normalizing again is cheap
    // here and keeps a hand-built mesh from shading wrongly.
    let lambert = max(dot(normalize(in.normal), normalize(LIGHT_DIRECTION)), 0.0);
    let shade = AMBIENT + (1.0 - AMBIENT) * lambert;
    out.color = block_color(in.block_id) * shade;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
