//! Renders one frame of the real game offscreen and writes the pixels to a
//! file, so the renderer can be looked at without a phone, a display, or a GPU.
//!
//! It runs the shipping code: the same world loader, the same spawn rule, the
//! same physics body, and the same pipeline, camera uniform and HUD passes. Only
//! the surface is replaced by an offscreen texture (see
//! [`spady::render::Renderer::new_headless`]). Under a software Vulkan driver
//! such as Mesa's lavapipe this works in a plain container.
//!
//! By default the frame is rasterized on the CPU with the same flat-shaded
//! block colours, depth test and camera matrix as the real pipeline, so it also
//! works where no GPU driver does (a container, or Mesa's software Vulkan
//! failing on an Android kernel). `--gpu` runs the real wgpu pipeline into an
//! offscreen texture when a driver is available.
//!
//! Usage:
//!
//! ```text
//! cargo run --example shot -- <world> <out.rgba> [options]
//!
//!   --size WxH       image size, default 1280x720
//!   --ground         start at the spawn point instead of the world centre
//!   --at X Y Z       camera eye position in blocks
//!   --look YAW PITCH camera angles in degrees, default 0 -15
//!   --ticks N        step the physics N times before drawing, default 0
//!   --fps F          number the HUD shows, default 240
//!   --hand STATE     idle (default), walk, attack, or none
//!   --hand-time S    seconds of swinging or walking, default 0.6
//!   --no-physics     leave the body at the camera position
//!   --gpu            draw with wgpu instead of the CPU rasterizer
//! ```
//!
//! The hand comes from the same rig and skin the game uses, through
//! [`spady::hand::HandAssets`], is posed by the same Bedrock 1.12 rules, and is
//! drawn here with the same projection and texture sampling, so a frame shows
//! the arm the phone would show.
//!
//! The output is raw RGBA, one row after another, top row first; convert it
//! with `scripts/rgba-to-png.py`.

use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use glam::{Mat4, Vec2, Vec3, Vec4};
use spady::hand::{swing::SWING_SECONDS, HandAssets, HandPose, Mesh, TextureData, Walk};
use spady::physics::{Body, Collision};
use spady::player::{Player, EYE_HEIGHT};
use spady::render::{Renderer, RgbaImage, WorldBounds};
use spady_world::MeshVertex;

/// What the command line asked for.
struct Options {
    world: PathBuf,
    output: PathBuf,
    width: u32,
    height: u32,
    start: Start,
    yaw: f32,
    pitch: f32,
    ticks: u32,
    fps: f32,
    physics_drives_camera: bool,
    gpu: bool,
    /// Which hand state to draw, or `None` for a frame without the arm.
    hand: Option<HandState>,
    /// Seconds into the swing or the walk.
    hand_time: f32,
}

/// Which pose the preview gives the arm.
#[derive(Clone, Copy, PartialEq)]
enum HandState {
    /// The arm at rest, the anchor Bedrock uses.
    Idle,
    /// The same arm under the walk bob.
    Walk,
    /// Part way through an attack swing.
    Attack,
}

/// The arm's pose and the bob it rides, for a preview frame.
fn hand_state(hand: Option<HandState>, time: f32) -> (HandPose, Mat4) {
    match hand {
        None | Some(HandState::Idle) => (HandPose::default(), Mat4::IDENTITY),
        Some(HandState::Walk) => {
            // `time` seconds of walking, at the speed a walk settles to.
            let mut walk = Walk::default();
            let ticks = (time / spady::physics::TICK_SECONDS).round().max(1.0) as u32;
            for _ in 0..ticks {
                walk.tick(Vec3::new(0.0, 0.0, -0.2), true);
            }
            (HandPose::default(), walk.matrix())
        }
        Some(HandState::Attack) => (
            HandPose {
                swing: (time / SWING_SECONDS).clamp(0.0, 1.0),
                equip: 1.0,
            },
            Mat4::IDENTITY,
        ),
    }
}

/// Where the camera begins.
enum Start {
    /// A fixed eye position.
    At(Vec3),
    /// The same spawn the game uses: on the ground, near the middle of the build.
    Spawn,
    /// The centre of the world's bounding box, up high.
    Centre,
}

fn main() -> ExitCode {
    spady::init_logging();
    let Some(options) = parse_args() else {
        return ExitCode::from(2);
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(options: &Options) -> Result<(), String> {
    let world_path = options.world.clone();
    let mut world = spady::spawn_load(vec![world_path])
        .recv()
        .map_err(|error| format!("the loader thread ended: {error}"))??;

    let (vertices, indices) = spady::flatten(&mut world.mesh);
    let bounds = WorldBounds::of(&vertices);
    println!(
        "{} chunks, {} vertices, {} indices, bounds {:?}..{:?}",
        world.mesh.chunks.len(),
        vertices.len(),
        indices.len(),
        bounds.min,
        bounds.max
    );

    let eye = match options.start {
        Start::At(position) => position,
        Start::Centre => bounds.center() + Vec3::Y * 20.0,
        Start::Spawn => spady::spawn_point(&world.collision, bounds) + Vec3::Y * EYE_HEIGHT,
    };

    let mut player = Player::new(eye);
    player.yaw = options.yaw.to_radians();
    player.pitch = options.pitch.to_radians();
    let mut body = Body::new(eye - Vec3::Y * EYE_HEIGHT);

    if options.ticks > 0 {
        settle(
            &mut body,
            &mut player,
            &world.collision,
            options.ticks,
            options.physics_drives_camera,
        );
    }
    println!(
        "camera at {:?} yaw {} pitch {}",
        player.position, player.yaw, player.pitch
    );
    report_box(&body, &world.collision);

    let hand_assets = HandAssets::embedded();
    let arm = &hand_assets.rig.bones[hand_assets.rig.arm];
    println!(
        "hand: bone {} pivot {:?}, {} boxes, UV {:?}, skin {}x{}",
        arm.name,
        arm.pivot,
        arm.cubes.len(),
        arm.cubes.first().map(|cube| cube.uv),
        hand_assets.texture.width,
        hand_assets.texture.height
    );
    println!(
        "hand: {} vertices, {} triangles",
        hand_assets.mesh.vertices.len(),
        hand_assets.mesh.indices.len() / 3
    );
    let (pose, motion) = hand_state(options.hand, options.hand_time);
    println!(
        "hand at {:.2}s: swing {:.2}, equip {:.2}, bob {:?}",
        options.hand_time,
        pose.swing,
        pose.equip,
        motion.transform_point3(Vec3::ZERO)
    );

    let view_projection = player.view_projection(options.width, options.height);
    let projection = spady::hand::hand_projection(options.width, options.height);
    let head_pitch = player.pitch;
    let image = if options.gpu {
        let mut renderer = Renderer::new_headless(options.width, options.height, &hand_assets)
            .map_err(|error| format!("could not start the headless renderer: {error}"))?;
        renderer.set_geometry(&vertices, &indices);
        renderer.set_fps(options.fps);
        renderer.set_view(view_projection);
        renderer.set_hand(projection, pose, motion, head_pitch);
        renderer.render_to_rgba()?
    } else {
        println!("rasterizing {} triangles on the CPU", indices.len() / 3);
        // The arm is posed on the CPU first, exactly as the renderer does, so
        // the preview draws the code path that ships.
        let posed = options
            .hand
            .map(|_| hand_assets.posed(pose, motion, head_pitch));
        let hand = posed.as_ref().map(|mesh| HandFrame {
            mesh,
            texture: &hand_assets.texture,
            projection,
        });
        render_cpu(
            &vertices,
            &indices,
            view_projection,
            hand,
            options.width,
            options.height,
        )
    };
    let mut file = File::create(&options.output)
        .map_err(|error| format!("could not create {}: {error}", options.output.display()))?;
    file.write_all(&image.pixels)
        .map_err(|error| format!("could not write {}: {error}", options.output.display()))?;
    println!(
        "wrote {} ({}x{}, {} bytes)",
        options.output.display(),
        image.width,
        image.height,
        image.pixels.len()
    );
    Ok(())
}

/// Prints whether the player's box would intersect a block.
///
/// A spawn inside solid rock is the kind of bug that looks like "nothing is on
/// screen" on a device, so the harness states it outright.
fn report_box(body: &Body, collision: &Collision) {
    let feet = body.feet;
    let inside = body.collides_at(feet, collision);
    println!(
        "player box at {:?}: {}",
        feet,
        if inside { "INSIDE A BLOCK" } else { "clear" }
    );
    let half = 0.3_f32;
    let min = (feet.x - half).floor() as i32;
    let max = (feet.x + half).floor() as i32;
    let zmin = (feet.z - half).floor() as i32;
    let zmax = (feet.z + half).floor() as i32;
    let floor = feet.y.floor() as i32;
    let ceilings = [floor, floor + 1, floor + 2, floor + 3];
    for y in ceilings {
        let solid: Vec<String> = (min..=max)
            .flat_map(|x| (zmin..=zmax).map(move |z| (x, z)))
            .filter(|&(x, z)| collision.is_solid(x, y, z))
            .map(|(x, z)| format!("{x},{y},{z}"))
            .collect();
        if !solid.is_empty() {
            println!("  solid at y {y}: {}", solid.join(" "));
        }
    }
}

/// Steps the physics with no input, so a player spawned in the air falls and
/// lands exactly as it would on the phone.
fn settle(body: &mut Body, player: &mut Player, collision: &Collision, ticks: u32, drive: bool) {
    let before = body.feet;
    for _ in 0..ticks {
        body.tick(player, Vec2::ZERO, false, false, collision);
    }
    println!(
        "after {} ticks: feet {:?} (was {:?})",
        ticks, body.feet, before
    );
    if drive {
        player.position = body.eye_position();
    }
}

/// The hand to draw in a CPU frame.
struct HandFrame<'a> {
    /// The arm's subtree, already posed into camera space.
    mesh: &'a Mesh,
    texture: &'a TextureData,
    projection: Mat4,
}

/// Draws the mesh on the CPU into an image.
///
/// This mirrors `render/shader.wgsl` — the same block palette, the same single
/// directional light, the same depth test and the same camera matrix — because
/// the point is to see what the pipeline would put on screen in places where no
/// GPU driver runs. It is a preview, not the renderer: a bug inside wgpu itself
/// would not show up here.
fn render_cpu(
    vertices: &[MeshVertex],
    indices: &[u32],
    view_projection: Mat4,
    hand: Option<HandFrame<'_>>,
    width: u32,
    height: u32,
) -> RgbaImage {
    const CLEAR: [f32; 3] = [0.08, 0.08, 0.09];
    const AMBIENT: f32 = 0.25;

    let width = width.max(1) as usize;
    let height = height.max(1) as usize;
    let mut colour = vec![CLEAR; width * height];
    // Depth holds 1/w, which is the one quantity that interpolates linearly in
    // screen space; a larger value means nearer.
    let mut depth = vec![0.0_f32; width * height];

    let light = Vec3::new(0.35, 0.9, 0.25).normalize();

    for triangle in indices.chunks_exact(3) {
        let corners = [
            vertices[triangle[0] as usize],
            vertices[triangle[1] as usize],
            vertices[triangle[2] as usize],
        ];
        let clip = corners.map(|corner| view_projection * corner.position.extend(1.0));

        let lambert = corners[0].normal.normalize().dot(light).max(0.0);
        let shade = AMBIENT + (1.0 - AMBIENT) * lambert;
        let base = block_color(corners[0].block_id);
        let shaded = base * shade;

        for piece in clip_near(&clip) {
            for fan in 1..piece.len() - 1 {
                draw_triangle(
                    [piece[0], piece[fan], piece[fan + 1]],
                    shaded,
                    width,
                    height,
                    &mut colour,
                    &mut depth,
                );
            }
        }
    }

    // The hand pass runs after the world and clears the depth buffer, which is
    // what puts the arm in front of a wall the player is touching.
    if let Some(frame) = hand {
        draw_hand_cpu(&frame, width, height, &mut colour);
    }

    let mut pixels = Vec::with_capacity(width * height * 4);
    for c in colour {
        pixels.push(encode_srgb(c[0]));
        pixels.push(encode_srgb(c[1]));
        pixels.push(encode_srgb(c[2]));
        pixels.push(255);
    }
    RgbaImage {
        width: width as u32,
        height: height as u32,
        pixels,
    }
}

/// Draws the first-person arm the way `render/hand.wgsl` does: same camera-space
/// vertices, same projection, same texture and the same key light.
fn draw_hand_cpu(frame: &HandFrame, width: usize, height: usize, colour: &mut [[f32; 3]]) {
    const AMBIENT: f32 = 0.62;

    let projection = frame.projection;
    let light = Vec3::new(-0.35, 0.55, -0.75).normalize();
    // A fresh buffer: the hand's own pass clears depth before it draws.
    let mut depth = vec![0.0_f32; width * height];

    for triangle in frame.mesh.indices.chunks_exact(3) {
        let corners = [0_usize, 1, 2].map(|slot| frame.mesh.vertices[triangle[slot] as usize]);
        // The normal is already in camera space, flipped where the mirror
        // reversed the face, so the shader's lambert is all that is left.
        let normal = Vec3::from(corners[0].normal).normalize_or_zero();
        let shade = AMBIENT + (1.0 - AMBIENT) * normal.dot(light).max(0.0);
        let points = corners.map(|corner| ClipVertex {
            clip: projection * Vec3::from(corner.position).extend(1.0),
            uv: corner.uv,
        });

        let piece = clip_near_uv(points);
        for fan in 1..piece.len().saturating_sub(1) {
            draw_textured_triangle(
                [piece[0], piece[fan], piece[fan + 1]],
                shade,
                frame.texture,
                width,
                height,
                colour,
                &mut depth,
            );
        }
    }
}

/// A clip-space point with the texture coordinate that belongs to it.
#[derive(Clone, Copy)]
struct ClipVertex {
    clip: Vec4,
    uv: [f32; 2],
}

/// Clips a triangle against the near plane, interpolating texture coordinates.
fn clip_near_uv(points: [ClipVertex; 3]) -> Vec<ClipVertex> {
    let mut inside = Vec::with_capacity(4);
    for index in 0..3 {
        let current = points[index];
        let next = points[(index + 1) % 3];
        let current_in = current.clip.z >= 0.0;
        let next_in = next.clip.z >= 0.0;
        if current_in {
            inside.push(current);
        }
        if current_in != next_in {
            let t = current.clip.z / (current.clip.z - next.clip.z);
            inside.push(ClipVertex {
                clip: current.clip + (next.clip - current.clip) * t,
                uv: [
                    current.uv[0] + (next.uv[0] - current.uv[0]) * t,
                    current.uv[1] + (next.uv[1] - current.uv[1]) * t,
                ],
            });
        }
    }
    inside
}

/// Rasterizes one textured, shaded triangle with perspective-correct UVs.
fn draw_textured_triangle(
    points: [ClipVertex; 3],
    shade: f32,
    texture: &TextureData,
    width: usize,
    height: usize,
    colour: &mut [[f32; 3]],
    depth: &mut [f32],
) {
    let mut screen = [(0.0_f32, 0.0_f32, 0.0_f32, [0.0_f32; 2]); 3];
    for (slot, point) in screen.iter_mut().zip(points) {
        if point.clip.w <= 0.0 {
            return;
        }
        let inverse_w = 1.0 / point.clip.w;
        let ndc = point.clip.truncate() * inverse_w;
        *slot = (
            (ndc.x * 0.5 + 0.5) * width as f32,
            (0.5 - ndc.y * 0.5) * height as f32,
            inverse_w,
            point.uv,
        );
    }

    let area = (screen[1].0 - screen[0].0) * (screen[2].1 - screen[0].1)
        - (screen[2].0 - screen[0].0) * (screen[1].1 - screen[0].1);
    if area.abs() < 1e-6 {
        return;
    }

    let min_x = screen
        .iter()
        .map(|p| p.0)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let max_x = (screen
        .iter()
        .map(|p| p.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(width as f32)) as usize;
    let min_y = screen
        .iter()
        .map(|p| p.1)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let max_y = (screen
        .iter()
        .map(|p| p.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(height as f32)) as usize;

    for y in min_y..max_y {
        for x in min_x..max_x {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let w0 = ((screen[1].0 - px) * (screen[2].1 - py)
                - (screen[2].0 - px) * (screen[1].1 - py))
                / area;
            let w1 = ((screen[2].0 - px) * (screen[0].1 - py)
                - (screen[0].0 - px) * (screen[2].1 - py))
                / area;
            let w2 = 1.0 - w0 - w1;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }
            let inverse_w = w0 * screen[0].2 + w1 * screen[1].2 + w2 * screen[2].2;
            let index = y * width + x;
            if inverse_w <= depth[index] {
                continue;
            }
            depth[index] = inverse_w;

            let u = (w0 * screen[0].3[0] * screen[0].2
                + w1 * screen[1].3[0] * screen[1].2
                + w2 * screen[2].3[0] * screen[2].2)
                / inverse_w;
            let v = (w0 * screen[0].3[1] * screen[0].2
                + w1 * screen[1].3[1] * screen[1].2
                + w2 * screen[2].3[1] * screen[2].2)
                / inverse_w;
            let texel = texture.texel(u, v);
            if texel[3] < 26 {
                // The shader discards transparent skin texels too.
                continue;
            }
            colour[index] = [
                decode_srgb(texel[0]) * shade,
                decode_srgb(texel[1]) * shade,
                decode_srgb(texel[2]) * shade,
            ];
        }
    }
}

/// sRGB byte to linear, matching what sampling an sRGB texture does.
fn decode_srgb(value: u8) -> f32 {
    let value = f32::from(value) / 255.0;
    if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Splits a triangle against the near plane (`z >= 0` in clip space), which is
/// the only plane that can put a vertex behind the camera and make projection
/// produce nonsense.
fn clip_near(clip: &[glam::Vec4; 3]) -> Vec<Vec<glam::Vec4>> {
    let mut inside: Vec<glam::Vec4> = Vec::with_capacity(4);
    for index in 0..3 {
        let current = clip[index];
        let next = clip[(index + 1) % 3];
        let current_in = current.z >= 0.0;
        let next_in = next.z >= 0.0;
        if current_in {
            inside.push(current);
        }
        if current_in != next_in {
            let t = current.z / (current.z - next.z);
            inside.push(current + (next - current) * t);
        }
    }
    if inside.len() < 3 {
        return Vec::new();
    }
    vec![inside]
}

/// Rasterizes one already-clipped, already-shaded triangle.
fn draw_triangle(
    clip: [glam::Vec4; 3],
    shaded: Vec3,
    width: usize,
    height: usize,
    colour: &mut [[f32; 3]],
    depth: &mut [f32],
) {
    let mut screen = [(0.0_f32, 0.0_f32, 0.0_f32); 3];
    for (slot, point) in screen.iter_mut().zip(clip) {
        if point.w <= 0.0 {
            return;
        }
        let inverse_w = 1.0 / point.w;
        let ndc = point.truncate() * inverse_w;
        *slot = (
            (ndc.x * 0.5 + 0.5) * width as f32,
            (0.5 - ndc.y * 0.5) * height as f32,
            inverse_w,
        );
    }

    let area = (screen[1].0 - screen[0].0) * (screen[2].1 - screen[0].1)
        - (screen[2].0 - screen[0].0) * (screen[1].1 - screen[0].1);
    if area.abs() < 1e-6 {
        return;
    }

    let min_x = screen
        .iter()
        .map(|p| p.0)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let max_x = (screen
        .iter()
        .map(|p| p.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(width as f32)) as usize;
    let min_y = screen
        .iter()
        .map(|p| p.1)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let max_y = (screen
        .iter()
        .map(|p| p.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(height as f32)) as usize;

    for y in min_y..max_y {
        for x in min_x..max_x {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let w0 = ((screen[1].0 - px) * (screen[2].1 - py)
                - (screen[2].0 - px) * (screen[1].1 - py))
                / area;
            let w1 = ((screen[2].0 - px) * (screen[0].1 - py)
                - (screen[0].0 - px) * (screen[2].1 - py))
                / area;
            let w2 = 1.0 - w0 - w1;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }
            let inverse_w = w0 * screen[0].2 + w1 * screen[1].2 + w2 * screen[2].2;
            let index = y * width + x;
            if inverse_w <= depth[index] {
                continue;
            }
            depth[index] = inverse_w;
            colour[index] = [shaded.x, shaded.y, shaded.z];
        }
    }
}

/// The block palette from `render/shader.wgsl`.
fn block_color(id: u32) -> Vec3 {
    match id {
        1 => Vec3::new(0.55, 0.55, 0.55),
        2 => Vec3::new(0.45, 0.30, 0.18),
        3 => Vec3::new(0.25, 0.65, 0.25),
        4 => Vec3::new(0.20, 0.45, 0.85),
        5 => Vec3::new(0.30, 0.30, 0.35),
        6 => Vec3::new(0.70, 0.70, 0.70),
        7 => Vec3::new(0.40, 0.25, 0.10),
        8 => Vec3::new(0.10, 0.40, 0.10),
        _ => Vec3::splat(0.5),
    }
}

/// Linear to sRGB, as the sRGB surface does on the way to the display.
fn encode_srgb(value: f32) -> u8 {
    let value = value.clamp(0.0, 1.0);
    let encoded = if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round() as u8
}

fn parse_args() -> Option<Options> {
    let mut args = env::args().skip(1);
    let world = PathBuf::from(args.next()?);
    let output = PathBuf::from(args.next()?);
    let mut options = Options {
        world,
        output,
        width: 1280,
        height: 720,
        start: Start::Centre,
        yaw: 0.0,
        pitch: -15.0,
        ticks: 0,
        fps: 240.0,
        physics_drives_camera: true,
        gpu: false,
        hand: Some(HandState::Idle),
        hand_time: 0.6,
    };

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--size" => {
                let size = args.next()?;
                let (width, height) = size.split_once('x')?;
                options.width = width.parse().ok()?;
                options.height = height.parse().ok()?;
            }
            "--at" => {
                let x = args.next()?.parse().ok()?;
                let y = args.next()?.parse().ok()?;
                let z = args.next()?.parse().ok()?;
                options.start = Start::At(Vec3::new(x, y, z));
            }
            "--ground" => options.start = Start::Spawn,
            "--look" => {
                options.yaw = args.next()?.parse().ok()?;
                options.pitch = args.next()?.parse().ok()?;
            }
            "--ticks" => options.ticks = args.next()?.parse().ok()?,
            "--fps" => options.fps = args.next()?.parse().ok()?,
            "--hand" => {
                let state = args.next()?;
                options.hand = match state.as_str() {
                    "idle" => Some(HandState::Idle),
                    "walk" => Some(HandState::Walk),
                    "attack" => Some(HandState::Attack),
                    "none" => None,
                    other => {
                        eprintln!("unknown hand state: {other}");
                        return None;
                    }
                };
                if options.hand == Some(HandState::Attack) {
                    // Part way into the swing, where the arm is at its most swung.
                    options.hand_time = 0.12;
                }
            }
            "--hand-time" => options.hand_time = args.next()?.parse().ok()?,
            "--no-physics" => options.physics_drives_camera = false,
            "--gpu" => options.gpu = true,
            other => {
                eprintln!("unknown option: {other}");
                return None;
            }
        }
    }
    Some(options)
}
