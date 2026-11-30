//! The first-person hand: Mojang's model, skin and animation files, compiled
//! into the binary and played in the corner of the screen.
//!
//! # The three files
//!
//! The hand is described by Mojang's data rather than by hand-written numbers:
//!
//! * `humanoid.custom.geo.json` - the arm's box, shoulder pivot and UVs
//!   ([`geometry`]);
//! * `steve.png` - the 64x64 skin those UVs point into;
//! * `player_firstperson.animation.json` - the idle, walk and attack keyframes
//!   ([`animation`]).
//!
//! They are pulled in with `include_str!` and `include_bytes!`, so the shipped
//! binary always has them: no data directory to find, no file to lose on a
//! device, and no fallback arm to silently replace the real one.
//!
//! # Space
//!
//! Geometry is meshed in *model space*: sixteenths of a block, `+Y` up, the
//! player facing `-Z`, and the arm's own origin at its shoulder pivot.
//! [`model_matrix`] then places that space in front of the camera, which is what
//! makes the arm follow the view without any view matrix of its own.
//!
//! The base transform places the arm's shoulder pivot at
//! `(0.5, -0.5, -0.8)` in front of the camera, yaws it `-45` degrees and scales
//! it up by `1.5`. The animation is applied inside it, so a keyframe moves the
//! arm within the hand's own space rather than in world space.
//!
//! [`hand_projection`] is the projection the hand is drawn with: its own field
//! of view and its own near plane, so the arm's framing does not depend on the
//! world camera's clipping distances.

pub mod animation;
pub mod geometry;
pub mod molang;

use glam::{EulerRot, Mat4, Quat, Vec3};

pub use animation::{AnimState, Animator, Clips, Pose};
pub use geometry::{ArmBox, HandMesh, HandVertex, UNIT};

/// The arm's model, exactly as Mojang ships it.
const GEOMETRY_JSON: &str =
    include_str!("../../../../minecraftassets/models/entity/humanoid.custom.geo.json");

/// The first-person keyframes, exactly as Mojang ships them.
const ANIMATION_JSON: &str =
    include_str!("../../../../minecraftassets/animations/player_firstperson.animation.json");

/// The skin the arm's UVs were painted against.
const SKIN_PNG: &[u8] = include_bytes!("../../../../minecraftassets/textures/entity/steve.png");

/// Where the arm's shoulder pivot sits in camera space, in blocks.
///
/// Camera space looks down `-Z` with `+X` to the right and `+Y` up, so this is
/// in front of the eye, to the right of it, and below it: the corner a
/// first-person hand belongs in. Close enough that the arm is large on screen,
/// and low enough that its shoulder sits near the bottom edge the way
/// Minecraft's does.
pub const BASE_TRANSLATE: Vec3 = Vec3::new(0.5, -0.5, -0.8);

/// Yaw applied to the whole hand, in radians: `-45` degrees, the angle Minecraft
/// turns the right arm by so the player sees the side of it rather than the
/// back of their own hand.
pub const BASE_YAW: f32 = -std::f32::consts::FRAC_PI_4;

/// Size of the whole hand relative to its model.
///
/// The model is measured in sixteenths of a block, so an unscaled arm is only
/// a third of a block tall; it is blown up here until it fills the corner the
/// way a first-person viewmodel should.
pub const BASE_SCALE: f32 = 1.5;

/// Vertical field of view of the hand's own projection, in degrees.
pub const HAND_FOV_DEGREES: f32 = 70.0;

/// Near plane of the hand's projection. Much closer than the world camera's,
/// because the arm sits a fraction of a block from the eye.
pub const HAND_NEAR: f32 = 0.05;

/// Far plane of the hand's projection. Nothing in the hand is further away than
/// a block, so a short distance keeps every bit of depth precision for the arm.
pub const HAND_FAR: f32 = 100.0;

/// The skin, as plain RGBA bytes ready to be uploaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureData {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes, top row first.
    pub pixels: Vec<u8>,
}

impl TextureData {
    /// Decodes the embedded skin.
    ///
    /// # Panics
    ///
    /// Panics when the compiled-in PNG cannot be decoded, which can only happen
    /// if the file in `minecraftassets` is replaced with a broken one: there is
    /// no file to fall back to, and a hand with no texture is not worth drawing.
    fn embedded() -> Self {
        let image = image::load_from_memory(SKIN_PNG)
            .expect("the embedded steve.png must decode as an image")
            .into_rgba8();
        let (width, height) = image.dimensions();
        assert!(
            width > 0 && height > 0,
            "the embedded skin must not be empty"
        );
        Self {
            width,
            height,
            pixels: image.into_raw(),
        }
    }

    /// A texel, clamped to the edge.
    ///
    /// Used by the CPU preview in `examples/shot.rs`, so a screenshot samples the
    /// same skin the GPU would.
    #[must_use]
    pub fn texel(&self, u: f32, v: f32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 {
            return [255, 255, 255, 255];
        }
        let x = ((u * self.width as f32) as i64).clamp(0, self.width as i64 - 1) as usize;
        let y = ((v * self.height as f32) as i64).clamp(0, self.height as i64 - 1) as usize;
        let index = (y * self.width as usize + x) * 4;
        match self.pixels.get(index..index + 4) {
            Some(texel) => [texel[0], texel[1], texel[2], texel[3]],
            None => [255, 255, 255, 255],
        }
    }
}

/// Everything the hand needs, decoded once from the embedded files.
#[derive(Clone, Debug)]
pub struct HandAssets {
    /// The arm box, in model space, relative to the shoulder pivot.
    pub mesh: HandMesh,
    /// The skin.
    pub texture: TextureData,
    /// The idle, walk and attack clips.
    pub clips: Clips,
    /// The arm the mesh was built from, so the harness can report its size.
    pub arm: ArmBox,
}

impl HandAssets {
    /// The hand, from the files compiled into the binary.
    ///
    /// # Panics
    ///
    /// Panics when the embedded geometry or skin is unusable. Both are checked
    /// by this module's tests, so a panic here means the build itself is broken
    /// and drawing a substitute arm would only hide it.
    #[must_use]
    pub fn embedded() -> Self {
        let arm = geometry::parse_geometry(GEOMETRY_JSON, geometry::ARM_BONE)
            .expect("the embedded humanoid.custom.geo.json must contain the right arm");
        let texture = TextureData::embedded();
        let clips = Clips::from_json(ANIMATION_JSON);
        log::info!(
            "Hand: bone {:?}, pivot {:?}, box {:?} at {:?}, skin {}x{}",
            arm.bone,
            arm.pivot,
            arm.cube.size,
            arm.cube.origin,
            texture.width,
            texture.height
        );
        Self {
            mesh: arm.mesh(),
            texture,
            clips,
            arm,
        }
    }
}

impl Default for HandAssets {
    fn default() -> Self {
        Self::embedded()
    }
}

/// The projection the hand is drawn with, for a `width` x `height` viewport.
///
/// Deliberately not the world camera's projection: the arm needs its own near
/// plane (it is centimetres from the eye) and a fixed field of view, so changing
/// the world's clipping distances cannot crop or warp the hand.
#[must_use]
pub fn hand_projection(width: u32, height: u32) -> Mat4 {
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    // `perspective_rh` maps depth to wgpu's 0..1 clip range, unlike the OpenGL
    // variant which expects -1..1.
    Mat4::perspective_rh(HAND_FOV_DEGREES.to_radians(), aspect, HAND_NEAR, HAND_FAR)
}

/// Removes `//` and `/* */` comments from a JSON document.
///
/// Mojang's model and animation files are JSON *with comments*, and `serde_json`
/// rejects a `//` outright. Stripping them before parsing is what lets the real
/// files load at all. Text inside a string is left alone, including a `//` in
/// it, and newlines are kept so a parse error still points at the right line.
pub(crate) fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut characters = source.chars().peekable();
    let mut in_string = false;
    let mut escaped = false;
    while let Some(character) = characters.next() {
        if in_string {
            out.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
            continue;
        }
        match character {
            '"' => {
                in_string = true;
                out.push(character);
            }
            '/' => match characters.peek() {
                Some('/') => {
                    while characters.peek().is_some_and(|next| *next != '\n') {
                        characters.next();
                    }
                }
                Some('*') => {
                    characters.next();
                    let mut previous = '\0';
                    for next in characters.by_ref() {
                        if previous == '*' && next == '/' {
                            break;
                        }
                        previous = next;
                    }
                }
                _ => out.push(character),
            },
            _ => out.push(character),
        }
    }
    out
}

/// The matrix that places the arm in front of the camera.
///
/// Translation, then the `-45` degree yaw, then the uniform scale, with the
/// animation innermost so a keyframe moves the arm within the hand's own space
/// rather than in world space. Rotation order inside the animation is X, then Y,
/// then Z, the order the model format lists them in.
#[must_use]
pub fn model_matrix(pose: &Pose) -> Mat4 {
    let animated = Mat4::from_translation(pose.position * UNIT)
        * Mat4::from_euler(
            EulerRot::XYZ,
            pose.rotation.x.to_radians(),
            pose.rotation.y.to_radians(),
            pose.rotation.z.to_radians(),
        )
        * Mat4::from_scale(pose.scale);

    Mat4::from_translation(BASE_TRANSLATE)
        * Mat4::from_quat(Quat::from_euler(EulerRot::YXZ, BASE_YAW, 0.0, 0.0))
        * Mat4::from_scale(Vec3::splat(BASE_SCALE))
        * animated
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_4;

    #[test]
    fn the_base_transform_is_the_viewmodel_one() {
        assert_eq!(BASE_TRANSLATE, Vec3::new(0.5, -0.5, -0.8));
        assert!((BASE_YAW + FRAC_PI_4).abs() < 1e-6, "yaw is -45 degrees");
        assert!((BASE_SCALE - 1.5).abs() < 1e-6);
        assert_eq!((HAND_FOV_DEGREES, HAND_NEAR, HAND_FAR), (70.0, 0.05, 100.0));
    }

    #[test]
    fn the_shoulder_pivot_lands_on_the_base_translate() {
        let model = model_matrix(&Pose::default());
        let origin = model.transform_point3(Vec3::ZERO);
        assert!((origin - BASE_TRANSLATE).length() < 1e-5, "{origin:?}");
        let x_axis = model.transform_vector3(Vec3::X);
        assert!((x_axis.length() - BASE_SCALE).abs() < 1e-5, "{x_axis:?}");
    }

    #[test]
    fn an_animation_rotation_moves_the_arm_around_its_pivot() {
        let rest = model_matrix(&Pose::default());
        let swung = model_matrix(&Pose {
            rotation: Vec3::new(-60.0, 0.0, 0.0),
            ..Pose::default()
        });
        // The pivot itself does not move when the bone rotates.
        let pivot = Vec3::ZERO;
        assert!((rest.transform_point3(pivot) - swung.transform_point3(pivot)).length() < 1e-5);
        // A point down the arm does.
        let hand = Vec3::new(0.0, -0.25, 0.0);
        let moved = (rest.transform_point3(hand) - swung.transform_point3(hand)).length();
        assert!(moved > 0.05, "the hand moved only {moved}");
    }

    #[test]
    fn the_geometry_is_the_vanilla_right_arm() {
        let assets = HandAssets::embedded();
        assert_eq!(assets.arm.bone, "rightArm");
        // The shoulder pivot, not the centre of the box.
        assert_eq!(assets.arm.pivot, Vec3::new(-5.0, 22.0, 0.0));
        assert_eq!(assets.arm.cube.size, [4.0, 12.0, 4.0]);
        assert_eq!(assets.arm.cube.uv, [40.0, 16.0]);
        assert_eq!(assets.mesh.vertices.len(), 24);
        assert_eq!(assets.mesh.indices.len(), 36);
    }

    #[test]
    fn the_mesh_hangs_from_the_pivot() {
        // The box runs from y 12 to 24 in model units with the pivot at 22, so
        // the arm extends ten sixteenths below the shoulder and two above it.
        let mesh = HandAssets::embedded().mesh;
        let min = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position[1])
            .fold(f32::MAX, f32::min);
        let max = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position[1])
            .fold(f32::MIN, f32::max);
        assert!((min - -10.0 * UNIT).abs() < 1e-6, "{min}");
        assert!((max - 2.0 * UNIT).abs() < 1e-6, "{max}");
    }

    #[test]
    fn the_skin_is_the_embedded_steve_png() {
        let assets = HandAssets::embedded();
        assert_eq!((assets.texture.width, assets.texture.height), (64, 64));
        assert_eq!(assets.texture.pixels.len(), 64 * 64 * 4);
        // A painted skin, not a synthetic flat colour.
        let first = &assets.texture.pixels[0..4];
        assert!(
            assets
                .texture
                .pixels
                .chunks_exact(4)
                .any(|texel| texel != first),
            "the skin is one flat colour"
        );
    }

    #[test]
    fn the_animation_file_classifies_the_vanilla_clips() {
        let clips = HandAssets::embedded().clips;
        // The real file has a first-person swing; without it a tap would do
        // nothing visible.
        let attack = clips.of(AnimState::Attack);
        let mut animator = Animator::new();
        animator.play(AnimState::Attack, attack.length * 0.5);
        let pose = animator.pose(&clips);
        assert!(
            pose.rotation.length() > 1.0,
            "the attack clip must rotate the arm: {pose:?}"
        );
    }

    #[test]
    fn the_arm_is_in_front_of_the_camera_and_on_screen() {
        let assets = HandAssets::embedded();
        let projection = hand_projection(1280, 720);
        let model = model_matrix(&Pose::default());
        let mut on_screen = 0;
        for vertex in &assets.mesh.vertices {
            let clip = projection * model * Vec3::from(vertex.position).extend(1.0);
            assert!(clip.w > 0.0, "a corner is behind the camera: {clip:?}");
            let ndc = clip.truncate() / clip.w;
            assert!(
                (0.0..=1.0).contains(&ndc.z),
                "a corner is outside the hand's near/far range: {ndc:?}"
            );
            if ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 {
                on_screen += 1;
            }
        }
        assert!(on_screen > 0, "the whole arm is outside the frame");
    }

    #[test]
    fn the_arm_fills_a_useful_part_of_the_frame() {
        let assets = HandAssets::embedded();
        let projection = hand_projection(1280, 720);
        let model = model_matrix(&Pose::default());
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for vertex in &assets.mesh.vertices {
            let clip = projection * model * Vec3::from(vertex.position).extend(1.0);
            let ndc = clip.truncate() / clip.w;
            // Only the part that is actually on screen counts; the rest of the
            // arm hangs below the frame.
            let x = ndc.x.clamp(-1.0, 1.0);
            let y = ndc.y.clamp(-1.0, 1.0);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        // A foreground arm, not a speck in the corner: at least a sixth of the
        // screen's height, and on the right-hand side where the right arm goes.
        assert!(
            max_y - min_y >= 0.15,
            "the visible arm is only {} of the screen tall",
            max_y - min_y
        );
        assert!(min_x > 0.0, "the right arm must be on the right: {min_x}");
        assert!(max_x > 0.3, "the arm is squeezed into the edge: {max_x}");
        assert!(min_y < -0.9, "the arm should run off the bottom: {min_y}");
    }

    #[test]
    fn comments_are_stripped_and_strings_are_not() {
        let source = "{\n  // the attack channel\n  \"url\": \"http://x//y\", // trailing\n  \"n\": 1 /* block */\n}";
        let cleaned = strip_comments(source);
        let value: serde_json::Value =
            serde_json::from_str(&cleaned).expect("comments were stripped cleanly");
        assert_eq!(value["url"], "http://x//y");
        assert_eq!(value["n"], 1);
    }
}
