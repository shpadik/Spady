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
//! Two things place the arm, in this order:
//!
//! * the viewmodel placement - [`BASE_TRANSLATE`], [`BASE_ROTATION`] and
//!   [`BASE_SCALE`], which put the arm in the bottom-right corner of the frame,
//!   pointing forward into the scene, at a readable size. These are the only
//!   hand-written numbers in the hand, and they are named here rather than buried
//!   in a matrix;
//! * the animation file's own `position`, `rotation` and `scale`, applied on top
//!   inside that placement, so a keyframe that says `[0, 0, 0]` leaves the arm at
//!   its shoulder pivot and every keyframe moves it from there.
//!
//! The file cannot say which way its space faces the camera, so [`model_matrix`]
//! reads it as the player's own arm seen from the front: `+Z` points at the eye.
//!
//! [`hand_projection`] is the projection the hand is drawn with: its own field
//! of view and its own near plane, so the arm's framing does not depend on the
//! world camera's clipping distances.

pub mod animation;
pub mod geometry;
pub mod molang;

use glam::{EulerRot, Mat4, Vec3};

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

/// Where the arm sits in front of the eye, in blocks: to the right, below it,
/// and a little in front of it.
///
/// This is the viewmodel's placement, not the animation's: the file's own
/// `position` is added on top of it by [`model_matrix`].
///
/// A negative `y` is *down* in view space, which is where the arm has to go.
pub const BASE_TRANSLATE: Vec3 = Vec3::new(0.5, -0.5, -0.8);

/// How much the arm is scaled down from the model's own size.
pub const BASE_SCALE: Vec3 = Vec3::splat(0.65);

/// Rotation of the arm about its own shoulder, in radians, read as
/// [`EulerRot::YXZ`]: `y` yaw is applied first, then `x` pitch, then `z` roll.
///
/// The model's arm hangs down its `-Y`; a quarter turn of pitch swings it forward
/// into the scene, the way a first-person viewmodel does, instead of letting it
/// dangle like a stick, and the yaw then angles it in towards the centre of the
/// screen. The signs follow the space the arm is read in, where the model's `+Z`
/// is the camera's `-Z`; flipping either one swings the arm backwards or across
/// the frame, which is why they are stated here rather than inferred.
pub const BASE_ROTATION: Vec3 = Vec3::new(
    std::f32::consts::FRAC_PI_2,
    std::f32::consts::FRAC_PI_4,
    0.0,
);

/// [`BASE_ROTATION`] as a matrix, in its [`EulerRot::YXZ`] order.
fn base_rotation() -> Mat4 {
    Mat4::from_euler(
        EulerRot::YXZ,
        BASE_ROTATION.y,
        BASE_ROTATION.x,
        BASE_ROTATION.z,
    )
}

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

/// Reflection through the model's `XY` plane.
///
/// The first-person hand is the player's own arm, and the player sees it from
/// the front, so the model's `+Z` (behind the player) is the camera's `-Z` (in
/// front of the eye). Reflecting the pose into that space is the only transform
/// the hand adds to the animation file's numbers.
fn hand_space() -> Mat4 {
    Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
}

/// The matrix that places the arm in front of the camera for `pose`.
///
/// `pivot` is the bone's rotation origin in blocks - [`ArmBox::pivot`] times
/// [`UNIT`], straight from the geometry file. The mesh is built around that
/// pivot, so the arm turns about its shoulder rather than about the middle of
/// the box.
///
/// The pose is applied unmodified: `pose.position` is the keyframe's
/// `position`, `pose.rotation` its `rotation`, `pose.scale` its `scale`, in the
/// model format's `X`, then `Y`, then `Z` order. It is nested inside the
/// viewmodel placement ([`BASE_TRANSLATE`], [`BASE_ROTATION`], [`BASE_SCALE`]), so
/// the animation moves the arm within the corner of the frame rather than
/// deciding where the corner is.
#[must_use]
pub fn model_matrix(pose: &Pose, pivot: Vec3) -> Mat4 {
    let space = hand_space();
    let rotation = Mat4::from_euler(
        EulerRot::XYZ,
        pose.rotation.x.to_radians(),
        pose.rotation.y.to_radians(),
        pose.rotation.z.to_radians(),
    );
    // The bone's pivot moved by the keyframe's own position: the point the arm
    // turns about, and the anchor [`BASE_ROTATION`] turns it around too. Without
    // that, the placement would swing the shoulder across the frame instead of
    // only the arm.
    let shoulder = pivot + pose.position * UNIT;
    let shoulder_eye = space.transform_point3(shoulder);
    Mat4::from_translation(BASE_TRANSLATE)
        * Mat4::from_scale(BASE_SCALE)
        * base_rotation()
        * Mat4::from_translation(-shoulder_eye)
        * space
        * Mat4::from_translation(shoulder)
        * rotation
        * Mat4::from_scale(pose.scale)
        * space
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hand::molang::Context;

    /// The pose the shipped files give the arm with nothing animating it: the
    /// `empty_hand` pose, which is a constant.
    fn rest_pose(assets: &HandAssets) -> Pose {
        assets.clips.base.sample(0.0, &Context::at_time(0.0))
    }

    /// The matrix the arm is drawn with at rest.
    fn rest(assets: &HandAssets) -> Mat4 {
        model_matrix(&rest_pose(assets), assets.arm.pivot * UNIT)
    }

    #[test]
    fn the_viewmodel_placement_is_the_corner_of_the_frame() {
        assert_eq!((HAND_FOV_DEGREES, HAND_NEAR, HAND_FAR), (70.0, 0.05, 100.0));
        assert_eq!(BASE_TRANSLATE, Vec3::new(0.5, -0.5, -0.8));
        assert_eq!(BASE_SCALE, Vec3::splat(0.65));
        // A quarter turn of pitch and an eighth of yaw, both positive in the
        // space the arm is read in: the negative pair points it backwards, off
        // the bottom of the frame.
        assert_eq!(
            BASE_ROTATION,
            Vec3::new(
                std::f32::consts::FRAC_PI_2,
                std::f32::consts::FRAC_PI_4,
                0.0
            )
        );

        // The placement is anchored on the shoulder: whatever the rotation does,
        // the bone's pivot lands exactly on `BASE_TRANSLATE`.
        let pivot = Vec3::new(-5.0, 22.0, 0.0) * UNIT;
        let model = model_matrix(&Pose::default(), pivot);
        let origin = model.transform_point3(Vec3::ZERO);
        assert!((origin - BASE_TRANSLATE).length() < 1e-5, "{origin:?}");
        // The arm keeps its proportions, and is not mirrored into an inside-out
        // box.
        let up = model.transform_vector3(Vec3::Y);
        assert!((up.length() - BASE_SCALE.y).abs() < 1e-5, "{up:?}");
        assert!(model.determinant() > 0.0, "the arm must not be inside out");
    }

    #[test]
    fn the_shipped_base_pose_is_the_json_one() {
        // No hand-written stand-in for vanilla's numbers: they are read out of
        // `animation.player.first_person.empty_hand`.
        let pose = rest_pose(&HandAssets::embedded());
        assert_eq!(pose.position, Vec3::new(13.5, -10.0, 12.0));
        assert!(
            (pose.rotation - Vec3::new(95.0, -45.0, 115.0)).length() < 1e-4,
            "{pose:?}"
        );
        assert_eq!(pose.scale, Vec3::ONE);
    }

    #[test]
    fn an_animation_rotation_moves_the_arm_around_its_pivot() {
        let assets = HandAssets::embedded();
        let rest = rest(&assets);
        let swung = model_matrix(
            &Pose {
                rotation: Vec3::new(-60.0, 0.0, 0.0),
                ..rest_pose(&assets)
            },
            assets.arm.pivot * UNIT,
        );
        // The pivot itself does not move when the bone rotates.
        let shoulder = Vec3::ZERO;
        assert!(
            (rest.transform_point3(shoulder) - swung.transform_point3(shoulder)).length() < 1e-5
        );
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
    fn the_animation_file_gives_the_vanilla_layers() {
        let assets = HandAssets::embedded();
        let rest = rest_pose(&assets);
        // Walking adds the file's bob on top of the base pose.
        let mut animator = Animator::new();
        animator.update(0.1, true, &assets.clips);
        let walked = animator.pose(&assets.clips);
        assert!(
            (walked.position - rest.position).length() > 1.0,
            "the walk bob must move the arm: {walked:?}"
        );
        // And a tap adds its swing on top of the same pose.
        animator.trigger_attack();
        animator.update(0.1, false, &assets.clips);
        let swung = animator.pose(&assets.clips);
        assert!(
            (swung.rotation.x - rest.rotation.x).abs() > 1.0,
            "the attack clip must swing the arm: {swung:?}"
        );
    }

    #[test]
    fn the_arm_is_in_front_of_the_camera_and_on_screen() {
        let assets = HandAssets::embedded();
        let projection = hand_projection(1280, 720);
        let model = rest(&assets);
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
    fn the_arm_points_forward_from_the_bottom_right_corner() {
        let assets = HandAssets::embedded();
        let projection = hand_projection(1280, 720);
        let model = rest(&assets);
        let project = |point: Vec3| {
            let clip = projection * point.extend(1.0);
            clip.truncate() / clip.w
        };
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for vertex in &assets.mesh.vertices {
            let ndc = project(model.transform_point3(Vec3::from(vertex.position)));
            min_x = min_x.min(ndc.x);
            max_x = max_x.max(ndc.x);
            min_y = min_y.min(ndc.y);
            max_y = max_y.max(ndc.y);
        }
        // NDC `+y` is up, so an arm below the eye has a negative `y` here. This
        // is the check that catches a flipped translation, which put the arm in
        // the top right, or a backwards pitch, which put it off the bottom.
        assert!(min_x > 0.2, "the right arm must be on the right: {min_x}");
        assert!(max_x < 1.0, "the arm is off the right edge: {max_x}");
        assert!(max_y < 0.0, "the arm is above the eye line: {max_y}");
        assert!(max_y > -0.5, "the arm is off the bottom edge: {max_y}");
        assert!(
            max_y - min_y >= 0.5,
            "the visible arm is only {} of the screen tall",
            max_y - min_y
        );

        // The shoulder is the placement, and it is in front of the eye.
        let shoulder = model.transform_point3(Vec3::ZERO);
        assert!((shoulder - BASE_TRANSLATE).length() < 1e-5, "{shoulder:?}");
        assert!(shoulder.z < 0.0, "the arm must be in front of the eye");

        // And the arm runs from there forwards and in towards the centre: on
        // screen the hand is up and to the left of the shoulder, and in camera
        // space it is further into the scene, not down at the player's feet.
        let hand = model.transform_point3(Vec3::new(0.0, -10.0 * UNIT, 0.0));
        let hand_ndc = project(hand);
        let shoulder_ndc = project(shoulder);
        assert!(
            hand_ndc.x < shoulder_ndc.x,
            "the hand must point inwards: {hand_ndc:?} vs {shoulder_ndc:?}"
        );
        assert!(
            hand_ndc.y > shoulder_ndc.y,
            "the hand must point up the frame: {hand_ndc:?} vs {shoulder_ndc:?}"
        );
        assert!(
            hand_ndc.x.abs() < 1.0 && hand_ndc.y.abs() < 1.0,
            "the hand is off the frame: {hand_ndc:?}"
        );
        assert!(
            hand.z < shoulder.z,
            "the hand must be further into the scene: {hand:?} vs {shoulder:?}"
        );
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
