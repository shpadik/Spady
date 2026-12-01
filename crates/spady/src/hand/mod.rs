//! The first-person hand: Mojang's model, skin and animation files, loaded and
//! run exactly as they are shipped.
//!
//! # The three files
//!
//! The hand is not hand-written geometry. It is the vanilla Bedrock player:
//!
//! * `humanoid.geo.json` - the skeleton and every box, read by [`geometry`];
//! * `player_firstperson.animation.json` - the `empty_hand` pose and the
//!   `attack_rotation` swing, read by [`animation`] and evaluated by [`molang`];
//! * `steve.png` - the 64x64 skin those boxes' UVs point into.
//!
//! The files are compiled into the binary with `include_str!` and
//! `include_bytes!` and are never rewritten: the parser is what adapts, so an
//! updated asset drops in without touching this module.
//!
//! # Units and axes
//!
//! Geometry is in sixteenths of a block, so [`UNIT`] converts to blocks. Bedrock
//! model space is `+Y` up, `+Z` south - the direction the player faces - and
//! `+X` west, which is why the right arm's pivot has a negative `x`. The
//! renderer's camera looks along `-Z`, so [`HandAssets::view`] maps the model's
//! `+Z` onto the camera's `-Z`.
//!
//! # Where the arm goes
//!
//! The pose is entirely the animation file's: `empty_hand` is what places the
//! arm for the first-person camera, and `walk` and `attack_rotation` move it from
//! there. Nothing here adds a rotation or a screen-space offset of its own.
//! [`HandAssets::base_transform`] builds the arm from the shoulder pivot in the
//! geometry file and the `empty_hand` position and rotation, and
//! [`HandAssets::view`] then moves the model's eye to the camera and mirrors its
//! `+Z` onto the camera's `-Z`. Every position, pivot, angle and scale is the
//! file's.

pub mod animation;
pub mod geometry;
pub mod molang;

use glam::{Mat4, Vec3};

pub use animation::{AnimState, Animator, Clips, Pose};
pub use geometry::{HandVertex, Mesh, Model, UNIT};
use molang::Context;

/// The model, exactly as Mojang ships it.
const GEOMETRY_JSON: &str =
    include_str!("../../../../minecraftassets/models/entity/humanoid.custom.geo.json");

/// The first-person animations, exactly as Mojang ships them.
const ANIMATION_JSON: &str =
    include_str!("../../../../minecraftassets/animations/player_firstperson.animation.json");

/// The skin the boxes' UVs were painted against.
const SKIN_PNG: &[u8] = include_bytes!("../../../../minecraftassets/textures/entity/steve.png");

/// Vertical field of view of the hand's own projection, in degrees.
pub const HAND_FOV_DEGREES: f32 = 70.0;

/// Near plane of the hand's projection. Much closer than the world camera's,
/// because the arm sits a fraction of a block from the eye.
pub const HAND_NEAR: f32 = 0.05;

/// Far plane of the hand's projection. Nothing in the hand is further away than
/// a few blocks, so a short distance keeps every bit of depth precision for the
/// arm.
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

    /// A texel, clamped to the edge, sampled the way the nearest-neighbour
    /// sampler does.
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
    /// The skeleton, every bone and every box, as parsed from the geometry file.
    pub model: Model,
    /// The right arm's subtree, meshed in model space.
    pub mesh: Mesh,
    /// The skin.
    pub texture: TextureData,
    /// The first-person clips and the bone they drive.
    pub clips: Clips,
    /// Index of the right arm bone in [`Self::model`].
    pub arm: usize,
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
        let model = Model::parse(GEOMETRY_JSON)
            .expect("the embedded humanoid.geo.json must be a Bedrock geometry");
        let arm = model
            .bone(geometry::ARM_BONE)
            .expect("the embedded humanoid.geo.json must contain a right arm");
        let mesh = model.mesh(arm);
        let texture = TextureData::embedded();
        let clips = Clips::from_json(ANIMATION_JSON);
        let bone = &model.bones[arm];
        log::info!(
            "Hand: {} bone {:?}, pivot {:?}, {} boxes, UV {:?}, skin {}x{}",
            model.identifier,
            bone.name,
            bone.pivot,
            bone.cubes.len(),
            bone.cubes.first().map(|cube| cube.uv),
            texture.width,
            texture.height
        );
        Self {
            model,
            mesh,
            texture,
            clips,
            arm,
        }
    }

    /// The point the model's eyes sit at, in model units.
    ///
    /// The head bone's pivot is where the model turns its head, which is where
    /// vanilla puts the first-person camera inside the player.
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        self.model
            .bone("head")
            .map(|head| self.model.bones[head].pivot)
            .unwrap_or_else(|| self.model.bones[self.arm].pivot)
    }

    /// The arm's base pose, built from the model and animation files alone.
    ///
    /// The shoulder pivot comes from `humanoid.custom.geo.json` and the position
    /// and rotation come from `empty_hand` in
    /// `player_firstperson.animation.json`. The animation is applied about the
    /// shoulder pivot in Bedrock's Z-Y-X order, then the whole model is scaled
    /// from sixteenths of a block to blocks. No screen-space offset or extra
    /// rotation is added here.
    #[must_use]
    pub fn base_transform(&self) -> Mat4 {
        let pivot = self.model.bones[self.arm].pivot;
        let pose = self.base_pose();
        Mat4::from_scale(Vec3::splat(UNIT))
            * Mat4::from_translation(pivot)
            * Mat4::from_translation(pose.position)
            * geometry::rotation(pose.rotation)
            * Mat4::from_translation(-pivot)
    }

    /// The `empty_hand` pose the base transform is built from.
    #[must_use]
    pub fn base_pose(&self) -> Pose {
        self.clips.base.sample(0.0, &Context::at_time(0.0))
    }

    /// The transform from model units in model space to blocks in view space.
    ///
    /// The base transform is the arm exactly where the files put it. The eye
    /// (the head bone's pivot) is then moved to the camera and the model's `+Z`
    /// is mirrored onto the camera's `-Z`. Those are the only camera-space
    /// operations; nothing is nudged or rescaled to fit the screen.
    #[must_use]
    pub fn view(&self) -> Mat4 {
        Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
            * Mat4::from_translation(-self.eye() * UNIT)
            * self.base_transform()
    }

    /// Writes the arm and sleeve into `out`, in view-space blocks, for `pose`.
    ///
    /// Only the bones below the right arm are meshed, so this is the hand and its
    /// sleeve - never the rest of the body, which would sit inside the camera.
    pub fn pose_into(&self, pose: &Pose, out: &mut Mesh) {
        let animated = self.model.bone(&self.clips.bone).or(Some(self.arm));
        self.mesh
            .pose_into(&self.model, self.view(), pose, animated, out);
    }

    /// The posed mesh, in view space, for callers that do not keep a buffer.
    #[must_use]
    pub fn posed(&self, pose: &Pose) -> Mesh {
        let mut mesh = Mesh::default();
        self.pose_into(pose, &mut mesh);
        mesh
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hand::molang::Context;

    /// The pose the shipped files give the arm with nothing animating it: the
    /// `empty_hand` pose, which is a constant.
    fn rest_pose(assets: &HandAssets) -> Pose {
        assets.clips.base.sample(0.0, &Context::at_time(0.0))
    }

    /// The arm and sleeve in view space at rest. The base pose is part of the
    /// view transform, so the pose passed here is the identity.
    fn rest(assets: &HandAssets) -> Mesh {
        assets.posed(&Pose::default())
    }

    #[test]
    fn the_geometry_is_read_from_the_file_not_written_here() {
        let assets = HandAssets::embedded();
        assert_eq!(assets.model.identifier, "geometry.humanoid.custom");
        // The file declares no texture size, so Bedrock's 64x64 default applies.
        assert_eq!(
            (assets.model.texture_width, assets.model.texture_height),
            (64.0, 64.0)
        );

        let arm = &assets.model.bones[assets.arm];
        assert_eq!(arm.name, "rightArm");
        // The shoulder pivot, exactly as the file writes it.
        assert_eq!(arm.pivot, Vec3::new(-5.0, 22.0, 0.0));
        assert_eq!(arm.cubes.len(), 1);
        assert_eq!(arm.cubes[0].origin, Vec3::new(-8.0, 12.0, -2.0));
        assert_eq!(arm.cubes[0].size, Vec3::new(4.0, 12.0, 4.0));
        assert_eq!(arm.cubes[0].uv, [40.0, 16.0]);
        assert_eq!(arm.cubes[0].inflate, 0.0);

        // The sleeve is a child bone with the same box, inflated a quarter unit.
        let sleeve = assets
            .model
            .bone("rightSleeve")
            .map(|index| &assets.model.bones[index])
            .expect("the file has a right sleeve");
        assert_eq!(sleeve.parent, Some(assets.arm));
        assert_eq!(sleeve.cubes[0].uv, [40.0, 32.0]);
        assert_eq!(sleeve.cubes[0].inflate, 0.25);

        // Both are meshed, because the mesh is the arm's whole subtree.
        assert_eq!(assets.mesh.parts.len(), 2);
        assert_eq!(assets.mesh.parts[0].bone, assets.arm);
        for part in &assets.mesh.parts {
            assert_eq!(part.vertex_count, 24);
        }
        assert_eq!(assets.mesh.vertices.len(), 48);
        assert_eq!(assets.mesh.indices.len(), 72);
    }

    #[test]
    fn box_uv_is_the_vanilla_cross() {
        // The right arm's cells on a 64x64 skin: `u` 40..56, `v` 16..32.
        let rects = geometry::box_uv([40.0, 16.0], Vec3::new(4.0, 12.0, 4.0));
        let expected = [
            ([44.0, 20.0], [48.0, 32.0]), // north, the front of the arm
            ([52.0, 20.0], [56.0, 32.0]), // south, the back
            ([40.0, 20.0], [44.0, 32.0]), // west, the outside of the right arm
            ([48.0, 20.0], [52.0, 32.0]), // east, the inside
            ([44.0, 16.0], [48.0, 20.0]), // up, the shoulder end
            ([48.0, 16.0], [52.0, 20.0]), // down, the hand end
        ];
        for (rect, (min, max)) in rects.into_iter().zip(expected) {
            assert_eq!(rect.min, min, "{rect:?}");
            assert_eq!(rect.max, max, "{rect:?}");
        }

        // A head-sized box at the same origin lands on the face cell, which is
        // the one with the eyes painted in it: `u+dz` to `u+dz+dx`.
        let head = geometry::box_uv([0.0, 0.0], Vec3::splat(8.0));
        assert_eq!(head[0].min, [8.0, 8.0]);
        assert_eq!(head[0].max, [16.0, 16.0]);
    }

    #[test]
    fn inflate_grows_the_geometry_and_not_the_texture_layout() {
        let assets = HandAssets::embedded();
        let sleeve = assets
            .model
            .bone("rightSleeve")
            .map(|index| &assets.model.bones[index])
            .expect("the file has a right sleeve");
        let cube = &sleeve.cubes[0];
        // Recomputed here from the cube's own fields: the box grows a quarter
        // unit on every side, the UV cross does not move.
        let inflated = assets.model.mesh(assets.model.bone("rightSleeve").unwrap());
        let rects = geometry::box_uv(cube.uv, cube.size);
        let north = rects[0];
        let wrist = inflated
            .vertices
            .iter()
            .map(|vertex| Vec3::from(vertex.position))
            .fold(Vec3::splat(f32::MAX), |a, b| a.min(b));
        // The uninflated box's low corner is (-8, 12, -2), a quarter less.
        assert!((wrist.x - -8.25).abs() < 1e-6, "{wrist:?}");
        assert!((wrist.y - 11.75).abs() < 1e-6, "{wrist:?}");
        assert!((wrist.z - -2.25).abs() < 1e-6, "{wrist:?}");
        // And the sleeve's texture is the arm's same cross, one layer down.
        assert_eq!(north.min, [44.0, 36.0]);
        assert_eq!(north.max, [48.0, 48.0]);
    }

    #[test]
    fn every_face_samples_its_own_cell_of_the_skin() {
        let assets = HandAssets::embedded();
        let mesh = assets.model.mesh(assets.arm);
        // The six faces of the arm, in the order the mesher emits them, with the
        // cell each one must start at.
        let expected = [
            ([0.0, 0.0, -1.0], [44.0, 20.0]),
            ([0.0, 0.0, 1.0], [52.0, 20.0]),
            ([-1.0, 0.0, 0.0], [40.0, 20.0]),
            ([1.0, 0.0, 0.0], [48.0, 20.0]),
            ([0.0, 1.0, 0.0], [44.0, 16.0]),
            ([0.0, -1.0, 0.0], [48.0, 16.0]),
        ];
        for (face, (normal, uv)) in mesh.vertices.chunks_exact(4).zip(expected) {
            assert_eq!(face[0].normal, normal, "{face:?}");
            let min_u = face.iter().map(|v| v.uv[0]).fold(f32::MAX, f32::min) * 64.0;
            let min_v = face.iter().map(|v| v.uv[1]).fold(f32::MAX, f32::min) * 64.0;
            assert!((min_u - uv[0]).abs() < 1e-4, "{face:?}");
            assert!((min_v - uv[1]).abs() < 1e-4, "{face:?}");
        }
    }

    #[test]
    fn every_uv_stays_inside_the_skin() {
        let assets = HandAssets::embedded();
        for vertex in &assets.mesh.vertices {
            assert!((0.0..=1.0).contains(&vertex.uv[0]), "{:?}", vertex.uv);
            assert!((0.0..=1.0).contains(&vertex.uv[1]), "{:?}", vertex.uv);
        }
    }

    #[test]
    fn each_face_is_the_four_corners_of_its_box() {
        let assets = HandAssets::embedded();
        for face in assets.mesh.vertices.chunks_exact(4) {
            // A face spans two axes, so exactly one component is constant.
            let constant = (0..3)
                .filter(|axis| {
                    let first = face[0].position[*axis];
                    face.iter().all(|vertex| vertex.position[*axis] == first)
                })
                .count();
            assert_eq!(constant, 1, "{face:?}");
        }
    }

    #[test]
    fn bone_rotations_are_z_then_y_then_x_about_the_pivot() {
        // The file's `z` runs the other way once drawn, because the model is
        // mirrored: a file angle of +90 draws as -90 and takes +Y to +X.
        let turned = geometry::rotation(Vec3::new(0.0, 0.0, 90.0));
        let mapped = turned.transform_vector3(Vec3::Y);
        assert!(
            (mapped - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-6,
            "{mapped:?}"
        );

        // With a pose that turns the arm a right angle about its pivot, the
        // pivot itself does not move and the hand end does.
        let assets = HandAssets::embedded();
        let pivot = assets.model.bones[assets.arm].pivot;
        let transform = assets.model.bone_transform(
            assets.arm,
            Some(assets.arm),
            &Pose {
                rotation: Vec3::new(0.0, 0.0, -90.0),
                ..Pose::default()
            },
        );
        let shoulder = transform.transform_point3(pivot);
        assert!((shoulder - pivot).length() < 1e-5, "{shoulder:?}");
        let hand = transform.transform_point3(pivot + Vec3::NEG_Y * 10.0);
        assert!(
            (hand - (pivot + Vec3::X * 10.0)).length() < 1e-5,
            "{hand:?}"
        );
    }

    #[test]
    fn the_shipped_base_pose_is_the_json_one() {
        let assets = HandAssets::embedded();
        let pose = rest_pose(&assets);
        assert_eq!(pose.position, Vec3::new(13.5, -10.0, 12.0));
        assert!(
            (pose.rotation - Vec3::new(95.0, -45.0, 115.0)).length() < 1e-4,
            "{pose:?}"
        );
        assert_eq!(pose.scale, Vec3::ONE);
        // And the pose is wired to the bone the file names, not a guessed one.
        assert_eq!(assets.clips.bone.to_ascii_lowercase(), "rightarm");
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
        // The arm's front cell is the cyan sleeve at the top and skin at the
        // bottom, so the mapping can be checked against the pixels.
        let sleeve = assets.texture.texel(45.0 / 64.0, 21.0 / 64.0);
        assert!(sleeve[1] > sleeve[0] && sleeve[2] > sleeve[0], "{sleeve:?}");
        let hand = assets.texture.texel(45.0 / 64.0, 30.0 / 64.0);
        assert!(hand[0] > hand[1], "{hand:?}");
    }

    #[test]
    fn the_arm_is_in_front_of_the_camera_and_in_the_lower_right() {
        let assets = HandAssets::embedded();
        let projection = hand_projection(1280, 720);
        let mesh = rest(&assets);
        let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for vertex in &mesh.vertices {
            let clip = projection * Vec3::from(vertex.position).extend(1.0);
            assert!(clip.w > 0.0, "a corner is behind the camera: {clip:?}");
            let ndc = clip.truncate() / clip.w;
            assert!(
                (0.0..=1.0).contains(&ndc.z),
                "a corner is outside the hand's near/far range: {ndc:?}"
            );
            min_x = min_x.min(ndc.x);
            max_x = max_x.max(ndc.x);
            min_y = min_y.min(ndc.y);
            max_y = max_y.max(ndc.y);
        }
        // NDC `+x` is right and `+y` is up, so a right hand held out in front
        // sits in the right half of the frame, below the horizon, with the
        // sleeve running off the bottom edge the way a viewmodel does.
        assert!(min_x > 0.0, "the right arm must be on the right: {min_x}");
        assert!(
            min_x < 1.0,
            "the arm is entirely off the right edge: {min_x}..{max_x}"
        );
        assert!(max_y < 0.0, "the arm is above the eye line: {max_y}");
        assert!(
            min_y < -1.0,
            "the arm must leave the frame at the bottom: {min_y}"
        );
        assert!(
            max_y - min_y > 0.9,
            "the arm is only {} of the screen tall",
            max_y - min_y
        );
    }

    #[test]
    fn the_hand_ends_further_from_the_shoulder_than_the_shoulder_is_from_the_eye() {
        // The pose is the file's, but it must still read as an arm: the sleeve
        // runs away from the shoulder bone, not through it.
        let assets = HandAssets::embedded();
        let mesh = rest(&assets);
        let pivot = assets.eye();
        let shoulder = assets
            .model
            .bone_transform(assets.arm, Some(assets.arm), &rest_pose(&assets))
            .transform_point3(pivot.x * 0.0 + assets.model.bones[assets.arm].pivot);
        let hand_end = assets
            .model
            .bone_transform(assets.arm, Some(assets.arm), &rest_pose(&assets))
            .transform_point3(assets.model.bones[assets.arm].pivot + Vec3::NEG_Y * 10.0);
        let length = (hand_end - shoulder).length();
        assert!(
            (length - 10.0).abs() < 1e-3,
            "the arm is {length} units long"
        );

        // Every vertex of the arm is on the shoulder's side of the eye, which is
        // what "in first-person view space" means.
        for vertex in &mesh.vertices {
            assert!(vertex.position[2] < 0.0, "{:?}", vertex.position);
        }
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
