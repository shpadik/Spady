//! The first-person hand, built the way Cinnabar builds it.
//!
//! # What is drawn
//!
//! The local player's own arm: the vanilla `rightArm` box and its sleeve, UV
//! mapped into `steve.png`. That is the same rig Cinnabar takes out of the
//! resource pack and draws near-camera - no separate viewmodel, and no
//! animation file. [`rig`] has the boxes, [`swing`] has the placement.
//!
//! # How it moves
//!
//! The arm sits where Bedrock's own first-person pose puts it, and Cinnabar's
//! Bedrock 1.12 rules move it:
//!
//! * [`swing::camera_from_model`] stands the model in view space with its feet
//!   one eye height below the camera, as Bedrock does for the first-person rig,
//!   so the pack's own empty-hand pose ([`rig::EMPTY_HAND_POSITION`],
//!   [`rig::EMPTY_HAND_ROTATION`]) is all that places the forearm in the bottom
//!   right;
//! * [`swing::HandPose`] is the attack progress;
//! * [`swing::arm_pose`] is Bedrock's own `attack_rotation` animation, the swing
//!   the arm plays while the player attacks;
//! * [`swing::Walk`] adds the walk bob the whole arm rides.
//!
//! Nothing here is a tuned screen-space constant: the rest pose and the swing are
//! Bedrock's own first-person animations, and the walk bob and projection are
//! copied from `render-api` and `render-model` of the Cinnabar source in
//! `cinnabar-0.2.1`.
//!
//! # Units and axes
//!
//! [`rig`] measures in sixteenths of a block, so [`rig::UNIT`] converts to
//! blocks. [`swing::camera_from_model`] composes that with the model-to-rig
//! conversion and the camera placement, so the result can be applied straight
//! to the mesh's vertices.

pub mod rig;
pub mod swing;

use glam::Mat4;

pub use rig::{HandVertex, Mesh, Pose, Rig, UNIT};
pub use swing::{arm_pose, camera_from_model, HandPose, Swing, Walk};

/// The skin the arm's UVs were painted against.
const SKIN_PNG: &[u8] = include_bytes!("../../../../minecraftassets/textures/entity/steve.png");

/// Vertical field of view of the hand's own projection, in degrees.
///
/// Cinnabar's `hand_projection` uses 70 degrees for the near-camera pass, and
/// this matches it.
pub const HAND_FOV_DEGREES: f32 = 70.0;

/// Near plane of the hand's projection. Much closer than the world camera's,
/// because the arm sits a fraction of a block from the eye; this is the near
/// plane Cinnabar's camera uses too.
pub const HAND_NEAR: f32 = 0.025;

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

/// The embedded player skin the hand is painted with; the inventory's player
/// preview draws the same one.
#[must_use]
pub fn embedded_skin() -> TextureData {
    TextureData::embedded()
}

/// Everything the hand needs, built once before the window exists.
#[derive(Clone, Debug)]
pub struct HandAssets {
    /// The arm and sleeve bones.
    pub rig: Rig,
    /// The arm and sleeve, meshed in model space.
    pub mesh: Mesh,
    /// The skin.
    pub texture: TextureData,
}

impl HandAssets {
    /// The player's arm on the vanilla skin.
    ///
    /// # Panics
    ///
    /// Panics when the embedded skin is unusable. The skin is checked by this
    /// module's tests, so a panic here means the build itself is broken and
    /// drawing a substitute arm would only hide it.
    #[must_use]
    pub fn embedded() -> Self {
        let rig = Rig::player();
        let mesh = rig.mesh();
        let texture = TextureData::embedded();
        log::info!(
            "Hand: {} bones, {} vertices, skin {}x{}",
            rig.bones.len(),
            mesh.vertices.len(),
            texture.width,
            texture.height
        );
        Self { rig, mesh, texture }
    }

    /// The transform from model units in model space to camera space.
    ///
    /// `motion` is the camera bob ([`swing::Walk::matrix`]); it is applied
    /// before the placement, exactly as Cinnabar composes `motion * camera`.
    #[must_use]
    pub fn view(&self, motion: Mat4) -> Mat4 {
        camera(motion)
    }

    /// Writes the arm and sleeve into `out`, in camera space, for this frame.
    pub fn pose_into(&self, pose: HandPose, motion: Mat4, out: &mut Mesh) {
        let view = self.view(motion);
        self.mesh.pose_into(&self.rig, view, arm_pose(pose), out);
    }

    /// The posed mesh, in camera space, for callers that do not keep a buffer.
    #[must_use]
    pub fn posed(&self, pose: HandPose, motion: Mat4) -> Mesh {
        let mut mesh = Mesh::default();
        self.pose_into(pose, motion, &mut mesh);
        mesh
    }
}

impl Default for HandAssets {
    fn default() -> Self {
        Self::embedded()
    }
}

/// The camera-from-model transform under `motion`, the walk bob.
#[must_use]
pub fn camera(motion: Mat4) -> Mat4 {
    motion * camera_from_model()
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use rig::HandVertex;

    /// The arm at rest, in camera space.
    fn rest(assets: &HandAssets) -> Mesh {
        assets.posed(HandPose::default(), Mat4::IDENTITY)
    }

    #[test]
    fn the_hand_is_the_vanilla_arm_on_the_vanilla_skin() {
        let assets = HandAssets::embedded();
        assert_eq!((assets.texture.width, assets.texture.height), (64, 64));
        assert_eq!(assets.texture.pixels.len(), 64 * 64 * 4);
        assert_eq!(assets.rig.bones[assets.rig.arm].name, "rightArm");
        assert_eq!(assets.rig.bones[assets.rig.sleeve].name, "rightSleeve");
        assert_eq!(assets.mesh.vertices.len(), 48);
        assert_eq!(assets.mesh.indices.len(), 72);
        // A painted skin, not a synthetic flat colour.
        let first = &assets.texture.pixels[0..4];
        assert!(
            assets
                .texture
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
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
    fn every_vertex_of_the_hand_is_in_front_of_the_camera() {
        let assets = HandAssets::embedded();
        for vertex in &rest(&assets).vertices {
            assert!(vertex.position[2] < 0.0, "{:?}", vertex.position);
            assert!(
                Vec3::from(vertex.position).is_finite(),
                "{:?}",
                vertex.position
            );
        }
    }

    #[test]
    fn the_arm_is_on_screen_in_the_lower_right() {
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
        // NDC `+x` is right and `+y` is up. The forearm enters the frame at the
        // bottom right and leaves it again: the hand end is in frame, well
        // right of centre and below the horizon, while the shoulder end runs
        // off the bottom edge. That is where Bedrock's empty-hand pose puts it.
        assert!(min_x > 0.2, "the right arm must be on the right: {min_x}");
        assert!(
            max_x > 0.9,
            "the arm does not reach the right edge: {max_x}"
        );
        assert!(max_y < 0.0, "the arm is above the eye line: {max_y}");
        assert!(min_y < -1.0, "the arm does not run off the bottom: {min_y}");
    }

    /// The posed faces of one box, four vertices each.
    fn faces(mesh: &Mesh, part: usize) -> Vec<&[HandVertex; 4]> {
        let part = &mesh.parts[part];
        mesh.vertices[part.first_vertex..part.first_vertex + part.vertex_count]
            .as_chunks::<4>()
            .0
            .iter()
            .collect()
    }

    #[test]
    fn every_posed_normal_points_out_of_the_arm() {
        // A wrong sign here inverts the lighting: the faces the player sees
        // would be shaded as if they faced away from the light.
        let assets = HandAssets::embedded();
        for swing in [0.0, 0.25, 0.5, 0.75] {
            let mesh = assets.posed(HandPose { swing }, Mat4::IDENTITY);
            for part in 0..mesh.parts.len() {
                let faces = faces(&mesh, part);
                let middle = faces
                    .iter()
                    .flat_map(|face| face.iter())
                    .map(|vertex| Vec3::from(vertex.position))
                    .sum::<Vec3>()
                    / (faces.len() * 4) as f32;
                for face in faces {
                    let centre = face
                        .iter()
                        .map(|vertex| Vec3::from(vertex.position))
                        .sum::<Vec3>()
                        / 4.0;
                    let normal = Vec3::from(face[0].normal);
                    assert!(
                        normal.dot(centre - middle) > 0.0,
                        "an inward normal at swing {swing}: {face:?}"
                    );
                }
            }
        }
    }

    /// The posed corner of `face` at one corner of its UV rectangle.
    fn corner(face: &[HandVertex], u_low: bool, v_low: bool) -> Vec3 {
        let pick = |axis: usize, low: bool| {
            let values = face.iter().map(|vertex| vertex.uv[axis]);
            if low {
                values.fold(f32::MAX, f32::min)
            } else {
                values.fold(f32::MIN, f32::max)
            }
        };
        let want = [pick(0, u_low), pick(1, v_low)];
        Vec3::from(
            face.iter()
                .find(|vertex| vertex.uv == want)
                .expect("a face's corners are its UV rectangle's corners")
                .position,
        )
    }

    #[test]
    fn every_face_reads_the_way_bedrock_draws_it() {
        // Seen from outside a face, `u` must grow to the viewer's right and `v`
        // downwards, as on the skin itself; then `du x dv` points into the
        // face. A mirrored face (the skin flipped left to right) fails this.
        //
        // The one exception is box UV's own: the bottom is mapped as if seen
        // from above, through the box, so from below it reads mirrored. That
        // is how vanilla (and Cinnabar) draw it, so it is pinned here too.
        let assets = HandAssets::embedded();
        let mesh = rest(&assets);
        for part in 0..mesh.parts.len() {
            for (index, face) in faces(&mesh, part).into_iter().enumerate() {
                let top_left = corner(face, true, true);
                let along_u = corner(face, false, true) - top_left;
                let along_v = corner(face, true, false) - top_left;
                let normal = Vec3::from(face[0].normal);
                let reads_right = along_u.cross(along_v).dot(normal) < 0.0;
                // Faces are emitted north, south, west, east, up, down.
                let bottom = index == 5;
                assert_eq!(
                    reads_right, !bottom,
                    "face {index} of part {part}: {face:?}"
                );
            }
        }
    }

    /// The arm's centre of mass in camera space.
    fn centre(mesh: &Mesh) -> Vec3 {
        mesh.vertices
            .iter()
            .map(|vertex| Vec3::from(vertex.position))
            .sum::<Vec3>()
            / mesh.vertices.len() as f32
    }

    #[test]
    fn the_strike_carries_the_arm_in_towards_the_crosshair() {
        let assets = HandAssets::embedded();
        let at_rest = centre(&rest(&assets));
        let strike = centre(&assets.posed(HandPose { swing: 0.5 }, Mat4::IDENTITY));
        // The arm sweeps in towards the middle of the screen, where the
        // crosshair is, rather than out towards the corner.
        assert!(
            strike.x.abs() < at_rest.x.abs(),
            "{at_rest:?} -> {strike:?}"
        );
        // And every corner stays in front of the camera through the strike: a
        // swing that crossed the near plane would smear the arm across the
        // frame.
        let mesh = assets.posed(HandPose { swing: 0.5 }, Mat4::IDENTITY);
        for vertex in &mesh.vertices {
            assert!(vertex.position[2] < 0.0, "{:?}", vertex.position);
        }
    }

    #[test]
    fn walking_moves_the_arm_with_the_camera() {
        let assets = HandAssets::embedded();
        let still = assets.posed(HandPose::default(), Mat4::IDENTITY);
        let mut walk = Walk::default();
        for _ in 0..20 {
            walk.tick(Vec3::new(0.0, 0.0, -0.2), true);
        }
        let bobbing = assets.posed(HandPose::default(), walk.matrix());
        let moved =
            Vec3::from(bobbing.vertices[0].position) - Vec3::from(still.vertices[0].position);
        assert!(moved.length() > 1e-3, "the bob did not move the arm");
        assert!(
            moved.length() < 0.2,
            "the bob swung the arm too far: {moved:?}"
        );
    }
}
