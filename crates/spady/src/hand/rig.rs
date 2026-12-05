//! The local player's arm, as Cinnabar builds it: the vanilla `rightArm` and
//! `rightSleeve` bones with the boxes and UVs of the humanoid skin.
//!
//! Cinnabar reads the player rig out of the resource pack (`rightArm` at pivot
//! `[-5, 22, 0]`, a `4x12x4` box at `[-8, 12, -2]` with `uv: [40, 16]`, and a
//! sleeve copy inflated by `0.25` at `uv: [40, 32]`). Those are the numbers the
//! vanilla player model has, so they are written here once rather than parsed
//! out of a file every run: the hand is two boxes and a 64x64 skin, and the
//! whole point of this module is that nothing else is involved.
//!
//! # Units and space
//!
//! Model space is Bedrock's authored geometry space: sixteenths of a block, `+Y`
//! up, the model's front (its face texture) on the `-Z` side, and its right side
//! towards `-X`, which is why the right arm's pivot has a negative `x`. That
//! frame is a mirror image of the one the model is drawn in, and the mirror is
//! applied once, by [`crate::hand::camera_from_model`]. [`UNIT`] converts to
//! blocks.
//!
//! # Rotations
//!
//! A bone turns about its own pivot, and a cube about its own. Both use
//! Bedrock's `Z-Y-X` order in the space the model is drawn in, `Rz(-z) * Ry(y) *
//! Rx(-x)`: the model's own `x` axis runs the other way round from the world it
//! is drawn in, so a positive `x` angle turns the other way once drawn. See
//! [`rotation`].
//!
//! # Box UV
//!
//! A Bedrock box declares one `uv` origin and its six faces are unfolded from it
//! in the standard cross:
//!
//! ```text
//!            +----+----+
//!            | up |down|
//!   +----+----+----+----+
//!   |west|north|east|south|
//!   +----+----+----+----+
//! ```

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use std::f32::consts::PI;

/// One Bedrock model unit, in blocks: sixteen units make a block.
pub const UNIT: f32 = 1.0 / 16.0;

/// The skin the arm's UVs point into, in pixels.
pub const TEXTURE_WIDTH: f32 = 64.0;
/// The skin the arm's UVs point into, in pixels.
pub const TEXTURE_HEIGHT: f32 = 64.0;

/// How far the first-person actor's root is lifted, in blocks.
///
/// Bedrock draws the first-person rig in view space as a zero-yaw actor whose
/// feet sit one eye height ([`crate::player::EYE_HEIGHT`]) below the camera,
/// and then lifts that root by 1/128 of a block. Nothing else places the model.
pub const FIRST_PERSON_LIFT: f32 = 1.0 / 128.0;

/// The `rightArm` rest pose of Bedrock's empty-hand first-person animation, as a
/// bone offset in model units.
///
/// These are the animation file's own numbers
/// (`animation.player.first_person.empty_hand`), unchanged: they are authored
/// for a model whose feet are one eye height below the camera, which is where
/// [`crate::hand::camera_from_model`] puts it.
pub const EMPTY_HAND_POSITION: Vec3 = Vec3::new(13.5, -10.0, 12.0);

/// The `rightArm` rest pose of Bedrock's empty-hand first-person animation, as
/// bone angles in radians and in the file's own `Z-Y-X` order.
///
/// Position and angles together are what lift the arm out of the player's side
/// and into the bottom right of the frame; nothing else places it.
pub const EMPTY_HAND_ROTATION: Vec3 =
    Vec3::new(95.0 * PI / 180.0, -45.0 * PI / 180.0, 115.0 * PI / 180.0);

/// What an animation adds to a bone: a position in model units and a rotation
/// in radians, both on top of the bone's rest pose.
///
/// Bedrock's first-person animations drive bones this way: `empty_hand` is the
/// rest pose that puts the arm in view, and the attack adds its own offsets to
/// it for the length of a swing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pose {
    /// Offset from the bone's rest position, in model units.
    pub position: Vec3,
    /// Turn about the bone's pivot, in radians, in `[x, y, z]` order.
    pub rotation: Vec3,
}

/// A vertex of a Bedrock box after meshing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HandVertex {
    /// Position in model units, in model space.
    pub position: [f32; 3],
    /// Outward normal, in model space.
    pub normal: [f32; 3],
    /// Texture coordinate, `0..1` with `v` growing down the image.
    pub uv: [f32; 2],
}

/// A run of vertices that belongs to one bone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshPart {
    /// Index into [`Rig::bones`].
    pub bone: usize,
    /// First vertex of the run.
    pub first_vertex: usize,
    /// Number of vertices in the run.
    pub vertex_count: usize,
}

/// The meshed boxes of the arm and its sleeve, in model space.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Four vertices per face.
    pub vertices: Vec<HandVertex>,
    /// Two triangles per face.
    pub indices: Vec<u32>,
    /// Which bone each run of vertices belongs to.
    pub parts: Vec<MeshPart>,
}

impl Mesh {
    /// Transforms every part into camera space for `pose`.
    ///
    /// `view` is the camera-from-model transform for the frame
    /// ([`crate::hand::camera_from_model`]); `pose` is what the swing adds to
    /// the arm's rest pose ([`crate::hand::arm_pose`]). Only the arm bone is
    /// animated: the sleeve is its child and follows it, and there is nothing
    /// else in the mesh to move.
    ///
    /// `out` is reused: a frame's worth of arm is under a hundred vertices, and
    /// reallocating them every frame would be the largest cost of drawing the
    /// hand.
    pub fn pose_into(&self, rig: &Rig, view: Mat4, pose: Pose, out: &mut Self) {
        out.vertices.clear();
        out.vertices.extend_from_slice(&self.vertices);
        out.indices.clear();
        out.indices.extend_from_slice(&self.indices);
        out.parts.clear();
        out.parts.extend_from_slice(&self.parts);

        for part in &self.parts {
            let transform = view * rig.bone_transform(part.bone, pose);
            // The transform is a rotation, a uniform scale and (for the model's
            // mirrored frame) a reflection. Every one of those carries an
            // outward normal to an outward normal, so the normal is simply the
            // image of the stored one. Negating it for a mirrored transform, as
            // a winding-derived normal would need, turns the arm inside out for
            // the lighting.
            let linear = Mat3::from_mat4(transform);
            let run = part.first_vertex..part.first_vertex + part.vertex_count;
            for vertex in &mut out.vertices[run] {
                vertex.position = transform
                    .transform_point3(Vec3::from(vertex.position))
                    .to_array();
                let normal = linear * Vec3::from(vertex.normal);
                vertex.normal = normal.normalize_or_zero().to_array();
            }
        }
    }
}

/// A rectangle of the skin, in texels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvRect {
    /// Corner with the smaller `u` and `v`.
    pub min: [f32; 2],
    /// Corner with the larger `u` and `v`.
    pub max: [f32; 2],
}

/// The box-UV layout, in texels.
///
/// The order is the one [`Rig::mesh`] emits: north (`-Z`, the face), south
/// (`+Z`), west (`-X`), east (`+X`), up (`+Y`), down (`-Y`).
///
/// `size` is the box's size *before* `inflate`, because that is what Bedrock
/// lays the texture out against; inflate grows the geometry, not the cells.
#[must_use]
pub fn box_uv(uv: [f32; 2], size: Vec3) -> [UvRect; 6] {
    let [u, v] = uv;
    let (dx, dy, dz) = (size.x, size.y, size.z);
    let rect = |u0: f32, v0: f32, u1: f32, v1: f32| UvRect {
        min: [u0, v0],
        max: [u1, v1],
    };
    [
        // north: the front of the model
        rect(u + dz, v + dz, u + dz + dx, v + dz + dy),
        // south: the back
        rect(u + dz + dx + dz, v + dz, u + dz + dx + dz + dx, v + dz + dy),
        // west: the side at the low x edge
        rect(u, v + dz, u + dz, v + dz + dy),
        // east: the side at the high x edge
        rect(u + dz + dx, v + dz, u + dz + dx + dz, v + dz + dy),
        // up: the top of the box
        rect(u + dz, v, u + dz + dx, v + dz),
        // down: the bottom, laid out as the top mirrored left to right
        rect(u + dz + dx, v, u + dz + dx + dx, v + dz),
    ]
}

/// One of a box's six faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Face {
    North,
    South,
    West,
    East,
    Up,
    Down,
}

impl Face {
    /// All six, in the order [`box_uv`] returns its rectangles.
    const ALL: [Self; 6] = [
        Self::North,
        Self::South,
        Self::West,
        Self::East,
        Self::Up,
        Self::Down,
    ];

    /// The outward normal in model space.
    fn normal(self) -> Vec3 {
        match self {
            Self::North => Vec3::NEG_Z,
            Self::South => Vec3::Z,
            Self::West => Vec3::NEG_X,
            Self::East => Vec3::X,
            Self::Up => Vec3::Y,
            Self::Down => Vec3::NEG_Y,
        }
    }

    /// The direction texture `u` grows along, in model space.
    ///
    /// Once the model is drawn (through the mirror in
    /// [`crate::hand::camera_from_model`]) this is the viewer's right, seen from
    /// outside the face, so every face reads the right way round. Walking `u`
    /// along the skin's strip goes right side, front, left side, back, and each
    /// face's right edge is the next face's left edge.
    fn right(self) -> Vec3 {
        match self {
            // The front: from the model's right side (`-X`) to its left.
            Self::North => Vec3::X,
            // The back: from the model's left side to its right.
            Self::South => Vec3::NEG_X,
            // The model's right side: from its back towards its front.
            Self::West => Vec3::NEG_Z,
            // The model's left side: from its front towards its back.
            Self::East => Vec3::Z,
            // Top and bottom run the same way as the front they sit above.
            Self::Up | Self::Down => Vec3::X,
        }
    }

    /// The direction texture `v` grows along, i.e. down the image.
    fn down(self) -> Vec3 {
        match self {
            Self::North | Self::South | Self::West | Self::East => Vec3::NEG_Y,
            // On the top and bottom the texture is turned a quarter turn: `v`
            // grows towards the model's front.
            Self::Up | Self::Down => Vec3::NEG_Z,
        }
    }
}

/// A box attached to a bone.
#[derive(Clone, Debug, PartialEq)]
pub struct Cube {
    /// Corner with the smallest coordinates, before inflate, in model units.
    pub origin: Vec3,
    /// Extent along each axis, before inflate, in model units.
    pub size: Vec3,
    /// Top-left corner of the box's texture entry, in texels.
    pub uv: [f32; 2],
    /// How far the box grows on every side, in model units.
    pub inflate: f32,
}

/// One bone: where it turns from, and the boxes attached to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    /// Bone name, e.g. `rightArm`.
    pub name: String,
    /// Index of the parent bone, if it is animated with one.
    pub parent: Option<usize>,
    /// Rotation origin, in model units.
    pub pivot: Vec3,
    /// Boxes belonging to this bone.
    pub cubes: Vec<Cube>,
}

/// The player's bare arm: the shoulder bone and its sleeve.
#[derive(Clone, Debug, PartialEq)]
pub struct Rig {
    /// The bones, the shoulder first.
    pub bones: Vec<Bone>,
    /// Index of `rightArm`, the only animated bone.
    pub arm: usize,
    /// Index of `rightSleeve`, the arm's child.
    pub sleeve: usize,
}

impl Rig {
    /// The vanilla player's right arm and sleeve, exactly the boxes Cinnabar
    /// loads from the pack.
    ///
    /// Vanilla draws the bare arm as two boxes rather than one: the skin on
    /// `rightArm` (`uv` 40,16) and the jacket layer on `rightSleeve` (`uv`
    /// 40,32), inflated a quarter unit so it sits just outside the skin.
    #[must_use]
    pub fn player() -> Self {
        let shoulder = Vec3::new(-5.0, 22.0, 0.0);
        let cube = |uv: [f32; 2], inflate: f32| Cube {
            origin: Vec3::new(-8.0, 12.0, -2.0),
            size: Vec3::new(4.0, 12.0, 4.0),
            uv,
            inflate,
        };
        Self {
            bones: vec![
                Bone {
                    name: "rightArm".to_string(),
                    parent: None,
                    pivot: shoulder,
                    cubes: vec![cube([40.0, 16.0], 0.0)],
                },
                Bone {
                    name: "rightSleeve".to_string(),
                    parent: Some(0),
                    pivot: shoulder,
                    cubes: vec![cube([40.0, 32.0], 0.25)],
                },
            ],
            arm: 0,
            sleeve: 1,
        }
    }

    /// The index of the bone called `name`, ignoring case.
    #[must_use]
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.bones
            .iter()
            .position(|bone| bone.name.eq_ignore_ascii_case(name))
    }

    /// The transform that takes a point of `bone`'s space to model space.
    ///
    /// The chain from the root multiplies down, so the sleeve follows the
    /// shoulder. `pose` is the swing, and it is added to the arm's rest pose and
    /// to nothing else: Bedrock's attack drives the arm, and the sleeve simply
    /// inherits it.
    ///
    /// Bedrock adds a bone's animated angles to its rest angles, moves it by its
    /// animated position, and turns the result about the bone's pivot. The rest
    /// pose here is [`EMPTY_HAND_ROTATION`] and [`EMPTY_HAND_POSITION`], the
    /// bare-arm first-person pose, which is what puts the arm in view at all.
    #[must_use]
    pub fn bone_transform(&self, bone: usize, pose: Pose) -> Mat4 {
        let parent = self.bones[bone]
            .parent
            .map(|parent| self.bone_transform(parent, pose))
            .unwrap_or(Mat4::IDENTITY);
        let (position, angles) = if bone == self.arm {
            (
                EMPTY_HAND_POSITION + pose.position,
                EMPTY_HAND_ROTATION + pose.rotation,
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        let pivot = self.bones[bone].pivot;
        parent
            * Mat4::from_translation(pivot + position)
            * rotation(angles)
            * Mat4::from_translation(-pivot)
    }

    /// Meshes the arm and every bone below it.
    ///
    /// Vertices stay in model space and in model units; [`Mesh::pose_into`] puts
    /// them in front of the camera.
    #[must_use]
    pub fn mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for (bone, data) in self.bones.iter().enumerate() {
            let first_vertex = mesh.vertices.len();
            for cube in &data.cubes {
                push_cube(cube, &mut mesh);
            }
            if mesh.vertices.len() > first_vertex {
                mesh.parts.push(MeshPart {
                    bone,
                    first_vertex,
                    vertex_count: mesh.vertices.len() - first_vertex,
                });
            }
        }
        mesh
    }
}

/// `Rz(-z) * Ry(y) * Rx(-x)`, Bedrock's `Z-Y-X` order in the space the model is
/// drawn in.
///
/// The `x` angle is applied to a vector first, then `y`, then `z`, which is what
/// a Bedrock model means by writing the angles in `[x, y, z]` order. Both
/// negated axes are the model's own mirror: Bedrock geometry is authored with
/// `x` running opposite to the world it is rendered in, so a positive `x` angle
/// turns a model the other way round once drawn.
#[must_use]
pub fn rotation(radians: Vec3) -> Mat4 {
    Mat4::from_rotation_z(-radians.z)
        * Mat4::from_rotation_y(radians.y)
        * Mat4::from_rotation_x(-radians.x)
}

/// Emits one box: six quads, UV-unfolded from its own `uv` origin.
/// A block held in the hand: a cube of `size` model units centred at `centre`
/// in `bone`'s space, so it rides the arm through the swing and the bob.
///
/// Every corner of the top face samples `top` and every other face samples
/// `side`; both are texture coordinates of one flat colour, which is how a
/// block in the hand gets the same colours as the world's flat-shaded blocks.
#[must_use]
pub fn held_block_mesh(
    bone: usize,
    centre: Vec3,
    size: f32,
    top: [f32; 2],
    side: [f32; 2],
) -> Mesh {
    let mut mesh = Mesh::default();
    let half = Vec3::splat(size * 0.5);
    for face in Face::ALL {
        let normal = face.normal();
        let right = face.right();
        let down = face.down();
        let face_centre = centre + normal * half.dot(normal.abs());
        let (r, d) = (right * half.dot(right.abs()), down * half.dot(down.abs()));
        let uv = if face == Face::Up { top } else { side };
        let base = mesh.vertices.len() as u32;
        for corner in [
            face_centre - r - d,
            face_centre + r - d,
            face_centre + r + d,
            face_centre - r + d,
        ] {
            mesh.vertices.push(HandVertex {
                position: corner.to_array(),
                normal: normal.to_array(),
                uv,
            });
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    mesh.parts.push(MeshPart {
        bone,
        first_vertex: 0,
        vertex_count: mesh.vertices.len(),
    });
    mesh
}

fn push_cube(cube: &Cube, mesh: &mut Mesh) {
    // `inflate` grows the box on both sides of every axis, but the texture
    // layout is the one the uninflated size describes: that is how the jacket
    // layer reuses the same cross with slightly larger geometry.
    let min = cube.origin - Vec3::splat(cube.inflate);
    let max = cube.origin + cube.size + Vec3::splat(cube.inflate);
    let half = (max - min) * 0.5;
    let centre = (min + max) * 0.5;
    let rects = box_uv(cube.uv, cube.size);

    for (face, rect) in Face::ALL.into_iter().zip(rects) {
        let normal = face.normal();
        let right = face.right();
        let down = face.down();
        // Half the box along the face's own axes, so each corner sits on the
        // right edge of the box.
        let along_right = half.dot(right.abs());
        let along_down = half.dot(down.abs());
        let face_centre = centre + normal * half.dot(normal.abs());
        let corners = [
            face_centre - right * along_right - down * along_down,
            face_centre + right * along_right - down * along_down,
            face_centre + right * along_right + down * along_down,
            face_centre - right * along_right + down * along_down,
        ];
        let uvs = [
            [rect.min[0], rect.min[1]],
            [rect.max[0], rect.min[1]],
            [rect.max[0], rect.max[1]],
            [rect.min[0], rect.max[1]],
        ];

        let base = mesh.vertices.len() as u32;
        for (corner, uv) in corners.into_iter().zip(uvs) {
            mesh.vertices.push(HandVertex {
                position: corner.to_array(),
                normal: normal.to_array(),
                uv: [uv[0] / TEXTURE_WIDTH, uv[1] / TEXTURE_HEIGHT],
            });
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rig_is_the_vanilla_arm_and_its_sleeve() {
        let rig = Rig::player();
        assert_eq!(rig.bones[rig.arm].name, "rightArm");
        assert_eq!(rig.bones[rig.arm].pivot, Vec3::new(-5.0, 22.0, 0.0));
        assert_eq!(rig.bones[rig.arm].cubes.len(), 1);
        let cube = &rig.bones[rig.arm].cubes[0];
        assert_eq!(cube.origin, Vec3::new(-8.0, 12.0, -2.0));
        assert_eq!(cube.size, Vec3::new(4.0, 12.0, 4.0));
        assert_eq!(cube.uv, [40.0, 16.0]);
        assert_eq!(cube.inflate, 0.0);

        let sleeve = &rig.bones[rig.sleeve];
        assert_eq!(sleeve.name, "rightSleeve");
        assert_eq!(sleeve.parent, Some(rig.arm));
        assert_eq!(sleeve.pivot, rig.bones[rig.arm].pivot);
        assert_eq!(sleeve.cubes[0].uv, [40.0, 32.0]);
        assert_eq!(sleeve.cubes[0].inflate, 0.25);

        let mesh = rig.mesh();
        assert_eq!(mesh.parts.len(), 2);
        assert_eq!(mesh.parts[0].bone, rig.arm);
        for part in &mesh.parts {
            assert_eq!(part.vertex_count, 24);
        }
        assert_eq!(mesh.vertices.len(), 48);
        assert_eq!(mesh.indices.len(), 72);
    }

    #[test]
    fn box_uv_is_the_vanilla_cross() {
        // The right arm's cells on a 64x64 skin: `u` 40..56, `v` 16..32.
        let rects = box_uv([40.0, 16.0], Vec3::new(4.0, 12.0, 4.0));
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
    }

    #[test]
    fn inflate_grows_the_geometry_and_not_the_texture_layout() {
        let rig = Rig::player();
        let mesh = rig.mesh();
        let low = mesh.vertices[mesh.parts[rig.sleeve].first_vertex..]
            .iter()
            .map(|vertex| Vec3::from(vertex.position))
            .fold(Vec3::splat(f32::MAX), |a, b| a.min(b));
        // The uninflated box's low corner is (-8, 12, -2), a quarter less.
        assert!((low.x - -8.25).abs() < 1e-6, "{low:?}");
        assert!((low.y - 11.75).abs() < 1e-6, "{low:?}");
        assert!((low.z - -2.25).abs() < 1e-6, "{low:?}");
        let rects = box_uv(rig.bones[rig.sleeve].cubes[0].uv, Vec3::new(4.0, 12.0, 4.0));
        assert_eq!(rects[0].min, [44.0, 36.0]);
        assert_eq!(rects[0].max, [48.0, 48.0]);
    }

    #[test]
    fn every_uv_stays_inside_the_skin() {
        let rig = Rig::player();
        for vertex in &rig.mesh().vertices {
            assert!((0.0..=1.0).contains(&vertex.uv[0]), "{:?}", vertex.uv);
            assert!((0.0..=1.0).contains(&vertex.uv[1]), "{:?}", vertex.uv);
        }
    }

    #[test]
    fn each_face_is_the_four_corners_of_its_box() {
        let rig = Rig::player();
        for face in rig.mesh().vertices.as_chunks::<4>().0 {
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
    fn the_rest_pose_lifts_the_arm_out_of_the_players_side() {
        let rig = Rig::player();
        let pivot = rig.bones[rig.arm].pivot;
        // The empty-hand pose moves the shoulder by its own offset; without it
        // the arm would hang at the player's side, out of the camera entirely.
        let shoulder = rig
            .bone_transform(rig.arm, Pose::default())
            .transform_point3(pivot);
        assert!(
            (shoulder - (pivot + EMPTY_HAND_POSITION)).length() < 1e-5,
            "{shoulder:?}"
        );
    }

    #[test]
    fn the_swing_turns_the_arm_about_the_posed_shoulder() {
        let rig = Rig::player();
        let pivot = rig.bones[rig.arm].pivot;
        let swing = Pose {
            rotation: Vec3::new(0.0, 0.0, std::f32::consts::FRAC_PI_2),
            position: Vec3::ZERO,
        };
        let rest = rig.bone_transform(rig.arm, Pose::default());
        let turned = rig.bone_transform(rig.arm, swing);

        // The shoulder stays where the rest pose put it: a swing turns the arm
        // about itself and does not drag it across the screen.
        let shoulder = turned.transform_point3(pivot);
        assert!(
            (shoulder - (pivot + EMPTY_HAND_POSITION)).length() < 1e-5,
            "{shoulder:?}"
        );

        // The hand end moves, and the sleeve, which has no rotation of its own,
        // turns with it.
        let hand = pivot + Vec3::NEG_Y * 10.0;
        let before = rest.transform_point3(hand);
        let after = turned.transform_point3(hand);
        assert!((after - before).length() > 1.0, "{before:?} {after:?}");
        let sleeve = rig.bone_transform(rig.sleeve, swing).transform_point3(hand);
        assert!((sleeve - after).length() < 1e-5, "{sleeve:?} {after:?}");
    }
}
