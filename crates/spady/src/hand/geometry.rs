//! Bedrock geometry, read from `humanoid.geo.json` exactly as Mojang ships it.
//!
//! Nothing about the arm is written down twice. The bones, their pivots, the
//! boxes, their sizes, their `uv` origins, their `inflate` values and even the
//! texture size all come out of the document; the code here only knows the
//! *format*, not the arm.
//!
//! # Units and space
//!
//! Bedrock models are measured in sixteenths of a block, so 16 units make one
//! block; [`UNIT`] is the only conversion the renderer needs. Model space is
//! `+Y` up, `+Z` south (the way the model faces), `+X` west: the player's right
//! arm therefore has a negative `x` pivot, exactly as the file says.
//!
//! # Rotations
//!
//! A bone turns about its own `pivot`, and so does a cube about its own. Both
//! use Bedrock's `Z-Y-X` order: the `x` angle is applied first, then `y`, then
//! `z`. Degrees are converted to radians once, here, so the animation values can
//! stay exactly as the file wrote them.
//!
//! The angles are read in the file's own mirrored space. Model space runs `x`
//! the opposite way to the world the model is drawn in (Blockbench negates `x`
//! on export for exactly this reason), and a mirror reverses the sense of any
//! rotation whose axis lies in the mirrored plane. In the drawing space the
//! product is therefore `Rz(-z) * Ry(y) * Rx(-x)` - see [`rotation`].
//!
//! # Box UV
//!
//! Bedrock skins are not UV-mapped per face. A box declares one `uv` origin and
//! the six faces are unfolded from it in the standard cross:
//!
//! ```text
//!            +----+----+
//!            | up |down|
//!   +----+----+----+----+
//!   |west|north|east|south|
//!   +----+----+----+----+
//! ```
//!
//! [`box_uv`] computes that layout from the box's size and the geometry's
//! `texture_width`/`texture_height`, so a 64x64 skin and a 128x128 skin both map
//! one to one. Each face then gets its texture upright and unmirrored when seen
//! from outside, with the bottom face laid out as Bedrock does - mirrored left
//! to right against the top.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use serde::Deserialize;

use super::animation::Pose;

/// One Bedrock model unit, in blocks: sixteen units make a block.
pub const UNIT: f32 = 1.0 / 16.0;

/// The bone the first-person hand is drawn from.
pub const ARM_BONE: &str = "rightArm";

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
    /// Index into [`Model::bones`].
    pub bone: usize,
    /// First vertex of the run.
    pub first_vertex: usize,
    /// Number of vertices in the run.
    pub vertex_count: usize,
}

/// The meshed boxes of a subtree of bones, in model space.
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
    /// Transforms every part into view space for `pose`.
    ///
    /// `animated` names the bone the pose belongs to; every other bone keeps the
    /// rotation and position the geometry file gives it. `view` is the
    /// camera-space transform, [`crate::hand::HandAssets::view`].
    ///
    /// `out` is reused: a frame's worth of arm is under a hundred vertices, and
    /// reallocating them every frame would be the largest cost of drawing the
    /// hand.
    pub fn pose_into(
        &self,
        model: &Model,
        view: Mat4,
        pose: &Pose,
        animated: Option<usize>,
        out: &mut Self,
    ) {
        out.vertices.clear();
        out.vertices.extend_from_slice(&self.vertices);
        out.indices.clear();
        out.indices.extend_from_slice(&self.indices);
        out.parts.clear();
        out.parts.extend_from_slice(&self.parts);

        for part in &self.parts {
            let transform = view * model.bone_transform(part.bone, animated, pose);
            let linear = Mat3::from_mat4(transform);
            // The camera looks along `-Z` while the model faces `+Z`, so the
            // view mirrors it; a mirrored solid's outward normal is the negated
            // image of the original one.
            let flip = if transform.determinant() < 0.0 {
                -1.0
            } else {
                1.0
            };
            let run = part.first_vertex..part.first_vertex + part.vertex_count;
            for vertex in &mut out.vertices[run] {
                vertex.position = transform
                    .transform_point3(Vec3::from(vertex.position))
                    .to_array();
                let normal = linear * Vec3::from(vertex.normal) * flip;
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
/// The order is the one [`Model::mesh`] emits: north (`-Z`, the face), south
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

    /// The direction texture `u` grows along: the viewer's right, seen from
    /// outside the face.
    fn right(self) -> Vec3 {
        match self {
            Self::North => Vec3::NEG_X,
            Self::South => Vec3::X,
            Self::West => Vec3::Z,
            Self::East => Vec3::NEG_Z,
            // Looking down on the top, the model's back (`+Z`) is up the
            // texture, so `u` grows towards the model's west edge.
            Self::Up => Vec3::NEG_X,
            Self::Down => Vec3::X,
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
    /// Rotation about [`Self::pivot`], in degrees.
    pub rotation: Vec3,
    /// Origin of the box's own rotation; the box centre when the file omits it.
    pub pivot: Vec3,
    /// Whether the texture is mirrored left to right.
    pub mirror: bool,
}

/// One bone: where it turns from, and the boxes attached to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    /// Bone name, e.g. `rightArm`.
    pub name: String,
    /// Index of the parent bone, when the file names one that exists.
    pub parent: Option<usize>,
    /// Rotation origin, in model units.
    pub pivot: Vec3,
    /// Rest rotation about the pivot, in degrees.
    pub rotation: Vec3,
    /// Boxes belonging to this bone.
    pub cubes: Vec<Cube>,
}

/// A whole model, exactly as the geometry file describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// The model's identifier, e.g. `geometry.humanoid.custom`.
    pub identifier: String,
    /// Width of the texture the UVs are measured against, in pixels.
    pub texture_width: f32,
    /// Height of the texture the UVs are measured against, in pixels.
    pub texture_height: f32,
    /// Bones, in file order, with parents resolved to indices.
    pub bones: Vec<Bone>,
    /// Lowercased name to bone index.
    lookup: HashMap<String, usize>,
}

impl Model {
    /// Parses a geometry document, keeping every bone and box in it.
    ///
    /// # Errors
    ///
    /// Returns a message when the document is not a Bedrock geometry file, has
    /// no model in it, or has no usable bone at all.
    pub fn parse(source: &str) -> Result<Self, String> {
        // Mojang's files carry `//` comments, which strict JSON does not allow.
        let cleaned = super::strip_comments(source);
        let file: GeometryFile = serde_json::from_str(&cleaned)
            .map_err(|error| format!("geometry is not valid JSON: {error}"))?;
        let entry = file
            .geometry
            .into_iter()
            .next()
            .ok_or("the geometry file contains no models")?;

        let texture_width = entry.description.texture_width.unwrap_or(64.0);
        let texture_height = entry.description.texture_height.unwrap_or(64.0);
        if !(texture_width > 0.0 && texture_height > 0.0) {
            return Err(format!(
                "the geometry declares an empty texture: {texture_width}x{texture_height}"
            ));
        }

        let bone_inflate = entry.inflate.unwrap_or(0.0);
        let mut bones = Vec::with_capacity(entry.bones.len());
        let mut parents = Vec::with_capacity(entry.bones.len());
        for raw in entry.bones {
            let pivot = Vec3::from(raw.pivot);
            let mut cubes = Vec::with_capacity(raw.cubes.len());
            for cube in raw.cubes {
                let size = Vec3::from(cube.size).max(Vec3::ZERO);
                cubes.push(Cube {
                    origin: Vec3::from(cube.origin),
                    size,
                    uv: cube.uv.unwrap_or([0.0, 0.0]),
                    inflate: cube.inflate.unwrap_or(raw.inflate.unwrap_or(bone_inflate)),
                    rotation: Vec3::from(cube.rotation),
                    // Bedrock turns a cube about its centre when it names no
                    // pivot of its own.
                    pivot: cube
                        .pivot
                        .map(Vec3::from)
                        .unwrap_or(Vec3::from(cube.origin) + size * 0.5),
                    mirror: cube.mirror,
                });
            }
            parents.push(raw.parent);
            bones.push(Bone {
                name: raw.name,
                parent: None,
                pivot,
                rotation: Vec3::from(raw.rotation),
                cubes,
            });
        }

        let mut lookup = HashMap::with_capacity(bones.len());
        for (index, bone) in bones.iter().enumerate() {
            lookup.insert(bone.name.to_ascii_lowercase(), index);
        }
        for (index, parent) in parents.into_iter().enumerate() {
            // An unknown parent degrades to a root, so a model that references a
            // bone it does not have still draws.
            let resolved = parent
                .as_deref()
                .and_then(|name| lookup.get(&name.to_ascii_lowercase()).copied())
                .filter(|parent| *parent != index);
            bones[index].parent = resolved;
        }

        if !bones.iter().any(|bone| !bone.cubes.is_empty()) {
            return Err("the geometry file contains no boxes".to_string());
        }

        Ok(Self {
            identifier: entry.description.identifier,
            texture_width,
            texture_height,
            bones,
            lookup,
        })
    }

    /// The index of the bone called `name`, ignoring case.
    ///
    /// Geometry files spell bones `rightArm` and animation files spell them
    /// `rightarm`, so the comparison has to ignore case.
    #[must_use]
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.lookup.get(&name.to_ascii_lowercase()).copied()
    }

    /// `root` and every bone below it, parents first.
    #[must_use]
    pub fn subtree(&self, root: usize) -> Vec<usize> {
        let mut order = Vec::new();
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            order.push(index);
            // Children are pushed in reverse so the walk keeps file order.
            for (child, bone) in self.bones.iter().enumerate().rev() {
                if bone.parent == Some(index) {
                    stack.push(child);
                }
            }
        }
        order
    }

    /// The transform that takes a point of `bone`'s space to model space.
    ///
    /// The chain from the root multiplies down, so rotating the shoulder carries
    /// the sleeve and the item with it. `pose` is applied to `animated` and to
    /// nothing else: Bedrock has no per-bone pose in these files, and the model's
    /// own `rotation` is added to the animation's, which is how a keyframe that
    /// says `0` leaves a bone at its rest angle.
    #[must_use]
    pub fn bone_transform(&self, bone: usize, animated: Option<usize>, pose: &Pose) -> Mat4 {
        self.bone_transform_at(bone, animated, pose, 0)
    }

    fn bone_transform_at(
        &self,
        bone: usize,
        animated: Option<usize>,
        pose: &Pose,
        depth: usize,
    ) -> Mat4 {
        let parent = self.bones[bone]
            .parent
            // A malformed file can contain a parent cycle; after a few levels
            // stop walking and treat the bone as a root rather than hanging.
            .filter(|_| depth < 32)
            .map(|parent| self.bone_transform_at(parent, animated, pose, depth + 1))
            .unwrap_or(Mat4::IDENTITY);
        parent * self.local_transform(bone, animated, pose)
    }

    /// One bone's own transform: position, rotation and scale about its pivot.
    fn local_transform(&self, bone: usize, animated: Option<usize>, pose: &Pose) -> Mat4 {
        let entry = &self.bones[bone];
        let pose = if animated == Some(bone) {
            *pose
        } else {
            Pose::default()
        };
        let pivot = entry.pivot;
        Mat4::from_translation(pivot + pose.position)
            * rotation(entry.rotation + pose.rotation)
            * Mat4::from_scale(pose.scale)
            * Mat4::from_translation(-pivot)
    }
}

/// `Rz(-z) * Ry(y) * Rx(-x)`, Bedrock's `Z-Y-X` order in the space the model is
/// drawn in.
///
/// The `x` angle is applied to a vector first, then `y`, then `z`, which is what
/// a Bedrock model means by writing the angles in `[x, y, z]` order.
///
/// The two negated axes are the model's own mirror. Bedrock geometry is authored
/// with `x` running opposite to the world it is rendered in, so a positive `x`
/// angle turns a model the other way round once it is drawn; negating `x` and
/// `z` is that mirror applied to the rotation, and it is the convention
/// Blockbench uses when it loads a Bedrock model. Without it a hanging arm given
/// `x: 95` swings backwards into the camera instead of forwards, which is the
/// first thing this module got wrong.
#[must_use]
pub fn rotation(degrees: Vec3) -> Mat4 {
    Mat4::from_rotation_z(-degrees.z.to_radians())
        * Mat4::from_rotation_y(degrees.y.to_radians())
        * Mat4::from_rotation_x(-degrees.x.to_radians())
}

impl Model {
    /// Meshes `root` and every bone below it.
    ///
    /// Vertices stay in model space and in model units; [`Mesh::pose_into`] puts
    /// them in front of the camera.
    #[must_use]
    pub fn mesh(&self, root: usize) -> Mesh {
        let mut mesh = Mesh::default();
        for bone in self.subtree(root) {
            let first_vertex = mesh.vertices.len();
            for cube in &self.bones[bone].cubes {
                self.push_cube(cube, &mut mesh);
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

    /// Emits one box: six quads, UV-unfolded from its own `uv` origin.
    fn push_cube(&self, cube: &Cube, mesh: &mut Mesh) {
        // `inflate` grows the box on both sides of every axis, but the texture
        // layout is the one the uninflated size describes: that is how the
        // second skin layer (sleeves, jacket, hat) reuses the same cross with
        // slightly larger geometry.
        let min = cube.origin - Vec3::splat(cube.inflate);
        let max = cube.origin + cube.size + Vec3::splat(cube.inflate);
        let half = (max - min) * 0.5;
        let centre = (min + max) * 0.5;
        let cube_rotation = rotation(cube.rotation);
        let rects = box_uv(cube.uv, cube.size);
        if cube.mirror {
            log::warn!(
                "a cube is mirrored; the texture is used unmirrored ({:?})",
                cube.uv
            );
        }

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
                // A cube can turn about its own pivot, inside its bone.
                let position = cube.pivot + cube_rotation.transform_vector3(corner - cube.pivot);
                mesh.vertices.push(HandVertex {
                    position: position.to_array(),
                    normal: cube_rotation
                        .transform_vector3(normal)
                        .normalize_or_zero()
                        .to_array(),
                    uv: [uv[0] / self.texture_width, uv[1] / self.texture_height],
                });
            }
            mesh.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

/// The geometry document, cut down to the parts a box needs.
#[derive(Debug, Deserialize)]
struct GeometryFile {
    #[serde(rename = "minecraft:geometry")]
    geometry: Vec<GeometryEntry>,
}

/// One model inside a geometry file.
#[derive(Debug, Deserialize)]
struct GeometryEntry {
    description: Description,
    /// Inflate applied to every box on the model, when the file sets one.
    #[serde(default)]
    inflate: Option<f32>,
    #[serde(default)]
    bones: Vec<RawBone>,
}

/// Metadata about a model.
#[derive(Debug, Deserialize)]
struct Description {
    #[serde(default)]
    identifier: String,
    /// Width of the texture the UVs are measured against.
    #[serde(default)]
    texture_width: Option<f32>,
    /// Height of the texture the UVs are measured against.
    #[serde(default)]
    texture_height: Option<f32>,
}

/// One bone as the file writes it.
#[derive(Debug, Deserialize)]
struct RawBone {
    name: String,
    #[serde(default)]
    parent: Option<String>,
    #[serde(default)]
    pivot: [f32; 3],
    #[serde(default)]
    rotation: [f32; 3],
    /// Inflate applied to every box on this bone.
    #[serde(default)]
    inflate: Option<f32>,
    #[serde(default)]
    cubes: Vec<RawCube>,
}

/// One box as the file writes it.
#[derive(Debug, Deserialize)]
struct RawCube {
    origin: [f32; 3],
    size: [f32; 3],
    /// Top-left corner of the box's box-UV entry, in texels.
    #[serde(default)]
    uv: Option<[f32; 2]>,
    /// How far the box grows on every side.
    #[serde(default)]
    inflate: Option<f32>,
    #[serde(default)]
    rotation: [f32; 3],
    #[serde(default)]
    pivot: Option<[f32; 3]>,
    #[serde(default)]
    mirror: bool,
}
