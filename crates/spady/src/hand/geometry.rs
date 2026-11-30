//! Reading `humanoid.custom.geo.json` and turning the right arm into a box.
//!
//! Bedrock models are JSON: a list of bones, each with a pivot and a list of
//! boxes. The first-person hand only needs one of them, `rightArm`, so the
//! document is parsed into exactly the fields that describe that box and the
//! rest is ignored. That keeps the type definitions small and means an
//! unfamiliar field in a newer file cannot stop the hand from loading.
//!
//! # Units
//!
//! Every number in a Bedrock model is in sixteenths of a block, and the model
//! space has `+Y` up and the player facing `-Z`, which is the same space the
//! world uses. Positions are therefore divided by [`UNIT`] once, here, so the
//! rest of the renderer works in blocks.
//!
//! # UV layout
//!
//! A box's `uv` is the top-left corner of its entry in the skin texture, and the
//! texture space it occupies is a cross: a top strip of two `size.z` by
//! `size.x` rectangles followed by a row holding both sides and both ends. That
//! is the layout every Bedrock and Minecraft skin is painted in, so the
//! mapping below is what makes an arm look like its skin rather than noise.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::Deserialize;

/// One model unit, in blocks.
pub const UNIT: f32 = 1.0 / 16.0;

/// The bone the first-person hand is drawn from.
pub const ARM_BONE: &str = "rightArm";

/// A vertex of the hand box.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HandVertex {
    /// Position relative to the bone's pivot, in blocks.
    pub position: [f32; 3],
    /// Outward normal, in model space.
    pub normal: [f32; 3],
    /// Texture coordinate, `0..1` with `v` growing down the image.
    pub uv: [f32; 2],
}

/// A meshed bone: the arm as six quads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HandMesh {
    /// Vertices, four per face.
    pub vertices: Vec<HandVertex>,
    /// Two triangles per face.
    pub indices: Vec<u32>,
}

/// The whole geometry document, cut down to the parts a box needs.
#[derive(Debug, Deserialize)]
pub struct GeometryFile {
    /// Bedrock format version, kept for logging.
    #[serde(default)]
    pub format_version: String,
    /// Models in this file.
    #[serde(rename = "minecraft:geometry")]
    pub geometry: Vec<GeometryEntry>,
}

/// One model inside a geometry file.
#[derive(Debug, Deserialize)]
pub struct GeometryEntry {
    /// Identifier, texture size and bounds.
    pub description: Description,
    /// The bones that make up the model.
    #[serde(default)]
    pub bones: Vec<Bone>,
}

/// Metadata about a model.
#[derive(Debug, Deserialize)]
pub struct Description {
    /// The model's identifier, e.g. `geometry.humanoid.custom`.
    #[serde(default)]
    pub identifier: String,
    /// Width of the texture the UVs are measured against, in pixels.
    #[serde(default = "default_texture_size")]
    pub texture_width: f32,
    /// Height of the texture the UVs are measured against, in pixels.
    #[serde(default = "default_texture_size")]
    pub texture_height: f32,
}

fn default_texture_size() -> f32 {
    64.0
}

/// One bone: where it rotates from, and the boxes attached to it.
#[derive(Debug, Deserialize)]
pub struct Bone {
    /// Bone name, e.g. `rightArm`.
    pub name: String,
    /// Parent bone, which is ignored: only the arm's own box is drawn.
    #[serde(default)]
    pub parent: Option<String>,
    /// Rotation origin of the bone, in model units.
    #[serde(default)]
    pub pivot: [f32; 3],
    /// Rest rotation of the bone, in degrees.
    #[serde(default)]
    pub rotation: [f32; 3],
    /// Boxes belonging to this bone.
    #[serde(default)]
    pub cubes: Vec<Cube>,
}

/// One box on a bone.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Cube {
    /// Corner of the box with the smallest coordinates, in model units.
    pub origin: [f32; 3],
    /// Extent of the box along each axis, in model units.
    pub size: [f32; 3],
    /// Top-left corner of the box's texture entry, in pixels.
    #[serde(default)]
    pub uv: [f32; 2],
    /// Rotation of the box about its own pivot, in degrees.
    #[serde(default)]
    pub rotation: [f32; 3],
    /// Origin of the box's own rotation.
    #[serde(default)]
    pub pivot: [f32; 3],
    /// Whether the texture is mirrored, which this renderer does not support.
    #[serde(default)]
    pub mirror: bool,
}

/// The arm, ready to be meshed.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmBox {
    /// Name of the bone it came from.
    pub bone: String,
    /// Rotation origin, in model units.
    pub pivot: Vec3,
    /// The box itself.
    pub cube: Cube,
    /// Texture the UVs are measured against.
    pub texture: (f32, f32),
}

impl ArmBox {
    /// The right arm as the vanilla player model defines it.
    ///
    /// Used when the geometry file is not on the device, so the hand still
    /// appears instead of the frame being silently armless. The numbers are the
    /// ones in Mojang's `humanoid.custom.geo.json`, whose origin sits at the
    /// feet: the shoulder is at y 22 and the arm hangs from y 24 down to y 12.
    #[must_use]
    pub fn vanilla() -> Self {
        Self {
            bone: ARM_BONE.to_string(),
            pivot: Vec3::new(-5.0, 22.0, 0.0),
            cube: Cube {
                origin: [-8.0, 12.0, -2.0],
                size: [4.0, 12.0, 4.0],
                uv: [40.0, 16.0],
                rotation: [0.0; 3],
                pivot: [0.0; 3],
                mirror: false,
            },
            texture: (64.0, 64.0),
        }
    }

    /// Turns the box into triangles, positioned relative to the pivot.
    ///
    /// Rotating about the pivot is what makes a swing look like an arm rather
    /// than a box spinning around its middle, so the pivot is subtracted here
    /// and the animation matrices never need to know about it.
    #[must_use]
    pub fn mesh(&self) -> HandMesh {
        let size = Vec3::from(self.cube.size);
        let origin = Vec3::from(self.cube.origin) - self.pivot;
        // Corner positions in blocks, relative to the pivot.
        let low = origin * UNIT;
        let high = (origin + size) * UNIT;
        if self.cube.mirror {
            log::warn!("the arm cube is mirrored; the texture is used unmirrored");
        }

        let (width, height, depth) = (size.x, size.y, size.z);
        let (u, v) = (self.cube.uv[0], self.cube.uv[1]);
        let (texture_width, texture_height) = self.texture;

        // Image-space rectangles for each face, in the standard block layout.
        let rects = [
            // -X
            (u + depth + width, v + depth, depth, height),
            // +X
            (u, v + depth, depth, height),
            // -Y
            (u + depth + width, v, width, depth),
            // +Y
            (u + depth, v, width, depth),
            // -Z
            (u + depth, v + depth, width, height),
            // +Z
            (u + depth * 2.0 + width, v + depth, width, height),
        ];
        // Corners of each face, in the order the layout above assigns UVs to.
        let faces = [
            [
                (low.x, high.y, low.z),
                (low.x, high.y, high.z),
                (low.x, low.y, high.z),
                (low.x, low.y, low.z),
            ],
            [
                (high.x, high.y, high.z),
                (high.x, high.y, low.z),
                (high.x, low.y, low.z),
                (high.x, low.y, high.z),
            ],
            [
                (low.x, low.y, low.z),
                (low.x, low.y, high.z),
                (high.x, low.y, high.z),
                (high.x, low.y, low.z),
            ],
            [
                (low.x, high.y, high.z),
                (low.x, high.y, low.z),
                (high.x, high.y, low.z),
                (high.x, high.y, high.z),
            ],
            // The face at the low edge of Z: the front of the skin.
            [
                (high.x, low.y, low.z),
                (low.x, low.y, low.z),
                (low.x, high.y, low.z),
                (high.x, high.y, low.z),
            ],
            // The face at the high edge of Z: the back of the skin.
            [
                (high.x, high.y, high.z),
                (low.x, high.y, high.z),
                (low.x, low.y, high.z),
                (high.x, low.y, high.z),
            ],
        ];
        const NORMALS: [[f32; 3]; 6] = [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ];

        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);
        for (face, (rect, corners)) in rects.iter().zip(faces).enumerate() {
            let (ru, rv, rw, rh) = *rect;
            // UVs are measured in texels, so normalise against the texture the
            // geometry declares rather than the size of the PNG.
            let left = ru / texture_width;
            let right = (ru + rw) / texture_width;
            let top = rv / texture_height;
            let bottom = (rv + rh) / texture_height;
            let uvs = [[left, top], [right, top], [right, bottom], [left, bottom]];
            let base = vertices.len() as u32;
            for (corner, uv) in corners.into_iter().zip(uvs) {
                vertices.push(HandVertex {
                    position: [corner.0, corner.1, corner.2],
                    normal: NORMALS[face],
                    uv,
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        HandMesh { vertices, indices }
    }
}

/// Parses a geometry document and picks the arm out of it.
///
/// `requested` is the bone to use; when it is not in the file the first bone
/// with `arm` in its name is taken instead, so a file that renames the bone
/// still works.
///
/// # Errors
///
/// Returns a message when the document has no model, or the model has no bone
/// with a box on it.
pub fn parse_geometry(source: &str, requested: &str) -> Result<ArmBox, String> {
    // Mojang's files carry `//` comments, which strict JSON does not allow.
    let cleaned = super::strip_comments(source);
    let file: GeometryFile = serde_json::from_str(&cleaned)
        .map_err(|error| format!("geometry is not valid JSON: {error}"))?;
    let entry = file
        .geometry
        .first()
        .ok_or("the geometry file contains no models")?;

    let matches = |bone: &Bone| bone.name.eq_ignore_ascii_case(requested);
    let fallback = |bone: &Bone| bone.name.to_ascii_lowercase().contains("arm");
    let bone = entry
        .bones
        .iter()
        .find(|bone| matches(bone) && !bone.cubes.is_empty())
        .or_else(|| {
            entry
                .bones
                .iter()
                .find(|bone| fallback(bone) && !bone.cubes.is_empty())
        })
        .ok_or_else(|| format!("no bone named {requested:?} with a box in the geometry file"))?;

    let cube = bone
        .cubes
        .first()
        .ok_or_else(|| format!("bone {:?} has no boxes", bone.name))?;
    Ok(ArmBox {
        bone: bone.name.clone(),
        pivot: Vec3::from(bone.pivot),
        cube: Cube {
            origin: cube.origin,
            size: cube.size,
            uv: cube.uv,
            rotation: cube.rotation,
            pivot: cube.pivot,
            mirror: cube.mirror,
        },
        texture: (
            entry.description.texture_width,
            entry.description.texture_height,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A miniature geometry file with the arm reduced to a single box.
    const SAMPLE: &str = r#"{
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.humanoid.custom",
                "texture_width": 64,
                "texture_height": 64
            },
            "bones": [
                { "name": "body", "pivot": [0, 24, 0], "cubes": [
                    { "origin": [-4, 12, -2], "size": [8, 12, 4], "uv": [16, 16] }
                ]},
                { "name": "rightArm", "pivot": [-5, 2, 0], "cubes": [
                    { "origin": [-8, -2, -2], "size": [4, 12, 4], "uv": [40, 16] }
                ]}
            ]
        }]
    }"#;

    #[test]
    fn the_right_arm_is_found_by_name() {
        let arm = parse_geometry(SAMPLE, ARM_BONE).unwrap();
        assert_eq!(arm.bone, "rightArm");
        assert_eq!(arm.pivot, Vec3::new(-5.0, 2.0, 0.0));
        assert_eq!(arm.cube.size, [4.0, 12.0, 4.0]);
        assert_eq!(arm.cube.uv, [40.0, 16.0]);
        assert_eq!(arm.texture, (64.0, 64.0));
    }

    #[test]
    fn a_missing_arm_bone_falls_back_to_any_arm() {
        let renamed = SAMPLE.replace("\"rightArm\"", "\"Right_Arm_Bone\"");
        let arm = parse_geometry(&renamed, ARM_BONE).unwrap();
        assert_eq!(arm.bone, "Right_Arm_Bone");
    }

    #[test]
    fn the_box_is_centred_on_the_pivot_and_scaled_to_blocks() {
        let arm = ArmBox::vanilla();
        let mesh = arm.mesh();
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);

        // The box runs from (-8,12,-2) to (-4,24,2) in model units, minus the
        // pivot at (-5,22,0): that is -3..1, -10..2, -2..2 sixteenths, so the arm
        // hangs below the shoulder rather than straddling it.
        let positions: Vec<Vec3> = mesh
            .vertices
            .iter()
            .map(|vertex| Vec3::from(vertex.position))
            .collect();
        let min = positions
            .iter()
            .fold(Vec3::splat(f32::MAX), |a, b| a.min(*b));
        let max = positions
            .iter()
            .fold(Vec3::splat(f32::MIN), |a, b| a.max(*b));
        assert!(
            (min - Vec3::new(-3.0, -10.0, -2.0) * UNIT).length() < 1e-6,
            "{min:?}"
        );
        assert!(
            (max - Vec3::new(1.0, 2.0, 2.0) * UNIT).length() < 1e-6,
            "{max:?}"
        );
    }

    #[test]
    fn each_face_samples_its_own_cell_of_the_skin() {
        // The classic block layout, in texels for the arm at uv (40, 16) with a
        // size of 4x12x4: two cells on the top strip, then four side faces.
        let expected = [
            ([-1.0, 0.0, 0.0], 48.0), // left
            ([1.0, 0.0, 0.0], 40.0),  // right
            ([0.0, -1.0, 0.0], 48.0), // bottom
            ([0.0, 1.0, 0.0], 44.0),  // top
            ([0.0, 0.0, -1.0], 44.0), // front
            ([0.0, 0.0, 1.0], 52.0),  // back
        ];
        for (face, (normal, left)) in ArmBox::vanilla()
            .mesh()
            .vertices
            .chunks_exact(4)
            .zip(expected)
        {
            assert_eq!(face[0].normal, normal, "{face:?}");
            let min_u = face
                .iter()
                .map(|vertex| vertex.uv[0])
                .fold(f32::MAX, f32::min);
            assert!(
                (min_u * 64.0 - left).abs() < 1e-4,
                "face {normal:?} starts at texel {}",
                min_u * 64.0
            );
        }
    }

    #[test]
    fn every_face_has_the_four_corners_of_the_box() {
        let mesh = ArmBox::vanilla().mesh();
        for face in mesh.vertices.chunks_exact(4) {
            // Each face must span two of the three axes, which means exactly one
            // component is constant across its corners.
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
    fn the_uvs_stay_inside_the_skin_texture() {
        for vertex in ArmBox::vanilla().mesh().vertices {
            assert!((0.0..=1.0).contains(&vertex.uv[0]), "{:?}", vertex.uv);
            assert!((0.0..=1.0).contains(&vertex.uv[1]), "{:?}", vertex.uv);
        }
        // The arm occupies 40..56 by 16..32 on a 64x64 skin.
        let mesh = ArmBox::vanilla().mesh();
        let left = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.uv[0])
            .fold(f32::MAX, f32::min);
        let right = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.uv[0])
            .fold(f32::MIN, f32::max);
        assert!((left - 40.0 / 64.0).abs() < 1e-6, "{left}");
        assert!((right - 56.0 / 64.0).abs() < 1e-6, "{right}");
    }

    #[test]
    fn a_file_without_an_arm_is_an_error() {
        let empty = r#"{ "minecraft:geometry": [{ "description": {}, "bones": [] }] }"#;
        assert!(parse_geometry(empty, ARM_BONE).is_err());
        assert!(parse_geometry("{}", ARM_BONE).is_err());
        assert!(parse_geometry("not json", ARM_BONE).is_err());
    }
}
