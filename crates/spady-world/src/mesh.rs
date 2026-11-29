//! Greedy meshing of materialized block grids into quad geometry.
//!
//! This is geometry only: no GPU buffers, no textures, no renderer. Each
//! subchunk layer becomes a vertex/index buffer in a right-handed Y-up space
//! with one unit per block, so a later step can upload it unchanged.
//!
//! # Coordinates
//!
//! A layer's [`block_grid`](crate::SubchunkLayer::block_grid) is in Bedrock's
//! XZY order, `index = x * 256 + z * 16 + y`, with Y changing fastest. Meshes are
//! emitted with `x` and `z` running up from the subchunk's chunk column origin
//! and `y` up from `index * 16`.
//!
//! # Layers
//!
//! Every layer is meshed on its own, because a waterlogged block occupies the
//! same cell in two layers and no single voxel array can hold both. Within a
//! layer, water is [`Translucent`](VoxelVisibility::Translucent): faces of a
//! solid block that touch water are kept, while faces between two water blocks
//! are dropped. Occlusion *between* layers is not modelled yet, so the fluid
//! faces of a waterlogged block are emitted even where a solid block shares the
//! cell.
//!
//! # Borders
//!
//! Each layer is meshed in isolation with one block of empty space padding, so
//! faces on a subchunk's outer border are always emitted. Culling those against
//! neighbouring subchunks is a later step.

use std::time::Instant;

use block_mesh::ndshape::{ConstShape, ConstShape3u32};
use block_mesh::{
    greedy_quads, GreedyQuadsBuffer, MergeVoxel, Voxel, VoxelVisibility, RIGHT_HANDED_Y_UP_CONFIG,
};
use glam::Vec3;

use crate::{
    ChunkData, SpadyWorld, SubchunkLayer, AIR_BLOCK_ID, BLOCKS_PER_SUBCHUNK, BLOCK_EXTENT,
    WATER_BLOCK_ID,
};

/// Edge length of a layer's grid plus one block of padding on each side.
/// `block-mesh` reads a 3x3x3 kernel around every interior voxel, so the border
/// has to exist in the array.
const PADDED_EXTENT: u32 = BLOCK_EXTENT as u32 + 2;

const _: () = assert!(PADDED_EXTENT == 18);

/// `block-mesh` shape of a padded layer.
type PaddedShape = ConstShape3u32<18, 18, 18>;

/// One vertex of a meshed subchunk.
///
/// The layout is upload-ready: three `f32` position components, three `f32`
/// normal components, then a `u32` block id, with no padding bytes, so
/// [`bytemuck::cast_slice`] reinterprets a `&[MeshVertex]` as vertex buffer data.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshVertex {
    /// Block-space position in world coordinates.
    pub position: Vec3,
    /// Outward surface normal, one of the six unit axes.
    pub normal: Vec3,
    /// Hardcoded block ID of the block this vertex belongs to.
    pub block_id: u32,
}

/// A vertex/index buffer for quads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Four vertices per quad, in `block_mesh`'s corner order.
    pub vertices: Vec<MeshVertex>,
    /// Triangle indices, six per quad.
    pub indices: Vec<u32>,
}

impl Mesh {
    /// Quads in this mesh.
    #[must_use]
    pub fn quad_count(&self) -> usize {
        self.indices.len() / 6
    }

    /// Triangles in this mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether this mesh has no geometry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// The mesh of one subchunk, keeping track of where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkMesh {
    /// Chunk X coordinate.
    pub x: i32,
    /// Chunk Z coordinate.
    pub z: i32,
    /// Subchunk Y index.
    pub index: i8,
    /// All of the subchunk's layers meshed into one buffer.
    pub mesh: Mesh,
}

impl ChunkMesh {
    /// World-space origin of this subchunk's minimum corner.
    #[must_use]
    pub fn origin(&self) -> Vec3 {
        subchunk_origin(self.x, self.z, self.index)
    }
}

/// Meshes for a whole world, plus the cost of producing them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldMesh {
    /// One entry per non-empty subchunk.
    pub chunks: Vec<ChunkMesh>,
    /// Wall-clock time spent meshing every subchunk.
    pub mesh_ms: u128,
    /// Total quads across all chunks.
    pub quad_count: usize,
    /// Total vertices across all chunks.
    pub vertex_count: usize,
    /// Total triangles across all chunks.
    pub triangle_count: usize,
}

/// Voxel adapter that tells `block-mesh` how each block ID behaves.
#[derive(Clone, Copy, PartialEq, Eq)]
struct VoxelCell(u16);

impl Voxel for VoxelCell {
    fn get_visibility(&self) -> VoxelVisibility {
        match self.0 {
            AIR_BLOCK_ID => VoxelVisibility::Empty,
            WATER_BLOCK_ID => VoxelVisibility::Translucent,
            _ => VoxelVisibility::Opaque,
        }
    }
}

impl MergeVoxel for VoxelCell {
    /// Quads may only span blocks with the same ID, so a greedy quad never
    /// straddles two materials.
    type MergeValue = u16;

    fn merge_value(&self) -> u16 {
        self.0
    }
}

/// Linear index of local block `(x, y, z)` in a layer's grid.
#[inline]
fn grid_index(x: usize, y: usize, z: usize) -> usize {
    x * BLOCK_EXTENT * BLOCK_EXTENT + z * BLOCK_EXTENT + y
}

/// World-space origin of a subchunk's minimum corner.
fn subchunk_origin(x: i32, z: i32, index: i8) -> Vec3 {
    let edge = BLOCK_EXTENT as f32;
    Vec3::new(x as f32 * edge, index as f32 * edge, z as f32 * edge)
}

/// Greedy-meshes one storage layer, placing the result at `origin`.
///
/// Returns an empty mesh if `layer.block_grid` is not [`BLOCKS_PER_SUBCHUNK`]
/// entries long rather than indexing past the end.
#[must_use]
pub fn mesh_layer(layer: &SubchunkLayer, origin: Vec3) -> Mesh {
    let mut mesh = Mesh::default();
    if layer.block_grid.len() != BLOCKS_PER_SUBCHUNK {
        return mesh;
    }

    let mut voxels = [VoxelCell(AIR_BLOCK_ID); PaddedShape::SIZE as usize];
    for x in 0..BLOCK_EXTENT {
        for y in 0..BLOCK_EXTENT {
            for z in 0..BLOCK_EXTENT {
                let block_id = layer.block_grid[grid_index(x, y, z)];
                if block_id == AIR_BLOCK_ID {
                    continue;
                }
                let padded = PaddedShape::linearize([x as u32 + 1, y as u32 + 1, z as u32 + 1]);
                voxels[padded as usize] = VoxelCell(block_id);
            }
        }
    }

    let mut buffer = GreedyQuadsBuffer::new(voxels.len());
    greedy_quads(
        &voxels,
        &PaddedShape {},
        [0, 0, 0],
        [PADDED_EXTENT - 1; 3],
        &RIGHT_HANDED_Y_UP_CONFIG.faces,
        &mut buffer,
    );

    for (face, quads) in RIGHT_HANDED_Y_UP_CONFIG
        .faces
        .iter()
        .zip(buffer.quads.groups.iter())
    {
        let normal = Vec3::from(face.quad_mesh_normals()[0]);
        for quad in quads {
            // Every voxel in a quad shares this merge value, so reading it from
            // the quad's minimum voxel names the whole quad.
            let block_id = voxels[PaddedShape::linearize(quad.minimum) as usize].0;
            let start = mesh.vertices.len() as u32;
            for position in face.quad_mesh_positions(quad, 1.0) {
                mesh.vertices.push(MeshVertex {
                    // `block_mesh` works in padded coordinates; shifting by the
                    // padding puts the subchunk's minimum corner at `origin`.
                    position: origin + (Vec3::from(position) - Vec3::ONE),
                    normal,
                    block_id: u32::from(block_id),
                });
            }
            mesh.indices
                .extend_from_slice(&face.quad_mesh_indices(start));
        }
    }

    mesh
}

/// Meshes every layer of one subchunk into a single buffer.
#[must_use]
pub fn mesh_chunk(chunk: &ChunkData) -> ChunkMesh {
    let origin = subchunk_origin(chunk.x, chunk.z, chunk.index);
    let mut mesh = Mesh::default();
    for layer in &chunk.layers {
        let layer_mesh = mesh_layer(layer, origin);
        let offset = mesh.vertices.len() as u32;
        mesh.vertices.extend_from_slice(&layer_mesh.vertices);
        mesh.indices
            .extend(layer_mesh.indices.iter().map(|index| index + offset));
    }

    ChunkMesh {
        x: chunk.x,
        z: chunk.z,
        index: chunk.index,
        mesh,
    }
}

/// Meshes every subchunk of a loaded world.
#[must_use]
pub fn mesh_world(world: &SpadyWorld) -> WorldMesh {
    let started = Instant::now();
    let chunks: Vec<ChunkMesh> = world.chunks.iter().map(mesh_chunk).collect();
    let mesh_ms = started.elapsed().as_millis();

    WorldMesh {
        quad_count: chunks.iter().map(|chunk| chunk.mesh.quad_count()).sum(),
        vertex_count: chunks.iter().map(|chunk| chunk.mesh.vertices.len()).sum(),
        triangle_count: chunks.iter().map(|chunk| chunk.mesh.triangle_count()).sum(),
        chunks,
        mesh_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockState;

    fn layer_of(grid: Vec<u16>) -> SubchunkLayer {
        SubchunkLayer {
            bits_per_index: 4,
            palette_type: 0,
            palette: vec![BlockState {
                name: "minecraft:stone".to_string(),
                version: 0,
                states: Vec::new(),
            }],
            block_grid: grid,
        }
    }

    /// A grid of air with `blocks` written at their local coordinates.
    fn grid_with(blocks: &[(usize, usize, usize, u16)]) -> Vec<u16> {
        let mut grid = vec![AIR_BLOCK_ID; BLOCKS_PER_SUBCHUNK];
        for &(x, y, z, id) in blocks {
            grid[grid_index(x, y, z)] = id;
        }
        grid
    }

    fn solid(id: u16) -> Vec<u16> {
        vec![id; BLOCKS_PER_SUBCHUNK]
    }

    /// Quads as `(block_id, normal, min corner, max corner)`.
    fn quads(mesh: &Mesh) -> Vec<(u32, Vec3, Vec3, Vec3)> {
        mesh.indices
            .chunks_exact(6)
            .map(|indices| {
                let first = mesh.vertices[indices[0] as usize];
                let mut min = first.position;
                let mut max = first.position;
                for index in indices {
                    let position = mesh.vertices[*index as usize].position;
                    min = min.min(position);
                    max = max.max(position);
                }
                (first.block_id, first.normal, min, max)
            })
            .collect()
    }

    /// The quad lies flat on its normal: zero span along that axis, and the two
    /// remaining spans adding up to `plane_span_sum`.
    fn assert_flat_quad(normal: Vec3, min: Vec3, max: Vec3, plane_span_sum: f32) {
        let span = max - min;
        assert_eq!(
            span.dot(normal.abs()),
            0.0,
            "quad is not flat on {normal:?}"
        );
        assert_eq!(
            span.element_sum(),
            plane_span_sum,
            "unexpected quad extent {span:?}"
        );
    }

    #[test]
    fn air_meshes_to_nothing() {
        let mesh = mesh_layer(&layer_of(grid_with(&[])), Vec3::ZERO);
        assert!(mesh.is_empty());
        assert_eq!(mesh.vertices.len(), 0);
    }

    #[test]
    fn a_lone_block_emits_all_six_faces() {
        let block_min = Vec3::new(3.0, 4.0, 5.0);
        let mesh = mesh_layer(&layer_of(grid_with(&[(3, 4, 5, 1)])), Vec3::ZERO);
        assert_eq!(mesh.quad_count(), 6);
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.triangle_count(), 12);

        for (block_id, normal, min, max) in quads(&mesh) {
            assert_eq!(block_id, 1);
            assert_eq!(normal.abs().element_sum(), 1.0);
            assert!(min.cmpge(block_min).all() && max.cmple(block_min + Vec3::ONE).all());
            assert_flat_quad(normal, min, max, 2.0);
        }
    }

    #[test]
    fn adjacent_blocks_merge_into_one_box() {
        // Two touching blocks form a 2x1x1 cuboid: six quads, and the shared
        // face is gone rather than emitted twice.
        let mesh = mesh_layer(
            &layer_of(grid_with(&[(0, 0, 0, 1), (1, 0, 0, 1)])),
            Vec3::ZERO,
        );
        assert_eq!(mesh.quad_count(), 6);
        let top = quads(&mesh)
            .into_iter()
            .find(|(_, normal, _, _)| *normal == Vec3::Y)
            .expect("+Y quad");
        assert_flat_quad(top.1, top.2, top.3, 3.0);
        assert_eq!((top.2.x, top.3.x), (0.0, 2.0));

        // Blocks with a gap between them keep every face.
        let split = mesh_layer(
            &layer_of(grid_with(&[(0, 0, 0, 1), (2, 0, 0, 1)])),
            Vec3::ZERO,
        );
        assert_eq!(split.quad_count(), 12);
    }

    #[test]
    fn a_solid_layer_collapses_to_one_quad_per_face() {
        let mesh = mesh_layer(&layer_of(solid(1)), Vec3::ZERO);
        assert_eq!(mesh.quad_count(), 6);
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.triangle_count(), 12);

        // Greedy meshing turns 4096 blocks into six full-face quads.
        for (block_id, normal, min, max) in quads(&mesh) {
            assert_eq!(block_id, 1);
            assert!(min.cmpge(Vec3::ZERO).all() && max.cmple(Vec3::splat(16.0)).all());
            assert_flat_quad(normal, min, max, 32.0);
        }
    }

    #[test]
    fn different_block_ids_never_merge_into_one_quad() {
        let mut blocks = Vec::new();
        for x in 0..8 {
            blocks.push((x, 0, 0, 1));
        }
        for x in 8..16 {
            blocks.push((x, 0, 0, 2));
        }
        let mesh = mesh_layer(&layer_of(grid_with(&blocks)), Vec3::ZERO);

        let top: Vec<_> = quads(&mesh)
            .into_iter()
            .filter(|(_, normal, _, _)| *normal == Vec3::Y)
            .collect();
        assert_eq!(top.len(), 2, "one +Y quad per material");
        let stone = top.iter().find(|quad| quad.0 == 1).expect("stone quad");
        let dirt = top.iter().find(|quad| quad.0 == 2).expect("dirt quad");
        assert_eq!((stone.2.x, stone.3.x), (0.0, 8.0));
        assert_eq!((dirt.2.x, dirt.3.x), (8.0, 16.0));
    }

    #[test]
    fn water_is_translucent_but_solid_faces_against_it_survive() {
        // A full water layer: all six faces face air.
        let water_mesh = mesh_layer(&layer_of(solid(WATER_BLOCK_ID)), Vec3::ZERO);
        assert_eq!(water_mesh.quad_count(), 6);

        // Stone touching water: stone keeps the face toward the water, water
        // drops the face toward the stone.
        let mesh = mesh_layer(
            &layer_of(grid_with(&[(0, 0, 0, 1), (1, 0, 0, WATER_BLOCK_ID)])),
            Vec3::ZERO,
        );
        let quads = quads(&mesh);
        assert_eq!(quads.iter().filter(|quad| quad.0 == 1).count(), 6);
        assert_eq!(
            quads
                .iter()
                .filter(|quad| quad.0 == u32::from(WATER_BLOCK_ID))
                .count(),
            5
        );
    }

    #[test]
    fn vertices_are_placed_at_the_subchunk_origin() {
        let chunk = ChunkData {
            x: 2,
            z: -3,
            index: 5,
            layers: vec![layer_of(grid_with(&[(0, 0, 0, 1)]))],
        };
        let meshed = mesh_chunk(&chunk);
        let origin = Vec3::new(32.0, 80.0, -48.0);
        assert_eq!(meshed.origin(), origin);
        for vertex in &meshed.mesh.vertices {
            assert!(
                vertex.position.cmpge(origin).all()
                    && vertex.position.cmple(origin + Vec3::ONE).all(),
                "vertex {:?} outside the first block",
                vertex.position
            );
        }
    }

    #[test]
    fn every_index_points_at_a_vertex() {
        let mesh = mesh_layer(&layer_of(grid_with(&[(5, 5, 5, 3)])), Vec3::ZERO);
        let vertex_count = mesh.vertices.len() as u32;
        assert!(mesh.indices.iter().all(|&index| index < vertex_count));
        // Two triangles per quad, sharing four vertices.
        assert_eq!(mesh.indices.len(), 6 * mesh.quad_count());
    }

    #[test]
    fn layers_concatenate_into_one_chunk_mesh() {
        let chunk = ChunkData {
            x: 0,
            z: 0,
            index: 0,
            layers: vec![layer_of(solid(1)), layer_of(solid(WATER_BLOCK_ID))],
        };

        let meshed = mesh_chunk(&chunk);
        assert_eq!(meshed.mesh.quad_count(), 12);
        assert_eq!(meshed.mesh.vertices.len(), 48);
        let ids: std::collections::BTreeSet<u32> =
            meshed.mesh.vertices.iter().map(|v| v.block_id).collect();
        assert_eq!(
            ids.into_iter().collect::<Vec<_>>(),
            vec![1, u32::from(WATER_BLOCK_ID)]
        );
        // The second layer's indices must point past the first layer's vertices.
        assert!(meshed.mesh.indices.iter().any(|&index| index >= 24));
    }

    #[test]
    fn a_grid_of_the_wrong_length_is_not_indexed() {
        let mut layer = layer_of(solid(1));
        layer.block_grid.truncate(12);
        assert!(mesh_layer(&layer, Vec3::ZERO).is_empty());
    }
}
