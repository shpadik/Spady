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
//! Column meshes use neighbouring subchunks as padding, including a read-only
//! halo of adjacent columns. Missing or malformed layers remain air. Layers
//! only occlude the matching storage layer, preserving waterlogged geometry.
//! The standalone layer/chunk helpers retain isolated, empty-padding semantics.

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

/// Compact terrain upload, with positions relative to a column's X/Z origin.
///
/// Word 0 holds X (5 bits), Z (5), Y + 2048 (13), and an axis normal (3).
/// Word 1 preserves the entire material ID. Inclusive section corners fit in
/// X/Z 0..=16 and Y -2048..=2048, including the top of section 127.
/// CPU meshes stay float-based for arbitrary tool geometry; runtime columns
/// upload this representation and share one origin per draw, not per vertex.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PackedMeshVertex {
    /// Packed local coordinates and outward axis normal.
    pub geometry: u32,
    /// Full block ID, without narrowing or truncation.
    pub block_id: u32,
}

impl PackedMeshVertex {
    /// Returns `None` for non-voxel/tool geometry instead of silently quantizing
    /// it. The renderer falls back to the full float layout for such a column.
    #[must_use]
    pub fn pack(vertex: MeshVertex, column: (i32, i32)) -> Option<Self> {
        let p = vertex.position - Vec3::new(column.0 as f32 * 16.0, 0.0, column.1 as f32 * 16.0);
        if !p.is_finite()
            || p.fract() != Vec3::ZERO
            || p.x < 0.0
            || p.x > 16.0
            || p.z < 0.0
            || p.z > 16.0
            || p.y < -2048.0
            || p.y > 2048.0
        {
            return None;
        }
        let normal = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ]
        .iter()
        .position(|&n| n == vertex.normal)? as u32;
        Some(Self {
            geometry: p.x as u32
                | ((p.z as u32) << 5)
                | (((p.y as i32 + 2048) as u32) << 10)
                | (normal << 23),
            block_id: vertex.block_id,
        })
    }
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

/// Reusable working memory for meshing one layer after another.
///
/// The voxel grid and the quad buffer are both thousands of elements, and a
/// world holds thousands of layers. Building them per layer spends more time on
/// allocation and initialisation than on the meshing itself, so each meshing
/// thread keeps one [`ColumnMesher`] and reuses it for every layer it handles.
pub struct ColumnMesher {
    /// The padded 18x18x18 grid `block-mesh` walks.
    voxels: [VoxelCell; PaddedShape::SIZE as usize],
    /// The quads the greedy pass fills. Its per-face vectors keep their capacity
    /// across resets.
    quads: GreedyQuadsBuffer,
}

impl ColumnMesher {
    fn new() -> Self {
        Self {
            voxels: [VoxelCell(AIR_BLOCK_ID); PaddedShape::SIZE as usize],
            quads: GreedyQuadsBuffer::new(PaddedShape::SIZE as usize),
        }
    }
}

impl Default for ColumnMesher {
    fn default() -> Self {
        Self::new()
    }
}

impl ColumnMesher {
    /// Appends every subchunk layer to one column buffer without intermediate
    /// meshes or copies, culling borders between vertically adjacent sections.
    #[must_use]
    pub fn mesh(&mut self, chunks: &[ChunkData]) -> Mesh {
        self.mesh_with_neighbors(chunks, &[])
    }

    /// Meshes `chunks` with a read-only halo of neighbouring columns.
    ///
    /// Only target chunks emit geometry. The halo need not be resident on the
    /// GPU: this world reader is immutable, so faces hidden by its solids will
    /// still be hidden when that column streams in. Unknown neighbours remain
    /// air, avoiding holes on damaged or absent data.
    #[must_use]
    pub fn mesh_with_neighbors(&mut self, chunks: &[ChunkData], halo: &[ChunkData]) -> Mesh {
        let lookup: std::collections::HashMap<_, _> = chunks
            .iter()
            .chain(halo)
            .map(|c| ((c.x, c.z, c.index), c))
            .collect();
        let mut out = Mesh::default();
        for chunk in chunks {
            for (layer_index, layer) in chunk.layers.iter().enumerate() {
                // Resolve six layers once, not one hash lookup per padding
                // voxel (1,536 lookups per layer otherwise).
                let neighbors = [
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                ]
                .map(|(dx, dy, dz)| {
                    chunk
                        .index
                        .checked_add(dy)
                        .and_then(|y| lookup.get(&(chunk.x + dx, chunk.z + dz, y)))
                        .and_then(|c| c.layers.get(layer_index))
                        .filter(|l| l.block_grid.len() == BLOCKS_PER_SUBCHUNK)
                });
                let neighbor = |x: i32, y: i32, z: i32| {
                    let side = if x < 0 {
                        0
                    } else if x >= 16 {
                        1
                    } else if y < 0 {
                        2
                    } else if y >= 16 {
                        3
                    } else if z < 0 {
                        4
                    } else {
                        5
                    };
                    neighbors[side].map_or(AIR_BLOCK_ID, |l| {
                        l.block_grid[grid_index(
                            x.rem_euclid(16) as usize,
                            y.rem_euclid(16) as usize,
                            z.rem_euclid(16) as usize,
                        )]
                    })
                };
                mesh_layer_padded(
                    layer,
                    subchunk_origin(chunk.x, chunk.z, chunk.index),
                    self,
                    &mut out,
                    &neighbor,
                );
            }
        }
        out
    }
}

/// Greedy-meshes one storage layer, placing the result at `origin`.
///
/// Returns an empty mesh if `layer.block_grid` is not [`BLOCKS_PER_SUBCHUNK`]
/// entries long rather than indexing past the end.
#[must_use]
pub fn mesh_layer(layer: &SubchunkLayer, origin: Vec3) -> Mesh {
    let mut mesh = Mesh::default();
    mesh_layer_into(layer, origin, &mut ColumnMesher::new(), &mut mesh);
    mesh
}

/// Greedy-meshes one storage layer, appending it to `out`.
///
/// Appending rather than returning a mesh of its own lets a whole subchunk's
/// layers land in one buffer without being copied a second time. Indices are
/// rebased as they are written, so they stay correct wherever the layer starts.
fn mesh_layer_into(
    layer: &SubchunkLayer,
    origin: Vec3,
    scratch: &mut ColumnMesher,
    out: &mut Mesh,
) {
    mesh_layer_padded(layer, origin, scratch, out, &|_, _, _| AIR_BLOCK_ID);
}

/// Fills only the six face slabs: greedy meshing never needs diagonal halo
/// cells for visibility, and copying whole neighbour grids would waste work.
fn mesh_layer_padded(
    layer: &SubchunkLayer,
    origin: Vec3,
    scratch: &mut ColumnMesher,
    out: &mut Mesh,
    neighbor: &impl Fn(i32, i32, i32) -> u16,
) {
    if layer.block_grid.len() != BLOCKS_PER_SUBCHUNK
        || layer.block_grid.iter().all(|&id| id == AIR_BLOCK_ID)
    {
        return;
    }

    let ColumnMesher { voxels, quads } = scratch;
    // A reused grid still holds the previous layer's blocks.
    voxels.fill(VoxelCell(AIR_BLOCK_ID));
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

    for a in 0..16_u32 {
        for b in 0..16_u32 {
            for (padded, local) in [
                ([0, a + 1, b + 1], [-1, a as i32, b as i32]),
                ([17, a + 1, b + 1], [16, a as i32, b as i32]),
                ([a + 1, 0, b + 1], [a as i32, -1, b as i32]),
                ([a + 1, 17, b + 1], [a as i32, 16, b as i32]),
                ([a + 1, b + 1, 0], [a as i32, b as i32, -1]),
                ([a + 1, b + 1, 17], [a as i32, b as i32, 16]),
            ] {
                voxels[PaddedShape::linearize(padded) as usize] =
                    VoxelCell(neighbor(local[0], local[1], local[2]));
            }
        }
    }

    greedy_quads(
        voxels,
        &PaddedShape {},
        [0, 0, 0],
        [PADDED_EXTENT - 1; 3],
        &RIGHT_HANDED_Y_UP_CONFIG.faces,
        quads,
    );

    // Reserve the whole layer up front: four vertices and six indices per quad,
    // known before any of them is written.
    let quad_count = quads.quads.num_quads();
    out.vertices.reserve(quad_count * 4);
    out.indices.reserve(quad_count * 6);

    for (face, face_quads) in RIGHT_HANDED_Y_UP_CONFIG
        .faces
        .iter()
        .zip(quads.quads.groups.iter())
    {
        let normal = Vec3::from(face.quad_mesh_normals()[0]);
        for quad in face_quads {
            // Every voxel in a quad shares this merge value, so reading it from
            // the quad's minimum voxel names the whole quad.
            let block_id = voxels[PaddedShape::linearize(quad.minimum) as usize].0;
            let start = out.vertices.len() as u32;
            for position in face.quad_mesh_positions(quad, 1.0) {
                out.vertices.push(MeshVertex {
                    // `block_mesh` works in padded coordinates; shifting by the
                    // padding puts the subchunk's minimum corner at `origin`.
                    position: origin + (Vec3::from(position) - Vec3::ONE),
                    normal,
                    block_id: u32::from(block_id),
                });
            }
            out.indices
                .extend_from_slice(&face.quad_mesh_indices(start));
        }
    }
}

/// Meshes every layer of one subchunk into a single buffer.
#[must_use]
pub fn mesh_chunk(chunk: &ChunkData) -> ChunkMesh {
    mesh_chunk_with(chunk, &mut ColumnMesher::new())
}

/// Meshes one subchunk, reusing `scratch` for every one of its layers.
fn mesh_chunk_with(chunk: &ChunkData, scratch: &mut ColumnMesher) -> ChunkMesh {
    let origin = subchunk_origin(chunk.x, chunk.z, chunk.index);
    let mut mesh = Mesh::default();
    for layer in &chunk.layers {
        mesh_layer_into(layer, origin, scratch, &mut mesh);
    }

    ChunkMesh {
        x: chunk.x,
        z: chunk.z,
        index: chunk.index,
        mesh,
    }
}

/// Meshes every subchunk of a loaded world.
///
/// Chunks are independent, so the work is split across the machine's cores and
/// reassembled in the original order. Nothing after this step depends on the
/// thread count, so the resulting mesh is identical to a single-threaded one.
#[must_use]
pub fn mesh_world(world: &SpadyWorld) -> WorldMesh {
    let started = Instant::now();
    let chunks = mesh_all(&world.chunks);
    let mesh_ms = started.elapsed().as_millis();

    WorldMesh {
        quad_count: chunks.iter().map(|chunk| chunk.mesh.quad_count()).sum(),
        vertex_count: chunks.iter().map(|chunk| chunk.mesh.vertices.len()).sum(),
        triangle_count: chunks.iter().map(|chunk| chunk.mesh.triangle_count()).sum(),
        chunks,
        mesh_ms,
    }
}

/// Meshes `chunks` on every core that has enough work to justify one.
fn mesh_all(chunks: &[ChunkData]) -> Vec<ChunkMesh> {
    /// Chunks per worker below which one thread is faster: a worker builds its
    /// own scratch buffers, and the mesh it returns has to be handed back.
    const MIN_CHUNKS_PER_WORKER: usize = 8;

    let workers = std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(chunks.len() / MIN_CHUNKS_PER_WORKER);
    if workers <= 1 {
        return mesh_range(chunks);
    }

    let per_worker = chunks.len().div_ceil(workers);
    let mut chunks_out = Vec::with_capacity(chunks.len());
    std::thread::scope(|scope| {
        let workers: Vec<_> = chunks
            .chunks(per_worker)
            .map(|slice| scope.spawn(move || mesh_range(slice)))
            .collect();
        for worker in workers {
            // A panic in a worker is a bug in the mesher; passing the chunks it
            // was holding back as if nothing happened would hide it.
            chunks_out.extend(worker.join().expect("a meshing thread panicked"));
        }
    });
    chunks_out
}

/// Meshes a contiguous run of chunks with one set of scratch buffers.
fn mesh_range(chunks: &[ChunkData]) -> Vec<ChunkMesh> {
    let mut scratch = ColumnMesher::new();
    chunks
        .iter()
        .map(|chunk| mesh_chunk_with(chunk, &mut scratch))
        .collect()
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
            .as_chunks::<6>()
            .0
            .iter()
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

    fn section(x: i32, z: i32, index: i8, id: u16) -> ChunkData {
        ChunkData {
            x,
            z,
            index,
            layers: vec![layer_of(solid(id))],
        }
    }

    #[test]
    fn solid_neighbors_cull_all_six_section_borders() {
        let target = section(-2, 3, -1, 1);
        let halo = [
            section(-3, 3, -1, 2),
            section(-1, 3, -1, 2),
            section(-2, 2, -1, 2),
            section(-2, 4, -1, 2),
            section(-2, 3, -2, 2),
            section(-2, 3, 0, 2),
        ];
        let mut mesher = ColumnMesher::default();
        assert_eq!(mesher.mesh(std::slice::from_ref(&target)).quad_count(), 6);
        for neighbor in &halo {
            assert_eq!(
                mesher
                    .mesh_with_neighbors(
                        std::slice::from_ref(&target),
                        std::slice::from_ref(neighbor)
                    )
                    .quad_count(),
                5
            );
        }
        assert!(mesher.mesh_with_neighbors(&[target], &halo).is_empty());
        // Scratch must not leave stale padding after an unload/missing halo.
        assert_eq!(mesher.mesh(&[section(-2, 3, -1, 1)]).quad_count(), 6);
    }

    #[test]
    fn sparse_border_padding_keeps_the_other_faces_and_correct_axes() {
        let mut mesher = ColumnMesher::default();
        for (dx, dy, dz, a, b) in [
            (-1, 0, 0, (0, 3, 7), (15, 3, 7)),
            (1, 0, 0, (15, 3, 7), (0, 3, 7)),
            (0, -1, 0, (3, 0, 7), (3, 15, 7)),
            (0, 1, 0, (3, 15, 7), (3, 0, 7)),
            (0, 0, -1, (3, 7, 0), (3, 7, 15)),
            (0, 0, 1, (3, 7, 15), (3, 7, 0)),
        ] {
            let mut target = section(-2, 3, -1, 0);
            target.layers[0] = layer_of(grid_with(&[(a.0, a.1, a.2, 1)]));
            let mut neighbor = section(-2 + dx, 3 + dz, -1 + dy, 0);
            neighbor.layers[0] = layer_of(grid_with(&[(b.0, b.1, b.2, 1)]));
            assert_eq!(
                mesher
                    .mesh_with_neighbors(&[target], &[neighbor])
                    .quad_count(),
                5
            );
        }
    }

    #[test]
    fn vertical_sections_and_world_height_endpoints_are_safe() {
        let mut mesher = ColumnMesher::default();
        assert_eq!(
            mesher
                .mesh(&[section(0, 0, -1, 1), section(0, 0, 0, 1)])
                .quad_count(),
            10
        );
        assert_eq!(mesher.mesh(&[section(0, 0, i8::MIN, 1)]).quad_count(), 6);
        assert_eq!(mesher.mesh(&[section(0, 0, i8::MAX, 1)]).quad_count(), 6);
    }

    #[test]
    fn water_border_rules_and_storage_layers_are_preserved() {
        let mut mesher = ColumnMesher::default();
        let opaque = [section(0, 0, 0, 1)];
        let water = [section(1, 0, 0, WATER_BLOCK_ID)];
        assert_eq!(mesher.mesh_with_neighbors(&opaque, &water).quad_count(), 6);
        assert_eq!(mesher.mesh_with_neighbors(&water, &opaque).quad_count(), 5);
        assert_eq!(
            mesher
                .mesh_with_neighbors(&[section(0, 0, 0, WATER_BLOCK_ID)], &water)
                .quad_count(),
            5
        );
        let mut logged = section(0, 0, 0, 1);
        logged.layers.push(layer_of(solid(WATER_BLOCK_ID)));
        // A neighbour's primary solid layer must not hide secondary water.
        let mesh = mesher.mesh_with_neighbors(&[logged], &[section(1, 0, 0, 1)]);
        assert_eq!(mesh.quad_count(), 11);
    }

    #[test]
    fn missing_and_malformed_neighbors_remain_air() {
        let mut mesher = ColumnMesher::default();
        let mut bad = section(1, 0, 0, 1);
        bad.layers[0].block_grid.clear();
        assert_eq!(
            mesher
                .mesh_with_neighbors(&[section(0, 0, 0, 1)], &[bad])
                .quad_count(),
            6
        );
    }

    #[test]
    fn packed_vertices_roundtrip_every_axis_and_extreme_corner() {
        assert_eq!(std::mem::size_of::<PackedMeshVertex>(), 8);
        assert_eq!(std::mem::offset_of!(PackedMeshVertex, geometry), 0);
        assert_eq!(std::mem::offset_of!(PackedMeshVertex, block_id), 4);
        let normals = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        for x in [0, 16] {
            for z in [0, 16] {
                for y in [-2048, -1, 0, 2048] {
                    for (index, &normal) in normals.iter().enumerate() {
                        let position = Vec3::new(-32.0 + x as f32, y as f32, 48.0 + z as f32);
                        let vertex = MeshVertex {
                            position,
                            normal,
                            block_id: u32::MAX,
                        };
                        let packed = PackedMeshVertex::pack(vertex, (-2, 3)).unwrap();
                        let bits = packed.geometry;
                        assert_eq!(bits & 31, x);
                        assert_eq!((bits >> 5) & 31, z);
                        assert_eq!(((bits >> 10) & 8191) as i32 - 2048, y);
                        assert_eq!((bits >> 23) & 7, index as u32);
                        assert_eq!(packed.block_id, u32::MAX);
                    }
                }
            }
        }
        for position in [
            Vec3::splat(f32::NAN),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(17.0, 0.0, 0.0),
        ] {
            assert!(PackedMeshVertex::pack(
                MeshVertex {
                    position,
                    normal: Vec3::Y,
                    block_id: 1
                },
                (0, 0)
            )
            .is_none());
        }
    }

    #[test]
    fn column_geometry_matches_the_old_subchunk_meshes_exactly() {
        let chunks: Vec<_> = [-4_i8, 0, 5]
            .into_iter()
            .map(|index| {
                let mut grid = vec![AIR_BLOCK_ID; BLOCKS_PER_SUBCHUNK];
                for (i, id) in grid.iter_mut().enumerate() {
                    *id = if i % 13 == 0 {
                        WATER_BLOCK_ID
                    } else if i % 5 == 0 {
                        1
                    } else {
                        AIR_BLOCK_ID
                    };
                }
                ChunkData {
                    x: -2,
                    z: 3,
                    index,
                    layers: vec![SubchunkLayer {
                        bits_per_index: 2,
                        palette_type: 0,
                        palette: Vec::new(),
                        block_grid: grid,
                    }],
                }
            })
            .collect();
        let mut expected = Mesh::default();
        for chunk in &chunks {
            let mesh = mesh_chunk(chunk).mesh;
            let offset = expected.vertices.len() as u32;
            expected.vertices.extend(mesh.vertices);
            expected
                .indices
                .extend(mesh.indices.into_iter().map(|i| i + offset));
        }
        let mut mesher = ColumnMesher::default();
        assert_eq!(mesher.mesh(&chunks), expected);
        // A second call reuses scratch, without leaking old voxels/quads.
        assert_eq!(mesher.mesh(&chunks), expected);
        assert!(mesher.mesh(&[]).is_empty());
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
    fn every_triangle_winds_outwards_around_its_normal() {
        // The renderer culls back faces, so every triangle has to wind
        // counter-clockwise when seen from the front. That is exactly the
        // condition `(b - a) x (c - a)` pointing along the surface normal in a
        // right-handed space, which is checkable without a GPU.
        let mut blocks = Vec::new();
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    blocks.push((x, y, z, 1));
                }
            }
        }
        // A detached block and a different material give the greedy quads
        // every face direction and both merge paths.
        blocks.push((7, 0, 0, 2));
        blocks.push((8, 0, 0, WATER_BLOCK_ID));
        let mesh = mesh_layer(&layer_of(grid_with(&blocks)), Vec3::ZERO);
        assert!(mesh.quad_count() > 6);

        for triangle in mesh.indices.as_chunks::<3>().0 {
            let a = mesh.vertices[triangle[0] as usize];
            let b = mesh.vertices[triangle[1] as usize];
            let c = mesh.vertices[triangle[2] as usize];
            let facing = (b.position - a.position).cross(c.position - a.position);
            assert!(
                facing.dot(a.normal) > 0.0,
                "triangle {triangle:?} faces {:?}, not its normal {:?}",
                facing,
                a.normal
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
