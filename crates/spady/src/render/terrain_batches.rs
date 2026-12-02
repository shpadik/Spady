//! Upload-time batching for canonical runtime column quads.
//!
//! Call only AFTER the renderer has proved the shared `[0,1,2,1,3,2]`
//! topology (including its negative-winding vertex swap). This module cannot
//! establish topology from vertices alone. A failed build leaves the input
//! byte-for-byte unchanged: retain the existing column/index-buffer path.
//!
//! Successful builds reorder WHOLE quads only, never corners or triangles.
//! Upload the resulting vertices once and keep this metadata beside that buffer.
//! Bind the shared quad indices once; each visible group draws
//! `0..group.index_count(), group.vertices.start as i32, 0..1`.
//! There are no allocations or vertex decodes in the frame-time interface.
//!
//! Intended for the current opaque, depth-writing, back-face-culled terrain
//! pipeline. Like any reordering, this is not suitable for alpha blending or
//! geometry whose equal-depth overlaps depend on original primitive order.

use std::ops::Range;

use glam::{Mat4, Vec3};
use spady_world::mesh::PackedMeshVertex;

use super::WorldBounds;

/// Persistent metadata for one uploaded column. Rebuild only on mesh changes.
#[derive(Debug)]
pub struct TerrainBatches {
    /// Ordered by encoded normal, then section Y. Each group is contiguous.
    pub groups: Vec<TerrainBatch>,
}

/// One normal direction within one 16-block-tall column section.
#[derive(Debug)]
pub struct TerrainBatch {
    /// Signed section Y (Euclidean division; section -1 spans -16..0).
    pub section_y: i32,
    /// Same normal numbering as PackedMeshVertex: +X, -X, +Y, -Y, +Z, -Z.
    pub direction: u8,
    /// Range in the single uploaded vertex buffer, always quad-aligned.
    pub vertices: Range<u32>,
    /// Tight WORLD-space bounds, including all inclusive section corners.
    pub bounds: WorldBounds,
    // Minimum n.dot(point) across all face planes, in column-local space.
    // A group can contain faces at different depths! The centre or maximum
    // would incorrectly reject faces when the eye lies BETWEEN their planes.
    min_plane: f32,
    origin: Vec3,
}

impl TerrainBatch {
    /// Shared index-buffer prefix to draw; base vertex is `vertices.start`.
    #[must_use]
    pub fn index_count(&self) -> u32 {
        (self.vertices.end - self.vertices.start) / 4 * 6
    }

    /// True unless every face is strictly back-facing from this eye position.
    ///
    /// This is NOT normal.dot(view_direction): off-axis faces can face the eye
    /// even when their normal points with the camera's forward direction.
    /// Coplanar eyes and non-finite inputs are retained conservatively.
    #[must_use]
    pub fn faces_eye(&self, eye: Vec3) -> bool {
        let eye = eye - self.origin;
        !eye.is_finite() || normal(self.direction).dot(eye) >= self.min_plane - 0.001
    }

    /// Conservative group bounds/frustum AND eye/face-plane test.
    ///
    /// The caller may first cull the parent column. Matrix work is per group;
    /// this can increase CPU encoding cost/draw calls despite fewer triangles.
    #[must_use]
    pub fn visible(&self, eye: Vec3, view_projection: Mat4) -> bool {
        self.faces_eye(eye)
            && (!view_projection.is_finite() || self.bounds.in_frustum(view_projection))
    }
}

impl TerrainBatches {
    /// Allocation-free draw ranges, coalescing consecutive visible groups of
    /// the same direction. Culling still happens independently per section.
    /// A culled group, vertex gap or different direction ends the current draw.
    ///
    /// For each returned range `r`, draw shared indices
    /// `0..((r.end-r.start)/4*6)` with base vertex `r.start as i32`.
    /// Different directions are deliberately not combined, so this does NOT
    /// promise one draw per column. Empty (nonresident) sections contain no
    /// vertices and therefore do not introduce an artificial vertex gap.
    pub fn visible_ranges(
        &self,
        eye: Vec3,
        view_projection: Mat4,
    ) -> impl Iterator<Item = Range<u32>> + '_ {
        let mut groups = self.groups.iter().peekable();
        std::iter::from_fn(move || {
            let first = groups.find(|g| g.visible(eye, view_projection))?;
            let mut range = first.vertices.clone();
            while let Some(next) = groups.peek() {
                if next.direction != first.direction
                    || next.vertices.start != range.end
                    || !next.visible(eye, view_projection)
                {
                    break;
                }
                range.end = next.vertices.end;
                groups.next();
            }
            Some(range)
        })
    }

    /// Validate then stably group canonical quads in-place at upload time.
    ///
    /// `None` means keep the existing draw semantics, without ANY mutation.
    /// Non-quad lengths, invalid packed words, non-rectangular/non-planar faces,
    /// incorrect winding/normals, and quads spanning sections all fall back.
    /// Empty input yields an empty successful batch list. Allocation/sorting
    /// occurs here only, never in `faces_eye`/`visible` or group iteration.
    #[must_use]
    pub fn build(vertices: &mut [PackedMeshVertex], column: (i32, i32)) -> Option<Self> {
        if !vertices.len().is_multiple_of(4)
            || vertices.len() > i32::MAX as usize
            || vertices.len() / 4 > u32::MAX as usize / 6
        {
            return None;
        }
        let origin = Vec3::new(column.0 as f32 * 16.0, 0.0, column.1 as f32 * 16.0);
        let mut quads = Vec::with_capacity(vertices.len() / 4);
        for (i, q) in vertices.as_chunks::<4>().0.iter().enumerate() {
            let direction = ((q[0].geometry >> 23) & 7) as u8;
            let mut p = [Vec3::ZERO; 4];
            for (j, v) in q.iter().enumerate() {
                let x = v.geometry & 31;
                let z = (v.geometry >> 5) & 31;
                let y = ((v.geometry >> 10) & 8191) as i32 - 2048;
                if v.geometry >> 26 != 0
                    || direction >= 6
                    || ((v.geometry >> 23) & 7) as u8 != direction
                    || x > 16
                    || z > 16
                    || !(-2048..=2048).contains(&y)
                {
                    return None;
                }
                p[j] = Vec3::new(x as f32, y as f32, z as f32);
            }
            let n = normal(direction);
            let min = p.iter().copied().reduce(Vec3::min)?;
            let max = p.iter().copied().reduce(Vec3::max)?;
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            // Require the four distinct corners of an axis-aligned rectangle,
            // in canonical winding, not just four matching vertex normals.
            if (max - min).cmpeq(Vec3::ZERO).bitmask().count_ones() != 1
                || p[0] + p[3] != p[1] + p[2]
                || cross.dot(n) <= 0.0
                || cross.cross(n) != Vec3::ZERO
                || p.iter().any(|v| {
                    (v.x != min.x && v.x != max.x)
                        || (v.y != min.y && v.y != max.y)
                        || (v.z != min.z && v.z != max.z)
                })
                || (0..4).any(|a| (a + 1..4).any(|b| p[a] == p[b]))
            {
                return None;
            }
            // +Y at y=16 belongs to section 0, not 1; -Y at y=16
            // belongs to section 1. Vertical faces use their lower corner.
            let owner_y = min.y as i32 - i32::from(direction == 2);
            let section_y = owner_y.div_euclid(16);
            if min.y < (section_y * 16) as f32 || max.y > (section_y * 16 + 16) as f32 {
                return None;
            }
            quads.push((section_y, direction, i, min, max, n.dot(p[0])));
        }
        // Stable order within a key preserves relative primitive order there.
        quads.sort_by_key(|q| (q.1, q.0));
        let mut reordered = Vec::with_capacity(vertices.len());
        let mut groups: Vec<TerrainBatch> = Vec::new();
        for (section_y, direction, i, min, max, plane) in quads {
            let start = reordered.len() as u32;
            reordered.extend_from_slice(&vertices[i * 4..i * 4 + 4]);
            if let Some(g) = groups
                .last_mut()
                .filter(|g| g.section_y == section_y && g.direction == direction)
            {
                g.vertices.end += 4;
                g.bounds.min = g.bounds.min.min(min + origin);
                g.bounds.max = g.bounds.max.max(max + origin);
                g.min_plane = g.min_plane.min(plane);
            } else {
                groups.push(TerrainBatch {
                    section_y,
                    direction,
                    vertices: start..start + 4,
                    bounds: WorldBounds {
                        min: min + origin,
                        max: max + origin,
                    },
                    min_plane: plane,
                    origin,
                });
            }
        }
        vertices.copy_from_slice(&reordered);
        Some(Self { groups })
    }
}

fn normal(direction: u8) -> Vec3 {
    [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ][usize::from(direction)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use spady_world::{ChunkData, MeshVertex, SubchunkLayer};

    fn quad(direction: u8, plane: f32, bottom: f32) -> Vec<PackedMeshVertex> {
        let n = normal(direction);
        let (u, v) = match direction / 2 {
            0 => (Vec3::Y, Vec3::Z),
            1 => (Vec3::Z, Vec3::X),
            _ => (Vec3::X, Vec3::Y),
        };
        let (u, v) = if direction.is_multiple_of(2) {
            (u, v)
        } else {
            (v, u)
        };
        let base = n.abs() * plane
            + if direction / 2 == 1 {
                Vec3::ZERO
            } else {
                Vec3::Y * bottom
            };
        [base, base + u, base + v, base + u + v]
            .map(|position| {
                PackedMeshVertex::pack(
                    MeshVertex {
                        position,
                        normal: n,
                        block_id: 7,
                    },
                    (0, 0),
                )
                .unwrap()
            })
            .to_vec()
    }

    fn triangles(vertices: &[PackedMeshVertex]) -> Vec<[[u32; 2]; 3]> {
        let mut result = Vec::new();
        for q in vertices.as_chunks::<4>().0 {
            for t in [[0, 1, 2], [1, 3, 2]] {
                result.push(t.map(|i| [q[i].geometry, q[i].block_id]));
            }
        }
        result.sort();
        result
    }

    #[test]
    fn exact_ordered_triangles_and_all_attributes_survive_grouping() {
        let mut input = Vec::new();
        for bottom in [16.0, -16.0, 0.0] {
            for direction in (0..6).rev() {
                input.extend(quad(
                    direction,
                    if direction / 2 == 1 { bottom } else { 3.0 },
                    bottom,
                ));
            }
        }
        let before = triangles(&input);
        let batches = TerrainBatches::build(&mut input, (0, 0)).unwrap();
        assert_eq!(triangles(&input), before);
        let mut end = 0;
        for g in batches.groups {
            assert_eq!(g.vertices.start, end);
            assert_eq!(g.index_count(), (g.vertices.end - g.vertices.start) / 4 * 6);
            assert_eq!(g.vertices.start % 4, 0);
            end = g.vertices.end;
        }
        assert_eq!(end as usize, input.len());
    }

    #[test]
    fn eye_between_planes_keeps_group_for_every_normal() {
        for direction in 0..6 {
            let mut input = quad(direction, 2.0, 0.0);
            input.extend(quad(direction, 8.0, 0.0));
            let batches = TerrainBatches::build(&mut input, (0, 0)).unwrap();
            assert_eq!(batches.groups.len(), 1);
            let g = &batches.groups[0];
            assert!(g.faces_eye(Vec3::splat(5.0)));
            let front = if direction.is_multiple_of(2) {
                9.0
            } else {
                1.0
            };
            let back = if direction.is_multiple_of(2) {
                1.0
            } else {
                9.0
            };
            assert!(g.faces_eye(Vec3::splat(front)));
            assert!(!g.faces_eye(Vec3::splat(back)));
            assert!(g.faces_eye(Vec3::splat(if direction.is_multiple_of(2) {
                2.0
            } else {
                8.0
            })));
            assert!(g.faces_eye(Vec3::NAN));
        }
    }

    #[test]
    fn invalid_input_is_transactional_fallback() {
        let valid = quad(0, 2.0, 0.0);
        let mut variants = Vec::new();
        variants.push(valid[..3].to_vec());
        let mut bad = valid.clone();
        bad[3].geometry |= 1 << 31;
        variants.push(bad);
        let mut bad = valid.clone();
        bad.swap(1, 2); // not canonical front winding for its declared normal
        variants.push(bad);
        let mut bad = valid.clone();
        bad[2] = bad[1];
        variants.push(bad);
        let mut bad = valid.clone();
        bad[3].geometry ^= 1; // nonplanar
        variants.push(bad);
        let mut bad = quad(0, 2.0, 15.0);
        bad[3].geometry += 1 << 10; // cross-section/non-rectangle
        variants.push(bad);
        for mut bad in variants {
            let mut input = valid.clone();
            input.append(&mut bad);
            let before = input.clone();
            assert!(TerrainBatches::build(&mut input, (0, 0)).is_none());
            assert_eq!(input, before);
        }
    }

    #[test]
    fn boundary_ownership_and_world_bounds_are_correct() {
        for (direction, y, expected) in [(2, 0.0, -1), (3, 0.0, 0), (2, 16.0, 0), (3, -16.0, -1)] {
            let mut input = quad(direction, y, 0.0);
            let batches = TerrainBatches::build(&mut input, (-2, 3)).unwrap();
            let g = &batches.groups[0];
            assert_eq!(g.section_y, expected);
            assert_eq!(g.bounds.min, Vec3::new(-32.0, y, 48.0));
            assert_eq!(g.bounds.max, Vec3::new(-31.0, y, 49.0));
            assert!(g.faces_eye(Vec3::new(-31.5, y, 48.5)));
        }
        assert!(TerrainBatches::build(&mut [], (0, 0))
            .unwrap()
            .groups
            .is_empty());
    }

    #[test]
    fn actual_mesher_all_six_faces_preserves_exact_triangles() {
        let mut grid = vec![0; 4096];
        grid[0] = 1;
        let mesh = spady_world::mesh::ColumnMesher::default().mesh_with_neighbors(
            &[ChunkData {
                x: 0,
                z: 0,
                index: -1,
                layers: vec![SubchunkLayer {
                    bits_per_index: 1,
                    palette_type: 0,
                    palette: Vec::new(),
                    block_grid: grid,
                }],
            }],
            &[],
        );
        let mut packed: Vec<_> = mesh
            .vertices
            .iter()
            .map(|v| PackedMeshVertex::pack(*v, (0, 0)).unwrap())
            .collect();
        assert!(super::super::canonical_quad_vertices(
            &mut packed,
            &mesh.indices
        ));
        let before = triangles(&packed);
        let batches = TerrainBatches::build(&mut packed, (0, 0)).unwrap();
        assert_eq!(batches.groups.len(), 6);
        assert_eq!(before, triangles(&packed));
        for g in batches.groups {
            assert_eq!(g.section_y, -1);
        }
    }

    #[test]
    fn every_potential_front_face_keeps_its_group_over_eye_grid() {
        for direction in 0..6 {
            let mut input = Vec::new();
            for plane in [0.0, 4.0, 9.0, 16.0] {
                input.extend(quad(direction, plane, 0.0));
            }
            let batches = TerrainBatches::build(&mut input, (0, 0)).unwrap();
            for x in -2..19 {
                for y in -2..19 {
                    for z in -2..19 {
                        let eye = Vec3::new(x as f32, y as f32, z as f32);
                        for g in &batches.groups {
                            let quads = &input[g.vertices.start as usize..g.vertices.end as usize];
                            let any_front = quads.as_chunks::<4>().0.iter().any(|q| {
                                let word = q[0].geometry;
                                let p = Vec3::new(
                                    (word & 31) as f32,
                                    ((word >> 10) & 8191) as f32 - 2048.0,
                                    ((word >> 5) & 31) as f32,
                                );
                                normal(direction).dot(eye - p) >= 0.0
                            });
                            assert!(!any_front || g.faces_eye(eye));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn coalescing_matches_visible_vertices_and_breaks_at_culled_sections() {
        let mut input = quad(0, 2.0, 0.0);
        input.extend(quad(0, 8.0, 16.0)); // culled from eye x=5
        input.extend(quad(0, 2.0, 32.0));
        input.extend(quad(2, 2.0, 0.0)); // another direction, never merged
        let batches = TerrainBatches::build(&mut input, (0, 0)).unwrap();
        let invalid_matrix = Mat4::from_cols_array(&[f32::NAN; 16]);
        let eye = Vec3::splat(5.0);
        let ranges: Vec<_> = batches.visible_ranges(eye, invalid_matrix).collect();
        assert_eq!(ranges, [0..4, 8..12, 12..16]);
        let all_visible: Vec<_> = batches
            .visible_ranges(Vec3::splat(20.0), invalid_matrix)
            .collect();
        assert_eq!(all_visible, [0..12, 12..16]);
        // Index sequence using coalesced ranges must select exactly the same
        // ordered vertices/triangles as individually visible section draws.
        for eye_x in [-1.0, 2.0, 5.0, 8.0, 20.0] {
            let eye = Vec3::splat(eye_x);
            let separate: Vec<_> = batches
                .groups
                .iter()
                .filter(|g| g.visible(eye, invalid_matrix))
                .flat_map(|g| g.vertices.clone())
                .collect();
            let merged: Vec<_> = batches
                .visible_ranges(eye, invalid_matrix)
                .flatten()
                .collect();
            assert_eq!(separate, merged);
        }
        let empty = TerrainBatches::build(&mut [], (0, 0)).unwrap();
        assert!(empty.visible_ranges(eye, invalid_matrix).next().is_none());
    }

    #[test]
    fn group_frustum_uses_full_bounds_and_camera_plane_not_view_direction() {
        let matrix = Mat4::perspective_rh(70_f32.to_radians(), 1.0, 0.1, 256.0);
        let eye = Vec3::ZERO;
        // Column z=-1 puts local z=6 at world z=-10.
        let mut input = quad(4, 6.0, 0.0);
        let batches = TerrainBatches::build(&mut input, (0, -1)).unwrap();
        assert!(batches.groups[0].visible(eye, matrix));
        let mut input = quad(4, 6.0, 0.0);
        let batches = TerrainBatches::build(&mut input, (100, -1)).unwrap();
        assert!(batches.groups[0].faces_eye(eye));
        assert!(!batches.groups[0].visible(eye, matrix));
        assert!(batches.groups[0].visible(eye, Mat4::from_cols_array(&[f32::NAN; 16])));
        // Rectangular, canonical quad spanning y=15..17 must not be assigned
        // to one section, even though it otherwise passes every geometry test.
        let mut input = quad(0, 2.0, 15.0);
        input[1].geometry += 1 << 10;
        input[3].geometry += 1 << 10;
        let before = input.clone();
        assert!(TerrainBatches::build(&mut input, (0, 0)).is_none());
        assert_eq!(input, before);
    }
}
