//! Upload-time storage for packed terrain columns, without per-column GPU buffers.
//!
//! Bind both FULL buffers once, then draw in the original column order with
//! `base_vertex = allocation.vertex_start() as i32` and
//! `instances = allocation.origin_slot()..allocation.origin_slot() + 1`.
//! Local indices (including a shared quad-index prefix) are unchanged. Uploads
//! preserve vertex order byte-for-byte; this module does not reorder geometry.
//!
//! Call new/allocate/free only outside an active render encoder, on the same
//! device/queue used for drawing. Growth submits GPU-to-GPU copies immediately;
//! writes are ordered before the next submission. Do not retain buffer clones
//! across uploads: always bind the current getters. Live allocation offsets
//! never move. Free/reuse is safe after the last draw using a handle has been
//! submitted (not while such a draw is merely encoded and awaiting submission).
//! No draw-time allocation, CPU vertex shadow, compaction or per-frame work.

use std::sync::atomic::{AtomicU64, Ordering};

use spady_world::mesh::PackedMeshVertex;

const VERTEX_BYTES: u64 = 8;
const ORIGIN_BYTES: u64 = 12;
/// Technical residency budget, not an estimate of the device's free VRAM.
/// Growth can temporarily retain old + new buffers until submitted copies finish.
const MAX_VERTEX_BYTES: u64 = 32 * 1024 * 1024;
const INITIAL_VERTEX_BYTES: u64 = 256 * 1024;
const MAX_ORIGINS: u32 = 4096;
const INITIAL_ORIGINS: u32 = 64;
const _: () = assert!(size_of::<PackedMeshVertex>() == VERTEX_BYTES as usize);
static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

/// Opaque ownership token. Copies do not extend lifetime: free exactly once,
/// then discard every copy. Stale/double/wrong-arena frees return false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAllocation {
    arena_id: u64,
    generation: u64,
    vertex_start: u32,
    vertex_count: u32,
    origin_slot: u32,
}

impl VertexAllocation {
    pub fn vertex_start(self) -> u32 {
        self.vertex_start
    }

    pub fn vertex_count(self) -> u32 {
        self.vertex_count
    }

    pub fn origin_slot(self) -> u32 {
        self.origin_slot
    }
}

/// One growable packed-vertex buffer and one growable instance-origin table.
pub struct VertexArena {
    vertices: wgpu::Buffer,
    origins: wgpu::Buffer,
    allocator: Allocator,
}

impl VertexArena {
    /// Starts at <=256 KiB of vertices and <=64 origins. Respects the device's
    /// max_buffer_size, with absolute caps of 32 MiB and 4096 origins.
    /// None means this device cannot hold even one vertex/origin pair.
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let max_buffer = device.limits().max_buffer_size;
        let max_vertices = (max_buffer.min(MAX_VERTEX_BYTES) / VERTEX_BYTES) as u32;
        let max_origins = (max_buffer / ORIGIN_BYTES).min(u64::from(MAX_ORIGINS)) as u32;
        if max_vertices == 0 || max_origins == 0 {
            return None;
        }
        let mut id = NEXT_ARENA_ID.load(Ordering::Relaxed);
        loop {
            match NEXT_ARENA_ID.compare_exchange_weak(
                id,
                id.checked_add(1)?,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => id = current,
            }
        }
        let allocator = Allocator::new(max_vertices, max_origins, id);
        Some(Self {
            vertices: buffer(
                device,
                "terrain arena vertices",
                u64::from(allocator.vertex_capacity) * VERTEX_BYTES,
            ),
            origins: buffer(
                device,
                "terrain arena origins",
                u64::from(allocator.origin_capacity) * ORIGIN_BYTES,
            ),
            allocator,
        })
    }

    /// Allocate and upload without changing the input order. Empty, overflowing,
    /// fragmented/out-of-budget or origin-exhausted requests return None without
    /// changing the arena. The caller can keep its legacy per-column buffer.
    ///
    /// Like other wgpu allocations, an actual driver/device allocation failure
    /// is handled by wgpu's error machinery, not converted to None here.
    pub fn allocate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[PackedMeshVertex],
        origin: [f32; 3],
    ) -> Option<VertexAllocation> {
        let old_vertex_capacity = self.allocator.vertex_capacity;
        let old_origin_capacity = self.allocator.origin_capacity;
        let allocation = self.allocator.allocate(vertices.len())?;
        if old_vertex_capacity != self.allocator.vertex_capacity
            || old_origin_capacity != self.allocator.origin_capacity
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grow terrain arena outside frame"),
            });
            if old_vertex_capacity != self.allocator.vertex_capacity {
                let grown = buffer(
                    device,
                    "terrain arena vertices",
                    self.vertex_capacity_bytes(),
                );
                encoder.copy_buffer_to_buffer(
                    &self.vertices,
                    0,
                    &grown,
                    0,
                    u64::from(old_vertex_capacity) * VERTEX_BYTES,
                );
                self.vertices = grown;
            }
            if old_origin_capacity != self.allocator.origin_capacity {
                let grown = buffer(
                    device,
                    "terrain arena origins",
                    u64::from(self.origin_capacity_slots()) * ORIGIN_BYTES,
                );
                encoder.copy_buffer_to_buffer(
                    &self.origins,
                    0,
                    &grown,
                    0,
                    u64::from(old_origin_capacity) * ORIGIN_BYTES,
                );
                self.origins = grown;
            }
            queue.submit([encoder.finish()]);
        }
        queue.write_buffer(
            &self.vertices,
            u64::from(allocation.vertex_start) * VERTEX_BYTES,
            bytemuck::cast_slice(vertices),
        );
        queue.write_buffer(
            &self.origins,
            u64::from(allocation.origin_slot) * ORIGIN_BYTES,
            bytemuck::cast_slice(&origin),
        );
        Some(allocation)
    }

    pub fn free(&mut self, allocation: VertexAllocation) -> bool {
        self.allocator.free(allocation)
    }

    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    pub fn origin_buffer(&self) -> &wgpu::Buffer {
        &self.origins
    }

    pub fn vertex_capacity_bytes(&self) -> u64 {
        u64::from(self.allocator.vertex_capacity) * VERTEX_BYTES
    }

    pub fn max_vertex_capacity_bytes(&self) -> u64 {
        u64::from(self.allocator.max_vertices) * VERTEX_BYTES
    }

    pub fn origin_capacity_slots(&self) -> u32 {
        self.allocator.origin_capacity
    }

    pub fn max_origin_capacity_slots(&self) -> u32 {
        self.allocator.max_origins
    }
}

fn buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    start: u32,
    len: u32,
}

impl Span {
    fn end(self) -> u32 {
        self.start + self.len
    }
}

/// Pure allocator; all fallible checks precede mutation. Upload-time first-fit
/// is intentionally simple (at most 4096 live columns), never used by draws.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Allocator {
    arena_id: u64,
    generation: u64,
    max_vertices: u32,
    max_origins: u32,
    vertex_capacity: u32,
    origin_capacity: u32,
    high_water: u32,
    gaps: Vec<Span>,
    slots: Vec<Option<VertexAllocation>>,
}

impl Allocator {
    fn new(max_vertices: u32, max_origins: u32, arena_id: u64) -> Self {
        Self {
            arena_id,
            generation: 0,
            max_vertices,
            max_origins,
            vertex_capacity: ((INITIAL_VERTEX_BYTES / VERTEX_BYTES) as u32).min(max_vertices),
            origin_capacity: INITIAL_ORIGINS.min(max_origins),
            high_water: 0,
            gaps: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn allocate(&mut self, count: usize) -> Option<VertexAllocation> {
        let count = u32::try_from(count).ok().filter(|&n| n > 0)?;
        let generation = self.generation.checked_add(1)?;
        let origin_slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .unwrap_or(self.slots.len()) as u32;
        let origin_capacity = grown_capacity(
            self.origin_capacity,
            origin_slot.checked_add(1)?,
            self.max_origins,
        )?;
        let gap = self.gaps.iter().position(|span| span.len >= count);
        let start = gap.map_or(self.high_water, |i| self.gaps[i].start);
        let end = start.checked_add(count)?;
        let vertex_capacity = grown_capacity(self.vertex_capacity, end, self.max_vertices)?;
        let allocation = VertexAllocation {
            arena_id: self.arena_id,
            generation,
            vertex_start: start,
            vertex_count: count,
            origin_slot,
        };
        // Commit only after every limit/overflow check has succeeded.
        self.generation = generation;
        self.vertex_capacity = vertex_capacity;
        self.origin_capacity = origin_capacity;
        if let Some(i) = gap {
            if self.gaps[i].len == count {
                self.gaps.remove(i);
            } else {
                self.gaps[i].start = end;
                self.gaps[i].len -= count;
            }
        } else {
            self.high_water = end;
        }
        if origin_slot as usize == self.slots.len() {
            self.slots.push(Some(allocation));
        } else {
            self.slots[origin_slot as usize] = Some(allocation);
        }
        Some(allocation)
    }

    fn free(&mut self, allocation: VertexAllocation) -> bool {
        if allocation.arena_id != self.arena_id
            || self.slots.get(allocation.origin_slot as usize) != Some(&Some(allocation))
        {
            return false;
        }
        self.slots[allocation.origin_slot as usize] = None;
        let span = Span {
            start: allocation.vertex_start,
            len: allocation.vertex_count,
        };
        let i = self.gaps.partition_point(|gap| gap.start < span.start);
        self.gaps.insert(i, span);
        // Sorted, non-overlapping gaps: coalesce neighbors, then trim the tail.
        let mut i = i.saturating_sub(1);
        while i + 1 < self.gaps.len() {
            if self.gaps[i].end() == self.gaps[i + 1].start {
                self.gaps[i].len += self.gaps.remove(i + 1).len;
            } else {
                i += 1;
            }
        }
        while self
            .gaps
            .last()
            .is_some_and(|gap| gap.end() == self.high_water)
        {
            self.high_water = self.gaps.pop().unwrap().start;
        }
        true
    }
}

fn grown_capacity(current: u32, needed: u32, limit: u32) -> Option<u32> {
    if needed > limit {
        return None;
    }
    if needed <= current {
        return Some(current);
    }
    // Clamp the final power-of-two step to a possibly non-power-of-two device
    // limit. Never overflow even for synthetic allocator tests near u32::MAX.
    Some(
        needed
            .checked_next_power_of_two()
            .unwrap_or(limit)
            .min(limit),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_without_moving_live_offsets() {
        let mut a = Allocator::new(100_000, 128, 1);
        let first = a.allocate(30_000).unwrap();
        let second = a.allocate(30_000).unwrap();
        assert_eq!(a.vertex_capacity, 65_536);
        assert_eq!(first.vertex_start(), 0);
        assert_eq!(second.vertex_start(), 30_000);
        for _ in 0..63 {
            a.allocate(1).unwrap();
        }
        assert_eq!(a.origin_capacity, 128);
        assert!(a.free(first));
        assert!(a.free(second));
    }

    #[test]
    fn reuses_splits_coalesces_and_trims_top() {
        let mut a = Allocator::new(100, 10, 1);
        let one = a.allocate(20).unwrap();
        let two = a.allocate(20).unwrap();
        let three = a.allocate(20).unwrap();
        assert!(a.free(one));
        let small = a.allocate(5).unwrap();
        assert_eq!(small.vertex_start(), 0);
        assert_eq!(small.origin_slot(), one.origin_slot());
        assert!(a.free(two));
        assert_eq!(a.gaps, [Span { start: 5, len: 35 }]);
        let merged = a.allocate(35).unwrap();
        assert_eq!(merged.vertex_start(), 5);
        assert!(a.free(three));
        assert_eq!(a.high_water, 40);
        assert!(a.free(small));
        assert!(a.free(merged));
        assert_eq!(a.high_water, 0);
        assert!(a.gaps.is_empty());
        assert_eq!(a.allocate(100).unwrap().vertex_start(), 0);
    }

    #[test]
    fn failures_are_transactional_and_empty_is_rejected() {
        let mut a = Allocator::new(100, 3, 1);
        let one = a.allocate(40).unwrap();
        a.allocate(40).unwrap();
        a.free(one);
        // 60 free vertices in total, but no contiguous run of 50.
        for count in [0, 50, 101, usize::MAX] {
            let before = a.clone();
            assert_eq!(a.allocate(count), None);
            assert_eq!(a, before);
        }
        a.allocate(40).unwrap();
        a.allocate(1).unwrap();
        let before = a.clone();
        assert_eq!(a.allocate(1), None); // origin exhaustion, vertices remain
        assert_eq!(a, before);
        a.generation = u64::MAX;
        let before = a.clone();
        assert_eq!(a.allocate(1), None);
        assert_eq!(a, before);
    }

    #[test]
    fn stale_double_and_wrong_arena_frees_are_rejected() {
        let mut a = Allocator::new(100, 2, 1);
        let mut b = Allocator::new(100, 2, 2);
        let old = a.allocate(20).unwrap();
        b.allocate(20).unwrap();
        assert!(!b.free(old));
        assert!(a.free(old));
        assert!(!a.free(old));
        let new = a.allocate(20).unwrap();
        assert_eq!(new.vertex_start(), old.vertex_start());
        assert_eq!(new.origin_slot(), old.origin_slot());
        let before = a.clone();
        assert!(!a.free(old));
        assert_eq!(a, before);
        assert!(a.free(new));
    }

    #[test]
    fn exact_limits_and_overflow() {
        assert_eq!(grown_capacity(4, 5, 7), Some(7));
        assert_eq!(grown_capacity(4, 8, 7), None);
        assert_eq!(grown_capacity(4, u32::MAX, u32::MAX), Some(u32::MAX));
        let mut a = Allocator::new(u32::MAX, 3, 1);
        a.allocate(u32::MAX as usize).unwrap();
        let before = a.clone();
        assert_eq!(a.allocate(1), None); // checked end overflow
        assert_eq!(a, before);
        let mut a = Allocator::new(12, 3, 1);
        let all = a.allocate(12).unwrap();
        assert_eq!(a.allocate(1), None);
        assert!(a.free(all));
        assert_eq!(a.allocate(12).unwrap().vertex_start(), 0);
        let mut a = Allocator::new(0, 0, 1);
        assert_eq!(a.allocate(1), None);
    }

    #[test]
    fn deterministic_churn_never_overlaps_and_fully_recovers() {
        let mut a = Allocator::new(1024, 32, 1);
        let mut live = Vec::<VertexAllocation>::new();
        let mut rng = 0x1234_5678_u32;
        for _ in 0..10_000 {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if rng.is_multiple_of(3) && !live.is_empty() {
                let i = rng as usize % live.len();
                assert!(a.free(live.swap_remove(i)));
            } else if let Some(new) = a.allocate((rng % 93 + 1) as usize) {
                for old in &live {
                    assert_ne!(new.origin_slot(), old.origin_slot());
                    assert!(
                        new.vertex_start() + new.vertex_count() <= old.vertex_start()
                            || old.vertex_start() + old.vertex_count() <= new.vertex_start()
                    );
                }
                assert!(new.vertex_start() + new.vertex_count() <= a.vertex_capacity);
                assert!(new.origin_slot() < a.origin_capacity);
                live.push(new);
            }
            assert!(a.vertex_capacity <= a.max_vertices);
            assert!(a.origin_capacity <= a.max_origins);
        }
        for allocation in live {
            assert!(a.free(allocation));
        }
        assert_eq!(a.high_water, 0);
        assert!(a.gaps.is_empty());
        assert_eq!(a.allocate(1024).unwrap().vertex_start(), 0);
    }
}
