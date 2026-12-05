//! Bounded, nearest-first terrain streaming. Workers own reusable meshing
//! scratch; the event loop owns residency and never decodes or meshes blocks.
//! A single read-only reader is shared, so opening/WAL replay happens once.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::physics::Collision;
use spady_world::{mesh::ColumnMesher, Mesh, WorldReader};

/// Chunk-column coordinates (floor division also works west/north of zero).
pub type Column = (i32, i32);
/// Extra retained columns prevent reload churn while crossing chunk boundaries.
const HYSTERESIS: i32 = 2;

/// Configured circular radius. Clamping avoids accidental unbounded queues.
#[must_use]
pub fn render_distance() -> i32 {
    std::env::var("SPADY_RENDER_DISTANCE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12)
        .clamp(1, 64)
}

fn distance(a: Column, b: Column) -> i64 {
    let x = i64::from(a.0) - i64::from(b.0);
    let z = i64::from(a.1) - i64::from(b.1);
    x * x + z * z
}

/// Uses a disk, not a square: the camera cannot see square corners beyond FAR.
#[must_use]
pub fn columns_in_radius(center: Column, radius: i32) -> Vec<Column> {
    let mut columns = Vec::new();
    for x in -radius..=radius {
        for z in -radius..=radius {
            if x * x + z * z <= radius * radius {
                columns.push((center.0 + x, center.1 + z));
            }
        }
    }
    columns.sort_unstable_by_key(|&c| (distance(c, center), c));
    columns
}

fn beyond_margin(column: Column, center: Column, radius: i32) -> bool {
    distance(column, center) > i64::from(radius + HYSTERESIS).pow(2)
}

#[derive(Default)]
struct Queue {
    pending: Vec<Column>,
    inflight: HashSet<Column>,
}

/// Fully prepared column. Empty columns still arrive, marking known air.
pub struct PreparedColumn {
    /// Location of the independently uploadable geometry and collision bits.
    pub column: Column,
    /// Geometry with buried section and adjacent-column faces removed.
    pub mesh: Mesh,
    /// Solid bits, already built on a worker.
    pub collision: Collision,
    /// Database traversal, decoder, and mesher times, in microseconds.
    pub micros: [f64; 3],
}

struct Completed {
    column: Column,
    result: Result<PreparedColumn, String>,
}

/// Main-thread owner of a cancellable worker pool. At most twice the worker
/// count of meshes wait for upload, bounding memory if rendering is suspended.
/// Dropping this handle wakes idle workers and cancels blocked result sends.
pub struct Streamer {
    shared: Arc<(Mutex<Queue>, Condvar)>,
    stop: Arc<AtomicBool>,
    receiver: Option<mpsc::Receiver<Completed>>,
    workers: Vec<JoinHandle<()>>,
    resident: HashSet<Column>,
    failed: HashSet<Column>,
    center: Column,
    radius: i32,
    exact_radius: bool,
    /// Start includes database opening, not just worker time.
    pub started: Instant,
    remaining: usize,
    reported_radius: bool,
    samples: Vec<[f64; 3]>,
}

impl Streamer {
    /// Starts `available_parallelism - 1` workers (at least one), leaving a CPU
    /// for the event loop. No world-wide key scan is performed.
    pub fn new(reader: WorldReader, spawn: [f32; 3], started: Instant) -> Result<Self, String> {
        let count = thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(1).max(1));
        let shared = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let reader = Arc::new(reader);
        let (sender, receiver) = mpsc::sync_channel(count * 2);
        let center = (
            (spawn[0].floor() as i32).div_euclid(16),
            (spawn[2].floor() as i32).div_euclid(16),
        );
        let mut stream = Self {
            shared,
            stop,
            receiver: Some(receiver),
            workers: Vec::new(),
            resident: HashSet::new(),
            failed: HashSet::new(),
            center,
            radius: render_distance(),
            exact_radius: false,
            started,
            remaining: 0,
            reported_radius: false,
            samples: Vec::new(),
        };
        for index in 0..count {
            let shared = stream.shared.clone();
            let stop = stream.stop.clone();
            let reader = reader.clone();
            let sender = sender.clone();
            let worker = thread::Builder::new()
                .name(format!("chunk-{index}"))
                .spawn(move || {
                    let mut mesher = ColumnMesher::default();
                    loop {
                        let column = {
                            let (lock, wake) = &*shared;
                            let mut queue = lock.lock().unwrap();
                            while queue.pending.is_empty() && !stop.load(Ordering::Relaxed) {
                                queue = wake.wait(queue).unwrap();
                            }
                            if stop.load(Ordering::Relaxed) {
                                break;
                            }
                            let column = queue.pending.pop().unwrap();
                            queue.inflight.insert(column);
                            column
                        };
                        let result = reader
                            .read_column_timed(column.0, column.1)
                            .map_err(|e| e.to_string())
                            .map(|(world, read, decode)| {
                                // The database is immutable. Read a one-column halo
                                // now instead of retaining decoded terrain or racing
                                // remesh jobs against GPU residency on load/unload.
                                // A failed halo is conservative air, never a hole.
                                let halo_start = Instant::now();
                                let mut halo = Vec::new();
                                if !world.chunks.is_empty() {
                                    for (dx, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                                        match reader.read_column(column.0 + dx, column.1 + dz) {
                                            Ok(neighbor) => halo.extend(neighbor.chunks),
                                            Err(error) => log::warn!(
                                                "Halo {:?}: {error}",
                                                (column.0 + dx, column.1 + dz)
                                            ),
                                        }
                                    }
                                }
                                let halo_time = halo_start.elapsed();
                                let start = Instant::now();
                                let mesh = mesher.mesh_with_neighbors(&world.chunks, &halo);
                                let mesh_time = start.elapsed();
                                let collision = Collision::from_world(&world);
                                PreparedColumn {
                                    column,
                                    mesh,
                                    collision,
                                    micros: [
                                        (read + halo_time).as_secs_f64() * 1e6,
                                        decode.as_secs_f64() * 1e6,
                                        mesh_time.as_secs_f64() * 1e6,
                                    ],
                                }
                            });
                        // A bounded blocking send costs no CPU while the app is
                        // suspended. Drop disconnects the receiver before joining,
                        // so a full channel can never deadlock shutdown.
                        if sender.send(Completed { column, result }).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| format!("cannot start chunk worker: {e}"))?;
            stream.workers.push(worker);
        }
        stream.reprioritize();
        log::info!(
            "Streaming radius {} with {} workers (bounded result queue {})",
            stream.radius,
            count,
            count * 2
        );
        Ok(stream)
    }

    fn reprioritize(&mut self) {
        let (lock, wake) = &*self.shared;
        let mut queue = lock.lock().unwrap();
        let desired = columns_in_radius(self.center, self.radius);
        self.remaining = desired
            .iter()
            .filter(|c| !self.resident.contains(c))
            .count();
        queue.pending = desired
            .into_iter()
            .filter(|c| {
                !self.resident.contains(c)
                    && !self.failed.contains(c)
                    && !queue.inflight.contains(c)
            })
            .rev()
            .collect();
        wake.notify_all();
    }

    /// Updates demand when the player moves and returns columns whose GPU and
    /// collision allocations must be freed. Pending work is sorted afresh;
    /// already-running obsolete work is discarded when it arrives.
    pub fn update(&mut self, center: Column) -> Vec<Column> {
        if center == self.center {
            return Vec::new();
        }
        self.center = center;
        let evicted: Vec<_> = self
            .resident
            .iter()
            .copied()
            .filter(|&c| self.outside(c, center))
            .collect();
        for c in &evicted {
            self.resident.remove(c);
        }
        self.failed
            .retain(|&c| !beyond_margin(c, center, self.radius));
        self.reprioritize();
        evicted
    }

    fn outside(&self, column: Column, center: Column) -> bool {
        if self.exact_radius {
            distance(column, center) > i64::from(self.radius).pow(2)
        } else {
            beyond_margin(column, center, self.radius)
        }
    }

    /// A benchmark has one canonical disk, without movement's retained outer
    /// ring. Reject obsolete in-flight results as well, so earlier exploration
    /// cannot change the measured workload. Returns GPU/collision evictions.
    pub fn benchmark_radius(&mut self, center: Column, enabled: bool) -> Vec<Column> {
        self.exact_radius = enabled;
        self.center = center;
        let evicted: Vec<_> = self
            .resident
            .iter()
            .copied()
            .filter(|&c| self.outside(c, center))
            .collect();
        for c in &evicted {
            self.resident.remove(c);
        }
        let radius = self.radius;
        self.failed
            .retain(|&c| distance(c, center) <= i64::from(radius).pow(2));
        self.reprioritize();
        evicted
    }

    /// Includes empty columns and unconsumed worker results. A failed column
    /// never counts as settled; the benchmark reports the failure explicitly.
    pub fn benchmark_status(&self) -> (bool, bool, usize) {
        let queue = self.shared.0.lock().unwrap();
        let settled = self.remaining == 0 && queue.pending.is_empty() && queue.inflight.is_empty();
        (settled, !self.failed.is_empty(), self.resident.len())
    }

    /// Returns at most one ready column. Residency is committed separately,
    /// after upload/collision insertion, so completion measures adopted terrain.
    pub fn try_next(&mut self) -> Option<PreparedColumn> {
        while let Ok(message) = self.receiver.as_ref().unwrap().try_recv() {
            self.shared
                .0
                .lock()
                .unwrap()
                .inflight
                .remove(&message.column);
            if self.outside(message.column, self.center) {
                continue;
            }
            match message.result {
                Ok(column) => return Some(column),
                Err(error) => {
                    self.failed.insert(message.column);
                    log::error!(
                        "Column {:?} failed (physics remains frozen there): {error}",
                        message.column
                    );
                }
            }
        }
        None
    }

    /// Marks an uploaded (or known empty) column resident and logs startup
    /// throughput plus averages and p95. Samples are bounded to initial loading.
    pub fn adopted(&mut self, column: Column, micros: [f64; 3]) {
        let new = self.resident.insert(column);
        if new && distance(column, self.center) <= i64::from(self.radius).pow(2) {
            self.remaining = self.remaining.saturating_sub(1);
        }
        if self.reported_radius {
            return;
        }
        self.samples.push(micros);
        // The count is recomputed on movement, so abandoned columns cannot
        // prevent the current radius from completing, nor cause O(radius^2)
        // scanning/sorting for every column uploaded on the event loop.
        if self.remaining == 0 {
            self.reported_radius = true;
            let seconds = self.started.elapsed().as_secs_f64();
            log::info!(
                "Full render radius {} adopted in {:.3} s; {:.1} columns/s ({} samples)",
                self.radius,
                seconds,
                self.samples.len() as f64 / seconds,
                self.samples.len()
            );
            for (i, name) in ["read", "decode", "mesh"].iter().enumerate() {
                let mut times: Vec<_> = self.samples.iter().map(|s| s[i]).collect();
                times.sort_unstable_by(f64::total_cmp);
                let avg = times.iter().sum::<f64>() / times.len() as f64;
                let p95 = times[(times.len() * 95).div_ceil(100).saturating_sub(1)];
                log::info!("Column {name}: avg {avg:.1} us, p95 {p95:.1} us");
            }
            self.samples.clear();
        }
        // Moving indefinitely before a radius completes must not grow memory.
        if self.samples.len() > 8192 {
            self.samples.drain(..4096);
        }
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.receiver.take();
        // Pair the flag with the queue mutex to avoid a lost wake at shutdown.
        let guard = self.shared.0.lock().unwrap();
        self.shared.1.notify_all();
        drop(guard);
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_column_loads_first() {
        let columns = columns_in_radius((-2, 3), 12);
        assert_eq!(columns[0], (-2, 3));
        assert!(columns
            .windows(2)
            .all(|w| distance(w[0], (-2, 3)) <= distance(w[1], (-2, 3))));
        assert_eq!(columns.len(), 441);
        let moved = columns_in_radius((20, -7), 12);
        assert_eq!(moved[0], (20, -7));
    }

    #[test]
    fn columns_unload_only_beyond_the_hysteresis_margin() {
        assert!(!beyond_margin((14, 0), (0, 0), 12));
        assert!(beyond_margin((15, 0), (0, 0), 12));
        assert!(beyond_margin((-15, 0), (0, 0), 12));
    }

    #[test]
    fn benchmark_evicts_the_hysteresis_ring_and_waits_for_obsolete_workers() {
        let (sender, receiver) = mpsc::channel();
        let mut stream = Streamer {
            shared: Arc::new((Mutex::new(Queue::default()), Condvar::new())),
            stop: Arc::new(AtomicBool::new(false)),
            receiver: Some(receiver),
            workers: Vec::new(),
            resident: columns_in_radius((0, 0), 12).into_iter().collect(),
            failed: HashSet::new(),
            center: (0, 0),
            radius: 12,
            exact_radius: false,
            started: Instant::now(),
            remaining: 0,
            reported_radius: true,
            samples: Vec::new(),
        };
        stream.resident.insert((14, 0));
        stream.shared.0.lock().unwrap().inflight.insert((-14, 0));
        assert_eq!(stream.benchmark_radius((0, 0), true), vec![(14, 0)]);
        assert_eq!(stream.resident.len(), 441);
        assert!(!stream.benchmark_status().0);
        sender
            .send(Completed {
                column: (-14, 0),
                result: Err("obsolete".into()),
            })
            .unwrap();
        assert!(stream.try_next().is_none());
        assert_eq!(stream.benchmark_status(), (true, false, 441));
        assert!(stream.outside((13, 0), (0, 0)));
        stream.benchmark_radius((0, 0), false);
        assert!(!stream.outside((13, 0), (0, 0)));
    }
}
