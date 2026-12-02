//! Headless end-to-end worker/residency benchmark, without a GPU or frame pacing.
//! Unlike the world-only column microbenchmark, includes collision construction,
//! thread scheduling and bounded result handoff. Use a release build for timings:
//! `cargo run --release -p spady --example streambench -- WORLD`.
use spady::physics::Collision;
use spady::streaming::{columns_in_radius, render_distance};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() {
    let world = PathBuf::from(std::env::args().nth(1).expect("WORLD"));
    spady::init_logging();
    let started = Instant::now();
    let world = spady::spawn_load(vec![world])
        .recv_timeout(Duration::from_secs(30))
        .expect("opener ended")
        .expect("open world");
    let center = (
        (world.spawn[0].floor() as i32).div_euclid(16),
        (world.spawn[2].floor() as i32).div_euclid(16),
    );
    let mut stream = world.streamer;
    let mut collision = Collision::streaming();
    let mut resident = HashSet::new();
    let target = columns_in_radius(center, render_distance()).len();
    let mut vertices = 0;
    while resident.len() < target {
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "stream timed out"
        );
        if let Some(column) = stream.try_next() {
            if resident.is_empty() {
                println!(
                    "first worker-ready column: {:.2} ms",
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
            vertices += column.mesh.vertices.len();
            collision.insert_column(column.column, column.collision);
            resident.insert(column.column);
            stream.adopted(column.column, column.micros);
        } else {
            std::thread::sleep(Duration::from_micros(100));
        }
    }
    println!(
        "full radius CPU-ready: {:.2} ms; {target} columns, {vertices} vertices",
        started.elapsed().as_secs_f64() * 1e3
    );
    // A teleport exercises cancellation/reprioritization and actual residency
    // eviction rather than only testing the distance predicate.
    let evicted = stream.update((center.0 + 100, center.1 - 100));
    assert_eq!(evicted.len(), target);
    for column in evicted {
        collision.remove_column(column);
        assert!(!collision.column_loaded(column));
    }
    let limit = Instant::now();
    loop {
        assert!(limit.elapsed() < Duration::from_secs(30));
        if let Some(column) = stream.try_next() {
            assert!((column.column.0 - center.0 - 100).abs() <= render_distance());
            assert!((column.column.1 - center.1 + 100).abs() <= render_distance());
            assert!(column.mesh.is_empty());
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    // Let empty-column results fill the bounded queue, then exercise shutdown
    // of a worker blocked in send (as when Android suspends the surface).
    std::thread::sleep(Duration::from_millis(20));
    let stopping = Instant::now();
    drop(stream);
    assert!(stopping.elapsed() < Duration::from_secs(5));
    println!("teleport evicts old columns and reprioritizes; drop cancels a full result queue");
}
