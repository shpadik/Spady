//! Benchmark for [`spady_world::load_world`]: cold open, key scan, and the
//! single decoding pass and per-column streaming.
//!
//! Criterion passes no arguments, so the world path comes from `SPADY_WORLD`:
//! `SPADY_WORLD=/path/to/world cargo bench -p spady-world`

use std::env;
use std::path::PathBuf;

use criterion::{black_box, criterion_group, criterion_main, Criterion};

fn bench_load(c: &mut Criterion) {
    let Ok(world) = env::var("SPADY_WORLD") else {
        eprintln!("SPADY_WORLD is not set; skipping the world load benchmark");
        return;
    };
    let world = PathBuf::from(world);
    if !world.exists() {
        eprintln!(
            "SPADY_WORLD points at {}, which does not exist; skipping",
            world.display()
        );
        return;
    }

    c.bench_function("world/load", |b| {
        b.iter(|| black_box(spady_world::load_world(&world)));
    });
    let reader = spady_world::WorldReader::open(&world).expect("read-only world");
    let spawn = reader.spawn_position();
    let (x, z) = (
        (spawn[0].floor() as i32).div_euclid(16),
        (spawn[2].floor() as i32).div_euclid(16),
    );
    let mut mesher = spady_world::mesh::ColumnMesher::default();
    c.bench_function("column/prefix_read_decode_mesh", |b| {
        b.iter(|| {
            let world = reader.read_column(x, z).expect("column");
            black_box(mesher.mesh(&world.chunks))
        });
    });
    c.bench_function("column/point_gets_decode_mesh", |b| {
        b.iter(|| {
            let world = reader.read_column_point_gets(x, z).expect("column");
            black_box(mesher.mesh(&world.chunks))
        });
    });
}

criterion_group!(benches, bench_load);
criterion_main!(benches);
