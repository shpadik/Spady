//! Benchmark for [`spady_world::load_world`]: cold open, key scan, and the
//! structural subchunk decode pass.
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
}

criterion_group!(benches, bench_load);
criterion_main!(benches);
