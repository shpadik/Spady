//! Reproducible CPU-only streaming benchmark. Includes database opening in
//! first/full timings, but not GPU uploads/presentation, collision or frame pacing.
//! `cargo run --release -p spady-world --example columns -- WORLD [prefix|points]`
//! Compare with `cargo run --release -p spady-world --example columns -- WORLD full`.
use spady_world::{mesh::ColumnMesher, WorldReader};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(args.get(1).expect("WORLD [prefix|points|full]"));
    let mode = args.get(2).map_or("prefix", String::as_str);
    for run in 0..3 {
        let started = Instant::now();
        if mode == "full" {
            let world = spady_world::load_world(path).unwrap();
            let loaded = started.elapsed();
            let mesh = spady_world::mesh_world(&world);
            println!("run {run} single-pass full: load {:.2} ms total {:.2} ms ({} subchunks, {} vertices)",
                loaded.as_secs_f64()*1e3, started.elapsed().as_secs_f64()*1e3, world.chunks.len(), mesh.vertex_count);
            continue;
        }
        let reader = WorldReader::open(path).unwrap();
        let spawn = reader.spawn_position();
        let center = (
            (spawn[0].floor() as i32).div_euclid(16),
            (spawn[2].floor() as i32).div_euclid(16),
        );
        let mut columns = Vec::new();
        for x in -12_i32..=12 {
            for z in -12_i32..=12 {
                if x * x + z * z <= 144 {
                    columns.push((x, z));
                }
            }
        }
        columns.sort_unstable_by_key(|&(x, z)| (x * x + z * z, x, z));
        let mut mesher = ColumnMesher::default();
        let mut samples = Vec::new();
        let mut phases = Vec::new();
        let mut first = 0.0;
        let mut vertices = 0;
        for (x, z) in &columns {
            let t = Instant::now();
            let (world, read, decode) = if mode == "points" {
                let world = reader
                    .read_column_point_gets(center.0 + x, center.1 + z)
                    .unwrap();
                (world, t.elapsed(), std::time::Duration::ZERO)
            } else {
                reader
                    .read_column_timed(center.0 + x, center.1 + z)
                    .unwrap()
            };
            let m = Instant::now();
            let mesh = mesher.mesh(&world.chunks);
            let mesh_us = m.elapsed().as_secs_f64() * 1e6;
            vertices += mesh.vertices.len();
            samples.push(t.elapsed().as_secs_f64() * 1e6);
            phases.push([
                read.as_secs_f64() * 1e6,
                decode.as_secs_f64() * 1e6,
                mesh_us,
            ]);
            if samples.len() == 1 {
                first = started.elapsed().as_secs_f64() * 1e3;
            }
            std::hint::black_box(mesh);
        }
        let full = started.elapsed().as_secs_f64() * 1e3;
        samples.sort_unstable_by(f64::total_cmp);
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let p95 = samples[(samples.len() * 95).div_ceil(100) - 1];
        println!("run {run} {mode}: first {first:.2} ms full-r12 {full:.2} ms; mean {mean:.1} us p95 {p95:.1} us; {:.0} columns/s; {vertices} vertices",columns.len() as f64/(full/1e3));
        for (i, name) in ["read", "decode", "mesh"].iter().enumerate() {
            let mut p: Vec<_> = phases.iter().map(|s| s[i]).collect();
            p.sort_unstable_by(f64::total_cmp);
            println!(
                "  {name}: avg {:.1} us p95 {:.1} us",
                p.iter().sum::<f64>() / p.len() as f64,
                p[(p.len() * 95).div_ceil(100) - 1]
            );
        }
    }
}
