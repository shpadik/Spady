//! Loads a Bedrock world and prints its subchunk, block, palette, and mesh
//! counts.
//!
//! Usage: `cargo run -p spady-world --example load -- /path/to/world`
//!
//! Meshing a real world takes seconds in a debug build; add `--release` when the
//! timing matters.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(world) = env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: load <world-path>");
        return ExitCode::from(2);
    };

    match spady_world::load_world(&world) {
        Ok(loaded) => {
            let stats = loaded.stats;
            println!(
                "Loaded {} subchunks in {} ms",
                stats.subchunk_count, stats.duration_ms
            );
            println!(
                "Decoded {} blocks in {} ms ({} decode errors)",
                stats.decoded_blocks, stats.decode_ms, stats.decode_errors
            );
            println!(
                "Materialized {} of {} layers in {} ms ({} unmapped block states)",
                stats.layers_parsed,
                stats.layers_total,
                stats.palette_ms,
                stats.unmapped_block_states
            );

            let mesh = spady_world::mesh_world(&loaded);
            println!(
                "Meshed {} chunks in {} ms: {} quads, {} vertices, {} triangles",
                mesh.chunks.len(),
                mesh.mesh_ms,
                mesh.quad_count,
                mesh.vertex_count,
                mesh.triangle_count
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("failed to load {}: {error}", world.display());
            ExitCode::FAILURE
        }
    }
}
