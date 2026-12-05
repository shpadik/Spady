//! Deterministic generated terrain benchmark; no world file or display needed.
//! `cargo run --release -p spady --example fpsbench -- [--gpu OUTPUT.rgba] [--cpu [--ui]]`
//! Counts are submitted geometry after column frustum culling, not fragments
//! surviving GPU back-face/depth tests. CPU mesh timing excludes disk I/O.
use glam::{Mat4, Vec3};
use spady::benchmark::{phase_mean_p99, CPU_PHASE_NAMES};
use spady::hand::HandAssets;
use spady::render::{Renderer, WorldBounds};
use spady::streaming::columns_in_radius;
use spady_world::mesh::{ColumnMesher, PackedMeshVertex};
use spady_world::{ChunkData, Mesh, MeshVertex, SubchunkLayer};
use std::collections::BTreeMap;
use std::time::Instant;

fn terrain(x: i32, z: i32) -> Vec<ChunkData> {
    (-1..6)
        .map(|index| {
            let mut grid = vec![0; 4096];
            for lx in 0..16 {
                for lz in 0..16 {
                    let wx = x * 16 + lx;
                    let wz = z * 16 + lz;
                    let height = 48
                        + ((wx as f64 * 0.043).sin() * 12.0 + (wz as f64 * 0.051).cos() * 9.0)
                            as i32;
                    for ly in 0..16 {
                        let y = i32::from(index) * 16 + ly;
                        grid[(lx * 256 + lz * 16 + ly) as usize] = if y == height {
                            3
                        } else if y > height && y <= 44 {
                            4
                        } else if y > height {
                            0
                        } else if y >= height - 3 {
                            2
                        } else {
                            1
                        };
                    }
                }
            }
            ChunkData {
                x,
                z,
                index,
                layers: vec![SubchunkLayer {
                    bits_per_index: 3,
                    palette_type: 0,
                    palette: Vec::new(),
                    block_grid: grid,
                }],
            }
        })
        .collect()
}

fn main() {
    spady::init_logging();
    let args: Vec<_> = std::env::args().collect();
    let columns = columns_in_radius((0, 0), 12);
    let source: BTreeMap<_, _> = (-13..=13)
        .flat_map(|x| (-13..=13).map(move |z| ((x, z), terrain(x, z))))
        .collect();
    let mut mesher = ColumnMesher::default();
    let mut meshes: Vec<((i32, i32), Mesh)> = Vec::new();
    let mut times = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        meshes = columns
            .iter()
            .map(|&column| {
                let chunks = &source[&column];
                let halo: Vec<_> = [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    .into_iter()
                    .flat_map(|(dx, dz)| source[&(column.0 + dx, column.1 + dz)].iter().cloned())
                    .collect();
                (column, mesher.mesh_with_neighbors(chunks, &halo))
            })
            .collect();
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    let eye = Vec3::new(8.0, 90.0, 8.0);
    let view = Mat4::perspective_rh(70_f32.to_radians(), 16.0 / 9.0, 0.1, 240.0)
        * Mat4::look_at_rh(eye, Vec3::new(150.0, 45.0, 70.0), Vec3::Y);
    let visible: Vec<_> = meshes
        .iter()
        .filter(|(_, m)| !m.is_empty() && WorldBounds::of(&m.vertices).in_frustum(view))
        .collect();
    let vertices: usize = visible.iter().map(|(_, m)| m.vertices.len()).sum();
    let triangles: usize = visible.iter().map(|(_, m)| m.indices.len() / 3).sum();
    let total_vertices: usize = meshes.iter().map(|(_, m)| m.vertices.len()).sum();
    let total_triangles: usize = meshes.iter().map(|(_, m)| m.indices.len() / 3).sum();
    let stride = std::mem::size_of::<PackedMeshVertex>();
    println!("resident_columns={} visible_columns={} total_vertices={} total_triangles={} total_vertex_bytes={} submitted_vertices={} submitted_triangles={} submitted_vertex_bytes={} vertex_stride={} mesh_ms_median={:.3}", columns.len(),visible.len(),total_vertices,total_triangles,total_vertices*stride,vertices,triangles,vertices*stride,stride,times[2]);
    // Force every generated runtime vertex through the actual upload encoder.
    for (column, m) in &meshes {
        for &v in &m.vertices {
            assert!(PackedMeshVertex::pack(v, *column).is_some());
        }
    }
    if let Some(i) = args.iter().position(|s| s == "--gpu") {
        let mut renderer =
            Renderer::new_headless(640, 360, &HandAssets::embedded()).expect("headless adapter");
        renderer.set_camera_eye(eye);
        if args.iter().any(|s| s == "--batches") {
            let mut settings = renderer.sweep_settings();
            settings.terrain_batches = true;
            renderer.apply_sweep_settings(settings).unwrap();
        }
        renderer.set_view(view);
        renderer.set_fps(0.0);
        for (column, mesh) in &meshes {
            renderer.set_column(*column, &mesh.vertices, &mesh.indices);
        }
        for _ in 0..3 {
            renderer.render_to_rgba().expect("warmup");
        }
        let start = Instant::now();
        let mut frame = None;
        for _ in 0..10 {
            frame = Some(renderer.render_to_rgba().expect("GPU frame"));
        }
        println!("offscreen_render_plus_readback_ms_mean={:.3} (software adapter, NOT device FPS or CPU-only frame time)",start.elapsed().as_secs_f64()*100.0);
        std::fs::write(&args[i + 1], &frame.unwrap().pixels).unwrap();
        // Also prove conservative section/direction culling from four headings.
        for direction in 0..4 {
            let yaw = direction as f32 * std::f32::consts::FRAC_PI_2;
            let forward = Vec3::new(yaw.sin(), -10_f32.to_radians().sin(), -yaw.cos());
            renderer.set_view(
                Mat4::perspective_rh(70_f32.to_radians(), 16.0 / 9.0, 0.1, 240.0)
                    * Mat4::look_at_rh(eye, eye + forward, Vec3::Y),
            );
            std::fs::write(
                format!("{}.yaw{direction}", args[i + 1]),
                renderer.render_to_rgba().unwrap().pixels,
            )
            .unwrap();
        }
    }
    let _ = std::mem::size_of::<MeshVertex>();
    if args.iter().any(|s| s == "--cpu") {
        let mut renderer =
            Renderer::new_headless(640, 360, &HandAssets::embedded()).expect("headless adapter");
        renderer.set_camera_eye(eye);
        if args.iter().any(|s| s == "--batches") {
            let mut settings = renderer.sweep_settings();
            settings.terrain_batches = true;
            renderer.apply_sweep_settings(settings).unwrap();
        }
        // `--ui`: draw the game UI exactly as the app does (Bedrock HUD and a
        // block in the hand), so its frame cost is measured too.
        if args.iter().any(|s| s == "--ui") {
            let ui = spady::ui::GameUi::default();
            renderer.set_ui_atlas(&ui.atlas().image);
            renderer.set_ui(&ui.build(640, 360));
            renderer.set_held_block(ui.inventory.held().map(|s| s.item.block_id()));
        }
        println!("{}", renderer.benchmark_metadata());
        let upload = Instant::now();
        for (column, mesh) in &meshes {
            renderer.set_column(*column, &mesh.vertices, &mesh.indices);
        }
        println!(
            "initial_mesh_upload_ms={:.3}",
            upload.elapsed().as_secs_f64() * 1000.0
        );
        let mut samples = Vec::with_capacity(600);
        let mut submitted = [0_u64; 4];
        for frame in 0..660 {
            if frame == 59 && args.iter().any(|s| s == "--timings") {
                renderer.start_gpu_timing();
            }
            let start = Instant::now();
            let yaw = (frame % 600) as f32 / 600.0 * std::f32::consts::TAU;
            let direction = Vec3::new(yaw.sin(), -10_f32.to_radians().sin(), -yaw.cos());
            renderer.set_view(
                Mat4::perspective_rh(70_f32.to_radians(), 16.0 / 9.0, 0.1, 240.0)
                    * Mat4::look_at_rh(eye, eye + direction, Vec3::Y),
            );
            let update_streaming = start.elapsed().as_secs_f64() * 1000.0;
            let mut cpu = renderer
                .measure_headless_frame()
                .expect("headless CPU frame");
            cpu.update_streaming = update_streaming;
            if frame >= 60 {
                samples.push(cpu.values());
                let draw = renderer.last_draw_stats();
                for (sum, count) in submitted.iter_mut().zip([
                    draw.columns,
                    draw.triangles,
                    draw.vertices,
                    draw.vertex_bytes,
                ]) {
                    *sum += count;
                }
            }
        }
        println!("CPU_BENCH_V1 frames=600 warmup=60 resolution=640x360 render_distance=12 profile={} opt_level={}",env!("SPADY_BUILD_PROFILE"),env!("SPADY_BUILD_OPT_LEVEL"));
        // Encode subphases are subsets, not additional CPU work.
        let total: Vec<_> = samples.iter().map(|p| p[..6].iter().sum()).collect();
        let (mean, p99) = phase_mean_p99(&total);
        println!("cpu_frame_ms_mean={mean:.6} cpu_frame_ms_p99={p99:.6}");
        for (i, name) in CPU_PHASE_NAMES.iter().enumerate() {
            let values: Vec<_> = samples.iter().map(|p| p[i]).collect();
            let (mean, p99) = phase_mean_p99(&values);
            println!("cpu_{name}_ms_mean={mean:.6} cpu_{name}_ms_p99={p99:.6}");
        }
        println!("submitted_columns_mean={:.3} submitted_triangles_mean={:.3} submitted_vertices_mean={:.3} submitted_vertex_bytes_mean={:.3}",
            submitted[0] as f64/600.0,submitted[1] as f64/600.0,submitted[2] as f64/600.0,submitted[3] as f64/600.0);
        println!("scope=CPU camera/uniform + encode + submit; GPU wait excluded; no surface/acquire/present/readback; no per-frame streaming/uploads; NOT phone FPS");
        if args.iter().any(|s| s == "--timings") {
            assert!(renderer.stop_gpu_timing());
            let report = renderer.gpu_timing_report();
            if report.contains("gpu_timing_status=complete") {
                assert!(report.contains("gpu_eligible_intervals=600\n"));
                assert!(report.contains("gpu_samples_requested=150\n"));
                assert!(report.contains("gpu_samples=150\n"));
            } else {
                assert!(report.contains("gpu_timing_status=unsupported"), "{report}");
            }
            println!("{report}");
        }
    }
}
