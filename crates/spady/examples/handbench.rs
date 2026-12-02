//! Isolate stationary first-person upload cost, not FPS or total frame time.
//! The same example also runs unchanged on the parent revision for A/B proof.
use glam::{Mat4, Vec3};
use spady::{
    benchmark::phase_mean_p99,
    hand::{hand_projection, HandAssets, HandPose},
    render::Renderer,
};
use std::time::Instant;

fn main() {
    let mut renderer = Renderer::new_headless(640, 360, &HandAssets::embedded()).unwrap();
    let projection = hand_projection(640, 360);
    let mut samples = Vec::with_capacity(600);
    for frame in 0..660 {
        let start = Instant::now();
        renderer.set_hand(projection, HandPose::default(), Mat4::IDENTITY);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        if frame >= 60 {
            samples.push(ms);
        }
        // Submission retires staging allocations outside the measured update.
        renderer.measure_headless_frame().unwrap();
    }
    let (mean, p99) = phase_mean_p99(&samples);
    println!("stationary_hand_update_ms_mean={mean:.6} stationary_hand_update_ms_p99={p99:.6} samples=600 warmup=60");
    if let Some(prefix) = std::env::args().nth(1) {
        for (i, (p, pose, motion)) in [
            (projection, HandPose::default(), Mat4::IDENTITY),
            (projection, HandPose::default(), Mat4::IDENTITY),
            (projection, HandPose { swing: 0.5 }, Mat4::IDENTITY),
            (
                projection,
                HandPose { swing: 0.5 },
                Mat4::from_translation(Vec3::new(0.01, 0.02, 0.0)),
            ),
            (
                hand_projection(720, 360),
                HandPose::default(),
                Mat4::IDENTITY,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            renderer.set_hand(p, pose, motion);
            std::fs::write(
                format!("{prefix}.{i}.rgba"),
                renderer.render_to_rgba().unwrap().pixels,
            )
            .unwrap();
        }
    }
}
