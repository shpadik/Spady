// Keep this as crates/spady/tests/live_fps_independence.rs. The path import
// exercises the integration-ready module without editing src/lib.rs.
#[path = "../src/live_fps.rs"]
mod live_fps;

use std::time::{Duration, Instant};

use live_fps::LiveFps;
use spady::benchmark::FrameStats;

#[test]
fn display_clamp_and_reset_do_not_change_v1_statistics() {
    // Deliberately exceed the HUD guard. V1 must retain the raw 10000 FPS
    // score and 0.1 ms minimum rather than adopting the display's 2000 cap.
    let samples = vec![0.1; 3000];
    let original_samples = samples.clone();
    let before = FrameStats::from_samples(&samples).unwrap();
    let mut display = LiveFps::default();
    let start = Instant::now();
    display.presented(start);
    for i in 1..=3000 {
        display.presented(start + Duration::from_micros(i * 100));
    }
    assert_eq!(display.fps(), 2000.0);
    display.reset();
    let after = FrameStats::from_samples(&samples).unwrap();
    assert_eq!(samples, original_samples);
    assert!((after.average_fps - 10000.0).abs() < 0.001);
    assert_eq!(after.min, 0.1);
    // FrameStats has no PartialEq; compare its Debug representation to cover
    // every descriptive field, not only the score.
    assert_eq!(format!("{before:?}"), format!("{after:?}"));
}
