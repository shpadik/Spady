//! Display-only successful-present cadence. Never feed this into benchmarks.
//!
//! Count intervals and divide by their total duration, rather than averaging
//! reciprocals (which overweights tiny intervals). Publish roughly every 250 ms
//! and hold that value between windows. Storage and per-present work are O(1),
//! with no allocations or dependencies.
use std::time::{Duration, Instant};

const WINDOW: Duration = Duration::from_millis(250);
const RESET_GAP: Duration = Duration::from_secs(1);
// Display guard, not a measurement limit: 0.5 ms is comfortably faster than the
// reported phone's 1.2 ms minimum, and does not hide genuine ~400 FPS rendering.
const MAX_DISPLAY_FPS: f64 = 2000.0;

/// Call `presented` exactly once per successful present, never per event wake,
/// redraw request, render attempt, or skipped surface acquisition.
///
/// Reset on suspension/surface recreation. A >=1 s inter-present gap also
/// resets automatically. The first present only establishes an anchor; FPS
/// remains zero until a complete window exists. Instant's typed monotonic
/// timestamps cannot represent NaN/infinity; equal/backward stamps are ignored.
///
/// A window ends on the first present at/after 250 ms, so its actual duration
/// includes the crossing interval. It is bounded to <1.25 s by the gap reset.
/// Sub-nanosecond or malformed frame rates cannot cause reciprocal overflow:
/// only a >=250 ms aggregate is divided, then clamped for display.
#[derive(Debug, Default)]
pub struct LiveFps {
    last_present: Option<Instant>,
    window_start: Option<Instant>,
    intervals: u64,
    fps: f32,
}

impl LiveFps {
    pub fn presented(&mut self, now: Instant) {
        if let Some(last) = self.last_present {
            let Some(interval) = now.checked_duration_since(last) else {
                return;
            };
            if interval.is_zero() {
                return;
            }
            if interval >= RESET_GAP {
                self.reset();
            }
        }
        self.last_present = Some(now);
        let Some(start) = self.window_start else {
            self.window_start = Some(now);
            return;
        };
        self.intervals = self.intervals.saturating_add(1);
        let elapsed = now.duration_since(start);
        if elapsed >= WINDOW {
            self.fps = (self.intervals as f64 / elapsed.as_secs_f64()).min(MAX_DISPLAY_FPS) as f32;
            // Keep the boundary as the next anchor, not as a counted interval.
            self.window_start = Some(now);
            self.intervals = 0;
        }
    }

    /// Last complete window's display FPS, or zero while collecting a new run.
    /// Reading never samples time, so extra event-loop wakes have no effect.
    pub fn fps(&self) -> f32 {
        self.fps
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(start: Instant, micros: u64) -> Instant {
        start + Duration::from_micros(micros)
    }

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 0.01, "{actual} != {expected}");
    }

    #[test]
    fn first_present_and_publication_boundary_do_not_invent_samples() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        fps.presented(start);
        assert_eq!(fps.fps(), 0.0);
        fps.presented(at(start, 250_000));
        close(fps.fps(), 4.0); // One interval, not two presents.
        fps.presented(at(start, 500_000));
        close(fps.fps(), 4.0);
    }

    #[test]
    fn steady_400_fps_is_not_hidden_by_the_guard() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        for i in 0..=400 {
            fps.presented(at(start, i * 2500));
            if i >= 100 {
                close(fps.fps(), 400.0);
            }
        }
    }

    #[test]
    fn bursts_use_total_duration_not_mean_of_reciprocals() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        fps.presented(start);
        // 50 pairs of 1 us + 4999 us still represent exactly 400 FPS.
        for i in 0..50 {
            fps.presented(at(start, i * 5000 + 1));
            fps.presented(at(start, (i + 1) * 5000));
        }
        close(fps.fps(), 400.0);
        // The old reciprocal-of-event-dt calculation can exceed 9999 instantly.
        let old_ema = 400.0 * 0.9 + (1.0 / 0.000001) * 0.1;
        assert!(old_ema > 9999.0);
    }

    #[test]
    fn arbitrary_extra_wakes_are_read_only_and_do_not_change_cadence() {
        let start = Instant::now();
        let mut plain = LiveFps::default();
        let mut multi_wake = LiveFps::default();
        for i in 0..=100 {
            let now = at(start, i * 2500);
            plain.presented(now);
            multi_wake.presented(now);
            for _ in 0..1000 {
                assert_eq!(multi_wake.fps(), plain.fps());
            }
        }
        close(multi_wake.fps(), 400.0);
    }

    #[test]
    fn long_gap_resets_and_first_resumed_present_is_only_an_anchor() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        for i in 0..=100 {
            fps.presented(at(start, i * 2500));
        }
        close(fps.fps(), 400.0);
        fps.presented(at(start, 1_250_000)); // Exactly the gap threshold.
        assert_eq!(fps.fps(), 0.0);
        for i in 1..=100 {
            fps.presented(at(start, 1_250_000 + i * 2500));
        }
        close(fps.fps(), 400.0);
    }

    #[test]
    fn explicit_suspend_reset_clears_even_a_short_gap() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        fps.presented(start);
        fps.presented(at(start, 250_000));
        fps.reset();
        fps.presented(at(start, 260_000));
        assert_eq!(fps.fps(), 0.0);
        fps.presented(at(start, 510_000));
        close(fps.fps(), 4.0);
    }

    #[test]
    fn duplicate_and_backwards_stamps_do_not_move_the_anchor_or_count() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        fps.presented(start);
        fps.presented(at(start, 125_000));
        fps.presented(at(start, 125_000));
        fps.presented(start);
        fps.presented(at(start, 250_000));
        close(fps.fps(), 8.0);
    }

    #[test]
    fn near_zero_intervals_are_finite_clamped_and_do_not_poison_next_window() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        fps.presented(start);
        for i in 1..=10_000 {
            fps.presented(start + Duration::from_nanos(i));
        }
        assert_eq!(fps.fps(), 0.0); // No unstable startup reciprocal.
        fps.presented(at(start, 250_000));
        close(fps.fps(), 2000.0);
        assert!(fps.fps().is_finite());
        for i in 1..=100 {
            fps.presented(at(start, 250_000 + i * 2500));
        }
        close(fps.fps(), 400.0);
    }

    #[test]
    fn slow_but_valid_windows_include_the_crossing_interval() {
        let start = Instant::now();
        let mut fps = LiveFps::default();
        fps.presented(start);
        fps.presented(at(start, 200_000));
        fps.presented(at(start, 1_100_000)); // 900 ms is below reset threshold.
        close(fps.fps(), 2.0 / 1.1);
    }
}
