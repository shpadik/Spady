//! Repeatable, on-device present-interval benchmark, independent of winit.
//!
//! No frame is trimmed, winsorized or replaced by the smoothed HUD counter.
//! This measures the application's successful present cadence, including CPU
//! work and present blocking, not GPU timestamps or physical display refresh.
use std::time::Instant;

use glam::Vec3;

pub const SETTLE_SECONDS: f64 = 2.0;
pub const WARMUP_SECONDS: f64 = 5.0;
pub const TEST_SECONDS: f64 = 30.0;
const MAX_WAIT_SECONDS: f64 = 180.0;
const MAX_SAMPLES: usize = 1_000_000;

/// CPU wall-clock work inside a successful present interval, in milliseconds.
/// These are not GPU timestamps: submit/present may include driver blocking.
/// Event-loop/OS time is deliberately left unattributed, not called GPU time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuPhases {
    pub update_streaming: f64,
    pub mesh_upload: f64,
    pub encode: f64,
    pub surface_acquire: f64,
    pub submit_present: f64,
    pub gpu_readback: f64,
    /// Encode subphases: subsets, never add these to the total encode field.
    pub encode_world: f64,
    pub encode_arm: f64,
    pub encode_hud: f64,
    pub encode_finish: f64,
}

impl CpuPhases {
    pub fn values(self) -> [f64; CPU_PHASE_COUNT] {
        [
            self.update_streaming,
            self.mesh_upload,
            self.encode,
            self.surface_acquire,
            self.submit_present,
            self.gpu_readback,
            self.encode_world,
            self.encode_arm,
            self.encode_hud,
            self.encode_finish,
        ]
    }
}

pub const CPU_PHASE_COUNT: usize = 10;
pub const CPU_PHASE_NAMES: [&str; CPU_PHASE_COUNT] = [
    "update_streaming",
    "mesh_upload",
    "encode",
    "surface_acquire",
    "submit_present",
    "gpu_readback",
    "encode_world",
    "encode_arm",
    "encode_hud",
    "encode_finish",
];

/// Phase statistics allow true zero work (unlike present intervals).
pub fn phase_mean_p99(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let mut sorted = samples.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    (mean, sorted[(sorted.len() * 99).div_ceil(100) - 1])
}

/// Terrain submitted to the world pass, before GPU back-face/depth rejection.
/// The arm and HUD are rendered but deliberately excluded from these counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawStats {
    pub columns: u64,
    pub triangles: u64,
    pub vertices: u64,
    pub vertex_bytes: u64,
    pub draw_calls: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Settling,
    Warmup,
    Measuring,
    Draining,
    Pausing,
    Finished,
}

/// A bounded run. Wall-clock injection keeps transitions and statistics
/// reproducible in tests, without shortening the shipping measurement.
pub struct Benchmark {
    pub phase: Phase,
    pub anchor: Vec3,
    pub result: Option<String>,
    started: Instant,
    quiet_since: Option<Instant>,
    last_present: Option<Instant>,
    samples: Vec<f64>,
    cpu_samples: Vec<[f64; CPU_PHASE_COUNT]>,
    warmup_seconds: f64,
    test_seconds: f64,
    totals: [u128; 5],
    minimum: [u64; 5],
    maximum: [u64; 5],
    metadata: String,
}

impl Default for Benchmark {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            anchor: Vec3::ZERO,
            result: None,
            started: Instant::now(),
            quiet_since: None,
            last_present: None,
            samples: Vec::new(),
            cpu_samples: Vec::new(),
            warmup_seconds: WARMUP_SECONDS,
            test_seconds: TEST_SECONDS,
            totals: [0; 5],
            minimum: [u64::MAX; 5],
            maximum: [0; 5],
            metadata: String::new(),
        }
    }
}

impl Benchmark {
    pub fn active(&self) -> bool {
        matches!(
            self.phase,
            Phase::Settling | Phase::Warmup | Phase::Measuring | Phase::Draining | Phase::Pausing
        )
    }

    pub fn start(&mut self, now: Instant, anchor: Vec3) {
        *self = Self {
            phase: Phase::Settling,
            anchor,
            started: now,
            // Reserve outside the timed run; grow only if genuinely needed.
            samples: Vec::with_capacity(60_000),
            cpu_samples: Vec::with_capacity(60_000),
            ..Self::default()
        };
    }

    /// SWEEP uses the same camera path and statistics over shorter trials.
    pub fn set_durations(&mut self, warmup: f64, measure: f64) {
        assert!(warmup.is_finite() && warmup > 0.0 && measure.is_finite() && measure > 0.0);
        self.warmup_seconds = warmup;
        self.test_seconds = measure;
    }

    /// Called before drawing. Any work arriving after settlement invalidates
    /// the run rather than hiding its loading stalls from the result.
    pub fn tick(&mut self, now: Instant, settled: bool, failed: bool) {
        if !self.active() {
            return;
        }
        if failed {
            self.abort("column_load_failed");
            return;
        }
        let elapsed = now.duration_since(self.started).as_secs_f64();
        match self.phase {
            Phase::Settling => {
                if elapsed >= MAX_WAIT_SECONDS {
                    self.abort("streaming_timeout");
                } else if !settled {
                    self.quiet_since = None;
                } else if now
                    .duration_since(*self.quiet_since.get_or_insert(now))
                    .as_secs_f64()
                    >= SETTLE_SECONDS
                {
                    self.phase = Phase::Warmup;
                    self.started = now;
                }
            }
            Phase::Warmup | Phase::Measuring if !settled => {
                self.abort("streaming_changed_during_run");
            }
            Phase::Warmup if elapsed >= self.warmup_seconds => {
                self.phase = Phase::Measuring;
                self.started = now;
                self.last_present = None;
            }
            _ => {}
        }
    }

    /// Freeze metadata once the exact radius has been adopted, before timing.
    pub fn set_metadata(&mut self, metadata: String) {
        self.metadata = metadata;
    }

    /// Fixed-position panorama: warmup makes one full turn, then measurement
    /// repeats it over thirty seconds. It never crosses a streaming boundary.
    pub fn camera(&self, now: Instant) -> (Vec3, f32, f32) {
        let duration = match self.phase {
            Phase::Warmup => self.warmup_seconds,
            Phase::Measuring => self.test_seconds,
            _ => return (self.anchor, 0.0, -10_f32.to_radians()),
        };
        let fraction = (now.duration_since(self.started).as_secs_f64() / duration).min(1.0);
        (
            self.anchor,
            fraction as f32 * std::f32::consts::TAU,
            -10_f32.to_radians(),
        )
    }

    pub fn status(&self, now: Instant) -> String {
        let elapsed = now.duration_since(self.started).as_secs_f64();
        match self.phase {
            Phase::Settling => "WAITING FOR TERRAIN\n2s quiet required; 180s timeout".into(),
            Phase::Warmup => format!(
                "WARMUP {}s\nFixed spawn panorama",
                (self.warmup_seconds - elapsed).max(0.0).ceil()
            ),
            Phase::Measuring => format!(
                "MEASURING {}s\nKeep Spady foreground",
                (self.test_seconds - elapsed).max(0.0).ceil()
            ),
            Phase::Draining => "READING GPU RESULTS\nNo blocking GPU wait".into(),
            Phase::Pausing => "SWEEP PAUSE\nBrief idle; not thermal reset".into(),
            _ => String::new(),
        }
    }

    /// Cache the running overlay until its visible countdown actually changes.
    /// Formatting strings every present is avoidable benchmark overhead.
    pub fn status_key(&self, now: Instant) -> (Phase, u32) {
        let seconds = match self.phase {
            Phase::Warmup => self.warmup_seconds,
            Phase::Measuring => self.test_seconds,
            _ => 0.0,
        };
        (
            self.phase,
            (seconds - now.duration_since(self.started).as_secs_f64())
                .max(0.0)
                .ceil() as u32,
        )
    }

    /// Timestamp immediately after a successful queue present. The first
    /// present is only a boundary: every following interval contributes once.
    /// The final complete interval may cross thirty seconds; actual duration
    /// is reported. No single-frame FPS averaging or tail-frame exclusion.
    pub fn presented(&mut self, now: Instant, drawn: DrawStats) {
        self.presented_with_cpu(now, drawn, CpuPhases::default());
    }

    pub fn presented_with_cpu(&mut self, now: Instant, drawn: DrawStats, cpu: CpuPhases) {
        if self.phase != Phase::Measuring {
            return;
        }
        let Some(previous) = self.last_present.replace(now) else {
            self.started = now;
            return;
        };
        if self.samples.len() == MAX_SAMPLES {
            self.abort("sample_limit_exceeded");
            return;
        }
        let ms = now.duration_since(previous).as_secs_f64() * 1000.0;
        if ms <= 0.0 {
            self.abort("nonpositive_present_interval");
            return;
        }
        self.samples.push(ms);
        self.cpu_samples.push(cpu.values());
        let counts = [
            drawn.columns,
            drawn.triangles,
            drawn.vertices,
            drawn.vertex_bytes,
            drawn.draw_calls,
        ];
        for (i, count) in counts.into_iter().enumerate() {
            self.totals[i] += u128::from(count);
            self.minimum[i] = self.minimum[i].min(count);
            self.maximum[i] = self.maximum[i].max(count);
        }
        if now.duration_since(self.started).as_secs_f64() >= self.test_seconds {
            self.finish();
        }
    }

    pub fn abort(&mut self, reason: &str) {
        if self.active() {
            self.phase = Phase::Finished;
            self.result = Some(format!(
                "SPADY_BENCHMARK_V1\nstatus=invalid\nreason={}\nNo FPS score. Retry in foreground.\n",
                single_line(reason)
            ));
        }
    }

    fn finish(&mut self) {
        let stats = FrameStats::from_samples(&self.samples).expect("at least one interval");
        let mut text = format!(
            "SPADY_BENCHMARK_V1\nstatus=complete\nprotocol={protocol}\n\
             fps_average={:.3}\nfps_1pct_low={:.3}\nfps_0_1pct_low={:.3}\n\
             frame_ms_median={:.3}\nframe_ms_p95={:.3}\nframe_ms_p99={:.3}\n\
             frame_ms_min={:.3}\nframe_ms_max={:.3}\n\
             measured_seconds={:.6}\nframe_intervals={}\n{}",
            stats.average_fps,
            stats.low_1,
            stats.low_01,
            stats.median,
            stats.p95,
            stats.p99,
            stats.min,
            stats.max,
            stats.seconds,
            self.samples.len(),
            self.metadata,
            protocol = if self.warmup_seconds == WARMUP_SECONDS && self.test_seconds == TEST_SECONDS
            {
                "spawn-panorama-v1"
            } else {
                "spawn-panorama-short-v1"
            },
        );
        for (i, name) in [
            "columns",
            "triangles",
            "vertices",
            "vertex_bytes",
            "draw_calls",
        ]
        .into_iter()
        .enumerate()
        {
            text.push_str(&format!(
                "submitted_{name}_mean_min_max={:.3},{},{}\n",
                self.totals[i] as f64 / self.samples.len() as f64,
                self.minimum[i],
                self.maximum[i],
            ));
        }
        text.push_str("cpu_phase_schema=2\ncpu_phase_unit=ms\n");
        let cpu_work: Vec<_> = self
            .cpu_samples
            .iter()
            .map(|p| p[0] + p[1] + p[2] + p[3] + p[5])
            .collect();
        let (mean, p99) = phase_mean_p99(&cpu_work);
        text.push_str(&format!("cpu_total_ms_mean={mean:.6}\ncpu_total_ms_p99={p99:.6}\ncpu_total_scope=update+upload+encode+acquire+query_readback; excludes submit_present and encode subsets\n"));
        for (index, name) in CPU_PHASE_NAMES.iter().enumerate() {
            let samples: Vec<_> = self.cpu_samples.iter().map(|p| p[index]).collect();
            let (mean, p99) = phase_mean_p99(&samples);
            text.push_str(&format!(
                "cpu_{name}_ms_mean={mean:.6}\ncpu_{name}_ms_p99={p99:.6}\n"
            ));
        }
        text.push_str(
            "cpu_phase_scope=successful present intervals; zero-work frames included\n\
             cpu_update_scope=app update/streaming/camera/UI; excludes mesh upload\n\
             cpu_encode_scope=encoder creation + visibility + world/arm/HUD + finish\n\
             cpu_submit_scope=queue submit + present; may block in driver\n\
             cpu_unattributed=event-loop/OS scheduling and bookkeeping; not GPU time\n",
        );
        text.push_str("cpu_encode_subphases=subsets of encode; do not add to total\n");
        text.push_str(
            "path=anchor fixed; yaw 0..360deg; pitch -10deg\n\
             settle_quiet_s=2\n\
             timing=CPU wall clock between successful presents\n\
             lows=1000 / mean slowest ceil(N*pct) frame ms\n\
             percentiles=nearest rank; median=middle pair mean\n\
             workload=world before GPU culling; excludes arm/HUD\n\
             includes=arm + HUD; raw intervals; no trimming; cap recorded in settings\n\
             caveat=frame stats are CPU present intervals, not physical display FPS; GPU timings separate\n\
             compare=same map/device/settings; cool phone; repeat 3x\n",
        );
        text.push_str(&format!(
            "warmup_s={}\ntarget_measure_s={}\n",
            self.warmup_seconds, self.test_seconds
        ));
        self.result = Some(text);
        self.phase = Phase::Finished;
    }
}

/// Stable descriptive statistics. Low-percent FPS is the reciprocal of the
/// mean of the slowest ceil(N * fraction) intervals, not a percentile of FPS.
#[derive(Debug)]
pub struct FrameStats {
    pub average_fps: f64,
    pub low_1: f64,
    pub low_01: f64,
    pub median: f64,
    pub p95: f64,
    pub p99: f64,
    pub min: f64,
    pub max: f64,
    pub seconds: f64,
}

impl FrameStats {
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() || samples.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return None;
        }
        let sum: f64 = samples.iter().sum();
        let mut sorted = samples.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let n = sorted.len();
        let percentile = |p: usize| sorted[(n * p).div_ceil(100) - 1];
        let low = |denominator: usize| {
            let count = n.div_ceil(denominator);
            1000.0 * count as f64 / sorted[n - count..].iter().sum::<f64>()
        };
        Some(Self {
            average_fps: 1000.0 * n as f64 / sum,
            low_1: low(100),
            low_01: low(1000),
            median: (sorted[(n - 1) / 2] + sorted[n / 2]) * 0.5,
            p95: percentile(95),
            p99: percentile(99),
            min: sorted[0],
            max: sorted[n - 1],
            seconds: sum / 1000.0,
        })
    }
}

/// Keep adapter/device strings on one report line; never permit a driver
/// string to inject misleading fields into the pasteable schema.
pub fn single_line(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii() && !c.is_control() {
                c
            } else {
                '?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    fn at(start: Instant, seconds: f64) -> Instant {
        start + Duration::from_secs_f64(seconds)
    }
    #[test]
    fn short_trials_label_protocol_and_do_not_double_count_encode_subsets() {
        let t = Instant::now();
        let mut b = Benchmark::default();
        b.start(t, Vec3::ZERO);
        b.set_durations(2.0, 15.0);
        b.tick(t, true, false);
        b.tick(at(t, 2.0), true, false);
        b.tick(at(t, 4.0), true, false);
        let cpu = CpuPhases {
            encode: 3.0,
            submit_present: 20.0,
            gpu_readback: 1.0,
            encode_world: 2.0,
            ..CpuPhases::default()
        };
        for i in 0..=1500 {
            b.presented_with_cpu(at(t, 4.0 + i as f64 / 100.0), DrawStats::default(), cpu);
        }
        let report = b.result.as_ref().unwrap();
        assert!(report.contains("protocol=spawn-panorama-short-v1\n"));
        assert!(report.contains("target_measure_s=15\n"));
        assert!(report.contains("cpu_total_ms_mean=4.000000\n"));
        for phase in [Phase::Pausing, Phase::Draining] {
            b.phase = phase;
            assert!(b.active());
            b.abort("cancelled_by_user");
            assert!(b.result.as_ref().unwrap().contains("status=invalid"));
        }
    }
    #[test]
    fn running_overlay_cache_changes_only_at_phase_or_countdown_boundaries() {
        let t = Instant::now();
        let mut b = Benchmark::default();
        b.start(t, Vec3::ZERO);
        b.tick(t, true, false);
        b.tick(at(t, 2.0), true, false);
        assert_eq!(b.status_key(at(t, 2.1)), (Phase::Warmup, 5));
        assert_eq!(b.status_key(at(t, 2.9)), (Phase::Warmup, 5));
        assert_eq!(b.status_key(at(t, 3.0)), (Phase::Warmup, 4));
        b.tick(at(t, 7.0), true, false);
        assert_eq!(b.status_key(at(t, 7.1)), (Phase::Measuring, 30));
        assert_eq!(b.status_key(at(t, 8.1)), (Phase::Measuring, 29));
    }

    #[test]
    fn phase_statistics_include_zero_work_and_full_stalls() {
        let mut samples = vec![0.0; 100];
        samples[98] = 10.0;
        samples[99] = 100.0;
        assert_eq!(phase_mean_p99(&samples), (1.1, 10.0));
        assert_eq!(phase_mean_p99(&[]), (0.0, 0.0));
    }

    #[test]
    fn cpu_phases_align_with_intervals_and_do_not_change_v1_scores() {
        let t = Instant::now();
        let mut b = Benchmark::default();
        b.start(t, Vec3::ZERO);
        b.tick(t, true, false);
        b.tick(at(t, 2.0), true, false);
        b.tick(at(t, 7.0), true, false);
        let cpu = CpuPhases {
            encode: 2.5,
            ..CpuPhases::default()
        };
        b.presented_with_cpu(
            at(t, 7.0),
            DrawStats::default(),
            CpuPhases {
                encode: 999.0,
                ..cpu
            },
        );
        for i in 1..=3000 {
            b.presented_with_cpu(at(t, 7.0 + i as f64 / 100.0), DrawStats::default(), cpu);
        }
        let text = b.result.unwrap();
        assert!(text.contains("fps_average=100.000\n"));
        assert!(text.contains("cpu_encode_ms_mean=2.500000\n"));
        assert!(text.contains("cpu_encode_ms_p99=2.500000\n"));
        assert!(text.contains("cpu_mesh_upload_ms_mean=0.000000\n"));
        assert_eq!(b.samples.len(), b.cpu_samples.len());
    }
    #[test]
    fn stats_use_total_time_not_mean_instantaneous_fps() {
        let s = FrameStats::from_samples(&[1.0, 9.0]).unwrap();
        assert_eq!(s.average_fps, 200.0);
        assert_eq!(s.median, 5.0);
        assert_eq!(s.p95, 9.0);
        assert!((s.low_1 - 1000.0 / 9.0).abs() < 1e-9);
        for bad in [
            vec![],
            vec![0.0],
            vec![-1.0],
            vec![f64::NAN],
            vec![f64::INFINITY],
        ] {
            assert!(FrameStats::from_samples(&bad).is_none());
        }
    }
    #[test]
    fn tails_use_ceiling_and_do_not_trim_a_stall() {
        let mut samples = vec![1.0; 1000];
        samples[1000 - 1] = 101.0;
        let s = FrameStats::from_samples(&samples).unwrap();
        assert!((s.low_1 - 1000.0 * 10.0 / 110.0).abs() < 1e-8);
        assert!((s.low_01 - 1000.0 / 101.0).abs() < 1e-8);
        assert_eq!(s.p99, 1.0);
        assert_eq!(s.max, 101.0);
    }
    #[test]
    fn settle_resets_on_work_then_warmup_excludes_all_its_frames() {
        let t = Instant::now();
        let mut b = Benchmark::default();
        b.start(t, Vec3::new(1.0, 2.0, 3.0));
        b.tick(t, true, false);
        b.tick(at(t, 1.0), false, false);
        b.tick(at(t, 2.0), true, false);
        b.tick(at(t, 3.9), true, false);
        assert_eq!(b.phase, Phase::Settling);
        b.tick(at(t, 4.0), true, false);
        assert_eq!(b.phase, Phase::Warmup);
        b.presented(at(t, 5.0), DrawStats::default());
        assert!(b.samples.is_empty());
        b.tick(at(t, 9.0), true, false);
        assert_eq!(b.phase, Phase::Measuring);
        b.presented(at(t, 9.0), DrawStats::default());
        b.presented(at(t, 10.0), DrawStats::default());
        b.presented(at(t, 39.0), DrawStats::default());
        assert_eq!(b.samples, vec![1000.0, 29_000.0]);
        let result = b.result.as_ref().unwrap();
        assert!(result.contains("measured_seconds=30.000000"));
        assert!(result.contains("frame_intervals=2"));
        assert!(result.contains("status=complete"));
    }
    #[test]
    fn failures_and_timeouts_never_emit_an_fps_score() {
        let t = Instant::now();
        for (seconds, settled, failed) in [(180.0, false, false), (0.0, true, true)] {
            let mut b = Benchmark::default();
            b.start(t, Vec3::ZERO);
            b.tick(at(t, seconds), settled, failed);
            assert!(b.result.as_ref().unwrap().contains("status=invalid"));
            assert!(!b.result.as_ref().unwrap().contains("fps_average="));
        }
        let mut b = Benchmark::default();
        b.start(t, Vec3::ZERO);
        b.tick(t, true, false);
        b.tick(at(t, 2.0), true, false);
        b.tick(at(t, 3.0), false, false);
        assert!(b.result.as_ref().unwrap().contains("streaming_changed"));
    }
    #[test]
    fn camera_is_fixed_and_resets_to_same_heading_at_measurement() {
        let t = Instant::now();
        let mut b = Benchmark::default();
        let anchor = Vec3::new(-10.0, 60.0, 99.0);
        b.start(t, anchor);
        b.tick(t, true, false);
        b.tick(at(t, 2.0), true, false);
        assert_eq!(
            b.camera(at(t, 4.5)),
            (anchor, std::f32::consts::PI, -10_f32.to_radians())
        );
        b.tick(at(t, 7.0), true, false);
        assert_eq!(b.camera(at(t, 7.0)).1, 0.0);
        assert_eq!(single_line("GPU\nstatus=cheat"), "GPU?status=cheat");
    }
    #[test]
    fn identical_runs_have_identical_complete_pasteable_reports() {
        let t = Instant::now();
        let run = || {
            let mut b = Benchmark::default();
            b.start(t, Vec3::ZERO);
            b.set_metadata("device=fixture\nbuild_commit=fixture\n".into());
            b.tick(t, true, false);
            b.tick(at(t, 2.0), true, false);
            b.tick(at(t, 7.0), true, false);
            let drawn = DrawStats {
                columns: 2,
                triangles: 12,
                vertices: 24,
                vertex_bytes: 192,
                draw_calls: 2,
            };
            for i in 0..=3000 {
                b.presented(at(t, 7.0 + i as f64 / 100.0), drawn);
            }
            b.result.unwrap()
        };
        let result = run();
        assert_eq!(result, run());
        for required in [
            "SPADY_BENCHMARK_V1\nstatus=complete",
            "fps_average=100.000",
            "fps_1pct_low=100.000",
            "fps_0_1pct_low=100.000",
            "frame_ms_p99=10.000",
            "frame_intervals=3000",
            "device=fixture",
            "build_commit=fixture",
            "submitted_triangles_mean_min_max=12.000,12,12",
            "submitted_vertex_bytes_mean_min_max=192.000,192,192",
        ] {
            assert!(result.contains(required), "{required}");
        }
    }
}
