//! Pure SWEEP planning and report compilation. No renderer or clock side effects.
//!
//! The caller saves/restores settings, applies each trial, and runs the same
//! panorama with these durations. PAUSE is an inter-trial pause, not a claim
//! that a phone has cooled. Never promote a winning trial to a default here.
use std::collections::BTreeMap;
use std::fmt::Write;

pub const MEASURE_SECONDS: f64 = 15.0;
pub const WARMUP_SECONDS: f64 = 2.0;
pub const PAUSE_SECONDS: f64 = 2.0;

/// The renderer-facing settings under test, not new application defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SweepSettings {
    pub scale_percent: u32,
    pub max_frame_latency: u32,
    pub present_mode: wgpu::PresentMode,
    pub fps_cap: Option<u32>,
    pub terrain_batches: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trial {
    pub label: &'static str,
    pub settings: SweepSettings,
}

/// Fixed order deliberately includes explicit modes even if equal to defaults.
/// Every variant changes just one field; all other application settings remain
/// the caller's responsibility to freeze during the sweep.
pub fn trials(defaults: SweepSettings) -> Vec<Trial> {
    vec![
        Trial {
            label: "defaults",
            settings: defaults,
        },
        Trial {
            label: "scale85",
            settings: SweepSettings {
                scale_percent: 85,
                ..defaults
            },
        },
        Trial {
            label: "scale70",
            settings: SweepSettings {
                scale_percent: 70,
                ..defaults
            },
        },
        Trial {
            label: "latency1",
            settings: SweepSettings {
                max_frame_latency: 1,
                ..defaults
            },
        },
        Trial {
            label: "latency3",
            settings: SweepSettings {
                max_frame_latency: 3,
                ..defaults
            },
        },
        Trial {
            label: "fifo",
            settings: SweepSettings {
                present_mode: wgpu::PresentMode::Fifo,
                ..defaults
            },
        },
        Trial {
            label: "mailbox",
            settings: SweepSettings {
                present_mode: wgpu::PresentMode::Mailbox,
                ..defaults
            },
        },
        Trial {
            label: "cap120",
            settings: SweepSettings {
                fps_cap: Some(120),
                ..defaults
            },
        },
        Trial {
            label: "face_batches",
            settings: SweepSettings {
                terrain_batches: true,
                ..defaults
            },
        },
    ]
}

#[derive(Clone, Debug)]
struct Run {
    fields: BTreeMap<String, String>,
    invalid: Option<String>,
}

/// Ordered result accumulator. `record`/`invalidate` accept only the next index;
/// invalid trials may be followed by later trials. `stop` ends the sweep early,
/// marking unattempted rows explicitly without pretending they were measured.
pub struct SweepReport {
    trials: Vec<Trial>,
    metadata: BTreeMap<String, String>,
    runs: Vec<Run>,
    stopped: Option<String>,
}

impl SweepReport {
    /// `metadata` is the exact newline-delimited key=value snapshot used for
    /// benchmarks (device/GPU, resolution, distance, build/profile, etc).
    /// Per-run reports override shared metadata, preserving actual settings.
    pub fn new(defaults: SweepSettings, metadata: &str) -> Self {
        Self {
            trials: trials(defaults),
            metadata: metadata.lines().filter_map(field).collect(),
            runs: Vec::new(),
            stopped: None,
        }
    }

    pub fn trials(&self) -> &[Trial] {
        &self.trials
    }

    pub fn completed_count(&self) -> usize {
        self.runs.len()
    }

    /// Parse V1 without substring matches or splitting values containing '='.
    /// Malformed/duplicate fields and non-complete reports become invalid rows,
    /// never FPS scores. Sequence errors do not mutate the accumulator.
    pub fn record(&mut self, index: usize, report: &str) -> Result<(), &'static str> {
        self.check_index(index)?;
        self.runs.push(parse_run(report));
        Ok(())
    }

    /// Use for unsupported modes, cancellation/backgrounding or surface errors.
    /// Settings must still be restored by the caller, including error paths.
    pub fn invalidate(&mut self, index: usize, reason: &str) -> Result<(), &'static str> {
        self.check_index(index)?;
        self.runs.push(Run {
            fields: BTreeMap::new(),
            invalid: Some(clean(reason)),
        });
        Ok(())
    }

    pub fn stop(&mut self, reason: &str) {
        if self.stopped.is_none() && self.runs.len() < self.trials.len() {
            self.stopped = Some(clean(reason));
        }
    }

    fn check_index(&self, index: usize) -> Result<(), &'static str> {
        if self.stopped.is_some() {
            Err("sweep_stopped")
        } else if index != self.runs.len() || index >= self.trials.len() {
            Err("expected_next_trial_index")
        } else {
            Ok(())
        }
    }

    /// Compact stable table; no averaging across trials. All non-summary V1
    /// fields survive in shared metadata or indexed per-run overrides (including
    /// CPU phase mean/p99). Missing CPU total p99 is not a sum of phase p99s.
    pub fn render(&self) -> String {
        let valid = self.runs.iter().filter(|r| r.invalid.is_none()).count();
        let status = if valid == self.trials.len() {
            "complete"
        } else if valid > 0 {
            "partial"
        } else if self.stopped.is_some() || self.runs.len() == self.trials.len() {
            "invalid"
        } else {
            "in_progress"
        };
        let mut text = format!(
            "SPADY_SWEEP_V1\nstatus={status}\nmeasure_s=15\nwarmup_s=2\ninter_trial_pause_s=2\n\
             pause_note=pause only; not guaranteed phone cooldown\n\
             order=defaults,scale85,scale70,latency1,latency3,fifo,mailbox,cap120,face_batches\n\
             metrics=FPS avg/1%/0.1%; GPU and CPU ms mean/p99; n/a=unavailable\n\
             defaults=unchanged; changes require approval\n"
        );
        if let Some(reason) = &self.stopped {
            let _ = writeln!(text, "stop_reason={reason}");
        }
        text.push_str("#|config|avg|1%|0.1%|GPU ms|CPU ms|status\n");
        for (index, trial) in self.trials.iter().enumerate() {
            let (avg, low, low01, gpu, cpu, state) = match self.runs.get(index) {
                Some(run) if run.invalid.is_none() => (
                    number(&run.fields, "fps_average", false),
                    number(&run.fields, "fps_1pct_low", false),
                    number(&run.fields, "fps_0_1pct_low", false),
                    gpu_cell(&run.fields),
                    pair(&run.fields, "cpu_total_ms_mean", "cpu_total_ms_p99", true),
                    "complete".to_owned(),
                ),
                Some(run) => (
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    format!("invalid:{}", run.invalid.as_deref().unwrap_or("unknown")),
                ),
                None => (
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    if self.stopped.is_some() {
                        "not_run"
                    } else {
                        "pending"
                    }
                    .into(),
                ),
            };
            let _ = writeln!(
                text,
                "{}|{}|{}|{}|{}|{}|{}|{}",
                index + 1,
                trial.label,
                avg,
                low,
                low01,
                gpu,
                cpu,
                state,
            );
        }
        // Keep the on-screen table narrow; exact requested settings live here,
        // beside per-run actual renderer metadata, including unsupported rows.
        for (index, trial) in self.trials.iter().enumerate() {
            let s = trial.settings;
            let _ = writeln!(
                text,
                "trial.{}.settings=scale:{} latency:{} present:{:?} cap:{:?} batches:{}",
                index + 1,
                s.scale_percent,
                s.max_frame_latency,
                s.present_mode,
                s.fps_cap,
                s.terrain_batches
            );
        }
        // Factor identical metadata once, while retaining every run override.
        let mut shared = self.metadata.clone();
        if let Some(first) = self.runs.first() {
            for (key, value) in &first.fields {
                if !summary_key(key) && self.runs.iter().all(|r| r.fields.get(key) == Some(value)) {
                    shared.insert(key.clone(), value.clone());
                }
            }
        }
        text.push_str("[shared_metadata]\n");
        for (key, value) in &shared {
            let _ = writeln!(text, "{key}={value}");
        }
        for (index, run) in self.runs.iter().enumerate() {
            for (key, value) in &run.fields {
                if !summary_key(key) && shared.get(key) != Some(value) {
                    let _ = writeln!(text, "run.{}.{key}={value}", index + 1);
                }
            }
        }
        text
    }
}

fn clean(value: &str) -> String {
    value
        .chars()
        .map(|c| if c.is_control() || c == '|' { '?' } else { c })
        .collect()
}

fn field(line: &str) -> Option<(String, String)> {
    let (key, value) = line.trim_end_matches('\r').split_once('=')?;
    let key = key.trim();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    Some((key.to_owned(), clean(value.trim())))
}

fn parse_run(report: &str) -> Run {
    let mut lines = report.lines();
    let mut run = Run {
        fields: BTreeMap::new(),
        invalid: None,
    };
    if lines.next().map(str::trim) != Some("SPADY_BENCHMARK_V1") {
        run.invalid = Some("not_benchmark_v1".into());
        return run;
    }
    for line in lines {
        // The V1 invalid report includes one human-readable prose line.
        if let Some((key, value)) = field(line) {
            if run.fields.insert(key, value).is_some() {
                run.invalid = Some("duplicate_field".into());
            }
        } else if line.contains('=') {
            run.invalid = Some("malformed_field".into());
        }
    }
    if run.invalid.is_none() {
        if run.fields.get("status").map(String::as_str) != Some("complete") {
            run.invalid = Some(
                run.fields
                    .get("reason")
                    .cloned()
                    .unwrap_or("incomplete_benchmark".into()),
            );
        } else if ["fps_average", "fps_1pct_low", "fps_0_1pct_low"]
            .iter()
            .any(|key| numeric(&run.fields, key, false).is_none())
        {
            run.invalid = Some("missing_or_invalid_fps".into());
        }
    }
    run
}

fn numeric(fields: &BTreeMap<String, String>, key: &str, zero_ok: bool) -> Option<f64> {
    let n: f64 = fields.get(key)?.parse().ok()?;
    (n.is_finite() && (n > 0.0 || (zero_ok && n == 0.0))).then_some(n)
}

fn number(fields: &BTreeMap<String, String>, key: &str, zero_ok: bool) -> String {
    numeric(fields, key, zero_ok).map_or("n/a".into(), |n| format!("{n:.3}"))
}

fn pair(fields: &BTreeMap<String, String>, mean: &str, p99: &str, zero_ok: bool) -> String {
    format!(
        "{}/{}",
        number(fields, mean, zero_ok),
        number(fields, p99, zero_ok)
    )
}

fn gpu_cell(fields: &BTreeMap<String, String>) -> String {
    if fields
        .get("gpu_timing_status")
        .is_some_and(|v| v == "unsupported")
    {
        return "unsupported".into();
    }
    if numeric(fields, "gpu_frame_ms_mean", false).is_none()
        && numeric(fields, "gpu_frame_ms_p99", false).is_none()
    {
        return "n/a".into();
    }
    let count = fields
        .get("gpu_samples")
        .and_then(|v| v.parse::<u64>().ok());
    let intervals = fields
        .get("frame_intervals")
        .and_then(|v| v.parse::<u64>().ok());
    let status = fields.get("gpu_timing_status").map(String::as_str);
    let complete = (status == Some("complete")
        || (status.is_none()
            && matches!((count, intervals), (Some(n), Some(total)) if total > 0 && n == total)))
        && numeric(fields, "gpu_frame_ms_mean", false).is_some()
        && numeric(fields, "gpu_frame_ms_p99", false).is_some();
    format!(
        "{}{}",
        if complete { "" } else { "partial:" },
        pair(fields, "gpu_frame_ms_mean", "gpu_frame_ms_p99", false)
    )
}

fn summary_key(key: &str) -> bool {
    matches!(
        key,
        "status" | "reason" | "fps_average" | "fps_1pct_low" | "fps_0_1pct_low"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> SweepSettings {
        SweepSettings {
            scale_percent: 100,
            max_frame_latency: 2,
            present_mode: wgpu::PresentMode::AutoVsync,
            fps_cap: None,
            terrain_batches: false,
        }
    }

    fn report(extra: &str) -> String {
        format!("SPADY_BENCHMARK_V1\nstatus=complete\nfps_average=120\nfps_1pct_low=95.5\nfps_0_1pct_low=80\n{extra}")
    }

    #[test]
    fn variants_are_ordered_and_change_only_one_setting() {
        let d = defaults();
        let list = trials(d);
        assert_eq!(
            list.iter().map(|t| t.label).collect::<Vec<_>>(),
            [
                "defaults",
                "scale85",
                "scale70",
                "latency1",
                "latency3",
                "fifo",
                "mailbox",
                "cap120",
                "face_batches"
            ]
        );
        assert_eq!(list[0].settings, d);
        assert_eq!(list[1].settings.scale_percent, 85);
        assert_eq!(list[2].settings.scale_percent, 70);
        assert_eq!(list[3].settings.max_frame_latency, 1);
        assert_eq!(list[4].settings.max_frame_latency, 3);
        assert_eq!(list[5].settings.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(list[6].settings.present_mode, wgpu::PresentMode::Mailbox);
        assert_eq!(list[7].settings.fps_cap, Some(120));
        for trial in &list[1..] {
            let s = trial.settings;
            let changes = [
                s.scale_percent != d.scale_percent,
                s.max_frame_latency != d.max_frame_latency,
                s.present_mode != d.present_mode,
                s.fps_cap != d.fps_cap,
                s.terrain_batches != d.terrain_batches,
            ];
            assert_eq!(changes.iter().filter(|v| **v).count(), 1);
        }
        assert_eq!(trials(d), list);
        assert_eq!(
            trials(SweepSettings {
                present_mode: wgpu::PresentMode::Fifo,
                ..d
            })
            .len(),
            9
        );
    }

    #[test]
    fn extraction_is_exact_handles_crlf_and_values_with_equals() {
        let mut sweep = SweepReport::new(defaults(), "device=phone\nbuild=abc\n");
        sweep
            .record(0, &report("gpu_name=Adreno=fixture\r\nprofile=release\r\n"))
            .unwrap();
        let text = sweep.render();
        assert!(text.contains("gpu_name=Adreno=fixture\n"));
        assert!(text.contains("|120.000|95.500|80.000|"));
        for bad in [
            report("fps_average=999\n"),
            report("bad key=value\n"),
            report("").replace("fps_average=120", "other_fps_average=120"),
            report("").replace("fps_average=120", "fps_average=NaN"),
            report("").replace("fps_average=120", "fps_average=0"),
            "status=complete\nfps_average=120\n".into(),
        ] {
            let mut sweep = SweepReport::new(defaults(), "");
            sweep.record(0, &bad).unwrap();
            assert!(sweep.render().contains("|invalid:"));
            assert!(!sweep.render().contains("|120.000|"));
        }
    }

    #[test]
    fn gpu_absent_zero_partial_and_unsupported_are_not_fabricated() {
        for (extra, expected) in [
            ("", "|n/a|n/a/n/a|"),
            ("gpu_frame_ms_mean=0\ngpu_frame_ms_p99=0\n", "|n/a|"),
            (
                "gpu_timing_status=unsupported\ngpu_frame_ms_mean=5\n",
                "|unsupported|",
            ),
            (
                "gpu_frame_ms_mean=5\ngpu_frame_ms_p99=9\ngpu_samples=2\nframe_intervals=3\n",
                "|partial:5.000/9.000|",
            ),
            (
                "gpu_frame_ms_mean=5\ngpu_frame_ms_p99=9\ngpu_samples=3\nframe_intervals=3\n",
                "|5.000/9.000|",
            ),
            ("gpu_frame_ms_mean=5\n", "|partial:5.000/n/a|"),
            (
                "gpu_frame_ms_mean=5\ngpu_frame_ms_p99=9\ngpu_timing_status=complete\n",
                "|5.000/9.000|",
            ),
            (
                "gpu_frame_ms_mean=5\ngpu_frame_ms_p99=9\ngpu_timing_status=partial\n",
                "|partial:5.000/9.000|",
            ),
        ] {
            let mut sweep = SweepReport::new(defaults(), "");
            sweep.record(0, &report(extra)).unwrap();
            assert!(sweep.render().contains(expected), "{}", sweep.render());
        }
    }

    #[test]
    fn cpu_zero_is_valid_and_phase_p99_is_never_summed() {
        let mut sweep = SweepReport::new(defaults(), "");
        sweep
            .record(0, &report("cpu_encode_ms_mean=1\ncpu_encode_ms_p99=3\n"))
            .unwrap();
        sweep
            .record(1, &report("cpu_total_ms_mean=0\ncpu_total_ms_p99=0\n"))
            .unwrap();
        let text = sweep.render();
        assert!(text.contains("|n/a|n/a/n/a|complete"));
        assert!(text.contains("|n/a|0.000/0.000|complete"));
        assert!(text.contains("run.1.cpu_encode_ms_p99=3\n"));
    }

    #[test]
    fn invalid_runs_and_stop_keep_scores_separate_and_mark_unattempted() {
        let mut sweep = SweepReport::new(defaults(), "");
        assert_eq!(
            sweep.record(1, &report("")),
            Err("expected_next_trial_index")
        );
        sweep.record(0, &report("")).unwrap();
        sweep
            .record(1, "SPADY_BENCHMARK_V1\nstatus=invalid\nreason=background\n")
            .unwrap();
        sweep.invalidate(2, "surface|lost\nnow").unwrap();
        sweep.stop("cancelled");
        assert_eq!(sweep.completed_count(), 3);
        assert_eq!(sweep.record(3, &report("")), Err("sweep_stopped"));
        let text = sweep.render();
        assert!(text.contains("status=partial\n"));
        assert!(text.contains("invalid:background"));
        assert!(text.contains("invalid:surface?lost?now"));
        assert_eq!(text.matches("|not_run\n").count(), 6);
        assert_eq!(text.matches("|120.000|").count(), 1);
        let mut empty = SweepReport::new(defaults(), "");
        empty.stop("background");
        assert!(empty.render().contains("status=invalid\n"));
    }

    #[test]
    fn metadata_is_complete_deduplicated_and_overrides_are_indexed() {
        let mut sweep = SweepReport::new(
            defaults(),
            "device=phone\nresolution=100x200\nbuild_commit=abc\n",
        );
        for i in 0..9 {
            sweep
                .record(
                    i,
                    &report(&format!(
                        "gpu_name=fixture\nprofile=release\nresolution={}x200\nrender_distance=8\n",
                        if i == 1 { 85 } else { 100 }
                    )),
                )
                .unwrap();
        }
        let text = sweep.render();
        assert!(text.contains("status=complete\n"));
        assert_eq!(text.matches("gpu_name=fixture\n").count(), 1);
        assert!(text.contains("run.2.resolution=85x200\n"));
        for line in [
            "device=phone\n",
            "build_commit=abc\n",
            "profile=release\n",
            "render_distance=8\n",
        ] {
            assert!(text.contains(line));
        }
    }

    #[test]
    fn compact_report_is_stable() {
        let sweep = SweepReport::new(defaults(), "device=fixture\n");
        let text = sweep.render();
        assert_eq!(
            text,
            concat!(
            "SPADY_SWEEP_V1\nstatus=in_progress\nmeasure_s=15\nwarmup_s=2\ninter_trial_pause_s=2\n",
            "pause_note=pause only; not guaranteed phone cooldown\n",
            "order=defaults,scale85,scale70,latency1,latency3,fifo,mailbox,cap120,face_batches\n",
            "metrics=FPS avg/1%/0.1%; GPU and CPU ms mean/p99; n/a=unavailable\n",
            "defaults=unchanged; changes require approval\n",
            "#|config|avg|1%|0.1%|GPU ms|CPU ms|status\n",
            "1|defaults|n/a|n/a|n/a|n/a|n/a|pending\n",
            "2|scale85|n/a|n/a|n/a|n/a|n/a|pending\n",
            "3|scale70|n/a|n/a|n/a|n/a|n/a|pending\n",
            "4|latency1|n/a|n/a|n/a|n/a|n/a|pending\n",
            "5|latency3|n/a|n/a|n/a|n/a|n/a|pending\n",
            "6|fifo|n/a|n/a|n/a|n/a|n/a|pending\n",
            "7|mailbox|n/a|n/a|n/a|n/a|n/a|pending\n",
            "8|cap120|n/a|n/a|n/a|n/a|n/a|pending\n",
            "9|face_batches|n/a|n/a|n/a|n/a|n/a|pending\n",
            "trial.1.settings=scale:100 latency:2 present:AutoVsync cap:None batches:false\n",
            "trial.2.settings=scale:85 latency:2 present:AutoVsync cap:None batches:false\n",
            "trial.3.settings=scale:70 latency:2 present:AutoVsync cap:None batches:false\n",
            "trial.4.settings=scale:100 latency:1 present:AutoVsync cap:None batches:false\n",
            "trial.5.settings=scale:100 latency:3 present:AutoVsync cap:None batches:false\n",
            "trial.6.settings=scale:100 latency:2 present:Fifo cap:None batches:false\n",
            "trial.7.settings=scale:100 latency:2 present:Mailbox cap:None batches:false\n",
            "trial.8.settings=scale:100 latency:2 present:AutoVsync cap:Some(120) batches:false\n",
            "trial.9.settings=scale:100 latency:2 present:AutoVsync cap:None batches:true\n",
            "[shared_metadata]\ndevice=fixture\n",
        )
        );
    }
}
