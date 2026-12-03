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
/// Heuristic warning thresholds, not statistical significance or correction.
pub const AVG_DRIFT_PERCENT: f64 = 5.0;
pub const LOW_DRIFT_PERCENT: f64 = 10.0;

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
    let variants = [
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
    ];
    let controls = [
        "defaults_0",
        "defaults_1",
        "defaults_2",
        "defaults_3",
        "defaults_4",
        "defaults_5",
        "defaults_6",
        "defaults_7",
        "defaults_8",
    ];
    let mut result = Vec::with_capacity(17);
    for (index, variant) in variants.into_iter().enumerate() {
        result.push(Trial {
            label: controls[index],
            settings: defaults,
        });
        result.push(variant);
    }
    result.push(Trial {
        label: controls[8],
        settings: defaults,
    });
    result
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

    /// Compact V2 only: V1 single-test output is untouched. No pooled FPS or
    /// drift-adjusted ranking. The narrow table is followed by named timing
    /// pairs and deduplicated context; detailed CPU/GPU subphases stay in V1.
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
        let mut protocol = String::from(
            "measure_s=15\nwarmup_s=2\ninter_trial_pause_s=2\n\
             pause_note=brief gap only; preceding trial cap/settings retained; no cooldown or clock reset\n\
             reset_protocol=equal surface resource reset before EVERY trial; caller enforced; shared device/world; NOT a fresh process or power reset\n\
             thermal_note=snapshots cannot exclude clock, temperature or scheduling drift\n\
             metrics=table FPS avg/1%/0.1%; timing pairs ms mean/p99; n/a=unavailable\n\
             frame_mean=1000/fps_average; frame p99 is measured, not derived from lows\n\
             cpu_scope=total excludes submit_present; encode_finish is an encode subset; do not add p99s\n\
             gpu_note=pass timestamps exclude queue wait/present/compositor; partial sampling may bias tails\n\
             defaults=unchanged; changes require approval\n"
        );
        let _ = writeln!(
            protocol,
            "order={}",
            self.trials
                .iter()
                .map(|t| t.label)
                .collect::<Vec<_>>()
                .join(",")
        );
        let _ = writeln!(protocol, "drift_rule=abs(100*(after/before-1)); warn when avg>{AVG_DRIFT_PERCENT}% OR 1%low>{LOW_DRIFT_PERCENT}%; heuristic only");
        protocol.push_str("comparison=no pooled FPS; inspect both controls; drift/invalid/missing controls make variant comparisons inconclusive\n");
        // Results and the most important validity warning come first on the
        // phone; method details must not push every score off the first page.
        let mut text = format!("SPADY_SWEEP_V2\nstatus={status}\nmetrics=FPS avg/1%/0.1%; GPU/CPU ms mean/p99\ncontrols_start_end={}\n",self.control_drift(0,16));
        if let Some(reason) = &self.stopped {
            let _ = writeln!(text, "stop_reason={reason}");
        }
        text.push_str("#|config|avg|1%|0.1%|GPU ms|CPU ms|status\n");
        for (index, trial) in self.trials.iter().enumerate() {
            let (avg, low, low01, state) = match self.runs.get(index) {
                Some(run) if run.invalid.is_none() => (
                    number(&run.fields, "fps_average", false),
                    number(&run.fields, "fps_1pct_low", false),
                    number(&run.fields, "fps_0_1pct_low", false),
                    "complete".to_owned(),
                ),
                Some(run) => (
                    "n/a".into(),
                    "n/a".into(),
                    "n/a".into(),
                    format!("invalid:{}", run.invalid.as_deref().unwrap_or("unknown")),
                ),
                None => (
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
                self.runs
                    .get(index)
                    .filter(|r| r.invalid.is_none())
                    .map_or("n/a".into(), |r| gpu_cell(&r.fields)),
                self.runs.get(index).filter(|r| r.invalid.is_none()).map_or(
                    "n/a".into(),
                    |r| pair(&r.fields, "cpu_total_ms_mean", "cpu_total_ms_p99", true)
                ),
                state,
            );
        }
        text.push_str("[protocol]\n");
        text.push_str(&protocol);
        text.push_str("[control_drift]\n");
        let overall_drift = self.control_drift(0, 16);
        let _ = writeln!(text, "start_end={overall_drift}");
        for index in (1..self.trials.len()).step_by(2) {
            let drift = self.control_drift(index - 1, index + 1);
            let eligible = overall_drift.starts_with("stable ")
                && drift.starts_with("stable ")
                && self.runs.get(index).is_some_and(|r| r.invalid.is_none());
            let _ = writeln!(
                text,
                "trial.{}.controls={}->{} {} comparison={}",
                index + 1,
                index,
                index + 2,
                drift,
                if eligible {
                    "eligible_not_a_win"
                } else {
                    "inconclusive"
                }
            );
        }
        text.push_str("[timings_ms_mean/p99]\n");
        for (index, run) in self.runs.iter().enumerate() {
            // Never display measured-looking values from an invalid run.
            if run.invalid.is_some() {
                continue;
            }
            let f = &run.fields;
            let frame_mean = numeric(f, "fps_average", false)
                .map_or("n/a".into(), |fps| format!("{:.3}", 1000.0 / fps));
            let _ = writeln!(
                text,
                "run.{} frame={}/{} encode_finish={} submit_present={} acquire={}",
                index + 1,
                frame_mean,
                number(f, "frame_ms_p99", false),
                pair(
                    f,
                    "cpu_encode_finish_ms_mean",
                    "cpu_encode_finish_ms_p99",
                    true
                ),
                pair(
                    f,
                    "cpu_submit_present_ms_mean",
                    "cpu_submit_present_ms_p99",
                    true
                ),
                pair(
                    f,
                    "cpu_surface_acquire_ms_mean",
                    "cpu_surface_acquire_ms_p99",
                    true
                )
            );
        }
        // Keep the on-screen table narrow; exact requested settings live here,
        // beside per-run actual renderer metadata, including unsupported rows.
        for (index, trial) in self.trials.iter().enumerate() {
            let s = trial.settings;
            if index > 0 && index % 2 == 0 {
                let _ = writeln!(text, "trial.{}.settings=trial.1.settings", index + 1);
                continue;
            }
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
        // Baseline + indexed dictionary overrides avoid repeating long metric
        // names 17 times. This is context only: scores never inherit or pool.
        let mut shared = self.metadata.clone();
        if let Some(first) = self.runs.first() {
            for (key, value) in &first.fields {
                if context_key(key) {
                    shared.insert(key.clone(), value.clone());
                }
            }
        }
        text.push_str("[shared_metadata]\n");
        for (key, value) in &shared {
            if context_key(key) {
                let _ = writeln!(text, "{key}={value}");
            }
        }
        // Retain presence/absence for each key reported by any attempted run.
        // "missing" is not a reused control's counters or thermal reading.
        let keys: std::collections::BTreeSet<_> = self
            .runs
            .iter()
            .flat_map(|r| r.fields.keys())
            .filter(|k| context_key(k))
            .collect();
        let _ = writeln!(
            text,
            "context_keys={}",
            keys.iter()
                .enumerate()
                .map(|(i, key)| format!("{i}:{key}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        text.push_str("context_values=baseline shared_metadata; indexed overrides below; missing=not reported; no score inheritance\n");
        for (index, run) in self.runs.iter().enumerate() {
            if run.invalid.is_some() {
                // Invalid V1 can still carry useful thermal/query context.
                // Do not expand every absent field or inherit valid-run data.
                let present = keys
                    .iter()
                    .enumerate()
                    .filter_map(|(i, key)| run.fields.get(*key).map(|value| format!("{i}:{value}")))
                    .collect::<Vec<_>>()
                    .join("|");
                let _ = writeln!(
                    text,
                    "run.{}.context=invalid_no_inheritance|{present}",
                    index + 1
                );
                continue;
            }
            let overrides: Vec<_> = keys
                .iter()
                .enumerate()
                .filter_map(|(i, key)| {
                    let value = run.fields.get(*key);
                    (value != shared.get(*key))
                        .then(|| format!("{i}:{}", value.map(String::as_str).unwrap_or("missing")))
                })
                .collect();
            if !overrides.is_empty() {
                let _ = writeln!(text, "run.{}.context={}", index + 1, overrides.join("|"));
            }
        }
        text
    }

    fn control_drift(&self, before: usize, after: usize) -> String {
        let control = |index: usize| -> Result<&Run, String> {
            let run = self
                .runs
                .get(index)
                .ok_or_else(|| format!("missing_control:{}", index + 1))?;
            if let Some(reason) = &run.invalid {
                Err(format!("invalid_control:{}:{reason}", index + 1))
            } else {
                Ok(run)
            }
        };
        // Report both sides, not just the first failure.
        match (control(before), control(after)) {
            (Ok(a), Ok(b)) => {
                let delta = |key| {
                    let a = numeric(&a.fields, key, false)?;
                    let b = numeric(&b.fields, key, false)?;
                    let result = (b / a - 1.0) * 100.0;
                    result.is_finite().then_some(result)
                };
                match (delta("fps_average"), delta("fps_1pct_low")) {
                    (Some(avg), Some(low)) => format!(
                        "{} avg_pct={avg:+.3} low1_pct={low:+.3}",
                        if avg.abs() > AVG_DRIFT_PERCENT + 1e-9
                            || low.abs() > LOW_DRIFT_PERCENT + 1e-9
                        {
                            "DRIFT"
                        } else {
                            "stable"
                        }
                    ),
                    _ => "invalid_control_metrics".into(),
                }
            }
            (a, b) => [a.err(), b.err()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" "),
        }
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

/// Keep all device/build/settings/protocol/query/run/thermal context, but not
/// every changing phase counter. Only six named timing pairs are emitted above.
/// This bounds per-run diagnostics for the V1 schema, even when all CPU phases
/// differ. Unknown non-metric context is retained rather than silently dropped.
fn context_key(key: &str) -> bool {
    !matches!(
        key,
        "status" | "reason" | "fps_average" | "fps_1pct_low" | "fps_0_1pct_low"
    ) && !key.starts_with("frame_ms_")
        && !key.starts_with("submitted_")
        && !(key.starts_with("cpu_") && (key.ends_with("_ms_mean") || key.ends_with("_ms_p99")))
        && !(key.starts_with("gpu_") && (key.ends_with("_ms_mean") || key.ends_with("_ms_p99")))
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
                "defaults_0",
                "scale85",
                "defaults_1",
                "scale70",
                "defaults_2",
                "latency1",
                "defaults_3",
                "latency3",
                "defaults_4",
                "fifo",
                "defaults_5",
                "mailbox",
                "defaults_6",
                "cap120",
                "defaults_7",
                "face_batches",
                "defaults_8"
            ]
        );
        assert_eq!(list[0].settings, d);
        assert_eq!(list[1].settings.scale_percent, 85);
        assert_eq!(list[3].settings.scale_percent, 70);
        assert_eq!(list[5].settings.max_frame_latency, 1);
        assert_eq!(list[7].settings.max_frame_latency, 3);
        assert_eq!(list[9].settings.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(list[11].settings.present_mode, wgpu::PresentMode::Mailbox);
        assert_eq!(list[13].settings.fps_cap, Some(120));
        assert_eq!(
            list.iter()
                .map(|t| t.label)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            17
        );
        for index in (0..17).step_by(2) {
            assert_eq!(list[index].settings, d);
        }
        for trial in list.iter().skip(1).step_by(2) {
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
            17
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
        assert!(!text.contains("cpu_encode_ms_p99=3\n"));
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
        assert_eq!(text.matches("|not_run\n").count(), 14);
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
        for i in 0..17 {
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
        let keys = text
            .lines()
            .find(|l| l.starts_with("context_keys="))
            .unwrap();
        let resolution_id = keys
            .trim_start_matches("context_keys=")
            .split(',')
            .find_map(|entry| entry.strip_suffix(":resolution"))
            .unwrap();
        assert!(text.contains(&format!("run.2.context={resolution_id}:85x200\n")));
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
        assert!(text.starts_with("SPADY_SWEEP_V2\nstatus=in_progress\n"));
        assert!(text.contains(
            "#|config|avg|1%|0.1%|GPU ms|CPU ms|status\n1|defaults_0|n/a|n/a|n/a|n/a|n/a|pending\n"
        ));
        assert!(text.contains("17|defaults_8|n/a|n/a|n/a|n/a|n/a|pending\n"));
        assert!(text.contains("start_end=missing_control:1 missing_control:17\n"));
        assert!(text.contains(
            "trial.2.controls=1->3 missing_control:1 missing_control:3 comparison=inconclusive\n"
        ));
        assert!(text.contains("[shared_metadata]\ndevice=fixture\n"));
        assert_eq!(text, sweep.render());
        let mut a = SweepReport::new(defaults(), "device=fixture\nbuild=abc\n");
        let mut b = SweepReport::new(defaults(), "build=abc\ndevice=fixture\n");
        a.record(0, &report("gpu_name=fixture\nprofile=release\n"))
            .unwrap();
        b.record(0, &report("profile=release\ngpu_name=fixture\n"))
            .unwrap();
        assert_eq!(a.render(), b.render());
    }

    #[test]
    fn drift_thresholds_both_directions_and_each_metric_are_explicit() {
        for (avg, low, expected) in [
            (100.0, 100.0, "stable"),
            (105.0, 110.0, "stable"),
            (95.0, 90.0, "stable"),
            (105.01, 100.0, "DRIFT"),
            (94.99, 100.0, "DRIFT"),
            (100.0, 110.01, "DRIFT"),
            (100.0, 89.99, "DRIFT"),
        ] {
            let mut sweep = SweepReport::new(defaults(), "");
            let sample = |avg, low| {
                format!("SPADY_BENCHMARK_V1\nstatus=complete\nfps_average={avg}\nfps_1pct_low={low}\nfps_0_1pct_low=80\n")
            };
            sweep.record(0, &sample(100.0, 100.0)).unwrap();
            sweep.record(1, &sample(999.0, 999.0)).unwrap();
            sweep.record(2, &sample(avg, low)).unwrap();
            assert!(
                sweep.control_drift(0, 2).starts_with(expected),
                "{}",
                sweep.render()
            );
            assert!(sweep.render().contains("comparison=inconclusive"));
            assert!(!sweep.render().contains("eligible_not_a_win"));
        }
    }

    #[test]
    fn missing_invalid_and_global_drift_cannot_be_a_clean_comparison() {
        let mut sweep = SweepReport::new(defaults(), "");
        sweep.invalidate(0, "surface_lost").unwrap();
        sweep.record(1, &report("")).unwrap();
        sweep
            .record(
                2,
                &report("").replace("fps_1pct_low=95.5", "fps_1pct_low=NaN"),
            )
            .unwrap();
        let text = sweep.render();
        assert!(text.contains("invalid_control:1:surface_lost"));
        assert!(text.contains("invalid_control:3:missing_or_invalid_fps"));
        assert!(!text.contains("eligible_not_a_win"));
        let mut sweep = SweepReport::new(defaults(), "");
        for i in 0..17 {
            let sample = if i == 16 {
                report("").replace("fps_average=120", "fps_average=80")
            } else {
                report("")
            };
            sweep.record(i, &sample).unwrap();
        }
        assert!(sweep.render().contains("start_end=DRIFT avg_pct=-33.333"));
        assert!(!sweep.render().contains("eligible_not_a_win"));
        let mut sweep = SweepReport::new(defaults(), "");
        for i in 0..17 {
            sweep.record(i, &report("")).unwrap();
        }
        assert_eq!(
            sweep
                .render()
                .matches("comparison=eligible_not_a_win")
                .count(),
            8
        );
    }

    #[test]
    fn missing_context_is_not_a_reused_query_count_or_thermal_reading() {
        let mut sweep = SweepReport::new(defaults(), "");
        sweep
            .record(
                0,
                &report("gpu_samples=42\nandroid_thermal_status_measure_end=3\n"),
            )
            .unwrap();
        sweep.record(1, &report("")).unwrap();
        sweep.record(2, "SPADY_BENCHMARK_V1\nstatus=invalid\nreason=background\nandroid_thermal_status_measure_end=1\n").unwrap();
        let text = sweep.render();
        assert!(text.contains("context_keys=0:android_thermal_status_measure_end,1:gpu_samples\n"));
        assert!(text.contains("run.2.context=0:missing|1:missing\n"));
        assert!(text.contains("run.3.context=invalid_no_inheritance|0:1\n"));
        assert!(!text.contains("run.3 frame="));
    }

    #[test]
    fn compact_context_retains_device_build_settings_queries_and_run_conditions() {
        let mut sweep = SweepReport::new(
            defaults(),
            concat!(
                "device=phone\nplatform=aarch64-linux-android\nspady_version=0.1.1\n",
                "build_commit=abc\nbuild_profile=release\nbuild_opt_level=3\n",
                "gpu_adapter=Adreno fixture\ngpu_backend=Vulkan\ngpu_device_type=IntegratedGpu\n",
                "gpu_vendor_device=1234:5678\ngpu_driver=fixture\ngpu_driver_info=test\n",
                "resolution_px=2400x1080\nrender_distance_columns=8\n",
                "present_modes_supported=[Fifo, Mailbox]\nthermal_scope=snapshots not clocks\n",
                "gpu_sample_stride=4\ngpu_timestamp_period_ns=1.000000\n",
                "cpu_total_scope=update+upload+encode+acquire+readback\n"
            ),
        );
        for i in 0..17 {
            let mut extra = format!(
                concat!(
                "benchmark_run_index={}\napp_uptime_s_at_start={}\n",
                "android_thermal_status_warmup_start={}\nandroid_thermal_status_measure_end={}\n",
                "gpu_timing_status=partial\ngpu_eligible_intervals={}\n",
                "gpu_samples_requested=450\ngpu_samples=449\ngpu_samples_skipped=1\n",
                "gpu_samples_invalid=0\ngpu_samples_pending=0\nframe_intervals=1800\n",
                "frame_ms_p99=12.5\nmeasured_seconds=15.001\n",
                "gpu_frame_ms_mean=1\ngpu_frame_ms_p99=2\n",
                "cpu_total_ms_mean=3\ncpu_total_ms_p99=4\n",
                "cpu_encode_finish_ms_mean=0.1\ncpu_encode_finish_ms_p99=0.2\n",
                "cpu_submit_present_ms_mean=0.3\ncpu_submit_present_ms_p99=0.4\n",
                "cpu_surface_acquire_ms_mean=0.5\ncpu_surface_acquire_ms_p99=0.6\n",
                "render_scale_percent={}\ninternal_resolution_px={}x1080\n",
                "present_mode_requested=Mailbox\npresent_mode_resolved=Mailbox\n",
                "max_frame_latency_requested=2\nfps_cap=None\nterrain_face_batches=false\n"
            ),
                i + 1,
                20 + i * 19,
                i % 4,
                (i + 1) % 4,
                1800 + i,
                if i == 1 { 85 } else { 100 },
                if i == 1 { 2040 } else { 2400 }
            );
            // Every CPU subphase changes; none may explode the compact report.
            for phase in crate::benchmark::CPU_PHASE_NAMES {
                if !["encode_finish", "submit_present", "surface_acquire"].contains(&phase) {
                    extra.push_str(&format!(
                        "cpu_{phase}_ms_mean={i}\ncpu_{phase}_ms_p99={i}\n"
                    ));
                }
            }
            sweep.record(i, &report(&extra)).unwrap();
        }
        let text = sweep.render();
        assert!(text.len() < 12_000, "{} bytes\n{text}", text.len());
        assert!(text.contains("run.1 frame=8.333/12.500 encode_finish=0.100/0.200 submit_present=0.300/0.400 acquire=0.500/0.600\n"));
        assert!(text.contains("|partial:1.000/2.000|3.000/4.000|complete\n"));
        for key in [
            "device",
            "platform",
            "build_commit",
            "build_profile",
            "build_opt_level",
            "gpu_adapter",
            "gpu_driver_info",
            "resolution_px",
            "render_distance_columns",
            "present_modes_supported",
            "thermal_scope",
            "gpu_sample_stride",
            "gpu_timestamp_period_ns",
            "benchmark_run_index",
            "app_uptime_s_at_start",
            "android_thermal_status_warmup_start",
            "android_thermal_status_measure_end",
            "gpu_samples_requested",
            "gpu_samples",
            "gpu_samples_skipped",
            "gpu_samples_pending",
            "gpu_samples_invalid",
            "gpu_eligible_intervals",
            "frame_intervals",
            "render_scale_percent",
            "internal_resolution_px",
            "present_mode_requested",
            "present_mode_resolved",
            "max_frame_latency_requested",
            "fps_cap",
            "terrain_face_batches",
        ] {
            assert!(text.contains(key), "{key}");
        }
        assert!(!text.contains("cpu_encode_world_ms"));
        assert!(!text.contains("cpu_encode_ms"));
        assert!(text.contains("NOT a fresh process"));
        assert!(text.contains("snapshots cannot exclude clock"));
        println!("17-trial compact fixture: {} bytes", text.len());
    }
}
