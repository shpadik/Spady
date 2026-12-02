//! Sparse pass-boundary GPU timestamps with bounded, asynchronous readback.
//!
//! Never wait for a query on the render thread. Eight independent staging
//! buffers are reused only after map completion; a full ring drops a sample,
//! not a frame. Sampling every fourth interval reduces diagnostic overhead.
//! Pool creation and sample capacity reservation happen before measurement.
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use crate::benchmark::phase_mean_p99;

const SLOTS: usize = 8;
const QUERIES: u32 = 8;
const BYTES: u64 = QUERIES as u64 * 8;
const STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const SAMPLE_EVERY: u64 = 4;

struct Slot {
    readback: wgpu::Buffer,
    // 0 free, 1 mapping, 2 readable, 3 map failed. Callbacks do no work.
    state: Arc<AtomicU8>,
    generation: u64,
    scaled: bool,
}

pub(super) struct GpuTiming {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<Slot>,
    active: Option<usize>,
    period_ns: f64,
    generation: u64,
    enabled: bool,
    skip_boundary: bool,
    eligible: u64,
    requested: u64,
    skipped: u64,
    invalid: u64,
    samples: Vec<[f64; 5]>,
}

impl GpuTiming {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("benchmark pass timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: SLOTS as u32 * QUERIES,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp resolve ring"),
                size: SLOTS as u64 * STRIDE,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            slots: (0..SLOTS)
                .map(|_| Slot {
                    readback: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("timestamp readback slot"),
                        size: BYTES,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    state: Arc::new(AtomicU8::new(0)),
                    generation: 0,
                    scaled: false,
                })
                .collect(),
            active: None,
            period_ns: f64::from(queue.get_timestamp_period()),
            generation: 0,
            enabled: false,
            skip_boundary: false,
            eligible: 0,
            requested: 0,
            skipped: 0,
            invalid: 0,
            samples: Vec::with_capacity(60_000),
        }
    }

    pub fn start(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.enabled = true;
        self.skip_boundary = true;
        self.eligible = 0;
        self.requested = 0;
        self.skipped = 0;
        self.invalid = 0;
        self.samples.clear();
    }

    pub fn stop(&mut self) {
        self.enabled = false;
    }

    pub fn begin_frame(&mut self, scaled: bool) {
        self.active = None;
        if !self.enabled {
            return;
        }
        if self.skip_boundary {
            self.skip_boundary = false;
            return;
        }
        self.eligible += 1;
        if !(self.eligible - 1).is_multiple_of(SAMPLE_EVERY) {
            return;
        }
        self.requested += 1;
        let Some(index) = self
            .slots
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == 0)
        else {
            self.skipped += 1;
            return;
        };
        let slot = &mut self.slots[index];
        slot.generation = self.generation;
        slot.scaled = scaled;
        slot.state.store(1, Ordering::Release);
        self.active = Some(index);
    }

    /// Pass descriptors only need TIMESTAMP_QUERY, not inside-pass writes.
    pub fn writes(&self, pass: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let first = self.active? as u32 * QUERIES + pass * 2;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(first),
            end_of_pass_write_index: Some(first + 1),
        })
    }

    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(index) = self.active else {
            return;
        };
        let first = index as u32 * QUERIES;
        let offset = index as u64 * STRIDE;
        let count = if self.slots[index].scaled { 8 } else { 6 };
        encoder.resolve_query_set(&self.queries, first..first + count, &self.resolve, offset);
        encoder.copy_buffer_to_buffer(&self.resolve, offset, &self.slots[index].readback, 0, BYTES);
    }

    pub fn submitted(&mut self) {
        let Some(index) = self.active.take() else {
            return;
        };
        let slot = &self.slots[index];
        let state = slot.state.clone();
        slot.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                state.store(if result.is_ok() { 2 } else { 3 }, Ordering::Release);
            });
    }

    pub fn poll(&mut self, device: &wgpu::Device) {
        if self
            .slots
            .iter()
            .any(|s| s.state.load(Ordering::Acquire) == 1)
        {
            // Poll only: no wait_indefinitely, wait_for_submission or recv.
            let _ = device.poll(wgpu::PollType::Poll);
        }
        for slot in &self.slots {
            let state = slot.state.load(Ordering::Acquire);
            if state < 2 {
                continue;
            }
            if slot.generation == self.generation {
                let sample = (state == 2).then(|| slot.readback.slice(..).get_mapped_range());
                if let Some(Ok(bytes)) = sample {
                    let ticks = std::array::from_fn(|i| {
                        u64::from_ne_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
                    });
                    if let Some(values) = decode(ticks, self.period_ns, slot.scaled) {
                        if self.samples.len() < self.samples.capacity() {
                            self.samples.push(values);
                        } else {
                            self.invalid += 1;
                        }
                    } else {
                        self.invalid += 1;
                    }
                } else {
                    self.invalid += 1;
                }
            }
            // Also retire old-run slots, but never mix their samples.
            slot.readback.unmap();
            slot.state.store(0, Ordering::Release);
        }
    }

    pub fn pending(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.generation == self.generation && s.state.load(Ordering::Acquire) != 0)
            .count()
    }

    pub fn report(&self) -> String {
        let status = if self.samples.is_empty() {
            "no_samples"
        } else if self.samples.len() as u64 == self.requested {
            "complete"
        } else {
            "partial"
        };
        let mut text = format!("gpu_timing_status={status}\ngpu_timestamp_period_ns={:.6}\ngpu_sample_stride={SAMPLE_EVERY}\ngpu_eligible_intervals={}\ngpu_samples_requested={}\ngpu_samples={}\ngpu_samples_skipped={}\ngpu_samples_invalid={}\ngpu_samples_pending={}\n",
            self.period_ns,self.eligible,self.requested,self.samples.len(),self.skipped,self.invalid,self.pending());
        if !self.samples.is_empty() {
            for (i, name) in ["frame", "world", "arm", "hud", "upscale"]
                .iter()
                .enumerate()
            {
                let values: Vec<_> = self.samples.iter().map(|v| v[i]).collect();
                let (mean, p99) = phase_mean_p99(&values);
                text.push_str(&format!(
                    "gpu_{name}_ms_mean={mean:.6}\ngpu_{name}_ms_p99={p99:.6}\n"
                ));
            }
        }
        text.push_str("gpu_scope=pass-boundary timestamps; frame=world begin..HUD or upscale end; excludes queue wait/present/compositor\n\
            gpu_readback=8-slot async ring; one in four intervals; full ring skips samples, never waits\n\
            gpu_caveat=diagnostics have overhead; partial/dropped samples may bias tails; no GPU utilization or clock inference\n");
        text
    }
}

fn decode(t: [u64; 8], period: f64, scaled: bool) -> Option<[f64; 5]> {
    if !period.is_finite() || period <= 0.0 {
        return None;
    }
    // Different passes' pipeline stages may overlap; only each measured
    // interval must be ordered. Do not reject valid cross-pass overlap.
    let last = if scaled { 7 } else { 5 };
    let upscale = if scaled { t[5].checked_sub(t[4])? } else { 0 };
    let hud = if scaled {
        t[7].checked_sub(t[6])?
    } else {
        t[5].checked_sub(t[4])?
    };
    Some(
        [
            t[last].checked_sub(t[0])?,
            t[1].checked_sub(t[0])?,
            t[3].checked_sub(t[2])?,
            hud,
            upscale,
        ]
        .map(|v| v as f64 * period / 1_000_000.0),
    )
}

pub(super) fn unavailable() -> String {
    "gpu_timing_status=unsupported\ngpu_reason=adapter lacks TIMESTAMP_QUERY; no GPU milliseconds fabricated\n".into()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_ticks_use_period_and_frame_contains_interpass_gaps() {
        assert_eq!(
            decode([10, 20, 25, 35, 40, 60, 70, 80], 100_000.0, false),
            Some([5.0, 1.0, 1.0, 2.0, 0.0])
        );
        assert_eq!(
            decode([10, 20, 25, 35, 40, 60, 70, 80], 100_000.0, true),
            Some([7.0, 1.0, 1.0, 1.0, 2.0])
        );
        assert_eq!(decode([1; 8], 1.0, false), Some([0.0; 5]));
        assert!(decode([10, 9, 20, 30, 40, 50, 60, 70], 1.0, false).is_none());
        assert!(decode([1; 8], f64::NAN, false).is_none());
        assert!(decode([1; 8], 0.0, false).is_none());
    }
    #[test]
    fn unsupported_does_not_emit_a_fake_zero_gpu_score() {
        let report = unavailable();
        assert!(report.contains("unsupported"));
        assert!(!report.contains("gpu_frame_ms"));
    }
}
