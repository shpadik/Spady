# In-game FPS test

Open the pause menu (the menu button, the rightmost of the four at the top of the screen, or **Esc**)
and tap **FPS Test** once the spawn column is ready (desktop: click, or press
**B** in game); **Settings Sweep** is next to it. Keep Spady foreground and leave the phone alone.
The panel shows preparation, warmup and measurement. Tap the running panel
to cancel. The final report is paginated: **PREV / NEXT**, **COPY**, **DONE**.
Controls are 44 logical pixels high and text follows winit's display density.

The Android result is automatically copied to the system clipboard when the
run ends; COPY retries the entire report, not just the visible page. Paste it
into chat. Keep the `SPADY_BENCHMARK_V1` header and all following lines intact.
Every result is also logged, one line per record, between
`SPADY_BENCHMARK_BEGIN` and `SPADY_BENCHMARK_END` under tag `Spady`:

```sh
adb logcat -s Spady:I
```

If Android's clipboard call fails, the screen says **Copy failed; logcat**.
Desktop clipboard integration is intentionally not added: **Copy failed; log**
means the identical text is available in stderr. No world path, clipboard
history, serial number or Android ID is collected. There are no clipboard
reads, uploads or world writes.

## Protocol: spawn-panorama-v1

1. Freeze movement, swing/bob and look input; remember the current camera.
   Use the original ground-snapped spawn eye from this world session, not the
   player's current position or heading. The report records this anchor.
2. Stream the exact configured circular column radius at that anchor. Remove
   movement's hysteresis ring and reject obsolete outer-column results, so
   exploring first cannot inflate the test's residency. Wait until all desired
   columns (including known air) have been adopted and all worker work/results
   are drained, then require **two uninterrupted seconds** of quiet.
3. **Five-second warmup**, turning 360 degrees at the anchor, pitch -10 degrees.
4. Reset yaw to zero. Measure a **thirty-second 360-degree panorama**, same
   anchor and pitch. It does not cross chunk boundaries or load new terrain.
5. Restore the previous camera and normal streaming radius policy. Physics
   remains paused while reading the result. Dismissing it releases samples.

Streaming failure/180-second timeout, new work during warmup/measurement,
focus loss, occlusion, suspension, resize/density change, skipped surface
present or cancellation produce `status=invalid` and **no FPS score**. Retry;
partial results are never passed off as a clean run.

## What the numbers mean

Timestamps are taken immediately after successful wgpu queue presents with
`Instant`. The first measured present is the starting boundary. Every subsequent
raw interval counts, including stalls; the final whole interval may slightly
exceed thirty seconds, and actual duration and interval count are recorded.
Warmup, report layout/copying and statistics computation are outside measurement.
No frame-time cap, outlier trimming, smoothed HUD values or per-frame reciprocal
averaging is used.

- **Average FPS:** interval count / summed interval seconds.
- **1% / 0.1% low FPS:** 1000 / average milliseconds of the slowest
  `ceil(N * 0.01)` / `ceil(N * 0.001)` intervals.
- **Median frame ms:** middle value, or mean of the middle pair.
- **p95 / p99 frame ms:** nearest-rank percentile of ascending raw intervals.
- **Submitted workload:** per-interval mean/min/max of nonempty world columns,
  indexed triangles, buffer vertices and vertex-buffer bytes sent to the world
  pass. Counts precede GPU back-face/depth rejection; exclude hand/HUD, index
  bytes and per-column origin bytes. Hand and HUD rendering time is included.
- **Context:** device manufacturer/model on Android (no identifier), adapter,
  backend, driver, resolution, render distance, requested and resolved present
  modes, supported modes, requested frame latency, resident geometry, anchor,
  package version, build commit, target, profile and optimization level.

`present_mode_resolved` follows wgpu's documented supported-mode fallback:
AutoNoVsync prefers Immediate, then Mailbox, then Fifo. Neither it nor queue
present timestamps establish physical display FPS or GPU-only time. Android
compositor behaviour, OS load and thermal throttling still affect the result.
The current APK CI uses an unoptimized dev profile; compare like builds and
keep the profile/optimization fields when sharing.

Build stamping prefers the checkout's full HEAD (CI may build a PR merge commit),
with `+dirty` on a modified checkout. Source archives without git metadata use
`GITHUB_SHA` if supplied, otherwise explicitly report `unknown-source-archive`.
Reports with unknown/dirty source identity are unsuitable as release baselines.
The report format and camera protocol are versioned independently: change their
version when changing comparison semantics.

## Reproduce validation without a personal world

```sh
cargo test --workspace
cargo check --workspace --all-targets
cargo check -p spady --lib --target aarch64-linux-android
cargo run -p spady --example benchmark_demo
```

`benchmark_demo` creates a small generated hilly Bedrock database under a unique
temporary path and runs the **shipping application**, UI controls, streaming and
present timing. Close the window to remove that fixture. An interrupted demo can
leave its own temporary folder behind. It never opens or modifies a real world.

The native Linux/Xvfb + llvmpipe smoke test exercises click -> settlement ->
warmup -> full measurement -> paginated result -> copy fallback -> dismiss ->
cancel. Before/after screenshots use identical generated terrain and camera.
These are software-rendered UI proof, **not phone performance evidence**.
Android cross-target checking verifies code/types, not clipboard behaviour or
touch readability on a physical phone; those still need an APK/device test.

For a useful baseline, cool the phone, use the **same map, saved spawn, device,
resolution, render distance and build profile**, and run three times. Send all
three reports rather than only the highest score. Future renderer changes may
alter geometry counts; compare those alongside frame statistics. This PR adds
measurement, not the next terrain/draw-call optimization.
