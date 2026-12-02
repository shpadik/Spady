# CPU frame cost and optimized Android builds

The first phone report was a Galaxy S23 (SM-S911U1), Adreno 740/Vulkan,
2340×1080, render distance 12, Mailbox: 323.618 average FPS, 113.688 1% low,
106.086 0.1% low, median/p95/p99 frame times 2.603/7.296/8.489 ms.
It identified `build_profile=debug`, `build_opt_level=0`, commit `549d484`.
Only one phone run is available. Its ~4,007 submitted world triangles and
~64 KB vertex data per frame suggest optimizing CPU overhead first, but do
not prove a CPU bottleneck: fragment work, the driver and present pacing
still need measuring. Successful presents are not physical display refresh.

## Shipping profile and installation

CI now runs `cargo apk build --release --lib --target aarch64-linux-android`.
The workspace release profile uses opt-level 3, thin LTO, one codegen unit
and stripped debug information. Local `cargo run` remains an ordinary debug
build. The benchmark still stamps the actual Cargo profile/optimization.

Release signing explicitly reuses the committed compatibility/debug key;
optimization and certificate type are independent. CI verifies the signed
APK's SHA-256 certificate against the existing keystore before uploading.
The artifact remains `spady-arm64-v8a-apk`, containing `spady.apk`, and
main's rolling download keeps the same name. This is not production-secret
signing and changes neither app id nor world paths.

## Frame work

Runtime columns share a growing quad index buffer. Upload normalizes the
mesher's two face windings by swapping two vertices, preserving both triangles
(the second may be cyclically rotated). Arbitrary tool geometry retains its
private index buffer and float-vertex fallback. Tests check all six faces
and reject noncanonical geometry without partially modifying it.

Visible columns are tested once and remain front-to-back. The normal packed
path binds its world pipeline and shared index buffer once, not per column.
HUD digits reuse a preallocated string and upload only when the displayed
integer or dimensions change. The running benchmark overlay is rebuilt only
when its phase/countdown changes. This removes owned hot-path formatting
allocations; it makes no claim about wgpu/driver internal allocations.

Existing mesh adoption already has a soft 2 ms / 16-column per-frame budget.
It remains on the rendering thread, which owns the device. Moving uploads to
another thread or shrinking the residency unit is deferred: a complex single
column can still exceed that soft limit. Clean benchmark measurements require
no pending uploads; any new streaming work still invalidates the run.

## Reading CPU phases

`SPADY_BENCHMARK_V1` keeps all existing fields and the same camera/durations,
adding `cpu_phase_schema=1` and mean/p99 milliseconds for:

| Field | Included work |
|---|---|
| `cpu_update_streaming` | App update, streaming poll/collision adoption, camera/uniform and benchmark UI update; excludes mesh upload |
| `cpu_mesh_upload` | `set_column`: packing, bounds, buffer creation and GPU upload scheduling |
| `cpu_encode` | Encoder creation, one visibility/sort pass, world/hand/HUD encoding, encoder finish |
| `cpu_surface_acquire` | Surface acquisition and creation of the target view |
| `cpu_submit_present` | Queue submit and present; may block inside the driver |

One sample represents work since the preceding successful present. The first
boundary is excluded, matching frame/geometry statistics. Zero-work frames
are included, so settled runs correctly report zero upload time. Mean and p99
use all raw phase samples; p99 is nearest-rank, calculated after measurement.
Phase percentiles must not be summed. Event-loop/OS scheduling and benchmark
bookkeeping remain unattributed; the remainder is **not** GPU time. CPU
phase clocks include any descheduling inside the measured section.

## Reproducing headless CPU proof

```
cargo run -p spady --example fpsbench -- --cpu
cargo run --release -p spady --example fpsbench -- --cpu
```

The existing generated hilly world needs no player save or display. At
640×360/radius 12, 60 warmup frames precede 600 fixed panoramic headings.
Every frame measures camera/uniform update, the shipping draw/encode path
and queue submit. The software GPU is waited for **outside** those timers,
preventing unlimited queue growth without including GPU completion/readback
in CPU frame time. Initial mesh upload is reported separately. There is no
surface acquisition or actual present in this fixture; their zero values mean
absent work, not fast phone presentation. No per-frame streaming occurs.

The base comparison uses `feat/fps-benchmark` at `fda8b5b`, with only the same
headless timing method, phase statistics and harness overlaid outside the PR.
Its draw/upload/HUD code is unchanged. Run variants serially on one machine;
do not compare simultaneous runs. Keep generated geometry/counts equal.

These numbers are not phone FPS. Install the optimized APK and repeat the
same phone/map/settings benchmark three times with the phone cool and Spady
foreground. Paste complete reports, checking `release` and opt-level `3`.
Only those new device results can confirm the actual FPS/lows improvement.
Per-section culling, back-face-group skips and draw-call batching are deferred.

### Recorded worker result

Three serial runs per configuration on llvmpipe (LLVM 15.0.6, 256 bits),
Vulkan. The table uses the median of the three per-run statistics, not a
pooled percentile. Geometry matched on every run: mean 147.407 submitted
columns, 55,044.283 triangles, 110,088.567 vertices and 880,708.533 vertex
bytes. This hilly fixture is larger than the phone's flat-ish map.

| Configuration | CPU frame mean ms | CPU frame p99 ms |
|---|---:|---:|
| Base debug, opt 0 | 3.308934 | 4.094839 |
| Head debug, opt 0 | 2.395630 | 3.281471 |
| Base default release, opt 3 | 0.387937 | 0.605434 |
| Head release, opt 3 + thin LTO / 1 codegen unit | 0.260198 | 0.387509 |

The shipping debug → optimized head comparison is 92.1% less measured CPU
work in this fixture; same-debug code changes reduce it 27.6%. Neither is
a prediction of phone FPS or a claim of equivalent physical display refresh.

| Phase, mean / p99 ms | Base debug | Head release |
|---|---:|---:|
| Camera/uniform only (fixture update) | 0.728497 / 0.972286 | 0.036705 / 0.064887 |
| Encode | 2.300068 / 2.791416 | 0.200324 / 0.295598 |
| Submit only (no present) | 0.280369 / 0.371198 | 0.021020 / 0.030707 |
| Per-frame mesh upload | 0 / 0 | 0 / 0 |
| Surface acquire (absent) | 0 / 0 | 0 / 0 |
