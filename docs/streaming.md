# Fast column streaming

Gameplay opens one read-only `WorldReader`, reads `~local_player.Pos` (LE NBT),
then falls back to `level.dat`'s spawn, then `(0, 80, 0)`. There is **no chunk/key
scan at startup**. The saved position selects the first column; once it arrives,
its collision grid supplies a nearby standing spot. This replaces the old
whole-world centre-of-mass spawn. Empty spawn columns preserve the saved position.

## Runtime

- A circular render radius defaults to 12 columns (441 column locations).
  `SPADY_RENDER_DISTANCE=1..64` overrides it, clamped to that range. Camera FAR
  includes three columns of slack for border extent and unloading hysteresis.
- `available_parallelism() - 1`, at least one, named workers share the database.
  Demand is rebuilt/sorted whenever the player changes column. Workers pop nearest
  first, decode/mesh/build collision off-thread, and reuse greedy-mesher scratch.
- Results are bounded to twice the worker count. Blocking sends use no CPU while
  Android is suspended; shutdown disconnects the channel before joining workers.
  Running obsolete reads may finish, but their out-of-range results are discarded.
- Each column merges the existing independent subchunk-layer meshes directly into
  one vertex/index pair. Existing boundary faces and material mapping are retained.
  Air-only grids skip greedy meshing. Palette-name mapping is done per palette
  slot rather than per block. No external mesher/source code was copied.
- The event loop starts at most 16 column uploads and spends a soft 2 ms per frame
  on adoption. Each column has disposable GPU buffers and a frustum-tested AABB
  (wgpu's zero-to-one near plane). Hand/shader/HUD behaviour is unchanged.
- Beyond radius + 2 columns, GPU and collision storage are released. Known-empty
  columns have resident markers but no GPU allocation; their markers are evicted
  with the same bounded policy. Corrupt columns are logged and *not* marked air;
  failed requests are remembered until they leave the hysteresis region.
- Physics freezes gravity/velocity if any column beneath the player's footprint
  is unknown. Unknown neighbouring blocks are collision barriers, preventing a
  loaded body from walking across the frontier. Known air resumes normal physics.
- `load_world` remains available as a single-pass tool API; `spawn_full_load`,
  `flatten` and static renderer uploads keep the screenshot example working.
  `WorldStats.decode_ms` is now zero; `palette_ms` covers the combined pass.

## Measurements

Two-core, approximately 1 GiB sandbox; release builds, three runs, medians below.
Synthetic worlds from the existing `/home/user/bench/src/bin/gen.rs` contain real
LevelDB/subchunk-v9 palettes, terrain, water, and unmapped blocks. w32 has 1,024
columns / 9,050 subchunks; w64 has 4,096 columns / 36,103 subchunks. Radius 12
around the origin contains 441 populated columns with identical geometry in both.
The filesystem/page cache was **not** forcibly evicted between runs.

| Workload | w32 | w64 |
| --- | ---: | ---: |
| Original three-pass `load_world` + `mesh_world`, before any terrain is ready | 1,067.5 ms | killed by SIGKILL under sandbox memory pressure |
| New single-pass full-world tool load + mesh | 821.7 ms | not run (full-world memory pressure) |
| New worker pipeline: first CPU-ready column, including DB open | 4.16 ms | 10.75 ms |
| New worker pipeline: all radius-12 columns CPU-ready (441), including collision/handoff | 558.6 ms | 622.7 ms |
| Worker pipeline wall time / resident column | 1,267 us | 1,412 us |
| Worker throughput | 789.7 columns/s | 708.4 columns/s |
| World-only cached-prefix read + decode + mesh mean | 1,211 us | 1,256 us |
| World-only cached-prefix read + decode + mesh p95 | 1,330 us | 1,405 us |
| World-only batched point gets + decode + mesh mean | 1,282 us | 1,393 us |

The median individual worker phase means (read / decode / mesh) were
140 / 148 / 912 us on w32 and 181 / 156 / 943 us on w64. Median individual p95s
were 180 / 179 / 1,006 us and 266 / 217 / 1,075 us respectively. Phase timings
exclude collision construction; worker wall throughput includes it. The original
whole-world mesher uses two CPUs; the streamer deliberately reserves one CPU for
the event loop, so the wall-time-per-column rows are **not** an equal-thread
microbenchmark. The main win is bounded startup latency/residency, not a claim
that total work or every per-column measurement is smaller.

A cached eight-byte X/Z prefix won over a cached batch of all 256 signed subchunk
point gets by about 6% (w32) and 10% (w64), so gameplay uses prefix seeks. Both
filter exact ten-byte overworld `0x2f` keys. Enabling the existing bounded database
block cache was essential: its default bypass policy cost approximately 1–4 ms
of additional table traversal per column on these fixtures. Checksums stay enabled.

**CPU-ready is not visible-on-screen latency.** These headless runs exclude GPU
creation/uploads, display latency and frame pacing. Real gameplay logs first
frustum-visible terrain submission/presentation, full-radius *adoption*, throughput,
and read/decode/mesh mean/p95 to `log::info!` (Android tag `Spady`). No physical GPU,
Android device, or actual first-visible latency was measured here. Database open,
WAL replay and table metadata still scale with storage layout; “fastest ever” or
size-independent latency cannot honestly be guaranteed.

### Reproduction

Original baseline was collected with `/home/user/bench/target/release/bench w32`
built before these edits. Larger fixture generation:

```text
/home/user/bench/target/release/gen /home/user/bench/w64 64
```

Reusable benchmarks included in this change:

```sh
# Radius-12 single-worker CPU microbenchmark, three runs per command:
cargo run --release -p spady-world --example columns -- WORLD prefix
cargo run --release -p spady-world --example columns -- WORLD points
cargo run --release -p spady-world --example columns -- WORLD full
# Criterion also includes column/prefix_read_decode_mesh and point_gets_decode_mesh:
SPADY_WORLD=WORLD cargo bench -p spady-world
# Actual worker pool, collision, handoff, teleport eviction and blocked-send shutdown:
cargo run --release -p spady --example streambench -- WORLD
```

For sandbox-only client checks the workspace wgpu line was temporarily changed to
`wgpu = { version = "30.0", default-features = false, features = ["wgsl"] }`.
Cargo.toml/Cargo.lock are restored in the commit. Client test debug symbols were
disabled to fit memory. The headless optimized worker benchmark additionally used
`--config 'profile.release.package.x11rb-protocol.opt-level=0'` because optimizing
that unused desktop protocol dependency exceeded the per-call build limit; world,
mesh, collision and streaming code remained release-optimized. No permanent
build/dependency configuration changes are required or included.

## Verification and limits

Unit coverage includes nearest-first ordering, hysteresis, collision insert /
replace / remove, frozen footprint physics, the unloaded-terrain barrier, LE player
and level.dat parsing/truncation, single-pass load/column/point-get equivalence,
column-vs-subchunk exact geometry equivalence, and frustum clip planes. Existing
movement/spawn/hand-depth/shader tests also pass. The headless worker example
exercises real DB workers, a far teleport, eviction, empty-column reads, and
shutdown with a full result channel.

The 2 ms upload budget is **soft**: one unusually complex column or driver stall
can exceed it. No incremental sub-column GPU upload or arena allocator is included.
No renderer/device performance or visual screenshots were verified. Streaming does
not add neighbour-border occlusion, new block mappings, textures, editing, network
play, automatic retries of corrupt columns, or live refresh of an already-open DB.
