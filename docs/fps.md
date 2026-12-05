# Terrain rendering cost

This change targets steady-state GPU work, not a promised frame rate. Real FPS
must be measured on the same phone, map, render distance, resolution and camera
path, after streaming settles and at comparable device temperature.

## Design

- `ColumnMesher::mesh` now culls vertically adjacent sections. The streaming
  path also supplies four adjacent columns to `mesh_with_neighbors`. Only the
  target column emits triangles. Missing/malformed neighbour layers are air;
  occlusion stays within the same storage layer, preserving existing water and
  waterlogged-block rules. Standalone `mesh_layer`, `mesh_chunk` and the static
  `mesh_world` tool path keep their original isolated geometry.
- **Plan adjustment:** the reader is immutable. Workers read a four-column halo
  before meshing instead of retaining all decoded resident terrain and queuing
  touching-edge rebuilds whenever residency changes. This avoids remesh races,
  churn on eviction, and main-thread meshing. Non-empty columns can therefore
  require **four additional reads/decodes**; this benchmark does **not** measure
  database I/O or startup latency. Halo time is included in streaming's `read`
  timing (including its decode), rather than hidden from telemetry. Empty target
  columns skip halo reads. Failed halo reads log a warning and retain faces.
- Runtime column buffers contain `PackedMeshVertex` (8 bytes), with integer
  local X/Z, signed Y, axis normal, and an untruncated u32 material. One 12-byte
  instance buffer supplies the column origin. CPU `MeshVertex` stays 28 bytes
  for tools and CPU rasterization; non-integer/non-column tool geometry safely
  uses the existing float pipeline. No optional GPU features are needed.
- Frustum-visible columns are drawn front-to-back by view-space centre depth,
  with coordinate tie-breaking. The reused scratch list stores computed depth,
  so the sort does not repeatedly transform bounds or allocate each frame.
  Water retains the existing opaque/depth-writing renderer; this does not add
  alpha blending or claim transparent-surface sorting.

## Reproduce

Head (no world file, window or GPU required):

```sh
cargo test --workspace
cargo run --release -p spady --example fpsbench
# Optional real offscreen wgpu validation (e.g. Mesa llvmpipe):
cargo run --release -p spady --example fpsbench -- --gpu after.rgba
python3 scripts/rgba-to-png.py after.rgba after.png 640 360
```

Base uses the identical scene/harness with only the old API and stride adapted.
Use **separate target directories**: Cargo may incorrectly reuse the example
binary when two same-named workspace packages share one target directory.

```sh
git worktree add --detach ../Spady-fps-base b41129d
python3 scripts/fpsbench-base.py crates/spady/examples/fpsbench.rs \
  > ../Spady-fps-base/crates/spady/examples/fpsbench.rs
(cd ../Spady-fps-base && cargo test --workspace)
(cd ../Spady-fps-base && CARGO_TARGET_DIR=target-fps-base \
  cargo run --release -p spady --example fpsbench -- --gpu before.rgba)
CARGO_TARGET_DIR=../Spady-fps-target-head cargo run --release -p spady \
  --example fpsbench -- --gpu after.rgba
```

The fixture generates 441 radius-12 columns plus neighbour source data, with
seven sections per column, stone/dirt/grass hills and water below Y=44. The
camera and 640x360 viewport are fixed. Five in-memory whole-radius meshing runs
report the median; both versions include identical halo cloning work for fair
comparison. Counts are **submitted** vertices/triangles after column frustum
culling, before GPU back-face/depth rejection, not pixels that reach the screen.
Vertex bytes exclude index buffers and 12 bytes of origin data per resident
column (5,292 bytes here). Optional timings include rendering **and synchronous
readback** after three warmups, mean of ten frames. They are not CPU-only frame
time, device FPS, or a representative mobile GPU benchmark.

## Recorded run

Linux worker, release Rust build, llvmpipe LLVM 15 software Vulkan; base b41129d.

| Metric | Base | Head |
|---|---:|---:|
| Resident / visible columns | 441 / 159 | 441 / 159 |
| Resident triangles | 266,942 | 164,914 |
| Resident vertices | 533,884 | 329,828 |
| Resident vertex bytes | 14,948,752 | 2,638,624 |
| Submitted triangles | 94,386 | 57,832 |
| Submitted vertices | 188,772 | 115,664 |
| Submitted vertex bytes | 5,285,616 | 925,312 |
| Runtime GPU vertex stride | 28 bytes | 8 bytes |
| Median whole-radius CPU mesh time | 210.953 ms | 200.275 ms |
| Offscreen render + readback mean | 14.670 ms | 10.188 ms |

Submitted triangles fall 38.7%, vertex bytes 82.5%. The software render/readback
run is 30.6% shorter, **not** evidence of that FPS uplift on Android. Base/head
RGBA outputs differ at only 24 of 230,400 pixels (coplanar/raster edge ordering);
there is no intended visible terrain change. The HUD is fixed at zero: it is
not a measured FPS counter in this harness.

Tests cover all six solid and sparse borders at negative coordinates,
vertical adjacency, i8 section endpoints, missing/malformed neighbours,
water/solid and layered occlusion, packed coordinate/material/normal extremes,
float fallback preconditions, WGSL validation, and deterministic depth ordering.
