#!/usr/bin/env python3
"""Adapt the generated benchmark to the pre-optimization column mesher API.

Usage: python3 scripts/fpsbench-base.py crates/spady/examples/fpsbench.rs > BASE/crates/spady/examples/fpsbench.rs
Only the two API/layout differences change; scene, halo clone work, camera,
iterations and real Renderer::set_column draw path stay identical.
"""
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).read_text()

def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit(f"Benchmark format changed: expected one {old!r}; update this adapter before comparing.")
    source = source.replace(old, new)

replace_once("use spady_world::mesh::{ColumnMesher, PackedMeshVertex};", "use spady_world::mesh::ColumnMesher;")
replace_once("mesher.mesh_with_neighbors(chunks, &halo)", "{ std::hint::black_box(&halo); mesher.mesh(chunks) }")
replace_once("size_of::<PackedMeshVertex>()", "size_of::<MeshVertex>()")
start = source.index("    // Force every generated runtime vertex")
end = source.index("    if let Some(i)", start)
source = source[:start] + source[end:]
sys.stdout.write(source)
