//! Standalone proof until the renderer declares `mod vertex_arena;`.
//! Run: cargo test -p spady --test vertex_arena_harness
//! GPU proof: cargo test -p spady --test vertex_arena_harness -- --ignored --nocapture
#[path = "../src/render/vertex_arena.rs"]
mod vertex_arena;

use spady_world::mesh::PackedMeshVertex;
use vertex_arena::{VertexAllocation, VertexArena};

#[test]
#[ignore = "requires a headless Vulkan/GL adapter; run explicitly"]
fn headless_upload_growth_and_reuse_preserve_bytes_and_handles() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("headless adapter");
    eprintln!("GPU arena proof: {:?}", adapter.get_info());
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("headless device");
    let mut arena = VertexArena::new(&device).unwrap();
    assert_eq!(arena.vertex_capacity_bytes(), 256 * 1024);
    assert_eq!(arena.origin_capacity_slots(), 64);
    assert_eq!(arena.max_vertex_capacity_bytes(), 32 * 1024 * 1024);
    assert_eq!(arena.max_origin_capacity_slots(), 4096);
    let mut live = Vec::new();
    let mut upload = |arena: &mut VertexArena, count: usize, value: u32| {
        // Distinct words at every vertex also catch intra-column reordering.
        let vertices: Vec<_> = (0..count)
            .map(|i| PackedMeshVertex {
                geometry: value.rotate_left(24) ^ i as u32,
                block_id: value ^ 0xfeed_beef ^ (i as u32).rotate_left(13),
            })
            .collect();
        let origin = [value as f32, -16.0, -(value as f32)];
        let allocation = arena.allocate(&device, &queue, &vertices, origin).unwrap();
        assert_eq!(allocation.vertex_count(), count as u32);
        live.push((allocation, vertices, origin));
        allocation
    };
    let first = upload(&mut arena, 32_768, 1);
    upload(&mut arena, 32_769, 2); // grows vertices with first upload pending
    for value in 3..=65 {
        upload(&mut arena, 1, value); // grows origins with pending writes
    }
    drop(upload);
    assert_eq!(arena.origin_capacity_slots(), 128);
    assert!(arena.free(first));
    assert!(!arena.free(first));
    live.remove(0);
    let replacement = vec![
        PackedMeshVertex {
            geometry: 99,
            block_id: 101
        };
        32_768
    ];
    let replacement_origin = [100.0, 0.0, -100.0];
    let replacement_handle = arena
        .allocate(&device, &queue, &replacement, replacement_origin)
        .unwrap();
    assert_eq!(replacement_handle.vertex_start(), first.vertex_start());
    assert_eq!(replacement_handle.origin_slot(), first.origin_slot());
    assert!(!arena.free(first)); // stale token must not free the replacement
    live.push((replacement_handle, replacement, replacement_origin));
    let tail = vec![
        PackedMeshVertex {
            geometry: 77,
            block_id: 88
        };
        70_000
    ];
    let tail_origin = [-123.0, 0.0, 234.0];
    let tail_handle = arena.allocate(&device, &queue, &tail, tail_origin).unwrap();
    live.push((tail_handle, tail, tail_origin));
    assert_eq!(arena.vertex_capacity_bytes(), 2 * 1024 * 1024);
    let vertices = read_buffer(&device, &queue, arena.vertex_buffer());
    let origins = read_buffer(&device, &queue, arena.origin_buffer());
    for (allocation, expected, origin) in &live {
        let offset = allocation.vertex_start() as usize * 8;
        let bytes: &[u8] = bytemuck::cast_slice(expected);
        assert_eq!(&vertices[offset..offset + bytes.len()], bytes);
        let offset = allocation.origin_slot() as usize * 12;
        let bytes: &[u8] = bytemuck::cast_slice(origin);
        assert_eq!(&origins[offset..offset + 12], bytes);
    }
    let handles: Vec<VertexAllocation> = live.iter().map(|entry| entry.0).collect();
    for handle in handles {
        assert!(arena.free(handle));
    }
    eprintln!(
        "Verified live vertex/origin bytes across 2 vertex growths, origin growth, and reuse."
    );
}

fn read_buffer(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u8> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("arena proof readback"),
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, source.size());
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = readback.slice(..).get_mapped_range().unwrap().to_vec();
    readback.unmap();
    bytes
}
