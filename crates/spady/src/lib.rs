//! Spady client, split into a library so the desktop binary and the Android
//! `android_main` entry point share one app loop.
//!
//! Loading is separate from running ([`prepare`] then [`run`]) because the
//! desktop binary reports a world load failure without ever creating an event
//! loop, and because Android has to build its event loop from the
//! [`AndroidApp`] the platform hands to `android_main`.

pub mod render;

mod app;

use std::path::Path;

use spady_world::{load_world, mesh_world, MeshVertex};
use winit::event_loop::EventLoop;

use app::App;

/// World geometry ready for upload.
pub struct Scene {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

impl Scene {
    /// Vertices in the scene.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Indices in the scene.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }
}

/// Loads, meshes, and flattens the world at `path` into upload-ready geometry.
///
/// # Errors
///
/// Returns a message naming the path when the world cannot be loaded. The
/// database is only ever opened read-only.
pub fn prepare(path: &Path) -> Result<Scene, String> {
    let world =
        load_world(path).map_err(|error| format!("failed to load {}: {error}", path.display()))?;
    println!(
        "Loaded {} subchunks ({} blocks, {} of {} layers) from {}",
        world.stats.subchunk_count,
        world.stats.decoded_blocks,
        world.stats.layers_parsed,
        world.stats.layers_total,
        path.display()
    );

    let mesh = mesh_world(&world);
    // The block grids are only needed to build the mesh; release them before the
    // window opens so memory is dominated by the vertex data.
    drop(world);
    println!(
        "Meshed {} chunks: {} quads, {} triangles in {} ms",
        mesh.chunks.len(),
        mesh.quad_count,
        mesh.triangle_count,
        mesh.mesh_ms
    );

    let (vertices, indices) = app::flatten(&mesh);
    drop(mesh);
    println!(
        "Uploading {} vertices and {} indices",
        vertices.len(),
        indices.len()
    );
    Ok(Scene { vertices, indices })
}

/// Runs the app on `event_loop` until the window is closed.
///
/// # Errors
///
/// Returns a message when the event loop cannot be run.
pub fn run(scene: Scene, event_loop: EventLoop<()>) -> Result<(), String> {
    let mut app = App::new(scene.vertices, scene.indices);
    event_loop
        .run_app(&mut app)
        .map_err(|error| format!("event loop failed: {error}"))
}

/// Android entry point, called by the `android-activity` glue that winit
/// re-exports. It is the only entry point on that target: there is no `argv`.
///
/// # Safety
///
/// This is called by the platform on the main thread with the activity handle.
#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    let event_loop = match EventLoop::builder().with_android_app(app.clone()).build() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            eprintln!("failed to create the event loop: {error}");
            return;
        }
    };

    let path = android_world_path(&app);
    println!("Loading world from {}", path.display());
    match prepare(&path) {
        Ok(scene) => {
            if let Err(error) = run(scene, event_loop) {
                eprintln!("{error}");
            }
        }
        Err(error) => eprintln!("{error}"),
    }
}

/// Where the Android build looks for a world.
///
/// Android has no command-line argument and this milestone adds no UI, so the
/// path comes from `SPADY_WORLD` when the launcher sets it, and otherwise from
/// `<internal data dir>/world`, where the app can write without storage
/// permissions.
#[cfg(target_os = "android")]
fn android_world_path(app: &winit::platform::android::activity::AndroidApp) -> std::path::PathBuf {
    use std::path::PathBuf;

    if let Some(path) = std::env::var_os("SPADY_WORLD") {
        return PathBuf::from(path);
    }
    app.internal_data_path()
        .map(|dir| dir.join("world"))
        .unwrap_or_else(|| PathBuf::from("/data/local/tmp/world"))
}
