//! Spady client, split into a library so the desktop binary and the Android
//! `android_main` entry point share one app loop.
//!
//! Loading is separate from running ([`prepare`] then [`run`]) because the
//! desktop binary reports a world load failure without ever creating an event
//! loop, and because Android has to build its event loop from the
//! [`AndroidApp`] the platform hands to `android_main`.

pub mod render;

mod app;
mod logging;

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
    /// A scene with no geometry, used when the world cannot be loaded.
    ///
    /// The renderer draws an empty index range, so the app still opens and
    /// shows the clear colour instead of failing to start.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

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

/// Installs the logger and panic hook for this process.
///
/// Call this first from every entry point: on Android it is what makes `log`
/// records and panic messages appear in logcat (tag `Spady`), and on the
/// desktop it sends them to stderr.
pub fn init_logging() {
    logging::init();
}

/// Loads, meshes, and flattens the world at `path` into upload-ready geometry.
///
/// A world that cannot be read is logged rather than returned as an error, and
/// the result is [`Scene::empty`]. Android has no way to show the user a load
/// failure yet, and a missing world directory is the normal case there, so the
/// app must still reach its render loop instead of exiting at startup. The
/// database is only ever opened read-only.
#[must_use]
pub fn prepare(path: &Path) -> Scene {
    match load_scene(path) {
        Ok(scene) => scene,
        Err(error) => {
            log::error!("{error}");
            log::warn!("continuing with an empty scene; nothing will be drawn");
            Scene::empty()
        }
    }
}

/// The part of [`prepare`] that can fail.
fn load_scene(path: &Path) -> Result<Scene, String> {
    log::info!("Looking for world at: {:?}", path);
    let world =
        load_world(path).map_err(|error| format!("failed to load {}: {error}", path.display()))?;
    log::info!(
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
    log::info!(
        "Meshed {} chunks: {} quads, {} triangles in {} ms",
        mesh.chunks.len(),
        mesh.quad_count,
        mesh.triangle_count,
        mesh.mesh_ms
    );

    let (vertices, indices) = app::flatten(&mesh);
    drop(mesh);
    log::info!(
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

    // First, so that everything below (including a panic in this function) is
    // readable from logcat.
    init_logging();
    log::info!("android_main: starting Spady");

    // The `AndroidApp` is not global state, so the event loop has to be told
    // which activity it belongs to before it is built.
    let event_loop = match EventLoop::builder().with_android_app(app.clone()).build() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            log::error!("failed to create the event loop: {error}");
            return;
        }
    };

    let path = android_world_path(&app);
    log::info!("Loading world from {}", path.display());
    let scene = prepare(&path);
    log::info!(
        "Prepared {} vertices and {} indices",
        scene.vertex_count(),
        scene.index_count()
    );

    if let Err(error) = run(scene, event_loop) {
        log::error!("{error}");
    }
}

/// Where the Android build looks for a world.
///
/// Android has no command-line argument and this milestone adds no UI, so the
/// path comes from `SPADY_WORLD` when the launcher sets it, and otherwise from
/// the app's external data directory (`.../Android/data/com.spady.client/files`)
/// plus `world`, which is where a user can drop files without root. Falls back
/// to the standard external app path when the platform does not provide one.
#[cfg(target_os = "android")]
fn android_world_path(app: &winit::platform::android::activity::AndroidApp) -> std::path::PathBuf {
    use std::path::PathBuf;

    if let Some(path) = std::env::var_os("SPADY_WORLD") {
        return PathBuf::from(path);
    }
    app.external_data_path()
        .map(|dir| dir.join("world"))
        .unwrap_or_else(|| {
            PathBuf::from("/storage/emulated/0/Android/data/com.spady.client/files/world")
        })
}
