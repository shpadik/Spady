//! Spady client, split into a library so the desktop binary and the Android
//! `android_main` entry point share one app loop.
//!
//! # Loading off the main thread
//!
//! Decoding a Bedrock world and meshing it takes 1.5 s for a small world and
//! over 20 s for a large one. Doing that before the event loop starts leaves the
//! app on a blank screen for the whole time, which on Android looks like a hang.
//! So [`spawn_load`] does the work on a background thread and hands the finished
//! [`WorldMesh`] back over a channel, while [`run`] starts the event loop
//! immediately and draws the sky until the mesh arrives.

pub mod hand;
pub mod physics;
pub mod player;
pub mod render;

mod app;
mod logging;

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use spady_world::{load_world, mesh_world, WorldMesh};
use winit::event_loop::EventLoop;

use app::App;
use physics::Collision;

pub use app::{flatten, spawn_point};

/// A world that finished loading: the geometry to draw and the blocks to walk
/// on.
///
/// Both are produced on the loader thread, because building the collision grid
/// walks the same block grids the mesher does; doing it here as well would mean
/// keeping them alive on the main thread.
pub struct LoadedWorld {
    /// Flattenable render geometry.
    pub mesh: WorldMesh,
    /// Solid blocks, for movement.
    pub collision: Collision,
}

/// Installs the logger and panic hook for this process.
///
/// Call this first from every entry point: on Android it is what makes `log`
/// records and panic messages appear in logcat (tag `Spady`), and on the
/// desktop it sends them to stderr.
pub fn init_logging() {
    logging::init();
}

/// Loads and meshes the first world that succeeds, on a background thread.
///
/// Returns immediately. The receiver yields exactly one message: the mesh, or
/// the last error when every candidate failed. Candidates are tried in order and
/// each attempt is logged, so an unreachable path (common on Android, where the
/// external app directory is not always mounted) does not hide a world that is
/// reachable another way.
#[must_use]
pub fn spawn_load<P>(candidates: Vec<P>) -> Receiver<Result<LoadedWorld, String>>
where
    P: AsRef<Path> + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    if let Err(error) = thread::Builder::new()
        .name("world-loader".to_string())
        .spawn(move || {
            // A send error means the app stopped listening, i.e. the window was
            // closed while the world was still loading. Nothing left to do.
            let _ = sender.send(load_candidates(&candidates));
        })
    {
        // Not fatal: the receiver is then dropped with the sender, which the app
        // reports as a loader that ended without sending a mesh.
        log::error!("failed to start the world loader thread: {error}");
    }
    receiver
}

/// Tries every candidate in order and returns the first world that loads.
///
/// # Errors
///
/// Returns the last load error once every candidate has failed.
fn load_candidates<P: AsRef<Path>>(candidates: &[P]) -> Result<LoadedWorld, String> {
    let mut last_error = "no world path candidates were provided".to_string();
    for (attempt, candidate) in candidates.iter().enumerate() {
        let path = candidate.as_ref();
        if attempt > 0 {
            log::info!("Trying fallback world path: {}", path.display());
        }
        match load_and_mesh(path) {
            Ok(mesh) => {
                if attempt > 0 {
                    log::info!(
                        "Using fallback world path {} (candidate {} of {})",
                        path.display(),
                        attempt + 1,
                        candidates.len()
                    );
                }
                return Ok(mesh);
            }
            Err(error) => {
                log::error!("{error}");
                last_error = error;
            }
        }
    }
    Err(last_error)
}

/// Loads and meshes one world.
///
/// The block grids are dropped as soon as the mesh exists, so the memory that
/// survives the load is the vertex data alone.
///
/// # Errors
///
/// Returns a message when the world cannot be read.
fn load_and_mesh(path: &Path) -> Result<LoadedWorld, String> {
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
    // Built from the same grids the mesher just walked, so it has to happen
    // before they are dropped.
    let collision = Collision::from_world(&world);
    // The block grids are only needed to build the mesh and the collision grid;
    // release them before the window opens so memory is dominated by geometry.
    drop(world);
    log::info!(
        "Meshed {} chunks: {} quads, {} triangles in {} ms",
        mesh.chunks.len(),
        mesh.quad_count,
        mesh.triangle_count,
        mesh.mesh_ms
    );
    Ok(LoadedWorld { mesh, collision })
}

/// Runs the app on `event_loop` until the window is closed.
///
/// `world` is polled from the event loop, so the window opens and draws before
/// the mesh exists.
///
/// # Errors
///
/// Returns a message when the event loop cannot be run.
pub fn run(
    world: Receiver<Result<LoadedWorld, String>>,
    hand_directories: Vec<PathBuf>,
    event_loop: EventLoop<()>,
) -> Result<(), String> {
    let mut app = App::new(world, hand_directories);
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

    // Started before the event loop runs so the decode happens while the first
    // frames are already drawing the sky.
    let candidates = android_world_path(&app);
    log::info!("World candidates: {candidates:?}");
    let world = spawn_load(candidates);

    // The hand's three files sit next to the `world` folder, so the activity's
    // own data path is tried before the standard mount: a secondary user or a
    // moved storage volume would not be at the hard-coded path.
    let mut hand_directories = Vec::new();
    if let Some(dir) = app.external_data_path() {
        hand_directories.push(dir);
    }
    hand_directories.extend(hand::HandAssets::default_directories());

    if let Err(error) = run(world, hand_directories, event_loop) {
        log::error!("{error}");
    }
}

/// Every place the Android build looks for a world, in the order to try them.
///
/// Android has no command-line argument and this milestone adds no UI, so the
/// list starts with `SPADY_WORLD` when the launcher sets it, then the app's
/// external data directory (`.../Android/data/com.spady.client/files`) plus
/// `world`, which is where a user can drop files without root. Because that
/// directory is not always mounted or readable, the standard external path and
/// the world folder used on the development device are kept as fallbacks.
/// Duplicates are dropped so no path is tried twice.
#[cfg(target_os = "android")]
fn android_world_path(app: &winit::platform::android::activity::AndroidApp) -> Vec<PathBuf> {
    /// The world folder on the standard external storage mount.
    const EXTERNAL_WORLD: &str = "/storage/emulated/0/Android/data/com.spady.client/files/world";

    fn push_unique(candidates: &mut Vec<PathBuf>, path: PathBuf) {
        if !candidates.contains(&path) {
            candidates.push(path);
        }
    }

    let mut candidates = Vec::new();
    if let Some(path) = std::env::var_os("SPADY_WORLD") {
        log::info!("SPADY_WORLD is set: {}", PathBuf::from(&path).display());
        push_unique(&mut candidates, PathBuf::from(path));
    }
    if let Some(dir) = app.external_data_path() {
        push_unique(&mut candidates, dir.join("world"));
    }
    push_unique(&mut candidates, PathBuf::from(EXTERNAL_WORLD));
    // A world folder can sit one level deeper when the storage holds several;
    // Minecraft itself uses that layout for the same reason.
    push_unique(
        &mut candidates,
        PathBuf::from(EXTERNAL_WORLD).join("PQc8u0qqLE0="),
    );
    candidates
}
