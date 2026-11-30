//! Spady client binary: loads a Bedrock world, meshes it, and renders it in a
//! window.
//!
//! Usage: `cargo run --release -p spady -- /path/to/world`

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use winit::event_loop::EventLoop;

fn main() -> ExitCode {
    spady::init_logging();

    let Some(path) = env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: spady <world-path>");
        return ExitCode::from(2);
    };

    // The world is decoded and meshed on a background thread, so the window opens
    // straight away and draws the sky while that happens. A load failure is
    // logged and leaves the app showing the sky rather than exiting.
    let world = spady::spawn_load(vec![path]);

    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            eprintln!("failed to create the event loop: {error}");
            return ExitCode::FAILURE;
        }
    };
    match spady::run(world, event_loop) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
