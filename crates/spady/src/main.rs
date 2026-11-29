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

    // Load before creating the event loop so a bad path reports the load error
    // rather than whatever the platform says about a missing display. A load
    // failure is logged and yields an empty scene rather than an early exit.
    let scene = spady::prepare(&path);

    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            eprintln!("failed to create the event loop: {error}");
            return ExitCode::FAILURE;
        }
    };
    match spady::run(scene, event_loop) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
