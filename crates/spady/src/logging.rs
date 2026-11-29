//! Log and panic routing.
//!
//! A launcher-started Android app has no usable stdout or stderr: the process
//! is not attached to a terminal and its file descriptors go nowhere, so the
//! progress messages and panic reports that make sense on the desktop are
//! invisible there. This module sends `log` records to logcat under the `Spady`
//! tag on Android and to stderr everywhere else, and routes panics through the
//! same channel so a crash explains itself.

/// Installs the logger and a panic hook that logs before the default hook runs.
///
/// Called once at the start of each entry point. Without it, `log` records are
/// dropped and a panic on Android leaves no trace anyone can read.
pub(crate) fn init() {
    set_logger();
    install_panic_hook();
}

#[cfg(target_os = "android")]
fn set_logger() {
    // `adb logcat -s Spady`. Info is the level of the client's own progress
    // messages; wgpu and winit log at debug by default and would flood logcat.
    android_logger::init_once(
        android_logger::Config::default()
            .with_tag("Spady")
            .with_max_level(log::LevelFilter::Info),
    );
}

#[cfg(not(target_os = "android"))]
fn set_logger() {
    // `set_logger` fails only if another logger was already installed, which
    // leaves nothing useful to do about it.
    if log::set_logger(&STDERR).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
}

/// Logs a panic message, then runs the hook that was installed before.
///
/// Keeping the default hook means the desktop still gets its usual panic output
/// and backtrace; on Android that output is discarded, which is why the record
/// has to be logged as well.
fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        log::error!("panic: {info}");
        previous(info);
    }));
}

#[cfg(not(target_os = "android"))]
static STDERR: StderrLogger = StderrLogger;

/// The desktop counterpart of logcat: one line per record on stderr.
#[cfg(not(target_os = "android"))]
struct StderrLogger;

#[cfg(not(target_os = "android"))]
impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("[{:5}] {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}
