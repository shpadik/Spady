//! The winit application state shared by the desktop binary and the Android
//! entry point.
//!
//! The app owns the player and, once the platform has handed out a window, a
//! [`Renderer`]. The world itself arrives from a background thread through a
//! channel and is uploaded the moment it does, so the window is already
//! presenting the sky while the world is being decoded and meshed.
//!
//! Android delivers the native window only between `resumed` and `suspended`, so
//! the surface is created and dropped on those transitions rather than living
//! for the whole process.
//!
//! # Input
//!
//! Touch and keyboard/mouse both go through [`crate::ui`]'s action layer and
//! feed the same [`Body`]:
//!
//! * Bedrock's touch HUD: a joystick bottom-left with jump, sneak, sprint,
//!   attack and use buttons on the right (or, chosen in Settings, the D-pad:
//!   forward/back/left/right, forward diagonals while forward is held,
//!   double-tap forward to sprint, centre toggles sneak), the menu button at
//!   the top and a hotbar whose `...` cell opens the Classic or Pocket
//!   inventory;
//! * a touch anywhere else looks around, and a quick tap there swings the arm;
//! * on the desktop, `WASD` moves, `Space` jumps, `Shift` sneaks, `Ctrl`
//!   sprints, `1`-`9` and the wheel pick a hotbar slot, `E` opens the
//!   inventory, `Esc` pauses, and raw mouse motion looks. Clicks press the
//!   same on-screen controls a finger does.
//!
//! # Tick rate
//!
//! Movement is simulated at Bedrock's fixed 20 ticks per second rather than once
//! per frame: [`App::advance`] accumulates the measured frame time and runs a
//! whole number of [`TICK_SECONDS`] steps, so a 60 FPS screen runs three ticks
//! per frame and a 144 FPS one runs none on some frames, with the same physics
//! either way. Rendering stays uncapped and gets the FPS counter in the corner.
//!
//! # The first-person hand
//!
//! The arm from [`crate::hand`] is posed here rather than in the renderer,
//! because the state depends on input: a tap on the look half of the screen
//! starts a swing, and walking feeds the camera bob. [`Swing::advance`] runs
//! once per frame with the real frame time, so a swing finishes in wall-clock
//! time even when the physics is stepping at 20 TPS; [`Walk::tick`] runs with
//! the movement ticks.

use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Vec2, Vec3};
use spady_world::{MeshVertex, WorldMesh};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, Touch, TouchPhase,
    WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

use crate::benchmark::{single_line, Benchmark, CpuPhases, Phase};
use crate::hand::{hand_projection, HandAssets, HandPose, Swing, Walk};
use crate::physics::{Body, Collision, TICK_SECONDS};
use crate::player::Player;
use crate::render::benchmark_ui::{self, Action, Overlay};
use crate::render::{Renderer, WorldBounds};
use crate::streaming::Streamer;
use crate::sweep::{self, SweepReport, SweepSettings};
use crate::ui::input::{default_key, Action as InputAction};
use crate::ui::layout::Layout;
use crate::ui::{GameUi, Request, TouchOutcome};

/// The pointer id a mouse uses on the touch controls; real touch ids are
/// small platform counters.
const MOUSE_POINTER: u64 = u64::MAX;

struct SweepState {
    report: SweepReport,
    saved: SweepSettings,
    pause_until: Option<Instant>,
    stopping: bool,
}
use crate::StreamingWorld;

/// Longest frame the tick accumulator will honour, in seconds.
///
/// A frame can be arbitrarily late (a stall, a backgrounded app, a slow first
/// frame); without a cap the app would try to catch up with dozens of ticks and
/// stall again.
const MAX_FRAME_SECONDS: f32 = 1.0;

/// Most physics ticks a single frame may run.
///
/// At 20 ticks per second this is a fifth of a second of simulation, matching
/// [`MAX_FRAME_SECONDS`]; anything beyond it is dropped rather than banked, so a
/// long stall cannot spiral into an ever-growing catch-up.
const MAX_TICKS_PER_FRAME: u32 = 4;

/// Longest press, in milliseconds, that still counts as a tap for attacking.
const TAP_MILLIS: u128 = 250;

/// How far a touch may travel, in pixels, and still count as a tap.
const TAP_PIXELS: f64 = 20.0;

/// Where the camera sits before the world arrives.
///
/// Only the sky is visible until then, so the exact spot does not matter; it is
/// replaced by the ground-snapped spawn as soon as the world is known.
const PLACEHOLDER_POSITION: Vec3 = Vec3::new(0.0, 64.0, 0.0);

/// How far above the world centre the player is placed when no ground is found
/// around it at all.
const SPAWN_HEIGHT: f32 = 20.0;

/// Concatenates every chunk mesh into one vertex/index pair whose indices are
/// rebased to the combined vertex array.
///
/// Each chunk's buffers are moved out and dropped as they are copied, so a
/// world too large for its geometry to exist twice over never has to: peak
/// memory is the combined arrays plus one chunk, not two whole worlds.
pub fn flatten(mesh: &mut WorldMesh) -> (Vec<MeshVertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(mesh.vertex_count);
    let mut indices = Vec::with_capacity(mesh.triangle_count * 3);
    for chunk in &mut mesh.chunks {
        let offset = vertices.len() as u32;
        let mut chunk_vertices = std::mem::take(&mut chunk.mesh.vertices);
        vertices.append(&mut chunk_vertices);
        for index in std::mem::take(&mut chunk.mesh.indices) {
            indices.push(index + offset);
        }
    }
    (vertices, indices)
}

/// A touch that is dragging the camera around.
///
/// A press that ends quickly without travelling far is a tap, which swings
/// the arm as Bedrock's tap-to-interact does.
struct LookTouch {
    id: u64,
    last: (f64, f64),
    start: (f64, f64),
    started: Instant,
}

impl LookTouch {
    /// Whether this touch was a tap rather than a look-drag.
    fn is_tap(&self, position: (f64, f64)) -> bool {
        let dx = position.0 - self.start.0;
        let dy = position.1 - self.start.1;
        dx.hypot(dy) <= TAP_PIXELS && self.started.elapsed().as_millis() <= TAP_MILLIS
    }
}

/// Geometry and the window-side state that draws it.
pub(crate) struct App {
    benchmark: Benchmark,
    benchmark_origin: Option<Vec3>,
    benchmark_saved: Option<Player>,
    benchmark_page: usize,
    benchmark_notice: String,
    cursor: (f64, f64),
    #[cfg(target_os = "android")]
    android_app: Option<winit::platform::android::activity::AndroidApp>,
    /// The world being loaded, until the loader sends its single message.
    world: Option<Receiver<Result<StreamingWorld, String>>>,
    streamer: Option<Streamer>,
    spawn_pending: Option<Vec3>,
    player: Player,
    /// The simulated box the camera rides on.
    body: Body,
    /// Solid blocks of the loaded world; empty until it arrives.
    collision: Collision,
    /// Touch controls, hotbar, inventory and pause screens.
    ui: GameUi,
    /// What the renderer last got from `ui`: geometry key, atlas revision.
    ui_uploaded: Option<(u64, u32, u32)>,
    ui_atlas_uploaded: u64,
    look_touch: Option<LookTouch>,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    /// Work since the previous successful present; event-loop time is excluded.
    pending_cpu: CpuPhases,
    benchmark_overlay_key: Option<(Phase, u32)>,
    app_started: Instant,
    benchmark_run_index: u64,
    benchmark_started_uptime: f64,
    gpu_drain_started: Option<Instant>,
    gpu_report_appended: bool,
    sweep: Option<SweepState>,
    next_capped_frame: Instant,
    /// The arm's rig and skin.
    hand: HandAssets,
    /// How far through an attack swing the arm is.
    swing: Swing,
    /// Walking phase and bob amplitude, stepped with the movement ticks.
    walk: Walk,
    /// Leftover time that has not yet become a whole tick.
    accumulator: f32,
    /// A tap that should swing the arm on the next frame.
    attack_requested: bool,
    /// When the previous frame started, for the tick accumulator.
    last_frame: Instant,
    /// Smoothed frames per second, for the corner counter.
    live_fps: crate::live_fps::LiveFps,
    /// Eye position from the previous physics tick, for interpolation.
    previous_position: Vec3,
}

impl App {
    pub(crate) fn new(world: Receiver<Result<StreamingWorld, String>>) -> Self {
        let body = Body::new(PLACEHOLDER_POSITION);
        let eye = body.eye_position();
        Self {
            benchmark: Benchmark::default(),
            benchmark_origin: None,
            benchmark_saved: None,
            benchmark_page: 0,
            benchmark_notice: String::new(),
            cursor: (0.0, 0.0),
            #[cfg(target_os = "android")]
            android_app: None,
            world: Some(world),
            streamer: None,
            spawn_pending: None,
            player: Player::new(eye),
            body,
            collision: Collision::streaming(),
            ui: GameUi::default(),
            ui_uploaded: None,
            ui_atlas_uploaded: 0,
            look_touch: None,
            window: None,
            renderer: None,
            pending_cpu: CpuPhases::default(),
            benchmark_overlay_key: None,
            app_started: Instant::now(),
            benchmark_run_index: 0,
            benchmark_started_uptime: 0.0,
            gpu_drain_started: None,
            gpu_report_appended: false,
            sweep: None,
            next_capped_frame: Instant::now(),
            // Compiled into the binary and decoded before the window exists, so
            // the first frame already has the hand.
            hand: HandAssets::embedded(),
            swing: Swing::default(),
            walk: Walk::default(),
            accumulator: 0.0,
            attack_requested: false,
            last_frame: Instant::now(),
            live_fps: crate::live_fps::LiveFps::default(),
            previous_position: eye,
        }
    }

    /// Takes the world if the loader has finished, and uploads it.
    ///
    /// The loader sends exactly one message, so the receiver is dropped either
    /// way. A load failure leaves the sky on screen instead of stopping the app:
    /// Android has no way to show the user an error yet.
    fn poll_world(&mut self) {
        enum Polled {
            World(Box<StreamingWorld>),
            Failed(String),
            Loading,
            Closed,
        }

        let polled = match &self.world {
            Some(world) => match world.try_recv() {
                Ok(Ok(world)) => Polled::World(Box::new(world)),
                Ok(Err(error)) => Polled::Failed(error),
                Err(TryRecvError::Empty) => Polled::Loading,
                Err(TryRecvError::Disconnected) => Polled::Closed,
            },
            None => Polled::Loading,
        };

        match polled {
            Polled::Loading => {}
            Polled::World(world) => {
                self.world = None;
                self.adopt_world(*world);
            }
            Polled::Failed(error) => {
                self.world = None;
                log::error!("{error}");
                log::warn!("continuing with no geometry; only the sky will be drawn");
            }
            Polled::Closed => {
                self.world = None;
                log::error!("the world loader ended without sending a mesh");
                log::warn!("continuing with no geometry; only the sky will be drawn");
            }
        }
    }

    /// Adopts the opened database and positions the camera before any geometry
    /// arrives. Ground snapping happens once, using only the spawn column.
    fn adopt_world(&mut self, world: StreamingWorld) {
        let feet = Vec3::from_array(world.spawn);
        self.body = Body::new(feet);
        self.player.position = self.body.eye_position();
        self.previous_position = self.player.position;
        self.spawn_pending = Some(feet);
        if let Some(renderer) = &mut self.renderer {
            renderer.measure_stream_start(world.streamer.started);
        }
        self.streamer = Some(world.streamer);
    }

    /// Uploads at most sixteen columns and spends at most two milliseconds starting
    /// uploads per frame. One unusually complex column can exceed this soft
    /// budget; columns are the indivisible residency/collision unit.
    fn poll_columns(&mut self) -> f64 {
        let Some(streamer) = &mut self.streamer else {
            return 0.0;
        };
        let center = (
            (self.body.feet.x.floor() as i32).div_euclid(16),
            (self.body.feet.z.floor() as i32).div_euclid(16),
        );
        let center = if self.benchmark.active() {
            (
                (self.benchmark.anchor.x.floor() as i32).div_euclid(16),
                (self.benchmark.anchor.z.floor() as i32).div_euclid(16),
            )
        } else {
            center
        };
        for column in streamer.update(center) {
            self.collision.remove_column(column);
            if let Some(renderer) = &mut self.renderer {
                renderer.remove_column(column);
            }
        }
        // Keep results bounded on workers until a window/device exists.
        let Some(renderer) = &mut self.renderer else {
            return 0.0;
        };
        if !renderer.is_ready() {
            return 0.0;
        }
        let start = Instant::now();
        let mut upload_ms = 0.0;
        for _ in 0..16 {
            if start.elapsed().as_micros() >= 2000 {
                break;
            }
            let Some(column) = streamer.try_next() else {
                break;
            };
            if let Some(target) = self.spawn_pending {
                let spawn_column = (
                    (target.x.floor() as i32).div_euclid(16),
                    (target.z.floor() as i32).div_euclid(16),
                );
                if column.column == spawn_column {
                    let feet = column
                        .collision
                        .standing_spot_near(target)
                        .map_or(target, |block| block + Vec3::new(0.5, 1.0, 0.5));
                    self.body = Body::new(feet);
                    self.player.position = self.body.eye_position();
                    self.previous_position = self.player.position;
                    self.accumulator = 0.0;
                    self.spawn_pending = None;
                    self.benchmark_origin = Some(self.player.position);
                    log::info!("Snapped streaming spawn to {:?}", feet);
                }
            }
            let upload = Instant::now();
            renderer.set_column(column.column, &column.mesh.vertices, &column.mesh.indices);
            upload_ms += upload.elapsed().as_secs_f64() * 1000.0;
            self.collision
                .insert_column(column.column, column.collision);
            streamer.adopted(column.column, column.micros);
        }
        upload_ms
    }

    /// Advances the simulation by `dt` seconds, in whole Bedrock ticks.
    ///
    /// Any time left over stays in the accumulator for the next frame, which is
    /// what keeps the tick rate exact when frames do not divide evenly into
    /// 50 ms.
    fn advance(&mut self, dt: f32) {
        self.accumulator = (self.accumulator + dt).clamp(0.0, MAX_FRAME_SECONDS);

        let (forward, strafe) = self.ui.controls.movement();
        let input = Vec2::new(strafe, forward);
        let sprinting = self.ui.controls.sprinting();
        self.body.sneaking = self.ui.controls.sneaking();

        // The swing runs on wall-clock time rather than on ticks: it should look
        // the same at 30 FPS and at 240, and it is not part of the simulation.
        if std::mem::take(&mut self.attack_requested) {
            self.swing.trigger();
        }
        self.swing.advance(dt);

        let mut ticks = 0;
        while self.accumulator >= TICK_SECONDS && ticks < MAX_TICKS_PER_FRAME {
            self.accumulator -= TICK_SECONDS;
            // Remember where the eyes were before this tick, so the camera can
            // be drawn between the two tick states below.
            self.previous_position = self.body.eye_position();
            let jump = self.ui.controls.take_jump();
            self.body
                .tick(&self.player, input, jump, sprinting, &self.collision);
            // The arm rides the camera's walk bob, which follows the movement
            // the tick just resolved.
            self.walk.tick(self.body.velocity, self.body.on_ground);
            ticks += 1;
        }

        // Physics only steps 20 times a second, but the screen draws far more
        // often than that. Blend from the last tick's eye position towards the
        // current one by the fraction of a tick already elapsed, so motion is
        // smooth on any refresh rate while the simulation stays at 20 TPS.
        // Looking is raw per-frame input and is deliberately not blended.
        let alpha = (self.accumulator / TICK_SECONDS).clamp(0.0, 1.0);
        self.player.position = self.previous_position.lerp(self.body.eye_position(), alpha);
        self.upload_camera();
    }

    #[cfg(target_os = "android")]
    pub(crate) fn set_android_app(&mut self, app: winit::platform::android::activity::AndroidApp) {
        self.android_app = Some(app);
    }

    fn benchmark_overlay(&self) -> Overlay {
        if self.benchmark_saved.is_some()
            && self.benchmark.result.is_some()
            && !self.gpu_report_appended
        {
            return Overlay::Running("READING GPU RESULTS\nNo blocking GPU wait".into());
        }
        if self.benchmark.active() {
            let status = self.benchmark.status(Instant::now());
            let status = if let Some(s) = &self.sweep {
                let i = s.report.completed_count().min(s.report.trials().len() - 1);
                format!(
                    "SWEEP {}/{}\n{}\n{status}",
                    i + 1,
                    s.report.trials().len(),
                    s.report.trials()[i].label
                )
            } else {
                status
            };
            Overlay::Running(status)
        } else if let Some(text) = &self.benchmark.result {
            Overlay::Report {
                text: text.clone(),
                page: self.benchmark_page,
                notice: self.benchmark_notice.clone(),
            }
        } else {
            // FPS TEST and SWEEP live in the pause menu now.
            Overlay::Hidden
        }
    }

    fn start_benchmark(&mut self) {
        let Some(anchor) = self.benchmark_origin else {
            return;
        };
        if self.benchmark.active() || !self.renderer.as_ref().is_some_and(Renderer::is_ready) {
            return;
        }
        if self.benchmark_saved.is_none() {
            self.benchmark_saved = Some(self.player);
        }
        self.benchmark_run_index += 1;
        self.benchmark_started_uptime = self.app_started.elapsed().as_secs_f64();
        self.gpu_drain_started = None;
        self.gpu_report_appended = false;
        self.benchmark.start(Instant::now(), anchor);
        self.benchmark_page = 0;
        self.benchmark_notice.clear();
        self.clear_input();
        self.swing = Swing::default();
        self.walk = Walk::default();
        let center = (
            (anchor.x.floor() as i32).div_euclid(16),
            (anchor.z.floor() as i32).div_euclid(16),
        );
        if let Some(streamer) = &mut self.streamer {
            for column in streamer.benchmark_radius(center, true) {
                self.collision.remove_column(column);
                if let Some(renderer) = &mut self.renderer {
                    renderer.remove_column(column);
                }
            }
        }
    }

    fn clear_input(&mut self) {
        self.ui.clear_input();
        self.look_touch = None;
        self.attack_requested = false;
        self.accumulator = 0.0;
    }

    fn copy_benchmark(&mut self) {
        let Some(report) = self.benchmark.result.as_ref() else {
            return;
        };
        crate::clipboard::log_report(report);
        #[cfg(target_os = "android")]
        let copied = self
            .android_app
            .as_ref()
            .ok_or_else(|| "Clipboard unavailable; see logcat".to_owned())
            .and_then(|app| crate::clipboard::copy(app, report));
        #[cfg(not(target_os = "android"))]
        let copied = crate::clipboard::copy(report);
        self.benchmark_notice = match copied {
            Ok(()) => "Copied; also logged".into(),
            Err(error) => {
                log::warn!("{error}");
                if cfg!(target_os = "android") {
                    "Copy failed; logcat".into()
                } else {
                    "Copy failed; log".into()
                }
            }
        };
    }

    fn finish_benchmark(&mut self) {
        if self.benchmark_saved.is_none() {
            return;
        }
        if matches!(
            self.benchmark.phase,
            Phase::Settling | Phase::Warmup | Phase::Measuring | Phase::Pausing
        ) {
            return;
        }
        let complete = self
            .benchmark
            .result
            .as_ref()
            .is_some_and(|s| s.contains("\nstatus=complete\n"));
        if !self.gpu_report_appended {
            let ready = self.renderer.as_mut().is_none_or(Renderer::stop_gpu_timing);
            let since = *self.gpu_drain_started.get_or_insert_with(Instant::now);
            if complete && !ready && since.elapsed().as_secs_f64() < 2.0 {
                self.benchmark.phase = Phase::Draining;
                return;
            }
            self.benchmark.phase = Phase::Finished;
            let gpu = if complete {
                self.renderer.as_ref().map_or_else(
                    || "gpu_timing_status=unavailable\n".into(),
                    Renderer::gpu_timing_report,
                )
            } else {
                "gpu_timing_status=not_reported_invalid_run\n".into()
            };
            let thermal = self.thermal_state();
            if let Some(report) = &mut self.benchmark.result {
                report.push_str(&gpu);
                report.push_str(&format!("android_thermal_status_measure_end={thermal}\n"));
            }
            self.gpu_report_appended = true;
            self.gpu_drain_started = None;
        }
        if let Some(state) = &mut self.sweep {
            let index = state.report.completed_count();
            let report = self.benchmark.result.as_deref().unwrap_or("");
            let _ = state.report.record(index, report);
            if state.stopping {
                state.report.stop("interrupted_by_user_or_lifecycle");
            }
            if !state.stopping && state.report.completed_count() < state.report.trials().len() {
                state.pause_until =
                    Some(Instant::now() + Duration::from_secs_f64(sweep::PAUSE_SECONDS));
                self.benchmark.phase = Phase::Pausing;
                self.benchmark.result = None;
                self.gpu_report_appended = false;
                self.benchmark_overlay_key = None;
                return;
            }
            self.benchmark.result = Some(state.report.render());
            if let Some(renderer) = &mut self.renderer {
                let restored = if renderer.is_ready() {
                    self.window
                        .as_ref()
                        .ok_or_else(|| "window_unavailable".into())
                        .and_then(|window| renderer.reset_benchmark_surface(window, state.saved))
                } else {
                    // Android's native window is already being destroyed.
                    // Restore logical settings now; resume creates the surface.
                    renderer.apply_sweep_settings(state.saved)
                };
                if let Err(error) = restored {
                    log::error!("Failed to restore sweep defaults: {error}");
                }
            }
            self.live_fps.reset();
            self.sweep = None;
            self.next_capped_frame = Instant::now();
            log::info!("SWEEP restored defaults");
        }
        let Some(saved) = self.benchmark_saved.take() else {
            return;
        };
        self.player = saved;
        self.previous_position = self.body.eye_position();
        self.clear_input();
        let center = (
            (self.body.feet.x.floor() as i32).div_euclid(16),
            (self.body.feet.z.floor() as i32).div_euclid(16),
        );
        if let Some(streamer) = &mut self.streamer {
            for column in streamer.benchmark_radius(center, false) {
                self.collision.remove_column(column);
                if let Some(renderer) = &mut self.renderer {
                    renderer.remove_column(column);
                }
            }
        }
        self.copy_benchmark();
        self.upload_camera();
    }

    fn thermal_state(&self) -> String {
        #[cfg(target_os = "android")]
        {
            self.android_app
                .as_ref()
                .map_or_else(|| "unavailable".into(), crate::clipboard::thermal_status)
        }
        #[cfg(not(target_os = "android"))]
        {
            "unsupported_platform".into()
        }
    }

    fn start_sweep(&mut self) {
        if self.benchmark_origin.is_none()
            || self.benchmark.active()
            || !self.renderer.as_ref().is_some_and(Renderer::is_ready)
        {
            return;
        }
        let renderer = self.renderer.as_ref().unwrap();
        let saved = renderer.sweep_settings();
        let metadata = format!(
            "{}build_commit={}\nbuild_profile={}\nbuild_opt_level={}\n",
            renderer.benchmark_metadata(),
            env!("SPADY_BUILD_COMMIT"),
            env!("SPADY_BUILD_PROFILE"),
            env!("SPADY_BUILD_OPT_LEVEL")
        );
        self.sweep = Some(SweepState {
            report: SweepReport::new(saved, &metadata),
            saved,
            pause_until: None,
            stopping: false,
        });
        self.begin_sweep_trial();
    }

    fn begin_sweep_trial(&mut self) {
        let Some(state) = &mut self.sweep else {
            return;
        };
        let trial = state.report.trials()[state.report.completed_count()];
        state.pause_until = None;
        self.benchmark = Benchmark::default();
        self.start_benchmark();
        self.benchmark
            .set_durations(sweep::WARMUP_SECONDS, sweep::MEASURE_SECONDS);
        self.next_capped_frame = Instant::now();
        if let Some(renderer) = &mut self.renderer {
            let reset = self
                .window
                .as_ref()
                .ok_or_else(|| "window_unavailable".into())
                .and_then(|window| renderer.reset_benchmark_surface(window, trial.settings));
            if let Err(reason) = reset {
                self.benchmark.abort(&reason);
            }
        }
        self.live_fps.reset();
        let s = self.sweep.as_ref().unwrap();
        log::info!(
            "SWEEP trial {}/{}: {}",
            s.report.completed_count() + 1,
            s.report.trials().len(),
            trial.label
        );
    }

    fn abort_benchmark(&mut self, reason: &str) {
        if let Some(sweep) = &mut self.sweep {
            sweep.stopping = true;
        }
        if self.benchmark_saved.is_some() && self.benchmark.phase == Phase::Finished {
            self.benchmark.phase = Phase::Draining;
        }
        self.benchmark.abort(reason);
    }

    fn update_benchmark(&mut self, now: Instant) {
        if self
            .sweep
            .as_ref()
            .and_then(|s| s.pause_until)
            .is_some_and(|until| now >= until)
        {
            self.begin_sweep_trial();
        }
        if self.benchmark.active() {
            let (settled, failed, resident) = self
                .streamer
                .as_ref()
                .map_or((false, true, 0), Streamer::benchmark_status);
            let before = self.benchmark.phase;
            self.benchmark.tick(now, settled, failed);
            if before == Phase::Warmup && self.benchmark.phase == Phase::Measuring {
                if let Some(renderer) = &mut self.renderer {
                    renderer.start_gpu_timing();
                }
            }
            if before == Phase::Settling && self.benchmark.phase == Phase::Warmup {
                #[cfg(target_os = "android")]
                let device = self.android_app.as_ref().map_or_else(
                    || "Android (model unavailable)".into(),
                    crate::clipboard::device,
                );
                #[cfg(not(target_os = "android"))]
                let device = crate::clipboard::device();
                let anchor = self.benchmark.anchor;
                let renderer = self.renderer.as_ref().unwrap();
                let thermal = self.thermal_state();
                self.benchmark.set_metadata(format!(
                    "device={}\nplatform={}\nspady_version={}\nbuild_commit={}\n\
                     build_profile={}\nbuild_opt_level={}\n\
                     anchor_eye={:.3},{:.3},{:.3}\nresident_columns_including_air={}\n{}\
                     benchmark_run_index={}\napp_uptime_s_at_start={:.3}\nandroid_thermal_status_warmup_start={}\n\
                     android_thermal_status_codes=0 none;1 light;2 moderate;3 severe;4 critical;5 emergency;6 shutdown\n\
                     thermal_scope=warmup/start and result/end snapshots only; not GPU clocks or temperature\n",
                    single_line(&device),
                    env!("SPADY_BUILD_TARGET"),
                    env!("CARGO_PKG_VERSION"),
                    env!("SPADY_BUILD_COMMIT"),
                    env!("SPADY_BUILD_PROFILE"),
                    env!("SPADY_BUILD_OPT_LEVEL"),
                    anchor.x,
                    anchor.y,
                    anchor.z,
                    resident,
                    renderer.benchmark_metadata(),
                    self.benchmark_run_index,self.benchmark_started_uptime,thermal,
                ));
            }
            if self.benchmark.active() {
                let (position, yaw, pitch) = self.benchmark.camera(now);
                self.player = Player {
                    position,
                    yaw,
                    pitch,
                };
                self.upload_camera();
            }
        }
        if !self.benchmark.active() || self.benchmark.phase == Phase::Draining {
            self.finish_benchmark();
        }
        if self.benchmark.active() {
            let key = self.benchmark.status_key(now);
            if self.benchmark_overlay_key == Some(key) {
                return;
            }
            self.benchmark_overlay_key = Some(key);
        } else {
            self.benchmark_overlay_key = None;
        }
        let overlay = self.benchmark_overlay();
        if let Some(renderer) = &mut self.renderer {
            renderer.set_benchmark_overlay(overlay);
        }
    }

    /// UI presses never leak into the look/jump/attack gesture handlers.
    fn benchmark_click(&mut self, position: (f64, f64)) -> bool {
        let overlay = self.benchmark_overlay();
        let modal = self.benchmark.active() || self.benchmark.result.is_some();
        let Some(window) = &self.window else {
            return modal;
        };
        let size = window.inner_size();
        let scale = window.scale_factor() as f32;
        let action = benchmark_ui::action_at(
            &overlay,
            size.width,
            size.height,
            scale,
            position.0,
            position.1,
        );
        match action {
            Some(Action::Start) => self.start_benchmark(),
            Some(Action::Sweep) => self.start_sweep(),
            Some(Action::Cancel) => self.abort_benchmark("cancelled_by_user"),
            Some(Action::Copy) => self.copy_benchmark(),
            Some(Action::Previous) => self.benchmark_page = self.benchmark_page.saturating_sub(1),
            Some(Action::Next) => {
                if let Some(text) = &self.benchmark.result {
                    self.benchmark_page = (self.benchmark_page + 1)
                        .min(benchmark_ui::page_count(text, size.width, size.height, scale) - 1);
                }
            }
            Some(Action::Close) => {
                self.benchmark = Benchmark::default();
                self.clear_input();
            }
            None => {}
        }
        modal || action.is_some()
    }

    /// Writes the current view-projection for the window's size.
    fn upload_camera(&mut self) {
        let Some(window) = &self.window else {
            return;
        };
        let size = window.inner_size();
        self.upload_camera_for(size.width, size.height);
    }

    fn upload_camera_for(&mut self, width: u32, height: u32) {
        // The hand is in camera space, so it needs its own projection and the
        // swing and bob of this instant.
        let view_projection = self.player.view_projection(width, height);
        let projection = hand_projection(width, height);
        let pose = HandPose {
            swing: self.swing.progress(),
        };
        if let Some(renderer) = &mut self.renderer {
            renderer.set_view(view_projection);
            renderer.set_camera_eye(self.player.position);
            renderer.set_hand(projection, pose, self.walk.matrix());
        }
    }

    fn layout(&self) -> Layout {
        let size = self
            .window
            .as_ref()
            .map_or(PhysicalSize::new(1, 1), |window| window.inner_size());
        Layout::new(size.width, size.height)
    }

    /// Carries out what a UI button asked for.
    fn request(&mut self, request: Request, event_loop: &ActiveEventLoop) {
        match request {
            Request::StartBenchmark => self.start_benchmark(),
            Request::StartSweep => self.start_sweep(),
            Request::Quit => event_loop.exit(),
            Request::Attack | Request::Use => self.attack_requested = true,
        }
    }

    /// Handles a touch press, drag, or release.
    ///
    /// The UI sees every touch first; whatever lands on no control looks
    /// around. One finger looks at a time: another finger landing off the
    /// controls is ignored rather than stealing the gesture.
    fn touch(&mut self, touch: Touch) -> Option<Request> {
        let position = (touch.location.x, touch.location.y);
        if touch.phase == TouchPhase::Started && self.benchmark_click(position) {
            return None;
        }
        if self.benchmark.active() || self.benchmark.result.is_some() {
            return None;
        }
        let layout = self.layout();
        let (x, y) = (position.0 as f32, position.1 as f32);
        match touch.phase {
            TouchPhase::Started => match self.ui.touch_start(touch.id, x, y, &layout) {
                TouchOutcome::Request(request) => return Some(request),
                TouchOutcome::Handled => {}
                TouchOutcome::Unhandled => {
                    if self.look_touch.is_none() && !self.ui.blocks_world() {
                        self.look_touch = Some(LookTouch {
                            id: touch.id,
                            last: position,
                            start: position,
                            started: Instant::now(),
                        });
                    }
                }
            },
            TouchPhase::Moved => {
                if self.ui.touch_move(touch.id, x, y, &layout) {
                    return None;
                }
                if let Some(look) = &mut self.look_touch {
                    if look.id == touch.id {
                        let dx = (position.0 - look.last.0) as f32;
                        let dy = (position.1 - look.last.1) as f32;
                        look.last = position;
                        self.player.look(dx, dy);
                    }
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                if self.ui.touch_end(touch.id, x, y, &layout) {
                    return None;
                }
                if let Some(look) = &self.look_touch {
                    if look.id == touch.id {
                        // Minecraft's touch controls swing the arm on a tap
                        // and look on a drag; jumping has its own button.
                        self.attack_requested =
                            touch.phase == TouchPhase::Ended && look.is_tap(position);
                        self.look_touch = None;
                    }
                }
            }
        }
        None
    }

    /// Uploads whatever of the UI changed since the last frame: the atlas
    /// after a pack switch, the geometry after any state or size change, and
    /// the block in the hand.
    fn sync_ui(&mut self) {
        let (Some(window), Some(renderer)) = (&self.window, &mut self.renderer) else {
            return;
        };
        if self.ui_atlas_uploaded != self.ui.atlas_revision() {
            renderer.set_ui_atlas(&self.ui.atlas().image);
            self.ui_atlas_uploaded = self.ui.atlas_revision();
        }
        let size = window.inner_size();
        let key = (self.ui.revision(), size.width, size.height);
        if self.ui_uploaded != Some(key) {
            renderer.set_ui(&self.ui.build(size.width, size.height));
            self.ui_uploaded = Some(key);
        }
        renderer.set_held_block(self.ui.inventory.held().map(|s| s.item.block_id()));
    }

    /// Routes a key through the action layer.
    fn key(&mut self, key: PhysicalKey, pressed: bool, repeat: bool) -> Option<Request> {
        let PhysicalKey::Code(code) = key else {
            return None;
        };
        let action = default_key(code)?;
        if action == InputAction::Benchmark {
            if pressed && !repeat && self.benchmark.result.is_none() {
                self.start_benchmark();
            }
            return None;
        }
        if self.benchmark.active() || self.benchmark.result.is_some() {
            return None;
        }
        self.ui.action(action, pressed, repeat)
    }
}

/// Where the player starts: standing on the build, near the middle of it.
///
/// The test worlds sit hundreds of blocks from the origin and can be tall, so a
/// fixed spawn would put the camera inside rock or in empty sky. The bounding
/// box's centre is no better: these are builds, so the middle of the box is
/// often the void between platforms. The centre of mass of the solid blocks
/// describes where the build actually is, and the nearest block there with room
/// to stand on is a spot the player can walk off.
pub fn spawn_point(collision: &Collision, bounds: WorldBounds) -> Vec3 {
    let target = collision.solid_center().unwrap_or_else(|| bounds.center());
    match collision.standing_spot_near(target) {
        Some(block) => Vec3::new(block.x + 0.5, block.y + 1.0, block.z + 0.5),
        None => bounds.center() + Vec3::Y * SPAWN_HEIGHT,
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.live_fps.reset();
        self.pending_cpu = CpuPhases::default();
        // The window is kept across suspend/resume; only the surface that draws
        // into it is dropped, because that is what Android invalidates.
        let window = match &self.window {
            Some(window) => Arc::clone(window),
            None => {
                // A game wants the whole display: no title bar, no borders, and
                // on Android nothing but the app. winit's Android backend does
                // not act on this itself (it logs a warning and leaves the
                // window alone), so there the fullscreen theme in
                // `android-res` and `crate::immersive` do the real work.
                let attributes = Window::default_attributes()
                    .with_title("Spady")
                    .with_inner_size(LogicalSize::new(1280.0, 720.0))
                    .with_fullscreen(Some(Fullscreen::Borderless(None)));
                match event_loop.create_window(attributes) {
                    Ok(window) => {
                        let window = Arc::new(window);
                        self.window = Some(Arc::clone(&window));
                        window
                    }
                    Err(error) => {
                        log::error!("failed to create a window: {error}");
                        event_loop.exit();
                        return;
                    }
                }
            }
        };

        match &mut self.renderer {
            // First resume: everything is created once, including the surface.
            None => match Renderer::new(Arc::clone(&window), &self.hand) {
                Ok(mut renderer) => {
                    if let Some(streamer) = &self.streamer {
                        renderer.measure_stream_start(streamer.started);
                    }
                    self.renderer = Some(renderer);
                }
                Err(error) => {
                    log::error!("failed to start the renderer: {error}");
                    event_loop.exit();
                    return;
                }
            },
            // Later resumes only need a new surface; the device, pipeline, and
            // uploaded world survive.
            Some(renderer) => {
                if let Err(error) = renderer.resume(&window) {
                    // Not fatal: a resume can race the window being laid out,
                    // and the next `resumed` or resize retries.
                    log::error!("failed to resume rendering: {error}");
                }
            }
        }

        // The surface follows the *physical* window, not an inset safe area: on
        // Android the activity owns the whole display (the cutout included), and
        // configuring the surface from anything smaller would leave the strips
        // the insets cover undrawn, which reads as a black bar.
        let size = window.inner_size();
        if let Some(renderer) = &mut self.renderer {
            renderer.resize(size);
            renderer.set_benchmark_scale_factor(window.scale_factor() as f32);
        }
        // The surface starts with whatever the uniform held, which is not this
        // player yet, so write it before the first frame.
        self.upload_camera_for(size.width, size.height);
        self.last_frame = Instant::now();
        self.accumulator = 0.0;
        window.request_redraw();
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        self.live_fps.reset();
        self.abort_benchmark("app_suspended");
        // Android destroys the native window after this, so the surface must go
        // first. Without this the app crashes when backgrounded or locked.
        if let Some(renderer) = &mut self.renderer {
            renderer.suspend();
        }
        self.finish_benchmark();
        self.pending_cpu = CpuPhases::default();
        event_loop.set_control_flow(ControlFlow::Wait);
        // Held touches will never see their release event.
        self.clear_input();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                let escape = event.physical_key == PhysicalKey::Code(KeyCode::Escape);
                if pressed && escape && self.benchmark.active() {
                    self.abort_benchmark("cancelled_by_user");
                } else if pressed && escape && self.benchmark.result.is_some() {
                    self.benchmark = Benchmark::default();
                    self.clear_input();
                } else if pressed && self.ui.wants_text() && !escape {
                    // The creative search field has focus: keys type.
                    if event.physical_key == PhysicalKey::Code(KeyCode::Backspace) {
                        self.ui.backspace();
                    } else if event.physical_key == PhysicalKey::Code(KeyCode::Enter) {
                        self.ui.finish_text();
                    } else if let Some(text) = &event.text {
                        self.ui.type_text(text);
                    }
                } else if let Some(request) = self.key(event.physical_key, pressed, event.repeat) {
                    self.request(request, event_loop);
                }
            }
            WindowEvent::Touch(touch) => {
                if let Some(request) = self.touch(touch) {
                    self.request(request, event_loop);
                }
            }
            // The mouse presses the same on-screen controls a finger does; a
            // click anywhere else is the desktop equivalent of a tap.
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (position.x, position.y);
                let layout = self.layout();
                self.ui
                    .touch_move(MOUSE_POINTER, position.x as f32, position.y as f32, &layout);
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                let (x, y) = (self.cursor.0 as f32, self.cursor.1 as f32);
                let layout = self.layout();
                if state == ElementState::Released {
                    self.ui.touch_end(MOUSE_POINTER, x, y, &layout);
                } else if !self.benchmark_click(self.cursor)
                    && !self.benchmark.active()
                    && self.benchmark.result.is_none()
                {
                    match self.ui.touch_start(MOUSE_POINTER, x, y, &layout) {
                        TouchOutcome::Request(request) => self.request(request, event_loop),
                        TouchOutcome::Handled => {}
                        TouchOutcome::Unhandled => {
                            self.attack_requested = !self.ui.blocks_world();
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y.signum() as i32,
                    MouseScrollDelta::PixelDelta(p) => -(p.y.signum() as i32),
                };
                self.ui.scroll(steps);
            }
            WindowEvent::Focused(false) | WindowEvent::Occluded(true) => {
                self.live_fps.reset();
                self.abort_benchmark("window_not_foreground");
                self.clear_input();
            }
            WindowEvent::Resized(size) => {
                self.live_fps.reset();
                self.abort_benchmark("resolution_changed");
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size);
                }
                self.upload_camera_for(size.width, size.height);
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.abort_benchmark("display_density_changed");
                if let Some(renderer) = &mut self.renderer {
                    renderer.set_benchmark_scale_factor(scale_factor as f32);
                }
            }
            WindowEvent::RedrawRequested => {
                let mut presentation = None;
                if let Some(renderer) = &mut self.renderer {
                    let before = renderer.presented_frames();
                    if let Err(error) = renderer.render() {
                        log::error!("rendering stopped: {error}");
                        event_loop.exit();
                    }
                    presentation = Some((
                        renderer.presented_frames() != before,
                        renderer.last_draw_stats(),
                        renderer.last_cpu_phases(),
                    ));
                }
                if let Some((presented, stats, render_cpu)) = presentation {
                    self.pending_cpu.encode += render_cpu.encode;
                    self.pending_cpu.surface_acquire += render_cpu.surface_acquire;
                    self.pending_cpu.submit_present += render_cpu.submit_present;
                    self.pending_cpu.gpu_readback += render_cpu.gpu_readback;
                    self.pending_cpu.encode_world += render_cpu.encode_world;
                    self.pending_cpu.encode_arm += render_cpu.encode_arm;
                    self.pending_cpu.encode_hud += render_cpu.encode_hud;
                    self.pending_cpu.encode_finish += render_cpu.encode_finish;
                    if presented {
                        let now = Instant::now();
                        self.benchmark
                            .presented_with_cpu(now, stats, self.pending_cpu);
                        self.live_fps.presented(now);
                        self.pending_cpu = CpuPhases::default();
                    } else if matches!(self.benchmark.phase, Phase::Warmup | Phase::Measuring) {
                        self.abort_benchmark("surface_present_skipped");
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        // Desktop mouse-look. Android sends touches instead, and never this.
        if let DeviceEvent::MouseMotion { delta } = event {
            if !self.benchmark.active()
                && self.benchmark.result.is_none()
                && !self.ui.blocks_world()
            {
                self.player.look(delta.0 as f32, delta.1 as f32);
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;

        self.poll_world();
        let upload_ms = self.poll_columns();
        // Benchmark physics/input are frozen; timestamps remain uncapped.
        // A result panel also stays still until it is closed.
        // The pause menu pauses the game, as Bedrock's does in single player.
        if !self.benchmark.active() && self.benchmark.result.is_none() && !self.ui.paused() {
            self.advance(dt.min(MAX_FRAME_SECONDS));
        } else if self.ui.paused() {
            self.accumulator = 0.0;
        }
        self.update_benchmark(now);
        self.sync_ui();

        if let Some(renderer) = &mut self.renderer {
            renderer.set_fps(self.live_fps.fps());
        }
        self.pending_cpu.mesh_upload += upload_ms;
        self.pending_cpu.update_streaming +=
            (now.elapsed().as_secs_f64() * 1000.0 - upload_ms).max(0.0);

        // Redraw continuously: physics ran above, and an uncapped present mode
        // turns this into as many frames as the display will take. While
        // suspended there is no surface, so asking for frames would be wasted.
        if self.renderer.as_ref().is_some_and(Renderer::is_ready) {
            if let Some(window) = &self.window {
                // Do not inject a special 10-FPS pause into a settings test:
                // Android's compositor/governor can retain that cadence state.
                let cap = self
                    .renderer
                    .as_ref()
                    .and_then(|r| r.sweep_settings().fps_cap);
                if let Some(fps) = cap {
                    let now = Instant::now();
                    if now >= self.next_capped_frame {
                        window.request_redraw();
                        self.next_capped_frame =
                            now + Duration::from_secs_f64(1.0 / f64::from(fps.max(1)));
                    }
                    event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_capped_frame));
                } else {
                    event_loop.set_control_flow(ControlFlow::Poll);
                    window.request_redraw();
                }
            }
        } else {
            // Poll while suspended counts event wakes, burns CPU and can feed
            // bogus live FPS after resume. Platform/input events wake Wait.
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::EYE_HEIGHT;

    #[test]
    fn the_spawn_stands_on_top_of_the_centre_column() {
        let mut collision = Collision::default();
        for x in 0..16 {
            for z in 0..16 {
                collision.insert_solid(x, 40, z);
            }
        }
        let bounds = WorldBounds {
            min: Vec3::new(0.0, 40.0, 0.0),
            max: Vec3::new(16.0, 41.0, 16.0),
        };
        let feet = spawn_point(&collision, bounds);
        assert_eq!(feet.y, 41.0, "{feet:?}");
        // Standing in the middle of a block next to the centre, not on a corner.
        assert!((feet.x - 8.0).abs() <= 0.5, "{feet:?}");
        assert!((feet.z - 8.0).abs() <= 0.5, "{feet:?}");
        assert_eq!(feet.x.fract(), 0.5);
        assert_eq!(feet.z.fract(), 0.5);
        assert!(!collision.is_solid(feet.x.floor() as i32, feet.y as i32, feet.z.floor() as i32));
    }

    #[test]
    fn a_hole_at_the_centre_is_stepped_over_to_the_nearest_ground() {
        let mut collision = Collision::default();
        // Ground everywhere except the exact centre column.
        for x in 0..16 {
            for z in 0..16 {
                if (x, z) == (8, 8) {
                    continue;
                }
                collision.insert_solid(x, 40, z);
            }
        }
        let bounds = WorldBounds {
            min: Vec3::new(0.0, 40.0, 0.0),
            max: Vec3::new(16.0, 41.0, 16.0),
        };
        let feet = spawn_point(&collision, bounds);
        assert_eq!(feet.y, 41.0, "{feet:?}");
        assert_ne!((feet.x.floor() as i32, feet.z.floor() as i32), (8, 8));
        // Still next to the centre, not across the world.
        assert!((feet.x - 8.5).abs() <= 1.5 && (feet.z - 8.5).abs() <= 1.5);
    }

    #[test]
    fn no_ground_falls_back_to_the_world_centre_and_up() {
        let bounds = WorldBounds {
            min: Vec3::new(0.0, 60.0, 0.0),
            max: Vec3::new(10.0, 80.0, 10.0),
        };
        let feet = spawn_point(&Collision::default(), bounds);
        assert_eq!(feet, bounds.center() + Vec3::Y * SPAWN_HEIGHT);
    }

    #[test]
    fn the_camera_rides_one_eye_height_above_the_feet() {
        let body = Body::new(Vec3::new(4.0, 64.0, -7.0));
        assert_eq!(body.eye_position(), Vec3::new(4.0, 64.0 + EYE_HEIGHT, -7.0));
    }
}
