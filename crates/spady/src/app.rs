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
//! Touch and keyboard/mouse both feed the same [`Player`]:
//!
//! * a touch starting on the right half of the window looks around, using the
//!   movement since the previous event;
//! * a touch starting on the left half is a virtual joystick, measured from
//!   where it landed;
//! * on the desktop, `WASD` moves and raw mouse motion looks.
//!
//! Movement is applied once per frame with the measured delta time, so the
//! camera covers the same distance per second whatever the frame rate.

use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use spady_world::{MeshVertex, WorldMesh};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, Touch, TouchPhase, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::player::Player;
use crate::render::{Renderer, WorldBounds};

/// Longest frame the movement integration will honour, in seconds.
///
/// A frame can be arbitrarily late (a stall, a backgrounded app, a slow first
/// frame); without a cap the player would jump across the world on resume.
const MAX_FRAME_SECONDS: f32 = 0.1;

/// Drag distance, in physical pixels, at which the left-hand joystick reaches
/// full speed.
const JOYSTICK_RADIUS: f64 = 120.0;

/// Where the camera sits before the world arrives.
///
/// Only the sky is visible until then, so the exact spot does not matter; it is
/// replaced by the world-scaled spawn as soon as the bounds are known.
const PLACEHOLDER_POSITION: Vec3 = Vec3::new(0.0, 64.0, 0.0);

/// Concatenates every chunk mesh into one vertex/index pair whose indices are
/// rebased to the combined vertex array.
pub(crate) fn flatten(mesh: &WorldMesh) -> (Vec<MeshVertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(mesh.vertex_count);
    let mut indices = Vec::with_capacity(mesh.triangle_count * 3);
    for chunk in &mesh.chunks {
        let offset = vertices.len() as u32;
        vertices.extend_from_slice(&chunk.mesh.vertices);
        indices.extend(chunk.mesh.indices.iter().map(|index| index + offset));
    }
    (vertices, indices)
}

/// Flattened geometry that arrived before a renderer existed to take it.
struct PendingGeometry {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

/// A touch that is dragging the camera around.
struct LookTouch {
    id: u64,
    last: (f64, f64),
}

/// A touch that is acting as the movement joystick.
struct MoveTouch {
    id: u64,
    origin: (f64, f64),
    current: (f64, f64),
}

/// Keyboard movement state, held between press and release events.
#[derive(Default)]
struct KeyState {
    forward: bool,
    back: bool,
    left: bool,
    right: bool,
}

/// Geometry and the window-side state that draws it.
pub(crate) struct App {
    /// The world being loaded, until the loader sends its single message.
    world: Option<Receiver<Result<WorldMesh, String>>>,
    pending: Option<PendingGeometry>,
    player: Player,
    keys: KeyState,
    look_touch: Option<LookTouch>,
    move_touch: Option<MoveTouch>,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    /// When the previous frame started, for the delta-time integration.
    last_frame: Instant,
}

impl App {
    pub(crate) fn new(world: Receiver<Result<WorldMesh, String>>) -> Self {
        Self {
            world: Some(world),
            pending: None,
            player: Player::new(PLACEHOLDER_POSITION),
            keys: KeyState::default(),
            look_touch: None,
            move_touch: None,
            window: None,
            renderer: None,
            last_frame: Instant::now(),
        }
    }

    /// Takes the mesh if the loader has finished, and uploads it.
    ///
    /// The loader sends exactly one message, so the receiver is dropped either
    /// way. A load failure leaves the sky on screen instead of stopping the app:
    /// Android has no way to show the user an error yet.
    fn poll_world(&mut self) {
        enum Polled {
            Mesh(WorldMesh),
            Failed(String),
            Loading,
            Closed,
        }

        let polled = match &self.world {
            Some(world) => match world.try_recv() {
                Ok(Ok(mesh)) => Polled::Mesh(mesh),
                Ok(Err(error)) => Polled::Failed(error),
                Err(TryRecvError::Empty) => Polled::Loading,
                Err(TryRecvError::Disconnected) => Polled::Closed,
            },
            None => Polled::Loading,
        };

        match polled {
            Polled::Loading => {}
            Polled::Mesh(mesh) => {
                self.world = None;
                self.adopt_world(mesh);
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

    /// Uploads an arrived mesh and places the player in it.
    fn adopt_world(&mut self, mesh: WorldMesh) {
        let start = Instant::now();
        let (vertices, indices) = flatten(&mesh);
        log::info!(
            "Flattened {} chunks into {} vertices and {} indices in {} ms",
            mesh.chunks.len(),
            vertices.len(),
            indices.len(),
            start.elapsed().as_millis()
        );

        let bounds = WorldBounds::of(&vertices);
        self.player = Player::spawn(bounds.center());
        log::info!(
            "Spawned the player at {:?} (world bounds {:?}..{:?})",
            self.player.position,
            bounds.min,
            bounds.max
        );

        match &mut self.renderer {
            Some(renderer) => renderer.set_geometry(&vertices, &indices),
            // The window is not up yet; `resumed` uploads it as it creates the
            // renderer.
            None => self.pending = Some(PendingGeometry { vertices, indices }),
        }
    }

    /// Movement input for this frame as `(forward, strafe)`, each -1..=1.
    ///
    /// Keyboard and joystick add together; the player clamps the combined
    /// length, so holding both is no faster than either alone.
    fn movement_input(&self) -> (f32, f32) {
        let mut forward = 0.0;
        let mut strafe = 0.0;
        if self.keys.forward {
            forward += 1.0;
        }
        if self.keys.back {
            forward -= 1.0;
        }
        if self.keys.right {
            strafe += 1.0;
        }
        if self.keys.left {
            strafe -= 1.0;
        }
        if let Some(touch) = &self.move_touch {
            let dx = (touch.current.0 - touch.origin.0) / JOYSTICK_RADIUS;
            // Screen y grows downwards, and pushing up should move forward.
            let dy = (touch.current.1 - touch.origin.1) / JOYSTICK_RADIUS;
            strafe += (dx as f32).clamp(-1.0, 1.0);
            forward += (-dy as f32).clamp(-1.0, 1.0);
        }
        (forward, strafe)
    }

    /// Advances the player by `dt` and refreshes the camera uniform.
    fn update(&mut self, dt: f32) {
        let (forward, strafe) = self.movement_input();
        if forward != 0.0 || strafe != 0.0 {
            self.player.fly(forward, strafe, dt);
        }
        self.upload_camera();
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
        if let Some(renderer) = &mut self.renderer {
            renderer.set_view(self.player.view_projection(width, height));
        }
    }

    /// Handles a touch press, drag, or release.
    ///
    /// Only one touch per half is tracked: a third finger landing on a half that
    /// is already in use is ignored rather than stealing the gesture from the
    /// finger that started it.
    fn touch(&mut self, touch: Touch) {
        let position = (touch.location.x, touch.location.y);
        match touch.phase {
            TouchPhase::Started => {
                // The halves are split by the window, not the surface: a touch
                // has no surface, and the window is what the user sees.
                let width = self
                    .window
                    .as_ref()
                    .map_or(0.0, |window| f64::from(window.inner_size().width));
                if position.0 >= width * 0.5 {
                    if self.look_touch.is_none() {
                        self.look_touch = Some(LookTouch {
                            id: touch.id,
                            last: position,
                        });
                    }
                } else if self.move_touch.is_none() {
                    self.move_touch = Some(MoveTouch {
                        id: touch.id,
                        origin: position,
                        current: position,
                    });
                }
            }
            TouchPhase::Moved => {
                // Check the id first: with two fingers down, the other finger's
                // move must still reach the joystick.
                if self.look_touch.as_ref().is_some_and(|t| t.id == touch.id) {
                    if let Some(look) = &mut self.look_touch {
                        let dx = (position.0 - look.last.0) as f32;
                        let dy = (position.1 - look.last.1) as f32;
                        look.last = position;
                        self.player.look(dx, dy);
                    }
                } else if let Some(move_touch) = &mut self.move_touch {
                    if move_touch.id == touch.id {
                        move_touch.current = position;
                    }
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                if self.look_touch.as_ref().is_some_and(|t| t.id == touch.id) {
                    self.look_touch = None;
                }
                if self.move_touch.as_ref().is_some_and(|t| t.id == touch.id) {
                    self.move_touch = None;
                }
            }
        }
    }

    /// Tracks the movement keys, leaving other keys to their handlers.
    fn key(&mut self, key: PhysicalKey, pressed: bool) {
        let PhysicalKey::Code(code) = key else {
            return;
        };
        match code {
            KeyCode::KeyW => self.keys.forward = pressed,
            KeyCode::KeyS => self.keys.back = pressed,
            KeyCode::KeyA => self.keys.left = pressed,
            KeyCode::KeyD => self.keys.right = pressed,
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // The window is kept across suspend/resume; only the surface that draws
        // into it is dropped, because that is what Android invalidates.
        let window = match &self.window {
            Some(window) => Arc::clone(window),
            None => {
                let attributes = Window::default_attributes()
                    .with_title("Spady")
                    .with_inner_size(LogicalSize::new(1280.0, 720.0));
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
            None => match Renderer::new(Arc::clone(&window)) {
                Ok(mut renderer) => {
                    // A mesh that finished loading while the window was being
                    // created is uploaded now, so it is never lost.
                    if let Some(geometry) = self.pending.take() {
                        renderer.set_geometry(&geometry.vertices, &geometry.indices);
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

        // The surface starts with whatever the uniform held, which is not this
        // player yet, so write it before the first frame.
        let size = window.inner_size();
        self.upload_camera_for(size.width, size.height);
        window.request_redraw();
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android destroys the native window after this, so the surface must go
        // first. Without this the app crashes when backgrounded or locked.
        if let Some(renderer) = &mut self.renderer {
            renderer.suspend();
        }
        // Held touches will never see their release event.
        self.look_touch = None;
        self.move_touch = None;
        self.keys = KeyState::default();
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
                if pressed && event.physical_key == PhysicalKey::Code(KeyCode::Escape) {
                    event_loop.exit();
                }
                self.key(event.physical_key, pressed);
            }
            WindowEvent::Touch(touch) => self.touch(touch),
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size);
                }
                self.upload_camera_for(size.width, size.height);
            }
            WindowEvent::RedrawRequested => {
                if let Some(renderer) = &mut self.renderer {
                    if let Err(error) = renderer.render() {
                        log::error!("rendering stopped: {error}");
                        event_loop.exit();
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
            self.player.look(delta.0 as f32, delta.1 as f32);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;

        self.poll_world();
        self.update(dt.min(MAX_FRAME_SECONDS));

        // Redraw continuously: movement is applied here, so a frame is the only
        // thing that makes the new position visible. While suspended there is no
        // surface, so asking for frames would be wasted.
        if self.renderer.as_ref().is_some_and(Renderer::is_ready) {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
    }
}
