//! The winit application state shared by the desktop binary and the Android
//! entry point.
//!
//! The app owns the world's geometry and, once the platform has handed out a
//! window, a [`Renderer`]. Android delivers that window only between `resumed`
//! and `suspended`, so the surface is created and dropped on those transitions
//! rather than living for the whole process.

use std::sync::Arc;

use spady_world::{MeshVertex, WorldMesh};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::render::Renderer;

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

/// Geometry and the window-side state that draws it.
pub(crate) struct App {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
}

impl App {
    pub(crate) fn new(vertices: Vec<MeshVertex>, indices: Vec<u32>) -> Self {
        Self {
            vertices,
            indices,
            window: None,
            renderer: None,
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
            None => match Renderer::new(Arc::clone(&window), &self.vertices, &self.indices) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => {
                    log::error!("failed to start the renderer: {error}");
                    event_loop.exit();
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
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android destroys the native window after this, so the surface must go
        // first. Without this the app crashes when backgrounded or locked.
        if let Some(renderer) = &mut self.renderer {
            renderer.suspend();
        }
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
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Escape)
                {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size);
                }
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

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Redraw continuously; there is no input-driven camera yet. While
        // suspended there is no surface, so asking for frames would be wasted.
        let ready = self.renderer.as_ref().is_some_and(Renderer::is_ready);
        if ready {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
    }
}
