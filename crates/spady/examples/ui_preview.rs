//! Draws the game UI alone, on the CPU, into a PNG: every screen, both
//! inventory modes and both touch schemes, at any size, with no GPU or world.
//! It rasterizes exactly the triangles and atlas the renderer uploads
//! ([`spady::ui::GameUi::build`]), so layout and art can be checked quickly;
//! colours are blended in sRGB rather than the GPU's linear space, so treat it
//! as a layout preview, not a colour reference.
//!
//! ```text
//! cargo run -p spady --example ui_preview -- OUT.png [--size 2340x1080]
//!     [--screen hud|inventory|pause|settings] [--inventory classic|pocket]
//!     [--scheme joystick|dpad] [--sky RRGGBB] [--tap X,Y]... [--bench N]
//! ```
//!
//! `--tap` presses and releases at a point first (in order), to show picked
//! slots, tabs and so on. `--bench N` also times `N` rebuilds of the
//! triangles (the CPU work done whenever the UI changes, such as each move of
//! a finger on the joystick).

use spady::ui::layout::{ControlScheme, InventoryMode, Layout};
use spady::ui::{GameUi, Screen, UiSettings};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = None;
    let (mut w, mut h) = (2340_u32, 1080_u32);
    let mut screen = Screen::Hud;
    let mut settings = UiSettings {
        inventory: InventoryMode::Classic,
        scheme: ControlScheme::Joystick,
    };
    let mut sky = [168_u8, 206, 251];
    let mut taps = Vec::new();
    let mut bench = 0_u32;
    let mut i = 0;
    while i < args.len() {
        let next = || args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--size" => {
                let v = next();
                let (a, b) = v.split_once('x').expect("--size WxH");
                (w, h) = (a.parse().unwrap(), b.parse().unwrap());
                i += 1;
            }
            "--screen" => {
                screen = match next().as_str() {
                    "inventory" => Screen::Inventory,
                    "pause" => Screen::Pause,
                    "settings" => Screen::Settings,
                    _ => Screen::Hud,
                };
                i += 1;
            }
            "--inventory" => {
                settings.inventory = if next() == "pocket" {
                    InventoryMode::Pocket
                } else {
                    InventoryMode::Classic
                };
                i += 1;
            }
            "--scheme" => {
                settings.scheme = if next() == "dpad" {
                    ControlScheme::Dpad
                } else {
                    ControlScheme::Joystick
                };
                i += 1;
            }
            "--sky" => {
                let v = u32::from_str_radix(&next(), 16).expect("--sky RRGGBB");
                sky = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
                i += 1;
            }
            "--tap" => {
                let v = next();
                let (a, b) = v.split_once(',').expect("--tap X,Y");
                taps.push((a.parse::<f32>().unwrap(), b.parse::<f32>().unwrap()));
                i += 1;
            }
            "--bench" => {
                bench = next().parse().expect("--bench N");
                i += 1;
            }
            other => out = Some(other.to_owned()),
        }
        i += 1;
    }
    let out = out.expect("usage: ui_preview OUT.png [options]");
    let mut ui = GameUi::default();
    ui.set_settings(settings);
    ui.open(screen);
    let layout = Layout::new(w, h);
    for (n, (x, y)) in taps.iter().enumerate() {
        ui.touch_start(n as u64 + 100, *x, *y, &layout);
        ui.touch_end(n as u64 + 100, *x, *y, &layout);
    }
    let mesh = ui.build(w, h);
    if bench > 0 {
        let start = std::time::Instant::now();
        for _ in 0..bench {
            std::hint::black_box(ui.build(w, h));
        }
        let per = start.elapsed().as_secs_f64() * 1e6 / f64::from(bench);
        println!(
            "build: {per:.1} us per rebuild ({} vertices)",
            mesh.vertices.len()
        );
    }
    let atlas = &ui.atlas().image;
    let mut frame = vec![0_u8; (w * h * 4) as usize];
    for px in frame.chunks_mut(4) {
        px.copy_from_slice(&[sky[0], sky[1], sky[2], 255]);
    }
    for (t, tri) in mesh.vertices.chunks(3).enumerate() {
        let invert = (t * 3) < mesh.inverted as usize;
        let to_px = |v: &spady::ui::UiVertex| {
            (
                (v.position[0] + 1.0) * 0.5 * w as f32,
                (1.0 - v.position[1]) * 0.5 * h as f32,
            )
        };
        let p: Vec<(f32, f32)> = tri.iter().map(to_px).collect();
        let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
        if area.abs() < 1e-6 {
            continue;
        }
        let min_x = p
            .iter()
            .map(|q| q.0)
            .fold(f32::MAX, f32::min)
            .floor()
            .max(0.0) as u32;
        let max_x = p
            .iter()
            .map(|q| q.0)
            .fold(f32::MIN, f32::max)
            .ceil()
            .min(w as f32) as u32;
        let min_y = p
            .iter()
            .map(|q| q.1)
            .fold(f32::MAX, f32::min)
            .floor()
            .max(0.0) as u32;
        let max_y = p
            .iter()
            .map(|q| q.1)
            .fold(f32::MIN, f32::max)
            .ceil()
            .min(h as f32) as u32;
        for y in min_y..max_y {
            for x in min_x..max_x {
                // A tiny offset breaks ties on shared edges, as the GPU's fill rule does.
                let (cx, cy) = (x as f32 + 0.5013, y as f32 + 0.5007);
                let e = |a: (f32, f32), b: (f32, f32)| {
                    (b.0 - a.0) * (cy - a.1) - (cx - a.0) * (b.1 - a.1)
                };
                let w0 = e(p[1], p[2]) / area;
                let w1 = e(p[2], p[0]) / area;
                let w2 = e(p[0], p[1]) / area;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let u = w0 * tri[0].uv[0] + w1 * tri[1].uv[0] + w2 * tri[2].uv[0];
                let v = w0 * tri[0].uv[1] + w1 * tri[1].uv[1] + w2 * tri[2].uv[1];
                let tx = ((u * atlas.width as f32) as u32).min(atlas.width - 1);
                let ty = ((v * atlas.height as f32) as u32).min(atlas.height - 1);
                let texel = atlas.pixel(tx, ty);
                let c = tri[0].color;
                let c = [
                    spady::ui::linear_to_srgb(c[0]),
                    spady::ui::linear_to_srgb(c[1]),
                    spady::ui::linear_to_srgb(c[2]),
                    c[3],
                ];
                let src = [
                    f32::from(texel[0]) / 255.0 * c[0],
                    f32::from(texel[1]) / 255.0 * c[1],
                    f32::from(texel[2]) / 255.0 * c[2],
                    f32::from(texel[3]) / 255.0 * c[3],
                ];
                let i = ((y * w + x) * 4) as usize;
                for k in 0..3 {
                    let d = f32::from(frame[i + k]) / 255.0;
                    let r = if invert {
                        src[k] * (1.0 - d) + d * (1.0 - src[k])
                    } else {
                        src[k] * src[3] + d * (1.0 - src[3])
                    };
                    frame[i + k] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    image::save_buffer(&out, &frame, w, h, image::ColorType::Rgba8).expect("write PNG");
    println!("{out}: {} triangles", mesh.vertices.len() / 3);
}
