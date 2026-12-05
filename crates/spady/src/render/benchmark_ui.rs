//! Small, cached bitmap panel using the existing HUD pipeline. Hit testing and
//! drawing share one layout, including paginated reports on small phones.
use super::hud::HudVertex;
use font8x8::UnicodeFonts;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Overlay {
    #[default]
    Hidden,
    Button,
    Running(String),
    Report {
        text: String,
        page: usize,
        notice: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Start,
    Sweep,
    Cancel,
    Copy,
    Previous,
    Next,
    Close,
}

#[derive(Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}
impl Rect {
    fn contains(self, x: f64, y: f64) -> bool {
        x >= f64::from(self.x)
            && x < f64::from(self.x + self.w)
            && y >= f64::from(self.y)
            && y < f64::from(self.y + self.h)
    }
}

struct Layout {
    width: f32,
    height: f32,
    scale: f32,
    margin: f32,
    line: f32,
}
impl Layout {
    fn new(width: u32, height: u32, scale: f32) -> Self {
        // Use winit's real display density: a physical-pixel heuristic makes
        // the result unreadably small on high-DPI Android phones.
        let scale = scale.clamp(1.0, 6.0);
        Self {
            width: width.max(1) as f32,
            height: height.max(1) as f32,
            scale,
            margin: 16.0 * scale,
            line: 22.0 * scale,
        }
    }
    fn button(&self, running: bool) -> Rect {
        Rect {
            x: self.margin,
            y: self.margin,
            w: ((if running { 340.0 } else { 160.0 }) * self.scale)
                .min(self.width - 2.0 * self.margin),
            h: (if running { 140.0 } else { 44.0 }) * self.scale,
        }
    }
    fn footer(&self, index: usize) -> Rect {
        let w = (self.width - self.margin * 2.0) / 4.0;
        Rect {
            x: self.margin + index as f32 * w,
            y: self.height - self.margin - 44.0 * self.scale,
            w,
            h: 44.0 * self.scale,
        }
    }
    fn sweep_button(&self) -> Rect {
        let mut r = self.button(false);
        r.y += 54.0 * self.scale;
        r
    }
    fn columns(&self) -> usize {
        ((self.width - 4.0 * self.margin) / (16.0 * self.scale)).max(1.0) as usize
    }
    fn rows(&self) -> usize {
        ((self.footer(0).y - 5.0 * self.margin) / self.line).max(1.0) as usize
    }
}

fn wrapped(text: &str, columns: usize) -> Vec<String> {
    text.lines()
        .flat_map(|line| {
            let chars: Vec<_> = line.chars().collect();
            if chars.is_empty() {
                return vec![String::new()];
            }
            chars
                .chunks(columns.max(1))
                .map(|chunk| chunk.iter().collect())
                .collect()
        })
        .collect()
}

pub fn page_count(text: &str, width: u32, height: u32, scale: f32) -> usize {
    let l = Layout::new(width, height, scale);
    wrapped(text, l.columns()).len().div_ceil(l.rows()).max(1)
}

pub fn action_at(
    overlay: &Overlay,
    width: u32,
    height: u32,
    scale: f32,
    x: f64,
    y: f64,
) -> Option<Action> {
    let l = Layout::new(width, height, scale);
    match overlay {
        Overlay::Button if l.button(false).contains(x, y) => Some(Action::Start),
        Overlay::Button if l.sweep_button().contains(x, y) => Some(Action::Sweep),
        Overlay::Running(_) if l.button(true).contains(x, y) => Some(Action::Cancel),
        Overlay::Report { .. } => [Action::Copy, Action::Previous, Action::Next, Action::Close]
            .into_iter()
            .enumerate()
            .find(|(i, _)| l.footer(*i).contains(x, y))
            .map(|(_, a)| a),
        _ => None,
    }
}

fn rect(l: &Layout, r: Rect, color: [f32; 4], out: &mut Vec<HudVertex>) {
    let x0 = r.x / l.width * 2.0 - 1.0;
    let x1 = (r.x + r.w) / l.width * 2.0 - 1.0;
    let y0 = 1.0 - r.y / l.height * 2.0;
    let y1 = 1.0 - (r.y + r.h) / l.height * 2.0;
    for position in [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]] {
        out.push(HudVertex { position, color });
    }
}

fn text(l: &Layout, value: &str, x: f32, y: f32, out: &mut Vec<HudVertex>) {
    for (line, value) in value.lines().enumerate() {
        for (column, ch) in value.chars().enumerate() {
            let glyph = font8x8::BASIC_FONTS.get(ch).unwrap_or([0; 8]);
            for (row, bits) in glyph.into_iter().enumerate() {
                // Coalesce lit runs in each row instead of six vertices/pixel.
                let mut pixel = 0;
                while pixel < 8 {
                    if bits & (1 << pixel) == 0 {
                        pixel += 1;
                        continue;
                    }
                    let start = pixel;
                    while pixel < 8 && bits & (1 << pixel) != 0 {
                        pixel += 1;
                    }
                    rect(
                        l,
                        Rect {
                            x: x + (column * 8 + start) as f32 * l.scale * 2.0,
                            y: y + line as f32 * l.line + row as f32 * l.scale * 2.0,
                            w: (pixel - start) as f32 * l.scale * 2.0,
                            h: l.scale * 2.0,
                        },
                        [1.0, 1.0, 1.0, 1.0],
                        out,
                    );
                }
            }
        }
    }
}

fn geometry(overlay: &Overlay, width: u32, height: u32, scale: f32) -> Vec<HudVertex> {
    let l = Layout::new(width, height, scale);
    let mut out = Vec::new();
    let dark = [0.0, 0.0, 0.0, 0.94];
    match overlay {
        Overlay::Hidden => {}
        Overlay::Button | Overlay::Running(_) => {
            let r = l.button(matches!(overlay, Overlay::Running(_)));
            rect(&l, r, dark, &mut out);
            let label = match overlay {
                Overlay::Running(status) => format!("{status}\nTAP TO CANCEL"),
                _ => "FPS TEST".into(),
            };
            let columns = ((r.w - 24.0 * l.scale) / (16.0 * l.scale)).max(1.0) as usize;
            let label = wrapped(&label, columns).join("\n");
            text(
                &l,
                &label,
                r.x + 12.0 * l.scale,
                r.y + 14.0 * l.scale,
                &mut out,
            );
            if matches!(overlay, Overlay::Button) {
                let r = l.sweep_button();
                rect(&l, r, dark, &mut out);
                text(
                    &l,
                    "SWEEP",
                    r.x + 12.0 * l.scale,
                    r.y + 14.0 * l.scale,
                    &mut out,
                );
            }
        }
        Overlay::Report {
            text: report,
            page,
            notice,
        } => {
            rect(
                &l,
                Rect {
                    x: l.margin,
                    y: l.margin,
                    w: l.width - 2.0 * l.margin,
                    h: l.height - 2.0 * l.margin,
                },
                dark,
                &mut out,
            );
            let pages = page_count(report, width, height, scale);
            let page = (*page).min(pages - 1);
            let title = format!("FPS RESULT {}/{}", page + 1, pages);
            text(&l, &title, 2.0 * l.margin, 2.0 * l.margin, &mut out);
            let lines = wrapped(report, l.columns());
            let start = page * l.rows();
            let body = lines[start..lines.len().min(start + l.rows())].join("\n");
            text(
                &l,
                &body,
                2.0 * l.margin,
                3.0 * l.margin + 8.0 * l.scale,
                &mut out,
            );
            for (index, label) in ["COPY", "PREV", "NEXT", "DONE"].into_iter().enumerate() {
                let r = l.footer(index);
                text(
                    &l,
                    label,
                    r.x + 8.0 * l.scale,
                    r.y + 18.0 * l.scale,
                    &mut out,
                );
            }
            let notice: String = notice.chars().take(l.columns()).collect();
            text(
                &l,
                &notice,
                2.0 * l.margin,
                l.footer(0).y - l.line,
                &mut out,
            );
        }
    }
    out
}

/// Independent buffer, uploaded only when the panel or viewport changes.
/// The benchmark does not re-layout a full report or upload it every frame.
pub(super) struct Panel {
    pub overlay: Overlay,
    pub scale: f32,
    key: Option<(Overlay, u32, u32, u32)>,
    buffer: Option<wgpu::Buffer>,
    count: u32,
}
impl Default for Panel {
    fn default() -> Self {
        Self {
            overlay: Overlay::Hidden,
            scale: 1.0,
            key: None,
            buffer: None,
            count: 0,
        }
    }
}
impl Panel {
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) {
        if self.key.as_ref().is_some_and(|(o, w, h, s)| {
            o == &self.overlay && *w == width && *h == height && *s == self.scale.to_bits()
        }) {
            return;
        }
        let vertices = geometry(&self.overlay, width, height, self.scale);
        self.count = vertices.len() as u32;
        let bytes = bytemuck::cast_slice::<_, u8>(&vertices);
        if !bytes.is_empty() {
            if self
                .buffer
                .as_ref()
                .is_none_or(|b| b.size() < bytes.len() as u64)
            {
                self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("benchmark panel"),
                    size: (bytes.len() as u64).next_power_of_two(),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            queue.write_buffer(self.buffer.as_ref().unwrap(), 0, bytes);
        }
        self.key = Some((self.overlay.clone(), width, height, self.scale.to_bits()));
    }
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count != 0 {
            pass.set_vertex_buffer(0, self.buffer.as_ref().unwrap().slice(..));
            pass.draw(0..self.count, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn button_and_report_controls_share_drawn_bounds_at_phone_sizes() {
        for (w, h) in [(640, 360), (1280, 720), (2400, 1080), (720, 1280)] {
            let l = Layout::new(w, h, 1.0);
            let r = l.button(false);
            assert_eq!(
                action_at(
                    &Overlay::Button,
                    w,
                    h,
                    1.0,
                    (r.x + 1.0).into(),
                    (r.y + 1.0).into()
                ),
                Some(Action::Start)
            );
            assert_eq!(action_at(&Overlay::Button, w, h, 1.0, 0.0, 0.0), None);
            let sweep = l.sweep_button();
            assert_eq!(
                action_at(
                    &Overlay::Button,
                    w,
                    h,
                    1.0,
                    (sweep.x + 1.0).into(),
                    (sweep.y + 1.0).into()
                ),
                Some(Action::Sweep)
            );
            let report = Overlay::Report {
                text: "result".into(),
                page: 0,
                notice: String::new(),
            };
            let r = l.footer(3);
            assert_eq!(
                action_at(&report, w, h, 1.0, (r.x + 1.0).into(), (r.y + 1.0).into()),
                Some(Action::Close)
            );
            assert!(!geometry(&report, w, h, 1.0).is_empty());
        }
    }
    #[test]
    fn every_report_line_can_be_reached_without_changing_copied_text() {
        let report = (0..80)
            .map(|i| format!("field_{i}=value\n"))
            .collect::<String>();
        assert!(page_count(&report, 640, 360, 1.0) > 1);
        let lines = wrapped(&report, 80);
        assert_eq!(lines.len(), 80);
        assert_eq!(lines.last().unwrap(), "field_79=value");
    }
    #[test]
    fn high_dpi_phone_controls_are_touch_sized_and_pages_stay_inside() {
        let l = Layout::new(2400, 1080, 3.0);
        assert_eq!(l.button(false).h, 132.0, "44dp at 3x");
        assert_eq!(l.line, 66.0, "22dp at 3x");
        let report = Overlay::Report {
            text: "a\n".repeat(80),
            page: 0,
            notice: "Copied".into(),
        };
        for v in geometry(&report, 2400, 1080, 3.0) {
            assert!((-1.0..=1.0).contains(&v.position[0]));
            assert!((-1.0..=1.0).contains(&v.position[1]));
        }
    }
}
