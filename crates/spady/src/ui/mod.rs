//! Bedrock-style game UI: the touch HUD, the hotbar, the inventory screen and
//! the pause menu.
//!
//! * [`input`] is the action layer: keys and touch controls both become
//!   [`input::Action`]s and the simulation only reads [`input::Controls`].
//! * [`inventory`] is the 36-slot player inventory and its tap-to-move rules.
//! * [`layout`] puts every control on screen in Bedrock's GUI pixels and is
//!   the single source for both drawing and hit testing.
//! * [`sprites`] resolves art through resource-pack layers with self-made
//!   fallbacks and packs it into one atlas.
//!
//! [`GameUi`] ties them together. It owns no GPU state: [`GameUi::build`]
//! produces textured triangles in clip space, rebuilt only when
//! [`GameUi::revision`] or the screen size changes, and the renderer just
//! uploads them. Behaviour is independent reference work on how Bedrock and
//! the Cinnabar client behave; no code or texture is copied from either.

pub mod input;
pub mod inventory;
pub mod layout;
pub mod sprites;

use bytemuck::{Pod, Zeroable};

use input::{Action, Controls};
use inventory::{Inventory, ItemStack};
use layout::{DpadCell, HudControl, InventoryHit, Layout, PauseButton, Rect};
use sprites::{Arrow, Atlas, Sprite, UiTextures};

/// One UI vertex: clip-space position, atlas UV and a multiplied colour.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct UiVertex {
    pub position: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// Which screen is in front of the world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Screen {
    #[default]
    Hud,
    Inventory,
    Pause,
}

/// Something the UI asks the app to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    StartBenchmark,
    StartSweep,
    Quit,
}

/// What the UI did with a touch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TouchOutcome {
    /// Not on any control: the app uses it to look around and attack.
    Unhandled,
    Handled,
    Request(Request),
}

/// Flat block colours, matching `block_color` in the terrain shader, so an
/// icon looks like the block it places.
#[must_use]
pub fn block_color(id: u16) -> [f32; 3] {
    match id {
        1 => [0.55, 0.55, 0.55],
        2 => [0.45, 0.30, 0.18],
        3 => [0.25, 0.65, 0.25],
        4 => [0.20, 0.45, 0.85],
        _ => [0.5, 0.5, 0.5],
    }
}

/// The game UI's state.
pub struct GameUi {
    pub inventory: Inventory,
    pub controls: Controls,
    screen: Screen,
    /// The finger on the D-pad and the cell it is over.
    dpad_touch: Option<(u64, Option<DpadCell>)>,
    jump_touch: Option<u64>,
    /// The finger pressing the pause button, to show it pressed.
    pause_touch: Option<u64>,
    /// When the D-pad's forward was last pressed, for double-tap sprint.
    last_forward: Option<std::time::Instant>,
    textures: UiTextures,
    atlas: Atlas,
    atlas_revision: u64,
    revision: u64,
    /// Whether a Quit button belongs in the pause menu (desktop only).
    pub quit_button: bool,
}

impl Default for GameUi {
    fn default() -> Self {
        let textures = UiTextures::default();
        Self {
            inventory: Inventory::starter(),
            controls: Controls::default(),
            screen: Screen::Hud,
            dpad_touch: None,
            jump_touch: None,
            pause_touch: None,
            last_forward: None,
            atlas: Atlas::build(&textures),
            textures,
            atlas_revision: 1,
            revision: 1,
            quit_button: !cfg!(target_os = "android"),
        }
    }
}

impl GameUi {
    #[must_use]
    pub fn screen(&self) -> Screen {
        self.screen
    }

    /// Changes on every visible state change; rebuild geometry when it does.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Changes whenever the atlas image does; re-upload it when it does.
    #[must_use]
    pub fn atlas_revision(&self) -> u64 {
        self.atlas_revision
    }

    #[must_use]
    pub fn atlas(&self) -> &Atlas {
        &self.atlas
    }

    /// Replaces the resource-pack stack and rebuilds the atlas. Layout and
    /// state are untouched, so this works mid-game.
    pub fn set_textures(&mut self, textures: UiTextures) {
        self.atlas = Atlas::build(&textures);
        self.textures = textures;
        self.atlas_revision += 1;
        self.touch();
    }

    #[must_use]
    pub fn textures(&self) -> &UiTextures {
        &self.textures
    }

    fn touch(&mut self) {
        self.revision += 1;
    }

    /// Whether world input (looking, attacking, moving) is blocked by a screen.
    #[must_use]
    pub fn blocks_world(&self) -> bool {
        self.screen != Screen::Hud
    }

    /// Whether the simulation is paused (Bedrock pauses single player).
    #[must_use]
    pub fn paused(&self) -> bool {
        self.screen == Screen::Pause
    }

    pub fn open(&mut self, screen: Screen) {
        if self.screen == screen {
            return;
        }
        if screen != Screen::Hud {
            self.release_touches();
            self.controls.set_held(Action::Jump, true, false);
            self.controls.jump_pressed = false;
        }
        if self.screen == Screen::Inventory {
            self.inventory.cancel_pick();
        }
        self.screen = screen;
        self.touch();
    }

    /// Lets go of every touch control, as when the app loses focus.
    pub fn release_touches(&mut self) {
        self.dpad_touch = None;
        self.jump_touch = None;
        self.pause_touch = None;
        self.controls.release_touch_movement();
        self.controls.jump.touch = false;
        self.touch();
    }

    /// Releases keys and touches but keeps the sneak toggle.
    pub fn clear_input(&mut self) {
        let toggle = self.controls.sneak_toggle;
        self.release_touches();
        self.controls = Controls {
            sneak_toggle: toggle,
            ..Controls::default()
        };
    }

    fn pause_buttons(&self) -> Vec<PauseButton> {
        let mut buttons = vec![
            PauseButton::Resume,
            PauseButton::FpsTest,
            PauseButton::Sweep,
        ];
        if self.quit_button {
            buttons.push(PauseButton::Quit);
        }
        buttons
    }

    /// A key press or release, already mapped to an action.
    pub fn action(&mut self, action: Action, pressed: bool, repeat: bool) -> Option<Request> {
        if repeat {
            return None;
        }
        match action {
            Action::Pause if pressed => {
                let next = if self.screen == Screen::Hud {
                    Screen::Pause
                } else {
                    Screen::Hud
                };
                self.open(next);
            }
            Action::Inventory if pressed => match self.screen {
                Screen::Hud => self.open(Screen::Inventory),
                Screen::Inventory => self.open(Screen::Hud),
                Screen::Pause => {}
            },
            Action::Hotbar(slot) if pressed && self.screen != Screen::Pause => {
                self.inventory.select(usize::from(slot));
                self.touch();
            }
            Action::Benchmark if pressed => return Some(Request::StartBenchmark),
            _ if self.blocks_world() && pressed => {}
            _ => {
                let was = self.controls.sneaking();
                self.controls.set_held(action, true, pressed);
                if was != self.controls.sneaking() {
                    self.touch();
                }
            }
        }
        None
    }

    /// Mouse wheel over the hotbar.
    pub fn scroll(&mut self, steps: i32) {
        if self.screen == Screen::Hud && steps != 0 {
            self.inventory.scroll(steps);
            self.touch();
        }
    }

    fn diagonals_visible(&self) -> bool {
        matches!(
            self.dpad_touch,
            Some((_, Some(DpadCell::Up | DpadCell::UpLeft | DpadCell::UpRight)))
        )
    }

    fn apply_dpad(&mut self, cell: Option<DpadCell>) {
        let c = &mut self.controls;
        let sprint = c.sprint_touch;
        c.release_touch_movement();
        // A sprint lasts while the finger stays on a forward button.
        c.sprint_touch = sprint
            && matches!(
                cell,
                Some(DpadCell::Up | DpadCell::UpLeft | DpadCell::UpRight)
            );
        match cell {
            Some(DpadCell::Up) => c.forward.touch = true,
            Some(DpadCell::Down) => c.back.touch = true,
            Some(DpadCell::Left) => c.left.touch = true,
            Some(DpadCell::Right) => c.right.touch = true,
            Some(DpadCell::UpLeft) => c.forward_left_touch = true,
            Some(DpadCell::UpRight) => c.forward_right_touch = true,
            Some(DpadCell::Sneak) | None => {}
        }
    }

    /// A finger landed at `(x, y)` physical pixels.
    pub fn touch_start(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> TouchOutcome {
        match self.screen {
            Screen::Hud => {
                let Some(control) = layout.hud_hit(x, y, self.diagonals_visible()) else {
                    return TouchOutcome::Unhandled;
                };
                match control {
                    HudControl::Dpad(cell) => {
                        if self.dpad_touch.is_some() {
                            return TouchOutcome::Handled;
                        }
                        if cell == DpadCell::Sneak {
                            self.controls.sneak_toggle = !self.controls.sneak_toggle;
                        }
                        self.dpad_touch = Some((id, Some(cell)));
                        self.apply_dpad(Some(cell));
                        if cell == DpadCell::Up {
                            let now = std::time::Instant::now();
                            self.controls.sprint_touch = self.last_forward.is_some_and(|t| {
                                now.duration_since(t).as_millis() <= DOUBLE_TAP_MILLIS
                            });
                            self.last_forward = Some(now);
                        }
                    }
                    HudControl::Jump => {
                        self.jump_touch = Some(id);
                        self.controls.set_held(Action::Jump, false, true);
                    }
                    HudControl::Pause => self.pause_touch = Some(id),
                    HudControl::Hotbar(slot) => self.inventory.select(usize::from(slot)),
                    HudControl::OpenInventory => self.open(Screen::Inventory),
                }
                self.touch();
                TouchOutcome::Handled
            }
            Screen::Inventory => {
                match layout.inventory_hit(x, y) {
                    InventoryHit::Slot(slot) => self.inventory.tap(slot),
                    InventoryHit::Close => self.open(Screen::Hud),
                    InventoryHit::Panel | InventoryHit::Outside => {}
                }
                self.touch();
                TouchOutcome::Handled
            }
            Screen::Pause => {
                let buttons = self.pause_buttons();
                match layout.pause_hit(x, y, &buttons) {
                    Some(PauseButton::Resume) => self.open(Screen::Hud),
                    Some(PauseButton::FpsTest) => {
                        self.open(Screen::Hud);
                        return TouchOutcome::Request(Request::StartBenchmark);
                    }
                    Some(PauseButton::Sweep) => {
                        self.open(Screen::Hud);
                        return TouchOutcome::Request(Request::StartSweep);
                    }
                    Some(PauseButton::Quit) => return TouchOutcome::Request(Request::Quit),
                    None => {}
                }
                TouchOutcome::Handled
            }
        }
    }

    /// A finger moved; returns whether a control owns it. A D-pad finger
    /// slides between buttons, as on Bedrock.
    pub fn touch_move(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> bool {
        if let Some((finger, cell)) = self.dpad_touch {
            if finger == id {
                let diagonals = matches!(
                    cell,
                    Some(DpadCell::Up | DpadCell::UpLeft | DpadCell::UpRight)
                );
                // Sliding onto the centre does not toggle sneak; it stops.
                let next = layout
                    .dpad_cell_at(x, y, diagonals)
                    .filter(|c| *c != DpadCell::Sneak || cell == Some(DpadCell::Sneak));
                if next != cell {
                    self.dpad_touch = Some((id, next));
                    self.apply_dpad(next);
                    self.touch();
                }
                return true;
            }
        }
        self.jump_touch == Some(id) || self.pause_touch == Some(id)
    }

    /// A finger lifted or was cancelled; returns whether a control owned it.
    pub fn touch_end(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> bool {
        if self.dpad_touch.is_some_and(|(f, _)| f == id) {
            self.dpad_touch = None;
            self.controls.release_touch_movement();
            self.touch();
            return true;
        }
        if self.jump_touch == Some(id) {
            self.jump_touch = None;
            self.controls.set_held(Action::Jump, false, false);
            self.touch();
            return true;
        }
        if self.pause_touch == Some(id) {
            self.pause_touch = None;
            if layout.pause().contains(x, y) {
                self.open(Screen::Pause);
            }
            self.touch();
            return true;
        }
        false
    }

    /// The UI's triangles for a `width` x `height` frame.
    #[must_use]
    pub fn build(&self, width: u32, height: u32) -> Vec<UiVertex> {
        let layout = Layout::new(width, height);
        let mut out = Painter {
            layout,
            atlas: &self.atlas,
            out: Vec::with_capacity(4096),
        };
        match self.screen {
            Screen::Hud => self.paint_hud(&mut out),
            Screen::Inventory => self.paint_inventory(&mut out),
            Screen::Pause => self.paint_pause(&mut out),
        }
        out.out
    }

    fn paint_hud(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let g = l.gui;
        // Hotbar: caps, nine cells and the open-inventory cell.
        let bar = l.hotbar();
        p.sprite(
            Sprite::HotbarStartCap,
            Rect::new(bar.x, bar.y, g, bar.h),
            WHITE,
        );
        for i in 0..10 {
            p.sprite(Sprite::HotbarSlot(i.min(8) as u8), l.hotbar_cell(i), WHITE);
        }
        p.sprite(
            Sprite::HotbarEndCap,
            Rect::new(bar.x + bar.w - g, bar.y, g, bar.h),
            WHITE,
        );
        let more = l.hotbar_cell(9);
        let (cx, cy) = more.center();
        p.sprite(
            Sprite::Ellipses,
            Rect::new(cx - 7.0 * g, cy - 2.0 * g, 14.0 * g, 4.0 * g),
            WHITE,
        );
        for i in 0..9 {
            if let Some(stack) = self.inventory.slot(i) {
                let cell = l.hotbar_cell(i);
                let (cx, cy) = cell.center();
                let icon = Rect::new(cx - 8.0 * g, cy - 8.0 * g, 16.0 * g, 16.0 * g);
                p.item(stack, icon);
                p.count(
                    stack,
                    Rect::new(cell.x, cell.y, cell.w - g, cell.h - 2.0 * g),
                );
            }
        }
        p.sprite(
            Sprite::HotbarSelected,
            l.hotbar_selection(self.inventory.selected()),
            WHITE,
        );

        // D-pad.
        let active = self.dpad_touch.and_then(|(_, c)| c);
        let diagonals = self.diagonals_visible();
        for cell in DpadCell::ALL {
            if cell.is_diagonal() && !diagonals {
                continue;
            }
            let rect = l.dpad_cell(cell).inset(g);
            let pressed = active == Some(cell);
            let sprite = match cell {
                DpadCell::Up => Sprite::Arrow(Arrow::Up, pressed),
                DpadCell::Down => Sprite::Arrow(Arrow::Down, pressed),
                DpadCell::Left => Sprite::Arrow(Arrow::Left, pressed),
                DpadCell::Right => Sprite::Arrow(Arrow::Right, pressed),
                DpadCell::UpLeft => Sprite::Arrow(Arrow::UpLeft, pressed),
                DpadCell::UpRight => Sprite::Arrow(Arrow::UpRight, pressed),
                DpadCell::Sneak => Sprite::Sneak(self.controls.sneaking() || pressed),
            };
            p.sprite(sprite, rect, WHITE);
        }
        p.sprite(
            Sprite::Jump(self.jump_touch.is_some() || self.controls.jump.keys),
            l.jump().inset(g),
            WHITE,
        );

        // Top strip.
        let pause = l.pause();
        p.sprite(Sprite::TopButton(self.pause_touch.is_some()), pause, WHITE);
        let (cx, cy) = pause.center();
        p.sprite(
            Sprite::PauseIcon,
            Rect::new(cx - 5.0 * g, cy - 5.0 * g, 10.0 * g, 10.0 * g),
            WHITE,
        );
    }

    fn paint_inventory(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let g = l.gui;
        p.dim();
        let panel = l.inventory_panel();
        p.nine_slice(Sprite::Panel, panel, WHITE);
        p.text(
            "Inventory",
            panel.x + 7.0 * g,
            panel.y + 8.0 * g,
            TITLE,
            false,
        );
        let close = l.inventory_close();
        p.sprite(Sprite::CloseButton(false), close, WHITE);
        for slot in 0..inventory::SLOTS {
            let cell = l.inventory_cell(slot);
            let picked = self.inventory.picked() == Some(slot);
            p.sprite(
                if picked {
                    Sprite::CellPicked
                } else {
                    Sprite::Cell
                },
                cell,
                WHITE,
            );
            if let Some(stack) = self.inventory.slot(slot) {
                p.item(stack, cell.inset(4.0 * g));
                p.count(stack, cell.inset(g));
            }
        }
        // The picked-up stack's name in the header, as Bedrock names it.
        if let Some(stack) = self.inventory.picked().and_then(|s| self.inventory.slot(s)) {
            p.text_centered(
                stack.item.name(),
                panel.x + panel.w * 0.5,
                panel.y + 8.0 * g,
                TITLE,
                false,
            );
        }
        // Show which hotbar slot is in hand.
        let selected = l.inventory_cell(self.inventory.selected());
        p.frame(selected, g, [1.0, 1.0, 1.0, 1.0]);
    }

    fn paint_pause(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let g = l.gui;
        p.dim();
        let buttons = self.pause_buttons();
        let panel = l.pause_panel(buttons.len());
        p.nine_slice(Sprite::Panel, panel, WHITE);
        p.text_centered(
            "Game Menu",
            panel.x + panel.w * 0.5,
            panel.y + 8.0 * g,
            TITLE,
            false,
        );
        for (i, button) in buttons.iter().enumerate() {
            let rect = l.pause_button(i, buttons.len());
            p.nine_slice(Sprite::Button(false), rect, WHITE);
            let (cx, cy) = rect.center();
            p.text_centered(button.label(), cx, cy - 4.0 * g, WHITE, true);
        }
    }
}

const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const TITLE: [f32; 4] = [0.05, 0.05, 0.05, 1.0];

/// Emits atlas-textured triangles in clip space.
struct Painter<'a> {
    layout: Layout,
    atlas: &'a Atlas,
    out: Vec<UiVertex>,
}

impl Painter<'_> {
    fn clip(&self, x: f32, y: f32) -> [f32; 2] {
        [
            x / self.layout.width * 2.0 - 1.0,
            1.0 - y / self.layout.height * 2.0,
        ]
    }

    fn quad(&mut self, corners: [(f32, f32); 4], uv: [[f32; 2]; 4], color: [f32; 4]) {
        for i in [0, 1, 2, 0, 2, 3] {
            let (x, y) = corners[i];
            self.out.push(UiVertex {
                position: self.clip(x, y),
                uv: uv[i],
                color,
            });
        }
    }

    fn rect_uv(&mut self, r: Rect, u0: f32, v0: f32, u1: f32, v1: f32, color: [f32; 4]) {
        self.quad(
            [
                (r.x, r.y),
                (r.x + r.w, r.y),
                (r.x + r.w, r.y + r.h),
                (r.x, r.y + r.h),
            ],
            [[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
            color,
        );
    }

    fn sprite(&mut self, sprite: Sprite, r: Rect, color: [f32; 4]) {
        let g = self.atlas.region(sprite);
        self.rect_uv(r, g.u0, g.v0, g.u1, g.v1, color);
    }

    fn white(&mut self, r: Rect, color: [f32; 4]) {
        let g = self.atlas.region(Sprite::White);
        let (u, v) = ((g.u0 + g.u1) * 0.5, (g.v0 + g.v1) * 0.5);
        self.rect_uv(r, u, v, u, v, color);
    }

    fn frame(&mut self, r: Rect, t: f32, color: [f32; 4]) {
        self.white(Rect::new(r.x, r.y, r.w, t), color);
        self.white(Rect::new(r.x, r.y + r.h - t, r.w, t), color);
        self.white(Rect::new(r.x, r.y, t, r.h), color);
        self.white(Rect::new(r.x + r.w - t, r.y, t, r.h), color);
    }

    fn dim(&mut self) {
        let screen = Rect::new(0.0, 0.0, self.layout.width, self.layout.height);
        self.white(screen, [0.0, 0.0, 0.0, 0.55]);
    }

    /// Stretches a sprite keeping its border at the native GUI thickness, at
    /// whatever resolution the pack's image is.
    fn nine_slice(&mut self, sprite: Sprite, r: Rect, color: [f32; 4]) {
        let border = sprite.nine_slice();
        if border == 0 {
            self.sprite(sprite, r, color);
            return;
        }
        let region = self.atlas.region(sprite);
        let (native_w, _) = sprite.size();
        // Border in the packed image's texels and on screen.
        let texel_scale = region.width as f32 / native_w as f32;
        let bt = border as f32 * texel_scale;
        let bu = bt / region.width as f32 * (region.u1 - region.u0);
        let bv = bt / region.height as f32 * (region.v1 - region.v0);
        let bs = border as f32 * self.layout.gui;
        let xs = [r.x, r.x + bs, r.x + r.w - bs, r.x + r.w];
        let ys = [r.y, r.y + bs, r.y + r.h - bs, r.y + r.h];
        let us = [region.u0, region.u0 + bu, region.u1 - bu, region.u1];
        let vs = [region.v0, region.v0 + bv, region.v1 - bv, region.v1];
        for j in 0..3 {
            for i in 0..3 {
                self.rect_uv(
                    Rect::new(xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j]),
                    us[i],
                    vs[j],
                    us[i + 1],
                    vs[j + 1],
                    color,
                );
            }
        }
    }

    /// An isometric block icon filling `r`.
    fn item(&mut self, stack: ItemStack, r: Rect) {
        let id = stack.item.block_id();
        let top = block_color(id);
        let side = if id == 3 { block_color(2) } else { top };
        let shade = |c: [f32; 3], f: f32| [c[0] * f, c[1] * f, c[2] * f, 1.0];
        let g = self.atlas.region(Sprite::White);
        let (u, v) = ((g.u0 + g.u1) * 0.5, (g.v0 + g.v1) * 0.5);
        let uv = [[u, v]; 4];
        let (x, y, s) = (r.x, r.y, r.w.min(r.h));
        let cx = x + s * 0.5;
        let (q1, q2, q3) = (y + s * 0.25, y + s * 0.5, y + s * 0.75);
        self.quad(
            [(cx, y), (x + s, q1), (cx, q2), (x, q1)],
            uv,
            shade(top, 1.0),
        );
        self.quad(
            [(x, q1), (cx, q2), (cx, y + s), (x, q3)],
            uv,
            shade(side, 0.78),
        );
        self.quad(
            [(cx, q2), (x + s, q1), (x + s, q3), (cx, y + s)],
            uv,
            shade(side, 0.6),
        );
        if id == 3 {
            // A strip of grass over the dirt sides, as on the block's icon.
            let lip = s * 0.08;
            self.quad(
                [(x, q1), (cx, q2), (cx, q2 + lip), (x, q1 + lip)],
                uv,
                shade(top, 0.78),
            );
            self.quad(
                [(cx, q2), (x + s, q1), (x + s, q1 + lip), (cx, q2 + lip)],
                uv,
                shade(top, 0.6),
            );
        }
    }

    /// Stack size in the bottom-right of `cell`, omitted for one item.
    fn count(&mut self, stack: ItemStack, cell: Rect) {
        if stack.count <= 1 {
            return;
        }
        let text = stack.count.to_string();
        let g = self.layout.gui;
        let w = text.len() as f32 * ADVANCE * g;
        self.text(
            &text,
            cell.x + cell.w - w,
            cell.y + cell.h - 8.0 * g,
            WHITE,
            true,
        );
    }

    fn text_centered(&mut self, text: &str, cx: f32, y: f32, color: [f32; 4], shadow: bool) {
        let w = text.chars().count() as f32 * ADVANCE * self.layout.gui;
        self.text(text, cx - w * 0.5, y, color, shadow);
    }

    fn text(&mut self, text: &str, x: f32, y: f32, color: [f32; 4], shadow: bool) {
        let g = self.layout.gui;
        if shadow {
            let dark = [color[0] * 0.25, color[1] * 0.25, color[2] * 0.25, color[3]];
            self.glyphs(text, x + g, y + g, dark);
        }
        self.glyphs(text, x, y, color);
    }

    fn glyphs(&mut self, text: &str, x: f32, y: f32, color: [f32; 4]) {
        let g = self.layout.gui;
        let font = self.atlas.region(Sprite::Font);
        let cu = (font.u1 - font.u0) / 16.0;
        let cv = (font.v1 - font.v0) / 16.0;
        for (i, ch) in text.chars().enumerate() {
            let code = if ch.is_ascii() {
                ch as u32
            } else {
                u32::from(b'?')
            };
            if code == 32 {
                continue;
            }
            let (col, row) = ((code % 16) as f32, (code / 16) as f32);
            let u0 = font.u0 + col * cu;
            let v0 = font.v0 + row * cv;
            self.rect_uv(
                Rect::new(x + i as f32 * ADVANCE * g, y, 8.0 * g, 8.0 * g),
                u0,
                v0,
                u0 + cu,
                v0 + cv,
                color,
            );
        }
    }
}

/// Two forward presses this close together sprint, in milliseconds.
const DOUBLE_TAP_MILLIS: u128 = 300;

/// Horizontal advance of one glyph, in GUI pixels.
const ADVANCE: f32 = 7.0;

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 2340;
    const H: u32 = 1080;

    fn ui() -> (GameUi, Layout) {
        (GameUi::default(), Layout::new(W, H))
    }

    #[test]
    fn block_colours_match_the_terrain_shader() {
        let shader = include_str!("../render/shader.wgsl");
        for id in 1..=4 {
            let [r, g, b] = block_color(id);
            let literal = format!("vec3<f32>({r:.2}, {g:.2}, {b:.2})");
            assert!(shader.contains(&literal), "{literal}");
        }
    }

    #[test]
    fn dpad_moves_while_held_and_slides_between_buttons() {
        let (mut ui, l) = ui();
        let (x, y) = l.dpad_cell(DpadCell::Up).center();
        assert_eq!(ui.touch_start(1, x, y, &l), TouchOutcome::Handled);
        assert_eq!(ui.controls.movement(), (1.0, 0.0));
        // Diagonals appear while forward is held, and the finger can slide on.
        let (x, y) = l.dpad_cell(DpadCell::UpRight).center();
        assert!(ui.touch_move(1, x, y, &l));
        assert_eq!(ui.controls.movement(), (1.0, 1.0));
        let (x, y) = l.dpad_cell(DpadCell::Left).center();
        ui.touch_move(1, x, y, &l);
        assert_eq!(ui.controls.movement(), (0.0, -1.0));
        assert!(ui.touch_end(1, x, y, &l));
        assert_eq!(ui.controls.movement(), (0.0, 0.0));
    }

    #[test]
    fn double_tapping_forward_sprints_until_the_finger_lifts() {
        let (mut ui, l) = ui();
        let (x, y) = l.dpad_cell(DpadCell::Up).center();
        ui.touch_start(1, x, y, &l);
        assert!(!ui.controls.sprinting());
        ui.touch_end(1, x, y, &l);
        ui.touch_start(2, x, y, &l);
        assert!(ui.controls.sprinting());
        let (dx, dy) = l.dpad_cell(DpadCell::UpLeft).center();
        ui.touch_move(2, dx, dy, &l);
        assert!(ui.controls.sprinting(), "steering keeps the sprint");
        ui.touch_end(2, dx, dy, &l);
        assert!(!ui.controls.sprinting());
    }

    #[test]
    fn diagonals_are_not_tappable_without_forward() {
        let (mut ui, l) = ui();
        let (x, y) = l.dpad_cell(DpadCell::UpLeft).center();
        assert_eq!(ui.touch_start(1, x, y, &l), TouchOutcome::Unhandled);
    }

    #[test]
    fn the_centre_toggles_sneak_and_sliding_over_it_does_not() {
        let (mut ui, l) = ui();
        let (x, y) = l.dpad_cell(DpadCell::Sneak).center();
        ui.touch_start(1, x, y, &l);
        ui.touch_end(1, x, y, &l);
        assert!(ui.controls.sneaking());
        let (ux, uy) = l.dpad_cell(DpadCell::Down).center();
        ui.touch_start(2, ux, uy, &l);
        ui.touch_move(2, x, y, &l);
        ui.touch_end(2, x, y, &l);
        assert!(ui.controls.sneaking(), "sliding through kept the toggle");
        ui.touch_start(3, x, y, &l);
        assert!(!ui.controls.sneaking());
    }

    #[test]
    fn jump_is_held_with_a_second_finger_while_moving() {
        let (mut ui, l) = ui();
        let (dx, dy) = l.dpad_cell(DpadCell::Up).center();
        let (jx, jy) = l.jump().center();
        ui.touch_start(1, dx, dy, &l);
        ui.touch_start(2, jx, jy, &l);
        assert!(ui.controls.take_jump());
        assert!(ui.controls.take_jump(), "held");
        assert_eq!(ui.controls.movement(), (1.0, 0.0));
        ui.touch_end(2, jx, jy, &l);
        assert!(!ui.controls.take_jump());
        assert_eq!(ui.controls.movement(), (1.0, 0.0));
    }

    #[test]
    fn hotbar_taps_select_and_the_ellipsis_opens_the_inventory() {
        let (mut ui, l) = ui();
        let (x, y) = l.hotbar_cell(2).center();
        ui.touch_start(1, x, y, &l);
        assert_eq!(ui.inventory.selected(), 2);
        let (x, y) = l.hotbar_cell(9).center();
        ui.touch_start(2, x, y, &l);
        assert_eq!(ui.screen(), Screen::Inventory);
        assert!(ui.blocks_world());
        // Move stone from hotbar slot 1 to the grid and close.
        let (x, y) = l.inventory_cell(0).center();
        ui.touch_start(3, x, y, &l);
        let (x, y) = l.inventory_cell(20).center();
        ui.touch_start(4, x, y, &l);
        assert_eq!(ui.inventory.slot(0), None);
        let (x, y) = l.inventory_close().center();
        ui.touch_start(5, x, y, &l);
        assert_eq!(ui.screen(), Screen::Hud);
    }

    #[test]
    fn pause_opens_on_release_and_its_buttons_ask_the_app() {
        let (mut ui, l) = ui();
        let (x, y) = l.pause().center();
        ui.touch_start(1, x, y, &l);
        assert_eq!(ui.screen(), Screen::Hud, "opens on release, like a button");
        ui.touch_end(1, x, y, &l);
        assert!(ui.paused());
        let n = ui.pause_buttons().len();
        let (x, y) = l.pause_button(1, n).center();
        assert_eq!(
            ui.touch_start(2, x, y, &l),
            TouchOutcome::Request(Request::StartBenchmark)
        );
        assert_eq!(ui.screen(), Screen::Hud);
        ui.open(Screen::Pause);
        let (x, y) = l.pause_button(2, n).center();
        assert_eq!(
            ui.touch_start(3, x, y, &l),
            TouchOutcome::Request(Request::StartSweep)
        );
        ui.open(Screen::Pause);
        let (x, y) = l.pause_button(0, n).center();
        ui.touch_start(4, x, y, &l);
        assert_eq!(ui.screen(), Screen::Hud);
    }

    #[test]
    fn keyboard_actions_drive_the_same_ui() {
        let (mut ui, _) = ui();
        ui.action(Action::Hotbar(3), true, false);
        assert_eq!(ui.inventory.held().unwrap().item.block_id(), 4);
        ui.action(Action::Inventory, true, false);
        assert_eq!(ui.screen(), Screen::Inventory);
        ui.action(Action::Forward, true, false);
        assert_eq!(ui.controls.movement(), (0.0, 0.0), "screens block movement");
        ui.action(Action::Inventory, true, false);
        ui.action(Action::Pause, true, false);
        assert!(ui.paused());
        ui.action(Action::Pause, true, false);
        assert!(!ui.paused());
        ui.action(Action::Forward, true, false);
        assert_eq!(ui.controls.movement(), (1.0, 0.0));
        assert_eq!(
            ui.action(Action::Benchmark, true, false),
            Some(Request::StartBenchmark)
        );
    }

    #[test]
    fn the_look_area_is_left_to_the_world() {
        let (mut ui, l) = ui();
        assert_eq!(
            ui.touch_start(1, l.width * 0.6, l.height * 0.4, &l),
            TouchOutcome::Unhandled
        );
        assert!(!ui.touch_move(1, 0.0, 0.0, &l));
        assert!(!ui.touch_end(1, 0.0, 0.0, &l));
    }

    #[test]
    fn every_screen_builds_on_screen_geometry() {
        let (mut ui, _) = ui();
        for screen in [Screen::Hud, Screen::Inventory, Screen::Pause] {
            ui.open(screen);
            let vertices = ui.build(W, H);
            assert!(!vertices.is_empty());
            assert_eq!(vertices.len() % 3, 0);
            for v in &vertices {
                assert!((-1.0..=1.0).contains(&v.position[0]), "{screen:?} {v:?}");
                assert!((-1.0..=1.0).contains(&v.position[1]), "{screen:?} {v:?}");
                assert!((0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]));
            }
        }
    }

    #[test]
    fn switching_packs_mid_game_keeps_state_and_bumps_both_revisions() {
        let (mut ui, _) = ui();
        ui.inventory.select(2);
        let (r, a) = (ui.revision(), ui.atlas_revision());
        let mut layer = sprites::PackLayer::default();
        layer
            .textures
            .insert("textures/ui/hotbar_0".into(), sprites::Image::new(40, 44));
        ui.set_textures(UiTextures {
            layers: vec![layer],
        });
        assert!(ui.revision() > r && ui.atlas_revision() > a);
        assert_eq!(ui.inventory.selected(), 2);
        assert_eq!(ui.atlas().region(Sprite::HotbarSlot(0)).width, 40);
    }
}
