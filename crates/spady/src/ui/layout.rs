//! Where every control sits, in physical pixels, shared by drawing and hit
//! testing so a button is always tapped where it is drawn.
//!
//! Sizes are Bedrock's GUI pixels times an integer [`gui_scale`]: the classic
//! hotbar's 20x22 cells with 1-pixel caps and a 24x24 selection frame, the
//! hotbar's extra 20x22 open-inventory cell, the pocket inventory's 28x28
//! cells, and an 18x18 top strip button. The touch D-pad follows Bedrock's
//! D-pad scheme: forward/back/left/right around a centre sneak button, with
//! forward-left and forward-right appearing while forward is held, and jump on
//! the bottom right. Its square is 49.68% of the screen height centred at 12%
//! of the width and 75% of the height, the default Cinnabar measures for
//! Bedrock; jump mirrors the D-pad's centre cell.

/// A rectangle in physical pixels, origin top-left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    #[must_use]
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[must_use]
    pub fn contains(self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }

    #[must_use]
    pub fn inset(self, by: f32) -> Self {
        Self::new(
            self.x + by,
            self.y + by,
            self.w - 2.0 * by,
            self.h - 2.0 * by,
        )
    }

    #[must_use]
    pub fn center(self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }
}

/// Integer GUI scale for a screen: `clamp(min(W/376, H/250), 1, 8)`, the rule
/// Cinnabar uses for Bedrock layouts. 2340x1080 gives 4 (585x270 GUI pixels).
#[must_use]
pub fn gui_scale(width: u32, height: u32) -> f32 {
    (width / 376).min(height / 250).clamp(1, 8) as f32
}

/// The D-pad's seven buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DpadCell {
    UpLeft,
    Up,
    UpRight,
    Left,
    Sneak,
    Right,
    Down,
}

impl DpadCell {
    pub const ALL: [DpadCell; 7] = [
        DpadCell::UpLeft,
        DpadCell::Up,
        DpadCell::UpRight,
        DpadCell::Left,
        DpadCell::Sneak,
        DpadCell::Right,
        DpadCell::Down,
    ];

    fn grid(self) -> (f32, f32) {
        match self {
            DpadCell::UpLeft => (0.0, 0.0),
            DpadCell::Up => (1.0, 0.0),
            DpadCell::UpRight => (2.0, 0.0),
            DpadCell::Left => (0.0, 1.0),
            DpadCell::Sneak => (1.0, 1.0),
            DpadCell::Right => (2.0, 1.0),
            DpadCell::Down => (1.0, 2.0),
        }
    }

    /// Diagonals only exist while forward is held.
    #[must_use]
    pub fn is_diagonal(self) -> bool {
        matches!(self, DpadCell::UpLeft | DpadCell::UpRight)
    }
}

/// A control on the in-game touch HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HudControl {
    Dpad(DpadCell),
    Jump,
    Pause,
    Hotbar(u8),
    OpenInventory,
}

/// A tap on the inventory screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InventoryHit {
    /// Inventory slot index (`0..9` hotbar, `9..36` grid).
    Slot(usize),
    Close,
    /// Somewhere on the panel that is not a control.
    Panel,
    /// Outside the panel.
    Outside,
}

/// A pause menu button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseButton {
    Resume,
    FpsTest,
    Sweep,
    Quit,
}

impl PauseButton {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            PauseButton::Resume => "Back to Game",
            PauseButton::FpsTest => "FPS Test",
            PauseButton::Sweep => "Settings Sweep",
            PauseButton::Quit => "Quit Game",
        }
    }
}

/// Inventory cell pitch in GUI pixels (Bedrock pocket: 28x28 cells).
pub const CELL: f32 = 28.0;
const PANEL_PAD: f32 = 7.0;
const HEADER: f32 = 22.0;
const ROW_GAP: f32 = 4.0;
const BUTTON_W: f32 = 200.0;
const BUTTON_H: f32 = 20.0;
const BUTTON_GAP: f32 = 4.0;

/// Layout for one screen size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub width: f32,
    pub height: f32,
    /// Physical pixels per GUI pixel.
    pub gui: f32,
}

impl Layout {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1) as f32,
            height: height.max(1) as f32,
            gui: gui_scale(width, height),
        }
    }

    fn snap(&self, v: f32) -> f32 {
        v.round()
    }

    /// The D-pad's whole square.
    #[must_use]
    pub fn dpad(&self) -> Rect {
        let side = self.snap(self.height * 0.4968);
        let margin = 2.0 * self.gui;
        let x = (self.width * 0.12 - side * 0.5).max(margin);
        let y = (self.height * 0.75 - side * 0.5).min(self.height - side - margin);
        Rect::new(self.snap(x), self.snap(y), side, side)
    }

    /// One D-pad cell, the full touch area of that button.
    #[must_use]
    pub fn dpad_cell(&self, cell: DpadCell) -> Rect {
        let pad = self.dpad();
        let size = pad.w / 3.0;
        let (gx, gy) = cell.grid();
        Rect::new(pad.x + gx * size, pad.y + gy * size, size, size)
    }

    /// Which D-pad cell a point is over. Diagonals count only when
    /// `diagonals` is set, as Bedrock shows them only while moving forward.
    #[must_use]
    pub fn dpad_cell_at(&self, x: f32, y: f32, diagonals: bool) -> Option<DpadCell> {
        DpadCell::ALL
            .into_iter()
            .filter(|c| diagonals || !c.is_diagonal())
            .find(|c| self.dpad_cell(*c).contains(x, y))
    }

    #[must_use]
    pub fn jump(&self) -> Rect {
        let cell = self.dpad_cell(DpadCell::Sneak);
        let x =
            (self.width - cell.center().0 - cell.w * 0.5).min(self.width - cell.w - 2.0 * self.gui);
        Rect::new(self.snap(x), cell.y, cell.w, cell.h)
    }

    /// The top strip's pause button, 18x18 GUI pixels, top-centred at y = 3.
    #[must_use]
    pub fn pause(&self) -> Rect {
        let size = 18.0 * self.gui;
        Rect::new(
            self.snap((self.width - size) * 0.5),
            3.0 * self.gui,
            size,
            size,
        )
    }

    /// Whole hotbar panel: start cap, nine 20x22 cells, the 20x22 inventory
    /// cell and the end cap (202x22 GUI pixels), bottom-centred and lifted one
    /// GUI pixel so the 24x24 selection frame stays on screen.
    #[must_use]
    pub fn hotbar(&self) -> Rect {
        let w = 202.0 * self.gui;
        let h = 22.0 * self.gui;
        Rect::new(
            self.snap((self.width - w) * 0.5),
            self.height - h - self.gui,
            w,
            h,
        )
    }

    /// Hotbar cell `index` in `0..9`; index 9 is the open-inventory cell.
    #[must_use]
    pub fn hotbar_cell(&self, index: usize) -> Rect {
        let bar = self.hotbar();
        Rect::new(
            bar.x + (1.0 + 20.0 * index as f32) * self.gui,
            bar.y,
            20.0 * self.gui,
            bar.h,
        )
    }

    /// The 24x24 selection frame around hotbar cell `index`.
    #[must_use]
    pub fn hotbar_selection(&self, index: usize) -> Rect {
        let cell = self.hotbar_cell(index);
        Rect::new(
            cell.x - 2.0 * self.gui,
            cell.y - 1.0 * self.gui,
            24.0 * self.gui,
            24.0 * self.gui,
        )
    }

    /// Which HUD control a touch landed on. `diagonals` as for
    /// [`Self::dpad_cell_at`].
    #[must_use]
    pub fn hud_hit(&self, x: f32, y: f32, diagonals: bool) -> Option<HudControl> {
        if self.pause().contains(x, y) {
            return Some(HudControl::Pause);
        }
        if self.hotbar().contains(x, y) {
            for index in 0..10 {
                if self.hotbar_cell(index).contains(x, y) {
                    return Some(if index == 9 {
                        HudControl::OpenInventory
                    } else {
                        HudControl::Hotbar(index as u8)
                    });
                }
            }
        }
        if self.jump().contains(x, y) {
            return Some(HudControl::Jump);
        }
        self.dpad_cell_at(x, y, diagonals).map(HudControl::Dpad)
    }

    /// The inventory panel.
    #[must_use]
    pub fn inventory_panel(&self) -> Rect {
        let w = (PANEL_PAD * 2.0 + CELL * 9.0) * self.gui;
        let h = (HEADER + CELL * 3.0 + ROW_GAP + CELL + PANEL_PAD) * self.gui;
        Rect::new(
            self.snap((self.width - w) * 0.5),
            self.snap((self.height - h) * 0.5),
            w,
            h,
        )
    }

    /// Cell of inventory slot `slot` (`0..9` hotbar row, `9..36` grid).
    #[must_use]
    pub fn inventory_cell(&self, slot: usize) -> Rect {
        let panel = self.inventory_panel();
        let (row, col) = if slot < 9 {
            (None, slot)
        } else {
            (Some((slot - 9) / 9), (slot - 9) % 9)
        };
        let y = match row {
            Some(r) => HEADER + CELL * r as f32,
            None => HEADER + CELL * 3.0 + ROW_GAP,
        };
        Rect::new(
            panel.x + (PANEL_PAD + CELL * col as f32) * self.gui,
            panel.y + y * self.gui,
            CELL * self.gui,
            CELL * self.gui,
        )
    }

    #[must_use]
    pub fn inventory_close(&self) -> Rect {
        let panel = self.inventory_panel();
        let size = 16.0 * self.gui;
        Rect::new(
            panel.x + panel.w - size - 4.0 * self.gui,
            panel.y + 4.0 * self.gui,
            size,
            size,
        )
    }

    #[must_use]
    pub fn inventory_hit(&self, x: f32, y: f32) -> InventoryHit {
        if self.inventory_close().contains(x, y) {
            return InventoryHit::Close;
        }
        if let Some(slot) = (0..36).find(|s| self.inventory_cell(*s).contains(x, y)) {
            return InventoryHit::Slot(slot);
        }
        if self.inventory_panel().contains(x, y) {
            InventoryHit::Panel
        } else {
            InventoryHit::Outside
        }
    }

    /// The pause panel for `buttons` buttons.
    #[must_use]
    pub fn pause_panel(&self, buttons: usize) -> Rect {
        let w = (BUTTON_W + 20.0) * self.gui;
        let h = (HEADER + 4.0 + buttons as f32 * (BUTTON_H + BUTTON_GAP) + 6.0) * self.gui;
        Rect::new(
            self.snap((self.width - w) * 0.5),
            self.snap((self.height - h) * 0.5),
            w,
            h,
        )
    }

    #[must_use]
    pub fn pause_button(&self, index: usize, buttons: usize) -> Rect {
        let panel = self.pause_panel(buttons);
        Rect::new(
            panel.x + 10.0 * self.gui,
            panel.y + (HEADER + 4.0 + index as f32 * (BUTTON_H + BUTTON_GAP)) * self.gui,
            BUTTON_W * self.gui,
            BUTTON_H * self.gui,
        )
    }

    #[must_use]
    pub fn pause_hit(&self, x: f32, y: f32, buttons: &[PauseButton]) -> Option<PauseButton> {
        buttons
            .iter()
            .enumerate()
            .find(|(i, _)| self.pause_button(*i, buttons.len()).contains(x, y))
            .map(|(_, b)| *b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHONES: [(u32, u32); 4] = [(2340, 1080), (1280, 720), (2400, 1080), (800, 480)];

    fn overlap(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
    }

    fn inside(r: Rect, l: &Layout) -> bool {
        r.x >= 0.0 && r.y >= 0.0 && r.x + r.w <= l.width && r.y + r.h <= l.height
    }

    #[test]
    fn galaxy_s23_landscape_uses_gui_scale_four() {
        assert_eq!(gui_scale(2340, 1080), 4.0);
        let l = Layout::new(2340, 1080);
        // 202x22 GUI pixels of hotbar at 4x.
        assert_eq!(l.hotbar().w, 808.0);
        assert_eq!(l.hotbar().h, 88.0);
        assert_eq!(l.hotbar_selection(0).w, 96.0);
        assert_eq!(l.pause().w, 72.0);
        assert_eq!(l.inventory_cell(0).w, 112.0);
        assert_eq!(gui_scale(100, 100), 1.0);
    }

    #[test]
    fn every_control_is_on_screen_and_controls_do_not_overlap() {
        for (w, h) in PHONES {
            let l = Layout::new(w, h);
            let mut rects = vec![l.pause(), l.hotbar(), l.jump(), l.dpad()];
            for r in &rects {
                assert!(inside(*r, &l), "{w}x{h}: {r:?}");
            }
            for i in 0..rects.len() {
                for j in i + 1..rects.len() {
                    assert!(!overlap(rects[i], rects[j]), "{w}x{h}: {i} and {j}");
                }
            }
            rects.clear();
            assert!(inside(l.inventory_panel(), &l), "{w}x{h}");
            assert!(inside(l.pause_panel(4), &l), "{w}x{h}");
        }
    }

    #[test]
    fn hit_tests_find_the_control_drawn_at_each_point() {
        for (w, h) in PHONES {
            let l = Layout::new(w, h);
            let at = |r: Rect| r.center();
            let (x, y) = at(l.pause());
            assert_eq!(l.hud_hit(x, y, false), Some(HudControl::Pause));
            let (x, y) = at(l.jump());
            assert_eq!(l.hud_hit(x, y, false), Some(HudControl::Jump));
            for i in 0..9 {
                let (x, y) = at(l.hotbar_cell(i));
                assert_eq!(l.hud_hit(x, y, false), Some(HudControl::Hotbar(i as u8)));
            }
            let (x, y) = at(l.hotbar_cell(9));
            assert_eq!(l.hud_hit(x, y, false), Some(HudControl::OpenInventory));
            for cell in DpadCell::ALL {
                let (x, y) = at(l.dpad_cell(cell));
                let expected = (!cell.is_diagonal()).then_some(HudControl::Dpad(cell));
                assert_eq!(l.hud_hit(x, y, false), expected, "{cell:?}");
                assert_eq!(l.hud_hit(x, y, true), Some(HudControl::Dpad(cell)));
            }
            // The middle of the screen is free for looking around.
            assert_eq!(l.hud_hit(l.width * 0.5, l.height * 0.5, true), None);
        }
    }

    #[test]
    fn inventory_slots_are_a_nine_by_three_grid_above_the_hotbar_row() {
        let l = Layout::new(2340, 1080);
        let first_grid = l.inventory_cell(9);
        let hotbar = l.inventory_cell(0);
        assert!(hotbar.y > l.inventory_cell(35).y);
        assert_eq!(first_grid.x, hotbar.x);
        assert_eq!(l.inventory_cell(17).y, first_grid.y);
        assert_eq!(l.inventory_cell(18).y, first_grid.y + first_grid.h);
        for slot in 0..36 {
            let (x, y) = l.inventory_cell(slot).center();
            assert_eq!(l.inventory_hit(x, y), InventoryHit::Slot(slot));
        }
        let (x, y) = l.inventory_close().center();
        assert_eq!(l.inventory_hit(x, y), InventoryHit::Close);
        assert_eq!(l.inventory_hit(1.0, 1.0), InventoryHit::Outside);
        assert!(!overlap(l.inventory_close(), l.inventory_cell(17)));
    }

    #[test]
    fn pause_buttons_hit_where_drawn() {
        let l = Layout::new(2340, 1080);
        let buttons = [
            PauseButton::Resume,
            PauseButton::FpsTest,
            PauseButton::Sweep,
        ];
        for (i, b) in buttons.iter().enumerate() {
            let (x, y) = l.pause_button(i, 3).center();
            assert_eq!(l.pause_hit(x, y, &buttons), Some(*b));
        }
        assert_eq!(l.pause_hit(0.0, 0.0, &buttons), None);
    }
}
