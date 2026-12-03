//! Where every control sits, in physical pixels, shared by drawing and hit
//! testing so a button is always tapped where it is drawn.
//!
//! Sizes are Bedrock's GUI pixels times an integer [`gui_scale`]. The numbers
//! below were measured off Bedrock running on a 2340x1080 phone (GUI scale 5,
//! a 468x216 GUI-pixel screen), so on that screen every panel, slot, tab and
//! button lands on the same pixel as in Bedrock; other screens centre the
//! same layout and scale it.
//!
//! * The touch HUD's joystick scheme: a joystick bottom-left, jump, sneak and
//!   use in a column on the right with sprint and attack beside them, four
//!   small buttons along the top, the crosshair and the hotbar. Touch controls
//!   are positioned in "S23 pixels" scaled by `gui / 5`.
//! * The D-pad scheme, kept as an option: forward/back/left/right around a
//!   centre sneak button, diagonals while forward is held, jump on the right.
//! * The Classic inventory: a creative panel with category tabs on the left,
//!   the survival inventory (armor, player, 2x2 crafting, 9x3 grid, hotbar
//!   row) on the right, 18-pixel slots.
//! * The Pocket inventory: a tab column on the left, a 6-column inventory
//!   panel, an armor panel with the player, a button column on the right and
//!   the hotbar in its own frame, 28-pixel slots.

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

    #[must_use]
    pub fn right(self) -> f32 {
        self.x + self.w
    }

    #[must_use]
    pub fn bottom(self) -> f32 {
        self.y + self.h
    }

    #[must_use]
    pub fn intersect(self, other: Rect) -> Option<Rect> {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        (x1 > x0 && y1 > y0).then(|| Rect::new(x0, y0, x1 - x0, y1 - y0))
    }
}

/// Integer GUI scale for a screen. 2340x1080 gives 5, Bedrock's own scale on
/// that phone (468x216 GUI pixels); 1280x720 gives 3.
#[must_use]
pub fn gui_scale(width: u32, height: u32) -> f32 {
    (width / 376).min(height / 210).clamp(1, 8) as f32
}

/// Maps GUI coordinates (as measured on the 468x216 reference screen) to
/// physical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub ox: f32,
    pub oy: f32,
    /// Physical pixels per GUI pixel.
    pub s: f32,
}

impl Frame {
    #[must_use]
    pub fn r(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        let x0 = (self.ox + x * self.s).round();
        let y0 = (self.oy + y * self.s).round();
        let x1 = (self.ox + (x + w) * self.s).round();
        let y1 = (self.oy + (y + h) * self.s).round();
        Rect::new(x0, y0, x1 - x0, y1 - y0)
    }

    #[must_use]
    pub fn x(&self, x: f32) -> f32 {
        (self.ox + x * self.s).round()
    }

    #[must_use]
    pub fn y(&self, y: f32) -> f32 {
        (self.oy + y * self.s).round()
    }
}

/// Bedrock's "Inventory" setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InventoryMode {
    #[default]
    Classic,
    Pocket,
}

/// Bedrock's touch control scheme.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControlScheme {
    #[default]
    Joystick,
    Dpad,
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

/// The big buttons on the right of the joystick scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TouchButton {
    Jump,
    Sneak,
    Sprint,
    Attack,
    Use,
}

impl TouchButton {
    pub const ALL: [TouchButton; 5] = [
        TouchButton::Jump,
        TouchButton::Sneak,
        TouchButton::Sprint,
        TouchButton::Attack,
        TouchButton::Use,
    ];
}

/// The small buttons along the top of the HUD, left to right.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TopButton {
    Perspective,
    Emote,
    Chat,
    Menu,
}

impl TopButton {
    pub const ALL: [TopButton; 4] = [
        TopButton::Perspective,
        TopButton::Emote,
        TopButton::Chat,
        TopButton::Menu,
    ];
}

/// A control on the in-game touch HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HudControl {
    Joystick,
    Dpad(DpadCell),
    Touch(TouchButton),
    Top(TopButton),
    Hotbar(u8),
    OpenInventory,
}

/// A creative category, as on Bedrock's creative tabs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Category {
    Construction,
    Equipment,
    Items,
    Nature,
    /// Every item, with the search field.
    #[default]
    All,
}

impl Category {
    pub const TABS: [Category; 5] = [
        Category::Construction,
        Category::Equipment,
        Category::Items,
        Category::Nature,
        Category::All,
    ];

    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Category::Construction => "Construction",
            Category::Equipment => "Equipment",
            Category::Items => "Items",
            Category::Nature => "Nature",
            Category::All => "All items",
        }
    }
}

/// The tabs along the top of the Classic screen's right panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClassicTab {
    RecipeBook,
    #[default]
    Inventory,
    Crafting,
}

impl ClassicTab {
    pub const ALL: [ClassicTab; 3] = [
        ClassicTab::RecipeBook,
        ClassicTab::Inventory,
        ClassicTab::Crafting,
    ];
}

/// What the Pocket screen's left panel shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PocketLeft {
    Creative(Category),
    #[default]
    Inventory,
}

impl PocketLeft {
    /// The tab column, top to bottom.
    pub const TABS: [PocketLeft; 6] = [
        PocketLeft::Creative(Category::All),
        PocketLeft::Creative(Category::Construction),
        PocketLeft::Creative(Category::Equipment),
        PocketLeft::Creative(Category::Items),
        PocketLeft::Creative(Category::Nature),
        PocketLeft::Inventory,
    ];
}

/// What the Pocket screen's right panel shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PocketRight {
    Crafting,
    #[default]
    Armor,
}

/// A slot on an inventory screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotRef {
    /// Player inventory slot (`0..9` hotbar, `9..36` grid).
    Inv(usize),
    /// Crafting grid slot (`0..4` for 2x2, `0..9` for 3x3).
    Craft(usize),
    CraftResult,
    /// Helmet, chestplate, leggings, boots.
    Armor(usize),
    Offhand,
    /// The `n`th entry of the visible creative list.
    Creative(usize),
}

/// A tap on an inventory screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenHit {
    Slot(SlotRef),
    Category(Category),
    Classic(ClassicTab),
    PocketLeft(PocketLeft),
    PocketRight(PocketRight),
    Close,
    Help,
    Fullscreen,
    Search,
    /// The creative item area outside any cell (where stacks are destroyed).
    CreativeArea,
    /// Somewhere on a panel that is not a control.
    Panel,
    /// Outside every panel.
    Outside,
}

/// A pause menu button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseButton {
    Resume,
    Settings,
    FpsTest,
    Sweep,
    Quit,
}

impl PauseButton {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            PauseButton::Resume => "Resume Game",
            PauseButton::Settings => "Settings",
            PauseButton::FpsTest => "FPS Test",
            PauseButton::Sweep => "Settings Sweep",
            PauseButton::Quit => "Quit Game",
        }
    }
}

/// A control on the settings screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsHit {
    Inventory(InventoryMode),
    Scheme(ControlScheme),
    Done,
}

// Classic screen, in reference GUI pixels.
const CLASSIC_X: f32 = 71.0;
const CLASSIC_Y: f32 = 2.0;
const CLASSIC_W: f32 = 326.0;
const CLASSIC_H: f32 = 189.0;
// Pocket screen.
const POCKET_X: f32 = 2.0;
const POCKET_Y: f32 = 2.0;
const POCKET_W: f32 = 464.0;
const POCKET_H: f32 = 214.0;

/// Slot pitch of the Classic screen.
pub const CLASSIC_CELL: f32 = 18.0;
/// Slot pitch of the Pocket screen.
pub const POCKET_CELL: f32 = 28.0;
/// Columns of the Classic creative grid and rows it shows.
pub const CLASSIC_CREATIVE_COLS: usize = 7;
pub const CLASSIC_CREATIVE_ROWS: usize = 7;
/// Columns of the Pocket inventory panel.
pub const POCKET_COLS: usize = 6;

const BUTTON_W: f32 = 200.0;
const BUTTON_H: f32 = 20.0;
const BUTTON_GAP: f32 = 4.0;
const HEADER: f32 = 24.0;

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

    /// `v` reference pixels (measured at 2340x1080, GUI scale 5) on this
    /// screen.
    fn ref_px(&self, v: f32) -> f32 {
        (v * self.gui / 5.0).round()
    }

    // ----- touch HUD -------------------------------------------------------

    /// A top strip button: 18x18 art at four pixels a texel on the reference
    /// screen, 4 pixels apart, 4 from the top, centred as a group.
    #[must_use]
    pub fn top_button(&self, button: TopButton) -> Rect {
        let size = self.ref_px(72.0);
        let gap = self.ref_px(4.0);
        let index = TopButton::ALL.iter().position(|b| *b == button).unwrap() as f32;
        let total = 4.0 * size + 3.0 * gap;
        let x0 = ((self.width - total) * 0.5).round();
        Rect::new(x0 + index * (size + gap), self.ref_px(4.0), size, size)
    }

    /// The joystick's base square.
    #[must_use]
    pub fn joystick(&self) -> Rect {
        let size = self.ref_px(360.0);
        Rect::new(
            self.ref_px(171.0),
            self.height - self.ref_px(666.0),
            size,
            size,
        )
    }

    /// Side of the joystick knob.
    #[must_use]
    pub fn knob_size(&self) -> f32 {
        self.ref_px(180.0)
    }

    /// Where a finger grabs the joystick: the base plus a margin, as
    /// Bedrock's touch area is larger than the drawing.
    #[must_use]
    pub fn joystick_zone(&self) -> Rect {
        let base = self.joystick();
        let m = self.ref_px(110.0);
        let x = (base.x - m).max(0.0);
        let y = (base.y - m).max(self.top_button(TopButton::Menu).bottom());
        let bottom = (base.bottom() + m).min(self.hotbar().y);
        let right = (base.right() + m).min(self.hotbar().x);
        Rect::new(x, y, right - x, bottom - y)
    }

    /// One of the big touch buttons (joystick scheme).
    #[must_use]
    pub fn touch_button(&self, button: TouchButton) -> Rect {
        let size = self.ref_px(150.0);
        let (from_right, from_bottom) = match button {
            TouchButton::Jump => (250.0, 723.0),
            TouchButton::Sneak => (250.0, 507.0),
            TouchButton::Use => (250.0, 291.0),
            TouchButton::Sprint => (484.0, 614.0),
            TouchButton::Attack => (484.0, 399.0),
        };
        Rect::new(
            self.width - self.ref_px(from_right),
            self.height - self.ref_px(from_bottom),
            size,
            size,
        )
    }

    /// The D-pad's whole square (D-pad scheme): 49.68% of the screen height
    /// centred at 12% of the width and 75% of the height.
    #[must_use]
    pub fn dpad(&self) -> Rect {
        let margin = 2.0 * self.gui;
        // On short wide screens the hotbar would reach under the pad.
        let side = (self.height * 0.4968)
            .min(self.hotbar().x - 2.0 * margin)
            .round();
        let x = (self.width * 0.12 - side * 0.5).max(margin);
        let y = (self.height * 0.75 - side * 0.5).min(self.height - side - margin);
        Rect::new(x.round(), y.round(), side, side)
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

    /// The D-pad scheme's jump button, mirroring the D-pad's centre cell.
    #[must_use]
    pub fn dpad_jump(&self) -> Rect {
        let cell = self.dpad_cell(DpadCell::Sneak);
        let x =
            (self.width - cell.center().0 - cell.w * 0.5).min(self.width - cell.w - 2.0 * self.gui);
        Rect::new(x.round(), cell.y, cell.w, cell.h)
    }

    /// Whole hotbar: start cap, nine 20x22 cells, the 20x22 inventory cell
    /// and the end cap (202x22 GUI pixels), bottom-centred.
    #[must_use]
    pub fn hotbar(&self) -> Rect {
        let w = 202.0 * self.gui;
        let h = 22.0 * self.gui;
        Rect::new(
            ((self.width - w) * 0.5).round(),
            self.height - (23.6 * self.gui).round(),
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

    /// The 9x9 crosshair, centred.
    #[must_use]
    pub fn crosshair(&self) -> Rect {
        let size = 9.0 * self.gui;
        Rect::new(
            ((self.width - size) * 0.5).round(),
            ((self.height - size) * 0.5).round(),
            size,
            size,
        )
    }

    /// Which HUD control a touch landed on.
    #[must_use]
    pub fn hud_hit(
        &self,
        x: f32,
        y: f32,
        scheme: ControlScheme,
        diagonals: bool,
    ) -> Option<HudControl> {
        for button in TopButton::ALL {
            if self.top_button(button).contains(x, y) {
                return Some(HudControl::Top(button));
            }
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
        match scheme {
            ControlScheme::Joystick => {
                for button in TouchButton::ALL {
                    if self.touch_button(button).contains(x, y) {
                        return Some(HudControl::Touch(button));
                    }
                }
                self.joystick_zone()
                    .contains(x, y)
                    .then_some(HudControl::Joystick)
            }
            ControlScheme::Dpad => {
                if self.dpad_jump().contains(x, y) {
                    return Some(HudControl::Touch(TouchButton::Jump));
                }
                self.dpad_cell_at(x, y, diagonals).map(HudControl::Dpad)
            }
        }
    }

    // ----- Classic inventory --------------------------------------------

    /// The Classic screen's frame: its 326x189 box centred, a little above
    /// the middle as on Bedrock.
    #[must_use]
    pub fn classic(&self) -> Frame {
        let s = self.gui;
        let (wg, hg) = (self.width / s, self.height / s);
        let left = ((wg - CLASSIC_W) * 0.5).floor();
        let top = ((hg - 22.0 - CLASSIC_H) * 0.5).floor().max(0.0);
        Frame {
            ox: (left - CLASSIC_X) * s,
            oy: (top - CLASSIC_Y) * s,
            s,
        }
    }

    /// A creative category tab of the Classic screen (25x26, its bottom
    /// under the panel's top edge).
    #[must_use]
    pub fn classic_category_tab(&self, category: Category) -> Rect {
        let f = self.classic();
        let x = match category {
            Category::Construction => 71.0,
            Category::Equipment => 96.0,
            Category::Items => 121.0,
            Category::Nature => 146.0,
            Category::All => 192.0,
        };
        f.r(x, 2.0, 25.0, 26.0)
    }

    #[must_use]
    pub fn classic_left_panel(&self) -> Rect {
        self.classic().r(71.0, 25.0, 146.0, 166.0)
    }

    #[must_use]
    pub fn classic_right_panel(&self) -> Rect {
        self.classic().r(221.0, 25.0, 176.0, 166.0)
    }

    /// The dark strip the right panel's tabs sit on.
    #[must_use]
    pub fn classic_tab_strip(&self) -> Rect {
        self.classic().r(271.0, 2.0, 126.0, 26.0)
    }

    #[must_use]
    pub fn classic_tab(&self, tab: ClassicTab) -> Rect {
        let x = match tab {
            ClassicTab::RecipeBook => 279.0,
            ClassicTab::Inventory => 306.0,
            ClassicTab::Crafting => 332.0,
        };
        self.classic().r(x, 6.0, 25.0, 18.0)
    }

    #[must_use]
    pub fn classic_help(&self) -> Rect {
        self.classic().r(361.0, 5.0, 15.0, 18.0)
    }

    #[must_use]
    pub fn classic_close(&self) -> Rect {
        self.classic().r(376.0, 5.0, 17.0, 18.0)
    }

    #[must_use]
    pub fn classic_search(&self) -> Rect {
        self.classic().r(77.0, 44.0, 134.0, 16.0)
    }

    /// The creative grid's area, cells and scrollbar.
    #[must_use]
    pub fn classic_creative_area(&self) -> Rect {
        self.classic().r(77.0, 62.0, 134.0, 123.0)
    }

    /// Creative cell `n` (row-major, 7 columns); rows past the area are
    /// clipped by the painter, as Bedrock's list scrolls.
    #[must_use]
    pub fn classic_creative_cell(&self, n: usize) -> Rect {
        let (col, row) = (n % CLASSIC_CREATIVE_COLS, n / CLASSIC_CREATIVE_COLS);
        self.classic().r(
            78.0 + CLASSIC_CELL * col as f32,
            62.0 + CLASSIC_CELL * row as f32,
            CLASSIC_CELL,
            CLASSIC_CELL,
        )
    }

    /// The Classic screen's slots: inventory, armor, offhand, 2x2 crafting
    /// (or 3x3 on the crafting tab) and the result.
    #[must_use]
    pub fn classic_slot(&self, slot: SlotRef, tab: ClassicTab) -> Option<Rect> {
        let f = self.classic();
        let c = CLASSIC_CELL;
        let r = |x: f32, y: f32| Some(f.r(x, y, c, c));
        let crafting = tab == ClassicTab::Crafting;
        match slot {
            SlotRef::Inv(i) if i < 9 => r(228.0 + c * i as f32, 168.0),
            SlotRef::Inv(i) if i < 36 => {
                let (row, col) = ((i - 9) / 9, (i - 9) % 9);
                r(228.0 + c * col as f32, 111.0 + c * row as f32)
            }
            SlotRef::Armor(i) if i < 4 && !crafting => r(228.0, 32.0 + c * i as f32),
            SlotRef::Offhand if !crafting => r(300.0, 86.0),
            SlotRef::Craft(i) if !crafting && i < 4 => {
                r(317.0 + c * (i % 2) as f32, 43.0 + c * (i / 2) as f32)
            }
            SlotRef::Craft(i) if crafting && i < 9 => {
                r(256.0 + c * (i % 3) as f32, 46.0 + c * (i / 3) as f32)
            }
            SlotRef::CraftResult if crafting => Some(f.r(342.0, 60.0, 26.0, 26.0)),
            SlotRef::CraftResult => r(373.0, 51.0),
            _ => None,
        }
    }

    /// The player preview's black box (survival inventory tab).
    #[must_use]
    pub fn classic_preview(&self) -> Rect {
        self.classic().r(246.0, 32.0, 54.0, 72.0)
    }

    /// Every slot that exists on the Classic screen for `tab`.
    #[must_use]
    pub fn classic_slots(&self, tab: ClassicTab) -> Vec<(SlotRef, Rect)> {
        let mut all: Vec<SlotRef> = (0..36).map(SlotRef::Inv).collect();
        if tab == ClassicTab::Crafting {
            all.extend((0..9).map(SlotRef::Craft));
        } else {
            all.extend((0..4).map(SlotRef::Armor));
            all.push(SlotRef::Offhand);
            all.extend((0..4).map(SlotRef::Craft));
        }
        all.push(SlotRef::CraftResult);
        all.into_iter()
            .filter_map(|s| self.classic_slot(s, tab).map(|r| (s, r)))
            .collect()
    }

    /// What a tap on the Classic screen hit. `creative_len` is how many
    /// entries the creative list shows; `recipe_book` hides it.
    #[must_use]
    pub fn classic_hit(
        &self,
        x: f32,
        y: f32,
        tab: ClassicTab,
        creative_len: usize,
        search: bool,
    ) -> ScreenHit {
        if self.classic_close().contains(x, y) {
            return ScreenHit::Close;
        }
        if self.classic_help().contains(x, y) {
            return ScreenHit::Help;
        }
        for t in ClassicTab::ALL {
            if self.classic_tab(t).contains(x, y) {
                return ScreenHit::Classic(t);
            }
        }
        for category in Category::TABS {
            if self.classic_category_tab(category).contains(x, y) {
                return ScreenHit::Category(category);
            }
        }
        if let Some((slot, _)) = self
            .classic_slots(tab)
            .into_iter()
            .find(|(_, r)| r.contains(x, y))
        {
            return ScreenHit::Slot(slot);
        }
        let area = self.classic_creative_area();
        if area.contains(x, y) {
            if tab != ClassicTab::RecipeBook {
                if let Some(n) =
                    (0..creative_len).find(|n| self.classic_creative_cell(*n).contains(x, y))
                {
                    return ScreenHit::Slot(SlotRef::Creative(n));
                }
            }
            return ScreenHit::CreativeArea;
        }
        if search && self.classic_search().contains(x, y) {
            return ScreenHit::Search;
        }
        if self.classic_left_panel().contains(x, y)
            || self.classic_right_panel().contains(x, y)
            || self.classic_tab_strip().contains(x, y)
        {
            ScreenHit::Panel
        } else {
            ScreenHit::Outside
        }
    }

    // ----- Pocket inventory -----------------------------------------------

    /// The Pocket screen's frame: 464x214 GUI pixels, centred, bottom
    /// aligned; the scale drops if the screen is too small for it.
    #[must_use]
    pub fn pocket(&self) -> Frame {
        let mut s = self.gui;
        while s > 1.0 && (self.width < POCKET_W * s || self.height < POCKET_H * s) {
            s -= 1.0;
        }
        let (wg, hg) = (self.width / s, self.height / s);
        let left = ((wg - POCKET_W) * 0.5).floor();
        let top = (hg - POCKET_H).floor().max(0.0);
        Frame {
            ox: (left - POCKET_X) * s,
            oy: (top - POCKET_Y) * s,
            s,
        }
    }

    /// A tab of the left column; the selected one is wider and joins the
    /// panel.
    #[must_use]
    pub fn pocket_left_tab(&self, tab: PocketLeft, selected: bool) -> Rect {
        let f = self.pocket();
        let index = PocketLeft::TABS.iter().position(|t| *t == tab).unwrap() as f32;
        let y = 2.0 + 29.0 * index + if index == 5.0 { 4.0 } else { 0.0 };
        if selected {
            f.r(2.0, y, 35.0, 29.0)
        } else {
            f.r(2.0, y, 33.0, 29.0)
        }
    }

    #[must_use]
    pub fn pocket_left_panel(&self) -> Rect {
        self.pocket().r(33.0, 2.0, 197.0, 178.0)
    }

    #[must_use]
    pub fn pocket_right_panel(&self) -> Rect {
        self.pocket().r(234.0, 2.0, 201.0, 178.0)
    }

    /// The dark well the inventory cells sit in.
    #[must_use]
    pub fn pocket_well(&self) -> Rect {
        self.pocket().r(39.0, 28.0, 185.0, 147.0)
    }

    #[must_use]
    pub fn pocket_search(&self) -> Rect {
        self.pocket().r(39.0, 8.0, 185.0, 16.0)
    }

    /// Cell `n` of the left panel's 6-column grid (inventory or creative).
    #[must_use]
    pub fn pocket_cell(&self, n: usize) -> Rect {
        let (col, row) = (n % POCKET_COLS, n / POCKET_COLS);
        self.pocket().r(
            44.0 + POCKET_CELL * col as f32,
            28.0 + POCKET_CELL * row as f32,
            POCKET_CELL,
            POCKET_CELL,
        )
    }

    /// The right column's buttons: close, fullscreen and the two tabs.
    #[must_use]
    pub fn pocket_close(&self) -> Rect {
        self.pocket().r(434.0, 2.0, 32.0, 29.0)
    }

    #[must_use]
    pub fn pocket_fullscreen(&self) -> Rect {
        self.pocket().r(434.0, 93.0, 32.0, 29.0)
    }

    #[must_use]
    pub fn pocket_right_tab(&self, tab: PocketRight, selected: bool) -> Rect {
        let y = match tab {
            PocketRight::Crafting => 121.0,
            PocketRight::Armor => 150.0,
        };
        if selected {
            self.pocket().r(432.0, y, 34.0, 29.0)
        } else {
            self.pocket().r(434.0, y, 32.0, 29.0)
        }
    }

    #[must_use]
    pub fn pocket_preview(&self, right: PocketRight) -> Rect {
        match right {
            PocketRight::Armor => self.pocket().r(268.0, 34.0, 161.0, 141.0),
            PocketRight::Crafting => self.pocket().r(240.0, 106.0, 189.0, 69.0),
        }
    }

    /// The hotbar's own frame below the panels.
    #[must_use]
    pub fn pocket_hotbar_frame(&self) -> Rect {
        self.pocket().r(104.0, 179.0, 260.0, 37.0)
    }

    /// The Pocket screen's slots.
    #[must_use]
    pub fn pocket_slot(&self, slot: SlotRef, left: PocketLeft, right: PocketRight) -> Option<Rect> {
        let f = self.pocket();
        let c = POCKET_CELL;
        match slot {
            SlotRef::Inv(i) if i < 9 => Some(f.r(108.0 + c * i as f32, 184.0, c, c)),
            SlotRef::Inv(i) if i < 36 && left == PocketLeft::Inventory => {
                Some(self.pocket_cell(i - 9))
            }
            SlotRef::Armor(i) if i < 4 && right == PocketRight::Armor => {
                Some(f.r(240.0, 34.0 + c * i as f32, c, c))
            }
            SlotRef::Offhand if right == PocketRight::Armor => {
                Some(f.r(240.0, 34.0 + c * 4.0, c, c))
            }
            SlotRef::Craft(i) if i < 4 && right == PocketRight::Crafting => {
                Some(f.r(262.0 + c * (i % 2) as f32, 30.0 + c * (i / 2) as f32, c, c))
            }
            SlotRef::CraftResult if right == PocketRight::Crafting => Some(f.r(372.0, 44.0, c, c)),
            _ => None,
        }
    }

    #[must_use]
    pub fn pocket_slots(&self, left: PocketLeft, right: PocketRight) -> Vec<(SlotRef, Rect)> {
        let mut all: Vec<SlotRef> = (0..36).map(SlotRef::Inv).collect();
        all.extend((0..4).map(SlotRef::Armor));
        all.push(SlotRef::Offhand);
        all.extend((0..4).map(SlotRef::Craft));
        all.push(SlotRef::CraftResult);
        all.into_iter()
            .filter_map(|s| self.pocket_slot(s, left, right).map(|r| (s, r)))
            .collect()
    }

    #[must_use]
    pub fn pocket_hit(
        &self,
        x: f32,
        y: f32,
        left: PocketLeft,
        right: PocketRight,
        creative_len: usize,
    ) -> ScreenHit {
        if self.pocket_close().contains(x, y) {
            return ScreenHit::Close;
        }
        if self.pocket_fullscreen().contains(x, y) {
            return ScreenHit::Fullscreen;
        }
        for tab in [PocketRight::Crafting, PocketRight::Armor] {
            if self.pocket_right_tab(tab, tab == right).contains(x, y) {
                return ScreenHit::PocketRight(tab);
            }
        }
        for tab in PocketLeft::TABS {
            if self.pocket_left_tab(tab, tab == left).contains(x, y)
                && !self.pocket_left_panel().contains(x, y)
            {
                return ScreenHit::PocketLeft(tab);
            }
        }
        if let Some((slot, _)) = self
            .pocket_slots(left, right)
            .into_iter()
            .find(|(_, r)| r.contains(x, y))
        {
            return ScreenHit::Slot(slot);
        }
        if let PocketLeft::Creative(category) = left {
            if self.pocket_well().contains(x, y) {
                if let Some(n) = (0..creative_len).find(|n| self.pocket_cell(*n).contains(x, y)) {
                    return ScreenHit::Slot(SlotRef::Creative(n));
                }
                return ScreenHit::CreativeArea;
            }
            if category == Category::All && self.pocket_search().contains(x, y) {
                return ScreenHit::Search;
            }
        }
        if self.pocket_left_panel().contains(x, y)
            || self.pocket_right_panel().contains(x, y)
            || self.pocket_hotbar_frame().contains(x, y)
        {
            ScreenHit::Panel
        } else {
            ScreenHit::Outside
        }
    }

    // ----- pause and settings ---------------------------------------------

    /// A centred dialog `w` x `h` GUI pixels.
    fn dialog(&self, w: f32, h: f32) -> Rect {
        let (w, h) = (w * self.gui, h * self.gui);
        Rect::new(
            ((self.width - w) * 0.5).round(),
            ((self.height - h) * 0.5).round(),
            w,
            h,
        )
    }

    /// The pause panel for `buttons` buttons.
    #[must_use]
    pub fn pause_panel(&self, buttons: usize) -> Rect {
        self.dialog(
            BUTTON_W + 20.0,
            HEADER + buttons as f32 * (BUTTON_H + BUTTON_GAP) + 8.0,
        )
    }

    #[must_use]
    pub fn pause_button(&self, index: usize, buttons: usize) -> Rect {
        let panel = self.pause_panel(buttons);
        Rect::new(
            panel.x + 10.0 * self.gui,
            panel.y + (HEADER + index as f32 * (BUTTON_H + BUTTON_GAP)) * self.gui,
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

    #[must_use]
    pub fn settings_panel(&self) -> Rect {
        self.dialog(240.0, 140.0)
    }

    /// The label row `row` (0 inventory, 1 controls) starts at.
    #[must_use]
    pub fn settings_label(&self, row: usize) -> (f32, f32) {
        let p = self.settings_panel();
        (
            p.x + 12.0 * self.gui,
            p.y + (28.0 + 40.0 * row as f32) * self.gui,
        )
    }

    #[must_use]
    pub fn settings_rect(&self, hit: SettingsHit) -> Rect {
        let p = self.settings_panel();
        let g = self.gui;
        let toggle = |row: f32, second: bool| {
            Rect::new(
                p.x + (12.0 + if second { 108.0 } else { 0.0 }) * g,
                p.y + (40.0 + 40.0 * row) * g,
                108.0 * g,
                20.0 * g,
            )
        };
        match hit {
            SettingsHit::Inventory(mode) => toggle(0.0, mode == InventoryMode::Pocket),
            SettingsHit::Scheme(scheme) => toggle(1.0, scheme == ControlScheme::Dpad),
            SettingsHit::Done => Rect::new(p.x + 12.0 * g, p.y + 112.0 * g, 216.0 * g, 20.0 * g),
        }
    }

    #[must_use]
    pub fn settings_hit(&self, x: f32, y: f32) -> Option<SettingsHit> {
        [
            SettingsHit::Inventory(InventoryMode::Classic),
            SettingsHit::Inventory(InventoryMode::Pocket),
            SettingsHit::Scheme(ControlScheme::Joystick),
            SettingsHit::Scheme(ControlScheme::Dpad),
            SettingsHit::Done,
        ]
        .into_iter()
        .find(|h| self.settings_rect(*h).contains(x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHONES: [(u32, u32); 5] = [
        (2340, 1080),
        (1280, 720),
        (2400, 1080),
        (800, 480),
        (1920, 1080),
    ];

    fn overlap(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
    }

    fn inside(r: Rect, l: &Layout) -> bool {
        r.x >= 0.0 && r.y >= 0.0 && r.x + r.w <= l.width && r.y + r.h <= l.height
    }

    #[test]
    fn the_s23_screen_matches_bedrock_pixel_for_pixel() {
        let l = Layout::new(2340, 1080);
        assert_eq!(l.gui, 5.0);
        // Measured on Bedrock at 2340x1080.
        assert_eq!(l.hotbar(), Rect::new(665.0, 962.0, 1010.0, 110.0));
        assert_eq!(
            l.top_button(TopButton::Perspective),
            Rect::new(1020.0, 4.0, 72.0, 72.0)
        );
        assert_eq!(l.top_button(TopButton::Menu).x, 1248.0);
        assert_eq!(l.joystick(), Rect::new(171.0, 414.0, 360.0, 360.0));
        assert_eq!(
            l.touch_button(TouchButton::Jump),
            Rect::new(2090.0, 357.0, 150.0, 150.0)
        );
        assert_eq!(l.touch_button(TouchButton::Sprint).x, 1856.0);
        assert_eq!(l.touch_button(TouchButton::Attack).y, 681.0);
        // Classic: right panel at x 1105, slots 90 pixels apart.
        assert_eq!(l.classic_right_panel().x, 1105.0);
        assert_eq!(l.classic_left_panel().x, 355.0);
        let a = l
            .classic_slot(SlotRef::Inv(9), ClassicTab::Inventory)
            .unwrap();
        let b = l
            .classic_slot(SlotRef::Inv(10), ClassicTab::Inventory)
            .unwrap();
        assert_eq!((a.x, a.y, b.x - a.x), (1140.0, 555.0, 90.0));
        // Pocket: 140-pixel cells, the hotbar frame bottom-aligned.
        assert_eq!(l.pocket_cell(0), Rect::new(220.0, 140.0, 140.0, 140.0));
        assert_eq!(l.pocket_hotbar_frame().bottom(), 1080.0);
        assert_eq!(l.pocket_right_panel().x, 1170.0);
    }

    #[test]
    fn hud_controls_are_on_screen_and_apart_in_both_schemes() {
        for (w, h) in PHONES {
            let l = Layout::new(w, h);
            let mut rects: Vec<Rect> = TopButton::ALL.iter().map(|b| l.top_button(*b)).collect();
            rects.push(l.hotbar());
            rects.extend(TouchButton::ALL.iter().map(|b| l.touch_button(*b)));
            rects.push(l.joystick());
            for r in &rects {
                assert!(inside(*r, &l), "{w}x{h}: {r:?}");
            }
            for i in 0..rects.len() {
                for j in i + 1..rects.len() {
                    assert!(!overlap(rects[i], rects[j]), "{w}x{h}: {i} and {j}");
                }
            }
            for r in [l.dpad(), l.dpad_jump()] {
                assert!(inside(r, &l), "{w}x{h}");
                assert!(!overlap(r, l.hotbar()), "{w}x{h}");
            }
        }
    }

    #[test]
    fn both_inventory_screens_fit_every_screen() {
        for (w, h) in PHONES {
            let l = Layout::new(w, h);
            for r in [
                l.classic_left_panel(),
                l.classic_right_panel(),
                l.classic_tab_strip(),
                l.classic_category_tab(Category::Construction),
            ] {
                assert!(inside(r, &l), "classic {w}x{h}: {r:?}");
            }
            for r in [
                l.pocket_left_panel(),
                l.pocket_right_panel(),
                l.pocket_hotbar_frame(),
                l.pocket_close(),
                l.pocket_left_tab(PocketLeft::Inventory, true),
            ] {
                assert!(inside(r, &l), "pocket {w}x{h}: {r:?}");
            }
            assert!(inside(l.settings_panel(), &l));
            assert!(inside(l.pause_panel(5), &l));
        }
    }

    #[test]
    fn hud_hit_tests_find_the_control_drawn_at_each_point() {
        for (w, h) in PHONES {
            let l = Layout::new(w, h);
            let j = ControlScheme::Joystick;
            for b in TopButton::ALL {
                let (x, y) = l.top_button(b).center();
                assert_eq!(l.hud_hit(x, y, j, false), Some(HudControl::Top(b)));
            }
            for b in TouchButton::ALL {
                let (x, y) = l.touch_button(b).center();
                assert_eq!(l.hud_hit(x, y, j, false), Some(HudControl::Touch(b)));
            }
            let (x, y) = l.joystick().center();
            assert_eq!(l.hud_hit(x, y, j, false), Some(HudControl::Joystick));
            for i in 0..9 {
                let (x, y) = l.hotbar_cell(i).center();
                assert_eq!(l.hud_hit(x, y, j, false), Some(HudControl::Hotbar(i as u8)));
            }
            let (x, y) = l.hotbar_cell(9).center();
            assert_eq!(l.hud_hit(x, y, j, false), Some(HudControl::OpenInventory));
            let d = ControlScheme::Dpad;
            for cell in DpadCell::ALL {
                let (x, y) = l.dpad_cell(cell).center();
                let expected = (!cell.is_diagonal()).then_some(HudControl::Dpad(cell));
                assert_eq!(l.hud_hit(x, y, d, false), expected, "{cell:?}");
                assert_eq!(l.hud_hit(x, y, d, true), Some(HudControl::Dpad(cell)));
            }
            let (x, y) = l.dpad_jump().center();
            assert_eq!(
                l.hud_hit(x, y, d, false),
                Some(HudControl::Touch(TouchButton::Jump))
            );
            // The middle of the screen is free for looking around.
            for scheme in [j, d] {
                assert_eq!(l.hud_hit(l.width * 0.5, l.height * 0.5, scheme, true), None);
            }
        }
    }

    #[test]
    fn classic_slots_hit_where_drawn_and_do_not_overlap() {
        let l = Layout::new(2340, 1080);
        for tab in ClassicTab::ALL {
            let slots = l.classic_slots(tab);
            for (i, (slot, r)) in slots.iter().enumerate() {
                let (x, y) = r.center();
                assert_eq!(l.classic_hit(x, y, tab, 4, true), ScreenHit::Slot(*slot));
                for (_, o) in &slots[i + 1..] {
                    assert!(!overlap(*r, *o));
                }
            }
        }
        let (x, y) = l.classic_creative_cell(2).center();
        assert_eq!(
            l.classic_hit(x, y, ClassicTab::Inventory, 4, true),
            ScreenHit::Slot(SlotRef::Creative(2))
        );
        let (x, y) = l.classic_creative_cell(20).center();
        assert_eq!(
            l.classic_hit(x, y, ClassicTab::Inventory, 4, true),
            ScreenHit::CreativeArea
        );
        let (x, y) = l.classic_close().center();
        assert_eq!(
            l.classic_hit(x, y, ClassicTab::Inventory, 4, true),
            ScreenHit::Close
        );
        for c in Category::TABS {
            let (x, y) = l.classic_category_tab(c).center();
            assert_eq!(
                l.classic_hit(x, y, ClassicTab::Inventory, 4, true),
                ScreenHit::Category(c)
            );
        }
        assert_eq!(
            l.classic_hit(1.0, 1.0, ClassicTab::Inventory, 4, true),
            ScreenHit::Outside
        );
    }

    #[test]
    fn pocket_slots_and_tabs_hit_where_drawn() {
        let l = Layout::new(2340, 1080);
        for right in [PocketRight::Armor, PocketRight::Crafting] {
            let left = PocketLeft::Inventory;
            for (slot, r) in l.pocket_slots(left, right) {
                let (x, y) = r.center();
                assert_eq!(l.pocket_hit(x, y, left, right, 0), ScreenHit::Slot(slot));
            }
        }
        for tab in PocketLeft::TABS {
            let (x, y) = l.pocket_left_tab(tab, false).center();
            assert_eq!(
                l.pocket_hit(
                    x - 4.0 * l.gui,
                    y,
                    PocketLeft::Inventory,
                    PocketRight::Armor,
                    0
                ),
                ScreenHit::PocketLeft(tab)
            );
        }
        let (x, y) = l.pocket_cell(1).center();
        assert_eq!(
            l.pocket_hit(
                x,
                y,
                PocketLeft::Creative(Category::Nature),
                PocketRight::Armor,
                3
            ),
            ScreenHit::Slot(SlotRef::Creative(1))
        );
        let (x, y) = l.pocket_close().center();
        assert_eq!(
            l.pocket_hit(x, y, PocketLeft::Inventory, PocketRight::Armor, 0),
            ScreenHit::Close
        );
    }

    #[test]
    fn pause_and_settings_buttons_hit_where_drawn() {
        let l = Layout::new(2340, 1080);
        let buttons = [
            PauseButton::Resume,
            PauseButton::Settings,
            PauseButton::FpsTest,
            PauseButton::Sweep,
        ];
        for (i, b) in buttons.iter().enumerate() {
            let (x, y) = l.pause_button(i, 4).center();
            assert_eq!(l.pause_hit(x, y, &buttons), Some(*b));
        }
        for hit in [
            SettingsHit::Inventory(InventoryMode::Classic),
            SettingsHit::Inventory(InventoryMode::Pocket),
            SettingsHit::Scheme(ControlScheme::Joystick),
            SettingsHit::Scheme(ControlScheme::Dpad),
            SettingsHit::Done,
        ] {
            let (x, y) = l.settings_rect(hit).center();
            assert_eq!(l.settings_hit(x, y), Some(hit));
        }
    }
}
