//! Bedrock-style game UI: the touch HUD (joystick or D-pad), the hotbar, the
//! Classic and Pocket inventory screens, the pause menu and the settings
//! screen that switches between them.
//!
//! * [`input`] is the action layer: keys and touch controls both become
//!   [`input::Action`]s and the simulation only reads [`input::Controls`].
//! * [`inventory`] is the player inventory and its tap rules.
//! * [`layout`] puts every control on screen in Bedrock's GUI pixels and is
//!   the single source for both drawing and hit testing.
//! * [`sprites`] resolves art through resource-pack layers with self-made
//!   fallbacks and packs it into one atlas; [`font`] is the pixel font.
//!
//! [`GameUi`] ties them together. It owns no GPU state: [`GameUi::build`]
//! produces textured triangles in clip space, rebuilt only when
//! [`GameUi::revision`] or the screen size changes, and the renderer just
//! uploads them. Behaviour and looks are independent reference work on how
//! Bedrock and the Cinnabar client behave; no code or texture is copied from
//! either.

pub mod font;
pub mod input;
pub mod inventory;
pub mod layout;
pub mod sprites;

use bytemuck::{Pod, Zeroable};

use input::{Action, Controls};
use inventory::{Inventory, Item, ItemStack, Picked, CREATIVE_ITEMS};
use layout::{
    Category, ClassicTab, ControlScheme, DpadCell, HudControl, InventoryMode, Layout, PauseButton,
    PocketLeft, PocketRight, Rect, ScreenHit, SettingsHit, SlotRef, TopButton, TouchButton,
};
use sprites::{Atlas, Icon, Open, Sprite, Style, TopIcon, TouchIcon, UiTextures};

/// One UI vertex: clip-space position, atlas UV and a multiplied colour.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct UiVertex {
    pub position: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// The UI's triangles for one frame. The first `inverted` vertices (the
/// crosshair) are drawn with an inverting blend, the rest alpha blended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiMesh {
    pub vertices: Vec<UiVertex>,
    pub inverted: u32,
}

/// Which screen is in front of the world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Screen {
    #[default]
    Hud,
    Inventory,
    Pause,
    Settings,
}

/// Something the UI asks the app to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    StartBenchmark,
    StartSweep,
    Quit,
    /// The attack button: swing the arm.
    Attack,
    /// The use button: swing the arm as placing does.
    Use,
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

/// The settings the settings screen changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiSettings {
    pub inventory: InventoryMode,
    pub scheme: ControlScheme,
}

impl Default for UiSettings {
    /// Bedrock's defaults: the Pocket inventory on phones, Classic on
    /// desktop, and the joystick touch scheme.
    fn default() -> Self {
        Self {
            inventory: if cfg!(target_os = "android") {
                InventoryMode::Pocket
            } else {
                InventoryMode::Classic
            },
            scheme: ControlScheme::Joystick,
        }
    }
}

/// The game UI's state.
pub struct GameUi {
    pub inventory: Inventory,
    pub controls: Controls,
    pub settings: UiSettings,
    screen: Screen,
    classic_category: Category,
    classic_tab: ClassicTab,
    pocket_left: PocketLeft,
    pocket_right: PocketRight,
    /// The creative search text, and whether the field has focus.
    search: String,
    search_focus: bool,
    /// The finger on the joystick and the knob's offset from the centre, in
    /// physical pixels.
    joystick: Option<(u64, (f32, f32))>,
    /// The finger on the D-pad and the cell it is over.
    dpad_touch: Option<(u64, Option<DpadCell>)>,
    /// Fingers holding the big buttons.
    held_buttons: Vec<(u64, TouchButton)>,
    /// The finger on a top strip button.
    top_touch: Option<(u64, TopButton)>,
    /// A finger pressing a screen control with no other effect, to show it
    /// pressed.
    pressed: Option<(u64, ScreenHit)>,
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
            settings: UiSettings::default(),
            screen: Screen::Hud,
            classic_category: Category::All,
            classic_tab: ClassicTab::Inventory,
            pocket_left: PocketLeft::Inventory,
            pocket_right: PocketRight::Armor,
            search: String::new(),
            search_focus: false,
            joystick: None,
            dpad_touch: None,
            held_buttons: Vec::new(),
            top_touch: None,
            pressed: None,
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

    pub fn set_settings(&mut self, settings: UiSettings) {
        if settings.scheme != self.settings.scheme {
            self.release_touches();
        }
        self.settings = settings;
        self.touch();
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
        matches!(self.screen, Screen::Pause | Screen::Settings)
    }

    /// Whether typed text should go to the UI (the creative search field).
    #[must_use]
    pub fn wants_text(&self) -> bool {
        self.screen == Screen::Inventory && self.search_focus
    }

    /// Typed characters for the search field.
    pub fn type_text(&mut self, text: &str) {
        if !self.wants_text() {
            return;
        }
        for c in text.chars() {
            if c == '\u{8}' {
                self.search.pop();
            } else if !c.is_control() && self.search.chars().count() < 24 {
                self.search.push(c);
            }
        }
        self.touch();
    }

    /// Ends typing in the search field (Enter).
    pub fn finish_text(&mut self) {
        if self.search_focus {
            self.search_focus = false;
            self.touch();
        }
    }

    /// Backspace in the search field.
    pub fn backspace(&mut self) {
        if self.wants_text() {
            self.search.pop();
            self.touch();
        }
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
            self.inventory.close_screen();
            self.search_focus = false;
        }
        self.pressed = None;
        self.screen = screen;
        self.touch();
    }

    /// Lets go of every touch control, as when the app loses focus.
    pub fn release_touches(&mut self) {
        self.joystick = None;
        self.dpad_touch = None;
        self.held_buttons.clear();
        self.top_touch = None;
        self.pressed = None;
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
            PauseButton::Settings,
            PauseButton::FpsTest,
            PauseButton::Sweep,
        ];
        if self.quit_button {
            buttons.push(PauseButton::Quit);
        }
        buttons
    }

    /// The creative category the visible list comes from, if any.
    fn creative_category(&self) -> Option<Category> {
        match self.settings.inventory {
            InventoryMode::Classic => {
                (self.classic_tab != ClassicTab::RecipeBook).then_some(self.classic_category)
            }
            InventoryMode::Pocket => match self.pocket_left {
                PocketLeft::Creative(c) => Some(c),
                PocketLeft::Inventory => None,
            },
        }
    }

    /// The items the creative list shows: the category's, filtered by the
    /// search text on the all-items tab.
    #[must_use]
    pub fn creative_items(&self) -> Vec<Item> {
        let Some(category) = self.creative_category() else {
            return Vec::new();
        };
        let query = self.search.to_lowercase();
        CREATIVE_ITEMS
            .into_iter()
            .filter(|item| match (category, item.block_id()) {
                (Category::All, _) => item.name().to_lowercase().contains(&query),
                (Category::Construction, id) => id == 1,
                (Category::Nature, id) => matches!(id, 2..=4),
                (Category::Equipment | Category::Items, _) => false,
            })
            .collect()
    }

    /// A key press or release, already mapped to an action.
    pub fn action(&mut self, action: Action, pressed: bool, repeat: bool) -> Option<Request> {
        if repeat {
            return None;
        }
        if self.wants_text() && pressed && !matches!(action, Action::Pause) {
            return None;
        }
        match action {
            Action::Pause if pressed => {
                let next = match self.screen {
                    Screen::Hud => Screen::Pause,
                    Screen::Settings => Screen::Pause,
                    _ => Screen::Hud,
                };
                self.open(next);
            }
            Action::Inventory if pressed => match self.screen {
                Screen::Hud => self.open(Screen::Inventory),
                Screen::Inventory => self.open(Screen::Hud),
                Screen::Pause | Screen::Settings => {}
            },
            Action::Hotbar(slot) if pressed && !self.paused() => {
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

    /// Moves the joystick knob to the finger at `(x, y)`, clamped to the
    /// base, and turns its offset into movement.
    fn apply_joystick(&mut self, id: u64, x: f32, y: f32, layout: &Layout) {
        let base = layout.joystick();
        let (cx, cy) = base.center();
        let reach = (base.w - layout.knob_size()) * 0.5;
        let (mut dx, mut dy) = (x - cx, y - cy);
        let len = (dx * dx + dy * dy).sqrt();
        if len > reach {
            dx *= reach / len;
            dy *= reach / len;
        }
        self.joystick = Some((id, (dx, dy)));
        // A small dead zone in the middle, as on Bedrock.
        let dead = reach * 0.12;
        let stick = if len < dead {
            (0.0, 0.0)
        } else {
            (-dy / reach, dx / reach)
        };
        self.controls.stick = stick;
    }

    /// A finger landed at `(x, y)` physical pixels.
    pub fn touch_start(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> TouchOutcome {
        match self.screen {
            Screen::Hud => self.hud_touch(id, x, y, layout),
            Screen::Inventory => {
                let hit = self.screen_hit(x, y, layout);
                self.screen_tap(id, hit);
                self.touch();
                TouchOutcome::Handled
            }
            Screen::Pause => {
                let buttons = self.pause_buttons();
                let hit = layout.pause_hit(x, y, &buttons);
                match hit {
                    Some(PauseButton::Resume) => self.open(Screen::Hud),
                    Some(PauseButton::Settings) => self.open(Screen::Settings),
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
            Screen::Settings => {
                match layout.settings_hit(x, y) {
                    Some(SettingsHit::Inventory(mode)) => self.set_settings(UiSettings {
                        inventory: mode,
                        ..self.settings
                    }),
                    Some(SettingsHit::Scheme(scheme)) => self.set_settings(UiSettings {
                        scheme,
                        ..self.settings
                    }),
                    Some(SettingsHit::Done) => self.open(Screen::Pause),
                    None => {}
                }
                TouchOutcome::Handled
            }
        }
    }

    fn hud_touch(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> TouchOutcome {
        let scheme = self.settings.scheme;
        let Some(control) = layout.hud_hit(x, y, scheme, self.diagonals_visible()) else {
            return TouchOutcome::Unhandled;
        };
        let mut outcome = TouchOutcome::Handled;
        match control {
            HudControl::Joystick => {
                if self.joystick.is_some() {
                    return TouchOutcome::Handled;
                }
                self.apply_joystick(id, x, y, layout);
            }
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
                    self.controls.sprint_touch = self
                        .last_forward
                        .is_some_and(|t| now.duration_since(t).as_millis() <= DOUBLE_TAP_MILLIS);
                    self.last_forward = Some(now);
                }
            }
            HudControl::Touch(button) => {
                self.held_buttons.push((id, button));
                match button {
                    TouchButton::Jump => self.controls.set_held(Action::Jump, false, true),
                    TouchButton::Sneak => {
                        self.controls.sneak_toggle = !self.controls.sneak_toggle;
                    }
                    TouchButton::Sprint => {
                        self.controls.sprint_touch = !self.controls.sprint_touch;
                    }
                    TouchButton::Attack => outcome = TouchOutcome::Request(Request::Attack),
                    TouchButton::Use => outcome = TouchOutcome::Request(Request::Use),
                }
            }
            HudControl::Top(button) => self.top_touch = Some((id, button)),
            HudControl::Hotbar(slot) => self.inventory.select(usize::from(slot)),
            HudControl::OpenInventory => self.open(Screen::Inventory),
        }
        self.touch();
        outcome
    }

    fn screen_hit(&self, x: f32, y: f32, layout: &Layout) -> ScreenHit {
        let creative = self.creative_items().len();
        match self.settings.inventory {
            InventoryMode::Classic => layout.classic_hit(
                x,
                y,
                self.classic_tab,
                creative,
                self.classic_category == Category::All,
            ),
            InventoryMode::Pocket => {
                layout.pocket_hit(x, y, self.pocket_left, self.pocket_right, creative)
            }
        }
    }

    fn screen_tap(&mut self, id: u64, hit: ScreenHit) {
        let items = self.creative_items();
        let creative = move |n: usize| items.get(n).copied();
        if hit != ScreenHit::Search {
            self.search_focus = false;
        }
        match hit {
            ScreenHit::Slot(slot) => match self.settings.inventory {
                InventoryMode::Classic => self.inventory.tap(slot, &creative),
                InventoryMode::Pocket => {
                    self.inventory.quick_move(slot, &creative);
                    if !matches!(slot, SlotRef::Inv(_) | SlotRef::Creative(_)) {
                        self.pressed = Some((id, hit));
                    }
                }
            },
            ScreenHit::CreativeArea => {
                if let Some(Picked::Slot(_)) = self.inventory.picked() {
                    // Dropping onto the creative list destroys the stack.
                    self.inventory.tap(SlotRef::Creative(usize::MAX), &|_| None);
                }
            }
            ScreenHit::Category(category) => {
                self.classic_category = category;
                if self.classic_tab == ClassicTab::RecipeBook {
                    self.classic_tab = ClassicTab::Inventory;
                }
            }
            ScreenHit::Classic(tab) => {
                if tab != self.classic_tab {
                    self.inventory.close_screen();
                }
                self.classic_tab = tab;
            }
            ScreenHit::PocketLeft(tab) => {
                self.pocket_left = tab;
                self.inventory.cancel_pick();
            }
            ScreenHit::PocketRight(tab) => {
                if tab != self.pocket_right {
                    self.inventory.close_screen();
                }
                self.pocket_right = tab;
            }
            ScreenHit::Close => self.open(Screen::Hud),
            ScreenHit::Help | ScreenHit::Fullscreen => self.pressed = Some((id, hit)),
            ScreenHit::Search => self.search_focus = true,
            ScreenHit::Panel => {}
            ScreenHit::Outside => self.inventory.cancel_pick(),
        }
    }

    /// A finger moved; returns whether a control owns it. A D-pad finger
    /// slides between buttons and the joystick follows its finger.
    pub fn touch_move(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> bool {
        if self.joystick.is_some_and(|(f, _)| f == id) {
            self.apply_joystick(id, x, y, layout);
            self.touch();
            return true;
        }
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
        self.held_buttons.iter().any(|(f, _)| *f == id)
            || self.top_touch.is_some_and(|(f, _)| f == id)
            || self.pressed.is_some_and(|(f, _)| f == id)
    }

    /// A finger lifted or was cancelled; returns whether a control owned it.
    pub fn touch_end(&mut self, id: u64, x: f32, y: f32, layout: &Layout) -> bool {
        if self.joystick.is_some_and(|(f, _)| f == id) {
            self.joystick = None;
            self.controls.release_touch_movement();
            self.touch();
            return true;
        }
        if self.dpad_touch.is_some_and(|(f, _)| f == id) {
            self.dpad_touch = None;
            self.controls.release_touch_movement();
            self.touch();
            return true;
        }
        if let Some(i) = self.held_buttons.iter().position(|(f, _)| *f == id) {
            let (_, button) = self.held_buttons.remove(i);
            if button == TouchButton::Jump {
                self.controls.set_held(Action::Jump, false, false);
            }
            self.touch();
            return true;
        }
        if let Some((finger, button)) = self.top_touch {
            if finger == id {
                self.top_touch = None;
                // Buttons fire on release over the same button, like Bedrock's.
                if button == TopButton::Menu && layout.top_button(button).contains(x, y) {
                    self.open(Screen::Pause);
                }
                self.touch();
                return true;
            }
        }
        if self.pressed.is_some_and(|(f, _)| f == id) {
            self.pressed = None;
            self.touch();
            return true;
        }
        false
    }

    /// The UI's triangles for a `width` x `height` frame.
    #[must_use]
    pub fn build(&self, width: u32, height: u32) -> UiMesh {
        let layout = Layout::new(width, height);
        let mut p = Painter {
            layout,
            atlas: &self.atlas,
            out: Vec::with_capacity(8192),
            inverted: Vec::new(),
            clip: None,
            s: layout.gui,
        };
        match self.screen {
            Screen::Hud => self.paint_hud(&mut p),
            Screen::Inventory => match self.settings.inventory {
                InventoryMode::Classic => self.paint_classic(&mut p),
                InventoryMode::Pocket => self.paint_pocket(&mut p),
            },
            Screen::Pause => self.paint_pause(&mut p),
            Screen::Settings => self.paint_settings(&mut p),
        }
        let inverted = p.inverted.len() as u32;
        let mut vertices = p.inverted;
        vertices.extend(p.out);
        UiMesh { vertices, inverted }
    }

    fn button_held(&self, button: TouchButton) -> bool {
        self.held_buttons.iter().any(|(_, b)| *b == button)
    }

    fn paint_hud(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let g = l.gui;
        p.inverted_sprite(Sprite::Crosshair, l.crosshair());

        // Hotbar: caps, nine cells and the open-inventory cell.
        let bar = l.hotbar();
        p.sprite(
            Sprite::HotbarStartCap,
            Rect::new(bar.x, bar.y, g, bar.h),
            WHITE,
        );
        for i in 0..9 {
            p.sprite(Sprite::HotbarSlot(i as u8), l.hotbar_cell(i), WHITE);
        }
        p.sprite(Sprite::HotbarMore, l.hotbar_cell(9), WHITE);
        p.sprite(
            Sprite::HotbarEndCap,
            Rect::new(bar.x + bar.w - g, bar.y, g, bar.h),
            WHITE,
        );
        let more = l.hotbar_cell(9);
        let (cx, cy) = more.center();
        p.sprite(
            Sprite::Ellipses,
            Rect::new(cx - 7.0 * g, (cy - 1.0 * g).round(), 14.0 * g, 4.0 * g),
            WHITE,
        );
        for i in 0..9 {
            if let Some(stack) = self.inventory.slot(i) {
                let cell = l.hotbar_cell(i);
                let icon = Rect::new(cell.x + 2.0 * g, cell.y + 3.0 * g, 16.0 * g, 16.0 * g);
                p.item(stack, icon);
            }
        }
        p.sprite(
            Sprite::HotbarSelected,
            l.hotbar_selection(self.inventory.selected()),
            WHITE,
        );

        // Top strip.
        for button in TopButton::ALL {
            let icon = match button {
                TopButton::Perspective => TopIcon::Perspective,
                TopButton::Emote => TopIcon::Emote,
                TopButton::Chat => TopIcon::Chat,
                TopButton::Menu => TopIcon::Menu,
            };
            let pressed = self.top_touch.is_some_and(|(_, b)| b == button);
            p.sprite(Sprite::Top(icon, pressed), l.top_button(button), WHITE);
        }

        match self.settings.scheme {
            ControlScheme::Joystick => {
                let base = l.joystick();
                p.sprite(Sprite::JoystickBase, base, WHITE);
                let (cx, cy) = base.center();
                let (dx, dy) = self.joystick.map_or((0.0, 0.0), |(_, o)| o);
                let k = l.knob_size();
                p.sprite(
                    Sprite::JoystickKnob,
                    Rect::new(
                        (cx + dx - k * 0.5).round(),
                        (cy + dy - k * 0.5).round(),
                        k,
                        k,
                    ),
                    WHITE,
                );
                for button in TouchButton::ALL {
                    let (icon, on) = match button {
                        TouchButton::Jump => (TouchIcon::Jump, self.controls.jump.any()),
                        TouchButton::Sneak => (TouchIcon::Sneak, self.controls.sneaking()),
                        TouchButton::Sprint => (TouchIcon::Sprint, self.controls.sprinting()),
                        TouchButton::Attack => (TouchIcon::Attack, false),
                        TouchButton::Use => (TouchIcon::Use, false),
                    };
                    let pressed = on || self.button_held(button);
                    p.sprite(
                        Sprite::Touch(icon, pressed),
                        l.touch_button(button),
                        TOUCH_TINT,
                    );
                }
            }
            ControlScheme::Dpad => {
                let active = self.dpad_touch.and_then(|(_, c)| c);
                let diagonals = self.diagonals_visible();
                for cell in DpadCell::ALL {
                    if cell.is_diagonal() && !diagonals {
                        continue;
                    }
                    let rect = l.dpad_cell(cell).inset(g);
                    let pressed = active == Some(cell);
                    let sprite = match cell {
                        DpadCell::Up => Sprite::Touch(TouchIcon::Up, pressed),
                        DpadCell::Down => Sprite::Touch(TouchIcon::Down, pressed),
                        DpadCell::Left => Sprite::Touch(TouchIcon::Left, pressed),
                        DpadCell::Right => Sprite::Touch(TouchIcon::Right, pressed),
                        DpadCell::UpLeft => Sprite::Touch(TouchIcon::UpLeft, pressed),
                        DpadCell::UpRight => Sprite::Touch(TouchIcon::UpRight, pressed),
                        DpadCell::Sneak => {
                            Sprite::Touch(TouchIcon::DpadSneak, self.controls.sneaking() || pressed)
                        }
                    };
                    p.sprite(sprite, rect, TOUCH_TINT);
                }
                p.sprite(
                    Sprite::Touch(
                        TouchIcon::Jump,
                        self.button_held(TouchButton::Jump) || self.controls.jump.keys,
                    ),
                    l.dpad_jump().inset(g),
                    TOUCH_TINT,
                );
            }
        }
    }

    /// A slot with its stack, picked highlight and count.
    fn paint_slot(&self, p: &mut Painter<'_>, slot: SlotRef, r: Rect, icon: Option<Icon>) {
        let picked = self.inventory.picked() == Some(Picked::Slot(slot));
        let pressed = self
            .pressed
            .is_some_and(|(_, h)| h == ScreenHit::Slot(slot));
        p.nine_slice(
            if picked || pressed {
                Sprite::SlotPicked
            } else {
                Sprite::Slot
            },
            r,
            WHITE,
        );
        let stack = self.inventory.get(slot);
        if let (Some(icon), None) = (icon, stack) {
            // Pocket's 28-pixel slots show the outline at 22 pixels.
            let s = if r.w > 20.0 * p.s {
                22.0 * p.s
            } else {
                16.0 * p.s
            };
            p.sprite(
                Sprite::Icon(icon),
                Rect::new(
                    (r.x + (r.w - s) * 0.5).round(),
                    (r.y + (r.h - s) * 0.5).round(),
                    s,
                    s,
                ),
                WHITE,
            );
        }
        if let Some(stack) = stack {
            p.stack(stack, r);
        }
    }

    fn paint_steve(&self, p: &mut Painter<'_>, cx: f32, top: f32, texel: f32) {
        // Front faces of the 64x64 player skin: (u, v, w, h) and where they
        // go on a 16x32-texel figure, base layer then the overlay.
        const PARTS: [([f32; 4], [f32; 2]); 12] = [
            ([8.0, 8.0, 8.0, 8.0], [4.0, 0.0]),
            ([20.0, 20.0, 8.0, 12.0], [4.0, 8.0]),
            ([44.0, 20.0, 4.0, 12.0], [0.0, 8.0]),
            ([36.0, 52.0, 4.0, 12.0], [12.0, 8.0]),
            ([4.0, 20.0, 4.0, 12.0], [4.0, 20.0]),
            ([20.0, 52.0, 4.0, 12.0], [8.0, 20.0]),
            ([40.0, 8.0, 8.0, 8.0], [4.0, 0.0]),
            ([20.0, 36.0, 8.0, 12.0], [4.0, 8.0]),
            ([44.0, 36.0, 4.0, 12.0], [0.0, 8.0]),
            ([52.0, 52.0, 4.0, 12.0], [12.0, 8.0]),
            ([4.0, 36.0, 4.0, 12.0], [4.0, 20.0]),
            ([4.0, 52.0, 4.0, 12.0], [8.0, 20.0]),
        ];
        let left = cx - 8.0 * texel;
        let skin = self.atlas.region(Sprite::Skin);
        let (su, sv) = ((skin.u1 - skin.u0) / 64.0, (skin.v1 - skin.v0) / 64.0);
        for ([u, v, w, h], [x, y]) in PARTS {
            let (x0, y0) = ((left + x * texel).round(), (top + y * texel).round());
            let (x1, y1) = (
                (left + (x + w) * texel).round(),
                (top + (y + h) * texel).round(),
            );
            let r = Rect::new(x0, y0, x1 - x0, y1 - y0);
            p.rect_uv(
                r,
                skin.u0 + u * su,
                skin.v0 + v * sv,
                skin.u0 + (u + w) * su,
                skin.v0 + (v + h) * sv,
                WHITE,
            );
        }
    }

    fn paint_classic(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let f = l.classic();
        p.dim(0.4);
        let tab = self.classic_tab;
        let recipe = tab == ClassicTab::RecipeBook;

        // Category tabs behind the left panel; the selected one joins it.
        let selected_category = (!recipe).then_some(self.classic_category);
        for category in Category::TABS {
            if Some(category) != selected_category {
                p.nine_slice(
                    Sprite::Bevel(Style::Dark, Open::Bottom),
                    l.classic_category_tab(category),
                    WHITE,
                );
                self.paint_category_icon(p, category, l.classic_category_tab(category));
            }
        }
        // The strip behind the right panel's tabs.
        let strip = l.classic_tab_strip();
        p.flat(strip, BLACK);
        p.flat(f.r(272.0, 3.0, 123.0, 25.0), [0.45, 0.45, 0.45, 1.0]);
        p.flat(f.r(274.0, 5.0, 120.0, 23.0), [0.282, 0.282, 0.282, 1.0]);
        p.flat(f.r(394.0, 3.0, 2.0, 25.0), [0.18, 0.18, 0.19, 1.0]);
        for t in ClassicTab::ALL {
            let style = if t == tab { Style::Blue } else { Style::Light };
            let r = l.classic_tab(t);
            p.nine_slice(Sprite::Bevel(style, Open::None), r, WHITE);
            let icon = match t {
                ClassicTab::RecipeBook => Icon::RecipeBook,
                ClassicTab::Inventory => Icon::Chest,
                ClassicTab::Crafting => Icon::CraftingTable,
            };
            p.sprite(
                Sprite::Icon(icon),
                Rect::new(r.x + 4.5 * f.s, r.y + 1.0 * f.s, 16.0 * f.s, 16.0 * f.s),
                WHITE,
            );
        }
        let help_down = self.pressed.is_some_and(|(_, h)| h == ScreenHit::Help);
        let help = l.classic_help();
        p.text(
            "?",
            help.x + 5.0 * f.s,
            help.y + 5.0 * f.s,
            if help_down { GREY_TEXT } else { WHITE },
            false,
        );
        let close = l.classic_close();
        p.text("x", close.x + 6.0 * f.s, close.y + 5.0 * f.s, WHITE, false);

        // The joint between the panels.
        p.flat(f.r(216.0, 28.0, 6.0, 160.0), BLACK);
        p.flat(f.r(217.0, 29.0, 4.0, 158.0), [0.376, 0.376, 0.376, 1.0]);
        p.flat(f.r(217.0, 29.0, 4.0, 2.0), [0.68, 0.68, 0.68, 1.0]);
        p.flat(f.r(217.0, 185.0, 4.0, 2.0), [0.18, 0.18, 0.19, 1.0]);

        // Left panel.
        p.nine_slice(Sprite::Panel, l.classic_left_panel(), WHITE);
        if let Some(category) = selected_category {
            let r = l.classic_category_tab(category);
            p.nine_slice(Sprite::Bevel(Style::Light, Open::Bottom), r, WHITE);
            self.paint_category_icon(p, category, r);
        }
        let title = if recipe {
            "Recipe Book"
        } else {
            self.classic_category.title()
        };
        p.text_right(title, f.x(207.0), f.y(34.0), TITLE, false);
        let area = l.classic_creative_area();
        let search_visible = !recipe && self.classic_category == Category::All;
        if search_visible {
            self.paint_search(p, l.classic_search());
        }
        p.flat(area, [0.365, 0.365, 0.365, 1.0]);
        p.flat(
            Rect::new(area.x, area.y, area.w, 2.0 * f.s),
            [0.18, 0.18, 0.18, 1.0],
        );
        let items = if recipe {
            Vec::new()
        } else {
            self.creative_items()
        };
        let grid = Rect::new(area.x, area.y, f.x(204.0) - area.x, area.h);
        p.clip = Some(grid);
        let cells = layout::CLASSIC_CREATIVE_COLS * layout::CLASSIC_CREATIVE_ROWS;
        for n in 0..cells {
            let r = l.classic_creative_cell(n);
            p.nine_slice(Sprite::CreativeCell, r, WHITE);
            if let Some(item) = items.get(n) {
                let picked = self.inventory.picked() == Some(Picked::Creative(*item));
                if picked {
                    p.nine_slice(Sprite::SlotPicked, r, WHITE);
                }
                p.item(
                    ItemStack::new(*item, 1),
                    Rect::new(r.x + 1.0 * f.s, r.y + 1.0 * f.s, 16.0 * f.s, 16.0 * f.s),
                );
            }
        }
        p.clip = None;
        if recipe {
            p.text_centered(
                "No recipes yet",
                grid.x + grid.w * 0.5,
                grid.y + 40.0 * f.s,
                WHITE,
                true,
            );
        }

        // Right panel.
        p.nine_slice(Sprite::Panel, l.classic_right_panel(), WHITE);
        if tab == ClassicTab::Crafting {
            p.text("Crafting", f.x(256.0), f.y(33.0), TITLE, false);
            p.sprite(
                Sprite::Icon(Icon::CraftArrow),
                f.r(316.0, 64.0, 16.0, 16.0),
                WHITE,
            );
        } else {
            let preview = l.classic_preview();
            p.flat(preview, [0.216, 0.216, 0.216, 1.0]);
            p.flat(
                Rect::new(
                    preview.x + f.s,
                    preview.y + f.s,
                    preview.w - f.s,
                    preview.h - f.s,
                ),
                [0.545, 0.545, 0.545, 1.0],
            );
            p.flat(
                Rect::new(
                    preview.x + f.s,
                    preview.y + f.s,
                    preview.w - 2.0 * f.s,
                    preview.h - 2.0 * f.s,
                ),
                BLACK,
            );
            self.paint_steve(p, preview.center().0, f.y(40.0), 1.75 * f.s);
            p.text("Crafting", f.x(315.0), f.y(33.0), TITLE, false);
            p.sprite(
                Sprite::Icon(Icon::CraftArrow),
                f.r(355.0, 52.0, 16.0, 16.0),
                WHITE,
            );
        }
        for (slot, r) in l.classic_slots(tab) {
            let icon = match slot {
                SlotRef::Armor(0) => Some(Icon::SlotHelmet),
                SlotRef::Armor(1) => Some(Icon::SlotChestplate),
                SlotRef::Armor(2) => Some(Icon::SlotLeggings),
                SlotRef::Armor(_) => Some(Icon::SlotBoots),
                SlotRef::Offhand => Some(Icon::SlotShield),
                _ => None,
            };
            self.paint_slot(p, slot, r, icon);
        }
        self.paint_tooltip(p);
    }

    fn paint_category_icon(&self, p: &mut Painter<'_>, category: Category, tab: Rect) {
        let s = p.layout.classic().s;
        let icon = match category {
            Category::Construction => Icon::Construction,
            Category::Equipment => Icon::Equipment,
            Category::Items => Icon::Items,
            Category::Nature => Icon::Nature,
            Category::All => Icon::Search,
        };
        p.sprite(
            Sprite::Icon(icon),
            Rect::new(tab.x + 4.0 * s, tab.y + 4.0 * s, 16.0 * s, 16.0 * s),
            WHITE,
        );
    }

    fn paint_search(&self, p: &mut Painter<'_>, r: Rect) {
        let s = p.layout.gui.min(r.h / 16.0);
        p.flat(r, BLACK);
        let inner = Rect::new(r.x + s, r.y + s, r.w - 2.0 * s, r.h - 2.0 * s);
        p.flat(inner, [0.369, 0.369, 0.369, 1.0]);
        p.flat(
            Rect::new(inner.x, inner.y, inner.w, s),
            [0.275, 0.267, 0.278, 1.0],
        );
        p.flat(
            Rect::new(inner.x, inner.bottom() - s, inner.w, s),
            [0.7, 0.7, 0.7, 1.0],
        );
        p.sprite(
            Sprite::Icon(Icon::SearchSmall),
            Rect::new(r.x + 3.0 * s, r.y + 3.0 * s, 9.0 * s, 9.0 * s),
            WHITE,
        );
        let text_x = r.x + 15.0 * s;
        let text_y = r.y + 4.0 * s;
        let caret = if self.search_focus { "_" } else { "" };
        p.text(
            &format!("{}{caret}", self.search),
            text_x,
            text_y,
            WHITE,
            false,
        );
    }

    /// The picked-up stack's name in a dark box above it, as Bedrock's
    /// hover text.
    fn paint_tooltip(&self, p: &mut Painter<'_>) {
        let Some(stack) = self.inventory.picked_stack() else {
            return;
        };
        let l = p.layout;
        let anchor = match self.inventory.picked() {
            Some(Picked::Slot(slot)) => match self.settings.inventory {
                InventoryMode::Classic => l.classic_slot(slot, self.classic_tab),
                InventoryMode::Pocket => l.pocket_slot(slot, self.pocket_left, self.pocket_right),
            },
            Some(Picked::Creative(item)) => {
                let n = self.creative_items().iter().position(|i| *i == item);
                n.map(|n| l.classic_creative_cell(n))
            }
            None => None,
        };
        let Some(anchor) = anchor else {
            return;
        };
        let g = p.s;
        let name = stack.item.name();
        let w = (font::text_width(name) as f32 + 8.0) * g;
        let h = 14.0 * g;
        let x = (anchor.center().0 - w * 0.5).clamp(0.0, l.width - w);
        let y = (anchor.y - h - 2.0 * g).max(0.0);
        let r = Rect::new(x.round(), y.round(), w, h);
        p.flat(r, [0.06, 0.06, 0.07, 0.94]);
        p.frame(r.inset(g), g, [0.35, 0.35, 0.4, 1.0]);
        p.text(name, r.x + 4.0 * g, r.y + 3.0 * g, WHITE, true);
    }

    fn paint_pocket(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let f = l.pocket();
        p.dim(0.4);
        p.s = f.s;
        let left = self.pocket_left;
        let right = self.pocket_right;

        // Tabs and side buttons behind the panels.
        for tab in PocketLeft::TABS {
            if tab != left {
                let r = l.pocket_left_tab(tab, false);
                p.nine_slice(Sprite::Bevel(Style::Dark, Open::Right), r, WHITE);
                self.paint_pocket_tab_icon(p, tab, r);
            }
        }
        let fullscreen_down = self
            .pressed
            .is_some_and(|(_, h)| h == ScreenHit::Fullscreen);
        let close = l.pocket_close();
        p.nine_slice(Sprite::Bevel(Style::Dark, Open::Left), close, WHITE);
        p.text_centered(
            "x",
            close.center().0 + 0.5 * f.s,
            close.y + 10.0 * f.s,
            WHITE,
            false,
        );
        let full = l.pocket_fullscreen();
        p.nine_slice(
            Sprite::Bevel(
                if fullscreen_down {
                    Style::DarkPressed
                } else {
                    Style::Dark
                },
                Open::Left,
            ),
            full,
            WHITE,
        );
        p.sprite(
            Sprite::Icon(Icon::Fullscreen),
            Rect::new(
                full.x + 8.0 * f.s,
                full.y + 6.0 * f.s,
                16.0 * f.s,
                16.0 * f.s,
            ),
            WHITE,
        );
        for tab in [PocketRight::Crafting, PocketRight::Armor] {
            if tab != right {
                let r = l.pocket_right_tab(tab, false);
                p.nine_slice(Sprite::Bevel(Style::Dark, Open::Left), r, WHITE);
                self.paint_pocket_right_icon(p, tab, r);
            }
        }
        p.flat(f.r(229.0, 4.0, 6.0, 175.0), BLACK);
        p.flat(f.r(230.0, 5.0, 4.0, 173.0), [0.376, 0.376, 0.376, 1.0]);

        // Left panel.
        let panel = l.pocket_left_panel();
        p.nine_slice(Sprite::Panel, panel, WHITE);
        {
            let r = l.pocket_left_tab(left, true);
            p.nine_slice(
                Sprite::Bevel(
                    if left == PocketLeft::Inventory {
                        Style::Green
                    } else {
                        Style::Light
                    },
                    Open::Right,
                ),
                r,
                WHITE,
            );
            self.paint_pocket_tab_icon(p, left, r);
        }
        let well = l.pocket_well();
        match left {
            PocketLeft::Inventory => {
                p.text("Inventory", f.x(41.0), f.y(13.0), TITLE, false);
            }
            PocketLeft::Creative(Category::All) => self.paint_search(p, l.pocket_search()),
            PocketLeft::Creative(category) => {
                p.text(category.title(), f.x(41.0), f.y(13.0), TITLE, false);
            }
        }
        p.flat(well, [0.365, 0.365, 0.365, 1.0]);
        p.flat(
            Rect::new(well.x, well.y, well.w, f.s),
            [0.106, 0.106, 0.106, 1.0],
        );
        match left {
            PocketLeft::Inventory => {
                for i in 9..36 {
                    self.paint_slot(p, SlotRef::Inv(i), l.pocket_cell(i - 9), None);
                }
            }
            PocketLeft::Creative(_) => {
                let items = self.creative_items();
                for n in 0..30 {
                    let r = l.pocket_cell(n);
                    p.nine_slice(Sprite::Slot, r, WHITE);
                    if let Some(item) = items.get(n) {
                        p.stack(ItemStack::new(*item, 1), r);
                    }
                }
            }
        }

        // Right panel.
        p.nine_slice(Sprite::Panel, l.pocket_right_panel(), WHITE);
        {
            let r = l.pocket_right_tab(right, true);
            p.nine_slice(Sprite::Bevel(Style::Light, Open::Left), r, WHITE);
            self.paint_pocket_right_icon(p, right, r);
        }
        let mid = f.x(334.0);
        match right {
            PocketRight::Armor => {
                p.text_centered("Armor", mid, f.y(7.0), TITLE, false);
                for i in 0..10 {
                    p.sprite(
                        Sprite::Icon(Icon::ArmorPoint),
                        f.r(294.0 + 8.0 * i as f32, 23.0, 9.0, 9.0),
                        WHITE,
                    );
                }
                let preview = l.pocket_preview(right);
                p.flat(preview, [0.216, 0.216, 0.216, 1.0]);
                p.flat(
                    Rect::new(
                        preview.x + f.s,
                        preview.y + f.s,
                        preview.w - f.s,
                        preview.h - f.s,
                    ),
                    [0.545, 0.545, 0.545, 1.0],
                );
                p.flat(
                    Rect::new(
                        preview.x + f.s,
                        preview.y + f.s,
                        preview.w - 2.0 * f.s,
                        preview.h - 2.0 * f.s,
                    ),
                    BLACK,
                );
                self.paint_steve(p, f.x(348.5), f.y(50.0), 3.25 * f.s);
            }
            PocketRight::Crafting => {
                p.text_centered("Crafting", mid, f.y(7.0), TITLE, false);
                p.sprite(
                    Sprite::Icon(Icon::CraftArrow),
                    f.r(328.0, 46.0, 24.0, 24.0),
                    WHITE,
                );
            }
        }
        for (slot, r) in l.pocket_slots(left, right) {
            if let SlotRef::Inv(i) = slot {
                if i >= 9 {
                    continue;
                }
            }
            if slot == SlotRef::Inv(0) {
                p.nine_slice(Sprite::Panel, l.pocket_hotbar_frame(), WHITE);
            }
            let icon = match slot {
                SlotRef::Armor(0) => Some(Icon::SlotHelmet),
                SlotRef::Armor(1) => Some(Icon::SlotChestplate),
                SlotRef::Armor(2) => Some(Icon::SlotLeggings),
                SlotRef::Armor(_) => Some(Icon::SlotBoots),
                SlotRef::Offhand => Some(Icon::SlotShield),
                _ => None,
            };
            self.paint_slot(p, slot, r, icon);
        }
    }

    fn paint_pocket_tab_icon(&self, p: &mut Painter<'_>, tab: PocketLeft, r: Rect) {
        let s = p.layout.pocket().s;
        let icon = match tab {
            PocketLeft::Creative(Category::All) => Icon::Search,
            PocketLeft::Creative(Category::Construction) => Icon::Construction,
            PocketLeft::Creative(Category::Equipment) => Icon::Equipment,
            PocketLeft::Creative(Category::Items) => Icon::Items,
            PocketLeft::Creative(Category::Nature) => Icon::Nature,
            PocketLeft::Inventory => Icon::Chest,
        };
        p.sprite(
            Sprite::Icon(icon),
            Rect::new(r.x + 9.0 * s, r.y + 6.0 * s, 16.0 * s, 16.0 * s),
            WHITE,
        );
    }

    fn paint_pocket_right_icon(&self, p: &mut Painter<'_>, tab: PocketRight, r: Rect) {
        let s = p.layout.pocket().s;
        let icon = match tab {
            PocketRight::Crafting => Icon::CraftingGrid,
            PocketRight::Armor => Icon::Helmet,
        };
        p.sprite(
            Sprite::Icon(icon),
            Rect::new(r.right() - 24.0 * s, r.y + 6.0 * s, 16.0 * s, 16.0 * s),
            WHITE,
        );
    }

    fn paint_pause(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let g = l.gui;
        p.dim(0.55);
        let buttons = self.pause_buttons();
        let panel = l.pause_panel(buttons.len());
        p.nine_slice(Sprite::Panel, panel, WHITE);
        p.text_centered(
            "Game Menu",
            panel.x + panel.w * 0.5,
            panel.y + 9.0 * g,
            TITLE,
            false,
        );
        for (i, button) in buttons.iter().enumerate() {
            let rect = l.pause_button(i, buttons.len());
            p.nine_slice(Sprite::Bevel(Style::Light, Open::None), rect, WHITE);
            let (cx, cy) = rect.center();
            p.text_centered(button.label(), cx, cy - 4.0 * g, TITLE, false);
        }
    }

    fn paint_settings(&self, p: &mut Painter<'_>) {
        let l = p.layout;
        let g = l.gui;
        p.dim(0.55);
        let panel = l.settings_panel();
        p.nine_slice(Sprite::Panel, panel, WHITE);
        p.text_centered(
            "Settings",
            panel.x + panel.w * 0.5,
            panel.y + 9.0 * g,
            TITLE,
            false,
        );
        let rows = [
            (
                "Inventory",
                [
                    (
                        SettingsHit::Inventory(InventoryMode::Classic),
                        "Classic",
                        self.settings.inventory == InventoryMode::Classic,
                    ),
                    (
                        SettingsHit::Inventory(InventoryMode::Pocket),
                        "Pocket",
                        self.settings.inventory == InventoryMode::Pocket,
                    ),
                ],
            ),
            (
                "Touch controls",
                [
                    (
                        SettingsHit::Scheme(ControlScheme::Joystick),
                        "Joystick",
                        self.settings.scheme == ControlScheme::Joystick,
                    ),
                    (
                        SettingsHit::Scheme(ControlScheme::Dpad),
                        "D-Pad",
                        self.settings.scheme == ControlScheme::Dpad,
                    ),
                ],
            ),
        ];
        for (row, (label, options)) in rows.iter().enumerate() {
            let (x, y) = l.settings_label(row);
            p.text(label, x, y, TITLE, false);
            for (hit, text, on) in options {
                let r = l.settings_rect(*hit);
                let style = if *on { Style::Green } else { Style::Light };
                p.nine_slice(Sprite::Bevel(style, Open::None), r, WHITE);
                let (cx, cy) = r.center();
                p.text_centered(text, cx, cy - 4.0 * g, if *on { WHITE } else { TITLE }, *on);
            }
        }
        let done = l.settings_rect(SettingsHit::Done);
        p.nine_slice(Sprite::Bevel(Style::Light, Open::None), done, WHITE);
        let (cx, cy) = done.center();
        p.text_centered("Done", cx, cy - 4.0 * g, TITLE, false);
    }
}

const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// Panel titles, Bedrock's dark grey text.
const TITLE: [f32; 4] = [0.298, 0.298, 0.298, 1.0];
const GREY_TEXT: [f32; 4] = [0.6, 0.6, 0.6, 1.0];
/// Touch buttons draw at half opacity, Bedrock's default interface opacity.
const TOUCH_TINT: [f32; 4] = [1.0, 1.0, 1.0, 0.5];

/// Emits atlas-textured triangles in clip space.
struct Painter<'a> {
    layout: Layout,
    atlas: &'a Atlas,
    out: Vec<UiVertex>,
    inverted: Vec<UiVertex>,
    /// Quads are cut to this rectangle when set (the scrolling creative list).
    clip: Option<Rect>,
    /// Physical pixels per GUI pixel for text, icons and borders: the GUI
    /// scale, or a screen frame's own scale when it had to shrink to fit.
    s: f32,
}

impl Painter<'_> {
    fn clip_space(&self, x: f32, y: f32) -> [f32; 2] {
        [
            x / self.layout.width * 2.0 - 1.0,
            1.0 - y / self.layout.height * 2.0,
        ]
    }

    fn quad(&mut self, corners: [(f32, f32); 4], uv: [[f32; 2]; 4], color: [f32; 4]) {
        // Colours are written as sRGB like the art; the atlas is sampled as
        // sRGB (decoded to linear), so tints are decoded the same way.
        let color = [
            srgb_to_linear(color[0]),
            srgb_to_linear(color[1]),
            srgb_to_linear(color[2]),
            color[3],
        ];
        for i in [0, 1, 2, 0, 2, 3] {
            let (x, y) = corners[i];
            let position = self.clip_space(x, y);
            self.out.push(UiVertex {
                position,
                uv: uv[i],
                color,
            });
        }
    }

    fn rect_uv(&mut self, r: Rect, u0: f32, v0: f32, u1: f32, v1: f32, color: [f32; 4]) {
        let (mut r, mut uv) = (r, [u0, v0, u1, v1]);
        if let Some(clip) = self.clip {
            let Some(cut) = r.intersect(clip) else {
                return;
            };
            let fu = |x: f32| u0 + (u1 - u0) * (x - r.x) / r.w;
            let fv = |y: f32| v0 + (v1 - v0) * (y - r.y) / r.h;
            uv = [fu(cut.x), fv(cut.y), fu(cut.right()), fv(cut.bottom())];
            r = cut;
        }
        if r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        let [u0, v0, u1, v1] = uv;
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

    /// A sprite drawn with the inverting blend (the crosshair).
    fn inverted_sprite(&mut self, sprite: Sprite, r: Rect) {
        let start = self.out.len();
        self.sprite(sprite, r, WHITE);
        let moved: Vec<_> = self.out.drain(start..).collect();
        self.inverted.extend(moved);
    }

    fn flat(&mut self, r: Rect, color: [f32; 4]) {
        let g = self.atlas.region(Sprite::White);
        let (u, v) = ((g.u0 + g.u1) * 0.5, (g.v0 + g.v1) * 0.5);
        self.rect_uv(r, u, v, u, v, color);
    }

    fn frame(&mut self, r: Rect, t: f32, color: [f32; 4]) {
        self.flat(Rect::new(r.x, r.y, r.w, t), color);
        self.flat(Rect::new(r.x, r.y + r.h - t, r.w, t), color);
        self.flat(Rect::new(r.x, r.y, t, r.h), color);
        self.flat(Rect::new(r.x + r.w - t, r.y, t, r.h), color);
    }

    fn dim(&mut self, alpha: f32) {
        let screen = Rect::new(0.0, 0.0, self.layout.width, self.layout.height);
        self.flat(screen, [0.0, 0.0, 0.0, alpha]);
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
        let unit = (r.w.min(r.h) / native_w as f32).min(self.s).max(1.0);
        let bs = border as f32 * unit.floor();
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

    /// A block's isometric icon filling `r`.
    fn item(&mut self, stack: ItemStack, r: Rect) {
        self.sprite(Sprite::Item(stack.item.block_id()), r, WHITE);
    }

    /// A stack centred in a slot `r` with its count, icon size by slot size.
    fn stack(&mut self, stack: ItemStack, r: Rect) {
        let g = self.s;
        let icon = if r.w > 20.0 * g { 22.0 * g } else { 16.0 * g };
        let x = (r.x + (r.w - icon) * 0.5).round();
        let y = (r.y + (r.h - icon) * 0.5).round();
        let icon_rect = Rect::new(x, y, icon, icon);
        self.item(stack, icon_rect);
        self.count(stack, icon_rect);
    }

    /// Stack size at the bottom-right of an icon, omitted for one item.
    fn count(&mut self, stack: ItemStack, icon: Rect) {
        if stack.count <= 1 {
            return;
        }
        let text = stack.count.to_string();
        let g = self.s;
        let w = font::text_width(&text) as f32 * g;
        self.text(
            &text,
            icon.right() + g - w,
            icon.bottom() - 7.0 * g,
            WHITE,
            true,
        );
    }

    fn text_centered(&mut self, text: &str, cx: f32, y: f32, color: [f32; 4], shadow: bool) {
        let w = font::text_width(text) as f32 * self.s;
        self.text(text, (cx - w * 0.5).round(), y, color, shadow);
    }

    fn text_right(&mut self, text: &str, right: f32, y: f32, color: [f32; 4], shadow: bool) {
        let w = font::text_width(text) as f32 * self.s;
        self.text(text, right - w, y, color, shadow);
    }

    fn text(&mut self, text: &str, x: f32, y: f32, color: [f32; 4], shadow: bool) {
        let g = self.s;
        if shadow {
            let dark = [color[0] * 0.25, color[1] * 0.25, color[2] * 0.25, color[3]];
            self.glyphs(text, x + g, y + g, dark);
        }
        self.glyphs(text, x, y, color);
    }

    fn glyphs(&mut self, text: &str, x: f32, y: f32, color: [f32; 4]) {
        let g = self.s;
        let sheet = self.atlas.region(Sprite::Font);
        let cu = (sheet.u1 - sheet.u0) / 16.0;
        let cv = (sheet.v1 - sheet.v0) / 16.0;
        let mut pen = x;
        for ch in text.chars() {
            let width = font::width(ch);
            let code =
                if ch.is_ascii() && font::width(ch) > 0 && (ch == ' ' || ch.is_ascii_graphic()) {
                    ch as u32
                } else {
                    u32::from(b'?')
                };
            if code != 32 {
                let (col, row) = ((code % 16) as f32, (code / 16) as f32);
                let u0 = sheet.u0 + col * cu;
                let v0 = sheet.v0 + row * cv;
                self.rect_uv(
                    Rect::new(pen.round(), y.round(), 8.0 * g, 8.0 * g),
                    u0,
                    v0,
                    u0 + cu,
                    v0 + cv,
                    color,
                );
            }
            pen += (width + 1) as f32 * g;
        }
    }
}

/// The sRGB transfer function's inverse, for vertex tints.
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB transfer function, for tools that blend in sRGB.
#[must_use]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Two forward presses this close together sprint, in milliseconds.
const DOUBLE_TAP_MILLIS: u128 = 300;

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 2340;
    const H: u32 = 1080;

    fn ui() -> (GameUi, Layout) {
        let mut ui = GameUi::default();
        ui.set_settings(UiSettings {
            inventory: InventoryMode::Classic,
            scheme: ControlScheme::Joystick,
        });
        (ui, Layout::new(W, H))
    }

    fn dpad_ui() -> (GameUi, Layout) {
        let (mut ui, l) = ui();
        ui.set_settings(UiSettings {
            scheme: ControlScheme::Dpad,
            ..ui.settings
        });
        (ui, l)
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
    fn the_joystick_moves_by_how_far_the_knob_is_pushed() {
        let (mut ui, l) = ui();
        let (cx, cy) = l.joystick().center();
        assert_eq!(ui.touch_start(1, cx, cy, &l), TouchOutcome::Handled);
        assert_eq!(ui.controls.movement(), (0.0, 0.0), "dead zone");
        ui.touch_move(1, cx, cy - 1000.0, &l);
        let (forward, strafe) = ui.controls.movement();
        assert!((forward - 1.0).abs() < 1e-4 && strafe.abs() < 1e-4);
        let reach = (l.joystick().w - l.knob_size()) * 0.5;
        ui.touch_move(1, cx + reach * 0.5, cy, &l);
        let (forward, strafe) = ui.controls.movement();
        assert!(forward.abs() < 1e-4 && (strafe - 0.5).abs() < 1e-4);
        assert!(ui.touch_end(1, cx, cy, &l));
        assert_eq!(ui.controls.movement(), (0.0, 0.0));
    }

    #[test]
    fn right_hand_buttons_jump_sneak_sprint_attack_and_use() {
        let (mut ui, l) = ui();
        let at = |b| l.touch_button(b).center();
        let (x, y) = at(TouchButton::Jump);
        ui.touch_start(1, x, y, &l);
        assert!(ui.controls.take_jump());
        ui.touch_end(1, x, y, &l);
        assert!(!ui.controls.take_jump());
        let (x, y) = at(TouchButton::Sneak);
        ui.touch_start(2, x, y, &l);
        ui.touch_end(2, x, y, &l);
        assert!(ui.controls.sneaking(), "sneak toggles");
        ui.touch_start(3, x, y, &l);
        ui.touch_end(3, x, y, &l);
        assert!(!ui.controls.sneaking());
        let (x, y) = at(TouchButton::Sprint);
        ui.touch_start(4, x, y, &l);
        assert!(ui.controls.sprinting());
        let (x, y) = at(TouchButton::Attack);
        assert_eq!(
            ui.touch_start(5, x, y, &l),
            TouchOutcome::Request(Request::Attack)
        );
        let (x, y) = at(TouchButton::Use);
        assert_eq!(
            ui.touch_start(6, x, y, &l),
            TouchOutcome::Request(Request::Use)
        );
        // Moving with the joystick while holding a button works.
        let (cx, cy) = l.joystick().center();
        ui.touch_start(7, cx, cy - 0.3 * l.joystick().h, &l);
        assert!(ui.controls.movement().0 > 0.9);
    }

    #[test]
    fn dpad_scheme_moves_while_held_and_slides_between_buttons() {
        let (mut ui, l) = dpad_ui();
        let (x, y) = l.dpad_cell(DpadCell::Up).center();
        assert_eq!(ui.touch_start(1, x, y, &l), TouchOutcome::Handled);
        assert_eq!(ui.controls.movement(), (1.0, 0.0));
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
    fn dpad_double_tapping_forward_sprints_until_the_finger_lifts() {
        let (mut ui, l) = dpad_ui();
        let (x, y) = l.dpad_cell(DpadCell::Up).center();
        ui.touch_start(1, x, y, &l);
        assert!(!ui.controls.sprinting());
        ui.touch_end(1, x, y, &l);
        ui.touch_start(2, x, y, &l);
        assert!(ui.controls.sprinting());
        ui.touch_end(2, x, y, &l);
        assert!(!ui.controls.sprinting());
    }

    #[test]
    fn dpad_centre_toggles_sneak_and_jump_mirrors_it() {
        let (mut ui, l) = dpad_ui();
        let (x, y) = l.dpad_cell(DpadCell::Sneak).center();
        ui.touch_start(1, x, y, &l);
        ui.touch_end(1, x, y, &l);
        assert!(ui.controls.sneaking());
        let (x, y) = l.dpad_jump().center();
        ui.touch_start(2, x, y, &l);
        assert!(ui.controls.take_jump());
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
    }

    #[test]
    fn classic_screen_moves_stacks_and_takes_creative_items() {
        let (mut ui, l) = ui();
        ui.open(Screen::Inventory);
        let tab = ClassicTab::Inventory;
        let at = |s| l.classic_slot(s, tab).unwrap().center();
        let (x, y) = at(SlotRef::Inv(0));
        ui.touch_start(1, x, y, &l);
        let (x, y) = at(SlotRef::Inv(20));
        ui.touch_start(2, x, y, &l);
        assert_eq!(ui.inventory.slot(0), None);
        assert_eq!(ui.inventory.slot(20).unwrap().item, Item::Block(1));
        // Creative: grass (second entry) into hotbar slot 6.
        let (x, y) = l.classic_creative_cell(1).center();
        ui.touch_start(3, x, y, &l);
        let (x, y) = at(SlotRef::Inv(6));
        ui.touch_start(4, x, y, &l);
        assert_eq!(ui.inventory.slot(6).unwrap().item, Item::Block(3));
        let (x, y) = l.classic_close().center();
        ui.touch_start(5, x, y, &l);
        assert_eq!(ui.screen(), Screen::Hud);
    }

    #[test]
    fn classic_tabs_switch_category_crafting_and_recipe_book() {
        let (mut ui, l) = ui();
        ui.open(Screen::Inventory);
        let (x, y) = l.classic_category_tab(Category::Construction).center();
        ui.touch_start(1, x, y, &l);
        assert_eq!(ui.creative_items(), vec![Item::Block(1)]);
        let (x, y) = l.classic_category_tab(Category::Equipment).center();
        ui.touch_start(2, x, y, &l);
        assert!(ui.creative_items().is_empty());
        let (x, y) = l.classic_tab(ClassicTab::Crafting).center();
        ui.touch_start(3, x, y, &l);
        assert!(l
            .classic_slot(SlotRef::Craft(8), ClassicTab::Crafting)
            .is_some());
        let (x, y) = l.classic_tab(ClassicTab::RecipeBook).center();
        ui.touch_start(4, x, y, &l);
        assert!(
            ui.creative_items().is_empty(),
            "the recipe book replaces it"
        );
    }

    #[test]
    fn search_filters_the_all_items_list() {
        let (mut ui, l) = ui();
        ui.open(Screen::Inventory);
        assert_eq!(ui.creative_items().len(), 4);
        let (x, y) = l.classic_search().center();
        ui.touch_start(1, x, y, &l);
        assert!(ui.wants_text());
        ui.type_text("di");
        assert_eq!(ui.creative_items(), vec![Item::Block(2)]);
        ui.backspace();
        ui.backspace();
        assert_eq!(ui.creative_items().len(), 4);
    }

    #[test]
    fn pocket_screen_quick_moves_and_switches_tabs() {
        let (mut ui, l) = ui();
        ui.set_settings(UiSettings {
            inventory: InventoryMode::Pocket,
            ..ui.settings
        });
        ui.open(Screen::Inventory);
        let slot = |s| {
            l.pocket_slot(s, PocketLeft::Inventory, PocketRight::Armor)
                .unwrap()
                .center()
        };
        let (x, y) = slot(SlotRef::Inv(1));
        ui.touch_start(1, x, y, &l);
        assert_eq!(ui.inventory.slot(9).unwrap().item, Item::Block(2));
        let (x, y) = slot(SlotRef::Inv(9));
        ui.touch_start(2, x, y, &l);
        assert_eq!(ui.inventory.slot(1).unwrap().item, Item::Block(2));
        let (x, y) = l
            .pocket_left_tab(PocketLeft::Creative(Category::Nature), false)
            .center();
        ui.touch_start(3, x - 4.0 * l.gui, y, &l);
        assert_eq!(ui.creative_items().len(), 3);
        let (x, y) = l.pocket_cell(0).center();
        ui.touch_start(4, x, y, &l);
        assert_eq!(ui.inventory.slot(4).unwrap().item, Item::Block(3));
        let (x, y) = l.pocket_right_tab(PocketRight::Crafting, false).center();
        ui.touch_start(5, x, y, &l);
        let (x, y) = l.pocket_close().center();
        ui.touch_start(6, x, y, &l);
        assert_eq!(ui.screen(), Screen::Hud);
    }

    #[test]
    fn the_menu_button_opens_the_pause_menu_on_release_and_settings_switch_modes() {
        let (mut ui, l) = ui();
        let (x, y) = l.top_button(TopButton::Menu).center();
        ui.touch_start(1, x, y, &l);
        assert_eq!(ui.screen(), Screen::Hud, "opens on release, like a button");
        ui.touch_end(1, x, y, &l);
        assert!(ui.paused());
        let n = ui.pause_buttons().len();
        let (x, y) = l.pause_button(2, n).center();
        assert_eq!(
            ui.touch_start(2, x, y, &l),
            TouchOutcome::Request(Request::StartBenchmark)
        );
        ui.open(Screen::Pause);
        let (x, y) = l.pause_button(3, n).center();
        assert_eq!(
            ui.touch_start(3, x, y, &l),
            TouchOutcome::Request(Request::StartSweep)
        );
        ui.open(Screen::Pause);
        let (x, y) = l.pause_button(1, n).center();
        ui.touch_start(4, x, y, &l);
        assert_eq!(ui.screen(), Screen::Settings);
        assert!(ui.paused());
        let (x, y) = l
            .settings_rect(SettingsHit::Inventory(InventoryMode::Pocket))
            .center();
        ui.touch_start(5, x, y, &l);
        assert_eq!(ui.settings.inventory, InventoryMode::Pocket);
        let (x, y) = l
            .settings_rect(SettingsHit::Scheme(ControlScheme::Dpad))
            .center();
        ui.touch_start(6, x, y, &l);
        assert_eq!(ui.settings.scheme, ControlScheme::Dpad);
        let (x, y) = l.settings_rect(SettingsHit::Done).center();
        ui.touch_start(7, x, y, &l);
        assert_eq!(ui.screen(), Screen::Pause);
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
    fn every_screen_builds_on_screen_geometry_in_every_mode() {
        let (mut ui, _) = ui();
        for inventory in [InventoryMode::Classic, InventoryMode::Pocket] {
            for scheme in [ControlScheme::Joystick, ControlScheme::Dpad] {
                ui.set_settings(UiSettings { inventory, scheme });
                for screen in [
                    Screen::Hud,
                    Screen::Inventory,
                    Screen::Pause,
                    Screen::Settings,
                ] {
                    ui.open(screen);
                    for (w, h) in [(W, H), (1280, 720), (800, 480)] {
                        let mesh = ui.build(w, h);
                        assert!(!mesh.vertices.is_empty());
                        assert_eq!(mesh.vertices.len() % 3, 0);
                        for v in &mesh.vertices {
                            assert!((-1.0..=1.0).contains(&v.position[0]), "{screen:?} {v:?}");
                            assert!((-1.0..=1.0).contains(&v.position[1]), "{screen:?} {v:?}");
                            assert!(
                                (0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1])
                            );
                        }
                    }
                }
            }
        }
        ui.open(Screen::Hud);
        assert_eq!(ui.build(W, H).inverted, 6, "the crosshair inverts");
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
