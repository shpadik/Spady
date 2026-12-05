//! UI art as a stack of resource-pack layers over self-made fallback sprites.
//!
//! Every piece of UI art is a [`Sprite`] with the texture paths a Bedrock pack
//! (and, where one exists, a Java pack) stores it under. [`UiTextures`] keeps
//! an ordered list of [`PackLayer`]s; the topmost layer that has a file for a
//! sprite wins and anything no layer supplies falls back to Spady's own art,
//! drawn in code at Bedrock's native GUI-pixel size. No Mojang texture ships
//! with Spady: the fallbacks are hand-placed pixels that follow Bedrock's
//! layout, bevels and palette, not copies of its files.
//!
//! Block icons are not stored at all: [`Atlas::build`] renders each one from
//! the block's textures as the usual three-face isometric cube, so a pack
//! that retextures stone also changes the stone icon.
//!
//! [`Atlas::build`] packs whatever won into one texture. The layout code only
//! knows sprites and GUI-pixel rectangles, never atlas coordinates or texture
//! sizes, so a pack with 2x art, or a different pack chosen while a world is
//! open, is just a new atlas upload: no screen, layout or hit test changes.
//! That is the seam in-game pack switching and Java pack support plug into.

use std::collections::HashMap;

/// An RGBA8 image, top row first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Image {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![0; (width * height * 4) as usize],
        }
    }

    pub fn set(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        self.put(x as i32, y as i32, rgba);
    }

    fn put(&mut self, x: i32, y: i32, rgba: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let i = ((y as u32 * self.width + x as u32) * 4) as usize;
        self.pixels[i..i + 4].copy_from_slice(&rgba);
    }

    fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4]) {
        for yy in y..y + h {
            for xx in x..x + w {
                self.put(xx, yy, rgba);
            }
        }
    }

    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        self.pixels[i..i + 4].try_into().unwrap()
    }

    /// Nearest sample at normalised `(u, v)`, clamped to the edge.
    fn sample(&self, u: f32, v: f32) -> [u8; 4] {
        let x = ((u * self.width as f32) as i32).clamp(0, self.width as i32 - 1);
        let y = ((v * self.height as f32) as i32).clamp(0, self.height as i32 - 1);
        self.pixel(x as u32, y as u32)
    }

    /// Paints `rows` (one string per row, one char per pixel) at `(x, y)`;
    /// characters missing from `palette` are left untouched.
    fn draw(&mut self, x: i32, y: i32, rows: &[&str], palette: &[(char, [u8; 4])]) {
        for (dy, row) in rows.iter().enumerate() {
            for (dx, ch) in row.chars().enumerate() {
                if let Some((_, rgba)) = palette.iter().find(|(c, _)| *c == ch) {
                    self.put(x + dx as i32, y + dy as i32, *rgba);
                }
            }
        }
    }
}

/// Look of a bevelled box: tabs, buttons and toggles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Style {
    /// Inactive tab or side button: dark grey face, light top-left edge.
    Dark,
    /// Active tab or button: the panel's light grey.
    Light,
    /// The selected pocket tab and the "on" side of a toggle.
    Green,
    /// The selected tab of the classic screen's top strip.
    Blue,
    /// A plain button pressed: the light face sunk one pixel.
    LightPressed,
    /// A dark side button while a finger is on it.
    DarkPressed,
}

/// Which edge of a tab is open, joining it to its panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Open {
    None,
    Bottom,
    Right,
    Left,
}

/// 16x16 icons on tabs, slots and side buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Icon {
    Construction,
    Equipment,
    Items,
    Nature,
    Search,
    Chest,
    RecipeBook,
    CraftingTable,
    /// The crafting table seen from the front, for Pocket's side button.
    CraftingGrid,
    Helmet,
    Fullscreen,
    SlotHelmet,
    SlotChestplate,
    SlotLeggings,
    SlotBoots,
    SlotShield,
    /// One empty point of the armor bar (9x9).
    ArmorPoint,
    /// The crafting screen's arrow (16x16).
    CraftArrow,
    /// The magnifier inside the search field (9x9).
    SearchSmall,
}

/// Glyphs on the big translucent touch buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TouchIcon {
    Jump,
    Sneak,
    Sprint,
    Attack,
    Use,
    Up,
    Down,
    Left,
    Right,
    UpLeft,
    UpRight,
    /// The D-pad's centre sneak toggle.
    DpadSneak,
}

/// Glyphs on the small buttons along the top of the touch HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TopIcon {
    Perspective,
    Emote,
    Chat,
    Menu,
}

/// One piece of UI art.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sprite {
    /// One 20x22 hotbar cell; Bedrock stores one per slot.
    HotbarSlot(u8),
    HotbarStartCap,
    HotbarEndCap,
    /// The 24x24 frame around the selected hotbar slot.
    HotbarSelected,
    /// The 20x22 open-inventory cell at the hotbar's end.
    HotbarMore,
    /// The three dots drawn on it.
    Ellipses,
    /// A 22x22 translucent touch button, normal or pressed.
    Touch(TouchIcon, bool),
    /// An 18x18 button of the top strip, normal or pressed.
    Top(TopIcon, bool),
    JoystickBase,
    JoystickKnob,
    /// The 9x9 cross drawn inverted over the world.
    Crosshair,
    /// Nine-slice light dialog background.
    Panel,
    /// Nine-slice bevelled box.
    Bevel(Style, Open),
    /// Nine-slice inventory slot (18x18 classic, stretched for pocket).
    Slot,
    /// A slot holding a picked-up stack.
    SlotPicked,
    /// One cell of the creative item grid.
    CreativeCell,
    Icon(Icon),
    /// A block's 16x16 isometric icon, by the world's block id.
    Item(u16),
    /// 8x8 font glyph sheet, 16x16 cells indexed by character code.
    Font,
    /// The player skin, for the inventory's player preview.
    Skin,
    /// One opaque white texel for flat-coloured quads.
    White,
}

/// Block ids that have an icon.
pub const ITEM_IDS: [u16; 4] = [1, 2, 3, 4];

impl Sprite {
    /// Every sprite, in the order the atlas packs them.
    #[must_use]
    pub fn all() -> Vec<Sprite> {
        let mut all: Vec<_> = (0..9).map(Sprite::HotbarSlot).collect();
        all.extend([
            Sprite::HotbarStartCap,
            Sprite::HotbarEndCap,
            Sprite::HotbarSelected,
            Sprite::HotbarMore,
            Sprite::Ellipses,
        ]);
        for icon in [
            TouchIcon::Jump,
            TouchIcon::Sneak,
            TouchIcon::Sprint,
            TouchIcon::Attack,
            TouchIcon::Use,
            TouchIcon::Up,
            TouchIcon::Down,
            TouchIcon::Left,
            TouchIcon::Right,
            TouchIcon::UpLeft,
            TouchIcon::UpRight,
            TouchIcon::DpadSneak,
        ] {
            all.extend([Sprite::Touch(icon, false), Sprite::Touch(icon, true)]);
        }
        for icon in [
            TopIcon::Perspective,
            TopIcon::Emote,
            TopIcon::Chat,
            TopIcon::Menu,
        ] {
            all.extend([Sprite::Top(icon, false), Sprite::Top(icon, true)]);
        }
        all.extend([
            Sprite::JoystickBase,
            Sprite::JoystickKnob,
            Sprite::Crosshair,
            Sprite::Panel,
        ]);
        for style in [
            Style::Dark,
            Style::Light,
            Style::Green,
            Style::Blue,
            Style::LightPressed,
            Style::DarkPressed,
        ] {
            for open in [Open::None, Open::Bottom, Open::Right, Open::Left] {
                all.push(Sprite::Bevel(style, open));
            }
        }
        all.extend([Sprite::Slot, Sprite::SlotPicked, Sprite::CreativeCell]);
        for icon in [
            Icon::Construction,
            Icon::Equipment,
            Icon::Items,
            Icon::Nature,
            Icon::Search,
            Icon::Chest,
            Icon::RecipeBook,
            Icon::CraftingTable,
            Icon::CraftingGrid,
            Icon::Helmet,
            Icon::Fullscreen,
            Icon::SlotHelmet,
            Icon::SlotChestplate,
            Icon::SlotLeggings,
            Icon::SlotBoots,
            Icon::SlotShield,
            Icon::ArmorPoint,
            Icon::CraftArrow,
            Icon::SearchSmall,
        ] {
            all.push(Sprite::Icon(icon));
        }
        all.extend(ITEM_IDS.map(Sprite::Item));
        all.extend([Sprite::Font, Sprite::Skin, Sprite::White]);
        all
    }

    /// Pack paths (without `.png`) this sprite is looked up under, preferred
    /// first: Bedrock's vanilla names where Bedrock has the same piece of art
    /// as one file, then Java's.
    #[must_use]
    pub fn paths(self) -> Vec<String> {
        let pressed = |base: &str, p: bool| {
            if p {
                format!("{base}_pressed")
            } else {
                base.to_owned()
            }
        };
        let v = |paths: &[&str]| paths.iter().map(|p| (*p).to_owned()).collect();
        match self {
            Sprite::HotbarSlot(i) => vec![format!("textures/ui/hotbar_{i}")],
            Sprite::HotbarStartCap => v(&["textures/ui/hotbar_start_cap"]),
            Sprite::HotbarEndCap => v(&["textures/ui/hotbar_end_cap"]),
            Sprite::HotbarSelected => v(&[
                "textures/ui/selected_hotbar_slot",
                "textures/gui/sprites/hud/hotbar_selection",
            ]),
            Sprite::Ellipses => v(&["textures/ui/elipses"]),
            Sprite::Touch(icon, p) => {
                let name = match icon {
                    TouchIcon::Jump => "jump",
                    TouchIcon::Sneak => "sneak",
                    TouchIcon::Sprint => "sprint",
                    TouchIcon::Attack => "attack",
                    TouchIcon::Use => "interact",
                    TouchIcon::Up => "up",
                    TouchIcon::Down => "down",
                    TouchIcon::Left => "left",
                    TouchIcon::Right => "right",
                    TouchIcon::UpLeft => "up_left",
                    TouchIcon::UpRight => "up_right",
                    TouchIcon::DpadSneak => "sneak_dpad",
                };
                vec![pressed(&format!("textures/gui/controls/{name}"), p)]
            }
            Sprite::Top(icon, p) => {
                let name = match icon {
                    TopIcon::Perspective => "camera_perspective",
                    TopIcon::Emote => "emote",
                    TopIcon::Chat => "chat",
                    TopIcon::Menu => "pause",
                };
                vec![pressed(&format!("textures/gui/controls/{name}"), p)]
            }
            Sprite::JoystickBase => v(&["textures/gui/controls/joystick_base"]),
            Sprite::JoystickKnob => v(&["textures/gui/controls/joystick_knob"]),
            Sprite::Crosshair => v(&[
                "textures/ui/cross_hair",
                "textures/gui/sprites/hud/crosshair",
            ]),
            Sprite::Panel => v(&["textures/ui/dialog_background_opaque"]),
            Sprite::Slot => v(&["textures/ui/cell_image"]),
            Sprite::Icon(Icon::SlotHelmet) => v(&["textures/ui/empty_armor_slot_helmet"]),
            Sprite::Icon(Icon::SlotChestplate) => v(&["textures/ui/empty_armor_slot_chestplate"]),
            Sprite::Icon(Icon::SlotLeggings) => v(&["textures/ui/empty_armor_slot_leggings"]),
            Sprite::Icon(Icon::SlotBoots) => v(&["textures/ui/empty_armor_slot_boots"]),
            Sprite::Icon(Icon::SlotShield) => v(&["textures/ui/empty_armor_slot_shield"]),
            Sprite::Icon(Icon::ArmorPoint) => v(&[
                "textures/ui/armor_empty",
                "textures/gui/sprites/hud/armor_empty",
            ]),
            Sprite::Icon(Icon::Search) => v(&["textures/ui/magnifyingGlass"]),
            Sprite::Font => v(&["font/default8", "textures/font/ascii"]),
            Sprite::Skin => v(&["textures/entity/steve"]),
            // Block icons are rendered from block textures (see `block_paths`).
            // The rest is Spady-only art with no single vanilla file.
            _ => vec![],
        }
    }

    /// Native size in GUI pixels, which is also the fallback art's size.
    #[must_use]
    pub fn size(self) -> (u32, u32) {
        match self {
            Sprite::HotbarSlot(_) | Sprite::HotbarMore => (20, 22),
            Sprite::HotbarStartCap | Sprite::HotbarEndCap => (1, 22),
            Sprite::HotbarSelected => (24, 24),
            Sprite::Ellipses => (14, 4),
            Sprite::Touch(..) => (22, 22),
            Sprite::Top(..) => (18, 18),
            Sprite::JoystickBase => (60, 60),
            Sprite::JoystickKnob => (30, 30),
            Sprite::Crosshair => (9, 9),
            Sprite::Panel => (16, 16),
            Sprite::Bevel(..) => (16, 16),
            Sprite::Slot | Sprite::SlotPicked | Sprite::CreativeCell => (18, 18),
            Sprite::Icon(Icon::ArmorPoint | Icon::SearchSmall) => (9, 9),
            Sprite::Icon(_) | Sprite::Item(_) => (16, 16),
            Sprite::Font => (128, 128),
            Sprite::Skin => (64, 64),
            Sprite::White => (1, 1),
        }
    }

    /// Border kept unscaled when the sprite is stretched, in its own native
    /// pixels; `0` stretches the whole image.
    #[must_use]
    pub fn nine_slice(self) -> u32 {
        match self {
            Sprite::Panel => 4,
            Sprite::Bevel(..) => 4,
            Sprite::Slot | Sprite::SlotPicked | Sprite::CreativeCell => 2,
            _ => 0,
        }
    }
}

/// Textures from one resource pack, keyed by pack path without `.png`.
#[derive(Clone, Debug, Default)]
pub struct PackLayer {
    pub name: String,
    pub textures: HashMap<String, Image>,
}

/// The active pack stack, bottom first. Empty means only Spady's own art.
#[derive(Clone, Debug, Default)]
pub struct UiTextures {
    pub layers: Vec<PackLayer>,
}

/// The face of a block a texture is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Face {
    Top,
    Side,
}

/// Pack paths of a block's texture, Bedrock then Java.
fn block_paths(id: u16, face: Face) -> Vec<String> {
    let names: &[&str] = match (id, face) {
        (1, _) => &["textures/blocks/stone", "textures/block/stone"],
        (2, _) => &["textures/blocks/dirt", "textures/block/dirt"],
        (3, Face::Top) => &["textures/blocks/grass_carried"],
        (3, Face::Side) => &["textures/blocks/grass_side_carried"],
        (4, _) => &["textures/blocks/water_placeholder"],
        _ => &[],
    };
    names.iter().map(|n| (*n).to_owned()).collect()
}

impl UiTextures {
    fn find(&self, paths: &[String]) -> Option<Image> {
        for layer in self.layers.iter().rev() {
            for path in paths {
                if let Some(image) = layer.textures.get(path) {
                    if image.width > 0 && image.height > 0 {
                        return Some(image.clone());
                    }
                }
            }
        }
        None
    }

    /// The image a sprite draws with: the topmost layer's file, else fallback.
    #[must_use]
    pub fn resolve(&self, sprite: Sprite) -> Image {
        if let Some(image) = self.find(&sprite.paths()) {
            return image;
        }
        if let Sprite::Item(id) = sprite {
            let top = self
                .find(&block_paths(id, Face::Top))
                .unwrap_or_else(|| block_texture(id, Face::Top));
            let side = self
                .find(&block_paths(id, Face::Side))
                .unwrap_or_else(|| block_texture(id, Face::Side));
            return iso_icon(&top, &side, if id == 4 { 200 } else { 255 });
        }
        fallback(sprite)
    }
}

/// Where one sprite landed in the atlas, in normalised texture coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    /// The packed image's own size, for nine-slice borders at any resolution.
    pub width: u32,
    pub height: u32,
}

/// Every sprite packed into one image, and where each one is.
#[derive(Clone, Debug)]
pub struct Atlas {
    pub image: Image,
    regions: HashMap<Sprite, Region>,
}

impl Atlas {
    /// Packs the resolved art of every sprite, shelf by shelf, with a one
    /// texel transparent gutter so nearest sampling never bleeds.
    #[must_use]
    pub fn build(textures: &UiTextures) -> Self {
        let mut images: Vec<_> = Sprite::all()
            .into_iter()
            .map(|s| (s, textures.resolve(s)))
            .collect();
        // Tallest first packs the shelves tighter.
        images.sort_by_key(|(_, i)| std::cmp::Reverse(i.height));
        let width = images
            .iter()
            .map(|(_, i)| i.width + 2)
            .max()
            .unwrap_or(1)
            .max(512)
            .next_power_of_two();
        let mut placements = Vec::new();
        let (mut x, mut y, mut shelf) = (1_u32, 1_u32, 0_u32);
        for (sprite, image) in &images {
            if x + image.width + 1 > width {
                x = 1;
                y += shelf + 1;
                shelf = 0;
            }
            placements.push((*sprite, x, y));
            x += image.width + 1;
            shelf = shelf.max(image.height);
        }
        let height = (y + shelf + 1).next_power_of_two();
        let mut atlas = Image::new(width, height);
        let mut regions = HashMap::new();
        for ((sprite, image), (_, px, py)) in images.iter().zip(placements) {
            for row in 0..image.height {
                let src = (row * image.width * 4) as usize;
                let dst = (((py + row) * width + px) * 4) as usize;
                let len = (image.width * 4) as usize;
                atlas.pixels[dst..dst + len].copy_from_slice(&image.pixels[src..src + len]);
            }
            regions.insert(
                *sprite,
                Region {
                    u0: px as f32 / width as f32,
                    v0: py as f32 / height as f32,
                    u1: (px + image.width) as f32 / width as f32,
                    v1: (py + image.height) as f32 / height as f32,
                    width: image.width,
                    height: image.height,
                },
            );
        }
        Self {
            image: atlas,
            regions,
        }
    }

    #[must_use]
    pub fn region(&self, sprite: Sprite) -> Region {
        self.regions[&sprite]
    }
}

// Spady's own art. Every pixel below is placed by hand or by a formula here;
// none is copied from a Mojang texture. The greys are the ones Bedrock's
// screens use, measured off screenshots.
const CLEAR: [u8; 4] = [0, 0, 0, 0];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];
const PANEL: [u8; 4] = [198, 198, 198, 255];
const PANEL_SHADE: [u8; 4] = [85, 85, 85, 255];
const SLOT: [u8; 4] = [139, 139, 139, 255];
const SLOT_DARK: [u8; 4] = [55, 55, 55, 255];
/// Ink of the armor-slot outlines.
const OUTLINE: [u8; 4] = [24, 32, 34, 255];

const fn rgb(hex: u32) -> [u8; 4] {
    [(hex >> 16) as u8, (hex >> 8) as u8, hex as u8, 255]
}

const fn rgba(hex: u32, a: u8) -> [u8; 4] {
    [(hex >> 16) as u8, (hex >> 8) as u8, hex as u8, a]
}

/// A small deterministic hash, for texture noise that never changes.
fn noise(x: i32, y: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h
}

fn shade(c: [u8; 4], f: f32) -> [u8; 4] {
    let s = |v: u8| (f32::from(v) * f).round().clamp(0.0, 255.0) as u8;
    [s(c[0]), s(c[1]), s(c[2]), c[3]]
}

/// Self-made art for `sprite`, at its native size.
#[must_use]
pub fn fallback(sprite: Sprite) -> Image {
    let (w, h) = sprite.size();
    let mut image = Image::new(w, h);
    let (wi, hi) = (w as i32, h as i32);
    match sprite {
        Sprite::HotbarSlot(i) => hotbar_cell(&mut image, u32::from(i), false),
        Sprite::HotbarMore => hotbar_cell(&mut image, 9, true),
        Sprite::HotbarStartCap | Sprite::HotbarEndCap => {
            image.fill(0, 0, wi, hi, BLACK);
        }
        Sprite::HotbarSelected => {
            image.fill(0, 0, wi, hi, BLACK);
            image.fill(1, 1, wi - 2, hi - 2, rgb(0xd6e8d2));
            image.fill(2, 2, wi - 4, hi - 4, rgb(0xa1b39d));
            image.fill(3, 3, wi - 6, hi - 6, rgb(0x5f6d5c));
            image.fill(4, 4, wi - 8, hi - 8, CLEAR);
            // A brighter corner where the light falls, as on Bedrock's frame.
            image.fill(1, 1, 2, 1, WHITE);
            image.put(1, 2, WHITE);
            image.put(wi - 3, hi - 3, rgb(0xf5faf4));
            image.put(wi - 4, hi - 3, rgb(0xf5faf4));
        }
        Sprite::Ellipses => {
            for dot in 0..3 {
                let x = dot * 5 + 1;
                image.fill(x, 0, 2, 1, rgb(0x7e8c8c));
                image.fill(x - 1, 1, 1, 2, rgb(0x7e8c8c));
                image.fill(x, 1, 2, 2, rgb(0xd0cfca));
                image.put(x + 1, 2, rgb(0xb8bab7));
                image.fill(x + 2, 1, 1, 2, rgb(0x667272));
                image.fill(x, 3, 2, 1, rgb(0x667272));
            }
        }
        Sprite::Touch(icon, pressed) => touch_button(&mut image, icon, pressed),
        Sprite::Top(icon, pressed) => top_button(&mut image, icon, pressed),
        Sprite::JoystickBase => {
            let edge = rgba(0x000000, 64);
            rounded_ring(&mut image, 0, edge);
            image.fill(1, 1, wi - 2, hi - 2, rgba(0xffffff, 10));
            image.fill(3, 3, wi - 6, hi - 6, rgba(0xffffff, 6));
            image.fill(6, 6, wi - 12, hi - 12, rgba(0xffffff, 3));
        }
        Sprite::JoystickKnob => {
            let edge = rgba(0x000000, 60);
            rounded_ring(&mut image, 0, edge);
            image.fill(1, 1, wi - 2, hi - 2, rgba(0x6e7884, 72));
            image.fill(3, 3, wi - 6, hi - 6, rgba(0x7a8696, 60));
        }
        Sprite::Crosshair => {
            image.fill(4, 0, 1, 9, WHITE);
            image.fill(0, 4, 9, 1, WHITE);
        }
        Sprite::Panel => panel(&mut image),
        Sprite::Bevel(style, open) => bevel(&mut image, style, open),
        Sprite::Slot => slot(&mut image, SLOT_DARK, WHITE, SLOT),
        Sprite::SlotPicked => {
            slot(&mut image, SLOT_DARK, WHITE, rgb(0xa8a8a8));
            image.fill(1, 1, wi - 2, 1, WHITE);
            image.fill(1, 1, 1, hi - 2, WHITE);
            image.fill(wi - 2, 1, 1, hi - 2, WHITE);
            image.fill(1, hi - 2, wi - 2, 1, WHITE);
        }
        Sprite::CreativeCell => {
            image.fill(0, 0, wi, hi, rgb(0x8a8a8a));
            image.fill(0, 0, wi, 1, rgb(0xa5a5a5));
            image.fill(0, 0, 1, hi, rgb(0xa5a5a5));
            image.fill(0, hi - 1, wi, 1, rgb(0x393939));
            image.fill(wi - 1, 0, 1, hi, rgb(0x393939));
        }
        Sprite::Icon(icon) => draw_icon(&mut image, icon),
        Sprite::Item(id) => {
            image = iso_icon(
                &block_texture(id, Face::Top),
                &block_texture(id, Face::Side),
                255,
            );
        }
        Sprite::Font => image = super::font::sheet(),
        Sprite::Skin => {
            let skin = crate::hand::embedded_skin();
            image = Image {
                width: skin.width,
                height: skin.height,
                pixels: skin.pixels,
            };
        }
        Sprite::White => image.fill(0, 0, 1, 1, WHITE),
    }
    image
}

/// One hotbar cell: a light-over-dark grey frame, a slate inner shadow on
/// the top and left, and a speckled dark green-grey well. The last cell
/// (`more`) is the brown open-inventory button.
fn hotbar_cell(image: &mut Image, seed: u32, more: bool) {
    let (w, h) = (image.width as i32, image.height as i32);
    image.fill(0, 0, w, 1, BLACK);
    image.fill(0, h - 1, w, 1, BLACK);
    let (light, dark) = if more {
        (rgb(0x939393), rgb(0x5d5d5d))
    } else {
        (rgb(0x939393), rgb(0x606060))
    };
    // Frame: one light then one dark line all round, light on the left.
    image.fill(0, 1, w, 1, light);
    image.fill(0, 2, w, 1, dark);
    image.fill(0, h - 3, w, 1, rgb(0x7e7e7e));
    image.fill(0, h - 2, w, 1, rgb(0x5d5d5d));
    image.fill(0, 1, 1, h - 2, light);
    image.fill(1, 2, 1, h - 4, dark);
    image.fill(w - 2, 2, 1, h - 4, rgb(0x7e7e7e));
    image.fill(w - 1, 2, 1, h - 4, rgb(0x626262));
    let base = if more { rgb(0x827b6b) } else { rgb(0x495348) };
    for y in 3..h - 3 {
        for x in 2..w - 2 {
            let n = noise(x, y, seed + 17) % 16;
            let c = match n {
                0 => shade(base, 0.86),
                1 => shade(base, 1.08),
                2 => shade(base, 0.93),
                _ => base,
            };
            image.put(x, y, c);
        }
    }
    if more {
        image.fill(2, 3, 1, h - 6, rgb(0x8b8380));
        image.fill(w - 3, 3, 1, h - 6, rgb(0x564f3f));
        image.fill(2, h - 4, w - 4, 1, rgb(0x564f3f));
    } else {
        image.fill(2, 3, w - 4, 1, rgb(0x313b47));
        image.fill(2, 3, 1, h - 6, rgb(0x313b47));
    }
}

/// The black outline of a box with its corners cut by one pixel, inset by
/// `inset`.
fn rounded_ring(image: &mut Image, inset: i32, c: [u8; 4]) {
    let (w, h) = (
        image.width as i32 - 2 * inset,
        image.height as i32 - 2 * inset,
    );
    let (x, y) = (inset, inset);
    image.fill(x + 1, y, w - 2, 1, c);
    image.fill(x + 1, y + h - 1, w - 2, 1, c);
    image.fill(x, y + 1, 1, h - 2, c);
    image.fill(x + w - 1, y + 1, 1, h - 2, c);
}

/// Bedrock's translucent touch button: a dark rim with cut corners, a mid
/// grey face with a lighter rounded centre, a darker lip along the bottom,
/// and the glyph in the rim colour. Drawn opaque here; the HUD draws it at
/// half opacity, as Bedrock's default interface opacity does.
fn touch_button(image: &mut Image, icon: TouchIcon, pressed: bool) {
    let (w, h) = (image.width as i32, image.height as i32);
    let rim = rgb(0x000000);
    let (face, centre, lip) = if pressed {
        (rgb(0x8c8c8c), rgb(0xaaaaaa), rgb(0x6a6a6a))
    } else {
        (rgb(0x696969), rgb(0x828282), rgb(0x373737))
    };
    rounded_ring(image, 0, rim);
    image.fill(1, 1, w - 2, h - 2, face);
    for (x, y) in [(1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2)] {
        image.put(x, y, rim);
    }
    let sink = i32::from(pressed);
    // The lighter centre, its corners cut.
    image.fill(4, 3 + sink, w - 8, h - 8, centre);
    image.fill(3, 4 + sink, w - 6, h - 10, centre);
    if !pressed {
        image.fill(2, h - 3, w - 4, 2, lip);
    }
    let ink = rim;
    let (cx, cy) = (w / 2, h / 2 - 1 + sink);
    let glyph = |image: &mut Image, rows: &[&str]| {
        let gw = rows[0].len() as i32;
        let gh = rows.len() as i32;
        image.draw(cx - gw / 2, cy - gh / 2, rows, &[('#', ink)]);
    };
    match icon {
        TouchIcon::Jump => glyph(
            image,
            &[
                "....##....",
                "...####...",
                "..######..",
                "....##....",
                ".#..##..#.",
                ".#..##..#.",
                "#........#",
                "#........#",
                "..........",
                ".########.",
            ],
        ),
        TouchIcon::Sneak => glyph(
            image,
            &[
                "#........#",
                "#........#",
                ".#..##..#.",
                ".#..##..#.",
                "....##....",
                "..######..",
                "...####...",
                "....##....",
                "..........",
                ".########.",
            ],
        ),
        TouchIcon::Sprint => glyph(
            image,
            &[
                "###..###..",
                ".###..###.",
                "..###..###",
                "...###..##",
                "..###..###",
                ".###..###.",
                "###..###..",
            ],
        ),
        TouchIcon::Attack => glyph(
            image,
            &[
                ".........###",
                "........####",
                ".......####.",
                "......####..",
                "##...####...",
                ".##.####....",
                "..#####.....",
                "...###......",
                "..#####.....",
                ".###..##....",
                "###.........",
                "##..........",
            ],
        ),
        TouchIcon::Use => glyph(
            image,
            &[
                ".....#.....",
                ".....#.....",
                ".....#.....",
                "...........",
                "...........",
                "###.....###",
                "...........",
                "...........",
                ".....#.....",
                ".....#.....",
                ".....#.....",
            ],
        ),
        TouchIcon::Up => glyph(
            image,
            &[
                "....##....",
                "...####...",
                "..######..",
                ".########.",
                "##########",
            ],
        ),
        TouchIcon::Down => glyph(
            image,
            &[
                "##########",
                ".########.",
                "..######..",
                "...####...",
                "....##....",
            ],
        ),
        TouchIcon::Left => glyph(
            image,
            &[
                "....#", "...##", "..###", ".####", "#####", "#####", ".####", "..###", "...##",
                "....#",
            ],
        ),
        TouchIcon::Right => glyph(
            image,
            &[
                "#....", "##...", "###..", "####.", "#####", "#####", "####.", "###..", "##...",
                "#....",
            ],
        ),
        TouchIcon::UpLeft => glyph(
            image,
            &[
                "#######", "######.", "#####..", "######.", "###.###", "##...##", "#.....#",
            ],
        ),
        TouchIcon::UpRight => glyph(
            image,
            &[
                "#######", ".######", "..#####", ".######", "###.###", "##...##", "#.....#",
            ],
        ),
        TouchIcon::DpadSneak => glyph(
            image,
            &[
                "...##...", "..####..", ".######.", "########", "########", ".######.", "..####..",
                "...##...",
            ],
        ),
    }
}

/// A button of the top strip: opaque blue-grey with a dark rim, a darker
/// band along the bottom and the glyph in the rim colour.
fn top_button(image: &mut Image, icon: TopIcon, pressed: bool) {
    let (w, h) = (image.width as i32, image.height as i32);
    let rim = rgb(0x222933);
    let (face, band, corner) = if pressed {
        (rgb(0xaab3bd), rgb(0xaab3bd), rgb(0xaab3bd))
    } else {
        (rgb(0x88919a), rgb(0x4f5762), rgb(0x626973))
    };
    rounded_ring(image, 0, rim);
    image.fill(1, 1, w - 2, h - 2, face);
    for (x, y) in [(1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2)] {
        image.put(x, y, rim);
    }
    image.fill(2, h - 3, w - 4, 2, band);
    image.fill(1, h - 4, 1, 2, corner);
    image.fill(w - 2, h - 4, 1, 2, rgb(0x343c47));
    let sink = i32::from(pressed);
    let draw = |image: &mut Image, rows: &[&str]| {
        let gw = rows[0].len() as i32;
        image.draw((w - gw) / 2, 3 + sink, rows, &[('#', rim)]);
    };
    match icon {
        TopIcon::Perspective => draw(
            image,
            &[
                "..............",
                "....######....",
                "..##.#..###...",
                ".#...#####.##.",
                "#....#####...#",
                ".#...#####..#.",
                "..##..###.##..",
                "....######....",
            ],
        ),
        TopIcon::Emote => draw(
            image,
            &[
                "...#####...",
                "...#...#.##",
                ".###.#.##.#",
                "#..#...#..#",
                "#..##.##.##",
                ".###...###.",
                "...#...#...",
                "...#.###...",
                "...#.#.....",
                "...###.....",
            ],
        ),
        TopIcon::Chat => draw(
            image,
            &[
                ".##########.",
                "#..........#",
                "#.##.##.##.#",
                "#.##.##.##.#",
                "#..........#",
                ".####..####.",
                "....#.#.....",
                "....##......",
            ],
        ),
        TopIcon::Menu => draw(
            image,
            &[
                "........", "########", "########", "........", "........", "########", "########",
                "........", "........", "########", "########",
            ],
        ),
    }
}

/// The light dialog background: black rim with cut corners, two pixels of
/// white on the top and left, two of dark grey on the bottom and right.
fn panel(image: &mut Image) {
    let (w, h) = (image.width as i32, image.height as i32);
    rounded_ring(image, 0, BLACK);
    image.fill(1, 1, w - 2, h - 2, PANEL);
    image.fill(1, 1, w - 3, 2, WHITE);
    image.fill(1, 1, 2, h - 3, WHITE);
    image.fill(3, h - 3, w - 4, 2, PANEL_SHADE);
    image.fill(w - 3, 3, 2, h - 4, PANEL_SHADE);
    image.put(w - 3, 1, PANEL);
    image.put(1, h - 3, PANEL);
    image.put(w - 2, h - 2, BLACK);
    image.put(1, 1, BLACK);
}

/// A bevelled box in `style`. The `open` edge has no rim or shading, so the
/// box runs into the panel it belongs to.
fn bevel(image: &mut Image, style: Style, open: Open) {
    let (w, h) = (image.width as i32, image.height as i32);
    let (rim, light, face, dark) = match style {
        Style::Dark => (BLACK, rgb(0xc4c4c4), rgb(0x626262), rgb(0x2c2c2c)),
        Style::DarkPressed => (BLACK, rgb(0x2c2c2c), rgb(0x4a4a4a), rgb(0x4a4a4a)),
        Style::Light => (BLACK, WHITE, PANEL, PANEL_SHADE),
        Style::LightPressed => (BLACK, rgb(0x8b8b8b), rgb(0xb0b0b0), rgb(0xb0b0b0)),
        Style::Green => (WHITE, rgb(0x64a851), rgb(0x208305), rgb(0x175d04)),
        Style::Blue => (WHITE, rgb(0xe5e8fb), rgb(0x9da9f1), rgb(0x757fba)),
    };
    rounded_ring(image, 0, rim);
    image.fill(1, 1, w - 2, h - 2, face);
    image.fill(1, 1, w - 2, 2, light);
    image.fill(1, 1, 2, h - 2, light);
    image.fill(1, h - 3, w - 2, 2, dark);
    image.fill(w - 3, 1, 2, h - 2, dark);
    image.fill(3, 3, w - 6, h - 6, face);
    image.put(w - 3, 1, face);
    image.put(1, h - 3, face);
    image.put(1, 1, rim);
    image.put(w - 2, h - 2, rim);
    match open {
        Open::None => {}
        Open::Bottom => {
            image.fill(1, h - 4, w - 2, 4, face);
            image.fill(1, h - 4, 2, 4, light);
            image.fill(w - 3, h - 4, 2, 4, dark);
            image.fill(0, h - 4, 1, 4, rim);
            image.fill(w - 1, h - 4, 1, 4, rim);
        }
        Open::Right => {
            image.fill(w - 4, 1, 4, h - 2, face);
            image.fill(w - 4, 1, 4, 2, light);
            image.fill(w - 4, h - 3, 4, 2, dark);
            image.fill(w - 4, 0, 4, 1, rim);
            image.fill(w - 4, h - 1, 4, 1, rim);
        }
        Open::Left => {
            image.fill(0, 1, 4, h - 2, face);
            image.fill(0, 1, 4, 2, light);
            image.fill(0, h - 3, 4, 2, dark);
            image.fill(0, 0, 4, 1, rim);
            image.fill(0, h - 1, 4, 1, rim);
        }
    }
}

/// A Java-style slot: dark top and left, white bottom and right, the two
/// corners where they meet in the face colour.
fn slot(image: &mut Image, dark: [u8; 4], light: [u8; 4], face: [u8; 4]) {
    let (w, h) = (image.width as i32, image.height as i32);
    image.fill(0, 0, w, h, face);
    image.fill(0, 0, w - 1, 1, dark);
    image.fill(0, 0, 1, h - 1, dark);
    image.fill(1, h - 1, w - 1, 1, light);
    image.fill(w - 1, 1, 1, h - 1, light);
}

/// A 16x16 block face texture in Spady's flat world colours, with a little
/// noise so icons read as blocks rather than flat shapes.
fn block_texture(id: u16, face: Face) -> Image {
    let mut image = Image::new(16, 16);
    let color = |c: [f32; 3]| {
        [
            (c[0] * 255.0) as u8,
            (c[1] * 255.0) as u8,
            (c[2] * 255.0) as u8,
            255,
        ]
    };
    let base = color(super::block_color(id));
    let dirt = color(super::block_color(2));
    for y in 0..16 {
        for x in 0..16 {
            let mut c = if id == 3 && face == Face::Side && y > 3 - (noise(x, 0, 5) % 2) as i32 {
                dirt
            } else {
                base
            };
            let n = noise(x, y, u32::from(id) * 31 + face as u32);
            c = match n % 7 {
                0 => shade(c, 0.88),
                1 => shade(c, 1.07),
                _ => c,
            };
            image.put(x, y, c);
        }
    }
    image
}

/// Renders a 16x16 isometric cube icon from a top and a side texture: top
/// face full bright, front-left at 80%, front-right at 61%, the shading
/// Bedrock's inventory uses.
fn iso_icon(top: &Image, side: &Image, alpha: u8) -> Image {
    let mut out = Image::new(16, 16);
    for py in 0..16 {
        for px in 0..16 {
            let (x, y) = (px as f32 + 0.5, py as f32 + 0.5);
            // Top rhombus: back (8,0), right (16,4), front (8,8), left (0,4).
            let a = ((x - 8.0) / 8.0 + y / 4.0) * 0.5;
            let b = (y / 4.0 - (x - 8.0) / 8.0) * 0.5;
            let mut c = if (0.0..1.0).contains(&a) && (0.0..1.0).contains(&b) {
                Some(top.sample(a, b))
            } else {
                None
            };
            if c.is_none() && x < 8.0 {
                let s = x / 8.0;
                let t = (y - 4.0 - 4.0 * s) / 8.0;
                if (0.0..1.0).contains(&t) {
                    c = Some(shade(side.sample(s, t), 0.8));
                }
            }
            if c.is_none() && x >= 8.0 {
                let s = (x - 8.0) / 8.0;
                let t = (y - 8.0 + 4.0 * s) / 8.0;
                if (0.0..1.0).contains(&t) {
                    c = Some(shade(side.sample(s, t), 0.61));
                }
            }
            if let Some(mut c) = c {
                c[3] = c[3].min(alpha);
                out.put(px, py, c);
            }
        }
    }
    out
}

/// Procedural textures for tab icons (bricks, planks, a crafting table top).
fn pattern(kind: u8, face: Face) -> Image {
    let mut image = Image::new(16, 16);
    for y in 0..16_i32 {
        for x in 0..16_i32 {
            let n = noise(x, y, u32::from(kind) * 7 + face as u32);
            let c = match kind {
                // Bricks: red courses four pixels high, light mortar.
                0 => {
                    let course = y / 4;
                    let offset = if course % 2 == 0 { 0 } else { 4 };
                    if y % 4 == 3 || (x + offset) % 8 == 7 {
                        rgb(0xb7aba3)
                    } else if n.is_multiple_of(5) {
                        rgb(0x7d4536)
                    } else {
                        rgb(0x9c5848)
                    }
                }
                // Chest: planks with a dark rim and band.
                1 => {
                    if x == 0 || x == 15 || y == 0 || y == 15 || (face == Face::Side && y == 5) {
                        rgb(0x3b240f)
                    } else if n.is_multiple_of(4) {
                        rgb(0x8a5a2b)
                    } else {
                        rgb(0xa8743d)
                    }
                }
                // Crafting table: a top split into a grid, plank sides.
                _ => {
                    if face == Face::Top {
                        if x == 0 || x == 15 || y == 0 || y == 15 {
                            rgb(0x6b4a2a)
                        } else if x % 5 == 0 || y % 5 == 0 {
                            rgb(0x4e3214)
                        } else {
                            rgb(0xb0824c)
                        }
                    } else if y < 3 {
                        rgb(0x6b4a2a)
                    } else if (4..9).contains(&x) && (5..12).contains(&y) && n.is_multiple_of(3) {
                        rgb(0x9a9a9a)
                    } else if n.is_multiple_of(4) {
                        rgb(0x7a5530)
                    } else {
                        rgb(0x93683b)
                    }
                }
            };
            image.put(x, y, c);
        }
    }
    image
}

fn draw_icon(image: &mut Image, icon: Icon) {
    const K: [u8; 4] = BLACK;
    match icon {
        Icon::Construction => {
            *image = iso_icon(&pattern(0, Face::Top), &pattern(0, Face::Side), 255)
        }
        Icon::Chest => {
            *image = iso_icon(&pattern(1, Face::Top), &pattern(1, Face::Side), 255);
            image.fill(3, 8, 2, 3, rgb(0xc8c8c8));
            image.put(3, 10, rgb(0x6a6a6a));
        }
        Icon::CraftingTable => {
            *image = iso_icon(&pattern(2, Face::Top), &pattern(2, Face::Side), 255);
        }
        Icon::Nature => {
            let grass_top = block_texture(3, Face::Top);
            let grass_side = block_texture(3, Face::Side);
            *image = iso_icon(&grass_top, &grass_side, 255);
            image.fill(9, 0, 1, 4, rgb(0x2f7d1a));
            image.fill(8, 0, 3, 1, rgb(0xf4e04a));
            image.put(9, 0, rgb(0xfff8a0));
            image.put(5, 2, rgb(0x2f7d1a));
            image.put(5, 1, rgb(0x5fb83a));
        }
        Icon::Equipment => image.draw(
            0,
            0,
            &[
                "............kkk.",
                "...........kwck.",
                "..........kwcCk.",
                ".........kwcCk..",
                "........kwcCk...",
                ".......kwcCk....",
                "..kk..kwcCk.....",
                "..kCkkwcCk......",
                "...kCkcCk.......",
                "....kCCk........",
                "....kbCCk.......",
                "...kbBkkCk......",
                "..kbBk..kk......",
                ".kbBk...........",
                ".kBk............",
                ".kk.............",
            ],
            &[
                ('k', K),
                ('w', rgb(0xa8fff0)),
                ('c', rgb(0x35eacb)),
                ('C', rgb(0x1f8a78)),
                ('b', rgb(0x7a5a32)),
                ('B', rgb(0x49331c)),
            ],
        ),
        Icon::Items => image.draw(
            0,
            0,
            &[
                "................",
                "................",
                "................",
                "..............k.",
                "..............y.",
                "..kkkkkkkkkkkkk.",
                ".kwwwkrrrrrrrrk.",
                ".kwwwkrrrrrrrrk.",
                ".kWWWkRRRRRRRRk.",
                ".kkkkkkkkkkkkkk.",
                ".kbbbbbbbbbbbbk.",
                ".kbkkkkkkkkkkbk.",
                ".kbk........kbk.",
                ".kkk........kkk.",
                "................",
                "................",
            ],
            &[
                ('k', K),
                ('w', rgb(0xebebeb)),
                ('W', rgb(0xbebebe)),
                ('r', rgb(0xa02828)),
                ('R', rgb(0x720000)),
                ('b', rgb(0x7a5a32)),
                ('y', rgb(0xf0b030)),
            ],
        ),
        Icon::Search => image.draw(
            0,
            0,
            &[
                "................",
                "....kkkkk.......",
                "...kGGgggk......",
                "..kGGggggdk.....",
                "..kGgggggdk.....",
                "..kggggggdk.....",
                "..kggggggdk.....",
                "..kgggggddk.....",
                "...kdddddk......",
                "....kkkkkbb.....",
                ".........bBb....",
                "..........bBb...",
                "...........bBb..",
                "............bBk.",
                ".............kk.",
                "................",
            ],
            &[
                ('k', rgb(0x323f48)),
                ('G', rgb(0xc5e4ff)),
                ('g', rgb(0xa1cef8)),
                ('d', rgb(0x7596b7)),
                ('b', rgb(0x7a5a32)),
                ('B', rgb(0x443b2c)),
            ],
        ),
        Icon::RecipeBook => image.draw(
            0,
            0,
            &[
                "................",
                "................",
                "..kkkkk..kkkkk..",
                ".kgwwwwkkwwwwgk.",
                ".kgwwwwwkwwwwgk.",
                ".kgwwwwwkwwwwgk.",
                ".kgwwwwwkwwwwgk.",
                ".kgwwwwwkwwwwgk.",
                ".kgwwwwwkwwwwgk.",
                ".kgWWWWWkWWWWgk.",
                ".kgggggkkkggggk.",
                "..kkkkkk.kkkkk..",
                "................",
                "................",
                "................",
                "................",
            ],
            &[
                ('k', K),
                ('w', rgb(0xf6f1eb)),
                ('W', rgb(0xc9c2b6)),
                ('g', rgb(0x57ad56)),
            ],
        ),
        Icon::Helmet => image.draw(
            0,
            0,
            &[
                "................",
                ".....kkkkkk.....",
                "...kkwwwwwgkk...",
                "..kwwwwwwwwggk..",
                "..kwwwwwwwwggk..",
                ".kwwwwwwwwwwggk.",
                ".kwwkkkkkkkkdgk.",
                ".kwkddddddddkgk.",
                ".kwkdd....ddkgk.",
                ".kwk........kdk.",
                ".kwk........kdk.",
                ".kgk........kdk.",
                "..k..........k..",
                "................",
                "................",
                "................",
            ],
            &[
                ('k', rgb(0x202020)),
                ('w', rgb(0xe6e6e6)),
                ('g', rgb(0xa6a6a6)),
                ('d', rgb(0x3a3a3a)),
            ],
        ),
        Icon::CraftingGrid => image.draw(
            0,
            0,
            &[
                "................",
                ".kkkkkkkkkkkkkk.",
                ".kbbbbbbbbbbbbk.",
                ".kbttdttdttdtbk.",
                ".kbttdttdttdtbk.",
                ".kbddddddddddbk.",
                ".kbttdttdttdtbk.",
                ".kbttdttdttdtbk.",
                ".kbddddddddddbk.",
                ".kbttdttdttdtbk.",
                ".kbttdttdttdtbk.",
                ".kbddddddddddbk.",
                ".kbbbbbbbbbbbbk.",
                ".kkkkkkkkkkkkkk.",
                "................",
                "................",
            ],
            &[
                ('k', rgb(0x3b240f)),
                ('b', rgb(0x8a5a2b)),
                ('t', rgb(0xc08a50)),
                ('d', rgb(0x5a3a18)),
            ],
        ),
        Icon::Fullscreen => image.draw(
            0,
            0,
            &[
                "................",
                ".dddd......dddd.",
                ".ddd........ddd.",
                ".dd.d......d.dd.",
                ".d...d....d...d.",
                "......d..d......",
                "................",
                "................",
                "................",
                "................",
                "......d..d......",
                ".d...d....d...d.",
                ".dd.d......d.dd.",
                ".ddd........ddd.",
                ".dddd......dddd.",
                "................",
            ],
            &[('d', rgb(0x3d3d3d))],
        ),
        Icon::SlotHelmet => image.draw(
            0,
            0,
            &[
                "................",
                "....kkkkkkkk....",
                "...k........k...",
                "..k..........k..",
                "..k..........k..",
                "..k..........k..",
                "..k..kk..kk..k..",
                "..k..........k..",
                "..k..........k..",
                "..k..........k..",
                "...k........k...",
                "....k......k....",
                ".....kkkkkk.....",
                "................",
                "................",
                "................",
            ],
            &[('k', OUTLINE)],
        ),
        Icon::SlotChestplate => image.draw(
            0,
            0,
            &[
                "................",
                ".kkkk......kkkk.",
                "k....k....k....k",
                "k.....kkkk.....k",
                "k..............k",
                "k..............k",
                ".kk..........kk.",
                "...k........k...",
                "...k........k...",
                "...k........k...",
                "...k........k...",
                "...k........k...",
                "...k........k...",
                "....kkkkkkkk....",
                "................",
                "................",
            ],
            &[('k', OUTLINE)],
        ),
        Icon::SlotLeggings => image.draw(
            0,
            0,
            &[
                "................",
                "..kkkkkkkkkkkk..",
                "..k..........k..",
                "..k..........k..",
                "..k....kk....k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..k...k..k...k..",
                "..kkkkk..kkkkk..",
                "................",
                "................",
            ],
            &[('k', OUTLINE)],
        ),
        Icon::SlotBoots => image.draw(
            0,
            0,
            &[
                "................",
                "................",
                "..kkkk....kkkk..",
                "..k..k....k..k..",
                "..k..k....k..k..",
                "..k..k....k..k..",
                "..k..k....k..k..",
                "..k..k....k..k..",
                "..k...k..k...k..",
                ".k.....k.k....k.",
                "k......k.k.....k",
                "k......k.k.....k",
                "kkkkkkkk.kkkkkkk",
                "................",
                "................",
                "................",
            ],
            &[('k', OUTLINE)],
        ),
        Icon::SlotShield => image.draw(
            0,
            0,
            &[
                "................",
                "..kkkkkkkkkkkk..",
                "..k..........k..",
                "..k..........k..",
                "..k..........k..",
                "..k..........k..",
                "..k..........k..",
                "..k..........k..",
                "...k........k...",
                "...k........k...",
                "....k......k....",
                ".....k....k.....",
                "......kkkk......",
                "................",
                "................",
                "................",
            ],
            &[('k', OUTLINE)],
        ),
        Icon::ArmorPoint => image.draw(
            0,
            0,
            &[
                "kk.....kk",
                "kdk...kdk",
                "kddkkkddk",
                "kdddddddk",
                ".kdddddk.",
                ".kdddddk.",
                ".kdddddk.",
                ".kdddddk.",
                ".kkkkkkk.",
            ],
            &[('k', K), ('d', rgb(0x3d3d3d))],
        ),
        Icon::CraftArrow => image.draw(
            0,
            0,
            &[
                "................",
                "..........a.....",
                "..........aa....",
                "..........aaa...",
                "..........aaaa..",
                "..........aaaaa.",
                "aaaaaaaaaaaaaaaa",
                "aaaaaaaaaaaaaaaa",
                "aaaaaaaaaaaaaaaa",
                "..........aaaaa.",
                "..........aaaa..",
                "..........aaa...",
                "..........aa....",
                "..........a.....",
                "................",
                "................",
            ],
            &[('a', SLOT)],
        ),
        Icon::SearchSmall => image.draw(
            0,
            0,
            &[
                ".####....",
                "#....#...",
                "#....#...",
                "#....#...",
                "#....#...",
                ".####.#..",
                "......##.",
                ".......##",
                "........#",
            ],
            &[('#', rgb(0xc6c6c6))],
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sprite_has_fallback_art_of_its_native_size() {
        for sprite in Sprite::all() {
            let image = UiTextures::default().resolve(sprite);
            assert_eq!((image.width, image.height), sprite.size(), "{sprite:?}");
            assert!(
                image.pixels.chunks(4).any(|p| p[3] > 0),
                "{sprite:?} is fully transparent"
            );
        }
    }

    #[test]
    fn atlas_regions_do_not_overlap_and_hold_the_sprites_pixels() {
        let atlas = Atlas::build(&UiTextures::default());
        let all = Sprite::all();
        for (i, a) in all.iter().enumerate() {
            let ra = atlas.region(*a);
            for b in &all[i + 1..] {
                let rb = atlas.region(*b);
                let apart = ra.u1 <= rb.u0 || rb.u1 <= ra.u0 || ra.v1 <= rb.v0 || rb.v1 <= ra.v0;
                assert!(apart, "{a:?} overlaps {b:?}");
            }
        }
        let white = atlas.region(Sprite::White);
        let x = (white.u0 * atlas.image.width as f32) as u32;
        let y = (white.v0 * atlas.image.height as f32) as u32;
        assert_eq!(atlas.image.pixel(x, y), WHITE);
    }

    #[test]
    fn the_topmost_pack_layer_wins_and_removing_it_restores_the_fallback() {
        let mut textures = UiTextures::default();
        let mut red = Image::new(40, 44);
        red.fill(0, 0, 40, 44, [255, 0, 0, 255]);
        let mut green = Image::new(20, 22);
        green.fill(0, 0, 20, 22, [0, 255, 0, 255]);
        textures.layers.push(PackLayer {
            name: "base".into(),
            textures: HashMap::from([("textures/ui/hotbar_0".into(), green)]),
        });
        textures.layers.push(PackLayer {
            name: "hd".into(),
            textures: HashMap::from([("textures/ui/hotbar_0".into(), red.clone())]),
        });
        assert_eq!(textures.resolve(Sprite::HotbarSlot(0)), red);
        // Pack art can be any resolution; the GUI size stays the same.
        let atlas = Atlas::build(&textures);
        assert_eq!(atlas.region(Sprite::HotbarSlot(0)).width, 40);
        assert_eq!(Sprite::HotbarSlot(0).size(), (20, 22));
        textures.layers.pop();
        textures.layers.pop();
        assert_eq!(
            textures.resolve(Sprite::HotbarSlot(0)),
            fallback(Sprite::HotbarSlot(0))
        );
    }

    #[test]
    fn a_pack_block_texture_redraws_that_blocks_icon() {
        let mut textures = UiTextures::default();
        let before = textures.resolve(Sprite::Item(1));
        let mut red = Image::new(16, 16);
        red.fill(0, 0, 16, 16, [200, 0, 0, 255]);
        textures.layers.push(PackLayer {
            name: "java".into(),
            textures: HashMap::from([("textures/block/stone".into(), red)]),
        });
        let after = textures.resolve(Sprite::Item(1));
        assert_ne!(before, after);
        // The top face keeps the texture's colour at full brightness.
        assert_eq!(after.pixel(8, 3), [200, 0, 0, 255]);
        // The right face is shaded darker than the left.
        assert!(after.pixel(12, 10)[0] < after.pixel(3, 10)[0]);
    }

    #[test]
    fn java_pack_paths_are_recognised_where_java_has_the_same_art() {
        assert!(Sprite::HotbarSelected
            .paths()
            .contains(&"textures/gui/sprites/hud/hotbar_selection".to_owned()));
        assert!(Sprite::Font
            .paths()
            .contains(&"textures/font/ascii".to_owned()));
        assert_eq!(
            Sprite::Touch(TouchIcon::UpLeft, true).paths(),
            ["textures/gui/controls/up_left_pressed"]
        );
    }
}
