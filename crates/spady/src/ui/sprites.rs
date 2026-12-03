//! UI art as a stack of resource-pack layers over self-made fallback sprites.
//!
//! Every piece of UI art is a [`Sprite`] with the texture paths a Bedrock pack
//! (and, where one exists, a Java pack) stores it under. [`UiTextures`] keeps
//! an ordered list of [`PackLayer`]s; the topmost layer that has a file for a
//! sprite wins and anything no layer supplies falls back to Spady's own art,
//! drawn in code at Bedrock's native GUI-pixel size. No Mojang texture ships
//! with Spady.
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
}

/// Direction art of the touch D-pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arrow {
    Up,
    Down,
    Left,
    Right,
    UpLeft,
    UpRight,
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
    /// The 14x4 dots of the open-inventory cell at the hotbar's end.
    Ellipses,
    /// D-pad arrow, normal or pressed.
    Arrow(Arrow, bool),
    /// D-pad centre sneak, normal or pressed (pressed = sneaking).
    Sneak(bool),
    /// Jump, normal or pressed.
    Jump(bool),
    PauseIcon,
    /// Small square behind top-strip buttons such as pause.
    TopButton(bool),
    /// Nine-slice dialog background (the inventory and pause panels).
    Panel,
    /// One 28x28 inventory cell.
    Cell,
    /// A cell picked up and waiting for a drop target.
    CellPicked,
    /// Nine-slice wide button, normal or hovered/pressed.
    Button(bool),
    CloseButton(bool),
    /// 8x8 font glyph sheet: a 16x16 grid indexed by character code, the
    /// layout of Bedrock's `font/default8.png` and Java's `font/ascii.png`.
    Font,
    /// One opaque white texel for flat-coloured quads such as block icons.
    White,
}

impl Sprite {
    /// Every sprite, in the order the atlas packs them.
    #[must_use]
    pub fn all() -> Vec<Sprite> {
        let mut all: Vec<_> = (0..9).map(Sprite::HotbarSlot).collect();
        all.extend([
            Sprite::HotbarStartCap,
            Sprite::HotbarEndCap,
            Sprite::HotbarSelected,
            Sprite::Ellipses,
        ]);
        for arrow in [
            Arrow::Up,
            Arrow::Down,
            Arrow::Left,
            Arrow::Right,
            Arrow::UpLeft,
            Arrow::UpRight,
        ] {
            all.extend([Sprite::Arrow(arrow, false), Sprite::Arrow(arrow, true)]);
        }
        all.extend([
            Sprite::Sneak(false),
            Sprite::Sneak(true),
            Sprite::Jump(false),
            Sprite::Jump(true),
            Sprite::PauseIcon,
            Sprite::TopButton(false),
            Sprite::TopButton(true),
            Sprite::Panel,
            Sprite::Cell,
            Sprite::CellPicked,
            Sprite::Button(false),
            Sprite::Button(true),
            Sprite::CloseButton(false),
            Sprite::CloseButton(true),
            Sprite::Font,
            Sprite::White,
        ]);
        all
    }

    /// Pack paths (without `.png`) this sprite is looked up under, preferred
    /// first. Bedrock paths are the vanilla resource pack's names; Java pack
    /// paths are listed where Java has the same art as a standalone file.
    #[must_use]
    pub fn paths(self) -> Vec<String> {
        let pressed = |base: &str, p: bool| {
            if p {
                format!("{base}_pressed")
            } else {
                base.to_owned()
            }
        };
        match self {
            Sprite::HotbarSlot(i) => vec![format!("textures/ui/hotbar_{i}")],
            Sprite::HotbarStartCap => vec!["textures/ui/hotbar_start_cap".into()],
            Sprite::HotbarEndCap => vec!["textures/ui/hotbar_end_cap".into()],
            Sprite::HotbarSelected => vec![
                "textures/ui/selected_hotbar_slot".into(),
                "textures/gui/sprites/hud/hotbar_selection".into(),
            ],
            Sprite::Ellipses => vec!["textures/ui/elipses".into()],
            Sprite::Arrow(arrow, p) => {
                let name = match arrow {
                    Arrow::Up => "up",
                    Arrow::Down => "down",
                    Arrow::Left => "left",
                    Arrow::Right => "right",
                    Arrow::UpLeft => "up_left",
                    Arrow::UpRight => "up_right",
                };
                vec![pressed(&format!("textures/gui/controls/{name}"), p)]
            }
            Sprite::Sneak(p) => vec![pressed("textures/gui/controls/sneak_dpad", p)],
            Sprite::Jump(p) => vec![pressed("textures/gui/controls/jump", p)],
            Sprite::PauseIcon => vec!["textures/ui/pause_icon".into()],
            Sprite::Panel => vec!["textures/ui/dialog_background_opaque".into()],
            Sprite::Cell => vec!["textures/ui/cell_image".into()],
            Sprite::Button(p) => vec![if p {
                "textures/gui/sprites/widget/button_highlighted".into()
            } else {
                "textures/gui/sprites/widget/button".into()
            }],
            Sprite::Font => vec!["font/default8".into(), "textures/font/ascii".into()],
            // Spady-only art: no vanilla file has this exact role yet.
            Sprite::TopButton(_) | Sprite::CellPicked | Sprite::CloseButton(_) | Sprite::White => {
                vec![]
            }
        }
    }

    /// Native size in GUI pixels, which is also the fallback art's size.
    #[must_use]
    pub fn size(self) -> (u32, u32) {
        match self {
            Sprite::HotbarSlot(_) => (20, 22),
            Sprite::HotbarStartCap | Sprite::HotbarEndCap => (1, 22),
            Sprite::HotbarSelected => (24, 24),
            Sprite::Ellipses => (14, 4),
            Sprite::Arrow(..) | Sprite::Sneak(_) | Sprite::Jump(_) => (26, 26),
            Sprite::PauseIcon => (10, 10),
            Sprite::TopButton(_) => (18, 18),
            Sprite::Panel => (16, 16),
            Sprite::Cell | Sprite::CellPicked => (28, 28),
            Sprite::Button(_) => (32, 20),
            Sprite::CloseButton(_) => (16, 16),
            Sprite::Font => (128, 128),
            Sprite::White => (1, 1),
        }
    }

    /// Border kept unscaled when the sprite is stretched, in its own native
    /// pixels; `0` stretches the whole image.
    #[must_use]
    pub fn nine_slice(self) -> u32 {
        match self {
            Sprite::Panel => 4,
            Sprite::Button(_) => 3,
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

impl UiTextures {
    /// The image a sprite draws with: the topmost layer's file, else fallback.
    #[must_use]
    pub fn resolve(&self, sprite: Sprite) -> Image {
        let paths = sprite.paths();
        for layer in self.layers.iter().rev() {
            for path in &paths {
                if let Some(image) = layer.textures.get(path) {
                    if image.width > 0 && image.height > 0 {
                        return image.clone();
                    }
                }
            }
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
        let images: Vec<_> = Sprite::all()
            .into_iter()
            .map(|s| (s, textures.resolve(s)))
            .collect();
        let width = images
            .iter()
            .map(|(_, i)| i.width + 2)
            .max()
            .unwrap_or(1)
            .max(256)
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

// Spady's own art. Colours follow Bedrock's touch look (translucent grey
// buttons with white glyphs) and its classic inventory greys; every pixel is
// drawn here, none is copied from a Mojang texture.
const CLEAR: [u8; 4] = [0, 0, 0, 0];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const BUTTON: [u8; 4] = [60, 60, 60, 120];
const BUTTON_PRESSED: [u8; 4] = [150, 150, 150, 160];
const BUTTON_EDGE: [u8; 4] = [20, 20, 20, 150];
const GLYPH: [u8; 4] = [235, 235, 235, 230];
const PANEL: [u8; 4] = [198, 198, 198, 255];
const PANEL_LIGHT: [u8; 4] = [255, 255, 255, 255];
const PANEL_DARK: [u8; 4] = [85, 85, 85, 255];
const OUTLINE: [u8; 4] = [0, 0, 0, 255];
const SLOT: [u8; 4] = [139, 139, 139, 255];
const SLOT_DARK: [u8; 4] = [55, 55, 55, 255];

/// Self-made art for `sprite`, at its native size.
#[must_use]
pub fn fallback(sprite: Sprite) -> Image {
    let (w, h) = sprite.size();
    let mut image = Image::new(w, h);
    let (wi, hi) = (w as i32, h as i32);
    match sprite {
        Sprite::HotbarSlot(_) => {
            image.fill(0, 0, wi, hi, [40, 40, 40, 170]);
            image.fill(0, 0, wi, 1, [10, 10, 10, 220]);
            image.fill(0, hi - 1, wi, 1, [10, 10, 10, 220]);
            image.fill(0, 0, 1, hi, [90, 90, 90, 200]);
            image.fill(2, 2, wi - 3, hi - 4, [25, 25, 25, 140]);
        }
        Sprite::HotbarStartCap | Sprite::HotbarEndCap => {
            image.fill(0, 0, wi, hi, [10, 10, 10, 220]);
        }
        Sprite::HotbarSelected => {
            image.fill(0, 0, wi, hi, OUTLINE);
            image.fill(1, 1, wi - 2, hi - 2, [235, 235, 235, 255]);
            image.fill(3, 3, wi - 6, hi - 6, CLEAR);
            image.fill(2, 2, wi - 4, 1, [160, 160, 160, 255]);
        }
        Sprite::Ellipses => {
            for dot in 0..3 {
                image.fill(dot * 5 + 1, 0, 3, 3, WHITE);
                image.fill(dot * 5 + 1, 3, 3, 1, [90, 90, 90, 200]);
            }
        }
        Sprite::Arrow(arrow, pressed) => {
            button_square(&mut image, pressed);
            draw_arrow(&mut image, arrow);
        }
        Sprite::Sneak(pressed) => {
            button_square(&mut image, pressed);
            // A filled diamond: Bedrock's centre button reads as a dot.
            for dy in -5..=5_i32 {
                let half = 5 - dy.abs();
                image.fill(13 - half, 13 + dy, half * 2 + 1, 1, GLYPH);
            }
        }
        Sprite::Jump(pressed) => {
            button_square(&mut image, pressed);
            // An upward chevron over a short bar.
            draw_arrow(&mut image, Arrow::Up);
            image.fill(8, 19, 10, 2, GLYPH);
        }
        Sprite::PauseIcon => {
            image.fill(2, 1, 2, 8, WHITE);
            image.fill(6, 1, 2, 8, WHITE);
        }
        Sprite::TopButton(pressed) => {
            button_square(&mut image, pressed);
        }
        Sprite::Panel => {
            image.fill(0, 0, wi, hi, OUTLINE);
            image.fill(1, 1, wi - 2, hi - 2, PANEL);
            image.fill(1, 1, wi - 3, 2, PANEL_LIGHT);
            image.fill(1, 1, 2, hi - 3, PANEL_LIGHT);
            image.fill(3, hi - 3, wi - 4, 2, PANEL_DARK);
            image.fill(wi - 3, 3, 2, hi - 4, PANEL_DARK);
            for (x, y) in [(0, 0), (wi - 1, 0), (0, hi - 1), (wi - 1, hi - 1)] {
                image.put(x, y, CLEAR);
            }
        }
        Sprite::Cell | Sprite::CellPicked => {
            image.fill(0, 0, wi, hi, SLOT);
            image.fill(0, 0, wi - 1, 1, SLOT_DARK);
            image.fill(0, 0, 1, hi - 1, SLOT_DARK);
            image.fill(1, hi - 1, wi - 1, 1, PANEL_LIGHT);
            image.fill(wi - 1, 1, 1, hi - 1, PANEL_LIGHT);
            if sprite == Sprite::CellPicked {
                image.fill(1, 1, wi - 2, hi - 2, [120, 190, 110, 255]);
                image.fill(1, 1, wi - 2, 1, [70, 140, 60, 255]);
            }
        }
        Sprite::Button(pressed) => {
            let face = if pressed {
                [120, 135, 190, 255]
            } else {
                [110, 110, 110, 255]
            };
            image.fill(0, 0, wi, hi, OUTLINE);
            image.fill(1, 1, wi - 2, hi - 2, face);
            image.fill(1, 1, wi - 2, 1, [170, 170, 170, 255]);
            image.fill(1, hi - 3, wi - 2, 2, [60, 60, 60, 255]);
        }
        Sprite::CloseButton(pressed) => {
            let face = if pressed {
                [200, 80, 80, 255]
            } else {
                [150, 150, 150, 255]
            };
            image.fill(0, 0, wi, hi, OUTLINE);
            image.fill(1, 1, wi - 2, hi - 2, face);
            for i in 0..8 {
                image.fill(4 + i, 4 + i, 1, 1, WHITE);
                image.fill(11 - i, 4 + i, 1, 1, WHITE);
                image.fill(5 + i, 4 + i, 1, 1, WHITE);
                image.fill(10 - i, 4 + i, 1, 1, WHITE);
            }
        }
        Sprite::Font => {
            use font8x8::UnicodeFonts;
            for code in 32_u8..128 {
                let glyph = font8x8::BASIC_FONTS.get(code as char).unwrap_or([0; 8]);
                let cell = i32::from(code);
                let (cx, cy) = ((cell % 16) * 8, (cell / 16) * 8);
                for (row, bits) in glyph.into_iter().enumerate() {
                    for col in 0..8 {
                        if bits & (1 << col) != 0 {
                            image.put(cx + col, cy + row as i32, WHITE);
                        }
                    }
                }
            }
        }
        Sprite::White => image.fill(0, 0, 1, 1, WHITE),
    }
    image
}

fn button_square(image: &mut Image, pressed: bool) {
    let (w, h) = (image.width as i32, image.height as i32);
    image.fill(0, 0, w, h, BUTTON_EDGE);
    image.fill(
        1,
        1,
        w - 2,
        h - 2,
        if pressed { BUTTON_PRESSED } else { BUTTON },
    );
}

/// A solid triangle pointing along `arrow`, centred in a 26x26 button.
fn draw_arrow(image: &mut Image, arrow: Arrow) {
    let (w, h) = (image.width as i32, image.height as i32);
    let (cx, cy) = (w / 2, h / 2);
    for i in 0..7_i32 {
        let (len, offset) = (i * 2 + 1, -i);
        match arrow {
            Arrow::Up => image.fill(cx + offset, cy - 4 + i, len, 1, GLYPH),
            Arrow::Down => image.fill(cx + offset, cy + 3 - i, len, 1, GLYPH),
            Arrow::Left => image.fill(cx - 4 + i, cy + offset, 1, len, GLYPH),
            Arrow::Right => image.fill(cx + 3 - i, cy + offset, 1, len, GLYPH),
            Arrow::UpLeft => {
                image.fill(cx - 5, cy - 5 + i, 7 - i, 1, GLYPH);
            }
            Arrow::UpRight => {
                image.fill(cx - 1 + i, cy - 5 + i, 7 - i, 1, GLYPH);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sprite_has_fallback_art_of_its_native_size() {
        for sprite in Sprite::all() {
            let image = fallback(sprite);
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
    fn java_pack_paths_are_recognised_where_java_has_the_same_art() {
        assert!(Sprite::HotbarSelected
            .paths()
            .contains(&"textures/gui/sprites/hud/hotbar_selection".to_owned()));
        assert_eq!(
            Sprite::Arrow(Arrow::UpLeft, true).paths(),
            ["textures/gui/controls/up_left_pressed"]
        );
    }
}
