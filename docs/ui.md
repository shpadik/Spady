# Game UI: Bedrock touch controls, hotbar and inventory

Spady draws a Bedrock-style HUD and screens over the world
(`crates/spady/src/ui`). Layout, sizes, colours and behaviour follow Bedrock
as measured on a 2340x1080 phone; the art is Spady's own, drawn in code, and
a resource pack can replace any of it.

## Settings

Pause menu → **Settings**:

| Setting | Options | Default |
|---|---|---|
| Inventory | **Classic** / **Pocket** (Bedrock's "Inventory" setting) | Pocket on Android, Classic on desktop, Bedrock's own defaults |
| Touch controls | **Joystick** / **D-Pad** | Joystick (Bedrock's current default) |

Settings are kept until the app closes (not saved to disk yet).

## Touch (phone)

Joystick scheme:

| Control | Where | What it does |
|---|---|---|
| Joystick | bottom left | Drag the knob; how far you push is how fast you move. |
| Jump (up arrow) | right column, top | Jumps; hold to keep jumping. |
| Sneak (down arrow) | right column, middle | Toggles sneak (slower, never walks off an edge). |
| Use (+) | right column, bottom | Swings the arm (placing blocks comes later). |
| Sprint (>>) | left of jump | Toggles sprint until you stop moving. |
| Attack (sword) | left of sneak | Swings the arm. |
| Top buttons | top centre | Perspective, emote and chat press but do nothing yet; the menu button opens the pause menu. |
| Hotbar | bottom centre | Tap a slot to hold it. **...** opens the inventory. |
| Anywhere else | | Drag to look; a quick tap swings the arm. |

D-pad scheme: forward, back, left, right (slide between them), forward
diagonals while forward is held, double-tap forward to sprint, the centre
toggles sneak, jump on the right.

### Classic inventory

Creative panel on the left (Construction, Equipment, Items, Nature and the
all-items tab with a search field), the survival inventory on the right
(armor slots, the player, 2x2 crafting, 9x3 grid and hotbar row) and, along
the top, the recipe book, inventory and crafting table tabs.

Tap a stack to pick it up (its slot lights and its name shows above it), then
tap where it goes: an empty slot takes it, the same item merges up to 64, a
different item swaps. Tap a creative item, then a slot, for a full stack.
Dropping a stack on the creative list deletes it, as in Bedrock creative.

### Pocket inventory

Tab column on the left (search, the four categories, inventory), a 6-column
inventory panel, an armor panel with the player, and close, fullscreen,
crafting and armor buttons on the right. Tap a stack to move it between the
hotbar and the inventory; tap a creative item to put a full stack in the
hotbar.

### What has no game logic yet

Armor and the offhand refuse blocks (there is no armor yet). The crafting
grid holds items but has no recipes, so the result stays empty; items left in
it go back to the inventory when the screen closes. The recipe book says
"No recipes yet". Help, fullscreen, perspective, emote and chat only show as
pressed. The world has five block types, so the creative list has four items.

## Keyboard and mouse

| Key | Action |
|---|---|
| W A S D | Move |
| Space | Jump (hold to repeat) |
| Shift | Sneak (held) |
| Ctrl | Sprint |
| 1-9, mouse wheel | Hotbar slot |
| E | Inventory |
| Esc | Pause menu (closes any open screen) |
| B | FPS test |
| typing | Fills the search field once it is tapped |

Clicks press the same on-screen buttons a finger does. Keys and touch are two
sources of the same actions (`ui/input.rs`); bindings live in
`input::default_key`, the one place a rebinding screen would change.

## Sizes

Everything is Bedrock GUI pixels times an integer GUI scale,
`clamp(min(W/376, H/210), 1, 8)`: 5 on a 2340x1080 phone (468x216 GUI
pixels), which is the scale Bedrock itself uses there. The positions in
`ui/layout.rs` were measured off Bedrock screenshots at that size, so on that
phone panels, slots, tabs and buttons land on the same pixels:

- Hotbar 202x22 (20x22 cells, the `...` cell, 1-pixel caps), 24x24 selection.
- Top buttons 18x18 art, 72 pixels, 4 apart; touch buttons 150 pixels;
  joystick base 360, knob 180.
- Classic: 18-pixel slots, a 146x166 creative panel and a 176x166 inventory
  panel.
- Pocket: 28-pixel slots, 6 columns, the hotbar in its own frame at the
  bottom; the screen shrinks its scale when it does not fit.

Other screens centre the same layout. The crosshair is drawn inverted over
the world like Bedrock's.

`cargo run -p spady --example ui_preview -- out.png --screen inventory
--inventory pocket` draws any screen on the CPU without a GPU or world.

## Resource packs

Every sprite (`ui/sprites.rs`) has the pack paths it is looked up under, for
example:

| Sprite | Pack paths (no `.png`) |
|---|---|
| Hotbar cell *n* | `textures/ui/hotbar_<n>` |
| Hotbar caps | `textures/ui/hotbar_start_cap`, `textures/ui/hotbar_end_cap` |
| Selection | `textures/ui/selected_hotbar_slot`, Java `textures/gui/sprites/hud/hotbar_selection` |
| `...` | `textures/ui/elipses` |
| Touch buttons | `textures/gui/controls/<name>[_pressed]` |
| Crosshair | `textures/ui/cross_hair`, Java `textures/gui/sprites/hud/crosshair` |
| Dialog panel | `textures/ui/dialog_background_opaque` (nine-slice) |
| Slot | `textures/ui/cell_image` (nine-slice) |
| Armor slot outlines | `textures/ui/empty_armor_slot_{helmet,chestplate,leggings,boots,shield}` |
| Armor bar | `textures/ui/armor_empty`, Java `textures/gui/sprites/hud/armor_empty` |
| Font | `font/default8`, Java `textures/font/ascii` (16x16 glyph grid) |
| Player | `textures/entity/steve` |
| Block icons | rendered from `textures/blocks/<name>` (Bedrock) or `textures/block/<name>` (Java) |

Block icons are not stored: the atlas renders each one as an isometric cube
from the block's textures, so a pack that retextures stone changes its icon
too.

`UiTextures` is a stack of `PackLayer`s; the topmost layer with a file wins,
and anything missing falls back to Spady's built-in art. Pack images may be
any resolution: layout and hit testing only use GUI sizes.

Switching packs is `GameUi::set_textures`: it rebuilds the atlas, bumps
`atlas_revision`, and the app re-uploads the texture on the next frame with no
change to screens, layout or input. That is the hook for switching packs in
game and for a Java pack loader. Neither the loader nor a pack picker exists
yet.

No Mojang texture is included in Spady, and no code is taken from Cinnabar
(PolyForm Noncommercial); both were used only as references for looks and
behaviour.
