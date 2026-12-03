# Game UI: Bedrock touch controls, hotbar and inventory

Spady draws a Bedrock-style HUD over the world (`crates/spady/src/ui`). The
layout, sizes and behaviour follow Bedrock's touch "D-pad" scheme; the art is
Spady's own and can be replaced by a resource pack.

## Touch (phone)

| Control | Where | What it does |
|---|---|---|
| D-pad | bottom left | Forward, back, left, right. Slide between buttons without lifting. |
| Forward diagonals | above left/right | Appear while forward is held: move forward and sideways. |
| Double-tap forward | D-pad | Sprint until the finger lifts. |
| Centre button | D-pad | Toggles sneak (slower, never walks off an edge). |
| Jump | bottom right | Jumps; hold to keep jumping. |
| Pause **II** | top centre | Pause menu: Back to Game, FPS Test, Settings Sweep. |
| Hotbar | bottom centre | Tap a slot to hold it. |
| **...** | hotbar's right end | Opens the inventory. |
| Anywhere else | | Drag to look; a quick tap swings the arm. |

Inventory: tap an item to pick it up (its cell turns green and its name shows
in the title bar), then tap where it goes. An empty cell takes it, the same
item merges up to 64, a different item swaps. Tap the same cell again to put
it back. **X** closes. The selected hotbar slot is what the hand holds.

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

Clicks press the same on-screen buttons a finger does. Keys and touch are two
sources of the same actions (`ui/input.rs`); bindings live in
`input::default_key`, which is the one place a rebinding screen would change.

## Sizes

Everything is measured in Bedrock GUI pixels times an integer GUI scale,
`clamp(min(W/376, H/250), 1, 8)`: 4 on a 2340x1080 phone (585x270 GUI pixels).

- Hotbar: 1-pixel caps, nine 20x22 cells and the 20x22 `...` cell (202x22),
  24x24 selection frame, 16x16 icons.
- D-pad: a square 49.68% of the screen height centred at 12% width / 75%
  height, split in thirds; jump mirrors the centre cell on the right.
- Top strip button: 18x18 at y = 3.
- Inventory: 28x28 cells (Bedrock pocket), 9x3 grid over the 9-slot hotbar row.

No Bedrock-phone GUI scale formula is published; the rule above is the one the
Cinnabar client uses. Pocket's current resizable 40px hotbar is not copied;
this is the classic 20x22 hotbar.

## Resource packs

Every sprite (`ui/sprites.rs`) has the pack paths it is looked up under:

| Sprite | Pack paths (no `.png`) |
|---|---|
| Hotbar cell *n* | `textures/ui/hotbar_<n>` |
| Hotbar caps | `textures/ui/hotbar_start_cap`, `textures/ui/hotbar_end_cap` |
| Selection | `textures/ui/selected_hotbar_slot`, Java `textures/gui/sprites/hud/hotbar_selection` |
| `...` | `textures/ui/elipses` |
| D-pad arrows | `textures/gui/controls/{up,down,left,right,up_left,up_right}[_pressed]` |
| Sneak / jump | `textures/gui/controls/sneak_dpad[_pressed]`, `textures/gui/controls/jump[_pressed]` |
| Pause icon | `textures/ui/pause_icon` |
| Dialog panel | `textures/ui/dialog_background_opaque` (nine-slice) |
| Inventory cell | `textures/ui/cell_image` |
| Button | Java `textures/gui/sprites/widget/button[_highlighted]` (nine-slice) |
| Font | `font/default8`, Java `textures/font/ascii` (16x16 glyph grid) |

`UiTextures` is a stack of `PackLayer`s; the topmost layer with a file wins,
and anything missing falls back to Spady's built-in art. Pack images may be
any resolution: layout and hit testing only use GUI sizes, so higher-resolution
art just gets a bigger atlas region.

Switching packs is `GameUi::set_textures`: it rebuilds the atlas, bumps
`atlas_revision`, and the app re-uploads the texture on the next frame with no
change to screens, layout or input. That is the hook for switching packs in
game and for a Java pack loader (mapping Java sheet regions such as
`gui/widgets.png` or `gui/container/inventory.png` to these sprites). Neither
the loader nor a pack picker exists yet.

No Mojang texture is included in Spady, and no code is taken from Cinnabar
(PolyForm Noncommercial); both were used only as behaviour references.
