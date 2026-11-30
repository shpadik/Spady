//! The first-person hand: Mojang's model, skin and animation files, parsed once
//! and played in the corner of the screen.
//!
//! # The three files
//!
//! The hand is not built into the binary; it is described by data, exactly as in
//! Bedrock:
//!
//! * `humanoid.custom.geo.json` - the arm's box, pivot and UVs
//!   ([`geometry`]);
//! * `hand.png` - the 64x64 skin those UVs point into;
//! * `player_firstperson.animation.json` - the idle, walk and attack keyframes
//!   ([`animation`]).
//!
//! They are read from the app's external data directory
//! (`Android/data/com.spady.client/files`) at startup, so replacing a file on
//! the device changes the hand without rebuilding. Every file has a fallback -
//! the vanilla right arm, a flat peach skin, and a still arm - so a missing or
//! broken file leaves a usable hand on screen and a log line that says what
//! happened.
//!
//! # Space
//!
//! Geometry is meshed in *model space*: sixteenths of a block, `+Y` up, and the
//! player facing `-Z`. [`model_matrix`] then places that space in front of the
//! camera, which is what makes the arm follow the view without any view matrix
//! of its own.
//!
//! The base transform is the one the hand is specified with - translate
//! `(0, 0, 0)`, rotate `PI/4` about Y, scale `0.4` - applied to the animated
//! model. [`RIG_OFFSET`] moves the result into the lower-right of the camera's
//! view; without it the arm would sit on the near plane at the centre of the
//! screen, where it cannot be seen.

pub mod animation;
pub mod geometry;
pub mod molang;

use std::path::{Path, PathBuf};

use glam::{EulerRot, Mat4, Vec3};

pub use animation::{AnimState, Animator, Clips, Pose};
pub use geometry::{ArmBox, HandMesh, HandVertex, UNIT};

/// Rotation applied to the whole hand, in radians, before it is placed in front
/// of the camera.
pub const BASE_YAW: f32 = std::f32::consts::FRAC_PI_4;

/// Size of the whole hand relative to its model.
pub const BASE_SCALE: f32 = 0.4;

/// Translation applied to the whole hand. Part of the specified base
/// transform; the camera-space placement is [`RIG_OFFSET`].
pub const BASE_TRANSLATE: Vec3 = Vec3::ZERO;

/// Where the arm's pivot sits in camera space, in blocks.
///
/// Camera space looks down `-Z` with `+X` to the right, so this is in front of
/// the eye, to the right, and below it - the corner a first-person hand is
/// expected in. The arm's own pivot is its shoulder, so the box hangs from here
/// towards the bottom of the screen.
///
/// The distance is what keeps the hand on screen through Mojang's walk bob: that
/// animation drops the arm by up to 15 sixteenths, more than the arm is tall, so
/// a hand close enough to fill a third of the screen would swing right out of
/// the bottom of it. At this distance the bob is a visible dip instead.
pub const RIG_OFFSET: Vec3 = Vec3::new(0.96, -0.40, -1.07);

/// Name of the geometry file, as dropped into the data directory.
pub const GEOMETRY_FILE: &str = "humanoid.custom.geo.json";

/// Name of the skin texture.
pub const TEXTURE_FILE: &str = "hand.png";

/// Name of the animation file.
pub const ANIMATION_FILE: &str = "player_firstperson.animation.json";

/// The skin, as plain RGBA bytes ready to be uploaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureData {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes, top row first.
    pub pixels: Vec<u8>,
}

impl TextureData {
    /// A flat peach 64x64 skin, used when `hand.png` is missing.
    ///
    /// The colour is a Minecraft skin's skin tone, so a fallback hand still
    /// reads as an arm rather than as a missing-texture checkerboard.
    #[must_use]
    pub fn fallback() -> Self {
        const SIZE: u32 = 64;
        // Linear-ish peach, matching what a default skin paints the arm.
        const PEACH: [u8; 4] = [235, 179, 141, 255];
        Self {
            width: SIZE,
            height: SIZE,
            pixels: PEACH.repeat((SIZE * SIZE) as usize),
        }
    }

    /// A texel, clamped to the edge.
    ///
    /// Used by the CPU preview in `examples/shot.rs`, so a screenshot samples the
    /// same skin the GPU would.
    #[must_use]
    pub fn texel(&self, u: f32, v: f32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 {
            return [255, 255, 255, 255];
        }
        let x = ((u * self.width as f32) as i64).clamp(0, self.width as i64 - 1) as usize;
        let y = ((v * self.height as f32) as i64).clamp(0, self.height as i64 - 1) as usize;
        let index = (y * self.width as usize + x) * 4;
        match self.pixels.get(index..index + 4) {
            Some(texel) => [texel[0], texel[1], texel[2], texel[3]],
            None => [255, 255, 255, 255],
        }
    }
}

impl Default for TextureData {
    fn default() -> Self {
        Self::fallback()
    }
}

/// Where each part of the hand came from, for the log and the harness.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sources {
    /// Path of the geometry file, or `built-in`.
    pub geometry: String,
    /// Path of the texture, or `built-in`.
    pub texture: String,
    /// Path of the animation file, or `built-in`.
    pub animation: String,
}

impl Sources {
    const BUILT_IN: &'static str = "built-in";
}

/// Everything the hand needs, loaded from disk with fallbacks.
#[derive(Clone, Debug)]
pub struct HandAssets {
    /// The arm box, in model space.
    pub mesh: HandMesh,
    /// The skin.
    pub texture: TextureData,
    /// The idle, walk and attack clips.
    pub clips: Clips,
    /// The arm the mesh was built from, so the harness can report its size.
    pub arm: ArmBox,
    /// Which file each part came from.
    pub sources: Sources,
}

impl HandAssets {
    /// The vanilla arm, a peach skin, and no animation.
    ///
    /// This is what the game would show if the data directory were empty, and
    /// what the tests and the screenshot harness use when there is nothing to
    /// read.
    #[must_use]
    pub fn built_in() -> Self {
        let arm = ArmBox::vanilla();
        Self {
            mesh: arm.mesh(),
            texture: TextureData::fallback(),
            clips: Clips::neutral(),
            arm,
            sources: Sources {
                geometry: Sources::BUILT_IN.to_string(),
                texture: Sources::BUILT_IN.to_string(),
                animation: Sources::BUILT_IN.to_string(),
            },
        }
    }

    /// Loads the hand from the first directory in `directories` that has each
    /// file, falling back per file.
    ///
    /// Each file is looked up independently, so a device that has the geometry
    /// but not the texture still uses its own arm. Every outcome is logged once,
    /// at load time.
    #[must_use]
    pub fn load(directories: &[PathBuf]) -> Self {
        let mut assets = Self::built_in();

        match find(directories, GEOMETRY_FILE).and_then(|path| {
            let source = std::fs::read_to_string(&path)
                .map_err(|error| format!("could not read {}: {error}", path.display()))?;
            match geometry::parse_geometry(&source, geometry::ARM_BONE) {
                Ok(arm) => Ok((path, arm)),
                Err(error) => Err(format!("{}: {error}", path.display())),
            }
        }) {
            Ok((path, arm)) => {
                log::info!(
                    "Hand geometry from {}: bone {:?}, pivot {:?}, box {:?} at {:?}",
                    path.display(),
                    arm.bone,
                    arm.pivot,
                    arm.cube.size,
                    arm.cube.origin
                );
                assets.mesh = arm.mesh();
                assets.arm = arm;
                assets.sources.geometry = path.display().to_string();
            }
            Err(error) => log::warn!("using the built-in arm: {error}"),
        }

        match find(directories, TEXTURE_FILE).and_then(load_texture) {
            Ok((path, texture)) => {
                log::info!(
                    "Hand texture from {}: {}x{}",
                    path.display(),
                    texture.width,
                    texture.height
                );
                assets.texture = texture;
                assets.sources.texture = path.display().to_string();
            }
            Err(error) => log::warn!("using the flat peach skin: {error}"),
        }

        match find(directories, ANIMATION_FILE).and_then(|path| {
            let source = std::fs::read_to_string(&path)
                .map_err(|error| format!("could not read {}: {error}", path.display()))?;
            Ok((path, Clips::from_json(&source)))
        }) {
            Ok((path, clips)) => {
                assets.clips = clips;
                assets.sources.animation = path.display().to_string();
            }
            Err(error) => log::warn!("using a still arm: {error}"),
        }

        assets
    }

    /// Directories searched for the three files, in order.
    ///
    /// The absolute Android data path comes first because it is where the user
    /// drops files, and the process working directory is `/` on Android. The
    /// relative paths follow so the desktop build and the screenshot harness can
    /// find a checked-out copy.
    #[must_use]
    pub fn default_directories() -> Vec<PathBuf> {
        /// The app's external data directory on the development device.
        const EXTERNAL: &str = "/storage/emulated/0/Android/data/com.spady.client/files";

        let mut directories = Vec::new();
        if let Some(dir) = std::env::var_os("SPADY_HAND_DIR") {
            directories.push(PathBuf::from(dir));
        }
        directories.push(PathBuf::from(EXTERNAL));
        directories.push(PathBuf::from("Android/data/com.spady.client/files"));
        directories.push(PathBuf::from("crates/spady/assets/hand"));
        directories.push(PathBuf::from("assets/hand"));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                directories.push(dir.join("hand"));
            }
        }
        directories
    }
}

impl Default for HandAssets {
    fn default() -> Self {
        Self::built_in()
    }
}

/// Removes `//` and `/* */` comments from a JSON document.
///
/// Mojang's model and animation files are JSON *with comments*, and `serde_json`
/// rejects a `//` outright. Stripping them before parsing is what lets the real
/// files load instead of falling back to the built-in arm. Text inside a string
/// is left alone, including a `//` in it, and newlines are kept so a parse error
/// still points at the right line.
pub(crate) fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut characters = source.chars().peekable();
    let mut in_string = false;
    let mut escaped = false;
    while let Some(character) = characters.next() {
        if in_string {
            out.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
            continue;
        }
        match character {
            '"' => {
                in_string = true;
                out.push(character);
            }
            '/' => match characters.peek() {
                Some('/') => {
                    while characters.peek().is_some_and(|next| *next != '\n') {
                        characters.next();
                    }
                }
                Some('*') => {
                    characters.next();
                    let mut previous = '\0';
                    for next in characters.by_ref() {
                        if previous == '*' && next == '/' {
                            break;
                        }
                        previous = next;
                    }
                }
                _ => out.push(character),
            },
            _ => out.push(character),
        }
    }
    out
}

/// The first `directories` entry that contains `name`.
fn find(directories: &[PathBuf], name: &str) -> Result<PathBuf, String> {
    for directory in directories {
        let candidate = directory.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "{name} was not found in {}",
        directories
            .iter()
            .map(|dir| dir.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

/// Decodes a PNG into RGBA bytes.
fn load_texture(path: impl AsRef<Path>) -> Result<(PathBuf, TextureData), String> {
    let path = path.as_ref().to_path_buf();
    let image = image::open(&path)
        .map_err(|error| format!("could not decode {}: {error}", path.display()))?
        .into_rgba8();
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err(format!("{} is empty", path.display()));
    }
    Ok((
        path,
        TextureData {
            width,
            height,
            pixels: image.into_raw(),
        },
    ))
}

/// The matrix that places the arm in front of the camera.
///
/// The base transform comes first and the animation is applied inside it, so a
/// keyframe moves the arm within the hand's own space rather than in world
/// space. Rotation order is X, then Y, then Z, the order the model format lists
/// them in.
#[must_use]
pub fn model_matrix(pose: &Pose) -> Mat4 {
    let animated = Mat4::from_translation(pose.position * UNIT)
        * Mat4::from_euler(
            EulerRot::XYZ,
            pose.rotation.x.to_radians(),
            pose.rotation.y.to_radians(),
            pose.rotation.z.to_radians(),
        )
        * Mat4::from_scale(pose.scale);

    // Camera-space placement, then the specified base transform.
    Mat4::from_translation(BASE_TRANSLATE + RIG_OFFSET)
        * Mat4::from_rotation_y(BASE_YAW)
        * Mat4::from_scale(Vec3::splat(BASE_SCALE))
        * animated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::Player;
    use std::f32::consts::FRAC_PI_4;

    #[test]
    fn the_base_transform_is_the_specified_one() {
        assert_eq!(BASE_TRANSLATE, Vec3::ZERO);
        assert!((BASE_YAW - FRAC_PI_4).abs() < 1e-6);
        assert!((BASE_SCALE - 0.4).abs() < 1e-6);
    }

    #[test]
    fn the_pose_defaults_to_the_bind_pose() {
        let model = model_matrix(&Pose::default());
        // Scale 0.4 on the base transform, plus the rig offset.
        let origin = model.transform_point3(Vec3::ZERO);
        assert!((origin - RIG_OFFSET).length() < 1e-5, "{origin:?}");
        let x_axis = model.transform_vector3(Vec3::X);
        assert!((x_axis.length() - BASE_SCALE).abs() < 1e-5, "{x_axis:?}");
    }

    #[test]
    fn an_animation_rotation_moves_the_arm_around_its_pivot() {
        let rest = model_matrix(&Pose::default());
        let swung = model_matrix(&Pose {
            rotation: Vec3::new(-60.0, 0.0, 0.0),
            ..Pose::default()
        });
        // The pivot itself does not move when the bone rotates.
        let pivot = Vec3::new(0.0, 0.0, 0.0);
        assert!((rest.transform_point3(pivot) - swung.transform_point3(pivot)).length() < 1e-5);
        // A point down the arm does.
        let hand = Vec3::new(0.0, 0.25, 0.0);
        let moved = (rest.transform_point3(hand) - swung.transform_point3(hand)).length();
        assert!(moved > 0.05, "the hand moved only {moved}");
    }

    #[test]
    fn the_arm_is_in_front_of_the_camera_and_lower_right() {
        let player = Player::new(Vec3::new(0.0, 70.0, 0.0));
        let projection = player.projection(1280, 720);
        let model = model_matrix(&Pose::default());
        let mesh = ArmBox::vanilla().mesh();

        let mut ndc = Vec::with_capacity(mesh.vertices.len());
        for vertex in &mesh.vertices {
            let clip = projection * model * Vec3::from(vertex.position).extend(1.0);
            assert!(clip.w > 0.0, "a corner is behind the camera: {clip:?}");
            let point = clip.truncate() / clip.w;
            assert!(
                (0.0..=1.0).contains(&point.z),
                "a corner is outside the depth range: {point:?}"
            );
            ndc.push(point);
        }

        let min_x = ndc.iter().map(|p| p.x).fold(f32::MAX, f32::min);
        let max_x = ndc.iter().map(|p| p.x).fold(f32::MIN, f32::max);
        let min_y = ndc.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let max_y = ndc.iter().map(|p| p.y).fold(f32::MIN, f32::max);

        // Inside the frame, in the right half and the bottom half.
        assert!(min_x > 0.0, "left edge at {min_x}");
        assert!(max_x < 1.0, "right edge at {max_x}");
        assert!(max_y < 0.0, "top edge at {max_y}");
        assert!(min_y > -1.0, "bottom edge at {min_y}");
        // And big enough to be seen: around a fifth of the screen tall.
        assert!(max_y - min_y > 0.3, "height {:?}", max_y - min_y);
        // With the vanilla walk bob, which drops the arm by more than its own
        // height, the top must stay inside the frame or the hand vanishes.
        let drop = 15.0 * UNIT * BASE_SCALE;
        let top_after_bob = model.transform_point3(Vec3::new(0.0, 2.0 * UNIT, 0.0));
        let bobbed =
            projection * Mat4::from_translation(-Vec3::Y * drop) * top_after_bob.extend(1.0);
        let bobbed_ndc = bobbed.truncate() / bobbed.w;
        assert!(
            bobbed_ndc.y > -1.0,
            "the walk bob hides the hand: {bobbed_ndc:?}"
        );
    }

    #[test]
    fn the_specified_base_yaw_turns_the_arm_towards_the_camera() {
        // PI/4 about Y takes the arm's -X (the player's right) towards +Z, i.e.
        // behind the camera plane; the rig offset is what keeps the hand in
        // view. This pins the sign so a future edit cannot silently flip it.
        let model = model_matrix(&Pose::default());
        let x_axis = model.transform_vector3(Vec3::X);
        assert!(x_axis.z < 0.0, "{x_axis:?}");
        assert!(x_axis.x > 0.0, "{x_axis:?}");
    }

    #[test]
    fn the_built_in_hand_has_a_box_and_a_peach_skin() {
        let assets = HandAssets::built_in();
        assert_eq!(assets.mesh.vertices.len(), 24);
        assert_eq!(assets.texture.width, 64);
        assert_eq!(assets.texture.height, 64);
        assert_eq!(assets.texture.pixels.len(), 64 * 64 * 4);
        assert_eq!(assets.sources.geometry, "built-in");
        // The whole texture is the skin tone, and sampling clamps at the edges.
        assert_eq!(assets.texture.texel(0.5, 0.5), [235, 179, 141, 255]);
        assert_eq!(assets.texture.texel(5.0, -5.0), [235, 179, 141, 255]);
    }

    #[test]
    fn comments_are_stripped_and_strings_are_not() {
        let source = "{\n  // the attack channel\n  \"url\": \"http://x//y\", // trailing\n  \"n\": 1 /* block */\n}";
        let cleaned = strip_comments(source);
        let value: serde_json::Value =
            serde_json::from_str(&cleaned).expect("comments were stripped cleanly");
        assert_eq!(value["url"], "http://x//y");
        assert_eq!(value["n"], 1);
    }

    #[test]
    fn a_missing_directory_falls_back_instead_of_failing() {
        let assets = HandAssets::load(&[PathBuf::from("/nonexistent/spady")]);
        assert_eq!(assets.sources.geometry, "built-in");
        assert_eq!(assets.sources.texture, "built-in");
        assert_eq!(assets.sources.animation, "built-in");
        assert_eq!(assets.mesh.vertices.len(), 24);
    }
}
