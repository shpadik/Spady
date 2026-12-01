//! Reading `player_firstperson.animation.json` and playing its right-arm
//! channels.
//!
//! A Bedrock animation is a set of named clips, each with a map of bones to
//! keyframes. Only the `rightArm` bone matters here, and only three clips do:
//! the idle sway, the walk swing, and the attack swipe.
//!
//! # Strings are resolved once
//!
//! Clip names and Molang conditions are text, but the render loop must never
//! compare them: doing that sixty times a second for every frame is wasted work
//! and makes the hot path depend on the spelling in a file. So [`Clips::from_file`]
//! turns each animation into one of the three [`AnimState`] variants at load
//! time, and each keyframe expression into an [`Expr`] tree. From then on
//! playing an animation is matching on an enum and evaluating floats.
//!
//! # Timing
//!
//! Keyframe times are in seconds, as Bedrock stores them, so no conversion is
//! needed against the app's own clock. A looping clip wraps at its
//! `animation_length`; an attack clip plays once and reports when it is done so
//! the state machine can fall back to idle or walk.

use std::collections::BTreeMap;

use glam::Vec3;
use serde::Deserialize;

use super::molang::{Context, Expr};

/// Distance the player covers in a second at Bedrock's walking speed, used to
/// turn the walk clip's clock into the `query.walk_distance` its bob is phased
/// against.
const WALK_BLOCKS_PER_SECOND: f32 = 4.317;

/// Which of the three first-person clips is playing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnimState {
    /// Standing still.
    Idle,
    /// Walking or sprinting.
    Walk,
    /// Swinging the arm, triggered by a tap.
    Attack,
}

impl AnimState {
    /// A short name for logs and the screenshot harness.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::Attack => "attack",
        }
    }
}

/// A bone transform sampled from a clip.
///
/// `rotation` is in degrees and `position` in model units, exactly as the
/// animation file stores them, so nothing has to be converted in the loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Euler rotation about the bone pivot, in degrees.
    pub rotation: Vec3,
    /// Offset from the bone pivot, in model units.
    pub position: Vec3,
    /// Scale of the bone.
    pub scale: Vec3,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            rotation: Vec3::ZERO,
            position: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

impl Pose {
    /// Layers `other` on top of this pose.
    ///
    /// The first-person clips stack rather than replace each other: `empty_hand`
    /// places the arm and `walk`/`attack_rotation` move it from there, so
    /// offsets and angles add while scales multiply.
    #[must_use]
    pub fn layer(self, other: Self) -> Self {
        Self {
            rotation: self.rotation + other.rotation,
            position: self.position + other.position,
            scale: self.scale * other.scale,
        }
    }
}

/// One animated channel: a rotation, a position, or a scale over time.
#[derive(Clone, Debug)]
pub struct Channel {
    /// Keys sorted by time, each with its three components.
    keys: Vec<(f32, [Expr; 3])>,
}

impl Channel {
    /// A channel that never changes.
    #[must_use]
    pub fn constant(values: [f32; 3]) -> Self {
        Self {
            keys: vec![(0.0, values.map(Expr::Const))],
        }
    }

    /// A channel built from one already-parsed value at time zero.
    fn from_values(values: [Expr; 3]) -> Self {
        Self {
            keys: vec![(0.0, values)],
        }
    }

    /// Builds a channel from the file, or a constant when the bone has none.
    fn from_raw(raw: Option<&RawChannel>, default: [f32; 3], label: &str) -> Self {
        let Some(raw) = raw else {
            return Self::constant(default);
        };
        match raw {
            RawChannel::Constant(values) => Self::from_values([
                scalar(&values[0], default[0], label),
                scalar(&values[1], default[1], label),
                scalar(&values[2], default[2], label),
            ]),
            RawChannel::Keyframes(map) => {
                let mut keys: Vec<(f32, [Expr; 3])> = Vec::with_capacity(map.len());
                for (time, keyframe) in map {
                    let Ok(time) = time.trim().parse::<f32>() else {
                        log::warn!("{label}: ignoring keyframe at {time:?}, which is not a time");
                        continue;
                    };
                    let Some(values) = keyframe.values() else {
                        log::warn!("{label}: ignoring the keyframe at {time}, which has no value");
                        continue;
                    };
                    keys.push((
                        time,
                        [0, 1, 2].map(|axis| scalar(&values[axis], default[axis], label)),
                    ));
                }
                if keys.is_empty() {
                    log::warn!("{label}: no usable keyframes; using a constant");
                    return Self::constant(default);
                }
                keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                Self { keys }
            }
        }
    }

    /// Samples the channel at `time` seconds, wrapping at `length` when the clip
    /// loops.
    #[must_use]
    pub fn sample(&self, time: f32, length: f32, looping: bool, context: &Context) -> Vec3 {
        let time = if looping && length > 0.0 {
            time.rem_euclid(length)
        } else {
            time
        };
        let evaluate = |values: &[Expr; 3]| {
            Vec3::new(
                values[0].eval(context),
                values[1].eval(context),
                values[2].eval(context),
            )
        };
        let first = &self.keys[0];
        let last = &self.keys[self.keys.len() - 1];
        if time <= first.0 {
            return evaluate(&first.1);
        }
        if time >= last.0 {
            return evaluate(&last.1);
        }
        for pair in self.keys.windows(2) {
            let (start, start_values) = &pair[0];
            let (end, end_values) = &pair[1];
            if time <= *end {
                let span = end - start;
                let t = if span > 0.0 {
                    (time - start) / span
                } else {
                    0.0
                };
                return evaluate(start_values).lerp(evaluate(end_values), t);
            }
        }
        evaluate(&last.1)
    }

    /// Last keyframe time, i.e. how long the channel is.
    #[must_use]
    pub fn length(&self) -> f32 {
        self.keys.last().map_or(0.0, |key| key.0)
    }
}

/// One clip: its length and the three channels of the arm.
#[derive(Clone, Debug)]
pub struct Clip {
    /// Length in seconds, from `animation_length` or the last keyframe.
    pub length: f32,
    /// Whether the clip restarts when it reaches [`Self::length`].
    pub looping: bool,
    /// Rotation about the pivot, in degrees.
    pub rotation: Channel,
    /// Offset from the pivot, in model units.
    pub position: Channel,
    /// Scale of the bone.
    pub scale: Channel,
}

impl Clip {
    /// A clip that leaves the arm where the model puts it.
    #[must_use]
    pub fn neutral() -> Self {
        Self {
            length: 0.0,
            looping: true,
            rotation: Channel::constant([0.0; 3]),
            position: Channel::constant([0.0; 3]),
            scale: Channel::constant([1.0; 3]),
        }
    }

    /// How long the state machine should let this clip run.
    ///
    /// A file can omit `animation_length`; the last keyframe is then the length,
    /// and a clip with no timing at all gets a short default so the attack still
    /// ends instead of pinning the arm in the air forever.
    #[must_use]
    pub fn duration(&self) -> f32 {
        if self.length > 0.0 {
            self.length
        } else {
            let longest = self
                .rotation
                .length()
                .max(self.position.length())
                .max(self.scale.length());
            if longest > 0.0 {
                longest
            } else {
                0.3
            }
        }
    }

    /// Samples the whole clip at `time` seconds.
    #[must_use]
    pub fn sample(&self, time: f32, context: &Context) -> Pose {
        Pose {
            rotation: self
                .rotation
                .sample(time, self.length, self.looping, context),
            position: self
                .position
                .sample(time, self.length, self.looping, context),
            scale: self.scale.sample(time, self.length, self.looping, context),
        }
    }
}

/// The three clips that make up the first-person arm, in the order they layer.
///
/// The file does not switch between them: `empty_hand` is where the arm sits
/// with nothing in hand, and `walk` and `attack_rotation` are deltas played on
/// top of it. [`Animator::pose`] adds them together, which is how vanilla stacks
/// them.
#[derive(Clone, Debug)]
pub struct Clips {
    /// The standing pose, from `animation.player.first_person.empty_hand`.
    pub base: Clip,
    /// The bob while walking, layered on [`Self::base`].
    pub walk: Clip,
    /// The swing, layered on [`Self::base`].
    pub attack: Clip,
    /// The bone the clips animate, spelled as the file spells it (`rightarm`).
    ///
    /// The geometry file spells the same bone `rightArm`, so the skeleton looks
    /// it up without regard to case.
    pub bone: String,
}

impl Clips {
    /// No animation at all: every layer is the identity.
    #[must_use]
    pub fn neutral() -> Self {
        Self {
            base: Clip::neutral(),
            walk: Clip::neutral(),
            attack: Clip::neutral(),
            bone: String::new(),
        }
    }

    /// Parses an animation file, or returns [`Self::neutral`] and logs why not.
    ///
    /// Mojang's animation files contain `//` comments, so the text is cleaned
    /// before it reaches `serde_json`.
    #[must_use]
    pub fn from_json(source: &str) -> Self {
        let cleaned = super::strip_comments(source);
        match serde_json::from_str::<AnimationFile>(&cleaned) {
            Ok(file) => Self::from_file(&file),
            Err(error) => {
                log::error!("animations are not valid JSON: {error}");
                Self::neutral()
            }
        }
    }

    /// Picks the base, walk and attack clips out of `file`.
    ///
    /// Unknown clips are ignored: a file may carry first-person animations for
    /// other bones, and there is no reason to reject it for that.
    #[must_use]
    pub fn from_file(file: &AnimationFile) -> Self {
        let mut clips = Self::neutral();
        let mut found: [Option<String>; 3] = [None, None, None];
        for (name, animation) in &file.animations {
            let Some(layer) = classify(name, animation.condition.as_deref()) else {
                continue;
            };
            let index = layer.index();
            if found[index].is_some() {
                log::warn!(
                    "animation {name:?} also maps to the {} layer; keeping {:?}",
                    layer.name(),
                    found[index]
                );
                continue;
            }
            let Some((bone_name, bone)) = arm_bone(animation) else {
                log::warn!("animation {name:?} has no right-arm channels; skipping it");
                continue;
            };
            if clips.bone.is_empty() {
                clips.bone = bone_name.to_string();
            }
            let loop_mode = animation.looping.as_ref();
            let looping = loop_mode.is_none_or(|mode| mode.loops());
            let rotation = Channel::from_raw(
                bone.rotation.as_ref(),
                [0.0; 3],
                &format!("{name}.rotation"),
            );
            let position = Channel::from_raw(
                bone.position.as_ref(),
                [0.0; 3],
                &format!("{name}.position"),
            );
            let scale = Channel::from_raw(bone.scale.as_ref(), [1.0; 3], &format!("{name}.scale"));
            let length = animation.animation_length.unwrap_or_else(|| {
                // Bedrock fills in the length when it is missing, from the
                // longest channel.
                rotation.length().max(position.length()).max(scale.length())
            });
            let clip = Clip {
                length,
                looping,
                rotation,
                position,
                scale,
            };
            log::info!(
                "Hand {} from {name:?}: {:.2} s, {}",
                layer.name(),
                // `duration` rather than `length`: vanilla's hand clips carry no
                // `animation_length` and are timed by the variable they read.
                clip.duration(),
                if looping { "looping" } else { "once" }
            );
            clips.set(layer, clip);
            found[index] = Some(name.clone());
        }

        // A missing layer still leaves the arm drawn; it just does not move.
        if found[0].is_none() {
            log::warn!("no empty_hand animation in the file; the arm has no pose");
        }
        if found[1].is_none() {
            log::warn!("no walk animation in the file; the hand will not bob");
        }
        if found[2].is_none() {
            log::warn!("no attack animation in the file; a tap will not swing");
        }
        clips
    }

    fn set(&mut self, layer: Layer, clip: Clip) {
        match layer {
            Layer::Base => self.base = clip,
            Layer::Walk => self.walk = clip,
            Layer::Attack => self.attack = clip,
        }
    }
}

/// One of the three layers the hand plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    /// Where the arm sits with nothing in hand.
    Base,
    /// The bob while moving.
    Walk,
    /// The swing.
    Attack,
}

impl Layer {
    fn index(self) -> usize {
        match self {
            Self::Base => 0,
            Self::Walk => 1,
            Self::Attack => 2,
        }
    }

    /// A short name for logs.
    fn name(self) -> &'static str {
        match self {
            Self::Base => "base pose",
            Self::Walk => "walk",
            Self::Attack => "attack",
        }
    }
}

/// Decides which layer an animation belongs to, once, at load time.
///
/// The name is the usual signal (`...first_person.empty_hand`), and a Molang
/// condition on the animation, when there is one, is the more precise one. Both
/// are read here so the frame loop only ever sees the enum.
fn classify(name: &str, condition: Option<&str>) -> Option<Layer> {
    let name = name.to_ascii_lowercase();
    if name.contains("attack") {
        return Some(Layer::Attack);
    }
    if name.contains("empty") {
        return Some(Layer::Base);
    }
    if let Some(condition) = condition {
        let condition = condition.to_ascii_lowercase();
        if condition.contains("attacking") {
            return Some(Layer::Attack);
        }
        if condition.contains("is_moving") || condition.contains("walk") {
            return Some(Layer::Walk);
        }
    }
    if name.contains("walk") || name.contains("run") || name.contains("move") {
        return Some(Layer::Walk);
    }
    None
}

/// Finds the right-arm channels on an animation, with the bone's own spelling.
fn arm_bone(animation: &RawAnimation) -> Option<(&str, &RawBone)> {
    animation
        .bones
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("rightarm"))
        .or_else(|| {
            animation
                .bones
                .iter()
                .find(|(name, _)| name.to_ascii_lowercase().contains("arm"))
        })
        .map(|(name, bone)| (name.as_str(), bone))
}

/// Plays the three clips: idle, walk after a step, attack after a tap.
#[derive(Clone, Copy, Debug)]
pub struct Animator {
    state: AnimState,
    time: f32,
    moving: bool,
}

impl Default for Animator {
    fn default() -> Self {
        Self::new()
    }
}

impl Animator {
    /// An animator standing still at the start of the idle clip.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AnimState::Idle,
            time: 0.0,
            moving: false,
        }
    }

    /// Starts the attack clip from its first keyframe.
    ///
    /// Re-triggering while already attacking restarts the swing, so tapping
    /// repeatedly keeps up with the taps instead of dropping them.
    pub fn trigger_attack(&mut self) {
        self.state = AnimState::Attack;
        self.time = 0.0;
    }

    /// Jumps straight to `state` at `time` seconds into the clip.
    ///
    /// The frame loop always goes through [`Self::update`]; this is for
    /// rendering a specific frame, which is what the screenshot harness does.
    pub fn play(&mut self, state: AnimState, time: f32) {
        self.state = state;
        self.time = time;
        self.moving = state == AnimState::Walk;
    }

    /// Advances the state machine by `dt` seconds.
    pub fn update(&mut self, dt: f32, moving: bool, clips: &Clips) {
        self.moving = moving;
        match self.state {
            AnimState::Attack => {
                self.time += dt;
                // A one-shot clip hands control back when it finishes; an
                // animation file that marks its attack as looping still ends,
                // because a swing has to stop.
                if self.time >= clips.attack.duration() {
                    self.state = if moving {
                        AnimState::Walk
                    } else {
                        AnimState::Idle
                    };
                    self.time = 0.0;
                }
            }
            AnimState::Idle | AnimState::Walk => {
                self.state = if moving {
                    AnimState::Walk
                } else {
                    AnimState::Idle
                };
                self.time += dt;
            }
        }
    }

    /// The clip currently playing.
    #[must_use]
    pub fn state(&self) -> AnimState {
        self.state
    }

    /// Seconds since the current clip started.
    #[must_use]
    pub fn time(&self) -> f32 {
        self.time
    }

    /// The arm transform for this instant.
    ///
    /// The base pose is always applied; walking adds its bob and a swing adds
    /// its rotation on top, so the arm never snaps back to a bind pose between
    /// clips.
    #[must_use]
    pub fn pose(&self, clips: &Clips) -> Pose {
        // Vanilla's attack channel is a function of `variable.attack_time`, a
        // number that runs from 0 to 1 over one swing, so the animator's own
        // clock is what has to drive it.
        let attack_time = if self.state == AnimState::Attack {
            (self.time / clips.attack.duration()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let context = Context {
            anim_time: self.time,
            life_time: self.time,
            is_moving: self.moving,
            is_sneaking: false,
            is_on_ground: true,
            attack_time,
            // The walk bob is phased by distance covered. Spady does not track
            // that separately, so the clip clock is turned into distance at
            // Bedrock's walking speed, which gives the same cadence.
            walk_distance: if self.moving {
                self.time * WALK_BLOCKS_PER_SECOND
            } else {
                0.0
            },
            hand_bob: f32::from(u8::from(self.moving)),
            item_rotation_factor: 1.0,
        };
        // The standing pose is part of `HandAssets::base_transform`, which is
        // built from `empty_hand` and the shoulder pivot. Only the moving layers
        // are returned here, so the base is applied exactly once.
        let pose = Pose::default();
        let layer = match self.state {
            AnimState::Idle => None,
            AnimState::Walk => Some(clips.walk.sample(self.time, &context)),
            AnimState::Attack => Some(clips.attack.sample(self.time, &context)),
        };
        match layer {
            Some(layer) => pose.layer(layer),
            None => pose,
        }
    }
}

/// The parts of an animation file this module reads.
#[derive(Debug, Deserialize)]
pub struct AnimationFile {
    /// Bedrock format version, kept for logging.
    #[serde(default)]
    pub format_version: String,
    /// Clips by name.
    #[serde(default)]
    pub animations: BTreeMap<String, RawAnimation>,
}

/// One clip.
#[derive(Debug, Deserialize)]
pub struct RawAnimation {
    /// `true`, `false`, or `"hold_on_last_frame"`.
    #[serde(rename = "loop", default)]
    pub looping: Option<LoopMode>,
    /// Length of the clip in seconds.
    #[serde(default)]
    pub animation_length: Option<f32>,
    /// Molang condition this clip applies under, when the file has one.
    #[serde(default)]
    pub condition: Option<String>,
    /// Bone channels by bone name.
    #[serde(default)]
    pub bones: BTreeMap<String, RawBone>,
}

/// The `loop` field, which Bedrock writes as a boolean or a string.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum LoopMode {
    /// `true` or `false`.
    Flag(bool),
    /// `"loop"` or `"hold_on_last_frame"`.
    Name(String),
}

impl LoopMode {
    /// Whether the clip restarts at the end.
    #[must_use]
    pub fn loops(&self) -> bool {
        match self {
            Self::Flag(flag) => *flag,
            Self::Name(name) => !name.eq_ignore_ascii_case("hold_on_last_frame"),
        }
    }
}

/// The channels of one bone.
#[derive(Debug, Default, Deserialize)]
pub struct RawBone {
    /// Rotation in degrees.
    #[serde(default)]
    pub rotation: Option<RawChannel>,
    /// Offset in model units.
    #[serde(default)]
    pub position: Option<RawChannel>,
    /// Scale.
    #[serde(default)]
    pub scale: Option<RawChannel>,
}

/// A channel is either one constant or a map of keyframes.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum RawChannel {
    /// `{"0.0": [0, 0, 0], "1.0": [10, 0, 0]}`
    Keyframes(BTreeMap<String, RawKeyframe>),
    /// `[0, 0, 0]`
    Constant([RawScalar; 3]),
}

/// One keyframe: a value, or a value per phase.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum RawKeyframe {
    /// `[0, 0, 0]`, with numbers or Molang strings.
    Values([RawScalar; 3]),
    /// `{"pre": [...], "post": [...]}`, used for stepped keyframes.
    Phases {
        /// Value just before the keyframe.
        #[serde(default)]
        pre: Option<[RawScalar; 3]>,
        /// Value from the keyframe onwards.
        #[serde(default)]
        post: Option<[RawScalar; 3]>,
    },
}

impl RawKeyframe {
    /// The value to use for interpolation.
    fn values(&self) -> Option<&[RawScalar; 3]> {
        match self {
            Self::Values(values) => Some(values),
            Self::Phases { post, pre } => post.as_ref().or(pre.as_ref()),
        }
    }
}

/// A channel value: a number, or a Molang expression as text.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum RawScalar {
    /// A plain number.
    Number(f32),
    /// Molang, evaluated once into an [`Expr`] at load time.
    Molang(String),
}

/// Turns one channel component into an expression.
fn scalar(value: &RawScalar, fallback: f32, label: &str) -> Expr {
    match value {
        RawScalar::Number(number) => Expr::Const(*number),
        RawScalar::Molang(source) => Expr::parse(source).unwrap_or_else(|error| {
            log::warn!("{label}: Molang {source:?}: {error}; using {fallback}");
            Expr::Const(fallback)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
        "format_version": "1.8.0",
        "animations": {
            "animation.player.first_person.empty_hand": {
                "loop": true,
                "bones": {
                    "rightArm": {
                        "position": [13.5, -10, 12],
                        "rotation": [
                            "95.0 + variable.is_using_vr * 7.5",
                            -45.0,
                            "115.0 + variable.is_using_vr * -2.5"
                        ]
                    }
                }
            },
            "animation.player.first_person.walk": {
                "loop": true,
                "animation_length": 1.0,
                "bones": {
                    "rightArm": {
                        "rotation": ["math.sin(query.anim_time * 360) * 10", 0, 0]
                    }
                }
            },
            "animation.player.first_person.attack_rotation": {
                "loop": "hold_on_last_frame",
                "animation_length": 0.5,
                "bones": {
                    "rightArm": {
                        "rotation": {
                            "0.0": [0, 0, 0],
                            "0.25": [-60, 0, 0],
                            "0.5": [0, 0, 0]
                        }
                    }
                }
            }
        }
    }"#;

    #[test]
    fn each_layer_is_mapped_once() {
        let clips = Clips::from_json(SAMPLE);
        // The standing pose is the `empty_hand` keyframe, read as it stands.
        let base = clips.base.sample(0.0, &Context::at_time(0.0));
        assert_eq!(base.position, Vec3::new(13.5, -10.0, 12.0));
        assert!((base.rotation.x - 95.0).abs() < 1e-5, "{base:?}");
        assert_eq!(base.scale, Vec3::ONE);
        assert_eq!(clips.walk.length, 1.0);
        assert_eq!(clips.attack.length, 0.5);
        // "hold_on_last_frame" is a one-shot clip.
        assert!(!clips.attack.looping);
    }

    #[test]
    fn keyframes_interpolate_between_their_times() {
        let clips = Clips::from_json(SAMPLE);
        let context = Context::at_time(0.125);
        // Halfway from 0 to -60 degrees.
        let pose = clips.attack.sample(0.125, &context);
        assert!((pose.rotation.x + 30.0).abs() < 1e-4, "{pose:?}");
        assert!(clips.attack.sample(0.0, &context).rotation.x.abs() < 1e-6);
        // A clip that does not loop holds its last keyframe.
        assert!(clips.attack.sample(9.0, &context).rotation.x.abs() < 1e-6);
    }

    #[test]
    fn a_looping_clip_wraps_its_time() {
        let clips = Clips::from_json(SAMPLE);
        // 2.0 s into a 1.0 s walk is the same as 0.0 s, where the sine is zero.
        let at_two = clips.walk.sample(2.0, &Context::at_time(2.0)).rotation.x;
        let at_zero = clips.walk.sample(0.0, &Context::at_time(0.0)).rotation.x;
        assert!((at_two - at_zero).abs() < 1e-4, "{at_two} vs {at_zero}");
        // A quarter of the way through, the sine peaks at its amplitude.
        let quarter = clips.walk.sample(0.25, &Context::at_time(0.25)).rotation.x;
        assert!((quarter - 10.0).abs() < 1e-3, "{quarter}");
    }

    #[test]
    fn the_animator_returns_to_idle_after_a_swing() {
        let clips = Clips::from_json(SAMPLE);
        let mut animator = Animator::new();
        animator.update(0.1, false, &clips);
        assert_eq!(animator.state(), AnimState::Idle);

        animator.trigger_attack();
        assert_eq!(animator.state(), AnimState::Attack);
        animator.update(0.25, true, &clips);
        assert_eq!(animator.state(), AnimState::Attack);
        // The swing is the delta that `HandAssets::base_transform` adds to the
        // standing pose, so it is applied once.
        let pose = animator.pose(&clips);
        assert!((pose.rotation.x + 60.0).abs() < 1e-3, "{pose:?}");
        assert!(pose.rotation.z.abs() < 1e-3, "{pose:?}");

        // The attack is half a second; a little past it hands back to walking.
        animator.update(0.3, true, &clips);
        assert_eq!(animator.state(), AnimState::Walk);
    }

    #[test]
    fn the_standing_pose_is_added_once_by_the_base_transform() {
        let clips = Clips::from_json(SAMPLE);
        let mut animator = Animator::new();
        animator.update(0.1, false, &clips);
        let idle = animator.pose(&clips);
        animator.update(0.1, true, &clips);
        let walking = animator.pose(&clips);
        // Idle carries no layer at all; `empty_hand` lives in the base transform.
        assert_eq!(idle, Pose::default());
        assert_eq!(walking.position, Vec3::ZERO);
        assert_eq!(walking.scale, Vec3::ONE);
        // Walking only turns the arm by its own delta.
        assert!(walking.rotation.x.abs() <= 10.0 + 1e-3, "{walking:?}");
    }

    #[test]
    fn moving_selects_walking_and_stopping_selects_idle() {
        let clips = Clips::from_json(SAMPLE);
        let mut animator = Animator::new();
        animator.update(0.05, true, &clips);
        assert_eq!(animator.state(), AnimState::Walk);
        animator.update(0.05, false, &clips);
        assert_eq!(animator.state(), AnimState::Idle);
    }

    #[test]
    fn a_file_with_no_clips_still_plays_something() {
        let clips = Clips::from_json(r#"{"animations": {}}"#);
        assert_eq!(clips.base.length, 0.0);
        let mut animator = Animator::new();
        animator.trigger_attack();
        animator.update(1.0, false, &clips);
        assert_eq!(animator.state(), AnimState::Idle);
        assert_eq!(animator.pose(&clips), Pose::default());
    }

    #[test]
    fn broken_json_and_unknown_clips_do_not_stop_the_hand() {
        let mut animator = Animator::new();
        let clips = Clips::from_json("{not json");
        animator.update(0.1, true, &clips);
        assert_eq!(animator.state(), AnimState::Walk);

        let other = Clips::from_json(
            r#"{"animations": {"animation.other": {"animation_length": 1.0,
                "bones": {"head": {"rotation": [0, 90, 0]}}}}}"#,
        );
        assert_eq!(other.base.length, 0.0);
    }

    #[test]
    fn a_missing_animation_length_uses_the_last_keyframe() {
        let clips = Clips::from_json(
            r#"{"animations": {"animation.player.firstperson.attack": {
                "bones": {"rightArm": {"rotation": {"0.0": [0, 0, 0], "0.75": [-90, 0, 0]}}}}}}"#,
        );
        assert!((clips.attack.length - 0.75).abs() < 1e-6);
        assert!((clips.attack.duration() - 0.75).abs() < 1e-6);
    }
}
