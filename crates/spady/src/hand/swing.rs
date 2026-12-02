//! What moves the arm once it is posed: Bedrock's first-person swing and walk.
//!
//! The numbers are the game's own first-person animations, not a re-derivation
//! of them:
//!
//! * `animation.player.first_person.empty_hand` is the rest pose, kept in
//!   [`crate::hand::rig`];
//! * `animation.player.first_person.attack_rotation` is [`arm_pose`], the swing
//!   the bare arm plays while the player attacks;
//! * `animation.player.first_person.walk` is what moves the arm with the walk,
//!   and Cinnabar 0.2.1's `bob_matrix` is the camera's share of the same walk.
//!
//! Molang's `math.sin` takes **degrees**, so an angle in the animation is turned
//! into radians exactly once, in `sin_degrees`. The animations are sampled with
//! `variable.first_person_item_rotation_factor` at `1.0`, the value Bedrock uses
//! when the main hand is the one swinging.
//!
//! The placement is the one modern Bedrock uses for the first-person rig (and
//! Cinnabar's non-legacy hand path with it): the player model is drawn in view
//! space as a zero-yaw actor with its feet one eye height below the camera, and
//! the pack's first-person animations do the rest. The old Bedrock 1.12 bare-arm
//! stack is deliberately not used: it re-derives the empty-hand pose in a frame
//! of its own, so applying it to a rig that already carries that pose would
//! place the arm twice.

use glam::{Mat4, Vec3};
use std::f32::consts::PI;

use crate::hand::rig::{Pose, FIRST_PERSON_LIFT, UNIT};
use crate::player::EYE_HEIGHT;

/// Walking phase added per block travelled.
const WALK_GAIN: f32 = 0.6;

/// Fastest walk the bob is allowed to reach, in blocks per tick.
const BOB_CAP: f32 = 0.1;

/// How quickly the bob follows the walk speed, per tick.
const BOB_FOLLOW: f32 = 0.4;

/// Side-to-side bob travel, in blocks, at full amplitude.
const HORIZONTAL_GAIN: f32 = 0.65;

/// The camera's roll from the bob, in radians.
const ROLL_RADIANS: f32 = 0.052_359_88;

/// The camera's pitch from the bob, in radians.
const PITCH_RADIANS: f32 = 0.087_266_46;

/// The bob phase the pitch lags the sine by, in radians.
const PITCH_PHASE: f32 = -0.2;

/// How long a swing takes, in seconds: six ticks, as Bedrock runs it.
pub const SWING_SECONDS: f32 = 0.3;

/// Where the arm is in its swing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandPose {
    /// Attack progress, `0.0` at rest through `1.0` when the swing ends.
    pub swing: f32,
}

impl HandPose {
    /// The same pose with its field clamped into range, so a caller cannot push
    /// the arm through a wilder swing than the rules describe.
    #[must_use]
    fn sanitised(self) -> Self {
        Self {
            swing: partial_tick(self.swing),
        }
    }
}

/// Advances an attack over [`SWING_SECONDS`], and stays at rest otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Swing {
    remaining: f32,
}

impl Swing {
    /// Starts a swing from zero, restarted if one is already running.
    pub fn trigger(&mut self) {
        self.remaining = SWING_SECONDS;
    }

    /// Advances by one frame. The swing runs in wall-clock time, not ticks, so
    /// it looks the same at any frame rate.
    pub fn advance(&mut self, dt: f32) {
        if dt.is_finite() {
            self.remaining = (self.remaining - dt.max(0.0)).max(0.0);
        }
    }

    /// Progress through the swing, `0.0` when not swinging.
    ///
    /// A finished swing lands back on `0.0` rather than `1.0`: both put the arm
    /// at rest, and a run of idle frames should read as one pose.
    #[must_use]
    pub fn progress(&self) -> f32 {
        if self.remaining <= 0.0 {
            0.0
        } else {
            1.0 - self.remaining / SWING_SECONDS
        }
    }
}

/// Walking phase and bob amplitude, stepped once per movement tick.
///
/// Cinnabar keeps this on the camera: `LegacyCameraEndpoints::advance` adds
/// `walk_gain` per block walked and follows the horizontal speed with
/// `bob_follow`. The arm rides the bob through [`bob_matrix`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Walk {
    /// Accumulated walking phase, in blocks.
    pub walked: f32,
    /// Bob amplitude, `0.0` standing up to `0.1` at a sprint.
    pub bob: f32,
}

impl Walk {
    /// Steps the phase and amplitude for one tick of `velocity`, in blocks per
    /// tick.
    pub fn tick(&mut self, velocity: Vec3, on_ground: bool) {
        if !velocity.is_finite() {
            *self = Self::default();
            return;
        }
        let speed = Vec3::new(velocity.x, 0.0, velocity.z).length();
        self.walked += WALK_GAIN * speed;
        let target = if on_ground { speed.min(BOB_CAP) } else { 0.0 };
        self.bob += BOB_FOLLOW * (target - self.bob);
    }

    /// The camera's bob for the phase reached so far.
    #[must_use]
    pub fn matrix(&self) -> Mat4 {
        bob_matrix(self.walked, self.bob)
    }
}

/// Cinnabar's `LegacyCameraEndpoints::bob_matrix`, without the fall tilt: the
/// walk bob the hand is drawn under.
#[must_use]
pub fn bob_matrix(walked: f32, bob: f32) -> Mat4 {
    let bob = if bob.is_finite() { bob.max(0.0) } else { 0.0 };
    let phase = -PI * walked;
    let sine = phase.sin();
    Mat4::from_translation(Vec3::new(
        HORIZONTAL_GAIN * bob * sine,
        -(bob * phase.cos()).abs(),
        0.0,
    )) * Mat4::from_rotation_z(ROLL_RADIANS * bob * sine)
        * Mat4::from_rotation_x(PITCH_RADIANS * (bob * (phase + PITCH_PHASE).cos()).abs())
}

/// `animation.player.first_person.attack_rotation`: what the swing adds to the
/// arm's rest pose.
///
/// The animation drives the right arm only. Its `position` is in model units and
/// its `rotation` in degrees, both relative to the empty-hand pose in
/// [`crate::hand::rig`], exactly as the animation file writes them.
///
/// The strike brings the hand forward and up towards the crosshair over the
/// first half of the swing and lets it fall back afterwards, which is why the
/// curves are written in terms of both the progress and its square.
#[must_use]
pub fn arm_pose(pose: HandPose) -> Pose {
    let pose = pose.sanitised();
    let progress = pose.swing;
    if progress <= 0.0 {
        // Bedrock runs this animation only while an attack is in flight, so a
        // resting arm keeps the empty-hand pose untouched. Its curves are not
        // zero at `attack_time` 0 - that is the wind-up - which is why the
        // animation has to be skipped rather than sampled there.
        return Pose::default();
    }
    // Bedrock's animation curves are all sines of an angle in degrees.
    let arc = 1.0 - progress;
    let strike = sin_degrees(arc * arc * 280.0);
    let sweep = sin_degrees(progress * 112.0);
    Pose {
        // The clamp is the animation's own, and it only ever bites on the
        // strike's first few degrees.
        position: Vec3::new(
            (-15.5 * sweep).clamp(-7.0, 999.0) * sweep,
            sin_degrees(arc * arc * 200.0) * 7.5 - progress * 15.0,
            sin_degrees(progress * 120.0) * 1.75,
        ),
        rotation: Vec3::new(-60.0, 40.0, 20.0) * strike * (PI / 180.0),
    }
}

/// Model units in Bedrock model space, straight to camera-space blocks.
///
/// This is how Bedrock places the first-person rig: a zero-yaw actor drawn in
/// view space, feet [`EYE_HEIGHT`] below the camera (plus the root's
/// [`FIRST_PERSON_LIFT`]). The model's authored frame is a mirror image of the
/// drawn one; flipping `z` is that mirror, and it also turns the model's front
/// (`-Z`) towards the camera, so the camera looks out along the model's back.
/// The pack's empty-hand pose then puts the forearm in the bottom right of the
/// frame, and the walk bob is applied by the caller.
#[must_use]
pub fn camera_from_model() -> Mat4 {
    Mat4::from_translation(Vec3::new(0.0, FIRST_PERSON_LIFT - EYE_HEIGHT, 0.0))
        * Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
        * Mat4::from_scale(Vec3::splat(UNIT))
}

/// Molang's sine: the argument is in degrees.
#[must_use]
fn sin_degrees(degrees: f32) -> f32 {
    degrees.to_radians().sin()
}

/// Sanitises a progress value into `0..=1`.
#[must_use]
fn partial_tick(progress: f32) -> f32 {
    if progress.is_finite() {
        progress.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-5
    }

    #[test]
    fn the_model_stands_one_eye_height_below_the_camera() {
        // The model's feet are one eye height below the camera, lifted by the
        // first-person root's 1/128 of a block.
        let feet = camera_from_model().transform_point3(Vec3::ZERO);
        let expected = Vec3::new(0.0, FIRST_PERSON_LIFT - EYE_HEIGHT, 0.0);
        assert!((feet - expected).length() < 1e-6, "{feet:?}");
        // The model's back (`+Z`) is in front of the camera and its front
        // (`-Z`, where the face is) behind it.
        let back = camera_from_model().transform_point3(Vec3::new(0.0, 24.0, 4.0));
        let front = camera_from_model().transform_point3(Vec3::new(0.0, 24.0, -4.0));
        assert!(back.z < 0.0 && front.z > 0.0, "{back:?} {front:?}");
        // And it is a mirror, which is what turns Bedrock's authored geometry
        // the right way round.
        assert!(camera_from_model().determinant() < 0.0);
    }

    #[test]
    fn an_arm_that_is_not_swinging_keeps_its_rest_pose() {
        // Bedrock only runs `attack_rotation` while an attack is in flight, so a
        // resting arm is the empty-hand pose and nothing else.
        assert_eq!(arm_pose(HandPose::default()), Pose::default());
    }

    #[test]
    fn the_strike_winds_up_then_drives_the_arm_down_and_through() {
        // The animation's curves are sines of the remaining swing, so the arm
        // starts pulled back, is thrust out around its middle, and follows
        // through past the bottom of the frame.
        let start = arm_pose(HandPose { swing: 0.01 });
        assert!(start.rotation.x > 0.5, "{:?}", start.rotation);

        let middle = arm_pose(HandPose { swing: 0.5 });
        // The strike is a negative pitch, i.e. the arm drives down and forward
        // rather than away from the crosshair.
        assert!(middle.rotation.x < -0.5, "{:?}", middle.rotation);
        // The yaw comes with it, so the swing turns across the body too.
        assert!(middle.rotation.y > 0.0, "{:?}", middle.rotation);
        assert!(middle.position.y < 0.0, "{:?}", middle.position);
        assert!(middle.position.is_finite(), "{:?}", middle.position);

        // And past the middle it follows through, away from the eye.
        let end = arm_pose(HandPose { swing: 0.9 });
        assert!(end.position.y < middle.position.y, "{:?}", end.position);
        assert!(end.rotation.x.abs() < middle.rotation.x.abs());
    }

    #[test]
    fn walking_adds_phase_and_the_bob_answers_the_speed() {
        let mut walk = Walk::default();
        for _ in 0..20 {
            walk.tick(Vec3::new(0.0, 0.0, -0.2), true);
        }
        assert!(walk.walked > 0.0, "{walk:?}");
        assert!(walk.bob > 0.0 && walk.bob <= BOB_CAP, "{walk:?}");
        // In the air the bob follows the speed down towards nothing.
        for _ in 0..40 {
            walk.tick(Vec3::ZERO, false);
        }
        assert!(walk.bob < 0.01, "{walk:?}");
        assert!(walk.matrix().is_finite());

        // Standing still the bob is the identity.
        assert!(close(
            Walk::default().matrix().transform_point3(Vec3::ZERO),
            Vec3::ZERO
        ));
    }

    #[test]
    fn the_swing_runs_for_six_ticks_and_restarts() {
        let mut swing = Swing::default();
        assert_eq!(swing.progress(), 0.0);
        swing.trigger();
        swing.advance(SWING_SECONDS * 0.5);
        assert!(
            (swing.progress() - 0.5).abs() < 1e-5,
            "{}",
            swing.progress()
        );
        swing.advance(SWING_SECONDS);
        assert_eq!(swing.progress(), 0.0);
        swing.trigger();
        assert_eq!(swing.progress(), 0.0);
        // A frame with a broken delta must not move the arm backwards.
        swing.advance(f32::NAN);
        assert_eq!(swing.progress(), 0.0);
    }

    #[test]
    fn the_pose_is_clamped_into_range() {
        assert_eq!(HandPose { swing: 4.0 }.sanitised(), HandPose { swing: 1.0 });
        assert_eq!(
            HandPose { swing: -1.0 }.sanitised(),
            HandPose { swing: 0.0 }
        );
        assert_eq!(
            HandPose { swing: f32::NAN }.sanitised(),
            HandPose { swing: 0.0 }
        );
    }
}
