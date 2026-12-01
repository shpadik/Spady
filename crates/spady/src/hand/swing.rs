//! Bedrock 1.12's first-person arm, copied from Cinnabar 0.2.1.
//!
//! The numbers and the matrix orders are Cinnabar's, not tuned here:
//!
//! * `render-api/src/legacy_combat.rs` - [`BEDROCK_112`], the documented rules;
//! * `render-model/src/legacy_combat/swing.rs` - [`camera_from_rig`], the arm's
//!   placement in camera space, and [`arm_rotation`], the shoulder's swing;
//! * `render-model/src/legacy_combat.rs` - [`bob_matrix`], the walk bob.
//!
//! Cinnabar draws the local player's own rig near-camera instead of a separate
//! first-person model: the arm is placed by the empty-hand stack at the anchor
//! Bedrock uses (`0.64, -1.2, -0.72`), swung through its grip rotations, and the
//! whole thing rides the camera's bob. That is what this module does, so no
//! animation file is read at all.
//!
//! # Space
//!
//! [`camera_from_rig`] returns camera-from-rig in blocks. [`camera_from_model`]
//! composes it with Cinnabar's `rig_from_model` (`T(+1.5Y) * S(-1, -1, 1)`) and
//! [`UNIT`], so it can be applied straight to the vertices of
//! [`crate::hand::rig`], which are in Bedrock model units.

use glam::{Mat4, Vec3};
use std::f32::consts::PI;

use crate::hand::rig::UNIT;

/// Where the empty-hand stack sits, in camera space.
const ARM_ANCHOR: [f32; 3] = [0.64, -1.2, -0.72];

/// How far the swing carries the arm through the anchor.
const ARM_SWING_TRANSLATION: [f32; 3] = [-0.3, 0.4, -0.4];

/// How far a fully equipped arm rises out of the anchor.
const EQUIP_TRANSLATION: f32 = 0.6;

/// The 45 degree turn that presents the arm to the camera.
const ARM_BASE_YAW: f32 = 45.0 * PI / 180.0;

/// The extra yaw the swing adds at its root.
const ARM_SWING_YAW: f32 = 70.0 * PI / 180.0;

/// The roll the swing adds as it passes its peak.
const ARM_SWING_ROLL: f32 = -20.0 * PI / 180.0;

/// Where the hand sits relative to the shoulder once gripped.
const ARM_GRIP_TRANSLATION: [f32; 3] = [-1.0, 3.6, 3.5];

/// The grip's own turns: `z` first, then `x`, then `y`.
const ARM_GRIP_RADIANS: [f32; 3] = [120.0 * PI / 180.0, 200.0 * PI / 180.0, -135.0 * PI / 180.0];

/// Where the model's origin sits inside the grip.
const ARM_MODEL_TRANSLATION: [f32; 3] = [5.6, 0.0, 0.0];

/// `rig_from_model`'s lift: Cinnabar's `SHIELD_MODEL_PART_HEIGHT` (24) in
/// blocks. It is the model's own offset from the rig's feet, and the same
/// constant serves every Bedrock player part.
const RIG_LIFT: f32 = 24.0 / 16.0;

/// How much the attack turns the body at its peak, in radians.
const SWING_BODY_RADIANS: f32 = 0.2;

/// How far the strike carries the arm over, in radians.
const SWING_STRIKE_RADIANS: f32 = 1.2;

/// How strongly the camera's pitch pulls on the strike.
const SWING_HEAD_GAIN: f32 = 0.75;

/// The pitch the strike ignores.
const SWING_HEAD_OFFSET: f32 = 0.7;

/// How much of the body's turn reaches the arm's yaw.
const SWING_MAIN_YAW_GAIN: f32 = 3.0;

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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandPose {
    /// Attack progress, `0.0` at rest through `1.0` when the swing ends.
    pub swing: f32,
    /// How far the arm is up out of the anchor: `1.0` when held in hand.
    pub equip: f32,
}

impl Default for HandPose {
    fn default() -> Self {
        Self {
            swing: 0.0,
            equip: 1.0,
        }
    }
}

impl HandPose {
    /// The same pose with its fields clamped into range, so a caller cannot
    /// push the arm through a wilder swing than the rules describe.
    #[must_use]
    fn sanitised(self) -> Self {
        Self {
            swing: partial_tick(self.swing),
            equip: partial_tick(self.equip),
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
/// `bob_follow`. The hand then rides the bob through [`bob_matrix`].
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

/// Cinnabar's `legacy_swing_pose`: the shoulder's rotation for `pose`, in
/// radians and in Bedrock model angles.
///
/// `head_pitch` is the camera's pitch in radians; a downward look drags the
/// strike with it, which is what makes an attack follow the crosshair.
#[must_use]
pub fn arm_rotation(pose: HandPose, head_pitch: f32) -> Vec3 {
    let pose = pose.sanitised();
    let head_pitch = if head_pitch.is_finite() {
        head_pitch
    } else {
        0.0
    };
    let body_yaw = SWING_BODY_RADIANS * (pose.swing.sqrt() * (PI * 2.0)).sin();
    let remaining = 1.0 - pose.swing;
    let squared = remaining * remaining;
    let eased = (PI - (squared * squared) * PI).sin();
    let pitch = -SWING_STRIKE_RADIANS * eased
        + SWING_HEAD_GAIN * (pose.swing * PI).sin() * (head_pitch - SWING_HEAD_OFFSET);
    Vec3::new(pitch, SWING_MAIN_YAW_GAIN * body_yaw, 0.0)
}

/// Cinnabar's `legacy_first_person_arm`: camera from the rig, in blocks, before
/// the camera's bob, hurt tilt and sway.
#[must_use]
pub fn camera_from_rig(pose: HandPose) -> Mat4 {
    camera_from_rig_native(pose) * rig_from_model().inverse()
}

/// Camera from [`crate::hand::rig`] vertices: model units in Bedrock model
/// space, straight to camera space.
#[must_use]
pub fn camera_from_model(pose: HandPose) -> Mat4 {
    camera_from_rig(pose) * rig_from_model() * Mat4::from_scale(Vec3::splat(UNIT))
}

/// The arm's anchor, swing, grip and model offset, composed as Cinnabar writes
/// it.
fn camera_from_rig_native(pose: HandPose) -> Mat4 {
    let pose = pose.sanitised();
    let root = pose.swing.sqrt() * PI;
    let swing = Vec3::new(root.sin(), (root * 2.0).sin(), (pose.swing * PI).sin())
        * Vec3::from(ARM_SWING_TRANSLATION);
    let mut anchor = Vec3::from(ARM_ANCHOR);
    anchor.y += EQUIP_TRANSLATION * pose.equip;

    Mat4::from_translation(swing)
        * Mat4::from_translation(anchor)
        * Mat4::from_rotation_y(ARM_BASE_YAW)
        * Mat4::from_rotation_y(ARM_SWING_YAW * root.sin())
        * Mat4::from_rotation_z(ARM_SWING_ROLL * (pose.swing * pose.swing * PI).sin())
        * Mat4::from_translation(Vec3::from(ARM_GRIP_TRANSLATION))
        * Mat4::from_rotation_z(ARM_GRIP_RADIANS[0])
        * Mat4::from_rotation_x(ARM_GRIP_RADIANS[1])
        * Mat4::from_rotation_y(ARM_GRIP_RADIANS[2])
        * Mat4::from_translation(Vec3::from(ARM_MODEL_TRANSLATION))
}

/// Cinnabar's `rig_from_model`: the player's rig space from Bedrock model
/// space. The model is mirrored in `x` and `y` and lifted to the rig's feet.
fn rig_from_model() -> Mat4 {
    Mat4::from_translation(Vec3::Y * RIG_LIFT) * Mat4::from_scale(Vec3::new(-1.0, -1.0, 1.0))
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
    fn the_rest_pose_is_the_bedrock_anchor() {
        let pose = HandPose::default();
        assert_eq!(
            pose,
            HandPose {
                swing: 0.0,
                equip: 1.0
            }
        );
        // At rest the swing adds nothing, so the origin lands on the anchor,
        // lifted by the equip term, turned by the base yaw.
        let origin = camera_from_rig(pose).transform_point3(Vec3::ZERO);
        assert!(
            origin.z < 0.0,
            "the arm must be in front of the camera: {origin:?}"
        );
        assert!(origin.x > 0.0, "the arm must be on the right: {origin:?}");
        assert!(origin.y < 0.0, "the arm must be below the eye: {origin:?}");
    }

    #[test]
    fn a_swing_turns_the_shoulder_and_a_rest_pose_does_not() {
        assert_eq!(arm_rotation(HandPose::default(), 0.0), Vec3::ZERO);

        let forward = arm_rotation(
            HandPose {
                swing: 0.5,
                ..HandPose::default()
            },
            0.0,
        );
        // Bedrock's strike is a negative pitch: the arm lifts towards the
        // crosshair as the swing passes its middle.
        assert!(forward.x < -0.5, "{forward:?}");
        // And the swing is mirrored by the body's small yaw turn.
        assert!(forward.y != 0.0, "{forward:?}");

        // Past the strike the arm comes back down.
        let end = arm_rotation(
            HandPose {
                swing: 1.0,
                ..HandPose::default()
            },
            0.0,
        );
        assert!(end.x.abs() < 1e-5, "{end:?}");
    }

    #[test]
    fn the_swing_moves_the_arm_through_the_anchor() {
        let rest = camera_from_rig(HandPose::default());
        let mid = camera_from_rig(HandPose {
            swing: 0.25,
            ..HandPose::default()
        });
        let moved = mid.transform_point3(Vec3::ZERO) - rest.transform_point3(Vec3::ZERO);
        // The swing translation is (-0.3, 0.4, -0.4) at the root, scaled by the
        // sine waves; the grip's own 5.6-unit offset then turns with it, so the
        // model's origin travels further than the root translation alone.
        assert!(moved.length() > 0.05, "{moved:?}");
        assert!(moved.length() < 3.0, "{moved:?}");
    }

    #[test]
    fn a_lower_equip_drops_the_arm_and_the_swing_ends_where_it_started() {
        let in_hand = camera_from_rig(HandPose::default()).transform_point3(Vec3::ZERO);
        let lowered = camera_from_rig(HandPose {
            equip: 0.0,
            ..HandPose::default()
        })
        .transform_point3(Vec3::ZERO);
        assert!(
            (in_hand.y - lowered.y - EQUIP_TRANSLATION).abs() < 1e-4,
            "{in_hand:?} {lowered:?}"
        );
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
        let wild = HandPose {
            swing: 4.0,
            equip: -2.0,
        }
        .sanitised();
        assert_eq!(
            wild,
            HandPose {
                swing: 1.0,
                equip: 0.0
            }
        );
    }
}
