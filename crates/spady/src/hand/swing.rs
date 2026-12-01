//! Bedrock 1.12's first-person arm, copied from Cinnabar 0.2.1.
//!
//! The swing, the bob and the projection are Cinnabar's, and so are the numbers
//! in them, not tuned here:
//!
//! * `render-api/src/legacy_combat.rs` - `BEDROCK_112`, the documented rules;
//! * `render-model/src/legacy_combat/swing.rs` - [`arm_rotation`], the shoulder's
//!   swing;
//! * `render-model/src/legacy_combat.rs` - [`bob_matrix`], the walk bob.
//!
//! Cinnabar also carries its own camera-space stack for the bare arm (an anchor,
//! a grip and a model offset, in its mirrored rig frame). That stack is Cinnabar
//! re-deriving Bedrock's empty-hand pose; here the pose is the model's own
//! ([`crate::hand::rig::EMPTY_HAND_ROTATION`]) and the eye is the head pivot, so
//! taking Cinnabar's stack as well would place the arm twice. What is kept from
//! it is the part that is frame-independent: the swing's push through the camera
//! in [`camera_from_model`].
//!
//! # Space
//!
//! [`camera_from_model`] maps the vertices of [`crate::hand::rig`], which are in
//! Bedrock model units, straight to camera-space blocks: the eye moves to the
//! camera and the model's `+Z` becomes the camera's `-Z`.

use glam::{Mat4, Vec3};
use std::f32::consts::PI;

use crate::hand::rig::{EYE, UNIT};

/// How far the swing carries the arm through camera space.
const ARM_SWING_TRANSLATION: [f32; 3] = [-0.3, 0.4, -0.4];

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

/// Camera from [`crate::hand::rig`] vertices: model units in Bedrock model
/// space, straight to camera-space blocks, before the camera's bob.
///
/// The eye goes to the camera and the model's `+Z` - the way the model faces -
/// becomes the camera's `-Z`; the arm's own first-person pose then puts the
/// forearm in the bottom right. Cinnabar's swing translation is added in camera
/// space, where no frame question is left to get wrong.
#[must_use]
pub fn camera_from_model(pose: HandPose) -> Mat4 {
    let pose = pose.sanitised();
    let root = pose.swing.sqrt() * PI;
    let swing = Vec3::new(root.sin(), (root * 2.0).sin(), (pose.swing * PI).sin())
        * Vec3::from(ARM_SWING_TRANSLATION);

    Mat4::from_translation(swing)
        * Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
        * Mat4::from_translation(-EYE * UNIT)
        * Mat4::from_scale(Vec3::splat(UNIT))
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
    fn the_model_is_placed_by_the_eye_and_faces_the_camera() {
        let pose = HandPose::default();
        assert_eq!(pose.swing, 0.0);
        // The model's eye is the camera, a block and a half below the origin.
        let origin = camera_from_model(pose).transform_point3(Vec3::ZERO);
        assert!(
            (origin - Vec3::new(0.0, -1.5, 0.0)).length() < 1e-5,
            "{origin:?}"
        );
        // The model faces `+Z`, so the camera looks along the model's back:
        // what is in front of the model is behind the camera.
        let front = camera_from_model(pose).transform_point3(Vec3::new(0.0, 24.0, 4.0));
        assert!(front.z < -origin.z, "{front:?}");
    }

    #[test]
    fn a_swing_turns_the_shoulder_and_a_rest_pose_does_not() {
        assert_eq!(arm_rotation(HandPose::default(), 0.0), Vec3::ZERO);

        let forward = arm_rotation(HandPose { swing: 0.5 }, 0.0);
        // Bedrock's strike is a negative pitch: the arm lifts towards the
        // crosshair as the swing passes its middle.
        assert!(forward.x < -0.5, "{forward:?}");
        // And the swing is mirrored by the body's small yaw turn.
        assert!(forward.y != 0.0, "{forward:?}");

        // Past the strike the arm comes back down.
        let end = arm_rotation(HandPose { swing: 1.0 }, 0.0);
        assert!(end.x.abs() < 1e-5, "{end:?}");
    }

    #[test]
    fn the_swing_moves_the_arm_through_camera_space() {
        let rest = camera_from_model(HandPose::default());
        let mid = camera_from_model(HandPose { swing: 0.25 });
        let moved = mid.transform_point3(Vec3::ZERO) - rest.transform_point3(Vec3::ZERO);
        // The swing translation is (-0.3, 0.4, -0.4), scaled by the sine waves.
        assert!(moved.length() > 0.05, "{moved:?}");
        assert!(moved.length() < 3.0, "{moved:?}");
        // A finished swing lands back on the rest pose rather than somewhere
        // near it.
        let end = camera_from_model(HandPose { swing: 1.0 });
        assert!(
            (end.transform_point3(Vec3::ZERO) - rest.transform_point3(Vec3::ZERO)).length() < 1e-5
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
