//! The player's camera: where it is, which way it looks, and how input moves
//! it.
//!
//! This is a flying camera, not a body: there is no gravity, no collision, and
//! no block knowledge here. It only turns look/touch input into a position and
//! an orientation, and an orientation into the view-projection matrix the
//! shader consumes.
//!
//! Angles are radians, with `yaw` 0 looking down `-Z` and increasing towards
//! `+X` (turning right), and `pitch` positive looking up. The axes match the
//! right-handed world the mesher emits, so no conversion is needed anywhere.

use glam::{Mat4, Vec2, Vec3};

/// Vertical field of view in degrees.
const FIELD_OF_VIEW_DEGREES: f32 = 70.0;

/// Near clip distance. Close enough to walk right into a face without it
/// vanishing, far enough to keep depth precision usable at [`FAR`].
const NEAR: f32 = 0.1;

/// Far clip distance: four thousand blocks, i.e. well beyond any single
/// world's extent, so nothing is cut off by distance yet.
const FAR: f32 = 4096.0;

/// How fast the camera flies, in blocks per second.
pub const FLY_SPEED: f32 = 15.0;

/// How far above the centre of the world the player starts.
pub const SPAWN_HEIGHT: f32 = 20.0;

/// Radians of turn per pixel of mouse or touch drag.
const LOOK_SENSITIVITY: f32 = 0.004;

/// The largest pitch allowed, just under a right angle.
///
/// Turning the camera to exactly +/-90 degrees makes the view direction parallel
/// to the up vector, which leaves `Mat4::look_to_rh` with a degenerate basis.
/// Stopping a tenth of a degree short looks the same and keeps the matrix valid.
const MAX_PITCH_RADIANS: f32 = 89.9 * std::f32::consts::PI / 180.0;

/// Where the player is and which way it is facing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Player {
    /// Eye position in world space.
    pub position: Vec3,
    /// Left/right facing in radians; 0 looks down `-Z`.
    pub yaw: f32,
    /// Up/down facing in radians; positive looks up, clamped to
    /// `+/-MAX_PITCH_RADIANS`.
    pub pitch: f32,
}

impl Player {
    /// A player at `position`, looking down `-Z` with no pitch.
    #[must_use]
    pub fn new(position: Vec3) -> Self {
        Self {
            position,
            yaw: 0.0,
            pitch: 0.0,
        }
    }

    /// A player [`SPAWN_HEIGHT`] above `world_center`, looking forward.
    ///
    /// The spawn is derived from the world bounds rather than a fixed point
    /// because the test worlds sit hundreds of blocks from the origin; a
    /// hardcoded position would drop the camera in empty sky.
    #[must_use]
    pub fn spawn(world_center: Vec3) -> Self {
        Self::new(world_center + Vec3::Y * SPAWN_HEIGHT)
    }

    /// Turns the camera by a pointer drag of `(dx, dy)` pixels.
    ///
    /// The deltas are screen-space with `y` increasing downwards, as winit
    /// reports both touch and mouse motion: dragging right turns right, and
    /// dragging down looks down. Pitch stops at [`MAX_PITCH_RADIANS`]; yaw is
    /// left unbounded because nothing depends on it wrapping.
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * LOOK_SENSITIVITY;
        self.pitch =
            (self.pitch - dy * LOOK_SENSITIVITY).clamp(-MAX_PITCH_RADIANS, MAX_PITCH_RADIANS);
    }

    /// Unit vector the camera looks along, pitch included.
    #[must_use]
    pub fn direction(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        Vec3::new(sin_yaw * cos_pitch, sin_pitch, -cos_yaw * cos_pitch)
    }

    /// Unit vector along the heading, ignoring pitch, so looking up does not
    /// slow forward flight.
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    /// Unit vector pointing to the player's right, ignoring pitch.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin())
    }

    /// Moves at [`FLY_SPEED`] for `dt` seconds.
    ///
    /// `forward` and `strafe` are joystick-like inputs, positive meaning
    /// forward and right. Their combined length is clamped to one, so holding a
    /// diagonal is not faster than holding a cardinal direction.
    pub fn fly(&mut self, forward: f32, strafe: f32, dt: f32) {
        let input = Vec2::new(strafe, forward);
        let length = input.length();
        let input = if length > 1.0 { input / length } else { input };
        let step = self.forward() * input.y + self.right() * input.x;
        self.position += step * (FLY_SPEED * dt);
    }

    /// View-projection matrix for a `width` x `height` viewport.
    #[must_use]
    pub fn view_projection(&self, width: u32, height: u32) -> Mat4 {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let view = Mat4::look_to_rh(self.position, self.direction(), Vec3::Y);
        // `perspective_rh` maps depth to wgpu's 0..1 clip range, unlike the
        // OpenGL variant which expects -1..1.
        let projection =
            Mat4::perspective_rh(FIELD_OF_VIEW_DEGREES.to_radians(), aspect, NEAR, FAR);
        projection * view
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Projects a world point the way the vertex shader would.
    fn clip(player: &Player, point: Vec3) -> glam::Vec4 {
        player.view_projection(1280, 720) * point.extend(1.0)
    }

    #[test]
    fn spawn_sits_twenty_blocks_above_the_world_centre() {
        let center = Vec3::new(568.0, 80.0, 1120.0);
        let player = Player::spawn(center);
        assert_eq!(player.position - center, Vec3::Y * 20.0);
        // Looking forward means level, not down as the old framing camera did.
        assert_eq!(player.pitch, 0.0);
    }

    #[test]
    fn a_fresh_player_looks_down_negative_z() {
        let player = Player::new(Vec3::ZERO);
        assert_eq!(player.direction(), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(player.forward(), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(player.right(), Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn dragging_right_turns_towards_plus_x() {
        let mut player = Player::new(Vec3::ZERO);
        player.yaw = std::f32::consts::FRAC_PI_2;
        // A quarter turn right of -Z is +X.
        assert!((player.direction() - Vec3::X).length() < 1e-6);
        assert!((player.right() - Vec3::Z).length() < 1e-6);
    }

    #[test]
    fn dragging_up_looks_up_and_down_looks_down() {
        let mut player = Player::new(Vec3::ZERO);
        // Screen y grows downwards, so "up the screen" is a negative delta.
        player.look(0.0, -100.0);
        assert!(player.direction().y > 0.0, "{:?}", player.direction());

        let mut player = Player::new(Vec3::ZERO);
        player.look(0.0, 100.0);
        assert!(player.direction().y < 0.0, "{:?}", player.direction());
    }

    #[test]
    fn pitch_stops_just_short_of_straight_up_and_down() {
        let mut player = Player::new(Vec3::ZERO);
        for _ in 0..200 {
            player.look(0.0, -1000.0);
        }
        assert!((player.pitch - MAX_PITCH_RADIANS).abs() < 1e-6);
        assert!(player.direction().y < 1.0);

        for _ in 0..400 {
            player.look(0.0, 1000.0);
        }
        assert!((player.pitch + MAX_PITCH_RADIANS).abs() < 1e-6);
        assert!(player.direction().y > -1.0);
    }

    #[test]
    fn flying_forward_moves_fifteen_blocks_per_second() {
        let mut player = Player::new(Vec3::Y * 64.0);
        player.fly(1.0, 0.0, 1.0);
        assert!((player.position - Vec3::new(0.0, 64.0, -FLY_SPEED)).length() < 1e-4);
        // Half a second at half stick is a quarter of the full distance.
        player.fly(0.5, 0.0, 0.5);
        assert!((player.position.z + FLY_SPEED + FLY_SPEED * 0.25).abs() < 1e-4);
    }

    #[test]
    fn a_diagonal_is_no_faster_than_a_cardinal_direction() {
        let mut straight = Player::new(Vec3::ZERO);
        straight.fly(1.0, 0.0, 1.0);
        let mut diagonal = Player::new(Vec3::ZERO);
        diagonal.fly(1.0, 1.0, 1.0);
        assert!((straight.position.length() - diagonal.position.length()).abs() < 1e-4);
        assert!((diagonal.position.length() - FLY_SPEED).abs() < 1e-4);
    }

    #[test]
    fn looking_up_does_not_slow_forward_flight() {
        let mut level = Player::new(Vec3::ZERO);
        level.fly(1.0, 0.0, 1.0);
        let mut up = Player::new(Vec3::ZERO);
        up.look(0.0, -1000.0);
        up.fly(1.0, 0.0, 1.0);
        assert!(
            up.position.y.abs() < 1e-6,
            "flew vertically: {:?}",
            up.position
        );
        assert!((level.position - up.position).length() < 1e-4);
    }

    #[test]
    fn the_look_direction_projects_to_the_centre_of_the_screen() {
        let mut player = Player::new(Vec3::new(10.0, 70.0, 30.0));
        player.look(30.0, -20.0);
        let clip = clip(&player, player.position + player.direction() * 100.0);
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4, "{ndc:?}");
        assert!((0.0..=1.0).contains(&ndc.z), "depth {} outside 0..1", ndc.z);
    }

    #[test]
    fn a_point_behind_the_player_is_behind_the_camera() {
        let player = Player::new(Vec3::ZERO);
        let clip = clip(&player, Vec3::new(0.0, 0.0, 10.0));
        assert!(clip.w < 0.0, "w = {}", clip.w);
    }

    #[test]
    fn the_matrix_stays_finite_at_the_pitch_limit() {
        let mut player = Player::new(Vec3::ZERO);
        for _ in 0..200 {
            player.look(0.0, -1000.0);
        }
        let matrix = player.view_projection(1080, 2400);
        assert!(matrix.is_finite(), "{matrix:?}");
    }
}
