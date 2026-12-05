//! Bedrock movement, gravity, jumping, and block collision.
//!
//! # Why ticks, not frames
//!
//! Bedrock simulates the player 20 times per second. Doing the same work once
//! per frame would make gravity, jump height, and top speed depend on the frame
//! rate: at 120 FPS the player would fall twice as fast as at 60. So
//! [`crate::app::App`] accumulates real time and calls [`Body::tick`] once per
//! 50 ms of it, and the renderer draws whatever those ticks produced.
//!
//! # Units
//!
//! Velocities are in blocks *per tick*, the unit Bedrock itself uses, because
//! every constant below is quoted for a single tick. One block per tick is 20
//! blocks per second, so the walking terminal velocity of [`WALK_SPEED`]
//! (0.2159 blocks/tick) is the familiar 4.317 blocks/second.
//!
//! # Why the move is sub-stepped
//!
//! A long fall ends at several blocks per tick, which is more than the height of
//! the hitbox. One move per tick would step straight over a floor without ever
//! touching it, so [`Body::move_vertical`] moves in at most half-block steps and
//! stops at the first one that hits.
//!
//! # The order of operations in a tick
//!
//! Bedrock's order matters, because friction is applied *before* acceleration is
//! added rather than after. With the other order the walking terminal velocity
//! would be 2.36 blocks/second instead of 4.317:
//!
//! 1. jump (if grounded);
//! 2. multiply horizontal velocity by friction or air drag;
//! 3. add acceleration along the input direction;
//! 4. move the box by the current velocity, one axis at a time: Y, then X, then
//!    Z;
//! 5. apply gravity and vertical drag, ready for the next tick.
//!
//! Moving before gravity is what gives the jump its full 0.42 blocks per tick on
//! the first step. Applying gravity first would cut the peak from 1.25 blocks to
//! 0.83, which is the difference between clearing a one-block step and not.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use glam::{Vec2, Vec3};
use spady_world::{SpadyWorld, AIR_BLOCK_ID, BLOCKS_PER_SUBCHUNK, BLOCK_EXTENT, WATER_BLOCK_ID};

use crate::player::{Player, EYE_HEIGHT};

/// Seconds per Bedrock tick. The simulation runs exactly 20 times a second.
pub const TICK_SECONDS: f32 = 0.05;

/// Downward acceleration per tick.
pub const GRAVITY: f32 = 0.08;

/// Vertical velocity retained per tick after gravity is applied.
pub const VERTICAL_DRAG: f32 = 0.98;

/// Upward velocity given by a jump, which peaks at ~1.25 blocks with the
/// constants above.
pub const JUMP_VELOCITY: f32 = 0.42;

/// Acceleration added per tick while standing on a block.
pub const GROUND_ACCELERATION: f32 = 0.098;

/// Acceleration added per tick while in the air.
pub const AIR_ACCELERATION: f32 = 0.02;

/// Friction multiplier of the block underfoot: air has 0.6 slipperiness, and
/// Bedrock multiplies that by 0.91, giving 0.546.
pub const SLIPPERINESS: f32 = 0.6;
pub const GROUND_FRICTION: f32 = SLIPPERINESS * 0.91;

/// Horizontal drag while airborne.
pub const AIR_DRAG: f32 = 0.91;

/// Extra horizontal velocity added along the look direction when jumping while
/// sprinting.
pub const SPRINT_BOOST: f32 = 0.2;

/// Sprinting scales acceleration by this much, which turns the 4.317 block/s
/// walk into the ~5.612 block/s sprint.
pub const SPRINT_MULTIPLIER: f32 = 1.3;

/// Terminal walking speed in blocks per tick: `accel / (1 - friction)`.
pub const WALK_SPEED: f32 = GROUND_ACCELERATION / (1.0 - GROUND_FRICTION);

/// Player hitbox width, in blocks.
pub const PLAYER_WIDTH: f32 = 0.6;

/// Player hitbox height, in blocks.
pub const PLAYER_HEIGHT: f32 = 1.8;

/// Ground speed while sneaking, as a fraction of walking (Bedrock: 0.3).
pub const SNEAK_MULTIPLIER: f32 = 0.3;

/// How far a sneaking player probes below the feet for an edge, in blocks.
const EDGE_PROBE: f32 = 0.6;

/// Step by which a sneaking move is shortened until it keeps ground below.
const EDGE_STEP: f32 = 0.05;

/// Hitbox height while sneaking.
pub const SNEAKING_HEIGHT: f32 = 1.65;

/// Tallest obstacle the player climbs without jumping: 9/16 of a block, i.e.
/// the height of a slab.
pub const STEP_HEIGHT: f32 = 0.5625;

/// Slack used when a box edge lies exactly on a block boundary, so a box that
/// was snapped flush against a face does not register as overlapping it.
const EPSILON: f32 = 1e-4;

/// Longest single step of a vertical move.
///
/// Well under one block, so a fast fall cannot skip a floor between ticks.
const MAX_SUBSTEP: f32 = 0.5;

/// Solid blocks per subchunk, one bit each.
const SUBCHUNK_WORDS: usize = BLOCKS_PER_SUBCHUNK / 64;

/// Whether a block id blocks movement.
///
/// Air does not, water does not (the player sinks, which is the Bedrock
/// behaviour for a swimming-less build), and everything else does. Unidentified
/// blocks count as solid: they exist in the world, and walking through them
/// would look far worse than bumping into them.
#[must_use]
pub fn is_solid_block(id: u16) -> bool {
    id != AIR_BLOCK_ID && id != WATER_BLOCK_ID
}

/// Which blocks are solid, as one bit per block in 16x16x16 subchunks.
///
/// Storing a bit rather than the block id keeps the whole world's collision data
/// around a sixteenth of the size of the block grids, and it is all collision
/// needs. Subchunks that contain no solid block are not stored at all, so a
/// sparse world costs only what its solid geometry costs.
#[derive(Debug, Default, Clone)]
pub struct Collision {
    /// None for static tools; streaming collision treats unknown terrain as a barrier.
    loaded_columns: Option<HashSet<(i32, i32)>>,
    /// Keyed by `(chunk x, subchunk y, chunk z)`, each holding 4096 bits in
    /// Bedrock's XZY order (`index = x * 256 + z * 16 + y`).
    subchunks: HashMap<(i32, i32, i32), Box<[u64; SUBCHUNK_WORDS]>>,
}

impl Collision {
    /// Starts a collision map in which no terrain has arrived yet.
    #[must_use]
    pub fn streaming() -> Self {
        Self {
            loaded_columns: Some(HashSet::new()),
            ..Self::default()
        }
    }

    /// Atomically replaces a column's collision bits, including empty columns.
    /// Workers build these bits off-thread; the event loop only moves ownership.
    pub fn insert_column(&mut self, column: (i32, i32), mut collision: Self) {
        self.remove_column(column);
        self.subchunks.extend(collision.subchunks.drain());
        if let Some(loaded) = &mut self.loaded_columns {
            loaded.insert(column);
        }
    }

    /// Removes one column, releasing its bitsets and its loaded marker.
    pub fn remove_column(&mut self, column: (i32, i32)) {
        self.subchunks.retain(|&(x, _, z), _| (x, z) != column);
        if let Some(loaded) = &mut self.loaded_columns {
            loaded.remove(&column);
        }
    }

    /// Whether physics may use this column. Static tool/test maps are complete.
    #[must_use]
    pub fn column_loaded(&self, column: (i32, i32)) -> bool {
        self.loaded_columns
            .as_ref()
            .is_none_or(|loaded| loaded.contains(&column))
    }

    /// Requires all columns under the body's footprint, not just its centre,
    /// preventing a body straddling the streaming frontier from falling through.
    fn footprint_loaded(&self, feet: Vec3) -> bool {
        let half = PLAYER_WIDTH * 0.5;
        [feet.x - half, feet.x + half].into_iter().all(|x| {
            [feet.z - half, feet.z + half].into_iter().all(|z| {
                self.column_loaded((
                    (x.floor() as i32).div_euclid(16),
                    (z.floor() as i32).div_euclid(16),
                ))
            })
        })
    }

    /// Builds the collision grid from every subchunk of `world`.
    ///
    /// Only the first storage layer of each subchunk is read: that is the layer
    /// the mesher draws as opaque geometry, and the only one a walking player
    /// can stand on.
    #[must_use]
    pub fn from_world(world: &SpadyWorld) -> Self {
        let started = Instant::now();
        let mut collision = Self::default();
        let mut solid_blocks = 0_usize;

        for chunk in &world.chunks {
            let Some(layer) = chunk.layers.first() else {
                continue;
            };
            if layer.block_grid.len() != BLOCKS_PER_SUBCHUNK {
                continue;
            }
            let mut words = [0_u64; SUBCHUNK_WORDS];
            let mut any_solid = false;
            for (index, &id) in layer.block_grid.iter().enumerate() {
                if !is_solid_block(id) {
                    continue;
                }
                words[index / 64] |= 1 << (index % 64);
                any_solid = true;
                solid_blocks += 1;
            }
            if any_solid {
                collision
                    .subchunks
                    .insert((chunk.x, i32::from(chunk.index), chunk.z), Box::new(words));
            }
        }

        log::debug!(
            "Collision grid: {} subchunks, {} solid blocks in {} ms",
            collision.subchunks.len(),
            solid_blocks,
            started.elapsed().as_millis()
        );
        collision
    }

    /// Marks one block as solid.
    ///
    /// Used by tests, and by anything that needs to add a block without a full
    /// world behind it. Subchunks are created on demand.
    pub fn insert_solid(&mut self, x: i32, y: i32, z: i32) {
        let key = (
            x.div_euclid(BLOCK_EXTENT as i32),
            y.div_euclid(BLOCK_EXTENT as i32),
            z.div_euclid(BLOCK_EXTENT as i32),
        );
        let words = self
            .subchunks
            .entry(key)
            .or_insert_with(|| Box::new([0; SUBCHUNK_WORDS]));
        let index = local_index(x, y, z);
        words[index / 64] |= 1 << (index % 64);
    }

    /// Whether the block at `(x, y, z)` blocks movement.
    ///
    /// Unknown streaming columns are solid barriers. Known empty columns and
    /// missing subchunks within a loaded column are air. Static maps are complete.
    #[must_use]
    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        if !self.column_loaded((x.div_euclid(16), z.div_euclid(16))) {
            return true;
        }
        let key = (
            x.div_euclid(BLOCK_EXTENT as i32),
            y.div_euclid(BLOCK_EXTENT as i32),
            z.div_euclid(BLOCK_EXTENT as i32),
        );
        let Some(words) = self.subchunks.get(&key) else {
            return false;
        };
        let index = local_index(x, y, z);
        words[index / 64] & (1 << (index % 64)) != 0
    }

    /// Number of subchunks that contain at least one solid block.
    #[must_use]
    pub fn subchunk_count(&self) -> usize {
        self.subchunks.len()
    }

    /// Average position of every solid block.
    ///
    /// The centre of the world's bounding box is a poor guide to where a build
    /// actually is: a handful of stray blocks at one edge move the box but not
    /// the mass. This is the centre of mass instead.
    #[must_use]
    pub fn solid_center(&self) -> Option<Vec3> {
        let mut sum = Vec3::ZERO;
        let mut count = 0_u64;
        self.for_each_solid(|position| {
            sum += position;
            count += 1;
        });
        (count > 0).then(|| sum / count as f32)
    }

    /// The block nearest `target` that the player can stand on.
    ///
    /// A standing spot needs the block itself solid and the two blocks above it
    /// clear, so a 1.8-block hitbox fits without being pushed out of the wall it
    /// spawned in. Returns the block's coordinates, or `None` for an empty
    /// world.
    #[must_use]
    pub fn standing_spot_near(&self, target: Vec3) -> Option<Vec3> {
        let mut best: Option<(f32, Vec3)> = None;
        self.for_each_solid(|position| {
            // Two blocks of clearance: 1.8 rounds up to two full blocks.
            let (x, y, z) = (position.x as i32, position.y as i32, position.z as i32);
            if self.is_solid(x, y + 1, z) || self.is_solid(x, y + 2, z) {
                return;
            }
            let distance = position.distance_squared(target);
            if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                best = Some((distance, position));
            }
        });
        best.map(|(_, position)| position)
    }

    /// Calls `visit` with the position of every solid block.
    fn for_each_solid(&self, mut visit: impl FnMut(Vec3)) {
        for (&(chunk_x, chunk_y, chunk_z), words) in &self.subchunks {
            for (word_index, &word) in words.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let index = word_index * 64 + bit;
                    visit(Vec3::new(
                        (chunk_x * BLOCK_EXTENT as i32 + (index / 256) as i32) as f32,
                        (chunk_y * BLOCK_EXTENT as i32 + (index % 16) as i32) as f32,
                        (chunk_z * BLOCK_EXTENT as i32 + (index % 256 / 16) as i32) as f32,
                    ));
                }
            }
        }
    }
}

/// Position of a block within its subchunk, in Bedrock's XZY order.
fn local_index(x: i32, y: i32, z: i32) -> usize {
    let extent = BLOCK_EXTENT as i32;
    let local_x = x.rem_euclid(extent) as usize;
    let local_y = y.rem_euclid(extent) as usize;
    let local_z = z.rem_euclid(extent) as usize;
    local_x * BLOCK_EXTENT * BLOCK_EXTENT + local_z * BLOCK_EXTENT + local_y
}

/// The simulated body: where its feet are and how fast it is moving.
///
/// This is separate from [`Player`], which is the camera. The body is a box
/// standing on the ground; the camera looks out from [`EYE_HEIGHT`] above its
/// feet, which is why gravity keeps the world steady on screen instead of
/// dragging the view down with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// Centre of the box's footprint, at the level of its feet.
    pub feet: Vec3,
    /// Velocity in blocks per tick.
    pub velocity: Vec3,
    /// Whether the last tick ended standing on a solid block.
    pub on_ground: bool,
    /// Whether the box is shortened to [`SNEAKING_HEIGHT`].
    pub sneaking: bool,
}

impl Body {
    /// A body standing still with its feet at `feet`.
    #[must_use]
    pub fn new(feet: Vec3) -> Self {
        Self {
            feet,
            velocity: Vec3::ZERO,
            on_ground: false,
            sneaking: false,
        }
    }

    /// Height of the hitbox: [`SNEAKING_HEIGHT`] or [`PLAYER_HEIGHT`].
    #[must_use]
    pub fn height(&self) -> f32 {
        if self.sneaking {
            SNEAKING_HEIGHT
        } else {
            PLAYER_HEIGHT
        }
    }

    /// Where the camera sits: [`EYE_HEIGHT`] above the feet.
    #[must_use]
    pub fn eye_position(&self) -> Vec3 {
        self.feet + Vec3::Y * EYE_HEIGHT
    }

    /// Horizontal speed in blocks per second.
    #[must_use]
    pub fn speed(&self) -> f32 {
        Vec2::new(self.velocity.x, self.velocity.z).length() / TICK_SECONDS
    }

    /// Runs one 50 ms tick of Bedrock movement.
    ///
    /// `input` is `(strafe, forward)` in -1..=1, with `forward` pointing along
    /// the camera's heading; its length is clamped to one so a diagonal is no
    /// faster than a cardinal direction. `jump` is a fresh press rather than the
    /// key's held state, so holding jump does not bounce the player.
    pub fn tick(
        &mut self,
        camera: &Player,
        input: Vec2,
        jump: bool,
        sprinting: bool,
        collision: &Collision,
    ) {
        if !collision.footprint_loaded(self.feet) {
            self.velocity = Vec3::ZERO;
            return;
        }
        let input = if input.length() > 1.0 {
            input.normalize()
        } else {
            input
        };
        let heading = camera.forward();
        let right = camera.right();
        let direction = heading * input.y + right * input.x;

        // 1. Jump, which also carries the sprint boost along the look direction.
        if jump && self.on_ground {
            self.velocity.y = JUMP_VELOCITY;
            self.on_ground = false;
            if sprinting {
                self.velocity.x += heading.x * SPRINT_BOOST;
                self.velocity.z += heading.z * SPRINT_BOOST;
            }
        }

        // 2. Friction (or air drag), 3. then acceleration. Friction first is what
        // reproduces Bedrock's 4.317 block/s walk; the other order would settle
        // at 2.36.
        if self.on_ground {
            self.velocity.x *= GROUND_FRICTION;
            self.velocity.z *= GROUND_FRICTION;
            let acceleration = GROUND_ACCELERATION
                * if self.sneaking {
                    SNEAK_MULTIPLIER
                } else if sprinting {
                    SPRINT_MULTIPLIER
                } else {
                    1.0
                };
            self.velocity.x += direction.x * acceleration;
            self.velocity.z += direction.z * acceleration;
        } else {
            self.velocity.x *= AIR_DRAG;
            self.velocity.z *= AIR_DRAG;
            self.velocity.x += direction.x * AIR_ACCELERATION;
            self.velocity.z += direction.z * AIR_ACCELERATION;
        }

        // 4. Move, resolving one axis at a time: Y first so landing is settled
        // before the horizontal move decides whether a step-up is possible.
        self.move_vertical(collision);
        self.move_horizontal(collision);

        // 5. Gravity and vertical drag, ready for the next tick.
        self.velocity.y = (self.velocity.y - GRAVITY) * VERTICAL_DRAG;
    }

    /// Moves along Y in short steps, snapping to block boundaries on impact.
    ///
    /// The loop exists because a fall can exceed the hitbox height in one tick;
    /// a single jump straight to the target would then pass through the floor.
    fn move_vertical(&mut self, collision: &Collision) {
        let mut remaining = self.velocity.y;
        while remaining.abs() > EPSILON {
            let step = remaining.clamp(-MAX_SUBSTEP, MAX_SUBSTEP);
            let target = self.feet + Vec3::Y * step;
            if !self.collides_at(target, collision) {
                self.feet = target;
                remaining -= step;
                self.on_ground = false;
                continue;
            }

            if step < 0.0 {
                // Landed: the block under the feet tops out at the next integer.
                self.feet.y = target.y.floor() + 1.0;
                self.on_ground = true;
            } else {
                // Bumped a ceiling: the head rests against that block's
                // underside.
                self.feet.y = (target.y + self.height()).floor() - self.height();
            }
            self.velocity.y = 0.0;
            return;
        }
    }

    /// Moves along X and then Z, with a step-up attempt when either is blocked.
    fn move_horizontal(&mut self, collision: &Collision) {
        if self.sneaking && self.on_ground {
            self.hold_edges(collision);
        }
        let delta = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        if delta == Vec3::ZERO {
            return;
        }

        let blocked_x = self.move_axis(delta.x, Vec3::X, collision);
        let blocked_z = self.move_axis(delta.z, Vec3::Z, collision);

        // The player may climb a slab-sized ledge instead of being stopped by it.
        if blocked_x || blocked_z {
            self.try_step(delta, collision);
        }
    }

    /// Sneaking never walks off a ledge: shorten each axis of the move until
    /// the box, dropped [`EDGE_PROBE`], would still stand on something.
    fn hold_edges(&mut self, collision: &Collision) {
        let supported = |body: &Self, x: f32, z: f32| {
            body.collides_at(body.feet + Vec3::new(x, -EDGE_PROBE, z), collision)
        };
        if !supported(self, 0.0, 0.0) {
            return;
        }
        let shorten = |v: f32| {
            if v.abs() <= EDGE_STEP {
                0.0
            } else {
                v - EDGE_STEP * v.signum()
            }
        };
        let (mut x, mut z) = (self.velocity.x, self.velocity.z);
        while x != 0.0 && !supported(self, x, 0.0) {
            x = shorten(x);
        }
        while z != 0.0 && !supported(self, 0.0, z) {
            z = shorten(z);
        }
        while x != 0.0 && z != 0.0 && !supported(self, x, z) {
            x = shorten(x);
            z = shorten(z);
        }
        self.velocity.x = x;
        self.velocity.z = z;
    }

    /// Moves along one horizontal axis, returning whether it was blocked.
    fn move_axis(&mut self, delta: f32, axis: Vec3, collision: &Collision) -> bool {
        if delta == 0.0 {
            return false;
        }
        let target = self.feet + axis * delta;
        if !self.collides_at(target, collision) {
            self.feet = target;
            return false;
        }

        // Snap flush against the face and drop the velocity on this axis.
        let half = PLAYER_WIDTH * 0.5;
        if axis == Vec3::X {
            self.feet.x = if delta > 0.0 {
                (target.x + half).floor() - half
            } else {
                (target.x - half).floor() + 1.0 + half
            };
            self.velocity.x = 0.0;
        } else {
            self.feet.z = if delta > 0.0 {
                (target.z + half).floor() - half
            } else {
                (target.z - half).floor() + 1.0 + half
            };
            self.velocity.z = 0.0;
        }
        true
    }

    /// Climbs up to [`STEP_HEIGHT`] and retries the blocked horizontal move.
    ///
    /// Only full blocks are solid in this build, so a one-block step still needs
    /// a jump; this exists for the slab- and stair-height obstacles that arrive
    /// with per-block shapes.
    fn try_step(&mut self, delta: Vec3, collision: &Collision) {
        let raised = self.feet + Vec3::Y * STEP_HEIGHT;
        if self.collides_at(raised, collision) {
            return;
        }
        let target = raised + Vec3::new(delta.x, 0.0, delta.z);
        if self.collides_at(target, collision) {
            return;
        }
        self.feet = target;
    }

    /// Whether the box with its feet at `feet` overlaps any solid block.
    #[must_use]
    pub fn collides_at(&self, feet: Vec3, collision: &Collision) -> bool {
        let half = PLAYER_WIDTH * 0.5;
        let min = feet - Vec3::new(half, 0.0, half);
        let max = feet + Vec3::new(half, self.height(), half);

        let x0 = (min.x + EPSILON).floor() as i32;
        let x1 = (max.x - EPSILON).floor() as i32;
        let y0 = (min.y + EPSILON).floor() as i32;
        let y1 = (max.y - EPSILON).floor() as i32;
        let z0 = (min.z + EPSILON).floor() as i32;
        let z1 = (max.z - EPSILON).floor() as i32;

        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    if collision.is_solid(x, y, z) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stone floor whose top surface is `y = 64`.
    ///
    /// Large enough that a couple of hundred ticks of walking stay on it: the
    /// speed tests need ground under the player for the whole run.
    fn floor() -> Collision {
        let mut collision = Collision::default();
        for x in -64..=64 {
            for z in -64..=64 {
                collision.insert_solid(x, 63, z);
            }
        }
        collision
    }

    /// A body standing on that floor.
    fn standing() -> Body {
        Body::new(Vec3::new(0.5, 64.0, 0.5))
    }

    fn ticks(body: &mut Body, camera: &Player, input: Vec2, count: usize, collision: &Collision) {
        for _ in 0..count {
            body.tick(camera, input, false, false, collision);
        }
    }

    #[test]
    fn sneaking_walks_at_three_tenths_of_walking_speed() {
        let collision = floor();
        let camera = Player::new(Vec3::ZERO);
        let mut walker = standing();
        let mut sneaker = standing();
        sneaker.sneaking = true;
        ticks(&mut walker, &camera, Vec2::Y, 60, &collision);
        ticks(&mut sneaker, &camera, Vec2::Y, 60, &collision);
        let ratio = sneaker.speed() / walker.speed();
        assert!((ratio - SNEAK_MULTIPLIER).abs() < 0.01, "{ratio}");
    }

    #[test]
    fn sneaking_stops_at_a_ledge_and_walking_falls_off() {
        // A 4x4 platform at y = 63, with the void beyond x = 4.
        let mut collision = Collision::default();
        for x in 0..4 {
            for z in 0..4 {
                collision.insert_solid(x, 63, z);
            }
        }
        let east = Player {
            position: Vec3::ZERO,
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
        };
        let mut sneaker = Body::new(Vec3::new(2.0, 64.0, 2.0));
        sneaker.sneaking = true;
        ticks(&mut sneaker, &east, Vec2::Y, 200, &collision);
        assert!(sneaker.on_ground, "{sneaker:?}");
        assert_eq!(sneaker.feet.y, 64.0);
        // The box may hang over the edge, but its footprint keeps ground.
        assert!(sneaker.feet.x > 3.9 && sneaker.feet.x < 4.0 + PLAYER_WIDTH * 0.5);
        let mut walker = Body::new(Vec3::new(2.0, 64.0, 2.0));
        ticks(&mut walker, &east, Vec2::Y, 200, &collision);
        assert!(walker.feet.y < 64.0, "walking off the edge falls");
    }

    #[test]
    fn collision_columns_can_be_inserted_replaced_and_removed() {
        let mut collision = Collision::streaming();
        let mut column = Collision::default();
        column.insert_solid(-1, 63, 0);
        assert!(!collision.column_loaded((-1, 0)));
        collision.insert_column((-1, 0), column);
        assert!(collision.column_loaded((-1, 0)));
        assert!(collision.is_solid(-1, 63, 0));
        collision.insert_column((-1, 0), Collision::default());
        assert!(!collision.is_solid(-1, 63, 0));
        collision.remove_column((-1, 0));
        assert!(!collision.column_loaded((-1, 0)));
        assert_eq!(collision.subchunk_count(), 0);
        // Unknown space is a barrier; known empty space is genuinely air.
        assert!(collision.is_solid(-1, 63, 0));
    }

    #[test]
    fn physics_freezes_until_the_entire_footprint_is_loaded() {
        let mut collision = Collision::streaming();
        let mut body = Body::new(Vec3::new(15.9, 80.0, 8.0));
        let player = Player::new(body.eye_position());
        let original = body.feet;
        body.velocity = Vec3::new(1.0, -2.0, 0.0);
        for _ in 0..10 {
            body.tick(&player, Vec2::Y, true, true, &collision);
        }
        assert_eq!(body.feet, original);
        assert_eq!(body.velocity, Vec3::ZERO);
        collision.insert_column((0, 0), Collision::default());
        body.tick(&player, Vec2::Y, false, false, &collision);
        assert_eq!(
            body.feet, original,
            "the adjacent footprint column is still missing"
        );
        collision.insert_column((1, 0), Collision::default());
        for _ in 0..4 {
            body.tick(&player, Vec2::ZERO, false, false, &collision);
        }
        assert!(body.feet.y < original.y, "known air resumes gravity");
    }

    #[test]
    fn the_player_cannot_walk_into_an_unloaded_column() {
        let mut collision = Collision::streaming();
        let mut floor = Collision::default();
        for x in 0..16 {
            for z in 0..16 {
                floor.insert_solid(x, 63, z);
            }
        }
        collision.insert_column((0, 0), floor);
        let mut body = Body::new(Vec3::new(15.0, 64.0, 8.0));
        let player = Player::new(body.eye_position());
        for _ in 0..100 {
            body.tick(&player, Vec2::X, false, true, &collision);
        }
        assert!(body.feet.x <= 16.0 - PLAYER_WIDTH * 0.5 + EPSILON);
        assert_eq!(body.feet.y, 64.0);
    }

    #[test]
    fn walking_settles_at_the_bedrock_walk_speed() {
        let collision = floor();
        let camera = Player::new(Vec3::new(0.5, 65.62, 0.5));
        let mut body = standing();
        ticks(&mut body, &camera, Vec2::new(0.0, 1.0), 200, &collision);
        // 0.21585 blocks per tick, i.e. the familiar 4.317 blocks per second.
        assert!(
            (body.speed() - 4.317).abs() < 0.02,
            "walked at {} blocks/s",
            body.speed()
        );
    }

    #[test]
    fn sprinting_settles_at_the_bedrock_sprint_speed() {
        let collision = floor();
        let camera = Player::new(Vec3::new(0.5, 65.62, 0.5));
        let mut body = standing();
        for _ in 0..200 {
            body.tick(&camera, Vec2::new(0.0, 1.0), false, true, &collision);
        }
        assert!(
            (body.speed() - 5.612).abs() < 0.03,
            "sprinted at {} blocks/s",
            body.speed()
        );
    }

    #[test]
    fn a_jump_peaks_at_about_one_and_a_quarter_blocks() {
        let collision = floor();
        let camera = Player::new(Vec3::new(0.5, 65.62, 0.5));
        let mut body = standing();
        // Settle onto the floor first so the jump starts grounded.
        ticks(&mut body, &camera, Vec2::ZERO, 5, &collision);
        let ground = body.feet.y;

        body.tick(&camera, Vec2::ZERO, true, false, &collision);
        let mut peak = body.feet.y;
        for _ in 0..40 {
            body.tick(&camera, Vec2::ZERO, false, false, &collision);
            peak = peak.max(body.feet.y);
        }
        let height = peak - ground;
        assert!((height - 1.249).abs() < 0.02, "jumped {height} blocks high");
        // And it comes back down to exactly the same spot.
        assert!((body.feet.y - ground).abs() < 1e-4, "{:?}", body.feet);
        assert!(body.on_ground);
    }

    #[test]
    fn falling_lands_flush_on_the_block_top() {
        let collision = floor();
        let camera = Player::new(Vec3::new(0.5, 80.0, 0.5));
        let mut body = Body::new(Vec3::new(0.5, 80.0, 0.5));
        for _ in 0..200 {
            assert!(!collision.is_solid(0, 63, 0) || body.feet.y >= 64.0);
            body.tick(&camera, Vec2::ZERO, false, false, &collision);
        }
        assert_eq!(body.feet.y, 64.0, "{:?}", body.feet);
        assert!(body.on_ground);
        // Gravity is applied at the end of a tick, so standing still leaves the
        // next tick's downward velocity ready rather than zero.
        assert!(body.velocity.y < 0.0 && body.velocity.y.abs() < GRAVITY);
    }

    #[test]
    fn a_wall_stops_the_player_at_the_block_face() {
        let mut collision = floor();
        for y in 64..=66 {
            for z in -2..=2 {
                collision.insert_solid(2, y, z);
            }
        }
        let camera = Player::new(Vec3::new(0.5, 65.62, 0.5));
        let mut body = standing();
        ticks(&mut body, &camera, Vec2::new(1.0, 0.0), 100, &collision);
        // Right of yaw 0 is +X, and the block at x = 2 starts there.
        assert!(
            (body.feet.x - (2.0 - PLAYER_WIDTH * 0.5)).abs() < 1e-3,
            "stopped at {}",
            body.feet.x
        );
        assert_eq!(body.velocity.x, 0.0);
    }

    #[test]
    fn a_diagonal_is_no_faster_than_a_cardinal_direction() {
        let collision = floor();
        let camera = Player::new(Vec3::new(0.5, 65.62, 0.5));

        let mut straight = standing();
        ticks(&mut straight, &camera, Vec2::new(0.0, 1.0), 100, &collision);

        let mut diagonal = standing();
        ticks(&mut diagonal, &camera, Vec2::new(1.0, 1.0), 100, &collision);

        assert!(
            (straight.speed() - diagonal.speed()).abs() < 1e-3,
            "{} vs {}",
            straight.speed(),
            diagonal.speed()
        );
    }

    #[test]
    fn water_does_not_hold_the_player_up() {
        assert!(!is_solid_block(WATER_BLOCK_ID));
        assert!(!is_solid_block(AIR_BLOCK_ID));
        assert!(is_solid_block(1));
        // Blocks with no name in the table are still real blocks.
        assert!(is_solid_block(spady_world::UNMAPPED_BLOCK_ID));
    }

    #[test]
    fn every_block_in_a_subchunk_bits_round_trips() {
        let mut collision = Collision::default();
        let corners = [
            (0, 0, 0),
            (15, 0, 0),
            (0, 15, 0),
            (0, 0, 15),
            (15, 15, 15),
            (-1, -1, -1),
            (-16, 32, 16),
        ];
        for &corner in &corners {
            collision.insert_solid(corner.0, corner.1, corner.2);
        }
        for &corner in &corners {
            let (x, y, z) = corner;
            assert!(collision.is_solid(x, y, z), "{corner:?}");
            assert!(!collision.is_solid(x + 1, y, z), "{corner:?}");
            assert!(!collision.is_solid(x, y + 1, z), "{corner:?}");
            assert!(!collision.is_solid(x, y, z + 1), "{corner:?}");
        }
    }

    #[test]
    fn a_standing_spot_needs_room_above_it() {
        let mut collision = Collision::default();
        collision.insert_solid(10, 20, 10);
        // A buried block has no room above it, so it cannot be stood on.
        collision.insert_solid(11, 20, 10);
        collision.insert_solid(11, 21, 10);
        assert_eq!(
            collision.standing_spot_near(Vec3::new(10.0, 20.0, 10.0)),
            Some(Vec3::new(10.0, 20.0, 10.0))
        );
        assert_eq!(Collision::default().standing_spot_near(Vec3::ZERO), None);
    }

    #[test]
    fn the_solid_centre_is_the_middle_of_the_mass_not_the_box() {
        let mut collision = Collision::default();
        for x in 0..4 {
            for z in 0..4 {
                collision.insert_solid(x, 0, z);
            }
        }
        // One stray block far away must not drag the centre of mass out to it.
        collision.insert_solid(1000, 0, 0);
        let centre = collision.solid_center().expect("blocks were inserted");
        assert!(centre.x < 100.0, "{centre:?}");
        assert!(centre.z < 2.0, "{centre:?}");
    }

    #[test]
    fn a_body_standing_on_blocks_is_not_colliding() {
        let collision = floor();
        let body = Body::new(Vec3::new(0.5, 64.0, 0.5));
        assert!(!body.collides_at(body.feet, &collision));
        // Half a block lower intersects the floor.
        assert!(body.collides_at(body.feet - Vec3::Y * 0.5, &collision));
    }
}
