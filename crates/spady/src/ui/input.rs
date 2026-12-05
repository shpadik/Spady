//! The action layer between devices and the game.
//!
//! Touch controls and keys both turn into [`Action`]s, and the game only reads
//! [`Controls`]: which movement actions are held, whether sneaking is on, and
//! the one-shot actions waiting for the next frame. A keyboard, a mouse, a
//! touch screen (and later a controller or rebinding screen) are just different
//! sources of the same actions.

use winit::keyboard::KeyCode;

/// Something the player asks the game to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Forward,
    Back,
    Left,
    Right,
    Jump,
    /// Held on a keyboard; toggled by the touch sneak button, as on Bedrock.
    Sneak,
    Sprint,
    /// Select hotbar slot `0..9`.
    Hotbar(u8),
    /// Open or close the inventory screen.
    Inventory,
    /// Open or close the pause menu.
    Pause,
    /// Start the FPS test (the desktop shortcut kept from the benchmark PRs).
    Benchmark,
}

/// Bedrock's default keyboard layout.
#[must_use]
pub fn default_key(code: KeyCode) -> Option<Action> {
    Some(match code {
        KeyCode::KeyW => Action::Forward,
        KeyCode::KeyS => Action::Back,
        KeyCode::KeyA => Action::Left,
        KeyCode::KeyD => Action::Right,
        KeyCode::Space => Action::Jump,
        KeyCode::ShiftLeft | KeyCode::ShiftRight => Action::Sneak,
        KeyCode::ControlLeft | KeyCode::ControlRight => Action::Sprint,
        KeyCode::KeyE => Action::Inventory,
        KeyCode::Escape => Action::Pause,
        KeyCode::KeyB => Action::Benchmark,
        KeyCode::Digit1 => Action::Hotbar(0),
        KeyCode::Digit2 => Action::Hotbar(1),
        KeyCode::Digit3 => Action::Hotbar(2),
        KeyCode::Digit4 => Action::Hotbar(3),
        KeyCode::Digit5 => Action::Hotbar(4),
        KeyCode::Digit6 => Action::Hotbar(5),
        KeyCode::Digit7 => Action::Hotbar(6),
        KeyCode::Digit8 => Action::Hotbar(7),
        KeyCode::Digit9 => Action::Hotbar(8),
        _ => return None,
    })
}

/// Which source is holding a movement action. Each source is tracked on its
/// own so lifting a key does not cancel the same direction held on the D-pad.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub keys: bool,
    pub touch: bool,
}

impl Held {
    #[must_use]
    pub fn any(self) -> bool {
        self.keys || self.touch
    }
}

/// Everything the simulation reads from the player's input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Controls {
    pub forward: Held,
    pub back: Held,
    pub left: Held,
    pub right: Held,
    /// The joystick's deflection as `(forward, strafe)`, each -1..=1.
    pub stick: (f32, f32),
    /// Diagonal D-pad buttons: forward and a side at once.
    pub forward_left_touch: bool,
    pub forward_right_touch: bool,
    pub jump: Held,
    pub sprint_key: bool,
    /// Double-tapping forward on the D-pad, or the sprint button, sprints
    /// until the player stops moving.
    pub sprint_touch: bool,
    /// Keyboard sneak is held, touch sneak is a toggle.
    pub sneak_key: bool,
    pub sneak_toggle: bool,
    /// A jump press not yet consumed by a tick, so a tap shorter than a tick
    /// still jumps.
    pub jump_pressed: bool,
}

impl Controls {
    /// Held state of a movement or jump action from one source.
    pub fn set_held(&mut self, action: Action, keys: bool, pressed: bool) {
        let slot = match action {
            Action::Forward => &mut self.forward,
            Action::Back => &mut self.back,
            Action::Left => &mut self.left,
            Action::Right => &mut self.right,
            Action::Jump => &mut self.jump,
            Action::Sneak if keys => {
                self.sneak_key = pressed;
                return;
            }
            Action::Sprint if keys => {
                self.sprint_key = pressed;
                return;
            }
            _ => return,
        };
        let was = slot.any();
        if keys {
            slot.keys = pressed;
        } else {
            slot.touch = pressed;
        }
        if action == Action::Jump && pressed && !was {
            self.jump_pressed = true;
        }
    }

    /// Releases everything a touch source holds, keeping keys and toggles.
    pub fn release_touch_movement(&mut self) {
        for held in [
            &mut self.forward,
            &mut self.back,
            &mut self.left,
            &mut self.right,
        ] {
            held.touch = false;
        }
        self.stick = (0.0, 0.0);
        self.forward_left_touch = false;
        self.forward_right_touch = false;
        self.sprint_touch = false;
    }

    #[must_use]
    pub fn sprinting(&self) -> bool {
        (self.sprint_key || self.sprint_touch) && !self.sneaking()
    }

    /// Movement as `(forward, strafe)`, each -1..=1 before the body clamps the
    /// length.
    #[must_use]
    pub fn movement(&self) -> (f32, f32) {
        let axis = |positive: bool, negative: bool| f32::from(positive) - f32::from(negative);
        let mut forward = axis(self.forward.any(), self.back.any());
        let mut strafe = axis(self.right.any(), self.left.any());
        if self.forward_left_touch || self.forward_right_touch {
            forward = forward.max(1.0);
            strafe += axis(self.forward_right_touch, self.forward_left_touch);
        }
        forward += self.stick.0;
        strafe += self.stick.1;
        (forward.clamp(-1.0, 1.0), strafe.clamp(-1.0, 1.0))
    }

    #[must_use]
    pub fn sneaking(&self) -> bool {
        self.sneak_key || self.sneak_toggle
    }

    /// Whether this tick should try to jump: a fresh press, or the button
    /// still held (Bedrock keeps jumping while jump is held).
    pub fn take_jump(&mut self) -> bool {
        std::mem::take(&mut self.jump_pressed) || self.jump.any()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bedrock_keyboard_defaults_cover_movement_hotbar_and_screens() {
        assert_eq!(default_key(KeyCode::KeyW), Some(Action::Forward));
        assert_eq!(default_key(KeyCode::Space), Some(Action::Jump));
        assert_eq!(default_key(KeyCode::ShiftLeft), Some(Action::Sneak));
        assert_eq!(default_key(KeyCode::ControlLeft), Some(Action::Sprint));
        assert_eq!(default_key(KeyCode::KeyE), Some(Action::Inventory));
        assert_eq!(default_key(KeyCode::Escape), Some(Action::Pause));
        assert_eq!(default_key(KeyCode::Digit1), Some(Action::Hotbar(0)));
        assert_eq!(default_key(KeyCode::Digit9), Some(Action::Hotbar(8)));
        assert_eq!(default_key(KeyCode::KeyQ), None);
    }

    #[test]
    fn keys_and_touch_hold_the_same_direction_independently() {
        let mut controls = Controls::default();
        controls.set_held(Action::Forward, true, true);
        controls.set_held(Action::Forward, false, true);
        controls.set_held(Action::Forward, true, false);
        assert_eq!(controls.movement(), (1.0, 0.0));
        controls.release_touch_movement();
        assert_eq!(controls.movement(), (0.0, 0.0));
    }

    #[test]
    fn diagonal_buttons_move_forward_and_sideways() {
        let mut controls = Controls {
            forward_left_touch: true,
            ..Controls::default()
        };
        assert_eq!(controls.movement(), (1.0, -1.0));
        controls.forward_left_touch = false;
        controls.forward_right_touch = true;
        assert_eq!(controls.movement(), (1.0, 1.0));
    }

    #[test]
    fn a_short_jump_tap_is_kept_for_the_next_tick_and_holding_repeats() {
        let mut controls = Controls::default();
        controls.set_held(Action::Jump, false, true);
        controls.set_held(Action::Jump, false, false);
        assert!(controls.take_jump(), "tap shorter than a tick still jumps");
        assert!(!controls.take_jump());
        controls.set_held(Action::Jump, true, true);
        assert!(controls.take_jump());
        assert!(controls.take_jump(), "held jump keeps jumping");
    }

    #[test]
    fn the_joystick_moves_by_how_far_it_is_pushed() {
        let mut controls = Controls {
            stick: (0.5, -0.25),
            ..Controls::default()
        };
        assert_eq!(controls.movement(), (0.5, -0.25));
        controls.set_held(Action::Forward, true, true);
        assert_eq!(
            controls.movement(),
            (1.0, -0.25),
            "keys and stick add up, clamped"
        );
        controls.release_touch_movement();
        assert_eq!(controls.movement(), (1.0, 0.0));
    }

    #[test]
    fn sneak_is_held_on_keys_and_toggled_on_touch() {
        let mut controls = Controls::default();
        controls.set_held(Action::Sneak, true, true);
        assert!(controls.sneaking());
        controls.set_held(Action::Sneak, true, false);
        assert!(!controls.sneaking());
        controls.sneak_toggle = true;
        controls.release_touch_movement();
        assert!(controls.sneaking(), "lifting a finger keeps the toggle");
    }
}
