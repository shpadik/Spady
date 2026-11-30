//! Android immersive mode: the status and navigation bars are hidden and the
//! window keeps the whole display.
//!
//! Two things are needed and they are complementary:
//!
//! * `SpadyTheme` in `android-res/values*/styles.xml` removes the title bar and
//!   the status bar before the window is created, and (from API 28) lets the
//!   window draw into the display cutout instead of being laid out beside it.
//! * the navigation bar and the transient system bars are only hidden through
//!   the window's `View` flags. winit's Android backend has no API for that and
//!   there is no manifest attribute, so the activity's own `DecorView` is
//!   reached over JNI here.
//!
//! `IMMERSIVE_STICKY` is what makes this stay: a swipe from an edge reveals the
//! bars for a moment and Android hides them again by itself, rather than
//! leaving the game with a navigation bar across the bottom.

use jni::errors::Result;
use jni::objects::JObject;
use jni::{jni_sig, jni_str, JValue, JavaVM};
use winit::platform::android::activity::AndroidApp;

/// `View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY`.
const IMMERSIVE_STICKY: i32 = 0x1000;

/// `View.SYSTEM_UI_FLAG_HIDE_NAVIGATION`.
const HIDE_NAVIGATION: i32 = 0x2;

/// `View.SYSTEM_UI_FLAG_FULLSCREEN`.
const FULLSCREEN: i32 = 0x4;

/// `View.SYSTEM_UI_FLAG_LAYOUT_STABLE`.
const LAYOUT_STABLE: i32 = 0x100;

/// `View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION`.
const LAYOUT_HIDE_NAVIGATION: i32 = 0x200;

/// `View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN`.
const LAYOUT_FULLSCREEN: i32 = 0x400;

/// The `setSystemUiVisibility` bitmask: hide both bars, and lay the content out
/// as if they were not there so nothing is pushed inwards while they hide.
const SYSTEM_UI_FLAGS: i32 = IMMERSIVE_STICKY
    | HIDE_NAVIGATION
    | FULLSCREEN
    | LAYOUT_STABLE
    | LAYOUT_HIDE_NAVIGATION
    | LAYOUT_FULLSCREEN;

/// Hides the system bars on the activity behind `app`.
///
/// A failure is logged and otherwise ignored: the theme has already removed the
/// status bar, so the worst case is a visible navigation bar rather than a game
/// that will not start.
pub(crate) fn hide_system_ui(app: &AndroidApp) {
    // Safety: both pointers belong to the live activity, and this runs on the
    // Java main thread, which the platform has already attached to its VM.
    match unsafe { set_system_ui_flags(app) } {
        Ok(()) => log::info!("immersive mode: system bars hidden"),
        Err(error) => log::warn!("could not enter immersive mode: {error}"),
    }
}

/// Calls `activity.getWindow().getDecorView().setSystemUiVisibility(flags)`.
///
/// # Safety
///
/// Must be called on the Java main thread with a live [`AndroidApp`].
unsafe fn set_system_ui_flags(app: &AndroidApp) -> Result<()> {
    // `setSystemUiVisibility` needs a `View`, which is the decor view every
    // window has; the activity itself is not a `View`.
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) };
    vm.with_local_frame(8, |env| {
        let activity =
            unsafe { JObject::from_raw(env, app.activity_as_ptr() as jni::sys::jobject) };
        let window = env
            .call_method(
                &activity,
                jni_str!("getWindow"),
                jni_sig!("()Landroid/view/Window;"),
                &[],
            )?
            .l()?;
        let decor_view = env
            .call_method(
                &window,
                jni_str!("getDecorView"),
                jni_sig!("()Landroid/view/View;"),
                &[],
            )?
            .l()?;
        env.call_method(
            &decor_view,
            jni_str!("setSystemUiVisibility"),
            jni_sig!("(I)V"),
            &[JValue::Int(SYSTEM_UI_FLAGS)],
        )?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flags_are_the_sticky_immersive_set() {
        // Every flag is a distinct bit, and the combination is the one Android
        // documents for sticky immersive mode.
        assert_eq!(SYSTEM_UI_FLAGS, 0x1706);
        assert_eq!(SYSTEM_UI_FLAGS & IMMERSIVE_STICKY, IMMERSIVE_STICKY);
        assert_eq!(SYSTEM_UI_FLAGS & HIDE_NAVIGATION, HIDE_NAVIGATION);
        assert_eq!(SYSTEM_UI_FLAGS & FULLSCREEN, FULLSCREEN);
        assert_eq!(SYSTEM_UI_FLAGS & LAYOUT_FULLSCREEN, LAYOUT_FULLSCREEN);
        assert_eq!(
            SYSTEM_UI_FLAGS & LAYOUT_HIDE_NAVIGATION,
            LAYOUT_HIDE_NAVIGATION
        );
        assert_eq!(SYSTEM_UI_FLAGS & LAYOUT_STABLE, LAYOUT_STABLE);
    }
}
