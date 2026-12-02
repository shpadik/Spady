//! Android's system clipboard, with a deliberately visible log fallback.
//! Every result is logged one line at a time to avoid logcat's record limit.
pub(crate) fn log_report(report: &str) {
    log::info!("SPADY_BENCHMARK_BEGIN");
    for line in report.lines() {
        log::info!("{line}");
    }
    log::info!("SPADY_BENCHMARK_END");
}

#[cfg(not(target_os = "android"))]
pub(crate) fn copy(_report: &str) -> Result<(), String> {
    Err("Clipboard unavailable; full text in stderr/log".into())
}

#[cfg(target_os = "android")]
pub(crate) fn copy(
    app: &winit::platform::android::activity::AndroidApp,
    report: &str,
) -> Result<(), String> {
    use jni::objects::JObject;
    use jni::{jni_sig, jni_str, JValue, JavaVM};
    // Both handles belong to the live Android activity. Local JNI objects
    // never escape this frame; no clipboard or storage permission is required.
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) };
    vm.attach_current_thread(|env| -> jni::errors::Result<()> {
        let activity =
            unsafe { JObject::from_raw(env, app.activity_as_ptr() as jni::sys::jobject) };
        let service = env.new_string("clipboard")?;
        let manager = env
            .call_method(
                &activity,
                jni_str!("getSystemService"),
                jni_sig!("(Ljava/lang/String;)Ljava/lang/Object;"),
                &[JValue::Object(&service)],
            )?
            .l()?;
        let label = env.new_string("Spady benchmark")?;
        let value = env.new_string(report)?;
        let clip = env
            .call_static_method(
                jni_str!("android/content/ClipData"),
                jni_str!("newPlainText"),
                jni_sig!(
                    "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Landroid/content/ClipData;"
                ),
                &[JValue::Object(&label), JValue::Object(&value)],
            )?
            .l()?;
        env.call_method(
            &manager,
            jni_str!("setPrimaryClip"),
            jni_sig!("(Landroid/content/ClipData;)V"),
            &[JValue::Object(&clip)],
        )?;
        Ok(())
    })
    .map_err(|error| format!("Clipboard unavailable; see logcat: {error}"))
}

#[cfg(not(target_os = "android"))]
pub(crate) fn device() -> String {
    format!(
        "{}-{} (model unavailable)",
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

/// Android's public severity snapshot (API 29+), no permissions/listeners.
/// Not a temperature, GPU clock, or proof that thermal throttling occurred.
#[cfg(target_os = "android")]
pub(crate) fn thermal_status(app: &winit::platform::android::activity::AndroidApp) -> String {
    use jni::objects::JObject;
    use jni::{jni_sig, jni_str, JValue, JavaVM};
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) };
    vm.attach_current_thread(|env| -> jni::errors::Result<String> {
        let result = (|| -> jni::errors::Result<String> {
            let sdk = env
                .get_static_field(
                    jni_str!("android/os/Build$VERSION"),
                    jni_str!("SDK_INT"),
                    jni_sig!("I"),
                )?
                .i()?;
            if sdk < 29 {
                return Ok("unsupported_api_below_29".into());
            }
            let activity =
                unsafe { JObject::from_raw(env, app.activity_as_ptr() as jni::sys::jobject) };
            let name = env.new_string("power")?;
            let power = env
                .call_method(
                    &activity,
                    jni_str!("getSystemService"),
                    jni_sig!("(Ljava/lang/String;)Ljava/lang/Object;"),
                    &[JValue::Object(&name)],
                )?
                .l()?;
            let severity = env
                .call_method(
                    &power,
                    jni_str!("getCurrentThermalStatus"),
                    jni_sig!("()I"),
                    &[],
                )?
                .i()?;
            Ok(severity.to_string())
        })();
        if result.is_err() {
            let _ = env.exception_clear();
        }
        result
    })
    .unwrap_or_else(|_| "unavailable".into())
}

#[cfg(target_os = "android")]
pub(crate) fn device(app: &winit::platform::android::activity::AndroidApp) -> String {
    use jni::{jni_sig, jni_str, JavaVM};
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) };
    vm.attach_current_thread(|env| -> jni::errors::Result<String> {
        let manufacturer = env
            .get_static_field(
                jni_str!("android/os/Build"),
                jni_str!("MANUFACTURER"),
                jni_sig!("Ljava/lang/String;"),
            )?
            .l()?;
        let model = env
            .get_static_field(
                jni_str!("android/os/Build"),
                jni_str!("MODEL"),
                jni_sig!("Ljava/lang/String;"),
            )?
            .l()?;
        let manufacturer = jni::objects::JString::cast_local(env, manufacturer)?;
        let model = jni::objects::JString::cast_local(env, model)?;
        let manufacturer = manufacturer.mutf8_chars(env)?.to_string();
        let model = model.mutf8_chars(env)?.to_string();
        Ok(format!("Android {manufacturer} {model}"))
    })
    .unwrap_or_else(|error| {
        log::warn!("Android model unavailable: {error}");
        "Android (model unavailable)".into()
    })
}
