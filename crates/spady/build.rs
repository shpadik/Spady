//! Stamp the code actually built, not a manually maintained version label.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() {
    let mut commit = git(&["rev-parse", "HEAD"])
        .or_else(|| std::env::var("GITHUB_SHA").ok())
        .unwrap_or_else(|| "unknown-source-archive".into());
    if git(&["status", "--porcelain", "--untracked-files=normal"]).is_some_and(|s| !s.is_empty()) {
        commit.push_str("+dirty");
    }
    println!("cargo:rustc-env=SPADY_BUILD_COMMIT={commit}");
    for name in ["PROFILE", "OPT_LEVEL", "TARGET"] {
        println!(
            "cargo:rustc-env=SPADY_BUILD_{name}={}",
            std::env::var(name).unwrap()
        );
    }
    // Cargo normally watches only the package, not the repository's HEAD.
    // Watch the ref too: a new commit must not report a stale build identity.
    for args in [
        vec!["rev-parse", "--git-path", "HEAD"],
        vec!["rev-parse", "--git-path", "index"],
    ] {
        if let Some(path) = git(&args) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git(&["rev-parse", "--git-path", &reference]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    for path in ["src", "Cargo.toml", "build.rs", "../../Cargo.lock"] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");
}
