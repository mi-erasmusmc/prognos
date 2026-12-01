//! Detect compiler support for stable AVX-512 intrinsics (Rust >= 1.89)
//! while preserving MSRV 1.85 compatibility on older toolchains.

use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_avx512)");
    println!("cargo:rerun-if-env-changed=RUSTC");

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let Ok(out) = Command::new(rustc).arg("--version").output() else {
        return;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    // Format: "rustc 1.93.0 (hash date)" or "rustc 1.89.0-nightly ..."
    if let Some(ver) = text.split_whitespace().nth(1) {
        let mut parts = ver.split('.');
        let major: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let minor: u32 = parts
            .next()
            .and_then(|s| s.split('-').next())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if major > 1 || (major == 1 && minor >= 89) {
            println!("cargo:rustc-cfg=has_avx512");
        }
    }
}
