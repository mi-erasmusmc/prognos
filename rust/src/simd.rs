//! Runtime CPU SIMD tier detection and high-core worker-budget helpers.
//!
//! Dispatches across AVX-512 (`avx512f + avx512dq + avx512bw + avx512vl`, compiled on Rust >= 1.89),
//! AVX2 + FMA, and portable scalar/NEON paths inside a single binary wheel. Supports the optional
//! `PROGNOS_SIMD=auto|avx512|avx2|scalar` environment override for A/B benchmarking and diagnostics.

use pyo3::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimdTier {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    Avx512,
}

impl SimdTier {
    #[inline]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => {
                #[cfg(target_arch = "aarch64")]
                {
                    "neon"
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    "scalar"
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => "avx2",
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            Self::Avx512 => "avx512",
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn cpu_has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[inline]
fn cpu_has_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// Detect active SIMD tier, honoring optional `PROGNOS_SIMD=auto|avx512|avx2|scalar`.
#[inline]
pub(crate) fn detect_simd_tier() -> SimdTier {
    let forced = std::env::var("PROGNOS_SIMD").ok();
    match forced.as_deref().map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("scalar") => SimdTier::Scalar,
        #[cfg(target_arch = "x86_64")]
        Some(s) if s.eq_ignore_ascii_case("avx2") => {
            if cpu_has_avx2_fma() {
                SimdTier::Avx2Fma
            } else {
                SimdTier::Scalar
            }
        }
        #[cfg(all(target_arch = "x86_64", has_avx512))]
        Some(s) if s.eq_ignore_ascii_case("avx512") => {
            if cpu_has_avx512() {
                SimdTier::Avx512
            } else if cpu_has_avx2_fma() {
                SimdTier::Avx2Fma
            } else {
                SimdTier::Scalar
            }
        }
        _ => {
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            if cpu_has_avx512() {
                return SimdTier::Avx512;
            }
            #[cfg(target_arch = "x86_64")]
            if cpu_has_avx2_fma() {
                return SimdTier::Avx2Fma;
            }
            SimdTier::Scalar
        }
    }
}

/// Cap parallel worker count for memory-bandwidth-bound kernels so 128t/192t servers
/// avoid excessive bucket/histogram fragmentation while keeping desktop/VM cores saturated.
#[inline]
pub(crate) fn mem_bound_workers(max_workers: usize) -> usize {
    rayon::current_num_threads().min(max_workers).max(1)
}

/// Report the active runtime SIMD tier (`"avx512"`, `"avx2"`, `"neon"`, or `"scalar"`).
#[pyfunction]
pub(crate) fn simd_tier() -> &'static str {
    detect_simd_tier().as_str()
}
