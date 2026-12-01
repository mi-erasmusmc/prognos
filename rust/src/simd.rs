//! Runtime CPU SIMD tier detection and high-core worker-budget helpers.
//!
//! Dispatches across AVX-512 (`avx512f + avx512dq + avx512bw + avx512vl`, compiled on Rust >= 1.89),
//! AVX2 + FMA, and portable scalar/NEON paths inside a single binary wheel. Supports the optional
//! `PROGNOS_SIMD=auto|avx512|avx2|scalar` environment override for A/B benchmarking and diagnostics.

use std::sync::atomic::{AtomicU8, Ordering};

use pyo3::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimdTier {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    Avx512,
}

const TIER_UNINIT: u8 = 0;
const TIER_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const TIER_AVX2: u8 = 2;
#[cfg(all(target_arch = "x86_64", has_avx512))]
const TIER_AVX512: u8 = 3;

static CACHED_TIER: AtomicU8 = AtomicU8::new(TIER_UNINIT);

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

    #[inline]
    fn to_u8(self) -> u8 {
        match self {
            Self::Scalar => TIER_SCALAR,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Fma => TIER_AVX2,
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            Self::Avx512 => TIER_AVX512,
        }
    }

    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            TIER_AVX512 => Self::Avx512,
            #[cfg(target_arch = "x86_64")]
            TIER_AVX2 => Self::Avx2Fma,
            _ => Self::Scalar,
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
    cpu_has_avx2_fma()
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// Detect active SIMD tier from CPUID + optional `PROGNOS_SIMD=auto|avx512|avx2|scalar`
/// and refresh the process-wide atomic cache (call once at top-level PyO3 entry points).
#[inline]
pub(crate) fn detect_simd_tier() -> SimdTier {
    let forced = std::env::var("PROGNOS_SIMD").ok();
    let tier = match forced.as_deref().map(str::trim) {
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
                CACHED_TIER.store(TIER_AVX512, Ordering::Relaxed);
                return SimdTier::Avx512;
            }
            #[cfg(target_arch = "x86_64")]
            if cpu_has_avx2_fma() {
                CACHED_TIER.store(TIER_AVX2, Ordering::Relaxed);
                return SimdTier::Avx2Fma;
            }
            SimdTier::Scalar
        }
    };
    CACHED_TIER.store(tier.to_u8(), Ordering::Relaxed);
    tier
}

/// Fast lock-free inner-loop SIMD tier lookup (~0.3 ns relaxed load).
#[inline(always)]
pub(crate) fn active_simd_tier() -> SimdTier {
    let v = CACHED_TIER.load(Ordering::Relaxed);
    if v != TIER_UNINIT {
        SimdTier::from_u8(v)
    } else {
        detect_simd_tier()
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
