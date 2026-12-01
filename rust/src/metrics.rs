//! Weighted binary, smoothed-calibration, and survival bootstrap kernels.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::ndarray::{Array2, Array3};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;

use crate::csr::{cow_slice, IntArray, IntSlice};
use crate::pcg64::{CountsBuf, Pcg64};
use crate::simd::{active_simd_tier, detect_simd_tier, SimdTier};

const ACCEPT_STEP: f64 = 3e-3;
const MAX_ITERATIONS: usize = 50;
const MAX_HALVINGS: usize = 40;
const MAX_COEFFICIENT: f64 = 1e6;
const LOESS_SPAN: f64 = 0.75;

// Status / reason codes returned to Python so Python constructs identical messages:
// 0 = OK
// 1 = empty entries (total <= 0)
// 2 = no outcomes
// 3 = all outcomes
// 4 = constant risk (AUC/AUROC)
// 5 = constant risk (slope)
// 6 = expected == 0 (O/E)
// 7 = reference == 0 (brier_scaled)
// 8 = one_class logistic/cloglog intercept/slope impossible
// 9 = extreme risks present (some)
// 10 = extreme risks present (every)
// 11 = intercept fit did not converge
// 12 = slope fit separated
// 13 = slope fit did not converge
// 14 = concordance: same last_risk
// 15 = concordance: no events by horizon
// 16 = concordance: no later entries
// 17 = ibs: no grid
// 18 = ibs: one grid point
// 19 = ibs: unfollowed grid day
// 20 = horizon: nobody followed
// 21 = smooth: < 3 distinct risks
// 22 = smooth: nonfinite fit

type BinaryOut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u8>>);
type SmoothOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    u8,
);

type BinaryBatchOut<'py> = (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

type SurvivalBatchOut<'py> = (Vec<Bound<'py, PyArray2<f64>>>, Bound<'py, PyArray3<f64>>);

type BinarySmoothSpecTuple<'a> = (
    Bound<'a, PyAny>,
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
);

type ConcLevelTuple<'a> = (
    Bound<'a, PyAny>,
    Option<Bound<'a, PyAny>>,
    Option<Bound<'a, PyAny>>,
    Bound<'a, PyAny>,
    Option<Bound<'a, PyAny>>,
);

type HorizonPartATuple<'a> = (
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
);

type HorizonPartBTuple<'a> = (
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    Bound<'a, PyAny>,
    PyReadonlyArray2<'a, f64>,
    PyReadonlyArray2<'a, f64>,
    PyReadonlyArray2<'a, f64>,
    PyReadonlyArray2<'a, f64>,
);

type HorizonArraysTuple<'a> = (HorizonPartATuple<'a>, HorizonPartBTuple<'a>);

type SmoothTuple<'a> = (
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
    Bound<'a, PyAny>,
);


trait CountVal: Copy + Sync {
    const IS_U8: bool = false;
    fn as_f64(self) -> f64;
    #[inline(always)]
    fn as_u8(self) -> u8 {
        0
    }
}

impl CountVal for u8 {
    const IS_U8: bool = true;
    #[inline(always)]
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn as_u8(self) -> u8 {
        self
    }
}

impl CountVal for u16 {
    #[inline(always)]
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}

impl CountVal for u32 {
    #[inline(always)]
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}

impl CountVal for f64 {
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self
    }
}

enum CountsMat<'py> {
    U8(PyReadonlyArray2<'py, u8>),
    U16(PyReadonlyArray2<'py, u16>),
    U32(PyReadonlyArray2<'py, u32>),
    F64(PyReadonlyArray2<'py, f64>),
}

impl<'py> CountsMat<'py> {
    fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray2<'py, u8>>() {
            return Ok(Self::U8(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray2<'py, u16>>() {
            return Ok(Self::U16(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray2<'py, u32>>() {
            return Ok(Self::U32(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
            return Ok(Self::F64(a));
        }
        Err(PyValueError::new_err(
            "counts_batch must be a 2D uint8, uint16, uint32, or float64 NumPy array",
        ))
    }

    fn shape(&self) -> (usize, usize) {
        let s = match self {
            Self::U8(a) => a.shape(),
            Self::U16(a) => a.shape(),
            Self::U32(a) => a.shape(),
            Self::F64(a) => a.shape(),
        };
        (s[0], s[1])
    }

    fn view(&self) -> CountsView<'_> {
        match self {
            Self::U8(a) => CountsView::U8(cow_slice2(a)),
            Self::U16(a) => CountsView::U16(cow_slice2(a)),
            Self::U32(a) => CountsView::U32(cow_slice2(a)),
            Self::F64(a) => CountsView::F64(cow_slice2(a)),
        }
    }
}

enum CountsView<'a> {
    U8(Cow<'a, [u8]>),
    U16(Cow<'a, [u16]>),
    U32(Cow<'a, [u32]>),
    F64(Cow<'a, [f64]>),
}

fn cow_slice2<'a, T: numpy::Element + Copy>(m: &'a PyReadonlyArray2<'_, T>) -> Cow<'a, [T]> {
    if let Ok(s) = m.as_slice() {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(m.as_array().iter().copied().collect())
    }
}

#[inline]
fn not_gt(a: f64, b: f64) -> bool {
    a.partial_cmp(&b) != Some(std::cmp::Ordering::Greater)
}

#[inline]
fn not_lt(a: f64, b: f64) -> bool {
    a.partial_cmp(&b) != Some(std::cmp::Ordering::Less)
}

#[inline(always)]
fn fmadd<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Degree-8 Horner polynomial for `ln(1 + u)` valid to full `f64` precision for `|u| <= 0.02`.
#[inline(always)]
fn fast_ln1p_small_t<const FMA: bool>(u: f64) -> f64 {
    let p = fmadd::<FMA>(-0.125, u, 1.0 / 7.0);
    let p = fmadd::<FMA>(u, p, -1.0 / 6.0);
    let p = fmadd::<FMA>(u, p, 0.2);
    let p = fmadd::<FMA>(u, p, -0.25);
    let p = fmadd::<FMA>(u, p, 1.0 / 3.0);
    let p = fmadd::<FMA>(u, p, -0.5);
    let p = fmadd::<FMA>(u, p, 1.0);
    u * p
}

#[inline(always)]
fn fast_ln1p_small(u: f64) -> f64 {
    fast_ln1p_small_t::<false>(u)
}

/// Degree-14 Horner polynomial for `expm1(z)` valid to full `f64` precision for `|z| <= 0.5`.
#[inline(always)]
fn fast_expm1_half_t<const FMA: bool>(z: f64) -> f64 {
    const INV_14: f64 = 1.0 / 87_178_291_200.0;
    const INV_13: f64 = 1.0 / 6_227_020_800.0;
    const INV_12: f64 = 1.0 / 479_001_600.0;
    const INV_11: f64 = 1.0 / 39_916_800.0;
    const INV_10: f64 = 1.0 / 3_628_800.0;
    const INV_9: f64 = 1.0 / 362_880.0;
    const INV_8: f64 = 1.0 / 40_320.0;
    const INV_7: f64 = 1.0 / 5_040.0;
    const INV_6: f64 = 1.0 / 720.0;
    const INV_5: f64 = 1.0 / 120.0;
    const INV_4: f64 = 1.0 / 24.0;
    const INV_3: f64 = 1.0 / 6.0;
    let p = fmadd::<FMA>(z, INV_14, INV_13);
    let p = fmadd::<FMA>(z, p, INV_12);
    let p = fmadd::<FMA>(z, p, INV_11);
    let p = fmadd::<FMA>(z, p, INV_10);
    let p = fmadd::<FMA>(z, p, INV_9);
    let p = fmadd::<FMA>(z, p, INV_8);
    let p = fmadd::<FMA>(z, p, INV_7);
    let p = fmadd::<FMA>(z, p, INV_6);
    let p = fmadd::<FMA>(z, p, INV_5);
    let p = fmadd::<FMA>(z, p, INV_4);
    let p = fmadd::<FMA>(z, p, INV_3);
    let p = fmadd::<FMA>(z, p, 0.5);
    z * fmadd::<FMA>(z, p, 1.0)
}

/// Range-reduced `expm1(z)` for `|z| <= 2.0` via two squaring steps from `fast_expm1_half(z / 4)`.
#[inline(always)]
fn fast_expm1_2_t<const FMA: bool>(z: f64) -> f64 {
    let e4 = fast_expm1_half_t::<FMA>(0.25 * z);
    let e2 = e4 * (2.0 + e4);
    e2 * (2.0 + e2)
}

type InterceptState = (f64, f64, f64);
type SlopeState = (f64, f64, f64, f64, f64, f64);
type Step0Moments = (InterceptState, SlopeState);

#[inline(always)]
fn ensure_len<T: Copy + Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize(len, T::default());
    }
}

#[inline(always)]
fn hsum<const W: usize>(acc: [f64; W]) -> f64 {
    let mut s = 0.0_f64;
    for v in acc {
        s += v;
    }
    s
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{fast_expm1_2_t, fast_ln1p_small_t, fmadd, Step0Moments};

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum256(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let hi64 = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_ln1p_small_pd(u: __m256d) -> __m256d {
        let p = _mm256_fmadd_pd(_mm256_set1_pd(-0.125), u, _mm256_set1_pd(1.0 / 7.0));
        let p = _mm256_fmadd_pd(u, p, _mm256_set1_pd(-1.0 / 6.0));
        let p = _mm256_fmadd_pd(u, p, _mm256_set1_pd(0.2));
        let p = _mm256_fmadd_pd(u, p, _mm256_set1_pd(-0.25));
        let p = _mm256_fmadd_pd(u, p, _mm256_set1_pd(1.0 / 3.0));
        let p = _mm256_fmadd_pd(u, p, _mm256_set1_pd(-0.5));
        let p = _mm256_fmadd_pd(u, p, _mm256_set1_pd(1.0));
        _mm256_mul_pd(u, p)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_expm1_half_pd(z: __m256d) -> __m256d {
        const INV_14: f64 = 1.0 / 87_178_291_200.0;
        const INV_13: f64 = 1.0 / 6_227_020_800.0;
        const INV_12: f64 = 1.0 / 479_001_600.0;
        const INV_11: f64 = 1.0 / 39_916_800.0;
        const INV_10: f64 = 1.0 / 3_628_800.0;
        const INV_9: f64 = 1.0 / 362_880.0;
        const INV_8: f64 = 1.0 / 40_320.0;
        const INV_7: f64 = 1.0 / 5_040.0;
        const INV_6: f64 = 1.0 / 720.0;
        const INV_5: f64 = 1.0 / 120.0;
        const INV_4: f64 = 1.0 / 24.0;
        const INV_3: f64 = 1.0 / 6.0;
        let p = _mm256_fmadd_pd(z, _mm256_set1_pd(INV_14), _mm256_set1_pd(INV_13));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_12));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_11));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_10));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_9));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_8));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_7));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_6));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_5));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_4));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(INV_3));
        let p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(0.5));
        _mm256_mul_pd(z, _mm256_fmadd_pd(z, p, _mm256_set1_pd(1.0)))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_expm1_2_pd(z: __m256d) -> __m256d {
        let vtwo = _mm256_set1_pd(2.0);
        let e4 = fast_expm1_half_pd(_mm256_mul_pd(_mm256_set1_pd(0.25), z));
        let e2 = _mm256_mul_pd(e4, _mm256_add_pd(vtwo, e4));
        _mm256_mul_pd(e2, _mm256_add_pd(vtwo, e2))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        let mut i = 0usize;
        let full16 = n & !15;
        while i < full16 {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_pd(
                _mm256_loadu_pd(pa.add(i + 4)),
                _mm256_loadu_pd(pb.add(i + 4)),
                acc1,
            );
            acc2 = _mm256_fmadd_pd(
                _mm256_loadu_pd(pa.add(i + 8)),
                _mm256_loadu_pd(pb.add(i + 8)),
                acc2,
            );
            acc3 = _mm256_fmadd_pd(
                _mm256_loadu_pd(pa.add(i + 12)),
                _mm256_loadu_pd(pb.add(i + 12)),
                acc3,
            );
            i += 16;
        }
        let full4 = n & !3;
        while i < full4 {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), acc0);
            i += 4;
        }
        let mut sum = hsum256(_mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3)));
        while i < n {
            sum = fmadd::<true>(*pa.add(i), *pb.add(i), sum);
            i += 1;
        }
        sum
    }

    /// Single-pass 8-way dot product `out[k] = dot(a, b_rows[k])` for `u8` weight slices,
    /// streaming `a` once from DRAM while widening 4 `u8` lanes -> 4 `f64` on the fly.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_batch8_f64_u8_avx2(a: &[f64], b_rows: &[&[u8]], out: &mut [f64]) {
        let m = b_rows.len().min(out.len());
        if m == 0 {
            return;
        }
        let mut n = a.len();
        for row in &b_rows[..m] {
            n = n.min(row.len());
        }
        let pa = a.as_ptr();
        let full4 = n & !3;

        if m == 8 {
            let p0 = b_rows[0].as_ptr();
            let p1 = b_rows[1].as_ptr();
            let p2 = b_rows[2].as_ptr();
            let p3 = b_rows[3].as_ptr();
            let p4 = b_rows[4].as_ptr();
            let p5 = b_rows[5].as_ptr();
            let p6 = b_rows[6].as_ptr();
            let p7 = b_rows[7].as_ptr();
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut acc2 = _mm256_setzero_pd();
            let mut acc3 = _mm256_setzero_pd();
            let mut acc4 = _mm256_setzero_pd();
            let mut acc5 = _mm256_setzero_pd();
            let mut acc6 = _mm256_setzero_pd();
            let mut acc7 = _mm256_setzero_pd();

            macro_rules! fmadd_u8_4 {
                ($va:expr, $ptr:expr, $idx:expr, $acc:ident) => {{
                    let raw = ($ptr.add($idx) as *const i32).read_unaligned();
                    let vf = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw)));
                    $acc = _mm256_fmadd_pd($va, vf, $acc);
                }};
            }

            let mut i = 0usize;
            while i < full4 {
                let va = _mm256_loadu_pd(pa.add(i));
                fmadd_u8_4!(va, p0, i, acc0);
                fmadd_u8_4!(va, p1, i, acc1);
                fmadd_u8_4!(va, p2, i, acc2);
                fmadd_u8_4!(va, p3, i, acc3);
                fmadd_u8_4!(va, p4, i, acc4);
                fmadd_u8_4!(va, p5, i, acc5);
                fmadd_u8_4!(va, p6, i, acc6);
                fmadd_u8_4!(va, p7, i, acc7);
                i += 4;
            }
            out[0] = hsum256(acc0);
            out[1] = hsum256(acc1);
            out[2] = hsum256(acc2);
            out[3] = hsum256(acc3);
            out[4] = hsum256(acc4);
            out[5] = hsum256(acc5);
            out[6] = hsum256(acc6);
            out[7] = hsum256(acc7);
            while i < n {
                let av = *pa.add(i);
                out[0] = fmadd::<true>(av, f64::from(*p0.add(i)), out[0]);
                out[1] = fmadd::<true>(av, f64::from(*p1.add(i)), out[1]);
                out[2] = fmadd::<true>(av, f64::from(*p2.add(i)), out[2]);
                out[3] = fmadd::<true>(av, f64::from(*p3.add(i)), out[3]);
                out[4] = fmadd::<true>(av, f64::from(*p4.add(i)), out[4]);
                out[5] = fmadd::<true>(av, f64::from(*p5.add(i)), out[5]);
                out[6] = fmadd::<true>(av, f64::from(*p6.add(i)), out[6]);
                out[7] = fmadd::<true>(av, f64::from(*p7.add(i)), out[7]);
                i += 1;
            }
            return;
        }

        if m == 4 {
            let p0 = b_rows[0].as_ptr();
            let p1 = b_rows[1].as_ptr();
            let p2 = b_rows[2].as_ptr();
            let p3 = b_rows[3].as_ptr();
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut acc2 = _mm256_setzero_pd();
            let mut acc3 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i < full4 {
                let va = _mm256_loadu_pd(pa.add(i));
                let r0 = (p0.add(i) as *const i32).read_unaligned();
                let r1 = (p1.add(i) as *const i32).read_unaligned();
                let r2 = (p2.add(i) as *const i32).read_unaligned();
                let r3 = (p3.add(i) as *const i32).read_unaligned();
                acc0 = _mm256_fmadd_pd(va, _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(r0))), acc0);
                acc1 = _mm256_fmadd_pd(va, _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(r1))), acc1);
                acc2 = _mm256_fmadd_pd(va, _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(r2))), acc2);
                acc3 = _mm256_fmadd_pd(va, _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(r3))), acc3);
                i += 4;
            }
            out[0] = hsum256(acc0);
            out[1] = hsum256(acc1);
            out[2] = hsum256(acc2);
            out[3] = hsum256(acc3);
            while i < n {
                let av = *pa.add(i);
                out[0] = fmadd::<true>(av, f64::from(*p0.add(i)), out[0]);
                out[1] = fmadd::<true>(av, f64::from(*p1.add(i)), out[1]);
                out[2] = fmadd::<true>(av, f64::from(*p2.add(i)), out[2]);
                out[3] = fmadd::<true>(av, f64::from(*p3.add(i)), out[3]);
                i += 1;
            }
            return;
        }

        let mut accs = [_mm256_setzero_pd(); 8];
        let mut ptrs = [std::ptr::null::<u8>(); 8];
        for k in 0..m {
            ptrs[k] = b_rows[k].as_ptr();
        }
        let mut i = 0usize;
        while i < full4 {
            let va = _mm256_loadu_pd(pa.add(i));
            for k in 0..m {
                let raw = (ptrs[k].add(i) as *const i32).read_unaligned();
                let vf = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw)));
                accs[k] = _mm256_fmadd_pd(va, vf, accs[k]);
            }
            i += 4;
        }
        for k in 0..m {
            out[k] = hsum256(accs[k]);
        }
        while i < n {
            let av = *pa.add(i);
            for k in 0..m {
                out[k] = fmadd::<true>(av, f64::from(*ptrs[k].add(i)), out[k]);
            }
            i += 1;
        }
    }

    /// Single-pass 8-way dot product `out[k] = dot(a, b_rows[k])` for `f64` slices,
    /// streaming `a` once from DRAM across up to 8 replicates.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_batch8_f64_f64_avx2(a: &[f64], b_rows: &[&[f64]], out: &mut [f64]) {
        let m = b_rows.len().min(out.len());
        if m == 0 {
            return;
        }
        let mut n = a.len();
        for row in &b_rows[..m] {
            n = n.min(row.len());
        }
        let pa = a.as_ptr();
        let full4 = n & !3;

        if m == 8 {
            let p0 = b_rows[0].as_ptr();
            let p1 = b_rows[1].as_ptr();
            let p2 = b_rows[2].as_ptr();
            let p3 = b_rows[3].as_ptr();
            let p4 = b_rows[4].as_ptr();
            let p5 = b_rows[5].as_ptr();
            let p6 = b_rows[6].as_ptr();
            let p7 = b_rows[7].as_ptr();
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut acc2 = _mm256_setzero_pd();
            let mut acc3 = _mm256_setzero_pd();
            let mut acc4 = _mm256_setzero_pd();
            let mut acc5 = _mm256_setzero_pd();
            let mut acc6 = _mm256_setzero_pd();
            let mut acc7 = _mm256_setzero_pd();

            let mut i = 0usize;
            while i < full4 {
                let va = _mm256_loadu_pd(pa.add(i));
                acc0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p0.add(i)), acc0);
                acc1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p1.add(i)), acc1);
                acc2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p2.add(i)), acc2);
                acc3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p3.add(i)), acc3);
                acc4 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p4.add(i)), acc4);
                acc5 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p5.add(i)), acc5);
                acc6 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p6.add(i)), acc6);
                acc7 = _mm256_fmadd_pd(va, _mm256_loadu_pd(p7.add(i)), acc7);
                i += 4;
            }
            out[0] = hsum256(acc0);
            out[1] = hsum256(acc1);
            out[2] = hsum256(acc2);
            out[3] = hsum256(acc3);
            out[4] = hsum256(acc4);
            out[5] = hsum256(acc5);
            out[6] = hsum256(acc6);
            out[7] = hsum256(acc7);
            while i < n {
                let av = *pa.add(i);
                out[0] = fmadd::<true>(av, *p0.add(i), out[0]);
                out[1] = fmadd::<true>(av, *p1.add(i), out[1]);
                out[2] = fmadd::<true>(av, *p2.add(i), out[2]);
                out[3] = fmadd::<true>(av, *p3.add(i), out[3]);
                out[4] = fmadd::<true>(av, *p4.add(i), out[4]);
                out[5] = fmadd::<true>(av, *p5.add(i), out[5]);
                out[6] = fmadd::<true>(av, *p6.add(i), out[6]);
                out[7] = fmadd::<true>(av, *p7.add(i), out[7]);
                i += 1;
            }
            return;
        }

        let mut accs = [_mm256_setzero_pd(); 8];
        let mut ptrs = [std::ptr::null::<f64>(); 8];
        for k in 0..m {
            ptrs[k] = b_rows[k].as_ptr();
        }
        let mut i = 0usize;
        while i < full4 {
            let va = _mm256_loadu_pd(pa.add(i));
            for k in 0..m {
                accs[k] = _mm256_fmadd_pd(va, _mm256_loadu_pd(ptrs[k].add(i)), accs[k]);
            }
            i += 4;
        }
        for k in 0..m {
            out[k] = hsum256(accs[k]);
        }
        while i < n {
            let av = *pa.add(i);
            for k in 0..m {
                out[k] = fmadd::<true>(av, *ptrs[k].add(i), out[k]);
            }
            i += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn horizon_brier_expected_avx2<const WRITE_FACTOR: bool>(
        case: &[f64],
        control: &[f64],
        inverse: &[f64],
        w: &[f64],
        risk: &[f64],
        inv_c_h: f64,
        factor: &mut [f64],
        weight: &mut [f64],
        auc_signed: &mut [f64],
    ) -> (f64, f64) {
        let mut n = w
            .len()
            .min(case.len())
            .min(control.len())
            .min(inverse.len())
            .min(risk.len())
            .min(weight.len())
            .min(auc_signed.len());
        if WRITE_FACTOR {
            n = n.min(factor.len());
        }
        let p_case = case.as_ptr();
        let p_ctrl = control.as_ptr();
        let p_inv = inverse.as_ptr();
        let p_w = w.as_ptr();
        let p_risk = risk.as_ptr();
        let p_fac = factor.as_mut_ptr();
        let p_wt = weight.as_mut_ptr();
        let p_auc = auc_signed.as_mut_ptr();

        let v_inv_ch = _mm256_set1_pd(inv_c_h);
        let vone = _mm256_set1_pd(1.0);
        let mut brier_acc = _mm256_setzero_pd();
        let mut exp_acc = _mm256_setzero_pd();
        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let vc = _mm256_loadu_pd(p_case.add(i));
            let vctrl = _mm256_loadu_pd(p_ctrl.add(i));
            let vinv = _mm256_loadu_pd(p_inv.add(i));
            let vw = _mm256_loadu_pd(p_w.add(i));
            let vf = _mm256_fmadd_pd(vc, vinv, _mm256_mul_pd(vctrl, v_inv_ch));
            let vwt = _mm256_mul_pd(vw, vf);
            if WRITE_FACTOR {
                _mm256_storeu_pd(p_fac.add(i), vf);
            }
            _mm256_storeu_pd(p_wt.add(i), vwt);
            // case and control are mutually exclusive {0,1}, so +weight*case - w*control
            // packs both into one f64, turning 4 random L3 gathers in AUC into 1 load.
            let vauc = _mm256_fmsub_pd(vwt, vc, _mm256_mul_pd(vw, vctrl));
            _mm256_storeu_pd(p_auc.add(i), vauc);
            let vr = _mm256_loadu_pd(p_risk.add(i));
            let v1mr = _mm256_sub_pd(vone, vr);
            let vbs = _mm256_fmadd_pd(
                vc,
                _mm256_mul_pd(v1mr, v1mr),
                _mm256_mul_pd(vctrl, _mm256_mul_pd(vr, vr)),
            );
            brier_acc = _mm256_fmadd_pd(vwt, vbs, brier_acc);
            exp_acc = _mm256_fmadd_pd(vw, vr, exp_acc);
            i += 4;
        }
        let mut brier_num = hsum256(brier_acc);
        let mut expected = hsum256(exp_acc);
        while i < n {
            let c = *p_case.add(i);
            let ctrl = *p_ctrl.add(i);
            let f = fmadd::<true>(c, *p_inv.add(i), ctrl * inv_c_h);
            let wi = *p_w.add(i);
            let wt = wi * f;
            if WRITE_FACTOR {
                *p_fac.add(i) = f;
            }
            *p_wt.add(i) = wt;
            *p_auc.add(i) = wt * c - wi * ctrl;
            let r = *p_risk.add(i);
            let omr = 1.0 - r;
            let bs = c * (omr * omr) + ctrl * (r * r);
            brier_num = fmadd::<true>(wt, bs, brier_num);
            expected = fmadd::<true>(wi, r, expected);
            i += 1;
        }
        (brier_num, expected)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_intercept_small_avx2(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_pi: &[f64],
        occ_l1pi: &[f64],
        a: f64,
        k: f64,
        km1: f64,
    ) -> (f64, f64, f64) {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_pi.len())
            .min(occ_l1pi.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let ppi = occ_pi.as_ptr();
        let pl1 = occ_l1pi.as_ptr();

        let va = _mm256_set1_pd(a);
        let vk = _mm256_set1_pd(k);
        let vkm1 = _mm256_set1_pd(km1);
        let vone = _mm256_set1_pd(1.0);
        let mut ll_a = _mm256_setzero_pd();
        let mut g_a = _mm256_setzero_pd();
        let mut h_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let ni = _mm256_loadu_pd(pn.add(i));
            let pi_y = _mm256_loadu_pd(ppos.add(i));
            let p0 = _mm256_loadu_pd(ppi.add(i));
            let u = _mm256_mul_pd(vkm1, p0);
            let p = _mm256_div_pd(_mm256_mul_pd(vk, p0), _mm256_add_pd(vone, u));
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm256_add_pd(va, _mm256_loadu_pd(px.add(i)));
            let ni_p = _mm256_mul_pd(ni, p);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g_a = _mm256_add_pd(g_a, _mm256_sub_pd(pi_y, ni_p));
            h_a = _mm256_fmadd_pd(ni_p, _mm256_sub_pd(vone, p), h_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut grad = hsum256(g_a);
        let mut hess = hsum256(h_a);
        while i < n {
            let ni = *pn.add(i);
            let pi_y = *ppos.add(i);
            let p0 = *ppi.add(i);
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = a + *px.add(i);
            let ni_p = ni * p;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            grad += pi_y - ni_p;
            hess = fmadd::<true>(ni_p, 1.0 - p, hess);
            i += 1;
        }
        (ll, grad, hess)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_slope_small_avx2(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_ps: &[f64],
        occ_l1ps: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_ps.len())
            .min(occ_l1ps.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let pps = occ_ps.as_ptr();
        let pl1 = occ_l1ps.as_ptr();

        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vda = _mm256_set1_pd(da);
        let vdb = _mm256_set1_pd(db);
        let vone = _mm256_set1_pd(1.0);
        let mut ll_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let ni = _mm256_loadu_pd(pn.add(i));
            let pi_y = _mm256_loadu_pd(ppos.add(i));
            let xi = _mm256_loadu_pd(px.add(i));
            let p0 = _mm256_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm256_fmadd_pd(vdb, xi, vda));
            let k = _mm256_add_pd(vone, km1);
            let u = _mm256_mul_pd(km1, p0);
            let p = _mm256_div_pd(_mm256_mul_pd(k, p0), _mm256_add_pd(vone, u));
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm256_fmadd_pd(vb, xi, va);
            let ni_p = _mm256_mul_pd(ni, p);
            let r = _mm256_sub_pd(pi_y, ni_p);
            let v = _mm256_mul_pd(ni_p, _mm256_sub_pd(vone, p));
            let vx = _mm256_mul_pd(v, xi);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm256_add_pd(g0_a, r);
            g1_a = _mm256_fmadd_pd(r, xi, g1_a);
            h00_a = _mm256_add_pd(h00_a, v);
            h01_a = _mm256_add_pd(h01_a, vx);
            h11_a = _mm256_fmadd_pd(vx, xi, h11_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut g0 = hsum256(g0_a);
        let mut g1 = hsum256(g1_a);
        let mut h00 = hsum256(h00_a);
        let mut h01 = hsum256(h01_a);
        let mut h11 = hsum256(h11_a);
        while i < n {
            let ni = *pn.add(i);
            let pi_y = *ppos.add(i);
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_slope_mid_avx2(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_ps: &[f64],
        occ_l1ps: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_ps.len())
            .min(occ_l1ps.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let pps = occ_ps.as_ptr();
        let pl1 = occ_l1ps.as_ptr();

        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vda = _mm256_set1_pd(da);
        let vdb = _mm256_set1_pd(db);
        let vone = _mm256_set1_pd(1.0);
        let v002 = _mm256_set1_pd(0.02);
        let sign_mask = _mm256_set1_pd(-0.0);
        let mut ll_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let ni = _mm256_loadu_pd(pn.add(i));
            let pi_y = _mm256_loadu_pd(ppos.add(i));
            let xi = _mm256_loadu_pd(px.add(i));
            let p0 = _mm256_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm256_fmadd_pd(vdb, xi, vda));
            let k = _mm256_add_pd(vone, km1);
            let u = _mm256_mul_pd(km1, p0);
            let one_plus_u = _mm256_add_pd(vone, u);
            let p = _mm256_div_pd(_mm256_mul_pd(k, p0), one_plus_u);
            let abs_u = _mm256_andnot_pd(sign_mask, u);
            let le_002 = _mm256_cmp_pd::<_CMP_LE_OQ>(abs_u, v002);
            let ln1p_u = if _mm256_movemask_pd(le_002) == 0xF {
                fast_ln1p_small_pd(u)
            } else {
                _mm256_blendv_pd(fast_ln_pd(one_plus_u), fast_ln1p_small_pd(u), le_002)
            };
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), ln1p_u);
            let eta = _mm256_fmadd_pd(vb, xi, va);
            let ni_p = _mm256_mul_pd(ni, p);
            let r = _mm256_sub_pd(pi_y, ni_p);
            let v = _mm256_mul_pd(ni_p, _mm256_sub_pd(vone, p));
            let vx = _mm256_mul_pd(v, xi);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm256_add_pd(g0_a, r);
            g1_a = _mm256_fmadd_pd(r, xi, g1_a);
            h00_a = _mm256_add_pd(h00_a, v);
            h01_a = _mm256_add_pd(h01_a, vx);
            h11_a = _mm256_fmadd_pd(vx, xi, h11_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut g0 = hsum256(g0_a);
        let mut g1 = hsum256(g1_a);
        let mut h00 = hsum256(h00_a);
        let mut h01 = hsum256(h01_a);
        let mut h11 = hsum256(h11_a);
        while i < n {
            let ni = *pn.add(i);
            let pi_y = *ppos.add(i);
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i)
                + if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<true>(u)
                } else {
                    u.ln_1p()
                };
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_step0_moments_avx2(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_pi: &[f64],
        occ_l1pi: &[f64],
        occ_ps: &[f64],
        occ_l1ps: &[f64],
        start_i: f64,
        start_sa: f64,
        start_sb: f64,
    ) -> Step0Moments {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_pi.len())
            .min(occ_l1pi.len())
            .min(occ_ps.len())
            .min(occ_l1ps.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let ppi = occ_pi.as_ptr();
        let pl1i = occ_l1pi.as_ptr();
        let pps = occ_ps.as_ptr();
        let pl1s = occ_l1ps.as_ptr();

        let vsi = _mm256_set1_pd(start_i);
        let vsa = _mm256_set1_pd(start_sa);
        let vsb = _mm256_set1_pd(start_sb);
        let vone = _mm256_set1_pd(1.0);
        let mut lli_a = _mm256_setzero_pd();
        let mut gi_a = _mm256_setzero_pd();
        let mut hi_a = _mm256_setzero_pd();
        let mut lls_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let tot = _mm256_loadu_pd(pn.add(i));
            let pg = _mm256_loadu_pd(ppos.add(i));
            let xg = _mm256_loadu_pd(px.add(i));

            let p_i = _mm256_loadu_pd(ppi.add(i));
            let l1p_i = _mm256_loadu_pd(pl1i.add(i));
            let eta_i = _mm256_add_pd(vsi, xg);
            let tot_pi = _mm256_mul_pd(tot, p_i);
            lli_a = _mm256_fnmadd_pd(tot, l1p_i, _mm256_fmadd_pd(pg, eta_i, lli_a));
            gi_a = _mm256_add_pd(gi_a, _mm256_sub_pd(pg, tot_pi));
            hi_a = _mm256_fmadd_pd(tot_pi, _mm256_sub_pd(vone, p_i), hi_a);

            let p_s = _mm256_loadu_pd(pps.add(i));
            let l1p_s = _mm256_loadu_pd(pl1s.add(i));
            let eta_s = _mm256_fmadd_pd(vsb, xg, vsa);
            let tot_ps = _mm256_mul_pd(tot, p_s);
            let res_s = _mm256_sub_pd(pg, tot_ps);
            let var_s = _mm256_mul_pd(tot_ps, _mm256_sub_pd(vone, p_s));
            let vx = _mm256_mul_pd(var_s, xg);
            lls_a = _mm256_fnmadd_pd(tot, l1p_s, _mm256_fmadd_pd(pg, eta_s, lls_a));
            g0_a = _mm256_add_pd(g0_a, res_s);
            g1_a = _mm256_fmadd_pd(res_s, xg, g1_a);
            h00_a = _mm256_add_pd(h00_a, var_s);
            h01_a = _mm256_add_pd(h01_a, vx);
            h11_a = _mm256_fmadd_pd(vx, xg, h11_a);
            i += 4;
        }
        let mut ll_i = hsum256(lli_a);
        let mut grad_i = hsum256(gi_a);
        let mut hess_i = hsum256(hi_a);
        let mut ll_s = hsum256(lls_a);
        let mut g0_s = hsum256(g0_a);
        let mut g1_s = hsum256(g1_a);
        let mut h00_s = hsum256(h00_a);
        let mut h01_s = hsum256(h01_a);
        let mut h11_s = hsum256(h11_a);
        while i < n {
            let tot = *pn.add(i);
            let pg = *ppos.add(i);
            let xg = *px.add(i);
            let p_i = *ppi.add(i);
            let l1p_i = *pl1i.add(i);
            let eta_i = start_i + xg;
            let tot_pi = tot * p_i;
            ll_i = fmadd::<true>(pg, eta_i, ll_i) - tot * l1p_i;
            grad_i += pg - tot_pi;
            hess_i = fmadd::<true>(tot_pi, 1.0 - p_i, hess_i);

            let p_s = *pps.add(i);
            let l1p_s = *pl1s.add(i);
            let eta_s = fmadd::<true>(start_sb, xg, start_sa);
            let tot_ps = tot * p_s;
            let res_s = pg - tot_ps;
            let var_s = tot_ps * (1.0 - p_s);
            let vx = var_s * xg;
            ll_s = fmadd::<true>(pg, eta_s, ll_s) - tot * l1p_s;
            g0_s += res_s;
            g1_s = fmadd::<true>(res_s, xg, g1_s);
            h00_s += var_s;
            h01_s += vx;
            h11_s = fmadd::<true>(vx, xg, h11_s);
            i += 1;
        }
        ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_step0_moments_packed_avx2(
        packed_wy: &[u8],
        x_g: &[f64],
        p_i_g: &[f64],
        l1p_i_g: &[f64],
        p_s_g: &[f64],
        l1p_s_g: &[f64],
        start_i: f64,
        start_sa: f64,
        start_sb: f64,
    ) -> Step0Moments {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_i_g.len())
            .min(l1p_i_g.len())
            .min(p_s_g.len())
            .min(l1p_s_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let ppi = p_i_g.as_ptr();
        let pl1i = l1p_i_g.as_ptr();
        let pps = p_s_g.as_ptr();
        let pl1s = l1p_s_g.as_ptr();

        let vsi = _mm256_set1_pd(start_i);
        let vsa = _mm256_set1_pd(start_sa);
        let vsb = _mm256_set1_pd(start_sb);
        let vone = _mm256_set1_pd(1.0);
        let vzero = _mm256_setzero_pd();
        let vmask7f = _mm_set1_epi32(0x7F);
        let mut lli_a = _mm256_setzero_pd();
        let mut gi_a = _mm256_setzero_pd();
        let mut hi_a = _mm256_setzero_pd();
        let mut lls_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw4 = core::ptr::read_unaligned(pwy.add(i) as *const i32);
            let bytes_i32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw4));
            let tot = _mm256_cvtepi32_pd(_mm_and_si128(bytes_i32, vmask7f));
            let y_mask64 = _mm256_cvtepi32_epi64(bytes_i32);
            let pg = _mm256_blendv_pd(vzero, tot, _mm256_castsi256_pd(y_mask64));
            let xg = _mm256_loadu_pd(px.add(i));

            let p_i = _mm256_loadu_pd(ppi.add(i));
            let l1p_i = _mm256_loadu_pd(pl1i.add(i));
            let eta_i = _mm256_add_pd(vsi, xg);
            let tot_pi = _mm256_mul_pd(tot, p_i);
            lli_a = _mm256_fnmadd_pd(tot, l1p_i, _mm256_fmadd_pd(pg, eta_i, lli_a));
            gi_a = _mm256_add_pd(gi_a, _mm256_sub_pd(pg, tot_pi));
            hi_a = _mm256_fmadd_pd(tot_pi, _mm256_sub_pd(vone, p_i), hi_a);

            let p_s = _mm256_loadu_pd(pps.add(i));
            let l1p_s = _mm256_loadu_pd(pl1s.add(i));
            let eta_s = _mm256_fmadd_pd(vsb, xg, vsa);
            let tot_ps = _mm256_mul_pd(tot, p_s);
            let res_s = _mm256_sub_pd(pg, tot_ps);
            let var_s = _mm256_mul_pd(tot_ps, _mm256_sub_pd(vone, p_s));
            let vx = _mm256_mul_pd(var_s, xg);
            lls_a = _mm256_fnmadd_pd(tot, l1p_s, _mm256_fmadd_pd(pg, eta_s, lls_a));
            g0_a = _mm256_add_pd(g0_a, res_s);
            g1_a = _mm256_fmadd_pd(res_s, xg, g1_a);
            h00_a = _mm256_add_pd(h00_a, var_s);
            h01_a = _mm256_add_pd(h01_a, vx);
            h11_a = _mm256_fmadd_pd(vx, xg, h11_a);
            i += 4;
        }
        let mut ll_i = hsum256(lli_a);
        let mut grad_i = hsum256(gi_a);
        let mut hess_i = hsum256(hi_a);
        let mut ll_s = hsum256(lls_a);
        let mut g0_s = hsum256(g0_a);
        let mut g1_s = hsum256(g1_a);
        let mut h00_s = hsum256(h00_a);
        let mut h01_s = hsum256(h01_a);
        let mut h11_s = hsum256(h11_a);
        while i < n {
            let b = *pwy.add(i);
            let tot = f64::from(b & 0x7F);
            let pg = if (b & 0x80) != 0 { tot } else { 0.0 };
            let xg = *px.add(i);
            let p_i = *ppi.add(i);
            let l1p_i = *pl1i.add(i);
            let eta_i = start_i + xg;
            let tot_pi = tot * p_i;
            ll_i = fmadd::<true>(pg, eta_i, ll_i) - tot * l1p_i;
            grad_i += pg - tot_pi;
            hess_i = fmadd::<true>(tot_pi, 1.0 - p_i, hess_i);

            let p_s = *pps.add(i);
            let l1p_s = *pl1s.add(i);
            let eta_s = fmadd::<true>(start_sb, xg, start_sa);
            let tot_ps = tot * p_s;
            let res_s = pg - tot_ps;
            let var_s = tot_ps * (1.0 - p_s);
            let vx = var_s * xg;
            ll_s = fmadd::<true>(pg, eta_s, ll_s) - tot * l1p_s;
            g0_s += res_s;
            g1_s = fmadd::<true>(res_s, xg, g1_s);
            h00_s += var_s;
            h01_s += vx;
            h11_s = fmadd::<true>(vx, xg, h11_s);
            i += 1;
        }
        ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_intercept_small_packed_avx2(
        packed_wy: &[u8],
        x_g: &[f64],
        p_i_g: &[f64],
        l1p_i_g: &[f64],
        a: f64,
        k: f64,
        km1: f64,
    ) -> (f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_i_g.len())
            .min(l1p_i_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let ppi = p_i_g.as_ptr();
        let pl1 = l1p_i_g.as_ptr();

        let va = _mm256_set1_pd(a);
        let vk = _mm256_set1_pd(k);
        let vkm1 = _mm256_set1_pd(km1);
        let vone = _mm256_set1_pd(1.0);
        let vzero = _mm256_setzero_pd();
        let vmask7f = _mm_set1_epi32(0x7F);
        let mut ll_a = _mm256_setzero_pd();
        let mut g_a = _mm256_setzero_pd();
        let mut h_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw4 = core::ptr::read_unaligned(pwy.add(i) as *const i32);
            let bytes_i32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw4));
            let ni = _mm256_cvtepi32_pd(_mm_and_si128(bytes_i32, vmask7f));
            let y_mask64 = _mm256_cvtepi32_epi64(bytes_i32);
            let pi_y = _mm256_blendv_pd(vzero, ni, _mm256_castsi256_pd(y_mask64));
            let p0 = _mm256_loadu_pd(ppi.add(i));
            let u = _mm256_mul_pd(vkm1, p0);
            let p = _mm256_div_pd(_mm256_mul_pd(vk, p0), _mm256_add_pd(vone, u));
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm256_add_pd(va, _mm256_loadu_pd(px.add(i)));
            let ni_p = _mm256_mul_pd(ni, p);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g_a = _mm256_add_pd(g_a, _mm256_sub_pd(pi_y, ni_p));
            h_a = _mm256_fmadd_pd(ni_p, _mm256_sub_pd(vone, p), h_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut grad = hsum256(g_a);
        let mut hess = hsum256(h_a);
        while i < n {
            let b = *pwy.add(i);
            let ni = f64::from(b & 0x7F);
            let pi_y = if (b & 0x80) != 0 { ni } else { 0.0 };
            let p0 = *ppi.add(i);
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = a + *px.add(i);
            let ni_p = ni * p;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            grad += pi_y - ni_p;
            hess = fmadd::<true>(ni_p, 1.0 - p, hess);
            i += 1;
        }
        (ll, grad, hess)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_slope_small_packed_avx2(
        packed_wy: &[u8],
        x_g: &[f64],
        p_s_g: &[f64],
        l1p_s_g: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_s_g.len())
            .min(l1p_s_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let pps = p_s_g.as_ptr();
        let pl1 = l1p_s_g.as_ptr();

        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vda = _mm256_set1_pd(da);
        let vdb = _mm256_set1_pd(db);
        let vone = _mm256_set1_pd(1.0);
        let vzero = _mm256_setzero_pd();
        let vmask7f = _mm_set1_epi32(0x7F);
        let mut ll_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw4 = core::ptr::read_unaligned(pwy.add(i) as *const i32);
            let bytes_i32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw4));
            let ni = _mm256_cvtepi32_pd(_mm_and_si128(bytes_i32, vmask7f));
            let y_mask64 = _mm256_cvtepi32_epi64(bytes_i32);
            let pi_y = _mm256_blendv_pd(vzero, ni, _mm256_castsi256_pd(y_mask64));
            let xi = _mm256_loadu_pd(px.add(i));
            let p0 = _mm256_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm256_fmadd_pd(vdb, xi, vda));
            let k = _mm256_add_pd(vone, km1);
            let u = _mm256_mul_pd(km1, p0);
            let p = _mm256_div_pd(_mm256_mul_pd(k, p0), _mm256_add_pd(vone, u));
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm256_fmadd_pd(vb, xi, va);
            let ni_p = _mm256_mul_pd(ni, p);
            let r = _mm256_sub_pd(pi_y, ni_p);
            let v = _mm256_mul_pd(ni_p, _mm256_sub_pd(vone, p));
            let vx = _mm256_mul_pd(v, xi);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm256_add_pd(g0_a, r);
            g1_a = _mm256_fmadd_pd(r, xi, g1_a);
            h00_a = _mm256_add_pd(h00_a, v);
            h01_a = _mm256_add_pd(h01_a, vx);
            h11_a = _mm256_fmadd_pd(vx, xi, h11_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut g0 = hsum256(g0_a);
        let mut g1 = hsum256(g1_a);
        let mut h00 = hsum256(h00_a);
        let mut h01 = hsum256(h01_a);
        let mut h11 = hsum256(h11_a);
        while i < n {
            let bv = *pwy.add(i);
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_intercept_mid_packed_avx2(
        packed_wy: &[u8],
        x_g: &[f64],
        p_i_g: &[f64],
        l1p_i_g: &[f64],
        a: f64,
        k: f64,
        km1: f64,
    ) -> (f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_i_g.len())
            .min(l1p_i_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let ppi = p_i_g.as_ptr();
        let pl1 = l1p_i_g.as_ptr();

        let va = _mm256_set1_pd(a);
        let vk = _mm256_set1_pd(k);
        let vkm1 = _mm256_set1_pd(km1);
        let vone = _mm256_set1_pd(1.0);
        let v002 = _mm256_set1_pd(0.02);
        let sign_mask = _mm256_set1_pd(-0.0);
        let vzero = _mm256_setzero_pd();
        let vmask7f = _mm_set1_epi32(0x7F);
        let mut ll_a = _mm256_setzero_pd();
        let mut g_a = _mm256_setzero_pd();
        let mut h_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw4 = core::ptr::read_unaligned(pwy.add(i) as *const i32);
            let bytes_i32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw4));
            let ni = _mm256_cvtepi32_pd(_mm_and_si128(bytes_i32, vmask7f));
            let y_mask64 = _mm256_cvtepi32_epi64(bytes_i32);
            let pi_y = _mm256_blendv_pd(vzero, ni, _mm256_castsi256_pd(y_mask64));
            let p0 = _mm256_loadu_pd(ppi.add(i));
            let u = _mm256_mul_pd(vkm1, p0);
            let one_plus_u = _mm256_add_pd(vone, u);
            let p = _mm256_div_pd(_mm256_mul_pd(vk, p0), one_plus_u);
            let abs_u = _mm256_andnot_pd(sign_mask, u);
            let le_002 = _mm256_cmp_pd::<_CMP_LE_OQ>(abs_u, v002);
            let ln1p_u = if _mm256_movemask_pd(le_002) == 0xF {
                fast_ln1p_small_pd(u)
            } else {
                _mm256_blendv_pd(fast_ln_pd(one_plus_u), fast_ln1p_small_pd(u), le_002)
            };
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), ln1p_u);
            let eta = _mm256_add_pd(va, _mm256_loadu_pd(px.add(i)));
            let ni_p = _mm256_mul_pd(ni, p);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g_a = _mm256_add_pd(g_a, _mm256_sub_pd(pi_y, ni_p));
            h_a = _mm256_fmadd_pd(ni_p, _mm256_sub_pd(vone, p), h_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut grad = hsum256(g_a);
        let mut hess = hsum256(h_a);
        while i < n {
            let b = *pwy.add(i);
            let ni = f64::from(b & 0x7F);
            let pi_y = if (b & 0x80) != 0 { ni } else { 0.0 };
            let p0 = *ppi.add(i);
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = *pl1.add(i)
                + if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<true>(u)
                } else {
                    u.ln_1p()
                };
            let eta = a + *px.add(i);
            let ni_p = ni * p;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            grad += pi_y - ni_p;
            hess = fmadd::<true>(ni_p, 1.0 - p, hess);
            i += 1;
        }
        (ll, grad, hess)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_slope_mid_packed_avx2(
        packed_wy: &[u8],
        x_g: &[f64],
        p_s_g: &[f64],
        l1p_s_g: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_s_g.len())
            .min(l1p_s_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let pps = p_s_g.as_ptr();
        let pl1 = l1p_s_g.as_ptr();

        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vda = _mm256_set1_pd(da);
        let vdb = _mm256_set1_pd(db);
        let vone = _mm256_set1_pd(1.0);
        let v002 = _mm256_set1_pd(0.02);
        let sign_mask = _mm256_set1_pd(-0.0);
        let vzero = _mm256_setzero_pd();
        let vmask7f = _mm_set1_epi32(0x7F);
        let mut ll_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw4 = core::ptr::read_unaligned(pwy.add(i) as *const i32);
            let bytes_i32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw4));
            let ni = _mm256_cvtepi32_pd(_mm_and_si128(bytes_i32, vmask7f));
            let y_mask64 = _mm256_cvtepi32_epi64(bytes_i32);
            let pi_y = _mm256_blendv_pd(vzero, ni, _mm256_castsi256_pd(y_mask64));
            let xi = _mm256_loadu_pd(px.add(i));
            let p0 = _mm256_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm256_fmadd_pd(vdb, xi, vda));
            let k = _mm256_add_pd(vone, km1);
            let u = _mm256_mul_pd(km1, p0);
            let one_plus_u = _mm256_add_pd(vone, u);
            let p = _mm256_div_pd(_mm256_mul_pd(k, p0), one_plus_u);
            let abs_u = _mm256_andnot_pd(sign_mask, u);
            let le_002 = _mm256_cmp_pd::<_CMP_LE_OQ>(abs_u, v002);
            let ln1p_u = if _mm256_movemask_pd(le_002) == 0xF {
                fast_ln1p_small_pd(u)
            } else {
                _mm256_blendv_pd(fast_ln_pd(one_plus_u), fast_ln1p_small_pd(u), le_002)
            };
            let l1p = _mm256_add_pd(_mm256_loadu_pd(pl1.add(i)), ln1p_u);
            let eta = _mm256_fmadd_pd(vb, xi, va);
            let ni_p = _mm256_mul_pd(ni, p);
            let r = _mm256_sub_pd(pi_y, ni_p);
            let v = _mm256_mul_pd(ni_p, _mm256_sub_pd(vone, p));
            let vx = _mm256_mul_pd(v, xi);
            ll_a = _mm256_fnmadd_pd(ni, l1p, _mm256_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm256_add_pd(g0_a, r);
            g1_a = _mm256_fmadd_pd(r, xi, g1_a);
            h00_a = _mm256_add_pd(h00_a, v);
            h01_a = _mm256_add_pd(h01_a, vx);
            h11_a = _mm256_fmadd_pd(vx, xi, h11_a);
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut g0 = hsum256(g0_a);
        let mut g1 = hsum256(g1_a);
        let mut h00 = hsum256(h00_a);
        let mut h01 = hsum256(h01_a);
        let mut h11 = hsum256(h11_a);
        while i < n {
            let bv = *pwy.add(i);
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i)
                + if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<true>(u)
                } else {
                    u.ln_1p()
                };
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn loess_local_at_avx2(
        x: &[f64],
        ny: &[f64],
        n: &[f64],
        at: &[f64],
        rad: &[f64],
        fitted: &mut Vec<f64>,
    ) {
        let m = x.len().min(ny.len()).min(n.len());
        let x = &x[..m];
        let ny = &ny[..m];
        let n = &n[..m];
        fitted.clear();
        fitted.reserve(at.len());

        let vone = _mm256_set1_pd(1.0);
        let vzero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);

        for (&a, &r) in at.iter().zip(rad.iter()) {
            let inv_r = 1.0 / r;
            let pad = r * (1.0 + 1e-12);
            let a_lo = a - pad;
            let a_hi = a + pad;
            let lo = x.partition_point(|&v| v < a_lo);
            let hi = lo + x[lo..m].partition_point(|&v| v <= a_hi);
            let len = hi - lo;
            let px = x.as_ptr().add(lo);
            let pn = n.as_ptr().add(lo);
            let pny = ny.as_ptr().add(lo);

            let va = _mm256_set1_pd(a);
            let vinv_r = _mm256_set1_pd(inv_r);
            let mut s0_a = _mm256_setzero_pd();
            let mut s1_a = _mm256_setzero_pd();
            let mut s2_a = _mm256_setzero_pd();
            let mut s3_a = _mm256_setzero_pd();
            let mut s4_a = _mm256_setzero_pd();
            let mut b0_a = _mm256_setzero_pd();
            let mut b1_a = _mm256_setzero_pd();
            let mut b2_a = _mm256_setzero_pd();

            let full = len & !3;
            let mut k = 0usize;
            while k < full {
                let d = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(px.add(k)), va), vinv_r);
                let ad = _mm256_andnot_pd(sign_mask, d);
                let c = _mm256_max_pd(_mm256_fnmadd_pd(_mm256_mul_pd(ad, ad), ad, vone), vzero);
                let c3 = _mm256_mul_pd(_mm256_mul_pd(c, c), c);
                let t = _mm256_mul_pd(_mm256_loadu_pd(pn.add(k)), c3);
                let ty = _mm256_mul_pd(_mm256_loadu_pd(pny.add(k)), c3);
                let d2 = _mm256_mul_pd(d, d);
                let td = _mm256_mul_pd(t, d);
                let td2 = _mm256_mul_pd(t, d2);
                s0_a = _mm256_add_pd(s0_a, t);
                s1_a = _mm256_add_pd(s1_a, td);
                s2_a = _mm256_add_pd(s2_a, td2);
                s3_a = _mm256_fmadd_pd(td, d2, s3_a);
                s4_a = _mm256_fmadd_pd(td2, d2, s4_a);
                b0_a = _mm256_add_pd(b0_a, ty);
                b1_a = _mm256_fmadd_pd(ty, d, b1_a);
                b2_a = _mm256_fmadd_pd(ty, d2, b2_a);
                k += 4;
            }
            let mut s0 = hsum256(s0_a);
            let mut s1 = hsum256(s1_a);
            let mut s2 = hsum256(s2_a);
            let mut s3 = hsum256(s3_a);
            let mut s4 = hsum256(s4_a);
            let mut b0 = hsum256(b0_a);
            let mut b1 = hsum256(b1_a);
            let mut b2 = hsum256(b2_a);
            while k < len {
                let d = (*px.add(k) - a) * inv_r;
                let ad = d.abs();
                let c = (1.0 - ad * ad * ad).max(0.0);
                let c3 = c * c * c;
                let t = *pn.add(k) * c3;
                let ty = *pny.add(k) * c3;
                let d2 = d * d;
                let td = t * d;
                let td2 = t * d2;
                s0 += t;
                s1 += td;
                s2 += td2;
                s3 = fmadd::<true>(td, d2, s3);
                s4 = fmadd::<true>(td2, d2, s4);
                b0 += ty;
                b1 = fmadd::<true>(ty, d, b1);
                b2 = fmadd::<true>(ty, d2, b2);
                k += 1;
            }
            let m24 = s2 * s4 - s3 * s3;
            let m14 = s1 * s4 - s2 * s3;
            let m13 = s1 * s3 - s2 * s2;
            let det = s0 * m24 - s1 * m14 + s2 * m13;
            let scale = s0 * s2 * s4;
            if det.abs() > 1e-10 * scale.abs() {
                let num = b0 * m24 - s1 * (b1 * s4 - s3 * b2) + s2 * (b1 * s3 - s2 * b2);
                fitted.push(num / det);
            } else {
                fitted.push(f64::NAN);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cloglog_controls_avx2(
        xn: &[f64],
        wn: &[f64],
        mu_n0_s: &[f64],
        da: f64,
        db: f64,
    ) -> (f64, f64, f64) {
        let n = xn.len().min(wn.len()).min(mu_n0_s.len());
        let px = xn.as_ptr();
        let pw = wn.as_ptr();
        let pmu = mu_n0_s.as_ptr();

        let vda = _mm256_set1_pd(da);
        let vdb = _mm256_set1_pd(db);
        let vone = _mm256_set1_pd(1.0);
        let mut s0_a = _mm256_setzero_pd();
        let mut s1_a = _mm256_setzero_pd();
        let mut s2_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let xi = _mm256_loadu_pd(px.add(i));
            let em = _mm256_add_pd(vone, fast_expm1_2_pd(_mm256_fmadd_pd(vdb, xi, vda)));
            let vn = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(pw.add(i)), _mm256_loadu_pd(pmu.add(i))), em);
            let vx = _mm256_mul_pd(vn, xi);
            s0_a = _mm256_add_pd(s0_a, vn);
            s1_a = _mm256_add_pd(s1_a, vx);
            s2_a = _mm256_fmadd_pd(vx, xi, s2_a);
            i += 4;
        }
        let mut vn_sum = hsum256(s0_a);
        let mut vn_x = hsum256(s1_a);
        let mut vn_x2 = hsum256(s2_a);
        while i < n {
            let xi = *px.add(i);
            let vn = *pw.add(i)
                * *pmu.add(i)
                * (1.0 + fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da)));
            let vx = vn * xi;
            vn_sum += vn;
            vn_x += vx;
            vn_x2 = fmadd::<true>(vx, xi, vn_x2);
            i += 1;
        }
        (vn_sum, vn_x, vn_x2)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hmin256(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let m2 = _mm_min_pd(lo, hi);
        let hi64 = _mm_unpackhi_pd(m2, m2);
        _mm_cvtsd_f64(_mm_min_sd(m2, hi64))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hmax256(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let m2 = _mm_max_pd(lo, hi);
        let hi64 = _mm_unpackhi_pd(m2, m2);
        _mm_cvtsd_f64(_mm_max_sd(m2, hi64))
    }

    /// 4-wide `exp(x)` accurate to ~1.5 ULP for `x in [-708.0, 708.0]`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_exp_pd(x: __m256d) -> __m256d {
        const INV_LN2: f64 = std::f64::consts::LOG2_E;
        const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO: f64 = 5.497_923_018_708_371e-14;
        let k_pd = _mm256_round_pd(
            _mm256_mul_pd(x, _mm256_set1_pd(INV_LN2)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_fnmadd_pd(
            k_pd,
            _mm256_set1_pd(LN2_LO),
            _mm256_fnmadd_pd(k_pd, _mm256_set1_pd(LN2_HI), x),
        );
        let em1 = fast_expm1_half_pd(r);
        let k_i64 = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k_pd));
        let scale = _mm256_castsi256_pd(_mm256_slli_epi64(
            _mm256_add_epi64(k_i64, _mm256_set1_epi64x(1023)),
            52,
        ));
        _mm256_fmadd_pd(scale, em1, scale)
    }

    /// 4-wide `expm1(x)` accurate to ~4 ULP for `x in [0.0, 150.0]` with zero cancellation near 0.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_expm1_pos_pd(x: __m256d) -> __m256d {
        const INV_LN2: f64 = std::f64::consts::LOG2_E;
        const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO: f64 = 5.497_923_018_708_371e-14;
        let k_pd = _mm256_round_pd(
            _mm256_mul_pd(x, _mm256_set1_pd(INV_LN2)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_fnmadd_pd(
            k_pd,
            _mm256_set1_pd(LN2_LO),
            _mm256_fnmadd_pd(k_pd, _mm256_set1_pd(LN2_HI), x),
        );
        let em1 = fast_expm1_half_pd(r);
        let k_i64 = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k_pd));
        let scale = _mm256_castsi256_pd(_mm256_slli_epi64(
            _mm256_add_epi64(k_i64, _mm256_set1_epi64x(1023)),
            52,
        ));
        _mm256_fmadd_pd(scale, em1, _mm256_sub_pd(scale, _mm256_set1_pd(1.0)))
    }

    /// 4-wide `ln(y)` accurate to ~2 ULP for all positive normal `f64` values `y`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_ln_pd(y: __m256d) -> __m256d {
        const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO: f64 = 5.497_923_018_708_371e-14;
        let bits = _mm256_castpd_si256(y);
        let raw_e_plus = _mm256_srli_epi64(bits, 52);
        let e0 = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(
                raw_e_plus,
                _mm256_set1_epi64x(0x4330_0000_0000_0000_u64 as i64),
            )),
            _mm256_set1_pd(4_503_599_627_371_519.0),
        );
        let m0 = _mm256_castsi256_pd(_mm256_or_si256(
            _mm256_and_si256(bits, _mm256_set1_epi64x(0x000f_ffff_ffff_ffff_u64 as i64)),
            _mm256_set1_epi64x(0x3ff0_0000_0000_0000_u64 as i64),
        ));
        let gt = _mm256_cmp_pd::<_CMP_GE_OQ>(m0, _mm256_set1_pd(std::f64::consts::SQRT_2));
        let m = _mm256_blendv_pd(m0, _mm256_mul_pd(m0, _mm256_set1_pd(0.5)), gt);
        let e = _mm256_blendv_pd(e0, _mm256_add_pd(e0, _mm256_set1_pd(1.0)), gt);
        let vone = _mm256_set1_pd(1.0);
        let t = _mm256_div_pd(_mm256_sub_pd(m, vone), _mm256_add_pd(m, vone));
        let s = _mm256_mul_pd(t, t);
        let p = _mm256_fmadd_pd(s, _mm256_set1_pd(2.0 / 17.0), _mm256_set1_pd(2.0 / 15.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0 / 13.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0 / 11.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0 / 9.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0 / 7.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0 / 5.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0 / 3.0));
        let p = _mm256_fmadd_pd(s, p, _mm256_set1_pd(2.0));
        let ln_m = _mm256_mul_pd(t, p);
        _mm256_fmadd_pd(
            e,
            _mm256_set1_pd(LN2_HI),
            _mm256_fmadd_pd(e, _mm256_set1_pd(LN2_LO), ln_m),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cloglog_cases_avx2<const SLOPE: bool>(
        xc: &[f64],
        wc: &[f64],
        a: f64,
        b: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = xc.len().min(wc.len());
        let px = xc.as_ptr();
        let pw = wc.as_ptr();
        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vmin_eta = _mm256_set1_pd(-700.0);
        let vmax_eta = _mm256_set1_pd(5.0);
        let vone = _mm256_set1_pd(1.0);
        let vsmall_mu = _mm256_set1_pd(1e-2);
        let vinf = _mm256_set1_pd(f64::INFINITY);
        let vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));

        let mut ll_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let xi = _mm256_loadu_pd(px.add(i));
            let w = _mm256_loadu_pd(pw.add(i));
            let raw_eta = if SLOPE {
                _mm256_fmadd_pd(vb, xi, va)
            } else {
                _mm256_add_pd(va, xi)
            };
            let eta = _mm256_min_pd(_mm256_max_pd(raw_eta, vmin_eta), vmax_eta);
            let mu = fast_exp_pd(eta);
            let em1 = fast_expm1_pos_pd(mu);
            let ln_em1 = fast_ln_pd(em1);
            ll_a = _mm256_fmadd_pd(w, _mm256_sub_pd(ln_em1, mu), ll_a);

            let rc = _mm256_mul_pd(w, _mm256_div_pd(mu, em1));
            g0_a = _mm256_add_pd(g0_a, rc);
            if SLOPE {
                g1_a = _mm256_fmadd_pd(rc, xi, g1_a);
            }

            let poly_b = _mm256_fmadd_pd(mu, _mm256_set1_pd(1.0 / 30.0), _mm256_set1_pd(0.125));
            let poly_b = _mm256_fmadd_pd(mu, poly_b, _mm256_set1_pd(1.0 / 3.0));
            let poly_b = _mm256_fmadd_pd(mu, poly_b, _mm256_set1_pd(0.5));
            let br_small = _mm256_mul_pd(_mm256_mul_pd(mu, mu), poly_b);
            let br_large = _mm256_fmsub_pd(mu, _mm256_add_pd(em1, vone), em1);
            let is_small = _mm256_cmp_pd::<_CMP_LT_OQ>(mu, vsmall_mu);
            let bracket = _mm256_blendv_pd(br_large, br_small, is_small);
            let info_raw = _mm256_div_pd(_mm256_mul_pd(mu, bracket), _mm256_mul_pd(em1, em1));
            let finite = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(info_raw, vabs_mask), vinf);
            let info = _mm256_and_pd(info_raw, finite);
            let vc = _mm256_mul_pd(w, info);
            h00_a = _mm256_add_pd(h00_a, vc);
            if SLOPE {
                let vx = _mm256_mul_pd(vc, xi);
                h01_a = _mm256_add_pd(h01_a, vx);
                h11_a = _mm256_fmadd_pd(vx, xi, h11_a);
            }
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut g0 = hsum256(g0_a);
        let mut g1 = if SLOPE { hsum256(g1_a) } else { 0.0 };
        let mut h00 = hsum256(h00_a);
        let mut h01 = if SLOPE { hsum256(h01_a) } else { 0.0 };
        let mut h11 = if SLOPE { hsum256(h11_a) } else { 0.0 };
        while i < n {
            let w = *pw.add(i);
            let xi = *px.add(i);
            let eta = (if SLOPE { a + b * xi } else { a + xi }).clamp(-700.0, 5.0);
            let mu = eta.exp();
            let em1 = mu.exp_m1();
            let rc = w * (mu / em1);
            let vc = w * super::case_info(mu, em1);
            ll += w * (em1.ln() - mu);
            g0 += rc;
            h00 += vc;
            if SLOPE {
                let vx = vc * xi;
                g1 += rc * xi;
                h01 += vx;
                h11 += vx * xi;
            }
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cloglog_controls_u8_avx2(
        xn: &[f64],
        wn_u8: &[u8],
        mu_n0_s: &[f64],
        da: f64,
        db: f64,
    ) -> (f64, f64, f64) {
        let n = xn.len().min(wn_u8.len()).min(mu_n0_s.len());
        let px = xn.as_ptr();
        let pw = wn_u8.as_ptr();
        let pmu = mu_n0_s.as_ptr();

        let vda = _mm256_set1_pd(da);
        let vdb = _mm256_set1_pd(db);
        let vone = _mm256_set1_pd(1.0);
        let mut s0_a = _mm256_setzero_pd();
        let mut s1_a = _mm256_setzero_pd();
        let mut s2_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw_w = (pw.add(i) as *const i32).read_unaligned();
            if raw_w != 0 {
                let vw = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw_w)));
                let xi = _mm256_loadu_pd(px.add(i));
                let em = _mm256_add_pd(vone, fast_expm1_2_pd(_mm256_fmadd_pd(vdb, xi, vda)));
                let vn = _mm256_mul_pd(_mm256_mul_pd(vw, _mm256_loadu_pd(pmu.add(i))), em);
                let vx = _mm256_mul_pd(vn, xi);
                s0_a = _mm256_add_pd(s0_a, vn);
                s1_a = _mm256_add_pd(s1_a, vx);
                s2_a = _mm256_fmadd_pd(vx, xi, s2_a);
            }
            i += 4;
        }
        let mut vn_sum = hsum256(s0_a);
        let mut vn_x = hsum256(s1_a);
        let mut vn_x2 = hsum256(s2_a);
        while i < n {
            let wb = *pw.add(i);
            if wb != 0 {
                let xi = *px.add(i);
                let vn = f64::from(wb)
                    * *pmu.add(i)
                    * (1.0 + fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da)));
                let vx = vn * xi;
                vn_sum += vn;
                vn_x += vx;
                vn_x2 = fmadd::<true>(vx, xi, vn_x2);
            }
            i += 1;
        }
        (vn_sum, vn_x, vn_x2)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scan_controls_step0_u8_avx2(
        ctrl_w_u8: &[u8],
        nx: &[f64],
        r_in2: &[f64],
        r_sn3: &[f64],
        ctrl_r2: &[f64],
    ) -> (f64, f64, f64, f64, f64, f64, f64) {
        let n = ctrl_w_u8
            .len()
            .min(nx.len())
            .min(r_in2.len())
            .min(r_sn3.len())
            .min(ctrl_r2.len());
        let pw = ctrl_w_u8.as_ptr();
        let px = nx.as_ptr();
        let pin = r_in2.as_ptr();
        let psn = r_sn3.as_ptr();
        let pr2 = ctrl_r2.as_ptr();

        let vzero = _mm256_setzero_pd();
        let vpinf = _mm256_set1_pd(f64::INFINITY);
        let vninf = _mm256_set1_pd(f64::NEG_INFINITY);

        let mut brier_a = _mm256_setzero_pd();
        let mut i0_a = _mm256_setzero_pd();
        let mut s0_a = _mm256_setzero_pd();
        let mut s1_a = _mm256_setzero_pd();
        let mut s2_a = _mm256_setzero_pd();
        let mut min_v = vpinf;
        let mut max_v = vninf;

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let raw_w = (pw.add(i) as *const i32).read_unaligned();
            if raw_w != 0 {
                let vw = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw_w)));
                let nz = _mm256_cmp_pd::<_CMP_GT_OQ>(vw, vzero);
                let xi = _mm256_loadu_pd(px.add(i));
                min_v = _mm256_min_pd(min_v, _mm256_blendv_pd(vpinf, xi, nz));
                max_v = _mm256_max_pd(max_v, _mm256_blendv_pd(vninf, xi, nz));
                brier_a = _mm256_fmadd_pd(vw, _mm256_loadu_pd(pr2.add(i)), brier_a);
                i0_a = _mm256_fmadd_pd(vw, _mm256_loadu_pd(pin.add(i)), i0_a);
                let wm = _mm256_mul_pd(vw, _mm256_loadu_pd(psn.add(i)));
                let wmx = _mm256_mul_pd(wm, xi);
                s0_a = _mm256_add_pd(s0_a, wm);
                s1_a = _mm256_add_pd(s1_a, wmx);
                s2_a = _mm256_fmadd_pd(wmx, xi, s2_a);
            }
            i += 4;
        }
        let mut brier = hsum256(brier_a);
        let mut i0 = hsum256(i0_a);
        let mut s0 = hsum256(s0_a);
        let mut s1 = hsum256(s1_a);
        let mut s2 = hsum256(s2_a);
        let mut min_x = hmin256(min_v);
        let mut max_x = hmax256(max_v);
        while i < n {
            let wb = *pw.add(i);
            if wb != 0 {
                let wj = f64::from(wb);
                let xj = *px.add(i);
                if xj < min_x {
                    min_x = xj;
                }
                if xj > max_x {
                    max_x = xj;
                }
                brier = fmadd::<true>(wj, *pr2.add(i), brier);
                i0 = fmadd::<true>(wj, *pin.add(i), i0);
                let wm = wj * *psn.add(i);
                let wmx = wm * xj;
                s0 += wm;
                s1 += wmx;
                s2 = fmadd::<true>(wmx, xj, s2);
            }
            i += 1;
        }
        (brier, i0, s0, s1, s2, min_x, max_x)
    }

    /// 4-wide exact logistic log-likelihood, gradient, and Hessian for point-estimate Newton fits.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn logistic_state_avx2<const SLOPE: bool>(
        n_g: &[f64],
        pos_g: &[f64],
        x_g: &[f64],
        a: f64,
        b: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = n_g.len().min(pos_g.len()).min(x_g.len());
        let pn = n_g.as_ptr();
        let pp = pos_g.as_ptr();
        let px = x_g.as_ptr();
        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vzero = _mm256_setzero_pd();
        let vone = _mm256_set1_pd(1.0);
        let vsmall = _mm256_set1_pd(1e-2);
        let vneg708 = _mm256_set1_pd(-708.0);
        let vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
        let vsign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));

        let mut ll_a = _mm256_setzero_pd();
        let mut g0_a = _mm256_setzero_pd();
        let mut g1_a = _mm256_setzero_pd();
        let mut h00_a = _mm256_setzero_pd();
        let mut h01_a = _mm256_setzero_pd();
        let mut h11_a = _mm256_setzero_pd();

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let ni = _mm256_loadu_pd(pn.add(i));
            let py = _mm256_loadu_pd(pp.add(i));
            let xi = _mm256_loadu_pd(px.add(i));
            let eta = if SLOPE {
                _mm256_fmadd_pd(vb, xi, va)
            } else {
                _mm256_add_pd(va, xi)
            };
            let abs_eta = _mm256_and_pd(eta, vabs_mask);
            let neg_abs = _mm256_xor_pd(abs_eta, vsign_mask);
            let in_range = _mm256_cmp_pd::<_CMP_GT_OQ>(neg_abs, vneg708);
            let e_clamped = fast_exp_pd(_mm256_max_pd(neg_abs, vneg708));
            let e = _mm256_and_pd(e_clamped, in_range);
            let inv = _mm256_div_pd(vone, _mm256_add_pd(vone, e));
            let is_neg = _mm256_cmp_pd::<_CMP_LT_OQ>(eta, vzero);
            let p = _mm256_blendv_pd(inv, _mm256_mul_pd(e, inv), is_neg);
            let is_sm = _mm256_cmp_pd::<_CMP_LT_OQ>(e, vsmall);
            let ln1pe = _mm256_blendv_pd(
                fast_ln_pd(_mm256_add_pd(vone, e)),
                fast_ln1p_small_pd(e),
                is_sm,
            );
            let l1p = _mm256_add_pd(_mm256_max_pd(eta, vzero), ln1pe);
            ll_a = _mm256_add_pd(ll_a, _mm256_fnmadd_pd(ni, l1p, _mm256_mul_pd(py, eta)));
            let r = _mm256_fnmadd_pd(ni, p, py);
            let v = _mm256_mul_pd(ni, _mm256_mul_pd(e, _mm256_mul_pd(inv, inv)));
            g0_a = _mm256_add_pd(g0_a, r);
            h00_a = _mm256_add_pd(h00_a, v);
            if SLOPE {
                g1_a = _mm256_fmadd_pd(r, xi, g1_a);
                let vx = _mm256_mul_pd(v, xi);
                h01_a = _mm256_add_pd(h01_a, vx);
                h11_a = _mm256_fmadd_pd(vx, xi, h11_a);
            }
            i += 4;
        }
        let mut ll = hsum256(ll_a);
        let mut g0 = hsum256(g0_a);
        let mut g1 = if SLOPE { hsum256(g1_a) } else { 0.0 };
        let mut h00 = hsum256(h00_a);
        let mut h01 = if SLOPE { hsum256(h01_a) } else { 0.0 };
        let mut h11 = if SLOPE { hsum256(h11_a) } else { 0.0 };
        while i < n {
            let ni = *pn.add(i);
            let py = *pp.add(i);
            let xi = *px.add(i);
            let eta = if SLOPE { a + b * xi } else { a + xi };
            let (l1p, p) = super::log1pexp_and_sigmoid(eta);
            let ni_p = ni * p;
            let r = py - ni_p;
            let v = ni_p * (1.0 - p);
            ll += py * eta - ni * l1p;
            g0 += r;
            h00 += v;
            if SLOPE {
                let vx = v * xi;
                g1 += r * xi;
                h01 += vx;
                h11 += vx * xi;
            }
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    /// 4-wide direct cloglog controls `sum w * exp(clamp(a + b*x, -700, 100))` for point fits.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cloglog_controls_direct_avx2<const SLOPE: bool>(
        xn: &[f64],
        wn: &[f64],
        a: f64,
        b: f64,
    ) -> (f64, f64, f64) {
        let n = xn.len().min(wn.len());
        let px = xn.as_ptr();
        let pw = wn.as_ptr();
        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);
        let vmin = _mm256_set1_pd(-700.0);
        let vmax = _mm256_set1_pd(100.0);
        let mut s0_a = _mm256_setzero_pd();
        let mut s1_a = _mm256_setzero_pd();
        let mut s2_a = _mm256_setzero_pd();
        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let xi = _mm256_loadu_pd(px.add(i));
            let wi = _mm256_loadu_pd(pw.add(i));
            let raw_eta = if SLOPE {
                _mm256_fmadd_pd(vb, xi, va)
            } else {
                _mm256_add_pd(va, xi)
            };
            let eta = _mm256_min_pd(_mm256_max_pd(raw_eta, vmin), vmax);
            let vn = _mm256_mul_pd(wi, fast_exp_pd(eta));
            s0_a = _mm256_add_pd(s0_a, vn);
            if SLOPE {
                let vx = _mm256_mul_pd(vn, xi);
                s1_a = _mm256_add_pd(s1_a, vx);
                s2_a = _mm256_fmadd_pd(vx, xi, s2_a);
            }
            i += 4;
        }
        let mut s0 = hsum256(s0_a);
        let mut s1 = if SLOPE { hsum256(s1_a) } else { 0.0 };
        let mut s2 = if SLOPE { hsum256(s2_a) } else { 0.0 };
        while i < n {
            let xi = *px.add(i);
            let eta = (if SLOPE { a + b * xi } else { a + xi }).clamp(-700.0, 100.0);
            let vn = *pw.add(i) * eta.exp();
            s0 += vn;
            if SLOPE {
                let vx = vn * xi;
                s1 += vx;
                s2 += vx * xi;
            }
            i += 1;
        }
        (s0, s1, s2)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fill_binary_step0_avx2(
        x_g: &[f64],
        a_i: f64,
        a_s: f64,
        b_s: f64,
        l1p_i: &mut [f64],
        p_i: &mut [f64],
        l1p_s: &mut [f64],
        p_s: &mut [f64],
    ) {
        let n = x_g.len();
        let px = x_g.as_ptr();
        let pli = l1p_i.as_mut_ptr();
        let ppi = p_i.as_mut_ptr();
        let pls = l1p_s.as_mut_ptr();
        let pps = p_s.as_mut_ptr();
        let vai = _mm256_set1_pd(a_i);
        let vas = _mm256_set1_pd(a_s);
        let vbs = _mm256_set1_pd(b_s);
        let vzero = _mm256_setzero_pd();
        let vone = _mm256_set1_pd(1.0);
        let vsmall = _mm256_set1_pd(1e-2);
        let vneg708 = _mm256_set1_pd(-708.0);
        let vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
        let vsign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));

        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let xi = _mm256_loadu_pd(px.add(i));
            // Intercept
            let eta1 = _mm256_add_pd(vai, xi);
            let neg_abs1 = _mm256_xor_pd(_mm256_and_pd(eta1, vabs_mask), vsign_mask);
            let e1 = _mm256_and_pd(
                fast_exp_pd(_mm256_max_pd(neg_abs1, vneg708)),
                _mm256_cmp_pd::<_CMP_GT_OQ>(neg_abs1, vneg708),
            );
            let inv1 = _mm256_div_pd(vone, _mm256_add_pd(vone, e1));
            let p1 = _mm256_blendv_pd(
                inv1,
                _mm256_mul_pd(e1, inv1),
                _mm256_cmp_pd::<_CMP_LT_OQ>(eta1, vzero),
            );
            let ln1 = _mm256_blendv_pd(
                fast_ln_pd(_mm256_add_pd(vone, e1)),
                fast_ln1p_small_pd(e1),
                _mm256_cmp_pd::<_CMP_LT_OQ>(e1, vsmall),
            );
            _mm256_storeu_pd(pli.add(i), _mm256_add_pd(_mm256_max_pd(eta1, vzero), ln1));
            _mm256_storeu_pd(ppi.add(i), p1);

            // Slope
            let eta2 = _mm256_fmadd_pd(vbs, xi, vas);
            let neg_abs2 = _mm256_xor_pd(_mm256_and_pd(eta2, vabs_mask), vsign_mask);
            let e2 = _mm256_and_pd(
                fast_exp_pd(_mm256_max_pd(neg_abs2, vneg708)),
                _mm256_cmp_pd::<_CMP_GT_OQ>(neg_abs2, vneg708),
            );
            let inv2 = _mm256_div_pd(vone, _mm256_add_pd(vone, e2));
            let p2 = _mm256_blendv_pd(
                inv2,
                _mm256_mul_pd(e2, inv2),
                _mm256_cmp_pd::<_CMP_LT_OQ>(eta2, vzero),
            );
            let ln2 = _mm256_blendv_pd(
                fast_ln_pd(_mm256_add_pd(vone, e2)),
                fast_ln1p_small_pd(e2),
                _mm256_cmp_pd::<_CMP_LT_OQ>(e2, vsmall),
            );
            _mm256_storeu_pd(pls.add(i), _mm256_add_pd(_mm256_max_pd(eta2, vzero), ln2));
            _mm256_storeu_pd(pps.add(i), p2);
            i += 4;
        }
        while i < n {
            let xi = *px.add(i);
            let (l1, p1) = super::log1pexp_and_sigmoid(a_i + xi);
            let (l2, p2) = super::log1pexp_and_sigmoid(a_s + b_s * xi);
            *pli.add(i) = l1;
            *ppi.add(i) = p1;
            *pls.add(i) = l2;
            *pps.add(i) = p2;
            i += 1;
        }
    }

    /// Fused 4-replicate L2-blocked reverse scan reading 4-byte-interleaved `counts4: &[u32]`.
    /// Caller guarantees every `to_usize(person[g]) < counts4.len()` for `lo <= g < hi` and `y` in `{0.0, 1.0}`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scan_binary_no_ties_packed4_block_avx2<
        P: Copy,
        const HAS_LL: bool,
        const SAME_RISK: bool,
    >(
        counts4: &[u32],
        person: &[P],
        to_usize: impl Fn(P) -> usize,
        spec: &super::BinaryView<'_>,
        logloss: &[f64],
        lo: usize,
        hi: usize,
        packed0: &mut [u8],
        packed1: &mut [u8],
        packed2: &mut [u8],
        packed3: &mut [u8],
        scans: &mut [super::BinaryScanState; 4],
    ) {
        assert!(
            hi <= person.len()
                && hi <= spec.y.len()
                && hi <= spec.risk.len()
                && (SAME_RISK || hi <= spec.risk_g.len())
                && hi <= packed0.len()
                && hi <= packed1.len()
                && hi <= packed2.len()
                && hi <= packed3.len()
                && (!HAS_LL || hi <= logloss.len())
        );
        let p_counts4 = counts4.as_ptr();
        let p_person = person.as_ptr();
        let risk = spec.risk.as_ptr();
        let y = spec.y.as_ptr();
        let risk_g = spec.risk_g.as_ptr();
        let p_ll = logloss.as_ptr();
        let p0 = packed0.as_mut_ptr();
        let p1 = packed1.as_mut_ptr();
        let p2 = packed2.as_mut_ptr();
        let p3 = packed3.as_mut_ptr();

        let vone = _mm256_set1_pd(1.0);
        let vzero_i = _mm_setzero_si128();
        let mut occ_i = _mm_setzero_si128();
        let mut total_v = _mm256_set_pd(
            scans[3].total,
            scans[2].total,
            scans[1].total,
            scans[0].total,
        );
        let mut expected_v = _mm256_set_pd(
            scans[3].expected,
            scans[2].expected,
            scans[1].expected,
            scans[0].expected,
        );
        let mut squared_v = _mm256_set_pd(
            scans[3].squared,
            scans[2].squared,
            scans[1].squared,
            scans[0].squared,
        );
        let mut ll_v = _mm256_set_pd(
            scans[3].ll_sum,
            scans[2].ll_sum,
            scans[1].ll_sum,
            scans[0].ll_sum,
        );
        let mut tp_v = _mm256_set_pd(scans[3].tp, scans[2].tp, scans[1].tp, scans[0].tp);
        let mut ap_sum_v = _mm256_set_pd(
            scans[3].ap_sum,
            scans[2].ap_sum,
            scans[1].ap_sum,
            scans[0].ap_sum,
        );
        let mut above_v = _mm256_set_pd(
            scans[3].above,
            scans[2].above,
            scans[1].above,
            scans[0].above,
        );
        let mut sum_above_v = _mm256_set_pd(
            scans[3].sum_above,
            scans[2].sum_above,
            scans[1].sum_above,
            scans[0].sum_above,
        );
        let mut max_w_u32 = 0_u32;

        macro_rules! scan_row {
            ($g:expr) => {{
                let g = $g;
                let pid = to_usize(*p_person.add(g));
                debug_assert!(pid < counts4.len());
                let raw4 = *p_counts4.add(pid);
                max_w_u32 |= raw4;
                let w_i32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw4 as i32));
                occ_i = _mm_sub_epi32(occ_i, _mm_cmpgt_epi32(w_i32, vzero_i));
                let vw = _mm256_cvtepi32_pd(w_i32);
                let ri = *risk.add(g);
                let yi = *y.add(g);
                let rg = if SAME_RISK { ri } else { *risk_g.add(g) };
                total_v = _mm256_add_pd(total_v, vw);
                expected_v = _mm256_fmadd_pd(vw, _mm256_set1_pd(rg), expected_v);
                if HAS_LL {
                    ll_v = _mm256_fmadd_pd(vw, _mm256_set1_pd(*p_ll.add(g)), ll_v);
                }
                let base4 = raw4 & 0x7F7F_7F7F;
                if yi == 0.0 {
                    *p0.add(g) = base4 as u8;
                    *p1.add(g) = (base4 >> 8) as u8;
                    *p2.add(g) = (base4 >> 16) as u8;
                    *p3.add(g) = (base4 >> 24) as u8;
                    squared_v = _mm256_fmadd_pd(vw, _mm256_set1_pd(ri * ri), squared_v);
                    above_v = _mm256_add_pd(above_v, vw);
                } else {
                    let packed4 = base4 | 0x8080_8080;
                    *p0.add(g) = packed4 as u8;
                    *p1.add(g) = (packed4 >> 8) as u8;
                    *p2.add(g) = (packed4 >> 16) as u8;
                    *p3.add(g) = (packed4 >> 24) as u8;
                    let diff = ri - 1.0;
                    squared_v = _mm256_fmadd_pd(vw, _mm256_set1_pd(diff * diff), squared_v);
                    tp_v = _mm256_add_pd(tp_v, vw);
                    sum_above_v = _mm256_fmadd_pd(vw, above_v, sum_above_v);
                    let safe_tot = _mm256_max_pd(total_v, vone);
                    ap_sum_v = _mm256_fmadd_pd(vw, _mm256_div_pd(tp_v, safe_tot), ap_sum_v);
                }
            }};
        }

        const PF_DIST: usize = 16;
        let pf_lo = lo.saturating_add(PF_DIST).min(hi);
        for g in (pf_lo..hi).rev() {
            let pf_pid = to_usize(*p_person.add(g - PF_DIST));
            debug_assert!(pf_pid < counts4.len());
            _mm_prefetch(p_counts4.add(pf_pid) as *const i8, _MM_HINT_T0);
            scan_row!(g);
        }
        for g in (lo..pf_lo).rev() {
            scan_row!(g);
        }

        let mut occ_arr = [0_i32; 4];
        let mut total_arr = [0.0_f64; 4];
        let mut expected_arr = [0.0_f64; 4];
        let mut squared_arr = [0.0_f64; 4];
        let mut ll_arr = [0.0_f64; 4];
        let mut tp_arr = [0.0_f64; 4];
        let mut ap_arr = [0.0_f64; 4];
        let mut above_arr = [0.0_f64; 4];
        let mut sum_above_arr = [0.0_f64; 4];
        _mm_storeu_si128(occ_arr.as_mut_ptr() as *mut __m128i, occ_i);
        _mm256_storeu_pd(total_arr.as_mut_ptr(), total_v);
        _mm256_storeu_pd(expected_arr.as_mut_ptr(), expected_v);
        _mm256_storeu_pd(squared_arr.as_mut_ptr(), squared_v);
        _mm256_storeu_pd(ll_arr.as_mut_ptr(), ll_v);
        _mm256_storeu_pd(tp_arr.as_mut_ptr(), tp_v);
        _mm256_storeu_pd(ap_arr.as_mut_ptr(), ap_sum_v);
        _mm256_storeu_pd(above_arr.as_mut_ptr(), above_v);
        _mm256_storeu_pd(sum_above_arr.as_mut_ptr(), sum_above_v);
        for t in 0..4 {
            scans[t].occ += occ_arr[t] as usize;
            scans[t].total = total_arr[t];
            scans[t].n_pos = tp_arr[t];
            scans[t].expected = expected_arr[t];
            scans[t].squared = squared_arr[t];
            scans[t].ll_sum = ll_arr[t];
            scans[t].tp = tp_arr[t];
            scans[t].ap_sum = ap_arr[t];
            scans[t].above = above_arr[t];
            scans[t].sum_above = sum_above_arr[t];
            scans[t].max_w |= (max_w_u32 >> (8 * t)) as u8;
        }
    }
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[allow(clippy::incompatible_msrv)]
mod avx512 {
    use std::arch::x86_64::*;

    use super::{fast_expm1_2_t, fast_ln1p_small_t, fmadd, Step0Moments};

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fast_ln1p_small_pd(u: __m512d) -> __m512d {
        let p = _mm512_fmadd_pd(_mm512_set1_pd(-0.125), u, _mm512_set1_pd(1.0 / 7.0));
        let p = _mm512_fmadd_pd(u, p, _mm512_set1_pd(-1.0 / 6.0));
        let p = _mm512_fmadd_pd(u, p, _mm512_set1_pd(0.2));
        let p = _mm512_fmadd_pd(u, p, _mm512_set1_pd(-0.25));
        let p = _mm512_fmadd_pd(u, p, _mm512_set1_pd(1.0 / 3.0));
        let p = _mm512_fmadd_pd(u, p, _mm512_set1_pd(-0.5));
        let p = _mm512_fmadd_pd(u, p, _mm512_set1_pd(1.0));
        _mm512_mul_pd(u, p)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fast_expm1_half_pd(z: __m512d) -> __m512d {
        const INV_14: f64 = 1.0 / 87_178_291_200.0;
        const INV_13: f64 = 1.0 / 6_227_020_800.0;
        const INV_12: f64 = 1.0 / 479_001_600.0;
        const INV_11: f64 = 1.0 / 39_916_800.0;
        const INV_10: f64 = 1.0 / 3_628_800.0;
        const INV_9: f64 = 1.0 / 362_880.0;
        const INV_8: f64 = 1.0 / 40_320.0;
        const INV_7: f64 = 1.0 / 5_040.0;
        const INV_6: f64 = 1.0 / 720.0;
        const INV_5: f64 = 1.0 / 120.0;
        const INV_4: f64 = 1.0 / 24.0;
        const INV_3: f64 = 1.0 / 6.0;
        let p = _mm512_fmadd_pd(z, _mm512_set1_pd(INV_14), _mm512_set1_pd(INV_13));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_12));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_11));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_10));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_9));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_8));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_7));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_6));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_5));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_4));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(INV_3));
        let p = _mm512_fmadd_pd(z, p, _mm512_set1_pd(0.5));
        _mm512_mul_pd(z, _mm512_fmadd_pd(z, p, _mm512_set1_pd(1.0)))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fast_expm1_2_pd(z: __m512d) -> __m512d {
        let vtwo = _mm512_set1_pd(2.0);
        let e4 = fast_expm1_half_pd(_mm512_mul_pd(_mm512_set1_pd(0.25), z));
        let e2 = _mm512_mul_pd(e4, _mm512_add_pd(vtwo, e4));
        _mm512_mul_pd(e2, _mm512_add_pd(vtwo, e2))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn dot_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm512_setzero_pd();
        let mut acc1 = _mm512_setzero_pd();
        let mut acc2 = _mm512_setzero_pd();
        let mut acc3 = _mm512_setzero_pd();
        let mut i = 0usize;
        let full32 = n & !31;
        while i < full32 {
            acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(pa.add(i)), _mm512_loadu_pd(pb.add(i)), acc0);
            acc1 = _mm512_fmadd_pd(
                _mm512_loadu_pd(pa.add(i + 8)),
                _mm512_loadu_pd(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm512_fmadd_pd(
                _mm512_loadu_pd(pa.add(i + 16)),
                _mm512_loadu_pd(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm512_fmadd_pd(
                _mm512_loadu_pd(pa.add(i + 24)),
                _mm512_loadu_pd(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        let full8 = n & !7;
        while i < full8 {
            acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(pa.add(i)), _mm512_loadu_pd(pb.add(i)), acc0);
            i += 8;
        }
        let mut sum =
            _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3)));
        while i < n {
            sum = fmadd::<true>(*pa.add(i), *pb.add(i), sum);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn dot_batch8_f64_u8_avx512(a: &[f64], b_rows: &[&[u8]], out: &mut [f64]) {
        let m = b_rows.len().min(out.len());
        if m == 0 {
            return;
        }
        let mut n = a.len();
        for row in &b_rows[..m] {
            n = n.min(row.len());
        }
        let pa = a.as_ptr();
        let full8 = n & !7;

        if m == 8 {
            let p0 = b_rows[0].as_ptr();
            let p1 = b_rows[1].as_ptr();
            let p2 = b_rows[2].as_ptr();
            let p3 = b_rows[3].as_ptr();
            let p4 = b_rows[4].as_ptr();
            let p5 = b_rows[5].as_ptr();
            let p6 = b_rows[6].as_ptr();
            let p7 = b_rows[7].as_ptr();
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut acc2 = _mm512_setzero_pd();
            let mut acc3 = _mm512_setzero_pd();
            let mut acc4 = _mm512_setzero_pd();
            let mut acc5 = _mm512_setzero_pd();
            let mut acc6 = _mm512_setzero_pd();
            let mut acc7 = _mm512_setzero_pd();

            macro_rules! fmadd_u8_8 {
                ($va:expr, $ptr:expr, $idx:expr, $acc:ident) => {{
                    let raw = ($ptr.add($idx) as *const i64).read_unaligned();
                    let vf = _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(raw)));
                    $acc = _mm512_fmadd_pd($va, vf, $acc);
                }};
            }

            let mut i = 0usize;
            while i < full8 {
                let va = _mm512_loadu_pd(pa.add(i));
                fmadd_u8_8!(va, p0, i, acc0);
                fmadd_u8_8!(va, p1, i, acc1);
                fmadd_u8_8!(va, p2, i, acc2);
                fmadd_u8_8!(va, p3, i, acc3);
                fmadd_u8_8!(va, p4, i, acc4);
                fmadd_u8_8!(va, p5, i, acc5);
                fmadd_u8_8!(va, p6, i, acc6);
                fmadd_u8_8!(va, p7, i, acc7);
                i += 8;
            }
            out[0] = _mm512_reduce_add_pd(acc0);
            out[1] = _mm512_reduce_add_pd(acc1);
            out[2] = _mm512_reduce_add_pd(acc2);
            out[3] = _mm512_reduce_add_pd(acc3);
            out[4] = _mm512_reduce_add_pd(acc4);
            out[5] = _mm512_reduce_add_pd(acc5);
            out[6] = _mm512_reduce_add_pd(acc6);
            out[7] = _mm512_reduce_add_pd(acc7);
            while i < n {
                let av = *pa.add(i);
                out[0] = fmadd::<true>(av, f64::from(*p0.add(i)), out[0]);
                out[1] = fmadd::<true>(av, f64::from(*p1.add(i)), out[1]);
                out[2] = fmadd::<true>(av, f64::from(*p2.add(i)), out[2]);
                out[3] = fmadd::<true>(av, f64::from(*p3.add(i)), out[3]);
                out[4] = fmadd::<true>(av, f64::from(*p4.add(i)), out[4]);
                out[5] = fmadd::<true>(av, f64::from(*p5.add(i)), out[5]);
                out[6] = fmadd::<true>(av, f64::from(*p6.add(i)), out[6]);
                out[7] = fmadd::<true>(av, f64::from(*p7.add(i)), out[7]);
                i += 1;
            }
            return;
        }

        if m == 4 {
            let p0 = b_rows[0].as_ptr();
            let p1 = b_rows[1].as_ptr();
            let p2 = b_rows[2].as_ptr();
            let p3 = b_rows[3].as_ptr();
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut acc2 = _mm512_setzero_pd();
            let mut acc3 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i < full8 {
                let va = _mm512_loadu_pd(pa.add(i));
                let r0 = (p0.add(i) as *const i64).read_unaligned();
                let r1 = (p1.add(i) as *const i64).read_unaligned();
                let r2 = (p2.add(i) as *const i64).read_unaligned();
                let r3 = (p3.add(i) as *const i64).read_unaligned();
                acc0 = _mm512_fmadd_pd(va, _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(r0))), acc0);
                acc1 = _mm512_fmadd_pd(va, _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(r1))), acc1);
                acc2 = _mm512_fmadd_pd(va, _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(r2))), acc2);
                acc3 = _mm512_fmadd_pd(va, _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(r3))), acc3);
                i += 8;
            }
            out[0] = _mm512_reduce_add_pd(acc0);
            out[1] = _mm512_reduce_add_pd(acc1);
            out[2] = _mm512_reduce_add_pd(acc2);
            out[3] = _mm512_reduce_add_pd(acc3);
            while i < n {
                let av = *pa.add(i);
                out[0] = fmadd::<true>(av, f64::from(*p0.add(i)), out[0]);
                out[1] = fmadd::<true>(av, f64::from(*p1.add(i)), out[1]);
                out[2] = fmadd::<true>(av, f64::from(*p2.add(i)), out[2]);
                out[3] = fmadd::<true>(av, f64::from(*p3.add(i)), out[3]);
                i += 1;
            }
            return;
        }

        let mut accs = [_mm512_setzero_pd(); 8];
        let mut ptrs = [std::ptr::null::<u8>(); 8];
        for k in 0..m {
            ptrs[k] = b_rows[k].as_ptr();
        }
        let mut i = 0usize;
        while i < full8 {
            let va = _mm512_loadu_pd(pa.add(i));
            for k in 0..m {
                let raw = (ptrs[k].add(i) as *const i64).read_unaligned();
                let vf = _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(raw)));
                accs[k] = _mm512_fmadd_pd(va, vf, accs[k]);
            }
            i += 8;
        }
        for k in 0..m {
            out[k] = _mm512_reduce_add_pd(accs[k]);
        }
        while i < n {
            let av = *pa.add(i);
            for k in 0..m {
                out[k] = fmadd::<true>(av, f64::from(*ptrs[k].add(i)), out[k]);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn dot_batch8_f64_f64_avx512(a: &[f64], b_rows: &[&[f64]], out: &mut [f64]) {
        let m = b_rows.len().min(out.len());
        if m == 0 {
            return;
        }
        let mut n = a.len();
        for row in &b_rows[..m] {
            n = n.min(row.len());
        }
        let pa = a.as_ptr();
        let full8 = n & !7;

        if m == 8 {
            let p0 = b_rows[0].as_ptr();
            let p1 = b_rows[1].as_ptr();
            let p2 = b_rows[2].as_ptr();
            let p3 = b_rows[3].as_ptr();
            let p4 = b_rows[4].as_ptr();
            let p5 = b_rows[5].as_ptr();
            let p6 = b_rows[6].as_ptr();
            let p7 = b_rows[7].as_ptr();
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut acc2 = _mm512_setzero_pd();
            let mut acc3 = _mm512_setzero_pd();
            let mut acc4 = _mm512_setzero_pd();
            let mut acc5 = _mm512_setzero_pd();
            let mut acc6 = _mm512_setzero_pd();
            let mut acc7 = _mm512_setzero_pd();

            let mut i = 0usize;
            while i < full8 {
                let va = _mm512_loadu_pd(pa.add(i));
                acc0 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p0.add(i)), acc0);
                acc1 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p1.add(i)), acc1);
                acc2 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p2.add(i)), acc2);
                acc3 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p3.add(i)), acc3);
                acc4 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p4.add(i)), acc4);
                acc5 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p5.add(i)), acc5);
                acc6 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p6.add(i)), acc6);
                acc7 = _mm512_fmadd_pd(va, _mm512_loadu_pd(p7.add(i)), acc7);
                i += 8;
            }
            out[0] = _mm512_reduce_add_pd(acc0);
            out[1] = _mm512_reduce_add_pd(acc1);
            out[2] = _mm512_reduce_add_pd(acc2);
            out[3] = _mm512_reduce_add_pd(acc3);
            out[4] = _mm512_reduce_add_pd(acc4);
            out[5] = _mm512_reduce_add_pd(acc5);
            out[6] = _mm512_reduce_add_pd(acc6);
            out[7] = _mm512_reduce_add_pd(acc7);
            while i < n {
                let av = *pa.add(i);
                out[0] = fmadd::<true>(av, *p0.add(i), out[0]);
                out[1] = fmadd::<true>(av, *p1.add(i), out[1]);
                out[2] = fmadd::<true>(av, *p2.add(i), out[2]);
                out[3] = fmadd::<true>(av, *p3.add(i), out[3]);
                out[4] = fmadd::<true>(av, *p4.add(i), out[4]);
                out[5] = fmadd::<true>(av, *p5.add(i), out[5]);
                out[6] = fmadd::<true>(av, *p6.add(i), out[6]);
                out[7] = fmadd::<true>(av, *p7.add(i), out[7]);
                i += 1;
            }
            return;
        }

        let mut accs = [_mm512_setzero_pd(); 8];
        let mut ptrs = [std::ptr::null::<f64>(); 8];
        for k in 0..m {
            ptrs[k] = b_rows[k].as_ptr();
        }
        let mut i = 0usize;
        while i < full8 {
            let va = _mm512_loadu_pd(pa.add(i));
            for k in 0..m {
                accs[k] = _mm512_fmadd_pd(va, _mm512_loadu_pd(ptrs[k].add(i)), accs[k]);
            }
            i += 8;
        }
        for k in 0..m {
            out[k] = _mm512_reduce_add_pd(accs[k]);
        }
        while i < n {
            let av = *pa.add(i);
            for k in 0..m {
                out[k] = fmadd::<true>(av, *ptrs[k].add(i), out[k]);
            }
            i += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn horizon_brier_expected_avx512<const WRITE_FACTOR: bool>(
        case: &[f64],
        control: &[f64],
        inverse: &[f64],
        w: &[f64],
        risk: &[f64],
        inv_c_h: f64,
        factor: &mut [f64],
        weight: &mut [f64],
        auc_signed: &mut [f64],
    ) -> (f64, f64) {
        let mut n = w
            .len()
            .min(case.len())
            .min(control.len())
            .min(inverse.len())
            .min(risk.len())
            .min(weight.len())
            .min(auc_signed.len());
        if WRITE_FACTOR {
            n = n.min(factor.len());
        }
        let p_case = case.as_ptr();
        let p_ctrl = control.as_ptr();
        let p_inv = inverse.as_ptr();
        let p_w = w.as_ptr();
        let p_risk = risk.as_ptr();
        let p_fac = factor.as_mut_ptr();
        let p_wt = weight.as_mut_ptr();
        let p_auc = auc_signed.as_mut_ptr();

        let v_inv_ch = _mm512_set1_pd(inv_c_h);
        let vone = _mm512_set1_pd(1.0);
        let mut brier_acc = _mm512_setzero_pd();
        let mut exp_acc = _mm512_setzero_pd();
        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let vc = _mm512_loadu_pd(p_case.add(i));
            let vctrl = _mm512_loadu_pd(p_ctrl.add(i));
            let vinv = _mm512_loadu_pd(p_inv.add(i));
            let vw = _mm512_loadu_pd(p_w.add(i));
            let vf = _mm512_fmadd_pd(vc, vinv, _mm512_mul_pd(vctrl, v_inv_ch));
            let vwt = _mm512_mul_pd(vw, vf);
            if WRITE_FACTOR {
                _mm512_storeu_pd(p_fac.add(i), vf);
            }
            _mm512_storeu_pd(p_wt.add(i), vwt);
            let vauc = _mm512_fmsub_pd(vwt, vc, _mm512_mul_pd(vw, vctrl));
            _mm512_storeu_pd(p_auc.add(i), vauc);
            let vr = _mm512_loadu_pd(p_risk.add(i));
            let v1mr = _mm512_sub_pd(vone, vr);
            let vbs = _mm512_fmadd_pd(
                vc,
                _mm512_mul_pd(v1mr, v1mr),
                _mm512_mul_pd(vctrl, _mm512_mul_pd(vr, vr)),
            );
            brier_acc = _mm512_fmadd_pd(vwt, vbs, brier_acc);
            exp_acc = _mm512_fmadd_pd(vw, vr, exp_acc);
            i += 8;
        }
        let mut brier_num = _mm512_reduce_add_pd(brier_acc);
        let mut expected = _mm512_reduce_add_pd(exp_acc);
        while i < n {
            let c = *p_case.add(i);
            let ctrl = *p_ctrl.add(i);
            let f = fmadd::<true>(c, *p_inv.add(i), ctrl * inv_c_h);
            let wi = *p_w.add(i);
            let wt = wi * f;
            if WRITE_FACTOR {
                *p_fac.add(i) = f;
            }
            *p_wt.add(i) = wt;
            *p_auc.add(i) = wt * c - wi * ctrl;
            let r = *p_risk.add(i);
            let omr = 1.0 - r;
            let bs = c * (omr * omr) + ctrl * (r * r);
            brier_num = fmadd::<true>(wt, bs, brier_num);
            expected = fmadd::<true>(wi, r, expected);
            i += 1;
        }
        (brier_num, expected)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn binary_intercept_small_avx512(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_pi: &[f64],
        occ_l1pi: &[f64],
        a: f64,
        k: f64,
        km1: f64,
    ) -> (f64, f64, f64) {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_pi.len())
            .min(occ_l1pi.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let ppi = occ_pi.as_ptr();
        let pl1 = occ_l1pi.as_ptr();

        let va = _mm512_set1_pd(a);
        let vk = _mm512_set1_pd(k);
        let vkm1 = _mm512_set1_pd(km1);
        let vone = _mm512_set1_pd(1.0);
        let mut ll_a = _mm512_setzero_pd();
        let mut g_a = _mm512_setzero_pd();
        let mut h_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let ni = _mm512_loadu_pd(pn.add(i));
            let pi_y = _mm512_loadu_pd(ppos.add(i));
            let p0 = _mm512_loadu_pd(ppi.add(i));
            let u = _mm512_mul_pd(vkm1, p0);
            let p = _mm512_div_pd(_mm512_mul_pd(vk, p0), _mm512_add_pd(vone, u));
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm512_add_pd(va, _mm512_loadu_pd(px.add(i)));
            let ni_p = _mm512_mul_pd(ni, p);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g_a = _mm512_add_pd(g_a, _mm512_sub_pd(pi_y, ni_p));
            h_a = _mm512_fmadd_pd(ni_p, _mm512_sub_pd(vone, p), h_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut grad = _mm512_reduce_add_pd(g_a);
        let mut hess = _mm512_reduce_add_pd(h_a);
        while i < n {
            let ni = *pn.add(i);
            let pi_y = *ppos.add(i);
            let p0 = *ppi.add(i);
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = a + *px.add(i);
            let ni_p = ni * p;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            grad += pi_y - ni_p;
            hess = fmadd::<true>(ni_p, 1.0 - p, hess);
            i += 1;
        }
        (ll, grad, hess)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn binary_slope_small_avx512(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_ps: &[f64],
        occ_l1ps: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_ps.len())
            .min(occ_l1ps.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let pps = occ_ps.as_ptr();
        let pl1 = occ_l1ps.as_ptr();

        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vda = _mm512_set1_pd(da);
        let vdb = _mm512_set1_pd(db);
        let vone = _mm512_set1_pd(1.0);
        let mut ll_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let ni = _mm512_loadu_pd(pn.add(i));
            let pi_y = _mm512_loadu_pd(ppos.add(i));
            let xi = _mm512_loadu_pd(px.add(i));
            let p0 = _mm512_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm512_fmadd_pd(vdb, xi, vda));
            let k = _mm512_add_pd(vone, km1);
            let u = _mm512_mul_pd(km1, p0);
            let p = _mm512_div_pd(_mm512_mul_pd(k, p0), _mm512_add_pd(vone, u));
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm512_fmadd_pd(vb, xi, va);
            let ni_p = _mm512_mul_pd(ni, p);
            let r = _mm512_sub_pd(pi_y, ni_p);
            let v = _mm512_mul_pd(ni_p, _mm512_sub_pd(vone, p));
            let vx = _mm512_mul_pd(v, xi);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm512_add_pd(g0_a, r);
            g1_a = _mm512_fmadd_pd(r, xi, g1_a);
            h00_a = _mm512_add_pd(h00_a, v);
            h01_a = _mm512_add_pd(h01_a, vx);
            h11_a = _mm512_fmadd_pd(vx, xi, h11_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut g0 = _mm512_reduce_add_pd(g0_a);
        let mut g1 = _mm512_reduce_add_pd(g1_a);
        let mut h00 = _mm512_reduce_add_pd(h00_a);
        let mut h01 = _mm512_reduce_add_pd(h01_a);
        let mut h11 = _mm512_reduce_add_pd(h11_a);
        while i < n {
            let ni = *pn.add(i);
            let pi_y = *ppos.add(i);
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn binary_slope_mid_avx512(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_ps: &[f64],
        occ_l1ps: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_ps.len())
            .min(occ_l1ps.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let pps = occ_ps.as_ptr();
        let pl1 = occ_l1ps.as_ptr();

        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vda = _mm512_set1_pd(da);
        let vdb = _mm512_set1_pd(db);
        let vone = _mm512_set1_pd(1.0);
        let v002 = _mm512_set1_pd(0.02);
        let sign_mask = _mm512_set1_pd(-0.0);
        let mut ll_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let ni = _mm512_loadu_pd(pn.add(i));
            let pi_y = _mm512_loadu_pd(ppos.add(i));
            let xi = _mm512_loadu_pd(px.add(i));
            let p0 = _mm512_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm512_fmadd_pd(vdb, xi, vda));
            let k = _mm512_add_pd(vone, km1);
            let u = _mm512_mul_pd(km1, p0);
            let one_plus_u = _mm512_add_pd(vone, u);
            let p = _mm512_div_pd(_mm512_mul_pd(k, p0), one_plus_u);
            let abs_u = _mm512_andnot_pd(sign_mask, u);
            let le_002 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(abs_u, v002);
            let ln1p_u = if le_002 == 0xFF {
                fast_ln1p_small_pd(u)
            } else {
                _mm512_mask_blend_pd(le_002, fast_ln_pd(one_plus_u), fast_ln1p_small_pd(u))
            };
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), ln1p_u);
            let eta = _mm512_fmadd_pd(vb, xi, va);
            let ni_p = _mm512_mul_pd(ni, p);
            let r = _mm512_sub_pd(pi_y, ni_p);
            let v = _mm512_mul_pd(ni_p, _mm512_sub_pd(vone, p));
            let vx = _mm512_mul_pd(v, xi);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm512_add_pd(g0_a, r);
            g1_a = _mm512_fmadd_pd(r, xi, g1_a);
            h00_a = _mm512_add_pd(h00_a, v);
            h01_a = _mm512_add_pd(h01_a, vx);
            h11_a = _mm512_fmadd_pd(vx, xi, h11_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut g0 = _mm512_reduce_add_pd(g0_a);
        let mut g1 = _mm512_reduce_add_pd(g1_a);
        let mut h00 = _mm512_reduce_add_pd(h00_a);
        let mut h01 = _mm512_reduce_add_pd(h01_a);
        let mut h11 = _mm512_reduce_add_pd(h11_a);
        while i < n {
            let ni = *pn.add(i);
            let pi_y = *ppos.add(i);
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i)
                + if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<true>(u)
                } else {
                    u.ln_1p()
                };
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn binary_step0_moments_avx512(
        occ_n: &[f64],
        occ_pos: &[f64],
        occ_x: &[f64],
        occ_pi: &[f64],
        occ_l1pi: &[f64],
        occ_ps: &[f64],
        occ_l1ps: &[f64],
        start_i: f64,
        start_sa: f64,
        start_sb: f64,
    ) -> Step0Moments {
        let n = occ_n
            .len()
            .min(occ_pos.len())
            .min(occ_x.len())
            .min(occ_pi.len())
            .min(occ_l1pi.len())
            .min(occ_ps.len())
            .min(occ_l1ps.len());
        let pn = occ_n.as_ptr();
        let ppos = occ_pos.as_ptr();
        let px = occ_x.as_ptr();
        let ppi = occ_pi.as_ptr();
        let pl1i = occ_l1pi.as_ptr();
        let pps = occ_ps.as_ptr();
        let pl1s = occ_l1ps.as_ptr();

        let vsi = _mm512_set1_pd(start_i);
        let vsa = _mm512_set1_pd(start_sa);
        let vsb = _mm512_set1_pd(start_sb);
        let vone = _mm512_set1_pd(1.0);
        let mut lli_a = _mm512_setzero_pd();
        let mut gi_a = _mm512_setzero_pd();
        let mut hi_a = _mm512_setzero_pd();
        let mut lls_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let tot = _mm512_loadu_pd(pn.add(i));
            let pg = _mm512_loadu_pd(ppos.add(i));
            let xg = _mm512_loadu_pd(px.add(i));

            let p_i = _mm512_loadu_pd(ppi.add(i));
            let l1p_i = _mm512_loadu_pd(pl1i.add(i));
            let eta_i = _mm512_add_pd(vsi, xg);
            let tot_pi = _mm512_mul_pd(tot, p_i);
            lli_a = _mm512_fnmadd_pd(tot, l1p_i, _mm512_fmadd_pd(pg, eta_i, lli_a));
            gi_a = _mm512_add_pd(gi_a, _mm512_sub_pd(pg, tot_pi));
            hi_a = _mm512_fmadd_pd(tot_pi, _mm512_sub_pd(vone, p_i), hi_a);

            let p_s = _mm512_loadu_pd(pps.add(i));
            let l1p_s = _mm512_loadu_pd(pl1s.add(i));
            let eta_s = _mm512_fmadd_pd(vsb, xg, vsa);
            let tot_ps = _mm512_mul_pd(tot, p_s);
            let res_s = _mm512_sub_pd(pg, tot_ps);
            let var_s = _mm512_mul_pd(tot_ps, _mm512_sub_pd(vone, p_s));
            let vx = _mm512_mul_pd(var_s, xg);
            lls_a = _mm512_fnmadd_pd(tot, l1p_s, _mm512_fmadd_pd(pg, eta_s, lls_a));
            g0_a = _mm512_add_pd(g0_a, res_s);
            g1_a = _mm512_fmadd_pd(res_s, xg, g1_a);
            h00_a = _mm512_add_pd(h00_a, var_s);
            h01_a = _mm512_add_pd(h01_a, vx);
            h11_a = _mm512_fmadd_pd(vx, xg, h11_a);
            i += 8;
        }
        let mut ll_i = _mm512_reduce_add_pd(lli_a);
        let mut grad_i = _mm512_reduce_add_pd(gi_a);
        let mut hess_i = _mm512_reduce_add_pd(hi_a);
        let mut ll_s = _mm512_reduce_add_pd(lls_a);
        let mut g0_s = _mm512_reduce_add_pd(g0_a);
        let mut g1_s = _mm512_reduce_add_pd(g1_a);
        let mut h00_s = _mm512_reduce_add_pd(h00_a);
        let mut h01_s = _mm512_reduce_add_pd(h01_a);
        let mut h11_s = _mm512_reduce_add_pd(h11_a);
        while i < n {
            let tot = *pn.add(i);
            let pg = *ppos.add(i);
            let xg = *px.add(i);
            let p_i = *ppi.add(i);
            let l1p_i = *pl1i.add(i);
            let eta_i = start_i + xg;
            let tot_pi = tot * p_i;
            ll_i = fmadd::<true>(pg, eta_i, ll_i) - tot * l1p_i;
            grad_i += pg - tot_pi;
            hess_i = fmadd::<true>(tot_pi, 1.0 - p_i, hess_i);

            let p_s = *pps.add(i);
            let l1p_s = *pl1s.add(i);
            let eta_s = fmadd::<true>(start_sb, xg, start_sa);
            let tot_ps = tot * p_s;
            let res_s = pg - tot_ps;
            let var_s = tot_ps * (1.0 - p_s);
            let vx = var_s * xg;
            ll_s = fmadd::<true>(pg, eta_s, ll_s) - tot * l1p_s;
            g0_s += res_s;
            g1_s = fmadd::<true>(res_s, xg, g1_s);
            h00_s += var_s;
            h01_s += vx;
            h11_s = fmadd::<true>(vx, xg, h11_s);
            i += 1;
        }
        ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")]
    pub(super) unsafe fn binary_step0_moments_packed_avx512(
        packed_wy: &[u8],
        x_g: &[f64],
        p_i_g: &[f64],
        l1p_i_g: &[f64],
        p_s_g: &[f64],
        l1p_s_g: &[f64],
        start_i: f64,
        start_sa: f64,
        start_sb: f64,
    ) -> Step0Moments {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_i_g.len())
            .min(l1p_i_g.len())
            .min(p_s_g.len())
            .min(l1p_s_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let ppi = p_i_g.as_ptr();
        let pl1i = l1p_i_g.as_ptr();
        let pps = p_s_g.as_ptr();
        let pl1s = l1p_s_g.as_ptr();

        let vsi = _mm512_set1_pd(start_i);
        let vsa = _mm512_set1_pd(start_sa);
        let vsb = _mm512_set1_pd(start_sb);
        let vone = _mm512_set1_pd(1.0);
        let vmask7f = _mm256_set1_epi32(0x7F);
        let mut lli_a = _mm512_setzero_pd();
        let mut gi_a = _mm512_setzero_pd();
        let mut hi_a = _mm512_setzero_pd();
        let mut lls_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw8 = core::ptr::read_unaligned(pwy.add(i) as *const i64);
            let bytes_i32 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw8));
            let tot = _mm512_cvtepi32_pd(_mm256_and_si256(bytes_i32, vmask7f));
            let y_mask = _mm256_movepi32_mask(bytes_i32);
            let pg = _mm512_maskz_mov_pd(y_mask, tot);
            let xg = _mm512_loadu_pd(px.add(i));

            let p_i = _mm512_loadu_pd(ppi.add(i));
            let l1p_i = _mm512_loadu_pd(pl1i.add(i));
            let eta_i = _mm512_add_pd(vsi, xg);
            let tot_pi = _mm512_mul_pd(tot, p_i);
            lli_a = _mm512_fnmadd_pd(tot, l1p_i, _mm512_fmadd_pd(pg, eta_i, lli_a));
            gi_a = _mm512_add_pd(gi_a, _mm512_sub_pd(pg, tot_pi));
            hi_a = _mm512_fmadd_pd(tot_pi, _mm512_sub_pd(vone, p_i), hi_a);

            let p_s = _mm512_loadu_pd(pps.add(i));
            let l1p_s = _mm512_loadu_pd(pl1s.add(i));
            let eta_s = _mm512_fmadd_pd(vsb, xg, vsa);
            let tot_ps = _mm512_mul_pd(tot, p_s);
            let res_s = _mm512_sub_pd(pg, tot_ps);
            let var_s = _mm512_mul_pd(tot_ps, _mm512_sub_pd(vone, p_s));
            let vx = _mm512_mul_pd(var_s, xg);
            lls_a = _mm512_fnmadd_pd(tot, l1p_s, _mm512_fmadd_pd(pg, eta_s, lls_a));
            g0_a = _mm512_add_pd(g0_a, res_s);
            g1_a = _mm512_fmadd_pd(res_s, xg, g1_a);
            h00_a = _mm512_add_pd(h00_a, var_s);
            h01_a = _mm512_add_pd(h01_a, vx);
            h11_a = _mm512_fmadd_pd(vx, xg, h11_a);
            i += 8;
        }
        let mut ll_i = _mm512_reduce_add_pd(lli_a);
        let mut grad_i = _mm512_reduce_add_pd(gi_a);
        let mut hess_i = _mm512_reduce_add_pd(hi_a);
        let mut ll_s = _mm512_reduce_add_pd(lls_a);
        let mut g0_s = _mm512_reduce_add_pd(g0_a);
        let mut g1_s = _mm512_reduce_add_pd(g1_a);
        let mut h00_s = _mm512_reduce_add_pd(h00_a);
        let mut h01_s = _mm512_reduce_add_pd(h01_a);
        let mut h11_s = _mm512_reduce_add_pd(h11_a);
        while i < n {
            let b = *pwy.add(i);
            let tot = f64::from(b & 0x7F);
            let pg = if (b & 0x80) != 0 { tot } else { 0.0 };
            let xg = *px.add(i);
            let p_i = *ppi.add(i);
            let l1p_i = *pl1i.add(i);
            let eta_i = start_i + xg;
            let tot_pi = tot * p_i;
            ll_i = fmadd::<true>(pg, eta_i, ll_i) - tot * l1p_i;
            grad_i += pg - tot_pi;
            hess_i = fmadd::<true>(tot_pi, 1.0 - p_i, hess_i);

            let p_s = *pps.add(i);
            let l1p_s = *pl1s.add(i);
            let eta_s = fmadd::<true>(start_sb, xg, start_sa);
            let tot_ps = tot * p_s;
            let res_s = pg - tot_ps;
            let var_s = tot_ps * (1.0 - p_s);
            let vx = var_s * xg;
            ll_s = fmadd::<true>(pg, eta_s, ll_s) - tot * l1p_s;
            g0_s += res_s;
            g1_s = fmadd::<true>(res_s, xg, g1_s);
            h00_s += var_s;
            h01_s += vx;
            h11_s = fmadd::<true>(vx, xg, h11_s);
            i += 1;
        }
        ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")]
    pub(super) unsafe fn binary_intercept_small_packed_avx512(
        packed_wy: &[u8],
        x_g: &[f64],
        p_i_g: &[f64],
        l1p_i_g: &[f64],
        a: f64,
        k: f64,
        km1: f64,
    ) -> (f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_i_g.len())
            .min(l1p_i_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let ppi = p_i_g.as_ptr();
        let pl1 = l1p_i_g.as_ptr();

        let va = _mm512_set1_pd(a);
        let vk = _mm512_set1_pd(k);
        let vkm1 = _mm512_set1_pd(km1);
        let vone = _mm512_set1_pd(1.0);
        let vmask7f = _mm256_set1_epi32(0x7F);
        let mut ll_a = _mm512_setzero_pd();
        let mut g_a = _mm512_setzero_pd();
        let mut h_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw8 = core::ptr::read_unaligned(pwy.add(i) as *const i64);
            let bytes_i32 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw8));
            let ni = _mm512_cvtepi32_pd(_mm256_and_si256(bytes_i32, vmask7f));
            let y_mask = _mm256_movepi32_mask(bytes_i32);
            let pi_y = _mm512_maskz_mov_pd(y_mask, ni);
            let p0 = _mm512_loadu_pd(ppi.add(i));
            let u = _mm512_mul_pd(vkm1, p0);
            let p = _mm512_div_pd(_mm512_mul_pd(vk, p0), _mm512_add_pd(vone, u));
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm512_add_pd(va, _mm512_loadu_pd(px.add(i)));
            let ni_p = _mm512_mul_pd(ni, p);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g_a = _mm512_add_pd(g_a, _mm512_sub_pd(pi_y, ni_p));
            h_a = _mm512_fmadd_pd(ni_p, _mm512_sub_pd(vone, p), h_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut grad = _mm512_reduce_add_pd(g_a);
        let mut hess = _mm512_reduce_add_pd(h_a);
        while i < n {
            let b = *pwy.add(i);
            let ni = f64::from(b & 0x7F);
            let pi_y = if (b & 0x80) != 0 { ni } else { 0.0 };
            let p0 = *ppi.add(i);
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = a + *px.add(i);
            let ni_p = ni * p;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            grad += pi_y - ni_p;
            hess = fmadd::<true>(ni_p, 1.0 - p, hess);
            i += 1;
        }
        (ll, grad, hess)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")]
    pub(super) unsafe fn binary_slope_small_packed_avx512(
        packed_wy: &[u8],
        x_g: &[f64],
        p_s_g: &[f64],
        l1p_s_g: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_s_g.len())
            .min(l1p_s_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let pps = p_s_g.as_ptr();
        let pl1 = l1p_s_g.as_ptr();

        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vda = _mm512_set1_pd(da);
        let vdb = _mm512_set1_pd(db);
        let vone = _mm512_set1_pd(1.0);
        let vmask7f = _mm256_set1_epi32(0x7F);
        let mut ll_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw8 = core::ptr::read_unaligned(pwy.add(i) as *const i64);
            let bytes_i32 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw8));
            let ni = _mm512_cvtepi32_pd(_mm256_and_si256(bytes_i32, vmask7f));
            let y_mask = _mm256_movepi32_mask(bytes_i32);
            let pi_y = _mm512_maskz_mov_pd(y_mask, ni);
            let xi = _mm512_loadu_pd(px.add(i));
            let p0 = _mm512_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm512_fmadd_pd(vdb, xi, vda));
            let k = _mm512_add_pd(vone, km1);
            let u = _mm512_mul_pd(km1, p0);
            let p = _mm512_div_pd(_mm512_mul_pd(k, p0), _mm512_add_pd(vone, u));
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), fast_ln1p_small_pd(u));
            let eta = _mm512_fmadd_pd(vb, xi, va);
            let ni_p = _mm512_mul_pd(ni, p);
            let r = _mm512_sub_pd(pi_y, ni_p);
            let v = _mm512_mul_pd(ni_p, _mm512_sub_pd(vone, p));
            let vx = _mm512_mul_pd(v, xi);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm512_add_pd(g0_a, r);
            g1_a = _mm512_fmadd_pd(r, xi, g1_a);
            h00_a = _mm512_add_pd(h00_a, v);
            h01_a = _mm512_add_pd(h01_a, vx);
            h11_a = _mm512_fmadd_pd(vx, xi, h11_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut g0 = _mm512_reduce_add_pd(g0_a);
        let mut g1 = _mm512_reduce_add_pd(g1_a);
        let mut h00 = _mm512_reduce_add_pd(h00_a);
        let mut h01 = _mm512_reduce_add_pd(h01_a);
        let mut h11 = _mm512_reduce_add_pd(h11_a);
        while i < n {
            let bv = *pwy.add(i);
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i) + fast_ln1p_small_t::<true>(u);
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")]
    pub(super) unsafe fn binary_intercept_mid_packed_avx512(
        packed_wy: &[u8],
        x_g: &[f64],
        p_i_g: &[f64],
        l1p_i_g: &[f64],
        a: f64,
        k: f64,
        km1: f64,
    ) -> (f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_i_g.len())
            .min(l1p_i_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let ppi = p_i_g.as_ptr();
        let pl1 = l1p_i_g.as_ptr();

        let va = _mm512_set1_pd(a);
        let vk = _mm512_set1_pd(k);
        let vkm1 = _mm512_set1_pd(km1);
        let vone = _mm512_set1_pd(1.0);
        let v002 = _mm512_set1_pd(0.02);
        let sign_mask = _mm512_set1_pd(-0.0);
        let vmask7f = _mm256_set1_epi32(0x7F);
        let mut ll_a = _mm512_setzero_pd();
        let mut g_a = _mm512_setzero_pd();
        let mut h_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw8 = core::ptr::read_unaligned(pwy.add(i) as *const i64);
            let bytes_i32 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw8));
            let ni = _mm512_cvtepi32_pd(_mm256_and_si256(bytes_i32, vmask7f));
            let y_mask = _mm256_movepi32_mask(bytes_i32);
            let pi_y = _mm512_maskz_mov_pd(y_mask, ni);
            let p0 = _mm512_loadu_pd(ppi.add(i));
            let u = _mm512_mul_pd(vkm1, p0);
            let one_plus_u = _mm512_add_pd(vone, u);
            let p = _mm512_div_pd(_mm512_mul_pd(vk, p0), one_plus_u);
            let abs_u = _mm512_andnot_pd(sign_mask, u);
            let le_002 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(abs_u, v002);
            let ln1p_u = if le_002 == 0xFF {
                fast_ln1p_small_pd(u)
            } else {
                _mm512_mask_blend_pd(le_002, fast_ln_pd(one_plus_u), fast_ln1p_small_pd(u))
            };
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), ln1p_u);
            let eta = _mm512_add_pd(va, _mm512_loadu_pd(px.add(i)));
            let ni_p = _mm512_mul_pd(ni, p);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g_a = _mm512_add_pd(g_a, _mm512_sub_pd(pi_y, ni_p));
            h_a = _mm512_fmadd_pd(ni_p, _mm512_sub_pd(vone, p), h_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut grad = _mm512_reduce_add_pd(g_a);
        let mut hess = _mm512_reduce_add_pd(h_a);
        while i < n {
            let b = *pwy.add(i);
            let ni = f64::from(b & 0x7F);
            let pi_y = if (b & 0x80) != 0 { ni } else { 0.0 };
            let p0 = *ppi.add(i);
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = *pl1.add(i)
                + if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<true>(u)
                } else {
                    u.ln_1p()
                };
            let eta = a + *px.add(i);
            let ni_p = ni * p;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            grad += pi_y - ni_p;
            hess = fmadd::<true>(ni_p, 1.0 - p, hess);
            i += 1;
        }
        (ll, grad, hess)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")]
    pub(super) unsafe fn binary_slope_mid_packed_avx512(
        packed_wy: &[u8],
        x_g: &[f64],
        p_s_g: &[f64],
        l1p_s_g: &[f64],
        a: f64,
        b: f64,
        da: f64,
        db: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = packed_wy
            .len()
            .min(x_g.len())
            .min(p_s_g.len())
            .min(l1p_s_g.len());
        let pwy = packed_wy.as_ptr();
        let px = x_g.as_ptr();
        let pps = p_s_g.as_ptr();
        let pl1 = l1p_s_g.as_ptr();

        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vda = _mm512_set1_pd(da);
        let vdb = _mm512_set1_pd(db);
        let vone = _mm512_set1_pd(1.0);
        let v002 = _mm512_set1_pd(0.02);
        let sign_mask = _mm512_set1_pd(-0.0);
        let vmask7f = _mm256_set1_epi32(0x7F);
        let mut ll_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw8 = core::ptr::read_unaligned(pwy.add(i) as *const i64);
            let bytes_i32 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw8));
            let ni = _mm512_cvtepi32_pd(_mm256_and_si256(bytes_i32, vmask7f));
            let y_mask = _mm256_movepi32_mask(bytes_i32);
            let pi_y = _mm512_maskz_mov_pd(y_mask, ni);
            let xi = _mm512_loadu_pd(px.add(i));
            let p0 = _mm512_loadu_pd(pps.add(i));
            let km1 = fast_expm1_2_pd(_mm512_fmadd_pd(vdb, xi, vda));
            let k = _mm512_add_pd(vone, km1);
            let u = _mm512_mul_pd(km1, p0);
            let one_plus_u = _mm512_add_pd(vone, u);
            let p = _mm512_div_pd(_mm512_mul_pd(k, p0), one_plus_u);
            let abs_u = _mm512_andnot_pd(sign_mask, u);
            let le_002 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(abs_u, v002);
            let ln1p_u = if le_002 == 0xFF {
                fast_ln1p_small_pd(u)
            } else {
                _mm512_mask_blend_pd(le_002, fast_ln_pd(one_plus_u), fast_ln1p_small_pd(u))
            };
            let l1p = _mm512_add_pd(_mm512_loadu_pd(pl1.add(i)), ln1p_u);
            let eta = _mm512_fmadd_pd(vb, xi, va);
            let ni_p = _mm512_mul_pd(ni, p);
            let r = _mm512_sub_pd(pi_y, ni_p);
            let v = _mm512_mul_pd(ni_p, _mm512_sub_pd(vone, p));
            let vx = _mm512_mul_pd(v, xi);
            ll_a = _mm512_fnmadd_pd(ni, l1p, _mm512_fmadd_pd(pi_y, eta, ll_a));
            g0_a = _mm512_add_pd(g0_a, r);
            g1_a = _mm512_fmadd_pd(r, xi, g1_a);
            h00_a = _mm512_add_pd(h00_a, v);
            h01_a = _mm512_add_pd(h01_a, vx);
            h11_a = _mm512_fmadd_pd(vx, xi, h11_a);
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut g0 = _mm512_reduce_add_pd(g0_a);
        let mut g1 = _mm512_reduce_add_pd(g1_a);
        let mut h00 = _mm512_reduce_add_pd(h00_a);
        let mut h01 = _mm512_reduce_add_pd(h01_a);
        let mut h11 = _mm512_reduce_add_pd(h11_a);
        while i < n {
            let bv = *pwy.add(i);
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let xi = *px.add(i);
            let p0 = *pps.add(i);
            let km1 = fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = *pl1.add(i)
                + if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<true>(u)
                } else {
                    u.ln_1p()
                };
            let eta = fmadd::<true>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll = fmadd::<true>(pi_y, eta, ll) - ni * l1p;
            g0 += r;
            g1 = fmadd::<true>(r, xi, g1);
            h00 += v;
            h01 += vx;
            h11 = fmadd::<true>(vx, xi, h11);
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn loess_local_at_avx512(
        x: &[f64],
        ny: &[f64],
        n: &[f64],
        at: &[f64],
        rad: &[f64],
        fitted: &mut Vec<f64>,
    ) {
        let m = x.len().min(ny.len()).min(n.len());
        let x = &x[..m];
        let ny = &ny[..m];
        let n = &n[..m];
        fitted.clear();
        fitted.reserve(at.len());

        let vone = _mm512_set1_pd(1.0);
        let vzero = _mm512_setzero_pd();
        let sign_mask = _mm512_set1_pd(-0.0);

        for (&a, &r) in at.iter().zip(rad.iter()) {
            let inv_r = 1.0 / r;
            let pad = r * (1.0 + 1e-12);
            let a_lo = a - pad;
            let a_hi = a + pad;
            let lo = x.partition_point(|&v| v < a_lo);
            let hi = lo + x[lo..m].partition_point(|&v| v <= a_hi);
            let len = hi - lo;
            let px = x.as_ptr().add(lo);
            let pn = n.as_ptr().add(lo);
            let pny = ny.as_ptr().add(lo);

            let va = _mm512_set1_pd(a);
            let vinv_r = _mm512_set1_pd(inv_r);
            let mut s0_a = _mm512_setzero_pd();
            let mut s1_a = _mm512_setzero_pd();
            let mut s2_a = _mm512_setzero_pd();
            let mut s3_a = _mm512_setzero_pd();
            let mut s4_a = _mm512_setzero_pd();
            let mut b0_a = _mm512_setzero_pd();
            let mut b1_a = _mm512_setzero_pd();
            let mut b2_a = _mm512_setzero_pd();

            let full = len & !7;
            let mut k = 0usize;
            while k < full {
                let d = _mm512_mul_pd(_mm512_sub_pd(_mm512_loadu_pd(px.add(k)), va), vinv_r);
                let ad = _mm512_andnot_pd(sign_mask, d);
                let c = _mm512_max_pd(_mm512_fnmadd_pd(_mm512_mul_pd(ad, ad), ad, vone), vzero);
                let c3 = _mm512_mul_pd(_mm512_mul_pd(c, c), c);
                let t = _mm512_mul_pd(_mm512_loadu_pd(pn.add(k)), c3);
                let ty = _mm512_mul_pd(_mm512_loadu_pd(pny.add(k)), c3);
                let d2 = _mm512_mul_pd(d, d);
                let td = _mm512_mul_pd(t, d);
                let td2 = _mm512_mul_pd(t, d2);
                s0_a = _mm512_add_pd(s0_a, t);
                s1_a = _mm512_add_pd(s1_a, td);
                s2_a = _mm512_add_pd(s2_a, td2);
                s3_a = _mm512_fmadd_pd(td, d2, s3_a);
                s4_a = _mm512_fmadd_pd(td2, d2, s4_a);
                b0_a = _mm512_add_pd(b0_a, ty);
                b1_a = _mm512_fmadd_pd(ty, d, b1_a);
                b2_a = _mm512_fmadd_pd(ty, d2, b2_a);
                k += 8;
            }
            let mut s0 = _mm512_reduce_add_pd(s0_a);
            let mut s1 = _mm512_reduce_add_pd(s1_a);
            let mut s2 = _mm512_reduce_add_pd(s2_a);
            let mut s3 = _mm512_reduce_add_pd(s3_a);
            let mut s4 = _mm512_reduce_add_pd(s4_a);
            let mut b0 = _mm512_reduce_add_pd(b0_a);
            let mut b1 = _mm512_reduce_add_pd(b1_a);
            let mut b2 = _mm512_reduce_add_pd(b2_a);
            while k < len {
                let d = (*px.add(k) - a) * inv_r;
                let ad = d.abs();
                let c = (1.0 - ad * ad * ad).max(0.0);
                let c3 = c * c * c;
                let t = *pn.add(k) * c3;
                let ty = *pny.add(k) * c3;
                let d2 = d * d;
                let td = t * d;
                let td2 = t * d2;
                s0 += t;
                s1 += td;
                s2 += td2;
                s3 = fmadd::<true>(td, d2, s3);
                s4 = fmadd::<true>(td2, d2, s4);
                b0 += ty;
                b1 = fmadd::<true>(ty, d, b1);
                b2 = fmadd::<true>(ty, d2, b2);
                k += 1;
            }
            let m24 = s2 * s4 - s3 * s3;
            let m14 = s1 * s4 - s2 * s3;
            let m13 = s1 * s3 - s2 * s2;
            let det = s0 * m24 - s1 * m14 + s2 * m13;
            let scale = s0 * s2 * s4;
            if det.abs() > 1e-10 * scale.abs() {
                let num = b0 * m24 - s1 * (b1 * s4 - s3 * b2) + s2 * (b1 * s3 - s2 * b2);
                fitted.push(num / det);
            } else {
                fitted.push(f64::NAN);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn cloglog_controls_avx512(
        xn: &[f64],
        wn: &[f64],
        mu_n0_s: &[f64],
        da: f64,
        db: f64,
    ) -> (f64, f64, f64) {
        let n = xn.len().min(wn.len()).min(mu_n0_s.len());
        let px = xn.as_ptr();
        let pw = wn.as_ptr();
        let pmu = mu_n0_s.as_ptr();

        let vda = _mm512_set1_pd(da);
        let vdb = _mm512_set1_pd(db);
        let vone = _mm512_set1_pd(1.0);
        let mut s0_a = _mm512_setzero_pd();
        let mut s1_a = _mm512_setzero_pd();
        let mut s2_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let xi = _mm512_loadu_pd(px.add(i));
            let em = _mm512_add_pd(vone, fast_expm1_2_pd(_mm512_fmadd_pd(vdb, xi, vda)));
            let vn = _mm512_mul_pd(
                _mm512_mul_pd(_mm512_loadu_pd(pw.add(i)), _mm512_loadu_pd(pmu.add(i))),
                em,
            );
            let vx = _mm512_mul_pd(vn, xi);
            s0_a = _mm512_add_pd(s0_a, vn);
            s1_a = _mm512_add_pd(s1_a, vx);
            s2_a = _mm512_fmadd_pd(vx, xi, s2_a);
            i += 8;
        }
        let mut vn_sum = _mm512_reduce_add_pd(s0_a);
        let mut vn_x = _mm512_reduce_add_pd(s1_a);
        let mut vn_x2 = _mm512_reduce_add_pd(s2_a);
        while i < n {
            let xi = *px.add(i);
            let vn = *pw.add(i)
                * *pmu.add(i)
                * (1.0 + fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da)));
            let vx = vn * xi;
            vn_sum += vn;
            vn_x += vx;
            vn_x2 = fmadd::<true>(vx, xi, vn_x2);
            i += 1;
        }
        (vn_sum, vn_x, vn_x2)
    }

    /// 8-wide `exp(x)` accurate to ~1.5 ULP for `x in [-708.0, 708.0]`.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fast_exp_pd(x: __m512d) -> __m512d {
        const INV_LN2: f64 = std::f64::consts::LOG2_E;
        const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO: f64 = 5.497_923_018_708_371e-14;
        let k_pd = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_pd(x, _mm512_set1_pd(INV_LN2)),
        );
        let r = _mm512_fnmadd_pd(
            k_pd,
            _mm512_set1_pd(LN2_LO),
            _mm512_fnmadd_pd(k_pd, _mm512_set1_pd(LN2_HI), x),
        );
        let em1 = fast_expm1_half_pd(r);
        let k_i64 = _mm512_cvtpd_epi64(k_pd);
        let scale = _mm512_castsi512_pd(_mm512_slli_epi64(
            _mm512_add_epi64(k_i64, _mm512_set1_epi64(1023)),
            52,
        ));
        _mm512_fmadd_pd(scale, em1, scale)
    }

    /// 8-wide `expm1(x)` accurate to ~4 ULP for `x in [0.0, 150.0]` with zero cancellation near 0.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fast_expm1_pos_pd(x: __m512d) -> __m512d {
        const INV_LN2: f64 = std::f64::consts::LOG2_E;
        const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO: f64 = 5.497_923_018_708_371e-14;
        let k_pd = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_pd(x, _mm512_set1_pd(INV_LN2)),
        );
        let r = _mm512_fnmadd_pd(
            k_pd,
            _mm512_set1_pd(LN2_LO),
            _mm512_fnmadd_pd(k_pd, _mm512_set1_pd(LN2_HI), x),
        );
        let em1 = fast_expm1_half_pd(r);
        let k_i64 = _mm512_cvtpd_epi64(k_pd);
        let scale = _mm512_castsi512_pd(_mm512_slli_epi64(
            _mm512_add_epi64(k_i64, _mm512_set1_epi64(1023)),
            52,
        ));
        _mm512_fmadd_pd(scale, em1, _mm512_sub_pd(scale, _mm512_set1_pd(1.0)))
    }

    /// 8-wide `ln(y)` accurate to ~2 ULP for all positive normal `f64` values `y`.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fast_ln_pd(y: __m512d) -> __m512d {
        const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
        const LN2_LO: f64 = 5.497_923_018_708_371e-14;
        let bits = _mm512_castpd_si512(y);
        let e0 = _mm512_cvtepi64_pd(_mm512_sub_epi64(
            _mm512_srli_epi64(bits, 52),
            _mm512_set1_epi64(1023),
        ));
        let m0 = _mm512_castsi512_pd(_mm512_or_si512(
            _mm512_and_si512(bits, _mm512_set1_epi64(0x000f_ffff_ffff_ffff_u64 as i64)),
            _mm512_set1_epi64(0x3ff0_0000_0000_0000_u64 as i64),
        ));
        let gt = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(m0, _mm512_set1_pd(std::f64::consts::SQRT_2));
        let m = _mm512_mask_mul_pd(m0, gt, m0, _mm512_set1_pd(0.5));
        let e = _mm512_mask_add_pd(e0, gt, e0, _mm512_set1_pd(1.0));
        let vone = _mm512_set1_pd(1.0);
        let t = _mm512_div_pd(_mm512_sub_pd(m, vone), _mm512_add_pd(m, vone));
        let s = _mm512_mul_pd(t, t);
        let p = _mm512_fmadd_pd(s, _mm512_set1_pd(2.0 / 17.0), _mm512_set1_pd(2.0 / 15.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0 / 13.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0 / 11.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0 / 9.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0 / 7.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0 / 5.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0 / 3.0));
        let p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(2.0));
        let ln_m = _mm512_mul_pd(t, p);
        _mm512_fmadd_pd(
            e,
            _mm512_set1_pd(LN2_HI),
            _mm512_fmadd_pd(e, _mm512_set1_pd(LN2_LO), ln_m),
        )
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn cloglog_cases_avx512<const SLOPE: bool>(
        xc: &[f64],
        wc: &[f64],
        a: f64,
        b: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = xc.len().min(wc.len());
        let px = xc.as_ptr();
        let pw = wc.as_ptr();
        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vmin_eta = _mm512_set1_pd(-700.0);
        let vmax_eta = _mm512_set1_pd(5.0);
        let vone = _mm512_set1_pd(1.0);
        let vsmall_mu = _mm512_set1_pd(1e-2);
        let vinf = _mm512_set1_pd(f64::INFINITY);
        let vabs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);

        let mut ll_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let xi = _mm512_loadu_pd(px.add(i));
            let w = _mm512_loadu_pd(pw.add(i));
            let raw_eta = if SLOPE {
                _mm512_fmadd_pd(vb, xi, va)
            } else {
                _mm512_add_pd(va, xi)
            };
            let eta = _mm512_min_pd(_mm512_max_pd(raw_eta, vmin_eta), vmax_eta);
            let mu = fast_exp_pd(eta);
            let em1 = fast_expm1_pos_pd(mu);
            let ln_em1 = fast_ln_pd(em1);
            ll_a = _mm512_fmadd_pd(w, _mm512_sub_pd(ln_em1, mu), ll_a);

            let rc = _mm512_mul_pd(w, _mm512_div_pd(mu, em1));
            g0_a = _mm512_add_pd(g0_a, rc);
            if SLOPE {
                g1_a = _mm512_fmadd_pd(rc, xi, g1_a);
            }

            let poly_b = _mm512_fmadd_pd(mu, _mm512_set1_pd(1.0 / 30.0), _mm512_set1_pd(0.125));
            let poly_b = _mm512_fmadd_pd(mu, poly_b, _mm512_set1_pd(1.0 / 3.0));
            let poly_b = _mm512_fmadd_pd(mu, poly_b, _mm512_set1_pd(0.5));
            let br_small = _mm512_mul_pd(_mm512_mul_pd(mu, mu), poly_b);
            let br_large = _mm512_fmsub_pd(mu, _mm512_add_pd(em1, vone), em1);
            let is_small = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(mu, vsmall_mu);
            let bracket = _mm512_mask_blend_pd(is_small, br_large, br_small);
            let info_raw = _mm512_div_pd(_mm512_mul_pd(mu, bracket), _mm512_mul_pd(em1, em1));
            let abs_info = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(info_raw),
                vabs_mask,
            ));
            let finite = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_info, vinf);
            let info = _mm512_maskz_mov_pd(finite, info_raw);
            let vc = _mm512_mul_pd(w, info);
            h00_a = _mm512_add_pd(h00_a, vc);
            if SLOPE {
                let vx = _mm512_mul_pd(vc, xi);
                h01_a = _mm512_add_pd(h01_a, vx);
                h11_a = _mm512_fmadd_pd(vx, xi, h11_a);
            }
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut g0 = _mm512_reduce_add_pd(g0_a);
        let mut g1 = if SLOPE {
            _mm512_reduce_add_pd(g1_a)
        } else {
            0.0
        };
        let mut h00 = _mm512_reduce_add_pd(h00_a);
        let mut h01 = if SLOPE {
            _mm512_reduce_add_pd(h01_a)
        } else {
            0.0
        };
        let mut h11 = if SLOPE {
            _mm512_reduce_add_pd(h11_a)
        } else {
            0.0
        };
        while i < n {
            let w = *pw.add(i);
            let xi = *px.add(i);
            let eta = (if SLOPE { a + b * xi } else { a + xi }).clamp(-700.0, 5.0);
            let mu = eta.exp();
            let em1 = mu.exp_m1();
            let rc = w * (mu / em1);
            let vc = w * super::case_info(mu, em1);
            ll += w * (em1.ln() - mu);
            g0 += rc;
            h00 += vc;
            if SLOPE {
                let vx = vc * xi;
                g1 += rc * xi;
                h01 += vx;
                h11 += vx * xi;
            }
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn cloglog_controls_u8_avx512(
        xn: &[f64],
        wn_u8: &[u8],
        mu_n0_s: &[f64],
        da: f64,
        db: f64,
    ) -> (f64, f64, f64) {
        let n = xn.len().min(wn_u8.len()).min(mu_n0_s.len());
        let px = xn.as_ptr();
        let pw = wn_u8.as_ptr();
        let pmu = mu_n0_s.as_ptr();

        let vda = _mm512_set1_pd(da);
        let vdb = _mm512_set1_pd(db);
        let vone = _mm512_set1_pd(1.0);
        let mut s0_a = _mm512_setzero_pd();
        let mut s1_a = _mm512_setzero_pd();
        let mut s2_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw_w = (pw.add(i) as *const i64).read_unaligned();
            let vw = _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(raw_w)));
            let xi = _mm512_loadu_pd(px.add(i));
            let em = _mm512_add_pd(vone, fast_expm1_2_pd(_mm512_fmadd_pd(vdb, xi, vda)));
            let vn = _mm512_mul_pd(_mm512_mul_pd(vw, _mm512_loadu_pd(pmu.add(i))), em);
            let vx = _mm512_mul_pd(vn, xi);
            s0_a = _mm512_add_pd(s0_a, vn);
            s1_a = _mm512_add_pd(s1_a, vx);
            s2_a = _mm512_fmadd_pd(vx, xi, s2_a);
            i += 8;
        }
        let mut vn_sum = _mm512_reduce_add_pd(s0_a);
        let mut vn_x = _mm512_reduce_add_pd(s1_a);
        let mut vn_x2 = _mm512_reduce_add_pd(s2_a);
        while i < n {
            let wb = *pw.add(i);
            if wb != 0 {
                let xi = *px.add(i);
                let vn = f64::from(wb)
                    * *pmu.add(i)
                    * (1.0 + fast_expm1_2_t::<true>(fmadd::<true>(db, xi, da)));
                let vx = vn * xi;
                vn_sum += vn;
                vn_x += vx;
                vn_x2 = fmadd::<true>(vx, xi, vn_x2);
            }
            i += 1;
        }
        (vn_sum, vn_x, vn_x2)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn scan_controls_step0_u8_avx512(
        ctrl_w_u8: &[u8],
        nx: &[f64],
        r_in2: &[f64],
        r_sn3: &[f64],
        ctrl_r2: &[f64],
    ) -> (f64, f64, f64, f64, f64, f64, f64) {
        let n = ctrl_w_u8
            .len()
            .min(nx.len())
            .min(r_in2.len())
            .min(r_sn3.len())
            .min(ctrl_r2.len());
        let pw = ctrl_w_u8.as_ptr();
        let px = nx.as_ptr();
        let pin = r_in2.as_ptr();
        let psn = r_sn3.as_ptr();
        let pr2 = ctrl_r2.as_ptr();

        let vzero = _mm512_setzero_pd();
        let vpinf = _mm512_set1_pd(f64::INFINITY);
        let vninf = _mm512_set1_pd(f64::NEG_INFINITY);

        let mut brier_a = _mm512_setzero_pd();
        let mut i0_a = _mm512_setzero_pd();
        let mut s0_a = _mm512_setzero_pd();
        let mut s1_a = _mm512_setzero_pd();
        let mut s2_a = _mm512_setzero_pd();
        let mut min_v = vpinf;
        let mut max_v = vninf;

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let raw_w = (pw.add(i) as *const i64).read_unaligned();
            let vw = _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(raw_w)));
            let nz = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(vw, vzero);
            let xi = _mm512_loadu_pd(px.add(i));
            min_v = _mm512_mask_min_pd(min_v, nz, min_v, xi);
            max_v = _mm512_mask_max_pd(max_v, nz, max_v, xi);
            brier_a = _mm512_fmadd_pd(vw, _mm512_loadu_pd(pr2.add(i)), brier_a);
            i0_a = _mm512_fmadd_pd(vw, _mm512_loadu_pd(pin.add(i)), i0_a);
            let wm = _mm512_mul_pd(vw, _mm512_loadu_pd(psn.add(i)));
            let wmx = _mm512_mul_pd(wm, xi);
            s0_a = _mm512_add_pd(s0_a, wm);
            s1_a = _mm512_add_pd(s1_a, wmx);
            s2_a = _mm512_fmadd_pd(wmx, xi, s2_a);
            i += 8;
        }
        let mut brier = _mm512_reduce_add_pd(brier_a);
        let mut i0 = _mm512_reduce_add_pd(i0_a);
        let mut s0 = _mm512_reduce_add_pd(s0_a);
        let mut s1 = _mm512_reduce_add_pd(s1_a);
        let mut s2 = _mm512_reduce_add_pd(s2_a);
        let mut min_x = _mm512_reduce_min_pd(min_v);
        let mut max_x = _mm512_reduce_max_pd(max_v);
        while i < n {
            let wb = *pw.add(i);
            if wb != 0 {
                let wj = f64::from(wb);
                let xj = *px.add(i);
                if xj < min_x {
                    min_x = xj;
                }
                if xj > max_x {
                    max_x = xj;
                }
                brier = fmadd::<true>(wj, *pr2.add(i), brier);
                i0 = fmadd::<true>(wj, *pin.add(i), i0);
                let wm = wj * *psn.add(i);
                let wmx = wm * xj;
                s0 += wm;
                s1 += wmx;
                s2 = fmadd::<true>(wmx, xj, s2);
            }
            i += 1;
        }
        (brier, i0, s0, s1, s2, min_x, max_x)
    }

    /// 8-wide exact logistic log-likelihood, gradient, and Hessian for point-estimate Newton fits.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn logistic_state_avx512<const SLOPE: bool>(
        n_g: &[f64],
        pos_g: &[f64],
        x_g: &[f64],
        a: f64,
        b: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = n_g.len().min(pos_g.len()).min(x_g.len());
        let pn = n_g.as_ptr();
        let pp = pos_g.as_ptr();
        let px = x_g.as_ptr();
        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vzero = _mm512_setzero_pd();
        let vone = _mm512_set1_pd(1.0);
        let vsmall = _mm512_set1_pd(1e-2);
        let vneg708 = _mm512_set1_pd(-708.0);
        let vabs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
        let vsign_mask = _mm512_set1_epi64(i64::MIN);

        let mut ll_a = _mm512_setzero_pd();
        let mut g0_a = _mm512_setzero_pd();
        let mut g1_a = _mm512_setzero_pd();
        let mut h00_a = _mm512_setzero_pd();
        let mut h01_a = _mm512_setzero_pd();
        let mut h11_a = _mm512_setzero_pd();

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let ni = _mm512_loadu_pd(pn.add(i));
            let py = _mm512_loadu_pd(pp.add(i));
            let xi = _mm512_loadu_pd(px.add(i));
            let eta = if SLOPE {
                _mm512_fmadd_pd(vb, xi, va)
            } else {
                _mm512_add_pd(va, xi)
            };
            let neg_abs = _mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_and_si512(_mm512_castpd_si512(eta), vabs_mask),
                vsign_mask,
            ));
            let in_range = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(neg_abs, vneg708);
            let e = _mm512_maskz_mov_pd(in_range, fast_exp_pd(_mm512_max_pd(neg_abs, vneg708)));
            let inv = _mm512_div_pd(vone, _mm512_add_pd(vone, e));
            let is_neg = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(eta, vzero);
            let p = _mm512_mask_mul_pd(inv, is_neg, e, inv);
            let is_sm = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(e, vsmall);
            let ln1pe = _mm512_mask_blend_pd(
                is_sm,
                fast_ln_pd(_mm512_add_pd(vone, e)),
                fast_ln1p_small_pd(e),
            );
            let l1p = _mm512_add_pd(_mm512_max_pd(eta, vzero), ln1pe);
            ll_a = _mm512_add_pd(ll_a, _mm512_fnmadd_pd(ni, l1p, _mm512_mul_pd(py, eta)));
            let r = _mm512_fnmadd_pd(ni, p, py);
            let v = _mm512_mul_pd(ni, _mm512_mul_pd(e, _mm512_mul_pd(inv, inv)));
            g0_a = _mm512_add_pd(g0_a, r);
            h00_a = _mm512_add_pd(h00_a, v);
            if SLOPE {
                g1_a = _mm512_fmadd_pd(r, xi, g1_a);
                let vx = _mm512_mul_pd(v, xi);
                h01_a = _mm512_add_pd(h01_a, vx);
                h11_a = _mm512_fmadd_pd(vx, xi, h11_a);
            }
            i += 8;
        }
        let mut ll = _mm512_reduce_add_pd(ll_a);
        let mut g0 = _mm512_reduce_add_pd(g0_a);
        let mut g1 = if SLOPE {
            _mm512_reduce_add_pd(g1_a)
        } else {
            0.0
        };
        let mut h00 = _mm512_reduce_add_pd(h00_a);
        let mut h01 = if SLOPE {
            _mm512_reduce_add_pd(h01_a)
        } else {
            0.0
        };
        let mut h11 = if SLOPE {
            _mm512_reduce_add_pd(h11_a)
        } else {
            0.0
        };
        while i < n {
            let ni = *pn.add(i);
            let py = *pp.add(i);
            let xi = *px.add(i);
            let eta = if SLOPE { a + b * xi } else { a + xi };
            let (l1p, p) = super::log1pexp_and_sigmoid(eta);
            let ni_p = ni * p;
            let r = py - ni_p;
            let v = ni_p * (1.0 - p);
            ll += py * eta - ni * l1p;
            g0 += r;
            h00 += v;
            if SLOPE {
                let vx = v * xi;
                g1 += r * xi;
                h01 += vx;
                h11 += vx * xi;
            }
            i += 1;
        }
        (ll, g0, g1, h00, h01, h11)
    }

    /// 8-wide direct cloglog controls `sum w * exp(clamp(a + b*x, -700, 100))` for point fits.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn cloglog_controls_direct_avx512<const SLOPE: bool>(
        xn: &[f64],
        wn: &[f64],
        a: f64,
        b: f64,
    ) -> (f64, f64, f64) {
        let n = xn.len().min(wn.len());
        let px = xn.as_ptr();
        let pw = wn.as_ptr();
        let va = _mm512_set1_pd(a);
        let vb = _mm512_set1_pd(b);
        let vmin = _mm512_set1_pd(-700.0);
        let vmax = _mm512_set1_pd(100.0);
        let mut s0_a = _mm512_setzero_pd();
        let mut s1_a = _mm512_setzero_pd();
        let mut s2_a = _mm512_setzero_pd();
        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let xi = _mm512_loadu_pd(px.add(i));
            let wi = _mm512_loadu_pd(pw.add(i));
            let raw_eta = if SLOPE {
                _mm512_fmadd_pd(vb, xi, va)
            } else {
                _mm512_add_pd(va, xi)
            };
            let eta = _mm512_min_pd(_mm512_max_pd(raw_eta, vmin), vmax);
            let vn = _mm512_mul_pd(wi, fast_exp_pd(eta));
            s0_a = _mm512_add_pd(s0_a, vn);
            if SLOPE {
                let vx = _mm512_mul_pd(vn, xi);
                s1_a = _mm512_add_pd(s1_a, vx);
                s2_a = _mm512_fmadd_pd(vx, xi, s2_a);
            }
            i += 8;
        }
        let mut s0 = _mm512_reduce_add_pd(s0_a);
        let mut s1 = if SLOPE {
            _mm512_reduce_add_pd(s1_a)
        } else {
            0.0
        };
        let mut s2 = if SLOPE {
            _mm512_reduce_add_pd(s2_a)
        } else {
            0.0
        };
        while i < n {
            let xi = *px.add(i);
            let eta = (if SLOPE { a + b * xi } else { a + xi }).clamp(-700.0, 100.0);
            let vn = *pw.add(i) * eta.exp();
            s0 += vn;
            if SLOPE {
                let vx = vn * xi;
                s1 += vx;
                s2 += vx * xi;
            }
            i += 1;
        }
        (s0, s1, s2)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
    pub(super) unsafe fn fill_binary_step0_avx512(
        x_g: &[f64],
        a_i: f64,
        a_s: f64,
        b_s: f64,
        l1p_i: &mut [f64],
        p_i: &mut [f64],
        l1p_s: &mut [f64],
        p_s: &mut [f64],
    ) {
        let n = x_g.len();
        let px = x_g.as_ptr();
        let pli = l1p_i.as_mut_ptr();
        let ppi = p_i.as_mut_ptr();
        let pls = l1p_s.as_mut_ptr();
        let pps = p_s.as_mut_ptr();
        let vai = _mm512_set1_pd(a_i);
        let vas = _mm512_set1_pd(a_s);
        let vbs = _mm512_set1_pd(b_s);
        let vzero = _mm512_setzero_pd();
        let vone = _mm512_set1_pd(1.0);
        let vsmall = _mm512_set1_pd(1e-2);
        let vneg708 = _mm512_set1_pd(-708.0);
        let vabs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
        let vsign_mask = _mm512_set1_epi64(i64::MIN);

        let full = n & !7;
        let mut i = 0usize;
        while i < full {
            let xi = _mm512_loadu_pd(px.add(i));
            let eta1 = _mm512_add_pd(vai, xi);
            let neg_abs1 = _mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_and_si512(_mm512_castpd_si512(eta1), vabs_mask),
                vsign_mask,
            ));
            let e1 = _mm512_maskz_mov_pd(
                _mm512_cmp_pd_mask::<_CMP_GT_OQ>(neg_abs1, vneg708),
                fast_exp_pd(_mm512_max_pd(neg_abs1, vneg708)),
            );
            let inv1 = _mm512_div_pd(vone, _mm512_add_pd(vone, e1));
            let p1 = _mm512_mask_mul_pd(inv1, _mm512_cmp_pd_mask::<_CMP_LT_OQ>(eta1, vzero), e1, inv1);
            let ln1 = _mm512_mask_blend_pd(
                _mm512_cmp_pd_mask::<_CMP_LT_OQ>(e1, vsmall),
                fast_ln_pd(_mm512_add_pd(vone, e1)),
                fast_ln1p_small_pd(e1),
            );
            _mm512_storeu_pd(pli.add(i), _mm512_add_pd(_mm512_max_pd(eta1, vzero), ln1));
            _mm512_storeu_pd(ppi.add(i), p1);

            let eta2 = _mm512_fmadd_pd(vbs, xi, vas);
            let neg_abs2 = _mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_and_si512(_mm512_castpd_si512(eta2), vabs_mask),
                vsign_mask,
            ));
            let e2 = _mm512_maskz_mov_pd(
                _mm512_cmp_pd_mask::<_CMP_GT_OQ>(neg_abs2, vneg708),
                fast_exp_pd(_mm512_max_pd(neg_abs2, vneg708)),
            );
            let inv2 = _mm512_div_pd(vone, _mm512_add_pd(vone, e2));
            let p2 = _mm512_mask_mul_pd(inv2, _mm512_cmp_pd_mask::<_CMP_LT_OQ>(eta2, vzero), e2, inv2);
            let ln2 = _mm512_mask_blend_pd(
                _mm512_cmp_pd_mask::<_CMP_LT_OQ>(e2, vsmall),
                fast_ln_pd(_mm512_add_pd(vone, e2)),
                fast_ln1p_small_pd(e2),
            );
            _mm512_storeu_pd(pls.add(i), _mm512_add_pd(_mm512_max_pd(eta2, vzero), ln2));
            _mm512_storeu_pd(pps.add(i), p2);
            i += 8;
        }
        while i < n {
            let xi = *px.add(i);
            let (l1, p1) = super::log1pexp_and_sigmoid(a_i + xi);
            let (l2, p2) = super::log1pexp_and_sigmoid(a_s + b_s * xi);
            *pli.add(i) = l1;
            *ppi.add(i) = p1;
            *pls.add(i) = l2;
            *pps.add(i) = p2;
            i += 1;
        }
    }
}

#[inline(always)]
fn dot_f64_impl<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc0 = [0.0_f64; 4];
    let mut acc1 = [0.0_f64; 4];
    let ca = a[..n].chunks_exact(8);
    let cb = b[..n].chunks_exact(8);
    let rem_a = ca.remainder();
    let rem_b = cb.remainder();
    for (xa, xb) in ca.zip(cb) {
        for l in 0..4 {
            acc0[l] = fmadd::<FMA>(xa[l], xb[l], acc0[l]);
            acc1[l] = fmadd::<FMA>(xa[4 + l], xb[4 + l], acc1[l]);
        }
    }
    let mut sum = hsum(acc0) + hsum(acc1);
    for (&xa, &xb) in rem_a.iter().zip(rem_b.iter()) {
        sum = fmadd::<FMA>(xa, xb, sum);
    }
    sum
}

#[inline]
fn dot_f64_simd(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe { avx512::dot_f64_avx512(a, b) },
            SimdTier::Avx2Fma => unsafe { avx2::dot_f64_avx2(a, b) },
            SimdTier::Scalar => dot_f64_impl::<false>(a, b),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_f64_impl::<true>(a, b)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_f64_impl::<false>(a, b)
    }
}

#[inline(always)]
fn dot_batch8_f64_u8_impl<const FMA: bool>(a: &[f64], b_rows: &[&[u8]], out: &mut [f64]) {
    let m = b_rows.len().min(out.len());
    if m == 0 {
        return;
    }
    let mut n = a.len();
    for row in &b_rows[..m] {
        n = n.min(row.len());
    }
    let mut accs = [[0.0_f64; 4]; 8];
    let full = n & !3;
    let mut i = 0usize;
    while i < full {
        for k in 0..m {
            let bk = &b_rows[k][i..i + 4];
            for l in 0..4 {
                accs[k][l] = fmadd::<FMA>(a[i + l], f64::from(bk[l]), accs[k][l]);
            }
        }
        i += 4;
    }
    for k in 0..m {
        let mut s = hsum(accs[k]);
        for (&av, &bv) in a[full..n].iter().zip(b_rows[k][full..n].iter()) {
            s = fmadd::<FMA>(av, f64::from(bv), s);
        }
        out[k] = s;
    }
}

#[inline]
fn dot_batch8_f64_u8_simd(a: &[f64], b_rows: &[&[u8]], out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe { avx512::dot_batch8_f64_u8_avx512(a, b_rows, out) },
            SimdTier::Avx2Fma => unsafe { avx2::dot_batch8_f64_u8_avx2(a, b_rows, out) },
            SimdTier::Scalar => dot_batch8_f64_u8_impl::<false>(a, b_rows, out),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_batch8_f64_u8_impl::<true>(a, b_rows, out);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_batch8_f64_u8_impl::<false>(a, b_rows, out);
    }
}

#[inline(always)]
fn dot_batch8_f64_f64_impl<const FMA: bool>(a: &[f64], b_rows: &[&[f64]], out: &mut [f64]) {
    let m = b_rows.len().min(out.len());
    if m == 0 {
        return;
    }
    let mut n = a.len();
    for row in &b_rows[..m] {
        n = n.min(row.len());
    }
    let mut accs = [[0.0_f64; 4]; 8];
    let full = n & !3;
    let mut i = 0usize;
    while i < full {
        for k in 0..m {
            let bk = &b_rows[k][i..i + 4];
            for l in 0..4 {
                accs[k][l] = fmadd::<FMA>(a[i + l], bk[l], accs[k][l]);
            }
        }
        i += 4;
    }
    for k in 0..m {
        let mut s = hsum(accs[k]);
        for (&av, &bv) in a[full..n].iter().zip(b_rows[k][full..n].iter()) {
            s = fmadd::<FMA>(av, bv, s);
        }
        out[k] = s;
    }
}

#[inline]
fn dot_batch8_f64_f64_simd(a: &[f64], b_rows: &[&[f64]], out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe { avx512::dot_batch8_f64_f64_avx512(a, b_rows, out) },
            SimdTier::Avx2Fma => unsafe { avx2::dot_batch8_f64_f64_avx2(a, b_rows, out) },
            SimdTier::Scalar => dot_batch8_f64_f64_impl::<false>(a, b_rows, out),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_batch8_f64_f64_impl::<true>(a, b_rows, out);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_batch8_f64_f64_impl::<false>(a, b_rows, out);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn horizon_brier_expected_impl<const FMA: bool, const WRITE_FACTOR: bool>(
    case: &[f64],
    control: &[f64],
    inverse: &[f64],
    w: &[f64],
    risk: &[f64],
    inv_c_h: f64,
    factor: &mut [f64],
    weight: &mut [f64],
    auc_signed: &mut [f64],
) -> (f64, f64) {
    let mut n = w
        .len()
        .min(case.len())
        .min(control.len())
        .min(inverse.len())
        .min(risk.len())
        .min(weight.len())
        .min(auc_signed.len());
    if WRITE_FACTOR {
        n = n.min(factor.len());
    }
    let mut brier_acc = [0.0_f64; 4];
    let mut exp_acc = [0.0_f64; 4];
    let full = n & !3;
    let mut i = 0usize;
    while i < full {
        for l in 0..4 {
            let idx = i + l;
            let c = case[idx];
            let ctrl = control[idx];
            let f = fmadd::<FMA>(c, inverse[idx], ctrl * inv_c_h);
            let wi = w[idx];
            let wt = wi * f;
            if WRITE_FACTOR {
                factor[idx] = f;
            }
            weight[idx] = wt;
            auc_signed[idx] = wt * c - wi * ctrl;
            let r = risk[idx];
            let omr = 1.0 - r;
            let bs = c * (omr * omr) + ctrl * (r * r);
            brier_acc[l] = fmadd::<FMA>(wt, bs, brier_acc[l]);
            exp_acc[l] = fmadd::<FMA>(wi, r, exp_acc[l]);
        }
        i += 4;
    }
    let mut brier_num = hsum(brier_acc);
    let mut expected = hsum(exp_acc);
    for idx in full..n {
        let c = case[idx];
        let ctrl = control[idx];
        let f = fmadd::<FMA>(c, inverse[idx], ctrl * inv_c_h);
        let wi = w[idx];
        let wt = wi * f;
        if WRITE_FACTOR {
            factor[idx] = f;
        }
        weight[idx] = wt;
        auc_signed[idx] = wt * c - wi * ctrl;
        let r = risk[idx];
        let omr = 1.0 - r;
        let bs = c * (omr * omr) + ctrl * (r * r);
        brier_num = fmadd::<FMA>(wt, bs, brier_num);
        expected = fmadd::<FMA>(wi, r, expected);
    }
    (brier_num, expected)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn horizon_brier_expected_simd<const WRITE_FACTOR: bool>(
    case: &[f64],
    control: &[f64],
    inverse: &[f64],
    w: &[f64],
    risk: &[f64],
    inv_c_h: f64,
    factor: &mut [f64],
    weight: &mut [f64],
    auc_signed: &mut [f64],
) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::horizon_brier_expected_avx512::<WRITE_FACTOR>(
                    case, control, inverse, w, risk, inv_c_h, factor, weight, auc_signed,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::horizon_brier_expected_avx2::<WRITE_FACTOR>(
                    case, control, inverse, w, risk, inv_c_h, factor, weight, auc_signed,
                )
            },
            SimdTier::Scalar => horizon_brier_expected_impl::<false, WRITE_FACTOR>(
                case, control, inverse, w, risk, inv_c_h, factor, weight, auc_signed,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        horizon_brier_expected_impl::<true, WRITE_FACTOR>(
            case, control, inverse, w, risk, inv_c_h, factor, weight, auc_signed,
        )
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        horizon_brier_expected_impl::<false, WRITE_FACTOR>(
            case, control, inverse, w, risk, inv_c_h, factor, weight, auc_signed,
        )
    }
}

/// Overflow-safe `(log(1 + exp(eta)), sigmoid(eta))` using a single `exp()` call.
#[inline]
fn log1pexp_and_sigmoid(eta: f64) -> (f64, f64) {
    if eta >= 0.0 {
        let e = (-eta).exp();
        (eta + e.ln_1p(), 1.0 / (1.0 + e))
    } else {
        let e = eta.exp();
        (e.ln_1p(), e / (1.0 + e))
    }
}

#[derive(Default)]
struct BinaryScratch {
    /// Compact 1-byte/row weights + binary outcome (`bits 0..7 = count <= 127`, `bit 7 = y`)
    /// in ascending risk order for the zero-copy `no_ties` fast path (`1 MB` at `N = 1M` vs `56 MB`).
    packed_wy: Vec<u8>,
    /// Fallback per-group weights (only allocated when `has_ties`, non-u8 counts, or `count > 127`).
    grp_n: Vec<f64>,
    grp_pos: Vec<f64>,
}

struct BinaryHolder<'a> {
    person: IntArray<'a>,
    risk: PyReadonlyArray1<'a, f64>,
    y: PyReadonlyArray1<'a, f64>,
    risk_g: PyReadonlyArray1<'a, f64>,
    x_g: PyReadonlyArray1<'a, f64>,
    starts: IntArray<'a>,
    l1p_i_g: PyReadonlyArray1<'a, f64>,
    p_i_g: PyReadonlyArray1<'a, f64>,
    l1p_s_g: PyReadonlyArray1<'a, f64>,
    p_s_g: PyReadonlyArray1<'a, f64>,
    logloss: Option<PyReadonlyArray1<'a, f64>>,
    has_ties: bool,
    extreme: usize,
    start_intercept: f64,
    start_slope_a: f64,
    start_slope_b: f64,
}

struct BinaryView<'a> {
    person: IntSlice<'a>,
    risk: Cow<'a, [f64]>,
    y: Cow<'a, [f64]>,
    risk_g: Cow<'a, [f64]>,
    x_g: Cow<'a, [f64]>,
    starts: IntSlice<'a>,
    l1p_i_g: Cow<'a, [f64]>,
    p_i_g: Cow<'a, [f64]>,
    l1p_s_g: Cow<'a, [f64]>,
    p_s_g: Cow<'a, [f64]>,
    logloss: Option<Cow<'a, [f64]>>,
    has_ties: bool,
    y_is_01: bool,
    extreme: usize,
    start_intercept: f64,
    start_slope_a: f64,
    start_slope_b: f64,
}

#[allow(clippy::too_many_arguments)]
fn extract_binary_holder<'a>(
    person: &Bound<'a, PyAny>,
    risk: PyReadonlyArray1<'a, f64>,
    y: PyReadonlyArray1<'a, f64>,
    x: PyReadonlyArray1<'a, f64>,
    x2: PyReadonlyArray1<'a, f64>,
    risk_g: PyReadonlyArray1<'a, f64>,
    x_g: PyReadonlyArray1<'a, f64>,
    x2_g: PyReadonlyArray1<'a, f64>,
    starts: &Bound<'a, PyAny>,
    l1p_i_g: PyReadonlyArray1<'a, f64>,
    p_i_g: PyReadonlyArray1<'a, f64>,
    l1p_s_g: PyReadonlyArray1<'a, f64>,
    p_s_g: PyReadonlyArray1<'a, f64>,
    has_ties: bool,
    extreme: usize,
    start_intercept: f64,
    start_slope_a: f64,
    start_slope_b: f64,
    logloss: Option<PyReadonlyArray1<'a, f64>>,
) -> PyResult<BinaryHolder<'a>> {
    let person_h = IntArray::extract(person, "person")?;
    let starts_h = IntArray::extract(starts, "starts")?;
    let n = risk.shape()[0];
    if y.shape()[0] != n
        || person_h.view().len() != n
        || x.shape()[0] != n
        || x2.shape()[0] != n
        || logloss.as_ref().is_some_and(|ll| ll.shape()[0] != n)
    {
        return Err(PyValueError::new_err("array lengths do not match n"));
    }
    let g_len_chk = if has_ties { starts_h.view().len() } else { n };
    if l1p_i_g.shape()[0] != g_len_chk
        || p_i_g.shape()[0] != g_len_chk
        || l1p_s_g.shape()[0] != g_len_chk
        || p_s_g.shape()[0] != g_len_chk
        || risk_g.shape()[0] != g_len_chk
        || x_g.shape()[0] != g_len_chk
        || x2_g.shape()[0] != g_len_chk
    {
        return Err(PyValueError::new_err(
            "step-0 cache lengths do not match group count",
        ));
    }
    Ok(BinaryHolder {
        person: person_h,
        risk,
        y,
        risk_g,
        x_g,
        starts: starts_h,
        l1p_i_g,
        p_i_g,
        l1p_s_g,
        p_s_g,
        logloss,
        has_ties,
        extreme,
        start_intercept,
        start_slope_a,
        start_slope_b,
    })
}

fn extract_binary_holder_tuple<'a>(tup: &Bound<'a, PyTuple>) -> PyResult<BinaryHolder<'a>> {
    let len = tup.len();
    if len != 18 && len != 19 {
        return Err(PyValueError::new_err(
            "binary group spec must have 18 or 19 elements",
        ));
    }
    let logloss = if len == 19 {
        Some(tup.get_item(18)?.extract()?)
    } else {
        None
    };
    extract_binary_holder(
        &tup.get_item(0)?,
        tup.get_item(1)?.extract()?,
        tup.get_item(2)?.extract()?,
        tup.get_item(3)?.extract()?,
        tup.get_item(4)?.extract()?,
        tup.get_item(5)?.extract()?,
        tup.get_item(6)?.extract()?,
        tup.get_item(7)?.extract()?,
        &tup.get_item(8)?,
        tup.get_item(9)?.extract()?,
        tup.get_item(10)?.extract()?,
        tup.get_item(11)?.extract()?,
        tup.get_item(12)?.extract()?,
        tup.get_item(13)?.extract()?,
        tup.get_item(14)?.extract()?,
        tup.get_item(15)?.extract()?,
        tup.get_item(16)?.extract()?,
        tup.get_item(17)?.extract()?,
        logloss,
    )
}

impl<'a> BinaryHolder<'a> {
    fn view(&self) -> BinaryView<'_> {
        let y = cow_slice(&self.y);
        let y_is_01 = !self.has_ties && y.iter().all(|&v| v == 0.0 || v == 1.0);
        BinaryView {
            person: self.person.view(),
            risk: cow_slice(&self.risk),
            y,
            risk_g: cow_slice(&self.risk_g),
            x_g: cow_slice(&self.x_g),
            starts: self.starts.view(),
            l1p_i_g: cow_slice(&self.l1p_i_g),
            p_i_g: cow_slice(&self.p_i_g),
            l1p_s_g: cow_slice(&self.l1p_s_g),
            p_s_g: cow_slice(&self.p_s_g),
            logloss: self.logloss.as_ref().map(cow_slice),
            has_ties: self.has_ties,
            y_is_01,
            extreme: self.extreme,
            start_intercept: self.start_intercept,
            start_slope_a: self.start_slope_a,
            start_slope_b: self.start_slope_b,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_intercept_small_impl<const FMA: bool>(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_pi: &[f64],
    occ_l1pi: &[f64],
    a: f64,
    k: f64,
    km1: f64,
) -> (f64, f64, f64) {
    let n = occ_n
        .len()
        .min(occ_pos.len())
        .min(occ_x.len())
        .min(occ_pi.len())
        .min(occ_l1pi.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g_a = [0.0_f64; 4];
    let mut h_a = [0.0_f64; 4];
    let full = n & !3;
    for ((((cn, cpos), cx), cpi), cl1) in occ_n[..n]
        .chunks_exact(4)
        .zip(occ_pos[..n].chunks_exact(4))
        .zip(occ_x[..n].chunks_exact(4))
        .zip(occ_pi[..n].chunks_exact(4))
        .zip(occ_l1pi[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let ni = cn[l];
            let pi_y = cpos[l];
            let p0 = cpi[l];
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = cl1[l] + fast_ln1p_small_t::<FMA>(u);
            let eta = a + cx[l];
            let ni_p = ni * p;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g_a[l] += pi_y - ni_p;
            h_a[l] = fmadd::<FMA>(ni_p, 1.0 - p, h_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut grad = hsum(g_a);
    let mut hess = hsum(h_a);
    for i in full..n {
        let ni = occ_n[i];
        let pi_y = occ_pos[i];
        let p0 = occ_pi[i];
        let u = km1 * p0;
        let p = (k * p0) / (1.0 + u);
        let l1p = occ_l1pi[i] + fast_ln1p_small_t::<FMA>(u);
        let eta = a + occ_x[i];
        let ni_p = ni * p;
        ll += pi_y * eta - ni * l1p;
        grad += pi_y - ni_p;
        hess = fmadd::<FMA>(ni_p, 1.0 - p, hess);
    }
    (ll, grad, hess)
}

#[allow(clippy::too_many_arguments)]
fn binary_intercept_state_compact(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_pi: &[f64],
    occ_l1pi: &[f64],
    start_intercept: f64,
    x_min: f64,
    x_max: f64,
    a: f64,
) -> (f64, f64, f64) {
    let mut ll = 0.0_f64;
    let mut grad = 0.0_f64;
    let mut hess = 0.0_f64;
    let delta = a - start_intercept;
    let eta0_min = start_intercept + x_min;
    let eta0_max = start_intercept + x_max;
    if delta.abs() <= 2.0 && eta0_min >= -600.0 && eta0_max <= 600.0 {
        let k = delta.exp();
        let km1 = delta.exp_m1();
        if km1.abs() <= 0.02 {
            #[cfg(target_arch = "x86_64")]
            {
                return match active_simd_tier() {
                    #[cfg(has_avx512)]
                    SimdTier::Avx512 => unsafe {
                        avx512::binary_intercept_small_avx512(
                            occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, a, k, km1,
                        )
                    },
                    SimdTier::Avx2Fma => unsafe {
                        avx2::binary_intercept_small_avx2(
                            occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, a, k, km1,
                        )
                    },
                    SimdTier::Scalar => binary_intercept_small_impl::<false>(
                        occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, a, k, km1,
                    ),
                };
            }
            #[cfg(target_arch = "aarch64")]
            {
                return binary_intercept_small_impl::<true>(
                    occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, a, k, km1,
                );
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                return binary_intercept_small_impl::<false>(
                    occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, a, k, km1,
                );
            }
        }
        for i in 0..occ_n.len() {
            let ni = occ_n[i];
            let pi_y = occ_pos[i];
            let p0 = occ_pi[i];
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = occ_l1pi[i]
                + if u.abs() <= 0.02 {
                    fast_ln1p_small(u)
                } else {
                    u.ln_1p()
                };
            let eta = a + occ_x[i];
            ll += pi_y * eta - ni * l1p;
            grad += pi_y - ni * p;
            hess += ni * p * (1.0 - p);
        }
    } else {
        for i in 0..occ_n.len() {
            let ni = occ_n[i];
            let pi_y = occ_pos[i];
            let eta = a + occ_x[i];
            let (l1p, p) = log1pexp_and_sigmoid(eta);
            ll += pi_y * eta - ni * l1p;
            grad += pi_y - ni * p;
            hess += ni * p * (1.0 - p);
        }
    }
    (ll, grad, hess)
}

#[allow(clippy::too_many_arguments)]
fn fit_binary_intercept_direct(
    grp_n: &[f64],
    grp_pos: &[f64],
    spec: &BinaryView<'_>,
    g_len: usize,
    start: f64,
    x_min: f64,
    x_max: f64,
    first: (f64, f64, f64),
) -> Option<f64> {
    let occ_n = &grp_n[..g_len];
    let occ_pos = &grp_pos[..g_len];
    let occ_x = &spec.x_g[..g_len];
    let occ_pi = &spec.p_i_g[..g_len];
    let occ_l1pi = &spec.l1p_i_g[..g_len];
    let mut a = start;
    let (mut ll, mut grad, mut hess) = first;
    for _ in 0..MAX_ITERATIONS {
        if not_gt(hess, 0.0) {
            break;
        }
        let mut step = grad / hess;
        if step.abs() < ACCEPT_STEP * (1.0 + a.abs()) {
            return Some(a + step);
        }
        let mut next = None;
        for _ in 0..MAX_HALVINGS {
            let st = binary_intercept_state_compact(
                occ_n,
                occ_pos,
                occ_x,
                occ_pi,
                occ_l1pi,
                start,
                x_min,
                x_max,
                a + step,
            );
            if st.0 >= ll - 1e-12 * ll.abs() {
                next = Some(st);
                break;
            }
            step *= 0.5;
        }
        let Some(st) = next else {
            break;
        };
        a += step;
        ll = st.0;
        grad = st.1;
        hess = st.2;
        if not_lt(a.abs(), MAX_COEFFICIENT) {
            break;
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_slope_small_impl<const FMA: bool>(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_ps: &[f64],
    occ_l1ps: &[f64],
    a: f64,
    b: f64,
    da: f64,
    db: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = occ_n
        .len()
        .min(occ_pos.len())
        .min(occ_x.len())
        .min(occ_ps.len())
        .min(occ_l1ps.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g0_a = [0.0_f64; 4];
    let mut g1_a = [0.0_f64; 4];
    let mut h00_a = [0.0_f64; 4];
    let mut h01_a = [0.0_f64; 4];
    let mut h11_a = [0.0_f64; 4];
    let full = n & !3;
    for ((((cn, cpos), cx), cps), cl1) in occ_n[..n]
        .chunks_exact(4)
        .zip(occ_pos[..n].chunks_exact(4))
        .zip(occ_x[..n].chunks_exact(4))
        .zip(occ_ps[..n].chunks_exact(4))
        .zip(occ_l1ps[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let ni = cn[l];
            let pi_y = cpos[l];
            let xi = cx[l];
            let p0 = cps[l];
            let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = cl1[l] + fast_ln1p_small_t::<FMA>(u);
            let eta = fmadd::<FMA>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g0_a[l] += r;
            g1_a[l] = fmadd::<FMA>(r, xi, g1_a[l]);
            h00_a[l] += v;
            h01_a[l] += vx;
            h11_a[l] = fmadd::<FMA>(vx, xi, h11_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut g0 = hsum(g0_a);
    let mut g1 = hsum(g1_a);
    let mut h00 = hsum(h00_a);
    let mut h01 = hsum(h01_a);
    let mut h11 = hsum(h11_a);
    for i in full..n {
        let ni = occ_n[i];
        let pi_y = occ_pos[i];
        let xi = occ_x[i];
        let p0 = occ_ps[i];
        let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
        let u = km1 * p0;
        let p = ((1.0 + km1) * p0) / (1.0 + u);
        let l1p = occ_l1ps[i] + fast_ln1p_small_t::<FMA>(u);
        let eta = fmadd::<FMA>(b, xi, a);
        let ni_p = ni * p;
        let r = pi_y - ni_p;
        let v = ni_p * (1.0 - p);
        let vx = v * xi;
        ll += pi_y * eta - ni * l1p;
        g0 += r;
        g1 = fmadd::<FMA>(r, xi, g1);
        h00 += v;
        h01 += vx;
        h11 = fmadd::<FMA>(vx, xi, h11);
    }
    (ll, g0, g1, h00, h01, h11)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_slope_mid_impl<const FMA: bool>(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_ps: &[f64],
    occ_l1ps: &[f64],
    a: f64,
    b: f64,
    da: f64,
    db: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = occ_n
        .len()
        .min(occ_pos.len())
        .min(occ_x.len())
        .min(occ_ps.len())
        .min(occ_l1ps.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g0_a = [0.0_f64; 4];
    let mut g1_a = [0.0_f64; 4];
    let mut h00_a = [0.0_f64; 4];
    let mut h01_a = [0.0_f64; 4];
    let mut h11_a = [0.0_f64; 4];
    let full = n & !3;
    for ((((cn, cpos), cx), cps), cl1) in occ_n[..n]
        .chunks_exact(4)
        .zip(occ_pos[..n].chunks_exact(4))
        .zip(occ_x[..n].chunks_exact(4))
        .zip(occ_ps[..n].chunks_exact(4))
        .zip(occ_l1ps[..n].chunks_exact(4))
    {
        let mut u_v = [0.0_f64; 4];
        let mut p_v = [0.0_f64; 4];
        let mut all_small = true;
        for l in 0..4 {
            let xi = cx[l];
            let p0 = cps[l];
            let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
            let u = km1 * p0;
            u_v[l] = u;
            p_v[l] = ((1.0 + km1) * p0) / (1.0 + u);
            all_small &= u.abs() <= 0.02;
        }
        let mut ln1p_v = [0.0_f64; 4];
        if all_small {
            for l in 0..4 {
                ln1p_v[l] = fast_ln1p_small_t::<FMA>(u_v[l]);
            }
        } else {
            for l in 0..4 {
                let u = u_v[l];
                ln1p_v[l] = if u.abs() <= 0.02 {
                    fast_ln1p_small_t::<FMA>(u)
                } else {
                    u.ln_1p()
                };
            }
        }
        for l in 0..4 {
            let ni = cn[l];
            let pi_y = cpos[l];
            let xi = cx[l];
            let p = p_v[l];
            let l1p = cl1[l] + ln1p_v[l];
            let eta = fmadd::<FMA>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g0_a[l] += r;
            g1_a[l] = fmadd::<FMA>(r, xi, g1_a[l]);
            h00_a[l] += v;
            h01_a[l] += vx;
            h11_a[l] = fmadd::<FMA>(vx, xi, h11_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut g0 = hsum(g0_a);
    let mut g1 = hsum(g1_a);
    let mut h00 = hsum(h00_a);
    let mut h01 = hsum(h01_a);
    let mut h11 = hsum(h11_a);
    for i in full..n {
        let ni = occ_n[i];
        let pi_y = occ_pos[i];
        let xi = occ_x[i];
        let p0 = occ_ps[i];
        let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
        let u = km1 * p0;
        let p = ((1.0 + km1) * p0) / (1.0 + u);
        let l1p = occ_l1ps[i]
            + if u.abs() <= 0.02 {
                fast_ln1p_small_t::<FMA>(u)
            } else {
                u.ln_1p()
            };
        let eta = fmadd::<FMA>(b, xi, a);
        let ni_p = ni * p;
        let r = pi_y - ni_p;
        let v = ni_p * (1.0 - p);
        let vx = v * xi;
        ll += pi_y * eta - ni * l1p;
        g0 += r;
        g1 = fmadd::<FMA>(r, xi, g1);
        h00 += v;
        h01 += vx;
        h11 = fmadd::<FMA>(vx, xi, h11);
    }
    (ll, g0, g1, h00, h01, h11)
}

#[allow(clippy::too_many_arguments)]
fn binary_slope_state_compact(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_ps: &[f64],
    occ_l1ps: &[f64],
    start_slope: (f64, f64),
    x_min: f64,
    x_max: f64,
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let (a0, b0) = start_slope;
    let da = a - a0;
    let db = b - b0;
    let eta0_0 = a0 + b0 * x_min;
    let eta0_1 = a0 + b0 * x_max;
    let eta0_min = eta0_0.min(eta0_1);
    let eta0_max = eta0_0.max(eta0_1);
    let max_abs_z = (da + db * x_min).abs().max((da + db * x_max).abs());
    if max_abs_z <= 2.0 && eta0_min >= -600.0 && eta0_max <= 600.0 {
        if max_abs_z <= 0.019 {
            #[cfg(target_arch = "x86_64")]
            {
                return match active_simd_tier() {
                    #[cfg(has_avx512)]
                    SimdTier::Avx512 => unsafe {
                        avx512::binary_slope_small_avx512(
                            occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                        )
                    },
                    SimdTier::Avx2Fma => unsafe {
                        avx2::binary_slope_small_avx2(
                            occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                        )
                    },
                    SimdTier::Scalar => binary_slope_small_impl::<false>(
                        occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                    ),
                };
            }
            #[cfg(target_arch = "aarch64")]
            {
                return binary_slope_small_impl::<true>(
                    occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                );
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                return binary_slope_small_impl::<false>(
                    occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            return match active_simd_tier() {
                #[cfg(has_avx512)]
                SimdTier::Avx512 => unsafe {
                    avx512::binary_slope_mid_avx512(
                        occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                    )
                },
                SimdTier::Avx2Fma => unsafe {
                    avx2::binary_slope_mid_avx2(
                        occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                    )
                },
                SimdTier::Scalar => binary_slope_mid_impl::<false>(
                    occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
                ),
            };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return binary_slope_mid_impl::<true>(
                occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
            );
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            return binary_slope_mid_impl::<false>(
                occ_n, occ_pos, occ_x, occ_ps, occ_l1ps, a, b, da, db,
            );
        }
    }
    let mut ll = 0.0_f64;
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut h00 = 0.0_f64;
    let mut h01 = 0.0_f64;
    let mut h11 = 0.0_f64;
    for i in 0..occ_n.len() {
        let ni = occ_n[i];
        let pi_y = occ_pos[i];
        let xi = occ_x[i];
        let eta = a + b * xi;
        let (l1p, p) = log1pexp_and_sigmoid(eta);
        let ni_p = ni * p;
        let r = pi_y - ni_p;
        let v = ni_p * (1.0 - p);
        let vx = v * xi;
        ll += pi_y * eta - ni * l1p;
        g0 += r;
        g1 += r * xi;
        h00 += v;
        h01 += vx;
        h11 += vx * xi;
    }
    (ll, g0, g1, h00, h01, h11)
}

#[allow(clippy::too_many_arguments)]
fn fit_binary_slope_direct(
    grp_n: &[f64],
    grp_pos: &[f64],
    spec: &BinaryView<'_>,
    g_len: usize,
    start: (f64, f64),
    x_min: f64,
    x_max: f64,
    first: (f64, f64, f64, f64, f64, f64),
) -> Option<f64> {
    let occ_n = &grp_n[..g_len];
    let occ_pos = &grp_pos[..g_len];
    let occ_x = &spec.x_g[..g_len];
    let occ_ps = &spec.p_s_g[..g_len];
    let occ_l1ps = &spec.l1p_s_g[..g_len];
    let (mut a, mut b) = start;
    let (mut ll, mut g0, mut g1, mut h00, mut h01, mut h11) = first;
    for _ in 0..MAX_ITERATIONS {
        let det = h00 * h11 - h01 * h01;
        if not_gt(det, 1e-300) {
            break;
        }
        let mut da = (h11 * g0 - h01 * g1) / det;
        let mut db = (h00 * g1 - h01 * g0) / det;
        if da.abs() + db.abs() < ACCEPT_STEP * (1.0 + a.abs() + b.abs()) {
            return Some(b + db);
        }
        let mut next = None;
        for _ in 0..MAX_HALVINGS {
            let st = binary_slope_state_compact(
                occ_n,
                occ_pos,
                occ_x,
                occ_ps,
                occ_l1ps,
                start,
                x_min,
                x_max,
                a + da,
                b + db,
            );
            if st.0 >= ll - 1e-12 * ll.abs() {
                next = Some(st);
                break;
            }
            da *= 0.5;
            db *= 0.5;
        }
        let Some(st) = next else {
            break;
        };
        a += da;
        b += db;
        ll = st.0;
        g0 = st.1;
        g1 = st.2;
        h00 = st.3;
        h01 = st.4;
        h11 = st.5;
        if !(a.abs() < MAX_COEFFICIENT && b.abs() < MAX_COEFFICIENT) {
            break;
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_step0_moments_impl<const FMA: bool>(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_pi: &[f64],
    occ_l1pi: &[f64],
    occ_ps: &[f64],
    occ_l1ps: &[f64],
    start_i: f64,
    start_sa: f64,
    start_sb: f64,
) -> Step0Moments {
    let n = occ_n
        .len()
        .min(occ_pos.len())
        .min(occ_x.len())
        .min(occ_pi.len())
        .min(occ_l1pi.len())
        .min(occ_ps.len())
        .min(occ_l1ps.len());
    let mut lli_a = [0.0_f64; 4];
    let mut gi_a = [0.0_f64; 4];
    let mut hi_a = [0.0_f64; 4];
    let mut lls_a = [0.0_f64; 4];
    let mut g0_a = [0.0_f64; 4];
    let mut g1_a = [0.0_f64; 4];
    let mut h00_a = [0.0_f64; 4];
    let mut h01_a = [0.0_f64; 4];
    let mut h11_a = [0.0_f64; 4];
    let full = n & !3;
    for ((((((cn, cpos), cx), cpi), cl1i), cps), cl1s) in occ_n[..n]
        .chunks_exact(4)
        .zip(occ_pos[..n].chunks_exact(4))
        .zip(occ_x[..n].chunks_exact(4))
        .zip(occ_pi[..n].chunks_exact(4))
        .zip(occ_l1pi[..n].chunks_exact(4))
        .zip(occ_ps[..n].chunks_exact(4))
        .zip(occ_l1ps[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let tot = cn[l];
            let pg = cpos[l];
            let xg = cx[l];
            let p_i = cpi[l];
            let l1p_i = cl1i[l];
            let eta_i = start_i + xg;
            let tot_pi = tot * p_i;
            lli_a[l] = fmadd::<FMA>(pg, eta_i, lli_a[l]) - tot * l1p_i;
            gi_a[l] += pg - tot_pi;
            hi_a[l] = fmadd::<FMA>(tot_pi, 1.0 - p_i, hi_a[l]);

            let p_s = cps[l];
            let l1p_s = cl1s[l];
            let eta_s = fmadd::<FMA>(start_sb, xg, start_sa);
            let tot_ps = tot * p_s;
            let res_s = pg - tot_ps;
            let var_s = tot_ps * (1.0 - p_s);
            let vx = var_s * xg;
            lls_a[l] = fmadd::<FMA>(pg, eta_s, lls_a[l]) - tot * l1p_s;
            g0_a[l] += res_s;
            g1_a[l] = fmadd::<FMA>(res_s, xg, g1_a[l]);
            h00_a[l] += var_s;
            h01_a[l] += vx;
            h11_a[l] = fmadd::<FMA>(vx, xg, h11_a[l]);
        }
    }
    let mut ll_i = hsum(lli_a);
    let mut grad_i = hsum(gi_a);
    let mut hess_i = hsum(hi_a);
    let mut ll_s = hsum(lls_a);
    let mut g0_s = hsum(g0_a);
    let mut g1_s = hsum(g1_a);
    let mut h00_s = hsum(h00_a);
    let mut h01_s = hsum(h01_a);
    let mut h11_s = hsum(h11_a);
    for i in full..n {
        let tot = occ_n[i];
        let pg = occ_pos[i];
        let xg = occ_x[i];
        let p_i = occ_pi[i];
        let l1p_i = occ_l1pi[i];
        let eta_i = start_i + xg;
        let tot_pi = tot * p_i;
        ll_i += pg * eta_i - tot * l1p_i;
        grad_i += pg - tot_pi;
        hess_i = fmadd::<FMA>(tot_pi, 1.0 - p_i, hess_i);

        let p_s = occ_ps[i];
        let l1p_s = occ_l1ps[i];
        let eta_s = fmadd::<FMA>(start_sb, xg, start_sa);
        let tot_ps = tot * p_s;
        let res_s = pg - tot_ps;
        let var_s = tot_ps * (1.0 - p_s);
        let vx = var_s * xg;
        ll_s += pg * eta_s - tot * l1p_s;
        g0_s += res_s;
        g1_s = fmadd::<FMA>(res_s, xg, g1_s);
        h00_s += var_s;
        h01_s += vx;
        h11_s = fmadd::<FMA>(vx, xg, h11_s);
    }
    ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn binary_step0_moments_simd(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_pi: &[f64],
    occ_l1pi: &[f64],
    occ_ps: &[f64],
    occ_l1ps: &[f64],
    start_i: f64,
    start_sa: f64,
    start_sb: f64,
) -> Step0Moments {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::binary_step0_moments_avx512(
                    occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, occ_ps, occ_l1ps, start_i, start_sa,
                    start_sb,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::binary_step0_moments_avx2(
                    occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, occ_ps, occ_l1ps, start_i, start_sa,
                    start_sb,
                )
            },
            SimdTier::Scalar => binary_step0_moments_impl::<false>(
                occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, occ_ps, occ_l1ps, start_i, start_sa,
                start_sb,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        binary_step0_moments_impl::<true>(
            occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, occ_ps, occ_l1ps, start_i, start_sa, start_sb,
        )
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        binary_step0_moments_impl::<false>(
            occ_n, occ_pos, occ_x, occ_pi, occ_l1pi, occ_ps, occ_l1ps, start_i, start_sa, start_sb,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_step0_moments_packed_impl<const FMA: bool>(
    packed_wy: &[u8],
    x_g: &[f64],
    p_i_g: &[f64],
    l1p_i_g: &[f64],
    p_s_g: &[f64],
    l1p_s_g: &[f64],
    start_i: f64,
    start_sa: f64,
    start_sb: f64,
) -> Step0Moments {
    let n = packed_wy
        .len()
        .min(x_g.len())
        .min(p_i_g.len())
        .min(l1p_i_g.len())
        .min(p_s_g.len())
        .min(l1p_s_g.len());
    let mut lli_a = [0.0_f64; 4];
    let mut gi_a = [0.0_f64; 4];
    let mut hi_a = [0.0_f64; 4];
    let mut lls_a = [0.0_f64; 4];
    let mut g0_a = [0.0_f64; 4];
    let mut g1_a = [0.0_f64; 4];
    let mut h00_a = [0.0_f64; 4];
    let mut h01_a = [0.0_f64; 4];
    let mut h11_a = [0.0_f64; 4];
    let full = n & !3;
    for (((((cwy, cx), cpi), cl1i), cps), cl1s) in packed_wy[..n]
        .chunks_exact(4)
        .zip(x_g[..n].chunks_exact(4))
        .zip(p_i_g[..n].chunks_exact(4))
        .zip(l1p_i_g[..n].chunks_exact(4))
        .zip(p_s_g[..n].chunks_exact(4))
        .zip(l1p_s_g[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let b = cwy[l];
            let tot = f64::from(b & 0x7F);
            let pg = if (b & 0x80) != 0 { tot } else { 0.0 };
            let xg = cx[l];
            let p_i = cpi[l];
            let l1p_i = cl1i[l];
            let eta_i = start_i + xg;
            let tot_pi = tot * p_i;
            lli_a[l] = fmadd::<FMA>(pg, eta_i, lli_a[l]) - tot * l1p_i;
            gi_a[l] += pg - tot_pi;
            hi_a[l] = fmadd::<FMA>(tot_pi, 1.0 - p_i, hi_a[l]);

            let p_s = cps[l];
            let l1p_s = cl1s[l];
            let eta_s = fmadd::<FMA>(start_sb, xg, start_sa);
            let tot_ps = tot * p_s;
            let res_s = pg - tot_ps;
            let var_s = tot_ps * (1.0 - p_s);
            let vx = var_s * xg;
            lls_a[l] = fmadd::<FMA>(pg, eta_s, lls_a[l]) - tot * l1p_s;
            g0_a[l] += res_s;
            g1_a[l] = fmadd::<FMA>(res_s, xg, g1_a[l]);
            h00_a[l] += var_s;
            h01_a[l] += vx;
            h11_a[l] = fmadd::<FMA>(vx, xg, h11_a[l]);
        }
    }
    let mut ll_i = hsum(lli_a);
    let mut grad_i = hsum(gi_a);
    let mut hess_i = hsum(hi_a);
    let mut ll_s = hsum(lls_a);
    let mut g0_s = hsum(g0_a);
    let mut g1_s = hsum(g1_a);
    let mut h00_s = hsum(h00_a);
    let mut h01_s = hsum(h01_a);
    let mut h11_s = hsum(h11_a);
    for i in full..n {
        let b = packed_wy[i];
        let tot = f64::from(b & 0x7F);
        let pg = if (b & 0x80) != 0 { tot } else { 0.0 };
        let xg = x_g[i];
        let p_i = p_i_g[i];
        let l1p_i = l1p_i_g[i];
        let eta_i = start_i + xg;
        let tot_pi = tot * p_i;
        ll_i += pg * eta_i - tot * l1p_i;
        grad_i += pg - tot_pi;
        hess_i = fmadd::<FMA>(tot_pi, 1.0 - p_i, hess_i);

        let p_s = p_s_g[i];
        let l1p_s = l1p_s_g[i];
        let eta_s = fmadd::<FMA>(start_sb, xg, start_sa);
        let tot_ps = tot * p_s;
        let res_s = pg - tot_ps;
        let var_s = tot_ps * (1.0 - p_s);
        let vx = var_s * xg;
        ll_s += pg * eta_s - tot * l1p_s;
        g0_s += res_s;
        g1_s = fmadd::<FMA>(res_s, xg, g1_s);
        h00_s += var_s;
        h01_s += vx;
        h11_s = fmadd::<FMA>(vx, xg, h11_s);
    }
    ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn binary_step0_moments_packed_simd(
    packed_wy: &[u8],
    x_g: &[f64],
    p_i_g: &[f64],
    l1p_i_g: &[f64],
    p_s_g: &[f64],
    l1p_s_g: &[f64],
    start_i: f64,
    start_sa: f64,
    start_sb: f64,
) -> Step0Moments {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::binary_step0_moments_packed_avx512(
                    packed_wy, x_g, p_i_g, l1p_i_g, p_s_g, l1p_s_g, start_i, start_sa, start_sb,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::binary_step0_moments_packed_avx2(
                    packed_wy, x_g, p_i_g, l1p_i_g, p_s_g, l1p_s_g, start_i, start_sa, start_sb,
                )
            },
            SimdTier::Scalar => binary_step0_moments_packed_impl::<false>(
                packed_wy, x_g, p_i_g, l1p_i_g, p_s_g, l1p_s_g, start_i, start_sa, start_sb,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        binary_step0_moments_packed_impl::<true>(
            packed_wy, x_g, p_i_g, l1p_i_g, p_s_g, l1p_s_g, start_i, start_sa, start_sb,
        )
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        binary_step0_moments_packed_impl::<false>(
            packed_wy, x_g, p_i_g, l1p_i_g, p_s_g, l1p_s_g, start_i, start_sa, start_sb,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_intercept_small_packed_impl<const FMA: bool>(
    packed_wy: &[u8],
    x_g: &[f64],
    p_i_g: &[f64],
    l1p_i_g: &[f64],
    a: f64,
    k: f64,
    km1: f64,
) -> (f64, f64, f64) {
    let n = packed_wy
        .len()
        .min(x_g.len())
        .min(p_i_g.len())
        .min(l1p_i_g.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g_a = [0.0_f64; 4];
    let mut h_a = [0.0_f64; 4];
    let full = n & !3;
    for (((cwy, cx), cpi), cl1) in packed_wy[..n]
        .chunks_exact(4)
        .zip(x_g[..n].chunks_exact(4))
        .zip(p_i_g[..n].chunks_exact(4))
        .zip(l1p_i_g[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let bv = cwy[l];
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let p0 = cpi[l];
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let l1p = cl1[l] + fast_ln1p_small_t::<FMA>(u);
            let eta = a + cx[l];
            let ni_p = ni * p;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g_a[l] += pi_y - ni_p;
            h_a[l] = fmadd::<FMA>(ni_p, 1.0 - p, h_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut grad = hsum(g_a);
    let mut hess = hsum(h_a);
    for i in full..n {
        let bv = packed_wy[i];
        let ni = f64::from(bv & 0x7F);
        let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
        let p0 = p_i_g[i];
        let u = km1 * p0;
        let p = (k * p0) / (1.0 + u);
        let l1p = l1p_i_g[i] + fast_ln1p_small_t::<FMA>(u);
        let eta = a + x_g[i];
        let ni_p = ni * p;
        ll += pi_y * eta - ni * l1p;
        grad += pi_y - ni_p;
        hess = fmadd::<FMA>(ni_p, 1.0 - p, hess);
    }
    (ll, grad, hess)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn binary_intercept_small_packed_simd(
    packed_wy: &[u8],
    x_g: &[f64],
    p_i_g: &[f64],
    l1p_i_g: &[f64],
    a: f64,
    k: f64,
    km1: f64,
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::binary_intercept_small_packed_avx512(
                    packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::binary_intercept_small_packed_avx2(
                    packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1,
                )
            },
            SimdTier::Scalar => binary_intercept_small_packed_impl::<false>(
                packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        binary_intercept_small_packed_impl::<true>(packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        binary_intercept_small_packed_impl::<false>(packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_slope_small_packed_impl<const FMA: bool>(
    packed_wy: &[u8],
    x_g: &[f64],
    p_s_g: &[f64],
    l1p_s_g: &[f64],
    a: f64,
    b: f64,
    da: f64,
    db: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = packed_wy
        .len()
        .min(x_g.len())
        .min(p_s_g.len())
        .min(l1p_s_g.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g0_a = [0.0_f64; 4];
    let mut g1_a = [0.0_f64; 4];
    let mut h00_a = [0.0_f64; 4];
    let mut h01_a = [0.0_f64; 4];
    let mut h11_a = [0.0_f64; 4];
    let full = n & !3;
    for (((cwy, cx), cps), cl1) in packed_wy[..n]
        .chunks_exact(4)
        .zip(x_g[..n].chunks_exact(4))
        .zip(p_s_g[..n].chunks_exact(4))
        .zip(l1p_s_g[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let bv = cwy[l];
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let xi = cx[l];
            let p0 = cps[l];
            let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let l1p = cl1[l] + fast_ln1p_small_t::<FMA>(u);
            let eta = fmadd::<FMA>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g0_a[l] += r;
            g1_a[l] = fmadd::<FMA>(r, xi, g1_a[l]);
            h00_a[l] += v;
            h01_a[l] += vx;
            h11_a[l] = fmadd::<FMA>(vx, xi, h11_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut g0 = hsum(g0_a);
    let mut g1 = hsum(g1_a);
    let mut h00 = hsum(h00_a);
    let mut h01 = hsum(h01_a);
    let mut h11 = hsum(h11_a);
    for i in full..n {
        let bv = packed_wy[i];
        let ni = f64::from(bv & 0x7F);
        let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
        let xi = x_g[i];
        let p0 = p_s_g[i];
        let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
        let u = km1 * p0;
        let p = ((1.0 + km1) * p0) / (1.0 + u);
        let l1p = l1p_s_g[i] + fast_ln1p_small_t::<FMA>(u);
        let eta = fmadd::<FMA>(b, xi, a);
        let ni_p = ni * p;
        let r = pi_y - ni_p;
        let v = ni_p * (1.0 - p);
        let vx = v * xi;
        ll += pi_y * eta - ni * l1p;
        g0 += r;
        g1 = fmadd::<FMA>(r, xi, g1);
        h00 += v;
        h01 += vx;
        h11 = fmadd::<FMA>(vx, xi, h11);
    }
    (ll, g0, g1, h00, h01, h11)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn binary_slope_small_packed_simd(
    packed_wy: &[u8],
    x_g: &[f64],
    p_s_g: &[f64],
    l1p_s_g: &[f64],
    a: f64,
    b: f64,
    da: f64,
    db: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::binary_slope_small_packed_avx512(
                    packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::binary_slope_small_packed_avx2(
                    packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db,
                )
            },
            SimdTier::Scalar => binary_slope_small_packed_impl::<false>(
                packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        binary_slope_small_packed_impl::<true>(packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        binary_slope_small_packed_impl::<false>(packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_intercept_mid_packed_impl<const FMA: bool>(
    packed_wy: &[u8],
    x_g: &[f64],
    p_i_g: &[f64],
    l1p_i_g: &[f64],
    a: f64,
    k: f64,
    km1: f64,
) -> (f64, f64, f64) {
    let n = packed_wy
        .len()
        .min(x_g.len())
        .min(p_i_g.len())
        .min(l1p_i_g.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g_a = [0.0_f64; 4];
    let mut h_a = [0.0_f64; 4];
    let full = n & !3;
    for (((cwy, cx), cpi), cl1) in packed_wy[..n]
        .chunks_exact(4)
        .zip(x_g[..n].chunks_exact(4))
        .zip(p_i_g[..n].chunks_exact(4))
        .zip(l1p_i_g[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let bv = cwy[l];
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let p0 = cpi[l];
            let u = km1 * p0;
            let p = (k * p0) / (1.0 + u);
            let ln1p_u = if u.abs() <= 0.02 {
                fast_ln1p_small_t::<FMA>(u)
            } else {
                u.ln_1p()
            };
            let l1p = cl1[l] + ln1p_u;
            let eta = a + cx[l];
            let ni_p = ni * p;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g_a[l] += pi_y - ni_p;
            h_a[l] = fmadd::<FMA>(ni_p, 1.0 - p, h_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut grad = hsum(g_a);
    let mut hess = hsum(h_a);
    for i in full..n {
        let bv = packed_wy[i];
        let ni = f64::from(bv & 0x7F);
        let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
        let p0 = p_i_g[i];
        let u = km1 * p0;
        let p = (k * p0) / (1.0 + u);
        let l1p = l1p_i_g[i]
            + if u.abs() <= 0.02 {
                fast_ln1p_small_t::<FMA>(u)
            } else {
                u.ln_1p()
            };
        let eta = a + x_g[i];
        let ni_p = ni * p;
        ll += pi_y * eta - ni * l1p;
        grad += pi_y - ni_p;
        hess = fmadd::<FMA>(ni_p, 1.0 - p, hess);
    }
    (ll, grad, hess)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn binary_intercept_mid_packed_simd(
    packed_wy: &[u8],
    x_g: &[f64],
    p_i_g: &[f64],
    l1p_i_g: &[f64],
    a: f64,
    k: f64,
    km1: f64,
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::binary_intercept_mid_packed_avx512(
                    packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::binary_intercept_mid_packed_avx2(
                    packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1,
                )
            },
            SimdTier::Scalar => binary_intercept_mid_packed_impl::<false>(
                packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        binary_intercept_mid_packed_impl::<true>(packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        binary_intercept_mid_packed_impl::<false>(packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn binary_slope_mid_packed_impl<const FMA: bool>(
    packed_wy: &[u8],
    x_g: &[f64],
    p_s_g: &[f64],
    l1p_s_g: &[f64],
    a: f64,
    b: f64,
    da: f64,
    db: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = packed_wy
        .len()
        .min(x_g.len())
        .min(p_s_g.len())
        .min(l1p_s_g.len());
    let mut ll_a = [0.0_f64; 4];
    let mut g0_a = [0.0_f64; 4];
    let mut g1_a = [0.0_f64; 4];
    let mut h00_a = [0.0_f64; 4];
    let mut h01_a = [0.0_f64; 4];
    let mut h11_a = [0.0_f64; 4];
    let full = n & !3;
    for (((cwy, cx), cps), cl1) in packed_wy[..n]
        .chunks_exact(4)
        .zip(x_g[..n].chunks_exact(4))
        .zip(p_s_g[..n].chunks_exact(4))
        .zip(l1p_s_g[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let bv = cwy[l];
            let ni = f64::from(bv & 0x7F);
            let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
            let xi = cx[l];
            let p0 = cps[l];
            let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
            let u = km1 * p0;
            let p = ((1.0 + km1) * p0) / (1.0 + u);
            let ln1p_u = if u.abs() <= 0.02 {
                fast_ln1p_small_t::<FMA>(u)
            } else {
                u.ln_1p()
            };
            let l1p = cl1[l] + ln1p_u;
            let eta = fmadd::<FMA>(b, xi, a);
            let ni_p = ni * p;
            let r = pi_y - ni_p;
            let v = ni_p * (1.0 - p);
            let vx = v * xi;
            ll_a[l] = fmadd::<FMA>(pi_y, eta, ll_a[l]) - ni * l1p;
            g0_a[l] += r;
            g1_a[l] = fmadd::<FMA>(r, xi, g1_a[l]);
            h00_a[l] += v;
            h01_a[l] += vx;
            h11_a[l] = fmadd::<FMA>(vx, xi, h11_a[l]);
        }
    }
    let mut ll = hsum(ll_a);
    let mut g0 = hsum(g0_a);
    let mut g1 = hsum(g1_a);
    let mut h00 = hsum(h00_a);
    let mut h01 = hsum(h01_a);
    let mut h11 = hsum(h11_a);
    for i in full..n {
        let bv = packed_wy[i];
        let ni = f64::from(bv & 0x7F);
        let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
        let xi = x_g[i];
        let p0 = p_s_g[i];
        let km1 = fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da));
        let u = km1 * p0;
        let p = ((1.0 + km1) * p0) / (1.0 + u);
        let l1p = l1p_s_g[i]
            + if u.abs() <= 0.02 {
                fast_ln1p_small_t::<FMA>(u)
            } else {
                u.ln_1p()
            };
        let eta = fmadd::<FMA>(b, xi, a);
        let ni_p = ni * p;
        let r = pi_y - ni_p;
        let v = ni_p * (1.0 - p);
        let vx = v * xi;
        ll += pi_y * eta - ni * l1p;
        g0 += r;
        g1 = fmadd::<FMA>(r, xi, g1);
        h00 += v;
        h01 += vx;
        h11 = fmadd::<FMA>(vx, xi, h11);
    }
    (ll, g0, g1, h00, h01, h11)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn binary_slope_mid_packed_simd(
    packed_wy: &[u8],
    x_g: &[f64],
    p_s_g: &[f64],
    l1p_s_g: &[f64],
    a: f64,
    b: f64,
    da: f64,
    db: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::binary_slope_mid_packed_avx512(
                    packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db,
                )
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::binary_slope_mid_packed_avx2(
                    packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db,
                )
            },
            SimdTier::Scalar => binary_slope_mid_packed_impl::<false>(
                packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db,
            ),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        binary_slope_mid_packed_impl::<true>(packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        binary_slope_mid_packed_impl::<false>(packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db)
    }
}

#[allow(clippy::too_many_arguments)]
fn binary_intercept_state_packed(
    packed_wy: &[u8],
    spec: &BinaryView<'_>,
    start_intercept: f64,
    x_min: f64,
    x_max: f64,
    a: f64,
) -> (f64, f64, f64) {
    let n = packed_wy.len();
    let x_g = &spec.x_g[..n];
    let p_i_g = &spec.p_i_g[..n];
    let l1p_i_g = &spec.l1p_i_g[..n];
    let delta = a - start_intercept;
    let eta0_min = start_intercept + x_min;
    let eta0_max = start_intercept + x_max;
    if delta.abs() <= 2.0 && eta0_min >= -600.0 && eta0_max <= 600.0 {
        let k = delta.exp();
        let km1 = delta.exp_m1();
        if km1.abs() <= 0.02 {
            return binary_intercept_small_packed_simd(packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1);
        }
        return binary_intercept_mid_packed_simd(packed_wy, x_g, p_i_g, l1p_i_g, a, k, km1);
    }
    let mut ll = 0.0_f64;
    let mut grad = 0.0_f64;
    let mut hess = 0.0_f64;
    for i in 0..n {
        let bv = packed_wy[i];
        if (bv & 0x7F) == 0 {
            continue;
        }
        let ni = f64::from(bv & 0x7F);
        let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
        let eta = a + x_g[i];
        let (l1p, p) = log1pexp_and_sigmoid(eta);
        ll += pi_y * eta - ni * l1p;
        grad += pi_y - ni * p;
        hess += ni * p * (1.0 - p);
    }
    (ll, grad, hess)
}

#[allow(clippy::too_many_arguments)]
fn fit_binary_intercept_packed_from(
    packed_wy: &[u8],
    spec: &BinaryView<'_>,
    start: f64,
    x_min: f64,
    x_max: f64,
    mut a: f64,
    first: (f64, f64, f64),
    rem_iters: usize,
) -> Option<f64> {
    let (mut ll, mut grad, mut hess) = first;
    for _ in 0..rem_iters {
        if not_gt(hess, 0.0) {
            break;
        }
        let mut step = grad / hess;
        if step.abs() < ACCEPT_STEP * (1.0 + a.abs()) {
            return Some(a + step);
        }
        let mut next = None;
        for _ in 0..MAX_HALVINGS {
            let st = binary_intercept_state_packed(packed_wy, spec, start, x_min, x_max, a + step);
            if st.0 >= ll - 1e-12 * ll.abs() {
                next = Some(st);
                break;
            }
            step *= 0.5;
        }
        let Some(st) = next else {
            break;
        };
        a += step;
        ll = st.0;
        grad = st.1;
        hess = st.2;
        if not_lt(a.abs(), MAX_COEFFICIENT) {
            break;
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn binary_slope_state_packed(
    packed_wy: &[u8],
    spec: &BinaryView<'_>,
    start_slope: (f64, f64),
    x_min: f64,
    x_max: f64,
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = packed_wy.len();
    let x_g = &spec.x_g[..n];
    let p_s_g = &spec.p_s_g[..n];
    let l1p_s_g = &spec.l1p_s_g[..n];
    let (a0, b0) = start_slope;
    let da = a - a0;
    let db = b - b0;
    let eta0_0 = a0 + b0 * x_min;
    let eta0_1 = a0 + b0 * x_max;
    let eta0_min = eta0_0.min(eta0_1);
    let eta0_max = eta0_0.max(eta0_1);
    let max_abs_z = (da + db * x_min).abs().max((da + db * x_max).abs());
    if max_abs_z <= 2.0 && eta0_min >= -600.0 && eta0_max <= 600.0 {
        if max_abs_z <= 0.019 {
            return binary_slope_small_packed_simd(packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db);
        }
        return binary_slope_mid_packed_simd(packed_wy, x_g, p_s_g, l1p_s_g, a, b, da, db);
    }
    let mut ll = 0.0_f64;
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut h00 = 0.0_f64;
    let mut h01 = 0.0_f64;
    let mut h11 = 0.0_f64;
    for i in 0..n {
        let bv = packed_wy[i];
        if (bv & 0x7F) == 0 {
            continue;
        }
        let ni = f64::from(bv & 0x7F);
        let pi_y = if (bv & 0x80) != 0 { ni } else { 0.0 };
        let xi = x_g[i];
        let eta = a + b * xi;
        let (l1p, p) = log1pexp_and_sigmoid(eta);
        let ni_p = ni * p;
        let r = pi_y - ni_p;
        let v = ni_p * (1.0 - p);
        let vx = v * xi;
        ll += pi_y * eta - ni * l1p;
        g0 += r;
        g1 += r * xi;
        h00 += v;
        h01 += vx;
        h11 += vx * xi;
    }
    (ll, g0, g1, h00, h01, h11)
}

#[allow(clippy::too_many_arguments)]
fn fit_binary_slope_packed_from(
    packed_wy: &[u8],
    spec: &BinaryView<'_>,
    start: (f64, f64),
    x_min: f64,
    x_max: f64,
    (mut a, mut b): (f64, f64),
    first: (f64, f64, f64, f64, f64, f64),
    rem_iters: usize,
) -> Option<f64> {
    let (mut ll, mut g0, mut g1, mut h00, mut h01, mut h11) = first;
    for _ in 0..rem_iters {
        let det = h00 * h11 - h01 * h01;
        if not_gt(det, 1e-300) {
            break;
        }
        let mut da = (h11 * g0 - h01 * g1) / det;
        let mut db = (h00 * g1 - h01 * g0) / det;
        if da.abs() + db.abs() < ACCEPT_STEP * (1.0 + a.abs() + b.abs()) {
            return Some(b + db);
        }
        let mut next = None;
        for _ in 0..MAX_HALVINGS {
            let st =
                binary_slope_state_packed(packed_wy, spec, start, x_min, x_max, a + da, b + db);
            if st.0 >= ll - 1e-12 * ll.abs() {
                next = Some(st);
                break;
            }
            da *= 0.5;
            db *= 0.5;
        }
        let Some(st) = next else {
            break;
        };
        a += da;
        b += db;
        ll = st.0;
        g0 = st.1;
        g1 = st.2;
        h00 = st.3;
        h01 = st.4;
        h11 = st.5;
        if !(a.abs() < MAX_COEFFICIENT && b.abs() < MAX_COEFFICIENT) {
            break;
        }
    }
    None
}

const BINARY_BLOCK: usize = 4_096;

#[derive(Default, Clone, Copy)]
struct BinaryScanState {
    occ: usize,
    total: f64,
    n_pos: f64,
    expected: f64,
    squared: f64,
    ll_sum: f64,
    tp: f64,
    ap_sum: f64,
    above: f64,
    sum_above: f64,
    max_w: u8,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_binary_no_ties_packed_block<P: Copy, const HAS_LL: bool>(
    counts: &[u8],
    person: &[P],
    to_usize: impl Fn(P) -> usize,
    spec: &BinaryView<'_>,
    logloss: &[f64],
    lo: usize,
    hi: usize,
    packed_wy: &mut [u8],
    st: &mut BinaryScanState,
) {
    assert!(
        hi <= person.len()
            && hi <= spec.y.len()
            && hi <= spec.risk.len()
            && hi <= spec.risk_g.len()
            && hi <= packed_wy.len()
            && (!HAS_LL || hi <= logloss.len())
    );
    let risk = spec.risk.as_ptr();
    let y = spec.y.as_ptr();
    let risk_g = spec.risk_g.as_ptr();
    let p_ll = logloss.as_ptr();
    let p_person = person.as_ptr();
    let p_wy = packed_wy.as_mut_ptr();

    let mut occ = st.occ;
    let mut total = st.total;
    let mut n_pos = st.n_pos;
    let mut expected = st.expected;
    let mut squared = st.squared;
    let mut ll_sum = st.ll_sum;
    let mut tp = st.tp;
    let mut ap_sum = st.ap_sum;
    let mut above = st.above;
    let mut sum_above = st.sum_above;
    let mut max_w = st.max_w;

    for g in (lo..hi).rev() {
        // SAFETY: `lo <= g < hi` and all slice bounds were checked above.
        let pid = to_usize(unsafe { *p_person.add(g) });
        let wu = counts[pid];
        max_w |= wu;
        let w = f64::from(wu);
        let yi = unsafe { *y.add(g) };
        let ri = unsafe { *risk.add(g) };
        let y_bit = u8::from(yi != 0.0) << 7;
        unsafe {
            *p_wy.add(g) = (wu & 0x7F) | y_bit;
        }
        let pg = w * yi;
        let ng = w - pg;
        let diff = ri - yi;
        squared += w * diff * diff;
        if HAS_LL {
            ll_sum += w * unsafe { *p_ll.add(g) };
        }
        total += w;
        n_pos += pg;
        expected += w * unsafe { *risk_g.add(g) };
        if pg > 0.0 {
            tp += pg;
            ap_sum += pg * (tp / total);
            sum_above += pg * (above + 0.5 * ng);
        }
        above += ng;
        occ += usize::from(wu != 0);
    }

    st.occ = occ;
    st.total = total;
    st.n_pos = n_pos;
    st.expected = expected;
    st.squared = squared;
    st.ll_sum = ll_sum;
    st.tp = tp;
    st.ap_sum = ap_sum;
    st.above = above;
    st.sum_above = sum_above;
    st.max_w = max_w;
}

/// Scalar/auto-vectorized fallback for 4-replicate interleaved reverse scan (`counts4: &[u32]`).
/// Caller guarantees every `to_usize(person[g]) < counts4.len()` for `lo <= g < hi` and `y` in `{0.0, 1.0}`.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn scan_binary_no_ties_packed4_block_scalar<
    P: Copy,
    const HAS_LL: bool,
    const SAME_RISK: bool,
>(
    counts4: &[u32],
    person: &[P],
    to_usize: impl Fn(P) -> usize,
    spec: &BinaryView<'_>,
    logloss: &[f64],
    lo: usize,
    hi: usize,
    packed0: &mut [u8],
    packed1: &mut [u8],
    packed2: &mut [u8],
    packed3: &mut [u8],
    scans: &mut [BinaryScanState; 4],
) {
    assert!(
        hi <= person.len()
            && hi <= spec.y.len()
            && hi <= spec.risk.len()
            && (SAME_RISK || hi <= spec.risk_g.len())
            && hi <= packed0.len()
            && hi <= packed1.len()
            && hi <= packed2.len()
            && hi <= packed3.len()
            && (!HAS_LL || hi <= logloss.len())
    );
    let p_counts4 = counts4.as_ptr();
    let p_person = person.as_ptr();
    let risk = spec.risk.as_ptr();
    let y = spec.y.as_ptr();
    let risk_g = spec.risk_g.as_ptr();
    let p_ll = logloss.as_ptr();
    let p0 = packed0.as_mut_ptr();
    let p1 = packed1.as_mut_ptr();
    let p2 = packed2.as_mut_ptr();
    let p3 = packed3.as_mut_ptr();

    let mut occ = [scans[0].occ, scans[1].occ, scans[2].occ, scans[3].occ];
    let mut total = [scans[0].total, scans[1].total, scans[2].total, scans[3].total];
    let mut expected = [
        scans[0].expected,
        scans[1].expected,
        scans[2].expected,
        scans[3].expected,
    ];
    let mut squared = [
        scans[0].squared,
        scans[1].squared,
        scans[2].squared,
        scans[3].squared,
    ];
    let mut ll_sum = [
        scans[0].ll_sum,
        scans[1].ll_sum,
        scans[2].ll_sum,
        scans[3].ll_sum,
    ];
    let mut tp = [scans[0].tp, scans[1].tp, scans[2].tp, scans[3].tp];
    let mut ap_sum = [
        scans[0].ap_sum,
        scans[1].ap_sum,
        scans[2].ap_sum,
        scans[3].ap_sum,
    ];
    let mut above = [scans[0].above, scans[1].above, scans[2].above, scans[3].above];
    let mut sum_above = [
        scans[0].sum_above,
        scans[1].sum_above,
        scans[2].sum_above,
        scans[3].sum_above,
    ];
    let mut max_w_u32 = 0_u32;

    for g in (lo..hi).rev() {
        let pid = to_usize(unsafe { *p_person.add(g) });
        debug_assert!(pid < counts4.len());
        let raw4 = unsafe { *p_counts4.add(pid) };
        max_w_u32 |= raw4;
        let w = [
            f64::from(raw4 as u8),
            f64::from((raw4 >> 8) as u8),
            f64::from((raw4 >> 16) as u8),
            f64::from((raw4 >> 24) as u8),
        ];
        occ[0] += usize::from((raw4 as u8) != 0);
        occ[1] += usize::from(((raw4 >> 8) as u8) != 0);
        occ[2] += usize::from(((raw4 >> 16) as u8) != 0);
        occ[3] += usize::from(((raw4 >> 24) as u8) != 0);
        let ri = unsafe { *risk.add(g) };
        let yi = unsafe { *y.add(g) };
        let rg = if SAME_RISK {
            ri
        } else {
            unsafe { *risk_g.add(g) }
        };
        let ll_g = if HAS_LL {
            unsafe { *p_ll.add(g) }
        } else {
            0.0
        };
        let base4 = raw4 & 0x7F7F_7F7F;
        if yi == 0.0 {
            unsafe {
                *p0.add(g) = base4 as u8;
                *p1.add(g) = (base4 >> 8) as u8;
                *p2.add(g) = (base4 >> 16) as u8;
                *p3.add(g) = (base4 >> 24) as u8;
            }
            let r2 = ri * ri;
            for t in 0..4 {
                total[t] += w[t];
                expected[t] += w[t] * rg;
                squared[t] += w[t] * r2;
                if HAS_LL {
                    ll_sum[t] += w[t] * ll_g;
                }
                above[t] += w[t];
            }
        } else {
            let packed4 = base4 | 0x8080_8080;
            unsafe {
                *p0.add(g) = packed4 as u8;
                *p1.add(g) = (packed4 >> 8) as u8;
                *p2.add(g) = (packed4 >> 16) as u8;
                *p3.add(g) = (packed4 >> 24) as u8;
            }
            let diff = ri - 1.0;
            let d2 = diff * diff;
            for t in 0..4 {
                total[t] += w[t];
                expected[t] += w[t] * rg;
                squared[t] += w[t] * d2;
                if HAS_LL {
                    ll_sum[t] += w[t] * ll_g;
                }
                tp[t] += w[t];
                sum_above[t] += w[t] * above[t];
                let safe_tot = total[t].max(1.0);
                ap_sum[t] += w[t] * (tp[t] / safe_tot);
            }
        }
    }

    for t in 0..4 {
        scans[t].occ = occ[t];
        scans[t].total = total[t];
        scans[t].n_pos = tp[t];
        scans[t].expected = expected[t];
        scans[t].squared = squared[t];
        scans[t].ll_sum = ll_sum[t];
        scans[t].tp = tp[t];
        scans[t].ap_sum = ap_sum[t];
        scans[t].above = above[t];
        scans[t].sum_above = sum_above[t];
        scans[t].max_w |= (max_w_u32 >> (8 * t)) as u8;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn scan_binary_no_ties_packed4_block<
    P: Copy,
    const HAS_LL: bool,
    const SAME_RISK: bool,
>(
    counts4: &[u32],
    person: &[P],
    to_usize: impl Fn(P) -> usize,
    spec: &BinaryView<'_>,
    logloss: &[f64],
    lo: usize,
    hi: usize,
    packed_bufs: &mut [Vec<u8>; 4],
    scans: &mut [BinaryScanState; 4],
) {
    let (s0, rest) = packed_bufs.split_first_mut().unwrap();
    let (s1, rest) = rest.split_first_mut().unwrap();
    let (s2, rest) = rest.split_first_mut().unwrap();
    let s3 = &mut rest[0];
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx2::scan_binary_no_ties_packed4_block_avx2::<P, HAS_LL, SAME_RISK>(
                    counts4, person, to_usize, spec, logloss, lo, hi, s0, s1, s2, s3, scans,
                );
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::scan_binary_no_ties_packed4_block_avx2::<P, HAS_LL, SAME_RISK>(
                    counts4, person, to_usize, spec, logloss, lo, hi, s0, s1, s2, s3, scans,
                );
            },
            SimdTier::Scalar => unsafe {
                scan_binary_no_ties_packed4_block_scalar::<P, HAS_LL, SAME_RISK>(
                    counts4, person, to_usize, spec, logloss, lo, hi, s0, s1, s2, s3, scans,
                );
            },
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        scan_binary_no_ties_packed4_block_scalar::<P, HAS_LL, SAME_RISK>(
            counts4, person, to_usize, spec, logloss, lo, hi, s0, s1, s2, s3, scans,
        );
    }
}

#[inline]
fn fill_binary_base_metrics(
    st: &BinaryScanState,
    has_ll: bool,
    n: usize,
    extreme: usize,
    values: &mut [f64; 9],
    codes: &mut [u8; 9],
) -> (bool, bool) {
    if st.total <= 0.0 {
        codes.fill(1);
        return (false, false);
    }
    if has_ll {
        values[8] = st.ll_sum / st.total;
    }
    let n_neg = st.total - st.n_pos;
    let one_class = if st.n_pos <= 0.0 {
        2_u8
    } else if n_neg <= 0.0 {
        3_u8
    } else {
        0_u8
    };
    let constant = st.occ < 2;

    if one_class != 0 {
        codes[0] = one_class;
    } else if constant {
        codes[0] = 4;
    } else {
        values[0] = (1.0 - st.sum_above / (st.n_pos * n_neg)).clamp(0.0, 1.0);
    }

    if st.n_pos <= 0.0 {
        codes[1] = 2;
    } else {
        values[1] = st.ap_sum / st.n_pos;
    }

    let observed = st.n_pos / st.total;
    let brier = st.squared / st.total;
    values[2] = brier;
    let reference = observed * (1.0 - observed);
    if reference > 0.0 {
        values[3] = 1.0 - brier / reference;
    } else {
        codes[3] = 7;
    }
    values[4] = observed - st.expected / st.total;
    if st.expected > 0.0 {
        values[7] = st.n_pos / st.expected;
    } else {
        codes[7] = 6;
    }

    if one_class != 0 {
        codes[5] = 8;
        codes[6] = 8;
        return (false, false);
    }
    if extreme > 0 {
        let ec = if extreme == n { 10 } else { 9 };
        codes[5] = ec;
        codes[6] = ec;
        return (false, false);
    }
    if constant {
        codes[6] = 5;
        return (true, false);
    }
    (true, true)
}

#[inline]
fn packed_endpoints_and_sep(packed_wy: &[u8], x_g: &[f64]) -> (f64, f64, bool) {
    let x_min = packed_wy
        .iter()
        .position(|&b| (b & 0x7F) != 0)
        .map_or(f64::INFINITY, |i| x_g[i]);
    let x_max = packed_wy
        .iter()
        .rposition(|&b| (b & 0x7F) != 0)
        .map_or(f64::NEG_INFINITY, |i| x_g[i]);
    let min_x_pos = packed_wy
        .iter()
        .position(|&b| b > 0x80)
        .map_or(f64::INFINITY, |i| x_g[i]);
    let max_x_pos = packed_wy
        .iter()
        .rposition(|&b| b > 0x80)
        .map_or(f64::NEG_INFINITY, |i| x_g[i]);
    let min_x_neg = packed_wy
        .iter()
        .position(|&b| b != 0 && b < 0x80)
        .map_or(f64::INFINITY, |i| x_g[i]);
    let max_x_neg = packed_wy
        .iter()
        .rposition(|&b| b != 0 && b < 0x80)
        .map_or(f64::NEG_INFINITY, |i| x_g[i]);
    let separated = max_x_neg <= min_x_pos || max_x_pos <= min_x_neg;
    (x_min, x_max, separated)
}

#[inline]
fn add_step0(dst: &mut Step0Moments, rhs: Step0Moments) {
    (dst.0).0 += (rhs.0).0;
    (dst.0).1 += (rhs.0).1;
    (dst.0).2 += (rhs.0).2;
    (dst.1).0 += (rhs.1).0;
    (dst.1).1 += (rhs.1).1;
    (dst.1).2 += (rhs.1).2;
    (dst.1).3 += (rhs.1).3;
    (dst.1).4 += (rhs.1).4;
    (dst.1).5 += (rhs.1).5;
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_binary_no_ties_f64<C: CountVal, P: Copy, const HAS_LL: bool>(
    counts: &[C],
    person: &[P],
    to_usize: impl Fn(P) -> usize,
    spec: &BinaryView<'_>,
    logloss: &[f64],
    grp_n: &mut [f64],
    grp_pos: &mut [f64],
) -> BinaryScanState {
    let n = spec.risk.len();
    assert!(
        person.len() >= n
            && spec.y.len() >= n
            && spec.risk_g.len() >= n
            && (!HAS_LL || logloss.len() >= n)
            && grp_n.len() >= n
            && grp_pos.len() >= n
    );
    let risk = spec.risk.as_ptr();
    let y = spec.y.as_ptr();
    let risk_g = spec.risk_g.as_ptr();
    let p_ll = logloss.as_ptr();
    let p_person = person.as_ptr();
    let gn = grp_n.as_mut_ptr();
    let gp = grp_pos.as_mut_ptr();

    let mut st = BinaryScanState::default();
    for g in (0..n).rev() {
        // SAFETY: `g < n` and all slice bounds were asserted above.
        let pid = to_usize(unsafe { *p_person.add(g) });
        let w = counts[pid].as_f64();
        let yi = unsafe { *y.add(g) };
        let ri = unsafe { *risk.add(g) };
        let pg = w * yi;
        let ng = w - pg;
        let diff = ri - yi;
        st.squared += w * diff * diff;
        if HAS_LL {
            st.ll_sum += w * unsafe { *p_ll.add(g) };
        }
        st.total += w;
        st.n_pos += pg;
        st.expected += w * unsafe { *risk_g.add(g) };
        if pg > 0.0 {
            st.tp += pg;
            st.ap_sum += pg * (st.tp / st.total);
            st.sum_above += pg * (st.above + 0.5 * ng);
        }
        st.above += ng;
        st.occ += usize::from(w != 0.0);
        unsafe {
            *gn.add(g) = w;
            *gp.add(g) = pg;
        }
    }
    st
}

fn binary_metrics_core_packed_u8(
    counts: &[u8],
    spec: &BinaryView<'_>,
    packed_wy: &mut Vec<u8>,
) -> Option<([f64; 9], [u8; 9])> {
    let n = spec.risk.len();
    ensure_len(packed_wy, n);
    let pwy = &mut packed_wy[..n];
    let has_ll = spec.logloss.is_some();
    let ll_slice: &[f64] = spec.logloss.as_deref().unwrap_or(&[]);

    let mut st = BinaryScanState::default();
    let mut step0: Step0Moments = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    let mut hi = n;
    while hi > 0 {
        let lo = hi.saturating_sub(BINARY_BLOCK);
        match (&spec.person, has_ll) {
            (IntSlice::I64(p), true) => scan_binary_no_ties_packed_block::<_, true>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                lo,
                hi,
                pwy,
                &mut st,
            ),
            (IntSlice::I64(p), false) => scan_binary_no_ties_packed_block::<_, false>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                lo,
                hi,
                pwy,
                &mut st,
            ),
            (IntSlice::I32(p), true) => scan_binary_no_ties_packed_block::<_, true>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                lo,
                hi,
                pwy,
                &mut st,
            ),
            (IntSlice::I32(p), false) => scan_binary_no_ties_packed_block::<_, false>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                lo,
                hi,
                pwy,
                &mut st,
            ),
        }
        if (st.max_w & 0x80) != 0 {
            return None;
        }
        if spec.extreme == 0 {
            let m = binary_step0_moments_packed_simd(
                &pwy[lo..hi],
                &spec.x_g[lo..hi],
                &spec.p_i_g[lo..hi],
                &spec.l1p_i_g[lo..hi],
                &spec.p_s_g[lo..hi],
                &spec.l1p_s_g[lo..hi],
                spec.start_intercept,
                spec.start_slope_a,
                spec.start_slope_b,
            );
            add_step0(&mut step0, m);
        }
        hi = lo;
    }

    let mut values = [f64::NAN; 9];
    let mut codes = [0_u8; 9];
    let (need_i, need_s) =
        fill_binary_base_metrics(&st, has_ll, n, spec.extreme, &mut values, &mut codes);
    if !need_i {
        return Some((values, codes));
    }

    let (x_min, x_max, separated) = packed_endpoints_and_sep(pwy, &spec.x_g[..n]);
    match fit_binary_intercept_packed_from(
        pwy,
        spec,
        spec.start_intercept,
        x_min,
        x_max,
        spec.start_intercept,
        step0.0,
        MAX_ITERATIONS,
    ) {
        Some(a) => values[5] = a,
        None => codes[5] = 11,
    }
    if need_s {
        if separated {
            codes[6] = 12;
        } else {
            match fit_binary_slope_packed_from(
                pwy,
                spec,
                (spec.start_slope_a, spec.start_slope_b),
                x_min,
                x_max,
                (spec.start_slope_a, spec.start_slope_b),
                step0.1,
                MAX_ITERATIONS,
            ) {
                Some(b) => values[6] = b,
                None => codes[6] = 13,
            }
        }
    }
    Some((values, codes))
}

fn binary_metrics_core<C: CountVal>(
    counts: &[C],
    spec: &BinaryView<'_>,
    scratch: &mut BinaryScratch,
) -> ([f64; 9], [u8; 9]) {
    let mut values = [f64::NAN; 9];
    let mut codes = [0_u8; 9];
    let n = spec.risk.len();
    if n == 0 {
        codes.fill(1);
        return (values, codes);
    }

    // Fast 1-byte/row packed zero-copy path when `!has_ties`, `y ∈ {0, 1}`, and `C` is `u8`.
    if !spec.has_ties && spec.y_is_01 && C::IS_U8 {
        // SAFETY: `C::IS_U8` is true only for `u8` (`size_of::<C>() == 1`).
        let u8_counts: &[u8] =
            unsafe { std::slice::from_raw_parts(counts.as_ptr().cast::<u8>(), counts.len()) };
        if let Some(res) = binary_metrics_core_packed_u8(u8_counts, spec, &mut scratch.packed_wy) {
            return res;
        }
    }

    let g_len = if spec.has_ties {
        spec.starts.len()
    } else {
        n
    };
    ensure_len(&mut scratch.grp_n, g_len);
    ensure_len(&mut scratch.grp_pos, g_len);

    let has_ll = spec.logloss.is_some();
    let ll_slice: &[f64] = spec.logloss.as_deref().unwrap_or(&[]);

    let st = if !spec.has_ties {
        match (&spec.person, has_ll) {
            (IntSlice::I64(p), true) => scan_binary_no_ties_f64::<_, _, true>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                &mut scratch.grp_n,
                &mut scratch.grp_pos,
            ),
            (IntSlice::I64(p), false) => scan_binary_no_ties_f64::<_, _, false>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                &mut scratch.grp_n,
                &mut scratch.grp_pos,
            ),
            (IntSlice::I32(p), true) => scan_binary_no_ties_f64::<_, _, true>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                &mut scratch.grp_n,
                &mut scratch.grp_pos,
            ),
            (IntSlice::I32(p), false) => scan_binary_no_ties_f64::<_, _, false>(
                counts,
                p,
                |v| v as usize,
                spec,
                ll_slice,
                &mut scratch.grp_n,
                &mut scratch.grp_pos,
            ),
        }
    } else {
        let mut st = BinaryScanState::default();
        let mut flagged = 0.0_f64;
        for g in (0..g_len).rev() {
            let r0 = spec.starts.get_usize(g);
            let r1 = if g + 1 < g_len {
                spec.starts.get_usize(g + 1)
            } else {
                n
            };
            let mut pg = 0.0_f64;
            let mut ng = 0.0_f64;
            for idx in r0..r1 {
                let w = counts[spec.person.get_usize(idx)].as_f64();
                if w == 0.0 {
                    continue;
                }
                let yi = spec.y[idx];
                let ri = spec.risk[idx];
                let p = w * yi;
                pg += p;
                ng += w - p;
                let diff = ri - yi;
                st.squared += w * diff * diff;
                if has_ll {
                    st.ll_sum += w * ll_slice[idx];
                }
            }
            let tot_g = pg + ng;
            scratch.grp_n[g] = tot_g;
            scratch.grp_pos[g] = pg;
            if tot_g == 0.0 {
                continue;
            }
            let rg = spec.risk_g[g];
            st.total += tot_g;
            st.n_pos += pg;
            st.expected += tot_g * rg;
            st.tp += pg;
            flagged += tot_g;
            if pg > 0.0 && flagged > 0.0 {
                st.ap_sum += pg * (st.tp / flagged);
            }
            st.sum_above += pg * (st.above + 0.5 * ng);
            st.above += ng;
            st.occ += 1;
        }
        st
    };

    let (need_i, need_s) =
        fill_binary_base_metrics(&st, has_ll, n, spec.extreme, &mut values, &mut codes);
    if !need_i {
        return (values, codes);
    }

    let grp_n_s = &scratch.grp_n[..g_len];
    let grp_pos_s = &scratch.grp_pos[..g_len];
    let x_g_s = &spec.x_g[..g_len];

    let ((ll_i, grad_i, hess_i), (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s)) =
        binary_step0_moments_simd(
            grp_n_s,
            grp_pos_s,
            x_g_s,
            &spec.p_i_g[..g_len],
            &spec.l1p_i_g[..g_len],
            &spec.p_s_g[..g_len],
            &spec.l1p_s_g[..g_len],
            spec.start_intercept,
            spec.start_slope_a,
            spec.start_slope_b,
        );

    // grp_n_s / x_g_s are in ascending risk/logit order.
    let x_min = grp_n_s
        .iter()
        .position(|&ni| ni > 0.0)
        .map_or(f64::INFINITY, |idx| x_g_s[idx]);
    let x_max = grp_n_s
        .iter()
        .rposition(|&ni| ni > 0.0)
        .map_or(f64::NEG_INFINITY, |idx| x_g_s[idx]);

    match fit_binary_intercept_direct(
        grp_n_s,
        grp_pos_s,
        spec,
        g_len,
        spec.start_intercept,
        x_min,
        x_max,
        (ll_i, grad_i, hess_i),
    ) {
        Some(a) => values[5] = a,
        None => codes[5] = 11,
    }
    if need_s {
        let min_x_pos = grp_pos_s
            .iter()
            .position(|&p| p > 0.0)
            .map_or(f64::INFINITY, |idx| x_g_s[idx]);
        let max_x_pos = grp_pos_s
            .iter()
            .rposition(|&p| p > 0.0)
            .map_or(f64::NEG_INFINITY, |idx| x_g_s[idx]);
        let min_x_neg = grp_n_s
            .iter()
            .zip(grp_pos_s.iter())
            .position(|(&ni, &pi)| ni > pi)
            .map_or(f64::INFINITY, |idx| x_g_s[idx]);
        let max_x_neg = grp_n_s
            .iter()
            .zip(grp_pos_s.iter())
            .rposition(|(&ni, &pi)| ni > pi)
            .map_or(f64::NEG_INFINITY, |idx| x_g_s[idx]);
        if max_x_neg <= min_x_pos || max_x_pos <= min_x_neg {
            codes[6] = 12;
        } else {
            match fit_binary_slope_direct(
                grp_n_s,
                grp_pos_s,
                spec,
                g_len,
                (spec.start_slope_a, spec.start_slope_b),
                x_min,
                x_max,
                (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s),
            ) {
                Some(b) => values[6] = b,
                None => codes[6] = 13,
            }
        }
    }
    (values, codes)
}

/// L2-tiled 4-replicate evaluator for `no_ties` + `y ∈ {0, 1}` + interleaved `counts4: &[u32]`:
/// streams `counts4` with 1 random gather per 4 replicates (4× fewer cache/TLB misses) and
/// streams read-only `spec` arrays ONCE per 4 replicates in `BINARY_BLOCK` chunks during both
/// the fused 4-wide reverse scan/Step-0 pass and synchronized Newton iterations.
///
/// Caller guarantees every `spec.person[g]` is `< counts4.len()` and `1 <= tlen <= 4`
/// (with lanes `tlen..4` zeroed in `counts4`).
#[allow(clippy::too_many_arguments)]
unsafe fn binary_metrics_tiled_packed4(
    counts4: &[u32],
    tlen: usize,
    spec: &BinaryView<'_>,
    packed_bufs: &mut [Vec<u8>; 4],
    fallback_scratch: &mut BinaryScratch,
    out_tile: &mut [f64],
) {
    const B_TILE: usize = 4;
    let n = spec.risk.len();
    if n == 0 {
        for t in 0..tlen {
            out_tile[t * 9..(t + 1) * 9].fill(f64::NAN);
        }
        return;
    }
    for buf in packed_bufs.iter_mut() {
        ensure_len(buf, n);
    }

    let has_ll = spec.logloss.is_some();
    let same_risk = spec.risk_g.as_ptr() == spec.risk.as_ptr();
    let ll_slice: &[f64] = spec.logloss.as_deref().unwrap_or(&[]);
    let mut scans = [BinaryScanState::default(); B_TILE];
    let mut step0s: [Step0Moments; B_TILE] =
        [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)); B_TILE];

    // Pass 1: fused 4-replicate L2-blocked reverse scan + L1-hot Step-0 SIMD.
    let mut hi = n;
    while hi > 0 {
        let lo = hi.saturating_sub(BINARY_BLOCK);
        match (&spec.person, has_ll, same_risk) {
            (IntSlice::I64(p), true, true) => unsafe {
                scan_binary_no_ties_packed4_block::<_, true, true>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I64(p), true, false) => unsafe {
                scan_binary_no_ties_packed4_block::<_, true, false>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I64(p), false, true) => unsafe {
                scan_binary_no_ties_packed4_block::<_, false, true>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I64(p), false, false) => unsafe {
                scan_binary_no_ties_packed4_block::<_, false, false>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I32(p), true, true) => unsafe {
                scan_binary_no_ties_packed4_block::<_, true, true>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I32(p), true, false) => unsafe {
                scan_binary_no_ties_packed4_block::<_, true, false>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I32(p), false, true) => unsafe {
                scan_binary_no_ties_packed4_block::<_, false, true>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
            (IntSlice::I32(p), false, false) => unsafe {
                scan_binary_no_ties_packed4_block::<_, false, false>(
                    counts4,
                    p,
                    |v| v as usize,
                    spec,
                    ll_slice,
                    lo,
                    hi,
                    packed_bufs,
                    &mut scans,
                );
            },
        }
        if spec.extreme == 0 {
            let x_b = &spec.x_g[lo..hi];
            let pi_b = &spec.p_i_g[lo..hi];
            let l1i_b = &spec.l1p_i_g[lo..hi];
            let ps_b = &spec.p_s_g[lo..hi];
            let l1s_b = &spec.l1p_s_g[lo..hi];
            for t in 0..tlen {
                if (scans[t].max_w & 0x80) == 0 {
                    let m = binary_step0_moments_packed_simd(
                        &packed_bufs[t][lo..hi],
                        x_b,
                        pi_b,
                        l1i_b,
                        ps_b,
                        l1s_b,
                        spec.start_intercept,
                        spec.start_slope_a,
                        spec.start_slope_b,
                    );
                    add_step0(&mut step0s[t], m);
                }
            }
        }
        hi = lo;
    }

    let mut values_all = [[f64::NAN; 9]; B_TILE];
    let mut codes_all = [[0_u8; 9]; B_TILE];
    let mut x_min = [0.0_f64; B_TILE];
    let mut x_max = [0.0_f64; B_TILE];

    // Per-replicate Newton state for synchronized fast-path rounds
    let mut i_active = [false; B_TILE];
    let mut i_fallback = [false; B_TILE];
    let mut i_iters = [0usize; B_TILE];
    let mut i_a = [spec.start_intercept; B_TILE];
    let mut i_st = [(0.0_f64, 0.0_f64, 0.0_f64); B_TILE];

    let mut s_active = [false; B_TILE];
    let mut s_fallback = [false; B_TILE];
    let mut s_iters = [0usize; B_TILE];
    let mut s_a = [spec.start_slope_a; B_TILE];
    let mut s_b = [spec.start_slope_b; B_TILE];
    let mut s_st = [(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); B_TILE];

    for t in 0..tlen {
        if (scans[t].max_w & 0x80) != 0 {
            let sh = (8 * t) as u32;
            let lane_c: Vec<u8> = counts4.iter().map(|&w| (w >> sh) as u8).collect();
            let (vals, _) = binary_metrics_core(&lane_c, spec, fallback_scratch);
            values_all[t] = vals;
            continue;
        }
        let (need_i, need_s) = fill_binary_base_metrics(
            &scans[t],
            has_ll,
            n,
            spec.extreme,
            &mut values_all[t],
            &mut codes_all[t],
        );
        if !need_i {
            continue;
        }
        let (xmin, xmax, separated) = packed_endpoints_and_sep(&packed_bufs[t][..n], &spec.x_g[..n]);
        x_min[t] = xmin;
        x_max[t] = xmax;
        i_active[t] = true;
        i_st[t] = step0s[t].0;
        if need_s {
            if separated {
                codes_all[t][6] = 12;
            } else {
                s_active[t] = true;
                s_st[t] = step0s[t].1;
            }
        }
    }

    // Synchronized L2-tiled Newton rounds (handles >99.9% of bootstrap replicates in 2 passes).
    const MAX_TILED_ROUNDS: usize = 4;
    for _round in 0..MAX_TILED_ROUNDS {
        let mut i_eval = [false; B_TILE];
        let mut i_is_small = [false; B_TILE];
        let mut i_step = [0.0_f64; B_TILE];
        let mut i_cand = [0.0_f64; B_TILE];
        let mut i_k = [0.0_f64; B_TILE];
        let mut i_km1 = [0.0_f64; B_TILE];

        let mut s_eval = [false; B_TILE];
        let mut s_is_small = [false; B_TILE];
        let mut s_da_step = [0.0_f64; B_TILE];
        let mut s_db_step = [0.0_f64; B_TILE];
        let mut s_cand_a = [0.0_f64; B_TILE];
        let mut s_cand_b = [0.0_f64; B_TILE];
        let mut s_da0 = [0.0_f64; B_TILE];
        let mut s_db0 = [0.0_f64; B_TILE];

        let mut any_eval = false;
        for t in 0..tlen {
            if i_active[t] {
                let (_ll, grad, hess) = i_st[t];
                if not_gt(hess, 0.0) {
                    i_active[t] = false;
                    codes_all[t][5] = 11;
                } else {
                    let step = grad / hess;
                    if step.abs() < ACCEPT_STEP * (1.0 + i_a[t].abs()) {
                        values_all[t][5] = i_a[t] + step;
                        i_active[t] = false;
                    } else {
                        let cand = i_a[t] + step;
                        let delta = cand - spec.start_intercept;
                        let eta0_min = spec.start_intercept + x_min[t];
                        let eta0_max = spec.start_intercept + x_max[t];
                        if delta.abs() <= 2.0 && eta0_min >= -600.0 && eta0_max <= 600.0 {
                            let km1 = delta.exp_m1();
                            i_eval[t] = true;
                            i_is_small[t] = km1.abs() <= 0.02;
                            i_step[t] = step;
                            i_cand[t] = cand;
                            i_k[t] = delta.exp();
                            i_km1[t] = km1;
                            any_eval = true;
                        } else {
                            i_active[t] = false;
                            i_fallback[t] = true;
                        }
                    }
                }
            }
            if s_active[t] {
                let (_ll, g0, g1, h00, h01, h11) = s_st[t];
                let det = h00 * h11 - h01 * h01;
                if not_gt(det, 1e-300) {
                    s_active[t] = false;
                    codes_all[t][6] = 13;
                } else {
                    let da = (h11 * g0 - h01 * g1) / det;
                    let db = (h00 * g1 - h01 * g0) / det;
                    if da.abs() + db.abs() < ACCEPT_STEP * (1.0 + s_a[t].abs() + s_b[t].abs()) {
                        values_all[t][6] = s_b[t] + db;
                        s_active[t] = false;
                    } else {
                        let ca = s_a[t] + da;
                        let cb = s_b[t] + db;
                        let da0 = ca - spec.start_slope_a;
                        let db0 = cb - spec.start_slope_b;
                        let eta0_0 = spec.start_slope_a + spec.start_slope_b * x_min[t];
                        let eta0_1 = spec.start_slope_a + spec.start_slope_b * x_max[t];
                        let eta0_min = eta0_0.min(eta0_1);
                        let eta0_max = eta0_0.max(eta0_1);
                        let max_abs_z = (da0 + db0 * x_min[t])
                            .abs()
                            .max((da0 + db0 * x_max[t]).abs());
                        if max_abs_z <= 2.0 && eta0_min >= -600.0 && eta0_max <= 600.0 {
                            s_eval[t] = true;
                            s_is_small[t] = max_abs_z <= 0.019;
                            s_da_step[t] = da;
                            s_db_step[t] = db;
                            s_cand_a[t] = ca;
                            s_cand_b[t] = cb;
                            s_da0[t] = da0;
                            s_db0[t] = db0;
                            any_eval = true;
                        } else {
                            s_active[t] = false;
                            s_fallback[t] = true;
                        }
                    }
                }
            }
        }
        if !any_eval {
            break;
        }

        let mut i_acc = [(0.0_f64, 0.0_f64, 0.0_f64); B_TILE];
        let mut s_acc = [(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); B_TILE];
        let mut lo = 0usize;
        while lo < n {
            let hi = (lo + BINARY_BLOCK).min(n);
            let x_b = &spec.x_g[lo..hi];
            let pi_b = &spec.p_i_g[lo..hi];
            let l1i_b = &spec.l1p_i_g[lo..hi];
            let ps_b = &spec.p_s_g[lo..hi];
            let l1s_b = &spec.l1p_s_g[lo..hi];
            for t in 0..tlen {
                if i_eval[t] {
                    let r = if i_is_small[t] {
                        binary_intercept_small_packed_simd(
                            &packed_bufs[t][lo..hi],
                            x_b,
                            pi_b,
                            l1i_b,
                            i_cand[t],
                            i_k[t],
                            i_km1[t],
                        )
                    } else {
                        binary_intercept_mid_packed_simd(
                            &packed_bufs[t][lo..hi],
                            x_b,
                            pi_b,
                            l1i_b,
                            i_cand[t],
                            i_k[t],
                            i_km1[t],
                        )
                    };
                    i_acc[t].0 += r.0;
                    i_acc[t].1 += r.1;
                    i_acc[t].2 += r.2;
                }
                if s_eval[t] {
                    let r = if s_is_small[t] {
                        binary_slope_small_packed_simd(
                            &packed_bufs[t][lo..hi],
                            x_b,
                            ps_b,
                            l1s_b,
                            s_cand_a[t],
                            s_cand_b[t],
                            s_da0[t],
                            s_db0[t],
                        )
                    } else {
                        binary_slope_mid_packed_simd(
                            &packed_bufs[t][lo..hi],
                            x_b,
                            ps_b,
                            l1s_b,
                            s_cand_a[t],
                            s_cand_b[t],
                            s_da0[t],
                            s_db0[t],
                        )
                    };
                    s_acc[t].0 += r.0;
                    s_acc[t].1 += r.1;
                    s_acc[t].2 += r.2;
                    s_acc[t].3 += r.3;
                    s_acc[t].4 += r.4;
                    s_acc[t].5 += r.5;
                }
            }
            lo = hi;
        }

        for t in 0..tlen {
            if i_eval[t] {
                let ll_old = i_st[t].0;
                if i_acc[t].0 >= ll_old - 1e-12 * ll_old.abs() {
                    i_a[t] += i_step[t];
                    i_st[t] = i_acc[t];
                    i_iters[t] += 1;
                    if not_lt(i_a[t].abs(), MAX_COEFFICIENT) {
                        i_active[t] = false;
                        codes_all[t][5] = 11;
                    }
                } else {
                    i_active[t] = false;
                    i_fallback[t] = true;
                }
            }
            if s_eval[t] {
                let ll_old = s_st[t].0;
                if s_acc[t].0 >= ll_old - 1e-12 * ll_old.abs() {
                    s_a[t] += s_da_step[t];
                    s_b[t] += s_db_step[t];
                    s_st[t] = s_acc[t];
                    s_iters[t] += 1;
                    if !(s_a[t].abs() < MAX_COEFFICIENT && s_b[t].abs() < MAX_COEFFICIENT) {
                        s_active[t] = false;
                        codes_all[t][6] = 13;
                    }
                } else {
                    s_active[t] = false;
                    s_fallback[t] = true;
                }
            }
        }
    }

    // Finish any replicate that needs extra iterations, Armijo halving, or mid/large-step evals.
    for t in 0..tlen {
        if i_active[t] || i_fallback[t] {
            match fit_binary_intercept_packed_from(
                &packed_bufs[t][..n],
                spec,
                spec.start_intercept,
                x_min[t],
                x_max[t],
                i_a[t],
                i_st[t],
                MAX_ITERATIONS.saturating_sub(i_iters[t]),
            ) {
                Some(a) => values_all[t][5] = a,
                None => codes_all[t][5] = 11,
            }
        }
        if s_active[t] || s_fallback[t] {
            match fit_binary_slope_packed_from(
                &packed_bufs[t][..n],
                spec,
                (spec.start_slope_a, spec.start_slope_b),
                x_min[t],
                x_max[t],
                (s_a[t], s_b[t]),
                s_st[t],
                MAX_ITERATIONS.saturating_sub(s_iters[t]),
            ) {
                Some(b) => values_all[t][6] = b,
                None => codes_all[t][6] = 13,
            }
        }
        out_tile[t * 9..(t + 1) * 9].copy_from_slice(&values_all[t]);
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn binary_metrics_weighted<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray1<'_, f64>,
    person: Bound<'_, PyAny>,
    risk: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    x: PyReadonlyArray1<'_, f64>,
    x2: PyReadonlyArray1<'_, f64>,
    risk_g: PyReadonlyArray1<'_, f64>,
    x_g: PyReadonlyArray1<'_, f64>,
    x2_g: PyReadonlyArray1<'_, f64>,
    starts: Bound<'_, PyAny>,
    l1p_i_g: PyReadonlyArray1<'_, f64>,
    p_i_g: PyReadonlyArray1<'_, f64>,
    l1p_s_g: PyReadonlyArray1<'_, f64>,
    p_s_g: PyReadonlyArray1<'_, f64>,
    has_ties: bool,
    extreme: usize,
    start_intercept: f64,
    start_slope_a: f64,
    start_slope_b: f64,
) -> PyResult<BinaryOut<'py>> {
    let _ = detect_simd_tier();
    let counts_s = cow_slice(&counts);
    let holder = extract_binary_holder(
        &person,
        risk,
        y,
        x,
        x2,
        risk_g,
        x_g,
        x2_g,
        &starts,
        l1p_i_g,
        p_i_g,
        l1p_s_g,
        p_s_g,
        has_ties,
        extreme,
        start_intercept,
        start_slope_a,
        start_slope_b,
        None,
    )?;
    let view = holder.view();
    let (values, codes) = py.detach(|| {
        let mut scratch = BinaryScratch::default();
        binary_metrics_core(&counts_s, &view, &mut scratch)
    });

    Ok((
        PyArray1::from_vec(py, values[..8].to_vec()),
        PyArray1::from_vec(py, codes[..8].to_vec()),
    ))
}

#[pyfunction]
pub(crate) fn binary_bootstrap_batch<'py>(
    py: Python<'py>,
    counts_batch: Bound<'_, PyAny>,
    groups: Vec<Bound<'_, PyTuple>>,
    smooth: Option<BinarySmoothSpecTuple<'_>>,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<BinaryBatchOut<'py>> {
    let _ = detect_simd_tier();
    let counts_mat = CountsMat::extract(&counts_batch)?;
    let (batch_b, n_persons) = counts_mat.shape();
    let grid_s = cow_slice(&curve_grid);
    let n_grid = grid_s.len();

    let mut group_holders = Vec::with_capacity(groups.len());
    for tup in &groups {
        let h = extract_binary_holder_tuple(tup)?;
        if h.risk.shape()[0] != 0 && n_persons == 0 {
            return Err(PyValueError::new_err("counts_batch has zero persons"));
        }
        group_holders.push(h);
    }
    let group_views: Vec<BinaryView<'_>> = group_holders.iter().map(BinaryHolder::view).collect();

    let smooth_holder = match smooth {
        Some((person, risk, y, starts, sup_lo, sup_hi)) => {
            let h = extract_smooth_holder(
                &person, None, risk, y, &starts, &sup_lo, &sup_hi, n_grid,
            )?;
            if h.risk.shape()[0] != 0 && n_persons == 0 {
                return Err(PyValueError::new_err("counts_batch has zero persons"));
            }
            Some(h)
        }
        None => None,
    };
    let smooth_view = smooth_holder.as_ref().map(SmoothHolder::view);

    let counts_view = counts_mat.view();
    let n_groups = group_views.len();

    let (flat_g, flat_sm, flat_c) = py.detach(|| {
        let mut flat_g = vec![f64::NAN; n_groups * batch_b * 8];
        let mut flat_sm = vec![f64::NAN; batch_b * 3];
        let mut flat_c = vec![f64::NAN; batch_b * n_grid];
        let mut b_scratch = BinaryScratch::default();
        let mut s_scratch = SmoothScratch::default();

        #[allow(clippy::too_many_arguments)]
        fn run_typed<C: CountVal>(
            counts_slice: &[C],
            batch_b: usize,
            n_persons: usize,
            group_views: &[BinaryView<'_>],
            smooth_view: Option<&SmoothView<'_>>,
            grid: &[f64],
            b_scratch: &mut BinaryScratch,
            s_scratch: &mut SmoothScratch,
            flat_g: &mut [f64],
            flat_sm: &mut [f64],
            flat_c: &mut [f64],
        ) {
            let n_grid = grid.len();
            for (g, gv) in group_views.iter().enumerate() {
                for b in 0..batch_b {
                    let row = &counts_slice[b * n_persons..(b + 1) * n_persons];
                    let (vals, _) = binary_metrics_core(row, gv, b_scratch);
                    let dst = (g * batch_b + b) * 8;
                    flat_g[dst..dst + 8].copy_from_slice(&vals[..8]);
                }
            }
            if let Some(sv) = smooth_view {
                for b in 0..batch_b {
                    let row = &counts_slice[b * n_persons..(b + 1) * n_persons];
                    let (sm_m, _) = smoothed_calibration_core(
                        row,
                        None,
                        sv,
                        grid,
                        s_scratch,
                        &mut flat_c[b * n_grid..(b + 1) * n_grid],
                    );
                    flat_sm[b * 3..(b + 1) * 3].copy_from_slice(&sm_m);
                }
            }
        }

        match &counts_view {
            CountsView::U8(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &group_views,
                smooth_view.as_ref(),
                &grid_s,
                &mut b_scratch,
                &mut s_scratch,
                &mut flat_g,
                &mut flat_sm,
                &mut flat_c,
            ),
            CountsView::U16(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &group_views,
                smooth_view.as_ref(),
                &grid_s,
                &mut b_scratch,
                &mut s_scratch,
                &mut flat_g,
                &mut flat_sm,
                &mut flat_c,
            ),
            CountsView::U32(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &group_views,
                smooth_view.as_ref(),
                &grid_s,
                &mut b_scratch,
                &mut s_scratch,
                &mut flat_g,
                &mut flat_sm,
                &mut flat_c,
            ),
            CountsView::F64(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &group_views,
                smooth_view.as_ref(),
                &grid_s,
                &mut b_scratch,
                &mut s_scratch,
                &mut flat_g,
                &mut flat_sm,
                &mut flat_c,
            ),
        }

        (flat_g, flat_sm, flat_c)
    });

    let arr_g = Array3::from_shape_vec((n_groups, batch_b, 8), flat_g)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arr_sm = Array2::from_shape_vec((batch_b, 3), flat_sm)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arr_c = Array2::from_shape_vec((batch_b, n_grid), flat_c)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok((
        PyArray3::from_owned_array(py, arr_g),
        PyArray2::from_owned_array(py, arr_sm),
        PyArray2::from_owned_array(py, arr_c),
    ))
}

/// Choose a bounded worker count for parallel PCG64 bootstrap loops.
///
/// On high-core SMT servers (128t/192t), spawning an unbounded `map_init` across all Rayon
/// threads creates 100+ multi-megabyte scratch arenas (3-6 GB of `mmap`/`munmap` TLB shootdowns
/// per call) and spills per-worker working sets out of L3 cache into DRAM. Bounding workers to
/// `max_hw_workers` (L3-resident cap: 32 for binary, 48 for survival), a 2 GiB scratch RAM
/// budget, and at least 2 tiles/worker eliminates kernel contention and L3 thrashing while
/// saturating 8c-96c machines.
#[inline]
fn bootstrap_worker_count(
    n_tiles: usize,
    est_bytes_per_worker: usize,
    max_hw_workers: usize,
) -> usize {
    let avail = rayon::current_num_threads().max(1);
    let hw_cap = avail.min(max_hw_workers.max(1));
    const SCRATCH_BUDGET_BYTES: usize = 2_048 * 1024 * 1024;
    let floor = hw_cap.min(4);
    let mem_cap = (SCRATCH_BUDGET_BYTES / est_bytes_per_worker.max(1)).clamp(floor, hw_cap);
    let tile_cap = (n_tiles / 2).max(1);
    hw_cap.min(mem_cap).min(tile_cap).min(n_tiles).max(1)
}

/// Full-core parallel Rayon binary bootstrap with exact bit-for-bit NumPy `PCG64` count drawing
/// and fused `log_loss` (all 9 binary metrics in one pass, zero GIL contention).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn binary_bootstrap_pcg64<'py>(
    py: Python<'py>,
    states_hi: PyReadonlyArray1<'_, u64>,
    states_lo: PyReadonlyArray1<'_, u64>,
    incs_hi: PyReadonlyArray1<'_, u64>,
    incs_lo: PyReadonlyArray1<'_, u64>,
    n_persons: usize,
    groups: Vec<Bound<'_, PyTuple>>,
    smooth: Option<BinarySmoothSpecTuple<'_>>,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<BinaryBatchOut<'py>> {
    let _ = detect_simd_tier();
    let s_hi = cow_slice(&states_hi);
    let s_lo = cow_slice(&states_lo);
    let i_hi = cow_slice(&incs_hi);
    let i_lo = cow_slice(&incs_lo);
    let n_boot = s_hi.len();
    if s_lo.len() != n_boot || i_hi.len() != n_boot || i_lo.len() != n_boot {
        return Err(PyValueError::new_err("PCG64 state array lengths mismatch"));
    }
    if n_persons > u32::MAX as usize {
        return Err(PyValueError::new_err("n_persons exceeds u32::MAX"));
    }
    let grid_s = cow_slice(&curve_grid);
    let n_grid = grid_s.len();

    let mut group_holders = Vec::with_capacity(groups.len());
    for tup in &groups {
        let h = extract_binary_holder_tuple(tup)?;
        if h.risk.shape()[0] != 0 && n_persons == 0 {
            return Err(PyValueError::new_err("n_persons is zero for non-empty group"));
        }
        group_holders.push(h);
    }
    let group_views: Vec<BinaryView<'_>> = group_holders.iter().map(BinaryHolder::view).collect();
    let n_groups = group_views.len();
    for gv in &group_views {
        let ok = match &gv.person {
            IntSlice::I64(p) => p.iter().all(|&v| v >= 0 && (v as usize) < n_persons),
            IntSlice::I32(p) => p.iter().all(|&v| v >= 0 && (v as usize) < n_persons),
        };
        if !ok {
            return Err(PyValueError::new_err(
                "person index out of range for n_persons",
            ));
        }
    }

    let smooth_holder = match smooth {
        Some((person, risk, y, starts, sup_lo, sup_hi)) => {
            let h = extract_smooth_holder(
                &person, None, risk, y, &starts, &sup_lo, &sup_hi, n_grid,
            )?;
            if h.risk.shape()[0] != 0 && n_persons == 0 {
                return Err(PyValueError::new_err(
                    "n_persons is zero for non-empty smoother",
                ));
            }
            Some(h)
        }
        None => None,
    };
    let smooth_view = smooth_holder.as_ref().map(SmoothHolder::view);

    let (flat_g, flat_sm, flat_c) = py.detach(|| {
        const B_TILE: usize = 4;
        let mut flat_g = vec![f64::NAN; n_groups * n_boot * 9];
        let mut flat_sm = vec![f64::NAN; n_boot * 3];
        let mut flat_c = vec![f64::NAN; n_boot * n_grid];
        if n_boot == 0 {
            return (flat_g, flat_sm, flat_c);
        }

        let any_tiled_group = group_views.iter().any(|gv| !gv.has_ties && gv.y_is_01);
        let n_tiles = n_boot.div_ceil(B_TILE);
        let run_parallel = n_boot >= 16 && n_persons.saturating_mul(n_boot) >= 200_000;

        let run_tile = |b_scratch: &mut BinaryScratch,
                        packed_bufs: &mut [Vec<u8>; B_TILE],
                        s_scratch: &mut SmoothScratch,
                        tmp_buf: &mut CountsBuf,
                        counts4: &mut Vec<u32>,
                        tile_idx: usize| {
            let b0 = tile_idx * B_TILE;
            let b1 = (b0 + B_TILE).min(n_boot);
            let tlen = b1 - b0;
            let mut tile_g = vec![f64::NAN; n_groups * tlen * 9];
            let mut tile_sm = vec![f64::NAN; tlen * 3];
            let mut tile_c = vec![f64::NAN; tlen * n_grid];

            let use_counts4 = any_tiled_group && tlen >= 2;
            if use_counts4 {
                ensure_len(counts4, n_persons);
            }
            let mut all_u8 = use_counts4;
            let mut tiled_done = [false; B_TILE];

            // Draw one L2-hot `tmp_buf` at a time: pack into interleaved `counts4` for fast
            // groups and immediately run smooth/non-tiled groups while `tmp_buf` is L2-hot.
            for t in 0..tlen {
                let b = b0 + t;
                let mut rng = Pcg64::from_state_inc(s_hi[b], s_lo[b], i_hi[b], i_lo[b]);
                tmp_buf.fill_bootstrap(&mut rng, n_persons);
                if all_u8 {
                    if let CountsBuf::U8(c) = tmp_buf {
                        if t == 0 {
                            for (dst, &v) in counts4.iter_mut().zip(c.iter()) {
                                *dst = u32::from(v);
                            }
                        } else {
                            let sh = (8 * t) as u32;
                            for (dst, &v) in counts4.iter_mut().zip(c.iter()) {
                                *dst |= u32::from(v) << sh;
                            }
                        }
                    } else {
                        // Extremely rare (>255 count in u8): fall back for tiled groups.
                        all_u8 = false;
                        // Backfill earlier lanes `0..t` of tiled groups from `counts4`.
                        for (prev, done) in tiled_done.iter_mut().enumerate().take(t) {
                            let sh = (8 * prev) as u32;
                            let lane_c: Vec<u8> =
                                counts4.iter().map(|&w| (w >> sh) as u8).collect();
                            for (g, gv) in group_views.iter().enumerate() {
                                if !gv.has_ties && gv.y_is_01 {
                                    let (vals, _) = binary_metrics_core(&lane_c, gv, b_scratch);
                                    let dst = (g * tlen + prev) * 9;
                                    tile_g[dst..dst + 9].copy_from_slice(&vals);
                                }
                            }
                            *done = true;
                        }
                    }
                }
                for (g, gv) in group_views.iter().enumerate() {
                    let is_fast = !gv.has_ties && gv.y_is_01;
                    if !is_fast || !all_u8 {
                        let (vals, _) = match tmp_buf {
                            CountsBuf::U8(c) => binary_metrics_core(c, gv, b_scratch),
                            CountsBuf::U16(c) => binary_metrics_core(c, gv, b_scratch),
                            CountsBuf::U32(c) => binary_metrics_core(c, gv, b_scratch),
                        };
                        let dst = (g * tlen + t) * 9;
                        tile_g[dst..dst + 9].copy_from_slice(&vals);
                    }
                }
                if !all_u8 {
                    tiled_done[t] = true;
                }
                if let Some(sv) = smooth_view.as_ref() {
                    let c_dst = &mut tile_c[t * n_grid..(t + 1) * n_grid];
                    let (sm_m, _) = match tmp_buf {
                        CountsBuf::U8(c) => {
                            smoothed_calibration_core(c, None, sv, &grid_s, s_scratch, c_dst)
                        }
                        CountsBuf::U16(c) => {
                            smoothed_calibration_core(c, None, sv, &grid_s, s_scratch, c_dst)
                        }
                        CountsBuf::U32(c) => {
                            smoothed_calibration_core(c, None, sv, &grid_s, s_scratch, c_dst)
                        }
                    };
                    tile_sm[t * 3..(t + 1) * 3].copy_from_slice(&sm_m);
                }
            }

            if all_u8 {
                // Group-outer, fused 4-replicate scan + L2-tiled Newton across `counts4`.
                for (g, gv) in group_views.iter().enumerate() {
                    if !gv.has_ties && gv.y_is_01 {
                        let g_dst = &mut tile_g[g * tlen * 9..(g + 1) * tlen * 9];
                        // SAFETY: all `gv.person` indices were validated `< n_persons == counts4.len()` above.
                        unsafe {
                            binary_metrics_tiled_packed4(
                                &counts4[..n_persons],
                                tlen,
                                gv,
                                packed_bufs,
                                b_scratch,
                                g_dst,
                            );
                        }
                    }
                }
            } else {
                debug_assert!(tiled_done[..tlen].iter().all(|&d| d));
            }
            (b0, tlen, tile_g, tile_sm, tile_c)
        };

        let max_g = group_views
            .iter()
            .map(|gv| if gv.has_ties { gv.starts.len() } else { gv.risk.len() })
            .max()
            .unwrap_or(0);
        let any_fallback_f64 = group_views.iter().any(|gv| gv.has_ties || !gv.y_is_01);
        let smooth_n = smooth_view.as_ref().map_or(0, |sv| sv.starts.len());
        let scratch_per_row = if any_fallback_f64 { 16 } else { B_TILE };
        let est_bytes = max_g
            .saturating_mul(scratch_per_row)
            .saturating_add(smooth_n.saturating_mul(80))
            .saturating_add(n_persons.saturating_mul(B_TILE + 1));
        let n_workers = if run_parallel {
            bootstrap_worker_count(n_tiles, est_bytes, 48)
        } else {
            1
        };

        let tiles: Vec<_> = if n_workers > 1 {
            let next_tile = AtomicUsize::new(0);
            let worker_batches: Vec<Vec<_>> = (0..n_workers)
                .into_par_iter()
                .map(|_| {
                    let mut bs = BinaryScratch::default();
                    let mut packed =
                        std::array::from_fn::<Vec<u8>, B_TILE, _>(|_| Vec::new());
                    let mut ss = SmoothScratch::default();
                    let mut tmp_buf = CountsBuf::default();
                    let mut counts4 = Vec::new();
                    let mut local_out = Vec::with_capacity(n_tiles.div_ceil(n_workers) + 1);
                    loop {
                        let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                        if tile_idx >= n_tiles {
                            break;
                        }
                        local_out.push(run_tile(
                            &mut bs,
                            &mut packed,
                            &mut ss,
                            &mut tmp_buf,
                            &mut counts4,
                            tile_idx,
                        ));
                    }
                    local_out
                })
                .collect();
            worker_batches.into_iter().flatten().collect()
        } else {
            let mut bs = BinaryScratch::default();
            let mut packed = std::array::from_fn::<Vec<u8>, B_TILE, _>(|_| Vec::new());
            let mut ss = SmoothScratch::default();
            let mut tmp_buf = CountsBuf::default();
            let mut counts4 = Vec::new();
            (0..n_tiles)
                .map(|tile_idx| {
                    run_tile(
                        &mut bs,
                        &mut packed,
                        &mut ss,
                        &mut tmp_buf,
                        &mut counts4,
                        tile_idx,
                    )
                })
                .collect()
        };

        for (b0, tlen, tile_g, tile_sm, tile_c) in tiles {
            for g in 0..n_groups {
                let src = g * tlen * 9;
                let dst = (g * n_boot + b0) * 9;
                flat_g[dst..dst + tlen * 9].copy_from_slice(&tile_g[src..src + tlen * 9]);
            }
            flat_sm[b0 * 3..(b0 + tlen) * 3].copy_from_slice(&tile_sm);
            flat_c[b0 * n_grid..(b0 + tlen) * n_grid].copy_from_slice(&tile_c);
        }
        (flat_g, flat_sm, flat_c)
    });

    let arr_g = Array3::from_shape_vec((n_groups, n_boot, 9), flat_g)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arr_sm = Array2::from_shape_vec((n_boot, 3), flat_sm)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arr_c = Array2::from_shape_vec((n_boot, n_grid), flat_c)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok((
        PyArray3::from_owned_array(py, arr_g),
        PyArray2::from_owned_array(py, arr_sm),
        PyArray2::from_owned_array(py, arr_c),
    ))
}

#[derive(Default)]
struct SmoothScratch {
    x: Vec<f64>,
    y_mean: Vec<f64>,
    n_vec: Vec<f64>,
    ny: Vec<f64>,
    sup_lo_w: Vec<f64>,
    sup_hi_w: Vec<f64>,
    inside_idx: Vec<usize>,
    at: Vec<f64>,
    diffs: Vec<f64>,
    cumulative: Vec<f64>,
    x_left: Vec<f64>,
    x_right: Vec<f64>,
    mids: Vec<f64>,
    rad: Vec<f64>,
    fitted: Vec<f64>,
    order: Vec<usize>,
    v: Vec<f64>,
    cum: Vec<f64>,
}

struct SmoothHolder<'a> {
    person: IntArray<'a>,
    order: Option<IntArray<'a>>,
    risk: PyReadonlyArray1<'a, f64>,
    y: PyReadonlyArray1<'a, f64>,
    starts: IntArray<'a>,
    support_low: IntArray<'a>,
    support_high: IntArray<'a>,
}

struct SmoothView<'a> {
    person: IntSlice<'a>,
    order: Option<IntSlice<'a>>,
    risk: Cow<'a, [f64]>,
    y: Cow<'a, [f64]>,
    starts: IntSlice<'a>,
    support_low: IntSlice<'a>,
    support_high: IntSlice<'a>,
}

#[allow(clippy::too_many_arguments)]
fn extract_smooth_holder<'a>(
    person: &Bound<'a, PyAny>,
    order: Option<&Bound<'a, PyAny>>,
    risk: PyReadonlyArray1<'a, f64>,
    y: PyReadonlyArray1<'a, f64>,
    starts: &Bound<'a, PyAny>,
    support_low: &Bound<'a, PyAny>,
    support_high: &Bound<'a, PyAny>,
    n_grid: usize,
) -> PyResult<SmoothHolder<'a>> {
    let person_h = IntArray::extract(person, "person")?;
    let order_h = order.map(|o| IntArray::extract(o, "order")).transpose()?;
    let starts_h = IntArray::extract(starts, "starts")?;
    let low_h = IntArray::extract(support_low, "support_low")?;
    let high_h = IntArray::extract(support_high, "support_high")?;
    let n = risk.shape()[0];
    if y.shape()[0] != n || person_h.view().len() != n {
        return Err(PyValueError::new_err("smoother array lengths do not match"));
    }
    if low_h.view().len() != n_grid || high_h.view().len() != n_grid {
        return Err(PyValueError::new_err(
            "support lengths do not match curve_grid",
        ));
    }
    Ok(SmoothHolder {
        person: person_h,
        order: order_h,
        risk,
        y,
        starts: starts_h,
        support_low: low_h,
        support_high: high_h,
    })
}

impl<'a> SmoothHolder<'a> {
    fn view(&self) -> SmoothView<'_> {
        SmoothView {
            person: self.person.view(),
            order: self.order.as_ref().map(IntArray::view),
            risk: cow_slice(&self.risk),
            y: cow_slice(&self.y),
            starts: self.starts.view(),
            support_low: self.support_low.view(),
            support_high: self.support_high.view(),
        }
    }
}

#[inline(always)]
fn loess_local_at_impl<const FMA: bool>(
    x: &[f64],
    ny: &[f64],
    n: &[f64],
    at: &[f64],
    rad: &[f64],
    fitted: &mut Vec<f64>,
) {
    let m = x.len().min(ny.len()).min(n.len());
    let x = &x[..m];
    let ny = &ny[..m];
    let n = &n[..m];
    fitted.clear();
    fitted.reserve(at.len());
    for (&a, &r) in at.iter().zip(rad.iter()) {
        let inv_r = 1.0 / r;
        let pad = r * (1.0 + 1e-12);
        let a_lo = a - pad;
        let a_hi = a + pad;
        let lo = x.partition_point(|&v| v < a_lo);
        let hi = lo + x[lo..m].partition_point(|&v| v <= a_hi);
        let xs = &x[lo..hi];
        let ns = &n[lo..hi];
        let nys = &ny[lo..hi];
        let len = xs.len();

        let mut s0_a = [0.0_f64; 4];
        let mut s1_a = [0.0_f64; 4];
        let mut s2_a = [0.0_f64; 4];
        let mut s3_a = [0.0_f64; 4];
        let mut s4_a = [0.0_f64; 4];
        let mut b0_a = [0.0_f64; 4];
        let mut b1_a = [0.0_f64; 4];
        let mut b2_a = [0.0_f64; 4];

        let full = len & !3;
        for ((cx, cn), cny) in xs
            .chunks_exact(4)
            .zip(ns.chunks_exact(4))
            .zip(nys.chunks_exact(4))
        {
            for l in 0..4 {
                let d = (cx[l] - a) * inv_r;
                let ad = d.abs();
                let c = (1.0 - ad * ad * ad).max(0.0);
                let c3 = c * c * c;
                let t = cn[l] * c3;
                let ty = cny[l] * c3;
                let d2 = d * d;
                let td = t * d;
                let td2 = t * d2;
                s0_a[l] += t;
                s1_a[l] += td;
                s2_a[l] += td2;
                s3_a[l] = fmadd::<FMA>(td, d2, s3_a[l]);
                s4_a[l] = fmadd::<FMA>(td2, d2, s4_a[l]);
                b0_a[l] += ty;
                b1_a[l] = fmadd::<FMA>(ty, d, b1_a[l]);
                b2_a[l] = fmadd::<FMA>(ty, d2, b2_a[l]);
            }
        }
        let mut s0 = hsum(s0_a);
        let mut s1 = hsum(s1_a);
        let mut s2 = hsum(s2_a);
        let mut s3 = hsum(s3_a);
        let mut s4 = hsum(s4_a);
        let mut b0 = hsum(b0_a);
        let mut b1 = hsum(b1_a);
        let mut b2 = hsum(b2_a);
        for k in full..len {
            let d = (xs[k] - a) * inv_r;
            let ad = d.abs();
            let c = (1.0 - ad * ad * ad).max(0.0);
            let c3 = c * c * c;
            let t = ns[k] * c3;
            let ty = nys[k] * c3;
            let d2 = d * d;
            let td = t * d;
            let td2 = t * d2;
            s0 += t;
            s1 += td;
            s2 += td2;
            s3 = fmadd::<FMA>(td, d2, s3);
            s4 = fmadd::<FMA>(td2, d2, s4);
            b0 += ty;
            b1 = fmadd::<FMA>(ty, d, b1);
            b2 = fmadd::<FMA>(ty, d2, b2);
        }
        let m24 = s2 * s4 - s3 * s3;
        let m14 = s1 * s4 - s2 * s3;
        let m13 = s1 * s3 - s2 * s2;
        let det = s0 * m24 - s1 * m14 + s2 * m13;
        let scale = s0 * s2 * s4;
        if det.abs() > 1e-10 * scale.abs() {
            let num = b0 * m24 - s1 * (b1 * s4 - s3 * b2) + s2 * (b1 * s3 - s2 * b2);
            fitted.push(num / det);
        } else {
            fitted.push(f64::NAN);
        }
    }
}

fn loess_local_at(
    x: &[f64],
    ny: &[f64],
    n: &[f64],
    at: &[f64],
    rad: &[f64],
    fitted: &mut Vec<f64>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::loess_local_at_avx512(x, ny, n, at, rad, fitted);
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::loess_local_at_avx2(x, ny, n, at, rad, fitted);
            },
            SimdTier::Scalar => {
                loess_local_at_impl::<false>(x, ny, n, at, rad, fitted);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        loess_local_at_impl::<true>(x, ny, n, at, rad, fitted);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        loess_local_at_impl::<false>(x, ny, n, at, rad, fitted);
    }
}

fn loess_eval(scratch: &mut SmoothScratch) {
    scratch.fitted.clear();
    if scratch.at.is_empty() {
        return;
    }
    let m = scratch.x.len();
    scratch.ny.clear();
    scratch.ny.reserve(m);
    for i in 0..m {
        scratch.ny.push(scratch.n_vec[i] * scratch.y_mean[i]);
    }
    let total_n: f64 = scratch.n_vec.iter().sum();
    let q = (LOESS_SPAN * total_n + 1e-12 * total_n.max(1.0)).floor();
    scratch.rad.clear();
    if q <= 0.0 {
        scratch.rad.resize(scratch.at.len(), 1e-300);
    } else {
        scratch.cumulative.clear();
        scratch.cumulative.push(0.0_f64);
        let mut run = 0.0_f64;
        for &nv in &scratch.n_vec {
            run += nv;
            scratch.cumulative.push(run);
        }
        scratch.x_left.clear();
        scratch.x_right.clear();
        let mut right = 0usize;
        for j in 0..m {
            let target = scratch.cumulative[j] + q;
            while right <= m && scratch.cumulative[right] < target {
                right += 1;
            }
            if right <= m {
                scratch.x_left.push(scratch.x[j]);
                scratch.x_right.push(scratch.x[right - 1]);
            }
        }
        if scratch.x_left.is_empty() {
            scratch.x_left.push(scratch.x[0]);
            scratch.x_right.push(scratch.x[m - 1]);
        }
        scratch.mids.clear();
        for (&l, &r) in scratch.x_left.iter().zip(scratch.x_right.iter()) {
            scratch.mids.push(l + r);
        }
        let last = scratch.x_left.len() - 1;
        for &a in &scratch.at {
            let idx = scratch.mids.partition_point(|&mid| mid < 2.0 * a);
            let j_hi = idx.min(last);
            let j_lo = idx.saturating_sub(1);
            let rad_hi = (a - scratch.x_left[j_hi]).max(scratch.x_right[j_hi] - a);
            let rad_lo = (a - scratch.x_left[j_lo]).max(scratch.x_right[j_lo] - a);
            scratch.rad.push(rad_lo.min(rad_hi).max(1e-300));
        }
    }
    loess_local_at(
        &scratch.x,
        &scratch.ny,
        &scratch.n_vec,
        &scratch.at,
        &scratch.rad,
        &mut scratch.fitted,
    );
}

fn quantile_with_counts(scratch: &mut SmoothScratch, p1: f64, p2: f64) -> (f64, f64) {
    let m = scratch.diffs.len();
    scratch.order.clear();
    scratch.order.extend(0..m);
    scratch
        .order
        .sort_by(|&a, &b| scratch.diffs[a].total_cmp(&scratch.diffs[b]));
    scratch.v.clear();
    scratch.cum.clear();
    let mut run = 0.0_f64;
    for &idx in &scratch.order {
        scratch.v.push(scratch.diffs[idx]);
        run += scratch.n_vec[idx];
        scratch.cum.push(run);
    }
    let total = run;
    let last = scratch.v.len() - 1;
    let eval_q = |p: f64| -> f64 {
        let pos = (total - 1.0) * p;
        let below = pos.floor();
        let above = pos.ceil();
        let i_lo = scratch.cum.partition_point(|&c| c <= below).min(last);
        let i_hi = scratch.cum.partition_point(|&c| c <= above).min(last);
        scratch.v[i_lo] + (pos - below) * (scratch.v[i_hi] - scratch.v[i_lo])
    };
    (eval_q(p1), eval_q(p2))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accumulate_smooth_bins<C: CountVal, P: Copy, O: Copy, const HAS_WEIGHTS: bool>(
    counts: &[C],
    person: &[P],
    to_p: impl Fn(P) -> usize,
    weights: &[f64],
    order: &[O],
    to_o: impl Fn(O) -> usize,
    spec: &SmoothView<'_>,
    n_grid: usize,
    scratch: &mut SmoothScratch,
) {
    let n_rows = spec.risk.len();
    let risk = &spec.risk[..n_rows];
    let y = &spec.y[..n_rows];
    let n_bins = spec.starts.len();
    let mut lo_k = 0usize;
    let mut hi_k = 0usize;
    let mut next_lo = if lo_k < n_grid {
        spec.support_low.get_usize(lo_k)
    } else {
        usize::MAX
    };
    let mut next_hi = if hi_k < n_grid {
        spec.support_high.get_usize(hi_k)
    } else {
        usize::MAX
    };
    let mut run_w = 0.0_f64;

    for b in 0..n_bins {
        let s0 = spec.starts.get_usize(b);
        let s1 = if b + 1 < n_bins {
            spec.starts.get_usize(b + 1)
        } else {
            n_rows
        };
        let mut nb = 0.0_f64;
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        if next_lo >= s1 && next_hi >= s1 {
            for i in s0..s1 {
                let mut wi = counts[to_p(person[i])].as_f64();
                if HAS_WEIGHTS {
                    wi *= weights[to_o(order[i])];
                }
                nb += wi;
                sx += wi * risk[i];
                sy += wi * y[i];
            }
            run_w += nb;
        } else {
            let mut i = s0;
            while i < s1 {
                while next_lo <= i {
                    scratch.sup_lo_w[lo_k] = run_w;
                    lo_k += 1;
                    next_lo = if lo_k < n_grid {
                        spec.support_low.get_usize(lo_k)
                    } else {
                        usize::MAX
                    };
                }
                while next_hi <= i {
                    scratch.sup_hi_w[hi_k] = run_w;
                    hi_k += 1;
                    next_hi = if hi_k < n_grid {
                        spec.support_high.get_usize(hi_k)
                    } else {
                        usize::MAX
                    };
                }
                let stop = next_lo.min(next_hi).min(s1);
                let mut seg_w = 0.0_f64;
                for j in i..stop {
                    let mut wi = counts[to_p(person[j])].as_f64();
                    if HAS_WEIGHTS {
                        wi *= weights[to_o(order[j])];
                    }
                    seg_w += wi;
                    sx += wi * risk[j];
                    sy += wi * y[j];
                }
                nb += seg_w;
                run_w += seg_w;
                i = stop;
            }
        }
        if nb > 0.0 {
            scratch.x.push(sx / nb);
            scratch.y_mean.push(sy / nb);
            scratch.n_vec.push(nb);
        }
    }
    while lo_k < n_grid {
        scratch.sup_lo_w[lo_k] = run_w;
        lo_k += 1;
    }
    while hi_k < n_grid {
        scratch.sup_hi_w[hi_k] = run_w;
        hi_k += 1;
    }
}

fn smoothed_calibration_core<C: CountVal>(
    counts: &[C],
    weights: Option<&[f64]>,
    spec: &SmoothView<'_>,
    curve_grid: &[f64],
    scratch: &mut SmoothScratch,
    out_curve: &mut [f64],
) -> ([f64; 3], u8) {
    smoothed_calibration_inner(Some(counts), weights, None, spec, curve_grid, scratch, out_curve)
}

#[allow(clippy::too_many_arguments)]
fn smoothed_calibration_inner<C: CountVal>(
    counts: Option<&[C]>,
    weights: Option<&[f64]>,
    day_weights: Option<(&[u32], &[f64])>,
    spec: &SmoothView<'_>,
    curve_grid: &[f64],
    scratch: &mut SmoothScratch,
    out_curve: &mut [f64],
) -> ([f64; 3], u8) {
    let metrics = [f64::NAN; 3];
    out_curve.fill(f64::NAN);
    let n_rows = spec.risk.len();
    if n_rows == 0 {
        return (metrics, 1);
    }
    let n_grid = curve_grid.len();
    scratch.x.clear();
    scratch.y_mean.clear();
    scratch.n_vec.clear();
    ensure_len(&mut scratch.sup_lo_w, n_grid);
    ensure_len(&mut scratch.sup_hi_w, n_grid);

    const EMPTY_F64: &[f64] = &[];
    const EMPTY_I32: &[i32] = &[];
    const UNIT_U8: &[u8] = &[1_u8];
    match counts {
        None => {
            if let Some((day_tags, inv_c)) = day_weights {
                match &spec.person {
                    IntSlice::I64(pers) => {
                        accumulate_smooth_bins::<u8, i64, u32, true>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            inv_c,
                            day_tags,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    IntSlice::I32(pers) => {
                        accumulate_smooth_bins::<u8, i32, u32, true>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            inv_c,
                            day_tags,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                }
            } else {
                match (weights, spec.order.as_ref(), &spec.person) {
                    (Some(ws), Some(IntSlice::I64(ord)), IntSlice::I64(pers)) => {
                        accumulate_smooth_bins::<u8, i64, i64, true>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (Some(ws), Some(IntSlice::I32(ord)), IntSlice::I32(pers)) => {
                        accumulate_smooth_bins::<u8, i32, i32, true>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (Some(ws), Some(IntSlice::I64(ord)), IntSlice::I32(pers)) => {
                        accumulate_smooth_bins::<u8, i32, i64, true>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (Some(ws), Some(IntSlice::I32(ord)), IntSlice::I64(pers)) => {
                        accumulate_smooth_bins::<u8, i64, i32, true>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (_, _, IntSlice::I64(pers)) => {
                        accumulate_smooth_bins::<u8, i64, i32, false>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            EMPTY_F64,
                            EMPTY_I32,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (_, _, IntSlice::I32(pers)) => {
                        accumulate_smooth_bins::<u8, i32, i32, false>(
                            UNIT_U8,
                            pers,
                            |_| 0,
                            EMPTY_F64,
                            EMPTY_I32,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                }
            }
        }
        Some(counts) => {
            if let Some((day_tags, inv_c)) = day_weights {
                match &spec.person {
                    IntSlice::I64(pers) => {
                        accumulate_smooth_bins::<C, i64, u32, true>(
                            counts,
                            pers,
                            |v| v as usize,
                            inv_c,
                            day_tags,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    IntSlice::I32(pers) => {
                        accumulate_smooth_bins::<C, i32, u32, true>(
                            counts,
                            pers,
                            |v| v as usize,
                            inv_c,
                            day_tags,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                }
            } else {
                match (weights, spec.order.as_ref(), &spec.person) {
                    (Some(ws), Some(IntSlice::I64(ord)), IntSlice::I64(pers)) => {
                        accumulate_smooth_bins::<C, i64, i64, true>(
                            counts,
                            pers,
                            |v| v as usize,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (Some(ws), Some(IntSlice::I32(ord)), IntSlice::I32(pers)) => {
                        accumulate_smooth_bins::<C, i32, i32, true>(
                            counts,
                            pers,
                            |v| v as usize,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (Some(ws), Some(IntSlice::I64(ord)), IntSlice::I32(pers)) => {
                        accumulate_smooth_bins::<C, i32, i64, true>(
                            counts,
                            pers,
                            |v| v as usize,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (Some(ws), Some(IntSlice::I32(ord)), IntSlice::I64(pers)) => {
                        accumulate_smooth_bins::<C, i64, i32, true>(
                            counts,
                            pers,
                            |v| v as usize,
                            ws,
                            ord,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (_, _, IntSlice::I64(pers)) => {
                        accumulate_smooth_bins::<C, i64, i32, false>(
                            counts,
                            pers,
                            |v| v as usize,
                            EMPTY_F64,
                            EMPTY_I32,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                    (_, _, IntSlice::I32(pers)) => {
                        accumulate_smooth_bins::<C, i32, i32, false>(
                            counts,
                            pers,
                            |v| v as usize,
                            EMPTY_F64,
                            EMPTY_I32,
                            |v| v as usize,
                            spec,
                            n_grid,
                            scratch,
                        );
                    }
                }
            }
        }
    }

    let m = scratch.x.len();
    if m < 3 {
        return (metrics, 21);
    }

    scratch.inside_idx.clear();
    scratch.at.clear();
    scratch.at.extend_from_slice(&scratch.x);
    for (k, &gk) in curve_grid.iter().enumerate() {
        let sup = scratch.sup_hi_w[k] - scratch.sup_lo_w[k];
        if sup > 0.0 {
            scratch.inside_idx.push(k);
            scratch.at.push(gk);
        }
    }

    loess_eval(scratch);
    if scratch.fitted[..m].iter().any(|v| !v.is_finite()) {
        return (metrics, 22);
    }
    for (&k, &v) in scratch
        .inside_idx
        .iter()
        .zip(scratch.fitted[m..].iter())
    {
        out_curve[k] = if v.is_nan() {
            f64::NAN
        } else {
            v.clamp(0.0, 1.0)
        };
    }

    scratch.diffs.clear();
    let mut ici_num = 0.0_f64;
    let mut n_sum = 0.0_f64;
    for i in 0..m {
        let d = (scratch.x[i] - scratch.fitted[i]).abs();
        scratch.diffs.push(d);
        ici_num += scratch.n_vec[i] * d;
        n_sum += scratch.n_vec[i];
    }
    let mut out_metrics = [f64::NAN; 3];
    out_metrics[0] = ici_num / n_sum;
    let (e50, e90) = quantile_with_counts(scratch, 0.5, 0.9);
    out_metrics[1] = e50;
    out_metrics[2] = e90;
    (out_metrics, 0)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn smoothed_calibration_weighted<'py>(
    py: Python<'py>,
    counts: Option<PyReadonlyArray1<'_, f64>>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
    person: Bound<'_, PyAny>,
    order: Option<Bound<'_, PyAny>>,
    risk: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    starts: Bound<'_, PyAny>,
    support_low: Bound<'_, PyAny>,
    support_high: Bound<'_, PyAny>,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<SmoothOut<'py>> {
    let _ = detect_simd_tier();
    let counts_cow = counts.as_ref().map(cow_slice);
    let weights_cow = weights.as_ref().map(cow_slice);
    let grid_s = cow_slice(&curve_grid);
    let holder = extract_smooth_holder(
        &person,
        order.as_ref(),
        risk,
        y,
        &starts,
        &support_low,
        &support_high,
        grid_s.len(),
    )?;
    let view = holder.view();

    let (metrics, curve, status) = py.detach(|| {
        let mut scratch = SmoothScratch::default();
        let mut curve = vec![f64::NAN; grid_s.len()];
        let (m, st) = smoothed_calibration_inner(
            counts_cow.as_deref(),
            weights_cow.as_deref(),
            None,
            &view,
            &grid_s,
            &mut scratch,
            &mut curve,
        );
        (m, curve, st)
    });

    Ok((
        PyArray1::from_vec(py, metrics.to_vec()),
        PyArray1::from_vec(py, curve),
        status,
    ))
}

#[inline]
fn case_info(mu: f64, em1: f64) -> f64 {
    let bracket = if mu < 1e-2 {
        mu * mu * (0.5 + mu * (1.0 / 3.0 + mu * (0.125 + mu / 30.0)))
    } else {
        mu * (em1 + 1.0) - em1
    };
    let info = mu * bracket / (em1 * em1);
    if info.is_finite() {
        info
    } else {
        0.0
    }
}

#[inline(always)]
fn fast_min_f64(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

#[inline(always)]
fn fast_max_f64(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn dot_f64_u8_simd(a: &[f64], b: &[u8]) -> f64 {
    let mut out = [0.0_f64; 1];
    let rows = [b];
    dot_batch8_f64_u8_simd(a, &rows, &mut out);
    out[0]
}

fn cloglog_cases_scalar<const SLOPE: bool>(
    xc: &[f64],
    wc: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = xc.len().min(wc.len());
    let mut ll = 0.0_f64;
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut h00 = 0.0_f64;
    let mut h01 = 0.0_f64;
    let mut h11 = 0.0_f64;
    for i in 0..n {
        let w = wc[i];
        let xi = xc[i];
        let eta = (if SLOPE { a + b * xi } else { a + xi }).clamp(-700.0, 5.0);
        let mu = eta.exp();
        let em1 = mu.exp_m1();
        let rc = w * (mu / em1);
        let vc = w * case_info(mu, em1);
        ll += w * (em1.ln() - mu);
        g0 += rc;
        h00 += vc;
        if SLOPE {
            let vx = vc * xi;
            g1 += rc * xi;
            h01 += vx;
            h11 += vx * xi;
        }
    }
    (ll, g0, g1, h00, h01, h11)
}

#[inline]
fn cloglog_cases_simd<const SLOPE: bool>(
    xc: &[f64],
    wc: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe { avx512::cloglog_cases_avx512::<SLOPE>(xc, wc, a, b) },
            SimdTier::Avx2Fma => unsafe { avx2::cloglog_cases_avx2::<SLOPE>(xc, wc, a, b) },
            SimdTier::Scalar => cloglog_cases_scalar::<SLOPE>(xc, wc, a, b),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        cloglog_cases_scalar::<SLOPE>(xc, wc, a, b)
    }
}

#[inline(always)]
fn cloglog_controls_u8_impl<const FMA: bool>(
    xn: &[f64],
    wn_u8: &[u8],
    mu_n0_s: &[f64],
    da: f64,
    db: f64,
) -> (f64, f64, f64) {
    let n = xn.len().min(wn_u8.len()).min(mu_n0_s.len());
    let mut vn_sum = 0.0_f64;
    let mut vn_x = 0.0_f64;
    let mut vn_x2 = 0.0_f64;
    for i in 0..n {
        let wb = wn_u8[i];
        if wb != 0 {
            let xi = xn[i];
            let vn = f64::from(wb)
                * mu_n0_s[i]
                * (1.0 + fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da)));
            let vx = vn * xi;
            vn_sum += vn;
            vn_x += vx;
            vn_x2 = fmadd::<FMA>(vx, xi, vn_x2);
        }
    }
    (vn_sum, vn_x, vn_x2)
}

#[inline]
fn cloglog_controls_u8_simd(
    xn: &[f64],
    wn_u8: &[u8],
    mu_n0_s: &[f64],
    da: f64,
    db: f64,
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::cloglog_controls_u8_avx512(xn, wn_u8, mu_n0_s, da, db)
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::cloglog_controls_u8_avx2(xn, wn_u8, mu_n0_s, da, db)
            },
            SimdTier::Scalar => cloglog_controls_u8_impl::<false>(xn, wn_u8, mu_n0_s, da, db),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        cloglog_controls_u8_impl::<true>(xn, wn_u8, mu_n0_s, da, db)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        cloglog_controls_u8_impl::<false>(xn, wn_u8, mu_n0_s, da, db)
    }
}

#[inline(always)]
fn scan_controls_step0_u8_impl<const FMA: bool>(
    ctrl_w_u8: &[u8],
    nx: &[f64],
    r_in2: &[f64],
    r_sn3: &[f64],
    ctrl_r2: &[f64],
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let n = ctrl_w_u8
        .len()
        .min(nx.len())
        .min(r_in2.len())
        .min(r_sn3.len())
        .min(ctrl_r2.len());
    let mut brier = 0.0_f64;
    let mut i0 = 0.0_f64;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for i in 0..n {
        let wb = ctrl_w_u8[i];
        if wb != 0 {
            let wj = f64::from(wb);
            let xj = nx[i];
            min_x = fast_min_f64(min_x, xj);
            max_x = fast_max_f64(max_x, xj);
            brier = fmadd::<FMA>(wj, ctrl_r2[i], brier);
            i0 = fmadd::<FMA>(wj, r_in2[i], i0);
            let wm = wj * r_sn3[i];
            let wmx = wm * xj;
            s0 += wm;
            s1 += wmx;
            s2 = fmadd::<FMA>(wmx, xj, s2);
        }
    }
    (brier, i0, s0, s1, s2, min_x, max_x)
}

#[inline]
fn scan_controls_step0_u8_simd(
    ctrl_w_u8: &[u8],
    nx: &[f64],
    r_in2: &[f64],
    r_sn3: &[f64],
    ctrl_r2: &[f64],
) -> (f64, f64, f64, f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::scan_controls_step0_u8_avx512(ctrl_w_u8, nx, r_in2, r_sn3, ctrl_r2)
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::scan_controls_step0_u8_avx2(ctrl_w_u8, nx, r_in2, r_sn3, ctrl_r2)
            },
            SimdTier::Scalar => {
                scan_controls_step0_u8_impl::<false>(ctrl_w_u8, nx, r_in2, r_sn3, ctrl_r2)
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        scan_controls_step0_u8_impl::<true>(ctrl_w_u8, nx, r_in2, r_sn3, ctrl_r2)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        scan_controls_step0_u8_impl::<false>(ctrl_w_u8, nx, r_in2, r_sn3, ctrl_r2)
    }
}

struct CloglogCompact<'a> {
    xc: &'a [f64],
    wc: &'a [f64],
    xn: &'a [f64],
    wn: &'a [f64],
    wn_u8: Option<&'a [u8]>,
    inv_c_h: f64,
    mu_n0_s: &'a [f64],
    vn_i0: f64,
    start_i: f64,
    start_sa: f64,
    start_sb: f64,
    min_xn: f64,
    max_xn: f64,
    use_cached_rows: bool,
}

fn cloglog_intercept_state(d: &CloglogCompact<'_>, a: f64) -> (f64, f64, f64) {
    let (ll, g, _, h, _, _) = cloglog_cases_simd::<false>(d.xc, d.wc, a, 1.0);
    let has_controls = match d.wn_u8 {
        Some(wu8) => !wu8.is_empty() && d.inv_c_h > 0.0,
        None => !d.wn.is_empty(),
    };
    let vn_sum = if !has_controls {
        0.0
    } else if d.use_cached_rows
        && (a - d.start_i).abs() <= 200.0
        && d.start_i + d.min_xn >= -700.0
        && d.start_i + d.max_xn <= 100.0
        && a + d.min_xn >= -700.0
        && a + d.max_xn <= 100.0
    {
        d.vn_i0 * (a - d.start_i).exp()
    } else if let Some(wu8) = d.wn_u8 {
        let mut s = 0.0_f64;
        for (&wb, &xi) in wu8.iter().zip(d.xn.iter()) {
            if wb != 0 {
                let eta = (a + xi).clamp(-700.0, 100.0);
                s += f64::from(wb) * eta.exp();
            }
        }
        s * d.inv_c_h
    } else {
        let mut s = 0.0_f64;
        for i in 0..d.xn.len() {
            let eta = (a + d.xn[i]).clamp(-700.0, 100.0);
            s += d.wn[i] * eta.exp();
        }
        s
    };
    (ll - vn_sum, g - vn_sum, h + vn_sum)
}

fn fit_cloglog_intercept(
    d: &CloglogCompact<'_>,
    start: f64,
    first: (f64, f64, f64),
) -> Option<f64> {
    let mut a = start;
    let (mut ll, mut g0, mut h00) = first;
    for _ in 0..MAX_ITERATIONS {
        if not_gt(h00, 0.0) {
            break;
        }
        let mut da = g0 / h00;
        if da.abs() < ACCEPT_STEP * (2.0 + a.abs()) {
            return Some(a + da);
        }
        let mut next = None;
        for _ in 0..MAX_HALVINGS {
            let st = cloglog_intercept_state(d, a + da);
            if st.0 >= ll - 1e-12 * ll.abs() {
                next = Some(st);
                break;
            }
            da *= 0.5;
        }
        let Some(st) = next else {
            break;
        };
        a += da;
        ll = st.0;
        g0 = st.1;
        h00 = st.2;
        if not_lt(a.abs(), MAX_COEFFICIENT) {
            break;
        }
    }
    None
}

#[inline(always)]
fn cloglog_controls_impl<const FMA: bool>(
    xn: &[f64],
    wn: &[f64],
    mu_n0_s: &[f64],
    da: f64,
    db: f64,
) -> (f64, f64, f64) {
    let n = xn.len().min(wn.len()).min(mu_n0_s.len());
    let mut s0_a = [0.0_f64; 4];
    let mut s1_a = [0.0_f64; 4];
    let mut s2_a = [0.0_f64; 4];
    let full = n & !3;
    for ((cx, cw), cmu) in xn[..n]
        .chunks_exact(4)
        .zip(wn[..n].chunks_exact(4))
        .zip(mu_n0_s[..n].chunks_exact(4))
    {
        for l in 0..4 {
            let xi = cx[l];
            let vn = cw[l] * cmu[l] * (1.0 + fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da)));
            let vx = vn * xi;
            s0_a[l] += vn;
            s1_a[l] += vx;
            s2_a[l] = fmadd::<FMA>(vx, xi, s2_a[l]);
        }
    }
    let mut vn_sum = hsum(s0_a);
    let mut vn_x = hsum(s1_a);
    let mut vn_x2 = hsum(s2_a);
    for i in full..n {
        let xi = xn[i];
        let vn = wn[i] * mu_n0_s[i] * (1.0 + fast_expm1_2_t::<FMA>(fmadd::<FMA>(db, xi, da)));
        let vx = vn * xi;
        vn_sum += vn;
        vn_x += vx;
        vn_x2 = fmadd::<FMA>(vx, xi, vn_x2);
    }
    (vn_sum, vn_x, vn_x2)
}

#[inline]
fn cloglog_controls_simd(
    xn: &[f64],
    wn: &[f64],
    mu_n0_s: &[f64],
    da: f64,
    db: f64,
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe { avx512::cloglog_controls_avx512(xn, wn, mu_n0_s, da, db) },
            SimdTier::Avx2Fma => unsafe { avx2::cloglog_controls_avx2(xn, wn, mu_n0_s, da, db) },
            SimdTier::Scalar => cloglog_controls_impl::<false>(xn, wn, mu_n0_s, da, db),
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        cloglog_controls_impl::<true>(xn, wn, mu_n0_s, da, db)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        cloglog_controls_impl::<false>(xn, wn, mu_n0_s, da, db)
    }
}

fn cloglog_slope_state(
    d: &CloglogCompact<'_>,
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let (ll, g0, g1, h00, h01, h11) = cloglog_cases_simd::<true>(d.xc, d.wc, a, b);
    let mut vn_sum = 0.0_f64;
    let mut vn_x = 0.0_f64;
    let mut vn_x2 = 0.0_f64;
    let has_controls = match d.wn_u8 {
        Some(wu8) => !wu8.is_empty() && d.inv_c_h > 0.0,
        None => !d.wn.is_empty(),
    };
    if has_controls {
        let da = a - d.start_sa;
        let db = b - d.start_sb;
        let eta0_0 = d.start_sa + d.start_sb * d.min_xn;
        let eta0_1 = d.start_sa + d.start_sb * d.max_xn;
        let eta_0 = a + b * d.min_xn;
        let eta_1 = a + b * d.max_xn;
        let eta0_min = eta0_0.min(eta0_1);
        let eta0_max = eta0_0.max(eta0_1);
        let eta_min = eta_0.min(eta_1);
        let eta_max = eta_0.max(eta_1);
        let max_abs_z = (da + db * d.min_xn).abs().max((da + db * d.max_xn).abs());
        if d.use_cached_rows
            && max_abs_z <= 2.0
            && eta0_min >= -700.0
            && eta0_max <= 100.0
            && eta_min >= -700.0
            && eta_max <= 100.0
        {
            if let Some(wu8) = d.wn_u8 {
                let (s0, s1, s2) = cloglog_controls_u8_simd(d.xn, wu8, d.mu_n0_s, da, db);
                vn_sum = s0 * d.inv_c_h;
                vn_x = s1 * d.inv_c_h;
                vn_x2 = s2 * d.inv_c_h;
            } else {
                (vn_sum, vn_x, vn_x2) = cloglog_controls_simd(d.xn, d.wn, d.mu_n0_s, da, db);
            }
        } else if let Some(wu8) = d.wn_u8 {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            for (&wb, &xi) in wu8.iter().zip(d.xn.iter()) {
                if wb != 0 {
                    let eta = (a + b * xi).clamp(-700.0, 100.0);
                    let vn = f64::from(wb) * eta.exp();
                    let vx = vn * xi;
                    s0 += vn;
                    s1 += vx;
                    s2 += vx * xi;
                }
            }
            vn_sum = s0 * d.inv_c_h;
            vn_x = s1 * d.inv_c_h;
            vn_x2 = s2 * d.inv_c_h;
        } else {
            for i in 0..d.xn.len() {
                let xi = d.xn[i];
                let eta = (a + b * xi).clamp(-700.0, 100.0);
                let vn = d.wn[i] * eta.exp();
                let vx = vn * xi;
                vn_sum += vn;
                vn_x += vx;
                vn_x2 += vx * xi;
            }
        }
    }
    (
        ll - vn_sum,
        g0 - vn_sum,
        g1 - vn_x,
        h00 + vn_sum,
        h01 + vn_x,
        h11 + vn_x2,
    )
}

fn fit_cloglog_slope(
    d: &CloglogCompact<'_>,
    start: (f64, f64),
    first: (f64, f64, f64, f64, f64, f64),
) -> Option<f64> {
    let (mut a, mut b) = start;
    let (mut ll, mut g0, mut g1, mut h00, mut h01, mut h11) = first;
    for _ in 0..MAX_ITERATIONS {
        let det = h00 * h11 - h01 * h01;
        if not_gt(det, 1e-300) {
            break;
        }
        let mut da = (h11 * g0 - h01 * g1) / det;
        let mut db = (h00 * g1 - h01 * g0) / det;
        if da.abs() + db.abs() < ACCEPT_STEP * (1.0 + a.abs() + b.abs()) {
            return Some(b + db);
        }
        let mut next = None;
        for _ in 0..MAX_HALVINGS {
            let st = cloglog_slope_state(d, a + da, b + db);
            if st.0 >= ll - 1e-12 * ll.abs() {
                next = Some(st);
                break;
            }
            da *= 0.5;
            db *= 0.5;
        }
        let Some(st) = next else {
            break;
        };
        a += da;
        b += db;
        ll = st.0;
        g0 = st.1;
        g1 = st.2;
        h00 = st.3;
        h01 = st.4;
        h11 = st.5;
        if !(a.abs() < MAX_COEFFICIENT && b.abs() < MAX_COEFFICIENT) {
            break;
        }
    }
    None
}

#[derive(Default)]
struct SurvivalScratch {
    w: Vec<f64>,
    w_u8: Vec<u8>,
    ev_cnt_u32: Vec<u32>,
    tot_cnt_u32: Vec<u32>,
    events_cnt: Vec<f64>,
    total_cnt: Vec<f64>,
    at_risk: Vec<f64>,
    survival: Vec<f64>,
    censoring: Vec<f64>,
    inv_censoring: Vec<f64>,
    inv_censoring_sq: Vec<f64>,
    inv_c_p1: Vec<f64>,
    inverse: Vec<f64>,
    lower: Vec<f64>,
    lower_2x_u32: Vec<u32>,
    cumulative: Vec<f64>,
    cum_u32: Vec<u32>,
    by_key: Vec<f64>,
    later_key: Vec<f64>,
    by_key_u32: Vec<u32>,
    later_key_u32: Vec<u32>,
    u_events: Vec<f64>,
    scores: Vec<f64>,
    factor: Vec<f64>,
    weight: Vec<f64>,
    auc_signed: Vec<f64>,
    wc_nz: Vec<f64>,
    xc_nz: Vec<f64>,
    wn_nz: Vec<f64>,
    xn_nz: Vec<f64>,
    mu_n0_nz: Vec<f64>,
    ctrl_w_u8: Vec<u8>,
    k_weights: Vec<f64>,
    dummy_curve: Vec<f64>,
    smooth: SmoothScratch,
}

/// Read-only per-horizon compact tables built once per bootstrap call and shared across all
/// Rayon workers, eliminating per-worker `f64[N]` scratch buffers (`inverse`, `factor`,
/// `weight`, `auc_signed`, `k_weights`, and control compaction arrays).
struct HArrPrecomp {
    case_day: Vec<u32>,
    case_omr2: Vec<f64>,
    ctrl_r2: Vec<f64>,
    /// Packed non-censored rows in `hv.order` order: `(row as u64) | (tag << 32)` where
    /// `tag == 0` for controls and `tag == day[row] + 1` for cases.
    auc_packed: Vec<u64>,
    /// Non-empty tie-group end offsets inside `auc_packed` (populated only when `has_ties`).
    auc_group_ends: Vec<u32>,
    /// Per-row day tag in `smooth_view.order` order (`day[r]` for cases, `h` for controls) for
    /// direct L1-cached `inv_censoring[tag]` lookup inside `smoothed_calibration_inner`.
    smooth_day_tag: Vec<u32>,
}

fn build_horizon_precomps(sv: &SurvivalView<'_>) -> Vec<Option<HArrPrecomp>> {
    let n = sv.day.len();
    let n_h = sv.horizons.len();
    if n >= u32::MAX as usize || sv.size >= (u32::MAX as usize - 1) {
        return (0..n_h).map(|_| None).collect();
    }
    let mut out = Vec::with_capacity(n_h);
    for k in 0..n_h {
        let hv = &sv.h_arr_views[k];
        let (h_i, has_ties, _, _, _, _) = sv.h_scalars[k];
        let h = h_i as usize;
        if h >= sv.size {
            out.push(None);
            continue;
        }
        // Validate binary mutually-exclusive case/control indicators while packing `auc_packed`.
        let mut valid_bin = true;
        let mut auc_packed = Vec::with_capacity(hv.known_rows.len());
        let mut auc_group_ends = Vec::new();
        if !has_ties {
            for i in 0..n {
                let r = hv.order.get_usize(i);
                let c = hv.case[r];
                let ctrl = hv.control[r];
                if c == 1.0 && ctrl == 0.0 {
                    let d = sv.day[r];
                    if d < 0 || (d as usize) >= sv.size {
                        valid_bin = false;
                        break;
                    }
                    auc_packed.push((r as u64) | (((d as u64) + 1) << 32));
                } else if ctrl == 1.0 && c == 0.0 {
                    auc_packed.push(r as u64);
                } else if c != 0.0 || ctrl != 0.0 {
                    valid_bin = false;
                    break;
                }
            }
        } else {
            let g_len = hv.starts.len();
            auc_group_ends.reserve(g_len);
            for g in 0..g_len {
                let s0 = hv.starts.get_usize(g);
                let s1 = if g + 1 < g_len {
                    hv.starts.get_usize(g + 1)
                } else {
                    n
                };
                let before = auc_packed.len();
                for i in s0..s1 {
                    let r = hv.order.get_usize(i);
                    let c = hv.case[r];
                    let ctrl = hv.control[r];
                    if c == 1.0 && ctrl == 0.0 {
                        let d = sv.day[r];
                        if d < 0 || (d as usize) >= sv.size {
                            valid_bin = false;
                            break;
                        }
                        auc_packed.push((r as u64) | (((d as u64) + 1) << 32));
                    } else if ctrl == 1.0 && c == 0.0 {
                        auc_packed.push(r as u64);
                    } else if c != 0.0 || ctrl != 0.0 {
                        valid_bin = false;
                        break;
                    }
                }
                if !valid_bin {
                    break;
                }
                if auc_packed.len() > before {
                    auc_group_ends.push(auc_packed.len() as u32);
                }
            }
        }
        if !valid_bin {
            out.push(None);
            continue;
        }

        let n_c_rows = hv.case_rows.len();
        let mut case_day = Vec::with_capacity(n_c_rows);
        let mut case_omr2 = Vec::with_capacity(n_c_rows);
        for j in 0..n_c_rows {
            let r = hv.case_rows.get_usize(j);
            case_day.push(sv.day[r] as u32);
            let omr = 1.0 - hv.risk[r];
            case_omr2.push(omr * omr);
        }

        let n_n_rows = hv.control_rows.len();
        let mut ctrl_r2 = Vec::with_capacity(n_n_rows);
        for j in 0..n_n_rows {
            let r = hv.control_rows.get_usize(j);
            let rv = hv.risk[r];
            ctrl_r2.push(rv * rv);
        }

        let mut smooth_day_tag = Vec::new();
        if sv.smoothed {
            if let Some(svs) = &sv.smooth_views {
                if let Some(sm) = svs.get(k) {
                    if let Some(sm_ord) = &sm.order {
                        let m = sm.risk.len();
                        smooth_day_tag.reserve(m);
                        for i in 0..m {
                            let k_idx = sm_ord.get_usize(i);
                            let r = hv.known_rows.get_usize(k_idx);
                            if hv.case[r] == 1.0 {
                                smooth_day_tag.push(sv.day[r] as u32);
                            } else {
                                smooth_day_tag.push(h as u32);
                            }
                        }
                    }
                }
            }
        }

        out.push(Some(HArrPrecomp {
            case_day,
            case_omr2,
            ctrl_r2,
            auc_packed,
            auc_group_ends,
            smooth_day_tag,
        }));
    }
    out
}

struct LevelHolder<'a> {
    later: IntArray<'a>,
    active: Option<IntArray<'a>>,
    b_st: Option<IntArray<'a>>,
    t_st: IntArray<'a>,
    t_en: Option<IntArray<'a>>,
}

struct LevelView<'a> {
    later: IntSlice<'a>,
    active: Option<IntSlice<'a>>,
    b_st: Option<IntSlice<'a>>,
    t_st: IntSlice<'a>,
    t_en: Option<IntSlice<'a>>,
}

struct HArrHolder<'a> {
    risk: PyReadonlyArray1<'a, f64>,
    case: PyReadonlyArray1<'a, f64>,
    control: PyReadonlyArray1<'a, f64>,
    order: IntArray<'a>,
    starts: IntArray<'a>,
    case_rows: IntArray<'a>,
    control_rows: IntArray<'a>,
    case_x: PyReadonlyArray1<'a, f64>,
    control_x: PyReadonlyArray1<'a, f64>,
    known_rows: IntArray<'a>,
    rows_ic: PyReadonlyArray2<'a, f64>,
    rows_in: PyReadonlyArray2<'a, f64>,
    rows_sc: PyReadonlyArray2<'a, f64>,
    rows_sn: PyReadonlyArray2<'a, f64>,
    n_c: usize,
    n_n: usize,
}

struct HArrView<'a> {
    risk: Cow<'a, [f64]>,
    case: Cow<'a, [f64]>,
    control: Cow<'a, [f64]>,
    order: IntSlice<'a>,
    starts: IntSlice<'a>,
    case_rows: IntSlice<'a>,
    control_rows: IntSlice<'a>,
    case_x: Cow<'a, [f64]>,
    control_x: Cow<'a, [f64]>,
    known_rows: IntSlice<'a>,
    rows_ic: Cow<'a, [f64]>,
    rows_in: Cow<'a, [f64]>,
    rows_sc: Cow<'a, [f64]>,
    rows_sn: Cow<'a, [f64]>,
    n_c: usize,
    n_n: usize,
}

struct SurvivalHolder<'a> {
    person: IntArray<'a>,
    day: PyReadonlyArray1<'a, i64>,
    event_idx: PyReadonlyArray1<'a, i64>,
    event_day: PyReadonlyArray1<'a, i64>,
    size: usize,
    horizons: Vec<i64>,
    last_risk: PyReadonlyArray1<'a, f64>,
    conc_key: IntArray<'a>,
    conc_events: PyReadonlyArray1<'a, i64>,
    conc_event_key: IntArray<'a>,
    conc_n_keys: usize,
    level_holders: Vec<LevelHolder<'a>>,
    max_later: usize,
    grid: Vec<i64>,
    grid_case: PyReadonlyArray2<'a, f64>,
    grid_control: PyReadonlyArray2<'a, f64>,
    ne_grid: usize,
    h_scalars: Vec<(i64, bool, usize, f64, f64, f64)>,
    h_holders: Vec<HArrHolder<'a>>,
    smooth_holders: Option<Vec<SmoothHolder<'a>>>,
    smoothed: bool,
}

struct SurvivalView<'a> {
    person: IntSlice<'a>,
    day: Cow<'a, [i64]>,
    event_idx: Cow<'a, [i64]>,
    event_day: Cow<'a, [i64]>,
    size: usize,
    horizons: &'a [i64],
    last_risk: Cow<'a, [f64]>,
    conc_key: IntSlice<'a>,
    conc_events: Cow<'a, [i64]>,
    conc_event_key: IntSlice<'a>,
    conc_n_keys: usize,
    level_views: Vec<LevelView<'a>>,
    max_later: usize,
    grid: &'a [i64],
    gc_slice: Cow<'a, [f64]>,
    gctrl_slice: Cow<'a, [f64]>,
    ne_grid: usize,
    h_scalars: &'a [(i64, bool, usize, f64, f64, f64)],
    h_arr_views: Vec<HArrView<'a>>,
    smooth_views: Option<Vec<SmoothView<'a>>>,
    smoothed: bool,
}

#[allow(clippy::too_many_arguments)]
fn extract_survival_holder<'a>(
    person: &Bound<'a, PyAny>,
    day: PyReadonlyArray1<'a, i64>,
    event: PyReadonlyArray1<'a, bool>,
    event_idx: PyReadonlyArray1<'a, i64>,
    event_day: PyReadonlyArray1<'a, i64>,
    size: usize,
    horizons: Vec<i64>,
    last_risk: PyReadonlyArray1<'a, f64>,
    conc_key: &Bound<'a, PyAny>,
    conc_events: PyReadonlyArray1<'a, i64>,
    conc_event_key: &Bound<'a, PyAny>,
    conc_n_keys: usize,
    conc_levels: Vec<ConcLevelTuple<'a>>,
    max_later: usize,
    grid: Vec<i64>,
    grid_case: PyReadonlyArray2<'a, f64>,
    grid_control: PyReadonlyArray2<'a, f64>,
    h_scalars: Vec<(i64, bool, usize, f64, f64, f64)>,
    h_arrays: Vec<HorizonArraysTuple<'a>>,
    h_smooth: Option<Vec<SmoothTuple<'a>>>,
    smoothed: bool,
    n_grid: usize,
) -> PyResult<SurvivalHolder<'a>> {
    let _ = event;
    let person_h = IntArray::extract(person, "person")?;
    let conc_key_h = IntArray::extract(conc_key, "conc_key")?;
    let conc_event_key_h = IntArray::extract(conc_event_key, "conc_event_key")?;

    let mut level_holders = Vec::with_capacity(conc_levels.len());
    for (later, active, b_st, t_st, t_en) in conc_levels {
        level_holders.push(LevelHolder {
            later: IntArray::extract(&later, "later")?,
            active: active.as_ref().map(|a| IntArray::extract(a, "active")).transpose()?,
            b_st: b_st.as_ref().map(|a| IntArray::extract(a, "b_st")).transpose()?,
            t_st: IntArray::extract(&t_st, "t_st")?,
            t_en: t_en.as_ref().map(|a| IntArray::extract(a, "t_en")).transpose()?,
        });
    }

    let ne_grid = grid_case.shape()[1];

    let mut h_holders = Vec::with_capacity(h_arrays.len());
    for (
        (
            risk_a,
            case_a,
            ctrl_a,
            order_o,
            starts_o,
            bc_a,
            bctrl_a,
            cr_o,
            ctrlr_o,
        ),
        (
            cx_a,
            ctrlx_a,
            cx2_a,
            ctrlx2_a,
            known_o,
            ric,
            rin,
            rsc,
            rsn,
        ),
    ) in h_arrays
    {
        let _ = (bc_a, bctrl_a, cx2_a, ctrlx2_a);
        let n_c = ric.shape()[1];
        let n_n = rin.shape()[1];
        h_holders.push(HArrHolder {
            risk: risk_a,
            case: case_a,
            control: ctrl_a,
            order: IntArray::extract(&order_o, "order")?,
            starts: IntArray::extract(&starts_o, "starts")?,
            case_rows: IntArray::extract(&cr_o, "case_rows")?,
            control_rows: IntArray::extract(&ctrlr_o, "control_rows")?,
            case_x: cx_a,
            control_x: ctrlx_a,
            known_rows: IntArray::extract(&known_o, "known_rows")?,
            rows_ic: ric,
            rows_in: rin,
            rows_sc: rsc,
            rows_sn: rsn,
            n_c,
            n_n,
        });
    }

    let smooth_holders = h_smooth
        .map(|vec| {
            vec.into_iter()
                .map(|(r, y_a, p, o, s, lo, hi)| {
                    extract_smooth_holder(&p, Some(&o), r, y_a, &s, &lo, &hi, n_grid)
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;

    Ok(SurvivalHolder {
        person: person_h,
        day,
        event_idx,
        event_day,
        size,
        horizons,
        last_risk,
        conc_key: conc_key_h,
        conc_events,
        conc_event_key: conc_event_key_h,
        conc_n_keys,
        level_holders,
        max_later,
        grid,
        grid_case,
        grid_control,
        ne_grid,
        h_scalars,
        h_holders,
        smooth_holders,
        smoothed,
    })
}

fn extract_survival_holder_tuple<'a>(
    tup: &Bound<'a, PyTuple>,
    n_grid: usize,
) -> PyResult<SurvivalHolder<'a>> {
    if tup.len() != 21 {
        return Err(PyValueError::new_err(
            "survival group spec must have 21 elements",
        ));
    }
    extract_survival_holder(
        &tup.get_item(0)?,
        tup.get_item(1)?.extract()?,
        tup.get_item(2)?.extract()?,
        tup.get_item(3)?.extract()?,
        tup.get_item(4)?.extract()?,
        tup.get_item(5)?.extract()?,
        tup.get_item(6)?.extract()?,
        tup.get_item(7)?.extract()?,
        &tup.get_item(8)?,
        tup.get_item(9)?.extract()?,
        &tup.get_item(10)?,
        tup.get_item(11)?.extract()?,
        tup.get_item(12)?.extract()?,
        tup.get_item(13)?.extract()?,
        tup.get_item(14)?.extract()?,
        tup.get_item(15)?.extract()?,
        tup.get_item(16)?.extract()?,
        tup.get_item(17)?.extract()?,
        tup.get_item(18)?.extract()?,
        tup.get_item(19)?.extract()?,
        tup.get_item(20)?.extract()?,
        n_grid,
    )
}

impl<'a> SurvivalHolder<'a> {
    fn view(&self) -> SurvivalView<'_> {
        SurvivalView {
            person: self.person.view(),
            day: cow_slice(&self.day),
            event_idx: cow_slice(&self.event_idx),
            event_day: cow_slice(&self.event_day),
            size: self.size,
            horizons: &self.horizons,
            last_risk: cow_slice(&self.last_risk),
            conc_key: self.conc_key.view(),
            conc_events: cow_slice(&self.conc_events),
            conc_event_key: self.conc_event_key.view(),
            conc_n_keys: self.conc_n_keys,
            level_views: self
                .level_holders
                .iter()
                .map(|h| LevelView {
                    later: h.later.view(),
                    active: h.active.as_ref().map(IntArray::view),
                    b_st: h.b_st.as_ref().map(IntArray::view),
                    t_st: h.t_st.view(),
                    t_en: h.t_en.as_ref().map(IntArray::view),
                })
                .collect(),
            max_later: self.max_later,
            grid: &self.grid,
            gc_slice: cow_slice2(&self.grid_case),
            gctrl_slice: cow_slice2(&self.grid_control),
            ne_grid: self.ne_grid,
            h_scalars: &self.h_scalars,
            h_arr_views: self
                .h_holders
                .iter()
                .map(|h| HArrView {
                    risk: cow_slice(&h.risk),
                    case: cow_slice(&h.case),
                    control: cow_slice(&h.control),
                    order: h.order.view(),
                    starts: h.starts.view(),
                    case_rows: h.case_rows.view(),
                    control_rows: h.control_rows.view(),
                    case_x: cow_slice(&h.case_x),
                    control_x: cow_slice(&h.control_x),
                    known_rows: h.known_rows.view(),
                    rows_ic: cow_slice2(&h.rows_ic),
                    rows_in: cow_slice2(&h.rows_in),
                    rows_sc: cow_slice2(&h.rows_sc),
                    rows_sn: cow_slice2(&h.rows_sn),
                    n_c: h.n_c,
                    n_n: h.n_n,
                })
                .collect(),
            smooth_views: self
                .smooth_holders
                .as_ref()
                .map(|vec| vec.iter().map(SmoothHolder::view).collect()),
            smoothed: self.smoothed,
        }
    }

    fn n_metrics(&self) -> usize {
        let n_h = self.horizons.len();
        let smoothed_base = 3 + n_h * 7;
        if self.smoothed {
            smoothed_base + 3 * n_h
        } else {
            smoothed_base
        }
    }
}

#[derive(Default)]
struct IbsCapture {
    ibs_valid: bool,
    has_w: bool,
    is_u8: bool,
    total: f64,
    c_grid: Vec<f64>,
    f_km: Vec<f64>,
    u_events: Vec<f64>,
    w_u8: Vec<u8>,
    w_f64: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn survival_metrics_core<C: CountVal>(
    counts: &[C],
    sv: &SurvivalView<'_>,
    precomps: &[Option<HArrPrecomp>],
    curve_grid: &[f64],
    scratch: &mut SurvivalScratch,
    out_values: &mut [f64],
    out_codes: &mut [u8],
    out_curves: Option<&mut [f64]>,
    mut ibs_defer: Option<&mut IbsCapture>,
) -> i64 {
    let n_h = sv.horizons.len();
    let per = 7usize;
    let smoothed_base = 3 + n_h * per;
    let n_grid = curve_grid.len();
    out_values.fill(f64::NAN);
    out_codes.fill(0);
    let mut out_curves = out_curves;
    if let Some(c) = out_curves.as_deref_mut() {
        c.fill(f64::NAN);
    }
    if let Some(cap) = ibs_defer.as_deref_mut() {
        cap.ibs_valid = false;
        cap.has_w = false;
        cap.f_km.clear();
        cap.f_km.resize(n_h, f64::NAN);
    }
    let mut missing_day = 0_i64;

    let n = sv.day.len();
    let mut total = 0.0_f64;
    let mut fast_u8 = false;
    let mut w_f64_ready = false;
    let mut inverse_ready = false;

    if C::IS_U8 {
        if scratch.w_u8.len() < n {
            scratch.w_u8.resize(n, 0);
        }
        let wu8_out = &mut scratch.w_u8[..n];
        let mut total_u64 = 0_u64;
        match &sv.person {
            IntSlice::I64(p) => {
                for (&pid, u8_dst) in p[..n].iter().zip(wu8_out.iter_mut()) {
                    let b = counts[pid as usize].as_u8();
                    *u8_dst = b;
                    total_u64 += u64::from(b);
                }
            }
            IntSlice::I32(p) => {
                for (&pid, u8_dst) in p[..n].iter().zip(wu8_out.iter_mut()) {
                    let b = counts[pid as usize].as_u8();
                    *u8_dst = b;
                    total_u64 += u64::from(b);
                }
            }
        }
        total = total_u64 as f64;
        if total_u64 <= (u32::MAX / 2) as u64 {
            fast_u8 = true;
        } else {
            ensure_len(&mut scratch.w, n);
            for (dst, &b) in scratch.w[..n].iter_mut().zip(scratch.w_u8[..n].iter()) {
                *dst = f64::from(b);
            }
            w_f64_ready = true;
        }
    } else {
        ensure_len(&mut scratch.w, n);
        let w_out = &mut scratch.w[..n];
        match &sv.person {
            IntSlice::I64(p) => {
                for (&pid, dst) in p[..n].iter().zip(w_out.iter_mut()) {
                    let wi = counts[pid as usize].as_f64();
                    *dst = wi;
                    total += wi;
                }
            }
            IntSlice::I32(p) => {
                for (&pid, dst) in p[..n].iter().zip(w_out.iter_mut()) {
                    let wi = counts[pid as usize].as_f64();
                    *dst = wi;
                    total += wi;
                }
            }
        }
        w_f64_ready = true;
    }
    if not_gt(total, 0.0) {
        out_codes.fill(1);
        return missing_day;
    }

    ensure_len(&mut scratch.events_cnt, sv.size);
    ensure_len(&mut scratch.total_cnt, sv.size);
    if fast_u8 {
        if scratch.ev_cnt_u32.len() < sv.size {
            scratch.ev_cnt_u32.resize(sv.size, 0);
        }
        scratch.ev_cnt_u32[..sv.size].fill(0);
        if scratch.tot_cnt_u32.len() < sv.size {
            scratch.tot_cnt_u32.resize(sv.size, 0);
        }
        scratch.tot_cnt_u32[..sv.size].fill(0);
        let wu8 = &scratch.w_u8[..n];
        let ev_u32 = &mut scratch.ev_cnt_u32[..sv.size];
        for (&ed, &ei) in sv.event_day.iter().zip(sv.event_idx.iter()) {
            ev_u32[ed as usize] += u32::from(wu8[ei as usize]);
        }
        let tot_u32 = &mut scratch.tot_cnt_u32[..sv.size];
        for (&d, &wb) in sv.day[..n].iter().zip(wu8.iter()) {
            tot_u32[d as usize] += u32::from(wb);
        }
        for d in 0..sv.size {
            scratch.events_cnt[d] = f64::from(ev_u32[d]);
            scratch.total_cnt[d] = f64::from(tot_u32[d]);
        }
    } else {
        scratch.events_cnt[..sv.size].fill(0.0);
        scratch.total_cnt[..sv.size].fill(0.0);
        let w_s = &scratch.w[..n];
        let ev_cnt = &mut scratch.events_cnt[..sv.size];
        for (&ed, &ei) in sv.event_day.iter().zip(sv.event_idx.iter()) {
            ev_cnt[ed as usize] += w_s[ei as usize];
        }
        let tot_cnt = &mut scratch.total_cnt[..sv.size];
        for (&d, &wi) in sv.day[..n].iter().zip(w_s.iter()) {
            tot_cnt[d as usize] += wi;
        }
    }
    ensure_len(&mut scratch.at_risk, sv.size);
    let mut run = 0.0_f64;
    for d in (0..sv.size).rev() {
        run += scratch.total_cnt[d];
        scratch.at_risk[d] = run;
    }
    ensure_len(&mut scratch.survival, sv.size);
    ensure_len(&mut scratch.censoring, sv.size);
    ensure_len(&mut scratch.inv_censoring, sv.size);
    ensure_len(&mut scratch.inv_censoring_sq, sv.size);
    ensure_len(&mut scratch.inv_c_p1, sv.size + 1);
    scratch.inv_c_p1[0] = 0.0;
    scratch.censoring[0] = 1.0;
    let mut surv_p = 1.0_f64;
    let mut cen_p = 1.0_f64;
    for d in 0..sv.size {
        let ar = scratch.at_risk[d];
        let ev = scratch.events_cnt[d];
        let haz = if ar > 0.0 { ev / ar } else { 0.0 };
        surv_p *= 1.0 - haz;
        scratch.survival[d] = surv_p;
        let c = scratch.censoring[d];
        let inv_c = if c > 0.0 { 1.0 / c } else { 0.0 };
        scratch.inv_censoring[d] = inv_c;
        scratch.inv_c_p1[d + 1] = inv_c;
        scratch.inv_censoring_sq[d] = if c > 0.0 { 1.0 / (c * c) } else { 0.0 };
        if d + 1 < sv.size {
            let free = ar - ev;
            let chaz = if free > 0.0 {
                (scratch.total_cnt[d] - ev) / free
            } else {
                0.0
            };
            cen_p *= 1.0 - chaz;
            scratch.censoring[d + 1] = cen_p;
        }
    }

    // Concordance: early-exit check whether all sampled rows share one finite `last_risk`.
    let mut has_first_r = false;
    let mut first_r = 0.0_f64;
    let mut all_same_r = true;
    if fast_u8 {
        for (&wb, &r) in scratch.w_u8[..n].iter().zip(sv.last_risk[..n].iter()) {
            if wb != 0 && !r.is_nan() {
                if !has_first_r {
                    first_r = r;
                    has_first_r = true;
                } else if r != first_r {
                    all_same_r = false;
                    break;
                }
            }
        }
    } else {
        for (&wi, &r) in scratch.w[..n].iter().zip(sv.last_risk[..n].iter()) {
            if wi > 0.0 && !r.is_nan() {
                if !has_first_r {
                    first_r = r;
                    has_first_r = true;
                } else if r != first_r {
                    all_same_r = false;
                    break;
                }
            }
        }
    }
    let same_last_risk = has_first_r && all_same_r;

    let ne = sv.conc_events.len();
    let we_positive = if fast_u8 {
        let wu8 = &scratch.w_u8[..n];
        sv.conc_events.iter().any(|&ei| wu8[ei as usize] != 0)
    } else {
        let w_s = &scratch.w[..n];
        let mut we_sum = 0.0_f64;
        for &ei in sv.conc_events.iter() {
            we_sum += w_s[ei as usize];
        }
        we_sum > 0.0
    };
    let mut c_why = 0_u8;
    if same_last_risk {
        c_why = 14;
    } else if !we_positive {
        c_why = 15;
    } else if fast_u8 {
        if scratch.lower_2x_u32.len() < ne {
            scratch.lower_2x_u32.resize(ne, 0);
        }
        scratch.lower_2x_u32[..ne].fill(0);
        let lower_2x = &mut scratch.lower_2x_u32[..ne];
        if scratch.cum_u32.len() < sv.max_later + 1 {
            scratch.cum_u32.resize(sv.max_later + 1, 0);
        }
        scratch.cum_u32[0] = 0;
        let w_u8 = &scratch.w_u8[..n];
        let cum = &mut scratch.cum_u32[..sv.max_later + 1];
        for lv in &sv.level_views {
            let ml = lv.later.len();
            let mut r_cum = 0_u32;
            match &lv.later {
                IntSlice::I32(lat) => {
                    for (&row, dst) in lat[..ml].iter().zip(cum[1..=ml].iter_mut()) {
                        r_cum += u32::from(w_u8[row as usize]);
                        *dst = r_cum;
                    }
                }
                IntSlice::I64(lat) => {
                    for (&row, dst) in lat[..ml].iter().zip(cum[1..=ml].iter_mut()) {
                        r_cum += u32::from(w_u8[row as usize]);
                        *dst = r_cum;
                    }
                }
            }
            let na = lv.t_st.len();
            match (&lv.t_st, &lv.t_en, &lv.b_st, &lv.active) {
                (
                    IntSlice::I32(t_st),
                    Some(IntSlice::I32(t_en)),
                    Some(IntSlice::I32(b_st)),
                    Some(IntSlice::I32(act)),
                ) => {
                    for (((&ts, &te), &bs), &a) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(b_st[..na].iter())
                        .zip(act[..na].iter())
                    {
                        let cb = cum[bs as usize];
                        lower_2x[a as usize] += (cum[ts as usize] - cb) + (cum[te as usize] - cb);
                    }
                }
                (
                    IntSlice::I32(t_st),
                    None,
                    Some(IntSlice::I32(b_st)),
                    Some(IntSlice::I32(act)),
                ) => {
                    for ((&ts, &bs), &a) in t_st[..na]
                        .iter()
                        .zip(b_st[..na].iter())
                        .zip(act[..na].iter())
                    {
                        lower_2x[a as usize] += (cum[ts as usize] - cum[bs as usize]) << 1;
                    }
                }
                (
                    IntSlice::I32(t_st),
                    Some(IntSlice::I32(t_en)),
                    None,
                    Some(IntSlice::I32(act)),
                ) => {
                    for ((&ts, &te), &a) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(act[..na].iter())
                    {
                        lower_2x[a as usize] += cum[ts as usize] + cum[te as usize];
                    }
                }
                (IntSlice::I32(t_st), None, None, Some(IntSlice::I32(act))) => {
                    for (&ts, &a) in t_st[..na].iter().zip(act[..na].iter()) {
                        lower_2x[a as usize] += cum[ts as usize] << 1;
                    }
                }
                (
                    IntSlice::I32(t_st),
                    Some(IntSlice::I32(t_en)),
                    Some(IntSlice::I32(b_st)),
                    None,
                ) => {
                    for (((&ts, &te), &bs), dst) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(b_st[..na].iter())
                        .zip(lower_2x[..na].iter_mut())
                    {
                        let cb = cum[bs as usize];
                        *dst += (cum[ts as usize] - cb) + (cum[te as usize] - cb);
                    }
                }
                (IntSlice::I32(t_st), None, Some(IntSlice::I32(b_st)), None) => {
                    for ((&ts, &bs), dst) in t_st[..na]
                        .iter()
                        .zip(b_st[..na].iter())
                        .zip(lower_2x[..na].iter_mut())
                    {
                        *dst += (cum[ts as usize] - cum[bs as usize]) << 1;
                    }
                }
                (IntSlice::I32(t_st), Some(IntSlice::I32(t_en)), None, None) => {
                    for ((&ts, &te), dst) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(lower_2x[..na].iter_mut())
                    {
                        *dst += cum[ts as usize] + cum[te as usize];
                    }
                }
                (IntSlice::I32(t_st), None, None, None) => {
                    for (&ts, dst) in t_st[..na].iter().zip(lower_2x[..na].iter_mut()) {
                        *dst += cum[ts as usize] << 1;
                    }
                }
                _ => {
                    for j in 0..na {
                        let ts = cum[lv.t_st.get_usize(j)];
                        let mut val2 = match &lv.t_en {
                            Some(t_en) => ts + cum[t_en.get_usize(j)],
                            None => ts << 1,
                        };
                        if let Some(b_st) = &lv.b_st {
                            val2 -= cum[b_st.get_usize(j)] << 1;
                        }
                        let dst = match &lv.active {
                            Some(act) => act.get_usize(j),
                            None => j,
                        };
                        lower_2x[dst] += val2;
                    }
                }
            }
        }
        if scratch.by_key_u32.len() < sv.conc_n_keys {
            scratch.by_key_u32.resize(sv.conc_n_keys, 0);
        }
        scratch.by_key_u32[..sv.conc_n_keys].fill(0);
        {
            let bk = &mut scratch.by_key_u32[..sv.conc_n_keys];
            match &sv.conc_key {
                IntSlice::I32(keys) => {
                    for (&key, &wb) in keys[..n].iter().zip(w_u8.iter()) {
                        bk[key as usize] += u32::from(wb);
                    }
                }
                IntSlice::I64(keys) => {
                    for (&key, &wb) in keys[..n].iter().zip(w_u8.iter()) {
                        bk[key as usize] += u32::from(wb);
                    }
                }
            }
        }
        if scratch.later_key_u32.len() < sv.conc_n_keys {
            scratch.later_key_u32.resize(sv.conc_n_keys, 0);
        }
        let mut r_lat = 0_u32;
        for k in (0..sv.conc_n_keys).rev() {
            scratch.later_key_u32[k] = r_lat;
            r_lat += scratch.by_key_u32[k];
        }
        let mut num_h2 = 0_u64;
        let mut den_h = 0_u64;
        let mut num_u2 = 0.0_f64;
        let mut den_u = 0.0_f64;
        let inv_c2 = &scratch.inv_censoring_sq[..sv.size];
        let lower_s = &scratch.lower_2x_u32[..ne];
        let later_s = &scratch.later_key_u32[..sv.conc_n_keys];
        let day_s = &sv.day[..n];
        macro_rules! finish_conc_u8 {
            ($ek:expr) => {
                for (((&ei_i64, &ek), &lo2), _) in sv.conc_events[..ne]
                    .iter()
                    .zip($ek[..ne].iter())
                    .zip(lower_s.iter())
                    .zip(0..ne)
                {
                    let ei = ei_i64 as usize;
                    let wb = u64::from(w_u8[ei]);
                    if wb != 0 {
                        let lat = u64::from(later_s[ek as usize]);
                        let lo_u = u64::from(lo2);
                        num_h2 += wb * lo_u;
                        den_h += wb * lat;
                        let v = (wb as f64) * inv_c2[day_s[ei] as usize];
                        num_u2 += v * (lo_u as f64);
                        den_u += v * (lat as f64);
                    }
                }
            };
        }
        match &sv.conc_event_key {
            IntSlice::I32(ek) => finish_conc_u8!(ek),
            IntSlice::I64(ek) => finish_conc_u8!(ek),
        }
        if den_h == 0 {
            c_why = 16;
        } else {
            out_values[0] = (0.5 * (num_h2 as f64)) / (den_h as f64);
            out_values[1] = (0.5 * num_u2) / den_u;
        }
    } else {
        ensure_len(&mut scratch.lower, ne);
        scratch.lower[..ne].fill(0.0);
        let lower = &mut scratch.lower[..ne];
        ensure_len(&mut scratch.cumulative, sv.max_later + 1);
        scratch.cumulative[0] = 0.0;
        let w_s = &scratch.w[..n];
        let cum = &mut scratch.cumulative[..sv.max_later + 1];
        for lv in &sv.level_views {
            let ml = lv.later.len();
            let mut r_cum = 0.0_f64;
            match &lv.later {
                IntSlice::I32(lat) => {
                    for (&row, dst) in lat[..ml].iter().zip(cum[1..=ml].iter_mut()) {
                        r_cum += w_s[row as usize];
                        *dst = r_cum;
                    }
                }
                IntSlice::I64(lat) => {
                    for (&row, dst) in lat[..ml].iter().zip(cum[1..=ml].iter_mut()) {
                        r_cum += w_s[row as usize];
                        *dst = r_cum;
                    }
                }
            }
            let na = lv.t_st.len();
            match (&lv.t_st, &lv.t_en, &lv.b_st, &lv.active) {
                (
                    IntSlice::I32(t_st),
                    Some(IntSlice::I32(t_en)),
                    Some(IntSlice::I32(b_st)),
                    Some(IntSlice::I32(act)),
                ) => {
                    for (((&ts, &te), &bs), &a) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(b_st[..na].iter())
                        .zip(act[..na].iter())
                    {
                        lower[a as usize] +=
                            0.5 * (cum[ts as usize] + cum[te as usize]) - cum[bs as usize];
                    }
                }
                (
                    IntSlice::I32(t_st),
                    None,
                    Some(IntSlice::I32(b_st)),
                    Some(IntSlice::I32(act)),
                ) => {
                    for ((&ts, &bs), &a) in t_st[..na]
                        .iter()
                        .zip(b_st[..na].iter())
                        .zip(act[..na].iter())
                    {
                        lower[a as usize] += cum[ts as usize] - cum[bs as usize];
                    }
                }
                (
                    IntSlice::I32(t_st),
                    Some(IntSlice::I32(t_en)),
                    None,
                    Some(IntSlice::I32(act)),
                ) => {
                    for ((&ts, &te), &a) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(act[..na].iter())
                    {
                        lower[a as usize] += 0.5 * (cum[ts as usize] + cum[te as usize]);
                    }
                }
                (IntSlice::I32(t_st), None, None, Some(IntSlice::I32(act))) => {
                    for (&ts, &a) in t_st[..na].iter().zip(act[..na].iter()) {
                        lower[a as usize] += cum[ts as usize];
                    }
                }
                (
                    IntSlice::I32(t_st),
                    Some(IntSlice::I32(t_en)),
                    Some(IntSlice::I32(b_st)),
                    None,
                ) => {
                    for (((&ts, &te), &bs), dst) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(b_st[..na].iter())
                        .zip(lower[..na].iter_mut())
                    {
                        *dst += 0.5 * (cum[ts as usize] + cum[te as usize]) - cum[bs as usize];
                    }
                }
                (IntSlice::I32(t_st), None, Some(IntSlice::I32(b_st)), None) => {
                    for ((&ts, &bs), dst) in t_st[..na]
                        .iter()
                        .zip(b_st[..na].iter())
                        .zip(lower[..na].iter_mut())
                    {
                        *dst += cum[ts as usize] - cum[bs as usize];
                    }
                }
                (IntSlice::I32(t_st), Some(IntSlice::I32(t_en)), None, None) => {
                    for ((&ts, &te), dst) in t_st[..na]
                        .iter()
                        .zip(t_en[..na].iter())
                        .zip(lower[..na].iter_mut())
                    {
                        *dst += 0.5 * (cum[ts as usize] + cum[te as usize]);
                    }
                }
                (IntSlice::I32(t_st), None, None, None) => {
                    for (&ts, dst) in t_st[..na].iter().zip(lower[..na].iter_mut()) {
                        *dst += cum[ts as usize];
                    }
                }
                _ => {
                    for j in 0..na {
                        let mut val = cum[lv.t_st.get_usize(j)];
                        if let Some(t_en) = &lv.t_en {
                            val = 0.5 * (val + cum[t_en.get_usize(j)]);
                        }
                        if let Some(b_st) = &lv.b_st {
                            val -= cum[b_st.get_usize(j)];
                        }
                        let dst = match &lv.active {
                            Some(act) => act.get_usize(j),
                            None => j,
                        };
                        lower[dst] += val;
                    }
                }
            }
        }
        ensure_len(&mut scratch.by_key, sv.conc_n_keys);
        scratch.by_key[..sv.conc_n_keys].fill(0.0);
        {
            let bk = &mut scratch.by_key[..sv.conc_n_keys];
            match &sv.conc_key {
                IntSlice::I32(keys) => {
                    for (&key, &wi) in keys[..n].iter().zip(scratch.w[..n].iter()) {
                        bk[key as usize] += wi;
                    }
                }
                IntSlice::I64(keys) => {
                    for (&key, &wi) in keys[..n].iter().zip(scratch.w[..n].iter()) {
                        bk[key as usize] += wi;
                    }
                }
            }
        }
        ensure_len(&mut scratch.later_key, sv.conc_n_keys);
        let mut r_lat = 0.0_f64;
        for k in (0..sv.conc_n_keys).rev() {
            scratch.later_key[k] = r_lat;
            r_lat += scratch.by_key[k];
        }
        let mut num_h = 0.0_f64;
        let mut den_h = 0.0_f64;
        let mut num_u = 0.0_f64;
        let mut den_u = 0.0_f64;
        let w_s = &scratch.w[..n];
        let inv_c2 = &scratch.inv_censoring_sq[..sv.size];
        let lower_s = &scratch.lower[..ne];
        let later_s = &scratch.later_key[..sv.conc_n_keys];
        for j in 0..ne {
            let ei = sv.conc_events[j] as usize;
            let we = w_s[ei];
            let lat = later_s[sv.conc_event_key.get_usize(j)];
            let lo_j = lower_s[j];
            num_h += we * lo_j;
            den_h += we * lat;
            let v = we * inv_c2[sv.day[ei] as usize];
            num_u += v * lo_j;
            den_u += v * lat;
        }
        if not_gt(den_h, 0.0) {
            c_why = 16;
        } else {
            out_values[0] = num_h / den_h;
            out_values[1] = num_u / den_u;
        }
    }
    if c_why != 0 {
        out_codes[0] = c_why;
        out_codes[1] = c_why;
    }

    // Integrated Brier (reads L1-cached `inv_censoring[event_day]` directly — no `inverse[N]`!).
    let n_ev = sv.event_idx.len();
    if sv.grid.is_empty() {
        out_codes[2] = 17;
    } else if sv.grid.len() < 2 {
        out_codes[2] = 18;
    } else {
        let mut unfollowed = None;
        for &g in sv.grid {
            let gu = g as usize;
            if (scratch.survival[gu] > 0.0 || not_gt(scratch.censoring[gu], 0.0))
                && not_gt(scratch.at_risk[gu], 0.0)
            {
                unfollowed = Some(g);
                break;
            }
        }
        if let Some(ug) = unfollowed {
            out_codes[2] = 19;
            missing_day = ug;
        } else {
            ensure_len(&mut scratch.u_events, n_ev);
            {
                let inv_c = &scratch.inv_censoring[..sv.size];
                let u_out = &mut scratch.u_events[..n_ev];
                if fast_u8 {
                    let wu8 = &scratch.w_u8[..n];
                    for ((&ei, &ed), dst) in sv
                        .event_idx
                        .iter()
                        .zip(sv.event_day.iter())
                        .zip(u_out.iter_mut())
                    {
                        *dst = f64::from(wu8[ei as usize]) * inv_c[ed as usize];
                    }
                } else {
                    let w_s = &scratch.w[..n];
                    for ((&ei, &ed), dst) in sv
                        .event_idx
                        .iter()
                        .zip(sv.event_day.iter())
                        .zip(u_out.iter_mut())
                    {
                        *dst = w_s[ei as usize] * inv_c[ed as usize];
                    }
                }
            }
            if let Some(cap) = ibs_defer.as_deref_mut() {
                let ng = sv.grid.len();
                cap.ibs_valid = true;
                cap.c_grid.clear();
                cap.c_grid.reserve(ng);
                for &g_day in sv.grid {
                    cap.c_grid.push(scratch.censoring[g_day as usize]);
                }
                std::mem::swap(&mut scratch.u_events, &mut cap.u_events);
            } else {
                let ng = sv.grid.len();
                scratch.scores.clear();
                scratch.scores.reserve(ng);
                let u_ev = &scratch.u_events[..n_ev];
                for gi in 0..ng {
                    let row_gc = &sv.gc_slice[gi * sv.ne_grid..(gi + 1) * sv.ne_grid];
                    let sum_c = dot_f64_simd(row_gc, u_ev);
                    let row_gctrl = &sv.gctrl_slice[gi * n..(gi + 1) * n];
                    let sum_ctrl = if fast_u8 {
                        dot_f64_u8_simd(row_gctrl, &scratch.w_u8[..n])
                    } else {
                        dot_f64_simd(row_gctrl, &scratch.w[..n])
                    };
                    let c_g = scratch.censoring[sv.grid[gi] as usize];
                    scratch.scores.push((sum_c + sum_ctrl / c_g) / total);
                }
                let mut area = 0.0_f64;
                for gi in 0..(ng - 1) {
                    area += 0.5
                        * (scratch.scores[gi + 1] + scratch.scores[gi])
                        * ((sv.grid[gi + 1] - sv.grid[gi]) as f64);
                }
                out_values[2] = area / ((sv.grid[ng - 1] - sv.grid[0]) as f64);
            }
        }
    }

    // Per-horizon metrics
    let defer_expected = ibs_defer.is_some();
    for k in 0..n_h {
        let (h_i, has_ties, extreme, start_i, start_sa, start_sb) = sv.h_scalars[k];
        let h = h_i as usize;
        let base = 3 + k * per;
        if (scratch.survival[h] > 0.0 || not_gt(scratch.censoring[h], 0.0))
            && not_gt(scratch.at_risk[h], 0.0)
        {
            for j in 0..per {
                out_codes[base + j] = 20;
            }
            if sv.smoothed {
                for j in 0..3 {
                    out_codes[smoothed_base + 3 * k + j] = 20;
                }
            }
            continue;
        }
        let hv = &sv.h_arr_views[k];
        let inv_c_h = scratch.inv_censoring[h];
        let f_km = 1.0 - scratch.survival[h];
        if let Some(cap) = ibs_defer.as_deref_mut() {
            cap.f_km[k] = f_km;
        }

        if fast_u8 {
            if let Some(pc) = precomps.get(k).and_then(|o| o.as_ref()) {
                // Fast L2/L3-resident path: zero `factor`, `weight`, `auc_signed`, `inverse`,
                // `k_weights`, or control compaction arrays.
                let wu8 = &scratch.w_u8[..n];
                let inv_c = &scratch.inv_censoring[..sv.size];
                let inv_c_p1 = &scratch.inv_c_p1[..sv.size + 1];

                // 1. Branchless packed horizon AUC (skips censored rows; L2 `w_u8` + L1 `inv_c_p1`).
                let mut cases = 0.0_f64;
                let mut below_u64 = 0_u64;
                let mut auc_num = 0.0_f64;
                let mut occupied = 0usize;
                let packed = &pc.auc_packed;
                let np = packed.len();
                if !has_ties {
                    for (i, &p) in packed.iter().enumerate() {
                        #[cfg(target_arch = "x86_64")]
                        if i + 24 < np {
                            let pf_row = (packed[i + 24] as u32) as usize;
                            if pf_row < n {
                                unsafe {
                                    std::arch::x86_64::_mm_prefetch(
                                        wu8.as_ptr().add(pf_row) as *const i8,
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                }
                            }
                        }
                        let row = (p as u32) as usize;
                        let tag = (p >> 32) as usize;
                        let wb = u32::from(wu8[row]);
                        let is_ctrl = u32::from(tag == 0);
                        let ng = wb & is_ctrl.wrapping_neg();
                        let pg = f64::from(wb) * inv_c_p1[tag];
                        occupied += usize::from(ng != 0 || pg > 0.0);
                        cases += pg;
                        auc_num += pg * (below_u64 as f64);
                        below_u64 += u64::from(ng);
                    }
                } else {
                    let mut s0 = 0usize;
                    for &end_u32 in &pc.auc_group_ends {
                        let s1 = end_u32 as usize;
                        let mut pg = 0.0_f64;
                        let mut ng_u64 = 0_u64;
                        for &p in &packed[s0..s1] {
                            let row = (p as u32) as usize;
                            let tag = (p >> 32) as usize;
                            let wb = u32::from(wu8[row]);
                            let is_ctrl = u32::from(tag == 0);
                            ng_u64 += u64::from(wb & is_ctrl.wrapping_neg());
                            pg += f64::from(wb) * inv_c_p1[tag];
                        }
                        occupied += usize::from(ng_u64 != 0 || pg > 0.0);
                        cases += pg;
                        auc_num += pg * ((below_u64 as f64) + 0.5 * (ng_u64 as f64));
                        below_u64 += ng_u64;
                        s0 = s1;
                    }
                }
                let controls = below_u64 as f64;
                let one_class = if not_gt(cases, 0.0) {
                    2_u8
                } else if not_gt(controls, 0.0) {
                    3_u8
                } else {
                    0_u8
                };
                let constant = occupied < 2;
                if one_class != 0 {
                    out_codes[base] = one_class;
                } else if constant {
                    out_codes[base] = 4;
                } else {
                    out_values[base] = auc_num / (cases * controls);
                }

                // 2. Brier + cloglog calibration fused over case_rows and control_rows.
                let n_c_rows = hv.case_rows.len();
                let n_n_rows = hv.control_rows.len();
                let brier_num = if one_class != 0 || extreme > 0 {
                    if one_class != 0 {
                        out_codes[base + 4] = 8;
                        out_codes[base + 5] = 8;
                    } else {
                        let ec = if extreme == hv.known_rows.len() { 10 } else { 9 };
                        out_codes[base + 4] = ec;
                        out_codes[base + 5] = ec;
                    }
                    let mut bc = 0.0_f64;
                    let c_day = &pc.case_day[..n_c_rows];
                    let c_r2 = &pc.case_omr2[..n_c_rows];
                    match &hv.case_rows {
                        IntSlice::I32(rows) => {
                            for ((&r_id, &d), &r2) in
                                rows[..n_c_rows].iter().zip(c_day.iter()).zip(c_r2.iter())
                            {
                                let wb = wu8[r_id as usize];
                                if wb != 0 {
                                    bc += f64::from(wb) * inv_c[d as usize] * r2;
                                }
                            }
                        }
                        IntSlice::I64(rows) => {
                            for ((&r_id, &d), &r2) in
                                rows[..n_c_rows].iter().zip(c_day.iter()).zip(c_r2.iter())
                            {
                                let wb = wu8[r_id as usize];
                                if wb != 0 {
                                    bc += f64::from(wb) * inv_c[d as usize] * r2;
                                }
                            }
                        }
                    }
                    let mut bn = 0.0_f64;
                    if inv_c_h > 0.0 {
                        let n_r2 = &pc.ctrl_r2[..n_n_rows];
                        match &hv.control_rows {
                            IntSlice::I32(rows) => {
                                for (&r_id, &r2) in rows[..n_n_rows].iter().zip(n_r2.iter()) {
                                    let wb = wu8[r_id as usize];
                                    if wb != 0 {
                                        bn += f64::from(wb) * r2;
                                    }
                                }
                            }
                            IntSlice::I64(rows) => {
                                for (&r_id, &r2) in rows[..n_n_rows].iter().zip(n_r2.iter()) {
                                    let wb = wu8[r_id as usize];
                                    if wb != 0 {
                                        bn += f64::from(wb) * r2;
                                    }
                                }
                            }
                        }
                    }
                    bc + inv_c_h * bn
                } else {
                    let use_cached_rows = hv.n_c == n_c_rows
                        && hv.n_n == n_n_rows
                        && hv.rows_ic.len() >= 3 * hv.n_c
                        && hv.rows_in.len() >= 3 * hv.n_n
                        && hv.rows_sc.len() >= 6 * hv.n_c
                        && hv.rows_sn.len() >= 6 * hv.n_n;

                    ensure_len(&mut scratch.wc_nz, n_c_rows + 1);
                    ensure_len(&mut scratch.xc_nz, n_c_rows + 1);
                    let mut c_cnt = 0usize;
                    let mut min_xp = f64::INFINITY;
                    let mut max_xp = f64::NEG_INFINITY;
                    let mut fi = [0.0_f64; 3];
                    let mut fs = [0.0_f64; 6];
                    let mut brier_cases = 0.0_f64;
                    let c_day = &pc.case_day[..n_c_rows];
                    let c_r2 = &pc.case_omr2[..n_c_rows];

                    if use_cached_rows {
                        let n_c = hv.n_c;
                        let ic0 = &hv.rows_ic[0..n_c];
                        let ic1 = &hv.rows_ic[n_c..2 * n_c];
                        let ic2 = &hv.rows_ic[2 * n_c..3 * n_c];
                        let sc0 = &hv.rows_sc[0..n_c];
                        let sc1 = &hv.rows_sc[n_c..2 * n_c];
                        let sc2 = &hv.rows_sc[2 * n_c..3 * n_c];
                        let sc3 = &hv.rows_sc[3 * n_c..4 * n_c];
                        let sc4 = &hv.rows_sc[4 * n_c..5 * n_c];
                        let sc5 = &hv.rows_sc[5 * n_c..6 * n_c];
                        let cx = &hv.case_x[..n_c];
                        let wc_out = &mut scratch.wc_nz[..=n_c];
                        let xc_out = &mut scratch.xc_nz[..=n_c];
                        macro_rules! scan_cases_u8_cached {
                            ($rows:expr) => {
                                for (j, &r_id) in $rows[..n_c].iter().enumerate() {
                                    let wb = wu8[r_id as usize];
                                    let wj = f64::from(wb) * inv_c[c_day[j] as usize];
                                    let nz = wj != 0.0;
                                    let xj = cx[j];
                                    min_xp = fast_min_f64(min_xp, if nz { xj } else { f64::INFINITY });
                                    max_xp = fast_max_f64(max_xp, if nz { xj } else { f64::NEG_INFINITY });
                                    brier_cases += wj * c_r2[j];
                                    fi[0] += ic0[j] * wj;
                                    fi[1] += ic1[j] * wj;
                                    fi[2] += ic2[j] * wj;
                                    fs[0] += sc0[j] * wj;
                                    fs[1] += sc1[j] * wj;
                                    fs[2] += sc2[j] * wj;
                                    fs[3] += sc3[j] * wj;
                                    fs[4] += sc4[j] * wj;
                                    fs[5] += sc5[j] * wj;
                                    wc_out[c_cnt] = wj;
                                    xc_out[c_cnt] = xj;
                                    c_cnt += usize::from(nz);
                                }
                            };
                        }
                        match &hv.case_rows {
                            IntSlice::I64(rows) => scan_cases_u8_cached!(rows),
                            IntSlice::I32(rows) => scan_cases_u8_cached!(rows),
                        }
                    } else {
                        let cx = &hv.case_x[..n_c_rows];
                        let wc_out = &mut scratch.wc_nz[..=n_c_rows];
                        let xc_out = &mut scratch.xc_nz[..=n_c_rows];
                        for j in 0..n_c_rows {
                            let r_id = hv.case_rows.get_usize(j);
                            let wj = f64::from(wu8[r_id]) * inv_c[c_day[j] as usize];
                            let nz = wj != 0.0;
                            let xj = cx[j];
                            min_xp = fast_min_f64(min_xp, if nz { xj } else { f64::INFINITY });
                            max_xp = fast_max_f64(max_xp, if nz { xj } else { f64::NEG_INFINITY });
                            brier_cases += wj * c_r2[j];
                            wc_out[c_cnt] = wj;
                            xc_out[c_cnt] = xj;
                            c_cnt += usize::from(nz);
                        }
                    }

                    // Gather compact 1-byte control weights (`n_n` bytes, L2-resident!) — zero f64
                    // control compaction copies, shared L3 read-only `control_x` / `rows_sn`!
                    let mut min_xn = f64::INFINITY;
                    let mut max_xn = f64::NEG_INFINITY;
                    let mut vn_i0 = 0.0_f64;
                    let mut brier_ctrl = 0.0_f64;
                    let ctrl_w_len = if inv_c_h > 0.0 {
                        if scratch.ctrl_w_u8.len() < n_n_rows {
                            scratch.ctrl_w_u8.resize(n_n_rows, 0);
                        }
                        let cw_out = &mut scratch.ctrl_w_u8[..n_n_rows];
                        match &hv.control_rows {
                            IntSlice::I32(rows) => {
                                for (&r_id, dst) in rows[..n_n_rows].iter().zip(cw_out.iter_mut()) {
                                    *dst = wu8[r_id as usize];
                                }
                            }
                            IntSlice::I64(rows) => {
                                for (&r_id, dst) in rows[..n_n_rows].iter().zip(cw_out.iter_mut()) {
                                    *dst = wu8[r_id as usize];
                                }
                            }
                        }
                        if use_cached_rows {
                            let n_n = hv.n_n;
                            let (bc_raw, i0_raw, s0_raw, s1_raw, s2_raw, mnx, mxx) =
                                scan_controls_step0_u8_simd(
                                    &scratch.ctrl_w_u8[..n_n],
                                    &hv.control_x[..n_n],
                                    &hv.rows_in[2 * n_n..3 * n_n],
                                    &hv.rows_sn[3 * n_n..4 * n_n],
                                    &pc.ctrl_r2[..n_n],
                                );
                            brier_ctrl = bc_raw * inv_c_h;
                            vn_i0 = i0_raw * inv_c_h;
                            let vn_s0 = s0_raw * inv_c_h;
                            let vn_s1 = s1_raw * inv_c_h;
                            let vn_s2 = s2_raw * inv_c_h;
                            min_xn = mnx;
                            max_xn = mxx;
                            fi[0] -= vn_i0;
                            fi[1] -= vn_i0;
                            fi[2] += vn_i0;
                            fs[0] -= vn_s0;
                            fs[1] -= vn_s0;
                            fs[2] -= vn_s1;
                            fs[3] += vn_s0;
                            fs[4] += vn_s1;
                            fs[5] += vn_s2;
                        } else {
                            let nx = &hv.control_x[..n_n_rows];
                            let nr2 = &pc.ctrl_r2[..n_n_rows];
                            let mut bc_raw = 0.0_f64;
                            for ((&wb, &xj), &r2) in scratch.ctrl_w_u8[..n_n_rows]
                                .iter()
                                .zip(nx.iter())
                                .zip(nr2.iter())
                            {
                                if wb != 0 {
                                    min_xn = fast_min_f64(min_xn, xj);
                                    max_xn = fast_max_f64(max_xn, xj);
                                    bc_raw += f64::from(wb) * r2;
                                }
                            }
                            brier_ctrl = bc_raw * inv_c_h;
                        }
                        n_n_rows
                    } else {
                        0
                    };

                    let mu_n0_slice = if use_cached_rows {
                        &hv.rows_sn[3 * hv.n_n..4 * hv.n_n]
                    } else {
                        &[]
                    };
                    let compact = CloglogCompact {
                        xc: &scratch.xc_nz[..c_cnt],
                        wc: &scratch.wc_nz[..c_cnt],
                        xn: &hv.control_x[..ctrl_w_len],
                        wn: &[],
                        wn_u8: Some(&scratch.ctrl_w_u8[..ctrl_w_len]),
                        inv_c_h,
                        mu_n0_s: mu_n0_slice,
                        vn_i0,
                        start_i,
                        start_sa,
                        start_sb,
                        min_xn,
                        max_xn,
                        use_cached_rows,
                    };

                    if !use_cached_rows {
                        let s_i = cloglog_intercept_state(&compact, start_i);
                        fi = [s_i.0, s_i.1, s_i.2];
                        let s_s = cloglog_slope_state(&compact, start_sa, start_sb);
                        fs = [s_s.0, s_s.1, s_s.2, s_s.3, s_s.4, s_s.5];
                    }

                    match fit_cloglog_intercept(&compact, start_i, (fi[0], fi[1], fi[2])) {
                        Some(a) => out_values[base + 4] = a,
                        None => out_codes[base + 4] = 11,
                    }
                    if constant {
                        out_codes[base + 5] = 5;
                    } else if max_xn <= min_xp || max_xp <= min_xn {
                        out_codes[base + 5] = 12;
                    } else {
                        match fit_cloglog_slope(
                            &compact,
                            (start_sa, start_sb),
                            (fs[0], fs[1], fs[2], fs[3], fs[4], fs[5]),
                        ) {
                            Some(b) => out_values[base + 5] = b,
                            None => out_codes[base + 5] = 13,
                        }
                    }
                    brier_cases + brier_ctrl
                };

                let brier = brier_num / total;
                out_values[base + 1] = brier;
                let ref_b = f_km * (1.0 - f_km);
                if ref_b > 0.0 {
                    out_values[base + 2] = 1.0 - brier / ref_b;
                } else {
                    out_codes[base + 2] = 7;
                }
                if !defer_expected {
                    let expected = dot_f64_u8_simd(&hv.risk[..n], &scratch.w_u8[..n]);
                    out_values[base + 3] = f_km - expected / total;
                    if expected > 0.0 {
                        out_values[base + 6] = f_km * total / expected;
                    } else {
                        out_codes[base + 6] = 6;
                    }
                }

                // 3. Smoothed calibration via direct L1-indexed `smooth_day_tag` (zero `k_weights`).
                if sv.smoothed {
                    if let Some(svs) = &sv.smooth_views {
                        let curve_target: &mut [f64] = match out_curves.as_deref_mut() {
                            Some(slice) => &mut slice[k * n_grid..(k + 1) * n_grid],
                            None => {
                                ensure_len(&mut scratch.dummy_curve, n_grid);
                                &mut scratch.dummy_curve[..n_grid]
                            }
                        };
                        let (sm_m, sm_st) = smoothed_calibration_inner(
                            Some(counts),
                            None,
                            Some((&pc.smooth_day_tag, &scratch.inv_censoring[..sv.size])),
                            &svs[k],
                            curve_grid,
                            &mut scratch.smooth,
                            curve_target,
                        );
                        let sb = smoothed_base + 3 * k;
                        for j in 0..3 {
                            out_values[sb + j] = sm_m[j];
                            if sm_st != 0 {
                                out_codes[sb + j] = sm_st;
                            }
                        }
                    }
                }
                continue;
            }
        }

        // General fallback path (single-call `survival_metrics_weighted`, `u16`/`u32`/`f64`, or
        // non-precomp cases): lazily materialize `w` and `inverse` if needed.
        if !w_f64_ready {
            ensure_len(&mut scratch.w, n);
            for (dst, &b) in scratch.w[..n].iter_mut().zip(scratch.w_u8[..n].iter()) {
                *dst = f64::from(b);
            }
            w_f64_ready = true;
        }
        if !inverse_ready {
            ensure_len(&mut scratch.inverse, n);
            let inv_c = &scratch.inv_censoring[..sv.size];
            for (&d, dst) in sv.day[..n].iter().zip(scratch.inverse[..n].iter_mut()) {
                *dst = inv_c[d as usize];
            }
            inverse_ready = true;
        }
        if sv.smoothed {
            ensure_len(&mut scratch.factor, n);
        }
        ensure_len(&mut scratch.weight, n);
        ensure_len(&mut scratch.auc_signed, n);

        let (brier_num, expected) = if sv.smoothed {
            horizon_brier_expected_simd::<true>(
                &hv.case[..n],
                &hv.control[..n],
                &scratch.inverse[..n],
                &scratch.w[..n],
                &hv.risk[..n],
                inv_c_h,
                &mut scratch.factor[..n],
                &mut scratch.weight[..n],
                &mut scratch.auc_signed[..n],
            )
        } else {
            horizon_brier_expected_simd::<false>(
                &hv.case[..n],
                &hv.control[..n],
                &scratch.inverse[..n],
                &scratch.w[..n],
                &hv.risk[..n],
                inv_c_h,
                &mut [],
                &mut scratch.weight[..n],
                &mut scratch.auc_signed[..n],
            )
        };

        let g_len = if has_ties { hv.starts.len() } else { n };
        let mut cases = 0.0_f64;
        let mut controls = 0.0_f64;
        let mut occupied = 0usize;
        let mut below = 0.0_f64;
        let mut auc_num = 0.0_f64;
        let auc_s = &scratch.auc_signed[..n];
        if !has_ties {
            match &hv.order {
                IntSlice::I64(ord) => {
                    for &r_id in &ord[..n] {
                        let v = auc_s[r_id as usize];
                        let pg = v.max(0.0);
                        let ng = (-v).max(0.0);
                        occupied += usize::from(v != 0.0);
                        cases += pg;
                        controls += ng;
                        auc_num += pg * below;
                        below += ng;
                    }
                }
                IntSlice::I32(ord) => {
                    let ord_s = &ord[..n];
                    for (i, &r_id) in ord_s.iter().enumerate() {
                        #[cfg(target_arch = "x86_64")]
                        if i + 24 < n {
                            let pf_idx = ord_s[i + 24] as usize;
                            if pf_idx < n {
                                unsafe {
                                    std::arch::x86_64::_mm_prefetch(
                                        auc_s.as_ptr().add(pf_idx) as *const i8,
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                }
                            }
                        }
                        let v = auc_s[r_id as usize];
                        let pg = v.max(0.0);
                        let ng = (-v).max(0.0);
                        occupied += usize::from(v != 0.0);
                        cases += pg;
                        controls += ng;
                        auc_num += pg * below;
                        below += ng;
                    }
                }
            }
        } else {
            match &hv.order {
                IntSlice::I64(ord) => {
                    for g in 0..g_len {
                        let s0 = hv.starts.get_usize(g);
                        let s1 = if g + 1 < g_len {
                            hv.starts.get_usize(g + 1)
                        } else {
                            n
                        };
                        let mut pg = 0.0_f64;
                        let mut ng = 0.0_f64;
                        for &r_id in &ord[s0..s1] {
                            let v = auc_s[r_id as usize];
                            pg += v.max(0.0);
                            ng += (-v).max(0.0);
                        }
                        occupied += usize::from(pg + ng > 0.0);
                        cases += pg;
                        controls += ng;
                        auc_num += pg * (below + 0.5 * ng);
                        below += ng;
                    }
                }
                IntSlice::I32(ord) => {
                    for g in 0..g_len {
                        let s0 = hv.starts.get_usize(g);
                        let s1 = if g + 1 < g_len {
                            hv.starts.get_usize(g + 1)
                        } else {
                            n
                        };
                        let mut pg = 0.0_f64;
                        let mut ng = 0.0_f64;
                        for &r_id in &ord[s0..s1] {
                            let v = auc_s[r_id as usize];
                            pg += v.max(0.0);
                            ng += (-v).max(0.0);
                        }
                        occupied += usize::from(pg + ng > 0.0);
                        cases += pg;
                        controls += ng;
                        auc_num += pg * (below + 0.5 * ng);
                        below += ng;
                    }
                }
            }
        }
        let one_class = if not_gt(cases, 0.0) {
            2_u8
        } else if not_gt(controls, 0.0) {
            3_u8
        } else {
            0_u8
        };
        let constant = occupied < 2;
        if one_class != 0 {
            out_codes[base] = one_class;
        } else if constant {
            out_codes[base] = 4;
        } else {
            out_values[base] = auc_num / (cases * controls);
        }
        let brier = brier_num / total;
        out_values[base + 1] = brier;
        let ref_b = f_km * (1.0 - f_km);
        if ref_b > 0.0 {
            out_values[base + 2] = 1.0 - brier / ref_b;
        } else {
            out_codes[base + 2] = 7;
        }
        out_values[base + 3] = f_km - expected / total;
        if expected > 0.0 {
            out_values[base + 6] = f_km * total / expected;
        } else {
            out_codes[base + 6] = 6;
        }

        if one_class != 0 {
            out_codes[base + 4] = 8;
            out_codes[base + 5] = 8;
        } else if extreme > 0 {
            let ec = if extreme == hv.known_rows.len() {
                10
            } else {
                9
            };
            out_codes[base + 4] = ec;
            out_codes[base + 5] = ec;
        } else {
            let n_c_rows = hv.case_rows.len();
            let n_n_rows = hv.control_rows.len();
            let use_cached_rows = hv.n_c == n_c_rows
                && hv.n_n == n_n_rows
                && hv.rows_ic.len() >= 3 * hv.n_c
                && hv.rows_in.len() >= 3 * hv.n_n
                && hv.rows_sc.len() >= 6 * hv.n_c
                && hv.rows_sn.len() >= 6 * hv.n_n;

            ensure_len(&mut scratch.wc_nz, n_c_rows + 1);
            ensure_len(&mut scratch.xc_nz, n_c_rows + 1);
            let mut c_cnt = 0usize;
            let mut min_xp = f64::INFINITY;
            let mut max_xp = f64::NEG_INFINITY;
            let mut fi = [0.0_f64; 3];
            let mut fs = [0.0_f64; 6];

            if use_cached_rows {
                let n_c = hv.n_c;
                let ic0 = &hv.rows_ic[0..n_c];
                let ic1 = &hv.rows_ic[n_c..2 * n_c];
                let ic2 = &hv.rows_ic[2 * n_c..3 * n_c];
                let sc0 = &hv.rows_sc[0..n_c];
                let sc1 = &hv.rows_sc[n_c..2 * n_c];
                let sc2 = &hv.rows_sc[2 * n_c..3 * n_c];
                let sc3 = &hv.rows_sc[3 * n_c..4 * n_c];
                let sc4 = &hv.rows_sc[4 * n_c..5 * n_c];
                let sc5 = &hv.rows_sc[5 * n_c..6 * n_c];
                let cx = &hv.case_x[..n_c];
                let wc_out = &mut scratch.wc_nz[..=n_c];
                let xc_out = &mut scratch.xc_nz[..=n_c];
                let wt_s = &scratch.weight[..n];
                macro_rules! scan_cases_cached {
                    ($rows:expr) => {
                        for (j, &r_id) in $rows[..n_c].iter().enumerate() {
                            let wj = wt_s[r_id as usize];
                            let nz = wj != 0.0;
                            let xj = cx[j];
                            min_xp = fast_min_f64(min_xp, if nz { xj } else { f64::INFINITY });
                            max_xp = fast_max_f64(max_xp, if nz { xj } else { f64::NEG_INFINITY });
                            fi[0] += ic0[j] * wj;
                            fi[1] += ic1[j] * wj;
                            fi[2] += ic2[j] * wj;
                            fs[0] += sc0[j] * wj;
                            fs[1] += sc1[j] * wj;
                            fs[2] += sc2[j] * wj;
                            fs[3] += sc3[j] * wj;
                            fs[4] += sc4[j] * wj;
                            fs[5] += sc5[j] * wj;
                            wc_out[c_cnt] = wj;
                            xc_out[c_cnt] = xj;
                            c_cnt += usize::from(nz);
                        }
                    };
                }
                match &hv.case_rows {
                    IntSlice::I64(rows) => scan_cases_cached!(rows),
                    IntSlice::I32(rows) => scan_cases_cached!(rows),
                }
            } else {
                let cx = &hv.case_x[..n_c_rows];
                let wc_out = &mut scratch.wc_nz[..=n_c_rows];
                let xc_out = &mut scratch.xc_nz[..=n_c_rows];
                let wt_s = &scratch.weight[..n];
                for j in 0..n_c_rows {
                    let wj = wt_s[hv.case_rows.get_usize(j)];
                    let nz = wj != 0.0;
                    let xj = cx[j];
                    min_xp = fast_min_f64(min_xp, if nz { xj } else { f64::INFINITY });
                    max_xp = fast_max_f64(max_xp, if nz { xj } else { f64::NEG_INFINITY });
                    wc_out[c_cnt] = wj;
                    xc_out[c_cnt] = xj;
                    c_cnt += usize::from(nz);
                }
            }

            ensure_len(&mut scratch.wn_nz, n_n_rows + 1);
            ensure_len(&mut scratch.xn_nz, n_n_rows + 1);
            ensure_len(&mut scratch.mu_n0_nz, n_n_rows + 1);
            let mut n_cnt = 0usize;
            let mut min_xn = f64::INFINITY;
            let mut max_xn = f64::NEG_INFINITY;
            let mut vn_i0 = 0.0_f64;

            if use_cached_rows {
                let n_n = hv.n_n;
                let r_in2 = &hv.rows_in[2 * n_n..3 * n_n];
                let r_sn3 = &hv.rows_sn[3 * n_n..4 * n_n];
                let nx = &hv.control_x[..n_n];
                let wn_out = &mut scratch.wn_nz[..=n_n];
                let xn_out = &mut scratch.xn_nz[..=n_n];
                let mu_out = &mut scratch.mu_n0_nz[..=n_n];
                let wt_s = &scratch.weight[..n];
                let mut vn_s0 = 0.0_f64;
                let mut vn_s1 = 0.0_f64;
                let mut vn_s2 = 0.0_f64;
                macro_rules! scan_controls_cached {
                    ($rows:expr) => {
                        for (j, &r_id) in $rows[..n_n].iter().enumerate() {
                            let wj = wt_s[r_id as usize];
                            let nz = wj != 0.0;
                            let xj = nx[j];
                            let mu_s0 = r_sn3[j];
                            min_xn = fast_min_f64(min_xn, if nz { xj } else { f64::INFINITY });
                            max_xn = fast_max_f64(max_xn, if nz { xj } else { f64::NEG_INFINITY });
                            vn_i0 += wj * r_in2[j];
                            let wm = wj * mu_s0;
                            let wmx = wm * xj;
                            vn_s0 += wm;
                            vn_s1 += wmx;
                            vn_s2 += wmx * xj;
                            wn_out[n_cnt] = wj;
                            xn_out[n_cnt] = xj;
                            mu_out[n_cnt] = mu_s0;
                            n_cnt += usize::from(nz);
                        }
                    };
                }
                match &hv.control_rows {
                    IntSlice::I64(rows) => scan_controls_cached!(rows),
                    IntSlice::I32(rows) => scan_controls_cached!(rows),
                }
                fi[0] -= vn_i0;
                fi[1] -= vn_i0;
                fi[2] += vn_i0;
                fs[0] -= vn_s0;
                fs[1] -= vn_s0;
                fs[2] -= vn_s1;
                fs[3] += vn_s0;
                fs[4] += vn_s1;
                fs[5] += vn_s2;
            } else {
                let nx = &hv.control_x[..n_n_rows];
                let wn_out = &mut scratch.wn_nz[..=n_n_rows];
                let xn_out = &mut scratch.xn_nz[..=n_n_rows];
                let wt_s = &scratch.weight[..n];
                for j in 0..n_n_rows {
                    let wj = wt_s[hv.control_rows.get_usize(j)];
                    let nz = wj != 0.0;
                    let xj = nx[j];
                    min_xn = fast_min_f64(min_xn, if nz { xj } else { f64::INFINITY });
                    max_xn = fast_max_f64(max_xn, if nz { xj } else { f64::NEG_INFINITY });
                    wn_out[n_cnt] = wj;
                    xn_out[n_cnt] = xj;
                    n_cnt += usize::from(nz);
                }
            }

            let compact = CloglogCompact {
                xc: &scratch.xc_nz[..c_cnt],
                wc: &scratch.wc_nz[..c_cnt],
                xn: &scratch.xn_nz[..n_cnt],
                wn: &scratch.wn_nz[..n_cnt],
                wn_u8: None,
                inv_c_h: 1.0,
                mu_n0_s: &scratch.mu_n0_nz[..n_cnt],
                vn_i0,
                start_i,
                start_sa,
                start_sb,
                min_xn,
                max_xn,
                use_cached_rows,
            };

            if !use_cached_rows {
                let s_i = cloglog_intercept_state(&compact, start_i);
                fi = [s_i.0, s_i.1, s_i.2];
                let s_s = cloglog_slope_state(&compact, start_sa, start_sb);
                fs = [s_s.0, s_s.1, s_s.2, s_s.3, s_s.4, s_s.5];
            }

            match fit_cloglog_intercept(&compact, start_i, (fi[0], fi[1], fi[2])) {
                Some(a) => out_values[base + 4] = a,
                None => out_codes[base + 4] = 11,
            }
            if constant {
                out_codes[base + 5] = 5;
            } else if max_xn <= min_xp || max_xp <= min_xn {
                out_codes[base + 5] = 12;
            } else {
                match fit_cloglog_slope(
                    &compact,
                    (start_sa, start_sb),
                    (fs[0], fs[1], fs[2], fs[3], fs[4], fs[5]),
                ) {
                    Some(b) => out_values[base + 5] = b,
                    None => out_codes[base + 5] = 13,
                }
            }
        }

        if sv.smoothed {
            if let Some(svs) = &sv.smooth_views {
                let kn = hv.known_rows.len();
                ensure_len(&mut scratch.k_weights, kn);
                {
                    let fac_s = &scratch.factor[..n];
                    let kw_out = &mut scratch.k_weights[..kn];
                    match &hv.known_rows {
                        IntSlice::I64(rows) => {
                            for (&r_id, dst) in rows[..kn].iter().zip(kw_out.iter_mut()) {
                                *dst = fac_s[r_id as usize];
                            }
                        }
                        IntSlice::I32(rows) => {
                            for (&r_id, dst) in rows[..kn].iter().zip(kw_out.iter_mut()) {
                                *dst = fac_s[r_id as usize];
                            }
                        }
                    }
                }
                let curve_target: &mut [f64] = match out_curves.as_deref_mut() {
                    Some(slice) => &mut slice[k * n_grid..(k + 1) * n_grid],
                    None => {
                        ensure_len(&mut scratch.dummy_curve, n_grid);
                        &mut scratch.dummy_curve[..n_grid]
                    }
                };
                let (sm_m, sm_st) = smoothed_calibration_core(
                    counts,
                    Some(&scratch.k_weights[..kn]),
                    &svs[k],
                    curve_grid,
                    &mut scratch.smooth,
                    curve_target,
                );
                let sb = smoothed_base + 3 * k;
                for j in 0..3 {
                    out_values[sb + j] = sm_m[j];
                    if sm_st != 0 {
                        out_codes[sb + j] = sm_st;
                    }
                }
            }
        }
    }

    // Zero-copy swap of row weights into `IbsCapture` for tiled IBS & tiled horizon `expected`.
    if let Some(cap) = ibs_defer {
        cap.has_w = true;
        cap.is_u8 = fast_u8;
        cap.total = total;
        if fast_u8 {
            std::mem::swap(&mut scratch.w_u8, &mut cap.w_u8);
        } else {
            std::mem::swap(&mut scratch.w, &mut cap.w_f64);
        }
    }

    missing_day
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn survival_metrics_weighted<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray1<'_, f64>,
    person: Bound<'_, PyAny>,
    day: PyReadonlyArray1<'_, i64>,
    event: PyReadonlyArray1<'_, bool>,
    event_idx: PyReadonlyArray1<'_, i64>,
    event_day: PyReadonlyArray1<'_, i64>,
    size: usize,
    horizons: Vec<i64>,
    last_risk: PyReadonlyArray1<'_, f64>,
    conc_key: Bound<'_, PyAny>,
    conc_events: PyReadonlyArray1<'_, i64>,
    conc_event_key: Bound<'_, PyAny>,
    conc_n_keys: usize,
    conc_levels: Vec<ConcLevelTuple<'_>>,
    max_later: usize,
    grid: Vec<i64>,
    grid_case: PyReadonlyArray2<'_, f64>,
    grid_control: PyReadonlyArray2<'_, f64>,
    h_scalars: Vec<(i64, bool, usize, f64, f64, f64)>,
    h_arrays: Vec<HorizonArraysTuple<'_>>,
    h_smooth: Option<Vec<SmoothTuple<'_>>>,
    smoothed: bool,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    i64,
    Bound<'py, PyArray2<f64>>,
)> {
    let _ = detect_simd_tier();
    let counts_s = cow_slice(&counts);
    let curve_grid_s = cow_slice(&curve_grid);
    let n_grid = curve_grid_s.len();
    let holder = extract_survival_holder(
        &person,
        day,
        event,
        event_idx,
        event_day,
        size,
        horizons,
        last_risk,
        &conc_key,
        conc_events,
        &conc_event_key,
        conc_n_keys,
        conc_levels,
        max_later,
        grid,
        grid_case,
        grid_control,
        h_scalars,
        h_arrays,
        h_smooth,
        smoothed,
        n_grid,
    )?;
    let sv = holder.view();
    let n_h = sv.horizons.len();
    let n_metrics = holder.n_metrics();

    let (values, codes, missing_day, curves) = py.detach(|| {
        let mut scratch = SurvivalScratch::default();
        let mut values = vec![f64::NAN; n_metrics];
        let mut codes = vec![0_u8; n_metrics];
        let mut curves = vec![f64::NAN; n_h * n_grid];
        let missing_day = survival_metrics_core(
            &counts_s,
            &sv,
            &[],
            &curve_grid_s,
            &mut scratch,
            &mut values,
            &mut codes,
            Some(&mut curves),
            None,
        );
        (values, codes, missing_day, curves)
    });

    let arr_curves = Array2::from_shape_vec((n_h, n_grid), curves)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        PyArray1::from_vec(py, values),
        PyArray1::from_vec(py, codes),
        missing_day,
        PyArray2::from_owned_array(py, arr_curves),
    ))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn survival_bootstrap_batch<'py>(
    py: Python<'py>,
    counts_batch: Bound<'_, PyAny>,
    groups: Vec<Bound<'_, PyTuple>>,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<SurvivalBatchOut<'py>> {
    let _ = detect_simd_tier();
    let counts_mat = CountsMat::extract(&counts_batch)?;
    let (batch_b, n_persons) = counts_mat.shape();
    let grid_s = cow_slice(&curve_grid);
    let n_grid = grid_s.len();

    let mut holders = Vec::with_capacity(groups.len());
    for tup in &groups {
        let h = extract_survival_holder_tuple(tup, n_grid)?;
        if h.day.shape()[0] != 0 && n_persons == 0 {
            return Err(PyValueError::new_err("counts_batch has zero persons"));
        }
        holders.push(h);
    }

    let views: Vec<SurvivalView<'_>> = holders.iter().map(SurvivalHolder::view).collect();
    let metric_counts: Vec<usize> = holders.iter().map(SurvivalHolder::n_metrics).collect();
    let n_h = views.first().map_or(0, |v| v.horizons.len());
    let counts_view = counts_mat.view();

    let (group_flats, flat_curves) = py.detach(|| {
        let mut group_flats: Vec<Vec<f64>> = metric_counts
            .iter()
            .map(|&nm| vec![f64::NAN; batch_b * nm])
            .collect();
        let mut flat_curves = vec![f64::NAN; batch_b * n_h * n_grid];
        let mut scratch = SurvivalScratch::default();
        let mut val_buf = Vec::new();
        let mut code_buf = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn run_typed<C: CountVal>(
            counts_slice: &[C],
            batch_b: usize,
            n_persons: usize,
            views: &[SurvivalView<'_>],
            metric_counts: &[usize],
            grid: &[f64],
            n_h: usize,
            scratch: &mut SurvivalScratch,
            val_buf: &mut Vec<f64>,
            code_buf: &mut Vec<u8>,
            group_flats: &mut [Vec<f64>],
            flat_curves: &mut [f64],
        ) {
            let n_grid = grid.len();
            let curve_stride = n_h * n_grid;
            for (g, sv) in views.iter().enumerate() {
                let nm = metric_counts[g];
                val_buf.resize(nm, f64::NAN);
                code_buf.resize(nm, 0);
                for b in 0..batch_b {
                    let row = &counts_slice[b * n_persons..(b + 1) * n_persons];
                    let curve_opt = if g == 0 && curve_stride > 0 {
                        Some(&mut flat_curves[b * curve_stride..(b + 1) * curve_stride])
                    } else {
                        None
                    };
                    survival_metrics_core(
                        row, sv, &[], grid, scratch, val_buf, code_buf, curve_opt, None,
                    );
                    group_flats[g][b * nm..(b + 1) * nm].copy_from_slice(val_buf);
                }
            }
        }

        match &counts_view {
            CountsView::U8(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &views,
                &metric_counts,
                &grid_s,
                n_h,
                &mut scratch,
                &mut val_buf,
                &mut code_buf,
                &mut group_flats,
                &mut flat_curves,
            ),
            CountsView::U16(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &views,
                &metric_counts,
                &grid_s,
                n_h,
                &mut scratch,
                &mut val_buf,
                &mut code_buf,
                &mut group_flats,
                &mut flat_curves,
            ),
            CountsView::U32(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &views,
                &metric_counts,
                &grid_s,
                n_h,
                &mut scratch,
                &mut val_buf,
                &mut code_buf,
                &mut group_flats,
                &mut flat_curves,
            ),
            CountsView::F64(s) => run_typed(
                s,
                batch_b,
                n_persons,
                &views,
                &metric_counts,
                &grid_s,
                n_h,
                &mut scratch,
                &mut val_buf,
                &mut code_buf,
                &mut group_flats,
                &mut flat_curves,
            ),
        }

        (group_flats, flat_curves)
    });

    let mut out_groups = Vec::with_capacity(group_flats.len());
    for (flat, &nm) in group_flats.into_iter().zip(metric_counts.iter()) {
        let arr = Array2::from_shape_vec((batch_b, nm), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        out_groups.push(PyArray2::from_owned_array(py, arr));
    }
    let arr_curves = Array3::from_shape_vec((batch_b, n_h, n_grid), flat_curves)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((out_groups, PyArray3::from_owned_array(py, arr_curves)))
}

/// Finalize deferred Integrated Brier scores AND per-horizon `expected = dot(risk, w)` across up
/// to 8 valid replicates in one tiled pass over `grid_case`, `grid_control`, and `hv.risk`
/// (reducing read-only DRAM bandwidth by up to 8x).
fn finalize_tiled_ibs(
    sv: &SurvivalView<'_>,
    caps: &mut [IbsCapture],
    tlen: usize,
    nm: usize,
    group_tile_out: &mut [f64],
) {
    let n = sv.day.len();
    let ng = sv.grid.len();
    let n_h = sv.horizons.len();

    let mut w_idx = [0usize; 8];
    let mut nw = 0usize;
    let mut all_u8 = true;
    for (t, cap) in caps[..tlen].iter().enumerate() {
        if cap.has_w {
            w_idx[nw] = t;
            all_u8 &= cap.is_u8;
            nw += 1;
        }
    }
    if nw == 0 {
        return;
    }
    if !all_u8 {
        for &t in &w_idx[..nw] {
            let cap = &mut caps[t];
            if cap.is_u8 {
                ensure_len(&mut cap.w_f64, n);
                for (dst, &b) in cap.w_f64[..n].iter_mut().zip(cap.w_u8[..n].iter()) {
                    *dst = f64::from(b);
                }
            }
        }
    }

    // Part A: Tiled Integrated Brier Score (for replicates where IBS grid was valid).
    if ng >= 2 {
        let mut valid_idx = [0usize; 8];
        let mut nv = 0usize;
        for &t in &w_idx[..nw] {
            if caps[t].ibs_valid {
                valid_idx[nv] = t;
                nv += 1;
            }
        }
        if nv > 0 {
            let n_ev = sv.event_idx.len();
            let mut u_slices: [&[f64]; 8] = [&[]; 8];
            let mut wu8_slices: [&[u8]; 8] = [&[]; 8];
            let mut wf64_slices: [&[f64]; 8] = [&[]; 8];
            for vi in 0..nv {
                let cap = &caps[valid_idx[vi]];
                u_slices[vi] = &cap.u_events[..n_ev];
                if all_u8 {
                    wu8_slices[vi] = &cap.w_u8[..n];
                } else {
                    wf64_slices[vi] = &cap.w_f64[..n];
                }
            }

            let mut sum_c = [0.0_f64; 8];
            let mut sum_ctrl = [0.0_f64; 8];
            let mut prev_score = [0.0_f64; 8];
            let mut areas = [0.0_f64; 8];

            for gi in 0..ng {
                let row_gc = &sv.gc_slice[gi * sv.ne_grid..(gi + 1) * sv.ne_grid];
                dot_batch8_f64_f64_simd(row_gc, &u_slices[..nv], &mut sum_c[..nv]);
                let row_gctrl = &sv.gctrl_slice[gi * n..(gi + 1) * n];
                if all_u8 {
                    dot_batch8_f64_u8_simd(row_gctrl, &wu8_slices[..nv], &mut sum_ctrl[..nv]);
                } else {
                    dot_batch8_f64_f64_simd(row_gctrl, &wf64_slices[..nv], &mut sum_ctrl[..nv]);
                }
                let dx = if gi > 0 {
                    (sv.grid[gi] - sv.grid[gi - 1]) as f64
                } else {
                    0.0
                };
                for vi in 0..nv {
                    let cap = &caps[valid_idx[vi]];
                    let score = (sum_c[vi] + sum_ctrl[vi] / cap.c_grid[gi]) / cap.total;
                    if gi > 0 {
                        areas[vi] += 0.5 * (score + prev_score[vi]) * dx;
                    }
                    prev_score[vi] = score;
                }
            }
            let span = (sv.grid[ng - 1] - sv.grid[0]) as f64;
            for vi in 0..nv {
                group_tile_out[valid_idx[vi] * nm + 2] = areas[vi] / span;
            }
        }
    }

    // Part B: Tiled per-horizon `expected = dot(hv.risk, w)` across all `nw` valid replicates.
    if n_h > 0 {
        let mut wu8_slices: [&[u8]; 8] = [&[]; 8];
        let mut wf64_slices: [&[f64]; 8] = [&[]; 8];
        for wi in 0..nw {
            let cap = &caps[w_idx[wi]];
            if all_u8 {
                wu8_slices[wi] = &cap.w_u8[..n];
            } else {
                wf64_slices[wi] = &cap.w_f64[..n];
            }
        }
        let mut exp_sums = [0.0_f64; 8];
        for k in 0..n_h {
            let any_valid = (0..nw).any(|wi| caps[w_idx[wi]].f_km[k].is_finite());
            if !any_valid {
                continue;
            }
            let risk = &sv.h_arr_views[k].risk[..n];
            if all_u8 {
                dot_batch8_f64_u8_simd(risk, &wu8_slices[..nw], &mut exp_sums[..nw]);
            } else {
                dot_batch8_f64_f64_simd(risk, &wf64_slices[..nw], &mut exp_sums[..nw]);
            }
            let base = 3 + k * 7;
            for wi in 0..nw {
                let t = w_idx[wi];
                let cap = &caps[t];
                let f_km = cap.f_km[k];
                if f_km.is_finite() {
                    let expected = exp_sums[wi];
                    group_tile_out[t * nm + base + 3] = f_km - expected / cap.total;
                    if expected > 0.0 {
                        group_tile_out[t * nm + base + 6] = f_km * cap.total / expected;
                    }
                }
            }
        }
    }
}

/// Full-core parallel Rayon survival bootstrap with exact bit-for-bit NumPy `PCG64` count drawing,
/// group-outer L2/L3 cache tiling, and 8-replicate AVX2+FMA / AVX-512 Integrated Brier & expected
/// risk batching.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn survival_bootstrap_pcg64<'py>(
    py: Python<'py>,
    states_hi: PyReadonlyArray1<'_, u64>,
    states_lo: PyReadonlyArray1<'_, u64>,
    incs_hi: PyReadonlyArray1<'_, u64>,
    incs_lo: PyReadonlyArray1<'_, u64>,
    n_persons: usize,
    groups: Vec<Bound<'_, PyTuple>>,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<SurvivalBatchOut<'py>> {
    let _ = detect_simd_tier();
    let s_hi = cow_slice(&states_hi);
    let s_lo = cow_slice(&states_lo);
    let i_hi = cow_slice(&incs_hi);
    let i_lo = cow_slice(&incs_lo);
    let n_boot = s_hi.len();
    if s_lo.len() != n_boot || i_hi.len() != n_boot || i_lo.len() != n_boot {
        return Err(PyValueError::new_err("PCG64 state array lengths mismatch"));
    }
    if n_persons > u32::MAX as usize {
        return Err(PyValueError::new_err("n_persons exceeds u32::MAX"));
    }
    let grid_s = cow_slice(&curve_grid);
    let n_grid = grid_s.len();

    let mut holders = Vec::with_capacity(groups.len());
    for tup in &groups {
        let h = extract_survival_holder_tuple(tup, n_grid)?;
        if h.day.shape()[0] != 0 && n_persons == 0 {
            return Err(PyValueError::new_err("n_persons is zero for non-empty group"));
        }
        holders.push(h);
    }

    let views: Vec<SurvivalView<'_>> = holders.iter().map(SurvivalHolder::view).collect();
    let metric_counts: Vec<usize> = holders.iter().map(SurvivalHolder::n_metrics).collect();
    let n_h = views.first().map_or(0, |v| v.horizons.len());

    let (group_flats, flat_curves) = py.detach(|| {
        const MAX_B_TILE: usize = 8;
        let curve_stride = n_h * n_grid;
        let mut group_flats: Vec<Vec<f64>> = metric_counts
            .iter()
            .map(|&nm| vec![f64::NAN; n_boot * nm])
            .collect();
        let mut flat_curves = vec![f64::NAN; n_boot * curve_stride];
        if n_boot == 0 {
            return (group_flats, flat_curves);
        }

        // Build compact read-only per-horizon tables once (parallelized across groups when >= 2)
        // so every worker stays L2/L3-resident without allocating `f64[N]` scratch arrays.
        let group_precomps: Vec<Vec<Option<HArrPrecomp>>> = if n_boot >= 4 {
            if views.len() >= 2 {
                views.par_iter().map(build_horizon_precomps).collect()
            } else {
                views.iter().map(build_horizon_precomps).collect()
            }
        } else {
            views.iter().map(|_| Vec::new()).collect()
        };

        // Use 8-way IBS/expected tiling when threads <= 32 or B >= 2000; on 64c-96c servers at
        // B=1000, 4-way tiles double task granularity (250 tiles) and halve per-worker capture RAM.
        let b_tile = if n_boot >= 2_000 || rayon::current_num_threads() <= 32 {
            MAX_B_TILE
        } else {
            4
        };
        let n_tiles = n_boot.div_ceil(b_tile);
        let run_parallel = n_boot >= 8 && n_persons.saturating_mul(n_boot) >= 50_000;

        let run_tile = |scratch: &mut SurvivalScratch,
                        val_buf: &mut Vec<f64>,
                        code_buf: &mut Vec<u8>,
                        count_bufs: &mut [CountsBuf; MAX_B_TILE],
                        ibs_caps: &mut [IbsCapture; MAX_B_TILE],
                        tile_idx: usize| {
            let b0 = tile_idx * b_tile;
            let b1 = (b0 + b_tile).min(n_boot);
            let tlen = b1 - b0;
            for (t, buf) in count_bufs.iter_mut().enumerate().take(tlen) {
                let b = b0 + t;
                let mut rng = Pcg64::from_state_inc(s_hi[b], s_lo[b], i_hi[b], i_lo[b]);
                buf.fill_bootstrap(&mut rng, n_persons);
            }
            let mut tile_groups: Vec<Vec<f64>> = metric_counts
                .iter()
                .map(|&nm| vec![f64::NAN; tlen * nm])
                .collect();
            let mut tile_curves = vec![f64::NAN; tlen * curve_stride];

            for (g, sv) in views.iter().enumerate() {
                let nm = metric_counts[g];
                let pre = &group_precomps[g];
                val_buf.resize(nm, f64::NAN);
                code_buf.resize(nm, 0);
                let use_tile_defer = tlen >= 2 && (sv.grid.len() >= 2 || !sv.horizons.is_empty());
                for t in 0..tlen {
                    let curve_opt = if g == 0 && curve_stride > 0 {
                        Some(&mut tile_curves[t * curve_stride..(t + 1) * curve_stride])
                    } else {
                        None
                    };
                    let ibs_opt = if use_tile_defer {
                        Some(&mut ibs_caps[t])
                    } else {
                        None
                    };
                    match &count_bufs[t] {
                        CountsBuf::U8(c) => survival_metrics_core(
                            c, sv, pre, &grid_s, scratch, val_buf, code_buf, curve_opt, ibs_opt,
                        ),
                        CountsBuf::U16(c) => survival_metrics_core(
                            c, sv, pre, &grid_s, scratch, val_buf, code_buf, curve_opt, ibs_opt,
                        ),
                        CountsBuf::U32(c) => survival_metrics_core(
                            c, sv, pre, &grid_s, scratch, val_buf, code_buf, curve_opt, ibs_opt,
                        ),
                    };
                    tile_groups[g][t * nm..(t + 1) * nm].copy_from_slice(val_buf);
                }
                if use_tile_defer {
                    finalize_tiled_ibs(sv, ibs_caps, tlen, nm, &mut tile_groups[g]);
                }
            }
            (b0, tlen, tile_groups, tile_curves)
        };

        let max_n = views.iter().map(|v| v.day.len()).max().unwrap_or(0);
        let has_smooth = views.iter().any(|v| v.smoothed);
        let bytes_per_row = if has_smooth { 48 } else { 28 };
        let est_bytes = max_n
            .saturating_mul(bytes_per_row)
            .saturating_add(n_persons.saturating_mul(b_tile));
        let n_workers = if run_parallel {
            bootstrap_worker_count(n_tiles, est_bytes, 48)
        } else {
            1
        };

        let tiles: Vec<_> = if n_workers > 1 {
            let next_tile = AtomicUsize::new(0);
            let worker_batches: Vec<Vec<_>> = (0..n_workers)
                .into_par_iter()
                .map(|_| {
                    let mut sc = SurvivalScratch::default();
                    let mut vb = Vec::new();
                    let mut cb = Vec::new();
                    let mut bufs =
                        std::array::from_fn::<CountsBuf, MAX_B_TILE, _>(|_| CountsBuf::default());
                    let mut caps =
                        std::array::from_fn::<IbsCapture, MAX_B_TILE, _>(|_| IbsCapture::default());
                    let mut local_out = Vec::with_capacity(n_tiles.div_ceil(n_workers) + 1);
                    loop {
                        let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                        if tile_idx >= n_tiles {
                            break;
                        }
                        local_out.push(run_tile(
                            &mut sc, &mut vb, &mut cb, &mut bufs, &mut caps, tile_idx,
                        ));
                    }
                    local_out
                })
                .collect();
            worker_batches.into_iter().flatten().collect()
        } else {
            let mut sc = SurvivalScratch::default();
            let mut vb = Vec::new();
            let mut cb = Vec::new();
            let mut bufs =
                std::array::from_fn::<CountsBuf, MAX_B_TILE, _>(|_| CountsBuf::default());
            let mut caps =
                std::array::from_fn::<IbsCapture, MAX_B_TILE, _>(|_| IbsCapture::default());
            (0..n_tiles)
                .map(|tile_idx| {
                    run_tile(&mut sc, &mut vb, &mut cb, &mut bufs, &mut caps, tile_idx)
                })
                .collect()
        };

        for (b0, tlen, tile_groups, tile_curves) in tiles {
            for (g, tg) in tile_groups.into_iter().enumerate() {
                let nm = metric_counts[g];
                group_flats[g][b0 * nm..(b0 + tlen) * nm].copy_from_slice(&tg);
            }
            if curve_stride > 0 {
                flat_curves[b0 * curve_stride..(b0 + tlen) * curve_stride]
                    .copy_from_slice(&tile_curves);
            }
        }
        (group_flats, flat_curves)
    });

    let mut out_groups = Vec::with_capacity(group_flats.len());
    for (flat, &nm) in group_flats.into_iter().zip(metric_counts.iter()) {
        let arr = Array2::from_shape_vec((n_boot, nm), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        out_groups.push(PyArray2::from_owned_array(py, arr));
    }
    let arr_curves = Array3::from_shape_vec((n_boot, n_h, n_grid), flat_curves)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((out_groups, PyArray3::from_owned_array(py, arr_curves)))
}

// --- Fast B=0 Point-Estimate & Setup Kernels ------------------------------------------------

const POINT_TOLERANCE: f64 = 1e-10;

#[inline(always)]
fn f64_sort_key(x: f64) -> u64 {
    if x.is_nan() {
        u64::MAX
    } else if x == 0.0 {
        1_u64 << 63
    } else {
        let b = x.to_bits();
        if (b as i64) < 0 {
            !b
        } else {
            b ^ (1_u64 << 63)
        }
    }
}

/// Parallel stable `argsort` for `f64` arrays matching `np.argsort(values, kind="stable")`.
/// Returns `int32` when `n < i32::MAX`, else `int64`.
#[pyfunction]
pub(crate) fn argsort_f64_stable<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'_, f64>,
) -> PyResult<Py<PyAny>> {
    let vals = cow_slice(&values);
    let n = vals.len();
    if n < i32::MAX as usize {
        let order = py.detach(|| {
            if n <= 1 {
                return (0..n as i32).collect::<Vec<i32>>();
            }
            let mut pairs: Vec<(u64, u32)> = if n >= 65_536 {
                vals.par_iter()
                    .enumerate()
                    .map(|(i, &x)| (f64_sort_key(x), i as u32))
                    .collect()
            } else {
                vals.iter()
                    .enumerate()
                    .map(|(i, &x)| (f64_sort_key(x), i as u32))
                    .collect()
            };
            if n >= 32_768 {
                pairs.par_sort_unstable();
            } else {
                pairs.sort_unstable();
            }
            if n >= 65_536 {
                pairs.par_iter().map(|&(_, idx)| idx as i32).collect()
            } else {
                pairs.iter().map(|&(_, idx)| idx as i32).collect()
            }
        });
        Ok(PyArray1::from_vec(py, order).into_any().unbind())
    } else {
        let order = py.detach(|| {
            let mut pairs: Vec<(u64, usize)> = vals
                .par_iter()
                .enumerate()
                .map(|(i, &x)| (f64_sort_key(x), i))
                .collect();
            pairs.par_sort_unstable();
            pairs.par_iter().map(|&(_, idx)| idx as i64).collect()
        });
        Ok(PyArray1::from_vec(py, order).into_any().unbind())
    }
}

/// Parallel builder for `SurvivalKernel._grid_case` (`[ng, n_ev]`) and `_grid_control` (`[ng, n]`).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn build_survival_grid_brier<'py>(
    py: Python<'py>,
    day: PyReadonlyArray1<'_, i64>,
    event: PyReadonlyArray1<'_, bool>,
    event_idx: PyReadonlyArray1<'_, i64>,
    event_day: PyReadonlyArray1<'_, i64>,
    grid: Vec<i64>,
    grid_risks: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let day_s = cow_slice(&day);
    let ev_s = cow_slice(&event);
    let ev_idx_s = cow_slice(&event_idx);
    let ev_day_s = cow_slice(&event_day);
    let shape = grid_risks.shape();
    let n = day_s.len();
    let ng = grid.len();
    let n_ev = ev_idx_s.len();
    if shape[0] != n || shape[1] != ng {
        return Err(PyValueError::new_err(
            "grid_risks shape must match (len(day), len(grid))",
        ));
    }
    let gr_s = cow_slice2(&grid_risks);

    let (gc_flat, gctrl_flat) = py.detach(|| {
        let mut gc = vec![0.0_f64; ng * n_ev];
        let mut gctrl = vec![0.0_f64; ng * n];
        if ng == 0 || n == 0 {
            return (gc, gctrl);
        }
        let gr = gr_s.as_ref();
        let d_ref = day_s.as_ref();
        let e_ref = ev_s.as_ref();
        let ei_ref = ev_idx_s.as_ref();
        let ed_ref = ev_day_s.as_ref();

        if ng * n >= 65_536 {
            gc.par_chunks_mut(n_ev.max(1))
                .enumerate()
                .take(ng)
                .for_each(|(gi, row_gc)| {
                    if n_ev == 0 {
                        return;
                    }
                    let g = grid[gi];
                    for e in 0..n_ev {
                        if ed_ref[e] <= g {
                            let omr = 1.0 - gr[(ei_ref[e] as usize) * ng + gi];
                            row_gc[e] = omr * omr;
                        }
                    }
                });
            gctrl
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(gi, row_gctrl)| {
                    let g = grid[gi];
                    for i in 0..n {
                        let d = d_ref[i];
                        if d >= g && (!e_ref[i] || d > g) {
                            let r = gr[i * ng + gi];
                            row_gctrl[i] = r * r;
                        }
                    }
                });
        } else {
            for gi in 0..ng {
                let g = grid[gi];
                let row_gc = &mut gc[gi * n_ev..(gi + 1) * n_ev];
                for e in 0..n_ev {
                    if ed_ref[e] <= g {
                        let omr = 1.0 - gr[(ei_ref[e] as usize) * ng + gi];
                        row_gc[e] = omr * omr;
                    }
                }
                let row_gctrl = &mut gctrl[gi * n..(gi + 1) * n];
                for i in 0..n {
                    let d = d_ref[i];
                    if d >= g && (!e_ref[i] || d > g) {
                        let r = gr[i * ng + gi];
                        row_gctrl[i] = r * r;
                    }
                }
            }
        }
        (gc, gctrl)
    });

    let arr_gc = Array2::from_shape_vec((ng, n_ev), gc_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arr_gctrl = Array2::from_shape_vec((ng, n), gctrl_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        PyArray2::from_owned_array(py, arr_gc).unbind(),
        PyArray2::from_owned_array(py, arr_gctrl).unbind(),
    ))
}

fn logistic_state_scalar<const SLOPE: bool>(
    n_g: &[f64],
    pos_g: &[f64],
    x_g: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = n_g.len().min(pos_g.len()).min(x_g.len());
    let mut ll = 0.0_f64;
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut h00 = 0.0_f64;
    let mut h01 = 0.0_f64;
    let mut h11 = 0.0_f64;
    for i in 0..n {
        let ni = n_g[i];
        let py = pos_g[i];
        let xi = x_g[i];
        let eta = if SLOPE { a + b * xi } else { a + xi };
        let (l1p, p) = log1pexp_and_sigmoid(eta);
        let ni_p = ni * p;
        let r = py - ni_p;
        let v = ni_p * (1.0 - p);
        ll += py * eta - ni * l1p;
        g0 += r;
        h00 += v;
        if SLOPE {
            let vx = v * xi;
            g1 += r * xi;
            h01 += vx;
            h11 += vx * xi;
        }
    }
    (ll, g0, g1, h00, h01, h11)
}

#[inline]
fn logistic_state_simd<const SLOPE: bool>(
    n_g: &[f64],
    pos_g: &[f64],
    x_g: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe { avx512::logistic_state_avx512::<SLOPE>(n_g, pos_g, x_g, a, b) },
            SimdTier::Avx2Fma => unsafe { avx2::logistic_state_avx2::<SLOPE>(n_g, pos_g, x_g, a, b) },
            SimdTier::Scalar => logistic_state_scalar::<SLOPE>(n_g, pos_g, x_g, a, b),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        logistic_state_scalar::<SLOPE>(n_g, pos_g, x_g, a, b)
    }
}

fn cloglog_controls_direct_scalar<const SLOPE: bool>(
    xn: &[f64],
    wn: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64, f64) {
    let n = xn.len().min(wn.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    for i in 0..n {
        let xi = xn[i];
        let eta = (if SLOPE { a + b * xi } else { a + xi }).clamp(-700.0, 100.0);
        let vn = wn[i] * eta.exp();
        s0 += vn;
        if SLOPE {
            let vx = vn * xi;
            s1 += vx;
            s2 += vx * xi;
        }
    }
    (s0, s1, s2)
}

#[inline]
fn cloglog_controls_direct_simd<const SLOPE: bool>(
    xn: &[f64],
    wn: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        match active_simd_tier() {
            #[cfg(has_avx512)]
            SimdTier::Avx512 => unsafe {
                avx512::cloglog_controls_direct_avx512::<SLOPE>(xn, wn, a, b)
            },
            SimdTier::Avx2Fma => unsafe {
                avx2::cloglog_controls_direct_avx2::<SLOPE>(xn, wn, a, b)
            },
            SimdTier::Scalar => cloglog_controls_direct_scalar::<SLOPE>(xn, wn, a, b),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        cloglog_controls_direct_scalar::<SLOPE>(xn, wn, a, b)
    }
}

/// Fast SIMD builder for `BinaryKernel._step0_cache` `(l1p_i, p_i, l1p_s, p_s)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn build_binary_step0_cache<'py>(
    py: Python<'py>,
    x_g: PyReadonlyArray1<'_, f64>,
    intercept: f64,
    slope_a: f64,
    slope_b: f64,
) -> PyResult<(
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
)> {
    let _ = detect_simd_tier();
    let x_s = cow_slice(&x_g);
    let n = x_s.len();
    let (l1p_i, p_i, l1p_s, p_s) = py.detach(|| {
        let mut l1p_i = vec![0.0_f64; n];
        let mut p_i = vec![0.0_f64; n];
        let mut l1p_s = vec![0.0_f64; n];
        let mut p_s = vec![0.0_f64; n];
        let fill_slice = |xs: &[f64], li: &mut [f64], pi: &mut [f64], ls: &mut [f64], ps: &mut [f64]| {
            #[cfg(target_arch = "x86_64")]
            {
                match active_simd_tier() {
                    #[cfg(has_avx512)]
                    SimdTier::Avx512 => unsafe {
                        avx512::fill_binary_step0_avx512(xs, intercept, slope_a, slope_b, li, pi, ls, ps);
                        return;
                    },
                    SimdTier::Avx2Fma => unsafe {
                        avx2::fill_binary_step0_avx2(xs, intercept, slope_a, slope_b, li, pi, ls, ps);
                        return;
                    },
                    SimdTier::Scalar => {}
                }
            }
            for i in 0..xs.len() {
                let xi = xs[i];
                let (l1, p1) = log1pexp_and_sigmoid(intercept + xi);
                let (l2, p2) = log1pexp_and_sigmoid(slope_a + slope_b * xi);
                li[i] = l1;
                pi[i] = p1;
                ls[i] = l2;
                ps[i] = p2;
            }
        };
        fill_slice(&x_s, &mut l1p_i, &mut p_i, &mut l1p_s, &mut p_s);
        (l1p_i, p_i, l1p_s, p_s)
    });
    Ok((
        PyArray1::from_vec(py, l1p_i).unbind(),
        PyArray1::from_vec(py, p_i).unbind(),
        PyArray1::from_vec(py, l1p_s).unbind(),
        PyArray1::from_vec(py, p_s).unbind(),
    ))
}

/// Fast SIMD point-estimate (`counts=None`) battery for `BinaryKernel.metrics(None)`.
/// Returns `(values[9], codes[9], fitted_intercept, fitted_slope_a, fitted_slope_b)`.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn binary_point_metrics<'py>(
    py: Python<'py>,
    risk: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    x_g: PyReadonlyArray1<'_, f64>,
    starts: Bound<'_, PyAny>,
    logloss: PyReadonlyArray1<'_, f64>,
    has_ties: bool,
    extreme: usize,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<u8>>, f64, f64, f64)> {
    let _ = detect_simd_tier();
    let risk_s = cow_slice(&risk);
    let y_s = cow_slice(&y);
    let xg_s = cow_slice(&x_g);
    let ll_s = cow_slice(&logloss);
    let starts_h = IntArray::extract(&starts, "starts")?;
    let starts_v = starts_h.view();

    let (values, codes, fit_i, fit_sa, fit_sb) = py.detach(|| {
        let mut values = [f64::NAN; 9];
        let mut codes = [0_u8; 9];
        let mut fit_i = 0.0_f64;
        let mut fit_sa = 0.0_f64;
        let mut fit_sb = 1.0_f64;

        let n = risk_s.len();
        if n == 0 {
            codes.fill(1);
            return (values, codes, fit_i, fit_sa, fit_sb);
        }

        let total = n as f64;
        let g_len = if has_ties { starts_v.len() } else { n };
        let mut n_pos = 0.0_f64;
        let mut expected = 0.0_f64;
        let mut squared = 0.0_f64;
        let mut ll_sum = 0.0_f64;
        let mut tp = 0.0_f64;
        let mut ap_sum = 0.0_f64;
        let mut above = 0.0_f64;
        let mut sum_above = 0.0_f64;
        let mut n_g_buf = Vec::new();
        let mut pos_g_buf = Vec::new();
        let mut min_x_pos = f64::INFINITY;
        let mut max_x_pos = f64::NEG_INFINITY;
        let mut min_x_neg = f64::INFINITY;
        let mut max_x_neg = f64::NEG_INFINITY;

        if !has_ties {
            n_g_buf.resize(n, 1.0_f64);
            let mut running_n = 0.0_f64;
            for g in (0..n).rev() {
                let ri = risk_s[g];
                let yi = y_s[g];
                let neg = 1.0 - yi;
                let diff = ri - yi;
                squared += diff * diff;
                ll_sum += ll_s[g];
                running_n += 1.0;
                n_pos += yi;
                expected += ri;
                if yi > 0.0 {
                    tp += yi;
                    ap_sum += yi * (tp / running_n);
                    sum_above += yi * (above + 0.5 * neg);
                    let xi = xg_s[g];
                    min_x_pos = fast_min_f64(min_x_pos, xi);
                    max_x_pos = fast_max_f64(max_x_pos, xi);
                }
                if neg > 0.0 {
                    let xi = xg_s[g];
                    min_x_neg = fast_min_f64(min_x_neg, xi);
                    max_x_neg = fast_max_f64(max_x_neg, xi);
                }
                above += neg;
            }
        } else {
            n_g_buf.resize(g_len, 0.0_f64);
            pos_g_buf.resize(g_len, 0.0_f64);
            let mut running_n = 0.0_f64;
            for g in (0..g_len).rev() {
                let s0 = starts_v.get_usize(g);
                let s1 = if g + 1 < g_len {
                    starts_v.get_usize(g + 1)
                } else {
                    n
                };
                let mut pg = 0.0_f64;
                for i in s0..s1 {
                    let ri = risk_s[i];
                    let yi = y_s[i];
                    let diff = ri - yi;
                    squared += diff * diff;
                    ll_sum += ll_s[i];
                    pg += yi;
                    expected += ri;
                }
                let ng_tot = (s1 - s0) as f64;
                let neg = ng_tot - pg;
                n_g_buf[g] = ng_tot;
                pos_g_buf[g] = pg;
                running_n += ng_tot;
                n_pos += pg;
                let xi = xg_s[g];
                if pg > 0.0 {
                    tp += pg;
                    ap_sum += pg * (tp / running_n);
                    sum_above += pg * (above + 0.5 * neg);
                    min_x_pos = fast_min_f64(min_x_pos, xi);
                    max_x_pos = fast_max_f64(max_x_pos, xi);
                }
                if neg > 0.0 {
                    min_x_neg = fast_min_f64(min_x_neg, xi);
                    max_x_neg = fast_max_f64(max_x_neg, xi);
                }
                above += neg;
            }
        }

        let n_neg = total - n_pos;
        let one_class = if not_gt(n_pos, 0.0) {
            2_u8
        } else if not_gt(n_neg, 0.0) {
            3_u8
        } else {
            0_u8
        };
        let constant = g_len < 2;

        if one_class != 0 {
            codes[0] = one_class;
        } else if constant {
            codes[0] = 4;
        } else {
            let auc_above = sum_above / (n_pos * n_neg);
            values[0] = 1.0 - auc_above;
        }
        if not_gt(n_pos, 0.0) {
            codes[1] = 2;
        } else {
            values[1] = ap_sum / n_pos;
        }
        let observed = n_pos / total;
        let brier = squared / total;
        values[2] = brier;
        values[8] = ll_sum / total;
        let ref_b = observed * (1.0 - observed);
        if ref_b > 0.0 {
            values[3] = 1.0 - brier / ref_b;
        } else {
            codes[3] = 7;
        }
        values[4] = observed - expected / total;
        if expected > 0.0 {
            values[7] = n_pos / expected;
        } else {
            codes[7] = 6;
        }

        if one_class != 0 {
            codes[5] = 8;
            codes[6] = 8;
            return (values, codes, fit_i, fit_sa, fit_sb);
        }
        if extreme > 0 {
            let ec = if extreme == n { 10 } else { 9 };
            codes[5] = ec;
            codes[6] = ec;
            return (values, codes, fit_i, fit_sa, fit_sb);
        }

        let n_g_slice: &[f64] = &n_g_buf;
        let pos_g_slice: &[f64] = if has_ties { &pos_g_buf } else { &y_s };
        let x_g_slice: &[f64] = &xg_s;

        // Intercept fit at POINT_TOLERANCE (1e-10)
        let start_i = if expected > 0.0 {
            (n_pos / expected).ln()
        } else {
            0.0
        };
        let mut a = start_i;
        let (mut ll, mut g0, _, mut h00, _, _) =
            logistic_state_simd::<false>(n_g_slice, pos_g_slice, x_g_slice, a, 1.0);
        let mut int_ok = false;
        for _ in 0..MAX_ITERATIONS {
            if not_gt(h00, 0.0) {
                break;
            }
            let mut step = g0 / h00;
            if step.abs() < POINT_TOLERANCE * (1.0 + a.abs()) {
                a += step;
                fit_i = a;
                values[5] = a;
                int_ok = true;
                break;
            }
            let mut next = None;
            for _ in 0..MAX_HALVINGS {
                let st =
                    logistic_state_simd::<false>(n_g_slice, pos_g_slice, x_g_slice, a + step, 1.0);
                if st.0 >= ll - 1e-12 * ll.abs() {
                    next = Some((st.0, st.1, st.3));
                    break;
                }
                step *= 0.5;
            }
            let Some((nll, ng0, nh00)) = next else {
                break;
            };
            a += step;
            ll = nll;
            g0 = ng0;
            h00 = nh00;
            if not_lt(a.abs(), MAX_COEFFICIENT) {
                break;
            }
        }
        if !int_ok {
            codes[5] = 11;
        }

        if constant {
            codes[6] = 5;
        } else if max_x_neg <= min_x_pos || max_x_pos <= min_x_neg {
            codes[6] = 12;
        } else {
            let mut sa = if int_ok { fit_i } else { 0.0 };
            let mut sb = 1.0_f64;
            let (mut sll, mut sg0, mut sg1, mut sh00, mut sh01, mut sh11) =
                logistic_state_simd::<true>(n_g_slice, pos_g_slice, x_g_slice, sa, sb);
            let mut slope_ok = false;
            for _ in 0..MAX_ITERATIONS {
                let det = sh00 * sh11 - sh01 * sh01;
                if not_gt(det, 1e-300) {
                    break;
                }
                let mut da = (sh11 * sg0 - sh01 * sg1) / det;
                let mut db = (sh00 * sg1 - sh01 * sg0) / det;
                if da.abs() + db.abs() < POINT_TOLERANCE * (1.0 + sa.abs() + sb.abs()) {
                    sa += da;
                    sb += db;
                    fit_sa = sa;
                    fit_sb = sb;
                    values[6] = sb;
                    slope_ok = true;
                    break;
                }
                let mut next = None;
                for _ in 0..MAX_HALVINGS {
                    let st = logistic_state_simd::<true>(
                        n_g_slice,
                        pos_g_slice,
                        x_g_slice,
                        sa + da,
                        sb + db,
                    );
                    if st.0 >= sll - 1e-12 * sll.abs() {
                        next = Some(st);
                        break;
                    }
                    da *= 0.5;
                    db *= 0.5;
                }
                let Some(st) = next else {
                    break;
                };
                sa += da;
                sb += db;
                sll = st.0;
                sg0 = st.1;
                sg1 = st.2;
                sh00 = st.3;
                sh01 = st.4;
                sh11 = st.5;
                if !(sa.abs() < MAX_COEFFICIENT && sb.abs() < MAX_COEFFICIENT) {
                    break;
                }
            }
            if !slope_ok {
                codes[6] = 13;
            }
        }

        (values, codes, fit_i, fit_sa, fit_sb)
    });

    Ok((
        PyArray1::from_vec(py, values.to_vec()).unbind(),
        PyArray1::from_vec(py, codes.to_vec()).unbind(),
        fit_i,
        fit_sa,
        fit_sb,
    ))
}

/// Fast builder for `SurvivalKernel._rows[k]` `(r_ic, r_in, r_sc, r_sn)` called lazily only when
/// bootstrap or weighted metrics are requested.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn build_cloglog_rows_native<'py>(
    py: Python<'py>,
    case_x: PyReadonlyArray1<'_, f64>,
    control_x: PyReadonlyArray1<'_, f64>,
    a_i: f64,
    a_s: f64,
    b_s: f64,
) -> PyResult<(
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
)> {
    let cx = cow_slice(&case_x);
    let nx = cow_slice(&control_x);
    let n_c = cx.len();
    let n_n = nx.len();

    let (ric, rin, rsc, rsn) = py.detach(|| {
        let mut ric = vec![0.0_f64; 3 * n_c];
        let mut rsc = vec![0.0_f64; 6 * n_c];
        let mut rin = vec![0.0_f64; 3 * n_n];
        let mut rsn = vec![0.0_f64; 6 * n_n];

        let (ic0, rest) = ric.split_at_mut(n_c);
        let (ic1, ic2) = rest.split_at_mut(n_c);
        let (sc0, rest) = rsc.split_at_mut(n_c);
        let (sc1, rest) = rest.split_at_mut(n_c);
        let (sc2, rest) = rest.split_at_mut(n_c);
        let (sc3, rest) = rest.split_at_mut(n_c);
        let (sc4, sc5) = rest.split_at_mut(n_c);
        for j in 0..n_c {
            let xj = cx[j];
            let mu_i = (a_i + xj).clamp(-700.0, 5.0).exp();
            let em1_i = mu_i.exp_m1();
            ic0[j] = em1_i.ln() - mu_i;
            ic1[j] = mu_i / em1_i;
            ic2[j] = case_info(mu_i, em1_i);

            let mu_s = (a_s + b_s * xj).clamp(-700.0, 5.0).exp();
            let em1_s = mu_s.exp_m1();
            let score = mu_s / em1_s;
            let info = case_info(mu_s, em1_s);
            let ix = info * xj;
            sc0[j] = em1_s.ln() - mu_s;
            sc1[j] = score;
            sc2[j] = score * xj;
            sc3[j] = info;
            sc4[j] = ix;
            sc5[j] = ix * xj;
        }

        let (in0, rest) = rin.split_at_mut(n_n);
        let (in1, in2) = rest.split_at_mut(n_n);
        let (sn0, rest) = rsn.split_at_mut(n_n);
        let (sn1, rest) = rest.split_at_mut(n_n);
        let (sn2, rest) = rest.split_at_mut(n_n);
        let (sn3, rest) = rest.split_at_mut(n_n);
        let (sn4, sn5) = rest.split_at_mut(n_n);
        for j in 0..n_n {
            let xj = nx[j];
            let mu_i = (a_i + xj).clamp(-700.0, 100.0).exp();
            in0[j] = -mu_i;
            in1[j] = -mu_i;
            in2[j] = mu_i;

            let mu_s = (a_s + b_s * xj).clamp(-700.0, 100.0).exp();
            let mx = mu_s * xj;
            sn0[j] = -mu_s;
            sn1[j] = -mu_s;
            sn2[j] = -mx;
            sn3[j] = mu_s;
            sn4[j] = mx;
            sn5[j] = mx * xj;
        }
        (ric, rin, rsc, rsn)
    });

    Ok((
        PyArray2::from_owned_array(
            py,
            Array2::from_shape_vec((3, n_c), ric)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
        .unbind(),
        PyArray2::from_owned_array(
            py,
            Array2::from_shape_vec((3, n_n), rin)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
        .unbind(),
        PyArray2::from_owned_array(
            py,
            Array2::from_shape_vec((6, n_c), rsc)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
        .unbind(),
        PyArray2::from_owned_array(
            py,
            Array2::from_shape_vec((6, n_n), rsn)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
        .unbind(),
    ))
}

type SurvivalPointOut<'py> = (
    Py<PyArray1<f64>>,
    Py<PyArray1<u8>>,
    i64,
    Py<PyArray2<f64>>,
    Vec<(bool, f64, f64, f64)>,
);

/// Fast SIMD point-estimate (`counts=None`) battery for `SurvivalKernel.metrics(None)`.
/// Computes all survival metrics, curves, and fitted cloglog coefficients at `POINT_TOLERANCE`
/// without allocating `_rows` caches unless bootstrap is later invoked.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn survival_point_metrics<'py>(
    py: Python<'py>,
    person: Bound<'_, PyAny>,
    day: PyReadonlyArray1<'_, i64>,
    event: PyReadonlyArray1<'_, bool>,
    event_idx: PyReadonlyArray1<'_, i64>,
    event_day: PyReadonlyArray1<'_, i64>,
    size: usize,
    horizons: Vec<i64>,
    last_risk: PyReadonlyArray1<'_, f64>,
    conc_key: Bound<'_, PyAny>,
    conc_events: PyReadonlyArray1<'_, i64>,
    conc_event_key: Bound<'_, PyAny>,
    conc_n_keys: usize,
    conc_levels: Vec<ConcLevelTuple<'_>>,
    max_later: usize,
    grid: Vec<i64>,
    grid_case: PyReadonlyArray2<'_, f64>,
    grid_control: PyReadonlyArray2<'_, f64>,
    h_scalars: Vec<(i64, bool, usize, f64, f64, f64)>,
    h_arrays: Vec<HorizonArraysTuple<'_>>,
    h_smooth: Option<Vec<SmoothTuple<'_>>>,
    smoothed: bool,
    curve_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<SurvivalPointOut<'py>> {
    let _ = detect_simd_tier();
    let curve_grid_s = cow_slice(&curve_grid);
    let n_grid = curve_grid_s.len();
    let holder = extract_survival_holder(
        &person,
        day,
        event,
        event_idx,
        event_day,
        size,
        horizons,
        last_risk,
        &conc_key,
        conc_events,
        &conc_event_key,
        conc_n_keys,
        conc_levels,
        max_later,
        grid,
        grid_case,
        grid_control,
        h_scalars,
        h_arrays,
        h_smooth,
        smoothed,
        n_grid,
    )?;
    let sv = holder.view();
    let n_h = sv.horizons.len();
    let n_metrics = holder.n_metrics();

    let (values, codes, missing_day, curves, fits) = py.detach(|| {
        let per = 7usize;
        let smoothed_base = 3 + n_h * per;
        let mut values = vec![f64::NAN; n_metrics];
        let mut codes = vec![0_u8; n_metrics];
        let mut curves = vec![f64::NAN; n_h * n_grid];
        let mut fits: Vec<(bool, f64, f64, f64)> = vec![(false, 0.0, 0.0, 1.0); n_h];
        let mut missing_day = 0_i64;
        let n = sv.day.len();
        if n == 0 {
            codes.fill(1);
            return (values, codes, missing_day, curves, fits);
        }
        let total = n as f64;

        // 1. KM & reverse-KM censoring curves (`w = 1` for every row).
        let mut ev_cnt = vec![0_u32; sv.size];
        let mut tot_cnt = vec![0_u32; sv.size];
        for &ed in sv.event_day.iter() {
            ev_cnt[ed as usize] += 1;
        }
        for &d in sv.day[..n].iter() {
            tot_cnt[d as usize] += 1;
        }
        let mut at_risk = vec![0.0_f64; sv.size];
        let mut run = 0_u64;
        for d in (0..sv.size).rev() {
            run += u64::from(tot_cnt[d]);
            at_risk[d] = run as f64;
        }
        let mut survival = vec![0.0_f64; sv.size];
        let mut censoring = vec![0.0_f64; sv.size];
        let mut inv_censoring = vec![0.0_f64; sv.size];
        let mut inv_censoring_sq = vec![0.0_f64; sv.size];
        censoring[0] = 1.0;
        let mut surv_p = 1.0_f64;
        let mut cen_p = 1.0_f64;
        for d in 0..sv.size {
            let ar = at_risk[d];
            let ev = f64::from(ev_cnt[d]);
            let haz = if ar > 0.0 { ev / ar } else { 0.0 };
            surv_p *= 1.0 - haz;
            survival[d] = surv_p;
            let c = censoring[d];
            if c > 0.0 {
                inv_censoring[d] = 1.0 / c;
                inv_censoring_sq[d] = 1.0 / (c * c);
            }
            if d + 1 < sv.size {
                let free = ar - ev;
                let chaz = if free > 0.0 {
                    (f64::from(tot_cnt[d]) - ev) / free
                } else {
                    0.0
                };
                cen_p *= 1.0 - chaz;
                censoring[d + 1] = cen_p;
            }
        }

        // 2. Concordance (w = 1 -> `cum[k] = k` directly! No per-row lookup needed!).
        let first_r = sv.last_risk[0];
        let same_last_risk = !first_r.is_nan()
            && sv.last_risk[..n]
                .iter()
                .all(|&r| r.is_nan() || r == first_r);
        let ne = sv.conc_events.len();
        let mut c_why = 0_u8;
        if same_last_risk {
            c_why = 14;
        } else if ne == 0 {
            c_why = 15;
        } else {
            // Since every row has weight 1, `cum[idx] == idx`!
            let mut lower_2x = vec![0_u64; ne];
            for lv in &sv.level_views {
                let na = lv.t_st.len();
                match (&lv.t_st, &lv.t_en, &lv.b_st, &lv.active) {
                    (
                        IntSlice::I32(t_st),
                        Some(IntSlice::I32(t_en)),
                        Some(IntSlice::I32(b_st)),
                        Some(IntSlice::I32(act)),
                    ) => {
                        for (((&ts, &te), &bs), &a) in t_st[..na]
                            .iter()
                            .zip(t_en[..na].iter())
                            .zip(b_st[..na].iter())
                            .zip(act[..na].iter())
                        {
                            lower_2x[a as usize] += ((ts - bs) + (te - bs)) as u64;
                        }
                    }
                    (
                        IntSlice::I32(t_st),
                        None,
                        Some(IntSlice::I32(b_st)),
                        Some(IntSlice::I32(act)),
                    ) => {
                        for ((&ts, &bs), &a) in t_st[..na]
                            .iter()
                            .zip(b_st[..na].iter())
                            .zip(act[..na].iter())
                        {
                            lower_2x[a as usize] += ((ts - bs) as u64) << 1;
                        }
                    }
                    (
                        IntSlice::I32(t_st),
                        Some(IntSlice::I32(t_en)),
                        None,
                        Some(IntSlice::I32(act)),
                    ) => {
                        for ((&ts, &te), &a) in t_st[..na]
                            .iter()
                            .zip(t_en[..na].iter())
                            .zip(act[..na].iter())
                        {
                            lower_2x[a as usize] += (ts + te) as u64;
                        }
                    }
                    (IntSlice::I32(t_st), None, None, Some(IntSlice::I32(act))) => {
                        for (&ts, &a) in t_st[..na].iter().zip(act[..na].iter()) {
                            lower_2x[a as usize] += (ts as u64) << 1;
                        }
                    }
                    (
                        IntSlice::I32(t_st),
                        Some(IntSlice::I32(t_en)),
                        Some(IntSlice::I32(b_st)),
                        None,
                    ) => {
                        for (((&ts, &te), &bs), dst) in t_st[..na]
                            .iter()
                            .zip(t_en[..na].iter())
                            .zip(b_st[..na].iter())
                            .zip(lower_2x[..na].iter_mut())
                        {
                            *dst += ((ts - bs) + (te - bs)) as u64;
                        }
                    }
                    (IntSlice::I32(t_st), None, Some(IntSlice::I32(b_st)), None) => {
                        for ((&ts, &bs), dst) in t_st[..na]
                            .iter()
                            .zip(b_st[..na].iter())
                            .zip(lower_2x[..na].iter_mut())
                        {
                            *dst += ((ts - bs) as u64) << 1;
                        }
                    }
                    (IntSlice::I32(t_st), Some(IntSlice::I32(t_en)), None, None) => {
                        for ((&ts, &te), dst) in t_st[..na]
                            .iter()
                            .zip(t_en[..na].iter())
                            .zip(lower_2x[..na].iter_mut())
                        {
                            *dst += (ts + te) as u64;
                        }
                    }
                    (IntSlice::I32(t_st), None, None, None) => {
                        for (&ts, dst) in t_st[..na].iter().zip(lower_2x[..na].iter_mut()) {
                            *dst += (ts as u64) << 1;
                        }
                    }
                    _ => {
                        for j in 0..na {
                            let ts = lv.t_st.get_usize(j) as u64;
                            let mut val2 = match &lv.t_en {
                                Some(t_en) => ts + (t_en.get_usize(j) as u64),
                                None => ts << 1,
                            };
                            if let Some(b_st) = &lv.b_st {
                                val2 -= (b_st.get_usize(j) as u64) << 1;
                            }
                            let dst = match &lv.active {
                                Some(act) => act.get_usize(j),
                                None => j,
                            };
                            lower_2x[dst] += val2;
                        }
                    }
                }
            }
            let mut by_key = vec![0_u64; sv.conc_n_keys];
            match &sv.conc_key {
                IntSlice::I32(keys) => {
                    for &k in &keys[..n] {
                        by_key[k as usize] += 1;
                    }
                }
                IntSlice::I64(keys) => {
                    for &k in &keys[..n] {
                        by_key[k as usize] += 1;
                    }
                }
            }
            let mut later_key = vec![0_u64; sv.conc_n_keys];
            let mut r_lat = 0_u64;
            for k in (0..sv.conc_n_keys).rev() {
                later_key[k] = r_lat;
                r_lat += by_key[k];
            }
            let mut num_h2 = 0_u64;
            let mut den_h = 0_u64;
            let mut num_u2 = 0.0_f64;
            let mut den_u = 0.0_f64;
            for j in 0..ne {
                let ei = sv.conc_events[j] as usize;
                let lat = later_key[sv.conc_event_key.get_usize(j)];
                let lo2 = lower_2x[j];
                num_h2 += lo2;
                den_h += lat;
                let v = inv_censoring_sq[sv.day[ei] as usize];
                num_u2 += v * (lo2 as f64);
                den_u += v * (lat as f64);
            }
            if den_h == 0 {
                c_why = 16;
            } else {
                values[0] = (0.5 * (num_h2 as f64)) / (den_h as f64);
                values[1] = (0.5 * num_u2) / den_u;
            }
        }
        if c_why != 0 {
            codes[0] = c_why;
            codes[1] = c_why;
        }

        // 3. Integrated Brier (w = 1)
        if sv.grid.is_empty() {
            codes[2] = 17;
        } else if sv.grid.len() < 2 {
            codes[2] = 18;
        } else {
            let mut unfollowed = None;
            for &g in sv.grid {
                let gu = g as usize;
                if (survival[gu] > 0.0 || not_gt(censoring[gu], 0.0)) && not_gt(at_risk[gu], 0.0) {
                    unfollowed = Some(g);
                    break;
                }
            }
            if let Some(ug) = unfollowed {
                codes[2] = 19;
                missing_day = ug;
            } else {
                let u_ev: Vec<f64> = sv
                    .event_day
                    .iter()
                    .map(|&ed| inv_censoring[ed as usize])
                    .collect();
                let ng = sv.grid.len();
                let mut scores = Vec::with_capacity(ng);
                for gi in 0..ng {
                    let row_gc = &sv.gc_slice[gi * sv.ne_grid..(gi + 1) * sv.ne_grid];
                    let sum_c = dot_f64_simd(row_gc, &u_ev);
                    let row_gctrl = &sv.gctrl_slice[gi * n..(gi + 1) * n];
                    let sum_ctrl: f64 = row_gctrl.iter().copied().sum();
                    let c_g = censoring[sv.grid[gi] as usize];
                    scores.push((sum_c + sum_ctrl / c_g) / total);
                }
                let mut area = 0.0_f64;
                for gi in 0..(ng - 1) {
                    area += 0.5 * (scores[gi + 1] + scores[gi]) * ((sv.grid[gi + 1] - sv.grid[gi]) as f64);
                }
                values[2] = area / ((sv.grid[ng - 1] - sv.grid[0]) as f64);
            }
        }

        // 4. Per-horizon metrics + precise point cloglog fits + LOESS smoothed calibration
        let mut smooth_scratch = SmoothScratch::default();
        let mut wc_buf = Vec::new();
        let mut wn_buf = Vec::new();
        let mut day_tags = Vec::new();

        for k in 0..n_h {
            let (h_i, has_ties, extreme, _, _, _) = sv.h_scalars[k];
            let h = h_i as usize;
            let base = 3 + k * per;
            if (survival[h] > 0.0 || not_gt(censoring[h], 0.0)) && not_gt(at_risk[h], 0.0) {
                for j in 0..per {
                    codes[base + j] = 20;
                }
                if sv.smoothed {
                    for j in 0..3 {
                        codes[smoothed_base + 3 * k + j] = 20;
                    }
                }
                continue;
            }
            let hv = &sv.h_arr_views[k];
            let inv_c_h = inv_censoring[h];
            let f_km = 1.0 - survival[h];

            // Horizon AUC directly on `hv.order` (w = 1, L1 `inv_censoring`)
            let mut cases = 0.0_f64;
            let mut below_u64 = 0_u64;
            let mut auc_num = 0.0_f64;
            let mut occupied = 0usize;
            if !has_ties {
                for i in 0..n {
                    let r = hv.order.get_usize(i);
                    let is_c = hv.case[r] != 0.0;
                    let is_n = hv.control[r] != 0.0;
                    if is_c {
                        let pg = inv_censoring[sv.day[r] as usize];
                        if pg > 0.0 {
                            occupied += 1;
                            cases += pg;
                            auc_num += pg * (below_u64 as f64);
                        }
                    } else if is_n && inv_c_h > 0.0 {
                        occupied += 1;
                        below_u64 += 1;
                    }
                }
            } else {
                let g_len = hv.starts.len();
                for g in 0..g_len {
                    let s0 = hv.starts.get_usize(g);
                    let s1 = if g + 1 < g_len {
                        hv.starts.get_usize(g + 1)
                    } else {
                        n
                    };
                    let mut pg = 0.0_f64;
                    let mut ng_u64 = 0_u64;
                    for i in s0..s1 {
                        let r = hv.order.get_usize(i);
                        if hv.case[r] != 0.0 {
                            pg += inv_censoring[sv.day[r] as usize];
                        } else if hv.control[r] != 0.0 && inv_c_h > 0.0 {
                            ng_u64 += 1;
                        }
                    }
                    if pg > 0.0 || ng_u64 > 0 {
                        occupied += 1;
                        cases += pg;
                        auc_num += pg * ((below_u64 as f64) + 0.5 * (ng_u64 as f64));
                        below_u64 += ng_u64;
                    }
                }
            }
            let controls = below_u64 as f64;
            let one_class = if not_gt(cases, 0.0) {
                2_u8
            } else if not_gt(controls, 0.0) {
                3_u8
            } else {
                0_u8
            };
            let constant = occupied < 2;
            if one_class != 0 {
                codes[base] = one_class;
            } else if constant {
                codes[base] = 4;
            } else {
                values[base] = auc_num / (cases * controls);
            }

            // Brier + expected
            let n_c = hv.case_rows.len();
            let n_n = hv.control_rows.len();
            wc_buf.clear();
            wc_buf.reserve(n_c);
            let mut brier_cases = 0.0_f64;
            for j in 0..n_c {
                let r = hv.case_rows.get_usize(j);
                let wj = inv_censoring[sv.day[r] as usize];
                wc_buf.push(wj);
                let omr = 1.0 - hv.risk[r];
                brier_cases += wj * omr * omr;
            }
            let mut brier_ctrl_raw = 0.0_f64;
            for j in 0..n_n {
                let r = hv.control_rows.get_usize(j);
                let rv = hv.risk[r];
                brier_ctrl_raw += rv * rv;
            }
            let brier = (brier_cases + inv_c_h * brier_ctrl_raw) / total;
            values[base + 1] = brier;
            let ref_b = f_km * (1.0 - f_km);
            if ref_b > 0.0 {
                values[base + 2] = 1.0 - brier / ref_b;
            } else {
                codes[base + 2] = 7;
            }
            let expected: f64 = hv.risk[..n].iter().copied().sum();
            values[base + 3] = f_km - expected / total;
            if expected > 0.0 {
                values[base + 6] = f_km * total / expected;
            } else {
                codes[base + 6] = 6;
            }

            // Cloglog intercept & slope point fits at POINT_TOLERANCE (1e-10)
            if one_class != 0 {
                codes[base + 4] = 8;
                codes[base + 5] = 8;
            } else if extreme > 0 {
                let ec = if extreme == hv.known_rows.len() {
                    10
                } else {
                    9
                };
                codes[base + 4] = ec;
                codes[base + 5] = ec;
            } else {
                let xc = &hv.case_x[..n_c];
                let xn = &hv.control_x[..n_n];
                wn_buf.clear();
                wn_buf.resize(n_n, inv_c_h);
                let wc = &wc_buf[..n_c];
                let wn = &wn_buf[..n_n];

                // Start intercept from log(cases / hazard)
                let (hc, _, _) = cloglog_controls_direct_simd::<false>(xc, wc, 0.0, 1.0);
                let (hn, _, _) = cloglog_controls_direct_simd::<false>(xn, wn, 0.0, 1.0);
                let hazard = hc + hn;
                let start_i = if hazard > 0.0 {
                    (cases / hazard).ln()
                } else {
                    0.0
                };

                let intercept_eval = |a_val: f64| -> (f64, f64, f64) {
                    let (ll_c, g_c, _, h_c, _, _) = cloglog_cases_simd::<false>(xc, wc, a_val, 1.0);
                    let (vn, _, _) = cloglog_controls_direct_simd::<false>(xn, wn, a_val, 1.0);
                    (ll_c - vn, g_c - vn, h_c + vn)
                };

                let mut a = start_i;
                let (mut ll, mut g0, mut h00) = intercept_eval(a);
                let mut fit_i = 0.0_f64;
                let mut int_ok = false;
                for _ in 0..MAX_ITERATIONS {
                    if not_gt(h00, 0.0) {
                        break;
                    }
                    let mut da = g0 / h00;
                    if da.abs() < POINT_TOLERANCE * (2.0 + a.abs()) {
                        fit_i = a + da;
                        values[base + 4] = fit_i;
                        int_ok = true;
                        break;
                    }
                    let mut next = None;
                    for _ in 0..MAX_HALVINGS {
                        let st = intercept_eval(a + da);
                        if st.0 >= ll - 1e-12 * ll.abs() {
                            next = Some(st);
                            break;
                        }
                        da *= 0.5;
                    }
                    let Some(st) = next else {
                        break;
                    };
                    a += da;
                    ll = st.0;
                    g0 = st.1;
                    h00 = st.2;
                    if not_lt(a.abs(), MAX_COEFFICIENT) {
                        break;
                    }
                }
                if !int_ok {
                    codes[base + 4] = 11;
                }

                let mut fit_sa = 0.0_f64;
                let mut fit_sb = 1.0_f64;
                if constant {
                    codes[base + 5] = 5;
                } else {
                    let mut min_xp = f64::INFINITY;
                    let mut max_xp = f64::NEG_INFINITY;
                    for (&xi, &wi) in xc.iter().zip(wc.iter()) {
                        if wi > 0.0 {
                            min_xp = fast_min_f64(min_xp, xi);
                            max_xp = fast_max_f64(max_xp, xi);
                        }
                    }
                    let mut min_xn = f64::INFINITY;
                    let mut max_xn = f64::NEG_INFINITY;
                    if inv_c_h > 0.0 {
                        for &xi in xn.iter() {
                            min_xn = fast_min_f64(min_xn, xi);
                            max_xn = fast_max_f64(max_xn, xi);
                        }
                    }
                    let a0 = if int_ok { fit_i } else { 0.0 };
                    fit_sa = a0;
                    fit_sb = 1.0;
                    if max_xn <= min_xp || max_xp <= min_xn {
                        codes[base + 5] = 12;
                    } else {
                        let slope_eval = |av: f64, bv: f64| -> (f64, f64, f64, f64, f64, f64) {
                            let (lc, g0c, g1c, h00c, h01c, h11c) =
                                cloglog_cases_simd::<true>(xc, wc, av, bv);
                            let (vn, vnx, vnx2) =
                                cloglog_controls_direct_simd::<true>(xn, wn, av, bv);
                            (lc - vn, g0c - vn, g1c - vnx, h00c + vn, h01c + vnx, h11c + vnx2)
                        };
                        let mut sa = a0;
                        let mut sb = 1.0_f64;
                        let (mut sll, mut sg0, mut sg1, mut sh00, mut sh01, mut sh11) =
                            slope_eval(sa, sb);
                        let mut slope_ok = false;
                        for _ in 0..MAX_ITERATIONS {
                            let det = sh00 * sh11 - sh01 * sh01;
                            if not_gt(det, 1e-300) {
                                break;
                            }
                            let mut da = (sh11 * sg0 - sh01 * sg1) / det;
                            let mut db = (sh00 * sg1 - sh01 * sg0) / det;
                            if da.abs() + db.abs()
                                < POINT_TOLERANCE * (1.0 + sa.abs() + sb.abs())
                            {
                                fit_sa = sa + da;
                                fit_sb = sb + db;
                                values[base + 5] = fit_sb;
                                slope_ok = true;
                                break;
                            }
                            let mut next = None;
                            for _ in 0..MAX_HALVINGS {
                                let st = slope_eval(sa + da, sb + db);
                                if st.0 >= sll - 1e-12 * sll.abs() {
                                    next = Some(st);
                                    break;
                                }
                                da *= 0.5;
                                db *= 0.5;
                            }
                            let Some(st) = next else {
                                break;
                            };
                            sa += da;
                            sb += db;
                            sll = st.0;
                            sg0 = st.1;
                            sg1 = st.2;
                            sh00 = st.3;
                            sh01 = st.4;
                            sh11 = st.5;
                            if !(sa.abs() < MAX_COEFFICIENT && sb.abs() < MAX_COEFFICIENT) {
                                break;
                            }
                        }
                        if !slope_ok {
                            codes[base + 5] = 13;
                        }
                    }
                }
                fits[k] = (true, if int_ok { fit_i } else { 0.0 }, fit_sa, fit_sb);
            }

            // Smoothed calibration via direct L1 `day_tags` (unit counts -> zero OpenBLAS wakeups!)
            if sv.smoothed {
                if let Some(svs) = &sv.smooth_views {
                    let sm = &svs[k];
                    if let Some(sm_ord) = &sm.order {
                        let m = sm.risk.len();
                        day_tags.clear();
                        day_tags.reserve(m);
                        for i in 0..m {
                            let r = hv.known_rows.get_usize(sm_ord.get_usize(i));
                            if hv.case[r] != 0.0 {
                                day_tags.push(sv.day[r] as u32);
                            } else {
                                day_tags.push(h as u32);
                            }
                        }
                        let (sm_m, sm_st) = smoothed_calibration_inner::<u8>(
                            None,
                            None,
                            Some((&day_tags, &inv_censoring)),
                            sm,
                            &curve_grid_s,
                            &mut smooth_scratch,
                            &mut curves[k * n_grid..(k + 1) * n_grid],
                        );
                        let sb = smoothed_base + 3 * k;
                        for j in 0..3 {
                            values[sb + j] = sm_m[j];
                            if sm_st != 0 {
                                codes[sb + j] = sm_st;
                            }
                        }
                    }
                }
            }
        }

        (values, codes, missing_day, curves, fits)
    });

    let arr_curves = Array2::from_shape_vec((n_h, n_grid), curves)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        PyArray1::from_vec(py, values).unbind(),
        PyArray1::from_vec(py, codes).unbind(),
        missing_day,
        PyArray2::from_owned_array(py, arr_curves).unbind(),
        fits,
    ))
}

type SurvivalDecileOut<'py> = (
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
);

/// Single-pass L1-cached decile binning + per-decile Kaplan-Meier & Greenwood variance.
/// Eliminates redundant quantiles, 10 boolean-mask copies, and 10 Python `kaplan_meier_risk` calls.
#[pyfunction]
pub(crate) fn survival_decile_calibration<'py>(
    py: Python<'py>,
    risk: PyReadonlyArray1<'_, f64>,
    day: PyReadonlyArray1<'_, i64>,
    event: PyReadonlyArray1<'_, bool>,
    horizon: i64,
    cuts: PyReadonlyArray1<'_, f64>,
) -> PyResult<SurvivalDecileOut<'py>> {
    let risk_s = cow_slice(&risk);
    let day_s = cow_slice(&day);
    let ev_s = cow_slice(&event);
    let cuts_s = cow_slice(&cuts);
    let n = risk_s.len();
    if day_s.len() != n || ev_s.len() != n {
        return Err(PyValueError::new_err("risk, day, and event must have the same length"));
    }
    let n_cuts = cuts_s.len();
    let n_bins = n_cuts + 1;
    let h = horizon.max(0) as usize;
    let stride = h + 2;

    let (n_g, out_g, cen_g, rsum_g, min_g, max_g, obs_g, var_g, known_g) = py.detach(|| {
        let mut n_g = vec![0_i64; n_bins];
        let mut out_g = vec![0_i64; n_bins];
        let mut cen_g = vec![0_i64; n_bins];
        let mut known_g = vec![0_i64; n_bins];
        let mut rsum_g = vec![0.0_f64; n_bins];
        let mut min_g = vec![f64::INFINITY; n_bins];
        let mut max_g = vec![f64::NEG_INFINITY; n_bins];
        let mut obs_g = vec![f64::NAN; n_bins];
        let mut var_g = vec![f64::NAN; n_bins];

        let mut tot_hist = vec![0_u32; n_bins * stride];
        let mut ev_hist = vec![0_u32; n_bins * stride];

        if n_cuts == 9 {
            let c0 = cuts_s[0];
            let c1 = cuts_s[1];
            let c2 = cuts_s[2];
            let c3 = cuts_s[3];
            let c4 = cuts_s[4];
            let c5 = cuts_s[5];
            let c6 = cuts_s[6];
            let c7 = cuts_s[7];
            let c8 = cuts_s[8];
            for i in 0..n {
                let r = risk_s[i];
                let g = usize::from(r > c0)
                    + usize::from(r > c1)
                    + usize::from(r > c2)
                    + usize::from(r > c3)
                    + usize::from(r > c4)
                    + usize::from(r > c5)
                    + usize::from(r > c6)
                    + usize::from(r > c7)
                    + usize::from(r > c8);
                n_g[g] += 1;
                rsum_g[g] += r;
                min_g[g] = fast_min_f64(min_g[g], r);
                max_g[g] = fast_max_f64(max_g[g], r);
                let d = day_s[i];
                let ev = ev_s[i];
                let is_case = ev && d <= horizon;
                out_g[g] += i64::from(is_case);
                cen_g[g] += i64::from(!ev && d < horizon);
                known_g[g] += i64::from(is_case || d >= horizon);
                let base = g * stride;
                if d > horizon {
                    tot_hist[base + h + 1] += 1;
                } else {
                    let du = d.max(0) as usize;
                    tot_hist[base + du] += 1;
                    if ev {
                        ev_hist[base + du] += 1;
                    }
                }
            }
        } else {
            for i in 0..n {
                let r = risk_s[i];
                let mut g = 0usize;
                while g < n_cuts && r > cuts_s[g] {
                    g += 1;
                }
                n_g[g] += 1;
                rsum_g[g] += r;
                min_g[g] = fast_min_f64(min_g[g], r);
                max_g[g] = fast_max_f64(max_g[g], r);
                let d = day_s[i];
                let ev = ev_s[i];
                let is_case = ev && d <= horizon;
                out_g[g] += i64::from(is_case);
                cen_g[g] += i64::from(!ev && d < horizon);
                known_g[g] += i64::from(is_case || d >= horizon);
                let base = g * stride;
                if d > horizon {
                    tot_hist[base + h + 1] += 1;
                } else {
                    let du = d.max(0) as usize;
                    tot_hist[base + du] += 1;
                    if ev {
                        ev_hist[base + du] += 1;
                    }
                }
            }
        }

        for g in 0..n_bins {
            if n_g[g] == 0 {
                continue;
            }
            let base = g * stride;
            let any_ge_h = tot_hist[base + h] + tot_hist[base + h + 1] > 0;
            let mut ar = tot_hist[base + h + 1] as f64;
            let mut surv = 1.0_f64;
            let mut terms = 0.0_f64;
            for d in (1..=h).rev() {
                ar += f64::from(tot_hist[base + d]);
                let ev = f64::from(ev_hist[base + d]);
                if ar > 0.0 {
                    surv *= 1.0 - ev / ar;
                    let free = ar - ev;
                    if free > 0.0 {
                        terms += ev / (ar * free);
                    }
                }
            }
            if surv <= 0.0 || any_ge_h {
                obs_g[g] = 1.0 - surv;
                var_g[g] = surv * surv * terms;
            }
        }

        (n_g, out_g, cen_g, rsum_g, min_g, max_g, obs_g, var_g, known_g)
    });

    Ok((
        PyArray1::from_vec(py, n_g).unbind(),
        PyArray1::from_vec(py, out_g).unbind(),
        PyArray1::from_vec(py, cen_g).unbind(),
        PyArray1::from_vec(py, rsum_g).unbind(),
        PyArray1::from_vec(py, min_g).unbind(),
        PyArray1::from_vec(py, max_g).unbind(),
        PyArray1::from_vec(py, obs_g).unbind(),
        PyArray1::from_vec(py, var_g).unbind(),
        PyArray1::from_vec(py, known_g).unbind(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
        let diff = (got - expected).abs();
        let bound = atol + rtol * expected.abs();
        assert!(
            diff <= bound,
            "{label}: got={got:.17e}, expected={expected:.17e}, diff={diff:.3e} > bound={bound:.3e}"
        );
    }

    #[test]
    fn cloglog_simd_kernels_match_scalar_reference() {
        let _ = detect_simd_tier();
        // Cover full [-700, 5] cloglog eta range including small-mu Taylor and high-mu clamping.
        let mut xc = Vec::new();
        let mut wc = Vec::new();
        for i in 0..259 {
            let x = match i {
                0 => -750.0,
                1 => -700.0,
                2 => -50.0,
                3 => -10.0,
                4 => -4.605_170_186, // mu ~ 0.01 boundary
                5 => 0.0,
                6 => 4.9,
                7 => 20.0,
                _ => -12.0 + 17.5 * (i as f64) / 258.0,
            };
            xc.push(x);
            wc.push(0.5 + ((i % 7) as f64) * 0.75);
        }

        for &(a, b) in &[(0.15_f64, 1.0_f64), (-0.4, 0.92), (0.8, 1.15)] {
            let r_i = cloglog_cases_scalar::<false>(&xc, &wc, a, 1.0);
            let s_i = cloglog_cases_simd::<false>(&xc, &wc, a, 1.0);
            assert_close(s_i.0, r_i.0, 1e-13, 1e-12, "intercept.ll");
            assert_close(s_i.1, r_i.1, 1e-13, 1e-12, "intercept.g0");
            assert_close(s_i.3, r_i.3, 1e-13, 1e-12, "intercept.h00");

            let r_s = cloglog_cases_scalar::<true>(&xc, &wc, a, b);
            let s_s = cloglog_cases_simd::<true>(&xc, &wc, a, b);
            assert_close(s_s.0, r_s.0, 1e-13, 1e-12, "slope.ll");
            assert_close(s_s.1, r_s.1, 1e-13, 1e-12, "slope.g0");
            assert_close(s_s.2, r_s.2, 1e-13, 1e-12, "slope.g1");
            assert_close(s_s.3, r_s.3, 1e-13, 1e-12, "slope.h00");
            assert_close(s_s.4, r_s.4, 1e-13, 1e-12, "slope.h01");
            assert_close(s_s.5, r_s.5, 1e-13, 1e-12, "slope.h11");
        }

        // Verify scan_controls_step0_u8_simd and cloglog_controls_u8_simd with zero weights.
        let n = 137usize;
        let ctrl_w: Vec<u8> = (0..n)
            .map(|i| if i % 3 == 0 { 0 } else { ((i * 5) % 9 + 1) as u8 })
            .collect();
        let nx: Vec<f64> = (0..n).map(|i| -6.0 + 7.5 * (i as f64) / (n as f64)).collect();
        let r_in2: Vec<f64> = nx.iter().map(|&x| (0.1 + x).exp()).collect();
        let r_sn3: Vec<f64> = nx.iter().map(|&x| (-0.2 + 0.95 * x).exp()).collect();
        let ctrl_r2: Vec<f64> = (0..n)
            .map(|i| {
                let r = 0.01 + 0.8 * (i as f64) / (n as f64);
                r * r
            })
            .collect();

        let ref0 = scan_controls_step0_u8_impl::<false>(&ctrl_w, &nx, &r_in2, &r_sn3, &ctrl_r2);
        let got0 = scan_controls_step0_u8_simd(&ctrl_w, &nx, &r_in2, &r_sn3, &ctrl_r2);
        assert_close(got0.0, ref0.0, 1e-13, 1e-13, "step0.brier");
        assert_close(got0.1, ref0.1, 1e-13, 1e-13, "step0.i0");
        assert_close(got0.2, ref0.2, 1e-13, 1e-13, "step0.s0");
        assert_close(got0.3, ref0.3, 1e-13, 1e-13, "step0.s1");
        assert_close(got0.4, ref0.4, 1e-13, 1e-13, "step0.s2");
        assert_eq!(got0.5, ref0.5, "step0.min_xn");
        assert_eq!(got0.6, ref0.6, "step0.max_xn");

        let ref_c = cloglog_controls_u8_impl::<false>(&nx, &ctrl_w, &r_sn3, 0.12, -0.07);
        let got_c = cloglog_controls_u8_simd(&nx, &ctrl_w, &r_sn3, 0.12, -0.07);
        assert_close(got_c.0, ref_c.0, 1e-13, 1e-13, "ctrl_u8.s0");
        assert_close(got_c.1, ref_c.1, 1e-13, 1e-13, "ctrl_u8.s1");
        assert_close(got_c.2, ref_c.2, 1e-13, 1e-13, "ctrl_u8.s2");
    }

    #[test]
    fn target9_point_simd_and_sort_key_match_reference() {
        let _ = detect_simd_tier();

        // 1. f64_sort_key order: -inf < negative < -0.0 == +0.0 < subnormal < positive < +inf < NaN
        let ordered_vals = [
            f64::NEG_INFINITY,
            -1e100,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            1e100,
            f64::INFINITY,
            f64::NAN,
        ];
        assert_eq!(f64_sort_key(-0.0), f64_sort_key(0.0));
        for w in ordered_vals.windows(2) {
            if w[0] == 0.0 && w[1] == 0.0 {
                assert_eq!(f64_sort_key(w[0]), f64_sort_key(w[1]));
            } else {
                assert!(
                    f64_sort_key(w[0]) < f64_sort_key(w[1]),
                    "order failed for {:?} < {:?}",
                    w[0],
                    w[1]
                );
            }
        }

        // 2. logistic_state_simd & cloglog_controls_direct_simd vs scalar
        let mut x_g = Vec::new();
        let mut n_g = Vec::new();
        let mut pos_g = Vec::new();
        let mut wn = Vec::new();
        for i in 0..273 {
            let x = match i {
                0 => -800.0,
                1 => -708.0,
                2 => -20.0,
                3 => -1e-4,
                4 => 0.0,
                5 => 1e-4,
                6 => 20.0,
                7 => 708.0,
                8 => 800.0,
                _ => -14.0 + 28.0 * (i as f64) / 272.0,
            };
            x_g.push(x);
            let ni = 1.0 + (i % 5) as f64;
            n_g.push(ni);
            pos_g.push(if i % 4 == 0 { ni } else { (i % 3) as f64 * 0.5 });
            wn.push(0.25 + (i % 7) as f64 * 0.5);
        }

        for &(a, b) in &[(0.15_f64, 1.0_f64), (-0.6, 0.85), (0.9, 1.25)] {
            let r_i = logistic_state_scalar::<false>(&n_g, &pos_g, &x_g, a, 1.0);
            let s_i = logistic_state_simd::<false>(&n_g, &pos_g, &x_g, a, 1.0);
            assert_close(s_i.0, r_i.0, 1e-12, 1e-11, "log_i.ll");
            assert_close(s_i.1, r_i.1, 1e-12, 1e-11, "log_i.g0");
            assert_close(s_i.3, r_i.3, 1e-12, 1e-11, "log_i.h00");

            let r_s = logistic_state_scalar::<true>(&n_g, &pos_g, &x_g, a, b);
            let s_s = logistic_state_simd::<true>(&n_g, &pos_g, &x_g, a, b);
            assert_close(s_s.0, r_s.0, 1e-12, 1e-11, "log_s.ll");
            assert_close(s_s.1, r_s.1, 1e-12, 1e-11, "log_s.g0");
            assert_close(s_s.2, r_s.2, 1e-12, 1e-11, "log_s.g1");
            assert_close(s_s.3, r_s.3, 1e-12, 1e-11, "log_s.h00");
            assert_close(s_s.4, r_s.4, 1e-12, 1e-11, "log_s.h01");
            assert_close(s_s.5, r_s.5, 1e-12, 1e-11, "log_s.h11");

            // Avoid extreme +800 for cloglog controls test since exp(100) dominates lower terms
            let x_cl: Vec<f64> = x_g.iter().map(|&v| v.clamp(-25.0, 12.0)).collect();
            let rc_i = cloglog_controls_direct_scalar::<false>(&x_cl, &wn, a, 1.0);
            let sc_i = cloglog_controls_direct_simd::<false>(&x_cl, &wn, a, 1.0);
            assert_close(sc_i.0, rc_i.0, 1e-13, 1e-12, "cl_ctrl_i.s0");

            let rc_s = cloglog_controls_direct_scalar::<true>(&x_cl, &wn, a, b);
            let sc_s = cloglog_controls_direct_simd::<true>(&x_cl, &wn, a, b);
            assert_close(sc_s.0, rc_s.0, 1e-13, 1e-12, "cl_ctrl_s.s0");
            assert_close(sc_s.1, rc_s.1, 1e-13, 1e-12, "cl_ctrl_s.s1");
            assert_close(sc_s.2, rc_s.2, 1e-13, 1e-12, "cl_ctrl_s.s2");
        }

        // 3. fill_binary_step0 matches scalar log1pexp_and_sigmoid
        let n = x_g.len();
        let mut li = vec![0.0; n];
        let mut pi = vec![0.0; n];
        let mut ls = vec![0.0; n];
        let mut ps = vec![0.0; n];
        #[cfg(target_arch = "x86_64")]
        {
            match active_simd_tier() {
                #[cfg(has_avx512)]
                SimdTier::Avx512 => unsafe {
                    avx512::fill_binary_step0_avx512(
                        &x_g, -0.3, 0.2, 0.93, &mut li, &mut pi, &mut ls, &mut ps,
                    );
                },
                SimdTier::Avx2Fma => unsafe {
                    avx2::fill_binary_step0_avx2(
                        &x_g, -0.3, 0.2, 0.93, &mut li, &mut pi, &mut ls, &mut ps,
                    );
                },
                SimdTier::Scalar => {
                    for i in 0..n {
                        let (a1, b1) = log1pexp_and_sigmoid(-0.3 + x_g[i]);
                        let (a2, b2) = log1pexp_and_sigmoid(0.2 + 0.93 * x_g[i]);
                        li[i] = a1;
                        pi[i] = b1;
                        ls[i] = a2;
                        ps[i] = b2;
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for i in 0..n {
                let (a1, b1) = log1pexp_and_sigmoid(-0.3 + x_g[i]);
                let (a2, b2) = log1pexp_and_sigmoid(0.2 + 0.93 * x_g[i]);
                li[i] = a1;
                pi[i] = b1;
                ls[i] = a2;
                ps[i] = b2;
            }
        }
        for i in 0..n {
            let (rl1, rp1) = log1pexp_and_sigmoid(-0.3 + x_g[i]);
            let (rl2, rp2) = log1pexp_and_sigmoid(0.2 + 0.93 * x_g[i]);
            assert_close(li[i], rl1, 1e-13, 1e-13, "step0.li");
            assert_close(pi[i], rp1, 1e-13, 1e-13, "step0.pi");
            assert_close(ls[i], rl2, 1e-13, 1e-13, "step0.ls");
            assert_close(ps[i], rp2, 1e-13, 1e-13, "step0.ps");
        }
    }

    #[test]
    fn packed_binary_simd_and_tiled_match_reference() {
        let _ = detect_simd_tier();
        // Test non-multiple-of-8 length > BINARY_BLOCK to exercise multi-block L2 tiling + tails
        let n = 4_115usize;
        let mut risk = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x_g = Vec::with_capacity(n);
        let mut p_i_g = Vec::with_capacity(n);
        let mut l1p_i_g = Vec::with_capacity(n);
        let mut p_s_g = Vec::with_capacity(n);
        let mut l1p_s_g = Vec::with_capacity(n);
        let mut logloss = Vec::with_capacity(n);
        let person: Vec<i32> = (0..n as i32).collect();

        let start_i = -0.15_f64;
        let start_sa = 0.08_f64;
        let start_sb = 0.94_f64;
        for i in 0..n {
            let x = -4.5 + 8.5 * (i as f64) / ((n - 1) as f64);
            let (_, r) = log1pexp_and_sigmoid(x);
            let yi = if ((i * 2654435761) >> 24) as f64 / 256.0 < r {
                1.0
            } else {
                0.0
            };
            let (li, pi) = log1pexp_and_sigmoid(start_i + x);
            let (ls, ps) = log1pexp_and_sigmoid(start_sa + start_sb * x);
            risk.push(r);
            y.push(yi);
            x_g.push(x);
            l1p_i_g.push(li);
            p_i_g.push(pi);
            l1p_s_g.push(ls);
            p_s_g.push(ps);
            logloss.push(-(yi * r.ln() + (1.0 - yi) * (1.0 - r).ln()));
        }

        // 1. Direct packed SIMD kernel parity vs f64 reference across counts 0..=127 & y in {0, 1}
        let mut packed_wy = Vec::with_capacity(n);
        let mut grp_n = Vec::with_capacity(n);
        let mut grp_pos = Vec::with_capacity(n);
        for (i, &yi) in y.iter().enumerate() {
            let cnt: u8 = if i == 17 { 127 } else { (i % 5) as u8 };
            let y_bit = u8::from(yi != 0.0) << 7;
            packed_wy.push(cnt | y_bit);
            let wf = f64::from(cnt);
            grp_n.push(wf);
            grp_pos.push(wf * yi);
        }
        let ref_s0 = binary_step0_moments_impl::<false>(
            &grp_n, &grp_pos, &x_g, &p_i_g, &l1p_i_g, &p_s_g, &l1p_s_g, start_i, start_sa, start_sb,
        );
        let simd_s0 = binary_step0_moments_packed_simd(
            &packed_wy, &x_g, &p_i_g, &l1p_i_g, &p_s_g, &l1p_s_g, start_i, start_sa, start_sb,
        );
        let scalar_s0 = binary_step0_moments_packed_impl::<false>(
            &packed_wy, &x_g, &p_i_g, &l1p_i_g, &p_s_g, &l1p_s_g, start_i, start_sa, start_sb,
        );
        for got in [simd_s0, scalar_s0] {
            assert_close((got.0).0, (ref_s0.0).0, 1e-12, 1e-11, "s0.lli");
            assert_close((got.0).1, (ref_s0.0).1, 1e-12, 1e-11, "s0.gi");
            assert_close((got.0).2, (ref_s0.0).2, 1e-12, 1e-11, "s0.hi");
            assert_close((got.1).0, (ref_s0.1).0, 1e-12, 1e-11, "s0.lls");
            assert_close((got.1).1, (ref_s0.1).1, 1e-12, 1e-11, "s0.g0");
            assert_close((got.1).2, (ref_s0.1).2, 1e-12, 1e-11, "s0.g1");
            assert_close((got.1).3, (ref_s0.1).3, 1e-12, 1e-11, "s0.h00");
            assert_close((got.1).4, (ref_s0.1).4, 1e-12, 1e-11, "s0.h01");
            assert_close((got.1).5, (ref_s0.1).5, 1e-12, 1e-11, "s0.h11");
        }

        let delta = 0.011_f64;
        let k = delta.exp();
        let km1 = delta.exp_m1();
        let ref_i = binary_intercept_small_impl::<false>(
            &grp_n,
            &grp_pos,
            &x_g,
            &p_i_g,
            &l1p_i_g,
            start_i + delta,
            k,
            km1,
        );
        let simd_i = binary_intercept_small_packed_simd(
            &packed_wy,
            &x_g,
            &p_i_g,
            &l1p_i_g,
            start_i + delta,
            k,
            km1,
        );
        assert_close(simd_i.0, ref_i.0, 1e-12, 1e-11, "int.ll");
        assert_close(simd_i.1, ref_i.1, 1e-12, 1e-11, "int.g");
        assert_close(simd_i.2, ref_i.2, 1e-12, 1e-11, "int.h");

        let da = 0.004_f64;
        let db = -0.002_f64;
        let ref_sl = binary_slope_small_impl::<false>(
            &grp_n,
            &grp_pos,
            &x_g,
            &p_s_g,
            &l1p_s_g,
            start_sa + da,
            start_sb + db,
            da,
            db,
        );
        let simd_sl = binary_slope_small_packed_simd(
            &packed_wy,
            &x_g,
            &p_s_g,
            &l1p_s_g,
            start_sa + da,
            start_sb + db,
            da,
            db,
        );
        assert_close(simd_sl.0, ref_sl.0, 1e-12, 1e-11, "sl.ll");
        assert_close(simd_sl.1, ref_sl.1, 1e-12, 1e-11, "sl.g0");
        assert_close(simd_sl.2, ref_sl.2, 1e-12, 1e-11, "sl.g1");
        assert_close(simd_sl.3, ref_sl.3, 1e-12, 1e-11, "sl.h00");
        assert_close(simd_sl.4, ref_sl.4, 1e-12, 1e-11, "sl.h01");
        assert_close(simd_sl.5, ref_sl.5, 1e-12, 1e-11, "sl.h11");

        // Mid-step packed SIMD parity (exercises both |u| <= 0.02 and |u| > 0.02 fast_ln_pd lanes)
        let delta_m = 0.25_f64;
        let k_m = delta_m.exp();
        let km1_m = delta_m.exp_m1();
        let ref_im = binary_intercept_mid_packed_impl::<false>(
            &packed_wy,
            &x_g,
            &p_i_g,
            &l1p_i_g,
            start_i + delta_m,
            k_m,
            km1_m,
        );
        let simd_im = binary_intercept_mid_packed_simd(
            &packed_wy,
            &x_g,
            &p_i_g,
            &l1p_i_g,
            start_i + delta_m,
            k_m,
            km1_m,
        );
        assert_close(simd_im.0, ref_im.0, 1e-12, 1e-11, "int_mid.ll");
        assert_close(simd_im.1, ref_im.1, 1e-12, 1e-11, "int_mid.g");
        assert_close(simd_im.2, ref_im.2, 1e-12, 1e-11, "int_mid.h");

        let da_m = 0.12_f64;
        let db_m = -0.08_f64;
        let ref_slm = binary_slope_mid_impl::<false>(
            &grp_n,
            &grp_pos,
            &x_g,
            &p_s_g,
            &l1p_s_g,
            start_sa + da_m,
            start_sb + db_m,
            da_m,
            db_m,
        );
        let simd_slm = binary_slope_mid_packed_simd(
            &packed_wy,
            &x_g,
            &p_s_g,
            &l1p_s_g,
            start_sa + da_m,
            start_sb + db_m,
            da_m,
            db_m,
        );
        assert_close(simd_slm.0, ref_slm.0, 1e-12, 1e-11, "sl_mid.ll");
        assert_close(simd_slm.1, ref_slm.1, 1e-12, 1e-11, "sl_mid.g0");
        assert_close(simd_slm.2, ref_slm.2, 1e-12, 1e-11, "sl_mid.g1");
        assert_close(simd_slm.3, ref_slm.3, 1e-12, 1e-11, "sl_mid.h00");
        assert_close(simd_slm.4, ref_slm.4, 1e-12, 1e-11, "sl_mid.h01");
        assert_close(simd_slm.5, ref_slm.5, 1e-12, 1e-11, "sl_mid.h11");

        // 2. End-to-end 4-replicate interleaved tiled vs f64 core (including count=200 overflow & all-zero)
        let view = BinaryView {
            person: IntSlice::I32(Cow::Borrowed(&person)),
            risk: Cow::Borrowed(&risk),
            y: Cow::Borrowed(&y),
            risk_g: Cow::Borrowed(&risk),
            x_g: Cow::Borrowed(&x_g),
            starts: IntSlice::I32(Cow::Borrowed(&[])),
            l1p_i_g: Cow::Borrowed(&l1p_i_g),
            p_i_g: Cow::Borrowed(&p_i_g),
            l1p_s_g: Cow::Borrowed(&l1p_s_g),
            p_s_g: Cow::Borrowed(&p_s_g),
            logloss: Some(Cow::Borrowed(&logloss)),
            has_ties: false,
            y_is_01: true,
            extreme: 0,
            start_intercept: start_i,
            start_slope_a: start_sa,
            start_slope_b: start_sb,
        };
        let c0: Vec<u8> = (0..n).map(|i| ((i * 3) % 4) as u8).collect();
        let c1: Vec<u8> = (0..n).map(|i| ((i * 7 + 1) % 3) as u8).collect();
        let mut c2 = c0.clone();
        c2[123] = 200; // forces count > 127 overflow fallback inside tiled path!
        let c3: Vec<u8> = vec![0_u8; n]; // empty bootstrap sample edge case
        let slices: [&[u8]; 4] = [&c0, &c1, &c2, &c3];
        let counts4: Vec<u32> = (0..n)
            .map(|i| {
                u32::from(c0[i])
                    | (u32::from(c1[i]) << 8)
                    | (u32::from(c2[i]) << 16)
                    | (u32::from(c3[i]) << 24)
            })
            .collect();
        let mut packed_bufs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
        let mut fb_scratch = BinaryScratch::default();
        let mut tiled_out = vec![f64::NAN; 4 * 9];
        unsafe {
            binary_metrics_tiled_packed4(
                &counts4,
                4,
                &view,
                &mut packed_bufs,
                &mut fb_scratch,
                &mut tiled_out,
            );
        }
        for t in 0..4 {
            let f64_c: Vec<f64> = slices[t].iter().map(|&v| f64::from(v)).collect();
            let (ref_v, _) = binary_metrics_core(&f64_c, &view, &mut fb_scratch);
            let (u8_v, _) = binary_metrics_core(slices[t], &view, &mut fb_scratch);
            for m in 0..9 {
                let tv = tiled_out[t * 9 + m];
                if ref_v[m].is_nan() {
                    assert!(tv.is_nan(), "expected NaN at t={t} m={m}, got {tv}");
                    assert!(u8_v[m].is_nan(), "expected NaN at t={t} m={m}, got {}", u8_v[m]);
                } else {
                    assert_close(tv, ref_v[m], 1e-11, 1e-11, "tiled vs f64");
                    assert_close(u8_v[m], ref_v[m], 1e-11, 1e-11, "u8 vs f64");
                }
            }
        }
    }
}
