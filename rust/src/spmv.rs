//! Parallel mixed-precision SIMD sparse matrix-vector kernels (CSR × f64 and CSR^T × f64).
//!
//! Eliminates SciPy's full `float32 -> float64` matrix promotion copy whenever `X` is stored in
//! `float32` and weights/residuals are `float64`. Supports optional fused intercept + per-column
//! present-offset terms (eliminating `np.repeat` + `np.add.at` in fast linear prediction).
//!
//! Runtime dispatch selects AVX-512 (`avx512f + dq + bw + vl`, Rust >= 1.89) -> AVX2+FMA ->
//! portable scalar/NEON inside a single wheel.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::csr::{
    cow_slice, indptr_lower_bound, IntArray, IntSlice, ValArray, ValSlice, PARALLEL_THRESHOLD,
};
use crate::simd::{detect_simd_tier, mem_bound_workers, SimdTier};

#[inline]
fn balanced_row_ranges(indptr: &IntSlice<'_>, n_rows: usize, nnz: usize, n_chunks: usize) -> Vec<(usize, usize)> {
    if n_rows == 0 {
        return Vec::new();
    }
    let chunks = n_chunks.min(n_rows).max(1);
    let mut ranges = Vec::with_capacity(chunks);
    let mut r_cur = 0usize;
    for k in 0..chunks {
        let r_next = if k + 1 == chunks {
            n_rows
        } else {
            let target = (nnz * (k + 1)) / chunks;
            indptr_lower_bound(indptr, r_cur, n_rows, target)
        };
        if r_next > r_cur {
            ranges.push((r_cur, r_next));
            r_cur = r_next;
        }
    }
    if r_cur < n_rows {
        ranges.push((r_cur, n_rows));
    }
    ranges
}

/// Scalar/NEON portable row dot product in `f64` (4-way unrolled dual accumulators).
#[inline(always)]
fn row_dot_scalar_f32_i32(
    idx: &[i32],
    dat: &[f32],
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
) -> Result<f64, &'static str> {
    let len = idx.len();
    let x_len = x.len();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let mut p = 0usize;

    if let Some(ov) = off {
        while p + 4 <= len {
            let c0 = idx[p] as usize;
            let c1 = idx[p + 1] as usize;
            let c2 = idx[p + 2] as usize;
            let c3 = idx[p + 3] as usize;
            if c0.max(c1).max(c2).max(c3) >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 += f64::from(dat[p]).mul_add(x[c0], ov[c0]);
            acc1 += f64::from(dat[p + 1]).mul_add(x[c1], ov[c1]);
            acc2 += f64::from(dat[p + 2]).mul_add(x[c2], ov[c2]);
            acc3 += f64::from(dat[p + 3]).mul_add(x[c3], ov[c3]);
            p += 4;
        }
        while p < len {
            let c = idx[p] as usize;
            if c >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 += f64::from(dat[p]).mul_add(x[c], ov[c]);
            p += 1;
        }
    } else {
        while p + 4 <= len {
            let c0 = idx[p] as usize;
            let c1 = idx[p + 1] as usize;
            let c2 = idx[p + 2] as usize;
            let c3 = idx[p + 3] as usize;
            if c0.max(c1).max(c2).max(c3) >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 = f64::from(dat[p]).mul_add(x[c0], acc0);
            acc1 = f64::from(dat[p + 1]).mul_add(x[c1], acc1);
            acc2 = f64::from(dat[p + 2]).mul_add(x[c2], acc2);
            acc3 = f64::from(dat[p + 3]).mul_add(x[c3], acc3);
            p += 4;
        }
        while p < len {
            let c = idx[p] as usize;
            if c >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 = f64::from(dat[p]).mul_add(x[c], acc0);
            p += 1;
        }
    }
    Ok(intercept + (acc0 + acc1) + (acc2 + acc3))
}

#[inline(always)]
fn row_dot_scalar_f64_i32(
    idx: &[i32],
    dat: &[f64],
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
) -> Result<f64, &'static str> {
    let len = idx.len();
    let x_len = x.len();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let mut p = 0usize;

    if let Some(ov) = off {
        while p + 4 <= len {
            let c0 = idx[p] as usize;
            let c1 = idx[p + 1] as usize;
            let c2 = idx[p + 2] as usize;
            let c3 = idx[p + 3] as usize;
            if c0.max(c1).max(c2).max(c3) >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 += dat[p].mul_add(x[c0], ov[c0]);
            acc1 += dat[p + 1].mul_add(x[c1], ov[c1]);
            acc2 += dat[p + 2].mul_add(x[c2], ov[c2]);
            acc3 += dat[p + 3].mul_add(x[c3], ov[c3]);
            p += 4;
        }
        while p < len {
            let c = idx[p] as usize;
            if c >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 += dat[p].mul_add(x[c], ov[c]);
            p += 1;
        }
    } else {
        while p + 4 <= len {
            let c0 = idx[p] as usize;
            let c1 = idx[p + 1] as usize;
            let c2 = idx[p + 2] as usize;
            let c3 = idx[p + 3] as usize;
            if c0.max(c1).max(c2).max(c3) >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 = dat[p].mul_add(x[c0], acc0);
            acc1 = dat[p + 1].mul_add(x[c1], acc1);
            acc2 = dat[p + 2].mul_add(x[c2], acc2);
            acc3 = dat[p + 3].mul_add(x[c3], acc3);
            p += 4;
        }
        while p < len {
            let c = idx[p] as usize;
            if c >= x_len {
                return Err("CSR column index out of bounds");
            }
            acc0 = dat[p].mul_add(x[c], acc0);
            p += 1;
        }
    }
    Ok(intercept + (acc0 + acc1) + (acc2 + acc3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd(v, 1);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_block_avx2_f32_i32(
    indptr: &IntSlice<'_>,
    idx: &[i32],
    dat: &[f32],
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
    r0: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    use std::arch::x86_64::*;
    let x_len = x.len();
    let x_ptr = x.as_ptr();
    let idx_ptr = idx.as_ptr();
    let dat_ptr = dat.as_ptr();

    if let Some(ov) = off {
        let o_ptr = ov.as_ptr();
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut p = p0;
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p)));
                let dv1 = _mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p + 4)));
                let xv0 = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                let xv1 = _mm256_set_pd(*x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4));
                let ov0 = _mm256_set_pd(*o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0));
                let ov1 = _mm256_set_pd(*o_ptr.add(c7), *o_ptr.add(c6), *o_ptr.add(c5), *o_ptr.add(c4));
                acc0 = _mm256_add_pd(_mm256_fmadd_pd(dv0, xv0, acc0), ov0);
                acc1 = _mm256_add_pd(_mm256_fmadd_pd(dv1, xv1, acc1), ov1);
                p += 8;
            }
            while p + 4 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                if c0.max(c1).max(c2).max(c3) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p)));
                let xv = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                let ovv = _mm256_set_pd(*o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0));
                acc0 = _mm256_add_pd(_mm256_fmadd_pd(dv, xv, acc0), ovv);
                p += 4;
            }
            let mut sum = hsum256_pd(_mm256_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum += f64::from(*dat_ptr.add(p)).mul_add(*x_ptr.add(c), *o_ptr.add(c));
                p += 1;
            }
            *slot = intercept + sum;
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut p = p0;
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p)));
                let dv1 = _mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p + 4)));
                let xv0 = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                let xv1 = _mm256_set_pd(*x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4));
                acc0 = _mm256_fmadd_pd(dv0, xv0, acc0);
                acc1 = _mm256_fmadd_pd(dv1, xv1, acc1);
                p += 8;
            }
            while p + 4 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                if c0.max(c1).max(c2).max(c3) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p)));
                let xv = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                acc0 = _mm256_fmadd_pd(dv, xv, acc0);
                p += 4;
            }
            let mut sum = hsum256_pd(_mm256_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum = f64::from(*dat_ptr.add(p)).mul_add(*x_ptr.add(c), sum);
                p += 1;
            }
            *slot = intercept + sum;
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_block_avx2_f64_i32(
    indptr: &IntSlice<'_>,
    idx: &[i32],
    dat: &[f64],
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
    r0: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    use std::arch::x86_64::*;
    let x_len = x.len();
    let x_ptr = x.as_ptr();
    let idx_ptr = idx.as_ptr();
    let dat_ptr = dat.as_ptr();

    if let Some(ov) = off {
        let o_ptr = ov.as_ptr();
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut p = p0;
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm256_loadu_pd(dat_ptr.add(p));
                let dv1 = _mm256_loadu_pd(dat_ptr.add(p + 4));
                let xv0 = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                let xv1 = _mm256_set_pd(*x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4));
                let ov0 = _mm256_set_pd(*o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0));
                let ov1 = _mm256_set_pd(*o_ptr.add(c7), *o_ptr.add(c6), *o_ptr.add(c5), *o_ptr.add(c4));
                acc0 = _mm256_add_pd(_mm256_fmadd_pd(dv0, xv0, acc0), ov0);
                acc1 = _mm256_add_pd(_mm256_fmadd_pd(dv1, xv1, acc1), ov1);
                p += 8;
            }
            while p + 4 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                if c0.max(c1).max(c2).max(c3) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm256_loadu_pd(dat_ptr.add(p));
                let xv = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                let ovv = _mm256_set_pd(*o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0));
                acc0 = _mm256_add_pd(_mm256_fmadd_pd(dv, xv, acc0), ovv);
                p += 4;
            }
            let mut sum = hsum256_pd(_mm256_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum += (*dat_ptr.add(p)).mul_add(*x_ptr.add(c), *o_ptr.add(c));
                p += 1;
            }
            *slot = intercept + sum;
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut p = p0;
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm256_loadu_pd(dat_ptr.add(p));
                let dv1 = _mm256_loadu_pd(dat_ptr.add(p + 4));
                let xv0 = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                let xv1 = _mm256_set_pd(*x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4));
                acc0 = _mm256_fmadd_pd(dv0, xv0, acc0);
                acc1 = _mm256_fmadd_pd(dv1, xv1, acc1);
                p += 8;
            }
            while p + 4 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                if c0.max(c1).max(c2).max(c3) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm256_loadu_pd(dat_ptr.add(p));
                let xv = _mm256_set_pd(*x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0));
                acc0 = _mm256_fmadd_pd(dv, xv, acc0);
                p += 4;
            }
            let mut sum = hsum256_pd(_mm256_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum = (*dat_ptr.add(p)).mul_add(*x_ptr.add(c), sum);
                p += 1;
            }
            *slot = intercept + sum;
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn matvec_block_avx512_f32_i32(
    indptr: &IntSlice<'_>,
    idx: &[i32],
    dat: &[f32],
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
    r0: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    use std::arch::x86_64::*;
    let x_len = x.len();
    let x_ptr = x.as_ptr();
    let idx_ptr = idx.as_ptr();
    let dat_ptr = dat.as_ptr();

    if let Some(ov) = off {
        let o_ptr = ov.as_ptr();
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut p = p0;
            while p + 16 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                let c8 = *idx_ptr.add(p + 8) as usize;
                let c9 = *idx_ptr.add(p + 9) as usize;
                let c10 = *idx_ptr.add(p + 10) as usize;
                let c11 = *idx_ptr.add(p + 11) as usize;
                let c12 = *idx_ptr.add(p + 12) as usize;
                let c13 = *idx_ptr.add(p + 13) as usize;
                let c14 = *idx_ptr.add(p + 14) as usize;
                let c15 = *idx_ptr.add(p + 15) as usize;
                let m_lo = c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7);
                let m_hi = c8.max(c9).max(c10).max(c11).max(c12).max(c13).max(c14).max(c15);
                if m_lo.max(m_hi) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p)));
                let dv1 = _mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p + 8)));
                let xv0 = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                let xv1 = _mm512_set_pd(
                    *x_ptr.add(c15), *x_ptr.add(c14), *x_ptr.add(c13), *x_ptr.add(c12),
                    *x_ptr.add(c11), *x_ptr.add(c10), *x_ptr.add(c9), *x_ptr.add(c8),
                );
                let ov0 = _mm512_set_pd(
                    *o_ptr.add(c7), *o_ptr.add(c6), *o_ptr.add(c5), *o_ptr.add(c4),
                    *o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0),
                );
                let ov1 = _mm512_set_pd(
                    *o_ptr.add(c15), *o_ptr.add(c14), *o_ptr.add(c13), *o_ptr.add(c12),
                    *o_ptr.add(c11), *o_ptr.add(c10), *o_ptr.add(c9), *o_ptr.add(c8),
                );
                acc0 = _mm512_add_pd(_mm512_fmadd_pd(dv0, xv0, acc0), ov0);
                acc1 = _mm512_add_pd(_mm512_fmadd_pd(dv1, xv1, acc1), ov1);
                p += 16;
            }
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p)));
                let xv = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                let ovv = _mm512_set_pd(
                    *o_ptr.add(c7), *o_ptr.add(c6), *o_ptr.add(c5), *o_ptr.add(c4),
                    *o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0),
                );
                acc0 = _mm512_add_pd(_mm512_fmadd_pd(dv, xv, acc0), ovv);
                p += 8;
            }
            let mut sum = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum += f64::from(*dat_ptr.add(p)).mul_add(*x_ptr.add(c), *o_ptr.add(c));
                p += 1;
            }
            *slot = intercept + sum;
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut p = p0;
            while p + 16 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                let c8 = *idx_ptr.add(p + 8) as usize;
                let c9 = *idx_ptr.add(p + 9) as usize;
                let c10 = *idx_ptr.add(p + 10) as usize;
                let c11 = *idx_ptr.add(p + 11) as usize;
                let c12 = *idx_ptr.add(p + 12) as usize;
                let c13 = *idx_ptr.add(p + 13) as usize;
                let c14 = *idx_ptr.add(p + 14) as usize;
                let c15 = *idx_ptr.add(p + 15) as usize;
                let m_lo = c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7);
                let m_hi = c8.max(c9).max(c10).max(c11).max(c12).max(c13).max(c14).max(c15);
                if m_lo.max(m_hi) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p)));
                let dv1 = _mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p + 8)));
                let xv0 = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                let xv1 = _mm512_set_pd(
                    *x_ptr.add(c15), *x_ptr.add(c14), *x_ptr.add(c13), *x_ptr.add(c12),
                    *x_ptr.add(c11), *x_ptr.add(c10), *x_ptr.add(c9), *x_ptr.add(c8),
                );
                acc0 = _mm512_fmadd_pd(dv0, xv0, acc0);
                acc1 = _mm512_fmadd_pd(dv1, xv1, acc1);
                p += 16;
            }
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p)));
                let xv = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                acc0 = _mm512_fmadd_pd(dv, xv, acc0);
                p += 8;
            }
            let mut sum = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum = f64::from(*dat_ptr.add(p)).mul_add(*x_ptr.add(c), sum);
                p += 1;
            }
            *slot = intercept + sum;
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn matvec_block_avx512_f64_i32(
    indptr: &IntSlice<'_>,
    idx: &[i32],
    dat: &[f64],
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
    r0: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    use std::arch::x86_64::*;
    let x_len = x.len();
    let x_ptr = x.as_ptr();
    let idx_ptr = idx.as_ptr();
    let dat_ptr = dat.as_ptr();

    if let Some(ov) = off {
        let o_ptr = ov.as_ptr();
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut p = p0;
            while p + 16 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                let c8 = *idx_ptr.add(p + 8) as usize;
                let c9 = *idx_ptr.add(p + 9) as usize;
                let c10 = *idx_ptr.add(p + 10) as usize;
                let c11 = *idx_ptr.add(p + 11) as usize;
                let c12 = *idx_ptr.add(p + 12) as usize;
                let c13 = *idx_ptr.add(p + 13) as usize;
                let c14 = *idx_ptr.add(p + 14) as usize;
                let c15 = *idx_ptr.add(p + 15) as usize;
                let m_lo = c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7);
                let m_hi = c8.max(c9).max(c10).max(c11).max(c12).max(c13).max(c14).max(c15);
                if m_lo.max(m_hi) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm512_loadu_pd(dat_ptr.add(p));
                let dv1 = _mm512_loadu_pd(dat_ptr.add(p + 8));
                let xv0 = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                let xv1 = _mm512_set_pd(
                    *x_ptr.add(c15), *x_ptr.add(c14), *x_ptr.add(c13), *x_ptr.add(c12),
                    *x_ptr.add(c11), *x_ptr.add(c10), *x_ptr.add(c9), *x_ptr.add(c8),
                );
                let ov0 = _mm512_set_pd(
                    *o_ptr.add(c7), *o_ptr.add(c6), *o_ptr.add(c5), *o_ptr.add(c4),
                    *o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0),
                );
                let ov1 = _mm512_set_pd(
                    *o_ptr.add(c15), *o_ptr.add(c14), *o_ptr.add(c13), *o_ptr.add(c12),
                    *o_ptr.add(c11), *o_ptr.add(c10), *o_ptr.add(c9), *o_ptr.add(c8),
                );
                acc0 = _mm512_add_pd(_mm512_fmadd_pd(dv0, xv0, acc0), ov0);
                acc1 = _mm512_add_pd(_mm512_fmadd_pd(dv1, xv1, acc1), ov1);
                p += 16;
            }
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm512_loadu_pd(dat_ptr.add(p));
                let xv = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                let ovv = _mm512_set_pd(
                    *o_ptr.add(c7), *o_ptr.add(c6), *o_ptr.add(c5), *o_ptr.add(c4),
                    *o_ptr.add(c3), *o_ptr.add(c2), *o_ptr.add(c1), *o_ptr.add(c0),
                );
                acc0 = _mm512_add_pd(_mm512_fmadd_pd(dv, xv, acc0), ovv);
                p += 8;
            }
            let mut sum = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum += (*dat_ptr.add(p)).mul_add(*x_ptr.add(c), *o_ptr.add(c));
                p += 1;
            }
            *slot = intercept + sum;
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            let r = r0 + i;
            let p0 = indptr.get_usize(r);
            let p1 = indptr.get_usize(r + 1);
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut p = p0;
            while p + 16 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                let c8 = *idx_ptr.add(p + 8) as usize;
                let c9 = *idx_ptr.add(p + 9) as usize;
                let c10 = *idx_ptr.add(p + 10) as usize;
                let c11 = *idx_ptr.add(p + 11) as usize;
                let c12 = *idx_ptr.add(p + 12) as usize;
                let c13 = *idx_ptr.add(p + 13) as usize;
                let c14 = *idx_ptr.add(p + 14) as usize;
                let c15 = *idx_ptr.add(p + 15) as usize;
                let m_lo = c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7);
                let m_hi = c8.max(c9).max(c10).max(c11).max(c12).max(c13).max(c14).max(c15);
                if m_lo.max(m_hi) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv0 = _mm512_loadu_pd(dat_ptr.add(p));
                let dv1 = _mm512_loadu_pd(dat_ptr.add(p + 8));
                let xv0 = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                let xv1 = _mm512_set_pd(
                    *x_ptr.add(c15), *x_ptr.add(c14), *x_ptr.add(c13), *x_ptr.add(c12),
                    *x_ptr.add(c11), *x_ptr.add(c10), *x_ptr.add(c9), *x_ptr.add(c8),
                );
                acc0 = _mm512_fmadd_pd(dv0, xv0, acc0);
                acc1 = _mm512_fmadd_pd(dv1, xv1, acc1);
                p += 16;
            }
            while p + 8 <= p1 {
                let c0 = *idx_ptr.add(p) as usize;
                let c1 = *idx_ptr.add(p + 1) as usize;
                let c2 = *idx_ptr.add(p + 2) as usize;
                let c3 = *idx_ptr.add(p + 3) as usize;
                let c4 = *idx_ptr.add(p + 4) as usize;
                let c5 = *idx_ptr.add(p + 5) as usize;
                let c6 = *idx_ptr.add(p + 6) as usize;
                let c7 = *idx_ptr.add(p + 7) as usize;
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= x_len {
                    return Err("CSR column index out of bounds");
                }
                let dv = _mm512_loadu_pd(dat_ptr.add(p));
                let xv = _mm512_set_pd(
                    *x_ptr.add(c7), *x_ptr.add(c6), *x_ptr.add(c5), *x_ptr.add(c4),
                    *x_ptr.add(c3), *x_ptr.add(c2), *x_ptr.add(c1), *x_ptr.add(c0),
                );
                acc0 = _mm512_fmadd_pd(dv, xv, acc0);
                p += 8;
            }
            let mut sum = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
            while p < p1 {
                let c = *idx_ptr.add(p) as usize;
                if c >= x_len {
                    return Err("CSR column index out of bounds");
                }
                sum = (*dat_ptr.add(p)).mul_add(*x_ptr.add(c), sum);
                p += 1;
            }
            *slot = intercept + sum;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn matvec_block(
    tier: SimdTier,
    indptr: &IntSlice<'_>,
    indices: &IntSlice<'_>,
    data: &ValSlice<'_>,
    x: &[f64],
    off: Option<&[f64]>,
    intercept: f64,
    r0: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    match (indices, data) {
        (IntSlice::I32(idx), ValSlice::F32(dat)) => match tier {
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            SimdTier::Avx512 => unsafe {
                matvec_block_avx512_f32_i32(indptr, idx, dat, x, off, intercept, r0, out)
            },
            #[cfg(target_arch = "x86_64")]
            SimdTier::Avx2Fma => unsafe {
                matvec_block_avx2_f32_i32(indptr, idx, dat, x, off, intercept, r0, out)
            },
            SimdTier::Scalar => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let r = r0 + i;
                    let p0 = indptr.get_usize(r);
                    let p1 = indptr.get_usize(r + 1);
                    *slot = row_dot_scalar_f32_i32(&idx[p0..p1], &dat[p0..p1], x, off, intercept)?;
                }
                Ok(())
            }
        },
        (IntSlice::I32(idx), ValSlice::F64(dat)) => match tier {
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            SimdTier::Avx512 => unsafe {
                matvec_block_avx512_f64_i32(indptr, idx, dat, x, off, intercept, r0, out)
            },
            #[cfg(target_arch = "x86_64")]
            SimdTier::Avx2Fma => unsafe {
                matvec_block_avx2_f64_i32(indptr, idx, dat, x, off, intercept, r0, out)
            },
            SimdTier::Scalar => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let r = r0 + i;
                    let p0 = indptr.get_usize(r);
                    let p1 = indptr.get_usize(r + 1);
                    *slot = row_dot_scalar_f64_i32(&idx[p0..p1], &dat[p0..p1], x, off, intercept)?;
                }
                Ok(())
            }
        },
        (IntSlice::I64(idx), ValSlice::F32(dat)) => {
            let x_len = x.len();
            for (i, slot) in out.iter_mut().enumerate() {
                let r = r0 + i;
                let p0 = indptr.get_usize(r);
                let p1 = indptr.get_usize(r + 1);
                let mut sum = 0.0_f64;
                if let Some(ov) = off {
                    for p in p0..p1 {
                        let c = idx[p] as usize;
                        if c >= x_len {
                            return Err("CSR column index out of bounds");
                        }
                        sum += f64::from(dat[p]).mul_add(x[c], ov[c]);
                    }
                } else {
                    for p in p0..p1 {
                        let c = idx[p] as usize;
                        if c >= x_len {
                            return Err("CSR column index out of bounds");
                        }
                        sum = f64::from(dat[p]).mul_add(x[c], sum);
                    }
                }
                *slot = intercept + sum;
            }
            Ok(())
        }
        (IntSlice::I64(idx), ValSlice::F64(dat)) => {
            let x_len = x.len();
            for (i, slot) in out.iter_mut().enumerate() {
                let r = r0 + i;
                let p0 = indptr.get_usize(r);
                let p1 = indptr.get_usize(r + 1);
                let mut sum = 0.0_f64;
                if let Some(ov) = off {
                    for p in p0..p1 {
                        let c = idx[p] as usize;
                        if c >= x_len {
                            return Err("CSR column index out of bounds");
                        }
                        sum += dat[p].mul_add(x[c], ov[c]);
                    }
                } else {
                    for p in p0..p1 {
                        let c = idx[p] as usize;
                        if c >= x_len {
                            return Err("CSR column index out of bounds");
                        }
                        sum = dat[p].mul_add(x[c], sum);
                    }
                }
                *slot = intercept + sum;
            }
            Ok(())
        }
    }
}

/// Parallel mixed-precision forward SpMV: `out = intercept + X @ x (+ present_offset per present entry)`.
/// Reads `float32` or `float64` CSR data directly into `f64` accumulators with zero matrix copy.
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, x, intercept = 0.0, present_offset = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn csr_matvec_f64<'py>(
    py: Python<'py>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: Bound<'_, PyAny>,
    x: PyReadonlyArray1<'_, f64>,
    intercept: f64,
    present_offset: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(&data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let x_s = cow_slice(&x);
    let off_cow = present_offset.as_ref().map(cow_slice);
    let off_ref = off_cow.as_deref();

    let n_rows = indptr_v.len().saturating_sub(1);
    let nnz = data_v.len();
    if indices_v.len() != nnz {
        return Err(PyValueError::new_err("indices and data lengths do not match"));
    }
    if let Some(ov) = off_ref {
        if ov.len() != x_s.len() {
            return Err(PyValueError::new_err(
                "present_offset length must match x length",
            ));
        }
    }
    if n_rows == 0 {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }
    if nnz == 0 {
        return Ok(PyArray1::from_vec(py, vec![intercept; n_rows]));
    }
    if indptr_v.get_usize(n_rows) > nnz {
        return Err(PyValueError::new_err("indptr exceeds data length"));
    }

    let tier = detect_simd_tier();
    let result = py
        .detach(|| -> Result<Vec<f64>, &'static str> {
            let mut out = vec![0.0_f64; n_rows];
            if nnz >= PARALLEL_THRESHOLD && n_rows > 1 {
                let n_chunks = mem_bound_workers(48) * 4;
                let ranges = balanced_row_ranges(&indptr_v, n_rows, nnz, n_chunks);
                let mut tasks: Vec<(usize, &mut [f64])> = Vec::with_capacity(ranges.len());
                let mut rem = out.as_mut_slice();
                for (r0, r1) in ranges {
                    let (h, t) = rem.split_at_mut(r1 - r0);
                    rem = t;
                    tasks.push((r0, h));
                }
                tasks.into_par_iter().try_for_each(|(r0, slice)| {
                    matvec_block(
                        tier,
                        &indptr_v,
                        &indices_v,
                        &data_v,
                        &x_s,
                        off_ref,
                        intercept,
                        r0,
                        slice,
                    )
                })?;
            } else {
                matvec_block(
                    tier,
                    &indptr_v,
                    &indices_v,
                    &data_v,
                    &x_s,
                    off_ref,
                    intercept,
                    0,
                    &mut out,
                )?;
            }
            Ok(out)
        })
        .map_err(PyValueError::new_err)?;

    Ok(PyArray1::from_vec(py, result))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmatvec_range_avx2_f32_i32(
    indptr: &IntSlice<'_>,
    idx: &[i32],
    dat: &[f32],
    r_vec: &[f64],
    r0: usize,
    r1: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    use std::arch::x86_64::*;
    let n_cols = out.len();
    let out_ptr = out.as_mut_ptr();
    let idx_ptr = idx.as_ptr();
    let dat_ptr = dat.as_ptr();
    let mut tmp = [0.0_f64; 4];

    for (i, &rv) in r_vec[r0..r1].iter().enumerate() {
        let r = r0 + i;
        if rv == 0.0 {
            continue;
        }
        let p0 = indptr.get_usize(r);
        let p1 = indptr.get_usize(r + 1);
        let rv4 = _mm256_set1_pd(rv);
        let mut p = p0;
        while p + 4 <= p1 {
            let c0 = *idx_ptr.add(p) as usize;
            let c1 = *idx_ptr.add(p + 1) as usize;
            let c2 = *idx_ptr.add(p + 2) as usize;
            let c3 = *idx_ptr.add(p + 3) as usize;
            if c0.max(c1).max(c2).max(c3) >= n_cols {
                return Err("CSR column index out of bounds");
            }
            let prod = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(dat_ptr.add(p))), rv4);
            _mm256_storeu_pd(tmp.as_mut_ptr(), prod);
            *out_ptr.add(c0) += tmp[0];
            *out_ptr.add(c1) += tmp[1];
            *out_ptr.add(c2) += tmp[2];
            *out_ptr.add(c3) += tmp[3];
            p += 4;
        }
        while p < p1 {
            let c = *idx_ptr.add(p) as usize;
            if c >= n_cols {
                return Err("CSR column index out of bounds");
            }
            *out_ptr.add(c) = f64::from(*dat_ptr.add(p)).mul_add(rv, *out_ptr.add(c));
            p += 1;
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn rmatvec_range_avx512_f32_i32(
    indptr: &IntSlice<'_>,
    idx: &[i32],
    dat: &[f32],
    r_vec: &[f64],
    r0: usize,
    r1: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    use std::arch::x86_64::*;
    let n_cols = out.len();
    let out_ptr = out.as_mut_ptr();
    let idx_ptr = idx.as_ptr();
    let dat_ptr = dat.as_ptr();
    let mut tmp = [0.0_f64; 8];

    for (i, &rv) in r_vec[r0..r1].iter().enumerate() {
        let r = r0 + i;
        if rv == 0.0 {
            continue;
        }
        let p0 = indptr.get_usize(r);
        let p1 = indptr.get_usize(r + 1);
        let rv8 = _mm512_set1_pd(rv);
        let mut p = p0;
        while p + 8 <= p1 {
            let c0 = *idx_ptr.add(p) as usize;
            let c1 = *idx_ptr.add(p + 1) as usize;
            let c2 = *idx_ptr.add(p + 2) as usize;
            let c3 = *idx_ptr.add(p + 3) as usize;
            let c4 = *idx_ptr.add(p + 4) as usize;
            let c5 = *idx_ptr.add(p + 5) as usize;
            let c6 = *idx_ptr.add(p + 6) as usize;
            let c7 = *idx_ptr.add(p + 7) as usize;
            if c0.max(c1).max(c2).max(c3).max(c4).max(c5).max(c6).max(c7) >= n_cols {
                return Err("CSR column index out of bounds");
            }
            let prod = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(dat_ptr.add(p))), rv8);
            _mm512_storeu_pd(tmp.as_mut_ptr(), prod);
            *out_ptr.add(c0) += tmp[0];
            *out_ptr.add(c1) += tmp[1];
            *out_ptr.add(c2) += tmp[2];
            *out_ptr.add(c3) += tmp[3];
            *out_ptr.add(c4) += tmp[4];
            *out_ptr.add(c5) += tmp[5];
            *out_ptr.add(c6) += tmp[6];
            *out_ptr.add(c7) += tmp[7];
            p += 8;
        }
        while p < p1 {
            let c = *idx_ptr.add(p) as usize;
            if c >= n_cols {
                return Err("CSR column index out of bounds");
            }
            *out_ptr.add(c) = f64::from(*dat_ptr.add(p)).mul_add(rv, *out_ptr.add(c));
            p += 1;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rmatvec_range(
    tier: SimdTier,
    indptr: &IntSlice<'_>,
    indices: &IntSlice<'_>,
    data: &ValSlice<'_>,
    r_vec: &[f64],
    r0: usize,
    r1: usize,
    out: &mut [f64],
) -> Result<(), &'static str> {
    let n_cols = out.len();
    match (indices, data) {
        (IntSlice::I32(idx), ValSlice::F32(dat)) => match tier {
            #[cfg(all(target_arch = "x86_64", has_avx512))]
            SimdTier::Avx512 => unsafe {
                rmatvec_range_avx512_f32_i32(indptr, idx, dat, r_vec, r0, r1, out)
            },
            #[cfg(target_arch = "x86_64")]
            SimdTier::Avx2Fma => unsafe {
                rmatvec_range_avx2_f32_i32(indptr, idx, dat, r_vec, r0, r1, out)
            },
            SimdTier::Scalar => {
                for (r, &rv) in r_vec[r0..r1].iter().enumerate().map(|(i, v)| (r0 + i, v)) {
                    if rv == 0.0 {
                        continue;
                    }
                    let p0 = indptr.get_usize(r);
                    let p1 = indptr.get_usize(r + 1);
                    for p in p0..p1 {
                        let c = idx[p] as usize;
                        if c >= n_cols {
                            return Err("CSR column index out of bounds");
                        }
                        out[c] = f64::from(dat[p]).mul_add(rv, out[c]);
                    }
                }
                Ok(())
            }
        },
        (IntSlice::I32(idx), ValSlice::F64(dat)) => {
            for (r, &rv) in r_vec[r0..r1].iter().enumerate().map(|(i, v)| (r0 + i, v)) {
                if rv == 0.0 {
                    continue;
                }
                let p0 = indptr.get_usize(r);
                let p1 = indptr.get_usize(r + 1);
                for p in p0..p1 {
                    let c = idx[p] as usize;
                    if c >= n_cols {
                        return Err("CSR column index out of bounds");
                    }
                    out[c] = dat[p].mul_add(rv, out[c]);
                }
            }
            Ok(())
        }
        (IntSlice::I64(idx), ValSlice::F32(dat)) => {
            for (r, &rv) in r_vec[r0..r1].iter().enumerate().map(|(i, v)| (r0 + i, v)) {
                if rv == 0.0 {
                    continue;
                }
                let p0 = indptr.get_usize(r);
                let p1 = indptr.get_usize(r + 1);
                for p in p0..p1 {
                    let c = idx[p] as usize;
                    if c >= n_cols {
                        return Err("CSR column index out of bounds");
                    }
                    out[c] = f64::from(dat[p]).mul_add(rv, out[c]);
                }
            }
            Ok(())
        }
        (IntSlice::I64(idx), ValSlice::F64(dat)) => {
            for (r, &rv) in r_vec[r0..r1].iter().enumerate().map(|(i, v)| (r0 + i, v)) {
                if rv == 0.0 {
                    continue;
                }
                let p0 = indptr.get_usize(r);
                let p1 = indptr.get_usize(r + 1);
                for p in p0..p1 {
                    let c = idx[p] as usize;
                    if c >= n_cols {
                        return Err("CSR column index out of bounds");
                    }
                    out[c] = dat[p].mul_add(rv, out[c]);
                }
            }
            Ok(())
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_slice_avx2(dst: &mut [f64], src: &[f64]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let d0 = _mm256_add_pd(_mm256_loadu_pd(dp.add(i)), _mm256_loadu_pd(sp.add(i)));
        let d1 = _mm256_add_pd(_mm256_loadu_pd(dp.add(i + 4)), _mm256_loadu_pd(sp.add(i + 4)));
        _mm256_storeu_pd(dp.add(i), d0);
        _mm256_storeu_pd(dp.add(i + 4), d1);
        i += 8;
    }
    while i < len {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn add_slice_avx512(dst: &mut [f64], src: &[f64]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let d0 = _mm512_add_pd(_mm512_loadu_pd(dp.add(i)), _mm512_loadu_pd(sp.add(i)));
        let d1 = _mm512_add_pd(_mm512_loadu_pd(dp.add(i + 8)), _mm512_loadu_pd(sp.add(i + 8)));
        _mm512_storeu_pd(dp.add(i), d0);
        _mm512_storeu_pd(dp.add(i + 8), d1);
        i += 16;
    }
    while i < len {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[inline]
fn add_slice(tier: SimdTier, dst: &mut [f64], src: &[f64]) {
    match tier {
        #[cfg(all(target_arch = "x86_64", has_avx512))]
        SimdTier::Avx512 => unsafe { add_slice_avx512(dst, src) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2Fma => unsafe { add_slice_avx2(dst, src) },
        SimdTier::Scalar => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }
}

/// Parallel mixed-precision transpose SpMV: `out = X.T @ r` in `f64` with zero matrix copy.
#[pyfunction]
pub(crate) fn csr_rmatvec_f64<'py>(
    py: Python<'py>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: Bound<'_, PyAny>,
    r: PyReadonlyArray1<'_, f64>,
    n_cols: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(&data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let r_s = cow_slice(&r);

    let n_rows = indptr_v.len().saturating_sub(1);
    let nnz = data_v.len();
    if indices_v.len() != nnz {
        return Err(PyValueError::new_err("indices and data lengths do not match"));
    }
    if r_s.len() != n_rows {
        return Err(PyValueError::new_err("r length must match number of rows"));
    }
    if n_cols == 0 {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }
    if n_rows == 0 || nnz == 0 {
        return Ok(PyArray1::from_vec(py, vec![0.0_f64; n_cols]));
    }
    if indptr_v.get_usize(n_rows) > nnz {
        return Err(PyValueError::new_err("indptr exceeds data length"));
    }

    let tier = detect_simd_tier();
    let result = py
        .detach(|| -> Result<Vec<f64>, &'static str> {
            const LOCAL_MEM_BUDGET: usize = 64_000_000;
            let max_by_mem = LOCAL_MEM_BUDGET / (n_cols.saturating_mul(std::mem::size_of::<f64>()).max(1));
            let n_workers = mem_bound_workers(32).min(max_by_mem);
            if nnz >= PARALLEL_THRESHOLD && n_workers >= 2 && n_rows > 1 && (n_cols <= 65_536 || nnz >= n_cols * 4) {
                let ranges = balanced_row_ranges(&indptr_v, n_rows, nnz, n_workers);
                let partials_res: Result<Vec<Vec<f64>>, &'static str> = ranges
                    .into_par_iter()
                    .map(|(r0, r1)| {
                        let mut local = vec![0.0_f64; n_cols];
                        rmatvec_range(tier, &indptr_v, &indices_v, &data_v, &r_s, r0, r1, &mut local)?;
                        Ok(local)
                    })
                    .collect();
                let partials = partials_res?;
                let mut out = vec![0.0_f64; n_cols];
                if n_cols >= 8192 {
                    let partials_ref = &partials;
                    out.par_chunks_mut(4096).enumerate().for_each(|(ci, dst)| {
                        let base = ci * 4096;
                        for p in partials_ref {
                            add_slice(tier, dst, &p[base..base + dst.len()]);
                        }
                    });
                } else {
                    for p in &partials {
                        add_slice(tier, &mut out, p);
                    }
                }
                Ok(out)
            } else {
                let mut out = vec![0.0_f64; n_cols];
                rmatvec_range(tier, &indptr_v, &indices_v, &data_v, &r_s, 0, n_rows, &mut out)?;
                Ok(out)
            }
        })
        .map_err(PyValueError::new_err)?;

    Ok(PyArray1::from_vec(py, result))
}
