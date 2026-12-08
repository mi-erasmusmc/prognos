//! Zero-transpose parallel CSR preprocessing kernels (redundant removal, robust scaling, imputation).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::csr::{cow_slice, IntArray, IntSlice, ValArray, ValSlice, PARALLEL_THRESHOLD};

type RedundantOut<'py> = (
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<bool>>,
);

type RobustScaleOut = (Option<Py<PyAny>>, Option<Py<PyAny>>, Py<PyAny>);
type CsrArraysOut = (Py<PyAny>, Py<PyAny>, Py<PyAny>);

trait ScalarVal: Copy + Send + Sync {
    const POS_INF: Self;
    const NEG_INF: Self;
    fn is_nonzero(self) -> bool;
    fn is_nan_val(self) -> bool;
    fn lt_val(self, other: Self) -> bool;
    fn gt_val(self, other: Self) -> bool;
    fn eq_val(self, other: Self) -> bool;
    fn to_f64(self) -> f64;
}

impl ScalarVal for f32 {
    const POS_INF: Self = f32::INFINITY;
    const NEG_INF: Self = f32::NEG_INFINITY;

    #[inline(always)]
    fn is_nonzero(self) -> bool {
        self != 0.0
    }

    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }

    #[inline(always)]
    fn lt_val(self, other: Self) -> bool {
        self < other
    }

    #[inline(always)]
    fn gt_val(self, other: Self) -> bool {
        self > other
    }

    #[inline(always)]
    fn eq_val(self, other: Self) -> bool {
        self == other
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl ScalarVal for f64 {
    const POS_INF: Self = f64::INFINITY;
    const NEG_INF: Self = f64::NEG_INFINITY;

    #[inline(always)]
    fn is_nonzero(self) -> bool {
        self != 0.0
    }

    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }

    #[inline(always)]
    fn lt_val(self, other: Self) -> bool {
        self < other
    }

    #[inline(always)]
    fn gt_val(self, other: Self) -> bool {
        self > other
    }

    #[inline(always)]
    fn eq_val(self, other: Self) -> bool {
        self == other
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

trait IdxVal: Copy + Ord + Send + Sync {
    fn as_usize(self) -> usize;
    fn from_usize_checked(v: usize) -> Self;
}

impl IdxVal for i32 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }

    #[inline(always)]
    fn from_usize_checked(v: usize) -> Self {
        v as i32
    }
}

impl IdxVal for i64 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }

    #[inline(always)]
    fn from_usize_checked(v: usize) -> Self {
        v as i64
    }
}

type ColStatsChunk<V> = (Vec<u32>, Vec<u32>, Vec<V>, Vec<V>);

fn col_stats_typed<I: IdxVal, V: ScalarVal>(
    indices: &[I],
    data: &[V],
    n_cols: usize,
) -> (Vec<i64>, Vec<i64>, Vec<bool>) {
    let nnz = data.len();
    // Cap per-chunk span <= 2^28 so per-chunk u32 counters can never overflow.
    const MAX_CHUNK: usize = 1 << 28;

    let scan_chunk = |start: usize, end: usize| -> ColStatsChunk<V> {
        let mut stored = vec![0_u32; n_cols];
        let mut nz = vec![0_u32; n_cols];
        let mut low = vec![V::POS_INF; n_cols];
        let mut high = vec![V::NEG_INF; n_cols];
        for (&idx, &v) in indices[start..end].iter().zip(data[start..end].iter()) {
            let c = idx.as_usize();
            stored[c] += 1;
            nz[c] += u32::from(v.is_nonzero());
            if v.lt_val(low[c]) || v.is_nan_val() {
                low[c] = v;
            }
            if v.gt_val(high[c]) || v.is_nan_val() {
                high[c] = v;
            }
        }
        (stored, nz, low, high)
    };

    if nnz >= 200_000 && n_cols > 0 && n_cols <= 2_000_000 {
        let bytes_per_worker = n_cols * (8 + 2 * std::mem::size_of::<V>());
        let max_by_mem = (64_000_000 / bytes_per_worker.max(1)).max(1);
        let n_threads = crate::simd::mem_bound_workers(32).min(max_by_mem);
        let step = (nnz.div_ceil(n_threads)).clamp(32_768, MAX_CHUNK);
        let ranges: Vec<(usize, usize)> = (0..nnz)
            .step_by(step)
            .map(|s| (s, (s + step).min(nnz)))
            .collect();
        let parts: Vec<ColStatsChunk<V>> = ranges
            .into_par_iter()
            .map(|(s, e)| scan_chunk(s, e))
            .collect();
        let mut stored = vec![0_i64; n_cols];
        let mut nz = vec![0_i64; n_cols];
        let mut low = vec![V::POS_INF; n_cols];
        let mut high = vec![V::NEG_INF; n_cols];
        for (ps, pnz, plo, phi) in parts {
            for j in 0..n_cols {
                stored[j] += i64::from(ps[j]);
                nz[j] += i64::from(pnz[j]);
                let vlo = plo[j];
                if vlo.lt_val(low[j]) || vlo.is_nan_val() {
                    low[j] = vlo;
                }
                let vhi = phi[j];
                if vhi.gt_val(high[j]) || vhi.is_nan_val() {
                    high[j] = vhi;
                }
            }
        }
        let eq_min_max = (0..n_cols).map(|j| low[j].eq_val(high[j])).collect();
        (stored, nz, eq_min_max)
    } else {
        let mut stored = vec![0_i64; n_cols];
        let mut nz = vec![0_i64; n_cols];
        let mut low = vec![V::POS_INF; n_cols];
        let mut high = vec![V::NEG_INF; n_cols];
        for (&idx, &v) in indices.iter().zip(data.iter()) {
            let c = idx.as_usize();
            stored[c] += 1;
            nz[c] += i64::from(v.is_nonzero());
            if v.lt_val(low[c]) || v.is_nan_val() {
                low[c] = v;
            }
            if v.gt_val(high[c]) || v.is_nan_val() {
                high[c] = v;
            }
        }
        let eq_min_max = (0..n_cols).map(|j| low[j].eq_val(high[j])).collect();
        (stored, nz, eq_min_max)
    }
}

fn check_groups_all_one_typed<P: IdxVal, I: IdxVal, V: ScalarVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    active_grp: &[i32],
    n_rows: usize,
    k: usize,
) -> Vec<bool> {
    let valid: Vec<AtomicBool> = (0..k).map(|_| AtomicBool::new(true)).collect();
    let remaining = AtomicUsize::new(k);
    let block_rows = 2048usize;
    let n_blocks = n_rows.div_ceil(block_rows);

    let run_block = |b: usize| {
        if remaining.load(Ordering::Relaxed) == 0 {
            return;
        }
        let r0 = b * block_rows;
        let r1 = (r0 + block_rows).min(n_rows);
        let mut row_cnt = vec![0_u32; k];
        for r in r0..r1 {
            if (r & 63) == 0 && remaining.load(Ordering::Relaxed) == 0 {
                return;
            }
            row_cnt.fill(0);
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            for (&idx, &val) in indices[p0..p1].iter().zip(data[p0..p1].iter()) {
                let ag = active_grp[idx.as_usize()];
                if ag >= 0 && val.is_nonzero() {
                    row_cnt[ag as usize] += 1;
                }
            }
            for (g, &cnt) in row_cnt.iter().enumerate() {
                if cnt != 1
                    && valid[g].load(Ordering::Relaxed)
                    && valid[g].swap(false, Ordering::Relaxed)
                {
                    remaining.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }
    };

    if data.len() >= PARALLEL_THRESHOLD && n_blocks > 1 {
        (0..n_blocks).into_par_iter().for_each(run_block);
    } else {
        for b in 0..n_blocks {
            run_block(b);
        }
    }

    valid.into_iter().map(|v| v.load(Ordering::Relaxed)).collect()
}

/// Zero-transpose redundant covariate detection directly on CSR buffers.
///
/// Computes per-column constant flags, present counts, and mutually-exclusive one-hot
/// binary analysis-group flags in a single parallel pass (plus an optional row sweep only
/// for analysis groups whose total nonzero count equals `n_rows`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn remove_redundant_csr<'py>(
    py: Python<'py>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    unknown: Option<PyReadonlyArray1<'_, bool>>,
    col_group: Option<PyReadonlyArray1<'_, i32>>,
    n_rows: usize,
    n_cols: usize,
    n_groups: usize,
) -> PyResult<RedundantOut<'py>> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let unknown_cow = unknown.as_ref().map(cow_slice);
    let unknown_ref = unknown_cow.as_deref();
    let col_group_cow = col_group.as_ref().map(cow_slice);
    let col_group_ref = col_group_cow.as_deref();

    if indptr_v.len() != n_rows + 1 {
        return Err(PyValueError::new_err("indptr length does not match n_rows + 1"));
    }
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    if let Some(u) = unknown_ref {
        if u.len() != n_cols {
            return Err(PyValueError::new_err("unknown length does not match n_cols"));
        }
    }
    if let Some(cg) = col_group_ref {
        if cg.len() != n_cols {
            return Err(PyValueError::new_err(
                "col_group length does not match n_cols",
            ));
        }
        for &g in cg {
            if g >= 0 && (g as usize) >= n_groups {
                return Err(PyValueError::new_err("col_group index out of bounds"));
            }
        }
    }

    let (constant, counts, group_all_one) = py.detach(|| {
        let (stored, nz, eq_min_max) = match (&indices_v, &data_v) {
            (IntSlice::I32(idx), ValSlice::F32(d)) => col_stats_typed(idx, d, n_cols),
            (IntSlice::I32(idx), ValSlice::F64(d)) => col_stats_typed(idx, d, n_cols),
            (IntSlice::I64(idx), ValSlice::F32(d)) => col_stats_typed(idx, d, n_cols),
            (IntSlice::I64(idx), ValSlice::F64(d)) => col_stats_typed(idx, d, n_cols),
        };

        let counts: Vec<i64> = match unknown_ref {
            Some(unk) => (0..n_cols)
                .map(|j| if unk[j] { stored[j] } else { nz[j] })
                .collect(),
            None => nz.clone(),
        };

        let n_rows_i64 = n_rows as i64;
        let constant: Vec<bool> = (0..n_cols)
            .map(|j| counts[j] == 0 || (stored[j] == n_rows_i64 && eq_min_max[j]))
            .collect();

        let mut group_all_one = vec![false; n_groups];
        if n_rows > 0 && n_groups > 0 {
            if let Some(cg) = col_group_ref {
                // Necessary condition: if every row has per_row == 1, total nonzeros in the
                // non-constant group must equal n_rows. Prunes ~99% of groups in O(n_cols).
                let mut grp_nz_sum = vec![0_i64; n_groups];
                for j in 0..n_cols {
                    let g = cg[j];
                    if g >= 0 && !constant[j] {
                        grp_nz_sum[g as usize] += nz[j];
                    }
                }
                let mut surviving = Vec::new();
                let mut grp_to_active = vec![-1_i32; n_groups];
                for (g, &tot) in grp_nz_sum.iter().enumerate() {
                    if tot == n_rows_i64 {
                        grp_to_active[g] = surviving.len() as i32;
                        surviving.push(g);
                    }
                }
                if !surviving.is_empty() {
                    let mut active_grp = vec![-1_i32; n_cols];
                    for j in 0..n_cols {
                        let g = cg[j];
                        if g >= 0 && !constant[j] {
                            active_grp[j] = grp_to_active[g as usize];
                        }
                    }
                    let k = surviving.len();
                    let active_ok = match (&indptr_v, &indices_v, &data_v) {
                        (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                        (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                            check_groups_all_one_typed(ip, idx, d, &active_grp, n_rows, k)
                        }
                    };
                    for (ag, &orig_g) in surviving.iter().enumerate() {
                        group_all_one[orig_g] = active_ok[ag];
                    }
                }
            }
        }

        (constant, counts, group_all_one)
    });

    Ok((
        PyArray1::from_vec(py, constant),
        PyArray1::from_vec(py, counts),
        PyArray1::from_vec(py, group_all_one),
    ))
}

#[inline(always)]
fn squash_robust(x: f64, med: f64, iqr: f64) -> f64 {
    let z = (x - med) / iqr;
    let z3 = z / 3.0;
    z / (1.0 + z3 * z3).sqrt()
}

#[cfg(target_arch = "x86_64")]
mod avx2_scale {
    use std::arch::x86_64::*;

    use super::{squash_robust, IdxVal};

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn squash_robust_pd(vx: __m256d, vmed: __m256d, viqr: __m256d) -> __m256d {
        let vone = _mm256_set1_pd(1.0);
        let vthree = _mm256_set1_pd(3.0);
        let vz = _mm256_div_pd(_mm256_sub_pd(vx, vmed), viqr);
        let vz3 = _mm256_div_pd(vz, vthree);
        let denom = _mm256_sqrt_pd(_mm256_fmadd_pd(vz3, vz3, vone));
        _mm256_div_pd(vz, denom)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn robust_scale_f32_avx2<I: IdxVal>(
        indices: &[I],
        src: &[f32],
        listed: &[bool],
        median: &[f64],
        iqr: &[f64],
        out: &mut [f64],
    ) {
        let n = src.len().min(indices.len()).min(out.len());
        let p_src = src.as_ptr();
        let p_out = out.as_mut_ptr();
        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let c0 = indices[i].as_usize();
            let c1 = indices[i + 1].as_usize();
            let c2 = indices[i + 2].as_usize();
            let c3 = indices[i + 3].as_usize();
            let l0 = u8::from(listed[c0]);
            let l1 = u8::from(listed[c1]);
            let l2 = u8::from(listed[c2]);
            let l3 = u8::from(listed[c3]);
            let mask = l0 | (l1 << 1) | (l2 << 2) | (l3 << 3);
            let vx = _mm256_cvtps_pd(_mm_loadu_ps(p_src.add(i)));
            if mask == 0 {
                _mm256_storeu_pd(p_out.add(i), vx);
            } else if mask == 0xF {
                let vmed = _mm256_set_pd(median[c3], median[c2], median[c1], median[c0]);
                let viqr = _mm256_set_pd(iqr[c3], iqr[c2], iqr[c1], iqr[c0]);
                _mm256_storeu_pd(p_out.add(i), squash_robust_pd(vx, vmed, viqr));
            } else {
                let mut lanes = [0.0_f64; 4];
                _mm256_storeu_pd(lanes.as_mut_ptr(), vx);
                let cs = [c0, c1, c2, c3];
                for lane in 0..4 {
                    let c = cs[lane];
                    if listed[c] {
                        lanes[lane] = squash_robust(lanes[lane], median[c], iqr[c]);
                    }
                }
                _mm256_storeu_pd(p_out.add(i), _mm256_loadu_pd(lanes.as_ptr()));
            }
            i += 4;
        }
        while i < n {
            let c = indices[i].as_usize();
            let v = f64::from(*p_src.add(i));
            *p_out.add(i) = if listed[c] {
                squash_robust(v, median[c], iqr[c])
            } else {
                v
            };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn robust_scale_f64_avx2<I: IdxVal>(
        indices: &[I],
        src: &[f64],
        listed: &[bool],
        median: &[f64],
        iqr: &[f64],
        out: &mut [f64],
    ) {
        let n = src.len().min(indices.len()).min(out.len());
        let p_src = src.as_ptr();
        let p_out = out.as_mut_ptr();
        let full = n & !3;
        let mut i = 0usize;
        while i < full {
            let c0 = indices[i].as_usize();
            let c1 = indices[i + 1].as_usize();
            let c2 = indices[i + 2].as_usize();
            let c3 = indices[i + 3].as_usize();
            let l0 = u8::from(listed[c0]);
            let l1 = u8::from(listed[c1]);
            let l2 = u8::from(listed[c2]);
            let l3 = u8::from(listed[c3]);
            let mask = l0 | (l1 << 1) | (l2 << 2) | (l3 << 3);
            let vx = _mm256_loadu_pd(p_src.add(i));
            if mask == 0 {
                _mm256_storeu_pd(p_out.add(i), vx);
            } else if mask == 0xF {
                let vmed = _mm256_set_pd(median[c3], median[c2], median[c1], median[c0]);
                let viqr = _mm256_set_pd(iqr[c3], iqr[c2], iqr[c1], iqr[c0]);
                _mm256_storeu_pd(p_out.add(i), squash_robust_pd(vx, vmed, viqr));
            } else {
                let mut lanes = [0.0_f64; 4];
                _mm256_storeu_pd(lanes.as_mut_ptr(), vx);
                let cs = [c0, c1, c2, c3];
                for lane in 0..4 {
                    let c = cs[lane];
                    if listed[c] {
                        lanes[lane] = squash_robust(lanes[lane], median[c], iqr[c]);
                    }
                }
                _mm256_storeu_pd(p_out.add(i), _mm256_loadu_pd(lanes.as_ptr()));
            }
            i += 4;
        }
        while i < n {
            let c = indices[i].as_usize();
            let v = *p_src.add(i);
            *p_out.add(i) = if listed[c] {
                squash_robust(v, median[c], iqr[c])
            } else {
                v
            };
            i += 1;
        }
    }
}

fn robust_scale_data_slice<I: IdxVal, V: ScalarVal>(
    indices: &[I],
    src: &[V],
    listed: &[bool],
    median: &[f64],
    iqr: &[f64],
    out: &mut [f64],
) {
    for ((&idx, &v), dst) in indices.iter().zip(src.iter()).zip(out.iter_mut()) {
        let c = idx.as_usize();
        let vf = v.to_f64();
        *dst = if listed[c] {
            squash_robust(vf, median[c], iqr[c])
        } else {
            vf
        };
    }
}

fn robust_scale_data_only(
    indices_v: &IntSlice<'_>,
    data_v: &ValSlice<'_>,
    listed: &[bool],
    median: &[f64],
    iqr: &[f64],
) -> Vec<f64> {
    let nnz = data_v.len();
    let mut out = vec![0.0_f64; nnz];
    let chunk_size = 65_536usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    macro_rules! dispatch_scale {
        ($idx:expr, $src:expr, $avx_fn:ident) => {{
            let run_chunk = |(chunk_i, out_chunk): (usize, &mut [f64])| {
                let s = chunk_i * chunk_size;
                let e = s + out_chunk.len();
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        avx2_scale::$avx_fn(&$idx[s..e], &$src[s..e], listed, median, iqr, out_chunk);
                    }
                    return;
                }
                robust_scale_data_slice(&$idx[s..e], &$src[s..e], listed, median, iqr, out_chunk);
            };
            if nnz >= PARALLEL_THRESHOLD {
                out.par_chunks_mut(chunk_size).enumerate().for_each(run_chunk);
            } else {
                out.chunks_mut(chunk_size).enumerate().for_each(run_chunk);
            }
        }};
    }

    match (indices_v, data_v) {
        (IntSlice::I32(idx), ValSlice::F32(src)) => dispatch_scale!(idx, src, robust_scale_f32_avx2),
        (IntSlice::I32(idx), ValSlice::F64(src)) => dispatch_scale!(idx, src, robust_scale_f64_avx2),
        (IntSlice::I64(idx), ValSlice::F32(src)) => dispatch_scale!(idx, src, robust_scale_f32_avx2),
        (IntSlice::I64(idx), ValSlice::F64(src)) => dispatch_scale!(idx, src, robust_scale_f64_avx2),
    }
    out
}

/// Count how many sorted `fill_cols` are already present in sorted `row_cols`.
#[inline(always)]
fn count_present_in_sorted_row<I: IdxVal>(row_cols: &[I], fill_cols: &[usize]) -> usize {
    let rlen = row_cols.len();
    let k = fill_cols.len();
    if rlen == 0 || k == 0 {
        return 0;
    }
    let fc_first = fill_cols[0];
    let fc_last = fill_cols[k - 1];
    if row_cols[0].as_usize() > fc_last || row_cols[rlen - 1].as_usize() < fc_first {
        return 0;
    }
    if k * 4 < rlen {
        let mut present = 0usize;
        let mut lo = 0usize;
        for &fc in fill_cols {
            let rem = &row_cols[lo..];
            match rem.binary_search_by_key(&fc, |c| c.as_usize()) {
                Ok(pos) => {
                    present += 1;
                    lo += pos + 1;
                }
                Err(pos) => {
                    lo += pos;
                }
            }
            if lo >= rlen {
                break;
            }
        }
        present
    } else {
        let mut present = 0usize;
        let mut p = 0usize;
        let mut f = 0usize;
        while p < rlen && f < k {
            let c = row_cols[p].as_usize();
            let fc = fill_cols[f];
            if c < fc {
                p += 1;
            } else if c == fc {
                present += 1;
                p += 1;
                f += 1;
            } else {
                f += 1;
            }
        }
        present
    }
}

#[allow(clippy::too_many_arguments)]
fn robust_scale_merge_typed<P: IdxVal, I: IdxVal, V: ScalarVal, O: IdxVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    listed: &[bool],
    median: &[f64],
    iqr: &[f64],
    fill_cols: &[usize],
    fill_vals: &[f64],
    out_indptr: &[usize],
    out_i: &mut [O],
    out_d: &mut [f64],
) {
    let n_rows = out_indptr.len() - 1;
    let new_nnz = out_indptr[n_rows];
    let k = fill_cols.len();

    let fill_range = |r0: usize, r1: usize, slice_i: &mut [O], slice_d: &mut [f64]| {
        let mut dst = 0usize;
        for r in r0..r1 {
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            let mut p = p0;
            let mut f = 0usize;
            while p < p1 && f < k {
                let c = indices[p].as_usize();
                let fc = fill_cols[f];
                if c < fc {
                    let v = data[p].to_f64();
                    slice_i[dst] = O::from_usize_checked(c);
                    slice_d[dst] = if listed[c] {
                        squash_robust(v, median[c], iqr[c])
                    } else {
                        v
                    };
                    dst += 1;
                    p += 1;
                } else if c == fc {
                    let v = data[p].to_f64();
                    slice_i[dst] = O::from_usize_checked(c);
                    slice_d[dst] = squash_robust(v, median[c], iqr[c]);
                    dst += 1;
                    p += 1;
                    f += 1;
                } else {
                    slice_i[dst] = O::from_usize_checked(fc);
                    slice_d[dst] = fill_vals[f];
                    dst += 1;
                    f += 1;
                }
            }
            while p < p1 {
                let c = indices[p].as_usize();
                let v = data[p].to_f64();
                slice_i[dst] = O::from_usize_checked(c);
                slice_d[dst] = if listed[c] {
                    squash_robust(v, median[c], iqr[c])
                } else {
                    v
                };
                dst += 1;
                p += 1;
            }
            while f < k {
                slice_i[dst] = O::from_usize_checked(fill_cols[f]);
                slice_d[dst] = fill_vals[f];
                dst += 1;
                f += 1;
            }
        }
    };

    if new_nnz >= PARALLEL_THRESHOLD && n_rows > 64 {
        let block_rows = (n_rows / 128).max(64);
        let mut tasks = Vec::new();
        let mut rem_i = out_i;
        let mut rem_d = out_d;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + block_rows).min(n_rows);
            let len = out_indptr[r1] - out_indptr[r0];
            let (hi, ti) = rem_i.split_at_mut(len);
            let (hd, td) = rem_d.split_at_mut(len);
            rem_i = ti;
            rem_d = td;
            tasks.push((r0, r1, hi, hd));
            r0 = r1;
        }
        tasks
            .into_par_iter()
            .for_each(|(r0, r1, si, sd)| fill_range(r0, r1, si, sd));
    } else {
        fill_range(0, n_rows, out_i, out_d);
    }
}

/// Robustly centre, scale, squash, and (when needed) insert transformed implicit zeros in CSR.
///
/// When `fill_cols` is empty, returns `(None, None, out_data)` so Python reuses `indptr`/`indices`
/// without copying them. When `fill_cols` is non-empty, merges missing entries in 2 parallel
/// passes directly in canonical sorted CSR order without any CSC/COO transpose.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn robust_scale_csr(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    listed: PyReadonlyArray1<'_, bool>,
    median: PyReadonlyArray1<'_, f64>,
    iqr: PyReadonlyArray1<'_, f64>,
    fill_cols: PyReadonlyArray1<'_, i64>,
    fill_vals: PyReadonlyArray1<'_, f64>,
    n_cols: usize,
) -> PyResult<RobustScaleOut> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let listed_s = cow_slice(&listed);
    let median_s = cow_slice(&median);
    let iqr_s = cow_slice(&iqr);
    let fill_cols_s = cow_slice(&fill_cols);
    let fill_vals_s = cow_slice(&fill_vals);

    let n_rows = indptr_v.len().saturating_sub(1);
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    if listed_s.len() != n_cols || median_s.len() != n_cols || iqr_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "listed, median, and iqr lengths must equal n_cols",
        ));
    }
    if fill_cols_s.len() != fill_vals_s.len() {
        return Err(PyValueError::new_err(
            "fill_cols and fill_vals lengths differ",
        ));
    }
    let mut fc_usize = Vec::with_capacity(fill_cols_s.len());
    for (idx, &c) in fill_cols_s.iter().enumerate() {
        if c < 0 || (c as usize) >= n_cols {
            return Err(PyValueError::new_err("fill_cols entry out of bounds"));
        }
        let cu = c as usize;
        if idx > 0 && cu <= fc_usize[idx - 1] {
            return Err(PyValueError::new_err(
                "fill_cols must be strictly increasing",
            ));
        }
        fc_usize.push(cu);
    }

    if fc_usize.is_empty() || n_rows == 0 {
        let out_data = py.detach(|| {
            robust_scale_data_only(&indices_v, &data_v, &listed_s, &median_s, &iqr_s)
        });
        return Ok((None, None, PyArray1::from_vec(py, out_data).into_any().unbind()));
    }

    let (use_i32, out_indptr, out_i32, out_i64, out_data) = py.detach(|| {
        let k = fc_usize.len();
        let mut row_lens = vec![0usize; n_rows];

        macro_rules! count_rows {
            ($ip:expr, $idx:expr) => {
                if data_v.len() >= PARALLEL_THRESHOLD && n_rows > 64 {
                    row_lens.par_iter_mut().enumerate().for_each(|(r, slot)| {
                        let p0 = $ip[r].as_usize();
                        let p1 = $ip[r + 1].as_usize();
                        let present = count_present_in_sorted_row(&$idx[p0..p1], &fc_usize);
                        *slot = (p1 - p0) + (k - present);
                    });
                } else {
                    for (r, slot) in row_lens.iter_mut().enumerate() {
                        let p0 = $ip[r].as_usize();
                        let p1 = $ip[r + 1].as_usize();
                        let present = count_present_in_sorted_row(&$idx[p0..p1], &fc_usize);
                        *slot = (p1 - p0) + (k - present);
                    }
                }
            };
        }

        match (&indptr_v, &indices_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx)) => count_rows!(ip, idx),
            (IntSlice::I64(ip), IntSlice::I32(idx)) => count_rows!(ip, idx),
            (IntSlice::I32(ip), IntSlice::I64(idx)) => count_rows!(ip, idx),
            (IntSlice::I64(ip), IntSlice::I64(idx)) => count_rows!(ip, idx),
        }

        let mut out_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &len) in row_lens.iter().enumerate() {
            acc += len;
            out_indptr[r + 1] = acc;
        }
        let new_nnz = acc;
        let use_i32 = new_nnz.max(n_cols) <= i32::MAX as usize;
        let mut out_data = vec![0.0_f64; new_nnz];

        macro_rules! merge_dispatch {
            ($out_i:expr) => {
                match (&indptr_v, &indices_v, &data_v) {
                    (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                        robust_scale_merge_typed(
                            ip, idx, d, &listed_s, &median_s, &iqr_s, &fc_usize, &fill_vals_s,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                }
            };
        }

        if use_i32 {
            let mut out_i32 = vec![0_i32; new_nnz];
            merge_dispatch!(&mut out_i32);
            (true, out_indptr, out_i32, Vec::new(), out_data)
        } else {
            let mut out_i64 = vec![0_i64; new_nnz];
            merge_dispatch!(&mut out_i64);
            (false, out_indptr, Vec::new(), out_i64, out_data)
        }
    });

    let (py_indptr, py_indices) = if use_i32 {
        let ip: Vec<i32> = out_indptr.into_iter().map(|v| v as i32).collect();
        (
            PyArray1::from_vec(py, ip).into_any().unbind(),
            PyArray1::from_vec(py, out_i32).into_any().unbind(),
        )
    } else {
        let ip: Vec<i64> = out_indptr.into_iter().map(|v| v as i64).collect();
        (
            PyArray1::from_vec(py, ip).into_any().unbind(),
            PyArray1::from_vec(py, out_i64).into_any().unbind(),
        )
    };
    let py_data = PyArray1::from_vec(py, out_data).into_any().unbind();
    Ok((Some(py_indptr), Some(py_indices), py_data))
}

/// Count how many missing fill entries + indicator entries will be inserted for a sorted row.
#[inline(always)]
fn count_impute_additions<I: IdxVal>(
    row_cols: &[I],
    fill_cols: &[usize],
    ind_cols: &[i64],
    total_missing_all: usize,
) -> usize {
    let rlen = row_cols.len();
    let k = fill_cols.len();
    if k == 0 {
        return 0;
    }
    if rlen == 0 {
        return total_missing_all;
    }
    let fc_first = fill_cols[0];
    let fc_last = fill_cols[k - 1];
    if row_cols[0].as_usize() > fc_last || row_cols[rlen - 1].as_usize() < fc_first {
        return total_missing_all;
    }
    let mut added = 0usize;
    if k * 4 < rlen {
        let mut lo = 0usize;
        for f in 0..k {
            let fc = fill_cols[f];
            let rem = &row_cols[lo..];
            match rem.binary_search_by_key(&fc, |c| c.as_usize()) {
                Ok(pos) => {
                    lo += pos + 1;
                }
                Err(pos) => {
                    added += 1 + usize::from(ind_cols[f] >= 0);
                    lo += pos;
                }
            }
            if lo >= rlen {
                for &ic in &ind_cols[(f + 1)..k] {
                    added += 1 + usize::from(ic >= 0);
                }
                break;
            }
        }
    } else {
        let mut p = 0usize;
        let mut f = 0usize;
        while p < rlen && f < k {
            let c = row_cols[p].as_usize();
            let fc = fill_cols[f];
            if c < fc {
                p += 1;
            } else if c == fc {
                p += 1;
                f += 1;
            } else {
                added += 1 + usize::from(ind_cols[f] >= 0);
                f += 1;
            }
        }
        while f < k {
            added += 1 + usize::from(ind_cols[f] >= 0);
            f += 1;
        }
    }
    added
}

#[allow(clippy::too_many_arguments)]
fn impute_merge_typed<P: IdxVal, I: IdxVal, V: ScalarVal, O: IdxVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    fill_cols: &[usize],
    fill_vals: &[f64],
    ind_cols: &[i64],
    inds_monotone: bool,
    out_indptr: &[usize],
    out_i: &mut [O],
    out_d: &mut [f64],
) {
    let n_rows = out_indptr.len() - 1;
    let new_nnz = out_indptr[n_rows];
    let k = fill_cols.len();

    let fill_range = |r0: usize, r1: usize, slice_i: &mut [O], slice_d: &mut [f64]| {
        let mut dst = 0usize;
        let mut row_inds: Vec<usize> = Vec::with_capacity(k);
        for r in r0..r1 {
            row_inds.clear();
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            let mut p = p0;
            let mut f = 0usize;
            while p < p1 && f < k {
                let c = indices[p].as_usize();
                let fc = fill_cols[f];
                if c < fc {
                    slice_i[dst] = O::from_usize_checked(c);
                    slice_d[dst] = data[p].to_f64();
                    dst += 1;
                    p += 1;
                } else if c == fc {
                    slice_i[dst] = O::from_usize_checked(c);
                    slice_d[dst] = data[p].to_f64();
                    dst += 1;
                    p += 1;
                    f += 1;
                } else {
                    slice_i[dst] = O::from_usize_checked(fc);
                    slice_d[dst] = fill_vals[f];
                    dst += 1;
                    let ic = ind_cols[f];
                    if ic >= 0 {
                        row_inds.push(ic as usize);
                    }
                    f += 1;
                }
            }
            while p < p1 {
                slice_i[dst] = O::from_usize_checked(indices[p].as_usize());
                slice_d[dst] = data[p].to_f64();
                dst += 1;
                p += 1;
            }
            while f < k {
                slice_i[dst] = O::from_usize_checked(fill_cols[f]);
                slice_d[dst] = fill_vals[f];
                dst += 1;
                let ic = ind_cols[f];
                if ic >= 0 {
                    row_inds.push(ic as usize);
                }
                f += 1;
            }
            if !row_inds.is_empty() {
                if !inds_monotone {
                    row_inds.sort_unstable();
                }
                for &ic in &row_inds {
                    slice_i[dst] = O::from_usize_checked(ic);
                    slice_d[dst] = 1.0;
                    dst += 1;
                }
            }
        }
    };

    if new_nnz >= PARALLEL_THRESHOLD && n_rows > 64 {
        let block_rows = (n_rows / 128).max(64);
        let mut tasks = Vec::new();
        let mut rem_i = out_i;
        let mut rem_d = out_d;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + block_rows).min(n_rows);
            let len = out_indptr[r1] - out_indptr[r0];
            let (hi, ti) = rem_i.split_at_mut(len);
            let (hd, td) = rem_d.split_at_mut(len);
            rem_i = ti;
            rem_d = td;
            tasks.push((r0, r1, hi, hd));
            r0 = r1;
        }
        tasks
            .into_par_iter()
            .for_each(|(r0, r1, si, sd)| fill_range(r0, r1, si, sd));
    } else {
        fill_range(0, n_rows, out_i, out_d);
    }
}

/// Zero-transpose CSR imputation + optional missingness indicator column append.
///
/// Fills absent entries of `fill_cols` with `fill_vals` (preserving explicit stored zeros)
/// and appends `1.0` in `ind_cols[f]` (>= `n_cols`) for each missing entry, emitting a
/// canonical sorted CSR directly in two parallel passes without CSC/COO/hstack.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn impute_csr(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    fill_cols: PyReadonlyArray1<'_, i64>,
    fill_vals: PyReadonlyArray1<'_, f64>,
    ind_cols: PyReadonlyArray1<'_, i64>,
    n_cols: usize,
    n_out_cols: usize,
) -> PyResult<CsrArraysOut> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let fill_cols_s = cow_slice(&fill_cols);
    let fill_vals_s = cow_slice(&fill_vals);
    let ind_cols_s = cow_slice(&ind_cols);

    let n_rows = indptr_v.len().saturating_sub(1);
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    let k = fill_cols_s.len();
    if fill_vals_s.len() != k || ind_cols_s.len() != k {
        return Err(PyValueError::new_err(
            "fill_cols, fill_vals, and ind_cols lengths must match",
        ));
    }
    if n_out_cols < n_cols {
        return Err(PyValueError::new_err("n_out_cols must be >= n_cols"));
    }
    let mut fc_usize = Vec::with_capacity(k);
    for (idx, &c) in fill_cols_s.iter().enumerate() {
        if c < 0 || (c as usize) >= n_cols {
            return Err(PyValueError::new_err("fill_cols entry out of bounds"));
        }
        let cu = c as usize;
        if idx > 0 && cu <= fc_usize[idx - 1] {
            return Err(PyValueError::new_err(
                "fill_cols must be strictly increasing",
            ));
        }
        fc_usize.push(cu);
    }
    let mut inds_monotone = true;
    let mut last_ind: i64 = -1;
    let mut total_missing_all = k;
    for &ic in ind_cols_s.iter() {
        if ic >= 0 {
            let icu = ic as usize;
            if icu < n_cols || icu >= n_out_cols {
                return Err(PyValueError::new_err("ind_cols entry out of bounds"));
            }
            if ic <= last_ind {
                inds_monotone = false;
            }
            last_ind = ic;
            total_missing_all += 1;
        }
    }

    let (use_i32, out_indptr, out_i32, out_i64, out_data) = py.detach(|| {
        let mut row_lens = vec![0usize; n_rows];

        macro_rules! count_rows {
            ($ip:expr, $idx:expr) => {
                if data_v.len() >= PARALLEL_THRESHOLD && n_rows > 64 {
                    row_lens.par_iter_mut().enumerate().for_each(|(r, slot)| {
                        let p0 = $ip[r].as_usize();
                        let p1 = $ip[r + 1].as_usize();
                        let added = count_impute_additions(
                            &$idx[p0..p1],
                            &fc_usize,
                            &ind_cols_s,
                            total_missing_all,
                        );
                        *slot = (p1 - p0) + added;
                    });
                } else {
                    for (r, slot) in row_lens.iter_mut().enumerate() {
                        let p0 = $ip[r].as_usize();
                        let p1 = $ip[r + 1].as_usize();
                        let added = count_impute_additions(
                            &$idx[p0..p1],
                            &fc_usize,
                            &ind_cols_s,
                            total_missing_all,
                        );
                        *slot = (p1 - p0) + added;
                    }
                }
            };
        }

        match (&indptr_v, &indices_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx)) => count_rows!(ip, idx),
            (IntSlice::I64(ip), IntSlice::I32(idx)) => count_rows!(ip, idx),
            (IntSlice::I32(ip), IntSlice::I64(idx)) => count_rows!(ip, idx),
            (IntSlice::I64(ip), IntSlice::I64(idx)) => count_rows!(ip, idx),
        }

        let mut out_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &len) in row_lens.iter().enumerate() {
            acc += len;
            out_indptr[r + 1] = acc;
        }
        let new_nnz = acc;
        let use_i32 = new_nnz.max(n_out_cols) <= i32::MAX as usize;
        let mut out_data = vec![0.0_f64; new_nnz];

        macro_rules! merge_dispatch {
            ($out_i:expr) => {
                match (&indptr_v, &indices_v, &data_v) {
                    (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                    (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                        impute_merge_typed(
                            ip, idx, d, &fc_usize, &fill_vals_s, &ind_cols_s, inds_monotone,
                            &out_indptr, $out_i, &mut out_data,
                        );
                    }
                }
            };
        }

        if use_i32 {
            let mut out_i32 = vec![0_i32; new_nnz];
            merge_dispatch!(&mut out_i32);
            (true, out_indptr, out_i32, Vec::new(), out_data)
        } else {
            let mut out_i64 = vec![0_i64; new_nnz];
            merge_dispatch!(&mut out_i64);
            (false, out_indptr, Vec::new(), out_i64, out_data)
        }
    });

    let (py_indptr, py_indices) = if use_i32 {
        let ip: Vec<i32> = out_indptr.into_iter().map(|v| v as i32).collect();
        (
            PyArray1::from_vec(py, ip).into_any().unbind(),
            PyArray1::from_vec(py, out_i32).into_any().unbind(),
        )
    } else {
        let ip: Vec<i64> = out_indptr.into_iter().map(|v| v as i64).collect();
        (
            PyArray1::from_vec(py, ip).into_any().unbind(),
            PyArray1::from_vec(py, out_i64).into_any().unbind(),
        )
    };
    let py_data = PyArray1::from_vec(py, out_data).into_any().unbind();
    Ok((py_indptr, py_indices, py_data))
}

#[inline]
fn signed_log1p(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else if v > 0.0 {
        v.ln_1p()
    } else {
        -(-v).ln_1p()
    }
}

/// Apply ``sign(x) * log1p(|x|)`` to CSR entries whose column has ``apply_mask[col] == true``.
/// Preserves exact sparsity pattern and input float precision (f32 / f64).
#[pyfunction]
pub(crate) fn log_transform_csr<'py>(
    py: Python<'py>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    apply_mask: PyReadonlyArray1<'_, bool>,
) -> PyResult<Py<PyAny>> {
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let mask_s = cow_slice(&apply_mask);
    let nnz = data_v.len();
    if indices_v.len() != nnz {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    let n_cols = mask_s.len();
    match &data_v {
        ValSlice::F32(src) => {
            let src_s = src.as_ref();
            let out = py.detach(|| {
                let mut out = vec![0.0_f32; nnz];
                if nnz >= PARALLEL_THRESHOLD {
                    match &indices_v {
                        IntSlice::I32(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let c = idx[i] as usize;
                                let v = src_s[i];
                                *slot = if c < n_cols && mask_s[c] {
                                    signed_log1p(f64::from(v)) as f32
                                } else {
                                    v
                                };
                            });
                        }
                        IntSlice::I64(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let c = idx[i] as usize;
                                let v = src_s[i];
                                *slot = if c < n_cols && mask_s[c] {
                                    signed_log1p(f64::from(v)) as f32
                                } else {
                                    v
                                };
                            });
                        }
                    }
                } else {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let c = indices_v.get_usize(i);
                        let v = src_s[i];
                        *slot = if c < n_cols && mask_s[c] {
                            signed_log1p(f64::from(v)) as f32
                        } else {
                            v
                        };
                    }
                }
                out
            });
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
        ValSlice::F64(src) => {
            let src_s = src.as_ref();
            let out = py.detach(|| {
                let mut out = vec![0.0_f64; nnz];
                if nnz >= PARALLEL_THRESHOLD {
                    match &indices_v {
                        IntSlice::I32(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let c = idx[i] as usize;
                                let v = src_s[i];
                                *slot = if c < n_cols && mask_s[c] {
                                    signed_log1p(v)
                                } else {
                                    v
                                };
                            });
                        }
                        IntSlice::I64(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let c = idx[i] as usize;
                                let v = src_s[i];
                                *slot = if c < n_cols && mask_s[c] {
                                    signed_log1p(v)
                                } else {
                                    v
                                };
                            });
                        }
                    }
                } else {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let c = indices_v.get_usize(i);
                        let v = src_s[i];
                        *slot = if c < n_cols && mask_s[c] {
                            signed_log1p(v)
                        } else {
                            v
                        };
                    }
                }
                out
            });
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
    }
}
