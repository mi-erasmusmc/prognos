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

const PLE_EPS: f64 = 1e-7;

trait OutVal: Copy + Send + Sync {
    const ONE: Self;
    fn from_f64(v: f64) -> Self;
}

impl OutVal for f32 {
    const ONE: Self = 1.0_f32;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl OutVal for f64 {
    const ONE: Self = 1.0_f64;

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
}

type SplineFitOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

type PresenceStatsChunk = (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>);

fn presence_stats_typed<I: IdxVal, V: ScalarVal>(
    indices: &[I],
    data: &[V],
    candidate_kind: &[u8],
    n_cols: usize,
) -> (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>) {
    let nnz = data.len();
    const MAX_CHUNK: usize = 512_000;

    let scan_chunk = |start: usize, end: usize| -> PresenceStatsChunk {
        let mut stored = vec![0_u32; n_cols];
        let mut nz = vec![0_u32; n_cols];
        let mut low = vec![f64::INFINITY; n_cols];
        let mut high = vec![f64::NEG_INFINITY; n_cols];
        for (&idx, &val) in indices[start..end].iter().zip(data[start..end].iter()) {
            let c = idx.as_usize();
            let kind = candidate_kind[c];
            if kind == 0 {
                continue;
            }
            stored[c] += 1;
            if kind == 1 {
                let vf = val.to_f64();
                if vf.is_finite() && vf != 0.0 {
                    nz[c] += 1;
                    if vf < low[c] {
                        low[c] = vf;
                    }
                    if vf > high[c] {
                        high[c] = vf;
                    }
                }
            }
        }
        (stored, nz, low, high)
    };

    if nnz >= 200_000 && n_cols > 0 && n_cols <= 2_000_000 {
        let bytes_per_worker = n_cols * 24;
        let max_by_mem = (64_000_000 / bytes_per_worker.max(1)).max(1);
        let n_threads = crate::simd::mem_bound_workers(32).min(max_by_mem);
        let step = (nnz.div_ceil(n_threads)).clamp(32_768, MAX_CHUNK);
        let ranges: Vec<(usize, usize)> = (0..nnz)
            .step_by(step)
            .map(|s| (s, (s + step).min(nnz)))
            .collect();
        let parts: Vec<PresenceStatsChunk> = ranges
            .into_par_iter()
            .map(|(s, e)| scan_chunk(s, e))
            .collect();
        let mut stored = vec![0_i64; n_cols];
        let mut nz = vec![0_i64; n_cols];
        let mut low = vec![f64::INFINITY; n_cols];
        let mut high = vec![f64::NEG_INFINITY; n_cols];
        for (ps, pnz, plo, phi) in parts {
            for j in 0..n_cols {
                if candidate_kind[j] == 0 {
                    continue;
                }
                stored[j] += i64::from(ps[j]);
                nz[j] += i64::from(pnz[j]);
                if plo[j] < low[j] {
                    low[j] = plo[j];
                }
                if phi[j] > high[j] {
                    high[j] = phi[j];
                }
            }
        }
        (stored, nz, low, high)
    } else {
        let mut stored = vec![0_i64; n_cols];
        let mut nz = vec![0_i64; n_cols];
        let mut low = vec![f64::INFINITY; n_cols];
        let mut high = vec![f64::NEG_INFINITY; n_cols];
        for (&idx, &val) in indices.iter().zip(data.iter()) {
            let c = idx.as_usize();
            let kind = candidate_kind[c];
            if kind == 0 {
                continue;
            }
            stored[c] += 1;
            if kind == 1 {
                let vf = val.to_f64();
                if vf.is_finite() && vf != 0.0 {
                    nz[c] += 1;
                    if vf < low[c] {
                        low[c] = vf;
                    }
                    if vf > high[c] {
                        high[c] = vf;
                    }
                }
            }
        }
        (stored, nz, low, high)
    }
}

/// Select columns that warrant binary presence (`1`: counts with >= 2 distinct non-zero
/// values and `0 < nz < n_rows`) or recorded (`2`: unknown-absence columns with
/// `0 < stored < n_rows`) indicators in a single parallel zero-transpose CSR scan.
#[pyfunction]
pub(crate) fn fit_presence_indicators_csr<'py>(
    py: Python<'py>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    n_rows: usize,
    n_cols: usize,
    candidate_kind: PyReadonlyArray1<'_, u8>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let kind_s = cow_slice(&candidate_kind);

    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    if kind_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "candidate_kind length does not match n_cols",
        ));
    }

    let selected = py.detach(|| {
        if n_rows == 0 || n_cols == 0 {
            return vec![0_u8; n_cols];
        }
        let (stored, nz, low, high) = match (&indices_v, &data_v) {
            (IntSlice::I32(idx), ValSlice::F32(d)) => presence_stats_typed(idx, d, &kind_s, n_cols),
            (IntSlice::I32(idx), ValSlice::F64(d)) => presence_stats_typed(idx, d, &kind_s, n_cols),
            (IntSlice::I64(idx), ValSlice::F32(d)) => presence_stats_typed(idx, d, &kind_s, n_cols),
            (IntSlice::I64(idx), ValSlice::F64(d)) => presence_stats_typed(idx, d, &kind_s, n_cols),
        };
        let n_rows_i64 = n_rows as i64;
        (0..n_cols)
            .map(|j| match kind_s[j] {
                1 => {
                    if nz[j] > 0 && nz[j] < n_rows_i64 && low[j] < high[j] {
                        1_u8
                    } else {
                        0_u8
                    }
                }
                2 => {
                    if stored[j] > 0 && stored[j] < n_rows_i64 {
                        2_u8
                    } else {
                        0_u8
                    }
                }
                _ => 0_u8,
            })
            .collect()
    });
    Ok(PyArray1::from_vec(py, selected))
}

#[allow(clippy::too_many_arguments)]
fn apply_presence_typed<P: IdxVal, I: IdxVal, V: ScalarVal + OutVal, O: IdxVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    col_map: &[i32],
    ind_cols: &[usize],
    emit_on_zero: &[bool],
    inds_monotone: bool,
    out_indptr: &[usize],
    out_i: &mut [O],
    out_d: &mut [V],
) {
    let n_rows = out_indptr.len() - 1;
    let new_nnz = out_indptr[n_rows];

    let fill_range = |r0: usize, r1: usize, slice_i: &mut [O], slice_d: &mut [V]| {
        let mut dst = 0usize;
        let mut row_inds: Vec<usize> = Vec::new();
        for r in r0..r1 {
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            if inds_monotone {
                for p in p0..p1 {
                    slice_i[dst] = O::from_usize_checked(indices[p].as_usize());
                    slice_d[dst] = data[p];
                    dst += 1;
                }
                for p in p0..p1 {
                    let c = indices[p].as_usize();
                    let m = col_map[c];
                    if m >= 0 {
                        let mu = m as usize;
                        if emit_on_zero[mu] || (!data[p].is_nan_val() && data[p].is_nonzero()) {
                            slice_i[dst] = O::from_usize_checked(ind_cols[mu]);
                            slice_d[dst] = V::ONE;
                            dst += 1;
                        }
                    }
                }
            } else {
                row_inds.clear();
                for p in p0..p1 {
                    let c = indices[p].as_usize();
                    let v = data[p];
                    slice_i[dst] = O::from_usize_checked(c);
                    slice_d[dst] = v;
                    dst += 1;
                    let m = col_map[c];
                    if m >= 0 {
                        let mu = m as usize;
                        if emit_on_zero[mu] || (!v.is_nan_val() && v.is_nonzero()) {
                            row_inds.push(ind_cols[mu]);
                        }
                    }
                }
                if !row_inds.is_empty() {
                    row_inds.sort_unstable();
                    for &ic in &row_inds {
                        slice_i[dst] = O::from_usize_checked(ic);
                        slice_d[dst] = V::ONE;
                        dst += 1;
                    }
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

/// Zero-transpose CSR binary presence/recorded indicator column append.
///
/// Copies every stored input entry verbatim and appends `1.0` at `ind_cols[m]` for each
/// matching `src_cols[m]` entry (always when `emit_on_zero[m]` is true, else when non-zero),
/// emitting a canonical sorted CSR preserving the input float dtype (f32 / f64).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_presence_indicators_csr(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    src_cols: PyReadonlyArray1<'_, i64>,
    ind_cols: PyReadonlyArray1<'_, i64>,
    emit_on_zero: PyReadonlyArray1<'_, bool>,
    n_cols: usize,
    n_out_cols: usize,
) -> PyResult<CsrArraysOut> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let src_cols_s = cow_slice(&src_cols);
    let ind_cols_s = cow_slice(&ind_cols);
    let emit_zero_s = cow_slice(&emit_on_zero);

    let n_rows = indptr_v.len().saturating_sub(1);
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    let k = src_cols_s.len();
    if ind_cols_s.len() != k || emit_zero_s.len() != k {
        return Err(PyValueError::new_err(
            "src_cols, ind_cols, and emit_on_zero lengths must match",
        ));
    }
    if n_out_cols < n_cols {
        return Err(PyValueError::new_err("n_out_cols must be >= n_cols"));
    }
    let mut col_map = vec![-1_i32; n_cols];
    let mut ind_usize = Vec::with_capacity(k);
    for m in 0..k {
        let sc = src_cols_s[m];
        let ic = ind_cols_s[m];
        if sc < 0 || (sc as usize) >= n_cols {
            return Err(PyValueError::new_err("src_cols entry out of bounds"));
        }
        if ic < 0 || (ic as usize) < n_cols || (ic as usize) >= n_out_cols {
            return Err(PyValueError::new_err("ind_cols entry out of bounds"));
        }
        let scu = sc as usize;
        if col_map[scu] >= 0 {
            return Err(PyValueError::new_err("src_cols entries must be unique"));
        }
        col_map[scu] = m as i32;
        ind_usize.push(ic as usize);
    }
    // Check if ind_cols is strictly increasing when visited in ascending src_col order.
    let mut inds_monotone = true;
    let mut prev_ic: Option<usize> = None;
    for &m in &col_map {
        if m >= 0 {
            let ic = ind_usize[m as usize];
            if let Some(p) = prev_ic {
                if ic <= p {
                    inds_monotone = false;
                    break;
                }
            }
            prev_ic = Some(ic);
        }
    }

    let is_f32 = matches!(data_v, ValSlice::F32(_));
    let (use_i32, out_indptr, out_i32, out_i64, out_f32, out_f64) = py.detach(|| {
        let mut row_lens = vec![0usize; n_rows];

        macro_rules! count_rows {
            ($ip:expr, $idx:expr, $d:expr) => {{
                let count_one = |r: usize| -> usize {
                    let p0 = $ip[r].as_usize();
                    let p1 = $ip[r + 1].as_usize();
                    let mut added = 0usize;
                    for p in p0..p1 {
                        let m = col_map[$idx[p].as_usize()];
                        if m >= 0 {
                            let mu = m as usize;
                            if emit_zero_s[mu] || (!$d[p].is_nan_val() && $d[p].is_nonzero()) {
                                added += 1;
                            }
                        }
                    }
                    (p1 - p0) + added
                };
                if data_v.len() >= PARALLEL_THRESHOLD && n_rows > 64 {
                    row_lens
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(r, slot)| *slot = count_one(r));
                } else {
                    for (r, slot) in row_lens.iter_mut().enumerate() {
                        *slot = count_one(r);
                    }
                }
            }};
        }

        match (&indptr_v, &indices_v, &data_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
        }

        let mut out_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &len) in row_lens.iter().enumerate() {
            acc += len;
            out_indptr[r + 1] = acc;
        }
        let new_nnz = acc;
        let use_i32 = new_nnz.max(n_out_cols) <= i32::MAX as usize;

        macro_rules! dispatch_fill {
            ($out_i:expr, $out_d:expr, $d:expr) => {
                match (&indptr_v, &indices_v) {
                    (IntSlice::I32(ip), IntSlice::I32(idx)) => apply_presence_typed(
                        ip,
                        idx,
                        $d,
                        &col_map,
                        &ind_usize,
                        &emit_zero_s,
                        inds_monotone,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I64(ip), IntSlice::I32(idx)) => apply_presence_typed(
                        ip,
                        idx,
                        $d,
                        &col_map,
                        &ind_usize,
                        &emit_zero_s,
                        inds_monotone,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I32(ip), IntSlice::I64(idx)) => apply_presence_typed(
                        ip,
                        idx,
                        $d,
                        &col_map,
                        &ind_usize,
                        &emit_zero_s,
                        inds_monotone,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I64(ip), IntSlice::I64(idx)) => apply_presence_typed(
                        ip,
                        idx,
                        $d,
                        &col_map,
                        &ind_usize,
                        &emit_zero_s,
                        inds_monotone,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                }
            };
        }

        match &data_v {
            ValSlice::F32(d) => {
                let mut out_f32 = vec![0.0_f32; new_nnz];
                if use_i32 {
                    let mut out_i32 = vec![0_i32; new_nnz];
                    dispatch_fill!(&mut out_i32, &mut out_f32, d);
                    (true, out_indptr, out_i32, Vec::new(), out_f32, Vec::new())
                } else {
                    let mut out_i64 = vec![0_i64; new_nnz];
                    dispatch_fill!(&mut out_i64, &mut out_f32, d);
                    (false, out_indptr, Vec::new(), out_i64, out_f32, Vec::new())
                }
            }
            ValSlice::F64(d) => {
                let mut out_f64 = vec![0.0_f64; new_nnz];
                if use_i32 {
                    let mut out_i32 = vec![0_i32; new_nnz];
                    dispatch_fill!(&mut out_i32, &mut out_f64, d);
                    (true, out_indptr, out_i32, Vec::new(), Vec::new(), out_f64)
                } else {
                    let mut out_i64 = vec![0_i64; new_nnz];
                    dispatch_fill!(&mut out_i64, &mut out_f64, d);
                    (false, out_indptr, Vec::new(), out_i64, Vec::new(), out_f64)
                }
            }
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
    let py_data = if is_f32 {
        PyArray1::from_vec(py, out_f32).into_any().unbind()
    } else {
        PyArray1::from_vec(py, out_f64).into_any().unbind()
    };
    Ok((py_indptr, py_indices, py_data))
}

#[inline(always)]
fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n >= 1);
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

#[inline(always)]
fn eval_ple_bin(x: f64, lo: f64, hi: f64, inv_w: f64, med_b: f64) -> f64 {
    let p = if x <= lo {
        0.0
    } else if x >= hi {
        1.0
    } else {
        (x - lo) * inv_w
    };
    p - med_b
}

#[allow(clippy::too_many_arguments)]
fn fit_splines_typed<I: IdxVal, V: ScalarVal>(
    indices: &[I],
    data: &[V],
    n_rows: usize,
    col_to_cand: &[i32],
    cand_cols: &[usize],
    cand_mmz: &[bool],
    bins: usize,
    min_observations: usize,
    q_low: f64,
    q_high: f64,
) -> (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>) {
    let k = cand_cols.len();
    if k == 0 || n_rows == 0 || data.is_empty() {
        return (Vec::new(), vec![0_i64], Vec::new(), Vec::new());
    }

    // Pass 1: count stored / finite / finite-nonzero entries per candidate column.
    let mut stored_cnt = vec![0usize; k];
    let mut finite_cnt = vec![0usize; k];
    let mut finite_nz_cnt = vec![0usize; k];
    for (&idx, &val) in indices.iter().zip(data.iter()) {
        let c = col_to_cand[idx.as_usize()];
        if c >= 0 {
            let cu = c as usize;
            stored_cnt[cu] += 1;
            let vf = val.to_f64();
            if vf.is_finite() {
                finite_cnt[cu] += 1;
                if vf != 0.0 {
                    finite_nz_cnt[cu] += 1;
                }
            }
        }
    }

    let mut surv_cand: Vec<usize> = Vec::new();
    let mut surv_sparse_mmz: Vec<bool> = Vec::new();
    let mut cand_to_surv = vec![-1_i32; k];
    let mut bucket_offsets: Vec<usize> = vec![0];
    for c in 0..k {
        let sparse_mmz = cand_mmz[c] && stored_cnt[c] < n_rows;
        let need = if sparse_mmz {
            finite_nz_cnt[c]
        } else {
            finite_cnt[c]
        };
        if need >= min_observations {
            cand_to_surv[c] = surv_cand.len() as i32;
            surv_cand.push(c);
            surv_sparse_mmz.push(sparse_mmz);
            bucket_offsets.push(*bucket_offsets.last().unwrap() + need);
        }
    }
    let n_surv = surv_cand.len();
    if n_surv == 0 {
        return (Vec::new(), vec![0_i64], Vec::new(), Vec::new());
    }

    // Pass 2: scatter surviving candidate values into contiguous per-column buckets.
    let total_vals = *bucket_offsets.last().unwrap();
    let mut buckets = vec![0.0_f64; total_vals];
    let mut write_pos: Vec<usize> = bucket_offsets[..n_surv].to_vec();
    for (&idx, &val) in indices.iter().zip(data.iter()) {
        let c = col_to_cand[idx.as_usize()];
        if c >= 0 {
            let s = cand_to_surv[c as usize];
            if s >= 0 {
                let vf = val.to_f64();
                let su = s as usize;
                if vf.is_finite() && (!surv_sparse_mmz[su] || vf != 0.0) {
                    let dst = write_pos[su];
                    buckets[dst] = vf;
                    write_pos[su] = dst + 1;
                }
            }
        }
    }

    // Split buckets into disjoint mutable slices for parallel per-column sort & quantiles.
    let mut slices: Vec<(usize, bool, &mut [f64])> = Vec::with_capacity(n_surv);
    let mut rem = buckets.as_mut_slice();
    for s in 0..n_surv {
        let len = bucket_offsets[s + 1] - bucket_offsets[s];
        let (head, tail) = rem.split_at_mut(len);
        rem = tail;
        slices.push((surv_cand[s], surv_sparse_mmz[s], head));
    }

    let fit_one = |(c, sparse_mmz, vals): (usize, bool, &mut [f64])| -> Option<(i64, Vec<f64>, f64)> {
        vals.sort_unstable_by(f64::total_cmp);
        let n = vals.len();
        if n < 2 {
            return None;
        }
        let mut raw_edges: Vec<f64> = Vec::with_capacity(bins + 1);
        let center: f64;
        if sparse_mmz {
            center = 0.0;
            let min_v = vals[0];
            let max_v = vals[n - 1];
            if min_v > 0.0 {
                raw_edges.push(0.0);
                let denom = (bins - 1) as f64;
                for i in 0..bins {
                    let p = q_low + (q_high - q_low) * (i as f64) / denom;
                    raw_edges.push(quantile_sorted(vals, p));
                }
            } else if max_v < 0.0 {
                let denom = (bins - 1) as f64;
                for i in 0..bins {
                    let p = q_low + (q_high - q_low) * (i as f64) / denom;
                    raw_edges.push(quantile_sorted(vals, p));
                }
                raw_edges.push(0.0);
            } else {
                let denom = bins as f64;
                for i in 0..=bins {
                    let p = q_low + (q_high - q_low) * (i as f64) / denom;
                    raw_edges.push(quantile_sorted(vals, p));
                }
            }
        } else {
            center = quantile_sorted(vals, 0.5);
            let denom = bins as f64;
            for i in 0..=bins {
                let p = q_low + (q_high - q_low) * (i as f64) / denom;
                raw_edges.push(quantile_sorted(vals, p));
            }
        }
        let mut uniq: Vec<f64> = Vec::with_capacity(raw_edges.len());
        for &e in &raw_edges {
            if let Some(&prev) = uniq.last() {
                let scale = e.abs().max(prev.abs()).max(1e-30);
                if e - prev > 1e-12 * scale {
                    uniq.push(e);
                }
            } else {
                uniq.push(e);
            }
        }
        if uniq.len() < 3 {
            return None;
        }
        Some((cand_cols[c] as i64, uniq, center))
    };

    let results: Vec<Option<(i64, Vec<f64>, f64)>> =
        if total_vals >= PARALLEL_THRESHOLD && n_surv > 1 {
            slices.into_par_iter().map(fit_one).collect()
        } else {
            slices.into_iter().map(fit_one).collect()
        };

    let mut fitted_cols: Vec<i64> = Vec::new();
    let mut edge_offsets: Vec<i64> = vec![0];
    let mut edges: Vec<f64> = Vec::new();
    let mut centers: Vec<f64> = Vec::new();
    for item in results.into_iter().flatten() {
        let (col, uniq, center) = item;
        fitted_cols.push(col);
        edges.extend_from_slice(&uniq);
        edge_offsets.push(edges.len() as i64);
        centers.push(center);
    }
    (fitted_cols, edge_offsets, edges, centers)
}

/// Fit centred quantile piecewise-linear (PLE) knots and centres on selected CSR columns.
///
/// Gathers only surviving candidate columns (zero full-matrix transpose) and sorts them
/// in parallel with Rayon. Returns `(fitted_cols, edge_offsets, edges, centers)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_quantile_splines_csr<'py>(
    py: Python<'py>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    n_rows: usize,
    n_cols: usize,
    candidate_cols: PyReadonlyArray1<'_, i64>,
    missing_means_zero: PyReadonlyArray1<'_, bool>,
    bins: usize,
    min_observations: usize,
    q_low: f64,
    q_high: f64,
) -> PyResult<SplineFitOut<'py>> {
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let cand_s = cow_slice(&candidate_cols);
    let mmz_s = cow_slice(&missing_means_zero);

    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    let k = cand_s.len();
    if mmz_s.len() != k {
        return Err(PyValueError::new_err(
            "candidate_cols and missing_means_zero lengths must match",
        ));
    }
    if bins < 2 {
        return Err(PyValueError::new_err("bins must be >= 2"));
    }
    if min_observations < 2 {
        return Err(PyValueError::new_err("min_observations must be >= 2"));
    }
    if !q_low.is_finite() || !q_high.is_finite() || q_low < 0.0 || q_high > 1.0 || q_low >= q_high
    {
        return Err(PyValueError::new_err(
            "quantile_range must satisfy 0.0 <= q_low < q_high <= 1.0",
        ));
    }
    let mut col_to_cand = vec![-1_i32; n_cols];
    let mut cand_usize = Vec::with_capacity(k);
    for (pos, &c) in cand_s.iter().enumerate() {
        if c < 0 || (c as usize) >= n_cols {
            return Err(PyValueError::new_err("candidate_cols entry out of bounds"));
        }
        let cu = c as usize;
        if col_to_cand[cu] >= 0 {
            return Err(PyValueError::new_err(
                "candidate_cols entries must be unique",
            ));
        }
        col_to_cand[cu] = pos as i32;
        cand_usize.push(cu);
    }

    let (fitted_cols, edge_offsets, edges, centers) = py.detach(|| match (&indices_v, &data_v) {
        (IntSlice::I32(idx), ValSlice::F32(d)) => fit_splines_typed(
            idx,
            d,
            n_rows,
            &col_to_cand,
            &cand_usize,
            &mmz_s,
            bins,
            min_observations,
            q_low,
            q_high,
        ),
        (IntSlice::I32(idx), ValSlice::F64(d)) => fit_splines_typed(
            idx,
            d,
            n_rows,
            &col_to_cand,
            &cand_usize,
            &mmz_s,
            bins,
            min_observations,
            q_low,
            q_high,
        ),
        (IntSlice::I64(idx), ValSlice::F32(d)) => fit_splines_typed(
            idx,
            d,
            n_rows,
            &col_to_cand,
            &cand_usize,
            &mmz_s,
            bins,
            min_observations,
            q_low,
            q_high,
        ),
        (IntSlice::I64(idx), ValSlice::F64(d)) => fit_splines_typed(
            idx,
            d,
            n_rows,
            &col_to_cand,
            &cand_usize,
            &mmz_s,
            bins,
            min_observations,
            q_low,
            q_high,
        ),
    });

    Ok((
        PyArray1::from_vec(py, fitted_cols),
        PyArray1::from_vec(py, edge_offsets),
        PyArray1::from_vec(py, edges),
        PyArray1::from_vec(py, centers),
    ))
}

struct CompiledSplines {
    col_to_spline: Vec<i32>,
    edge_offsets: Vec<usize>,
    edges: Vec<f64>,
    bin_offsets: Vec<usize>,
    inv_widths: Vec<f64>,
    ple_med: Vec<f64>,
    out_col_starts: Vec<usize>,
    splines_monotone: bool,
    // Rare dense mmz=True with center != 0: sorted by src_col
    zero_src_cols: Vec<usize>,
    zero_offsets: Vec<usize>,
    zero_out_cols: Vec<usize>,
    zero_vals: Vec<f64>,
}

impl CompiledSplines {
    #[inline(always)]
    fn count_value_bins(&self, s: usize, x: f64) -> usize {
        if x.is_nan() {
            return 0;
        }
        let e0 = self.edge_offsets[s];
        let b0 = self.bin_offsets[s];
        let n_bins = self.bin_offsets[s + 1] - b0;
        let mut cnt = 0usize;
        for b in 0..n_bins {
            let z = eval_ple_bin(
                x,
                self.edges[e0 + b],
                self.edges[e0 + b + 1],
                self.inv_widths[b0 + b],
                self.ple_med[b0 + b],
            );
            if z.abs() > PLE_EPS {
                cnt += 1;
            }
        }
        cnt
    }

    #[inline(always)]
    fn count_absent_zeros<I: IdxVal>(&self, row_cols: &[I]) -> usize {
        let k = self.zero_src_cols.len();
        if k == 0 {
            return 0;
        }
        let rlen = row_cols.len();
        if rlen == 0 {
            return self.zero_out_cols.len();
        }
        let mut added = 0usize;
        let mut lo = 0usize;
        for f in 0..k {
            let fc = self.zero_src_cols[f];
            let rem = &row_cols[lo..];
            match rem.binary_search_by_key(&fc, |c| c.as_usize()) {
                Ok(pos) => {
                    lo += pos + 1;
                }
                Err(pos) => {
                    added += self.zero_offsets[f + 1] - self.zero_offsets[f];
                    lo += pos;
                }
            }
            if lo >= rlen {
                added += self.zero_offsets[k] - self.zero_offsets[f + 1];
                break;
            }
        }
        added
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_splines_typed<P: IdxVal, I: IdxVal, V: ScalarVal + OutVal, O: IdxVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    compiled: &CompiledSplines,
    old_to_new: &[i32],
    keep_all_orig: bool,
    out_indptr: &[usize],
    out_i: &mut [O],
    out_d: &mut [V],
) {
    let n_rows = out_indptr.len() - 1;
    let new_nnz = out_indptr[n_rows];
    let fast_append = compiled.splines_monotone && compiled.zero_src_cols.is_empty();

    let fill_range = |r0: usize, r1: usize, slice_i: &mut [O], slice_d: &mut [V]| {
        let mut dst = 0usize;
        let mut row_bins: Vec<(usize, f64)> = Vec::new();
        for r in r0..r1 {
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            // 1. Emit kept original entries in strictly increasing column order.
            if keep_all_orig {
                for p in p0..p1 {
                    slice_i[dst] = O::from_usize_checked(indices[p].as_usize());
                    slice_d[dst] = data[p];
                    dst += 1;
                }
            } else {
                for p in p0..p1 {
                    let nc = old_to_new[indices[p].as_usize()];
                    if nc >= 0 {
                        slice_i[dst] = O::from_usize_checked(nc as usize);
                        slice_d[dst] = data[p];
                        dst += 1;
                    }
                }
            }
            // 2. Emit spline bin entries (>= n_kept_orig).
            if fast_append {
                for p in p0..p1 {
                    let s = compiled.col_to_spline[indices[p].as_usize()];
                    if s >= 0 {
                        let x = data[p].to_f64();
                        if x.is_nan() {
                            continue;
                        }
                        let su = s as usize;
                        let e0 = compiled.edge_offsets[su];
                        let b0 = compiled.bin_offsets[su];
                        let n_bins = compiled.bin_offsets[su + 1] - b0;
                        let col_start = compiled.out_col_starts[su];
                        for b in 0..n_bins {
                            let z = eval_ple_bin(
                                x,
                                compiled.edges[e0 + b],
                                compiled.edges[e0 + b + 1],
                                compiled.inv_widths[b0 + b],
                                compiled.ple_med[b0 + b],
                            );
                            if z.abs() > PLE_EPS {
                                slice_i[dst] = O::from_usize_checked(col_start + b);
                                slice_d[dst] = V::from_f64(z);
                                dst += 1;
                            }
                        }
                    }
                }
            } else {
                row_bins.clear();
                for p in p0..p1 {
                    let s = compiled.col_to_spline[indices[p].as_usize()];
                    if s >= 0 {
                        let x = data[p].to_f64();
                        if x.is_nan() {
                            continue;
                        }
                        let su = s as usize;
                        let e0 = compiled.edge_offsets[su];
                        let b0 = compiled.bin_offsets[su];
                        let n_bins = compiled.bin_offsets[su + 1] - b0;
                        let col_start = compiled.out_col_starts[su];
                        for b in 0..n_bins {
                            let z = eval_ple_bin(
                                x,
                                compiled.edges[e0 + b],
                                compiled.edges[e0 + b + 1],
                                compiled.inv_widths[b0 + b],
                                compiled.ple_med[b0 + b],
                            );
                            if z.abs() > PLE_EPS {
                                row_bins.push((col_start + b, z));
                            }
                        }
                    }
                }
                if !compiled.zero_src_cols.is_empty() {
                    let row_cols = &indices[p0..p1];
                    let mut lo = 0usize;
                    let k = compiled.zero_src_cols.len();
                    for f in 0..k {
                        let fc = compiled.zero_src_cols[f];
                        let rem = &row_cols[lo..];
                        match rem.binary_search_by_key(&fc, |c| c.as_usize()) {
                            Ok(pos) => {
                                lo += pos + 1;
                            }
                            Err(pos) => {
                                let z0 = compiled.zero_offsets[f];
                                let z1 = compiled.zero_offsets[f + 1];
                                for zi in z0..z1 {
                                    row_bins
                                        .push((compiled.zero_out_cols[zi], compiled.zero_vals[zi]));
                                }
                                lo += pos;
                            }
                        }
                        if lo >= row_cols.len() {
                            let z0 = compiled.zero_offsets[f + 1];
                            let z1 = compiled.zero_offsets[k];
                            for zi in z0..z1 {
                                row_bins.push((compiled.zero_out_cols[zi], compiled.zero_vals[zi]));
                            }
                            break;
                        }
                    }
                }
                if !row_bins.is_empty() {
                    row_bins.sort_unstable_by_key(|&(col, _)| col);
                    for &(col, z) in &row_bins {
                        slice_i[dst] = O::from_usize_checked(col);
                        slice_d[dst] = V::from_f64(z);
                        dst += 1;
                    }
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

/// Zero-transpose parallel CSR expansion into centred sparse piecewise-linear (PLE) bins.
///
/// Emits kept original columns mapped via `old_to_new_col` followed by centred spline bins
/// (`|z_b| > 1e-7`) starting at `out_col_starts[s]`, preserving input float dtype (f32 / f64)
/// and emitting a canonical sorted CSR directly in two parallel passes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_quantile_splines_csr(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    src_cols: PyReadonlyArray1<'_, i64>,
    edge_offsets: PyReadonlyArray1<'_, i64>,
    edges: PyReadonlyArray1<'_, f64>,
    centers: PyReadonlyArray1<'_, f64>,
    out_col_starts: PyReadonlyArray1<'_, i64>,
    old_to_new_col: PyReadonlyArray1<'_, i64>,
    missing_means_zero: PyReadonlyArray1<'_, bool>,
    n_cols: usize,
    n_out_cols: usize,
) -> PyResult<CsrArraysOut> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let src_cols_s = cow_slice(&src_cols);
    let edge_off_s = cow_slice(&edge_offsets);
    let edges_s = cow_slice(&edges);
    let centers_s = cow_slice(&centers);
    let out_starts_s = cow_slice(&out_col_starts);
    let old_to_new_s = cow_slice(&old_to_new_col);
    let mmz_s = cow_slice(&missing_means_zero);

    let n_rows = indptr_v.len().saturating_sub(1);
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    let m = src_cols_s.len();
    if edge_off_s.len() != m + 1
        || centers_s.len() != m
        || out_starts_s.len() != m
        || mmz_s.len() != m
    {
        return Err(PyValueError::new_err(
            "spline parameter array lengths are inconsistent",
        ));
    }
    if old_to_new_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "old_to_new_col length does not match n_cols",
        ));
    }

    let mut old_to_new_i32 = Vec::with_capacity(n_cols);
    let mut keep_all_orig = true;
    let mut n_kept_orig = 0usize;
    let mut prev_new: i64 = -1;
    for (j, &nc) in old_to_new_s.iter().enumerate() {
        if nc < -1 || (nc >= 0 && (nc as usize) >= n_out_cols) {
            return Err(PyValueError::new_err("old_to_new_col entry out of bounds"));
        }
        if nc >= 0 {
            if nc <= prev_new {
                return Err(PyValueError::new_err(
                    "kept entries in old_to_new_col must be strictly increasing",
                ));
            }
            prev_new = nc;
            n_kept_orig = (nc as usize) + 1;
            if nc as usize != j {
                keep_all_orig = false;
            }
        } else {
            keep_all_orig = false;
        }
        old_to_new_i32.push(nc as i32);
    }

    let mut col_to_spline = vec![-1_i32; n_cols];
    let mut edge_offsets_u = Vec::with_capacity(m + 1);
    let mut bin_offsets_u = Vec::with_capacity(m + 1);
    let mut out_starts_u = Vec::with_capacity(m);
    let mut inv_widths: Vec<f64> = Vec::new();
    let mut ple_med: Vec<f64> = Vec::new();
    edge_offsets_u.push(0usize);
    bin_offsets_u.push(0usize);

    if edge_off_s[0] != 0 || (edge_off_s[m] as usize) != edges_s.len() {
        return Err(PyValueError::new_err(
            "edge_offsets must start at 0 and end at len(edges)",
        ));
    }
    for s in 0..m {
        let sc = src_cols_s[s];
        if sc < 0 || (sc as usize) >= n_cols {
            return Err(PyValueError::new_err("src_cols entry out of bounds"));
        }
        let scu = sc as usize;
        if col_to_spline[scu] >= 0 {
            return Err(PyValueError::new_err("src_cols entries must be unique"));
        }
        col_to_spline[scu] = s as i32;

        let e0 = edge_off_s[s];
        let e1 = edge_off_s[s + 1];
        if e0 < 0 || e1 < e0 || (e1 as usize) > edges_s.len() || (e1 - e0) < 3 {
            return Err(PyValueError::new_err(
                "each spline must have at least 3 edges",
            ));
        }
        let e0u = e0 as usize;
        let e1u = e1 as usize;
        let n_bins = e1u - e0u - 1;
        let start = out_starts_s[s];
        if start < 0 || (start as usize) < n_kept_orig || (start as usize) + n_bins > n_out_cols {
            return Err(PyValueError::new_err(
                "out_col_starts entry out of bounds or overlaps kept columns",
            ));
        }
        out_starts_u.push(start as usize);
        edge_offsets_u.push(e1u);
        bin_offsets_u.push(*bin_offsets_u.last().unwrap() + n_bins);

        let center = centers_s[s];
        for b in 0..n_bins {
            let lo = edges_s[e0u + b];
            let hi = edges_s[e0u + b + 1];
            let w = hi - lo;
            if !w.is_finite() || w <= 0.0 {
                return Err(PyValueError::new_err(
                    "spline edges must be strictly increasing finite numbers",
                ));
            }
            let inv_w = 1.0 / w;
            let med_p = if center <= lo {
                0.0
            } else if center >= hi {
                1.0
            } else {
                (center - lo) * inv_w
            };
            inv_widths.push(inv_w);
            ple_med.push(med_p);
        }
    }

    // Check monotonicity of out_col_starts when visited in ascending src_col order,
    // and precompute rare absent-zero entries for mmz=True columns with center != 0.
    let mut splines_monotone = true;
    let mut prev_end: usize = 0;
    let mut zero_src_cols: Vec<usize> = Vec::new();
    let mut zero_offsets: Vec<usize> = vec![0];
    let mut zero_out_cols: Vec<usize> = Vec::new();
    let mut zero_vals: Vec<f64> = Vec::new();
    for (col_j, &s) in col_to_spline.iter().enumerate() {
        if s >= 0 {
            let su = s as usize;
            let start = out_starts_u[su];
            let n_bins = bin_offsets_u[su + 1] - bin_offsets_u[su];
            if start < prev_end {
                splines_monotone = false;
            }
            prev_end = prev_end.max(start + n_bins);

            if mmz_s[su] {
                let e0 = edge_offsets_u[su];
                let b0 = bin_offsets_u[su];
                let before = zero_out_cols.len();
                for b in 0..n_bins {
                    let z0 = eval_ple_bin(
                        0.0,
                        edges_s[e0 + b],
                        edges_s[e0 + b + 1],
                        inv_widths[b0 + b],
                        ple_med[b0 + b],
                    );
                    if z0.abs() > PLE_EPS {
                        zero_out_cols.push(start + b);
                        zero_vals.push(z0);
                    }
                }
                if zero_out_cols.len() > before {
                    zero_src_cols.push(col_j);
                    zero_offsets.push(zero_out_cols.len());
                }
            }
        }
    }

    let compiled = CompiledSplines {
        col_to_spline,
        edge_offsets: edge_offsets_u,
        edges: edges_s.to_vec(),
        bin_offsets: bin_offsets_u,
        inv_widths,
        ple_med,
        out_col_starts: out_starts_u,
        splines_monotone,
        zero_src_cols,
        zero_offsets,
        zero_out_cols,
        zero_vals,
    };

    let is_f32 = matches!(data_v, ValSlice::F32(_));
    let (use_i32, out_indptr, out_i32, out_i64, out_f32, out_f64) = py.detach(|| {
        let mut row_lens = vec![0usize; n_rows];

        macro_rules! count_rows {
            ($ip:expr, $idx:expr, $d:expr) => {{
                let count_one = |r: usize| -> usize {
                    let p0 = $ip[r].as_usize();
                    let p1 = $ip[r + 1].as_usize();
                    let mut len = if keep_all_orig { p1 - p0 } else { 0usize };
                    for p in p0..p1 {
                        let c = $idx[p].as_usize();
                        if !keep_all_orig && old_to_new_i32[c] >= 0 {
                            len += 1;
                        }
                        let s = compiled.col_to_spline[c];
                        if s >= 0 {
                            len += compiled.count_value_bins(s as usize, $d[p].to_f64());
                        }
                    }
                    if !compiled.zero_src_cols.is_empty() {
                        len += compiled.count_absent_zeros(&$idx[p0..p1]);
                    }
                    len
                };
                if data_v.len() >= PARALLEL_THRESHOLD && n_rows > 64 {
                    row_lens
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(r, slot)| *slot = count_one(r));
                } else {
                    for (r, slot) in row_lens.iter_mut().enumerate() {
                        *slot = count_one(r);
                    }
                }
            }};
        }

        match (&indptr_v, &indices_v, &data_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => count_rows!(ip, idx, d),
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => count_rows!(ip, idx, d),
        }

        let mut out_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &len) in row_lens.iter().enumerate() {
            acc += len;
            out_indptr[r + 1] = acc;
        }
        let new_nnz = acc;
        let use_i32 = new_nnz.max(n_out_cols) <= i32::MAX as usize;

        macro_rules! dispatch_fill {
            ($out_i:expr, $out_d:expr, $d:expr) => {
                match (&indptr_v, &indices_v) {
                    (IntSlice::I32(ip), IntSlice::I32(idx)) => apply_splines_typed(
                        ip,
                        idx,
                        $d,
                        &compiled,
                        &old_to_new_i32,
                        keep_all_orig,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I64(ip), IntSlice::I32(idx)) => apply_splines_typed(
                        ip,
                        idx,
                        $d,
                        &compiled,
                        &old_to_new_i32,
                        keep_all_orig,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I32(ip), IntSlice::I64(idx)) => apply_splines_typed(
                        ip,
                        idx,
                        $d,
                        &compiled,
                        &old_to_new_i32,
                        keep_all_orig,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I64(ip), IntSlice::I64(idx)) => apply_splines_typed(
                        ip,
                        idx,
                        $d,
                        &compiled,
                        &old_to_new_i32,
                        keep_all_orig,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                }
            };
        }

        match &data_v {
            ValSlice::F32(d) => {
                let mut out_f32 = vec![0.0_f32; new_nnz];
                if use_i32 {
                    let mut out_i32 = vec![0_i32; new_nnz];
                    dispatch_fill!(&mut out_i32, &mut out_f32, d);
                    (true, out_indptr, out_i32, Vec::new(), out_f32, Vec::new())
                } else {
                    let mut out_i64 = vec![0_i64; new_nnz];
                    dispatch_fill!(&mut out_i64, &mut out_f32, d);
                    (false, out_indptr, Vec::new(), out_i64, out_f32, Vec::new())
                }
            }
            ValSlice::F64(d) => {
                let mut out_f64 = vec![0.0_f64; new_nnz];
                if use_i32 {
                    let mut out_i32 = vec![0_i32; new_nnz];
                    dispatch_fill!(&mut out_i32, &mut out_f64, d);
                    (true, out_indptr, out_i32, Vec::new(), Vec::new(), out_f64)
                } else {
                    let mut out_i64 = vec![0_i64; new_nnz];
                    dispatch_fill!(&mut out_i64, &mut out_f64, d);
                    (false, out_indptr, Vec::new(), out_i64, Vec::new(), out_f64)
                }
            }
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
    let py_data = if is_f32 {
        PyArray1::from_vec(py, out_f32).into_any().unbind()
    } else {
        PyArray1::from_vec(py, out_f64).into_any().unbind()
    };
    Ok((py_indptr, py_indices, py_data))
}


// ---------------------------------------------------------------------------
// Pairwise interaction screening & zero-transpose CSR product append
// ---------------------------------------------------------------------------

type ScreenInteractionsOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

type BlockPostings = (Vec<Vec<u32>>, Vec<Vec<f64>>, Vec<bool>);

fn extract_candidate_postings_typed<P: IdxVal, I: IdxVal, V: ScalarVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    col_to_slot: &[i32],
    n_slots: usize,
) -> BlockPostings {
    let n_rows = indptr.len() - 1;
    let n_blocks = if data.len() >= PARALLEL_THRESHOLD && n_rows > 1024 {
        64usize
    } else {
        1usize
    };
    let block_rows = n_rows.div_ceil(n_blocks).max(1);
    let ranges: Vec<(usize, usize)> = (0..n_rows)
        .step_by(block_rows)
        .map(|r0| (r0, (r0 + block_rows).min(n_rows)))
        .collect();

    let blocks: Vec<BlockPostings> = if ranges.len() > 1 {
        ranges
            .into_par_iter()
            .map(|(r0, r1)| {
                let mut rows_b: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
                let mut vals_b: Vec<Vec<f64>> = vec![Vec::new(); n_slots];
                let mut ones_b: Vec<bool> = vec![true; n_slots];
                for r in r0..r1 {
                    let p0 = indptr[r].as_usize();
                    let p1 = indptr[r + 1].as_usize();
                    let ru = r as u32;
                    for p in p0..p1 {
                        let s = col_to_slot[indices[p].as_usize()];
                        if s >= 0 {
                            let v = data[p].to_f64();
                            if v != 0.0 && v.is_finite() {
                                let su = s as usize;
                                rows_b[su].push(ru);
                                vals_b[su].push(v);
                                if v != 1.0 {
                                    ones_b[su] = false;
                                }
                            }
                        }
                    }
                }
                (rows_b, vals_b, ones_b)
            })
            .collect()
    } else {
        let mut rows_b: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
        let mut vals_b: Vec<Vec<f64>> = vec![Vec::new(); n_slots];
        let mut ones_b: Vec<bool> = vec![true; n_slots];
        for r in 0..n_rows {
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            let ru = r as u32;
            for p in p0..p1 {
                let s = col_to_slot[indices[p].as_usize()];
                if s >= 0 {
                    let v = data[p].to_f64();
                    if v != 0.0 && v.is_finite() {
                        let su = s as usize;
                        rows_b[su].push(ru);
                        vals_b[su].push(v);
                        if v != 1.0 {
                            ones_b[su] = false;
                        }
                    }
                }
            }
        }
        return (rows_b, vals_b, ones_b);
    };

    let merged: Vec<(Vec<u32>, Vec<f64>, bool)> = (0..n_slots)
        .into_par_iter()
        .map(|s| {
            let total: usize = blocks.iter().map(|(rb, _, _)| rb[s].len()).sum();
            let mut out_r = Vec::with_capacity(total);
            let mut out_v = Vec::with_capacity(total);
            let mut all_one = true;
            for (rb, vb, ob) in &blocks {
                out_r.extend_from_slice(&rb[s]);
                out_v.extend_from_slice(&vb[s]);
                all_one &= ob[s];
            }
            (out_r, out_v, all_one)
        })
        .collect();
    let mut post_rows = Vec::with_capacity(n_slots);
    let mut post_vals = Vec::with_capacity(n_slots);
    let mut all_ones = Vec::with_capacity(n_slots);
    for (r, v, ao) in merged {
        post_rows.push(r);
        post_vals.push(v);
        all_ones.push(ao);
    }
    (post_rows, post_vals, all_ones)
}

#[inline]
fn demo_pair_valid(
    ra: &[u32],
    rb: &[u32],
    min_joint: usize,
    all_ones_a: bool,
    all_ones_b: bool,
) -> bool {
    if ra.len() < min_joint || rb.len() < min_joint {
        return false;
    }
    let mut dup_if_b_sub_a = all_ones_a && rb.len() <= ra.len();
    let mut dup_if_a_sub_b = all_ones_b && ra.len() <= rb.len();
    let (mut ia, mut ib) = (0usize, 0usize);
    let mut joint = 0usize;
    while ia < ra.len() && ib < rb.len() {
        let a = ra[ia];
        let b = rb[ib];
        if a == b {
            joint += 1;
            ia += 1;
            ib += 1;
        } else if a < b {
            dup_if_a_sub_b = false;
            ia += 1;
        } else {
            dup_if_b_sub_a = false;
            ib += 1;
        }
        if joint >= min_joint && !dup_if_b_sub_a && !dup_if_a_sub_b {
            return true;
        }
    }
    joint >= min_joint
        && !(all_ones_a && joint == rb.len())
        && !(all_ones_b && joint == ra.len())
}

/// Screen demographic and residual-correlated pairwise interactions in parallel directly from CSR.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (indptr, indices, data, n_cols, demo_cols, demo_targets, resid_targets, resid, min_joint_nnz, min_z, max_resid_pairs, var_weights = None, exclude_group = None))]
pub(crate) fn screen_interactions_csr<'py>(
    py: Python<'py>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    n_cols: usize,
    demo_cols: PyReadonlyArray1<'_, i64>,
    demo_targets: PyReadonlyArray1<'_, i64>,
    resid_targets: PyReadonlyArray1<'_, i64>,
    resid: PyReadonlyArray1<'_, f64>,
    min_joint_nnz: usize,
    min_z: f64,
    max_resid_pairs: usize,
    var_weights: Option<PyReadonlyArray1<'_, f64>>,
    exclude_group: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<ScreenInteractionsOut<'py>> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();

    if indptr_v.len() == 0 {
        return Err(PyValueError::new_err("indptr must have length at least 1"));
    }
    let n_rows = indptr_v.len() - 1;
    if n_rows > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "screen_interactions_csr supports at most 2^32 - 1 rows",
        ));
    }
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err(
            "indices and data must have the same length",
        ));
    }
    if !min_z.is_finite() {
        return Err(PyValueError::new_err("min_z must be finite"));
    }
    let demo_c_s = cow_slice(&demo_cols);
    let demo_t_s = cow_slice(&demo_targets);
    let resid_t_s = cow_slice(&resid_targets);
    let resid_s = cow_slice(&resid);
    let var_w_s = var_weights.as_ref().map(cow_slice);
    let excl_g_s = exclude_group.as_ref().map(cow_slice);

    if let Some(ref eg) = excl_g_s {
        if eg.len() != n_cols {
            return Err(PyValueError::new_err(
                "exclude_group length must equal n_cols",
            ));
        }
    }

    if resid_t_s.len() >= 2 && max_resid_pairs > 0 {
        if resid_s.len() != n_rows {
            return Err(PyValueError::new_err(
                "resid length must match number of CSR rows",
            ));
        }
        if let Some(ref vw) = var_w_s {
            if vw.len() != n_rows {
                return Err(PyValueError::new_err(
                    "var_weights length must match number of CSR rows",
                ));
            }
            if vw.iter().any(|&w| !w.is_finite() || w < 0.0) {
                return Err(PyValueError::new_err(
                    "var_weights must contain finite non-negative values",
                ));
            }
        }
    }

    for &c in demo_c_s
        .iter()
        .chain(demo_t_s.iter())
        .chain(resid_t_s.iter())
    {
        if c < 0 || (c as usize) >= n_cols {
            return Err(PyValueError::new_err("candidate column index out of bounds"));
        }
    }

    if n_rows == 0
        || n_cols == 0
        || data_v.is_empty()
        || ((demo_c_s.is_empty() || demo_t_s.is_empty())
            && (resid_t_s.len() < 2 || max_resid_pairs == 0))
    {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }

    let (demo_a, demo_b, resid_a, resid_b, resid_z) = py.detach(|| {
        let mut col_to_slot = vec![-1_i32; n_cols];
        let mut n_slots = 0usize;
        for &c in demo_c_s
            .iter()
            .chain(demo_t_s.iter())
            .chain(resid_t_s.iter())
        {
            let cu = c as usize;
            if col_to_slot[cu] < 0 {
                col_to_slot[cu] = n_slots as i32;
                n_slots += 1;
            }
        }

        let (post_rows, post_vals, all_ones) = match (&indptr_v, &indices_v, &data_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                extract_candidate_postings_typed(ip, idx, d, &col_to_slot, n_slots)
            }
        };

        let excl_g_ref: Option<&[i64]> = excl_g_s.as_deref();
        let same_excluded_group = |ca: usize, cb: usize| -> bool {
            excl_g_ref.is_some_and(|eg| {
                let ga = eg[ca];
                ga >= 0 && ga == eg[cb]
            })
        };

        let mut seen_keys: std::collections::HashSet<(usize, usize)> =
            std::collections::HashSet::new();
        let mut demo_a: Vec<i64> = Vec::new();
        let mut demo_b: Vec<i64> = Vec::new();
        let min_j = min_joint_nnz.max(1);

        for &dc_raw in demo_c_s.iter() {
            let dc = dc_raw as usize;
            let sa = col_to_slot[dc] as usize;
            if post_rows[sa].len() < min_j {
                continue;
            }
            for &tc_raw in demo_t_s.iter() {
                let tc = tc_raw as usize;
                if dc == tc || same_excluded_group(dc, tc) {
                    continue;
                }
                let key = (dc.min(tc), dc.max(tc));
                if seen_keys.contains(&key) {
                    continue;
                }
                let sb = col_to_slot[tc] as usize;
                if demo_pair_valid(
                    &post_rows[sa],
                    &post_rows[sb],
                    min_j,
                    all_ones[sa],
                    all_ones[sb],
                ) {
                    seen_keys.insert(key);
                    demo_a.push(dc as i64);
                    demo_b.push(tc as i64);
                }
            }
        }

        let mut resid_a: Vec<i64> = Vec::new();
        let mut resid_b: Vec<i64> = Vec::new();
        let mut resid_z: Vec<f64> = Vec::new();
        if resid_t_s.len() >= 2 && max_resid_pairs > 0 {
            let mut cand_pairs: Vec<(usize, usize)> = Vec::new();
            let mut cand_seen = seen_keys;
            let m = resid_t_s.len();
            for ai in 0..m {
                let ca = resid_t_s[ai] as usize;
                let sa = col_to_slot[ca] as usize;
                if post_rows[sa].len() < min_j {
                    continue;
                }
                for bi in (ai + 1)..m {
                    let cb = resid_t_s[bi] as usize;
                    if ca == cb || same_excluded_group(ca, cb) {
                        continue;
                    }
                    let key = (ca.min(cb), ca.max(cb));
                    if !cand_seen.insert(key) {
                        continue;
                    }
                    let sb = col_to_slot[cb] as usize;
                    if post_rows[sb].len() < min_j {
                        continue;
                    }
                    cand_pairs.push((ca, cb));
                }
            }

            let resid_ref: &[f64] = &resid_s;
            let var_w_ref: Option<&[f64]> = var_w_s.as_deref();
            let mut scored: Vec<(f64, usize, usize)> = cand_pairs
                .par_iter()
                .filter_map(|&(ca, cb)| {
                    let sa = col_to_slot[ca] as usize;
                    let sb = col_to_slot[cb] as usize;
                    let ra = &post_rows[sa];
                    let va = &post_vals[sa];
                    let rb = &post_rows[sb];
                    let vb = &post_vals[sb];
                    let (mut ia, mut ib) = (0usize, 0usize);
                    let mut joint = 0usize;
                    let mut num = 0.0_f64;
                    let mut den_sq = 0.0_f64;
                    while ia < ra.len() && ib < rb.len() {
                        let row_a = ra[ia];
                        let row_b = rb[ib];
                        if row_a == row_b {
                            let w = va[ia] * vb[ib];
                            let rp = resid_ref[row_a as usize] * w;
                            num += rp;
                            den_sq += match var_w_ref {
                                Some(vw) => vw[row_a as usize] * (w * w),
                                None => rp * rp,
                            };
                            joint += 1;
                            ia += 1;
                            ib += 1;
                        } else if row_a < row_b {
                            ia += 1;
                        } else {
                            ib += 1;
                        }
                    }
                    if (all_ones[sa] && joint == rb.len())
                        || (all_ones[sb] && joint == ra.len())
                    {
                        return None;
                    }
                    if joint >= min_j && den_sq > 1e-18 && den_sq.is_finite() {
                        let z = num.abs() / den_sq.sqrt();
                        if z.is_finite() && z >= min_z {
                            return Some((z, ca, cb));
                        }
                    }
                    None
                })
                .collect();

            scored.sort_unstable_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            if scored.len() > max_resid_pairs {
                scored.truncate(max_resid_pairs);
            }
            resid_a.reserve(scored.len());
            resid_b.reserve(scored.len());
            resid_z.reserve(scored.len());
            for (z, ca, cb) in scored {
                resid_a.push(ca as i64);
                resid_b.push(cb as i64);
                resid_z.push(z);
            }
        }
        (demo_a, demo_b, resid_a, resid_b, resid_z)
    });

    Ok((
        PyArray1::from_vec(py, demo_a),
        PyArray1::from_vec(py, demo_b),
        PyArray1::from_vec(py, resid_a),
        PyArray1::from_vec(py, resid_b),
        PyArray1::from_vec(py, resid_z),
    ))
}

#[allow(clippy::too_many_arguments)]
fn count_pairwise_products_typed<P: IdxVal, I: IdxVal, V: ScalarVal + OutVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    col_to_slot: &[i32],
    n_slots: usize,
    pair_slots: &[(usize, usize)],
    scale: f64,
    row_lens: &mut [usize],
) {
    let n_rows = row_lens.len();
    let count_chunk = |r0: usize, out_slice: &mut [usize]| {
        let mut seen = vec![0_u32; n_slots];
        let mut vals = vec![0.0_f64; n_slots];
        let mut stamp = 0_u32;
        for (offset, slot_len) in out_slice.iter_mut().enumerate() {
            let r = r0 + offset;
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            let mut len = p1 - p0;
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }
            let mut hits = 0usize;
            for p in p0..p1 {
                let v = data[p];
                let s = col_to_slot[indices[p].as_usize()];
                if s >= 0 && v.is_nonzero() {
                    let su = s as usize;
                    seen[su] = stamp;
                    vals[su] = v.to_f64();
                    hits += 1;
                }
            }
            if hits >= 1 {
                for &(sa, sb) in pair_slots {
                    if seen[sa] == stamp && seen[sb] == stamp {
                        let out_v = V::from_f64(vals[sa] * vals[sb] * scale);
                        if out_v.is_nonzero() && out_v.to_f64().is_finite() {
                            len += 1;
                        }
                    }
                }
            }
            *slot_len = len;
        }
    };

    if data.len() >= PARALLEL_THRESHOLD && n_rows > 128 {
        let block_rows = (n_rows / 128).max(64);
        row_lens
            .par_chunks_mut(block_rows)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| count_chunk(chunk_idx * block_rows, chunk));
    } else {
        count_chunk(0, row_lens);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_pairwise_products_typed<P: IdxVal, I: IdxVal, V: ScalarVal + OutVal, O: IdxVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    n_cols: usize,
    col_to_slot: &[i32],
    n_slots: usize,
    pair_slots: &[(usize, usize)],
    scale: f64,
    out_indptr: &[usize],
    out_i: &mut [O],
    out_d: &mut [V],
) {
    let n_rows = out_indptr.len() - 1;
    let new_nnz = out_indptr[n_rows];

    let fill_range = |r0: usize, r1: usize, slice_i: &mut [O], slice_d: &mut [V]| {
        let mut seen = vec![0_u32; n_slots];
        let mut vals = vec![0.0_f64; n_slots];
        let mut stamp = 0_u32;
        let mut dst = 0usize;
        for r in r0..r1 {
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }
            let mut hits = 0usize;
            for p in p0..p1 {
                let col = indices[p].as_usize();
                let v = data[p];
                slice_i[dst] = O::from_usize_checked(col);
                slice_d[dst] = v;
                dst += 1;
                let s = col_to_slot[col];
                if s >= 0 && v.is_nonzero() {
                    let su = s as usize;
                    seen[su] = stamp;
                    vals[su] = v.to_f64();
                    hits += 1;
                }
            }
            if hits >= 1 {
                for (pair_idx, &(sa, sb)) in pair_slots.iter().enumerate() {
                    if seen[sa] == stamp && seen[sb] == stamp {
                        let out_v = V::from_f64(vals[sa] * vals[sb] * scale);
                        if out_v.is_nonzero() && out_v.to_f64().is_finite() {
                            slice_i[dst] = O::from_usize_checked(n_cols + pair_idx);
                            slice_d[dst] = out_v;
                            dst += 1;
                        }
                    }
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

/// Append sparse elementwise product columns `scale * x_a * x_b` directly to CSR in parallel.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (indptr, indices, data, n_cols, pair_a, pair_b, scale = 1.0))]
pub(crate) fn apply_pairwise_products_csr(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    n_cols: usize,
    pair_a: PyReadonlyArray1<'_, i64>,
    pair_b: PyReadonlyArray1<'_, i64>,
    scale: f64,
) -> PyResult<CsrArraysOut> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();

    if indptr_v.len() == 0 {
        return Err(PyValueError::new_err("indptr must have length at least 1"));
    }
    let n_rows = indptr_v.len() - 1;
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err(
            "indices and data must have the same length",
        ));
    }
    if !scale.is_finite() {
        return Err(PyValueError::new_err("scale must be finite"));
    }
    let pa_s = cow_slice(&pair_a);
    let pb_s = cow_slice(&pair_b);
    if pa_s.len() != pb_s.len() {
        return Err(PyValueError::new_err(
            "pair_a and pair_b must have the same length",
        ));
    }
    let n_pairs = pa_s.len();
    for &c in pa_s.iter().chain(pb_s.iter()) {
        if c < 0 || (c as usize) >= n_cols {
            return Err(PyValueError::new_err("pair column index out of bounds"));
        }
    }

    let n_out_cols = n_cols + n_pairs;
    let is_f32 = matches!(data_v, ValSlice::F32(_));

    let (use_i32, out_indptr, out_i32, out_i64, out_f32, out_f64) = py.detach(|| {
        let mut col_to_slot = vec![-1_i32; n_cols];
        let mut n_slots = 0usize;
        let mut pair_slots = Vec::with_capacity(n_pairs);
        for (&ca_raw, &cb_raw) in pa_s.iter().zip(pb_s.iter()) {
            let ca = ca_raw as usize;
            let cb = cb_raw as usize;
            if col_to_slot[ca] < 0 {
                col_to_slot[ca] = n_slots as i32;
                n_slots += 1;
            }
            if col_to_slot[cb] < 0 {
                col_to_slot[cb] = n_slots as i32;
                n_slots += 1;
            }
            pair_slots.push((col_to_slot[ca] as usize, col_to_slot[cb] as usize));
        }

        let mut row_lens = vec![0usize; n_rows];
        match (&indptr_v, &indices_v, &data_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                count_pairwise_products_typed(
                    ip,
                    idx,
                    d,
                    &col_to_slot,
                    n_slots,
                    &pair_slots,
                    scale,
                    &mut row_lens,
                );
            }
        }

        let mut out_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &len) in row_lens.iter().enumerate() {
            acc += len;
            out_indptr[r + 1] = acc;
        }
        let new_nnz = acc;
        let use_i32 = new_nnz.max(n_out_cols) <= i32::MAX as usize;

        macro_rules! dispatch_prod {
            ($out_i:expr, $out_d:expr, $d:expr) => {
                match (&indptr_v, &indices_v) {
                    (IntSlice::I32(ip), IntSlice::I32(idx)) => apply_pairwise_products_typed(
                        ip,
                        idx,
                        $d,
                        n_cols,
                        &col_to_slot,
                        n_slots,
                        &pair_slots,
                        scale,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I64(ip), IntSlice::I32(idx)) => apply_pairwise_products_typed(
                        ip,
                        idx,
                        $d,
                        n_cols,
                        &col_to_slot,
                        n_slots,
                        &pair_slots,
                        scale,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I32(ip), IntSlice::I64(idx)) => apply_pairwise_products_typed(
                        ip,
                        idx,
                        $d,
                        n_cols,
                        &col_to_slot,
                        n_slots,
                        &pair_slots,
                        scale,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                    (IntSlice::I64(ip), IntSlice::I64(idx)) => apply_pairwise_products_typed(
                        ip,
                        idx,
                        $d,
                        n_cols,
                        &col_to_slot,
                        n_slots,
                        &pair_slots,
                        scale,
                        &out_indptr,
                        $out_i,
                        $out_d,
                    ),
                }
            };
        }

        match &data_v {
            ValSlice::F32(d) => {
                let mut out_f32 = vec![0.0_f32; new_nnz];
                if use_i32 {
                    let mut out_i32 = vec![0_i32; new_nnz];
                    dispatch_prod!(&mut out_i32, &mut out_f32, d);
                    (true, out_indptr, out_i32, Vec::new(), out_f32, Vec::new())
                } else {
                    let mut out_i64 = vec![0_i64; new_nnz];
                    dispatch_prod!(&mut out_i64, &mut out_f32, d);
                    (false, out_indptr, Vec::new(), out_i64, out_f32, Vec::new())
                }
            }
            ValSlice::F64(d) => {
                let mut out_f64 = vec![0.0_f64; new_nnz];
                if use_i32 {
                    let mut out_i32 = vec![0_i32; new_nnz];
                    dispatch_prod!(&mut out_i32, &mut out_f64, d);
                    (true, out_indptr, out_i32, Vec::new(), Vec::new(), out_f64)
                } else {
                    let mut out_i64 = vec![0_i64; new_nnz];
                    dispatch_prod!(&mut out_i64, &mut out_f64, d);
                    (false, out_indptr, Vec::new(), out_i64, Vec::new(), out_f64)
                }
            }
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
    let py_data = if is_f32 {
        PyArray1::from_vec(py, out_f32).into_any().unbind()
    } else {
        PyArray1::from_vec(py, out_f64).into_any().unbind()
    };
    Ok((py_indptr, py_indices, py_data))
}


#[derive(Clone, Copy, Default)]
struct ColFp {
    nnz: u64,
    h1: u64,
    h2: u64,
    x1: u64,
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

fn fingerprint_columns_typed<P: IdxVal, I: IdxVal, V: ScalarVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    n_cols: usize,
    unknown: Option<&[bool]>,
) -> Vec<ColFp> {
    let n_rows = indptr.len().saturating_sub(1);
    let max_chunks = if n_cols == 0 {
        1
    } else {
        (8_000_000 / n_cols).clamp(1, 8)
    };
    let n_chunks = if data.len() >= PARALLEL_THRESHOLD && n_rows > 128 && max_chunks > 1 {
        rayon::current_num_threads().min(max_chunks).max(1)
    } else {
        1
    };

    let run_range = |r0: usize, r1: usize| -> Vec<ColFp> {
        let mut fps = vec![ColFp::default(); n_cols];
        for r in r0..r1 {
            let p0 = indptr[r].as_usize();
            let p1 = indptr[r + 1].as_usize();
            let r_u64 = r as u64;
            let r_mix = r_u64.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let r_plus = r_u64.wrapping_add(1);
            for p in p0..p1 {
                let col = indices[p].as_usize();
                let v = data[p].to_f64();
                let is_unk = unknown.is_some_and(|u| u[col]);
                if !is_unk && v == 0.0 {
                    continue;
                }
                let bits = canonical_f64_bits(v);
                let a = mix64(r_mix ^ bits);
                let b = mix64(bits.wrapping_mul(0x517c_c1b7_2722_0a95) ^ r_plus);
                let fp = &mut fps[col];
                fp.nnz = fp.nnz.wrapping_add(1);
                fp.h1 = fp.h1.wrapping_add(a);
                fp.h2 = fp.h2.wrapping_add(b);
                fp.x1 ^= a.rotate_left(17) ^ b;
            }
        }
        fps
    };

    if n_chunks == 1 {
        return run_range(0, n_rows);
    }

    let chunk_rows = n_rows.div_ceil(n_chunks);
    let partials: Vec<Vec<ColFp>> = (0..n_chunks)
        .into_par_iter()
        .filter_map(|c| {
            let r0 = c * chunk_rows;
            if r0 >= n_rows {
                return None;
            }
            let r1 = (r0 + chunk_rows).min(n_rows);
            Some(run_range(r0, r1))
        })
        .collect();

    let mut iter = partials.into_iter();
    let Some(mut acc) = iter.next() else {
        return vec![ColFp::default(); n_cols];
    };
    for part in iter {
        for (dst, src) in acc.iter_mut().zip(part.iter()) {
            dst.nnz = dst.nnz.wrapping_add(src.nnz);
            dst.h1 = dst.h1.wrapping_add(src.h1);
            dst.h2 = dst.h2.wrapping_add(src.h2);
            dst.x1 ^= src.x1;
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn verify_duplicate_clusters_typed<P: IdxVal, I: IdxVal, V: ScalarVal>(
    indptr: &[P],
    indices: &[I],
    data: &[V],
    unknown: Option<&[bool]>,
    cluster_id: &[i32],
    is_leader: &[bool],
    n_clusters: usize,
    mismatch: &[AtomicBool],
) {
    let n_rows = indptr.len().saturating_sub(1);
    let block_rows = 2048usize;
    let n_blocks = n_rows.div_ceil(block_rows);

    let verify_block =
        |(leader_stamp, leader_bits, stamp): &mut (Vec<u32>, Vec<u64>, u32), b: usize| {
            let r0 = b * block_rows;
            let r1 = (r0 + block_rows).min(n_rows);
            for r in r0..r1 {
                let p0 = indptr[r].as_usize();
                let p1 = indptr[r + 1].as_usize();
                if p0 == p1 {
                    continue;
                }
                *stamp = stamp.wrapping_add(1);
                if *stamp == 0 {
                    leader_stamp.fill(0);
                    *stamp = 1;
                }
                let cur_stamp = *stamp;
                let mut any_cand = false;
                for p in p0..p1 {
                    let col = indices[p].as_usize();
                    let cid = cluster_id[col];
                    if cid < 0 {
                        continue;
                    }
                    let v = data[p].to_f64();
                    let is_unk = unknown.is_some_and(|u| u[col]);
                    if !is_unk && v == 0.0 {
                        continue;
                    }
                    if is_leader[col] {
                        let cu = cid as usize;
                        leader_stamp[cu] = cur_stamp;
                        leader_bits[cu] = canonical_f64_bits(v);
                    } else {
                        any_cand = true;
                    }
                }
                if !any_cand {
                    continue;
                }
                for p in p0..p1 {
                    let col = indices[p].as_usize();
                    let cid = cluster_id[col];
                    if cid < 0 || is_leader[col] {
                        continue;
                    }
                    if mismatch[col].load(Ordering::Relaxed) {
                        continue;
                    }
                    let v = data[p].to_f64();
                    let is_unk = unknown.is_some_and(|u| u[col]);
                    if !is_unk && v == 0.0 {
                        continue;
                    }
                    let cu = cid as usize;
                    let bits = canonical_f64_bits(v);
                    if leader_stamp[cu] != cur_stamp || leader_bits[cu] != bits {
                        mismatch[col].store(true, Ordering::Relaxed);
                    }
                }
            }
        };

    if data.len() >= PARALLEL_THRESHOLD && n_blocks > 1 {
        (0..n_blocks).into_par_iter().for_each_init(
            || (vec![0_u32; n_clusters], vec![0_u64; n_clusters], 0_u32),
            verify_block,
        );
    } else if n_blocks > 0 {
        let mut scratch = (vec![0_u32; n_clusters], vec![0_u64; n_clusters], 0_u32);
        for b in 0..n_blocks {
            verify_block(&mut scratch, b);
        }
    }
}

/// Zero-transpose parallel exact-duplicate column detection directly on canonical CSR.
///
/// Pass 1 computes a 192-bit associative-commutative multiset fingerprint per column in
/// parallel row stripes. Pass 2 verifies every candidate duplicate cluster row-by-row
/// against its lowest-`col_rank` leader so false positives are mathematically impossible.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (indptr, indices, data, n_cols, col_rank, absence_is_unknown = None, col_scope = None))]
pub(crate) fn find_duplicate_columns_csr<'py>(
    py: Python<'py>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    n_cols: usize,
    col_rank: PyReadonlyArray1<'_, i64>,
    absence_is_unknown: Option<PyReadonlyArray1<'_, bool>>,
    col_scope: Option<PyReadonlyArray1<'_, i32>>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();

    if indptr_v.len() == 0 {
        return Err(PyValueError::new_err("indptr must have length at least 1"));
    }
    if indices_v.len() != data_v.len() {
        return Err(PyValueError::new_err(
            "indices and data must have the same length",
        ));
    }
    let rank_s = cow_slice(&col_rank);
    if rank_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "col_rank length must equal n_cols",
        ));
    }
    let unk_s = absence_is_unknown.as_ref().map(cow_slice);
    if let Some(ref u) = unk_s {
        if u.len() != n_cols {
            return Err(PyValueError::new_err(
                "absence_is_unknown length must equal n_cols",
            ));
        }
    }
    let scope_s = col_scope.as_ref().map(cow_slice);
    if let Some(ref s) = scope_s {
        if s.len() != n_cols {
            return Err(PyValueError::new_err(
                "col_scope length must equal n_cols",
            ));
        }
    }

    let n_rows = indptr_v.len() - 1;
    if n_rows == 0 || n_cols <= 1 || data_v.is_empty() {
        return Ok(PyArray1::from_vec(py, vec![false; n_cols]));
    }

    let is_dup = py.detach(|| {
        let unk_ref: Option<&[bool]> = unk_s.as_deref();
        let fps = match (&indptr_v, &indices_v, &data_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                fingerprint_columns_typed(ip, idx, d, n_cols, unk_ref)
            }
        };

        #[derive(Eq, PartialEq, Hash)]
        struct DupKey(i32, bool, u64, u64, u64, u64);

        let mut groups: std::collections::HashMap<DupKey, Vec<usize>> =
            std::collections::HashMap::new();
        let scope_ref: Option<&[i32]> = scope_s.as_deref();
        for (j, fp) in fps.iter().enumerate() {
            if fp.nnz == 0 {
                continue;
            }
            let sc = match scope_ref {
                Some(s) => {
                    let v = s[j];
                    if v < 0 {
                        continue;
                    }
                    v
                }
                None => 0,
            };
            let uk = unk_ref.is_some_and(|u| u[j]);
            groups
                .entry(DupKey(sc, uk, fp.nnz, fp.h1, fp.h2, fp.x1))
                .or_default()
                .push(j);
        }

        let mut cluster_id = vec![-1_i32; n_cols];
        let mut is_leader = vec![false; n_cols];
        let mut n_clusters = 0usize;
        for mut members in groups.into_values() {
            if members.len() < 2 {
                continue;
            }
            members.sort_unstable_by_key(|&j| (rank_s[j], j));
            let cid = n_clusters as i32;
            n_clusters += 1;
            is_leader[members[0]] = true;
            for j in members {
                cluster_id[j] = cid;
            }
        }

        if n_clusters == 0 {
            return vec![false; n_cols];
        }

        let mismatch: Vec<AtomicBool> = (0..n_cols).map(|_| AtomicBool::new(false)).collect();
        match (&indptr_v, &indices_v, &data_v) {
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I32(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F32(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I64(ip), IntSlice::I32(idx), ValSlice::F64(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I32(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F32(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
            (IntSlice::I64(ip), IntSlice::I64(idx), ValSlice::F64(d)) => {
                verify_duplicate_clusters_typed(
                    ip, idx, d, unk_ref, &cluster_id, &is_leader, n_clusters, &mismatch,
                );
            }
        }

        (0..n_cols)
            .map(|j| cluster_id[j] >= 0 && !is_leader[j] && !mismatch[j].load(Ordering::Relaxed))
            .collect()
    });

    Ok(PyArray1::from_vec(py, is_dup))
}
