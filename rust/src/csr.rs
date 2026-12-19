//! Parallel sparse CSR/CSC kernels via Rayon + zero-copy NumPy interop.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

pub(crate) const PARALLEL_THRESHOLD: usize = 100_000;
const SEG_SIZE: usize = 262_144;

pub(crate) enum IntArray<'py> {
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

impl<'py> IntArray<'py> {
    pub(crate) fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, i32>>() {
            return Ok(Self::I32(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
            return Ok(Self::I64(a));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a 1D int32 or int64 NumPy array"
        )))
    }

    pub(crate) fn view(&self) -> IntSlice<'_> {
        match self {
            Self::I32(a) => IntSlice::I32(cow_slice(a)),
            Self::I64(a) => IntSlice::I64(cow_slice(a)),
        }
    }
}

pub(crate) enum IntSlice<'a> {
    I32(Cow<'a, [i32]>),
    I64(Cow<'a, [i64]>),
}

impl IntSlice<'_> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::I32(s) => s.len(),
            Self::I64(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn get_usize(&self, idx: usize) -> usize {
        match self {
            Self::I32(s) => s[idx] as usize,
            Self::I64(s) => s[idx] as usize,
        }
    }

    #[inline]
    pub(crate) fn get_i64(&self, idx: usize) -> i64 {
        match self {
            Self::I32(s) => i64::from(s[idx]),
            Self::I64(s) => s[idx],
        }
    }
}

pub(crate) enum ValArray<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
}

impl<'py> ValArray<'py> {
    pub(crate) fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
            return Ok(Self::F32(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            return Ok(Self::F64(a));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a 1D float32 or float64 NumPy array"
        )))
    }

    pub(crate) fn view(&self) -> ValSlice<'_> {
        match self {
            Self::F32(a) => ValSlice::F32(cow_slice(a)),
            Self::F64(a) => ValSlice::F64(cow_slice(a)),
        }
    }
}

pub(crate) enum ValSlice<'a> {
    F32(Cow<'a, [f32]>),
    F64(Cow<'a, [f64]>),
}

impl ValSlice<'_> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get_f64(&self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[idx]),
            Self::F64(s) => s[idx],
        }
    }

    #[inline]
    fn get_f32(&self, idx: usize) -> f32 {
        match self {
            Self::F32(s) => s[idx],
            Self::F64(s) => s[idx] as f32,
        }
    }
}

enum FlagArray<'py> {
    Bool(PyReadonlyArray1<'py, bool>),
    I8(PyReadonlyArray1<'py, i8>),
    U8(PyReadonlyArray1<'py, u8>),
    I16(PyReadonlyArray1<'py, i16>),
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

impl<'py> FlagArray<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, bool>>() {
            return Ok(Self::Bool(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, i32>>() {
            return Ok(Self::I32(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
            return Ok(Self::I64(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, i8>>() {
            return Ok(Self::I8(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, u8>>() {
            return Ok(Self::U8(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, i16>>() {
            return Ok(Self::I16(a));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a 1D bool or integer NumPy array"
        )))
    }

    fn view(&self) -> FlagSlice<'_> {
        match self {
            Self::Bool(a) => FlagSlice::Bool(cow_slice(a)),
            Self::I8(a) => FlagSlice::I8(cow_slice(a)),
            Self::U8(a) => FlagSlice::U8(cow_slice(a)),
            Self::I16(a) => FlagSlice::I16(cow_slice(a)),
            Self::I32(a) => FlagSlice::I32(cow_slice(a)),
            Self::I64(a) => FlagSlice::I64(cow_slice(a)),
        }
    }
}

enum FlagSlice<'a> {
    Bool(Cow<'a, [bool]>),
    I8(Cow<'a, [i8]>),
    U8(Cow<'a, [u8]>),
    I16(Cow<'a, [i16]>),
    I32(Cow<'a, [i32]>),
    I64(Cow<'a, [i64]>),
}

impl FlagSlice<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Bool(s) => s.len(),
            Self::I8(s) => s.len(),
            Self::U8(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::I64(s) => s.len(),
        }
    }

    #[inline]
    fn is_nonzero(&self, idx: usize) -> bool {
        match self {
            Self::Bool(s) => s[idx],
            Self::I8(s) => s[idx] != 0,
            Self::U8(s) => s[idx] != 0,
            Self::I16(s) => s[idx] != 0,
            Self::I32(s) => s[idx] != 0,
            Self::I64(s) => s[idx] != 0,
        }
    }
}

pub(crate) fn cow_slice<'a, T: numpy::Element + Copy>(arr: &'a PyReadonlyArray1<'_, T>) -> Cow<'a, [T]> {
    if let Ok(s) = arr.as_slice() {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(arr.as_array().iter().copied().collect())
    }
}

pub(crate) enum CsrData {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl CsrData {
    pub(crate) fn new(as_f32: bool, nnz: usize) -> Self {
        if as_f32 {
            Self::F32(vec![0.0_f32; nnz])
        } else {
            Self::F64(vec![0.0_f64; nnz])
        }
    }

    fn take(&mut self) -> Self {
        match self {
            Self::F32(v) => Self::F32(std::mem::take(v)),
            Self::F64(v) => Self::F64(std::mem::take(v)),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::F32(v) => v.is_empty(),
            Self::F64(v) => v.is_empty(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    #[inline]
    fn set_from_val(&mut self, dst: usize, src: &ValSlice<'_>, pos: usize) {
        match self {
            Self::F32(v) => v[dst] = src.get_f32(pos),
            Self::F64(v) => v[dst] = src.get_f64(pos),
        }
    }
}

pub(crate) fn finish_csr_empty(
    py: Python<'_>,
    n_rows: usize,
    max_col: usize,
    as_f32: bool,
) -> (Py<PyAny>, Py<PyAny>, Py<PyAny>) {
    let use_i32 = max_col <= i32::MAX as usize;
    let out_indptr = if use_i32 {
        PyArray1::from_vec(py, vec![0_i32; n_rows + 1])
            .into_any()
            .unbind()
    } else {
        PyArray1::from_vec(py, vec![0_i64; n_rows + 1])
            .into_any()
            .unbind()
    };
    let out_indices = if use_i32 {
        PyArray1::from_vec(py, Vec::<i32>::new())
            .into_any()
            .unbind()
    } else {
        PyArray1::from_vec(py, Vec::<i64>::new())
            .into_any()
            .unbind()
    };
    let out_data = if as_f32 {
        PyArray1::from_vec(py, Vec::<f32>::new())
            .into_any()
            .unbind()
    } else {
        PyArray1::from_vec(py, Vec::<f64>::new())
            .into_any()
            .unbind()
    };
    (out_indptr, out_indices, out_data)
}

pub(crate) enum CsrIndices {
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl CsrIndices {
    pub(crate) fn new(use_i32: bool, nnz: usize) -> Self {
        if use_i32 {
            Self::I32(vec![0_i32; nnz])
        } else {
            Self::I64(vec![0_i64; nnz])
        }
    }

    fn take(&mut self) -> Self {
        match self {
            Self::I32(v) => Self::I32(std::mem::take(v)),
            Self::I64(v) => Self::I64(std::mem::take(v)),
        }
    }

    #[inline]
    fn set_i32(&mut self, pos: usize, val: i32) {
        match self {
            Self::I32(v) => v[pos] = val,
            Self::I64(v) => v[pos] = i64::from(val),
        }
    }
}

pub(crate) fn finish_csr_output_typed(
    py: Python<'_>,
    indptr_usize: Vec<usize>,
    indices: CsrIndices,
    data: CsrData,
    use_i32: bool,
) -> (Py<PyAny>, Py<PyAny>, Py<PyAny>) {
    let out_indptr = if use_i32 {
        let v: Vec<i32> = indptr_usize.into_iter().map(|x| x as i32).collect();
        PyArray1::from_vec(py, v).into_any().unbind()
    } else {
        let v: Vec<i64> = indptr_usize.into_iter().map(|x| x as i64).collect();
        PyArray1::from_vec(py, v).into_any().unbind()
    };
    let out_indices = match indices {
        CsrIndices::I32(v) => PyArray1::from_vec(py, v).into_any().unbind(),
        CsrIndices::I64(v) => PyArray1::from_vec(py, v).into_any().unbind(),
    };
    let out_data = match data {
        CsrData::F32(v) => PyArray1::from_vec(py, v).into_any().unbind(),
        CsrData::F64(v) => PyArray1::from_vec(py, v).into_any().unbind(),
    };
    (out_indptr, out_indices, out_data)
}

pub(crate) trait CsrIndex: Copy + Ord + Default + Send + Sync {
    fn from_i32(v: i32) -> Self;
    fn from_usize(v: usize) -> Self;
    fn to_usize(self) -> usize;
}

impl CsrIndex for i32 {
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v
    }

    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v as i32
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl CsrIndex for i64 {
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        i64::from(v)
    }

    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v as i64
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

pub(crate) trait CsrVal: Copy + Default + Send + Sync {
    fn from_f32(v: f32) -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl CsrVal for f32 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl CsrVal for f64 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        f64::from(v)
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

fn canonicalize_typed<I: CsrIndex, V: CsrVal>(
    indptr: Vec<usize>,
    mut idx_vec: Vec<I>,
    mut dat_vec: Vec<V>,
    is_binary_s: &[bool],
) -> (Vec<usize>, Vec<I>, Vec<V>) {
    let n_rows = indptr.len().saturating_sub(1);
    let nnz = dat_vec.len();
    if nnz == 0 {
        return (indptr, idx_vec, dat_vec);
    }

    let is_canonical = {
        let check = |r: usize| -> bool {
            let p0 = indptr[r];
            let p1 = indptr[r + 1];
            if p1 <= p0 + 1 {
                return true;
            }
            for pos in (p0 + 1)..p1 {
                if idx_vec[pos] <= idx_vec[pos - 1] {
                    return false;
                }
            }
            true
        };
        if nnz >= PARALLEL_THRESHOLD {
            (0..n_rows).into_par_iter().all(check)
        } else {
            (0..n_rows).all(check)
        }
    };
    if is_canonical {
        return (indptr, idx_vec, dat_vec);
    }

    // Pass 1: In-place parallel sort & deduplicate per row using one reusable scratch Vec per thread.
    let mut new_lens = vec![0usize; n_rows];
    let block_rows = (n_rows / 128).max(64);
    let process_block =
        |scratch: &mut Vec<(I, V)>,
         (r0, r1, blk_i, blk_d, blk_lens): (usize, usize, &mut [I], &mut [V], &mut [usize])| {
            let base = indptr[r0];
            for r in r0..r1 {
                let l0 = indptr[r] - base;
                let l1 = indptr[r + 1] - base;
                let len = l1 - l0;
                if len <= 1 {
                    blk_lens[r - r0] = len;
                    continue;
                }
                let row_i = &mut blk_i[l0..l1];
                let row_d = &mut blk_d[l0..l1];
                let mut sorted = true;
                let mut no_dups = true;
                for pos in 1..len {
                    let cur = row_i[pos];
                    let prev = row_i[pos - 1];
                    if cur < prev {
                        sorted = false;
                        no_dups = false;
                        break;
                    }
                    if cur == prev {
                        no_dups = false;
                    }
                }
                if sorted && no_dups {
                    blk_lens[r - r0] = len;
                    continue;
                }
                if !sorted {
                    scratch.clear();
                    scratch.extend(row_i.iter().copied().zip(row_d.iter().copied()));
                    scratch.sort_unstable_by_key(|&(c, _)| c);
                    let mut out_pos = 0usize;
                    let mut i = 0usize;
                    while i < len {
                        let col = scratch[i].0;
                        let mut j = i + 1;
                        if j == len || scratch[j].0 != col {
                            row_i[out_pos] = col;
                            row_d[out_pos] = scratch[i].1;
                            out_pos += 1;
                            i = j;
                            continue;
                        }
                        let mut sum = scratch[i].1.to_f64();
                        let mut nonzero = sum != 0.0;
                        while j < len && scratch[j].0 == col {
                            let v = scratch[j].1.to_f64();
                            sum += v;
                            if v != 0.0 {
                                nonzero = true;
                            }
                            j += 1;
                        }
                        let final_val = if is_binary_s[col.to_usize()] {
                            if nonzero { 1.0 } else { 0.0 }
                        } else {
                            sum
                        };
                        row_i[out_pos] = col;
                        row_d[out_pos] = V::from_f64(final_val);
                        out_pos += 1;
                        i = j;
                    }
                    blk_lens[r - r0] = out_pos;
                } else {
                    // Already sorted, only duplicates need in-place compaction.
                    let mut out_pos = 0usize;
                    let mut i = 0usize;
                    while i < len {
                        let col = row_i[i];
                        let mut j = i + 1;
                        if j == len || row_i[j] != col {
                            row_i[out_pos] = col;
                            row_d[out_pos] = row_d[i];
                            out_pos += 1;
                            i = j;
                            continue;
                        }
                        let mut sum = row_d[i].to_f64();
                        let mut nonzero = sum != 0.0;
                        while j < len && row_i[j] == col {
                            let v = row_d[j].to_f64();
                            sum += v;
                            if v != 0.0 {
                                nonzero = true;
                            }
                            j += 1;
                        }
                        let final_val = if is_binary_s[col.to_usize()] {
                            if nonzero { 1.0 } else { 0.0 }
                        } else {
                            sum
                        };
                        row_i[out_pos] = col;
                        row_d[out_pos] = V::from_f64(final_val);
                        out_pos += 1;
                        i = j;
                    }
                    blk_lens[r - r0] = out_pos;
                }
            }
        };

    {
        let mut tasks = Vec::new();
        let mut rem_i = idx_vec.as_mut_slice();
        let mut rem_d = dat_vec.as_mut_slice();
        let mut rem_l = new_lens.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + block_rows).min(n_rows);
            let span = indptr[r1] - indptr[r0];
            let (hi, ti) = rem_i.split_at_mut(span);
            let (hd, td) = rem_d.split_at_mut(span);
            let (hl, tl) = rem_l.split_at_mut(r1 - r0);
            rem_i = ti;
            rem_d = td;
            rem_l = tl;
            tasks.push((r0, r1, hi, hd, hl));
            r0 = r1;
        }
        if nnz >= PARALLEL_THRESHOLD && tasks.len() > 1 {
            tasks
                .into_par_iter()
                .for_each_init(|| Vec::with_capacity(256), process_block);
        } else {
            let mut scratch = Vec::with_capacity(256);
            for task in tasks {
                process_block(&mut scratch, task);
            }
        }
    }

    // Prefix sum of compacted lengths: if no duplicates were dropped, return buffers in-place!
    let mut new_indptr = vec![0usize; n_rows + 1];
    let mut new_acc = 0usize;
    for (r, &len) in new_lens.iter().enumerate() {
        new_acc += len;
        new_indptr[r + 1] = new_acc;
    }
    if new_acc == nnz {
        return (indptr, idx_vec, dat_vec);
    }

    // Pass 2 (only when duplicates reduced nnz): parallel block compaction.
    let mut out_i = vec![I::default(); new_acc];
    let mut out_d = vec![V::default(); new_acc];
    if new_acc >= PARALLEL_THRESHOLD {
        let mut copy_tasks = Vec::new();
        let mut rem_oi = out_i.as_mut_slice();
        let mut rem_od = out_d.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + block_rows).min(n_rows);
            let span = new_indptr[r1] - new_indptr[r0];
            let (hi, ti) = rem_oi.split_at_mut(span);
            let (hd, td) = rem_od.split_at_mut(span);
            rem_oi = ti;
            rem_od = td;
            copy_tasks.push((r0, r1, hi, hd));
            r0 = r1;
        }
        let idx_ref = idx_vec.as_slice();
        let dat_ref = dat_vec.as_slice();
        let ind_ref = indptr.as_slice();
        let lens_ref = new_lens.as_slice();
        copy_tasks
            .into_par_iter()
            .for_each(|(r0, r1, dst_i, dst_d)| {
                let mut dst = 0usize;
                for r in r0..r1 {
                    let len = lens_ref[r];
                    if len == 0 {
                        continue;
                    }
                    let p0 = ind_ref[r];
                    dst_i[dst..dst + len].copy_from_slice(&idx_ref[p0..p0 + len]);
                    dst_d[dst..dst + len].copy_from_slice(&dat_ref[p0..p0 + len]);
                    dst += len;
                }
            });
    } else {
        let mut dst = 0usize;
        for r in 0..n_rows {
            let len = new_lens[r];
            if len == 0 {
                continue;
            }
            let p0 = indptr[r];
            out_i[dst..dst + len].copy_from_slice(&idx_vec[p0..p0 + len]);
            out_d[dst..dst + len].copy_from_slice(&dat_vec[p0..p0 + len]);
            dst += len;
        }
    }
    (new_indptr, out_i, out_d)
}

pub(crate) fn canonicalize_csr_buffers(
    indptr: Vec<usize>,
    indices: CsrIndices,
    data: CsrData,
    is_binary_s: &[bool],
    _use_i32: bool,
) -> (Vec<usize>, CsrIndices, CsrData) {
    match (indices, data) {
        (CsrIndices::I32(iv), CsrData::F32(dv)) => {
            let (ip, oi, od) = canonicalize_typed(indptr, iv, dv, is_binary_s);
            (ip, CsrIndices::I32(oi), CsrData::F32(od))
        }
        (CsrIndices::I32(iv), CsrData::F64(dv)) => {
            let (ip, oi, od) = canonicalize_typed(indptr, iv, dv, is_binary_s);
            (ip, CsrIndices::I32(oi), CsrData::F64(od))
        }
        (CsrIndices::I64(iv), CsrData::F32(dv)) => {
            let (ip, oi, od) = canonicalize_typed(indptr, iv, dv, is_binary_s);
            (ip, CsrIndices::I64(oi), CsrData::F32(od))
        }
        (CsrIndices::I64(iv), CsrData::F64(dv)) => {
            let (ip, oi, od) = canonicalize_typed(indptr, iv, dv, is_binary_s);
            (ip, CsrIndices::I64(oi), CsrData::F64(od))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_csr_fill<I: Copy + Send, V: Copy + Send>(
    n_rows: usize,
    total_nnz: usize,
    new_indptr: &[usize],
    indptr_v: &IntSlice<'_>,
    indices_v: &IntSlice<'_>,
    data_v: &ValSlice<'_>,
    remap: &[i32],
    cast_col: fn(i32) -> I,
    read_val: fn(&ValSlice<'_>, usize) -> V,
    out_i: &mut [I],
    out_d: &mut [V],
) {
    if total_nnz >= PARALLEL_THRESHOLD {
        let block_rows = (n_rows / 128).max(64);
        let mut tasks = Vec::new();
        let mut rem_i = out_i;
        let mut rem_d = out_d;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + block_rows).min(n_rows);
            let len = new_indptr[r1] - new_indptr[r0];
            let (hi, ti) = rem_i.split_at_mut(len);
            let (hd, td) = rem_d.split_at_mut(len);
            rem_i = ti;
            rem_d = td;
            tasks.push((r0, r1, hi, hd));
            r0 = r1;
        }
        tasks.into_par_iter().for_each(|(r0, r1, slice_i, slice_d)| {
            let mut dst = 0usize;
            for r in r0..r1 {
                let p0 = indptr_v.get_usize(r);
                let p1 = indptr_v.get_usize(r + 1);
                for pos in p0..p1 {
                    let mapped = remap[indices_v.get_usize(pos)];
                    if mapped >= 0 {
                        slice_i[dst] = cast_col(mapped);
                        slice_d[dst] = read_val(data_v, pos);
                        dst += 1;
                    }
                }
            }
        });
    } else {
        let mut dst = 0usize;
        for r in 0..n_rows {
            let p0 = indptr_v.get_usize(r);
            let p1 = indptr_v.get_usize(r + 1);
            for pos in p0..p1 {
                let mapped = remap[indices_v.get_usize(pos)];
                if mapped >= 0 {
                    out_i[dst] = cast_col(mapped);
                    out_d[dst] = read_val(data_v, pos);
                    dst += 1;
                }
            }
        }
    }
}

#[pyfunction]
pub(crate) fn filter_csr_columns(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    keep: PyReadonlyArray1<'_, i64>,
    n_cols: usize,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let keep_s = cow_slice(&keep);

    let n_rows = indptr_v.len().saturating_sub(1);
    let n_keep = keep_s.len();
    let as_f32 = matches!(data_v, ValSlice::F32(_));
    for &c in keep_s.iter() {
        if c < 0 || (c as usize) >= n_cols {
            return Err(PyValueError::new_err("keep index out of bounds"));
        }
    }
    if n_keep == 0 || n_rows == 0 || data_v.is_empty() {
        return Ok(finish_csr_empty(py, n_rows, n_keep, as_f32));
    }

    let (use_i32, new_indptr, out_indices, out_data) = py.detach(|| {
        let mut remap = vec![-1_i32; n_cols];
        for (new_idx, &old_idx) in keep_s.iter().enumerate() {
            remap[old_idx as usize] = new_idx as i32;
        }

        let mut counts = vec![0usize; n_rows];
        if data_v.len() >= PARALLEL_THRESHOLD {
            counts
                .par_iter_mut()
                .enumerate()
                .for_each(|(r, count_slot)| {
                    let p0 = indptr_v.get_usize(r);
                    let p1 = indptr_v.get_usize(r + 1);
                    let mut c = 0usize;
                    for pos in p0..p1 {
                        if remap[indices_v.get_usize(pos)] >= 0 {
                            c += 1;
                        }
                    }
                    *count_slot = c;
                });
        } else {
            for (r, count_slot) in counts.iter_mut().enumerate() {
                let p0 = indptr_v.get_usize(r);
                let p1 = indptr_v.get_usize(r + 1);
                let mut c = 0usize;
                for pos in p0..p1 {
                    if remap[indices_v.get_usize(pos)] >= 0 {
                        c += 1;
                    }
                }
                *count_slot = c;
            }
        }

        let mut new_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &c) in counts.iter().enumerate() {
            acc += c;
            new_indptr[r + 1] = acc;
        }
        let new_nnz = acc;
        let use_i32 = new_nnz.max(n_keep) <= i32::MAX as usize;
        let total_nnz = data_v.len();
        let mut out_indices = CsrIndices::new(use_i32, new_nnz);
        let mut out_data = CsrData::new(as_f32, new_nnz);
        let get_f32: fn(&ValSlice<'_>, usize) -> f32 = |vs, p| vs.get_f32(p);
        let get_f64: fn(&ValSlice<'_>, usize) -> f64 = |vs, p| vs.get_f64(p);

        match (&mut out_indices, &mut out_data) {
            (CsrIndices::I32(oi), CsrData::F32(od)) => filter_csr_fill(
                n_rows, total_nnz, &new_indptr, &indptr_v, &indices_v, &data_v, &remap,
                |c| c, get_f32, oi, od,
            ),
            (CsrIndices::I32(oi), CsrData::F64(od)) => filter_csr_fill(
                n_rows, total_nnz, &new_indptr, &indptr_v, &indices_v, &data_v, &remap,
                |c| c, get_f64, oi, od,
            ),
            (CsrIndices::I64(oi), CsrData::F32(od)) => filter_csr_fill(
                n_rows, total_nnz, &new_indptr, &indptr_v, &indices_v, &data_v, &remap,
                i64::from, get_f32, oi, od,
            ),
            (CsrIndices::I64(oi), CsrData::F64(od)) => filter_csr_fill(
                n_rows, total_nnz, &new_indptr, &indptr_v, &indices_v, &data_v, &remap,
                i64::from, get_f64, oi, od,
            ),
        }

        (use_i32, new_indptr, out_indices, out_data)
    });

    Ok(finish_csr_output_typed(py, new_indptr, out_indices, out_data, use_i32))
}

#[allow(clippy::too_many_arguments)]
fn take_csr_fill<I: Copy + Send, V: Copy + Send>(
    n_out: usize,
    new_nnz: usize,
    new_indptr: &[usize],
    pos_s: &[i64],
    indptr_v: &IntSlice<'_>,
    indices_v: &IntSlice<'_>,
    data_v: &ValSlice<'_>,
    cast_idx: fn(&IntSlice<'_>, usize) -> I,
    read_val: fn(&ValSlice<'_>, usize) -> V,
    out_i: &mut [I],
    out_d: &mut [V],
) {
    if new_nnz >= PARALLEL_THRESHOLD {
        let block_rows = (n_out / 128).max(64);
        let mut tasks = Vec::new();
        let mut rem_i = out_i;
        let mut rem_d = out_d;
        let mut r0 = 0usize;
        while r0 < n_out {
            let r1 = (r0 + block_rows).min(n_out);
            let len = new_indptr[r1] - new_indptr[r0];
            let (hi, ti) = rem_i.split_at_mut(len);
            let (hd, td) = rem_d.split_at_mut(len);
            rem_i = ti;
            rem_d = td;
            tasks.push((r0, r1, hi, hd));
            r0 = r1;
        }
        tasks.into_par_iter().for_each(|(r0, r1, slice_i, slice_d)| {
            let mut dst = 0usize;
            for &row in &pos_s[r0..r1] {
                let r = row as usize;
                let p0 = indptr_v.get_usize(r);
                let p1 = indptr_v.get_usize(r + 1);
                for pos in p0..p1 {
                    slice_i[dst] = cast_idx(indices_v, pos);
                    slice_d[dst] = read_val(data_v, pos);
                    dst += 1;
                }
            }
        });
    } else {
        let mut dst = 0usize;
        for &row in pos_s {
            let r = row as usize;
            let p0 = indptr_v.get_usize(r);
            let p1 = indptr_v.get_usize(r + 1);
            for pos in p0..p1 {
                out_i[dst] = cast_idx(indices_v, pos);
                out_d[dst] = read_val(data_v, pos);
                dst += 1;
            }
        }
    }
}

#[pyfunction]
pub(crate) fn take_csr_rows(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    positions: PyReadonlyArray1<'_, i64>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let pos_s = cow_slice(&positions);

    let n_src_rows = indptr_v.len().saturating_sub(1);
    for &p in pos_s.iter() {
        if p < 0 || (p as usize) >= n_src_rows {
            return Err(PyValueError::new_err(format!(
                "Row position {p} out of bounds for matrix with {n_src_rows} rows"
            )));
        }
    }

    let idx_is_i32 = matches!(indices_v, IntSlice::I32(_));
    let as_f32 = matches!(data_v, ValSlice::F32(_));
    let n_out = pos_s.len();
    let (use_i32, new_indptr, out_indices, out_data) = py.detach(|| {
        let mut new_indptr = vec![0usize; n_out + 1];
        let mut acc = 0usize;
        for (i, &row) in pos_s.iter().enumerate() {
            let r = row as usize;
            let len = indptr_v.get_usize(r + 1) - indptr_v.get_usize(r);
            acc += len;
            new_indptr[i + 1] = acc;
        }
        let new_nnz = acc;
        let max_col_fits_i32 = if idx_is_i32 || new_nnz == 0 {
            true
        } else if new_nnz <= i32::MAX as usize {
            let mut fits = true;
            'check_cols: for &row in pos_s.iter() {
                let r = row as usize;
                let s = indptr_v.get_usize(r);
                let e = indptr_v.get_usize(r + 1);
                for p in s..e {
                    let c = indices_v.get_i64(p);
                    if c < 0 || c > i64::from(i32::MAX) {
                        fits = false;
                        break 'check_cols;
                    }
                }
            }
            fits
        } else {
            false
        };
        let use_i32 = new_nnz <= i32::MAX as usize && max_col_fits_i32;
        let mut out_indices = CsrIndices::new(use_i32, new_nnz);
        let mut out_data = CsrData::new(as_f32, new_nnz);

        let get_f32: fn(&ValSlice<'_>, usize) -> f32 = |vs, p| vs.get_f32(p);
        let get_f64: fn(&ValSlice<'_>, usize) -> f64 = |vs, p| vs.get_f64(p);
        let get_i32: fn(&IntSlice<'_>, usize) -> i32 = |is, p| is.get_i64(p) as i32;
        let get_i64: fn(&IntSlice<'_>, usize) -> i64 = |is, p| is.get_i64(p);

        match (&mut out_indices, &mut out_data) {
            (CsrIndices::I32(oi), CsrData::F32(od)) => take_csr_fill(
                n_out, new_nnz, &new_indptr, &pos_s, &indptr_v, &indices_v, &data_v,
                get_i32, get_f32, oi, od,
            ),
            (CsrIndices::I32(oi), CsrData::F64(od)) => take_csr_fill(
                n_out, new_nnz, &new_indptr, &pos_s, &indptr_v, &indices_v, &data_v,
                get_i32, get_f64, oi, od,
            ),
            (CsrIndices::I64(oi), CsrData::F32(od)) => take_csr_fill(
                n_out, new_nnz, &new_indptr, &pos_s, &indptr_v, &indices_v, &data_v,
                get_i64, get_f32, oi, od,
            ),
            (CsrIndices::I64(oi), CsrData::F64(od)) => take_csr_fill(
                n_out, new_nnz, &new_indptr, &pos_s, &indptr_v, &indices_v, &data_v,
                get_i64, get_f64, oi, od,
            ),
        }

        (use_i32, new_indptr, out_indices, out_data)
    });

    Ok(finish_csr_output_typed(
        py,
        new_indptr,
        out_indices,
        out_data,
        use_i32,
    ))
}

#[pyfunction]
pub(crate) fn scale_csr_data<'py>(
    py: Python<'py>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    scale: PyReadonlyArray1<'_, f64>,
) -> PyResult<Py<PyAny>> {
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let scale_s = cow_slice(&scale);
    let nnz = data_v.len();
    if indices_v.len() != nnz {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }

    match &data_v {
        ValSlice::F32(src) => {
            let src_s = src.as_ref();
            let out = py.detach(|| {
                let mut out = vec![0.0_f32; nnz];
                if nnz >= PARALLEL_THRESHOLD {
                    match &indices_v {
                        IntSlice::I32(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let s = scale_s[idx[i] as usize];
                                let v = src_s[i];
                                *slot = if s == 1.0 { v } else { (f64::from(v) / s) as f32 };
                            });
                        }
                        IntSlice::I64(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let s = scale_s[idx[i] as usize];
                                let v = src_s[i];
                                *slot = if s == 1.0 { v } else { (f64::from(v) / s) as f32 };
                            });
                        }
                    }
                } else {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let s = scale_s[indices_v.get_usize(i)];
                        let v = src_s[i];
                        *slot = if s == 1.0 { v } else { (f64::from(v) / s) as f32 };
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
                                let s = scale_s[idx[i] as usize];
                                let v = src_s[i];
                                *slot = if s == 1.0 { v } else { v / s };
                            });
                        }
                        IntSlice::I64(idx) => {
                            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                                let s = scale_s[idx[i] as usize];
                                let v = src_s[i];
                                *slot = if s == 1.0 { v } else { v / s };
                            });
                        }
                    }
                } else {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let s = scale_s[indices_v.get_usize(i)];
                        let v = src_s[i];
                        *slot = if s == 1.0 { v } else { v / s };
                    }
                }
                out
            });
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
    }
}

#[pyfunction]
pub(crate) fn normalize_max_csr<'py>(
    py: Python<'py>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    n_cols: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let nnz = data_v.len();
    if indices_v.len() != nnz {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }

    let largest = py.detach(|| {
        if nnz >= 200_000 && n_cols > 0 && n_cols <= 2_000_000 {
            let max_by_mem = (64_000_000 / (n_cols * std::mem::size_of::<f64>())).max(1);
            let n_threads = crate::simd::mem_bound_workers(32).min(max_by_mem);
            let chunk_size = (nnz.div_ceil(n_threads)).max(32_768);
            let partials: Vec<Vec<f64>> = (0..nnz)
                .into_par_iter()
                .step_by(chunk_size)
                .map(|start| {
                    let end = (start + chunk_size).min(nnz);
                    let mut local = vec![0.0_f64; n_cols];
                    for pos in start..end {
                        let col = indices_v.get_usize(pos);
                        let a = data_v.get_f64(pos).abs();
                        if a > local[col] {
                            local[col] = a;
                        }
                    }
                    local
                })
                .collect();
            let mut merged = vec![0.0_f64; n_cols];
            for p in partials {
                for j in 0..n_cols {
                    if p[j] > merged[j] {
                        merged[j] = p[j];
                    }
                }
            }
            merged
        } else {
            let mut local = vec![0.0_f64; n_cols];
            for pos in 0..nnz {
                let col = indices_v.get_usize(pos);
                let a = data_v.get_f64(pos).abs();
                if a > local[col] {
                    local[col] = a;
                }
            }
            local
        }
    });
    Ok(PyArray1::from_vec(py, largest))
}

type CovSummaryOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
pub(crate) fn covariate_summary_csr<'py>(
    py: Python<'py>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    outcome: PyReadonlyArray1<'_, bool>,
    is_binary: PyReadonlyArray1<'_, bool>,
    n_cols: usize,
) -> PyResult<CovSummaryOut<'py>> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let outcome_s = cow_slice(&outcome);
    let binary_s = cow_slice(&is_binary);

    let n_rows = indptr_v.len().saturating_sub(1);
    if outcome_s.len() != n_rows {
        return Err(PyValueError::new_err("outcome length does not match indptr"));
    }
    if binary_s.len() != n_cols {
        return Err(PyValueError::new_err("is_binary length does not match n_cols"));
    }

    struct Acc {
        c_pos: Vec<i64>,
        c_neg: Vec<i64>,
        t_pos: Vec<f64>,
        s_pos: Vec<f64>,
        t_neg: Vec<f64>,
        s_neg: Vec<f64>,
    }

    let acc_chunk = |r0: usize, r1: usize| -> Acc {
        let mut acc = Acc {
            c_pos: vec![0_i64; n_cols],
            c_neg: vec![0_i64; n_cols],
            t_pos: vec![0.0_f64; n_cols],
            s_pos: vec![0.0_f64; n_cols],
            t_neg: vec![0.0_f64; n_cols],
            s_neg: vec![0.0_f64; n_cols],
        };
        for r in r0..r1 {
            let p0 = indptr_v.get_usize(r);
            let p1 = indptr_v.get_usize(r + 1);
            if outcome_s[r] {
                for pos in p0..p1 {
                    let col = indices_v.get_usize(pos);
                    let v = data_v.get_f64(pos);
                    if !binary_s[col] || v != 0.0 {
                        acc.c_pos[col] += 1;
                    }
                    acc.t_pos[col] += v;
                    acc.s_pos[col] += v * v;
                }
            } else {
                for pos in p0..p1 {
                    let col = indices_v.get_usize(pos);
                    let v = data_v.get_f64(pos);
                    if !binary_s[col] || v != 0.0 {
                        acc.c_neg[col] += 1;
                    }
                    acc.t_neg[col] += v;
                    acc.s_neg[col] += v * v;
                }
            }
        }
        acc
    };

    let (c_pos, c_neg, t_pos, s_pos, t_neg, s_neg) = py.detach(|| {
        let out = if data_v.len() >= 200_000 && n_cols > 0 && n_cols <= 2_000_000 {
            let max_by_mem = (64_000_000 / (n_cols * 48)).max(1);
            let n_threads = crate::simd::mem_bound_workers(32).min(max_by_mem);
            let step = (n_rows.div_ceil(n_threads)).max(1);
            let ranges: Vec<(usize, usize)> = (0..n_rows)
                .step_by(step)
                .map(|r0| (r0, (r0 + step).min(n_rows)))
                .collect();
            let parts: Vec<Acc> = ranges
                .into_par_iter()
                .map(|(r0, r1)| acc_chunk(r0, r1))
                .collect();
            let mut merged = Acc {
                c_pos: vec![0_i64; n_cols],
                c_neg: vec![0_i64; n_cols],
                t_pos: vec![0.0_f64; n_cols],
                s_pos: vec![0.0_f64; n_cols],
                t_neg: vec![0.0_f64; n_cols],
                s_neg: vec![0.0_f64; n_cols],
            };
            for part in parts {
                for j in 0..n_cols {
                    merged.c_pos[j] += part.c_pos[j];
                    merged.c_neg[j] += part.c_neg[j];
                    merged.t_pos[j] += part.t_pos[j];
                    merged.s_pos[j] += part.s_pos[j];
                    merged.t_neg[j] += part.t_neg[j];
                    merged.s_neg[j] += part.s_neg[j];
                }
            }
            merged
        } else {
            acc_chunk(0, n_rows)
        };

        (
            out.c_pos,
            out.c_neg,
            out.t_pos,
            out.s_pos,
            out.t_neg,
            out.s_neg,
        )
    });

    Ok((
        PyArray1::from_vec(py, c_pos),
        PyArray1::from_vec(py, c_neg),
        PyArray1::from_vec(py, t_pos),
        PyArray1::from_vec(py, s_pos),
        PyArray1::from_vec(py, t_neg),
        PyArray1::from_vec(py, s_neg),
    ))
}

pub(crate) enum FastLookup {
    Empty,
    Identity(usize),
    Lut(Vec<i32>),
    Map(FxHashMap<i64, i32>),
}

impl FastLookup {
    pub(crate) fn try_from_ids(ids: &[i64]) -> Result<Self, &'static str> {
        let n = ids.len();
        if n == 0 {
            return Ok(Self::Empty);
        }
        if n > i32::MAX as usize {
            return Err("id array length exceeds i32::MAX");
        }
        let mut is_identity = true;
        let mut min_v = i64::MAX;
        let mut max_v = i64::MIN;
        for (i, &v) in ids.iter().enumerate() {
            if v != i as i64 {
                is_identity = false;
            }
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if is_identity {
            return Ok(Self::Identity(n));
        }
        let lut_cap = (4 * n).clamp(4_000_000, 256_000_000);
        if min_v >= 0 && (max_v as usize) < lut_cap {
            let mut lut = vec![-1_i32; max_v as usize + 1];
            for (pos, &v) in ids.iter().enumerate() {
                let slot = &mut lut[v as usize];
                if *slot != -1 {
                    return Err("duplicate ids are not allowed");
                }
                *slot = pos as i32;
            }
            return Ok(Self::Lut(lut));
        }
        let mut map = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (pos, &v) in ids.iter().enumerate() {
            if map.insert(v, pos as i32).is_some() {
                return Err("duplicate ids are not allowed");
            }
        }
        Ok(Self::Map(map))
    }

    pub(crate) fn from_ids(ids: &[i64]) -> Self {
        let n = ids.len();
        if n == 0 {
            return Self::Empty;
        }
        let mut is_identity = true;
        let mut min_v = i64::MAX;
        let mut max_v = i64::MIN;
        for (i, &v) in ids.iter().enumerate() {
            if v != i as i64 {
                is_identity = false;
            }
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if is_identity {
            return Self::Identity(n);
        }
        let lut_cap = (4 * n).clamp(4_000_000, 256_000_000);
        if min_v >= 0 && (max_v as usize) < lut_cap {
            let mut lut = vec![-1_i32; max_v as usize + 1];
            for (pos, &v) in ids.iter().enumerate() {
                lut[v as usize] = pos as i32;
            }
            return Self::Lut(lut);
        }
        let mut map = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (pos, &v) in ids.iter().enumerate() {
            map.insert(v, pos as i32);
        }
        Self::Map(map)
    }

    #[inline]
    pub(crate) fn get(&self, id: i64) -> i32 {
        match self {
            Self::Empty => -1,
            Self::Identity(n) => {
                if id >= 0 && (id as usize) < *n {
                    id as i32
                } else {
                    -1
                }
            }
            Self::Lut(lut) => {
                if id >= 0 && (id as usize) < lut.len() {
                    lut[id as usize]
                } else {
                    -1
                }
            }
            Self::Map(map) => map.get(&id).copied().unwrap_or(-1),
        }
    }
}

struct ChunkSeg<'a> {
    rows: &'a IntSlice<'a>,
    cols: &'a IntSlice<'a>,
    vals: &'a ValSlice<'a>,
    start: usize,
    end: usize,
}

struct CountSeg<'a> {
    rows: &'a IntSlice<'a>,
    cols: Option<&'a IntSlice<'a>>,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct SegMeta {
    pub(crate) kept: usize,
    pub(crate) monotone: bool,
    pub(crate) first_row: i32,
    pub(crate) last_row: i32,
}

#[inline(always)]
fn count_one_seg_atomic(
    seg: &CountSeg<'_>,
    meta: &mut SegMeta,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    all_cols_known: bool,
    counts: &[AtomicUsize],
) {
    let mut prev = -1_i32;
    let mut first = -1_i32;
    let mut mono = true;
    let mut kept = 0usize;
    let mut run_row = -1_i32;
    let mut run_cnt = 0usize;
    let mut has_last_r = false;
    let mut last_raw_r = 0_i64;
    let mut last_rp = -1_i32;

    macro_rules! scan_rows {
        ($rs:expr, $to_i64:expr) => {
            if let Some(cv) = seg.cols.filter(|_| !all_cols_known) {
                for pos in seg.start..seg.end {
                    let raw_r = $to_i64($rs[pos]);
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 || col_lookup.get(cv.get_i64(pos)) < 0 {
                        continue;
                    }
                    if rp == run_row {
                        run_cnt += 1;
                    } else {
                        if run_cnt > 0 {
                            counts[run_row as usize].fetch_add(run_cnt, Ordering::Relaxed);
                        }
                        run_row = rp;
                        run_cnt = 1;
                    }
                    if kept == 0 {
                        first = rp;
                    } else if rp < prev {
                        mono = false;
                    }
                    prev = rp;
                    kept += 1;
                }
            } else {
                for &raw_v in &$rs[seg.start..seg.end] {
                    let raw_r = $to_i64(raw_v);
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 {
                        continue;
                    }
                    if rp == run_row {
                        run_cnt += 1;
                    } else {
                        if run_cnt > 0 {
                            counts[run_row as usize].fetch_add(run_cnt, Ordering::Relaxed);
                        }
                        run_row = rp;
                        run_cnt = 1;
                    }
                    if kept == 0 {
                        first = rp;
                    } else if rp < prev {
                        mono = false;
                    }
                    prev = rp;
                    kept += 1;
                }
            }
        };
    }

    match seg.rows {
        IntSlice::I32(rs) => scan_rows!(rs, i64::from),
        IntSlice::I64(rs) => scan_rows!(rs, |v| v),
    }
    if run_cnt > 0 {
        counts[run_row as usize].fetch_add(run_cnt, Ordering::Relaxed);
    }
    meta.kept = kept;
    meta.monotone = mono;
    meta.first_row = first;
    meta.last_row = prev;
}

const LOCAL_HIST_MEM_BUDGET: usize = 32_000_000;
const LOCAL_HIST_MAX_ROWS: usize = 524_288;

#[inline]
fn adaptive_seg_size(total_records: usize) -> usize {
    let n_threads = rayon::current_num_threads().max(1);
    (total_records / (n_threads * 2)).clamp(16_384, SEG_SIZE)
}

#[inline]
pub(crate) fn local_hist_workers(n_rows: usize) -> usize {
    if n_rows == 0 || n_rows > LOCAL_HIST_MAX_ROWS {
        return 0;
    }
    let max_by_mem = LOCAL_HIST_MEM_BUDGET / (n_rows * std::mem::size_of::<u32>());
    crate::simd::mem_bound_workers(48).min(max_by_mem)
}

pub(crate) fn reduce_u32_histograms_into(partials: &[Vec<u32>], counts: &mut [AtomicUsize]) {
    if partials.is_empty() || counts.is_empty() {
        return;
    }
    if counts.len() >= 16_384 && partials.len() >= 2 {
        counts.par_chunks_mut(8192).enumerate().for_each(|(ci, dst)| {
            let base = ci * 8192;
            for p in partials {
                let src = &p[base..base + dst.len()];
                for (slot, &c) in dst.iter_mut().zip(src.iter()) {
                    *slot.get_mut() += c as usize;
                }
            }
        });
    } else {
        for p in partials {
            for (slot, &c) in counts.iter_mut().zip(p.iter()) {
                *slot.get_mut() += c as usize;
            }
        }
    }
}

#[inline(always)]
fn count_one_seg_local_u32(
    seg: &CountSeg<'_>,
    meta: &mut SegMeta,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    all_cols_known: bool,
    local: &mut [u32],
) {
    let mut prev = -1_i32;
    let mut first = -1_i32;
    let mut mono = true;
    let mut kept = 0usize;
    let mut has_last_r = false;
    let mut last_raw_r = 0_i64;
    let mut last_rp = -1_i32;

    macro_rules! scan_rows {
        ($rs:expr, $to_i64:expr) => {
            if let Some(cv) = seg.cols.filter(|_| !all_cols_known) {
                for pos in seg.start..seg.end {
                    let raw_r = $to_i64($rs[pos]);
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 || col_lookup.get(cv.get_i64(pos)) < 0 {
                        continue;
                    }
                    local[rp as usize] += 1;
                    if kept == 0 {
                        first = rp;
                    } else if rp < prev {
                        mono = false;
                    }
                    prev = rp;
                    kept += 1;
                }
            } else {
                for &raw_v in &$rs[seg.start..seg.end] {
                    let raw_r = $to_i64(raw_v);
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 {
                        continue;
                    }
                    local[rp as usize] += 1;
                    if kept == 0 {
                        first = rp;
                    } else if rp < prev {
                        mono = false;
                    }
                    prev = rp;
                    kept += 1;
                }
            }
        };
    }

    match seg.rows {
        IntSlice::I32(rs) => scan_rows!(rs, i64::from),
        IntSlice::I64(rs) => scan_rows!(rs, |v| v),
    }
    meta.kept = kept;
    meta.monotone = mono;
    meta.first_row = first;
    meta.last_row = prev;
}

/// Parallel Pass 1 row-count accumulation without the O(nnz) run-vector explosion.
/// Uses thread-local `u32` histograms within a 32 MB memory budget (zero atomic contention)
/// and run-length coalesced `AtomicUsize` updates for larger `n_rows` (constant RAM up to 20M+ rows).
#[allow(clippy::too_many_arguments)]
fn count_segments_into(
    segs: &[CountSeg<'_>],
    metas: &mut [SegMeta],
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    all_cols_known: bool,
    counts: &mut [AtomicUsize],
    total_records: usize,
) {
    let n_rows = counts.len();
    let n_segs = segs.len();
    if total_records >= PARALLEL_THRESHOLD && n_segs > 1 {
        let max_hist_workers = local_hist_workers(n_rows);
        let use_local = max_hist_workers >= 2
            && total_records <= u32::MAX as usize
            && (n_rows <= 65_536 || total_records >= n_rows * 2);
        if use_local {
            let n_workers = max_hist_workers.min(n_segs);
            let segs_per = n_segs.div_ceil(n_workers);
            let mut slices: Vec<(&[CountSeg<'_>], &mut [SegMeta])> = Vec::with_capacity(n_workers);
            let mut rem = metas;
            let mut s0 = 0usize;
            while s0 < n_segs {
                let s1 = (s0 + segs_per).min(n_segs);
                let (h, t) = rem.split_at_mut(s1 - s0);
                rem = t;
                slices.push((&segs[s0..s1], h));
                s0 = s1;
            }
            let partials: Vec<Vec<u32>> = slices
                .into_par_iter()
                .map(|(ss, ms)| {
                    let mut local = vec![0u32; n_rows];
                    for (seg, meta) in ss.iter().zip(ms.iter_mut()) {
                        count_one_seg_local_u32(
                            seg,
                            meta,
                            row_lookup,
                            col_lookup,
                            all_cols_known,
                            &mut local,
                        );
                    }
                    local
                })
                .collect();
            reduce_u32_histograms_into(&partials, counts);
        } else {
            let counts_ref: &[AtomicUsize] = counts;
            segs.par_iter()
                .zip(metas.par_iter_mut())
                .for_each(|(seg, meta)| {
                    count_one_seg_atomic(
                        seg,
                        meta,
                        row_lookup,
                        col_lookup,
                        all_cols_known,
                        counts_ref,
                    );
                });
        }
    } else {
        for (seg, meta) in segs.iter().zip(metas.iter_mut()) {
            let mut prev = -1_i32;
            let mut first = -1_i32;
            let mut mono = true;
            let mut kept = 0usize;
            for pos in seg.start..seg.end {
                let rp = row_lookup.get(seg.rows.get_i64(pos));
                if rp < 0 {
                    continue;
                }
                if !all_cols_known {
                    if let Some(cv) = seg.cols {
                        if col_lookup.get(cv.get_i64(pos)) < 0 {
                            continue;
                        }
                    }
                }
                *counts[rp as usize].get_mut() += 1;
                if kept == 0 {
                    first = rp;
                } else if rp < prev {
                    mono = false;
                }
                prev = rp;
                kept += 1;
            }
            meta.kept = kept;
            meta.monotone = mono;
            meta.first_row = first;
            meta.last_row = prev;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_mono_typed<I: CsrIndex, V: CsrVal>(
    segs: &[ChunkSeg<'_>],
    metas: &[SegMeta],
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    out_i: &mut [I],
    out_d: &mut [V],
) {
    let mut tasks: Vec<(&ChunkSeg<'_>, &mut [I], &mut [V])> = Vec::with_capacity(segs.len());
    let mut rem_i = out_i;
    let mut rem_d = out_d;
    for (seg, meta) in segs.iter().zip(metas.iter()) {
        let (hi, ti) = rem_i.split_at_mut(meta.kept);
        let (hd, td) = rem_d.split_at_mut(meta.kept);
        rem_i = ti;
        rem_d = td;
        tasks.push((seg, hi, hd));
    }
    tasks.into_par_iter().for_each(|(seg, slice_i, slice_d)| {
        if slice_i.is_empty() {
            return;
        }
        let mut dst = 0usize;
        let mut has_last_r = false;
        let mut last_raw_r = 0_i64;
        let mut last_rp = -1_i32;

        macro_rules! run_mono {
            ($rs:expr, $r_to_i64:expr, $cs:expr, $c_to_i64:expr, $vs:expr, $v_cast:expr) => {
                for pos in seg.start..seg.end {
                    let raw_r = $r_to_i64($rs[pos]);
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get($c_to_i64($cs[pos]));
                    if cp < 0 {
                        continue;
                    }
                    slice_i[dst] = I::from_i32(cp);
                    slice_d[dst] = $v_cast($vs[pos]);
                    dst += 1;
                }
            };
        }

        match (seg.rows, seg.cols, seg.vals) {
            (IntSlice::I64(rs), IntSlice::I64(cs), ValSlice::F32(vs)) => {
                run_mono!(rs, |x| x, cs, |x| x, vs, V::from_f32)
            }
            (IntSlice::I64(rs), IntSlice::I64(cs), ValSlice::F64(vs)) => {
                run_mono!(rs, |x| x, cs, |x| x, vs, V::from_f64)
            }
            (IntSlice::I32(rs), IntSlice::I64(cs), ValSlice::F32(vs)) => {
                run_mono!(rs, i64::from, cs, |x| x, vs, V::from_f32)
            }
            (IntSlice::I32(rs), IntSlice::I64(cs), ValSlice::F64(vs)) => {
                run_mono!(rs, i64::from, cs, |x| x, vs, V::from_f64)
            }
            (IntSlice::I64(rs), IntSlice::I32(cs), ValSlice::F32(vs)) => {
                run_mono!(rs, |x| x, cs, i64::from, vs, V::from_f32)
            }
            (IntSlice::I64(rs), IntSlice::I32(cs), ValSlice::F64(vs)) => {
                run_mono!(rs, |x| x, cs, i64::from, vs, V::from_f64)
            }
            (IntSlice::I32(rs), IntSlice::I32(cs), ValSlice::F32(vs)) => {
                run_mono!(rs, i64::from, cs, i64::from, vs, V::from_f32)
            }
            (IntSlice::I32(rs), IntSlice::I32(cs), ValSlice::F64(vs)) => {
                run_mono!(rs, i64::from, cs, i64::from, vs, V::from_f64)
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn scatter_mono_range(
    segs: &[ChunkSeg<'_>],
    metas: &[SegMeta],
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    indices: &mut CsrIndices,
    data: &mut CsrData,
    start: usize,
    end: usize,
) {
    match (indices, data) {
        (CsrIndices::I32(idx_s), CsrData::F32(dat_s)) => scatter_mono_typed(
            segs,
            metas,
            row_lookup,
            col_lookup,
            &mut idx_s[start..end],
            &mut dat_s[start..end],
        ),
        (CsrIndices::I32(idx_s), CsrData::F64(dat_s)) => scatter_mono_typed(
            segs,
            metas,
            row_lookup,
            col_lookup,
            &mut idx_s[start..end],
            &mut dat_s[start..end],
        ),
        (CsrIndices::I64(idx_s), CsrData::F32(dat_s)) => scatter_mono_typed(
            segs,
            metas,
            row_lookup,
            col_lookup,
            &mut idx_s[start..end],
            &mut dat_s[start..end],
        ),
        (CsrIndices::I64(idx_s), CsrData::F64(dat_s)) => scatter_mono_typed(
            segs,
            metas,
            row_lookup,
            col_lookup,
            &mut idx_s[start..end],
            &mut dat_s[start..end],
        ),
    }
}

/// Cache-blocked, wave-bounded 64-bucket parallel unsorted scatter (100% safe Rust, zero
/// atomics, L1 DTLB-resident partitioning, capped at ~48 MB temporary buffer for any input size).
#[allow(clippy::too_many_arguments)]
fn scatter_unsorted_typed<I: CsrIndex, V: CsrVal>(
    segs: &[ChunkSeg<'_>],
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    indptr: &[usize],
    fill_cursors: &mut [usize],
    out_i: &mut [I],
    out_d: &mut [V],
    total_records: usize,
    check_overflow: bool,
) -> Result<(), &'static str> {
    let n_rows = fill_cursors.len();
    if n_rows == 0 || segs.is_empty() {
        return Ok(());
    }
    if total_records < PARALLEL_THRESHOLD || n_rows <= 1 || segs.len() <= 1 {
        for seg in segs {
            for pos in seg.start..seg.end {
                let rp = row_lookup.get(seg.rows.get_i64(pos));
                if rp < 0 {
                    continue;
                }
                let cp = col_lookup.get(seg.cols.get_i64(pos));
                if cp < 0 {
                    continue;
                }
                let r = rp as usize;
                let dst = fill_cursors[r];
                if check_overflow && dst >= indptr[r + 1] {
                    return Err(
                        "fill_batch received more entries for row than count_batch prepared",
                    );
                }
                fill_cursors[r] = dst + 1;
                out_i[dst] = I::from_i32(cp);
                out_d[dst] = match seg.vals {
                    ValSlice::F32(vs) => V::from_f32(vs[pos]),
                    ValSlice::F64(vs) => V::from_f64(vs[pos]),
                };
            }
        }
        return Ok(());
    }

    const WAVE_RECORDS: usize = 4_000_000;
    let target = 64usize.min(n_rows);
    let rows_per_bucket = n_rows.div_ceil(target).next_power_of_two();
    let shift = rows_per_bucket.trailing_zeros();
    let n_buckets = ((n_rows - 1) >> shift) + 1;

    let mut w_start = 0usize;
    while w_start < segs.len() {
        let mut w_end = w_start;
        let mut w_recs = 0usize;
        while w_end < segs.len()
            && (w_end == w_start || w_recs + (segs[w_end].end - segs[w_end].start) <= WAVE_RECORDS)
        {
            w_recs += segs[w_end].end - segs[w_end].start;
            w_end += 1;
        }
        let wave_segs = &segs[w_start..w_end];
        let n_workers = crate::simd::mem_bound_workers(48).min(wave_segs.len()).max(1);
        let segs_per_worker = wave_segs.len().div_ceil(n_workers);
        let mean = w_recs / (n_workers * n_buckets);
        let est_per_bucket = mean + mean / 6 + 32;

        // Stage 1: Parallel ID lookup & partition into L1 DTLB-friendly sequential buckets.
        let worker_chunks: Vec<&[ChunkSeg<'_>]> = wave_segs.chunks(segs_per_worker).collect();
        let worker_buckets: Vec<Vec<Vec<(u32, I, V)>>> = worker_chunks
            .into_par_iter()
            .map(|wsegs| {
                let mut buckets: Vec<Vec<(u32, I, V)>> = (0..n_buckets)
                    .map(|_| Vec::with_capacity(est_per_bucket))
                    .collect();
                for seg in wsegs {
                    macro_rules! part_seg {
                        ($rs:expr, $r_to_i64:expr, $cs:expr, $c_to_i64:expr, $vs:expr, $v_cast:expr) => {
                            for pos in seg.start..seg.end {
                                let rp = row_lookup.get($r_to_i64($rs[pos]));
                                if rp < 0 {
                                    continue;
                                }
                                let cp = col_lookup.get($c_to_i64($cs[pos]));
                                if cp < 0 {
                                    continue;
                                }
                                let b = (rp as usize) >> shift;
                                buckets[b].push((rp as u32, I::from_i32(cp), $v_cast($vs[pos])));
                            }
                        };
                    }
                    match (seg.rows, seg.cols, seg.vals) {
                        (IntSlice::I64(rs), IntSlice::I64(cs), ValSlice::F32(vs)) => {
                            part_seg!(rs, |x| x, cs, |x| x, vs, V::from_f32)
                        }
                        (IntSlice::I64(rs), IntSlice::I64(cs), ValSlice::F64(vs)) => {
                            part_seg!(rs, |x| x, cs, |x| x, vs, V::from_f64)
                        }
                        (IntSlice::I32(rs), IntSlice::I64(cs), ValSlice::F32(vs)) => {
                            part_seg!(rs, i64::from, cs, |x| x, vs, V::from_f32)
                        }
                        (IntSlice::I32(rs), IntSlice::I64(cs), ValSlice::F64(vs)) => {
                            part_seg!(rs, i64::from, cs, |x| x, vs, V::from_f64)
                        }
                        (IntSlice::I64(rs), IntSlice::I32(cs), ValSlice::F32(vs)) => {
                            part_seg!(rs, |x| x, cs, i64::from, vs, V::from_f32)
                        }
                        (IntSlice::I64(rs), IntSlice::I32(cs), ValSlice::F64(vs)) => {
                            part_seg!(rs, |x| x, cs, i64::from, vs, V::from_f64)
                        }
                        (IntSlice::I32(rs), IntSlice::I32(cs), ValSlice::F32(vs)) => {
                            part_seg!(rs, i64::from, cs, i64::from, vs, V::from_f32)
                        }
                        (IntSlice::I32(rs), IntSlice::I32(cs), ValSlice::F64(vs)) => {
                            part_seg!(rs, i64::from, cs, i64::from, vs, V::from_f64)
                        }
                    }
                }
                buckets
            })
            .collect();

        // Stage 2: Parallel L2-resident scatter into disjoint row-bucket output slices.
        type BucketTask<'a, II, VV> = (usize, usize, &'a mut [usize], &'a mut [II], &'a mut [VV]);
        let mut tasks: Vec<BucketTask<'_, I, V>> = Vec::with_capacity(n_buckets);
        let mut rem_f: &mut [usize] = fill_cursors;
        let mut rem_i: &mut [I] = out_i;
        let mut rem_d: &mut [V] = out_d;
        for b in 0..n_buckets {
            let r0 = b << shift;
            let r1 = ((b + 1) << shift).min(n_rows);
            let span = indptr[r1] - indptr[r0];
            let (hf, tf) = rem_f.split_at_mut(r1 - r0);
            let (hi, ti) = rem_i.split_at_mut(span);
            let (hd, td) = rem_d.split_at_mut(span);
            rem_f = tf;
            rem_i = ti;
            rem_d = td;
            tasks.push((b, r0, hf, hi, hd));
        }

        tasks.into_par_iter().try_for_each(
            |(b, r0, fill_s, idx_s, dat_s)| -> Result<(), &'static str> {
                let base_off = indptr[r0];
                for wb in &worker_buckets {
                    for &(rp_u32, cp, val) in &wb[b] {
                        let rp = rp_u32 as usize;
                        let r_loc = rp - r0;
                        let dst = fill_s[r_loc];
                        if check_overflow && dst >= indptr[rp + 1] {
                            return Err(
                                "fill_batch received more entries for row than count_batch prepared",
                            );
                        }
                        fill_s[r_loc] = dst + 1;
                        let off = dst - base_off;
                        idx_s[off] = cp;
                        dat_s[off] = val;
                    }
                }
                Ok(())
            },
        )?;

        w_start = w_end;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scatter_unsorted_segs(
    segs: &[ChunkSeg<'_>],
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    indptr: &[usize],
    fill_cursors: &mut [usize],
    indices: &mut CsrIndices,
    data: &mut CsrData,
    total_records: usize,
    check_overflow: bool,
) -> Result<(), &'static str> {
    match (indices, data) {
        (CsrIndices::I32(idx_s), CsrData::F32(dat_s)) => scatter_unsorted_typed(
            segs,
            row_lookup,
            col_lookup,
            indptr,
            fill_cursors,
            idx_s,
            dat_s,
            total_records,
            check_overflow,
        ),
        (CsrIndices::I32(idx_s), CsrData::F64(dat_s)) => scatter_unsorted_typed(
            segs,
            row_lookup,
            col_lookup,
            indptr,
            fill_cursors,
            idx_s,
            dat_s,
            total_records,
            check_overflow,
        ),
        (CsrIndices::I64(idx_s), CsrData::F32(dat_s)) => scatter_unsorted_typed(
            segs,
            row_lookup,
            col_lookup,
            indptr,
            fill_cursors,
            idx_s,
            dat_s,
            total_records,
            check_overflow,
        ),
        (CsrIndices::I64(idx_s), CsrData::F64(dat_s)) => scatter_unsorted_typed(
            segs,
            row_lookup,
            col_lookup,
            indptr,
            fill_cursors,
            idx_s,
            dat_s,
            total_records,
            check_overflow,
        ),
    }
}

#[pyfunction]
#[pyo3(signature = (row_chunks, col_chunks, val_chunks, row_ids, covariate_ids, is_binary, all_cols_known, as_float32 = false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_csr_from_chunks(
    py: Python<'_>,
    row_chunks: Vec<Bound<'_, PyAny>>,
    col_chunks: Vec<Bound<'_, PyAny>>,
    val_chunks: Vec<Bound<'_, PyAny>>,
    row_ids: PyReadonlyArray1<'_, i64>,
    covariate_ids: PyReadonlyArray1<'_, i64>,
    is_binary: PyReadonlyArray1<'_, bool>,
    all_cols_known: bool,
    as_float32: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    if row_chunks.len() != col_chunks.len() || row_chunks.len() != val_chunks.len() {
        return Err(PyValueError::new_err("chunk list lengths do not match"));
    }
    let mut row_holders = Vec::with_capacity(row_chunks.len());
    let mut col_holders = Vec::with_capacity(col_chunks.len());
    let mut val_holders = Vec::with_capacity(val_chunks.len());
    for i in 0..row_chunks.len() {
        row_holders.push(IntArray::extract(&row_chunks[i], "row_chunk")?);
        col_holders.push(IntArray::extract(&col_chunks[i], "col_chunk")?);
        val_holders.push(ValArray::extract(&val_chunks[i], "val_chunk")?);
    }
    let row_views: Vec<IntSlice<'_>> = row_holders.iter().map(IntArray::view).collect();
    let col_views: Vec<IntSlice<'_>> = col_holders.iter().map(IntArray::view).collect();
    let val_views: Vec<ValSlice<'_>> = val_holders.iter().map(ValArray::view).collect();

    let mut total_records = 0usize;
    for i in 0..row_views.len() {
        let n = row_views[i].len();
        if col_views[i].len() != n || val_views[i].len() != n {
            return Err(PyValueError::new_err("chunk element lengths do not match"));
        }
        total_records += n;
    }

    let row_ids_s = cow_slice(&row_ids);
    let col_ids_s = cow_slice(&covariate_ids);
    let is_binary_s = cow_slice(&is_binary);
    let n_rows = row_ids_s.len();
    let n_cols = col_ids_s.len();
    if is_binary_s.len() != n_cols {
        return Err(PyValueError::new_err("is_binary length does not match covariate_ids"));
    }
    if n_rows == 0 || n_cols == 0 || total_records == 0 {
        return Ok(finish_csr_empty(py, n_rows, n_cols, as_float32));
    }

    let mut use_i32 = n_cols <= i32::MAX as usize;
    let (final_indptr, final_indices, final_data, final_use_i32) = py.detach(|| {
        let row_lookup = FastLookup::from_ids(&row_ids_s);
        let col_lookup = FastLookup::from_ids(&col_ids_s);

        let seg_sz = adaptive_seg_size(total_records);
        let mut segs: Vec<ChunkSeg<'_>> = Vec::new();
        for i in 0..row_views.len() {
            let n = row_views[i].len();
            let mut off = 0usize;
            while off < n {
                let end = (off + seg_sz).min(n);
                segs.push(ChunkSeg {
                    rows: &row_views[i],
                    cols: &col_views[i],
                    vals: &val_views[i],
                    start: off,
                    end,
                });
                off = end;
            }
        }

        let n_segs = segs.len();
        let count_segs: Vec<CountSeg<'_>> = segs
            .iter()
            .map(|s| CountSeg {
                rows: s.rows,
                cols: if all_cols_known { None } else { Some(s.cols) },
                start: s.start,
                end: s.end,
            })
            .collect();
        let mut counts: Vec<AtomicUsize> = (0..n_rows).map(|_| AtomicUsize::new(0)).collect();
        let mut metas: Vec<SegMeta> = (0..n_segs)
            .map(|_| SegMeta {
                kept: 0,
                monotone: true,
                first_row: i32::MAX,
                last_row: -1,
            })
            .collect();

        count_segments_into(
            &count_segs,
            &mut metas,
            &row_lookup,
            &col_lookup,
            all_cols_known,
            &mut counts,
            total_records,
        );

        let mut global_mono = true;
        let mut prev_last = -1_i32;
        for m in &metas {
            if m.kept == 0 {
                continue;
            }
            if !m.monotone || m.first_row < prev_last {
                global_mono = false;
                break;
            }
            prev_last = m.last_row;
        }

        let mut indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, slot) in counts.iter_mut().enumerate() {
            acc += *slot.get_mut();
            indptr[r + 1] = acc;
        }
        let nnz = acc;
        use_i32 = nnz.max(n_cols) <= i32::MAX as usize;
        if nnz == 0 {
            return (
                indptr,
                CsrIndices::new(use_i32, 0),
                CsrData::new(as_float32, 0),
                use_i32,
            );
        }

        let mut indices = CsrIndices::new(use_i32, nnz);
        let mut data = CsrData::new(as_float32, nnz);

        if global_mono {
            if total_records >= PARALLEL_THRESHOLD && n_segs > 1 {
                scatter_mono_range(
                    &segs,
                    &metas,
                    &row_lookup,
                    &col_lookup,
                    &mut indices,
                    &mut data,
                    0,
                    nnz,
                );
            } else {
                let mut dst = 0usize;
                for seg in &segs {
                    for pos in seg.start..seg.end {
                        let rp = row_lookup.get(seg.rows.get_i64(pos));
                        if rp < 0 {
                            continue;
                        }
                        let cp = col_lookup.get(seg.cols.get_i64(pos));
                        if cp < 0 {
                            continue;
                        }
                        indices.set_i32(dst, cp);
                        data.set_from_val(dst, seg.vals, pos);
                        dst += 1;
                    }
                }
            }
        } else {
            let mut fill = indptr[..n_rows].to_vec();
            let _ = scatter_unsorted_segs(
                &segs,
                &row_lookup,
                &col_lookup,
                &indptr,
                &mut fill,
                &mut indices,
                &mut data,
                total_records,
                false,
            );
        }

        let (new_indptr, new_indices, new_data) =
            canonicalize_csr_buffers(indptr, indices, data, &is_binary_s, use_i32);
        (new_indptr, new_indices, new_data, use_i32)
    });

    Ok(finish_csr_output_typed(
        py,
        final_indptr,
        final_indices,
        final_data,
        final_use_i32,
    ))
}

#[allow(clippy::too_many_arguments)]
fn fill_dense_zeros_typed<
    I: Copy + Send + Sync,
    V: Copy + Send + Sync,
    F: Fn(&ValSlice<'_>, usize) -> V + Sync,
>(
    n_rows: usize,
    total_nnz: usize,
    new_indptr: &[usize],
    indptr_v: &IntSlice<'_>,
    indices_v: &IntSlice<'_>,
    data_v: &ValSlice<'_>,
    dense_s: &[i64],
    is_dense: &[bool],
    drop_s: &[bool],
    fill_val: V,
    cast_col: fn(i64) -> I,
    read_val: F,
    out_i: &mut [I],
    out_d: &mut [V],
) {
    let k = dense_s.len();
    let merge_row = |r: usize, slice_i: &mut [I], slice_d: &mut [V]| {
        let p0 = indptr_v.get_usize(r);
        let p1 = indptr_v.get_usize(r + 1);
        let mut p = p0;
        let mut d = 0usize;
        let mut dst = 0usize;
        while p < p1 && d < k {
            let sc = indices_v.get_i64(p);
            let dc = dense_s[d];
            if sc == dc {
                slice_i[dst] = cast_col(dc);
                slice_d[dst] = read_val(data_v, p);
                dst += 1;
                p += 1;
                d += 1;
            } else if sc < dc {
                let c_us = sc as usize;
                let v = data_v.get_f64(p);
                if !(is_dense[c_us] || (drop_s[c_us] && v == 0.0)) {
                    slice_i[dst] = cast_col(sc);
                    slice_d[dst] = read_val(data_v, p);
                    dst += 1;
                }
                p += 1;
            } else {
                slice_i[dst] = cast_col(dc);
                slice_d[dst] = fill_val;
                dst += 1;
                d += 1;
            }
        }
        while p < p1 {
            let sc = indices_v.get_i64(p);
            let c_us = sc as usize;
            let v = data_v.get_f64(p);
            if !(is_dense[c_us] || (drop_s[c_us] && v == 0.0)) {
                slice_i[dst] = cast_col(sc);
                slice_d[dst] = read_val(data_v, p);
                dst += 1;
            }
            p += 1;
        }
        while d < k {
            slice_i[dst] = cast_col(dense_s[d]);
            slice_d[dst] = fill_val;
            dst += 1;
            d += 1;
        }
    };

    if total_nnz >= PARALLEL_THRESHOLD {
        let block_rows = (n_rows / 128).max(64);
        let mut tasks = Vec::new();
        let mut rem_i = out_i;
        let mut rem_d = out_d;
        let mut r0 = 0usize;
        while r0 < n_rows {
            let r1 = (r0 + block_rows).min(n_rows);
            let len = new_indptr[r1] - new_indptr[r0];
            let (hi, ti) = rem_i.split_at_mut(len);
            let (hd, td) = rem_d.split_at_mut(len);
            rem_i = ti;
            rem_d = td;
            tasks.push((r0, r1, hi, hd));
            r0 = r1;
        }
        tasks.into_par_iter().for_each(|(r0, r1, si, sd)| {
            for r in r0..r1 {
                let off = new_indptr[r] - new_indptr[r0];
                let len = new_indptr[r + 1] - new_indptr[r];
                merge_row(r, &mut si[off..off + len], &mut sd[off..off + len]);
            }
        });
    } else {
        for r in 0..n_rows {
            let off = new_indptr[r];
            let len = new_indptr[r + 1] - off;
            merge_row(r, &mut out_i[off..off + len], &mut out_d[off..off + len]);
        }
    }
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, data, dense_cols, drop_zero, n_cols, fill_value = 0.0, as_float32 = false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_csr_dense_zeros(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    dense_cols: PyReadonlyArray1<'_, i64>,
    drop_zero: PyReadonlyArray1<'_, bool>,
    n_cols: usize,
    fill_value: f64,
    as_float32: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let dense_s = cow_slice(&dense_cols);
    let drop_s = cow_slice(&drop_zero);

    let n_rows = indptr_v.len().saturating_sub(1);
    if drop_s.len() != n_cols {
        return Err(PyValueError::new_err("drop_zero length does not match n_cols"));
    }

    enum OutData {
        F32(Vec<f32>),
        F64(Vec<f64>),
    }

    let (use_i32, new_indptr, out_i32, out_i64, out_data) = py.detach(|| {
        let mut is_dense = vec![false; n_cols];
        for &c in dense_s.iter() {
            is_dense[c as usize] = true;
        }
        let k = dense_s.len();

        let count_row = |r: usize| -> usize {
            let p0 = indptr_v.get_usize(r);
            let p1 = indptr_v.get_usize(r + 1);
            let mut kept = k;
            for pos in p0..p1 {
                let c = indices_v.get_usize(pos);
                if !(is_dense[c] || (drop_s[c] && data_v.get_f64(pos) == 0.0)) {
                    kept += 1;
                }
            }
            kept
        };

        let counts: Vec<usize> = if data_v.len() >= PARALLEL_THRESHOLD || n_rows * k >= PARALLEL_THRESHOLD {
            (0..n_rows).into_par_iter().map(count_row).collect()
        } else {
            (0..n_rows).map(count_row).collect()
        };

        let mut new_indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, &c) in counts.iter().enumerate() {
            acc += c;
            new_indptr[r + 1] = acc;
        }
        let total_nnz = acc;
        let use_i32 = total_nnz.max(n_cols) <= i32::MAX as usize;
        let mut out_i32 = if use_i32 { vec![0_i32; total_nnz] } else { Vec::new() };
        let mut out_i64 = if use_i32 { Vec::new() } else { vec![0_i64; total_nnz] };
        let out_data = if as_float32 {
            let mut buf_f32 = vec![0.0_f32; total_nnz];
            let get_f32 = |vs: &ValSlice<'_>, p: usize| vs.get_f32(p);
            if use_i32 {
                fill_dense_zeros_typed(
                    n_rows,
                    total_nnz,
                    &new_indptr,
                    &indptr_v,
                    &indices_v,
                    &data_v,
                    &dense_s,
                    &is_dense,
                    &drop_s,
                    fill_value as f32,
                    |c| c as i32,
                    get_f32,
                    &mut out_i32,
                    &mut buf_f32,
                );
            } else {
                fill_dense_zeros_typed(
                    n_rows,
                    total_nnz,
                    &new_indptr,
                    &indptr_v,
                    &indices_v,
                    &data_v,
                    &dense_s,
                    &is_dense,
                    &drop_s,
                    fill_value as f32,
                    |c| c,
                    get_f32,
                    &mut out_i64,
                    &mut buf_f32,
                );
            }
            OutData::F32(buf_f32)
        } else {
            let mut buf_f64 = vec![0.0_f64; total_nnz];
            let get_f64 = |vs: &ValSlice<'_>, p: usize| vs.get_f64(p);
            if use_i32 {
                fill_dense_zeros_typed(
                    n_rows,
                    total_nnz,
                    &new_indptr,
                    &indptr_v,
                    &indices_v,
                    &data_v,
                    &dense_s,
                    &is_dense,
                    &drop_s,
                    fill_value,
                    |c| c as i32,
                    get_f64,
                    &mut out_i32,
                    &mut buf_f64,
                );
            } else {
                fill_dense_zeros_typed(
                    n_rows,
                    total_nnz,
                    &new_indptr,
                    &indptr_v,
                    &indices_v,
                    &data_v,
                    &dense_s,
                    &is_dense,
                    &drop_s,
                    fill_value,
                    |c| c,
                    get_f64,
                    &mut out_i64,
                    &mut buf_f64,
                );
            }
            OutData::F64(buf_f64)
        };

        (use_i32, new_indptr, out_i32, out_i64, out_data)
    });

    let py_indptr = if use_i32 {
        let v: Vec<i32> = new_indptr.into_iter().map(|x| x as i32).collect();
        PyArray1::from_vec(py, v).into_any().unbind()
    } else {
        let v: Vec<i64> = new_indptr.into_iter().map(|x| x as i64).collect();
        PyArray1::from_vec(py, v).into_any().unbind()
    };
    let py_indices = if use_i32 {
        PyArray1::from_vec(py, out_i32).into_any().unbind()
    } else {
        PyArray1::from_vec(py, out_i64).into_any().unbind()
    };
    let py_data = match out_data {
        OutData::F32(v) => PyArray1::from_vec(py, v).into_any().unbind(),
        OutData::F64(v) => PyArray1::from_vec(py, v).into_any().unbind(),
    };
    Ok((py_indptr, py_indices, py_data))
}

/// Find the smallest row index `r` in `[lo, hi]` with `indptr[r] >= target`.
#[inline]
pub(crate) fn indptr_lower_bound(indptr: &IntSlice<'_>, lo: usize, hi: usize, target: usize) -> usize {
    let mut l = lo;
    let mut r = hi;
    while l < r {
        let mid = l + (r - l) / 2;
        if indptr.get_usize(mid) < target {
            l = mid + 1;
        } else {
            r = mid;
        }
    }
    l
}

/// Wave-bounded 64-bucket cache-blocked parallel CSR -> CSC scatter.
/// Preserves strictly ascending row order per column when `inv_ref.is_none()` (zero sort needed).
#[allow(clippy::too_many_arguments)]
fn scatter_csr_to_csc_typed<R: CsrIndex>(
    indptr_v: &IntSlice<'_>,
    indices_v: &IntSlice<'_>,
    data_v: &ValSlice<'_>,
    n_rows: usize,
    first_col: usize,
    last_col: usize,
    inv_ref: Option<&[i32]>,
    csc_indptr: &[usize],
    out_r: &mut [R],
    out_data: &mut [f64],
) {
    let width = last_col - first_col;
    let nnz = data_v.len();
    let chunk_nnz = out_data.len();
    if chunk_nnz == 0 || width == 0 || n_rows == 0 {
        return;
    }

    if nnz < PARALLEL_THRESHOLD || width <= 1 || n_rows <= 1 {
        let mut fill = csc_indptr[..width].to_vec();
        macro_rules! serial_scatter {
            ($ind:expr, $idx:expr, $dat:expr, $val_to_f64:expr) => {
                for r in 0..n_rows {
                    let dest_row = match inv_ref {
                        Some(inv) => R::from_i32(inv[r]),
                        None => R::from_usize(r),
                    };
                    let p0 = $ind[r] as usize;
                    let p1 = $ind[r + 1] as usize;
                    for pos in p0..p1 {
                        let c = $idx[pos] as usize;
                        if c >= first_col && c < last_col {
                            let local_c = c - first_col;
                            let dst = fill[local_c];
                            fill[local_c] = dst + 1;
                            out_r[dst] = dest_row;
                            out_data[dst] = $val_to_f64($dat[pos]);
                        }
                    }
                }
            };
        }
        match (indptr_v, indices_v, data_v) {
            (IntSlice::I32(ip), IntSlice::I32(ix), ValSlice::F32(dt)) => {
                serial_scatter!(ip, ix, dt, f64::from)
            }
            (IntSlice::I32(ip), IntSlice::I32(ix), ValSlice::F64(dt)) => {
                serial_scatter!(ip, ix, dt, |v| v)
            }
            (IntSlice::I64(ip), IntSlice::I32(ix), ValSlice::F32(dt)) => {
                serial_scatter!(ip, ix, dt, f64::from)
            }
            (IntSlice::I64(ip), IntSlice::I32(ix), ValSlice::F64(dt)) => {
                serial_scatter!(ip, ix, dt, |v| v)
            }
            (IntSlice::I32(ip), IntSlice::I64(ix), ValSlice::F32(dt)) => {
                serial_scatter!(ip, ix, dt, f64::from)
            }
            (IntSlice::I32(ip), IntSlice::I64(ix), ValSlice::F64(dt)) => {
                serial_scatter!(ip, ix, dt, |v| v)
            }
            (IntSlice::I64(ip), IntSlice::I64(ix), ValSlice::F32(dt)) => {
                serial_scatter!(ip, ix, dt, f64::from)
            }
            (IntSlice::I64(ip), IntSlice::I64(ix), ValSlice::F64(dt)) => {
                serial_scatter!(ip, ix, dt, |v| v)
            }
        }
        return;
    }

    const WAVE_NNZ: usize = 4_000_000;
    let target = 64usize.min(width);
    let cols_per_bucket = width.div_ceil(target).next_power_of_two();
    let shift = cols_per_bucket.trailing_zeros();
    let n_buckets = ((width - 1) >> shift) + 1;
    let max_workers = crate::simd::mem_bound_workers(32);

    let mut fill_cursors = csc_indptr[..width].to_vec();
    let mut w_row_start = 0usize;
    while w_row_start < n_rows {
        let base_nnz = indptr_v.get_usize(w_row_start);
        if base_nnz == nnz {
            break;
        }
        let limit_nnz = base_nnz.saturating_add(WAVE_NNZ).min(nnz);
        let mut w_row_end = indptr_lower_bound(indptr_v, w_row_start + 1, n_rows, limit_nnz);
        if w_row_end > w_row_start + 1 && indptr_v.get_usize(w_row_end) > limit_nnz {
            w_row_end -= 1;
        }
        let wave_nnz = indptr_v.get_usize(w_row_end) - base_nnz;
        if wave_nnz == 0 {
            w_row_start = w_row_end;
            continue;
        }

        let n_workers = max_workers.min(w_row_end - w_row_start).max(1);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_workers);
        let mut r_cur = w_row_start;
        for w in 0..n_workers {
            let r_next = if w + 1 == n_workers {
                w_row_end
            } else {
                let target_nnz = base_nnz + (wave_nnz * (w + 1)) / n_workers;
                indptr_lower_bound(indptr_v, r_cur, w_row_end, target_nnz)
            };
            if r_next > r_cur {
                ranges.push((r_cur, r_next));
                r_cur = r_next;
            }
        }
        let actual_workers = ranges.len().max(1);
        let est_wave_kept = ((wave_nnz as u128 * chunk_nnz as u128) / (nnz.max(1) as u128)) as usize;
        let mean = est_wave_kept / (actual_workers * n_buckets);
        let est_per_bucket = mean + mean / 6 + 32;

        // Stage 1: Parallel row-block scan into 64 L1-DTLB-friendly sequential column buckets.
        type WorkerCols<RR> = Vec<Vec<(u32, RR, f64)>>;
        let worker_buckets: Vec<WorkerCols<R>> = ranges
            .into_par_iter()
            .map(|(r0, r1)| {
                let mut buckets: WorkerCols<R> = (0..n_buckets)
                    .map(|_| Vec::with_capacity(est_per_bucket))
                    .collect();
                macro_rules! part_rows {
                    ($ind:expr, $idx:expr, $dat:expr, $val_to_f64:expr) => {
                        for r in r0..r1 {
                            let dest_row = match inv_ref {
                                Some(inv) => R::from_i32(inv[r]),
                                None => R::from_usize(r),
                            };
                            let p0 = $ind[r] as usize;
                            let p1 = $ind[r + 1] as usize;
                            for pos in p0..p1 {
                                let c = $idx[pos] as usize;
                                if c >= first_col && c < last_col {
                                    let local_c = c - first_col;
                                    let b = local_c >> shift;
                                    buckets[b].push((local_c as u32, dest_row, $val_to_f64($dat[pos])));
                                }
                            }
                        }
                    };
                }
                match (indptr_v, indices_v, data_v) {
                    (IntSlice::I32(ip), IntSlice::I32(ix), ValSlice::F32(dt)) => {
                        part_rows!(ip, ix, dt, f64::from)
                    }
                    (IntSlice::I32(ip), IntSlice::I32(ix), ValSlice::F64(dt)) => {
                        part_rows!(ip, ix, dt, |v| v)
                    }
                    (IntSlice::I64(ip), IntSlice::I32(ix), ValSlice::F32(dt)) => {
                        part_rows!(ip, ix, dt, f64::from)
                    }
                    (IntSlice::I64(ip), IntSlice::I32(ix), ValSlice::F64(dt)) => {
                        part_rows!(ip, ix, dt, |v| v)
                    }
                    (IntSlice::I32(ip), IntSlice::I64(ix), ValSlice::F32(dt)) => {
                        part_rows!(ip, ix, dt, f64::from)
                    }
                    (IntSlice::I32(ip), IntSlice::I64(ix), ValSlice::F64(dt)) => {
                        part_rows!(ip, ix, dt, |v| v)
                    }
                    (IntSlice::I64(ip), IntSlice::I64(ix), ValSlice::F32(dt)) => {
                        part_rows!(ip, ix, dt, f64::from)
                    }
                    (IntSlice::I64(ip), IntSlice::I64(ix), ValSlice::F64(dt)) => {
                        part_rows!(ip, ix, dt, |v| v)
                    }
                }
                buckets
            })
            .collect();

        // Stage 2: Parallel L2-resident scatter into disjoint column-bucket slices.
        // Iterating `worker_buckets` in ascending worker order preserves ascending row order.
        type ColBucketTask<'a, RR> = (usize, usize, &'a mut [usize], &'a mut [RR], &'a mut [f64]);
        let mut tasks: Vec<ColBucketTask<'_, R>> = Vec::with_capacity(n_buckets);
        let mut rem_f: &mut [usize] = &mut fill_cursors;
        let mut rem_r: &mut [R] = out_r;
        let mut rem_d: &mut [f64] = out_data;
        for b in 0..n_buckets {
            let c0 = b << shift;
            let c1 = ((b + 1) << shift).min(width);
            let span = csc_indptr[c1] - csc_indptr[c0];
            let (hf, tf) = rem_f.split_at_mut(c1 - c0);
            let (hr, tr) = rem_r.split_at_mut(span);
            let (hd, td) = rem_d.split_at_mut(span);
            rem_f = tf;
            rem_r = tr;
            rem_d = td;
            tasks.push((b, c0, hf, hr, hd));
        }

        tasks.into_par_iter().for_each(|(b, c0, fill_s, r_s, d_s)| {
            let base_off = csc_indptr[c0];
            for wb in &worker_buckets {
                for &(lc_u32, dest_row, val) in &wb[b] {
                    let c_loc = (lc_u32 as usize) - c0;
                    let dst = fill_s[c_loc];
                    fill_s[c_loc] = dst + 1;
                    let off = dst - base_off;
                    r_s[off] = dest_row;
                    d_s[off] = val;
                }
            }
        });

        w_row_start = w_row_end;
    }
}

/// Zero-malloc parallel per-column row sort (used only when Cox `inv_order` permutes rows).
fn sort_csc_columns_typed<R: CsrIndex>(
    csc_indptr: &[usize],
    out_r: &mut [R],
    out_data: &mut [f64],
) {
    let width = csc_indptr.len().saturating_sub(1);
    let total_nnz = out_data.len();
    if width == 0 || total_nnz <= 1 {
        return;
    }
    let block_cols = (width / 128).max(32);
    let mut tasks: Vec<(usize, usize, &mut [R], &mut [f64])> = Vec::new();
    let mut rem_r = out_r;
    let mut rem_d = out_data;
    let mut c0 = 0usize;
    while c0 < width {
        let c1 = (c0 + block_cols).min(width);
        let span = csc_indptr[c1] - csc_indptr[c0];
        let (hr, tr) = rem_r.split_at_mut(span);
        let (hd, td) = rem_d.split_at_mut(span);
        rem_r = tr;
        rem_d = td;
        tasks.push((c0, c1, hr, hd));
        c0 = c1;
    }

    let sort_block = |scratch: &mut Vec<(R, f64)>,
                      (c0, c1, blk_r, blk_d): (usize, usize, &mut [R], &mut [f64])| {
        let base = csc_indptr[c0];
        for c in c0..c1 {
            let l0 = csc_indptr[c] - base;
            let l1 = csc_indptr[c + 1] - base;
            let m = l1 - l0;
            if m <= 1 {
                continue;
            }
            let rows = &mut blk_r[l0..l1];
            let vals = &mut blk_d[l0..l1];
            let mut sorted = true;
            for i in 1..m {
                if rows[i] < rows[i - 1] {
                    sorted = false;
                    break;
                }
            }
            if sorted {
                continue;
            }
            if m <= 24 {
                for i in 1..m {
                    let kr = rows[i];
                    let kv = vals[i];
                    let mut j = i;
                    while j > 0 && rows[j - 1] > kr {
                        rows[j] = rows[j - 1];
                        vals[j] = vals[j - 1];
                        j -= 1;
                    }
                    rows[j] = kr;
                    vals[j] = kv;
                }
            } else {
                scratch.clear();
                scratch.extend(rows.iter().copied().zip(vals.iter().copied()));
                scratch.sort_unstable_by_key(|&(r, _)| r);
                for (i, &(r, v)) in scratch.iter().enumerate() {
                    rows[i] = r;
                    vals[i] = v;
                }
            }
        }
    };

    if total_nnz >= PARALLEL_THRESHOLD && tasks.len() > 1 {
        tasks
            .into_par_iter()
            .for_each_init(|| Vec::with_capacity(256), sort_block);
    } else {
        let mut scratch = Vec::with_capacity(256);
        for task in tasks {
            sort_block(&mut scratch, task);
        }
    }
}

#[pyfunction]
pub(crate) fn csr_to_csc_chunk(
    py: Python<'_>,
    indptr: Bound<'_, PyAny>,
    indices: Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    first_col: usize,
    last_col: usize,
    inv_order: Option<PyReadonlyArray1<'_, i32>>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let indptr_h = IntArray::extract(&indptr, "indptr")?;
    let indices_h = IntArray::extract(&indices, "indices")?;
    let data_h = ValArray::extract(data, "data")?;
    let indptr_v = indptr_h.view();
    let indices_v = indices_h.view();
    let data_v = data_h.view();
    let inv_cow = inv_order.as_ref().map(cow_slice);
    let inv_ref = inv_cow.as_deref();

    let n_rows = indptr_v.len().saturating_sub(1);
    let width = last_col.saturating_sub(first_col);
    if let Some(inv) = inv_ref {
        if inv.len() != n_rows {
            return Err(PyValueError::new_err(
                "inv_order length does not match n_rows",
            ));
        }
    }
    if width == 0 || n_rows == 0 || data_v.is_empty() {
        return Ok((
            PyArray1::from_vec(py, vec![0_i32; width + 1])
                .into_any()
                .unbind(),
            PyArray1::from_vec(py, Vec::<i32>::new())
                .into_any()
                .unbind(),
            PyArray1::from_vec(py, Vec::<f64>::new())
                .into_any()
                .unbind(),
        ));
    }

    let nnz = data_v.len();
    let (use_i32, csc_indptr, out_r32, out_r64, out_data) = py.detach(|| {
        // Pass 1: Lock-free parallel column counting with 4-byte u32 histograms (32 MB budget)
        // or AtomicUsize fallback for >524k-column bands.
        let mut counts: Vec<AtomicUsize> = (0..width).map(|_| AtomicUsize::new(0)).collect();
        if nnz >= PARALLEL_THRESHOLD && width > 1 {
            let max_hist_workers = local_hist_workers(width).min(crate::simd::mem_bound_workers(32));
            let use_local = max_hist_workers >= 2
                && nnz <= u32::MAX as usize
                && (width <= 65_536 || nnz >= width * 2);
            if use_local {
                let step = nnz.div_ceil(max_hist_workers);
                let chunks: Vec<(usize, usize)> = (0..nnz)
                    .step_by(step)
                    .map(|s| (s, (s + step).min(nnz)))
                    .collect();
                let partials: Vec<Vec<u32>> = chunks
                    .into_par_iter()
                    .map(|(start, end)| {
                        let mut local = vec![0u32; width];
                        match &indices_v {
                            IntSlice::I32(ix) => {
                                for &raw in &ix[start..end] {
                                    let c = raw as usize;
                                    if c >= first_col && c < last_col {
                                        local[c - first_col] += 1;
                                    }
                                }
                            }
                            IntSlice::I64(ix) => {
                                for &raw in &ix[start..end] {
                                    let c = raw as usize;
                                    if c >= first_col && c < last_col {
                                        local[c - first_col] += 1;
                                    }
                                }
                            }
                        }
                        local
                    })
                    .collect();
                reduce_u32_histograms_into(&partials, &mut counts);
            } else {
                let n_workers = crate::simd::mem_bound_workers(32);
                let step = nnz.div_ceil(n_workers).max(32_768);
                let chunks: Vec<(usize, usize)> = (0..nnz)
                    .step_by(step)
                    .map(|s| (s, (s + step).min(nnz)))
                    .collect();
                let counts_ref: &[AtomicUsize] = &counts;
                chunks.into_par_iter().for_each(|(start, end)| match &indices_v {
                    IntSlice::I32(ix) => {
                        for &raw in &ix[start..end] {
                            let c = raw as usize;
                            if c >= first_col && c < last_col {
                                counts_ref[c - first_col].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    IntSlice::I64(ix) => {
                        for &raw in &ix[start..end] {
                            let c = raw as usize;
                            if c >= first_col && c < last_col {
                                counts_ref[c - first_col].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        } else {
            match &indices_v {
                IntSlice::I32(ix) => {
                    for &raw in ix.iter() {
                        let c = raw as usize;
                        if c >= first_col && c < last_col {
                            *counts[c - first_col].get_mut() += 1;
                        }
                    }
                }
                IntSlice::I64(ix) => {
                    for &raw in ix.iter() {
                        let c = raw as usize;
                        if c >= first_col && c < last_col {
                            *counts[c - first_col].get_mut() += 1;
                        }
                    }
                }
            }
        }

        let mut csc_indptr = vec![0usize; width + 1];
        let mut acc = 0usize;
        for (j, slot) in counts.iter_mut().enumerate() {
            acc += *slot.get_mut();
            csc_indptr[j + 1] = acc;
        }
        drop(counts);
        let chunk_nnz = acc;
        let use_i32 = chunk_nnz.max(n_rows).max(width) <= i32::MAX as usize;
        if chunk_nnz == 0 {
            return (use_i32, csc_indptr, Vec::new(), Vec::new(), Vec::new());
        }

        let mut out_data = vec![0.0_f64; chunk_nnz];
        let mut out_r32 = if use_i32 {
            vec![0_i32; chunk_nnz]
        } else {
            Vec::new()
        };
        let mut out_r64 = if use_i32 {
            Vec::new()
        } else {
            vec![0_i64; chunk_nnz]
        };

        // Pass 2: Wave-bounded 64-bucket cache-blocked parallel transpose.
        if use_i32 {
            scatter_csr_to_csc_typed(
                &indptr_v,
                &indices_v,
                &data_v,
                n_rows,
                first_col,
                last_col,
                inv_ref,
                &csc_indptr,
                &mut out_r32,
                &mut out_data,
            );
            if inv_ref.is_some() {
                sort_csc_columns_typed(&csc_indptr, &mut out_r32, &mut out_data);
            }
        } else {
            scatter_csr_to_csc_typed(
                &indptr_v,
                &indices_v,
                &data_v,
                n_rows,
                first_col,
                last_col,
                inv_ref,
                &csc_indptr,
                &mut out_r64,
                &mut out_data,
            );
            if inv_ref.is_some() {
                sort_csc_columns_typed(&csc_indptr, &mut out_r64, &mut out_data);
            }
        }

        (use_i32, csc_indptr, out_r32, out_r64, out_data)
    });

    let py_indptr = if use_i32 {
        let v: Vec<i32> = csc_indptr.into_iter().map(|x| x as i32).collect();
        PyArray1::from_vec(py, v).into_any().unbind()
    } else {
        let v: Vec<i64> = csc_indptr.into_iter().map(|x| x as i64).collect();
        PyArray1::from_vec(py, v).into_any().unbind()
    };
    let py_indices = if use_i32 {
        PyArray1::from_vec(py, out_r32).into_any().unbind()
    } else {
        PyArray1::from_vec(py, out_r64).into_any().unbind()
    };
    let py_data = PyArray1::from_vec(py, out_data).into_any().unbind();
    Ok((py_indptr, py_indices, py_data))
}

#[pyfunction]
pub(crate) fn present_counts_csr<'py>(
    py: Python<'py>,
    indices: Bound<'_, PyAny>,
    data: Bound<'_, PyAny>,
    unknown: Option<PyReadonlyArray1<'_, bool>>,
    n_cols: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let indices_h = IntArray::extract(&indices, "indices")?;
    let indices_v = indices_h.view();
    let data_h = ValArray::extract(&data, "data")?;
    let data_v = data_h.view();
    let unknown_cow = unknown.as_ref().map(cow_slice);
    let unknown_ref = unknown_cow.as_deref();
    let nnz = data_v.len();
    if indices_v.len() != nnz {
        return Err(PyValueError::new_err("indices and data lengths differ"));
    }
    if let Some(u) = unknown_ref {
        if u.len() != n_cols {
            return Err(PyValueError::new_err("unknown length does not match n_cols"));
        }
    }

    let counts = py.detach(|| {
        let count_range = |start: usize, end: usize| -> Vec<i64> {
            let mut local = vec![0_i64; n_cols];
            if let Some(unk) = unknown_ref {
                for pos in start..end {
                    let col = indices_v.get_usize(pos);
                    if unk[col] || data_v.get_f64(pos) != 0.0 {
                        local[col] += 1;
                    }
                }
            } else {
                for pos in start..end {
                    if data_v.get_f64(pos) != 0.0 {
                        local[indices_v.get_usize(pos)] += 1;
                    }
                }
            }
            local
        };

        if nnz >= 200_000 && n_cols > 0 && n_cols <= 2_000_000 {
            let max_by_mem = (64_000_000 / (n_cols * std::mem::size_of::<i64>())).max(1);
            let n_threads = crate::simd::mem_bound_workers(32).min(max_by_mem);
            let step = (nnz.div_ceil(n_threads)).max(32_768);
            let ranges: Vec<(usize, usize)> = (0..nnz)
                .step_by(step)
                .map(|start| (start, (start + step).min(nnz)))
                .collect();
            let parts: Vec<Vec<i64>> = ranges
                .into_par_iter()
                .map(|(s, e)| count_range(s, e))
                .collect();
            let mut merged = vec![0_i64; n_cols];
            for p in parts {
                for j in 0..n_cols {
                    merged[j] += p[j];
                }
            }
            merged
        } else {
            count_range(0, nnz)
        }
    });
    Ok(PyArray1::from_vec(py, counts))
}

type RemapOut<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    Option<Bound<'py, PyArray1<i32>>>,
);

struct RemapSeg<'a> {
    rows: &'a IntSlice<'a>,
    covs: &'a IntSlice<'a>,
    vals: &'a ValSlice<'a>,
    days: Option<&'a IntSlice<'a>>,
    start: usize,
    end: usize,
}

#[pyfunction]
pub(crate) fn remap_covariates_chunks<'py>(
    py: Python<'py>,
    row_chunks: Vec<Bound<'_, PyAny>>,
    cov_chunks: Vec<Bound<'_, PyAny>>,
    val_chunks: Vec<Bound<'_, PyAny>>,
    day_chunks: Option<Vec<Bound<'_, PyAny>>>,
    cohort_row_ids: PyReadonlyArray1<'_, i64>,
) -> PyResult<RemapOut<'py>> {
    if row_chunks.len() != cov_chunks.len() || row_chunks.len() != val_chunks.len() {
        return Err(PyValueError::new_err("chunk list lengths do not match"));
    }
    if let Some(ref dc) = day_chunks {
        if dc.len() != row_chunks.len() {
            return Err(PyValueError::new_err("day_chunks length does not match row_chunks"));
        }
    }

    let mut row_holders = Vec::with_capacity(row_chunks.len());
    let mut cov_holders = Vec::with_capacity(cov_chunks.len());
    let mut val_holders = Vec::with_capacity(val_chunks.len());
    for i in 0..row_chunks.len() {
        row_holders.push(IntArray::extract(&row_chunks[i], "row_chunk")?);
        cov_holders.push(IntArray::extract(&cov_chunks[i], "cov_chunk")?);
        val_holders.push(ValArray::extract(&val_chunks[i], "val_chunk")?);
    }
    let day_holders: Option<Vec<IntArray<'_>>> = day_chunks
        .as_ref()
        .map(|dc| {
            dc.iter()
                .map(|c| IntArray::extract(c, "day_chunk"))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;

    let row_views: Vec<IntSlice<'_>> = row_holders.iter().map(IntArray::view).collect();
    let cov_views: Vec<IntSlice<'_>> = cov_holders.iter().map(IntArray::view).collect();
    let val_views: Vec<ValSlice<'_>> = val_holders.iter().map(ValArray::view).collect();
    let day_views: Option<Vec<IntSlice<'_>>> = day_holders
        .as_ref()
        .map(|dh| dh.iter().map(IntArray::view).collect());

    let mut total_records = 0usize;
    for i in 0..row_views.len() {
        let n = row_views[i].len();
        if cov_views[i].len() != n || val_views[i].len() != n {
            return Err(PyValueError::new_err("chunk element lengths do not match"));
        }
        if let Some(ref dv) = day_views {
            if dv[i].len() != n {
                return Err(PyValueError::new_err("day_chunk element length does not match"));
            }
        }
        total_records += n;
    }

    let cohort_s = cow_slice(&cohort_row_ids);
    let has_days = day_views.is_some();
    if total_records == 0 || cohort_s.is_empty() {
        return Ok((
            PyArray1::from_vec(py, Vec::<i32>::new()),
            PyArray1::from_vec(py, Vec::<i64>::new()),
            PyArray1::from_vec(py, Vec::<f32>::new()),
            has_days.then(|| PyArray1::from_vec(py, Vec::<i32>::new())),
        ));
    }

    let (out_rows, out_covs, out_vals, out_days) = py.detach(|| {
        let lookup = FastLookup::from_ids(&cohort_s);
        let mut segs: Vec<RemapSeg<'_>> = Vec::new();
        for i in 0..row_views.len() {
            let n = row_views[i].len();
            let day_ref = day_views.as_ref().map(|dv| &dv[i]);
            let mut off = 0usize;
            while off < n {
                let end = (off + SEG_SIZE).min(n);
                segs.push(RemapSeg {
                    rows: &row_views[i],
                    covs: &cov_views[i],
                    vals: &val_views[i],
                    days: day_ref,
                    start: off,
                    end,
                });
                off = end;
            }
        }

        let seg_counts: Vec<usize> = if total_records >= PARALLEL_THRESHOLD && segs.len() > 1 {
            segs.par_iter()
                .map(|seg| {
                    let mut c = 0usize;
                    for pos in seg.start..seg.end {
                        if lookup.get(seg.rows.get_i64(pos)) >= 0 {
                            c += 1;
                        }
                    }
                    c
                })
                .collect()
        } else {
            segs.iter()
                .map(|seg| {
                    let mut c = 0usize;
                    for pos in seg.start..seg.end {
                        if lookup.get(seg.rows.get_i64(pos)) >= 0 {
                            c += 1;
                        }
                    }
                    c
                })
                .collect()
        };

        let mut total_kept = 0usize;
        for &c in &seg_counts {
            total_kept += c;
        }
        let mut out_rows = vec![0_i32; total_kept];
        let mut out_covs = vec![0_i64; total_kept];
        let mut out_vals = vec![0.0_f32; total_kept];
        let mut out_days = has_days.then(|| vec![0_i32; total_kept]);

        let fill_seg = |seg: &RemapSeg<'_>,
                        sr: &mut [i32],
                        sc: &mut [i64],
                        sv: &mut [f32],
                        mut sd: Option<&mut [i32]>| {
            let mut dst = 0usize;
            for pos in seg.start..seg.end {
                let rp = lookup.get(seg.rows.get_i64(pos));
                if rp >= 0 {
                    sr[dst] = rp;
                    sc[dst] = seg.covs.get_i64(pos);
                    sv[dst] = seg.vals.get_f32(pos);
                    if let (Some(d_dst), Some(d_src)) = (sd.as_deref_mut(), seg.days) {
                        d_dst[dst] = d_src.get_i64(pos) as i32;
                    }
                    dst += 1;
                }
            }
        };

        if total_records >= PARALLEL_THRESHOLD && segs.len() > 1 {
            let mut tasks = Vec::with_capacity(segs.len());
            let mut rem_r = out_rows.as_mut_slice();
            let mut rem_c = out_covs.as_mut_slice();
            let mut rem_v = out_vals.as_mut_slice();
            let mut rem_d = out_days.as_deref_mut();
            for (seg, &cnt) in segs.iter().zip(seg_counts.iter()) {
                let (hr, tr) = rem_r.split_at_mut(cnt);
                let (hc, tc) = rem_c.split_at_mut(cnt);
                let (hv, tv) = rem_v.split_at_mut(cnt);
                rem_r = tr;
                rem_c = tc;
                rem_v = tv;
                let hd = match rem_d.take() {
                    Some(d_slice) => {
                        let (hd, td) = d_slice.split_at_mut(cnt);
                        rem_d = Some(td);
                        Some(hd)
                    }
                    None => None,
                };
                tasks.push((seg, hr, hc, hv, hd));
            }
            tasks
                .into_par_iter()
                .for_each(|(seg, sr, sc, sv, sd)| fill_seg(seg, sr, sc, sv, sd));
        } else {
            let mut off = 0usize;
            for (seg, &cnt) in segs.iter().zip(seg_counts.iter()) {
                let sd = out_days.as_deref_mut().map(|d| &mut d[off..off + cnt]);
                fill_seg(
                    seg,
                    &mut out_rows[off..off + cnt],
                    &mut out_covs[off..off + cnt],
                    &mut out_vals[off..off + cnt],
                    sd,
                );
                off += cnt;
            }
        }

        (out_rows, out_covs, out_vals, out_days)
    });

    Ok((
        PyArray1::from_vec(py, out_rows),
        PyArray1::from_vec(py, out_covs),
        PyArray1::from_vec(py, out_vals),
        out_days.map(|d| PyArray1::from_vec(py, d)),
    ))
}

#[pyfunction]
pub(crate) fn unique_int64_chunks<'py>(
    py: Python<'py>,
    chunks: Vec<Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut holders = Vec::with_capacity(chunks.len());
    for c in &chunks {
        holders.push(IntArray::extract(c, "chunk")?);
    }
    let views: Vec<IntSlice<'_>> = holders.iter().map(IntArray::view).collect();
    let total: usize = views.iter().map(IntSlice::len).sum();
    if total == 0 {
        return Ok(PyArray1::from_vec(py, Vec::<i64>::new()));
    }

    let unique = py.detach(|| {
        let mut segs: Vec<(&IntSlice<'_>, usize, usize)> = Vec::new();
        for v in &views {
            let n = v.len();
            let mut off = 0usize;
            while off < n {
                let end = (off + SEG_SIZE).min(n);
                segs.push((v, off, end));
                off = end;
            }
        }
        let mut merged: Vec<i64> = if total >= PARALLEL_THRESHOLD && segs.len() > 1 {
            let parts: Vec<Vec<i64>> = segs
                .into_par_iter()
                .map(|(v, s, e)| {
                    let mut set = FxHashSet::default();
                    for pos in s..e {
                        set.insert(v.get_i64(pos));
                    }
                    set.into_iter().collect()
                })
                .collect();
            let mut set = FxHashSet::default();
            for p in parts {
                for val in p {
                    set.insert(val);
                }
            }
            set.into_iter().collect()
        } else {
            let mut set = FxHashSet::default();
            for (v, s, e) in segs {
                for pos in s..e {
                    set.insert(v.get_i64(pos));
                }
            }
            set.into_iter().collect()
        };
        merged.sort_unstable();
        merged
    });
    Ok(PyArray1::from_vec(py, unique))
}

#[pyfunction]
pub(crate) fn map_int64_chunks_to_ids<'py>(
    py: Python<'py>,
    chunks: Vec<Bound<'_, PyAny>>,
    keys: PyReadonlyArray1<'_, i64>,
    ids: PyReadonlyArray1<'_, i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut holders = Vec::with_capacity(chunks.len());
    for c in &chunks {
        holders.push(IntArray::extract(c, "chunk")?);
    }
    let views: Vec<IntSlice<'_>> = holders.iter().map(IntArray::view).collect();
    let keys_s = cow_slice(&keys);
    let ids_s = cow_slice(&ids);
    if keys_s.len() != ids_s.len() {
        return Err(PyValueError::new_err("keys and ids lengths differ"));
    }
    let total: usize = views.iter().map(IntSlice::len).sum();
    if total == 0 {
        return Ok(PyArray1::from_vec(py, Vec::<i64>::new()));
    }

    let out = py
        .detach(|| -> Result<Vec<i64>, &'static str> {
            let mut map = FxHashMap::with_capacity_and_hasher(keys_s.len(), Default::default());
            for (&k, &cid) in keys_s.iter().zip(ids_s.iter()) {
                map.insert(k, cid);
            }
            let mut segs: Vec<(&IntSlice<'_>, usize, usize)> = Vec::new();
            for v in &views {
                let n = v.len();
                let mut off = 0usize;
                while off < n {
                    let end = (off + SEG_SIZE).min(n);
                    segs.push((v, off, end));
                    off = end;
                }
            }
            let mut out = vec![0_i64; total];
            if total >= PARALLEL_THRESHOLD && segs.len() > 1 {
                let mut tasks = Vec::with_capacity(segs.len());
                let mut rem = out.as_mut_slice();
                for (v, s, e) in segs {
                    let (h, t) = rem.split_at_mut(e - s);
                    rem = t;
                    tasks.push((v, s, e, h));
                }
                tasks
                    .into_par_iter()
                    .try_for_each(|(v, s, e, dst)| -> Result<(), &'static str> {
                        for (i, pos) in (s..e).enumerate() {
                            dst[i] = map
                                .get(&v.get_i64(pos))
                                .copied()
                                .ok_or("covariate key not found in mapping")?;
                        }
                        Ok(())
                    })?;
            } else {
                let mut dst_pos = 0usize;
                for (v, s, e) in segs {
                    for pos in s..e {
                        out[dst_pos] = map
                            .get(&v.get_i64(pos))
                            .copied()
                            .ok_or("covariate key not found in mapping")?;
                        dst_pos += 1;
                    }
                }
            }
            Ok(out)
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

type FilterFlagOut<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

struct FlagSeg<'a> {
    rows: &'a IntSlice<'a>,
    keys: &'a IntSlice<'a>,
    flags: &'a FlagSlice<'a>,
    start: usize,
    end: usize,
}

#[pyfunction]
pub(crate) fn filter_row_key_by_flag<'py>(
    py: Python<'py>,
    row_chunks: Vec<Bound<'_, PyAny>>,
    key_chunks: Vec<Bound<'_, PyAny>>,
    flag_chunks: Vec<Bound<'_, PyAny>>,
) -> PyResult<FilterFlagOut<'py>> {
    if row_chunks.len() != key_chunks.len() || row_chunks.len() != flag_chunks.len() {
        return Err(PyValueError::new_err("chunk list lengths do not match"));
    }
    let mut row_holders = Vec::with_capacity(row_chunks.len());
    let mut key_holders = Vec::with_capacity(key_chunks.len());
    let mut flag_holders = Vec::with_capacity(flag_chunks.len());
    for i in 0..row_chunks.len() {
        row_holders.push(IntArray::extract(&row_chunks[i], "row_chunk")?);
        key_holders.push(IntArray::extract(&key_chunks[i], "key_chunk")?);
        flag_holders.push(FlagArray::extract(&flag_chunks[i], "flag_chunk")?);
    }
    let row_views: Vec<IntSlice<'_>> = row_holders.iter().map(IntArray::view).collect();
    let key_views: Vec<IntSlice<'_>> = key_holders.iter().map(IntArray::view).collect();
    let flag_views: Vec<FlagSlice<'_>> = flag_holders.iter().map(FlagArray::view).collect();

    let mut total = 0usize;
    for i in 0..row_views.len() {
        let n = row_views[i].len();
        if key_views[i].len() != n || flag_views[i].len() != n {
            return Err(PyValueError::new_err("chunk element lengths do not match"));
        }
        total += n;
    }
    if total == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::<i32>::new()),
            PyArray1::from_vec(py, Vec::<i64>::new()),
            PyArray1::from_vec(py, Vec::<i64>::new()),
        ));
    }

    let (out_rows, out_keys, unique_keys, oob) = py.detach(|| {
        let mut segs: Vec<FlagSeg<'_>> = Vec::new();
        for i in 0..row_views.len() {
            let n = row_views[i].len();
            let mut off = 0usize;
            while off < n {
                let end = (off + SEG_SIZE).min(n);
                segs.push(FlagSeg {
                    rows: &row_views[i],
                    keys: &key_views[i],
                    flags: &flag_views[i],
                    start: off,
                    end,
                });
                off = end;
            }
        }

        let scan_seg = |seg: &FlagSeg<'_>| -> (usize, Vec<i64>, bool) {
            let mut count = 0usize;
            let mut oob = false;
            let mut set = FxHashSet::default();
            for pos in seg.start..seg.end {
                if seg.flags.is_nonzero(pos) {
                    let r = seg.rows.get_i64(pos);
                    if r < i32::MIN as i64 || r > i32::MAX as i64 {
                        oob = true;
                    }
                    count += 1;
                    set.insert(seg.keys.get_i64(pos));
                }
            }
            (count, set.into_iter().collect(), oob)
        };

        let parallel = total >= PARALLEL_THRESHOLD && segs.len() > 1;
        let seg_stats: Vec<(usize, Vec<i64>, bool)> = if parallel {
            segs.par_iter().map(scan_seg).collect()
        } else {
            segs.iter().map(scan_seg).collect()
        };

        let mut total_kept = 0usize;
        let mut any_oob = false;
        let mut global_keys = FxHashSet::default();
        for (cnt, keys, seg_oob) in &seg_stats {
            total_kept += *cnt;
            any_oob |= *seg_oob;
            for &k in keys {
                global_keys.insert(k);
            }
        }
        if any_oob {
            return (Vec::new(), Vec::new(), Vec::new(), true);
        }
        let mut unique_keys: Vec<i64> = global_keys.into_iter().collect();
        unique_keys.sort_unstable();

        if total_kept == 0 {
            return (Vec::new(), Vec::new(), unique_keys, false);
        }

        let mut out_rows = vec![0_i32; total_kept];
        let mut out_keys = vec![0_i64; total_kept];
        let fill_seg = |seg: &FlagSeg<'_>, dr: &mut [i32], dk: &mut [i64]| {
            let mut dst = 0usize;
            for pos in seg.start..seg.end {
                if seg.flags.is_nonzero(pos) {
                    dr[dst] = seg.rows.get_i64(pos) as i32;
                    dk[dst] = seg.keys.get_i64(pos);
                    dst += 1;
                }
            }
        };

        if parallel {
            let mut tasks = Vec::with_capacity(segs.len());
            let mut rem_r = out_rows.as_mut_slice();
            let mut rem_k = out_keys.as_mut_slice();
            for (seg, (cnt, _, _)) in segs.iter().zip(seg_stats.iter()) {
                let (hr, tr) = rem_r.split_at_mut(*cnt);
                let (hk, tk) = rem_k.split_at_mut(*cnt);
                rem_r = tr;
                rem_k = tk;
                tasks.push((seg, hr, hk));
            }
            tasks.into_par_iter().for_each(|(seg, dr, dk)| fill_seg(seg, dr, dk));
        } else {
            let mut off = 0usize;
            for (seg, (cnt, _, _)) in segs.iter().zip(seg_stats.iter()) {
                if *cnt > 0 {
                    fill_seg(
                        seg,
                        &mut out_rows[off..off + *cnt],
                        &mut out_keys[off..off + *cnt],
                    );
                    off += *cnt;
                }
            }
        }
        (out_rows, out_keys, unique_keys, false)
    });
    if oob {
        return Err(PyValueError::new_err(
            "row index exceeds int32 range in filter_row_key_by_flag",
        ));
    }

    Ok((
        PyArray1::from_vec(py, out_rows),
        PyArray1::from_vec(py, out_keys),
        PyArray1::from_vec(py, unique_keys),
    ))
}

const SORT_SEG_SIZE: usize = 524_288;
const SORT_MAX_ROW_SPAN: i64 = 16_000_000;

type SortCovOut<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
);

struct SortSeg<'a> {
    rows: &'a IntSlice<'a>,
    covs: &'a IntSlice<'a>,
    vals: &'a ValSlice<'a>,
    start: usize,
    end: usize,
}

type MutTriplet<'a> = (&'a mut [i32], &'a mut [i64], &'a mut [f32]);
type BucketSlice<'a> = (usize, &'a mut [i32], &'a mut [i64], &'a mut [f32]);

#[pyfunction]
pub(crate) fn sort_covariates_chunks<'py>(
    py: Python<'py>,
    row_chunks: Vec<Bound<'_, PyAny>>,
    cov_chunks: Vec<Bound<'_, PyAny>>,
    val_chunks: Vec<Bound<'_, PyAny>>,
) -> PyResult<Option<SortCovOut<'py>>> {
    if row_chunks.len() != cov_chunks.len() || row_chunks.len() != val_chunks.len() {
        return Err(PyValueError::new_err("chunk list lengths do not match"));
    }
    let mut row_holders = Vec::with_capacity(row_chunks.len());
    let mut cov_holders = Vec::with_capacity(cov_chunks.len());
    let mut val_holders = Vec::with_capacity(val_chunks.len());
    for i in 0..row_chunks.len() {
        row_holders.push(IntArray::extract(&row_chunks[i], "row_chunk")?);
        cov_holders.push(IntArray::extract(&cov_chunks[i], "cov_chunk")?);
        val_holders.push(ValArray::extract(&val_chunks[i], "val_chunk")?);
    }
    let row_views: Vec<IntSlice<'_>> = row_holders.iter().map(IntArray::view).collect();
    let cov_views: Vec<IntSlice<'_>> = cov_holders.iter().map(IntArray::view).collect();
    let val_views: Vec<ValSlice<'_>> = val_holders.iter().map(ValArray::view).collect();

    let mut total = 0usize;
    for i in 0..row_views.len() {
        let n = row_views[i].len();
        if cov_views[i].len() != n || val_views[i].len() != n {
            return Err(PyValueError::new_err("chunk element lengths do not match"));
        }
        total += n;
    }
    if total == 0 {
        return Ok(Some((
            PyArray1::from_vec(py, Vec::<i32>::new()),
            PyArray1::from_vec(py, Vec::<i64>::new()),
            PyArray1::from_vec(py, Vec::<f32>::new()),
        )));
    }

    let sorted = py.detach(|| {
        let mut segs: Vec<SortSeg<'_>> = Vec::new();
        for i in 0..row_views.len() {
            let n = row_views[i].len();
            let mut off = 0usize;
            while off < n {
                let end = (off + SORT_SEG_SIZE).min(n);
                segs.push(SortSeg {
                    rows: &row_views[i],
                    covs: &cov_views[i],
                    vals: &val_views[i],
                    start: off,
                    end,
                });
                off = end;
            }
        }
        let parallel = total >= PARALLEL_THRESHOLD && segs.len() > 1;
        let seg_minmax = |seg: &SortSeg<'_>| -> (i64, i64) {
            let mut lo = seg.rows.get_i64(seg.start);
            let mut hi = lo;
            for pos in (seg.start + 1)..seg.end {
                let r = seg.rows.get_i64(pos);
                if r < lo {
                    lo = r;
                }
                if r > hi {
                    hi = r;
                }
            }
            (lo, hi)
        };
        let bounds: Vec<(i64, i64)> = if parallel {
            segs.par_iter().map(seg_minmax).collect()
        } else {
            segs.iter().map(seg_minmax).collect()
        };
        let mut min_row = bounds[0].0;
        let mut max_row = bounds[0].1;
        for &(lo, hi) in &bounds[1..] {
            if lo < min_row {
                min_row = lo;
            }
            if hi > max_row {
                max_row = hi;
            }
        }
        if min_row < 0 || max_row < min_row || max_row > i64::from(i32::MAX) {
            return None;
        }

        let span = (max_row - min_row + 1) as usize;
        let n_buckets = span.min(256);
        let bucket_width = span.div_ceil(n_buckets);
        if (bucket_width as i64) > SORT_MAX_ROW_SPAN {
            return None;
        }
        let n_segs = segs.len();

        let count_seg = |seg: &SortSeg<'_>| -> Vec<usize> {
            let mut h = vec![0usize; n_buckets];
            for pos in seg.start..seg.end {
                let r = seg.rows.get_i64(pos);
                let b = ((r - min_row) as usize) / bucket_width;
                h[b] += 1;
            }
            h
        };
        let seg_hist: Vec<Vec<usize>> = if parallel {
            segs.par_iter().map(count_seg).collect()
        } else {
            segs.iter().map(count_seg).collect()
        };

        let mut bucket_totals = vec![0usize; n_buckets];
        for h in &seg_hist {
            for (b, &cnt) in h.iter().enumerate() {
                bucket_totals[b] += cnt;
            }
        }

        let mut out_rows = vec![0_i32; total];
        let mut out_covs = vec![0_i64; total];
        let mut out_vals = vec![0.0_f32; total];

        {
            let mut seg_buckets: Vec<Vec<MutTriplet<'_>>> =
                (0..n_segs).map(|_| Vec::with_capacity(n_buckets)).collect();
            let mut rem_r = out_rows.as_mut_slice();
            let mut rem_c = out_covs.as_mut_slice();
            let mut rem_v = out_vals.as_mut_slice();
            for (b, &bt) in bucket_totals.iter().enumerate() {
                let (br, rr) = rem_r.split_at_mut(bt);
                let (bc, rc) = rem_c.split_at_mut(bt);
                let (bv, rv) = rem_v.split_at_mut(bt);
                rem_r = rr;
                rem_c = rc;
                rem_v = rv;
                let mut sr = br;
                let mut sc = bc;
                let mut sv = bv;
                for (s, hist) in seg_hist.iter().enumerate() {
                    let cnt = hist[b];
                    let (hr, tr) = sr.split_at_mut(cnt);
                    let (hc, tc) = sc.split_at_mut(cnt);
                    let (hv, tv) = sv.split_at_mut(cnt);
                    sr = tr;
                    sc = tc;
                    sv = tv;
                    seg_buckets[s].push((hr, hc, hv));
                }
            }
            let scatter_seg = |(seg, mut dst): (&SortSeg<'_>, Vec<MutTriplet<'_>>)| {
                let mut cursors = vec![0usize; n_buckets];
                for pos in seg.start..seg.end {
                    let r = seg.rows.get_i64(pos);
                    let b = ((r - min_row) as usize) / bucket_width;
                    let idx = cursors[b];
                    cursors[b] = idx + 1;
                    let (dr, dc, dv) = &mut dst[b];
                    dr[idx] = r as i32;
                    dc[idx] = seg.covs.get_i64(pos);
                    dv[idx] = seg.vals.get_f32(pos);
                }
            };
            if parallel {
                segs.par_iter()
                    .zip(seg_buckets.into_par_iter())
                    .for_each(scatter_seg);
            } else {
                for item in segs.iter().zip(seg_buckets.into_iter()) {
                    scatter_seg(item);
                }
            }
        }

        let mut bucket_slices: Vec<BucketSlice<'_>> = Vec::with_capacity(n_buckets);
        let mut rem_r = out_rows.as_mut_slice();
        let mut rem_c = out_covs.as_mut_slice();
        let mut rem_v = out_vals.as_mut_slice();
        for (b, &bt) in bucket_totals.iter().enumerate() {
            let (br, rr) = rem_r.split_at_mut(bt);
            let (bc, rc) = rem_c.split_at_mut(bt);
            let (bv, rv) = rem_v.split_at_mut(bt);
            rem_r = rr;
            rem_c = rc;
            rem_v = rv;
            if bt > 1 {
                bucket_slices.push((b, br, bc, bv));
            }
        }
        let sort_bucket = |(b, br, bc, bv): BucketSlice<'_>| {
            let b_len = br.len();
            let b_start = min_row + (b * bucket_width) as i64;
            let b_span = ((max_row + 1 - b_start) as usize).min(bucket_width);
            let mut row_counts = vec![0usize; b_span];
            for &r in br.iter() {
                row_counts[(i64::from(r) - b_start) as usize] += 1;
            }
            let mut offsets = vec![0usize; b_span];
            let mut acc = 0usize;
            for lr in 0..b_span {
                offsets[lr] = acc;
                acc += row_counts[lr];
            }
            let mut cursors = offsets.clone();
            let mut tmp_r = vec![0_i32; b_len];
            let mut tmp_c = vec![0_i64; b_len];
            let mut tmp_v = vec![0.0_f32; b_len];
            for i in 0..b_len {
                let r = br[i];
                let lr = (i64::from(r) - b_start) as usize;
                let dst = cursors[lr];
                cursors[lr] = dst + 1;
                tmp_r[dst] = r;
                tmp_c[dst] = bc[i];
                tmp_v[dst] = bv[i];
            }
            let mut pairs: Vec<(i64, f32)> = Vec::new();
            for lr in 0..b_span {
                let cnt = row_counts[lr];
                if cnt > 1 {
                    let s0 = offsets[lr];
                    let s1 = s0 + cnt;
                    if tmp_c[s0..s1].windows(2).any(|w| w[0] > w[1]) {
                        pairs.clear();
                        pairs.extend(
                            tmp_c[s0..s1]
                                .iter()
                                .copied()
                                .zip(tmp_v[s0..s1].iter().copied()),
                        );
                        pairs.sort_by_key(|&(c, _)| c);
                        for (k, (cv, vv)) in pairs.iter().copied().enumerate() {
                            tmp_c[s0 + k] = cv;
                            tmp_v[s0 + k] = vv;
                        }
                    }
                }
            }
            br.copy_from_slice(&tmp_r);
            bc.copy_from_slice(&tmp_c);
            bv.copy_from_slice(&tmp_v);
        };
        if parallel && bucket_slices.len() > 1 {
            bucket_slices.into_par_iter().for_each(sort_bucket);
        } else {
            for item in bucket_slices {
                sort_bucket(item);
            }
        }
        Some((out_rows, out_covs, out_vals))
    });
    match sorted {
        None => Ok(None),
        Some((r, c, v)) => Ok(Some((
            PyArray1::from_vec(py, r),
            PyArray1::from_vec(py, c),
            PyArray1::from_vec(py, v),
        ))),
    }
}

fn scan_finite_indicators<T: Copy>(
    vals: &[T],
    idx_slice: &IntSlice<'_>,
    n_cols: usize,
    is_one: impl Fn(T) -> bool,
    is_finite: impl Fn(T) -> bool,
) -> (bool, bool, Vec<bool>) {
    let mut is_ind = vec![true; n_cols];
    let mut all_ones = true;
    for (k, &v) in vals.iter().enumerate() {
        if !is_one(v) {
            if !is_finite(v) {
                return (false, false, is_ind);
            }
            all_ones = false;
            let col = idx_slice.get_i64(k);
            if col >= 0 && (col as usize) < n_cols {
                is_ind[col as usize] = false;
            }
        }
    }
    (true, all_ones, is_ind)
}

/// Check CSR value finiteness and detect columns whose stored entries are all ``1.0``.
#[pyfunction]
pub(crate) fn csr_finite_and_indicators<'py>(
    py: Python<'py>,
    indices: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    n_cols: usize,
) -> PyResult<(bool, bool, Bound<'py, PyArray1<bool>>)> {
    let idx_arr = IntArray::extract(indices, "indices")?;
    let val_arr = ValArray::extract(data, "data")?;
    let idx_slice = idx_arr.view();
    let val_slice = val_arr.view();
    if idx_slice.len() != val_slice.len() {
        return Err(PyValueError::new_err(
            "indices and data must have the same length",
        ));
    }

    let (all_finite, all_ones, is_ind) = py.detach(|| match &val_slice {
        ValSlice::F64(vals) => scan_finite_indicators(
            vals.as_ref(),
            &idx_slice,
            n_cols,
            |v| v == 1.0_f64,
            f64::is_finite,
        ),
        ValSlice::F32(vals) => scan_finite_indicators(
            vals.as_ref(),
            &idx_slice,
            n_cols,
            |v| v == 1.0_f32,
            f32::is_finite,
        ),
    });

    Ok((all_finite, all_ones, PyArray1::from_vec(py, is_ind)))
}

/// Two-pass streaming Rayon-parallel CSR builder for Parquet batches.
#[pyclass]
pub(crate) struct CsrStreamBuilder {
    row_lookup: FastLookup,
    col_lookup: FastLookup,
    n_rows: usize,
    n_cols: usize,
    is_binary: Vec<bool>,
    all_cols_known: bool,
    as_float32: bool,
    counts: Vec<AtomicUsize>,
    local_counts: Vec<Vec<u32>>,
    local_seen: usize,
    global_mono: bool,
    prev_last_row: i32,
    indptr: Vec<usize>,
    use_i32: bool,
    indices: CsrIndices,
    data: CsrData,
    fill_cursors: Vec<usize>,
    mono_cursor: usize,
    prepared: bool,
}

#[pymethods]
impl CsrStreamBuilder {
    #[new]
    #[pyo3(signature = (row_ids, covariate_ids, is_binary, all_cols_known, as_float32 = false))]
    fn new(
        row_ids: PyReadonlyArray1<'_, i64>,
        covariate_ids: PyReadonlyArray1<'_, i64>,
        is_binary: PyReadonlyArray1<'_, bool>,
        all_cols_known: bool,
        as_float32: bool,
    ) -> PyResult<Self> {
        let row_s = cow_slice(&row_ids);
        let col_s = cow_slice(&covariate_ids);
        let bin_s = cow_slice(&is_binary);
        let n_rows = row_s.len();
        let n_cols = col_s.len();
        if bin_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "is_binary length does not match covariate_ids",
            ));
        }
        Ok(Self {
            row_lookup: FastLookup::from_ids(&row_s),
            col_lookup: FastLookup::from_ids(&col_s),
            n_rows,
            n_cols,
            is_binary: bin_s.into_owned(),
            all_cols_known,
            as_float32,
            counts: (0..n_rows).map(|_| AtomicUsize::new(0)).collect(),
            local_counts: Vec::new(),
            local_seen: 0,
            global_mono: true,
            prev_last_row: -1,
            indptr: Vec::new(),
            use_i32: n_cols <= i32::MAX as usize,
            indices: CsrIndices::I32(Vec::new()),
            data: CsrData::new(as_float32, 0),
            fill_cursors: Vec::new(),
            mono_cursor: 0,
            prepared: false,
        })
    }

    #[pyo3(signature = (rows, cols = None))]
    fn count_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if self.prepared {
            return Err(PyValueError::new_err(
                "cannot call count_batch after prepare_fill",
            ));
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = match cols {
            Some(c) => Some(IntArray::extract(c, "cols")?),
            None => None,
        };
        let row_v = row_h.view();
        let col_v = col_h.as_ref().map(IntArray::view);
        let n = row_v.len();
        if let Some(cv) = &col_v {
            if cv.len() != n {
                return Err(PyValueError::new_err("rows and cols lengths differ"));
            }
        } else if !self.all_cols_known && n > 0 {
            return Err(PyValueError::new_err(
                "cols required in count_batch when all_cols_known is false",
            ));
        }
        if n == 0 || self.n_rows == 0 || self.n_cols == 0 {
            return Ok(());
        }

        let row_lookup = &self.row_lookup;
        let col_lookup = &self.col_lookup;
        let all_cols_known = self.all_cols_known;
        let counts = &mut self.counts;
        let local_counts = &mut self.local_counts;
        let local_seen = &mut self.local_seen;
        let n_rows = self.n_rows;

        let (kept_batch, batch_mono, first_row, last_row) = py.detach(|| {
            let seg_sz = adaptive_seg_size(n);
            let n_segs = n.div_ceil(seg_sz);
            let mut segs: Vec<CountSeg<'_>> = Vec::with_capacity(n_segs);
            let mut off = 0usize;
            while off < n {
                let end = (off + seg_sz).min(n);
                segs.push(CountSeg {
                    rows: &row_v,
                    cols: col_v.as_ref(),
                    start: off,
                    end,
                });
                off = end;
            }
            let mut metas = vec![
                SegMeta {
                    kept: 0,
                    monotone: true,
                    first_row: i32::MAX,
                    last_row: -1,
                };
                n_segs
            ];

            if n >= PARALLEL_THRESHOLD && n_segs > 1 && n <= u32::MAX as usize {
                if local_counts.is_empty() {
                    let nw = local_hist_workers(n_rows);
                    if nw >= 2 {
                        *local_counts = (0..nw).map(|_| vec![0u32; n_rows]).collect();
                    }
                }
                if !local_counts.is_empty() {
                    if local_seen.saturating_add(n) > u32::MAX as usize {
                        reduce_u32_histograms_into(local_counts, counts);
                        local_counts.par_iter_mut().for_each(|v| v.fill(0));
                        *local_seen = 0;
                    }
                    let n_active = local_counts.len().min(n_segs);
                    let segs_per = n_segs.div_ceil(n_active);
                    let mut slices: Vec<(&[CountSeg<'_>], &mut [SegMeta])> =
                        Vec::with_capacity(n_active);
                    let mut rem = metas.as_mut_slice();
                    let mut s0 = 0usize;
                    while s0 < n_segs {
                        let s1 = (s0 + segs_per).min(n_segs);
                        let (h, t) = rem.split_at_mut(s1 - s0);
                        rem = t;
                        slices.push((&segs[s0..s1], h));
                        s0 = s1;
                    }
                    let actual_workers = slices.len();
                    local_counts[..actual_workers]
                        .par_iter_mut()
                        .zip(slices.into_par_iter())
                        .for_each(|(local, (ss, ms))| {
                            for (seg, meta) in ss.iter().zip(ms.iter_mut()) {
                                count_one_seg_local_u32(
                                    seg,
                                    meta,
                                    row_lookup,
                                    col_lookup,
                                    all_cols_known,
                                    local,
                                );
                            }
                        });
                    *local_seen += n;
                } else {
                    count_segments_into(
                        &segs,
                        &mut metas,
                        row_lookup,
                        col_lookup,
                        all_cols_known,
                        counts,
                        n,
                    );
                }
            } else {
                count_segments_into(
                    &segs,
                    &mut metas,
                    row_lookup,
                    col_lookup,
                    all_cols_known,
                    counts,
                    n,
                );
            }

            let mut total_kept = 0usize;
            let mut mono = true;
            let mut first = i32::MAX;
            let mut last = -1_i32;
            let mut prev_l = -1_i32;
            for m in &metas {
                if m.kept == 0 {
                    continue;
                }
                if total_kept == 0 {
                    first = m.first_row;
                } else if m.first_row < prev_l {
                    mono = false;
                }
                if !m.monotone {
                    mono = false;
                }
                prev_l = m.last_row;
                last = m.last_row;
                total_kept += m.kept;
            }
            (total_kept, mono, first, last)
        });

        if kept_batch > 0 {
            if !batch_mono || first_row < self.prev_last_row {
                self.global_mono = false;
            }
            self.prev_last_row = last_row;
        }
        Ok(())
    }

    fn prepare_fill(&mut self, py: Python<'_>) -> PyResult<usize> {
        if self.prepared {
            return Err(PyValueError::new_err("prepare_fill already called"));
        }
        let n_rows = self.n_rows;
        let n_cols = self.n_cols;
        let as_float32 = self.as_float32;
        let counts = &mut self.counts;
        let local_counts = std::mem::take(&mut self.local_counts);
        self.local_seen = 0;
        let global_mono = self.global_mono;

        let (indptr, use_i32, nnz, indices, data, fill_cursors) = py.detach(|| {
            if !local_counts.is_empty() {
                reduce_u32_histograms_into(&local_counts, counts);
                drop(local_counts);
            }
            let mut indptr = vec![0usize; n_rows + 1];
            let mut acc = 0usize;
            for (r, slot) in counts.iter_mut().enumerate() {
                acc += *slot.get_mut();
                indptr[r + 1] = acc;
            }
            let nnz = acc;
            let use_i32 = nnz.max(n_cols) <= i32::MAX as usize;
            let indices = CsrIndices::new(use_i32, nnz);
            let data = CsrData::new(as_float32, nnz);
            let fill_cursors = if nnz > 0 && !global_mono {
                indptr[..n_rows].to_vec()
            } else {
                Vec::new()
            };
            (indptr, use_i32, nnz, indices, data, fill_cursors)
        });

        self.counts = Vec::new();
        self.indptr = indptr;
        self.use_i32 = use_i32;
        self.indices = indices;
        self.data = data;
        self.fill_cursors = fill_cursors;
        self.mono_cursor = 0;
        self.prepared = true;
        Ok(nnz)
    }

    fn fill_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if !self.prepared {
            return Err(PyValueError::new_err(
                "prepare_fill must be called before fill_batch",
            ));
        }

        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = IntArray::extract(cols, "cols")?;
        let val_h = ValArray::extract(vals, "vals")?;
        let row_v = row_h.view();
        let col_v = col_h.view();
        let val_v = val_h.view();
        let n = row_v.len();
        if col_v.len() != n || val_v.len() != n {
            return Err(PyValueError::new_err("rows, cols, and vals lengths differ"));
        }
        if n == 0 || self.data.is_empty() {
            return Ok(());
        }

        let row_lookup = &self.row_lookup;
        let col_lookup = &self.col_lookup;
        let global_mono = self.global_mono;
        let mono_cursor = self.mono_cursor;
        let indptr = &self.indptr;
        let indices = &mut self.indices;
        let data = &mut self.data;
        let fill_cursors = &mut self.fill_cursors;

        let next_mono = py
            .detach(|| -> Result<Option<usize>, &'static str> {
                let seg_sz = adaptive_seg_size(n);
                if global_mono {
                    let n_segs = n.div_ceil(seg_sz);
                    if n >= PARALLEL_THRESHOLD && n_segs > 1 {
                        let mut segs: Vec<ChunkSeg<'_>> = Vec::with_capacity(n_segs);
                        let mut off = 0usize;
                        while off < n {
                            let end = (off + seg_sz).min(n);
                            segs.push(ChunkSeg {
                                rows: &row_v,
                                cols: &col_v,
                                vals: &val_v,
                                start: off,
                                end,
                            });
                            off = end;
                        }
                        let mut metas = vec![
                            SegMeta {
                                kept: 0,
                                monotone: true,
                                first_row: i32::MAX,
                                last_row: -1,
                            };
                            segs.len()
                        ];
                        segs.par_iter().zip(metas.par_iter_mut()).for_each(|(seg, meta)| {
                            let mut kept = 0usize;
                            let mut has_last_r = false;
                            let mut last_raw_r = 0_i64;
                            let mut last_rp = -1_i32;
                            for pos in seg.start..seg.end {
                                let raw_r = seg.rows.get_i64(pos);
                                let rp = if has_last_r && raw_r == last_raw_r {
                                    last_rp
                                } else {
                                    let found = row_lookup.get(raw_r);
                                    has_last_r = true;
                                    last_raw_r = raw_r;
                                    last_rp = found;
                                    found
                                };
                                if rp >= 0 && col_lookup.get(seg.cols.get_i64(pos)) >= 0 {
                                    kept += 1;
                                }
                            }
                            meta.kept = kept;
                        });
                        let batch_kept: usize = metas.iter().map(|m| m.kept).sum();
                        let end_cur = mono_cursor
                            .checked_add(batch_kept)
                            .ok_or("fill_batch overflowed prepared buffer")?;
                        if end_cur > data.len() {
                            return Err("fill_batch received more entries than count_batch prepared");
                        }
                        if batch_kept > 0 {
                            scatter_mono_range(
                                &segs,
                                &metas,
                                row_lookup,
                                col_lookup,
                                indices,
                                data,
                                mono_cursor,
                                end_cur,
                            );
                        }
                        Ok(Some(end_cur))
                    } else {
                        let mut dst = mono_cursor;
                        let cap = data.len();
                        for pos in 0..n {
                            if row_lookup.get(row_v.get_i64(pos)) < 0 {
                                continue;
                            }
                            let cp = col_lookup.get(col_v.get_i64(pos));
                            if cp < 0 {
                                continue;
                            }
                            if dst >= cap {
                                return Err(
                                    "fill_batch received more entries than count_batch prepared",
                                );
                            }
                            indices.set_i32(dst, cp);
                            data.set_from_val(dst, &val_v, pos);
                            dst += 1;
                        }
                        Ok(Some(dst))
                    }
                } else {
                    let n_segs = n.div_ceil(seg_sz);
                    let mut segs: Vec<ChunkSeg<'_>> = Vec::with_capacity(n_segs);
                    let mut off = 0usize;
                    while off < n {
                        let end = (off + seg_sz).min(n);
                        segs.push(ChunkSeg {
                            rows: &row_v,
                            cols: &col_v,
                            vals: &val_v,
                            start: off,
                            end,
                        });
                        off = end;
                    }
                    scatter_unsorted_segs(
                        &segs,
                        row_lookup,
                        col_lookup,
                        indptr,
                        fill_cursors,
                        indices,
                        data,
                        n,
                        true,
                    )?;
                    Ok(None)
                }
            })
            .map_err(PyValueError::new_err)?;
        if let Some(cur) = next_mono {
            self.mono_cursor = cur;
        }
        Ok(())
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        if !self.prepared {
            return Err(PyValueError::new_err(
                "prepare_fill must be called before finish",
            ));
        }
        let expected_nnz = *self.indptr.last().unwrap_or(&0);
        if self.global_mono {
            if self.mono_cursor != expected_nnz {
                return Err(PyValueError::new_err(
                    "fill_batch entries did not match count_batch total",
                ));
            }
        } else if !self
            .fill_cursors
            .iter()
            .enumerate()
            .all(|(r, &c)| c == self.indptr[r + 1])
        {
            return Err(PyValueError::new_err(
                "fill_batch entries did not match count_batch row counts",
            ));
        }
        let indptr = std::mem::take(&mut self.indptr);
        let indices = self.indices.take();
        let data = self.data.take();
        let use_i32 = self.use_i32;
        let is_binary = &self.is_binary;
        self.fill_cursors.clear();

        let (final_indptr, final_indices, final_data) =
            py.detach(|| canonicalize_csr_buffers(indptr, indices, data, is_binary, use_i32));
        Ok(finish_csr_output_typed(
            py,
            final_indptr,
            final_indices,
            final_data,
            use_i32,
        ))
    }
}

/// Streaming accumulator for sorted ``(row_id, covariate_id, value)`` covariate summaries.
#[pyclass]
pub(crate) struct CovariateSummaryAccumulator {
    row_lookup: FastLookup,
    col_lookup: FastLookup,
    outcome: Vec<bool>,
    is_binary: Vec<bool>,
    c_pos: Vec<i64>,
    c_neg: Vec<i64>,
    t_pos: Vec<f64>,
    s_pos: Vec<f64>,
    t_neg: Vec<f64>,
    s_neg: Vec<f64>,
    has_pending: bool,
    cur_rp: i32,
    cur_cp: i32,
    cur_sum: f64,
    cur_nonzero: bool,
    cur_dup: bool,
    sorted_ok: bool,
}

impl CovariateSummaryAccumulator {
    #[inline]
    fn flush_current(&mut self) {
        if !self.has_pending {
            return;
        }
        let col = self.cur_cp as usize;
        let v = if self.cur_dup && self.is_binary[col] {
            if self.cur_nonzero { 1.0_f64 } else { 0.0_f64 }
        } else {
            self.cur_sum
        };
        if self.outcome[self.cur_rp as usize] {
            if !self.is_binary[col] || v != 0.0 {
                self.c_pos[col] += 1;
            }
            self.t_pos[col] += v;
            self.s_pos[col] += v * v;
        } else {
            if !self.is_binary[col] || v != 0.0 {
                self.c_neg[col] += 1;
            }
            self.t_neg[col] += v;
            self.s_neg[col] += v * v;
        }
        self.has_pending = false;
    }
}

#[pymethods]
impl CovariateSummaryAccumulator {
    #[new]
    fn new(
        row_ids: PyReadonlyArray1<'_, i64>,
        outcome: PyReadonlyArray1<'_, bool>,
        covariate_ids: PyReadonlyArray1<'_, i64>,
        is_binary: PyReadonlyArray1<'_, bool>,
    ) -> PyResult<Self> {
        let row_s = cow_slice(&row_ids);
        let out_s = cow_slice(&outcome);
        let col_s = cow_slice(&covariate_ids);
        let bin_s = cow_slice(&is_binary);
        let n_cols = col_s.len();
        if out_s.len() != row_s.len() {
            return Err(PyValueError::new_err(
                "outcome length does not match row_ids",
            ));
        }
        if bin_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "is_binary length does not match covariate_ids",
            ));
        }
        Ok(Self {
            row_lookup: FastLookup::try_from_ids(&row_s).map_err(PyValueError::new_err)?,
            col_lookup: FastLookup::try_from_ids(&col_s).map_err(PyValueError::new_err)?,
            outcome: out_s.into_owned(),
            is_binary: bin_s.into_owned(),
            c_pos: vec![0_i64; n_cols],
            c_neg: vec![0_i64; n_cols],
            t_pos: vec![0.0_f64; n_cols],
            s_pos: vec![0.0_f64; n_cols],
            t_neg: vec![0.0_f64; n_cols],
            s_neg: vec![0.0_f64; n_cols],
            has_pending: false,
            cur_rp: -1,
            cur_cp: -1,
            cur_sum: 0.0,
            cur_nonzero: false,
            cur_dup: false,
            sorted_ok: true,
        })
    }

    fn update_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if !self.sorted_ok {
            return Ok(false);
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = IntArray::extract(cols, "cols")?;
        let val_h = ValArray::extract(vals, "vals")?;
        let row_v = row_h.view();
        let col_v = col_h.view();
        let val_v = val_h.view();
        let n = row_v.len();
        if col_v.len() != n || val_v.len() != n {
            return Err(PyValueError::new_err("rows, cols, and vals lengths differ"));
        }
        let ok = py.detach(|| {
            for pos in 0..n {
                let rp = self.row_lookup.get(row_v.get_i64(pos));
                if rp < 0 {
                    continue;
                }
                let cp = self.col_lookup.get(col_v.get_i64(pos));
                if cp < 0 {
                    continue;
                }
                let val = val_v.get_f64(pos);
                if self.has_pending {
                    if rp < self.cur_rp || (rp == self.cur_rp && cp < self.cur_cp) {
                        self.sorted_ok = false;
                        return false;
                    }
                    if rp == self.cur_rp && cp == self.cur_cp {
                        self.cur_sum += val;
                        if val != 0.0 {
                            self.cur_nonzero = true;
                        }
                        self.cur_dup = true;
                    } else {
                        self.flush_current();
                        self.has_pending = true;
                        self.cur_rp = rp;
                        self.cur_cp = cp;
                        self.cur_sum = val;
                        self.cur_nonzero = val != 0.0;
                        self.cur_dup = false;
                    }
                } else {
                    self.has_pending = true;
                    self.cur_rp = rp;
                    self.cur_cp = cp;
                    self.cur_sum = val;
                    self.cur_nonzero = val != 0.0;
                    self.cur_dup = false;
                }
            }
            true
        });
        Ok(ok)
    }

    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Option<CovSummaryOut<'py>>> {
        if !self.sorted_ok {
            return Ok(None);
        }
        py.detach(|| {
            self.flush_current();
        });
        Ok(Some((
            PyArray1::from_vec(py, std::mem::take(&mut self.c_pos)),
            PyArray1::from_vec(py, std::mem::take(&mut self.c_neg)),
            PyArray1::from_vec(py, std::mem::take(&mut self.t_pos)),
            PyArray1::from_vec(py, std::mem::take(&mut self.s_pos)),
            PyArray1::from_vec(py, std::mem::take(&mut self.t_neg)),
            PyArray1::from_vec(py, std::mem::take(&mut self.s_neg)),
        )))
    }
}

type AncestorCsrOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

/// Build a deduplicated descendant -> ancestors CSR lookup excluding filtered keys.
#[pyfunction]
#[pyo3(signature = (descendants, ancestors, excluded = None))]
pub(crate) fn build_ancestor_csr<'py>(
    py: Python<'py>,
    descendants: &Bound<'_, PyAny>,
    ancestors: &Bound<'_, PyAny>,
    excluded: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<AncestorCsrOut<'py>> {
    let desc_h = IntArray::extract(descendants, "descendants")?;
    let anc_h = IntArray::extract(ancestors, "ancestors")?;
    let desc_v = desc_h.view();
    let anc_v = anc_h.view();
    if desc_v.len() != anc_v.len() {
        return Err(PyValueError::new_err(
            "descendants and ancestors must have the same length",
        ));
    }
    let excl_s = excluded.as_ref().map(cow_slice);
    let n = desc_v.len();

    let (keys, offsets, flat) = py.detach(|| {
        let excl_set: FxHashSet<i64> = match &excl_s {
            Some(es) => es.iter().copied().collect(),
            None => FxHashSet::default(),
        };
        let mut pairs: Vec<(i64, i64)> = Vec::with_capacity(n);
        for pos in 0..n {
            let d = desc_v.get_i64(pos);
            let a = anc_v.get_i64(pos);
            if !excl_set.contains(&a) {
                pairs.push((d, a));
            }
        }
        pairs.par_sort_unstable();
        let mut keys: Vec<i64> = Vec::new();
        let mut offsets: Vec<i64> = vec![0];
        let mut flat: Vec<i64> = Vec::with_capacity(pairs.len());
        let mut i = 0usize;
        while i < pairs.len() {
            let d = pairs[i].0;
            keys.push(d);
            let mut prev_a: Option<i64> = None;
            while i < pairs.len() && pairs[i].0 == d {
                let a = pairs[i].1;
                if prev_a != Some(a) {
                    flat.push(a);
                    prev_a = Some(a);
                }
                i += 1;
            }
            offsets.push(flat.len() as i64);
        }
        (keys, offsets, flat)
    });

    Ok((
        PyArray1::from_vec(py, keys),
        PyArray1::from_vec(py, offsets),
        PyArray1::from_vec(py, flat),
    ))
}

/// Pack up to 64 boolean/integer window flag columns into a single u64 bitmask array.
#[pyfunction]
pub(crate) fn pack_flag_columns<'py>(
    py: Python<'py>,
    flag_cols: Vec<Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let n_flags = flag_cols.len();
    if n_flags > 64 {
        return Err(PyValueError::new_err(
            "at most 64 window flag columns can be packed",
        ));
    }
    let mut holders = Vec::with_capacity(n_flags);
    for col in &flag_cols {
        holders.push(FlagArray::extract(col, "flag_col")?);
    }
    let views: Vec<FlagSlice<'_>> = holders.iter().map(FlagArray::view).collect();
    if views.is_empty() {
        return Ok(PyArray1::from_vec(py, Vec::<u64>::new()));
    }
    let n = views[0].len();
    for v in &views[1..] {
        if v.len() != n {
            return Err(PyValueError::new_err("flag column lengths do not match"));
        }
    }
    let out = py.detach(|| {
        let mut masks = vec![0_u64; n];
        if n >= PARALLEL_THRESHOLD {
            masks.par_chunks_mut(SEG_SIZE).enumerate().for_each(|(c_idx, dst)| {
                let base = c_idx * SEG_SIZE;
                for (b, fv) in views.iter().enumerate() {
                    let bit = 1_u64 << b;
                    for (local_i, slot) in dst.iter_mut().enumerate() {
                        if fv.is_nonzero(base + local_i) {
                            *slot |= bit;
                        }
                    }
                }
            });
        } else {
            for (b, fv) in views.iter().enumerate() {
                let bit = 1_u64 << b;
                for (pos, slot) in masks.iter_mut().enumerate() {
                    if fv.is_nonzero(pos) {
                        *slot |= bit;
                    }
                }
            }
        }
        masks
    });
    Ok(PyArray1::from_vec(py, out))
}

type PartitionBaseOut<'py> = Vec<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u64>>,
)>;

/// Partition multi-chunk ``(row_id, concept_id, flags...)`` into contiguous row buckets.
#[pyfunction]
pub(crate) fn partition_concept_base<'py>(
    py: Python<'py>,
    row_chunks: Vec<Bound<'_, PyAny>>,
    concept_chunks: Vec<Bound<'_, PyAny>>,
    flag_chunks_by_window: Vec<Vec<Bound<'_, PyAny>>>,
    n_buckets: usize,
) -> PyResult<PartitionBaseOut<'py>> {
    if n_buckets == 0 {
        return Err(PyValueError::new_err("n_buckets must be at least 1"));
    }
    if row_chunks.len() != concept_chunks.len() {
        return Err(PyValueError::new_err(
            "row_chunks and concept_chunks lengths differ",
        ));
    }
    let n_flags = flag_chunks_by_window.len();
    if n_flags > 64 {
        return Err(PyValueError::new_err(
            "at most 64 window flag columns supported",
        ));
    }
    let n_chunks = row_chunks.len();
    for (w, fc) in flag_chunks_by_window.iter().enumerate() {
        if fc.len() != n_chunks {
            return Err(PyValueError::new_err(format!(
                "flag window {w} chunk count differs from row_chunks"
            )));
        }
    }

    let mut row_holders = Vec::with_capacity(n_chunks);
    let mut conc_holders = Vec::with_capacity(n_chunks);
    for i in 0..n_chunks {
        row_holders.push(IntArray::extract(&row_chunks[i], "row_chunk")?);
        conc_holders.push(IntArray::extract(&concept_chunks[i], "concept_chunk")?);
    }
    let mut flag_holders: Vec<Vec<FlagArray<'_>>> = Vec::with_capacity(n_flags);
    for fc in &flag_chunks_by_window {
        let mut wh = Vec::with_capacity(n_chunks);
        for chunk in fc {
            wh.push(FlagArray::extract(chunk, "flag_chunk")?);
        }
        flag_holders.push(wh);
    }

    let row_views: Vec<IntSlice<'_>> = row_holders.iter().map(IntArray::view).collect();
    let conc_views: Vec<IntSlice<'_>> = conc_holders.iter().map(IntArray::view).collect();
    let flag_views: Vec<Vec<FlagSlice<'_>>> = flag_holders
        .iter()
        .map(|wh| wh.iter().map(FlagArray::view).collect())
        .collect();

    let mut total = 0usize;
    for i in 0..n_chunks {
        let len = row_views[i].len();
        if conc_views[i].len() != len {
            return Err(PyValueError::new_err("chunk element lengths differ"));
        }
        for fv in &flag_views {
            if fv[i].len() != len {
                return Err(PyValueError::new_err("flag chunk element lengths differ"));
            }
        }
        total += len;
    }
    if total == 0 {
        return Ok(Vec::new());
    }

    struct BaseSeg<'a> {
        rows: &'a IntSlice<'a>,
        concs: &'a IntSlice<'a>,
        chunk_idx: usize,
        start: usize,
        end: usize,
    }

    type BaseBucket = (Vec<i32>, Vec<i64>, Vec<u64>);
    let buckets_vec: Result<Vec<BaseBucket>, String> = py.detach(|| {
        let mut segs: Vec<BaseSeg<'_>> = Vec::new();
        for c in 0..n_chunks {
            let n = row_views[c].len();
            let mut off = 0usize;
            while off < n {
                let end = (off + SEG_SIZE).min(n);
                segs.push(BaseSeg {
                    rows: &row_views[c],
                    concs: &conc_views[c],
                    chunk_idx: c,
                    start: off,
                    end,
                });
                off = end;
            }
        }
        let parallel = total >= PARALLEL_THRESHOLD && segs.len() > 1;
        let seg_bounds = |seg: &BaseSeg<'_>| -> (i64, i64) {
            let mut lo = seg.rows.get_i64(seg.start);
            let mut hi = lo;
            for pos in (seg.start + 1)..seg.end {
                let r = seg.rows.get_i64(pos);
                if r < lo {
                    lo = r;
                }
                if r > hi {
                    hi = r;
                }
            }
            (lo, hi)
        };
        let bounds: Vec<(i64, i64)> = if parallel {
            segs.par_iter().map(seg_bounds).collect()
        } else {
            segs.iter().map(seg_bounds).collect()
        };
        let mut min_row = bounds[0].0;
        let mut max_row = bounds[0].1;
        for &(lo, hi) in &bounds[1..] {
            if lo < min_row {
                min_row = lo;
            }
            if hi > max_row {
                max_row = hi;
            }
        }

        if min_row < i64::from(i32::MIN) || max_row > i64::from(i32::MAX) {
            return Err("row_id exceeds i32 range".to_string());
        }
        let span = u128::from(max_row.abs_diff(min_row)) + 1;
        let eff_buckets = (n_buckets as u128).min(span).max(1) as usize;
        let width = span.div_ceil(eff_buckets as u128).max(1);
        let bucket_of = |r: i64| -> usize {
            let b = (u128::from(r.abs_diff(min_row)) / width) as usize;
            b.min(eff_buckets - 1)
        };

        let count_seg = |seg: &BaseSeg<'_>| -> Vec<usize> {
            let mut h = vec![0usize; eff_buckets];
            for pos in seg.start..seg.end {
                h[bucket_of(seg.rows.get_i64(pos))] += 1;
            }
            h
        };
        let seg_hist: Vec<Vec<usize>> = if parallel {
            segs.par_iter().map(count_seg).collect()
        } else {
            segs.iter().map(count_seg).collect()
        };

        let mut bucket_totals = vec![0usize; eff_buckets];
        for h in &seg_hist {
            for b in 0..eff_buckets {
                bucket_totals[b] += h[b];
            }
        }

        let mut out_buckets: Vec<(Vec<i32>, Vec<i64>, Vec<u64>)> = bucket_totals
            .iter()
            .map(|&bt| (vec![0_i32; bt], vec![0_i64; bt], vec![0_u64; bt]))
            .collect();

        type MutTriple<'a> = (&'a mut [i32], &'a mut [i64], &'a mut [u64]);
        let mut seg_dests: Vec<Vec<MutTriple<'_>>> =
            (0..segs.len()).map(|_| Vec::with_capacity(eff_buckets)).collect();

        for (b, (br, bc, bm)) in out_buckets.iter_mut().enumerate() {
            let mut sr = br.as_mut_slice();
            let mut sc = bc.as_mut_slice();
            let mut sm = bm.as_mut_slice();
            for (s_idx, hist) in seg_hist.iter().enumerate() {
                let cnt = hist[b];
                let (hr, tr) = sr.split_at_mut(cnt);
                let (hc, tc) = sc.split_at_mut(cnt);
                let (hm, tm) = sm.split_at_mut(cnt);
                sr = tr;
                sc = tc;
                sm = tm;
                seg_dests[s_idx].push((hr, hc, hm));
            }
        }

        let scatter_seg = |(seg, mut dst): (&BaseSeg<'_>, Vec<MutTriple<'_>>)| {
            let mut cursors = vec![0usize; eff_buckets];
            let c_idx = seg.chunk_idx;
            for pos in seg.start..seg.end {
                let r = seg.rows.get_i64(pos);
                let b = bucket_of(r);
                let idx = cursors[b];
                cursors[b] = idx + 1;
                let mut mask = 0_u64;
                for (w, fv) in flag_views.iter().enumerate() {
                    if fv[c_idx].is_nonzero(pos) {
                        mask |= 1_u64 << w;
                    }
                }
                let (dr, dc, dm) = &mut dst[b];
                dr[idx] = r as i32;
                dc[idx] = seg.concs.get_i64(pos);
                dm[idx] = mask;
            }
        };

        if parallel {
            segs.par_iter()
                .zip(seg_dests.into_par_iter())
                .for_each(scatter_seg);
        } else {
            for item in segs.iter().zip(seg_dests.into_iter()) {
                scatter_seg(item);
            }
        }
        Ok(out_buckets)
    });

    let buckets_vec = buckets_vec.map_err(PyValueError::new_err)?;
    Ok(buckets_vec
        .into_iter()
        .filter(|(r, _, _)| !r.is_empty())
        .map(|(r, c, m)| {
            (
                PyArray1::from_vec(py, r),
                PyArray1::from_vec(py, c),
                PyArray1::from_vec(py, m),
            )
        })
        .collect())
}

type ExpandBucketOut<'py> = (
    Vec<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i64>>)>,
    Vec<Bound<'py, PyArray1<i64>>>,
);

type ExpandBucketRustOut = (Vec<(Vec<i32>, Vec<i64>)>, Vec<Vec<i64>>);

const EXPAND_DENSE_ARRAY_LIMIT: usize = 131_072;
const EXPAND_PARALLEL_MIN_N: usize = 25_000;
const EXPAND_LOCAL_COUNT_SPAN: u64 = 262_144;
const EXPAND_BITSET_MAX_BYTES: usize = 4_194_304;
const EXPAND_SLAB_CAP: usize = 16_384; // 64 KiB per u32 slab (< 128 KiB glibc mmap threshold)
const EXPAND_SMALL_SLAB_CAP: usize = 256;
const EXTRA_KEY_SENTINEL: u32 = u32::MAX;

struct U32Slabs {
    cur: Vec<u32>,
    full: Vec<Vec<u32>>,
    full_len: usize,
    slab_cap: usize,
}

impl U32Slabs {
    #[inline]
    fn new(slab_cap: usize) -> Self {
        Self {
            cur: Vec::new(),
            full: Vec::new(),
            full_len: 0,
            slab_cap,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.full_len + self.cur.len()
    }

    #[inline(always)]
    fn push(&mut self, v: u32) {
        if self.cur.len() == self.cur.capacity() {
            self.flush_cur();
        }
        self.cur.push(v);
    }

    #[cold]
    #[inline(never)]
    fn flush_cur(&mut self) {
        if !self.cur.is_empty() {
            self.full_len += self.cur.len();
            let old = std::mem::replace(&mut self.cur, Vec::with_capacity(self.slab_cap));
            self.full.push(old);
        } else {
            self.cur.reserve_exact(self.slab_cap);
        }
    }

    #[inline]
    fn extend_from_slice(&mut self, mut src: &[u32]) {
        while !src.is_empty() {
            if self.cur.len() == self.cur.capacity() {
                self.flush_cur();
            }
            let avail = self.cur.capacity() - self.cur.len();
            let take = avail.min(src.len());
            self.cur.extend_from_slice(&src[..take]);
            src = &src[take..];
        }
    }
}

#[inline]
fn sort_u32_dense(vals: &mut [u32], tmp: &mut Vec<u32>, n_dense: usize) {
    let n = vals.len();
    if n < 96 || n_dense > 131_072 {
        vals.sort_unstable();
        return;
    }
    tmp.resize(n, 0);
    // Pass 1: low 8 bits (256 bins, 1 KiB L1 stack histogram)
    let mut c0 = [0_u32; 256];
    for &v in vals.iter() {
        c0[(v & 0xFF) as usize] += 1;
    }
    let mut acc = 0_u32;
    for slot in &mut c0 {
        let cnt = *slot;
        *slot = acc;
        acc += cnt;
    }
    for &v in vals.iter() {
        let b = (v & 0xFF) as usize;
        let dst = c0[b] as usize;
        c0[b] = (dst + 1) as u32;
        tmp[dst] = v;
    }
    // Pass 2: bits 8..17 (at most 512 bins, 2 KiB L1 stack histogram)
    let hi_bins = n_dense.div_ceil(256).min(512);
    let mut c1 = [0_u32; 512];
    for &v in &tmp[..n] {
        c1[(v >> 8) as usize] += 1;
    }
    let mut acc1 = 0_u32;
    for slot in c1.iter_mut().take(hi_bins) {
        let cnt = *slot;
        *slot = acc1;
        acc1 += cnt;
    }
    for &v in &tmp[..n] {
        let b = (v >> 8) as usize;
        let dst = c1[b] as usize;
        c1[b] = (dst + 1) as u32;
        vals[dst] = v;
    }
}

struct BlockCompact {
    runs: Vec<Vec<(i32, u32)>>,
    keys: Vec<U32Slabs>,
    extra_keys: Vec<Vec<i64>>,
}

impl BlockCompact {
    fn new(total_windows: usize, slab_cap: usize) -> Self {
        Self {
            runs: (0..total_windows).map(|_| Vec::new()).collect(),
            keys: (0..total_windows).map(|_| U32Slabs::new(slab_cap)).collect(),
            extra_keys: (0..total_windows).map(|_| Vec::new()).collect(),
        }
    }
}

trait FlagMask: Copy + Default + Send + Sync + PartialEq {
    fn from_u64(v: u64) -> Self;
    fn to_u64(self) -> u64;
    fn bitor_assign(&mut self, rhs: Self);
    fn is_zero(self) -> bool;
}

impl FlagMask for u8 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as u8
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }

    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        *self |= rhs;
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
}

impl FlagMask for u64 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        self
    }

    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        *self |= rhs;
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
}

#[derive(Clone, Copy)]
struct ConceptPartItem {
    cid: i64,
    mask: u64,
    row_id: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpandSeenMode {
    DenseMask,
    DenseBitsets,
    HashOnly,
}

struct ConceptIndex {
    dense_to_orig: Vec<i64>,
    cid_to_dense: FxHashMap<i64, u32>,
    is_excl: Vec<bool>,
    anc_range: Vec<(u32, u32)>,
    anc_dense: Vec<u32>,
    extra_excl: FxHashSet<i64>,
}

impl ConceptIndex {
    fn build(
        desc_s: &[i64],
        off_s: &[i64],
        anc_s: &[i64],
        excl_s: Option<&[i64]>,
    ) -> Result<Self, String> {
        if desc_s.is_empty() {
            let extra_excl: FxHashSet<i64> = match excl_s {
                Some(es) => es.iter().copied().collect(),
                None => FxHashSet::default(),
            };
            return Ok(Self {
                dense_to_orig: Vec::new(),
                cid_to_dense: FxHashMap::default(),
                is_excl: Vec::new(),
                anc_range: Vec::new(),
                anc_dense: Vec::new(),
                extra_excl,
            });
        }
        if anc_s.len() > u32::MAX as usize {
            return Err("edge_ancestors exceeds u32 index range".to_string());
        }

        let mut dense_to_orig: Vec<i64> = Vec::with_capacity(desc_s.len() + anc_s.len());
        dense_to_orig.extend_from_slice(desc_s);
        dense_to_orig.extend_from_slice(anc_s);
        if dense_to_orig.len() >= 65_536 {
            dense_to_orig.par_sort_unstable();
        } else {
            dense_to_orig.sort_unstable();
        }
        dense_to_orig.dedup();
        if dense_to_orig.len() >= u32::MAX as usize {
            return Err("concept universe exceeds u32 index range".to_string());
        }
        let n_dense = dense_to_orig.len();

        let mut cid_to_dense: FxHashMap<i64, u32> =
            FxHashMap::with_capacity_and_hasher(n_dense, Default::default());
        for (idx, &cid) in dense_to_orig.iter().enumerate() {
            cid_to_dense.insert(cid, idx as u32);
        }

        let mut is_excl = vec![false; n_dense];
        let mut extra_excl: FxHashSet<i64> = FxHashSet::default();
        if let Some(es) = excl_s {
            for &e in es {
                if let Some(&d) = cid_to_dense.get(&e) {
                    is_excl[d as usize] = true;
                } else {
                    extra_excl.insert(e);
                }
            }
        }

        let mut anc_range = vec![(0_u32, 0_u32); n_dense];
        for (i, &d) in desc_s.iter().enumerate() {
            let dense_d = cid_to_dense[&d] as usize;
            anc_range[dense_d] = (off_s[i] as u32, off_s[i + 1] as u32);
        }

        let anc_dense: Vec<u32> = if anc_s.len() >= PARALLEL_THRESHOLD {
            anc_s.par_iter().map(|a| cid_to_dense[a]).collect()
        } else {
            anc_s.iter().map(|a| cid_to_dense[a]).collect()
        };

        Ok(Self {
            dense_to_orig,
            cid_to_dense,
            is_excl,
            anc_range,
            anc_dense,
            extra_excl,
        })
    }
}

struct ExpandWorkerState<M: FlagMask> {
    stamp: Vec<u16>,
    row_mask: Vec<M>,
    stamp_gen: u16,
    touched: Vec<u32>,
    radix_tmp: Vec<u32>,
    scratch_dense: Vec<(u32, M)>,
    extra_scratch: Vec<(i64, u64)>,
    seen_enc: Vec<u64>,
    seen_flags: Vec<M>,
    seen_bits: Vec<Vec<u64>>,
    extra_uniq: Vec<FxHashSet<i64>>,
    local_counts: Vec<u32>,
    local_order: Vec<u32>,
    local_groups: Vec<(i32, usize, usize)>,
    local_pairs: Vec<(i32, u32)>,
}

impl<M: FlagMask> ExpandWorkerState<M> {
    fn new(
        n_dense: usize,
        total_windows: usize,
        n_flags: usize,
        has_enclosing: bool,
        use_stamp_dedup: bool,
        seen_mode: ExpandSeenMode,
    ) -> Self {
        let bitset_words = n_dense.div_ceil(64);
        let (stamp, row_mask) = if use_stamp_dedup {
            (vec![0_u16; n_dense], vec![M::default(); n_dense])
        } else {
            (Vec::new(), Vec::new())
        };
        let (seen_enc, seen_flags, seen_bits) = match seen_mode {
            ExpandSeenMode::DenseMask => (
                if has_enclosing {
                    vec![0_u64; bitset_words]
                } else {
                    Vec::new()
                },
                if n_flags > 0 {
                    vec![M::default(); n_dense]
                } else {
                    Vec::new()
                },
                Vec::new(),
            ),
            ExpandSeenMode::DenseBitsets => (
                Vec::new(),
                Vec::new(),
                (0..total_windows).map(|_| vec![0_u64; bitset_words]).collect(),
            ),
            ExpandSeenMode::HashOnly => (Vec::new(), Vec::new(), Vec::new()),
        };
        Self {
            stamp,
            row_mask,
            stamp_gen: 0,
            touched: Vec::with_capacity(256),
            radix_tmp: Vec::new(),
            scratch_dense: Vec::new(),
            extra_scratch: Vec::new(),
            seen_enc,
            seen_flags,
            seen_bits,
            extra_uniq: (0..total_windows).map(|_| FxHashSet::default()).collect(),
            local_counts: Vec::new(),
            local_order: Vec::new(),
            local_groups: Vec::new(),
            local_pairs: Vec::new(),
        }
    }

    #[inline]
    fn dedup_extra_scratch(&mut self) {
        self.extra_scratch.sort_unstable_by_key(|&(k, _)| k);
        let mut write = 0usize;
        let mut i = 0usize;
        while i < self.extra_scratch.len() {
            let key = self.extra_scratch[i].0;
            let mut agg = self.extra_scratch[i].1;
            let mut j = i + 1;
            while j < self.extra_scratch.len() && self.extra_scratch[j].0 == key {
                agg |= self.extra_scratch[j].1;
                j += 1;
            }
            self.extra_scratch[write] = (key, agg);
            write += 1;
            i = j;
        }
        self.extra_scratch.truncate(write);
    }

    #[inline]
    fn dedup_dense_scratch(&mut self) {
        self.scratch_dense.sort_unstable_by_key(|&(d, _)| d);
        let mut write = 0usize;
        let mut i = 0usize;
        while i < self.scratch_dense.len() {
            let d = self.scratch_dense[i].0;
            let mut agg = self.scratch_dense[i].1;
            let mut j = i + 1;
            while j < self.scratch_dense.len() && self.scratch_dense[j].0 == d {
                agg.bitor_assign(self.scratch_dense[j].1);
                j += 1;
            }
            self.scratch_dense[write] = (d, agg);
            write += 1;
            i = j;
        }
        self.scratch_dense.truncate(write);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_extra_entry(
        &mut self,
        key: i64,
        agg_u64: u64,
        has_enclosing: bool,
        win_off: usize,
        out: &mut BlockCompact,
    ) {
        if has_enclosing {
            out.keys[0].push(EXTRA_KEY_SENTINEL);
            out.extra_keys[0].push(key);
            self.extra_uniq[0].insert(key);
        }
        let mut rem = agg_u64;
        while rem != 0 {
            let b = rem.trailing_zeros() as usize;
            let w = win_off + b;
            out.keys[w].push(EXTRA_KEY_SENTINEL);
            out.extra_keys[w].push(key);
            self.extra_uniq[w].insert(key);
            rem &= rem - 1;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_dense_entry(
        &mut self,
        d: u32,
        agg: M,
        index: &ConceptIndex,
        has_enclosing: bool,
        win_off: usize,
        seen_mode: ExpandSeenMode,
        out: &mut BlockCompact,
    ) {
        let du = d as usize;
        match seen_mode {
            ExpandSeenMode::DenseMask => {
                if has_enclosing {
                    out.keys[0].push(d);
                    self.seen_enc[du >> 6] |= 1_u64 << (du & 63);
                }
                if !agg.is_zero() {
                    self.seen_flags[du].bitor_assign(agg);
                    let mut rem = agg.to_u64();
                    while rem != 0 {
                        let b = rem.trailing_zeros() as usize;
                        let w = win_off + b;
                        out.keys[w].push(d);
                        rem &= rem - 1;
                    }
                }
            }
            ExpandSeenMode::DenseBitsets => {
                let word = du >> 6;
                let bit = 1_u64 << (du & 63);
                if has_enclosing {
                    out.keys[0].push(d);
                    self.seen_bits[0][word] |= bit;
                }
                let mut rem = agg.to_u64();
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    let w = win_off + b;
                    out.keys[w].push(d);
                    self.seen_bits[w][word] |= bit;
                    rem &= rem - 1;
                }
            }
            ExpandSeenMode::HashOnly => {
                let key = index.dense_to_orig[du];
                if has_enclosing {
                    out.keys[0].push(d);
                    self.extra_uniq[0].insert(key);
                }
                let mut rem = agg.to_u64();
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    let w = win_off + b;
                    out.keys[w].push(d);
                    self.extra_uniq[w].insert(key);
                    rem &= rem - 1;
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_row_stamp(
        &mut self,
        row_id: i32,
        index: &ConceptIndex,
        has_enclosing: bool,
        n_flags: usize,
        win_off: usize,
        out: &mut BlockCompact,
    ) {
        if self.touched.is_empty() && self.extra_scratch.is_empty() {
            return;
        }
        sort_u32_dense(&mut self.touched, &mut self.radix_tmp, index.dense_to_orig.len());
        if self.extra_scratch.is_empty() {
            let k = self.touched.len();
            if has_enclosing {
                out.keys[0].extend_from_slice(&self.touched);
                out.runs[0].push((row_id, k as u32));
            }
            match n_flags {
                0 => {
                    if has_enclosing {
                        for &d in &self.touched {
                            let du = d as usize;
                            self.seen_enc[du >> 6] |= 1_u64 << (du & 63);
                        }
                    }
                }
                1 => {
                    let k0 = &mut out.keys[win_off];
                    let s0 = k0.len();
                    if has_enclosing {
                        for &d in &self.touched {
                            let du = d as usize;
                            self.seen_enc[du >> 6] |= 1_u64 << (du & 63);
                            let agg = self.row_mask[du];
                            if !agg.is_zero() {
                                self.seen_flags[du].bitor_assign(agg);
                                k0.push(d);
                            }
                        }
                    } else {
                        for &d in &self.touched {
                            let du = d as usize;
                            let agg = self.row_mask[du];
                            if !agg.is_zero() {
                                self.seen_flags[du].bitor_assign(agg);
                                k0.push(d);
                            }
                        }
                    }
                    let c0 = k0.len() - s0;
                    if c0 > 0 {
                        out.runs[win_off].push((row_id, c0 as u32));
                    }
                }
                2 => {
                    let (left, right) = out.keys[win_off..win_off + 2].split_at_mut(1);
                    let k0 = &mut left[0];
                    let k1 = &mut right[0];
                    let s0 = k0.len();
                    let s1 = k1.len();
                    if has_enclosing {
                        for &d in &self.touched {
                            let du = d as usize;
                            self.seen_enc[du >> 6] |= 1_u64 << (du & 63);
                            let agg = self.row_mask[du];
                            if !agg.is_zero() {
                                self.seen_flags[du].bitor_assign(agg);
                                let bits = agg.to_u64();
                                if (bits & 1) != 0 {
                                    k0.push(d);
                                }
                                if (bits & 2) != 0 {
                                    k1.push(d);
                                }
                            }
                        }
                    } else {
                        for &d in &self.touched {
                            let du = d as usize;
                            let agg = self.row_mask[du];
                            if !agg.is_zero() {
                                self.seen_flags[du].bitor_assign(agg);
                                let bits = agg.to_u64();
                                if (bits & 1) != 0 {
                                    k0.push(d);
                                }
                                if (bits & 2) != 0 {
                                    k1.push(d);
                                }
                            }
                        }
                    }
                    let c0 = k0.len() - s0;
                    if c0 > 0 {
                        out.runs[win_off].push((row_id, c0 as u32));
                    }
                    let c1 = k1.len() - s1;
                    if c1 > 0 {
                        out.runs[win_off + 1].push((row_id, c1 as u32));
                    }
                }
                _ => {
                    let mut starts = [0usize; 64];
                    for (b, slot) in starts.iter_mut().enumerate().take(n_flags) {
                        *slot = out.keys[win_off + b].len();
                    }
                    if has_enclosing {
                        for &d in &self.touched {
                            let du = d as usize;
                            self.seen_enc[du >> 6] |= 1_u64 << (du & 63);
                            let agg = self.row_mask[du];
                            if !agg.is_zero() {
                                self.seen_flags[du].bitor_assign(agg);
                                let mut rem = agg.to_u64();
                                while rem != 0 {
                                    let b = rem.trailing_zeros() as usize;
                                    out.keys[win_off + b].push(d);
                                    rem &= rem - 1;
                                }
                            }
                        }
                    } else {
                        for &d in &self.touched {
                            let du = d as usize;
                            let agg = self.row_mask[du];
                            if !agg.is_zero() {
                                self.seen_flags[du].bitor_assign(agg);
                                let mut rem = agg.to_u64();
                                while rem != 0 {
                                    let b = rem.trailing_zeros() as usize;
                                    out.keys[win_off + b].push(d);
                                    rem &= rem - 1;
                                }
                            }
                        }
                    }
                    for (b, &st_len) in starts.iter().enumerate().take(n_flags) {
                        let w = win_off + b;
                        let delta = out.keys[w].len() - st_len;
                        if delta > 0 {
                            out.runs[w].push((row_id, delta as u32));
                        }
                    }
                }
            }
            return;
        }

        let total_windows = out.keys.len();
        let mut starts = [0usize; 65];
        for (w, slot) in starts.iter_mut().enumerate().take(total_windows) {
            *slot = out.keys[w].len();
        }
        self.dedup_extra_scratch();
        let mut ti = 0usize;
        let mut ei = 0usize;
        while ti < self.touched.len() || ei < self.extra_scratch.len() {
            let take_dense = ei == self.extra_scratch.len()
                || (ti < self.touched.len()
                    && index.dense_to_orig[self.touched[ti] as usize] < self.extra_scratch[ei].0);
            if take_dense {
                let d = self.touched[ti];
                let agg = self.row_mask[d as usize];
                self.emit_dense_entry(
                    d,
                    agg,
                    index,
                    has_enclosing,
                    win_off,
                    ExpandSeenMode::DenseMask,
                    out,
                );
                ti += 1;
            } else {
                let (key, agg_u64) = self.extra_scratch[ei];
                self.emit_extra_entry(key, agg_u64, has_enclosing, win_off, out);
                ei += 1;
            }
        }
        for (w, &st_len) in starts.iter().enumerate().take(total_windows) {
            let delta = out.keys[w].len() - st_len;
            if delta > 0 {
                out.runs[w].push((row_id, delta as u32));
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_row_sort(
        &mut self,
        row_id: i32,
        index: &ConceptIndex,
        has_enclosing: bool,
        win_off: usize,
        seen_mode: ExpandSeenMode,
        out: &mut BlockCompact,
    ) {
        if self.scratch_dense.is_empty() && self.extra_scratch.is_empty() {
            return;
        }
        if !self.scratch_dense.is_empty() {
            self.dedup_dense_scratch();
        }
        if !self.extra_scratch.is_empty() {
            self.dedup_extra_scratch();
        }
        let total_windows = out.keys.len();
        let mut starts = [0usize; 65];
        for (w, slot) in starts.iter_mut().enumerate().take(total_windows) {
            *slot = out.keys[w].len();
        }
        let mut ti = 0usize;
        let mut ei = 0usize;
        while ti < self.scratch_dense.len() || ei < self.extra_scratch.len() {
            let take_dense = ei == self.extra_scratch.len()
                || (ti < self.scratch_dense.len()
                    && index.dense_to_orig[self.scratch_dense[ti].0 as usize]
                        < self.extra_scratch[ei].0);
            if take_dense {
                let (d, agg) = self.scratch_dense[ti];
                self.emit_dense_entry(d, agg, index, has_enclosing, win_off, seen_mode, out);
                ti += 1;
            } else {
                let (key, agg_u64) = self.extra_scratch[ei];
                self.emit_extra_entry(key, agg_u64, has_enclosing, win_off, out);
                ei += 1;
            }
        }
        for (w, &st_len) in starts.iter().enumerate().take(total_windows) {
            let delta = out.keys[w].len() - st_len;
            if delta > 0 {
                out.runs[w].push((row_id, delta as u32));
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn process_row_iter<I>(
        &mut self,
        row_id: i32,
        iter: I,
        index: &ConceptIndex,
        valid_flag_mask: u64,
        has_enclosing: bool,
        n_flags: usize,
        win_off: usize,
        use_stamp_dedup: bool,
        seen_mode: ExpandSeenMode,
        out: &mut BlockCompact,
    ) where
        I: Iterator<Item = (i64, u64)>,
    {
        let has_dense = !index.dense_to_orig.is_empty();
        if use_stamp_dedup {
            self.stamp_gen = self.stamp_gen.wrapping_add(1);
            if self.stamp_gen == 0 {
                self.stamp.fill(0);
                self.stamp_gen = 1;
            }
            let g = self.stamp_gen;
            self.touched.clear();
            self.extra_scratch.clear();
            for (cid, raw_mask) in iter {
                let mask_u64 = raw_mask & valid_flag_mask;
                if !has_enclosing && mask_u64 == 0 {
                    continue;
                }
                let mask_m = M::from_u64(mask_u64);
                if let Some(&d) = index.cid_to_dense.get(&cid) {
                    let du = d as usize;
                    if !index.is_excl[du] {
                        if self.stamp[du] != g {
                            self.stamp[du] = g;
                            self.row_mask[du] = mask_m;
                            self.touched.push(d);
                        } else {
                            self.row_mask[du].bitor_assign(mask_m);
                        }
                    }
                    let (e0, e1) = index.anc_range[du];
                    for &anc_d in &index.anc_dense[e0 as usize..e1 as usize] {
                        let au = anc_d as usize;
                        if self.stamp[au] != g {
                            self.stamp[au] = g;
                            self.row_mask[au] = mask_m;
                            self.touched.push(anc_d);
                        } else {
                            self.row_mask[au].bitor_assign(mask_m);
                        }
                    }
                } else if index.extra_excl.is_empty() || !index.extra_excl.contains(&cid) {
                    self.extra_scratch.push((cid, mask_u64));
                }
            }
            self.finish_row_stamp(row_id, index, has_enclosing, n_flags, win_off, out);
        } else {
            self.scratch_dense.clear();
            self.extra_scratch.clear();
            for (cid, raw_mask) in iter {
                let mask_u64 = raw_mask & valid_flag_mask;
                if !has_enclosing && mask_u64 == 0 {
                    continue;
                }
                if has_dense {
                    if let Some(&d) = index.cid_to_dense.get(&cid) {
                        let du = d as usize;
                        let mask_m = M::from_u64(mask_u64);
                        if !index.is_excl[du] {
                            self.scratch_dense.push((d, mask_m));
                        }
                        let (e0, e1) = index.anc_range[du];
                        for &anc_d in &index.anc_dense[e0 as usize..e1 as usize] {
                            self.scratch_dense.push((anc_d, mask_m));
                        }
                        continue;
                    }
                }
                if index.extra_excl.is_empty() || !index.extra_excl.contains(&cid) {
                    self.extra_scratch.push((cid, mask_u64));
                }
            }
            self.finish_row_sort(row_id, index, has_enclosing, win_off, seen_mode, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_part_items(
        &mut self,
        entries: &[ConceptPartItem],
        index: &ConceptIndex,
        valid_flag_mask: u64,
        total_windows: usize,
        n_flags: usize,
        has_enclosing: bool,
        win_off: usize,
        use_stamp_dedup: bool,
        seen_mode: ExpandSeenMode,
        slab_cap: usize,
    ) -> BlockCompact {
        let mut out = BlockCompact::new(total_windows, slab_cap);
        if entries.is_empty() {
            return out;
        }

        let mut p_min = i64::from(entries[0].row_id);
        let mut p_max = p_min;
        for e in &entries[1..] {
            let r = i64::from(e.row_id);
            if r < p_min {
                p_min = r;
            }
            if r > p_max {
                p_max = r;
            }
        }
        let p_span = p_max.abs_diff(p_min);
        if p_span == 0 {
            self.process_row_iter(
                p_min as i32,
                entries.iter().map(|e| (e.cid, e.mask)),
                index,
                valid_flag_mask,
                has_enclosing,
                n_flags,
                win_off,
                use_stamp_dedup,
                seen_mode,
                &mut out,
            );
            return out;
        }

        if p_span <= EXPAND_LOCAL_COUNT_SPAN && entries.len() <= u32::MAX as usize {
            let span = (p_span + 1) as usize;
            self.local_counts.clear();
            self.local_counts.resize(span, 0);
            for e in entries {
                let lr = i64::from(e.row_id).abs_diff(p_min) as usize;
                self.local_counts[lr] += 1;
            }
            self.local_groups.clear();
            let mut acc = 0usize;
            for lr in 0..span {
                let cnt = self.local_counts[lr] as usize;
                self.local_counts[lr] = acc as u32;
                if cnt > 0 {
                    self.local_groups
                        .push(((p_min + lr as i64) as i32, acc, acc + cnt));
                    acc += cnt;
                }
            }
            self.local_order.resize(entries.len(), 0);
            for (idx, e) in entries.iter().enumerate() {
                let lr = i64::from(e.row_id).abs_diff(p_min) as usize;
                let dst = self.local_counts[lr] as usize;
                self.local_counts[lr] = (dst + 1) as u32;
                self.local_order[dst] = idx as u32;
            }
            let groups = std::mem::take(&mut self.local_groups);
            let order = std::mem::take(&mut self.local_order);
            for &(row_id, gs, ge) in &groups {
                self.process_row_iter(
                    row_id,
                    order[gs..ge].iter().map(|&idx| {
                        let e = entries[idx as usize];
                        (e.cid, e.mask)
                    }),
                    index,
                    valid_flag_mask,
                    has_enclosing,
                    n_flags,
                    win_off,
                    use_stamp_dedup,
                    seen_mode,
                    &mut out,
                );
            }
            self.local_groups = groups;
            self.local_order = order;
        } else {
            self.local_pairs.clear();
            self.local_pairs.reserve(entries.len());
            for (idx, e) in entries.iter().enumerate() {
                self.local_pairs.push((e.row_id, idx as u32));
            }
            self.local_pairs.sort_unstable_by_key(|&(r, _)| r);
            let pairs = std::mem::take(&mut self.local_pairs);
            let mut i = 0usize;
            while i < pairs.len() {
                let row_id = pairs[i].0;
                let s = i;
                while i < pairs.len() && pairs[i].0 == row_id {
                    i += 1;
                }
                self.process_row_iter(
                    row_id,
                    pairs[s..i].iter().map(|&(_, idx)| {
                        let e = entries[idx as usize];
                        (e.cid, e.mask)
                    }),
                    index,
                    valid_flag_mask,
                    has_enclosing,
                    n_flags,
                    win_off,
                    use_stamp_dedup,
                    seen_mode,
                    &mut out,
                );
            }
            self.local_pairs = pairs;
        }

        out
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_concept_bucket_typed<M: FlagMask>(
    row_v: &IntSlice<'_>,
    conc_v: &IntSlice<'_>,
    mask_s: &[u64],
    index: &ConceptIndex,
    n_flags: usize,
    has_enclosing: bool,
    dense_array_limit: usize,
) -> Result<ExpandBucketRustOut, String> {
    let n = row_v.len();
    let total_windows = usize::from(has_enclosing) + n_flags;
    let win_off = usize::from(has_enclosing);
    let valid_flag_mask = if n_flags == 64 {
        u64::MAX
    } else {
        (1_u64 << n_flags) - 1
    };
    let slab_cap = if n < 4_096 {
        EXPAND_SMALL_SLAB_CAP
    } else {
        EXPAND_SLAB_CAP
    };

    let n_dense = index.dense_to_orig.len();
    let use_stamp_dedup = n_dense > 0 && n_dense <= dense_array_limit;
    let seen_mode = if use_stamp_dedup {
        ExpandSeenMode::DenseMask
    } else if n_dense > 0
        && total_windows.saturating_mul(n_dense.div_ceil(8)) <= EXPAND_BITSET_MAX_BYTES
    {
        ExpandSeenMode::DenseBitsets
    } else {
        ExpandSeenMode::HashOnly
    };

    // Parallel min/max row_id scan for large buckets
    let (min_row, max_row) = if n >= EXPAND_PARALLEL_MIN_N {
        let seg_len = (n / (rayon::current_num_threads() * 2).clamp(4, 128)).max(16_384);
        let n_segs = n.div_ceil(seg_len);
        (0..n_segs)
            .into_par_iter()
            .map(|s| {
                let lo_i = s * seg_len;
                let hi_i = (lo_i + seg_len).min(n);
                let mut lo = row_v.get_i64(lo_i);
                let mut hi = lo;
                for pos in (lo_i + 1)..hi_i {
                    let r = row_v.get_i64(pos);
                    if r < lo {
                        lo = r;
                    }
                    if r > hi {
                        hi = r;
                    }
                }
                (lo, hi)
            })
            .reduce(
                || (i64::MAX, i64::MIN),
                |(lo1, hi1), (lo2, hi2)| (lo1.min(lo2), hi1.max(hi2)),
            )
    } else {
        let mut lo = row_v.get_i64(0);
        let mut hi = lo;
        for pos in 1..n {
            let r = row_v.get_i64(pos);
            if r < lo {
                lo = r;
            }
            if r > hi {
                hi = r;
            }
        }
        (lo, hi)
    };

    if min_row < i64::from(i32::MIN) || max_row > i64::from(i32::MAX) {
        return Err("row_id exceeds i32 range".to_string());
    }

    let row_span = max_row.abs_diff(min_row);
    let worker_pool: std::sync::Mutex<Vec<ExpandWorkerState<M>>> =
        std::sync::Mutex::new(Vec::new());
    let make_worker = || {
        ExpandWorkerState::<M>::new(
            n_dense,
            total_windows,
            n_flags,
            has_enclosing,
            use_stamp_dedup,
            seen_mode,
        )
    };

    let block_res: Vec<BlockCompact> = if n >= EXPAND_PARALLEL_MIN_N
        && row_span > 0
        && row_span <= SORT_MAX_ROW_SPAN as u64
    {
        // Two-level parallel coarse row-range partition into ONE flat buffer (avoids concurrent munmap)
        let max_parts = (rayon::current_num_threads() * 2).clamp(8, 128);
        let n_parts = max_parts
            .min((row_span + 1) as usize)
            .min((n / 4_096).max(1))
            .max(1);
        let span_u64 = row_span + 1;
        let width = span_u64.div_ceil(n_parts as u64).max(1);
        let part_of = |r: i64| -> usize {
            ((r.abs_diff(min_row) / width) as usize).min(n_parts - 1)
        };

        let n_segs = (n / 16_384).clamp(1, max_parts);
        let seg_len = n.div_ceil(n_segs);
        let seg_ranges: Vec<(usize, usize)> = (0..n_segs)
            .map(|s| {
                let lo = s * seg_len;
                let hi = (lo + seg_len).min(n);
                (lo, hi)
            })
            .filter(|&(lo, hi)| lo < hi)
            .collect();

        let seg_hist: Vec<Vec<usize>> = seg_ranges
            .par_iter()
            .map(|&(lo, hi)| {
                let mut h = vec![0usize; n_parts];
                if has_enclosing {
                    for pos in lo..hi {
                        h[part_of(row_v.get_i64(pos))] += 1;
                    }
                } else {
                    for pos in lo..hi {
                        if (mask_s[pos] & valid_flag_mask) != 0 {
                            h[part_of(row_v.get_i64(pos))] += 1;
                        }
                    }
                }
                h
            })
            .collect();

        let mut part_totals = vec![0usize; n_parts];
        for h in &seg_hist {
            for p in 0..n_parts {
                part_totals[p] += h[p];
            }
        }
        let total_kept: usize = part_totals.iter().sum();

        let dummy_item = ConceptPartItem {
            cid: 0,
            mask: 0,
            row_id: 0,
        };
        let mut parts_buf: Vec<ConceptPartItem> = vec![dummy_item; total_kept];
        let mut part_offsets: Vec<(usize, usize)> = Vec::with_capacity(n_parts);
        let mut seg_dests: Vec<Vec<&mut [ConceptPartItem]>> = (0..seg_ranges.len())
            .map(|_| Vec::with_capacity(n_parts))
            .collect();

        {
            let mut cursor_off = 0usize;
            let mut rem_slice = parts_buf.as_mut_slice();
            for (p, &pt) in part_totals.iter().enumerate() {
                part_offsets.push((cursor_off, cursor_off + pt));
                cursor_off += pt;
                let (mut part_slice, next_rem) = rem_slice.split_at_mut(pt);
                rem_slice = next_rem;
                for (s_idx, hist) in seg_hist.iter().enumerate() {
                    let (head, tail) = part_slice.split_at_mut(hist[p]);
                    part_slice = tail;
                    seg_dests[s_idx].push(head);
                }
            }
        }

        seg_ranges
            .par_iter()
            .zip(seg_dests.into_par_iter())
            .for_each(|(&(lo, hi), mut dsts)| {
                let mut cursors = vec![0usize; n_parts];
                if has_enclosing {
                    for (offset, &raw_m) in mask_s[lo..hi].iter().enumerate() {
                        let pos = lo + offset;
                        let r = row_v.get_i64(pos);
                        let p = part_of(r);
                        let dst_i = cursors[p];
                        cursors[p] = dst_i + 1;
                        dsts[p][dst_i] = ConceptPartItem {
                            cid: conc_v.get_i64(pos),
                            mask: raw_m & valid_flag_mask,
                            row_id: r as i32,
                        };
                    }
                } else {
                    for (offset, &raw_m) in mask_s[lo..hi].iter().enumerate() {
                        let m = raw_m & valid_flag_mask;
                        if m == 0 {
                            continue;
                        }
                        let pos = lo + offset;
                        let r = row_v.get_i64(pos);
                        let p = part_of(r);
                        let dst_i = cursors[p];
                        cursors[p] = dst_i + 1;
                        dsts[p][dst_i] = ConceptPartItem {
                            cid: conc_v.get_i64(pos),
                            mask: m,
                            row_id: r as i32,
                        };
                    }
                }
            });

        let blocks: Vec<BlockCompact> = part_offsets
            .par_iter()
            .map(|&(ps, pe)| {
                let mut st = worker_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pop()
                    .unwrap_or_else(make_worker);
                let out = st.expand_part_items(
                    &parts_buf[ps..pe],
                    index,
                    valid_flag_mask,
                    total_windows,
                    n_flags,
                    has_enclosing,
                    win_off,
                    use_stamp_dedup,
                    seen_mode,
                    slab_cap,
                );
                worker_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(st);
                out
            })
            .collect();
        drop(parts_buf);
        blocks
    } else {
        // Serial path for small buckets / single row_id, or par_sort fallback when row_span > SORT_MAX_ROW_SPAN
        let mut order: Vec<usize> = vec![0usize; n];
        let mut groups: Vec<(i32, usize, usize)> = Vec::new();
        if row_span == 0 {
            for (pos, slot) in order.iter_mut().enumerate() {
                *slot = pos;
            }
            groups.push((min_row as i32, 0, n));
        } else if row_span <= SORT_MAX_ROW_SPAN as u64 {
            let span = (row_span + 1) as usize;
            let mut counts = vec![0usize; span];
            for pos in 0..n {
                counts[row_v.get_i64(pos).abs_diff(min_row) as usize] += 1;
            }
            let mut acc = 0usize;
            for (lr, slot) in counts.iter_mut().enumerate() {
                let cnt = *slot;
                *slot = acc;
                if cnt > 0 {
                    groups.push(((min_row + lr as i64) as i32, acc, acc + cnt));
                    acc += cnt;
                }
            }
            for pos in 0..n {
                let lr = row_v.get_i64(pos).abs_diff(min_row) as usize;
                let dst = counts[lr];
                counts[lr] = dst + 1;
                order[dst] = pos;
            }
        } else {
            let mut pairs: Vec<(i64, usize)> = (0..n).map(|p| (row_v.get_i64(p), p)).collect();
            pairs.par_sort_unstable_by_key(|&(r, _)| r);
            let mut i = 0usize;
            while i < n {
                let r = pairs[i].0;
                let s = i;
                while i < n && pairs[i].0 == r {
                    order[i] = pairs[i].1;
                    i += 1;
                }
                groups.push((r as i32, s, i));
            }
        }

        let run_group_slice = |group_slice: &[(i32, usize, usize)]| {
            let mut st = worker_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .unwrap_or_else(make_worker);
            let mut out = BlockCompact::new(total_windows, slab_cap);
            for &(row_id, gs, ge) in group_slice {
                st.process_row_iter(
                    row_id,
                    order[gs..ge]
                        .iter()
                        .map(|&pos| (conc_v.get_i64(pos), mask_s[pos])),
                    index,
                    valid_flag_mask,
                    has_enclosing,
                    n_flags,
                    win_off,
                    use_stamp_dedup,
                    seen_mode,
                    &mut out,
                );
            }
            worker_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(st);
            out
        };

        if n >= EXPAND_PARALLEL_MIN_N && groups.len() > 1 {
            let target_blocks = (rayon::current_num_threads() * 2).clamp(16, 128);
            let block_len = groups.len().div_ceil(target_blocks).max(1);
            let blocks: Vec<&[(i32, usize, usize)]> = groups.chunks(block_len).collect();
            blocks.into_par_iter().map(run_group_slice).collect()
        } else {
            vec![run_group_slice(&groups)]
        }
    };

    // Materialize compact blocks into final (out_rows, out_keys) in parallel
    let mut total_emitted = 0usize;
    let mut out_rows_all: Vec<Vec<i32>> = Vec::with_capacity(total_windows);
    let mut out_keys_all: Vec<Vec<i64>> = Vec::with_capacity(total_windows);
    for w in 0..total_windows {
        let cap: usize = block_res.iter().map(|b| b.keys[w].len()).sum();
        total_emitted += cap;
        out_rows_all.push(vec![0_i32; cap]);
        out_keys_all.push(vec![0_i64; cap]);
    }

    type WinMutPair<'a> = (&'a mut [i32], &'a mut [i64]);
    let mut block_dsts: Vec<Vec<WinMutPair<'_>>> = (0..block_res.len())
        .map(|_| Vec::with_capacity(total_windows))
        .collect();
    for (w, (or, ok)) in out_rows_all
        .iter_mut()
        .zip(out_keys_all.iter_mut())
        .enumerate()
    {
        let mut sr = or.as_mut_slice();
        let mut sk = ok.as_mut_slice();
        for (b_idx, b) in block_res.iter().enumerate() {
            let len = b.keys[w].len();
            let (hr, tr) = sr.split_at_mut(len);
            let (hk, tk) = sk.split_at_mut(len);
            sr = tr;
            sk = tk;
            block_dsts[b_idx].push((hr, hk));
        }
    }

    let dense_to_orig = &index.dense_to_orig;
    let materialize_block = |(block, dsts): (BlockCompact, Vec<WinMutPair<'_>>)| {
        for (((runs_w, keys_w), extra_w), (dst_r, dst_k)) in block
            .runs
            .into_iter()
            .zip(block.keys)
            .zip(block.extra_keys)
            .zip(dsts)
        {
            if dst_r.is_empty() {
                continue;
            }
            let mut r_off = 0usize;
            for (row_id, cnt) in runs_w {
                let c = cnt as usize;
                dst_r[r_off..r_off + c].fill(row_id);
                r_off += c;
            }
            let mut k_off = 0usize;
            if extra_w.is_empty() {
                for chunk in keys_w.full.into_iter().chain(std::iter::once(keys_w.cur)) {
                    let len = chunk.len();
                    let dst_slice = &mut dst_k[k_off..k_off + len];
                    for (dst, &d) in dst_slice.iter_mut().zip(chunk.iter()) {
                        *dst = dense_to_orig[d as usize];
                    }
                    k_off += len;
                }
            } else {
                let mut e_idx = 0usize;
                for chunk in keys_w.full.into_iter().chain(std::iter::once(keys_w.cur)) {
                    let len = chunk.len();
                    let dst_slice = &mut dst_k[k_off..k_off + len];
                    for (dst, &d) in dst_slice.iter_mut().zip(chunk.iter()) {
                        if d != EXTRA_KEY_SENTINEL {
                            *dst = dense_to_orig[d as usize];
                        } else {
                            *dst = extra_w[e_idx];
                            e_idx += 1;
                        }
                    }
                    k_off += len;
                }
            }
        }
    };

    if total_emitted >= 32_768 && block_res.len() > 1 {
        block_res
            .into_par_iter()
            .zip(block_dsts.into_par_iter())
            .for_each(materialize_block);
    } else {
        for item in block_res.into_iter().zip(block_dsts.into_iter()) {
            materialize_block(item);
        }
    }

    let win_pairs: Vec<(Vec<i32>, Vec<i64>)> = out_rows_all.into_iter().zip(out_keys_all).collect();

    // Merge worker uniqueness structures into sorted win_uniqs
    let mut states = worker_pool.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut win_uniqs: Vec<Vec<i64>> = (0..total_windows).map(|_| Vec::new()).collect();
    match seen_mode {
        ExpandSeenMode::DenseMask => {
            if !states.is_empty() {
                if has_enclosing {
                    let mut merged_enc = std::mem::take(&mut states[0].seen_enc);
                    for st in &states[1..] {
                        for (dst, &src) in merged_enc.iter_mut().zip(st.seen_enc.iter()) {
                            *dst |= src;
                        }
                    }
                    for (word_idx, &w_bits) in merged_enc.iter().enumerate() {
                        let mut rem = w_bits;
                        let base = word_idx << 6;
                        while rem != 0 {
                            let bit = rem.trailing_zeros() as usize;
                            win_uniqs[0].push(index.dense_to_orig[base + bit]);
                            rem &= rem - 1;
                        }
                    }
                }
                if n_flags > 0 {
                    let mut merged_flags = std::mem::take(&mut states[0].seen_flags);
                    for st in &states[1..] {
                        for (dst, &src) in merged_flags.iter_mut().zip(st.seen_flags.iter()) {
                            dst.bitor_assign(src);
                        }
                    }
                    for (d, &m) in merged_flags.iter().enumerate() {
                        let mut rem = m.to_u64();
                        if rem != 0 {
                            let key = index.dense_to_orig[d];
                            while rem != 0 {
                                let b = rem.trailing_zeros() as usize;
                                win_uniqs[win_off + b].push(key);
                                rem &= rem - 1;
                            }
                        }
                    }
                }
            }
        }
        ExpandSeenMode::DenseBitsets => {
            if !states.is_empty() {
                for (w, u_vec) in win_uniqs.iter_mut().enumerate() {
                    let mut merged = std::mem::take(&mut states[0].seen_bits[w]);
                    for st in &states[1..] {
                        for (dst, &src) in merged.iter_mut().zip(st.seen_bits[w].iter()) {
                            *dst |= src;
                        }
                    }
                    for (word_idx, &w_bits) in merged.iter().enumerate() {
                        let mut rem = w_bits;
                        let base = word_idx << 6;
                        while rem != 0 {
                            let bit = rem.trailing_zeros() as usize;
                            u_vec.push(index.dense_to_orig[base + bit]);
                            rem &= rem - 1;
                        }
                    }
                }
            }
        }
        ExpandSeenMode::HashOnly => {}
    }

    for (w, u_vec) in win_uniqs.iter_mut().enumerate() {
        let non_empty_cnt = states.iter().filter(|st| !st.extra_uniq[w].is_empty()).count();
        if non_empty_cnt == 1 {
            if let Some(st) = states.iter().find(|st| !st.extra_uniq[w].is_empty()) {
                u_vec.extend(st.extra_uniq[w].iter().copied());
                u_vec.sort_unstable();
            }
        } else if non_empty_cnt > 1 {
            let mut merged_extra: FxHashSet<i64> = FxHashSet::default();
            for st in &states {
                for &k in &st.extra_uniq[w] {
                    merged_extra.insert(k);
                }
            }
            u_vec.extend(merged_extra);
            u_vec.sort_unstable();
        }
    }

    Ok((win_pairs, win_uniqs))
}

#[allow(clippy::too_many_arguments)]
fn expand_concept_bucket_with_index(
    row_v: &IntSlice<'_>,
    conc_v: &IntSlice<'_>,
    mask_s: &[u64],
    index: &ConceptIndex,
    n_flags: usize,
    has_enclosing: bool,
    dense_array_limit: usize,
) -> Result<ExpandBucketRustOut, String> {
    if n_flags <= 8 {
        expand_concept_bucket_typed::<u8>(
            row_v,
            conc_v,
            mask_s,
            index,
            n_flags,
            has_enclosing,
            dense_array_limit,
        )
    } else {
        expand_concept_bucket_typed::<u64>(
            row_v,
            conc_v,
            mask_s,
            index,
            n_flags,
            has_enclosing,
            dense_array_limit,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_concept_bucket_core(
    row_v: &IntSlice<'_>,
    conc_v: &IntSlice<'_>,
    mask_s: &[u64],
    desc_s: &[i64],
    off_s: &[i64],
    anc_s: &[i64],
    excl_s: Option<&[i64]>,
    n_flags: usize,
    has_enclosing: bool,
    dense_array_limit: usize,
) -> Result<ExpandBucketRustOut, String> {
    let index = ConceptIndex::build(desc_s, off_s, anc_s, excl_s)?;
    expand_concept_bucket_with_index(
        row_v,
        conc_v,
        mask_s,
        &index,
        n_flags,
        has_enclosing,
        dense_array_limit,
    )
}

fn validate_ancestor_csr(desc_s: &[i64], off_s: &[i64], anc_s: &[i64]) -> PyResult<()> {
    if !desc_s.is_empty() {
        if off_s.len() != desc_s.len() + 1 {
            return Err(PyValueError::new_err(
                "edge_offsets length must equal len(desc_keys) + 1",
            ));
        }
        let max_anc = anc_s.len() as i64;
        for i in 0..desc_s.len() {
            let a = off_s[i];
            let b = off_s[i + 1];
            if a < 0 || b < a || b > max_anc {
                return Err(PyValueError::new_err(
                    "edge_offsets must be non-decreasing within edge_ancestors bounds",
                ));
            }
        }
    }
    Ok(())
}

/// Reusable dense concept hierarchy index for expanding multiple row-partitioned buckets.
#[pyclass]
pub(crate) struct ConceptExpander {
    index: ConceptIndex,
}

#[pymethods]
impl ConceptExpander {
    #[new]
    #[pyo3(signature = (desc_keys, edge_offsets, edge_ancestors, excluded = None))]
    fn new(
        py: Python<'_>,
        desc_keys: PyReadonlyArray1<'_, i64>,
        edge_offsets: PyReadonlyArray1<'_, i64>,
        edge_ancestors: PyReadonlyArray1<'_, i64>,
        excluded: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Self> {
        let desc_s = cow_slice(&desc_keys);
        let off_s = cow_slice(&edge_offsets);
        let anc_s = cow_slice(&edge_ancestors);
        let excl_s = excluded.as_ref().map(cow_slice);
        validate_ancestor_csr(&desc_s, &off_s, &anc_s)?;
        let index = py
            .detach(|| ConceptIndex::build(&desc_s, &off_s, &anc_s, excl_s.as_deref()))
            .map_err(PyValueError::new_err)?;
        Ok(Self { index })
    }

    #[pyo3(signature = (rows, concepts, masks, n_flags = 0, has_enclosing = true))]
    fn expand_bucket<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        concepts: &Bound<'_, PyAny>,
        masks: PyReadonlyArray1<'_, u64>,
        n_flags: usize,
        has_enclosing: bool,
    ) -> PyResult<ExpandBucketOut<'py>> {
        if n_flags > 64 {
            return Err(PyValueError::new_err("at most 64 window flags supported"));
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let conc_h = IntArray::extract(concepts, "concepts")?;
        let row_v = row_h.view();
        let conc_v = conc_h.view();
        let mask_s = cow_slice(&masks);
        let n = row_v.len();
        if conc_v.len() != n || mask_s.len() != n {
            return Err(PyValueError::new_err(
                "rows, concepts, and masks must have the same length",
            ));
        }
        let total_windows = usize::from(has_enclosing) + n_flags;
        if total_windows == 0 || n == 0 {
            let pairs = (0..total_windows)
                .map(|_| {
                    (
                        PyArray1::from_vec(py, Vec::<i32>::new()),
                        PyArray1::from_vec(py, Vec::<i64>::new()),
                    )
                })
                .collect();
            let uniqs = (0..total_windows)
                .map(|_| PyArray1::from_vec(py, Vec::<i64>::new()))
                .collect();
            return Ok((pairs, uniqs));
        }
        let index = &self.index;
        let expand_res = py.detach(|| {
            expand_concept_bucket_with_index(
                &row_v,
                &conc_v,
                &mask_s,
                index,
                n_flags,
                has_enclosing,
                EXPAND_DENSE_ARRAY_LIMIT,
            )
        });
        let (win_pairs, win_uniqs) = expand_res.map_err(PyValueError::new_err)?;
        let py_pairs = win_pairs
            .into_iter()
            .map(|(r, k)| (PyArray1::from_vec(py, r), PyArray1::from_vec(py, k)))
            .collect();
        let py_uniqs = win_uniqs
            .into_iter()
            .map(|u| PyArray1::from_vec(py, u))
            .collect();
        Ok((py_pairs, py_uniqs))
    }

    /// Expand and roll up per-concept numeric values (sum for counts, max for recency) across ancestor groups in parallel.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (rows, concepts, counts, mode = "sum"))]
    fn expand_count_bucket<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        concepts: &Bound<'_, PyAny>,
        counts: Vec<PyReadonlyArray1<'_, f32>>,
        mode: &str,
    ) -> PyResult<(
        Vec<(
            Bound<'py, PyArray1<i32>>,
            Bound<'py, PyArray1<i64>>,
            Bound<'py, PyArray1<f32>>,
        )>,
        Vec<Bound<'py, PyArray1<i64>>>,
    )> {
        let use_max = match mode {
            "sum" => false,
            "max" => true,
            _ => {
                return Err(PyValueError::new_err(
                    "mode must be 'sum' or 'max'",
                ));
            }
        };
        let row_h = IntArray::extract(rows, "rows")?;
        let conc_h = IntArray::extract(concepts, "concepts")?;
        let row_v = row_h.view();
        let conc_v = conc_h.view();
        let n = row_v.len();
        if conc_v.len() != n {
            return Err(PyValueError::new_err(
                "rows and concepts must have the same length",
            ));
        }
        let n_windows = counts.len();
        let count_slices: Vec<std::borrow::Cow<'_, [f32]>> = counts.iter().map(cow_slice).collect();
        for s in &count_slices {
            if s.len() != n {
                return Err(PyValueError::new_err(
                    "every count array must match rows length",
                ));
            }
        }
        if n_windows == 0 || n == 0 {
            let triples = (0..n_windows)
                .map(|_| {
                    (
                        PyArray1::from_vec(py, Vec::<i32>::new()),
                        PyArray1::from_vec(py, Vec::<i64>::new()),
                        PyArray1::from_vec(py, Vec::<f32>::new()),
                    )
                })
                .collect();
            let uniqs = (0..n_windows)
                .map(|_| PyArray1::from_vec(py, Vec::<i64>::new()))
                .collect();
            return Ok((triples, uniqs));
        }
        let index = &self.index;
        let (win_triples, win_uniqs) = py.detach(|| {
            let raw_slices: Vec<&[f32]> = count_slices.iter().map(|c| c.as_ref()).collect();
            let n_parts = if n < 4096 {
                1usize
            } else {
                rayon::current_num_threads().clamp(1, 32)
            };
            let mut part_indices: Vec<Vec<usize>> = (0..n_parts).map(|_| Vec::new()).collect();
            if n_parts == 1 {
                part_indices[0].extend(0..n);
            } else {
                for idx in 0..n {
                    let r = row_v.get_i64(idx) as u32;
                    let p = ((r >> 8) as usize) % n_parts;
                    part_indices[p].push(idx);
                }
            }
            let part_results: Vec<Vec<(Vec<i32>, Vec<i64>, Vec<f32>)>> = part_indices
                .into_par_iter()
                .map(|mut idxs| {
                    idxs.sort_unstable_by_key(|&idx| row_v.get_i64(idx));
                    let mut out: Vec<(Vec<i32>, Vec<i64>, Vec<f32>)> = (0..n_windows)
                        .map(|_| (Vec::new(), Vec::new(), Vec::new()))
                        .collect();
                    let mut pos_map: FxHashMap<i64, usize> = FxHashMap::default();
                    let mut keys: Vec<i64> = Vec::new();
                    let mut acc: Vec<f32> = Vec::new();

                    let mut i = 0usize;
                    while i < idxs.len() {
                        let row_id_i64 = row_v.get_i64(idxs[i]);
                        let row_id = row_id_i64 as i32;
                        pos_map.clear();
                        keys.clear();
                        acc.clear();

                        while i < idxs.len() && row_v.get_i64(idxs[i]) == row_id_i64 {
                            let idx = idxs[i];
                            let cid = conc_v.get_i64(idx);
                            let mut add_target = |target_cid: i64| {
                                let slot = match pos_map.get(&target_cid) {
                                    Some(&s) => s,
                                    None => {
                                        let s = keys.len();
                                        pos_map.insert(target_cid, s);
                                        keys.push(target_cid);
                                        acc.resize((s + 1) * n_windows, 0.0f32);
                                        s
                                    }
                                };
                                let base = slot * n_windows;
                                if use_max {
                                    for w in 0..n_windows {
                                        let v = raw_slices[w][idx];
                                        if v > acc[base + w] {
                                            acc[base + w] = v;
                                        }
                                    }
                                } else {
                                    for w in 0..n_windows {
                                        acc[base + w] += raw_slices[w][idx];
                                    }
                                }
                            };
                            if let Some(&d) = index.cid_to_dense.get(&cid) {
                                let du = d as usize;
                                if !index.is_excl[du] {
                                    add_target(cid);
                                }
                                let (e0, e1) = index.anc_range[du];
                                for &anc_d in &index.anc_dense[e0 as usize..e1 as usize] {
                                    if anc_d == d {
                                        continue;
                                    }
                                    let anc_cid = index.dense_to_orig[anc_d as usize];
                                    add_target(anc_cid);
                                }
                            } else if index.extra_excl.is_empty()
                                || !index.extra_excl.contains(&cid)
                            {
                                add_target(cid);
                            }
                            i += 1;
                        }

                        for (slot, &key) in keys.iter().enumerate() {
                            let base = slot * n_windows;
                            for w in 0..n_windows {
                                let v = acc[base + w];
                                if v > 0.0 {
                                    out[w].0.push(row_id);
                                    out[w].1.push(key);
                                    out[w].2.push(v);
                                }
                            }
                        }
                    }
                    out
                })
                .collect();

            let mut win_triples: Vec<(Vec<i32>, Vec<i64>, Vec<f32>)> =
                Vec::with_capacity(n_windows);
            let mut win_uniqs: Vec<Vec<i64>> = Vec::with_capacity(n_windows);
            for w in 0..n_windows {
                let total_len: usize = part_results.iter().map(|p| p[w].0.len()).sum();
                let mut rows_w = Vec::with_capacity(total_len);
                let mut keys_w = Vec::with_capacity(total_len);
                let mut vals_w = Vec::with_capacity(total_len);
                let mut uniq_set: FxHashSet<i64> = FxHashSet::default();
                for p in &part_results {
                    rows_w.extend_from_slice(&p[w].0);
                    keys_w.extend_from_slice(&p[w].1);
                    vals_w.extend_from_slice(&p[w].2);
                    for &k in &p[w].1 {
                        uniq_set.insert(k);
                    }
                }
                let mut uniq_w: Vec<i64> = uniq_set.into_iter().collect();
                uniq_w.sort_unstable();
                win_triples.push((rows_w, keys_w, vals_w));
                win_uniqs.push(uniq_w);
            }
            (win_triples, win_uniqs)
        });
        let py_triples = win_triples
            .into_iter()
            .map(|(r, k, v)| {
                (
                    PyArray1::from_vec(py, r),
                    PyArray1::from_vec(py, k),
                    PyArray1::from_vec(py, v),
                )
            })
            .collect();
        let py_uniqs = win_uniqs
            .into_iter()
            .map(|u| PyArray1::from_vec(py, u))
            .collect();
        Ok((py_triples, py_uniqs))
    }
}

/// Expand and deduplicate one row-partitioned concept bucket across all windows in parallel.
#[pyfunction]
#[pyo3(signature = (rows, concepts, masks, desc_keys, edge_offsets, edge_ancestors, excluded = None, n_flags = 0, has_enclosing = true))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_concept_bucket<'py>(
    py: Python<'py>,
    rows: &Bound<'_, PyAny>,
    concepts: &Bound<'_, PyAny>,
    masks: PyReadonlyArray1<'_, u64>,
    desc_keys: PyReadonlyArray1<'_, i64>,
    edge_offsets: PyReadonlyArray1<'_, i64>,
    edge_ancestors: PyReadonlyArray1<'_, i64>,
    excluded: Option<PyReadonlyArray1<'_, i64>>,
    n_flags: usize,
    has_enclosing: bool,
) -> PyResult<ExpandBucketOut<'py>> {
    if n_flags > 64 {
        return Err(PyValueError::new_err("at most 64 window flags supported"));
    }
    let row_h = IntArray::extract(rows, "rows")?;
    let conc_h = IntArray::extract(concepts, "concepts")?;
    let row_v = row_h.view();
    let conc_v = conc_h.view();
    let mask_s = cow_slice(&masks);
    let desc_s = cow_slice(&desc_keys);
    let off_s = cow_slice(&edge_offsets);
    let anc_s = cow_slice(&edge_ancestors);
    let excl_s = excluded.as_ref().map(cow_slice);

    let n = row_v.len();
    if conc_v.len() != n || mask_s.len() != n {
        return Err(PyValueError::new_err(
            "rows, concepts, and masks must have the same length",
        ));
    }
    validate_ancestor_csr(&desc_s, &off_s, &anc_s)?;
    let total_windows = usize::from(has_enclosing) + n_flags;
    if total_windows == 0 || n == 0 {
        let pairs = (0..total_windows)
            .map(|_| {
                (
                    PyArray1::from_vec(py, Vec::<i32>::new()),
                    PyArray1::from_vec(py, Vec::<i64>::new()),
                )
            })
            .collect();
        let uniqs = (0..total_windows)
            .map(|_| PyArray1::from_vec(py, Vec::<i64>::new()))
            .collect();
        return Ok((pairs, uniqs));
    }

    let expand_res = py.detach(|| {
        expand_concept_bucket_core(
            &row_v,
            &conc_v,
            &mask_s,
            &desc_s,
            &off_s,
            &anc_s,
            excl_s.as_deref(),
            n_flags,
            has_enclosing,
            EXPAND_DENSE_ARRAY_LIMIT,
        )
    });
    let (win_pairs, win_uniqs) = expand_res.map_err(PyValueError::new_err)?;

    let py_pairs = win_pairs
        .into_iter()
        .map(|(r, k)| (PyArray1::from_vec(py, r), PyArray1::from_vec(py, k)))
        .collect();
    let py_uniqs = win_uniqs
        .into_iter()
        .map(|u| PyArray1::from_vec(py, u))
        .collect();
    Ok((py_pairs, py_uniqs))
}

#[derive(Clone, Copy)]
pub(crate) struct PendingCell {
    pub(crate) raw_row: i64,
    pub(crate) rp: i32,
    pub(crate) cp: i32,
    pub(crate) sum: f64,
    pub(crate) nonzero: bool,
    pub(crate) dup: bool,
}

impl PendingCell {
    #[inline]
    pub(crate) fn new(raw_row: i64, rp: i32, cp: i32, val: f64) -> Self {
        Self {
            raw_row,
            rp,
            cp,
            sum: val,
            nonzero: val != 0.0,
            dup: false,
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, val: f64) {
        self.sum += val;
        if val != 0.0 {
            self.nonzero = true;
        }
        self.dup = true;
    }
}

#[inline]
pub(crate) fn canonical_cell_f64(cell: PendingCell, is_binary: &[bool]) -> f64 {
    if cell.dup && is_binary[cell.cp as usize] {
        if cell.nonzero { 1.0_f64 } else { 0.0_f64 }
    } else {
        cell.sum
    }
}

#[inline]
pub(crate) fn cell_is_present(
    cell: PendingCell,
    is_binary: &[bool],
    absence_is_unknown: &[bool],
) -> bool {
    let col = cell.cp as usize;
    absence_is_unknown[col] || canonical_cell_f64(cell, is_binary) != 0.0
}

/// Streaming Rayon-parallel accumulator for sorted ``(row_id, covariate_id, value)`` presence counts.
#[pyclass]
pub(crate) struct PresentCountsAccumulator {
    row_lookup: FastLookup,
    col_lookup: FastLookup,
    is_binary: Vec<bool>,
    absence_is_unknown: Vec<bool>,
    n_cols: usize,
    counts: Vec<i64>,
    pending: Option<PendingCell>,
    sorted_ok: bool,
}

impl PresentCountsAccumulator {
    #[inline]
    fn flush_pending(&mut self) {
        if let Some(cell) = self.pending.take() {
            if cell_is_present(cell, &self.is_binary, &self.absence_is_unknown) {
                self.counts[cell.cp as usize] += 1;
            }
        }
    }
}

#[pymethods]
impl PresentCountsAccumulator {
    #[new]
    fn new(
        row_ids: PyReadonlyArray1<'_, i64>,
        covariate_ids: PyReadonlyArray1<'_, i64>,
        is_binary: PyReadonlyArray1<'_, bool>,
        absence_is_unknown: PyReadonlyArray1<'_, bool>,
    ) -> PyResult<Self> {
        let row_s = cow_slice(&row_ids);
        let col_s = cow_slice(&covariate_ids);
        let bin_s = cow_slice(&is_binary);
        let unk_s = cow_slice(&absence_is_unknown);
        let n_cols = col_s.len();
        if bin_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "is_binary length does not match covariate_ids",
            ));
        }
        if unk_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "absence_is_unknown length does not match covariate_ids",
            ));
        }
        Ok(Self {
            row_lookup: FastLookup::try_from_ids(&row_s).map_err(PyValueError::new_err)?,
            col_lookup: FastLookup::try_from_ids(&col_s).map_err(PyValueError::new_err)?,
            is_binary: bin_s.into_owned(),
            absence_is_unknown: unk_s.into_owned(),
            n_cols,
            counts: vec![0_i64; n_cols],
            pending: None,
            sorted_ok: true,
        })
    }

    fn update_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if !self.sorted_ok {
            return Ok(false);
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = IntArray::extract(cols, "cols")?;
        let val_h = ValArray::extract(vals, "vals")?;
        let row_v = row_h.view();
        let col_v = col_h.view();
        let val_v = val_h.view();
        let n = row_v.len();
        if col_v.len() != n || val_v.len() != n {
            return Err(PyValueError::new_err("rows, cols, and vals lengths differ"));
        }
        if n == 0 || self.n_cols == 0 {
            return Ok(true);
        }

        let n_cols = self.n_cols;
        // Advance past any continuation of self.pending's raw_row sequentially.
        let mut prefix_end = 0usize;
        if let Some(prev) = self.pending {
            while prefix_end < n && row_v.get_i64(prefix_end) == prev.raw_row {
                prefix_end += 1;
            }
        }
        if prefix_end > 0 {
            let ok = py.detach(|| {
                for pos in 0..prefix_end {
                    let raw_r = row_v.get_i64(pos);
                    let rp = self.row_lookup.get(raw_r);
                    if rp < 0 {
                        continue;
                    }
                    let cp = self.col_lookup.get(col_v.get_i64(pos));
                    if cp < 0 {
                        continue;
                    }
                    let val = val_v.get_f64(pos);
                    if let Some(mut cur) = self.pending {
                        if rp < cur.rp || (rp == cur.rp && cp < cur.cp) {
                            return false;
                        }
                        if rp == cur.rp && cp == cur.cp {
                            cur.merge(val);
                            self.pending = Some(cur);
                        } else {
                            self.flush_pending();
                            self.pending = Some(PendingCell::new(raw_r, rp, cp, val));
                        }
                    }
                }
                true
            });
            if !ok {
                self.sorted_ok = false;
                return Ok(false);
            }
        }

        let rem = n - prefix_end;
        if rem == 0 {
            return Ok(true);
        }

        let row_lookup = &self.row_lookup;
        let col_lookup = &self.col_lookup;
        let is_binary = &self.is_binary;
        let absence_is_unknown = &self.absence_is_unknown;

        if rem < PARALLEL_THRESHOLD || n_cols > 2_000_000 {
            let ok = py.detach(|| {
                for pos in prefix_end..n {
                    let raw_r = row_v.get_i64(pos);
                    let rp = row_lookup.get(raw_r);
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get(col_v.get_i64(pos));
                    if cp < 0 {
                        continue;
                    }
                    let val = val_v.get_f64(pos);
                    if let Some(cur) = self.pending.as_mut() {
                        if rp < cur.rp || (rp == cur.rp && cp < cur.cp) {
                            return false;
                        }
                        if rp == cur.rp && cp == cur.cp {
                            cur.merge(val);
                            continue;
                        }
                        if cell_is_present(*cur, is_binary, absence_is_unknown) {
                            self.counts[cur.cp as usize] += 1;
                        }
                    }
                    self.pending = Some(PendingCell::new(raw_r, rp, cp, val));
                }
                true
            });
            if !ok {
                self.sorted_ok = false;
                return Ok(false);
            }
            return Ok(true);
        }

        struct SliceAcc {
            local_counts: Vec<i64>,
            first_rp: i32,
            first_cp: i32,
            pending: Option<PendingCell>,
            sorted_ok: bool,
        }

        let max_workers = rayon::current_num_threads().clamp(1, 8).min(rem / 65_536).max(1);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(max_workers);
        let mut cut_prev = prefix_end;
        for w in 1..max_workers {
            let mut cut = prefix_end + (w * rem) / max_workers;
            if cut > cut_prev {
                let anchor = row_v.get_i64(cut - 1);
                while cut < n && row_v.get_i64(cut) == anchor {
                    cut += 1;
                }
            }
            if cut > cut_prev {
                ranges.push((cut_prev, cut));
                cut_prev = cut;
            }
        }
        if cut_prev < n {
            ranges.push((cut_prev, n));
        }

        let slices: Vec<SliceAcc> = py.detach(|| {
            ranges
                .into_par_iter()
                .map(|(s, e)| {
                    let mut local_counts = vec![0_i64; n_cols];
                    let mut first_rp = -1_i32;
                    let mut first_cp = -1_i32;
                    let mut cur: Option<PendingCell> = None;
                    let mut has_last_r = false;
                    let mut last_raw_r = 0_i64;
                    let mut last_rp = -1_i32;
                    for pos in s..e {
                        let raw_r = row_v.get_i64(pos);
                        let rp = if has_last_r && raw_r == last_raw_r {
                            last_rp
                        } else {
                            let found = row_lookup.get(raw_r);
                            has_last_r = true;
                            last_raw_r = raw_r;
                            last_rp = found;
                            found
                        };
                        if rp < 0 {
                            continue;
                        }
                        let cp = col_lookup.get(col_v.get_i64(pos));
                        if cp < 0 {
                            continue;
                        }
                        let val = val_v.get_f64(pos);
                        if let Some(mut prev) = cur {
                            if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                                return SliceAcc {
                                    local_counts,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    sorted_ok: false,
                                };
                            }
                            if rp == prev.rp && cp == prev.cp {
                                prev.merge(val);
                                cur = Some(prev);
                                continue;
                            }
                            if cell_is_present(prev, is_binary, absence_is_unknown) {
                                local_counts[prev.cp as usize] += 1;
                            }
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        } else {
                            first_rp = rp;
                            first_cp = cp;
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        }
                    }
                    SliceAcc {
                        local_counts,
                        first_rp,
                        first_cp,
                        pending: cur,
                        sorted_ok: true,
                    }
                })
                .collect()
        });

        for sl in slices {
            if !sl.sorted_ok {
                self.sorted_ok = false;
                return Ok(false);
            }
            let Some(tail) = sl.pending else {
                continue;
            };
            if let Some(prev) = self.pending {
                // Cuts strictly fall on raw_row boundaries, so a duplicate (rp, cp)
                // across distinct slices could only happen on unsorted input.
                if sl.first_rp < prev.rp
                    || (sl.first_rp == prev.rp && sl.first_cp <= prev.cp)
                {
                    self.sorted_ok = false;
                    return Ok(false);
                }
                self.flush_pending();
            }
            for (dst, &src) in self.counts.iter_mut().zip(sl.local_counts.iter()) {
                *dst += src;
            }
            self.pending = Some(tail);
        }
        Ok(true)
    }

    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        if !self.sorted_ok {
            return Ok(None);
        }
        py.detach(|| {
            self.flush_pending();
        });
        Ok(Some(PyArray1::from_vec(py, std::mem::take(&mut self.counts))))
    }
}

#[inline]
pub(crate) fn canonical_cell_f32(cell: PendingCell, is_binary: &[bool]) -> f32 {
    if cell.dup && is_binary[cell.cp as usize] {
        if cell.nonzero { 1.0_f32 } else { 0.0_f32 }
    } else {
        cell.sum as f32
    }
}

/// Streaming Rayon-parallel single-pass column statistics accumulator for sorted Parquet.
///
/// Computes per-column presence counts, non-zero counts, maximum absolute values, indicator
/// flags, unscaled squared-value sums, and optional unscaled gradient inner products with a
/// row residual vector — enough to fit ``RemoveRareCovariates``, ``Normalize(method="max")``,
/// ``prior_scale_start``, ``null_model_variance``, and exact CSC band offsets in one scan.
#[pyclass]
pub(crate) struct ParquetColumnStatsAccumulator {
    row_lookup: FastLookup,
    col_lookup: FastLookup,
    is_binary: Vec<bool>,
    absence_is_unknown: Vec<bool>,
    residual: Option<Vec<f64>>,
    n_cols: usize,
    present_counts: Vec<i64>,
    nonzero_counts: Vec<i64>,
    max_abs: Vec<f64>,
    all_ones: Vec<bool>,
    sum_sq: Vec<f64>,
    col_grad: Vec<f64>,
    pending: Option<PendingCell>,
    ok: bool,
}

impl ParquetColumnStatsAccumulator {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record_cell(
        cell: PendingCell,
        is_binary: &[bool],
        absence_is_unknown: &[bool],
        residual: Option<&[f64]>,
        present_counts: &mut [i64],
        nonzero_counts: &mut [i64],
        max_abs: &mut [f64],
        all_ones: &mut [bool],
        sum_sq: &mut [f64],
        col_grad: &mut [f64],
    ) -> bool {
        let col = cell.cp as usize;
        let vf = f64::from(canonical_cell_f32(cell, is_binary));
        if !vf.is_finite() {
            return false;
        }
        if absence_is_unknown[col] || vf != 0.0 {
            present_counts[col] += 1;
        }
        if vf != 0.0 {
            nonzero_counts[col] += 1;
            let a = vf.abs();
            if a > max_abs[col] {
                max_abs[col] = a;
            }
            if vf != 1.0 {
                all_ones[col] = false;
            }
            sum_sq[col] += vf * vf;
            if let Some(res) = residual {
                col_grad[col] += vf * res[cell.rp as usize];
            }
        }
        true
    }

    #[inline]
    fn flush_pending(&mut self) {
        if let Some(cell) = self.pending.take() {
            if !Self::record_cell(
                cell,
                &self.is_binary,
                &self.absence_is_unknown,
                self.residual.as_deref(),
                &mut self.present_counts,
                &mut self.nonzero_counts,
                &mut self.max_abs,
                &mut self.all_ones,
                &mut self.sum_sq,
                &mut self.col_grad,
            ) {
                self.ok = false;
            }
        }
    }
}

#[pymethods]
impl ParquetColumnStatsAccumulator {
    #[new]
    #[pyo3(signature = (row_ids, covariate_ids, is_binary, absence_is_unknown, residual = None))]
    fn new(
        row_ids: PyReadonlyArray1<'_, i64>,
        covariate_ids: PyReadonlyArray1<'_, i64>,
        is_binary: PyReadonlyArray1<'_, bool>,
        absence_is_unknown: PyReadonlyArray1<'_, bool>,
        residual: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let row_s = cow_slice(&row_ids);
        let col_s = cow_slice(&covariate_ids);
        let bin_s = cow_slice(&is_binary);
        let unk_s = cow_slice(&absence_is_unknown);
        let n_rows = row_s.len();
        let n_cols = col_s.len();
        if bin_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "is_binary length does not match covariate_ids",
            ));
        }
        if unk_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "absence_is_unknown length does not match covariate_ids",
            ));
        }
        let res_vec = match residual {
            Some(ref r) => {
                let rs = cow_slice(r);
                if rs.len() != n_rows {
                    return Err(PyValueError::new_err(
                        "residual length does not match row_ids",
                    ));
                }
                Some(rs.into_owned())
            }
            None => None,
        };
        let grad_len = if res_vec.is_some() { n_cols } else { 0 };
        Ok(Self {
            row_lookup: FastLookup::try_from_ids(&row_s).map_err(PyValueError::new_err)?,
            col_lookup: FastLookup::try_from_ids(&col_s).map_err(PyValueError::new_err)?,
            is_binary: bin_s.into_owned(),
            absence_is_unknown: unk_s.into_owned(),
            residual: res_vec,
            n_cols,
            present_counts: vec![0_i64; n_cols],
            nonzero_counts: vec![0_i64; n_cols],
            max_abs: vec![0.0_f64; n_cols],
            all_ones: vec![true; n_cols],
            sum_sq: vec![0.0_f64; n_cols],
            col_grad: vec![0.0_f64; grad_len],
            pending: None,
            ok: true,
        })
    }

    fn update_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if !self.ok {
            return Ok(false);
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = IntArray::extract(cols, "cols")?;
        let val_h = ValArray::extract(vals, "vals")?;
        let row_v = row_h.view();
        let col_v = col_h.view();
        let val_v = val_h.view();
        let n = row_v.len();
        if col_v.len() != n || val_v.len() != n {
            return Err(PyValueError::new_err("rows, cols, and vals lengths differ"));
        }
        if n == 0 || self.n_cols == 0 {
            return Ok(true);
        }

        let mut prefix_end = 0usize;
        if let Some(prev) = self.pending {
            while prefix_end < n && row_v.get_i64(prefix_end) == prev.raw_row {
                prefix_end += 1;
            }
        }
        if prefix_end > 0 {
            let row_lookup = &self.row_lookup;
            let col_lookup = &self.col_lookup;
            let is_binary = &self.is_binary;
            let absence_is_unknown = &self.absence_is_unknown;
            let residual = self.residual.as_deref();
            let present_counts = &mut self.present_counts;
            let nonzero_counts = &mut self.nonzero_counts;
            let max_abs = &mut self.max_abs;
            let all_ones = &mut self.all_ones;
            let sum_sq = &mut self.sum_sq;
            let col_grad = &mut self.col_grad;
            let mut cur = self.pending;
            let ok = py.detach(|| {
                for pos in 0..prefix_end {
                    let raw_r = row_v.get_i64(pos);
                    let rp = row_lookup.get(raw_r);
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get(col_v.get_i64(pos));
                    if cp < 0 {
                        continue;
                    }
                    let raw_val = val_v.get_f64(pos);
                    let val = f64::from(raw_val as f32);
                    if !val.is_finite() {
                        return false;
                    }
                    if let Some(mut prev) = cur {
                        if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                            return false;
                        }
                        if rp == prev.rp && cp == prev.cp {
                            prev.merge(val);
                            cur = Some(prev);
                            continue;
                        }
                        if !Self::record_cell(
                            prev,
                            is_binary,
                            absence_is_unknown,
                            residual,
                            present_counts,
                            nonzero_counts,
                            max_abs,
                            all_ones,
                            sum_sq,
                            col_grad,
                        ) {
                            return false;
                        }
                    }
                    cur = Some(PendingCell::new(raw_r, rp, cp, val));
                }
                true
            });
            self.pending = cur;
            if !ok {
                self.ok = false;
                return Ok(false);
            }
        }

        let rem = n - prefix_end;
        if rem == 0 {
            return Ok(true);
        }

        let row_lookup = &self.row_lookup;
        let col_lookup = &self.col_lookup;
        let is_binary = &self.is_binary;
        let absence_is_unknown = &self.absence_is_unknown;
        let residual = self.residual.as_deref();
        let n_cols = self.n_cols;
        let has_grad = residual.is_some();

        let bytes_per_worker = n_cols.saturating_mul(if has_grad { 41 } else { 33 });
        let mem_workers = if bytes_per_worker == 0 {
            8
        } else {
            (256 * 1024 * 1024 / bytes_per_worker).max(1)
        };
        if rem < PARALLEL_THRESHOLD || n_cols > 2_000_000 || mem_workers <= 1 {
            let present_counts = &mut self.present_counts;
            let nonzero_counts = &mut self.nonzero_counts;
            let max_abs = &mut self.max_abs;
            let all_ones = &mut self.all_ones;
            let sum_sq = &mut self.sum_sq;
            let col_grad = &mut self.col_grad;
            let mut cur = self.pending;
            let ok = py.detach(|| {
                let mut has_last_r = false;
                let mut last_raw_r = 0_i64;
                let mut last_rp = -1_i32;
                for pos in prefix_end..n {
                    let raw_r = row_v.get_i64(pos);
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get(col_v.get_i64(pos));
                    if cp < 0 {
                        continue;
                    }
                    let raw_val = val_v.get_f64(pos);
                    let val = f64::from(raw_val as f32);
                    if !val.is_finite() {
                        return false;
                    }
                    if let Some(mut prev) = cur {
                        if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                            return false;
                        }
                        if rp == prev.rp && cp == prev.cp {
                            prev.merge(val);
                            cur = Some(prev);
                            continue;
                        }
                        if !Self::record_cell(
                            prev,
                            is_binary,
                            absence_is_unknown,
                            residual,
                            present_counts,
                            nonzero_counts,
                            max_abs,
                            all_ones,
                            sum_sq,
                            col_grad,
                        ) {
                            return false;
                        }
                    }
                    cur = Some(PendingCell::new(raw_r, rp, cp, val));
                }
                true
            });
            self.pending = cur;
            if !ok {
                self.ok = false;
                return Ok(false);
            }
            return Ok(true);
        }

        struct StatsSlice {
            present: Vec<i64>,
            nonzero: Vec<i64>,
            max_abs: Vec<f64>,
            all_ones: Vec<bool>,
            sum_sq: Vec<f64>,
            col_grad: Vec<f64>,
            first_rp: i32,
            first_cp: i32,
            pending: Option<PendingCell>,
            ok: bool,
        }

        let max_workers = rayon::current_num_threads()
            .clamp(1, 8)
            .min(rem / 65_536)
            .min(mem_workers)
            .max(1);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(max_workers);
        let mut cut_prev = prefix_end;
        for w in 1..max_workers {
            let mut cut = prefix_end + (w * rem) / max_workers;
            if cut > cut_prev {
                let anchor = row_v.get_i64(cut - 1);
                while cut < n && row_v.get_i64(cut) == anchor {
                    cut += 1;
                }
            }
            if cut > cut_prev {
                ranges.push((cut_prev, cut));
                cut_prev = cut;
            }
        }
        if cut_prev < n {
            ranges.push((cut_prev, n));
        }

        let slices: Vec<StatsSlice> = py.detach(|| {
            ranges
                .into_par_iter()
                .map(|(s, e)| {
                    let mut present = vec![0_i64; n_cols];
                    let mut nonzero = vec![0_i64; n_cols];
                    let mut max_a = vec![0.0_f64; n_cols];
                    let mut ones = vec![true; n_cols];
                    let mut ssq = vec![0.0_f64; n_cols];
                    let mut grad = if has_grad {
                        vec![0.0_f64; n_cols]
                    } else {
                        Vec::new()
                    };
                    let mut first_rp = -1_i32;
                    let mut first_cp = -1_i32;
                    let mut cur: Option<PendingCell> = None;
                    let mut has_last_r = false;
                    let mut last_raw_r = 0_i64;
                    let mut last_rp = -1_i32;
                    for pos in s..e {
                        let raw_r = row_v.get_i64(pos);
                        let rp = if has_last_r && raw_r == last_raw_r {
                            last_rp
                        } else {
                            let found = row_lookup.get(raw_r);
                            has_last_r = true;
                            last_raw_r = raw_r;
                            last_rp = found;
                            found
                        };
                        if rp < 0 {
                            continue;
                        }
                        let cp = col_lookup.get(col_v.get_i64(pos));
                        if cp < 0 {
                            continue;
                        }
                        let raw_val = val_v.get_f64(pos);
                        let val = f64::from(raw_val as f32);
                        if !val.is_finite() {
                            return StatsSlice {
                                present,
                                nonzero,
                                max_abs: max_a,
                                all_ones: ones,
                                sum_sq: ssq,
                                col_grad: grad,
                                first_rp,
                                first_cp,
                                pending: cur,
                                ok: false,
                            };
                        }
                        if let Some(mut prev) = cur {
                            if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                                return StatsSlice {
                                    present,
                                    nonzero,
                                    max_abs: max_a,
                                    all_ones: ones,
                                    sum_sq: ssq,
                                    col_grad: grad,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    ok: false,
                                };
                            }
                            if rp == prev.rp && cp == prev.cp {
                                prev.merge(val);
                                cur = Some(prev);
                                continue;
                            }
                            if !Self::record_cell(
                                prev,
                                is_binary,
                                absence_is_unknown,
                                residual,
                                &mut present,
                                &mut nonzero,
                                &mut max_a,
                                &mut ones,
                                &mut ssq,
                                &mut grad,
                            ) {
                                return StatsSlice {
                                    present,
                                    nonzero,
                                    max_abs: max_a,
                                    all_ones: ones,
                                    sum_sq: ssq,
                                    col_grad: grad,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    ok: false,
                                };
                            }
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        } else {
                            first_rp = rp;
                            first_cp = cp;
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        }
                    }
                    StatsSlice {
                        present,
                        nonzero,
                        max_abs: max_a,
                        all_ones: ones,
                        sum_sq: ssq,
                        col_grad: grad,
                        first_rp,
                        first_cp,
                        pending: cur,
                        ok: true,
                    }
                })
                .collect()
        });

        for sl in slices {
            if !sl.ok {
                self.ok = false;
                return Ok(false);
            }
            let Some(tail) = sl.pending else {
                continue;
            };
            if let Some(prev) = self.pending {
                if sl.first_rp < prev.rp || (sl.first_rp == prev.rp && sl.first_cp <= prev.cp) {
                    self.ok = false;
                    return Ok(false);
                }
                self.flush_pending();
                if !self.ok {
                    return Ok(false);
                }
            }
            for j in 0..n_cols {
                self.present_counts[j] += sl.present[j];
                self.nonzero_counts[j] += sl.nonzero[j];
                if sl.max_abs[j] > self.max_abs[j] {
                    self.max_abs[j] = sl.max_abs[j];
                }
                self.all_ones[j] &= sl.all_ones[j];
                self.sum_sq[j] += sl.sum_sq[j];
            }
            if has_grad {
                for j in 0..n_cols {
                    self.col_grad[j] += sl.col_grad[j];
                }
            }
            self.pending = Some(tail);
        }
        Ok(true)
    }

    #[allow(clippy::type_complexity)]
    fn finish<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyArray1<i64>>,
            Bound<'py, PyArray1<i64>>,
            Bound<'py, PyArray1<f64>>,
            Bound<'py, PyArray1<bool>>,
            Bound<'py, PyArray1<f64>>,
            Option<Bound<'py, PyArray1<f64>>>,
        )>,
    > {
        if !self.ok {
            return Ok(None);
        }
        py.detach(|| {
            self.flush_pending();
        });
        if !self.ok {
            return Ok(None);
        }
        let grad_out = if self.residual.is_some() {
            Some(PyArray1::from_vec(py, std::mem::take(&mut self.col_grad)))
        } else {
            None
        };
        Ok(Some((
            PyArray1::from_vec(py, std::mem::take(&mut self.present_counts)),
            PyArray1::from_vec(py, std::mem::take(&mut self.nonzero_counts)),
            PyArray1::from_vec(py, std::mem::take(&mut self.max_abs)),
            PyArray1::from_vec(py, std::mem::take(&mut self.all_ones)),
            PyArray1::from_vec(py, std::mem::take(&mut self.sum_sq)),
            grad_out,
        )))
    }
}

struct BandFileWriters {
    ind_writer: Option<std::io::BufWriter<std::fs::File>>,
    val_writer: Option<std::io::BufWriter<std::fs::File>>,
}

/// Streaming Parquet -> column-banded CSC builder for direct low-RAM loading into Cyclops.
///
/// Indicator columns (values all 1.0) are stored without a value buffer (4 B/nnz in RAM, 8 B/nnz
/// on spill disk), while non-indicator columns use a separate sparse buffer (8 B/nnz in RAM,
/// 12 B/nnz on spill disk). When ``n_bands == 1``, scatters directly in RAM (zero temp disk I/O).
/// When ``n_bands > 1``, streams compact per-band spill files into ``spill_dir`` in one Parquet
/// pass, then builds and unlinks one CSC band at a time on ``take_band(b)``.
#[pyclass]
pub(crate) struct CscBandStreamer {
    row_lookup: FastLookup,
    col_lookup: FastLookup,
    is_binary: Vec<bool>,
    scale: Vec<f64>,
    col_nnz: Vec<usize>,
    col_is_indicator: Vec<bool>,
    band_starts: Vec<usize>,
    col_to_band: Vec<u32>,
    col_local_idx: Vec<u32>,
    inv_order: Option<Vec<i32>>,
    n_cols: usize,
    n_bands: usize,
    // Single-band in-memory state (n_bands == 1), split by indicator vs sparse so indicator
    // columns never allocate a wasted f32 values array.
    inmem_ind_indptr: Vec<usize>,
    inmem_ind_rows: Vec<i32>,
    inmem_ind_cursors: Vec<usize>,
    inmem_val_indptr: Vec<usize>,
    inmem_val_rows: Vec<i32>,
    inmem_val_vals: Vec<f32>,
    inmem_val_cursors: Vec<usize>,
    // Multi-band spill state (n_bands > 1)
    ind_paths: Vec<Option<std::path::PathBuf>>,
    val_paths: Vec<Option<std::path::PathBuf>>,
    writers: Vec<BandFileWriters>,
    pending: Option<PendingCell>,
    finished_push: bool,
    ok: bool,
}

impl Drop for CscBandStreamer {
    fn drop(&mut self) {
        self.writers.clear();
        for p in self.ind_paths.iter().flatten() {
            let _ = std::fs::remove_file(p);
        }
        for p in self.val_paths.iter().flatten() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub(crate) enum EncodedCell {
    Zero,
    Value(i32, usize, f32),
    NonFinite,
}

impl CscBandStreamer {
    #[inline]
    pub(crate) fn encode_entry(
        cell: PendingCell,
        is_binary: &[bool],
        scale: &[f64],
        inv_order: Option<&[i32]>,
    ) -> EncodedCell {
        let col = cell.cp as usize;
        let v_raw = canonical_cell_f32(cell, is_binary);
        if !v_raw.is_finite() {
            return EncodedCell::NonFinite;
        }
        if v_raw == 0.0 {
            return EncodedCell::Zero;
        }
        let s = scale[col];
        let v_scaled = if s == 1.0 {
            v_raw
        } else {
            (f64::from(v_raw) / s) as f32
        };
        if !v_scaled.is_finite() {
            return EncodedCell::NonFinite;
        }
        let out_row = match inv_order {
            Some(inv) => inv[cell.rp as usize],
            None => cell.rp,
        };
        EncodedCell::Value(out_row, col, v_scaled)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_slices(
        row_s: &[i64],
        col_s: &[i64],
        bin_s: &[bool],
        scale_s: &[f64],
        nnz_s: &[i64],
        ind_s: &[bool],
        bstarts_s: &[i64],
        inv_vec: Option<Vec<i32>>,
        spill_dir: Option<&str>,
    ) -> Result<Self, String> {
        let n_cols = col_s.len();
        if bin_s.len() != n_cols
            || scale_s.len() != n_cols
            || nnz_s.len() != n_cols
            || ind_s.len() != n_cols
        {
            return Err("column metadata arrays must match covariate_ids length".to_string());
        }
        if bstarts_s.len() < 2
            || bstarts_s[0] != 0
            || bstarts_s[bstarts_s.len() - 1] != n_cols as i64
        {
            return Err("band_starts must start at 0 and end at n_cols".to_string());
        }
        let n_bands = bstarts_s.len() - 1;
        let mut band_starts_v = Vec::with_capacity(bstarts_s.len());
        for i in 0..bstarts_s.len() {
            let v = bstarts_s[i];
            if v < 0 || (i > 0 && v < bstarts_s[i - 1]) {
                return Err("band_starts must be non-decreasing".to_string());
            }
            band_starts_v.push(v as usize);
        }
        let mut col_nnz_v = Vec::with_capacity(n_cols);
        for &c in nnz_s {
            if c < 0 {
                return Err("col_nnz must be non-negative".to_string());
            }
            col_nnz_v.push(c as usize);
        }
        let mut col_to_band = vec![0u32; n_cols];
        let mut col_local_idx = vec![0u32; n_cols];
        let mut band_ind_nnz = vec![0usize; n_bands];
        let mut band_val_nnz = vec![0usize; n_bands];
        for b in 0..n_bands {
            let c0 = band_starts_v[b];
            let c1 = band_starts_v[b + 1];
            let mut ind_k = 0u32;
            let mut val_k = 0u32;
            for col in c0..c1 {
                col_to_band[col] = b as u32;
                if ind_s[col] {
                    col_local_idx[col] = ind_k;
                    ind_k += 1;
                    band_ind_nnz[b] += col_nnz_v[col];
                } else {
                    col_local_idx[col] = val_k;
                    val_k += 1;
                    band_val_nnz[b] += col_nnz_v[col];
                }
            }
        }
        let mut inmem_ind_indptr = Vec::new();
        let mut inmem_ind_rows = Vec::new();
        let mut inmem_ind_cursors = Vec::new();
        let mut inmem_val_indptr = Vec::new();
        let mut inmem_val_rows = Vec::new();
        let mut inmem_val_vals = Vec::new();
        let mut inmem_val_cursors = Vec::new();
        let mut ind_paths = Vec::new();
        let mut val_paths = Vec::new();
        let mut writers = Vec::new();

        if n_bands == 1 {
            let mut ind_ptr = vec![0usize];
            let mut val_ptr = vec![0usize];
            let mut ind_acc = 0usize;
            let mut val_acc = 0usize;
            for c in 0..n_cols {
                if ind_s[c] {
                    ind_acc += col_nnz_v[c];
                    ind_ptr.push(ind_acc);
                } else {
                    val_acc += col_nnz_v[c];
                    val_ptr.push(val_acc);
                }
            }
            inmem_ind_cursors = ind_ptr[..ind_ptr.len() - 1].to_vec();
            inmem_ind_rows = vec![0_i32; ind_acc];
            inmem_ind_indptr = ind_ptr;
            inmem_val_cursors = val_ptr[..val_ptr.len() - 1].to_vec();
            inmem_val_rows = vec![0_i32; val_acc];
            inmem_val_vals = vec![0.0_f32; val_acc];
            inmem_val_indptr = val_ptr;
        } else {
            let dir_str = spill_dir.ok_or_else(|| "spill_dir is required when n_bands > 1".to_string())?;
            let dir = std::path::PathBuf::from(dir_str);
            for b in 0..n_bands {
                let (ip, ind_writer) = if band_ind_nnz[b] == 0 {
                    (None, None)
                } else {
                    let ip_path = dir.join(format!("band_{b}.ind"));
                    let ifile = std::fs::File::create(&ip_path)
                        .map_err(|e| format!("create {ip_path:?}: {e}"))?;
                    (
                        Some(ip_path),
                        Some(std::io::BufWriter::with_capacity(256 * 1024, ifile)),
                    )
                };
                let (vp, val_writer) = if band_val_nnz[b] == 0 {
                    (None, None)
                } else {
                    let vp_path = dir.join(format!("band_{b}.val"));
                    let vfile = std::fs::File::create(&vp_path)
                        .map_err(|e| format!("create {vp_path:?}: {e}"))?;
                    (
                        Some(vp_path),
                        Some(std::io::BufWriter::with_capacity(256 * 1024, vfile)),
                    )
                };
                ind_paths.push(ip);
                val_paths.push(vp);
                writers.push(BandFileWriters {
                    ind_writer,
                    val_writer,
                });
            }
        }

        Ok(Self {
            row_lookup: FastLookup::try_from_ids(row_s).map_err(str::to_string)?,
            col_lookup: FastLookup::try_from_ids(col_s).map_err(str::to_string)?,
            is_binary: bin_s.to_vec(),
            scale: scale_s.to_vec(),
            col_nnz: col_nnz_v,
            col_is_indicator: ind_s.to_vec(),
            band_starts: band_starts_v,
            col_to_band,
            col_local_idx,
            inv_order: inv_vec,
            n_cols,
            n_bands,
            inmem_ind_indptr,
            inmem_ind_rows,
            inmem_ind_cursors,
            inmem_val_indptr,
            inmem_val_rows,
            inmem_val_vals,
            inmem_val_cursors,
            ind_paths,
            val_paths,
            writers,
            pending: None,
            finished_push: false,
            ok: true,
        })
    }

    pub(crate) fn row_lookup_ref(&self) -> &FastLookup {
        &self.row_lookup
    }

    pub(crate) fn col_lookup_ref(&self) -> &FastLookup {
        &self.col_lookup
    }

    pub(crate) fn is_binary_ref(&self) -> &[bool] {
        &self.is_binary
    }

    pub(crate) fn scale_ref(&self) -> &[f64] {
        &self.scale
    }

    pub(crate) fn col_is_indicator_ref(&self) -> &[bool] {
        &self.col_is_indicator
    }

    pub(crate) fn col_to_band_ref(&self) -> &[u32] {
        &self.col_to_band
    }

    pub(crate) fn col_local_idx_ref(&self) -> &[u32] {
        &self.col_local_idx
    }

    pub(crate) fn inv_order_ref(&self) -> Option<&[i32]> {
        self.inv_order.as_deref()
    }

    pub(crate) fn n_bands(&self) -> usize {
        self.n_bands
    }

    pub(crate) fn scatter_inmem_entries(
        &mut self,
        ind_entries: &[(i32, u32)],
        val_entries: &[(i32, u32, f32)],
    ) -> Result<(), String> {
        for &(out_r, lc_u32) in ind_entries {
            let lc = lc_u32 as usize;
            let cur = self.inmem_ind_cursors[lc];
            if cur >= self.inmem_ind_indptr[lc + 1] {
                return Err("CscBandStreamer overflowed indicator nnz".to_string());
            }
            self.inmem_ind_rows[cur] = out_r;
            self.inmem_ind_cursors[lc] = cur + 1;
        }
        for &(out_r, lc_u32, v_s) in val_entries {
            let lc = lc_u32 as usize;
            let cur = self.inmem_val_cursors[lc];
            if cur >= self.inmem_val_indptr[lc + 1] {
                return Err("CscBandStreamer overflowed sparse nnz".to_string());
            }
            self.inmem_val_rows[cur] = out_r;
            self.inmem_val_vals[cur] = v_s;
            self.inmem_val_cursors[lc] = cur + 1;
        }
        Ok(())
    }

    pub(crate) fn write_spill_buffers(
        &mut self,
        ind_bufs: &[Vec<u8>],
        val_bufs: &[Vec<u8>],
    ) -> Result<(), String> {
        use std::io::Write;
        for (b, writer) in self.writers.iter_mut().enumerate() {
            if !ind_bufs[b].is_empty() {
                let iw = writer
                    .ind_writer
                    .as_mut()
                    .ok_or_else(|| format!("band {b} ind spill overflowed 0-nnz band"))?;
                iw.write_all(&ind_bufs[b])
                    .map_err(|e| format!("band {b} ind write failed: {e}"))?;
            }
            if !val_bufs[b].is_empty() {
                let vw = writer
                    .val_writer
                    .as_mut()
                    .ok_or_else(|| format!("band {b} val spill overflowed 0-nnz band"))?;
                vw.write_all(&val_bufs[b])
                    .map_err(|e| format!("band {b} val write failed: {e}"))?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish_direct(&mut self, ok: bool) -> Result<bool, String> {
        self.finished_push = true;
        self.ok = ok;
        if !ok {
            self.writers.clear();
            return Ok(false);
        }
        let mut writers = std::mem::take(&mut self.writers);
        use std::io::Write;
        for w in &mut writers {
            if let Some(iw) = w.ind_writer.as_mut() {
                iw.flush()
                    .map_err(|e| format!("band ind flush failed: {e}"))?;
            }
            if let Some(vw) = w.val_writer.as_mut() {
                vw.flush()
                    .map_err(|e| format!("band val flush failed: {e}"))?;
            }
        }
        drop(writers);
        Ok(true)
    }

    pub(crate) fn emit_cell_direct(&mut self, cell: PendingCell) -> Result<bool, String> {
        let (out_row, col, v_scaled) = match Self::encode_entry(
            cell,
            &self.is_binary,
            &self.scale,
            self.inv_order.as_deref(),
        ) {
            EncodedCell::Zero => return Ok(true),
            EncodedCell::NonFinite => return Ok(false),
            EncodedCell::Value(r, c, v) => (r, c, v),
        };
        let lc = self.col_local_idx[col] as usize;
        if self.n_bands == 1 {
            if self.col_is_indicator[col] {
                let cur = self.inmem_ind_cursors[lc];
                if cur >= self.inmem_ind_indptr[lc + 1] {
                    return Err("CscBandStreamer overflowed indicator column nnz".to_string());
                }
                self.inmem_ind_rows[cur] = out_row;
                self.inmem_ind_cursors[lc] = cur + 1;
            } else {
                let cur = self.inmem_val_cursors[lc];
                if cur >= self.inmem_val_indptr[lc + 1] {
                    return Err("CscBandStreamer overflowed sparse column nnz".to_string());
                }
                self.inmem_val_rows[cur] = out_row;
                self.inmem_val_vals[cur] = v_scaled;
                self.inmem_val_cursors[lc] = cur + 1;
            }
        } else {
            use std::io::Write;
            let b = self.col_to_band[col] as usize;
            let lc_u32 = lc as u32;
            if self.col_is_indicator[col] {
                let iw = self.writers[b]
                    .ind_writer
                    .as_mut()
                    .ok_or_else(|| format!("band {b} ind spill overflowed 0-nnz band"))?;
                let mut rec = [0u8; 8];
                rec[0..4].copy_from_slice(&out_row.to_le_bytes());
                rec[4..8].copy_from_slice(&lc_u32.to_le_bytes());
                iw.write_all(&rec)
                    .map_err(|e| format!("failed writing band indicator spill: {e}"))?;
            } else {
                let vw = self.writers[b]
                    .val_writer
                    .as_mut()
                    .ok_or_else(|| format!("band {b} val spill overflowed 0-nnz band"))?;
                let mut rec = [0u8; 12];
                rec[0..4].copy_from_slice(&out_row.to_le_bytes());
                rec[4..8].copy_from_slice(&lc_u32.to_le_bytes());
                rec[8..12].copy_from_slice(&v_scaled.to_le_bytes());
                vw.write_all(&rec)
                    .map_err(|e| format!("failed writing band value spill: {e}"))?;
            }
        }
        Ok(true)
    }

    fn sort_ind_columns_parallel(indptr: &[usize], rows: &mut [i32]) {
        let n_cols = indptr.len().saturating_sub(1);
        if n_cols == 0 || rows.is_empty() {
            return;
        }
        let mut tasks: Vec<&mut [i32]> = Vec::with_capacity(n_cols);
        let mut rem_r = rows;
        for c in 0..n_cols {
            let len = indptr[c + 1] - indptr[c];
            let (hr, tr) = rem_r.split_at_mut(len);
            rem_r = tr;
            if len > 1 {
                tasks.push(hr);
            }
        }
        tasks.into_par_iter().for_each(|r_col| {
            r_col.sort_unstable();
        });
    }

    fn sort_val_columns_parallel(indptr: &[usize], rows: &mut [i32], vals: &mut [f32]) {
        let n_cols = indptr.len().saturating_sub(1);
        if n_cols == 0 || rows.is_empty() {
            return;
        }
        let mut tasks: Vec<(&mut [i32], &mut [f32])> = Vec::with_capacity(n_cols);
        let mut rem_r = rows;
        let mut rem_v = vals;
        for c in 0..n_cols {
            let len = indptr[c + 1] - indptr[c];
            let (hr, tr) = rem_r.split_at_mut(len);
            let (hv, tv) = rem_v.split_at_mut(len);
            rem_r = tr;
            rem_v = tv;
            if len > 1 {
                tasks.push((hr, hv));
            }
        }
        tasks.into_par_iter().for_each(|(r_col, v_col)| {
            let mut pairs: Vec<(i32, f32)> = r_col
                .iter()
                .copied()
                .zip(v_col.iter().copied())
                .collect();
            pairs.sort_unstable_by_key(|&(r, _)| r);
            for (i, (r, v)) in pairs.into_iter().enumerate() {
                r_col[i] = r;
                v_col[i] = v;
            }
        });
    }
}

#[pymethods]
impl CscBandStreamer {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (row_ids, covariate_ids, is_binary, scale, col_nnz, col_is_indicator, band_starts, inv_order = None, spill_dir = None))]
    fn new(
        row_ids: PyReadonlyArray1<'_, i64>,
        covariate_ids: PyReadonlyArray1<'_, i64>,
        is_binary: PyReadonlyArray1<'_, bool>,
        scale: PyReadonlyArray1<'_, f64>,
        col_nnz: PyReadonlyArray1<'_, i64>,
        col_is_indicator: PyReadonlyArray1<'_, bool>,
        band_starts: PyReadonlyArray1<'_, i64>,
        inv_order: Option<PyReadonlyArray1<'_, i32>>,
        spill_dir: Option<String>,
    ) -> PyResult<Self> {
        let row_s = cow_slice(&row_ids);
        let col_s = cow_slice(&covariate_ids);
        let bin_s = cow_slice(&is_binary);
        let scale_s = cow_slice(&scale);
        let nnz_s = cow_slice(&col_nnz);
        let ind_s = cow_slice(&col_is_indicator);
        let bstarts_s = cow_slice(&band_starts);
        let n_rows = row_s.len();
        let n_cols = col_s.len();
        if bin_s.len() != n_cols
            || scale_s.len() != n_cols
            || nnz_s.len() != n_cols
            || ind_s.len() != n_cols
        {
            return Err(PyValueError::new_err(
                "column metadata arrays must match covariate_ids length",
            ));
        }
        if bstarts_s.len() < 2 || bstarts_s[0] != 0 || bstarts_s[bstarts_s.len() - 1] != n_cols as i64 {
            return Err(PyValueError::new_err(
                "band_starts must start at 0 and end at n_cols",
            ));
        }
        let n_bands = bstarts_s.len() - 1;
        let mut band_starts_v = Vec::with_capacity(bstarts_s.len());
        for i in 0..bstarts_s.len() {
            let v = bstarts_s[i];
            if v < 0 || (i > 0 && v < bstarts_s[i - 1]) {
                return Err(PyValueError::new_err("band_starts must be non-decreasing"));
            }
            band_starts_v.push(v as usize);
        }
        let mut col_nnz_v = Vec::with_capacity(n_cols);
        for &c in nnz_s.iter() {
            if c < 0 {
                return Err(PyValueError::new_err("col_nnz must be non-negative"));
            }
            col_nnz_v.push(c as usize);
        }
        let mut col_to_band = vec![0u32; n_cols];
        let mut col_local_idx = vec![0u32; n_cols];
        let mut band_ind_nnz = vec![0usize; n_bands];
        let mut band_val_nnz = vec![0usize; n_bands];
        for b in 0..n_bands {
            let c0 = band_starts_v[b];
            let c1 = band_starts_v[b + 1];
            let mut ind_k = 0u32;
            let mut val_k = 0u32;
            for col in c0..c1 {
                col_to_band[col] = b as u32;
                if ind_s[col] {
                    col_local_idx[col] = ind_k;
                    ind_k += 1;
                    band_ind_nnz[b] += col_nnz_v[col];
                } else {
                    col_local_idx[col] = val_k;
                    val_k += 1;
                    band_val_nnz[b] += col_nnz_v[col];
                }
            }
        }
        let inv_vec = match inv_order {
            Some(ref arr) => {
                let s = cow_slice(arr);
                if s.len() != n_rows {
                    return Err(PyValueError::new_err(
                        "inv_order length does not match row_ids",
                    ));
                }
                Some(s.into_owned())
            }
            None => None,
        };

        let mut inmem_ind_indptr = Vec::new();
        let mut inmem_ind_rows = Vec::new();
        let mut inmem_ind_cursors = Vec::new();
        let mut inmem_val_indptr = Vec::new();
        let mut inmem_val_rows = Vec::new();
        let mut inmem_val_vals = Vec::new();
        let mut inmem_val_cursors = Vec::new();
        let mut ind_paths = Vec::new();
        let mut val_paths = Vec::new();
        let mut writers = Vec::new();

        if n_bands == 1 {
            let mut ind_ptr = vec![0usize];
            let mut val_ptr = vec![0usize];
            let mut ind_acc = 0usize;
            let mut val_acc = 0usize;
            for c in 0..n_cols {
                if ind_s[c] {
                    ind_acc += col_nnz_v[c];
                    ind_ptr.push(ind_acc);
                } else {
                    val_acc += col_nnz_v[c];
                    val_ptr.push(val_acc);
                }
            }
            inmem_ind_cursors = ind_ptr[..ind_ptr.len() - 1].to_vec();
            inmem_ind_rows = vec![0_i32; ind_acc];
            inmem_ind_indptr = ind_ptr;
            inmem_val_cursors = val_ptr[..val_ptr.len() - 1].to_vec();
            inmem_val_rows = vec![0_i32; val_acc];
            inmem_val_vals = vec![0.0_f32; val_acc];
            inmem_val_indptr = val_ptr;
        } else {
            let dir_str = spill_dir.ok_or_else(|| {
                PyValueError::new_err("spill_dir is required when n_bands > 1")
            })?;
            let dir = std::path::PathBuf::from(dir_str);
            for b in 0..n_bands {
                let (ip, ind_writer) = if band_ind_nnz[b] == 0 {
                    (None, None)
                } else {
                    let ip_path = dir.join(format!("band_{b}.ind"));
                    let ifile = std::fs::File::create(&ip_path)
                        .map_err(|e| PyValueError::new_err(format!("create {ip_path:?}: {e}")))?;
                    (
                        Some(ip_path),
                        Some(std::io::BufWriter::with_capacity(256 * 1024, ifile)),
                    )
                };
                let (vp, val_writer) = if band_val_nnz[b] == 0 {
                    (None, None)
                } else {
                    let vp_path = dir.join(format!("band_{b}.val"));
                    let vfile = std::fs::File::create(&vp_path)
                        .map_err(|e| PyValueError::new_err(format!("create {vp_path:?}: {e}")))?;
                    (
                        Some(vp_path),
                        Some(std::io::BufWriter::with_capacity(256 * 1024, vfile)),
                    )
                };
                ind_paths.push(ip);
                val_paths.push(vp);
                writers.push(BandFileWriters {
                    ind_writer,
                    val_writer,
                });
            }
        }

        Ok(Self {
            row_lookup: FastLookup::try_from_ids(&row_s).map_err(PyValueError::new_err)?,
            col_lookup: FastLookup::try_from_ids(&col_s).map_err(PyValueError::new_err)?,
            is_binary: bin_s.into_owned(),
            scale: scale_s.into_owned(),
            col_nnz: col_nnz_v,
            col_is_indicator: ind_s.into_owned(),
            band_starts: band_starts_v,
            col_to_band,
            col_local_idx,
            inv_order: inv_vec,
            n_cols,
            n_bands,
            inmem_ind_indptr,
            inmem_ind_rows,
            inmem_ind_cursors,
            inmem_val_indptr,
            inmem_val_rows,
            inmem_val_vals,
            inmem_val_cursors,
            ind_paths,
            val_paths,
            writers,
            pending: None,
            finished_push: false,
            ok: true,
        })
    }

    fn push_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if self.finished_push {
            return Err(PyValueError::new_err(
                "cannot call push_batch after finish_push",
            ));
        }
        if !self.ok {
            return Ok(false);
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = IntArray::extract(cols, "cols")?;
        let val_h = ValArray::extract(vals, "vals")?;
        let row_v = row_h.view();
        let col_v = col_h.view();
        let val_v = val_h.view();
        let n = row_v.len();
        if col_v.len() != n || val_v.len() != n {
            return Err(PyValueError::new_err("rows, cols, and vals lengths differ"));
        }
        if n == 0 || self.n_cols == 0 {
            return Ok(true);
        }

        let mut prefix_end = 0usize;
        if let Some(prev) = self.pending {
            while prefix_end < n && row_v.get_i64(prefix_end) == prev.raw_row {
                prefix_end += 1;
            }
        }
        if prefix_end > 0 {
            let mut to_emit: Vec<PendingCell> = Vec::new();
            let mut cur = self.pending;
            let row_lookup = &self.row_lookup;
            let col_lookup = &self.col_lookup;
            let ok = py.detach(|| {
                for pos in 0..prefix_end {
                    let raw_r = row_v.get_i64(pos);
                    let rp = row_lookup.get(raw_r);
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get(col_v.get_i64(pos));
                    if cp < 0 {
                        continue;
                    }
                    let raw_val = val_v.get_f64(pos);
                    let val = f64::from(raw_val as f32);
                    if !val.is_finite() {
                        return false;
                    }
                    if let Some(mut prev) = cur {
                        if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                            return false;
                        }
                        if rp == prev.rp && cp == prev.cp {
                            prev.merge(val);
                            cur = Some(prev);
                            continue;
                        }
                        to_emit.push(prev);
                    }
                    cur = Some(PendingCell::new(raw_r, rp, cp, val));
                }
                true
            });
            self.pending = cur;
            if !ok {
                self.ok = false;
                return Ok(false);
            }
            for cell in to_emit {
                if !self.emit_cell_direct(cell).map_err(PyValueError::new_err)? {
                    self.ok = false;
                    return Ok(false);
                }
            }
        }

        let rem = n - prefix_end;
        if rem == 0 {
            return Ok(true);
        }

        let max_workers = if rem >= PARALLEL_THRESHOLD {
            rayon::current_num_threads()
                .clamp(1, 8)
                .min(rem / 65_536)
                .max(1)
        } else {
            1
        };
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(max_workers);
        let mut cut_prev = prefix_end;
        for w in 1..max_workers {
            let mut cut = prefix_end + (w * rem) / max_workers;
            if cut > cut_prev {
                let anchor = row_v.get_i64(cut - 1);
                while cut < n && row_v.get_i64(cut) == anchor {
                    cut += 1;
                }
            }
            if cut > cut_prev {
                ranges.push((cut_prev, cut));
                cut_prev = cut;
            }
        }
        if cut_prev < n {
            ranges.push((cut_prev, n));
        }

        let row_lookup = &self.row_lookup;
        let col_lookup = &self.col_lookup;
        let is_binary = &self.is_binary;
        let scale = &self.scale;
        let col_is_indicator = &self.col_is_indicator;
        let col_to_band = &self.col_to_band;
        let col_local_idx = &self.col_local_idx;
        let inv_order = self.inv_order.as_deref();
        let n_bands = self.n_bands;

        if n_bands == 1 {
            struct InMemSlice {
                ind_entries: Vec<(i32, u32)>,
                val_entries: Vec<(i32, u32, f32)>,
                first_rp: i32,
                first_cp: i32,
                pending: Option<PendingCell>,
                ok: bool,
            }
            let slices: Vec<InMemSlice> = py.detach(|| {
                ranges
                    .into_par_iter()
                    .map(|(s, e)| {
                        let mut ind_entries: Vec<(i32, u32)> = Vec::new();
                        let mut val_entries: Vec<(i32, u32, f32)> = Vec::new();
                        let mut first_rp = -1_i32;
                        let mut first_cp = -1_i32;
                        let mut cur: Option<PendingCell> = None;
                        let mut has_last_r = false;
                        let mut last_raw_r = 0_i64;
                        let mut last_rp = -1_i32;
                        for pos in s..e {
                            let raw_r = row_v.get_i64(pos);
                            let rp = if has_last_r && raw_r == last_raw_r {
                                last_rp
                            } else {
                                let found = row_lookup.get(raw_r);
                                has_last_r = true;
                                last_raw_r = raw_r;
                                last_rp = found;
                                found
                            };
                            if rp < 0 {
                                continue;
                            }
                            let cp = col_lookup.get(col_v.get_i64(pos));
                            if cp < 0 {
                                continue;
                            }
                            let raw_val = val_v.get_f64(pos);
                            let val = f64::from(raw_val as f32);
                            if !val.is_finite() {
                                return InMemSlice {
                                    ind_entries,
                                    val_entries,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    ok: false,
                                };
                            }
                            if let Some(mut prev) = cur {
                                if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                                    return InMemSlice {
                                        ind_entries,
                                        val_entries,
                                        first_rp,
                                        first_cp,
                                        pending: cur,
                                        ok: false,
                                    };
                                }
                                if rp == prev.rp && cp == prev.cp {
                                    prev.merge(val);
                                    cur = Some(prev);
                                    continue;
                                }
                                match Self::encode_entry(prev, is_binary, scale, inv_order) {
                                    EncodedCell::Zero => {}
                                    EncodedCell::NonFinite => {
                                        return InMemSlice {
                                            ind_entries,
                                            val_entries,
                                            first_rp,
                                            first_cp,
                                            pending: cur,
                                            ok: false,
                                        };
                                    }
                                    EncodedCell::Value(out_r, c_idx, v_s) => {
                                        let lc = col_local_idx[c_idx];
                                        if col_is_indicator[c_idx] {
                                            ind_entries.push((out_r, lc));
                                        } else {
                                            val_entries.push((out_r, lc, v_s));
                                        }
                                    }
                                }
                                cur = Some(PendingCell::new(raw_r, rp, cp, val));
                            } else {
                                first_rp = rp;
                                first_cp = cp;
                                cur = Some(PendingCell::new(raw_r, rp, cp, val));
                            }
                        }
                        InMemSlice {
                            ind_entries,
                            val_entries,
                            first_rp,
                            first_cp,
                            pending: cur,
                            ok: true,
                        }
                    })
                    .collect()
            });

            for sl in slices {
                if !sl.ok {
                    self.ok = false;
                    return Ok(false);
                }
                let Some(tail) = sl.pending else {
                    continue;
                };
                if let Some(prev) = self.pending.take() {
                    if sl.first_rp < prev.rp || (sl.first_rp == prev.rp && sl.first_cp <= prev.cp) {
                        self.ok = false;
                        return Ok(false);
                    }
                    if !self.emit_cell_direct(prev).map_err(PyValueError::new_err)? {
                        self.ok = false;
                        return Ok(false);
                    }
                }
                let inmem_ind_indptr = &self.inmem_ind_indptr;
                let inmem_ind_rows = &mut self.inmem_ind_rows;
                let inmem_ind_cursors = &mut self.inmem_ind_cursors;
                let inmem_val_indptr = &self.inmem_val_indptr;
                let inmem_val_rows = &mut self.inmem_val_rows;
                let inmem_val_vals = &mut self.inmem_val_vals;
                let inmem_val_cursors = &mut self.inmem_val_cursors;
                let res: Result<(), String> = py.detach(|| {
                    for (out_r, lc_u32) in sl.ind_entries {
                        let lc = lc_u32 as usize;
                        let cur = inmem_ind_cursors[lc];
                        if cur >= inmem_ind_indptr[lc + 1] {
                            return Err("CscBandStreamer overflowed indicator nnz".to_string());
                        }
                        inmem_ind_rows[cur] = out_r;
                        inmem_ind_cursors[lc] = cur + 1;
                    }
                    for (out_r, lc_u32, v_s) in sl.val_entries {
                        let lc = lc_u32 as usize;
                        let cur = inmem_val_cursors[lc];
                        if cur >= inmem_val_indptr[lc + 1] {
                            return Err("CscBandStreamer overflowed sparse nnz".to_string());
                        }
                        inmem_val_rows[cur] = out_r;
                        inmem_val_vals[cur] = v_s;
                        inmem_val_cursors[lc] = cur + 1;
                    }
                    Ok(())
                });
                res.map_err(PyValueError::new_err)?;
                self.pending = Some(tail);
            }
            return Ok(true);
        }

        // Multi-band spill path: Rayon workers encode compact 8B/12B records into thread-local
        // per-band byte buffers; main thread writes them sequentially to band BufWriters.
        struct SpillSlice {
            ind_bufs: Vec<Vec<u8>>,
            val_bufs: Vec<Vec<u8>>,
            first_rp: i32,
            first_cp: i32,
            pending: Option<PendingCell>,
            ok: bool,
        }

        let slices: Vec<SpillSlice> = py.detach(|| {
            ranges
                .into_par_iter()
                .map(|(s, e)| {
                    let mut ind_bufs: Vec<Vec<u8>> = (0..n_bands).map(|_| Vec::new()).collect();
                    let mut val_bufs: Vec<Vec<u8>> = (0..n_bands).map(|_| Vec::new()).collect();
                    let mut first_rp = -1_i32;
                    let mut first_cp = -1_i32;
                    let mut cur: Option<PendingCell> = None;
                    let mut has_last_r = false;
                    let mut last_raw_r = 0_i64;
                    let mut last_rp = -1_i32;
                    for pos in s..e {
                        let raw_r = row_v.get_i64(pos);
                        let rp = if has_last_r && raw_r == last_raw_r {
                            last_rp
                        } else {
                            let found = row_lookup.get(raw_r);
                            has_last_r = true;
                            last_raw_r = raw_r;
                            last_rp = found;
                            found
                        };
                        if rp < 0 {
                            continue;
                        }
                        let cp = col_lookup.get(col_v.get_i64(pos));
                        if cp < 0 {
                            continue;
                        }
                        let raw_val = val_v.get_f64(pos);
                        let val = f64::from(raw_val as f32);
                        if !val.is_finite() {
                            return SpillSlice {
                                ind_bufs,
                                val_bufs,
                                first_rp,
                                first_cp,
                                pending: cur,
                                ok: false,
                            };
                        }
                        if let Some(mut prev) = cur {
                            if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                                return SpillSlice {
                                    ind_bufs,
                                    val_bufs,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    ok: false,
                                };
                            }
                            if rp == prev.rp && cp == prev.cp {
                                prev.merge(val);
                                cur = Some(prev);
                                continue;
                            }
                            match Self::encode_entry(prev, is_binary, scale, inv_order) {
                                EncodedCell::Zero => {}
                                EncodedCell::NonFinite => {
                                    return SpillSlice {
                                        ind_bufs,
                                        val_bufs,
                                        first_rp,
                                        first_cp,
                                        pending: cur,
                                        ok: false,
                                    };
                                }
                                EncodedCell::Value(out_r, c_idx, v_s) => {
                                    let b = col_to_band[c_idx] as usize;
                                    let lc = col_local_idx[c_idx];
                                    if col_is_indicator[c_idx] {
                                        ind_bufs[b].extend_from_slice(&out_r.to_le_bytes());
                                        ind_bufs[b].extend_from_slice(&lc.to_le_bytes());
                                    } else {
                                        val_bufs[b].extend_from_slice(&out_r.to_le_bytes());
                                        val_bufs[b].extend_from_slice(&lc.to_le_bytes());
                                        val_bufs[b].extend_from_slice(&v_s.to_le_bytes());
                                    }
                                }
                            }
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        } else {
                            first_rp = rp;
                            first_cp = cp;
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        }
                    }
                    SpillSlice {
                        ind_bufs,
                        val_bufs,
                        first_rp,
                        first_cp,
                        pending: cur,
                        ok: true,
                    }
                })
                .collect()
        });

        for sl in slices {
            if !sl.ok {
                self.ok = false;
                return Ok(false);
            }
            let Some(tail) = sl.pending else {
                continue;
            };
            if let Some(prev) = self.pending.take() {
                if sl.first_rp < prev.rp || (sl.first_rp == prev.rp && sl.first_cp <= prev.cp) {
                    self.ok = false;
                    return Ok(false);
                }
                if !self.emit_cell_direct(prev).map_err(PyValueError::new_err)? {
                    self.ok = false;
                    return Ok(false);
                }
            }
            let writers = &mut self.writers;
            let write_res: Result<(), String> = py.detach(|| {
                use std::io::Write;
                for (b, writer) in writers.iter_mut().enumerate() {
                    if !sl.ind_bufs[b].is_empty() {
                        let iw = writer
                            .ind_writer
                            .as_mut()
                            .ok_or_else(|| format!("band {b} ind spill overflowed 0-nnz band"))?;
                        iw.write_all(&sl.ind_bufs[b])
                            .map_err(|e| format!("band {b} ind write failed: {e}"))?;
                    }
                    if !sl.val_bufs[b].is_empty() {
                        let vw = writer
                            .val_writer
                            .as_mut()
                            .ok_or_else(|| format!("band {b} val spill overflowed 0-nnz band"))?;
                        vw.write_all(&sl.val_bufs[b])
                            .map_err(|e| format!("band {b} val write failed: {e}"))?;
                    }
                }
                Ok(())
            });
            write_res.map_err(PyValueError::new_err)?;
            self.pending = Some(tail);
        }
        Ok(true)
    }

    fn finish_push(&mut self, py: Python<'_>) -> PyResult<bool> {
        if self.finished_push {
            return Ok(self.ok);
        }
        self.finished_push = true;
        if !self.ok {
            self.writers.clear();
            return Ok(false);
        }
        if let Some(prev) = self.pending.take() {
            if !self.emit_cell_direct(prev).map_err(PyValueError::new_err)? {
                self.ok = false;
                self.writers.clear();
                return Ok(false);
            }
        }
        let mut writers = std::mem::take(&mut self.writers);
        let flush_res: Result<(), String> = py.detach(|| {
            use std::io::Write;
            for w in &mut writers {
                if let Some(iw) = w.ind_writer.as_mut() {
                    iw.flush()
                        .map_err(|e| format!("band ind flush failed: {e}"))?;
                }
                if let Some(vw) = w.val_writer.as_mut() {
                    vw.flush()
                        .map_err(|e| format!("band val flush failed: {e}"))?;
                }
            }
            drop(writers);
            Ok(())
        });
        flush_res.map_err(PyValueError::new_err)?;
        Ok(true)
    }

    #[allow(clippy::type_complexity)]
    fn take_band(
        &mut self,
        py: Python<'_>,
        band_idx: usize,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        if !self.finished_push {
            return Err(PyValueError::new_err(
                "finish_push must be called before take_band",
            ));
        }
        if !self.ok {
            return Err(PyValueError::new_err(
                "CscBandStreamer aborted due to unsorted or non-finite input",
            ));
        }
        if band_idx >= self.n_bands {
            return Err(PyValueError::new_err("band_idx out of range"));
        }
        let c0 = self.band_starts[band_idx];
        let c1 = self.band_starts[band_idx + 1];
        let need_sort = self.inv_order.is_some();

        let (ind_indptr, ind_rows, val_indptr, val_rows, val_vals): (
            Vec<usize>,
            Vec<i32>,
            Vec<usize>,
            Vec<i32>,
            Vec<f32>,
        ) = if self.n_bands == 1 {
            let ind_indptr = std::mem::take(&mut self.inmem_ind_indptr);
            let mut ind_rows = std::mem::take(&mut self.inmem_ind_rows);
            let ind_cursors = std::mem::take(&mut self.inmem_ind_cursors);
            let val_indptr = std::mem::take(&mut self.inmem_val_indptr);
            let mut val_rows = std::mem::take(&mut self.inmem_val_rows);
            let mut val_vals = std::mem::take(&mut self.inmem_val_vals);
            let val_cursors = std::mem::take(&mut self.inmem_val_cursors);
            py.detach(|| -> Result<(), String> {
                for (c, &cur) in ind_cursors.iter().enumerate() {
                    if cur != ind_indptr[c + 1] {
                        return Err(format!(
                            "indicator col {c} received {} entries, expected {}",
                            cur - ind_indptr[c],
                            ind_indptr[c + 1] - ind_indptr[c]
                        ));
                    }
                }
                for (c, &cur) in val_cursors.iter().enumerate() {
                    if cur != val_indptr[c + 1] {
                        return Err(format!(
                            "sparse col {c} received {} entries, expected {}",
                            cur - val_indptr[c],
                            val_indptr[c + 1] - val_indptr[c]
                        ));
                    }
                }
                if need_sort {
                    Self::sort_ind_columns_parallel(&ind_indptr, &mut ind_rows);
                    Self::sort_val_columns_parallel(&val_indptr, &mut val_rows, &mut val_vals);
                }
                Ok(())
            })
            .map_err(PyValueError::new_err)?;
            (ind_indptr, ind_rows, val_indptr, val_rows, val_vals)
        } else {
            let col_nnz_slice = &self.col_nnz[c0..c1];
            let col_ind_slice = &self.col_is_indicator[c0..c1];
            let ind_path = self.ind_paths[band_idx].clone();
            let val_path = self.val_paths[band_idx].clone();
            py.detach(
                || -> Result<(Vec<usize>, Vec<i32>, Vec<usize>, Vec<i32>, Vec<f32>), String> {
                    use std::io::Read;
                    let mut ind_indptr = vec![0usize];
                    let mut val_indptr = vec![0usize];
                    let mut ind_acc = 0usize;
                    let mut val_acc = 0usize;
                    for (&cnt, &is_ind) in col_nnz_slice.iter().zip(col_ind_slice.iter()) {
                        if is_ind {
                            ind_acc += cnt;
                            ind_indptr.push(ind_acc);
                        } else {
                            val_acc += cnt;
                            val_indptr.push(val_acc);
                        }
                    }
                    let mut ind_cursors = ind_indptr[..ind_indptr.len() - 1].to_vec();
                    let mut val_cursors = val_indptr[..val_indptr.len() - 1].to_vec();
                    let mut ind_rows = vec![0_i32; ind_acc];
                    let mut val_rows = vec![0_i32; val_acc];
                    let mut val_vals = vec![0.0_f32; val_acc];

                    if let Some(ip) = &ind_path {
                        let mut f = std::fs::File::open(ip)
                            .map_err(|e| format!("open {ip:?}: {e}"))?;
                        let mut buf = vec![0u8; 1024 * 1024]; // exact multiple of 8
                        let mut carry = 0usize;
                        loop {
                            let nread = match f.read(&mut buf[carry..]) {
                                Ok(n) => n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(e) => return Err(format!("read {ip:?}: {e}")),
                            };
                            if nread == 0 {
                                if carry != 0 {
                                    return Err("truncated indicator band spill file".to_string());
                                }
                                break;
                            }
                            let total = carry + nread;
                            let usable = total - (total % 8);
                            for chunk in buf[..usable].chunks_exact(8) {
                                let out_r =
                                    i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                let lc =
                                    u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]])
                                        as usize;
                                let cur = ind_cursors[lc];
                                if cur >= ind_indptr[lc + 1] {
                                    return Err("band ind spill overflowed col nnz".to_string());
                                }
                                ind_rows[cur] = out_r;
                                ind_cursors[lc] = cur + 1;
                            }
                            carry = total - usable;
                            if carry > 0 {
                                buf.copy_within(usable..total, 0);
                            }
                        }
                        let _ = std::fs::remove_file(ip);
                    }

                    if let Some(vp) = &val_path {
                        let mut f = std::fs::File::open(vp)
                            .map_err(|e| format!("open {vp:?}: {e}"))?;
                        let mut buf = vec![0u8; 12 * 87_381]; // ~1 MiB, exact multiple of 12
                        let mut carry = 0usize;
                        loop {
                            let nread = match f.read(&mut buf[carry..]) {
                                Ok(n) => n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(e) => return Err(format!("read {vp:?}: {e}")),
                            };
                            if nread == 0 {
                                if carry != 0 {
                                    return Err("truncated value band spill file".to_string());
                                }
                                break;
                            }
                            let total = carry + nread;
                            let usable = total - (total % 12);
                            for chunk in buf[..usable].chunks_exact(12) {
                                let out_r =
                                    i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                let lc =
                                    u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]])
                                        as usize;
                                let v =
                                    f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                                let cur = val_cursors[lc];
                                if cur >= val_indptr[lc + 1] {
                                    return Err("band val spill overflowed col nnz".to_string());
                                }
                                val_rows[cur] = out_r;
                                val_vals[cur] = v;
                                val_cursors[lc] = cur + 1;
                            }
                            carry = total - usable;
                            if carry > 0 {
                                buf.copy_within(usable..total, 0);
                            }
                        }
                        let _ = std::fs::remove_file(vp);
                    }

                    for (c, &cur) in ind_cursors.iter().enumerate() {
                        if cur != ind_indptr[c + 1] {
                            return Err(format!(
                                "band {band_idx} ind col {c} received {} entries, expected {}",
                                cur - ind_indptr[c],
                                ind_indptr[c + 1] - ind_indptr[c]
                            ));
                        }
                    }
                    for (c, &cur) in val_cursors.iter().enumerate() {
                        if cur != val_indptr[c + 1] {
                            return Err(format!(
                                "band {band_idx} val col {c} received {} entries, expected {}",
                                cur - val_indptr[c],
                                val_indptr[c + 1] - val_indptr[c]
                            ));
                        }
                    }
                    if need_sort {
                        Self::sort_ind_columns_parallel(&ind_indptr, &mut ind_rows);
                        Self::sort_val_columns_parallel(&val_indptr, &mut val_rows, &mut val_vals);
                    }
                    Ok((ind_indptr, ind_rows, val_indptr, val_rows, val_vals))
                },
            )
            .map_err(PyValueError::new_err)?
        };

        let to_py_indptr = |v: Vec<usize>| -> Py<PyAny> {
            let total = *v.last().unwrap_or(&0);
            if total <= i32::MAX as usize {
                let small: Vec<i32> = v.into_iter().map(|x| x as i32).collect();
                PyArray1::from_vec(py, small).into_any().unbind()
            } else {
                let wide: Vec<i64> = v.into_iter().map(|x| x as i64).collect();
                PyArray1::from_vec(py, wide).into_any().unbind()
            }
        };
        let py_ind_indptr = to_py_indptr(ind_indptr);
        let py_ind_rows = PyArray1::from_vec(py, ind_rows).into_any().unbind();
        let py_val_indptr = to_py_indptr(val_indptr);
        let py_val_rows = PyArray1::from_vec(py, val_rows).into_any().unbind();
        let py_val_vals = PyArray1::from_vec(py, val_vals).into_any().unbind();
        Ok((
            py_ind_indptr,
            py_ind_rows,
            py_val_indptr,
            py_val_rows,
            py_val_vals,
        ))
    }
}

/// Single-pass streaming linear predictor (``X @ w``) over sorted Parquet for sparse linear models.
///
/// Only touches the active (non-zero coefficient) covariates, canonicalizing duplicate cells in
/// ``float32`` identically to ``CsrStreamBuilder`` + ``scale_csr_data`` while allocating only
/// ``O(n_rows)`` RAM (zero SciPy CSR materialization). Aborts cleanly (``None``) on unsorted or
/// non-finite active entries so the caller can fall back to the CSR path.
#[pyclass]
pub(crate) struct ParquetLinearDotAccumulator {
    row_lookup: FastLookup,
    col_lookup: FastLookup,
    is_binary: Vec<bool>,
    scale: Vec<f64>,
    weights: Vec<f64>,
    eta: Vec<f64>,
    pending: Option<PendingCell>,
    ok: bool,
}

impl ParquetLinearDotAccumulator {
    #[inline]
    fn cell_contrib(
        cell: PendingCell,
        is_binary: &[bool],
        scale: &[f64],
        weights: &[f64],
    ) -> Option<f64> {
        let col = cell.cp as usize;
        let v_raw = canonical_cell_f32(cell, is_binary);
        if !v_raw.is_finite() {
            return None;
        }
        if v_raw == 0.0 {
            return Some(0.0);
        }
        let s = scale[col];
        let v_scaled = if s == 1.0 {
            v_raw
        } else {
            (f64::from(v_raw) / s) as f32
        };
        if !v_scaled.is_finite() {
            return None;
        }
        let contrib = f64::from(v_scaled) * weights[col];
        if contrib.is_finite() {
            Some(contrib)
        } else {
            None
        }
    }
}

#[pymethods]
impl ParquetLinearDotAccumulator {
    #[new]
    fn new(
        row_ids: PyReadonlyArray1<'_, i64>,
        covariate_ids: PyReadonlyArray1<'_, i64>,
        is_binary: PyReadonlyArray1<'_, bool>,
        scale: PyReadonlyArray1<'_, f64>,
        weights: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let row_s = cow_slice(&row_ids);
        let col_s = cow_slice(&covariate_ids);
        let bin_s = cow_slice(&is_binary);
        let scale_s = cow_slice(&scale);
        let w_s = cow_slice(&weights);
        let n_rows = row_s.len();
        let n_cols = col_s.len();
        if bin_s.len() != n_cols || scale_s.len() != n_cols || w_s.len() != n_cols {
            return Err(PyValueError::new_err(
                "is_binary, scale, and weights must match covariate_ids length",
            ));
        }
        Ok(Self {
            row_lookup: FastLookup::try_from_ids(&row_s).map_err(PyValueError::new_err)?,
            col_lookup: FastLookup::try_from_ids(&col_s).map_err(PyValueError::new_err)?,
            is_binary: bin_s.into_owned(),
            scale: scale_s.into_owned(),
            weights: w_s.into_owned(),
            eta: vec![0.0_f64; n_rows],
            pending: None,
            ok: true,
        })
    }

    fn update_batch(
        &mut self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if !self.ok {
            return Ok(false);
        }
        let row_h = IntArray::extract(rows, "rows")?;
        let col_h = IntArray::extract(cols, "cols")?;
        let val_h = ValArray::extract(vals, "vals")?;
        let row_v = row_h.view();
        let col_v = col_h.view();
        let val_v = val_h.view();
        let n = row_v.len();
        if col_v.len() != n || val_v.len() != n {
            return Err(PyValueError::new_err("rows, cols, and vals lengths differ"));
        }
        if n == 0 || self.weights.is_empty() || self.eta.is_empty() {
            return Ok(true);
        }

        let mut prefix_end = 0usize;
        if let Some(prev) = self.pending {
            while prefix_end < n && row_v.get_i64(prefix_end) == prev.raw_row {
                prefix_end += 1;
            }
        }
        if prefix_end > 0 {
            let row_lookup = &self.row_lookup;
            let col_lookup = &self.col_lookup;
            let is_binary = &self.is_binary;
            let scale = &self.scale;
            let weights = &self.weights;
            let eta = &mut self.eta;
            let mut cur = self.pending;
            let ok = py.detach(|| {
                for pos in 0..prefix_end {
                    let raw_r = row_v.get_i64(pos);
                    let rp = row_lookup.get(raw_r);
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get(col_v.get_i64(pos));
                    if cp < 0 {
                        continue;
                    }
                    let raw_val = val_v.get_f64(pos);
                    let val = f64::from(raw_val as f32);
                    if !val.is_finite() {
                        return false;
                    }
                    if let Some(mut prev) = cur {
                        if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                            return false;
                        }
                        if rp == prev.rp && cp == prev.cp {
                            prev.merge(val);
                            cur = Some(prev);
                            continue;
                        }
                        let Some(c) = Self::cell_contrib(prev, is_binary, scale, weights) else {
                            return false;
                        };
                        eta[prev.rp as usize] += c;
                    }
                    cur = Some(PendingCell::new(raw_r, rp, cp, val));
                }
                true
            });
            self.pending = cur;
            if !ok {
                self.ok = false;
                return Ok(false);
            }
        }

        let rem = n - prefix_end;
        if rem == 0 {
            return Ok(true);
        }

        let max_workers = if rem >= PARALLEL_THRESHOLD {
            rayon::current_num_threads()
                .clamp(1, 8)
                .min(rem / 65_536)
                .max(1)
        } else {
            1
        };
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(max_workers);
        let mut cut_prev = prefix_end;
        for w in 1..max_workers {
            let mut cut = prefix_end + (w * rem) / max_workers;
            if cut > cut_prev {
                let anchor = row_v.get_i64(cut - 1);
                while cut < n && row_v.get_i64(cut) == anchor {
                    cut += 1;
                }
            }
            if cut > cut_prev {
                ranges.push((cut_prev, cut));
                cut_prev = cut;
            }
        }
        if cut_prev < n {
            ranges.push((cut_prev, n));
        }

        struct DotSlice {
            updates: Vec<(i32, f64)>,
            first_rp: i32,
            first_cp: i32,
            pending: Option<PendingCell>,
            ok: bool,
        }

        let row_lookup = &self.row_lookup;
        let col_lookup = &self.col_lookup;
        let is_binary = &self.is_binary;
        let scale = &self.scale;
        let weights = &self.weights;

        let slices: Vec<DotSlice> = py.detach(|| {
            ranges
                .into_par_iter()
                .map(|(s, e)| {
                    let mut updates: Vec<(i32, f64)> = Vec::new();
                    let mut first_rp = -1_i32;
                    let mut first_cp = -1_i32;
                    let mut cur: Option<PendingCell> = None;
                    let mut acc_rp = -1_i32;
                    let mut acc_sum = 0.0_f64;
                    let mut has_last_r = false;
                    let mut last_raw_r = 0_i64;
                    let mut last_rp = -1_i32;
                    for pos in s..e {
                        let raw_r = row_v.get_i64(pos);
                        let rp = if has_last_r && raw_r == last_raw_r {
                            last_rp
                        } else {
                            let found = row_lookup.get(raw_r);
                            has_last_r = true;
                            last_raw_r = raw_r;
                            last_rp = found;
                            found
                        };
                        if rp < 0 {
                            continue;
                        }
                        let cp = col_lookup.get(col_v.get_i64(pos));
                        if cp < 0 {
                            continue;
                        }
                        let raw_val = val_v.get_f64(pos);
                        let val = f64::from(raw_val as f32);
                        if !val.is_finite() {
                            return DotSlice {
                                updates,
                                first_rp,
                                first_cp,
                                pending: cur,
                                ok: false,
                            };
                        }
                        if let Some(mut prev) = cur {
                            if rp < prev.rp || (rp == prev.rp && cp < prev.cp) {
                                return DotSlice {
                                    updates,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    ok: false,
                                };
                            }
                            if rp == prev.rp && cp == prev.cp {
                                prev.merge(val);
                                cur = Some(prev);
                                continue;
                            }
                            let Some(contrib) = Self::cell_contrib(prev, is_binary, scale, weights)
                            else {
                                return DotSlice {
                                    updates,
                                    first_rp,
                                    first_cp,
                                    pending: cur,
                                    ok: false,
                                };
                            };
                            if contrib != 0.0 {
                                if prev.rp == acc_rp {
                                    acc_sum += contrib;
                                } else {
                                    if acc_rp >= 0 && acc_sum != 0.0 {
                                        updates.push((acc_rp, acc_sum));
                                    }
                                    acc_rp = prev.rp;
                                    acc_sum = contrib;
                                }
                            }
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        } else {
                            first_rp = rp;
                            first_cp = cp;
                            cur = Some(PendingCell::new(raw_r, rp, cp, val));
                        }
                    }
                    if acc_rp >= 0 && acc_sum != 0.0 {
                        updates.push((acc_rp, acc_sum));
                    }
                    DotSlice {
                        updates,
                        first_rp,
                        first_cp,
                        pending: cur,
                        ok: true,
                    }
                })
                .collect()
        });

        for sl in slices {
            if !sl.ok {
                self.ok = false;
                return Ok(false);
            }
            let Some(tail) = sl.pending else {
                continue;
            };
            if let Some(prev) = self.pending.take() {
                if sl.first_rp < prev.rp || (sl.first_rp == prev.rp && sl.first_cp <= prev.cp) {
                    self.ok = false;
                    return Ok(false);
                }
                let Some(c) = Self::cell_contrib(prev, &self.is_binary, &self.scale, &self.weights)
                else {
                    self.ok = false;
                    return Ok(false);
                };
                self.eta[prev.rp as usize] += c;
            }
            for (rp, delta) in sl.updates {
                self.eta[rp as usize] += delta;
            }
            self.pending = Some(tail);
        }
        Ok(true)
    }

    fn finish<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        if !self.ok {
            return None;
        }
        if let Some(prev) = self.pending.take() {
            let c = Self::cell_contrib(prev, &self.is_binary, &self.scale, &self.weights)?;
            self.eta[prev.rp as usize] += c;
        }
        Some(PyArray1::from_vec(py, std::mem::take(&mut self.eta)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn reference_expand(
        rows: &[i64],
        concepts: &[i64],
        masks: &[u64],
        desc_s: &[i64],
        off_s: &[i64],
        anc_s: &[i64],
        excl_s: Option<&[i64]>,
        n_flags: usize,
        has_enclosing: bool,
    ) -> ExpandBucketRustOut {
        let total_windows = usize::from(has_enclosing) + n_flags;
        let win_off = usize::from(has_enclosing);
        let mut desc_map: FxHashMap<i64, (usize, usize)> = FxHashMap::default();
        for (i, &d) in desc_s.iter().enumerate() {
            desc_map.insert(d, (off_s[i] as usize, off_s[i + 1] as usize));
        }
        let excl_set: FxHashSet<i64> = match excl_s {
            Some(es) => es.iter().copied().collect(),
            None => FxHashSet::default(),
        };

        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| rows[i]);

        let mut win_pairs: Vec<(Vec<i32>, Vec<i64>)> =
            (0..total_windows).map(|_| (Vec::new(), Vec::new())).collect();
        let mut uniq_sets: Vec<FxHashSet<i64>> =
            (0..total_windows).map(|_| FxHashSet::default()).collect();

        let mut i = 0usize;
        while i < order.len() {
            let r = rows[order[i]] as i32;
            let mut scratch: Vec<(i64, u64)> = Vec::new();
            while i < order.len() && rows[order[i]] as i32 == r {
                let pos = order[i];
                let cid = concepts[pos];
                let mask = masks[pos];
                if !excl_set.contains(&cid) {
                    scratch.push((cid, mask));
                }
                if let Some(&(e0, e1)) = desc_map.get(&cid) {
                    for &anc in &anc_s[e0..e1] {
                        scratch.push((anc, mask));
                    }
                }
                i += 1;
            }
            scratch.sort_unstable_by_key(|&(k, _)| k);
            let mut k_i = 0usize;
            while k_i < scratch.len() {
                let key = scratch[k_i].0;
                let mut agg = scratch[k_i].1;
                let mut k_j = k_i + 1;
                while k_j < scratch.len() && scratch[k_j].0 == key {
                    agg |= scratch[k_j].1;
                    k_j += 1;
                }
                if has_enclosing {
                    win_pairs[0].0.push(r);
                    win_pairs[0].1.push(key);
                    uniq_sets[0].insert(key);
                }
                let mut rem = agg;
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    if b < n_flags {
                        let w = win_off + b;
                        win_pairs[w].0.push(r);
                        win_pairs[w].1.push(key);
                        uniq_sets[w].insert(key);
                    }
                    rem &= rem - 1;
                }
                k_i = k_j;
            }
        }
        let win_uniqs: Vec<Vec<i64>> = uniq_sets
            .into_iter()
            .map(|s| {
                let mut v: Vec<i64> = s.into_iter().collect();
                v.sort_unstable();
                v
            })
            .collect();
        (win_pairs, win_uniqs)
    }

    #[test]
    fn expand_concept_bucket_edge_cases_match_reference() {
        // Mix of indexed concepts, unindexed direct concepts, excluded concepts with kept ancestors,
        // duplicate desc_keys (last wins), high mask bits >= n_flags, negative row_ids, ties.
        let rows: Vec<i64> = vec![10, -5, 10, 0, -5, 10, 0, 2];
        let concepts: Vec<i64> = vec![100, 200, 100, 999, 300, 200, 100, 500];
        let masks: Vec<u64> = vec![0b001, 0b010, 0b100, 0b000, 0b111, 0b000, 0b010, 0b1000];
        // Duplicate desc_key 100: first maps to [1000, 1001], second maps to [1002, 50].
        // Concept 200 is excluded directly, but its ancestor 2000 must still be emitted.
        // Concept 300 has 0 ancestors; 500 is unindexed and excluded; 999 is unindexed and kept.
        let desc_s = vec![100, 200, 300, 100];
        let off_s = vec![0, 2, 3, 3, 5];
        let anc_s = vec![1000, 1001, 2000, 1002, 50];
        let excl_s = vec![200, 500];

        let row_v = IntSlice::I64(Cow::Borrowed(&rows));
        let conc_v = IntSlice::I64(Cow::Borrowed(&concepts));

        for &has_enclosing in &[false, true] {
            for &n_flags in &[0usize, 2, 3, 9, 64] {
                if !has_enclosing && n_flags == 0 {
                    continue;
                }
                let expected = reference_expand(
                    &rows,
                    &concepts,
                    &masks,
                    &desc_s,
                    &off_s,
                    &anc_s,
                    Some(&excl_s),
                    n_flags,
                    has_enclosing,
                );
                // Test both dense-array path and dense-sort fallback (limit = 0)
                for &limit in &[EXPAND_DENSE_ARRAY_LIMIT, 0usize] {
                    let actual = expand_concept_bucket_core(
                        &row_v,
                        &conc_v,
                        &masks,
                        &desc_s,
                        &off_s,
                        &anc_s,
                        Some(&excl_s),
                        n_flags,
                        has_enclosing,
                        limit,
                    )
                    .expect("expand_concept_bucket_core failed");
                    assert_eq!(actual, expected, "mismatch enc={has_enclosing} flags={n_flags} limit={limit}");
                }
            }
        }
    }

    #[test]
    fn expand_concept_bucket_parallel_large_and_fallback_paths() {
        // Exercises parallel coarse partition (>= 25_000 rows), u8 and u64 masks (n_flags=64),
        // unindexed direct concepts merged with dense concepts, excluded concepts, and dense_array_limit=0.
        let n = 30_000usize;
        let mut rows = Vec::with_capacity(n);
        let mut concepts = Vec::with_capacity(n);
        let mut masks = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        let n_desc = 200usize;
        let desc_s: Vec<i64> = (1..=(n_desc as i64)).collect();
        let mut off_s: Vec<i64> = vec![0];
        let mut anc_s: Vec<i64> = Vec::new();
        for d in 0..n_desc {
            let deg = (d % 5) + 1;
            for k in 0..deg {
                anc_s.push(1000 + ((d * 7 + k * 13) % 60) as i64);
            }
            off_s.push(anc_s.len() as i64);
        }
        let excl_s: Vec<i64> = vec![1, 5, 10, 50_001];

        for _ in 0..n {
            rows.push((next_u64() % 1_500) as i64 - 200);
            let r = next_u64() % 220;
            let cid = if r < 200 {
                (r + 1) as i64
            } else {
                50_000 + (r - 200) as i64 // unindexed direct concepts
            };
            concepts.push(cid);
            // Set bits across full u64 range including bit 63
            let m = (next_u64() & 0b111) | ((next_u64() & 1) << 63);
            masks.push(m);
        }

        let row_v = IntSlice::I64(Cow::Borrowed(&rows));
        let conc_v = IntSlice::I64(Cow::Borrowed(&concepts));

        for &(has_enclosing, n_flags) in &[(true, 2usize), (false, 3), (true, 64), (true, 0)] {
            let expected = reference_expand(
                &rows,
                &concepts,
                &masks,
                &desc_s,
                &off_s,
                &anc_s,
                Some(&excl_s),
                n_flags,
                has_enclosing,
            );
            for &limit in &[EXPAND_DENSE_ARRAY_LIMIT, 0usize] {
                let actual = expand_concept_bucket_core(
                    &row_v,
                    &conc_v,
                    &masks,
                    &desc_s,
                    &off_s,
                    &anc_s,
                    Some(&excl_s),
                    n_flags,
                    has_enclosing,
                    limit,
                )
                .expect("parallel expand failed");
                assert_eq!(actual, expected, "parallel mismatch enc={has_enclosing} flags={n_flags} limit={limit}");
            }
        }

        // Also test empty desc_s + large row_span (> SORT_MAX_ROW_SPAN) + single row_id
        let sparse_rows: Vec<i64> = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| if i % 1000 == 0 { 50_000_000 + r } else { r })
            .collect();
        let sparse_row_v = IntSlice::I64(Cow::Borrowed(&sparse_rows));
        let expected_sparse = reference_expand(
            &sparse_rows,
            &concepts,
            &masks,
            &[],
            &[],
            &[],
            Some(&excl_s),
            2,
            true,
        );
        let actual_sparse = expand_concept_bucket_core(
            &sparse_row_v,
            &conc_v,
            &masks,
            &[],
            &[],
            &[],
            Some(&excl_s),
            2,
            true,
            EXPAND_DENSE_ARRAY_LIMIT,
        )
        .expect("sparse empty-desc expand failed");
        assert_eq!(actual_sparse, expected_sparse);

        // Generation u16 wrap-around test (> 65_535 distinct row_ids in one bucket)
        let n_wrap = 70_000usize;
        let wrap_rows: Vec<i64> = (0..n_wrap as i64).collect();
        let wrap_concs: Vec<i64> = (0..n_wrap).map(|i| ((i % 10) + 1) as i64).collect();
        let wrap_masks: Vec<u64> = (0..n_wrap).map(|i| (i & 3) as u64).collect();
        let wr_v = IntSlice::I64(Cow::Borrowed(&wrap_rows));
        let wc_v = IntSlice::I64(Cow::Borrowed(&wrap_concs));
        let expected_wrap = reference_expand(
            &wrap_rows,
            &wrap_concs,
            &wrap_masks,
            &desc_s,
            &off_s,
            &anc_s,
            Some(&excl_s),
            2,
            true,
        );
        let actual_wrap = expand_concept_bucket_core(
            &wr_v,
            &wc_v,
            &wrap_masks,
            &desc_s,
            &off_s,
            &anc_s,
            Some(&excl_s),
            2,
            true,
            EXPAND_DENSE_ARRAY_LIMIT,
        )
        .expect("wrap expand failed");
        assert_eq!(actual_wrap, expected_wrap);

        // row_id out of i32 range error
        let bad_rows = vec![i64::from(i32::MAX) + 1];
        let bad_concs = vec![1_i64];
        let bad_masks = vec![1_u64];
        let err = expand_concept_bucket_core(
            &IntSlice::I64(Cow::Borrowed(&bad_rows)),
            &IntSlice::I64(Cow::Borrowed(&bad_concs)),
            &bad_masks,
            &desc_s,
            &off_s,
            &anc_s,
            None,
            1,
            true,
            EXPAND_DENSE_ARRAY_LIMIT,
        )
        .expect_err("expected i32 range error");
        assert!(err.contains("i32 range"));
    }
}
