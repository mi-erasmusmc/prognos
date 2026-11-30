//! Weighted binary, smoothed-calibration, and survival bootstrap kernels.

use std::borrow::Cow;

use numpy::ndarray::{Array2, Array3};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::csr::{cow_slice, IntArray, IntSlice};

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
    fn as_f64(self) -> f64;
}

impl CountVal for u8 {
    #[inline(always)]
    fn as_f64(self) -> f64 {
        f64::from(self)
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

/// Degree-8 Horner polynomial for `ln(1 + u)` valid to full `f64` precision for `|u| <= 0.02`.
#[inline]
fn fast_ln1p_small(u: f64) -> f64 {
    u * (1.0
        + u * (-0.5
            + u * (1.0 / 3.0
                + u * (-0.25 + u * (0.2 + u * (-1.0 / 6.0 + u * (1.0 / 7.0 - 0.125 * u)))))))
}

/// Degree-14 Horner polynomial for `expm1(z)` valid to full `f64` precision for `|z| <= 0.5`.
#[inline]
fn fast_expm1_half(z: f64) -> f64 {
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
    let p = INV_13 + z * INV_14;
    let p = INV_12 + z * p;
    let p = INV_11 + z * p;
    let p = INV_10 + z * p;
    let p = INV_9 + z * p;
    let p = INV_8 + z * p;
    let p = INV_7 + z * p;
    let p = INV_6 + z * p;
    let p = INV_5 + z * p;
    let p = INV_4 + z * p;
    let p = INV_3 + z * p;
    let p = 0.5 + z * p;
    z * (1.0 + z * p)
}

/// Range-reduced `expm1(z)` for `|z| <= 2.0` via two squaring steps from `fast_expm1_half(z / 4)`.
#[inline]
fn fast_expm1_2(z: f64) -> f64 {
    let e4 = fast_expm1_half(0.25 * z);
    let e2 = e4 * (2.0 + e4);
    e2 * (2.0 + e2)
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
    occ_n: Vec<f64>,
    occ_pos: Vec<f64>,
    occ_x: Vec<f64>,
    occ_x2: Vec<f64>,
    occ_pi: Vec<f64>,
    occ_l1pi: Vec<f64>,
    occ_ps: Vec<f64>,
    occ_l1ps: Vec<f64>,
}

struct BinaryHolder<'a> {
    person: IntArray<'a>,
    risk: PyReadonlyArray1<'a, f64>,
    y: PyReadonlyArray1<'a, f64>,
    risk_g: PyReadonlyArray1<'a, f64>,
    x_g: PyReadonlyArray1<'a, f64>,
    x2_g: PyReadonlyArray1<'a, f64>,
    starts: IntArray<'a>,
    l1p_i_g: PyReadonlyArray1<'a, f64>,
    p_i_g: PyReadonlyArray1<'a, f64>,
    l1p_s_g: PyReadonlyArray1<'a, f64>,
    p_s_g: PyReadonlyArray1<'a, f64>,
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
    x2_g: Cow<'a, [f64]>,
    starts: IntSlice<'a>,
    l1p_i_g: Cow<'a, [f64]>,
    p_i_g: Cow<'a, [f64]>,
    l1p_s_g: Cow<'a, [f64]>,
    p_s_g: Cow<'a, [f64]>,
    has_ties: bool,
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
) -> PyResult<BinaryHolder<'a>> {
    let person_h = IntArray::extract(person, "person")?;
    let starts_h = IntArray::extract(starts, "starts")?;
    let n = risk.shape()[0];
    if y.shape()[0] != n
        || person_h.view().len() != n
        || x.shape()[0] != n
        || x2.shape()[0] != n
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
        x2_g,
        starts: starts_h,
        l1p_i_g,
        p_i_g,
        l1p_s_g,
        p_s_g,
        has_ties,
        extreme,
        start_intercept,
        start_slope_a,
        start_slope_b,
    })
}

fn extract_binary_holder_tuple<'a>(tup: &Bound<'a, PyTuple>) -> PyResult<BinaryHolder<'a>> {
    if tup.len() != 18 {
        return Err(PyValueError::new_err(
            "binary group spec must have 18 elements",
        ));
    }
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
    )
}

impl<'a> BinaryHolder<'a> {
    fn view(&self) -> BinaryView<'_> {
        BinaryView {
            person: self.person.view(),
            risk: cow_slice(&self.risk),
            y: cow_slice(&self.y),
            risk_g: cow_slice(&self.risk_g),
            x_g: cow_slice(&self.x_g),
            x2_g: cow_slice(&self.x2_g),
            starts: self.starts.view(),
            l1p_i_g: cow_slice(&self.l1p_i_g),
            p_i_g: cow_slice(&self.p_i_g),
            l1p_s_g: cow_slice(&self.l1p_s_g),
            p_s_g: cow_slice(&self.p_s_g),
            has_ties: self.has_ties,
            extreme: self.extreme,
            start_intercept: self.start_intercept,
            start_slope_a: self.start_slope_a,
            start_slope_b: self.start_slope_b,
        }
    }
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
            for i in 0..occ_n.len() {
                let ni = occ_n[i];
                let pi_y = occ_pos[i];
                let p0 = occ_pi[i];
                let u = km1 * p0;
                let p = (k * p0) / (1.0 + u);
                let l1p = occ_l1pi[i] + fast_ln1p_small(u);
                let eta = a + occ_x[i];
                ll += pi_y * eta - ni * l1p;
                grad += pi_y - ni * p;
                hess += ni * p * (1.0 - p);
            }
        } else {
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
fn fit_binary_intercept_compact(
    scratch: &BinaryScratch,
    start: f64,
    x_min: f64,
    x_max: f64,
    first: (f64, f64, f64),
) -> Option<f64> {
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
                &scratch.occ_n,
                &scratch.occ_pos,
                &scratch.occ_x,
                &scratch.occ_pi,
                &scratch.occ_l1pi,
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
fn binary_slope_state_compact(
    occ_n: &[f64],
    occ_pos: &[f64],
    occ_x: &[f64],
    occ_x2: &[f64],
    occ_ps: &[f64],
    occ_l1ps: &[f64],
    start_slope: (f64, f64),
    x_min: f64,
    x_max: f64,
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let mut ll = 0.0_f64;
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut h00 = 0.0_f64;
    let mut h01 = 0.0_f64;
    let mut h11 = 0.0_f64;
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
            for i in 0..occ_n.len() {
                let ni = occ_n[i];
                let pi_y = occ_pos[i];
                let xi = occ_x[i];
                let x2i = occ_x2[i];
                let p0 = occ_ps[i];
                let km1 = fast_expm1_2(da + db * xi);
                let k = 1.0 + km1;
                let u = km1 * p0;
                let p = (k * p0) / (1.0 + u);
                let l1p = occ_l1ps[i] + fast_ln1p_small(u);
                let eta = a + b * xi;
                let r = pi_y - ni * p;
                let v = ni * p * (1.0 - p);
                ll += pi_y * eta - ni * l1p;
                g0 += r;
                g1 += r * xi;
                h00 += v;
                h01 += v * xi;
                h11 += v * x2i;
            }
        } else {
            for i in 0..occ_n.len() {
                let ni = occ_n[i];
                let pi_y = occ_pos[i];
                let xi = occ_x[i];
                let x2i = occ_x2[i];
                let p0 = occ_ps[i];
                let km1 = fast_expm1_2(da + db * xi);
                let k = 1.0 + km1;
                let u = km1 * p0;
                let p = (k * p0) / (1.0 + u);
                let l1p = occ_l1ps[i]
                    + if u.abs() <= 0.02 {
                        fast_ln1p_small(u)
                    } else {
                        u.ln_1p()
                    };
                let eta = a + b * xi;
                let r = pi_y - ni * p;
                let v = ni * p * (1.0 - p);
                ll += pi_y * eta - ni * l1p;
                g0 += r;
                g1 += r * xi;
                h00 += v;
                h01 += v * xi;
                h11 += v * x2i;
            }
        }
    } else {
        for i in 0..occ_n.len() {
            let ni = occ_n[i];
            let pi_y = occ_pos[i];
            let xi = occ_x[i];
            let x2i = occ_x2[i];
            let eta = a + b * xi;
            let (l1p, p) = log1pexp_and_sigmoid(eta);
            let r = pi_y - ni * p;
            let v = ni * p * (1.0 - p);
            ll += pi_y * eta - ni * l1p;
            g0 += r;
            g1 += r * xi;
            h00 += v;
            h01 += v * xi;
            h11 += v * x2i;
        }
    }
    (ll, g0, g1, h00, h01, h11)
}

fn fit_binary_slope_compact(
    scratch: &BinaryScratch,
    start: (f64, f64),
    x_min: f64,
    x_max: f64,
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
            let st = binary_slope_state_compact(
                &scratch.occ_n,
                &scratch.occ_pos,
                &scratch.occ_x,
                &scratch.occ_x2,
                &scratch.occ_ps,
                &scratch.occ_l1ps,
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

fn binary_metrics_core<C: CountVal>(
    counts: &[C],
    spec: &BinaryView<'_>,
    scratch: &mut BinaryScratch,
) -> ([f64; 8], [u8; 8]) {
    let mut values = [f64::NAN; 8];
    let mut codes = [0_u8; 8];
    let n = spec.risk.len();
    if n == 0 {
        codes.fill(1);
        return (values, codes);
    }

    let g_len = if spec.has_ties {
        spec.starts.len()
    } else {
        n
    };
    scratch.occ_n.clear();
    scratch.occ_pos.clear();
    scratch.occ_x.clear();
    scratch.occ_x2.clear();
    scratch.occ_pi.clear();
    scratch.occ_l1pi.clear();
    scratch.occ_ps.clear();
    scratch.occ_l1ps.clear();

    let mut total = 0.0_f64;
    let mut n_pos = 0.0_f64;
    let mut expected = 0.0_f64;
    let mut squared = 0.0_f64;
    let mut occupied = 0usize;

    let mut tp = 0.0_f64;
    let mut flagged = 0.0_f64;
    let mut ap_sum = 0.0_f64;
    let mut above = 0.0_f64;
    let mut sum_above = 0.0_f64;

    let mut min_x_pos = f64::INFINITY;
    let mut max_x_pos = f64::NEG_INFINITY;
    let mut min_x_neg = f64::INFINITY;
    let mut max_x_neg = f64::NEG_INFINITY;

    let mut ll_i = 0.0_f64;
    let mut grad_i = 0.0_f64;
    let mut hess_i = 0.0_f64;

    let mut ll_s = 0.0_f64;
    let mut g0_s = 0.0_f64;
    let mut g1_s = 0.0_f64;
    let mut h00_s = 0.0_f64;
    let mut h01_s = 0.0_f64;
    let mut h11_s = 0.0_f64;

    // Single reverse pass computes AUROC, AUPRC, Brier, CITL, O/E, Step-0 moments,
    // and compacts only occupied groups into reusable scratch buffers.
    for g in (0..g_len).rev() {
        let r0 = if spec.has_ties {
            spec.starts.get_usize(g)
        } else {
            g
        };
        let r1 = if spec.has_ties {
            if g + 1 < g_len {
                spec.starts.get_usize(g + 1)
            } else {
                n
            }
        } else {
            g + 1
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
            squared += w * diff * diff;
        }
        let tot_g = pg + ng;
        if tot_g == 0.0 {
            continue;
        }
        occupied += 1;
        let rg = spec.risk_g[g];
        let xg = spec.x_g[g];
        let x2g = spec.x2_g[g];
        total += tot_g;
        n_pos += pg;
        expected += tot_g * rg;

        tp += pg;
        flagged += tot_g;
        if flagged > 0.0 {
            ap_sum += pg * (tp / flagged);
        }
        above += 0.5 * ng;
        sum_above += pg * above;
        above += 0.5 * ng;

        if pg > 0.0 {
            if xg < min_x_pos {
                min_x_pos = xg;
            }
            if xg > max_x_pos {
                max_x_pos = xg;
            }
        }
        if ng > 0.0 {
            if xg < min_x_neg {
                min_x_neg = xg;
            }
            if xg > max_x_neg {
                max_x_neg = xg;
            }
        }

        let eta_i = spec.start_intercept + xg;
        let p_i = spec.p_i_g[g];
        let l1p_i = spec.l1p_i_g[g];
        ll_i += pg * eta_i - tot_g * l1p_i;
        grad_i += pg - tot_g * p_i;
        hess_i += tot_g * p_i * (1.0 - p_i);

        let eta_s = spec.start_slope_a + spec.start_slope_b * xg;
        let p_s = spec.p_s_g[g];
        let l1p_s = spec.l1p_s_g[g];
        let res_s = pg - tot_g * p_s;
        let var_s = tot_g * p_s * (1.0 - p_s);
        ll_s += pg * eta_s - tot_g * l1p_s;
        g0_s += res_s;
        g1_s += res_s * xg;
        h00_s += var_s;
        h01_s += var_s * xg;
        h11_s += var_s * x2g;

        scratch.occ_n.push(tot_g);
        scratch.occ_pos.push(pg);
        scratch.occ_x.push(xg);
        scratch.occ_x2.push(x2g);
        scratch.occ_pi.push(p_i);
        scratch.occ_l1pi.push(l1p_i);
        scratch.occ_ps.push(p_s);
        scratch.occ_l1ps.push(l1p_s);
    }

    if total <= 0.0 {
        codes.fill(1);
        return (values, codes);
    }
    let n_neg = total - n_pos;
    let one_class = if n_pos <= 0.0 {
        2_u8
    } else if n_neg <= 0.0 {
        3_u8
    } else {
        0_u8
    };
    let constant = occupied < 2;

    if one_class != 0 {
        codes[0] = one_class;
    } else if constant {
        codes[0] = 4;
    } else {
        values[0] = (1.0 - sum_above / (n_pos * n_neg)).clamp(0.0, 1.0);
    }

    if n_pos <= 0.0 {
        codes[1] = 2;
    } else {
        values[1] = ap_sum / n_pos;
    }

    let observed = n_pos / total;
    let brier = squared / total;
    values[2] = brier;
    let reference = observed * (1.0 - observed);
    if reference > 0.0 {
        values[3] = 1.0 - brier / reference;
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
        return (values, codes);
    }
    if spec.extreme > 0 {
        let ec = if spec.extreme == n { 10 } else { 9 };
        codes[5] = ec;
        codes[6] = ec;
        return (values, codes);
    }

    // Reverse scan inserted occupied groups in descending risk order.
    let x_max = scratch.occ_x[0];
    let x_min = scratch.occ_x[scratch.occ_x.len() - 1];

    match fit_binary_intercept_compact(
        scratch,
        spec.start_intercept,
        x_min,
        x_max,
        (ll_i, grad_i, hess_i),
    ) {
        Some(a) => values[5] = a,
        None => codes[5] = 11,
    }
    if constant {
        codes[6] = 5;
    } else if max_x_neg <= min_x_pos || max_x_pos <= min_x_neg {
        codes[6] = 12;
    } else {
        match fit_binary_slope_compact(
            scratch,
            (spec.start_slope_a, spec.start_slope_b),
            x_min,
            x_max,
            (ll_s, g0_s, g1_s, h00_s, h01_s, h11_s),
        ) {
            Some(b) => values[6] = b,
            None => codes[6] = 13,
        }
    }
    (values, codes)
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
    )?;
    let view = holder.view();
    let (values, codes) = py.detach(|| {
        let mut scratch = BinaryScratch::default();
        binary_metrics_core(&counts_s, &view, &mut scratch)
    });

    Ok((
        PyArray1::from_vec(py, values.to_vec()),
        PyArray1::from_vec(py, codes.to_vec()),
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
            for b in 0..batch_b {
                let row = &counts_slice[b * n_persons..(b + 1) * n_persons];
                for (g, gv) in group_views.iter().enumerate() {
                    let (vals, _) = binary_metrics_core(row, gv, b_scratch);
                    let dst = (g * batch_b + b) * 8;
                    flat_g[dst..dst + 8].copy_from_slice(&vals);
                }
                if let Some(sv) = smooth_view {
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

#[derive(Default)]
struct SmoothScratch {
    x: Vec<f64>,
    y_mean: Vec<f64>,
    n_vec: Vec<f64>,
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

fn loess_local_at(
    x: &[f64],
    y: &[f64],
    n: &[f64],
    at: &[f64],
    rad: &[f64],
    fitted: &mut Vec<f64>,
) {
    let m = x.len();
    fitted.clear();
    fitted.reserve(at.len());
    for (idx, &a) in at.iter().enumerate() {
        let r = rad[idx];
        let inv_r = 1.0 / r;
        // Clamp iteration to the contiguous sorted slice overlapping [a - r, a + r].
        let pad = r * (1.0 + 1e-12);
        let a_lo = a - pad;
        let a_hi = a + pad;
        let lo = x.partition_point(|&v| v < a_lo);
        let hi = lo + x[lo..m].partition_point(|&v| v <= a_hi);

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut s4 = 0.0_f64;
        let mut b0 = 0.0_f64;
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for k in lo..hi {
            let d = (x[k] - a) * inv_r;
            let ad = d.abs().min(1.0);
            let c = 1.0 - ad * ad * ad;
            let t = n[k] * c * c * c;
            let td = t * d;
            let td2 = td * d;
            s0 += t;
            s1 += td;
            s2 += td2;
            s3 += td2 * d;
            s4 += td2 * d * d;
            let yk = y[k];
            b0 += t * yk;
            b1 += td * yk;
            b2 += td2 * yk;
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

fn loess_eval(scratch: &mut SmoothScratch) {
    scratch.fitted.clear();
    if scratch.at.is_empty() {
        return;
    }
    let m = scratch.x.len();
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
        for j in 0..m {
            let target = scratch.cumulative[j] + q;
            let right = scratch.cumulative.partition_point(|&v| v < target);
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
        &scratch.y_mean,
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

fn smoothed_calibration_core<C: CountVal>(
    counts: &[C],
    weights: Option<&[f64]>,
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
    let n_bins = spec.starts.len();
    let n_grid = curve_grid.len();
    scratch.x.clear();
    scratch.y_mean.clear();
    scratch.n_vec.clear();
    scratch.sup_lo_w.clear();
    scratch.sup_lo_w.resize(n_grid, 0.0);
    scratch.sup_hi_w.clear();
    scratch.sup_hi_w.resize(n_grid, 0.0);

    // Track support endpoints directly via monotone cursors without allocating cum_w[n_rows + 1].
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
        for i in s0..s1 {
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
            let mut wi = counts[spec.person.get_usize(i)].as_f64();
            if wi == 0.0 {
                continue;
            }
            if let (Some(ws), Some(ord)) = (weights, spec.order.as_ref()) {
                wi *= ws[ord.get_usize(i)];
                if wi == 0.0 {
                    continue;
                }
            }
            nb += wi;
            sx += wi * spec.risk[i];
            sy += wi * spec.y[i];
            run_w += wi;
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
    counts: PyReadonlyArray1<'_, f64>,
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
    let counts_s = cow_slice(&counts);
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
        let (m, st) = smoothed_calibration_core(
            &counts_s,
            weights_cow.as_deref(),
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

struct CloglogCompact<'a> {
    xc: &'a [f64],
    xc2: &'a [f64],
    wc: &'a [f64],
    xn: &'a [f64],
    xn2: &'a [f64],
    wn: &'a [f64],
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
    let mut ll = 0.0_f64;
    let mut g = 0.0_f64;
    let mut h = 0.0_f64;
    for i in 0..d.xc.len() {
        let w = d.wc[i];
        let eta = (a + d.xc[i]).clamp(-700.0, 5.0);
        let mu = eta.exp();
        let em1 = mu.exp_m1();
        ll += w * (em1.ln() - mu);
        g += w * (mu / em1);
        h += w * case_info(mu, em1);
    }
    let vn_sum = if d.wn.is_empty() {
        0.0
    } else if d.use_cached_rows
        && (a - d.start_i).abs() <= 200.0
        && d.start_i + d.min_xn >= -700.0
        && d.start_i + d.max_xn <= 100.0
        && a + d.min_xn >= -700.0
        && a + d.max_xn <= 100.0
    {
        d.vn_i0 * (a - d.start_i).exp()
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

fn cloglog_slope_state(
    d: &CloglogCompact<'_>,
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let mut ll = 0.0_f64;
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut h00 = 0.0_f64;
    let mut h01 = 0.0_f64;
    let mut h11 = 0.0_f64;
    for i in 0..d.xc.len() {
        let w = d.wc[i];
        let xi = d.xc[i];
        let eta = (a + b * xi).clamp(-700.0, 5.0);
        let mu = eta.exp();
        let em1 = mu.exp_m1();
        let rc = w * (mu / em1);
        let vc = w * case_info(mu, em1);
        ll += w * (em1.ln() - mu);
        g0 += rc;
        g1 += rc * xi;
        h00 += vc;
        h01 += vc * xi;
        h11 += vc * d.xc2[i];
    }
    let mut vn_sum = 0.0_f64;
    let mut vn_x = 0.0_f64;
    let mut vn_x2 = 0.0_f64;
    if !d.wn.is_empty() {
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
            for i in 0..d.xn.len() {
                let xi = d.xn[i];
                let vn = d.wn[i] * d.mu_n0_s[i] * (1.0 + fast_expm1_2(da + db * xi));
                vn_sum += vn;
                vn_x += vn * xi;
                vn_x2 += vn * d.xn2[i];
            }
        } else {
            for i in 0..d.xn.len() {
                let xi = d.xn[i];
                let eta = (a + b * xi).clamp(-700.0, 100.0);
                let vn = d.wn[i] * eta.exp();
                vn_sum += vn;
                vn_x += vn * xi;
                vn_x2 += vn * d.xn2[i];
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
    events_cnt: Vec<f64>,
    total_cnt: Vec<f64>,
    at_risk: Vec<f64>,
    survival: Vec<f64>,
    censoring: Vec<f64>,
    inverse: Vec<f64>,
    lower: Vec<f64>,
    cumulative: Vec<f64>,
    by_key: Vec<f64>,
    later_key: Vec<f64>,
    u_events: Vec<f64>,
    scores: Vec<f64>,
    factor: Vec<f64>,
    weight: Vec<f64>,
    wc_nz: Vec<f64>,
    xc_nz: Vec<f64>,
    xc2_nz: Vec<f64>,
    wn_nz: Vec<f64>,
    xn_nz: Vec<f64>,
    xn2_nz: Vec<f64>,
    mu_n0_nz: Vec<f64>,
    k_weights: Vec<f64>,
    dummy_curve: Vec<f64>,
    smooth: SmoothScratch,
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
    brier_case: PyReadonlyArray1<'a, f64>,
    brier_control: PyReadonlyArray1<'a, f64>,
    case_rows: IntArray<'a>,
    control_rows: IntArray<'a>,
    case_x: PyReadonlyArray1<'a, f64>,
    control_x: PyReadonlyArray1<'a, f64>,
    case_x2: PyReadonlyArray1<'a, f64>,
    control_x2: PyReadonlyArray1<'a, f64>,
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
    brier_case: Cow<'a, [f64]>,
    brier_control: Cow<'a, [f64]>,
    case_rows: IntSlice<'a>,
    control_rows: IntSlice<'a>,
    case_x: Cow<'a, [f64]>,
    control_x: Cow<'a, [f64]>,
    case_x2: Cow<'a, [f64]>,
    control_x2: Cow<'a, [f64]>,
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
        let n_c = ric.shape()[1];
        let n_n = rin.shape()[1];
        h_holders.push(HArrHolder {
            risk: risk_a,
            case: case_a,
            control: ctrl_a,
            order: IntArray::extract(&order_o, "order")?,
            starts: IntArray::extract(&starts_o, "starts")?,
            brier_case: bc_a,
            brier_control: bctrl_a,
            case_rows: IntArray::extract(&cr_o, "case_rows")?,
            control_rows: IntArray::extract(&ctrlr_o, "control_rows")?,
            case_x: cx_a,
            control_x: ctrlx_a,
            case_x2: cx2_a,
            control_x2: ctrlx2_a,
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
                    brier_case: cow_slice(&h.brier_case),
                    brier_control: cow_slice(&h.brier_control),
                    case_rows: h.case_rows.view(),
                    control_rows: h.control_rows.view(),
                    case_x: cow_slice(&h.case_x),
                    control_x: cow_slice(&h.control_x),
                    case_x2: cow_slice(&h.case_x2),
                    control_x2: cow_slice(&h.control_x2),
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

fn survival_metrics_core<C: CountVal>(
    counts: &[C],
    sv: &SurvivalView<'_>,
    curve_grid: &[f64],
    scratch: &mut SurvivalScratch,
    out_values: &mut [f64],
    out_codes: &mut [u8],
    out_curves: Option<&mut [f64]>,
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
    let mut missing_day = 0_i64;

    let n = sv.day.len();
    scratch.w.clear();
    scratch.w.reserve(n);
    let mut total = 0.0_f64;
    for i in 0..n {
        let wi = counts[sv.person.get_usize(i)].as_f64();
        scratch.w.push(wi);
        total += wi;
    }
    if not_gt(total, 0.0) {
        out_codes.fill(1);
        return missing_day;
    }

    scratch.events_cnt.clear();
    scratch.events_cnt.resize(sv.size, 0.0);
    scratch.total_cnt.clear();
    scratch.total_cnt.resize(sv.size, 0.0);
    for (i, &ed) in sv.event_day.iter().enumerate() {
        scratch.events_cnt[ed as usize] += scratch.w[sv.event_idx[i] as usize];
    }
    for i in 0..n {
        scratch.total_cnt[sv.day[i] as usize] += scratch.w[i];
    }
    scratch.at_risk.clear();
    scratch.at_risk.resize(sv.size, 0.0);
    let mut run = 0.0_f64;
    for d in (0..sv.size).rev() {
        run += scratch.total_cnt[d];
        scratch.at_risk[d] = run;
    }
    scratch.survival.clear();
    scratch.survival.resize(sv.size, 0.0);
    scratch.censoring.clear();
    scratch.censoring.resize(sv.size, 1.0);
    let mut surv_p = 1.0_f64;
    let mut cen_p = 1.0_f64;
    for d in 0..sv.size {
        let ar = scratch.at_risk[d];
        let ev = scratch.events_cnt[d];
        let haz = if ar > 0.0 { ev / ar } else { 0.0 };
        surv_p *= 1.0 - haz;
        scratch.survival[d] = surv_p;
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

    scratch.inverse.clear();
    scratch.inverse.reserve(n);
    for i in 0..n {
        let c = scratch.censoring[sv.day[i] as usize];
        scratch.inverse.push(if c > 0.0 { 1.0 / c } else { 0.0 });
    }

    // Concordance
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    for i in 0..n {
        if scratch.w[i] > 0.0 {
            let r = sv.last_risk[i];
            if r < min_r {
                min_r = r;
            }
            if r > max_r {
                max_r = r;
            }
        }
    }
    let ne = sv.conc_events.len();
    let mut we_sum = 0.0_f64;
    for &ei in sv.conc_events.iter() {
        we_sum += scratch.w[ei as usize];
    }
    let mut c_why = 0_u8;
    if min_r == max_r {
        c_why = 14;
    } else if not_gt(we_sum, 0.0) {
        c_why = 15;
    } else {
        scratch.lower.clear();
        scratch.lower.resize(ne, 0.0);
        scratch.cumulative.clear();
        scratch.cumulative.resize(sv.max_later + 1, 0.0);
        for lv in &sv.level_views {
            let ml = lv.later.len();
            let mut r_cum = 0.0_f64;
            for i in 0..ml {
                r_cum += scratch.w[lv.later.get_usize(i)];
                scratch.cumulative[i + 1] = r_cum;
            }
            let na = lv.t_st.len();
            for j in 0..na {
                let mut val = scratch.cumulative[lv.t_st.get_usize(j)];
                if let Some(t_en) = &lv.t_en {
                    val = 0.5 * (val + scratch.cumulative[t_en.get_usize(j)]);
                }
                if let Some(b_st) = &lv.b_st {
                    val -= scratch.cumulative[b_st.get_usize(j)];
                }
                let dst = match &lv.active {
                    Some(act) => act.get_usize(j),
                    None => j,
                };
                scratch.lower[dst] += val;
            }
        }
        scratch.by_key.clear();
        scratch.by_key.resize(sv.conc_n_keys, 0.0);
        for i in 0..n {
            scratch.by_key[sv.conc_key.get_usize(i)] += scratch.w[i];
        }
        scratch.later_key.clear();
        scratch.later_key.resize(sv.conc_n_keys, 0.0);
        let mut r_lat = 0.0_f64;
        for k in (0..sv.conc_n_keys).rev() {
            scratch.later_key[k] = r_lat;
            r_lat += scratch.by_key[k];
        }
        let mut num_h = 0.0_f64;
        let mut den_h = 0.0_f64;
        let mut num_u = 0.0_f64;
        let mut den_u = 0.0_f64;
        for j in 0..ne {
            let ei = sv.conc_events[j] as usize;
            let we = scratch.w[ei];
            let lat = scratch.later_key[sv.conc_event_key.get_usize(j)];
            num_h += we * scratch.lower[j];
            den_h += we * lat;
            let g = scratch.censoring[sv.day[ei] as usize];
            let v = if g > 0.0 { we / (g * g) } else { 0.0 };
            num_u += v * scratch.lower[j];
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

    // Integrated Brier
    scratch.u_events.clear();
    scratch.u_events.reserve(sv.event_idx.len());
    for &ei in sv.event_idx.iter() {
        let e = ei as usize;
        scratch.u_events.push(scratch.w[e] * scratch.inverse[e]);
    }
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
            let ng = sv.grid.len();
            scratch.scores.clear();
            scratch.scores.reserve(ng);
            for gi in 0..ng {
                let row_gc = &sv.gc_slice[gi * sv.ne_grid..(gi + 1) * sv.ne_grid];
                let mut sum_c = 0.0_f64;
                for (&gc_v, &ue_v) in row_gc.iter().zip(scratch.u_events.iter()) {
                    sum_c += gc_v * ue_v;
                }
                let row_gctrl = &sv.gctrl_slice[gi * n..(gi + 1) * n];
                let mut sum_ctrl = 0.0_f64;
                for (&gctrl_v, &w_v) in row_gctrl.iter().zip(scratch.w.iter()) {
                    sum_ctrl += gctrl_v * w_v;
                }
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

    // Per-horizon metrics
    scratch.factor.resize(n, 0.0);
    scratch.weight.resize(n, 0.0);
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
        let c_h = scratch.censoring[h];
        let inv_c_h = 1.0 / c_h;
        let mut brier_num = 0.0_f64;
        let mut expected = 0.0_f64;
        for i in 0..n {
            let f = hv.case[i] * scratch.inverse[i] + hv.control[i] * inv_c_h;
            let wi = scratch.w[i];
            let wt = wi * f;
            scratch.factor[i] = f;
            scratch.weight[i] = wt;
            brier_num += wt * (hv.brier_case[i] + hv.brier_control[i]);
            expected += wi * hv.risk[i];
        }

        let g_len = if has_ties { hv.starts.len() } else { n };
        let mut cases = 0.0_f64;
        let mut controls = 0.0_f64;
        let mut occupied = 0usize;
        let mut below = 0.0_f64;
        let mut auc_num = 0.0_f64;
        for g in 0..g_len {
            let s0 = if has_ties { hv.starts.get_usize(g) } else { g };
            let s1 = if has_ties {
                if g + 1 < g_len {
                    hv.starts.get_usize(g + 1)
                } else {
                    n
                }
            } else {
                g + 1
            };
            let mut pg = 0.0_f64;
            let mut ng = 0.0_f64;
            for pos in s0..s1 {
                let row = hv.order.get_usize(pos);
                pg += scratch.weight[row] * hv.case[row];
                ng += scratch.w[row] * hv.control[row];
            }
            if pg + ng > 0.0 {
                occupied += 1;
            }
            cases += pg;
            controls += ng;
            below += 0.5 * ng;
            auc_num += pg * below;
            below += 0.5 * ng;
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
        let f_km = 1.0 - scratch.survival[h];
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

            scratch.wc_nz.clear();
            scratch.xc_nz.clear();
            scratch.xc2_nz.clear();
            let mut min_xp = f64::INFINITY;
            let mut max_xp = f64::NEG_INFINITY;
            let mut fi = [0.0_f64; 3];
            let mut fs = [0.0_f64; 6];

            if use_cached_rows {
                let n_c = hv.n_c;
                for j in 0..n_c {
                    let wj = scratch.weight[hv.case_rows.get_usize(j)];
                    if wj == 0.0 {
                        continue;
                    }
                    let xj = hv.case_x[j];
                    if xj < min_xp {
                        min_xp = xj;
                    }
                    if xj > max_xp {
                        max_xp = xj;
                    }
                    fi[0] += hv.rows_ic[j] * wj;
                    fi[1] += hv.rows_ic[n_c + j] * wj;
                    fi[2] += hv.rows_ic[2 * n_c + j] * wj;
                    fs[0] += hv.rows_sc[j] * wj;
                    fs[1] += hv.rows_sc[n_c + j] * wj;
                    fs[2] += hv.rows_sc[2 * n_c + j] * wj;
                    fs[3] += hv.rows_sc[3 * n_c + j] * wj;
                    fs[4] += hv.rows_sc[4 * n_c + j] * wj;
                    fs[5] += hv.rows_sc[5 * n_c + j] * wj;
                    scratch.wc_nz.push(wj);
                    scratch.xc_nz.push(xj);
                    scratch.xc2_nz.push(hv.case_x2[j]);
                }
            } else {
                for j in 0..n_c_rows {
                    let wj = scratch.weight[hv.case_rows.get_usize(j)];
                    if wj == 0.0 {
                        continue;
                    }
                    let xj = hv.case_x[j];
                    if xj < min_xp {
                        min_xp = xj;
                    }
                    if xj > max_xp {
                        max_xp = xj;
                    }
                    scratch.wc_nz.push(wj);
                    scratch.xc_nz.push(xj);
                    scratch.xc2_nz.push(hv.case_x2[j]);
                }
            }

            scratch.wn_nz.clear();
            scratch.xn_nz.clear();
            scratch.xn2_nz.clear();
            scratch.mu_n0_nz.clear();
            let mut min_xn = f64::INFINITY;
            let mut max_xn = f64::NEG_INFINITY;
            let mut vn_i0 = 0.0_f64;

            if use_cached_rows {
                let n_n = hv.n_n;
                let r_in2 = &hv.rows_in[2 * n_n..3 * n_n];
                let r_sn3 = &hv.rows_sn[3 * n_n..4 * n_n];
                let mut vn_s0 = 0.0_f64;
                let mut vn_s1 = 0.0_f64;
                let mut vn_s2 = 0.0_f64;
                for j in 0..n_n {
                    let wj = scratch.weight[hv.control_rows.get_usize(j)];
                    if wj == 0.0 {
                        continue;
                    }
                    let xj = hv.control_x[j];
                    let x2j = hv.control_x2[j];
                    let mu_s0 = r_sn3[j];
                    if xj < min_xn {
                        min_xn = xj;
                    }
                    if xj > max_xn {
                        max_xn = xj;
                    }
                    vn_i0 += wj * r_in2[j];
                    let wm = wj * mu_s0;
                    vn_s0 += wm;
                    vn_s1 += wm * xj;
                    vn_s2 += wm * x2j;
                    scratch.wn_nz.push(wj);
                    scratch.xn_nz.push(xj);
                    scratch.xn2_nz.push(x2j);
                    scratch.mu_n0_nz.push(mu_s0);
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
                for j in 0..n_n_rows {
                    let wj = scratch.weight[hv.control_rows.get_usize(j)];
                    if wj == 0.0 {
                        continue;
                    }
                    let xj = hv.control_x[j];
                    if xj < min_xn {
                        min_xn = xj;
                    }
                    if xj > max_xn {
                        max_xn = xj;
                    }
                    scratch.wn_nz.push(wj);
                    scratch.xn_nz.push(xj);
                    scratch.xn2_nz.push(hv.control_x2[j]);
                }
            }

            let compact = CloglogCompact {
                xc: &scratch.xc_nz,
                xc2: &scratch.xc2_nz,
                wc: &scratch.wc_nz,
                xn: &scratch.xn_nz,
                xn2: &scratch.xn2_nz,
                wn: &scratch.wn_nz,
                mu_n0_s: &scratch.mu_n0_nz,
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
                scratch.k_weights.clear();
                scratch.k_weights.reserve(kn);
                for j in 0..kn {
                    scratch
                        .k_weights
                        .push(scratch.factor[hv.known_rows.get_usize(j)]);
                }
                let curve_target: &mut [f64] = match out_curves.as_deref_mut() {
                    Some(slice) => &mut slice[k * n_grid..(k + 1) * n_grid],
                    None => {
                        scratch.dummy_curve.resize(n_grid, f64::NAN);
                        &mut scratch.dummy_curve[..n_grid]
                    }
                };
                let (sm_m, sm_st) = smoothed_calibration_core(
                    counts,
                    Some(&scratch.k_weights),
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
            &curve_grid_s,
            &mut scratch,
            &mut values,
            &mut codes,
            Some(&mut curves),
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
            for b in 0..batch_b {
                let row = &counts_slice[b * n_persons..(b + 1) * n_persons];
                for (g, sv) in views.iter().enumerate() {
                    let nm = metric_counts[g];
                    val_buf.resize(nm, f64::NAN);
                    code_buf.resize(nm, 0);
                    let curve_opt = if g == 0 && curve_stride > 0 {
                        Some(&mut flat_curves[b * curve_stride..(b + 1) * curve_stride])
                    } else {
                        None
                    };
                    survival_metrics_core(row, sv, grid, scratch, val_buf, code_buf, curve_opt);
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
