//! Parallel linear-radix builder for `_Concordance` weighted pair-counting levels.
//!
//! Replaces `O(n_bits * n log n)` per-level `np.lexsort` with a single parallel risk sort
//! followed by `O(n)` stable counting partitions parallelized across all bit levels.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::csr::cow_slice;

#[allow(clippy::type_complexity)]
pub(crate) type ConcLevelArrays<'py> = (
    Bound<'py, PyArray1<i32>>,
    Option<Bound<'py, PyArray1<i32>>>,
    Option<Bound<'py, PyArray1<i32>>>,
    Bound<'py, PyArray1<i32>>,
    Option<Bound<'py, PyArray1<i32>>>,
);

#[allow(clippy::type_complexity)]
pub(crate) type ConcBuildOut<'py> = (
    Bound<'py, PyArray1<i32>>,
    usize,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Vec<ConcLevelArrays<'py>>,
    usize,
);

struct RawLevel {
    later: Vec<i32>,
    active: Option<Vec<i32>>,
    b_st: Option<Vec<i32>>,
    t_st: Vec<i32>,
    t_en: Option<Vec<i32>>,
}

/// Rank integer keys `2 * day + (!event)` into `0..n_keys`.
/// Uses O(n) dense histogram when the value span is bounded, else O(n log n) sort.
fn rank_keys(day: &[i64], event: &[bool]) -> (Vec<u32>, usize) {
    let n = day.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut min_k = i64::MAX;
    let mut max_k = i64::MIN;
    for (&d, &ev) in day.iter().zip(event.iter()) {
        let k = d.wrapping_mul(2).wrapping_add(i64::from(!ev));
        if k < min_k {
            min_k = k;
        }
        if k > max_k {
            max_k = k;
        }
    }
    let span_u128 = (i128::from(max_k) - i128::from(min_k) + 1) as u128;
    if span_u128 <= 262_144 {
        let span = span_u128 as usize;
        let mut rank = vec![0_u32; span];
        for (&d, &ev) in day.iter().zip(event.iter()) {
            let k = d.wrapping_mul(2).wrapping_add(i64::from(!ev));
            rank[(k - min_k) as usize] = 1;
        }
        let mut next_code = 0_u32;
        for slot in &mut rank {
            if *slot != 0 {
                *slot = next_code;
                next_code += 1;
            }
        }
        let mut key_code = Vec::with_capacity(n);
        for (&d, &ev) in day.iter().zip(event.iter()) {
            let k = d.wrapping_mul(2).wrapping_add(i64::from(!ev));
            key_code.push(rank[(k - min_k) as usize]);
        }
        return (key_code, next_code as usize);
    }

    let mut pairs: Vec<(i64, u32)> = day
        .iter()
        .zip(event.iter())
        .enumerate()
        .map(|(i, (&d, &ev))| (d.wrapping_mul(2).wrapping_add(i64::from(!ev)), i as u32))
        .collect();
    if n >= 32_768 {
        pairs.par_sort_unstable_by_key(|&(k, _)| k);
    } else {
        pairs.sort_unstable_by_key(|&(k, _)| k);
    }
    let mut key_code = vec![0_u32; n];
    let mut code = 0_u32;
    let mut prev = pairs[0].0;
    for &(k, idx) in &pairs {
        if k != prev {
            code += 1;
            prev = k;
        }
        key_code[idx as usize] = code;
    }
    (key_code, (code as usize) + 1)
}

#[allow(clippy::too_many_arguments)]
fn build_level(
    level: usize,
    n: usize,
    max_bc: usize,
    bit_code: &[u32],
    risk_order: &[u32],
    risk_code: &[u32],
    events: &[i64],
) -> Option<RawLevel> {
    let n_events = events.len();
    let shift_blk = level + 1;

    // 1. Collect active event positions (those with bit `level` == 0).
    let mut active: Vec<i32> = Vec::new();
    for (e_pos, &row) in events.iter().enumerate() {
        if ((bit_code[row as usize] as usize) >> level) & 1 == 0 {
            active.push(e_pos as i32);
        }
    }
    if active.is_empty() {
        return None;
    }

    // 2. Identify active blocks and assign dense block ranks `0..n_active_blocks`.
    let max_block = max_bc >> shift_blk;
    let mut blk_rank = vec![u32::MAX; max_block + 1];
    for &e_pos in &active {
        let row = events[e_pos as usize] as usize;
        let blk = (bit_code[row] as usize) >> shift_blk;
        blk_rank[blk] = 1;
    }
    let mut n_active_blocks = 0_u32;
    for slot in &mut blk_rank {
        if *slot != u32::MAX {
            *slot = n_active_blocks;
            n_active_blocks += 1;
        }
    }
    let n_ab = n_active_blocks as usize;

    // 3. Counting pass over risk-sorted order: count rows per active block & check `bit == 1`.
    let mut blk_cnt = vec![0usize; n_ab];
    let mut has_later = false;
    for &row_u32 in risk_order {
        let bc = bit_code[row_u32 as usize] as usize;
        let r = blk_rank[bc >> shift_blk];
        if r != u32::MAX {
            blk_cnt[r as usize] += 1;
            has_later |= ((bc >> level) & 1) != 0;
        }
    }
    if !has_later {
        return None;
    }

    // 4. Prefix sums -> stable O(sub_n) bucket scatter preserving ascending risk within each block.
    let mut blk_off = vec![0usize; n_ab + 1];
    for r in 0..n_ab {
        blk_off[r + 1] = blk_off[r] + blk_cnt[r];
    }
    let sub_n = blk_off[n_ab];
    let mut write_pos = blk_off[..n_ab].to_vec();
    let mut ordered = vec![0_u32; sub_n];
    for &row_u32 in risk_order {
        let bc = bit_code[row_u32 as usize] as usize;
        let r = blk_rank[bc >> shift_blk];
        if r != u32::MAX {
            let pos = write_pos[r as usize];
            write_pos[r as usize] = pos + 1;
            ordered[pos] = row_u32;
        }
    }

    // 5. Map active event row -> slot in `0..active.len()`.
    let mut ev_slot = vec![u32::MAX; n];
    for (slot, &e_pos) in active.iter().enumerate() {
        ev_slot[events[e_pos as usize] as usize] = slot as u32;
    }

    // 6. Single linear pass over blocks & risk-tie groups to emit `later_rows`, `b_st`, `t_st`, `t_en`.
    let na = active.len();
    let mut later_rows: Vec<i32> = Vec::with_capacity(sub_n / 2);
    let mut b_st = vec![0_i32; na];
    let mut t_st = vec![0_i32; na];
    let mut t_en = vec![0_i32; na];
    let mut any_tie_later = false;

    for r in 0..n_ab {
        let b_start = blk_off[r];
        let b_end = blk_off[r + 1];
        let block_later_start = later_rows.len() as i32;
        let mut p = b_start;
        while p < b_end {
            let rc = risk_code[ordered[p] as usize];
            let mut t1 = p + 1;
            while t1 < b_end && risk_code[ordered[t1] as usize] == rc {
                t1 += 1;
            }
            let tie_later_start = later_rows.len() as i32;
            for &row_u32 in &ordered[p..t1] {
                if ((bit_code[row_u32 as usize] as usize) >> level) & 1 != 0 {
                    later_rows.push(row_u32 as i32);
                }
            }
            let tie_later_end = later_rows.len() as i32;
            let tie_has_later = tie_later_end != tie_later_start;
            for &row_u32 in &ordered[p..t1] {
                let slot = ev_slot[row_u32 as usize];
                if slot != u32::MAX {
                    let s = slot as usize;
                    b_st[s] = block_later_start;
                    t_st[s] = tie_later_start;
                    t_en[s] = tie_later_end;
                    any_tie_later |= tie_has_later;
                }
            }
            p = t1;
        }
    }

    Some(RawLevel {
        later: later_rows,
        active: if na == n_events { None } else { Some(active) },
        b_st: if n_ab == 1 { None } else { Some(b_st) },
        t_st,
        t_en: if any_tie_later { Some(t_en) } else { None },
    })
}

/// Build `_Concordance` internal structures natively in Rust.
#[pyfunction]
pub(crate) fn build_concordance_native<'py>(
    py: Python<'py>,
    day: PyReadonlyArray1<'_, i64>,
    event: PyReadonlyArray1<'_, bool>,
    risk: PyReadonlyArray1<'_, f64>,
    last: i64,
) -> PyResult<ConcBuildOut<'py>> {
    let day_s = cow_slice(&day);
    let event_s = cow_slice(&event);
    let risk_s = cow_slice(&risk);
    let n = day_s.len();
    if event_s.len() != n || risk_s.len() != n {
        return Err(PyValueError::new_err(
            "day, event, and risk must have equal lengths",
        ));
    }
    if n >= i32::MAX as usize {
        return Err(PyValueError::new_err(
            "concordance native builder requires n < 2^31 - 1",
        ));
    }

    let (key_i32, n_keys, events, event_key, levels, max_later) = py.detach(|| {
        if n == 0 {
            return (Vec::new(), 0usize, Vec::new(), Vec::new(), Vec::new(), 0usize);
        }

        // 1. Key ranking (O(n) histogram when day span is bounded).
        let (key_code, n_keys) = rank_keys(&day_s, &event_s);

        // 2. Single stable risk sort -> `risk_order`, `risk_code`, and risk-ordered `events`.
        let mut risk_pairs: Vec<(f64, u32)> = risk_s
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, i as u32))
            .collect();
        let cmp_pair = |a: &(f64, u32), b: &(f64, u32)| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        };
        if n >= 32_768 {
            risk_pairs.par_sort_unstable_by(cmp_pair);
        } else {
            risk_pairs.sort_unstable_by(cmp_pair);
        }

        let mut risk_order = Vec::with_capacity(n);
        let mut risk_code = vec![0_u32; n];
        let mut events: Vec<i64> = Vec::new();
        let mut event_key: Vec<i32> = Vec::new();
        let mut rc = 0_u32;
        let mut prev_r = risk_pairs[0].0;
        for &(r_val, idx) in &risk_pairs {
            if r_val != prev_r {
                rc += 1;
                prev_r = r_val;
            }
            let u = idx as usize;
            risk_order.push(idx);
            risk_code[u] = rc;
            if event_s[u] && day_s[u] <= last {
                events.push(i64::from(idx));
                event_key.push(key_code[u] as i32);
            }
        }

        // 3. Isolate the largest key on its own power-of-two bit (matching `_Concordance`).
        let mut bit_code = key_code.clone();
        if n_keys >= 2 {
            let max_key = n_keys - 1;
            let b_top = if max_key > 1 {
                (usize::BITS - (max_key - 1).leading_zeros()) as usize
            } else {
                0
            };
            let top_bit = 1usize << b_top;
            if max_key != top_bit {
                let top_u32 = top_bit as u32;
                let max_u32 = max_key as u32;
                for bc in &mut bit_code {
                    if *bc == max_u32 {
                        *bc = top_u32;
                    }
                }
            }
        }
        let max_bc = bit_code.iter().copied().max().unwrap_or(0) as usize;
        let n_bits = if max_bc == 0 {
            0
        } else {
            (usize::BITS - max_bc.leading_zeros()) as usize
        };

        // 4. Build all bit levels in parallel (or sequentially for tiny n).
        let levels: Vec<RawLevel> = if events.is_empty() || n_bits == 0 {
            Vec::new()
        } else if n >= 8_192 && n_bits >= 2 {
            (0..n_bits)
                .into_par_iter()
                .filter_map(|level| {
                    build_level(
                        level,
                        n,
                        max_bc,
                        &bit_code,
                        &risk_order,
                        &risk_code,
                        &events,
                    )
                })
                .collect()
        } else {
            (0..n_bits)
                .filter_map(|level| {
                    build_level(
                        level,
                        n,
                        max_bc,
                        &bit_code,
                        &risk_order,
                        &risk_code,
                        &events,
                    )
                })
                .collect()
        };

        let max_later = levels.iter().map(|lv| lv.later.len()).max().unwrap_or(0);
        let key_i32: Vec<i32> = key_code.into_iter().map(|v| v as i32).collect();
        (key_i32, n_keys, events, event_key, levels, max_later)
    });

    let py_levels: Vec<ConcLevelArrays<'py>> = levels
        .into_iter()
        .map(|lv| {
            (
                PyArray1::from_vec(py, lv.later),
                lv.active.map(|v| PyArray1::from_vec(py, v)),
                lv.b_st.map(|v| PyArray1::from_vec(py, v)),
                PyArray1::from_vec(py, lv.t_st),
                lv.t_en.map(|v| PyArray1::from_vec(py, v)),
            )
        })
        .collect();

    Ok((
        PyArray1::from_vec(py, key_i32),
        n_keys,
        PyArray1::from_vec(py, events),
        PyArray1::from_vec(py, event_key),
        py_levels,
        max_later,
    ))
}
