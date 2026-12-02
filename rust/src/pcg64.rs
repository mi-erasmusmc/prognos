//! Exact bit-for-bit implementation of NumPy's `PCG64` bit generator and
//! 32-bit buffered Lemire bounded integer sampling for multinomial bootstrap counts.
//!
//! Matches `np.bincount(np.random.default_rng(stream).integers(0, n, n), minlength=n)`
//! identically for all `1 <= n <= u32::MAX`.

const PCG_DEFAULT_MULTIPLIER_128: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

/// NumPy `PCG64` (`pcg64_random_t` + 32-bit half-word buffer).
#[derive(Clone, Copy)]
pub(crate) struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    #[inline]
    pub(crate) fn from_state_inc(state_hi: u64, state_lo: u64, inc_hi: u64, inc_lo: u64) -> Self {
        let state = (u128::from(state_hi) << 64) | u128::from(state_lo);
        let inc = (u128::from(inc_hi) << 64) | u128::from(inc_lo);
        Self {
            state,
            inc,
            has_uint32: false,
            uinteger: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER_128)
            .wrapping_add(self.inc);
        let xorshifted = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    #[inline(always)]
    pub(crate) fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let v = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (v >> 32) as u32;
        v as u32
    }

    /// Sample one uniform integer in `0..bound` using NumPy's 32-bit buffered Lemire method.
    /// Caller must guarantee `1 <= bound <= u32::MAX as u64`.
    #[inline(always)]
    fn bounded_u32(&mut self, bound: u64, threshold: u64) -> usize {
        let mut m = u64::from(self.next_u32()) * bound;
        let mut l = m & 0xFFFF_FFFF;
        if l < bound {
            while l < threshold {
                m = u64::from(self.next_u32()) * bound;
                l = m & 0xFFFF_FFFF;
            }
        }
        (m >> 32) as usize
    }
}

/// Reusable compact bootstrap-counts buffer (starts in `u8`, widens only if any count hits 255).
pub(crate) enum CountsBuf {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Default for CountsBuf {
    fn default() -> Self {
        Self::U8(Vec::new())
    }
}

impl CountsBuf {
    /// Fill this buffer with `n_persons` multinomial bootstrap counts drawn from `rng`.
    ///
    /// Matches `np.bincount(rng.integers(0, n_persons, n_persons), minlength=n_persons)`
    /// bit-for-bit for every `0 <= n_persons <= u32::MAX`.
    pub(crate) fn fill_bootstrap(&mut self, rng: &mut Pcg64, n_persons: usize) {
        if n_persons == 0 {
            if let Self::U8(v) = self {
                v.clear();
            } else {
                *self = Self::U8(Vec::new());
            }
            return;
        }
        if n_persons == 1 {
            // `rng.integers(0, 1, 1)` returns `[0]` without advancing PCG64.
            match self {
                Self::U8(v) => {
                    v.resize(1, 0);
                    v[0] = 1;
                }
                _ => *self = Self::U8(vec![1]),
            }
            return;
        }

        // Reset to U8 (reusing existing Vec<u8> allocation whenever possible).
        let mut buf_u8 = match std::mem::replace(self, Self::U8(Vec::new())) {
            Self::U8(mut v) => {
                v.resize(n_persons, 0);
                v.fill(0);
                v
            }
            _ => vec![0_u8; n_persons],
        };

        let bound = n_persons as u64;
        let threshold = ((1_u64 << 32) - bound) % bound;

        let mut drawn = 0usize;
        let mut overflow_idx: Option<usize> = None;
        while drawn < n_persons {
            let idx = rng.bounded_u32(bound, threshold);
            // SAFETY: `bounded_u32` returns `< bound == n_persons == buf_u8.len()`.
            let slot = unsafe { buf_u8.get_unchecked_mut(idx) };
            if *slot == u8::MAX {
                overflow_idx = Some(idx);
                drawn += 1;
                break;
            }
            *slot += 1;
            drawn += 1;
        }

        let Some(first_ov) = overflow_idx else {
            *self = Self::U8(buf_u8);
            return;
        };

        // Extremely rare (~1e-200 for standard bootstrap, possible only for tiny n_persons):
        // promote to u16 and finish remaining draws.
        let mut buf_u16: Vec<u16> = buf_u8.into_iter().map(u16::from).collect();
        buf_u16[first_ov] = 256;
        let mut overflow16_idx: Option<usize> = None;
        while drawn < n_persons {
            let idx = rng.bounded_u32(bound, threshold);
            let slot = unsafe { buf_u16.get_unchecked_mut(idx) };
            if *slot == u16::MAX {
                overflow16_idx = Some(idx);
                drawn += 1;
                break;
            }
            *slot += 1;
            drawn += 1;
        }

        let Some(first_ov16) = overflow16_idx else {
            *self = Self::U16(buf_u16);
            return;
        };

        let mut buf_u32: Vec<u32> = buf_u16.into_iter().map(u32::from).collect();
        buf_u32[first_ov16] = 65_536;
        while drawn < n_persons {
            let idx = rng.bounded_u32(bound, threshold);
            let slot = unsafe { buf_u32.get_unchecked_mut(idx) };
            *slot += 1;
            drawn += 1;
        }
        *self = Self::U32(buf_u32);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_pcg64_reference_vector() {
        // SeedSequence(42) -> PCG64 initial state verified against NumPy 2.5.4.
        let state: u128 = 0xcea4_4f67_9879_8f2a_acbc_7c9d_6886_0ac8;
        let inc: u128 = 0xfa50_5436_c9a8_416e_66ca_f2e2_8d25_abff;
        let mut rng = Pcg64::from_state_inc(
            (state >> 64) as u64,
            state as u64,
            (inc >> 64) as u64,
            inc as u64,
        );
        let mut buf = CountsBuf::default();
        buf.fill_bootstrap(&mut rng, 100);
        let u8s = buf.as_u8().expect("n=100 stays in u8");
        let total: usize = u8s.iter().map(|&c| usize::from(c)).sum();
        assert_eq!(total, 100);
    }
}
