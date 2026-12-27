//! Deterministic fixed-seed PRNG utilities (`SplitMix64`).
//!
//! No external dependencies, zero OS entropy, 100% reproducible across runs.

/// Deterministic 64-bit PRNG backed by SplitMix64.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetRng {
    state: u64,
}

impl DetRng {
    /// Creates a new generator from a fixed seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derives an independent sub-stream seed from a base seed, index, and tag.
    pub fn derive(base_seed: u64, index: u64, tag: &str) -> Self {
        let mut h = base_seed ^ 0x9E37_79B9_7F4A_7C15;
        h = mix64(h.wrapping_add(index.wrapping_mul(0xBF58_476D_1CE4_E5B9)));
        for &b in tag.as_bytes() {
            h = mix64(h.wrapping_add(u64::from(b).wrapping_mul(0x94D0_49BB_1331_11EB)));
        }
        Self { state: h }
    }

    /// Returns the next pseudorandom `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// Returns a uniform float in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        let mantissa = self.next_u64() >> 11;
        (mantissa as f64) / ((1u64 << 53) as f64)
    }

    /// Returns `true` with probability `p` (clamped to `[0.0, 1.0]`).
    pub fn chance(&mut self, p: f64) -> bool {
        if p <= 0.0 {
            false
        } else if p >= 1.0 {
            true
        } else {
            self.next_f64() < p
        }
    }

    /// Returns a uniform integer in `0..upper` (returns 0 if `upper == 0`).
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let u = upper as u64;
        (self.next_u64() % u) as usize
    }

    /// Returns a uniform float in `[lo, hi]`.
    pub fn gen_f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn determinism_and_stream_separation() {
        let mut a = DetRng::derive(42, 0, "blind");
        let mut b = DetRng::derive(42, 0, "blind");
        let mut c = DetRng::derive(42, 1, "blind");
        assert_eq!(a.next_u64(), b.next_u64());
        assert_ne!(a.next_u64(), c.next_u64());
    }

    #[test]
    fn f64_bounds() {
        let mut r = DetRng::new(99);
        for _ in 0..1000 {
            let x = r.next_f64();
            assert!((0.0..1.0).contains(&x));
        }
    }
}
