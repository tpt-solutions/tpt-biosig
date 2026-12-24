//! Ring-buffer moving average filter.

/// Running mean over the last `N` samples. Maintains a circular buffer and a
/// running sum to stay O(1) per sample.
#[derive(Clone, Copy, Debug)]
pub struct MovingAverage<const N: usize> {
    buf: [f32; N],
    idx: usize,
    filled: bool,
    sum: f32,
}

impl<const N: usize> MovingAverage<N> {
    pub const fn new() -> Self {
        Self {
            buf: [0.0; N],
            idx: 0,
            filled: false,
            sum: 0.0,
        }
    }

    pub fn process(&mut self, x: f32) -> f32 {
        if self.filled {
            self.sum -= self.buf[self.idx];
        }
        self.buf[self.idx] = x;
        self.sum += x;
        self.idx = (self.idx + 1) % N;
        if self.idx == 0 {
            self.filled = true;
            // Rebuild the sum once per window. Adding and subtracting keeps
            // the rounding error of every sample that ever passed through.
            self.sum = self.buf.iter().sum();
        }
        let count = if self.filled { N } else { self.idx };
        if count == 0 {
            0.0
        } else {
            self.sum / count as f32
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Current running mean (0.0 until at least one sample has been seen).
    pub fn mean(&self) -> f32 {
        let count = if self.filled { N } else { self.idx };
        if count == 0 {
            0.0
        } else {
            self.sum / count as f32
        }
    }
}

impl<const N: usize> Default for MovingAverage<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_average() {
        let mut m = MovingAverage::<4>::new();
        let mut out = 0.0;
        for i in 1..=8 {
            out = m.process(i as f32);
        }
        assert!((out - 6.5).abs() < 1e-5);
    }

    #[test]
    fn partial_fill() {
        let mut m = MovingAverage::<10>::new();
        let out = m.process(5.0);
        assert!((out - 5.0).abs() < 1e-5);
    }

    #[test]
    fn large_sample_leaves_no_residue() {
        let mut m = MovingAverage::<4>::new();
        for x in [1.0, 1.0, 1.0, 1.0, 3.0e8] {
            m.process(x);
        }
        // Once the large sample has left the window, the mean is exact again.
        for _ in 0..8 {
            m.process(1.0);
        }
        assert_eq!(m.mean(), 1.0);
    }
}
