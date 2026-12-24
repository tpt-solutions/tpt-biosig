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

    /// Population variance of the samples in the window (0.0 when empty).
    ///
    /// Computed from the window itself, around its own mean, so a small
    /// fluctuation on a large baseline keeps its precision. This costs O(N).
    pub fn variance(&self) -> f32 {
        let count = if self.filled { N } else { self.idx };
        if count == 0 {
            return 0.0;
        }
        let window = &self.buf[..count];
        let mean = window.iter().sum::<f32>() / count as f32;
        window.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / count as f32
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
    fn variance_of_window() {
        let mut m = MovingAverage::<4>::new();
        assert_eq!(m.variance(), 0.0);
        m.process(1.0e5);
        m.process(1.0e5 + 2.0);
        // Partly filled window: two samples, one either side of their mean.
        assert_eq!(m.variance(), 1.0);
        for x in [7.0, 1.0e5, 1.0e5 + 2.0, 1.0e5, 1.0e5 + 2.0] {
            m.process(x);
        }
        // Full window: older samples have left it.
        assert_eq!(m.variance(), 1.0);
    }

    #[test]
    fn partial_fill() {
        let mut m = MovingAverage::<10>::new();
        let out = m.process(5.0);
        assert!((out - 5.0).abs() < 1e-5);
    }
}
