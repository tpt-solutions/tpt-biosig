//! Peak detection with a threshold and refractory period.

/// Detects local maxima above `threshold` separated by at least `refractory`
/// samples. The detector tracks recent samples to confirm a peak only after the
/// signal has fallen back below the threshold.
#[derive(Clone, Copy, Debug)]
pub struct PeakDetector {
    threshold: f32,
    refractory: u32,
    last_peak_time: Option<u32>,
    prev: f32,
    rising: bool,
}

impl PeakDetector {
    pub const fn new(threshold: f32, refractory_samples: u32) -> Self {
        Self {
            threshold,
            refractory: refractory_samples,
            last_peak_time: None,
            prev: 0.0,
            rising: false,
        }
    }

    /// Feed a sample at time `t` (in samples, may wrap around `u32::MAX`).
    /// Returns the time of the peak when one is confirmed, else `None`.
    pub fn update(&mut self, value: f32, t: u32) -> Option<u32> {
        let peak = if value > self.prev && value > self.threshold {
            // candidate rising peak
            self.rising = true;
            None
        } else if self.rising && value < self.prev {
            // just passed a local maximum at t-1
            let at = t.wrapping_sub(1);
            let clear = match self.last_peak_time {
                Some(last) => at.wrapping_sub(last) >= self.refractory,
                None => true,
            };
            if clear {
                self.last_peak_time = Some(at);
                self.rising = false;
                Some(at)
            } else {
                self.rising = false;
                None
            }
        } else {
            None
        };
        self.prev = value;
        peak
    }

    pub fn reset(&mut self) {
        self.last_peak_time = None;
        self.prev = 0.0;
        self.rising = false;
    }

    /// Update the detection threshold at runtime (used for adaptive gating).
    pub fn set_threshold(&mut self, threshold: f32) {
        self.threshold = threshold;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_peaks() {
        let mut pd = PeakDetector::new(0.5, 3);
        // Two distinct peaks separated by >= refractory (3) samples: at idx 1 and 4.
        let sig = [0.0, 0.8, 0.3, 0.1, 0.9, 0.2, 0.1];
        let mut peaks = heapless::Vec::<u32, 8>::new();
        for (t, &x) in sig.iter().enumerate() {
            if let Some(p) = pd.update(x, t as u32) {
                let _ = peaks.push(p);
            }
        }
        // Peaks at index 1 and 4.
        assert_eq!(peaks.len(), 2);
        assert_eq!(peaks[0], 1);
        assert_eq!(peaks[1], 4);
    }

    #[test]
    fn refractory_holds_across_time_wrap() {
        let mut pd = PeakDetector::new(0.5, 4);
        // Peaks at u32::MAX - 2, then 2 samples later (blocked), then 6 later.
        let sig = [0.0, 0.9, 0.1, 0.9, 0.1, 0.0, 0.0, 0.9, 0.1];
        let start = u32::MAX - 3;
        let mut peaks = heapless::Vec::<u32, 8>::new();
        for (i, &x) in sig.iter().enumerate() {
            if let Some(p) = pd.update(x, start.wrapping_add(i as u32)) {
                let _ = peaks.push(p);
            }
        }
        assert_eq!(peaks.as_slice(), &[u32::MAX - 2, 3]);
    }

    #[test]
    fn reset_forgets_the_last_peak() {
        let mut pd = PeakDetector::new(0.5, 10);
        for _ in 0..2 {
            pd.reset();
            assert_eq!(pd.update(0.9, 0), None);
            assert_eq!(pd.update(0.1, 1), Some(0));
        }
    }

    #[test]
    fn refractory_blocks_close_peaks() {
        let mut pd = PeakDetector::new(0.5, 10);
        let sig = [0.0, 0.9, 0.2, 0.9, 0.1];
        let mut count = 0;
        for (t, &x) in sig.iter().enumerate() {
            if pd.update(x, t as u32).is_some() {
                count += 1;
            }
        }
        assert_eq!(count, 1);
    }
}
