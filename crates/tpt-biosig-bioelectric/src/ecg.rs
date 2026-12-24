//! ECG processing: Pan-Tompkins R-peak detection + HRV metrics.
//!
//! Pipeline: bandpass (remove baseline wander + smooth) → derivative
//! (QRS slope emphasis) → squaring → moving-window integration (collapses each
//! QRS complex into one broad peak and suppresses the slower T wave) →
//! episode-based peak detection with an adaptive threshold and refractory guard.

use dsp::HighpassFilter;
use dsp::LowpassFilter;
use math::scalar::sqrt;

/// Maximum integration window size (samples) supported at any sample rate.
const MAX_INTEG_WIN: usize = 64;

/// HRV summary computed from RR intervals (seconds).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hrv {
    pub mean_rr_s: f32,
    pub sdnn_s: f32,
    pub rmssd_s: f32,
    pub pnn50_pct: f32,
}

/// ECG processor (Pan-Tompkins pipeline).
#[derive(Clone, Copy)]
pub struct EcgProcessor {
    fs: f32,
    hp: HighpassFilter, // baseline wander removal (passes >~5 Hz)
    lp: LowpassFilter,  // smooth + limit bandwidth (~15 Hz)
    // Derivative delay line for the causal 5-tap operator.
    d1: f32,
    d2: f32,
    d3: f32,
    d4: f32,
    // Moving-window integration ring buffer.
    integ_buf: [f32; MAX_INTEG_WIN],
    integ_idx: usize,
    integ_filled: bool,
    integ_sum: f32,
    integ_win: usize,
    // Episode tracker (one peak per above-threshold episode, at its max).
    above: bool,
    ep_max_val: f32,
    ep_max_idx: u32,
    last_peak_time: u32,
    refractory_samples: u32,
    r_times: [u32; 16],
    r_idx: usize,
    r_count: usize,
    sample_index: u32,
    last_rr_s: f32,
    ectopic_flag: bool,
    max_est: f32,
    threshold: f32,
    refractory_ms_cache: f32,
}

impl EcgProcessor {
    /// `fs` sample rate, `_threshold` (reserved, adaptive threshold is used),
    /// `refractory_ms`.
    pub fn new(fs: f32, _threshold: f32, refractory_ms: f32) -> Self {
        let refractory_samples = (refractory_ms / 1000.0 * fs) as u32;
        // Integration window ~0.12 s, clamped to the supported buffer size.
        let win = ((0.12 * fs) as usize).clamp(8, MAX_INTEG_WIN);
        Self {
            fs,
            hp: HighpassFilter::new(fs, 5.0, 0.7),
            lp: LowpassFilter::new(fs, 15.0, 0.7),
            d1: 0.0,
            d2: 0.0,
            d3: 0.0,
            d4: 0.0,
            integ_buf: [0.0; MAX_INTEG_WIN],
            integ_idx: 0,
            integ_filled: false,
            integ_sum: 0.0,
            integ_win: win,
            above: false,
            ep_max_val: 0.0,
            ep_max_idx: 0,
            last_peak_time: 0,
            refractory_samples: refractory_samples.max(1),
            r_times: [0; 16],
            r_idx: 0,
            r_count: 0,
            sample_index: 0,
            last_rr_s: 0.0,
            ectopic_flag: false,
            max_est: 0.0,
            threshold: 0.0,
            refractory_ms_cache: refractory_ms,
        }
    }

    /// Feed one ECG sample (mV). Returns `Some(peak_index)` on each R peak.
    pub fn update(&mut self, x: f32) -> Option<u32> {
        // 1) Bandpass: highpass removes baseline wander, lowpass smooths.
        let band = self.lp.process(self.hp.process(x));

        // 2) Derivative (causal 5-tap Pan-Tompkins operator, 1/8 scaling).
        let deriv = 0.125 * (-band - 2.0 * self.d1 + 2.0 * self.d3 + self.d4);
        self.d4 = self.d3;
        self.d3 = self.d2;
        self.d2 = self.d1;
        self.d1 = band;

        // 3) Squaring emphasises the QRS slope and rectifies.
        let sq = deriv * deriv;

        // 4) Moving-window integration collapses each QRS into one broad peak.
        let integ = self.integ_push(sq);

        // 5) Adaptive peak-hold threshold on the integrated signal.
        if integ > self.max_est {
            self.max_est = integ;
        } else {
            self.max_est *= 0.999;
        }
        self.threshold = if self.max_est > 1e-4 {
            0.5 * self.max_est
        } else {
            0.0
        };

        let t = self.sample_index;
        self.sample_index += 1;

        // 6) Episode-based detection: one peak per contiguous above-threshold
        //    episode, emitted at its maximum (robust to plateaus).
        let mut peak_out = None;
        if self.threshold > 0.0 && integ > self.threshold {
            if !self.above || integ > self.ep_max_val {
                self.ep_max_val = integ;
                self.ep_max_idx = t;
            }
            self.above = true;
        } else if self.above {
            // Episode ended: emit its maximum if clear of the refractory guard.
            self.above = false;
            if t.saturating_sub(self.last_peak_time) >= self.refractory_samples {
                let p = self.ep_max_idx;
                self.last_peak_time = p;
                self.record_peak(p);
                peak_out = Some(p);
            }
            self.ep_max_val = 0.0;
        }
        peak_out
    }

    /// Record a confirmed R-peak time and update RR-interval / ectopic state.
    fn record_peak(&mut self, p: u32) {
        if self.r_count >= 2 {
            let prev = self.r_times[(self.r_idx + self.r_times.len() - 1) % self.r_times.len()];
            let rr = (p.wrapping_sub(prev)) as f32 / self.fs;
            if self.last_rr_s > 0.0 {
                let dev = (rr - self.last_rr_s).abs() / self.last_rr_s;
                self.ectopic_flag = dev > 0.3;
            }
            self.last_rr_s = rr;
        }
        self.r_times[self.r_idx] = p;
        self.r_idx = (self.r_idx + 1) % self.r_times.len();
        if self.r_count < self.r_times.len() {
            self.r_count += 1;
        }
    }

    /// Push a sample into the moving-window integration ring buffer and return
    /// the current mean over the active window.
    fn integ_push(&mut self, x: f32) -> f32 {
        let win = self.integ_win;
        if self.integ_filled {
            self.integ_sum -= self.integ_buf[self.integ_idx];
        }
        self.integ_buf[self.integ_idx] = x;
        self.integ_sum += x;
        self.integ_idx = (self.integ_idx + 1) % win;
        if self.integ_idx == 0 {
            self.integ_filled = true;
            // Rebuild the sum once per window: after a large artifact the
            // running add/subtract leaves a residue that can exceed the signal.
            self.integ_sum = self.integ_buf[..win].iter().sum();
        }
        let count = if self.integ_filled {
            win
        } else {
            self.integ_idx
        };
        if count == 0 {
            0.0
        } else {
            self.integ_sum / count as f32
        }
    }

    /// Instantaneous heart rate from the last RR interval (BPM).
    pub fn heart_rate_bpm(&self) -> f32 {
        if self.last_rr_s <= 0.0 {
            0.0
        } else {
            60.0 / self.last_rr_s
        }
    }

    /// True if the most recent beat was flagged as ectopic / irregular.
    pub fn ectopic_detected(&self) -> bool {
        self.ectopic_flag
    }

    /// Compute HRV metrics from detected RR intervals.
    pub fn hrv(&self) -> Hrv {
        let len = self.r_times.len();
        if self.r_count < 3 {
            return Hrv::default();
        }
        // Number of consecutive RR intervals available.
        let m = self.r_count - 1;
        let mut intervals = [0.0f32; 16];
        for j in 0..m {
            let a = self.r_times[(self.r_idx + len - j - 1) % len];
            let b = self.r_times[(self.r_idx + len - j - 2) % len];
            intervals[j] = (a.wrapping_sub(b)) as f32 / self.fs;
        }
        let mut mean = 0.0;
        for j in 0..m {
            mean += intervals[j];
        }
        mean /= m as f32;
        let mut sdnn = 0.0;
        for j in 0..m {
            sdnn += (intervals[j] - mean) * (intervals[j] - mean);
        }
        sdnn = sqrt(sdnn / m as f32);
        let mut rmssd = 0.0;
        let mut nn50 = 0;
        for j in 1..m {
            let d = intervals[j] - intervals[j - 1];
            rmssd += d * d;
            if d.abs() > 0.05 {
                nn50 += 1;
            }
        }
        rmssd = sqrt(rmssd / (m as f32 - 1.0));
        Hrv {
            mean_rr_s: mean,
            sdnn_s: sdnn,
            rmssd_s: rmssd,
            pnn50_pct: 100.0 * nn50 as f32 / (m as f32 - 1.0),
        }
    }

    pub fn reset(&mut self) {
        let fs = self.fs;
        *self = Self::new(fs, 0.2, self.refractory_ms_cache);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_ecg(fs: f32, bpm: f32, n: usize) -> Vec<f32> {
        let rr = 60.0 / bpm;
        let mut v = Vec::new();
        for i in 0..n {
            let t = i as f32 / fs;
            let phase = (t % rr) / rr;
            // QRS: a sharp R spike plus a small Q/S dip and a T wave.
            let r = (-((phase - 0.3) * (phase - 0.3)) / 0.0015).exp();
            let t_wave = 0.2 * (-((phase - 0.55) * (phase - 0.55)) / 0.004).exp();
            let _ = v.push(r + t_wave + 0.02 * math::scalar::sin(2.0 * 3.14159 * t));
        }
        v
    }

    #[test]
    fn detects_r_peaks() {
        let fs = 250.0;
        let sig = synth_ecg(fs, 75.0, 5000);
        let mut ecg = EcgProcessor::new(fs, 0.2, 200.0);
        let mut peaks = 0u32;
        for &x in &sig {
            if ecg.update(x).is_some() {
                peaks += 1;
            }
        }
        assert!(peaks >= 20 && peaks <= 30, "detected {} peaks", peaks);
        let hr = ecg.heart_rate_bpm();
        assert!((hr - 75.0).abs() < 6.0, "HR off: {}", hr);
    }

    /// A short saturated stretch (lead-off, electrode pop) must not stop beat
    /// detection once it has left the integration window.
    #[test]
    fn detects_peaks_again_after_large_artifact() {
        let fs = 250.0;
        let mut sig = synth_ecg(fs, 75.0, 250 * 180);
        for x in &mut sig[250 * 30..250 * 30 + 10] {
            *x += 3300.0;
        }
        let mut ecg = EcgProcessor::new(fs, 0.2, 200.0);
        let mut late_peaks = 0u32;
        for (i, &x) in sig.iter().enumerate() {
            if ecg.update(x).is_some() && i >= 250 * 120 {
                late_peaks += 1;
            }
        }
        // 60 s at 75 BPM.
        assert!(
            (74..=76).contains(&late_peaks),
            "detected {} peaks",
            late_peaks
        );
    }

    #[test]
    fn integration_is_the_mean_of_the_last_window() {
        let mut ecg = EcgProcessor::new(250.0, 0.2, 200.0);
        let win = ecg.integ_win;
        // Small integers, so every sum is exact and the mean can be compared
        // bit for bit, before and after each rebuild.
        for i in 1..=5 * win {
            let mean = ecg.integ_push(i as f32);
            let first = i.saturating_sub(win) + 1;
            let expected = (first..=i).sum::<usize>() as f32 / (i - first + 1) as f32;
            assert_eq!(mean, expected, "sample {}", i);
        }
    }

    #[test]
    fn hrv_reports() {
        let fs = 250.0;
        let sig = synth_ecg(fs, 60.0, 6000);
        let mut ecg = EcgProcessor::new(fs, 0.2, 200.0);
        for &x in &sig {
            ecg.update(x);
        }
        let h = ecg.hrv();
        assert!(
            h.mean_rr_s > 0.9 && h.mean_rr_s < 1.1,
            "mean RR: {}",
            h.mean_rr_s
        );
    }
}
