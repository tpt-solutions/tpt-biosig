//! Photoplethysmography processing: BPM from peak intervals, SpO2 from the
//! Red/IR AC-DC ratio.

use dsp::moving_average::MovingAverage;
use dsp::peak::PeakDetector;
use dsp::BandpassFilter;
use math::scalar::sqrt;

/// PPG processor operating on simultaneous Red + IR channels.
#[derive(Clone, Copy)]
pub struct PpgProcessor {
    fs: f32,
    bp_ir: BandpassFilter,
    bp_red: BandpassFilter,
    peak: PeakDetector,
    /// Ring buffer of recent peak sample indices for interval averaging.
    peak_times: [u32; 8],
    peak_idx: usize,
    peak_count: usize,
    sample_index: u32,
    threshold: f32,
    refractory_samples: u32,
    // Sample windows for DC (mean) and AC (variance) estimation.
    ma_ir: MovingAverage<64>,
    ma_red: MovingAverage<64>,
}

impl PpgProcessor {
    /// `fs` sample rate (Hz), `threshold` peak threshold on filtered IR,
    /// `refractory_ms` minimum separation between beats.
    pub fn new(fs: f32, threshold: f32, refractory_ms: f32) -> Self {
        let refractory_samples = (refractory_ms / 1000.0 * fs) as u32;
        Self {
            fs,
            // 0.5–4 Hz bandpass covers 30–240 BPM.
            bp_ir: BandpassFilter::new(fs, 1.2, 1.5),
            bp_red: BandpassFilter::new(fs, 1.2, 1.5),
            peak: PeakDetector::new(threshold, refractory_samples.max(1)),
            peak_times: [0; 8],
            peak_idx: 0,
            peak_count: 0,
            sample_index: 0,
            threshold,
            refractory_samples: refractory_samples.max(1),
            ma_ir: MovingAverage::new(),
            ma_red: MovingAverage::new(),
        }
    }

    /// Feed one Red/IR sample pair. Returns `Some(peak_index)` on each detected beat.
    pub fn update(&mut self, red: f32, ir: f32) -> Option<u32> {
        let fir = self.bp_ir.process(ir);
        let _fred = self.bp_red.process(red);

        // DC / AC tracking on raw channels.
        let _ = self.ma_ir.process(ir);
        let _ = self.ma_red.process(red);

        let t = self.sample_index;
        self.sample_index += 1;
        if let Some(p) = self.peak.update(fir, t) {
            self.peak_times[self.peak_idx] = p;
            self.peak_idx = (self.peak_idx + 1) % self.peak_times.len();
            if self.peak_count < self.peak_times.len() {
                self.peak_count += 1;
            }
            Some(p)
        } else {
            None
        }
    }

    /// Estimated heart rate in BPM from the mean inter-peak interval.
    pub fn bpm(&self) -> f32 {
        if self.peak_count < 2 {
            return 0.0;
        }
        let n = self.peak_count;
        let mut sum = 0u32;
        let mut count = 0u32;
        for i in 1..n {
            let a = self.peak_times
                [(self.peak_idx + self.peak_times.len() - i) % self.peak_times.len()];
            let b = self.peak_times
                [(self.peak_idx + self.peak_times.len() - i - 1) % self.peak_times.len()];
            let diff = a.wrapping_sub(b);
            // Only valid when ordering preserved (peak_idx points just past last).
            if diff != 0 && diff < (self.fs as u32 * 5) {
                sum += diff;
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        let mean_samples = sum as f32 / count as f32;
        if mean_samples <= 0.0 {
            return 0.0;
        }
        60.0 / (mean_samples / self.fs)
    }

    /// Estimated peripheral oxygen saturation (%) from the Red/IR AC-DC ratio.
    pub fn spo2(&self) -> f32 {
        let dc_ir = self.ma_ir.mean();
        let dc_red = self.ma_red.mean();
        if dc_ir.abs() < 1e-6 || dc_red.abs() < 1e-6 {
            return 0.0;
        }
        // RMS of the AC component. Taken from the windows, not from a running
        // mean of squares: on raw ADC counts the squares are so large that
        // f32 rounding swamps the pulsatile part.
        let ac_ir = sqrt(self.ma_ir.variance());
        let ac_red = sqrt(self.ma_red.variance());
        let r = (ac_red / dc_red) / (ac_ir / dc_ir);
        // Empirical linear calibration (wide range; fine for simulation).
        let spo2 = 110.0 - 25.0 * r;
        if spo2 > 100.0 {
            100.0
        } else if spo2 < 0.0 {
            0.0
        } else {
            spo2
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(
            self.fs,
            self.threshold,
            self.refractory_samples as f32 / self.fs * 1000.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic PPG: a sharp systolic Gaussian peak once per beat plus a
    /// diastolic bump, on a DC baseline, with independent Red modulation.
    fn synth_ppg(fs: f32, bpm: f32, n: usize) -> (Vec<f32>, Vec<f32>) {
        let t_beats = 60.0 / bpm;
        let mut ir = Vec::new();
        let mut red = Vec::new();
        for i in 0..n {
            let t = i as f32 / fs;
            let phase = (t % t_beats) / t_beats; // 0..1 within beat
            let sys = (-((phase - 0.2) * (phase - 0.2)) / 0.004).exp();
            let dia = 0.4 * (-((phase - 0.45) * (phase - 0.45)) / 0.01).exp();
            let ir_v = 0.5 + 1.0 * sys + 0.3 * dia;
            let red_v = 0.5 + 0.6 * sys + 0.2 * dia; // Red attenuated relative to IR
            let _ = ir.push(ir_v);
            let _ = red.push(red_v);
        }
        (ir, red)
    }

    #[test]
    fn bpm_estimate() {
        let fs = 100.0;
        let (ir, red) = synth_ppg(fs, 75.0, 4096);
        let mut p = PpgProcessor::new(fs, 0.3, 300.0);
        for i in 0..ir.len() {
            p.update(red[i], ir[i]);
        }
        let bpm = p.bpm();
        assert!((bpm - 75.0).abs() < 2.0, "BPM off: {}", bpm);
    }

    #[test]
    fn spo2_in_range() {
        let fs = 100.0;
        // Craft known AC/DC ratios: IR AC=0.8 DC=1.0; Red AC=0.4 DC=1.0.
        let n = 4096;
        let t_beats = 60.0 / 70.0;
        let mut p = PpgProcessor::new(fs, 0.2, 300.0);
        let mut rng = 12345u32;
        for i in 0..n {
            let t = i as f32 / fs;
            let phase = (t % t_beats) / t_beats;
            let ac_ir = 0.8 * math::scalar::sin(2.0 * coref32::PI * phase);
            let ac_red = 0.4 * math::scalar::sin(2.0 * coref32::PI * phase);
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (rng & 0xff) as f32 / 255.0 * 0.02 - 0.01;
            p.update(1.0 + ac_red, 1.0 + ac_ir + noise);
        }
        let spo2 = p.spo2();
        // With these ratios R = (0.4/1)/(0.8/1) = 0.5 -> SpO2 = 110 - 12.5 = 97.5.
        assert!((spo2 - 97.5).abs() < 2.0, "SpO2 off: {}", spo2);
    }

    /// Sensor drivers deliver raw ADC counts (the MAX30102 is 18-bit), so SpO2
    /// must hold on large DC levels over a long session.
    #[test]
    fn spo2_holds_on_raw_adc_counts() {
        let mut p = PpgProcessor::new(100.0, 0.3, 300.0);
        for i in 0..360_000u32 {
            let phase = (i % 80) as f32 / 80.0;
            let s = math::scalar::sin(2.0 * coref32::PI * phase);
            // 1 % modulation on IR and 0.5 % on Red: R = 0.5, SpO2 = 97.5.
            let ir = (120_000.0 + 1_200.0 * s + 0.5) as u32;
            let red = (90_000.0 + 450.0 * s + 0.5) as u32;
            p.update(red as f32, ir as f32);
            if i >= 64 && i % 997 == 0 {
                let spo2 = p.spo2();
                assert!((spo2 - 97.5).abs() < 0.1, "sample {}: SpO2 {}", i, spo2);
            }
        }
    }
}

// Local helper to avoid depending on `std::f32::consts` naming in no_std.
#[cfg(test)]
mod coref32 {
    pub const PI: f32 = 3.14159265;
}
