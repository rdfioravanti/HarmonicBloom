use rustfft::{FftPlanner, num_complex::Complex};
use std::f32::consts::TAU;

pub struct FftAnalyzer {
    fft_size: usize,
    buffer: Vec<f32>,
    write_pos: usize,
    planner: FftPlanner<f32>,
    spectrum: Vec<f32>,
}

impl FftAnalyzer {
    pub fn new(fft_size: usize) -> Self {
        let size = fft_size.max(64);
        Self {
            fft_size: size,
            buffer: vec![0.0; size],
            write_pos: 0,
            planner: FftPlanner::new(),
            spectrum: vec![0.0; size / 2],
        }
    }

    pub fn push_samples(&mut self, samples: &[f32]) {
        for &sample in samples {
            self.buffer[self.write_pos] = sample;
            self.write_pos = (self.write_pos + 1) % self.fft_size;
        }

        let n = self.fft_size;
        let denom = ((n - 1).max(1)) as f32;

        // Read samples in chronological order (oldest -> newest) with Hann window
        let mut input: Vec<Complex<f32>> = (0..n)
            .map(|k| {
                let idx = (self.write_pos + k) % n;
                let hann = 0.5 * (1.0 - (TAU * k as f32 / denom).cos());
                Complex::new(self.buffer[idx] * hann, 0.0)
            })
            .collect();

        let fft = self.planner.plan_fft_forward(n);
        fft.process(&mut input);

        // Normalize and apply soft logarithmic compression for musical dynamic range
        let norm_factor = (n as f32) * 0.25;
        for i in 0..n / 2 {
            let mag = input[i].norm() / norm_factor;
            let compressed = (1.0 + mag * 12.0).ln() / (1.0 + 12.0_f32).ln();
            self.spectrum[i] = compressed.clamp(0.0, 2.0);
        }
    }

    pub fn get_spectrum(&self) -> Vec<f32> {
        self.spectrum.clone()
    }

    #[allow(dead_code)]
    pub fn bin_count(&self) -> usize {
        self.fft_size / 2
    }
}