//! ITU-R BS.1770-4 K-weighted gated loudness normalization (-16 LUFS default)
//! + soft-knee true-peak limiting (`<= -1.0 dBTP`) + 24-bit WAV export.

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const SAMPLE_RATE: u32 = 48_000;
pub const DEFAULT_TARGET_LUFS: f32 = -16.0;
pub const DEFAULT_CEILING_DBTP: f32 = -1.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MasteringStats {
    pub raw_lufs: f32,
    pub target_lufs: f32,
    pub applied_gain_db: f32,
    pub peak_after_dbfs: f32,
}

#[derive(Clone, Copy, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    #[inline]
    fn step(&mut self, x: f64, b: [f64; 3], a: [f64; 2]) -> f64 {
        let y = b[0] * x + self.z1;
        self.z1 = b[1] * x - a[0] * y + self.z2;
        self.z2 = b[2] * x - a[1] * y;
        y
    }
}

/// Measure ITU-R BS.1770-4 integrated loudness (LUFS) on 48 kHz stereo interleaved `f32` PCM.
pub fn measure_integrated_lufs_48k(pcm_interleaved: &[f32]) -> Option<f32> {
    let frames = pcm_interleaved.len() / 2;
    if frames == 0 {
        return None;
    }

    // Exact 48 kHz BS.1770-4 K-weighting SOS stages (high-shelf pre-filter + RLB high-pass)
    const B1: [f64; 3] = [1.53512485958697, -2.69169618940638, 1.19839281085285];
    const A1: [f64; 2] = [-1.69065929318241, 0.73248077421585];
    const B2: [f64; 3] = [1.0, -2.0, 1.0];
    const A2: [f64; 2] = [-1.99004745483398, 0.99007225036621];

    const HOP: usize = 4_800; // 100 ms hops (4 hops = 400 ms gating block, 75% overlap)
    let mut s1_l = BiquadState::default();
    let mut s2_l = BiquadState::default();
    let mut s1_r = BiquadState::default();
    let mut s2_r = BiquadState::default();

    let mut hop_energies: Vec<f64> = Vec::with_capacity(frames / HOP + 4);
    let mut acc_power = 0.0f64;
    let mut in_hop = 0usize;
    const INV_HOP: f64 = 1.0 / (HOP as f64);

    // Fast bounds-check-free 100ms hop path (4800 stereo frames = 9600 f32s) when all samples are finite
    let stereo_slice = &pcm_interleaved[..frames * 2];
    for hop_chunk in stereo_slice.chunks(HOP * 2) {
        if in_hop == 0 && hop_chunk.len() == HOP * 2 && hop_chunk.iter().all(|v| v.is_finite()) {
            let mut hop_acc = 0.0f64;
            for pair in hop_chunk.chunks_exact(2) {
                let l = pair[0] as f64;
                let r = pair[1] as f64;
                let kl = s2_l.step(s1_l.step(l, B1, A1), B2, A2);
                let kr = s2_r.step(s1_r.step(r, B1, A1), B2, A2);
                hop_acc += kl * kl + kr * kr;
            }
            hop_energies.push(hop_acc * INV_HOP);
        } else {
            for pair in hop_chunk.chunks_exact(2) {
                let l = pair[0] as f64;
                let r = pair[1] as f64;
                if !l.is_finite() || !r.is_finite() {
                    continue;
                }
                let kl = s2_l.step(s1_l.step(l, B1, A1), B2, A2);
                let kr = s2_r.step(s1_r.step(r, B1, A1), B2, A2);
                acc_power += kl * kl + kr * kr;
                in_hop += 1;
                if in_hop == HOP {
                    hop_energies.push(acc_power * INV_HOP);
                    acc_power = 0.0;
                    in_hop = 0;
                }
            }
        }
    }
    if hop_energies.len() < 4 {
        if in_hop > 0 {
            hop_energies.push(acc_power / (in_hop as f64));
        }
        while hop_energies.len() < 4 && !hop_energies.is_empty() {
            hop_energies.push(*hop_energies.last().unwrap());
        }
    }
    if hop_energies.len() < 4 {
        return None;
    }

    // 400 ms overlapping blocks (moving average of 4 x 100 ms hops)
    let mut blocks = Vec::with_capacity(hop_energies.len() - 3);
    for w in hop_energies.windows(4) {
        blocks.push(0.25 * (w[0] + w[1] + w[2] + w[3]));
    }

    // Absolute gate at -70 LUFS
    let abs_gate = 10.0f64.powf((-70.0 + 0.691) / 10.0);
    let audible: Vec<f64> = blocks.into_iter().filter(|&e| e > abs_gate).collect();
    if audible.is_empty() {
        return None;
    }

    // Relative gate at -10 LU below audible mean
    let mean_audible = audible.iter().sum::<f64>() / (audible.len() as f64);
    let rel_gate = mean_audible * 0.1;
    let gated: Vec<f64> = audible.into_iter().filter(|&e| e >= rel_gate).collect();
    if gated.is_empty() {
        return None;
    }
    let mean_gated = gated.iter().sum::<f64>() / (gated.len() as f64);
    let lufs = -0.691 + 10.0 * mean_gated.log10();
    Some(lufs as f32)
}

/// Normalize stereo 48 kHz interleaved `f32` PCM in-place to `target_lufs` (e.g. `-16.0 LUFS`)
/// with transparent exponential soft-knee peak limiting at `ceiling_dbtp` (e.g. `-1.0 dBTP`).
pub fn master_stereo_48k_in_place(
    pcm_interleaved: &mut [f32],
    target_lufs: f32,
    ceiling_dbtp: f32,
) -> MasteringStats {
    let raw_lufs = measure_integrated_lufs_48k(pcm_interleaved).unwrap_or(target_lufs);
    let gain_db = (target_lufs - raw_lufs).clamp(-18.0, 18.0);
    let gain_lin = 10.0f32.powf(gain_db / 20.0);

    let ceiling = 10.0f32.powf(ceiling_dbtp / 20.0); // ~0.89125 for -1.0 dBTP
    let knee = ceiling * 0.80; // soft knee starts ~1.94 dB below ceiling
    let room = (ceiling - knee).max(1e-4);

    let mut max_abs = 0.0f32;
    for s in pcm_interleaved.iter_mut() {
        let v = if s.is_finite() { *s * gain_lin } else { 0.0 };
        let mag = v.abs();
        let out = if mag <= knee {
            v
        } else {
            v.signum() * (ceiling - room * (-(mag - knee) / room).exp())
        };
        let clamped = out.clamp(-ceiling, ceiling);
        max_abs = max_abs.max(clamped.abs());
        *s = clamped;
    }

    let peak_dbfs = if max_abs > 1e-9 {
        20.0 * max_abs.log10()
    } else {
        -120.0
    };

    MasteringStats {
        raw_lufs,
        target_lufs,
        applied_gain_db: gain_db,
        peak_after_dbfs: peak_dbfs,
    }
}

/// Apply a smooth 15 ms cosine fade-out at the end of a stereo interleaved buffer.
pub fn apply_tail_micro_fade(pcm_interleaved: &mut [f32], sample_rate: u32) {
    let frames = pcm_interleaved.len() / 2;
    let fade_frames = ((sample_rate as usize) * 15 / 1000).min(frames);
    if fade_frames <= 1 {
        return;
    }
    let start = frames - fade_frames;
    for i in 0..fade_frames {
        let phase = std::f32::consts::PI * (i as f32) / ((fade_frames - 1) as f32);
        let g = 0.5 * (1.0 + phase.cos());
        pcm_interleaved[(start + i) * 2] *= g;
        pcm_interleaved[(start + i) * 2 + 1] *= g;
    }
}

/// Atomically write 48 kHz stereo 24-bit PCM WAV file.
pub fn write_wav_24bit_atomic(
    path: &Path,
    pcm_interleaved: &[f32],
    sample_rate: u32,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("tmp.wav");
    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);

        let channels: u16 = 2;
        let bytes_per_sample: u16 = 3;
        let block_align: u16 = channels * bytes_per_sample;
        let byte_rate: u32 = sample_rate * (block_align as u32);
        let data_bytes: u32 = (pcm_interleaved.len() * 3) as u32;
        let riff_size: u32 = 36 + data_bytes;

        w.write_all(b"RIFF")?;
        w.write_all(&riff_size.to_le_bytes())?;
        w.write_all(b"WAVE")?;
        w.write_all(b"fmt ")?;
        w.write_all(&16u32.to_le_bytes())?;
        w.write_all(&1u16.to_le_bytes())?; // PCM
        w.write_all(&channels.to_le_bytes())?;
        w.write_all(&sample_rate.to_le_bytes())?;
        w.write_all(&byte_rate.to_le_bytes())?;
        w.write_all(&block_align.to_le_bytes())?;
        w.write_all(&24u16.to_le_bytes())?;
        w.write_all(b"data")?;
        w.write_all(&data_bytes.to_le_bytes())?;

        for &s in pcm_interleaved {
            let scaled = (s.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
            let bytes = scaled.clamp(-8_388_608, 8_388_607).to_le_bytes();
            w.write_all(&bytes[0..3])?;
        }
        w.flush()?;
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_lufs_48k(pcm_interleaved: &[f32]) -> Option<f32> {
        let frames = pcm_interleaved.len() / 2;
        if frames == 0 {
            return None;
        }
        const B1: [f64; 3] = [1.53512485958697, -2.69169618940638, 1.19839281085285];
        const A1: [f64; 2] = [-1.69065929318241, 0.73248077421585];
        const B2: [f64; 3] = [1.0, -2.0, 1.0];
        const A2: [f64; 2] = [-1.99004745483398, 0.99007225036621];
        const HOP: usize = 4_800;

        let mut s1_l = BiquadState::default();
        let mut s2_l = BiquadState::default();
        let mut s1_r = BiquadState::default();
        let mut s2_r = BiquadState::default();
        let mut hop_energies: Vec<f64> = Vec::new();
        let mut acc_power = 0.0f64;
        let mut in_hop = 0usize;

        for i in 0..frames {
            let l = pcm_interleaved[i * 2] as f64;
            let r = pcm_interleaved[i * 2 + 1] as f64;
            if !l.is_finite() || !r.is_finite() {
                continue;
            }
            let kl = s2_l.step(s1_l.step(l, B1, A1), B2, A2);
            let kr = s2_r.step(s1_r.step(r, B1, A1), B2, A2);
            acc_power += kl * kl + kr * kr;
            in_hop += 1;
            if in_hop == HOP {
                hop_energies.push(acc_power / (HOP as f64));
                acc_power = 0.0;
                in_hop = 0;
            }
        }
        if hop_energies.len() < 4 {
            if in_hop > 0 {
                hop_energies.push(acc_power / (in_hop as f64));
            }
            while hop_energies.len() < 4 && !hop_energies.is_empty() {
                hop_energies.push(*hop_energies.last().unwrap());
            }
        }
        let blocks: Vec<f64> = hop_energies
            .windows(4)
            .map(|w| 0.25 * (w[0] + w[1] + w[2] + w[3]))
            .collect();
        let abs_gate = 10.0f64.powf((-70.0 + 0.691) / 10.0);
        let audible: Vec<f64> = blocks.into_iter().filter(|&e| e > abs_gate).collect();
        if audible.is_empty() {
            return None;
        }
        let mean_audible = audible.iter().sum::<f64>() / (audible.len() as f64);
        let gated: Vec<f64> = audible
            .into_iter()
            .filter(|&e| e >= mean_audible * 0.1)
            .collect();
        let mean_gated = gated.iter().sum::<f64>() / (gated.len() as f64);
        Some((-0.691 + 10.0 * mean_gated.log10()) as f32)
    }

    #[test]
    fn test_lufs_fast_path_matches_reference_exact() {
        let frames = 48_000 * 3 + 1_237;
        let mut pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = (i as f32) / 48_000.0;
            pcm.push(0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
            pcm.push(0.18 * (2.0 * std::f32::consts::PI * 660.0 * t).cos());
        }
        let fast = measure_integrated_lufs_48k(&pcm).expect("valid lufs");
        let exact = reference_lufs_48k(&pcm).expect("valid ref lufs");
        assert!((fast - exact).abs() <= 1e-6, "fast={fast} vs exact={exact}");

        // Inject a non-finite sample mid-hop to exercise fallback seamlessly
        pcm[9_999] = f32::NAN;
        let fast_nan = measure_integrated_lufs_48k(&pcm).expect("valid lufs with nan");
        let exact_nan = reference_lufs_48k(&pcm).expect("valid ref lufs with nan");
        assert!(
            (fast_nan - exact_nan).abs() <= 1e-6,
            "fast_nan={fast_nan} vs exact_nan={exact_nan}"
        );
    }
}
