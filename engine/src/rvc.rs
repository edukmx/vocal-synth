//! Optional timbre conversion with RVC in ONNX (Phase 4).
//!
//! After the DiffSinger vocoder, converts the audio timbre to another RVC v2
//! model exported to ONNX (ContentVec/HuBERT + VITS/NSF-HiFiGAN generator).
//!
//! Environment variables:
//! - `VOCALSYNTH_RVC_MODELS`: folder containing `*.onnx` models (one file = one timbre).
//! - `VOCALSYNTH_CONTENTVEC`: path to the ContentVec/HuBERT ONNX model (16 kHz).
//!
//! If not set, this stage stays inactive without error.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{anyhow, ensure, Context, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

pub struct RvcBank {
    contentvec: Option<Mutex<Session>>,
    models: HashMap<String, Mutex<Session>>,
}

impl RvcBank {
    pub fn empty() -> Self {
        Self { contentvec: None, models: HashMap::new() }
    }

    pub fn load_from_env(env: &Environment) -> Result<Self> {
        let Ok(dir) = std::env::var("VOCALSYNTH_RVC_MODELS") else {
            return Ok(Self::empty());
        };
        let Ok(cv_path) = std::env::var("VOCALSYNTH_CONTENTVEC") else {
            tracing::warn!("VOCALSYNTH_RVC_MODELS set but VOCALSYNTH_CONTENTVEC is missing: RVC disabled");
            return Ok(Self::empty());
        };
        let cv = Session::builder(env)?
            .commit_from_file(&cv_path)
            .with_context(|| format!("load ContentVec at {cv_path}"))?;
        let mut models = HashMap::new();
        for entry in std::fs::read_dir(&dir).with_context(|| format!("read VOCALSYNTH_RVC_MODELS={dir}"))? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("rvc").to_ascii_lowercase();
                match Session::builder(env)?.commit_from_file(&p) {
                    Ok(sess) => {
                        models.insert(id, Mutex::new(sess));
                    }
                    Err(e) => tracing::warn!("RVC model {} skipped: {e:#}", p.display()),
                }
            }
        }
        tracing::info!("RVC: {} model(s) loaded from {dir}", models.len());
        Ok(Self { contentvec: Some(Mutex::new(cv)), models })
    }

    pub fn model_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.models.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn has_model(&self, id: &str) -> bool {
        self.models.contains_key(id)
    }

    /// Converts the timbre of `samples` (`sample_rate`) using RVC model `model_id`.
    ///
    /// Follows RVC's `onnx_inference.py` pipeline:
    /// ContentVec (16 kHz, 50 Hz) -> features repeated ×2 (100 Hz) -> generator with
    /// `phone, phone_lengths, pitch, pitchf, ds, rnd`. Pitch comes from DiffSinger (no need
    /// to re-estimate); during silence, breaths, and unvoiced consonants it is set to 0 so RVC
    /// does not "buzz" there. Volume is matched to the input RMS envelope.
    pub fn convert(
        &self,
        model_id: &str,
        samples: &[f32],
        sample_rate: u32,
        pitch_midi: &[f32],
        frame_s: f64,
        pitch_shift: f32,
    ) -> Result<Vec<f32>> {
        let cv_mtx = self.contentvec.as_ref().ok_or_else(|| anyhow!("ContentVec not loaded"))?;
        let gen_mtx = self.models.get(model_id).ok_or_else(|| anyhow!("unknown RVC model: {model_id:?}"))?;
        if samples.is_empty() {
            return Ok(Vec::new());
        }

        // 1) ContentVec at 16 kHz -> features [T_cv, D]
        let wav_16k = resample(samples, sample_rate, 16_000);
        let (feats, feat_frames, feat_dim) = {
            let mut cv = cv_mtx.lock().unwrap_or_else(|e| e.into_inner());
            content_features(&mut cv, &wav_16k)?
        };
        ensure!(feat_frames > 0, "ContentVec returned no frames");

        // RVC runs at 100 Hz: each ContentVec frame (50 Hz) is repeated twice.
        let n_frames = feat_frames * 2;
        let mut phone = Vec::with_capacity(n_frames * feat_dim);
        for k in 0..feat_frames {
            let row = &feats[k * feat_dim..(k + 1) * feat_dim];
            phone.extend_from_slice(row);
            phone.extend_from_slice(row);
        }

        // 2) f0 (Hz) and coarse pitch (1..=255) at 10 ms per frame, with 0 where unvoiced.
        let voiced = voiced_mask(samples, sample_rate, n_frames);
        let mut pitchf = Vec::with_capacity(n_frames);
        for (k, &v) in voiced.iter().enumerate() {
            if !v || pitch_midi.is_empty() {
                pitchf.push(0.0);
                continue;
            }
            let src_idx = ((k as f64 * 0.010 / frame_s).round() as usize).min(pitch_midi.len() - 1);
            let m = pitch_midi[src_idx] + pitch_shift;
            pitchf.push(440.0 * 2.0_f32.powf((m - 69.0) / 12.0));
        }
        let pitch: Vec<i64> = pitchf.iter().map(|&hz| coarse_pitch(hz)).collect();

        // 3) RVC ONNX generator
        let mut gen = gen_mtx.lock().unwrap_or_else(|e| e.into_inner());
        let declared: Vec<String> = gen.inputs().iter().map(|i| i.name().to_string()).collect();
        ensure!(
            declared.iter().any(|d| d == "phone"),
            "RVC model is missing the `phone` input (not an RVC v2 ONNX export?); inputs: {declared:?}"
        );
        let nf = n_frames as i64;
        let rnd = gaussian_noise(192 * n_frames, 0x5eed_u64 ^ n_frames as u64);
        // RVC exports use several naming conventions:
        // RVC WebUI (`pitchf`, `ds`, `rnd`), legacy Applio (`nsff0`, `sid`, `noise`), and
        // current Applio (`nsff0`, `sid`, `rate`; noise is generated inside the graph).
        let mut phone = Some(phone);
        let mut pitch = Some(pitch);
        let mut pitchf = Some(pitchf);
        let mut rnd = Some(rnd);
        let mut feed: Vec<(String, ort::value::DynValue)> = Vec::new();
        for name in &declared {
            let v = match name.as_str() {
                "phone" => Tensor::from_array((vec![1, nf, feat_dim as i64], phone.take().unwrap_or_default()))?.into_dyn(),
                "phone_lengths" => Tensor::from_array((vec![1], vec![nf]))?.into_dyn(),
                "pitch" => Tensor::from_array((vec![1, nf], pitch.take().unwrap_or_default()))?.into_dyn(),
                "pitchf" | "nsff0" => Tensor::from_array((vec![1, nf], pitchf.take().unwrap_or_default()))?.into_dyn(),
                "ds" | "sid" => Tensor::from_array((vec![1], vec![0i64]))?.into_dyn(),
                // Current Applio: fraction of the clip to decode (1.0 = full).
                "rate" => Tensor::from_array((vec![1], vec![1.0f32]))?.into_dyn(),
                "rnd" | "noise" => Tensor::from_array((vec![1, 192, nf], rnd.take().unwrap_or_default()))?.into_dyn(),
                other => return Err(anyhow!("unknown RVC model input: {other:?} (inputs: {declared:?})")),
            };
            feed.push((name.clone(), v));
        }
        let out = gen.run(feed.iter().map(|(n, v)| (n.as_str(), v.view())).collect::<Vec<_>>()).with_context(|| format!("RVC generator (feature dim {feat_dim})"))?;
        let (_, val) = out.iter().next().ok_or_else(|| anyhow!("RVC returned no audio"))?;
        let (_, data) = val.try_extract_tensor::<f32>()?;
        let raw_out = data.to_vec();
        drop(out);
        ensure!(!raw_out.is_empty(), "RVC returned empty audio");
        ensure!(raw_out.iter().all(|x| x.is_finite()), "RVC returned NaN/inf");

        // 4) Output sample rate = samples per frame × 100 (32k/40k/48k), and exact length.
        let hop = (raw_out.len() as f64 / n_frames as f64).round().max(1.0) as u32;
        let model_sr = hop * 100;
        let mut converted = resample(&raw_out, model_sr, sample_rate);
        converted.resize(samples.len(), 0.0);

        // 5) Volume: match the input RMS envelope (rms_mix_rate = 0.25 like RVC).
        match_rms(samples, &mut converted, sample_rate, 0.25);
        Ok(converted)
    }
}

/// Runs ContentVec and returns `(features [T*D], T, D)`.
/// Accepts both common exports: input `[1,1,N]` or `[1,N]`, output `[1,D,T]` or `[1,T,D]`.
fn content_features(cv: &mut Session, wav_16k: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
    let in_name = cv.inputs().first().map(|i| i.name().to_string()).unwrap_or_else(|| "source".into());
    let n = wav_16k.len() as i64;
    let try_shape = |cv: &mut Session, shape: Vec<i64>| -> Result<(Vec<i64>, Vec<f32>)> {
        let inp = Tensor::from_array((shape, wav_16k.to_vec()))?;
        let out = cv.run(vec![(in_name.as_str(), inp.into_dyn())])?;
        let (_, val) = out.iter().next().ok_or_else(|| anyhow!("ContentVec returned no output"))?;
        let (shape, data) = val.try_extract_tensor::<f32>()?;
        Ok((shape.to_vec(), data.to_vec()))
    };
    let (shape, data) = match try_shape(cv, vec![1, 1, n]) {
        Ok(r) => r,
        Err(_) => try_shape(cv, vec![1, n]).context("ContentVec accepts neither [1,1,N] nor [1,N]")?,
    };
    ensure!(shape.len() == 3 && shape[0] == 1, "unexpected ContentVec shape: {shape:?}");
    let (a, b) = (shape[1] as usize, shape[2] as usize);
    let is_dim = |x: usize| x == 256 || x == 768;
    if is_dim(a) && !is_dim(b) {
        // [1, D, T] -> [T, D]
        let (d, t) = (a, b);
        let mut out = vec![0.0f32; t * d];
        for di in 0..d {
            for ti in 0..t {
                out[ti * d + di] = data[di * t + ti];
            }
        }
        Ok((out, t, d))
    } else {
        Ok((data, a, b))
    }
}

/// RVC coarse pitch: mel scale between 50 and 1100 Hz mapped to 1..=255; unvoiced (0 Hz) = 1.
fn coarse_pitch(hz: f32) -> i64 {
    if hz <= 0.0 {
        return 1;
    }
    let mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(50.0), mel(1100.0));
    ((mel(hz) - lo) * 254.0 / (hi - lo) + 1.0).round().clamp(1.0, 255.0) as i64
}

/// Voiced 10 ms frames: sufficient energy (> −40 dB below peak) and low zero-crossing
/// rate (unvoiced s/f/t/ch and breaths have high ZCR). 1-frame gaps are bridged.
fn voiced_mask(samples: &[f32], sr: u32, n_frames: usize) -> Vec<bool> {
    let hop = sr as f64 * 0.010;
    let frame = |k: usize| {
        let a = ((k as f64 * hop) as usize).min(samples.len());
        let b = (((k + 1) as f64 * hop) as usize).min(samples.len());
        &samples[a..b]
    };
    let rms: Vec<f32> = (0..n_frames)
        .map(|k| {
            let f = frame(k);
            (f.iter().map(|x| x * x).sum::<f32>() / f.len().max(1) as f32).sqrt()
        })
        .collect();
    let peak = rms.iter().copied().fold(0.0f32, f32::max);
    if peak <= 0.0 {
        return vec![false; n_frames];
    }
    let floor = peak * 10f32.powf(-40.0 / 20.0);
    let mut mask: Vec<bool> = (0..n_frames)
        .map(|k| {
            let f = frame(k);
            let zc = f.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count() as f32 / f.len().max(2) as f32;
            // at 44.1 kHz a voiced vocal crosses zero < ~0.1 times per sample
            rms[k] > floor && zc < 0.15
        })
        .collect();
    for k in 1..n_frames.saturating_sub(1) {
        if !mask[k] && mask[k - 1] && mask[k + 1] {
            mask[k] = true;
        }
    }
    mask
}

/// Deterministic Gaussian noise (xorshift + Box-Muller): RVC's `rnd` is `randn`.
fn gaussian_noise(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let (u1, u2) = (next(), next());
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push((r * th.cos()) as f32);
        out.push((r * th.sin()) as f32);
    }
    out.truncate(n);
    out
}

/// Like RVC's `change_rms`: multiplies the output by `rms_in^(1-rate) · rms_out^(rate-1)`
/// using interpolated 50 ms envelopes (rate = 1: unchanged; 0: exact input envelope).
fn match_rms(input: &[f32], output: &mut [f32], sr: u32, rate: f32) {
    let win = (sr as usize / 20).max(1);
    let env = |x: &[f32]| -> Vec<f32> {
        x.chunks(win).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt().max(1e-6)).collect()
    };
    let (e_in, e_out) = (env(input), env(output));
    let gains: Vec<f32> = e_in.iter().zip(&e_out).map(|(a, b)| a.powf(1.0 - rate) * b.powf(rate - 1.0)).collect();
    if gains.is_empty() {
        return;
    }
    for (i, s) in output.iter_mut().enumerate() {
        // linear interpolation between window centers
        let pos = (i as f32 / win as f32 - 0.5).max(0.0);
        let k = (pos as usize).min(gains.len() - 1);
        let k2 = (k + 1).min(gains.len() - 1);
        let fr = pos - k as f32;
        *s *= gains[k] + (gains[k2] - gains[k]) * fr.min(1.0);
    }
}

/// Clean linear resampling to adapt sample rates (e.g. 44.1 kHz <-> 16 kHz).
pub fn resample(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr || src_sr == 0 || dst_sr == 0 {
        return input.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input.get(idx).copied().unwrap_or(0.0);
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_pitch_matches_rvc() {
        assert_eq!(coarse_pitch(0.0), 1);
        assert_eq!(coarse_pitch(50.0), 1);
        assert_eq!(coarse_pitch(1100.0), 255);
        let a4 = coarse_pitch(440.0);
        assert!(a4 > 100 && a4 < 200, "{a4}");
    }

    #[test]
    fn voice_activity_mask() {
        let sr = 44_100;
        // 0.2 s of 220 Hz sine (voiced) + 0.2 s of noise (unvoiced) + 0.2 s of silence
        let mut x: Vec<f32> = (0..sr / 5).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 220.0 / sr as f32).sin() * 0.5).collect();
        x.extend(gaussian_noise(sr as usize / 5, 7).iter().map(|v| v * 0.2));
        x.extend(std::iter::repeat_n(0.0, sr as usize / 5));
        let m = voiced_mask(&x, sr, 60);
        assert!(m[2..18].iter().all(|v| *v), "sine = voiced");
        assert!(m[22..38].iter().all(|v| !*v), "noise = unvoiced");
        assert!(m[42..58].iter().all(|v| !*v), "silence");
    }

    #[test]
    fn gaussian_noise_distribution() {
        let n = gaussian_noise(20_000, 3);
        let mean = n.iter().sum::<f32>() / n.len() as f32;
        let var = n.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n.len() as f32;
        assert!(mean.abs() < 0.03 && (var - 1.0).abs() < 0.05, "{mean} {var}");
    }

    #[test]
    fn rms_tracks_input() {
        let input = vec![0.5f32; 4_410];
        let mut out = vec![0.05f32; 4_410];
        match_rms(&input, &mut out, 44_100, 0.0);
        assert!((out[2_000] - 0.5).abs() < 0.01);
    }

    #[test]
    fn linear_resample_preserves_ramp() {
        let src: Vec<f32> = (0..100).map(|i| i as f32 / 100.0).collect();
        let down = resample(&src, 40_000, 20_000);
        assert_eq!(down.len(), 50);
        assert!((down[25] - 0.5).abs() < 0.02);
    }
}
