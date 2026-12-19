//! Import a singing voice: audio -> pitch curve (RMVPE), timed lyrics (Whisper),
//! notes (custom segmentation over the curve), and lyrics distributed across the notes.
//!
//! The DSP/logic portion (mel, resampling, segmentation, lyric assignment) requires no models
//! and is unit-tested standalone. Loading RMVPE and Whisper is gated on the `transcribe` feature.

use serde::Serialize;

use crate::types::CurvePoint;

/// Working sample rate for RMVPE and Whisper.
pub const SR: u32 = 16_000;
/// RMVPE hop size: 160 samples at 16 kHz = 10 ms per frame.
pub const HOP: usize = 160;
pub const FRAME_S: f64 = HOP as f64 / SR as f64;

/// A recognized word with its time span (seconds).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Extracted note (seconds).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NoteOut {
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
}

/// Response payload for POST /v1/transcribe.
#[derive(Debug, Clone, Serialize)]
pub struct Transcription {
    /// Detected or requested language ("es", "en", …).
    pub language: String,
    pub duration: f64,
    pub notes: Vec<NoteOut>,
    /// One token per note: the word on its first note and `+` on subsequent notes.
    pub lyrics: Vec<String>,
    /// Absolute pitch curve (fractional MIDI) on voiced frames, every 20 ms.
    pub pitch: Vec<CurvePoint>,
    pub words: Vec<Word>,
}

// ---------------------------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------------------------

/// Reads a WAV (any PCM/float format supported by hound) and returns mono f32 samples.
pub fn decode_wav(bytes: &[u8]) -> anyhow::Result<(Vec<f32>, u32)> {
    let mut r = hound::WavReader::new(std::io::Cursor::new(bytes))
        .map_err(|e| anyhow::anyhow!("not a valid WAV: {e}"))?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let inter: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample.max(1) - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let mono = inter.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    Ok((mono, spec.sample_rate))
}

/// Low-pass windowed-sinc resampling (Hann window): avoids aliasing when downsampling to 16 kHz.
pub fn resample_sinc(input: &[f32], src: u32, dst: u32) -> Vec<f32> {
    if input.is_empty() || src == dst || src == 0 || dst == 0 {
        return input.to_vec();
    }
    let ratio = dst as f64 / src as f64;
    let cutoff = ratio.min(1.0) * 0.95; // fraction of input Nyquist
    let half = 16.0 / cutoff.min(1.0); // input samples on each side
    let out_len = (input.len() as f64 * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = i as f64 / ratio;
        let lo = (center - half).ceil().max(0.0) as usize;
        let hi = ((center + half).floor() as usize).min(input.len() - 1);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for (j, &x) in input.iter().enumerate().take(hi + 1).skip(lo) {
            let d = j as f64 - center;
            let s = if d.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * d * cutoff).sin() / (std::f64::consts::PI * d * cutoff) };
            let w = 0.5 + 0.5 * (std::f64::consts::PI * d / half).cos();
            let k = s * w;
            acc += x as f64 * k;
            wsum += k;
        }
        out.push(if wsum.abs() > 1e-12 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
}

/// In-place radix-2 complex FFT (n must be a power of 2).
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (c, s) = (c as f32, s as f32);
                let a = start + k;
                let b = a + len / 2;
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

fn hz_to_mel_htk(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}
fn mel_to_hz_htk(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// Mel filterbank matching `librosa.filters.mel(htk=True)` ("slaney" normalization).
pub fn mel_filters(sr: u32, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * sr as f64 / n_fft as f64).collect();
    let (mmin, mmax) = (hz_to_mel_htk(fmin), hz_to_mel_htk(fmax));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz_htk(mmin + (mmax - mmin) * i as f64 / (n_mels + 1) as f64)).collect();
    (0..n_mels)
        .map(|m| {
            let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
            let enorm = 2.0 / (hi - lo);
            fft_freqs
                .iter()
                .map(|&f| {
                    let up = (f - lo) / (c - lo);
                    let down = (hi - f) / (hi - c);
                    (up.min(down).max(0.0) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

/// RMVPE log-mel (`MelSpectrogram(128, 16000, win 1024, hop 160, fmin 30, fmax 8000)`):
/// centered STFT with reflect padding, periodic Hann window, magnitude, log(max(x, 1e-5)).
/// Returns row-major `[128][frames]` and the frame count.
pub fn rmvpe_mel(wav16k: &[f32]) -> (Vec<f32>, usize) {
    const N_FFT: usize = 1024;
    const N_MELS: usize = 128;
    let pad = N_FFT / 2;
    let n = wav16k.len();
    let reflect = |i: isize| -> f32 {
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return wav16k[0];
        }
        let period = 2 * (n as isize - 1);
        let mut k = i.rem_euclid(period);
        if k >= n as isize {
            k = period - k;
        }
        wav16k[k as usize]
    };
    let frames = n / HOP + 1;
    let window: Vec<f32> = (0..N_FFT).map(|k| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64).cos()) as f32).collect();
    let filters = mel_filters(SR, N_FFT, N_MELS, 30.0, 8000.0);
    let mut mel = vec![0f32; N_MELS * frames];
    let mut re = vec![0f32; N_FFT];
    let mut im = vec![0f32; N_FFT];
    let mut mag = vec![0f32; N_FFT / 2 + 1];
    for f in 0..frames {
        let start = (f * HOP) as isize - pad as isize;
        for k in 0..N_FFT {
            re[k] = reflect(start + k as isize) * window[k];
            im[k] = 0.0;
        }
        fft(&mut re, &mut im);
        for k in 0..mag.len() {
            mag[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
        for (m, filt) in filters.iter().enumerate() {
            let v: f32 = filt.iter().zip(&mag).map(|(a, b)| a * b).sum();
            mel[m * frames + f] = v.max(1e-5).ln();
        }
    }
    (mel, frames)
}

/// RMVPE output `[frames][360]` -> f0 in Hz per frame (0 = unvoiced), like `to_local_average_cents`.
pub fn rmvpe_decode(salience: &[f32], frames: usize, threshold: f32) -> Vec<f32> {
    const BINS: usize = 360;
    let cents = |i: usize| 20.0 * i as f64 + 1_997.379_408_437_619;
    (0..frames)
        .map(|t| {
            let row = &salience[t * BINS..(t + 1) * BINS];
            let (center, &maxv) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            if maxv <= threshold {
                return 0.0;
            }
            let lo = center.saturating_sub(4);
            let hi = (center + 5).min(BINS);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (i, &v) in row.iter().enumerate().take(hi).skip(lo) {
                num += v as f64 * cents(i);
                den += v as f64;
            }
            if den <= 0.0 {
                return 0.0;
            }
            (10.0 * 2f64.powf(num / den / 1200.0)) as f32
        })
        .collect()
}

pub fn hz_to_midi(hz: f32) -> f32 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

// ---------------------------------------------------------------------------------------------
// Note segmentation
// ---------------------------------------------------------------------------------------------

/// Unvoiced gap treated as a consonant within a phrase (does not break the phrase).
const BRIDGE_S: f64 = 0.15;
/// Minimum note duration.
const MIN_NOTE_S: f64 = 0.08;
/// A pitch change must persist at least this long to open a new note.
const HOLD_S: f64 = 0.07;
/// A segment shorter than this with moving pitch is a glide, not a note.
const TRANSITION_S: f64 = 0.22;

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() {
        0.0
    } else {
        v[v.len() / 2]
    }
}

/// Energy per 10 ms frame (dB, 20 ms window) of 16 kHz audio.
pub fn energy_db(wav16k: &[f32]) -> Vec<f32> {
    let frames = wav16k.len() / HOP + 1;
    (0..frames)
        .map(|k| {
            let a = (k * HOP).saturating_sub(HOP / 2).min(wav16k.len());
            let b = (a + 2 * HOP).min(wav16k.len());
            let seg = &wav16k[a..b];
            let p = if seg.is_empty() { 0.0 } else { seg.iter().map(|x| x * x).sum::<f32>() / seg.len() as f32 };
            10.0 * (p + 1e-10).log10()
        })
        .collect()
}

/// Voiced consonants (m, n, l, r…) within a segment: energy minima at least
/// `DIP_DB` below the peak on each side (±150 ms). Separates syllables on the same pitch.
fn energy_dips(energy: &[f32], s: usize, e: usize) -> Vec<usize> {
    const DIP_DB: f32 = 6.0;
    let side = (0.15 / FRAME_S).round() as usize;
    let min_gap = (MIN_NOTE_S / FRAME_S).round() as usize;
    let e = e.min(energy.len());
    let mut out: Vec<usize> = Vec::new();
    for k in (s + 2)..e.saturating_sub(2) {
        let v = energy[k];
        let lo = k.saturating_sub(3).max(s);
        let hi = (k + 4).min(e);
        if energy[lo..hi].iter().any(|&x| x < v) {
            continue; // not a local minimum
        }
        let left = energy[k.saturating_sub(side).max(s)..k].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let right = energy[k + 1..(k + 1 + side).min(e)].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if left - v >= DIP_DB && right - v >= DIP_DB && out.last().is_none_or(|&p| k - p >= min_gap) && k - s >= min_gap && e - k >= min_gap {
            out.push(k);
        }
    }
    out
}

/// A plateau: consecutive frames whose pitch (±20 ms mean) stays within 0.35 semitones
/// of the same semitone for at least 60 ms. Even fast notes form one; vibrato
/// (even ±1 semitone) does not form one away from its center.
fn plateaus(midi: &[f32], s: usize, e: usize) -> Vec<(usize, usize, f32)> {
    const MIN_FRAMES: usize = 6;
    let ss = |k: usize| {
        let lo = k.saturating_sub(2).max(s);
        let hi = (k + 3).min(e);
        let (sum, c) = midi[lo..hi].iter().filter(|m| m.is_finite()).fold((0.0, 0), |(a, c), m| (a + m, c + 1));
        if c == 0 || !midi[k].is_finite() {
            f32::NAN
        } else {
            sum / c as f32
        }
    };
    let mut out: Vec<(usize, usize, f32)> = Vec::new();
    let mut k = s;
    while k < e {
        let v = ss(k);
        if !v.is_finite() || (v - v.round()).abs() > 0.35 {
            k += 1;
            continue;
        }
        let r = v.round();
        let a = k;
        while k < e && ss(k).is_finite() && (ss(k) - r).abs() <= 0.35 {
            k += 1;
        }
        // a short plateau (< 0.2 s) must be flat and within 0.3 semitones of the
        // semitone: if the curve ramps through it (a two-semitone glide), it is a passing tone, not a note
        let flat = k - a >= 20 || {
            let lo = (a + 2).min(k);
            let hi = k.saturating_sub(2).max(lo);
            let core: Vec<f32> = midi[lo..hi].iter().copied().filter(|m| m.is_finite()).collect();
            let (lo, hi) = core.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            let near = core.iter().all(|&x| (x - r).abs() <= 0.3);
            core.len() >= 2 && hi - lo <= 0.35 && near
        };
        if k - a >= MIN_FRAMES && flat {
            match out.last_mut() {
                // same note briefly interrupted (vibrato, consonant)
                Some(p) if p.2 == r && a - p.1 <= MIN_FRAMES => p.1 = k,
                _ => out.push((a, k, r)),
            }
        }
    }
    out
}

/// Per-frame MIDI curve (NaN when unvoiced) -> notes. Splits on rests, consonants (short
/// unvoiced gaps or energy dips), and sustained pitch changes (~150 ms moving average
/// removes vibrato). Short slides into a note merge into that note unless separated by
/// a consonant: two syllables on the same pitch remain two notes.
pub fn segment_notes(midi: &[f32], energy: &[f32]) -> Vec<NoteOut> {
    let n = midi.len();
    // the detector occasionally reports pitch in a consonant closure: 40 dB below peak is silence
    let floor = energy.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 40.0;
    let quiet = |k: usize| energy.get(k).is_some_and(|&v| v < floor);
    let gated: Vec<f32> = (0..n).map(|k| if quiet(k) { f32::NAN } else { midi[k] }).collect();
    let midi = &gated[..];
    let voiced: Vec<bool> = midi.iter().map(|m| m.is_finite()).collect();
    // voiced runs bridging short gaps; the end of each gap is a cut (consonant)
    let bridge = (BRIDGE_S / FRAME_S).round() as usize;
    let mut runs: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    let mut k = 0;
    while k < n {
        if !voiced[k] {
            k += 1;
            continue;
        }
        let s = k;
        let mut e = k;
        let mut gaps = Vec::new();
        while k < n {
            if voiced[k] {
                e = k + 1;
                k += 1;
            } else {
                let gap_end = (k..n).find(|&j| voiced[j]).unwrap_or(n);
                if gap_end < n && gap_end - k <= bridge {
                    gaps.push(gap_end);
                    k = gap_end;
                } else {
                    break;
                }
            }
        }
        runs.push((s, e, gaps));
        k = e.max(k);
    }

    // moving average (over voiced frames) to remove vibrato
    let w = 7; // ±70 ms
    let smooth: Vec<f32> = (0..n)
        .map(|i| {
            let lo = i.saturating_sub(w);
            let hi = (i + w + 1).min(n);
            let (s, c) = midi[lo..hi].iter().filter(|m| m.is_finite()).fold((0.0, 0), |(s, c), m| (s + m, c + 1));
            if c == 0 {
                f32::NAN
            } else {
                s / c as f32
            }
        })
        .collect();

    let hold = (HOLD_S / FRAME_S).round() as usize;
    let min = (MIN_NOTE_S / FRAME_S).round() as usize;
    // (start, end, starts_on_consonant): a consonant (unvoiced gap or energy dip)
    // separates syllables and is never crossed when merging slides
    let mut segs: Vec<(usize, usize, bool)> = Vec::new();
    let mut all_plateaus: Vec<(usize, usize, f32)> = Vec::new();
    for (s, e, gaps) in &runs {
        let (s, e) = (*s, *e);
        let mut cuts: Vec<(usize, bool)> = vec![(s, true)];
        cuts.extend(gaps.iter().map(|&g| (g, true)));
        // voiced energy dips (unvoiced gaps already cut at the gap)
        cuts.extend(energy_dips(energy, s, e).into_iter().filter(|&d| voiced[d]).map(|d| (d, true)));
        // sustained pitch changes
        let mut cur = smooth[s..e].iter().find(|m| m.is_finite()).map(|m| m.round()).unwrap_or(60.0);
        let mut last_cut = s;
        let mut i = s;
        while i < e {
            let v = smooth[i];
            if v.is_finite() && (v - cur).abs() > 0.6 {
                // what note does it settle on? median of the moving average slightly ahead
                let a = (i + hold).min(e);
                let b = (i + 2 * hold).min(e);
                let mut ahead: Vec<f32> = smooth[a..b].iter().copied().filter(|m| m.is_finite()).collect();
                if ahead.len() >= hold / 2 {
                    let target = median(&mut ahead).round();
                    if (target - cur).abs() >= 1.0 {
                        // cut where the raw curve becomes closer to the new note
                        let from = i.saturating_sub(w).max(last_cut + 1);
                        let j = (from..b)
                            .find(|&j| midi[j].is_finite() && (midi[j] - target).abs() < (midi[j] - cur).abs())
                            .unwrap_or(i);
                        cuts.push((j, false));
                        last_cut = j;
                        cur = target;
                        i = j.max(i) + hold;
                        continue;
                    }
                }
            }
            i += 1;
        }
        // fast notes: cut between plateaus of different semitones where the raw curve
        // becomes closer to the new one; moving-average cuts remain as fallback
        // (wide-vibrato notes without a plateau) away from plateaus
        let pl = plateaus(midi, s, e);
        let mut plateau_cuts = Vec::new();
        for pair in pl.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if a.2 == b.2 {
                continue;
            }
            let j = (a.1..=b.0).find(|&j| midi[j].is_finite() && (midi[j] - b.2).abs() < (midi[j] - a.2).abs()).unwrap_or(b.0);
            plateau_cuts.push(j);
        }
        cuts.retain(|&(c, hard)| {
            hard || !(plateau_cuts.iter().any(|&j| c + w >= j && c <= j + w) || pl.iter().any(|p| c > p.0 + 2 && c + 2 < p.1))
        });
        cuts.extend(plateau_cuts.into_iter().map(|j| (j, false)));
        all_plateaus.extend(pl);
        // at equal position, consonant cut wins
        cuts.sort_unstable_by_key(|&(c, hard)| (c, !hard));
        cuts.dedup_by_key(|c| c.0);
        // cuts too close together: keep one; consonant cut wins over pitch cut
        let mut kept: Vec<(usize, bool)> = Vec::new();
        for c in cuts {
            match kept.last().copied() {
                Some(p) if c.0 - p.0 < min => {
                    if c.1 && !p.1 && kept.len() > 1 {
                        kept.pop();
                        kept.push(c);
                    }
                }
                _ => kept.push(c),
            }
        }
        if let Some(&last) = kept.last() {
            if e - last.0 < min && kept.len() > 1 {
                kept.pop();
            }
        }
        for (j, &(c, hard)) in kept.iter().enumerate() {
            segs.push((c, kept.get(j + 1).map(|k| k.0).unwrap_or(e), hard));
        }
    }

    // slides: short segment with moving pitch -> merge into the following note if adjacent
    // without a consonant in between, or into the previous note (end-of-note fall)
    let range = |s: usize, e: usize| {
        let v: Vec<f32> = midi[s..e].iter().copied().filter(|m| m.is_finite()).collect();
        let (lo, hi) = v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        if v.is_empty() {
            0.0
        } else {
            hi - lo
        }
    };
    // decided on the original segments (without re-evaluating already merged ones)
    let slide = (TRANSITION_S / FRAME_S).round() as usize;
    let tiny = (0.1 / FRAME_S).round() as usize;
    let mid_pitch = |s: usize, e: usize| {
        let mut v: Vec<f32> = midi[s..e].iter().copied().filter(|m| m.is_finite()).collect();
        if v.is_empty() {
            f32::NAN
        } else {
            median(&mut v)
        }
    };
    let onset = (0.25 / FRAME_S).round() as usize;
    let approach = (0.2 / FRAME_S).round() as usize;
    // a plateau inside = real note (even if short), not a slide
    let has_core = |s: usize, e: usize| all_plateaus.iter().any(|p| p.0 + 1 >= s && p.1 <= e + 1);
    let is_slide: Vec<bool> = segs
        .iter()
        .enumerate()
        .map(|(i, &(s, e, hard))| {
            if segs.len() < 2 {
                return false;
            }
            // syllable onset ("scoop"): short segment after a consonant that rises or falls into
            // a longer note (≥ 1.3x) of the same syllable
            let scoop = hard
                && e - s < onset
                && segs.get(i + 1).is_some_and(|n| {
                    n.0 == e && !n.2 && (n.1 - n.0) * 10 >= (e - s) * 13 && (mid_pitch(s, e) - mid_pitch(n.0, n.1)).abs() <= 5.0
                });
            // approach note: briefly a semitone away before settling on a long note
            let approach_note = e - s < approach
                && segs.get(i + 1).is_some_and(|n| {
                    n.0 == e && !n.2 && n.1 - n.0 >= 3 * (e - s) && (mid_pitch(s, e) - mid_pitch(n.0, n.1)).abs() <= 1.2
                });
            let glide = !has_core(s, e) && (e - s < tiny || (e - s < slide && range(s, e) > 0.5));
            scoop || approach_note || glide
        })
        .collect();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    let mut pending: Option<usize> = None;
    for (i, &(s, e, hard)) in segs.iter().enumerate() {
        let joins_next = segs.get(i + 1).is_some_and(|n| n.0 == e && !n.2);
        if is_slide[i] && joins_next {
            pending = pending.or(Some(s)); // merges into the following note
            continue;
        }
        let start = pending.take().unwrap_or(s);
        if is_slide[i] && start == s && !hard {
            if let Some(prev) = merged.last_mut().filter(|p| p.1 == s) {
                prev.1 = e; // trailing fall: merges into the previous note
                continue;
            }
        }
        merged.push((start, e));
    }
    // mostly unvoiced segment (final consonant of a syllable): merge into previous note
    // (or into the next one if starting a phrase)
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut carry: Option<usize> = None;
    for (i, &(s, e)) in merged.iter().enumerate() {
        let s = carry.take().unwrap_or(s);
        let sung = midi[s..e].iter().filter(|m| m.is_finite()).count();
        if sung < min {
            if let Some(prev) = segs.last_mut().filter(|p| p.1 == s) {
                prev.1 = e;
                continue;
            }
            if merged.get(i + 1).is_some_and(|n| n.0 == e) {
                carry = Some(s);
                continue;
            }
        }
        segs.push((s, e));
    }

    segs.into_iter()
        .filter_map(|(s, e)| {
            // pitch: median of the central 60% (excluding onset and release)
            let len = e - s;
            let a = s + len / 5;
            let b = (e - len / 5).max(a + 1);
            let mut vals: Vec<f32> = midi[a..b.min(n)].iter().copied().filter(|m| m.is_finite()).collect();
            if vals.is_empty() {
                vals = midi[s..e].iter().copied().filter(|m| m.is_finite()).collect();
            }
            if vals.is_empty() {
                return None;
            }
            let m = median(&mut vals).round().clamp(0.0, 127.0) as u8;
            Some(NoteOut { start: s as f64 * FRAME_S, duration: len as f64 * FRAME_S, midi: m })
        })
        .collect()
}

/// Word -> text understood by the phonemizer (lowercase, no punctuation).
pub fn clean_word(w: &str) -> String {
    w.chars()
        .filter(|c| c.is_alphabetic() || *c == '\'')
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .trim_matches('\'')
        .to_string()
}

/// Distributes words across notes. Whisper timestamps on singing are approximate (often
/// late), so each word snaps to the nearest note onset (in order and within 0.5 s);
/// if none is nearby, the enclosing long note is split. Subsequent notes of the same
/// word get `+`; a phrase-opening note without a word gets "la".
pub fn assign_lyrics(mut notes: Vec<NoteOut>, words: &[Word]) -> (Vec<NoteOut>, Vec<String>) {
    const LATE_S: f64 = 0.1; // typical Whisper delay
    const MAX_S: f64 = 0.5;
    let mut word_at: Vec<Option<usize>> = vec![None; notes.len()];
    let mut next_free = 0usize;
    for (wi, w) in words.iter().enumerate() {
        let target = w.start - LATE_S;
        let best = (next_free..notes.len())
            .map(|i| (i, (notes[i].start - target).abs()))
            .filter(|(_, d)| *d <= MAX_S)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i);
        let idx = match best {
            Some(i) => i,
            None => {
                // split the note containing the word, if it is long enough
                let Some(i) = (next_free.saturating_sub(1)..notes.len()).find(|&i| notes[i].start <= target && target < notes[i].start + notes[i].duration) else {
                    continue;
                };
                let cut = target.max(notes[i].start + 0.15);
                let end = notes[i].start + notes[i].duration;
                if end - cut < 0.15 {
                    continue;
                }
                let tail = NoteOut { start: cut, duration: end - cut, midi: notes[i].midi };
                notes[i].duration = cut - notes[i].start;
                notes.insert(i + 1, tail);
                word_at.insert(i + 1, None);
                i + 1
            }
        };
        word_at[idx] = Some(wi);
        next_free = idx + 1;
    }

    let mut out = Vec::with_capacity(notes.len());
    let mut prev_end = f64::NEG_INFINITY;
    let mut has_word = false;
    for (i, n) in notes.iter().enumerate() {
        let new_phrase = n.start - prev_end > 0.02;
        let tok = match word_at[i] {
            Some(wi) => {
                has_word = true;
                let t = clean_word(&words[wi].text);
                if t.is_empty() {
                    "la".to_string()
                } else {
                    t
                }
            }
            None if new_phrase || !has_word => {
                has_word = true;
                "la".to_string()
            }
            None => "+".to_string(),
        };
        out.push(tok);
        prev_end = n.start + n.duration;
    }
    (notes, out)
}

/// Absolute pitch curve sampled every 20 ms, voiced frames only.
pub fn pitch_curve(midi: &[f32]) -> Vec<CurvePoint> {
    midi.iter()
        .enumerate()
        .step_by(2)
        .filter(|(_, m)| m.is_finite())
        .map(|(k, &m)| CurvePoint { t: (k as f64 * FRAME_S) as f32, v: (m * 100.0).round() / 100.0 })
        .collect()
}

/// Smooths the curve with a 5-frame median filter (removes isolated detector spikes).
pub fn median_smooth(midi: &[f32]) -> Vec<f32> {
    (0..midi.len())
        .map(|i| {
            if !midi[i].is_finite() {
                return f32::NAN;
            }
            let lo = i.saturating_sub(2);
            let hi = (i + 3).min(midi.len());
            let mut v: Vec<f32> = midi[lo..hi].iter().copied().filter(|m| m.is_finite()).collect();
            median(&mut v)
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "transcribe")]
pub use models::Transcriber;

#[cfg(feature = "transcribe")]
mod models {
    use std::path::Path;
    use std::sync::Mutex;

    use anyhow::{anyhow, ensure, Context, Result};
    use ort::session::Session;
    use ort::value::Tensor;
    use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

    use super::*;

    pub struct Transcriber {
        rmvpe: Mutex<Session>,
        whisper: WhisperContext,
    }

    impl Transcriber {
        pub fn load(rmvpe: &Path, whisper: &Path) -> Result<Self> {
            let env = crate::diffsinger::shared_env()?;
            let rmvpe = Session::builder(&env)?
                .commit_from_file(rmvpe)
                .with_context(|| format!("load RMVPE {}", rmvpe.display()))?;
            let whisper = WhisperContext::new_with_params(
                whisper.to_str().ok_or_else(|| anyhow!("invalid Whisper path"))?,
                WhisperContextParameters::default(),
            )
            .map_err(|e| anyhow!("load Whisper {}: {e}", whisper.display()))?;
            Ok(Self { rmvpe: Mutex::new(rmvpe), whisper })
        }

        /// Loads from `VOCALSYNTH_RMVPE` and `VOCALSYNTH_WHISPER` env vars.
        pub fn load_from_env() -> Result<Self> {
            let r = std::env::var("VOCALSYNTH_RMVPE").context("missing VOCALSYNTH_RMVPE (path to rmvpe.onnx)")?;
            let w = std::env::var("VOCALSYNTH_WHISPER").context("missing VOCALSYNTH_WHISPER (path to Whisper ggml model)")?;
            Self::load(Path::new(&r), Path::new(&w))
        }

        /// f0 in Hz per 10 ms frame (0 = unvoiced).
        pub fn f0(&self, wav16k: &[f32]) -> Result<Vec<f32>> {
            let (mel, frames) = rmvpe_mel(wav16k);
            let mut f0 = Vec::with_capacity(frames);
            // ~64 s chunks (multiple of 32 frames) to bound memory usage
            const CHUNK: usize = 6400;
            let mut sess = self.rmvpe.lock().unwrap_or_else(|e| e.into_inner());
            let mut s = 0;
            while s < frames {
                let e = (s + CHUNK).min(frames);
                let t = e - s;
                let tp = t.div_ceil(32) * 32;
                let mut chunk = vec![0f32; 128 * tp];
                for m in 0..128 {
                    chunk[m * tp..m * tp + t].copy_from_slice(&mel[m * frames + s..m * frames + e]);
                    // zero padding (matches constant F.pad)
                }
                let input = Tensor::from_array((vec![1i64, 128, tp as i64], chunk))?;
                let out = sess.run(ort::inputs!["input" => input])?;
                let (_, data) = out["output"].try_extract_tensor::<f32>()?;
                ensure!(data.len() >= t * 360, "RMVPE returned {} values", data.len());
                f0.extend(rmvpe_decode(&data[..t * 360], t, 0.03));
                s = e;
            }
            Ok(f0)
        }

        /// Timed words. `language`: "es", "en", or `None` (auto-detect).
        pub fn words(&self, wav16k: &[f32], language: Option<&str>) -> Result<(Vec<Word>, String)> {
            let mut state = self.whisper.create_state().map_err(|e| anyhow!("Whisper: {e}"))?;
            let mut p = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: -1.0 });
            p.set_language(Some(language.unwrap_or("auto")));
            p.set_token_timestamps(true);
            p.set_print_special(false);
            p.set_print_progress(false);
            p.set_print_realtime(false);
            p.set_print_timestamps(false);
            p.set_suppress_blank(true);
            p.set_suppress_nst(true);
            p.set_temperature(0.0);
            p.set_no_speech_thold(0.6);
            p.set_n_threads(std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(4).min(8));
            state.full(p, wav16k).map_err(|e| anyhow!("Whisper: {e}"))?;
            let lang = whisper_rs::get_lang_str(state.full_lang_id_from_state()).unwrap_or("en").to_string();

            let mut words: Vec<Word> = Vec::new();
            for seg in state.as_iter() {
                if seg.no_speech_probability() > 0.6 {
                    continue;
                }
                for i in 0..seg.n_tokens() {
                    let Some(tok) = seg.get_token(i) else { continue };
                    let text = tok.to_str_lossy().map(|c| c.into_owned()).unwrap_or_default();
                    if text.starts_with("[_") || text.starts_with("<|") {
                        continue;
                    }
                    let d = tok.token_data();
                    let (t0, t1) = (d.t0 as f64 / 100.0, d.t1 as f64 / 100.0);
                    let starts_word = text.starts_with(' ') || words.is_empty();
                    let piece = text.trim();
                    if piece.is_empty() {
                        continue;
                    }
                    if starts_word || !piece.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '\'') {
                        if piece.chars().all(|c| !c.is_alphanumeric()) {
                            continue; // standalone punctuation
                        }
                        words.push(Word { text: piece.to_string(), start: t0, end: t1.max(t0) });
                    } else if let Some(w) = words.last_mut() {
                        w.text.push_str(piece);
                        w.end = w.end.max(t1);
                    }
                }
            }
            // Whisper hallucinates text during silence: words without voiced pitch are filtered below
            Ok((words, lang))
        }

        pub fn transcribe(&self, wav_bytes: &[u8], language: Option<&str>) -> Result<Transcription> {
            let (mono, sr) = decode_wav(wav_bytes)?;
            ensure!(!mono.is_empty(), "WAV is empty");
            let wav16k = resample_sinc(&mono, sr, SR);
            let duration = wav16k.len() as f64 / SR as f64;
            let f0 = self.f0(&wav16k)?;
            let midi: Vec<f32> = f0.iter().map(|&hz| if hz > 0.0 { hz_to_midi(hz) } else { f32::NAN }).collect();
            let midi = median_smooth(&midi);
            let (mut words, lang) = self.words(&wav16k, language)?;
            words.retain(|w| {
                let a = (w.start / FRAME_S) as usize;
                let b = ((w.end / FRAME_S).ceil() as usize).min(midi.len());
                a < b && midi[a..b].iter().any(|m| m.is_finite())
            });
            let (notes, lyrics) = assign_lyrics(segment_notes(&midi, &energy_db(&wav16k)), &words);
            Ok(Transcription { language: lang, duration, notes, lyrics, pitch: pitch_curve(&midi), words })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(hz: f32, secs: f32, sr: u32) -> Vec<f32> {
        (0..(secs * sr as f32) as usize).map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / sr as f32).sin() * 0.5).collect()
    }

    #[test]
    fn sine_fft_lands_in_expected_bin() {
        let n = 1024;
        let mut re: Vec<f32> = (0..n).map(|i| (2.0 * std::f32::consts::PI * 8.0 * i as f32 / n as f32).sin()).collect();
        let mut im = vec![0.0; n];
        fft(&mut re, &mut im);
        let mags: Vec<f32> = (0..n / 2).map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt()).collect();
        let peak = mags.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(peak, 8);
    }

    #[test]
    fn resample_keeps_inband_tone_and_rejects_alias() {
        let low = resample_sinc(&sine(440.0, 0.5, 44_100), 44_100, 16_000);
        assert!((low.len() as i64 - 8000).abs() <= 1);
        let rms = (low[1000..7000].iter().map(|x| x * x).sum::<f32>() / 6000.0).sqrt();
        assert!((rms - 0.3535).abs() < 0.02, "440 Hz passes: {rms}");
        let alias = resample_sinc(&sine(12_000.0, 0.5, 44_100), 44_100, 16_000);
        let rms = (alias[1000..7000].iter().map(|x| x * x).sum::<f32>() / 6000.0).sqrt();
        assert!(rms < 0.01, "12 kHz does not alias: {rms}");
    }

    #[test]
    fn mel_matches_rmvpe_shape() {
        let (mel, frames) = rmvpe_mel(&sine(220.0, 1.0, SR));
        assert_eq!(frames, 16_000 / 160 + 1);
        assert_eq!(mel.len(), 128 * frames);
        assert!(mel.iter().all(|v| v.is_finite() && *v >= (1e-5f32).ln() - 1e-3));
        // 220 Hz energy falls in lower bands, not upper bands
        let band = |m: usize| mel[m * frames + frames / 2];
        assert!(band(10) > band(120));
    }

    #[test]
    fn mel_filters_cover_30_to_8000() {
        let f = mel_filters(SR, 1024, 128, 30.0, 8000.0);
        assert_eq!(f.len(), 128);
        assert_eq!(f[0].len(), 513);
        assert!(f.iter().all(|row| row.iter().any(|&v| v > 0.0)));
    }

    #[test]
    fn decodes_highest_probability_bin() {
        let mut sal = vec![0f32; 2 * 360];
        // frame 0: peak at bin 150 -> 1997.38 + 3000 cents ≈ 177.7 Hz
        sal[150] = 0.9;
        sal[149] = 0.3;
        sal[151] = 0.3;
        let f0 = rmvpe_decode(&sal, 2, 0.03);
        let expected = 10.0 * 2f32.powf((1997.3794 + 3000.0) / 1200.0);
        assert!((f0[0] - expected).abs() < 0.5, "{} vs {expected}", f0[0]);
        assert_eq!(f0[1], 0.0, "no peak = unvoiced");
    }

    /// synthetic curve: MIDI notes with frame durations, NaN = silence
    fn curve(parts: &[(f32, usize)]) -> Vec<f32> {
        parts.iter().flat_map(|&(m, n)| std::iter::repeat_n(m, n)).collect()
    }

    #[test]
    fn splits_notes_by_pitch_and_rest_and_tolerates_vibrato() {
        let mut c = curve(&[(60.0, 40), (62.0, 40), (f32::NAN, 30), (64.0, 60)]);
        // ±0.5 semitone vibrato at 5.5 Hz on the last note
        for (i, v) in c.iter_mut().enumerate().skip(110) {
            *v += 0.5 * (2.0 * std::f32::consts::PI * 5.5 * i as f32 * 0.01).sin();
        }
        let notes = segment_notes(&c, &[]);
        let pitches: Vec<u8> = notes.iter().map(|n| n.midi).collect();
        assert_eq!(pitches, vec![60, 62, 64], "{notes:?}");
        assert!((notes[2].start - 1.1).abs() < 0.02);
    }

    #[test]
    fn short_gap_is_consonant_and_does_not_break_phrase() {
        let c = curve(&[(60.0, 30), (f32::NAN, 8), (60.0, 30)]);
        let notes = segment_notes(&c, &[]);
        assert_eq!(notes.len(), 2, "consonant opens a new note: {notes:?}");
        let gap = notes[1].start - (notes[0].start + notes[0].duration);
        assert!(gap.abs() < 1e-9, "notes are contiguous: {gap}");
    }

    #[test]
    fn each_word_opens_note_and_melismas_get_plus() {
        // "hola" on a rising long note (melisma) and "mundo" on another
        let c = curve(&[(60.0, 30), (62.0, 30), (64.0, 40)]);
        let words = vec![
            Word { text: "Hola,".into(), start: 0.0, end: 0.6 },
            Word { text: "mundo".into(), start: 0.6, end: 1.0 },
        ];
        let (notes, lyr) = assign_lyrics(segment_notes(&c, &[]), &words);
        assert_eq!(lyr, vec!["hola", "+", "mundo"], "{notes:?}");
    }

    #[test]
    fn wordless_phrase_opening_note_gets_la() {
        let notes = vec![NoteOut { start: 0.0, duration: 0.5, midi: 60 }, NoteOut { start: 1.0, duration: 0.5, midi: 62 }];
        let words = vec![Word { text: "sol".into(), start: 1.0, end: 1.4 }];
        assert_eq!(assign_lyrics(notes, &words).1, vec!["la", "sol"]);
    }

    #[test]
    fn slide_merges_into_note_and_late_whisper_snaps_correctly() {
        // 57->60 glide over 120 ms then steady 60; word arrives 0.25 s late
        let mut c: Vec<f32> = (0..12).map(|i| 57.0 + 3.0 * i as f32 / 12.0).collect();
        c.extend(std::iter::repeat_n(60.0, 50));
        c.extend(std::iter::repeat_n(64.0, 50));
        let notes = segment_notes(&c, &[]);
        assert_eq!(notes.iter().map(|n| n.midi).collect::<Vec<_>>(), vec![60, 64], "{notes:?}");
        assert!(notes[0].start < 0.01, "note starts with the slide");
        let words = vec![
            Word { text: "sol".into(), start: 0.25, end: 0.6 },
            Word { text: "mar".into(), start: 0.87, end: 1.2 },
        ];
        assert_eq!(assign_lyrics(notes, &words).1, vec!["sol", "mar"]);
    }

    #[test]
    fn word_without_note_splits_long_note() {
        let notes = vec![NoteOut { start: 0.0, duration: 2.0, midi: 60 }];
        let words = vec![Word { text: "uno".into(), start: 0.05, end: 0.8 }, Word { text: "dos".into(), start: 1.1, end: 1.9 }];
        let (notes, lyr) = assign_lyrics(notes, &words);
        assert_eq!(lyr, vec!["uno", "dos"]);
        assert!((notes[1].start - 1.0).abs() < 1e-9 && (notes[0].duration - 1.0).abs() < 1e-9, "{notes:?}");
    }

    #[test]
    fn two_syllables_on_same_pitch_are_two_notes() {
        // "I can": 59->62 rise on first syllable, unvoiced /k/, second syllable on 62
        let mut c: Vec<f32> = vec![58.8; 10];
        c.extend((0..6).map(|i| 58.8 + 3.2 * i as f32 / 6.0));
        c.extend(std::iter::repeat_n(62.0, 18));
        c.extend(std::iter::repeat_n(f32::NAN, 7));
        c.extend(std::iter::repeat_n(62.0, 30));
        let notes = segment_notes(&c, &[]);
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!((notes[1].start - 0.41).abs() < 0.015, "{notes:?}");

        // "la-la" with voiced /l/: no voicing gap, only an energy dip
        let c = vec![64.0; 60];
        let mut en = vec![-15.0f32; 60];
        for (k, v) in en.iter_mut().enumerate().take(34).skip(26) {
            *v = -15.0 - 12.0 * (1.0 - ((k as f32 - 30.0) / 4.0).abs());
        }
        let notes = segment_notes(&c, &en);
        assert_eq!(notes.iter().map(|n| n.midi).collect::<Vec<_>>(), vec![64, 64], "{notes:?}");
        assert!((notes[1].start - 0.30).abs() < 0.015);
        // tremolo on a long note (±2 dB) does not split
        let en: Vec<f32> = (0..60).map(|k| -15.0 + 2.0 * (k as f32 * 0.6).sin()).collect();
        assert_eq!(segment_notes(&c, &en).len(), 1);
    }

    #[test]
    fn fast_120ms_notes_kept_while_glide_passing_tones_merged() {
        // 64-65-64-62 run at 120 ms with 20 ms glides and a long final note
        let mut c: Vec<f32> = Vec::new();
        let mut prev = 64.0f32;
        for (m, n) in [(64.0f32, 12), (65.0, 12), (64.0, 12), (62.0, 12), (64.0, 50)] {
            for i in 0..n {
                c.push(if i < 2 { prev + (m - prev) * (i as f32 + 1.0) / 3.0 } else { m });
            }
            prev = m;
        }
        let notes = segment_notes(&c, &[]);
        assert_eq!(notes.iter().map(|n| n.midi).collect::<Vec<_>>(), vec![64, 65, 64, 62, 64], "{notes:?}");
        for (k, n) in notes.iter().take(4).enumerate() {
            assert!((n.start - 0.12 * k as f64).abs() < 0.025, "{notes:?}");
        }
        // two-semitone glide with a 50 ms hesitation halfway: single rise, no passing note
        let mut c: Vec<f32> = vec![67.0; 40];
        c.extend((0..8).map(|i| 67.0 + 0.1 * i as f32));
        c.extend(std::iter::repeat_n(67.8, 5));
        c.extend((0..10).map(|i| 67.8 + 0.12 * i as f32));
        c.extend(std::iter::repeat_n(69.0, 40));
        let notes = segment_notes(&c, &[]);
        assert_eq!(notes.iter().map(|n| n.midi).collect::<Vec<_>>(), vec![67, 69], "{notes:?}");
    }

    #[test]
    fn wide_vibrato_does_not_split_note() {
        // ±1 semitone at 5.5 Hz for 1.5 s
        let c: Vec<f32> = (0..150).map(|k| 62.0 + (2.0 * std::f32::consts::PI * 5.5 * k as f32 * 0.01).sin()).collect();
        let notes = segment_notes(&c, &[]);
        assert_eq!(notes.iter().map(|n| n.midi).collect::<Vec<_>>(), vec![62], "{notes:?}");
    }

    #[test]
    fn cleans_punctuation() {
        assert_eq!(clean_word(" ¿Qué?"), "qué");
        assert_eq!(clean_word("don't,"), "don't");
    }
}

#[cfg(all(test, feature = "transcribe"))]
mod model_tests {
    use super::*;

    /// `VS_WAV=… VOCALSYNTH_RMVPE=… VOCALSYNTH_WHISPER=… cargo test --release --features transcribe -- --ignored --nocapture transcribe_wav_file`
    #[test]
    #[ignore]
    fn transcribe_wav_file() {
        let t = models::Transcriber::load_from_env().unwrap();
        let wav = std::fs::read(std::env::var("VS_WAV").unwrap()).unwrap();
        let out = t.transcribe(&wav, None).unwrap();
        for (n, l) in out.notes.iter().zip(&out.lyrics) {
            println!("{:.2} {:.2} {} {}", n.start, n.duration, n.midi, l);
        }
        println!("{:?}", out.words.iter().map(|w| (w.text.as_str(), w.start, w.end)).collect::<Vec<_>>());
    }
}
