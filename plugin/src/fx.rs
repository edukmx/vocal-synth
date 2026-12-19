//! Per-track effects: EQ, compressor, delay and reverb.
//!
//! They are applied offline to a track's rendered (dry) audio, never on the audio
//! thread: playback reads audio by song second (seeks, DAW scrubbing, tempo ratio), so
//! stateful effects there would break on every jump. The result is a processed mono
//! track (EQ + compressor, panned like the dry one) plus an optional stereo return
//! (delay + reverb, with its tail), and export uses exactly the same audio.

use serde::{Deserialize, Serialize};

use crate::playback::Track;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EqFx {
    pub on: bool,
    /// High-pass frequency (Hz); 20 = off.
    pub low_cut_hz: f32,
    /// Low shelf at 200 Hz (dB).
    pub low_db: f32,
    /// Peak at `mid_hz` (dB).
    pub mid_db: f32,
    pub mid_hz: f32,
    /// High shelf at 6 kHz (dB).
    pub high_db: f32,
}

impl Default for EqFx {
    fn default() -> Self {
        Self { on: false, low_cut_hz: 80.0, low_db: 0.0, mid_db: 0.0, mid_hz: 2500.0, high_db: 0.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompFx {
    pub on: bool,
    pub threshold_db: f32,
    pub ratio: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
}

impl Default for CompFx {
    fn default() -> Self {
        Self { on: false, threshold_db: -18.0, ratio: 3.0, attack_ms: 10.0, release_ms: 120.0, makeup_db: 3.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DelayFx {
    pub on: bool,
    /// Delay time in beats (follows the tempo): 0.5 = 1/8, 0.75 = dotted 1/8, 1 = 1/4…
    pub beats: f32,
    pub feedback: f32,
    /// Send level of the echoes (0..1).
    pub mix: f32,
}

impl Default for DelayFx {
    fn default() -> Self {
        Self { on: false, beats: 0.75, feedback: 0.3, mix: 0.2 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReverbFx {
    pub on: bool,
    /// Room size (0..1).
    pub size: f32,
    /// High-frequency damping (0..1).
    pub damping: f32,
    pub predelay_ms: f32,
    /// Send level (0..1).
    pub mix: f32,
}

impl Default for ReverbFx {
    fn default() -> Self {
        Self { on: false, size: 0.6, damping: 0.45, predelay_ms: 20.0, mix: 0.22 }
    }
}

/// Effects of one vocal track. All off by default: projects saved without them sound the same.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackFx {
    pub eq: EqFx,
    pub comp: CompFx,
    pub delay: DelayFx,
    pub reverb: ReverbFx,
}

impl TrackFx {
    pub fn any_on(&self) -> bool {
        self.eq.on || self.comp.on || self.delay.on || self.reverb.on
    }
}

/// Stereo return of a track (delay + reverb), in song seconds like `Track`.
pub struct Wet {
    pub l: Vec<f32>,
    pub r: Vec<f32>,
    pub sample_rate: u32,
    pub start_s: f64,
}

impl Wet {
    pub fn end_s(&self) -> f64 {
        self.start_s + self.l.len() as f64 / self.sample_rate.max(1) as f64
    }

    /// Stereo sample at song second `t`, with linear interpolation (0 outside range).
    #[inline]
    pub fn at(&self, t: f64) -> (f32, f32) {
        let pos = (t - self.start_s) * self.sample_rate as f64;
        if pos < 0.0 {
            return (0.0, 0.0);
        }
        let i = pos as usize;
        let (Some(&l0), Some(&r0)) = (self.l.get(i), self.r.get(i)) else { return (0.0, 0.0) };
        let l1 = self.l.get(i + 1).copied().unwrap_or(0.0);
        let r1 = self.r.get(i + 1).copied().unwrap_or(0.0);
        let f = (pos - i as f64) as f32;
        (l0 + (l1 - l0) * f, r0 + (r1 - r0) * f)
    }
}

/// Applies `fx` to `dry`: returns the processed mono track (EQ, compressor) and the
/// stereo return (delay, reverb) if either is on. `dry.bpm` sets the delay time.
pub fn process(dry: &Track, fx: &TrackFx) -> (Track, Option<Wet>) {
    let sr = dry.sample_rate.max(1) as f32;
    let mut x = dry.samples.clone();
    if fx.eq.on {
        eq(&mut x, &fx.eq, sr);
    }
    if fx.comp.on {
        compress(&mut x, &fx.comp, sr);
    }
    let track = Track { samples: x, sample_rate: dry.sample_rate, start_s: dry.start_s, bpm: dry.bpm, wav: Vec::new() };
    if !fx.delay.on && !fx.reverb.on {
        return (track, None);
    }
    let tail_s = tail_seconds(fx, dry.bpm);
    let n = track.samples.len() + (tail_s * sr) as usize;
    let mut input = track.samples.clone();
    input.resize(n, 0.0);
    let (mut l, mut r) = (vec![0.0; n], vec![0.0; n]);
    // delay: its echoes go to the return and also feed the reverb
    let mut rev_in = input.clone();
    if fx.delay.on {
        let (dl, dr) = delay(&input, &fx.delay, dry.bpm, sr);
        for i in 0..n {
            l[i] += dl[i] * fx.delay.mix;
            r[i] += dr[i] * fx.delay.mix;
            rev_in[i] += (dl[i] + dr[i]) * 0.5 * fx.delay.mix;
        }
    }
    if fx.reverb.on {
        let (rl, rr) = reverb(&rev_in, &fx.reverb, sr);
        for i in 0..n {
            l[i] += rl[i] * fx.reverb.mix;
            r[i] += rr[i] * fx.reverb.mix;
        }
    }
    let wet = Wet { l, r, sample_rate: dry.sample_rate, start_s: dry.start_s };
    (track, Some(wet))
}

/// How long the return keeps sounding after the dry audio ends.
fn tail_seconds(fx: &TrackFx, bpm: f64) -> f32 {
    let mut s = 0.0;
    if fx.delay.on {
        let d = delay_seconds(&fx.delay, bpm);
        let fb = fx.delay.feedback.clamp(0.0, 0.95);
        // repeats until -60 dB
        let repeats = if fb > 0.01 { (1e-3_f32.ln() / fb.ln()).ceil() } else { 1.0 };
        s += d * (repeats + 1.0);
    }
    if fx.reverb.on {
        s += fx.reverb.predelay_ms / 1000.0 + 1.0 + 4.0 * fx.reverb.size.clamp(0.0, 1.0);
    }
    s.min(15.0)
}

fn delay_seconds(d: &DelayFx, bpm: f64) -> f32 {
    (d.beats.max(1.0 / 16.0) as f64 * 60.0 / bpm.max(1.0)) as f32
}

// --- EQ (RBJ cookbook biquads) ---

#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        let a0 = a[0];
        Self {
            b0: (b[0] / a0) as f32,
            b1: (b[1] / a0) as f32,
            b2: (b[2] / a0) as f32,
            a1: (a[1] / a0) as f32,
            a2: (a[2] / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(f: f32, sr: f32) -> Self {
        let (cs, alpha) = Self::w(f, sr, std::f64::consts::FRAC_1_SQRT_2);
        Self::new([(1.0 + cs) / 2.0, -(1.0 + cs), (1.0 + cs) / 2.0], [1.0 + alpha, -2.0 * cs, 1.0 - alpha])
    }

    fn peak(f: f32, sr: f32, db: f32, q: f64) -> Self {
        let a = 10f64.powf(db as f64 / 40.0);
        let (cs, alpha) = Self::w(f, sr, q);
        Self::new([1.0 + alpha * a, -2.0 * cs, 1.0 - alpha * a], [1.0 + alpha / a, -2.0 * cs, 1.0 - alpha / a])
    }

    fn shelf(f: f32, sr: f32, db: f32, high: bool) -> Self {
        let a = 10f64.powf(db as f64 / 40.0);
        let (cs, alpha) = Self::w(f, sr, std::f64::consts::FRAC_1_SQRT_2);
        let sq = 2.0 * a.sqrt() * alpha;
        if high {
            Self::new(
                [a * ((a + 1.0) + (a - 1.0) * cs + sq), -2.0 * a * ((a - 1.0) + (a + 1.0) * cs), a * ((a + 1.0) + (a - 1.0) * cs - sq)],
                [(a + 1.0) - (a - 1.0) * cs + sq, 2.0 * ((a - 1.0) - (a + 1.0) * cs), (a + 1.0) - (a - 1.0) * cs - sq],
            )
        } else {
            Self::new(
                [a * ((a + 1.0) - (a - 1.0) * cs + sq), 2.0 * a * ((a - 1.0) - (a + 1.0) * cs), a * ((a + 1.0) - (a - 1.0) * cs - sq)],
                [(a + 1.0) + (a - 1.0) * cs + sq, -2.0 * ((a - 1.0) + (a + 1.0) * cs), (a + 1.0) + (a - 1.0) * cs - sq],
            )
        }
    }

    fn w(f: f32, sr: f32, q: f64) -> (f64, f64) {
        let f = (f as f64).clamp(10.0, sr as f64 * 0.45);
        let w0 = 2.0 * std::f64::consts::PI * f / sr as f64;
        (w0.cos(), w0.sin() / (2.0 * q))
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        // transposed direct form II
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

fn eq(x: &mut [f32], e: &EqFx, sr: f32) {
    let mut stages: Vec<Biquad> = Vec::new();
    if e.low_cut_hz > 21.0 {
        stages.push(Biquad::highpass(e.low_cut_hz, sr));
    }
    if e.low_db.abs() > 0.01 {
        stages.push(Biquad::shelf(200.0, sr, e.low_db, false));
    }
    if e.mid_db.abs() > 0.01 {
        stages.push(Biquad::peak(e.mid_hz, sr, e.mid_db, 1.0));
    }
    if e.high_db.abs() > 0.01 {
        stages.push(Biquad::shelf(6000.0, sr, e.high_db, true));
    }
    for s in x.iter_mut() {
        let mut v = *s;
        for b in stages.iter_mut() {
            v = b.run(v);
        }
        *s = v;
    }
}

// --- Compressor (feed-forward, peak detector in dB, 6 dB soft knee) ---

fn compress(x: &mut [f32], c: &CompFx, sr: f32) {
    let coef = |ms: f32| (-1.0 / (ms.max(0.1) * 0.001 * sr)).exp();
    let (att, rel) = (coef(c.attack_ms), coef(c.release_ms));
    let ratio = c.ratio.max(1.0);
    let knee = 6.0_f32;
    let makeup = 10f32.powf(c.makeup_db / 20.0);
    let mut env_db = -120.0_f32;
    for s in x.iter_mut() {
        let lvl = 20.0 * s.abs().max(1e-6).log10();
        let k = if lvl > env_db { att } else { rel };
        env_db = lvl + (env_db - lvl) * k;
        let over = env_db - c.threshold_db;
        let gr = if over <= -knee / 2.0 {
            0.0
        } else if over >= knee / 2.0 {
            over * (1.0 - 1.0 / ratio)
        } else {
            (1.0 - 1.0 / ratio) * (over + knee / 2.0).powi(2) / (2.0 * knee)
        };
        *s *= 10f32.powf(-gr / 20.0) * makeup;
    }
}

// --- Delay (ping-pong, softened repeats) ---

fn delay(x: &[f32], d: &DelayFx, bpm: f64, sr: f32) -> (Vec<f32>, Vec<f32>) {
    let n = x.len();
    let dn = ((delay_seconds(d, bpm) * sr).round() as usize).max(1);
    let fb = d.feedback.clamp(0.0, 0.95);
    let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    // line feeding the left and right taps; repeats alternate sides
    let (mut bl, mut br) = (vec![0.0_f32; dn], vec![0.0_f32; dn]);
    let (mut lp_l, mut lp_r) = (0.0_f32, 0.0_f32);
    for i in 0..n {
        let k = i % dn;
        let (yl, yr) = (bl[k], br[k]);
        l[i] = yl;
        r[i] = yr;
        // a gentle low-pass in the feedback so repeats get darker
        lp_l += (yr - lp_l) * 0.6;
        lp_r += (yl - lp_r) * 0.6;
        bl[k] = x[i] + lp_l * fb;
        br[k] = lp_r * fb;
    }
    (l, r)
}

// --- Reverb (Freeverb-style: 8 parallel combs + 4 allpasses per channel) ---

const COMBS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASSES: [usize; 4] = [556, 441, 341, 225];
const SPREAD: usize = 23;

struct Comb {
    buf: Vec<f32>,
    i: usize,
    store: f32,
}

impl Comb {
    #[inline]
    fn run(&mut self, x: f32, fb: f32, damp: f32) -> f32 {
        let y = self.buf[self.i];
        self.store = y * (1.0 - damp) + self.store * damp;
        self.buf[self.i] = x + self.store * fb;
        self.i = (self.i + 1) % self.buf.len();
        y
    }
}

struct Allpass {
    buf: Vec<f32>,
    i: usize,
}

impl Allpass {
    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let b = self.buf[self.i];
        let y = -x + b;
        self.buf[self.i] = x + b * 0.5;
        self.i = (self.i + 1) % self.buf.len();
        y
    }
}

fn reverb(x: &[f32], rv: &ReverbFx, sr: f32) -> (Vec<f32>, Vec<f32>) {
    let n = x.len();
    let scale = sr / 44_100.0;
    let len = |l: usize| ((l as f32 * scale).round() as usize).max(1);
    let fb = 0.7 + 0.28 * rv.size.clamp(0.0, 1.0);
    let damp = 0.4 * rv.damping.clamp(0.0, 1.0);
    let mk = |extra: usize| -> (Vec<Comb>, Vec<Allpass>) {
        (
            COMBS.iter().map(|&c| Comb { buf: vec![0.0; len(c + extra)], i: 0, store: 0.0 }).collect(),
            ALLPASSES.iter().map(|&a| Allpass { buf: vec![0.0; len(a + extra)], i: 0 }).collect(),
        )
    };
    let (mut cl, mut al) = mk(0);
    let (mut cr, mut ar) = mk(SPREAD);
    let pre = (rv.predelay_ms.max(0.0) * 0.001 * sr) as usize;
    let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    for i in 0..n {
        let inp = if i >= pre { x[i - pre] * 0.015 } else { 0.0 };
        let (mut yl, mut yr) = (0.0_f32, 0.0_f32);
        for c in cl.iter_mut() {
            yl += c.run(inp, fb, damp);
        }
        for c in cr.iter_mut() {
            yr += c.run(inp, fb, damp);
        }
        for a in al.iter_mut() {
            yl = a.run(yl);
        }
        for a in ar.iter_mut() {
            yr = a.run(yr);
        }
        l[i] = yl * 3.0;
        r[i] = yr * 3.0;
    }
    (l, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(samples: Vec<f32>) -> Track {
        Track { samples, sample_rate: 44_100, start_s: -0.1, bpm: 120.0, wav: Vec::new() }
    }

    fn sine(hz: f32, secs: f32, amp: f32) -> Vec<f32> {
        (0..(secs * 44_100.0) as usize).map(|i| amp * (i as f32 * hz * std::f32::consts::TAU / 44_100.0).sin()).collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    #[test]
    fn all_off_leaves_the_audio_untouched() {
        let dry = track(sine(440.0, 0.5, 0.5));
        let (out, wet) = process(&dry, &TrackFx::default());
        assert_eq!(out.samples, dry.samples);
        assert!(wet.is_none());
        assert_eq!((out.start_s, out.bpm, out.sample_rate), (dry.start_s, dry.bpm, dry.sample_rate));
        // a project saved before effects existed opens with them all off
        let fx: TrackFx = serde_json::from_str("{}").unwrap();
        assert!(!fx.any_on());
        let fx: TrackFx = serde_json::from_str(r#"{"reverb":{"on":true}}"#).unwrap();
        assert!(fx.reverb.on && (fx.reverb.size - 0.6).abs() < 1e-6, "missing fields take defaults");
    }

    #[test]
    fn flat_eq_is_transparent_and_low_cut_removes_rumble() {
        let tone = sine(1000.0, 0.5, 0.5);
        let fx = TrackFx { eq: EqFx { on: true, low_cut_hz: 20.0, ..Default::default() }, ..Default::default() };
        let (out, _) = process(&track(tone.clone()), &fx);
        assert_eq!(out.samples, tone, "flat EQ with low cut off does nothing");
        let fx = TrackFx { eq: EqFx { on: true, low_cut_hz: 120.0, ..Default::default() }, ..Default::default() };
        let (low, _) = process(&track(sine(40.0, 0.5, 0.5)), &fx);
        assert!(rms(&low.samples[11_025..]) < 0.25 * rms(&sine(40.0, 0.5, 0.5)), "40 Hz is cut");
        let (mid, _) = process(&track(tone.clone()), &fx);
        let ratio = rms(&mid.samples[11_025..]) / rms(&tone[11_025..]);
        assert!((ratio - 1.0).abs() < 0.05, "1 kHz passes: {ratio}");
        let fx = TrackFx { eq: EqFx { on: true, low_cut_hz: 20.0, mid_db: 6.0, mid_hz: 1000.0, ..Default::default() }, ..Default::default() };
        let (boost, _) = process(&track(tone.clone()), &fx);
        let ratio = rms(&boost.samples[11_025..]) / rms(&tone[11_025..]);
        assert!((ratio - 2.0).abs() < 0.1, "+6 dB at its frequency: {ratio}");
    }

    #[test]
    fn compressor_leaves_quiet_audio_and_reduces_loud_audio() {
        let fx = TrackFx { comp: CompFx { on: true, threshold_db: -12.0, ratio: 4.0, makeup_db: 0.0, ..Default::default() }, ..Default::default() };
        let quiet = sine(440.0, 0.5, 0.05); // -26 dB peak
        let (q, _) = process(&track(quiet.clone()), &fx);
        let ratio = rms(&q.samples[4410..]) / rms(&quiet[4410..]);
        assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
        let loud = sine(440.0, 0.5, 0.9); // ~-1 dB peak: ~11 dB over, 4:1 takes off ~8 dB
        let (l, _) = process(&track(loud.clone()), &fx);
        let ratio = rms(&l.samples[11_025..]) / rms(&loud[11_025..]);
        assert!(ratio < 0.5 && ratio > 0.3, "{ratio}");
    }

    #[test]
    fn delay_echo_lands_on_the_beat_and_alternates_sides() {
        let mut x = vec![0.0; 44_100];
        x[0] = 1.0;
        let fx = TrackFx { delay: DelayFx { on: true, beats: 0.5, feedback: 0.5, mix: 1.0 }, ..Default::default() };
        let (_, wet) = process(&track(x), &fx);
        let wet = wet.unwrap();
        let d = (0.25 * 44_100.0) as usize; // 1/8 at 120 BPM = 0.25 s
        assert!(wet.l[..d].iter().chain(&wet.r[..d]).all(|v| v.abs() < 1e-9), "nothing before the first echo");
        assert!((wet.l[d] - 1.0).abs() < 1e-6 && wet.r[d].abs() < 1e-9, "first echo on the left");
        let r2 = wet.r[2 * d..2 * d + 4].iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(r2 > 0.1 && r2 < 0.5, "second echo on the right, quieter: {r2}");
        assert!(wet.l.len() > 44_100, "the return is longer than the dry audio (tail)");
    }

    #[test]
    fn reverb_tail_decays_and_stays_finite() {
        let mut x = sine(300.0, 0.3, 0.5);
        x.resize(22_050, 0.0);
        let fx = TrackFx { reverb: ReverbFx { on: true, ..Default::default() }, ..Default::default() };
        let (dry, wet) = process(&track(x), &fx);
        let wet = wet.unwrap();
        assert_eq!(dry.samples.len(), 22_050, "the dry part keeps its length");
        assert!(wet.l.len() >= 22_050 + (3.0 * 44_100.0) as usize, "tail of at least 3 s at size 0.6");
        assert!(wet.l.iter().chain(&wet.r).all(|v| v.is_finite()));
        let n = wet.l.len();
        let early = rms(&wet.l[13_230..22_050]);
        let late = rms(&wet.l[n - 4410..]);
        assert!(early > 1e-3 && late < early * 0.05, "early {early} late {late}");
        assert!(wet.l[13_230..22_050] != wet.r[13_230..22_050], "stereo");
        assert!((wet.end_s() - (-0.1 + n as f64 / 44_100.0)).abs() < 1e-9);
    }

    /// `cargo test --release --lib -- --ignored fx_cost` : the whole chain on 3 minutes.
    #[test]
    #[ignore]
    fn fx_cost() {
        let dry = track(sine(220.0, 180.0, 0.4));
        let fx = TrackFx {
            eq: EqFx { on: true, low_db: 2.0, mid_db: -3.0, high_db: 3.0, ..Default::default() },
            comp: CompFx { on: true, ..Default::default() },
            delay: DelayFx { on: true, ..Default::default() },
            reverb: ReverbFx { on: true, ..Default::default() },
        };
        let t = std::time::Instant::now();
        let _ = process(&dry, &fx);
        println!("3 min with all effects: {:?}", t.elapsed());
    }
}
