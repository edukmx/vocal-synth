//! Rendered audio and how it plays on the audio thread (multi-track stereo).
//!
//! The audio thread never blocks or frees memory: it picks up the new mix with
//! `try_lock` when the generation changes, and the UI thread retains old mixes
//! until the audio thread is no longer using them (so the last `Arc` is never
//! dropped on the audio thread).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nih_plug::prelude::AtomicF32;

/// Rendered vocal, ready for playback.
#[derive(Clone)]
pub struct Track {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Song second of `samples[0]` (< 0 if the first consonant precedes 0).
    pub start_s: f64,
    /// Tempo at which it was rendered (to follow host beats).
    pub bpm: f64,
    pub wav: Vec<u8>,
}

impl Track {
    /// Copy of the audio with the range [lo, hi) (song seconds) shifted by `delta` seconds,
    /// or removed if `delta` is `None`. Edges use short fades to avoid clicks. Used to see
    /// and hear the edit immediately while re-rendering.
    pub fn spliced(&self, lo: f64, hi: f64, delta: Option<f64>) -> Track {
        let sr = self.sample_rate.max(1) as f64;
        let n = self.samples.len() as i64;
        let at = |t: f64| ((t - self.start_s) * sr).round() as i64;
        let (a, b) = (at(lo).clamp(0, n), at(hi).clamp(0, n));
        let mut seg: Vec<f32> = self.samples[a as usize..b as usize].to_vec();
        let fade = ((0.005 * sr) as usize).min(seg.len() / 2);
        let len = seg.len();
        for i in 0..fade {
            let g = i as f32 / fade as f32;
            seg[i] *= g;
            seg[len - 1 - i] *= g;
        }
        let mut out = self.samples.clone();
        out[a as usize..b as usize].fill(0.0);
        let mut start_s = self.start_s;
        if let Some(d) = delta {
            let mut dst = a + (d * sr).round() as i64;
            if dst < 0 {
                let pad = (-dst) as usize;
                out.splice(0..0, std::iter::repeat_n(0.0, pad));
                start_s -= pad as f64 / sr;
                dst = 0;
            }
            let need = dst as usize + seg.len();
            if need > out.len() {
                out.resize(need, 0.0);
            }
            for (i, v) in seg.iter().enumerate() {
                out[dst as usize + i] += v;
            }
        }
        let wav = encode_mono_wav(&out, self.sample_rate).unwrap_or_default();
        Track { samples: out, sample_rate: self.sample_rate, start_s, bpm: self.bpm, wav }
    }

    pub fn end_s(&self) -> f64 {
        self.start_s + self.samples.len() as f64 / self.sample_rate as f64
    }

    /// Sample at song second `t`, with linear interpolation (0 outside range).
    #[inline]
    pub fn sample_at(&self, t: f64) -> f32 {
        let pos = (t - self.start_s) * self.sample_rate as f64;
        if pos < 0.0 {
            return 0.0;
        }
        let i = pos as usize;
        let Some(&a) = self.samples.get(i) else { return 0.0 };
        let b = self.samples.get(i + 1).copied().unwrap_or(0.0);
        let frac = (pos - i as f64) as f32;
        a + (b - a) * frac
    }
}

/// A track in the parallel mix, with its left/right gain.
#[derive(Clone)]
pub struct MixStem {
    pub track: Arc<Track>,
    pub gain_l: f32,
    pub gain_r: f32,
    /// Stereo effects return (delay, reverb) and its gains (volume, pan as balance).
    pub wet: Option<Arc<crate::fx::Wet>>,
    pub wet_l: f32,
    pub wet_r: f32,
}

impl MixStem {
    /// Constant-power stereo gains (`pan` in -1..=1).
    pub fn new(track: Arc<Track>, volume: f32, pan: f32) -> Self {
        let p = pan.clamp(-1.0, 1.0);
        let angle = (p + 1.0) * std::f32::consts::FRAC_PI_4;
        let v = volume.max(0.0);
        Self { track, gain_l: v * angle.cos(), gain_r: v * angle.sin(), wet: None, wet_l: 0.0, wet_r: 0.0 }
    }

    /// Adds the stereo effects return: kept stereo, balanced by `pan`.
    pub fn with_wet(mut self, wet: Option<Arc<crate::fx::Wet>>, volume: f32, pan: f32) -> Self {
        let p = pan.clamp(-1.0, 1.0);
        let v = volume.max(0.0);
        self.wet = wet;
        self.wet_l = v * (1.0 - p).min(1.0);
        self.wet_r = v * (1.0 + p).min(1.0);
        self
    }

    pub fn start_s(&self) -> f64 {
        self.wet.as_ref().map_or(self.track.start_s, |w| w.start_s.min(self.track.start_s))
    }

    pub fn end_s(&self) -> f64 {
        self.wet.as_ref().map_or(self.track.end_s(), |w| w.end_s().max(self.track.end_s()))
    }

    /// Stereo sample of this stem at song second `t`.
    #[inline]
    pub fn frame_at(&self, t: f64) -> (f32, f32) {
        let s = self.track.sample_at(t);
        let (mut l, mut r) = (s * self.gain_l, s * self.gain_r);
        if let Some(w) = &self.wet {
            let (wl, wr) = w.at(t);
            l += wl * self.wet_l;
            r += wr * self.wet_r;
        }
        (l, r)
    }
}

/// 16-bit PCM mono WAV.
pub fn encode_mono_wav(samples: &[f32], sample_rate: u32) -> anyhow::Result<Vec<u8>> {
    let spec = hound::WavSpec { channels: 1, sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
    {
        let mut w = hound::WavWriter::new(&mut cursor, spec)?;
        for s in samples {
            w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)?;
        }
        w.finalize()?;
    }
    Ok(cursor.into_inner())
}

/// Mixes a list of tracks into a 16-bit PCM stereo WAV (for exporting duets, chords, and choirs).
pub fn mix_to_stereo_wav(stems: &[MixStem], sample_rate: u32) -> anyhow::Result<(Vec<u8>, f64)> {
    anyhow::ensure!(!stems.is_empty(), t!("no audible tracks to export", "no hay pistas audibles para exportar"));
    let start_s = stems.iter().map(|s| s.start_s()).fold(f64::INFINITY, f64::min);
    let end_s = stems.iter().map(|s| s.end_s()).fold(f64::NEG_INFINITY, f64::max);
    let total = (((end_s - start_s).max(0.0) * sample_rate as f64).ceil() as usize).max(1);
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
    {
        let mut w = hound::WavWriter::new(&mut cursor, spec)?;
        let dt = 1.0 / sample_rate as f64;
        for i in 0..total {
            let t = start_s + i as f64 * dt;
            let (mut l, mut r) = (0.0_f32, 0.0_f32);
            for st in stems {
                let (sl, sr) = st.frame_at(t);
                l += sl;
                r += sr;
            }
            w.write_sample((soft_clip(l) * i16::MAX as f32).round() as i16)?;
            w.write_sample((soft_clip(r) * i16::MAX as f32).round() as i16)?;
        }
        w.finalize()?;
    }
    Ok((cursor.into_inner(), start_s))
}

#[inline]
fn soft_clip(x: f32) -> f32 {
    if x.abs() <= 0.95 {
        x
    } else {
        x.signum() * (0.95 + 0.05 * ((x.abs() - 0.95) / 0.05).tanh())
    }
}

pub const CMD_NONE: u8 = 0;
pub const CMD_PLAY: u8 = 1;
pub const CMD_STOP: u8 = 2;

/// Shared state between the UI and audio threads.
pub struct Shared {
    mix: Mutex<Arc<Vec<MixStem>>>,
    generation: AtomicU64,
    /// Generation already picked up by the audio thread.
    audio_generation: AtomicU64,
    /// Command from the UI to the built-in player (CMD_*).
    pub command: AtomicU8,
    /// Whether the built-in player is currently playing.
    pub previewing: AtomicBool,
    /// Current position in song seconds (for the UI playhead); NaN = stopped.
    pub position_s: AtomicF32,
    pub sample_rate: AtomicF32,
    /// Start position for the built-in player (song seconds); NaN = from the beginning.
    pub seek_s: AtomicF32,
    /// Host tempo (0 if not provided).
    pub host_bpm: AtomicF32,
    /// Whether the host transport is running.
    pub host_playing: AtomicBool,
    /// Song tempo (written by the UI; used by audio to convert beats to seconds).
    pub song_bpm: AtomicF32,
    /// MIDI recording armed via the REC button (standalone app only).
    pub rec_armed: AtomicBool,
    /// Whether the DAW is recording (inside a DAW, recording follows the DAW).
    pub host_recording: AtomicBool,
    /// Current song second while recording is active (host or built-in player running); NaN otherwise.
    pub rec_pos_s: AtomicF32,
    /// Last song second seen while running (to close notes if stopped while keys are held).
    pub rec_last_s: AtomicF32,
    /// Keyboard notes from the audio thread to the UI.
    pub midi_in: MidiRing,
    /// Note to audition on piano (click or drag in piano roll): counter << 8 | note.
    audition: AtomicU32,
    /// Currently held MIDI keys (bits 0..127), for highlighting in the piano roll.
    held: [AtomicU64; 2],
    /// Mixes already replaced by the UI that the audio thread may still be reading.
    retired: Mutex<Vec<Arc<Vec<MixStem>>>>,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            mix: Mutex::new(Arc::new(Vec::new())),
            generation: AtomicU64::new(0),
            audio_generation: AtomicU64::new(0),
            command: AtomicU8::new(CMD_NONE),
            previewing: AtomicBool::new(false),
            position_s: AtomicF32::new(f32::NAN),
            sample_rate: AtomicF32::new(48_000.0),
            seek_s: AtomicF32::new(f32::NAN),
            host_bpm: AtomicF32::new(0.0),
            host_playing: AtomicBool::new(false),
            song_bpm: AtomicF32::new(120.0),
            rec_armed: AtomicBool::new(false),
            host_recording: AtomicBool::new(false),
            rec_pos_s: AtomicF32::new(f32::NAN),
            rec_last_s: AtomicF32::new(0.0),
            midi_in: MidiRing::default(),
            audition: AtomicU32::new(0),
            held: [AtomicU64::new(0), AtomicU64::new(0)],
            retired: Mutex::new(Vec::new()),
        }
    }
}

impl Shared {
    /// From the audio thread: marks a key as held or released.
    pub fn set_key(&self, note: u8, on: bool) {
        let n = (note & 127) as usize;
        let bit = 1u64 << (n % 64);
        if on {
            self.held[n / 64].fetch_or(bit, Ordering::Relaxed);
        } else {
            self.held[n / 64].fetch_and(!bit, Ordering::Relaxed);
        }
    }

    /// Currently held keys (bit n = MIDI note n).
    pub fn held_keys(&self) -> u128 {
        self.held[0].load(Ordering::Relaxed) as u128 | (self.held[1].load(Ordering::Relaxed) as u128) << 64
    }

    /// From the UI: play `note` on piano (cuts off the previous one).
    pub fn audition(&self, note: u8) {
        let prev = self.audition.load(Ordering::Relaxed);
        self.audition.store(((prev >> 8).wrapping_add(1) << 8) | note as u32, Ordering::Release);
    }

    /// From the audio thread: the note requested since last check, if any.
    pub fn take_audition(&self, seen: &mut u32) -> Option<u8> {
        let v = self.audition.load(Ordering::Acquire);
        if v == *seen {
            return None;
        }
        *seen = v;
        Some((v & 0xff) as u8)
    }

    /// From the UI: publishes a new parallel track mix.
    pub fn publish_mix(&self, stems: Vec<MixStem>) {
        let mut guard = self.mix.lock().unwrap();
        let old = std::mem::replace(&mut *guard, Arc::new(stems));
        self.retired.lock().unwrap().push(old);
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Shortcut for a single centered mono track.
    #[cfg(test)]
    pub fn publish(&self, track: Arc<Track>) {
        self.publish_mix(vec![MixStem { track, gain_l: 1.0, gain_r: 1.0, wet: None, wet_l: 0.0, wet_r: 0.0 }]);
    }

    /// From the UI, periodically: drops mixes no longer used by the audio thread.
    pub fn collect_garbage(&self) {
        if self.audio_generation.load(Ordering::Acquire) == self.generation.load(Ordering::Acquire) {
            self.retired.lock().unwrap().clear();
        }
    }
}

/// The part of the player that lives on the audio thread.
pub struct Player {
    mix: Arc<Vec<MixStem>>,
    seen_generation: u64,
    /// Built-in player position, in song seconds.
    preview_s: f64,
}

impl Default for Player {
    fn default() -> Self {
        Self { mix: Arc::new(Vec::new()), seen_generation: 0, preview_s: 0.0 }
    }
}

/// Keyboard note with its song second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MidiIn {
    pub on: bool,
    pub note: u8,
    pub velocity: u8,
    /// MIDI channel 1..16 (0 = unknown).
    pub channel: u8,
    pub time_s: f32,
}

impl MidiIn {
    fn pack(self) -> u64 {
        self.time_s.to_bits() as u64
            | (self.note as u64) << 32
            | (self.velocity as u64) << 40
            | (self.on as u64) << 48
            | ((self.channel & 0x1F) as u64) << 52
    }
    fn unpack(v: u64) -> Self {
        Self {
            time_s: f32::from_bits(v as u32),
            note: (v >> 32) as u8,
            velocity: (v >> 40) as u8,
            on: (v >> 48) & 1 == 1,
            channel: ((v >> 52) & 0x1F) as u8,
        }
    }
}

const RING: usize = 4096;

/// Lock-free single-producer (audio) single-consumer (UI) ring buffer.
/// If full (UI closed for a long time), new notes are dropped.
pub struct MidiRing {
    slots: Box<[AtomicU64]>,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl Default for MidiRing {
    fn default() -> Self {
        Self { slots: (0..RING).map(|_| AtomicU64::new(0)).collect(), head: AtomicUsize::new(0), tail: AtomicUsize::new(0) }
    }
}

impl MidiRing {
    /// Audio thread only.
    pub fn push(&self, ev: MidiIn) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        if head.wrapping_sub(self.tail.load(Ordering::Acquire)) >= RING {
            return false;
        }
        self.slots[head % RING].store(ev.pack(), Ordering::Relaxed);
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// UI thread only.
    pub fn pop(&self) -> Option<MidiIn> {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail == self.head.load(Ordering::Acquire) {
            return None;
        }
        let v = self.slots[tail % RING].load(Ordering::Relaxed);
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(MidiIn::unpack(v))
    }
}

/// Simple piano synth: plays on MIDI keyboard input and when clicking or dragging notes in the
/// piano roll. Harmonic partials decay faster at higher frequencies (bright attack that rounds
/// out); releasing the key damps it in ~0.1 s.
pub struct PianoSynth {
    // note, phase, age in samples, gain, releasing, velocity
    voices: [(u8, f32, u32, f32, bool, f32); 16],
}

impl Default for PianoSynth {
    fn default() -> Self {
        Self { voices: [(0, 0.0, u32::MAX, 0.0, false, 0.0); 16] }
    }
}

const PARTIALS: [f32; 6] = [1.0, 0.5, 0.28, 0.16, 0.09, 0.05];
const PIANO_MAX_S: f32 = 2.5;

impl PianoSynth {
    fn silent(v: &(u8, f32, u32, f32, bool, f32), max_age: u32) -> bool {
        v.2 >= max_age || v.3 < 1e-4
    }

    /// Key pressed (`velocity` 0..1).
    pub fn note_on(&mut self, note: u8, velocity: f32, sample_rate: f32) {
        let max_age = (PIANO_MAX_S * sample_rate) as u32;
        // same key again: release the previous voice
        for v in self.voices.iter_mut().filter(|v| v.0 == note) {
            v.4 = true;
        }
        let slot = self
            .voices
            .iter()
            .position(|v| Self::silent(v, max_age))
            .unwrap_or_else(|| (0..self.voices.len()).max_by_key(|&i| self.voices[i].2).unwrap_or(0));
        self.voices[slot] = (note, 0.0, 0, 1.0, false, velocity.clamp(0.15, 1.0));
    }

    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut().filter(|v| v.0 == note) {
            v.4 = true;
        }
    }

    /// Piano roll note: one at a time (dragging does not pile up voices).
    pub fn strike(&mut self, note: u8, sample_rate: f32) {
        for v in self.voices.iter_mut() {
            v.4 = true;
        }
        self.note_on(note, 0.8, sample_rate);
        // rings out naturally even though no one "releases the key"
    }

    pub fn render_add(&mut self, sample_rate: f32, out_l: &mut [f32], out_r: &mut [f32]) {
        let sr = sample_rate.max(1.0);
        let max_age = (PIANO_MAX_S * sr) as u32;
        let damp = (-1.0 / (0.04 * sr)).exp();
        for v in self.voices.iter_mut() {
            if Self::silent(v, max_age) {
                continue;
            }
            let f0 = 440.0 * 2f32.powf((v.0 as f32 - 69.0) / 12.0);
            // decay: shorter on higher notes, like a piano
            let tau = (1.1 * (261.6 / f0).powf(0.35)).clamp(0.35, 1.8);
            let level = 0.16 * (0.35 + 0.65 * v.5);
            for (l, r) in out_l.iter_mut().zip(out_r.iter_mut()) {
                let t = v.2 as f32 / sr;
                let attack = (t / 0.002).min(1.0);
                let mut s = 0.0;
                for (k, a) in PARTIALS.iter().enumerate() {
                    let h = (k + 1) as f32;
                    if f0 * h > sr * 0.45 {
                        break;
                    }
                    s += a * (v.1 * h * std::f32::consts::TAU).sin() * (-t * h.powf(0.8) / tau).exp();
                }
                if v.4 {
                    v.3 *= damp;
                }
                let out = s * level * attack * v.3;
                *l += out;
                *r += out;
                v.1 = (v.1 + f0 / sr).fract();
                v.2 = v.2.saturating_add(1);
            }
        }
    }
}

/// Where timing comes from for this block.
pub enum Clock {
    /// Nothing playing.
    Stopped,
    /// Host beats (converted using the render tempo).
    HostBeats(f64),
    /// Host seconds.
    HostSeconds(f64),
}

impl Player {
    /// Picks up the new mix if available (non-blocking).
    fn sync(&mut self, shared: &Shared) {
        let gen = shared.generation.load(Ordering::Acquire);
        if gen != self.seen_generation {
            if let Ok(guard) = shared.mix.try_lock() {
                self.mix = guard.clone();
                self.seen_generation = gen;
                shared.audio_generation.store(gen, Ordering::Release);
            }
        }
    }

    /// Fills `out_l` and `out_r` by summing all active tracks in parallel.
    pub fn render_stereo(&mut self, shared: &Shared, clock: Clock, sample_rate: f32, out_l: &mut [f32], out_r: &mut [f32]) {
        self.sync(shared);
        let n = out_l.len().min(out_r.len());
        match shared.command.swap(CMD_NONE, Ordering::AcqRel) {
            CMD_PLAY if !self.mix.is_empty() || shared.rec_armed.load(Ordering::Relaxed) => {
                let min_start = self.mix.iter().map(|s| s.track.start_s).fold(0.0_f64, f64::min);
                let seek = shared.seek_s.load(Ordering::Relaxed);
                self.preview_s = if seek.is_finite() { seek as f64 } else { min_start };
                shared.previewing.store(true, Ordering::Release);
            }
            CMD_STOP => shared.previewing.store(false, Ordering::Release),
            _ => {}
        }
        // Without audio, only the built-in player runs (for REC recording); the host does not.
        if self.mix.is_empty() && !shared.previewing.load(Ordering::Acquire) {
            out_l[..n].fill(0.0);
            out_r[..n].fill(0.0);
            shared.position_s.store(f32::NAN, Ordering::Relaxed);
            return;
        }
        let max_end = self.mix.iter().map(|s| s.end_s()).fold(0.0_f64, f64::max);
        let ref_bpm = self.mix.first().map(|m| m.track.bpm).unwrap_or(shared.song_bpm.load(Ordering::Relaxed) as f64).max(1.0);
        let dt = 1.0 / sample_rate as f64;
        // DAW transport takes priority: if it starts, stop the built-in player.
        if !matches!(clock, Clock::Stopped) && shared.previewing.load(Ordering::Acquire) {
            shared.previewing.store(false, Ordering::Release);
        }
        let t0 = if shared.previewing.load(Ordering::Acquire) {
            let t0 = self.preview_s;
            self.preview_s += n as f64 * dt;
            if self.preview_s > max_end && !shared.rec_armed.load(Ordering::Relaxed) {
                shared.previewing.store(false, Ordering::Release);
            }
            Some(t0)
        } else {
            match clock {
                Clock::Stopped => None,
                Clock::HostBeats(b) => Some(b * 60.0 / ref_bpm),
                Clock::HostSeconds(s) => Some(s),
            }
        };
        match t0 {
            None => {
                out_l[..n].fill(0.0);
                out_r[..n].fill(0.0);
                shared.position_s.store(f32::NAN, Ordering::Relaxed);
            }
            Some(t0) => {
                for i in 0..n {
                    let t = t0 + i as f64 * dt;
                    let (mut l, mut r) = (0.0_f32, 0.0_f32);
                    for st in self.mix.iter() {
                        let (sl, sr) = st.frame_at(t);
                        l += sl;
                        r += sr;
                    }
                    out_l[i] = soft_clip(l);
                    out_r[i] = soft_clip(r);
                }
                shared.position_s.store(t0 as f32, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32]) {
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3), "{a:?} != {b:?}");
    }

    fn track(start_s: f64, scale: f32) -> Arc<Track> {
        Arc::new(Track {
            samples: (0..20).map(|i| i as f32 * scale).collect(),
            sample_rate: 10,
            start_s,
            bpm: 120.0,
            wav: vec![],
        })
    }

    #[test]
    fn piano_plays_and_decays() {
        let shared = Shared::default();
        let mut seen = 0;
        assert_eq!(shared.take_audition(&mut seen), None);
        shared.audition(60);
        assert_eq!(shared.take_audition(&mut seen), Some(60));
        assert_eq!(shared.take_audition(&mut seen), None);
        shared.audition(60); // same note again also triggers
        assert_eq!(shared.take_audition(&mut seen), Some(60));

        let mut p = PianoSynth::default();
        p.strike(60, 48_000.0);
        let (mut l, mut r) = (vec![0.0; 4800], vec![0.0; 4800]);
        p.render_add(48_000.0, &mut l, &mut r);
        let peak = l.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak > 0.05 && peak < 0.5, "{peak}");
        let mut tail = vec![0.0; 120_000];
        let mut tail_r = vec![0.0; 120_000];
        p.render_add(48_000.0, &mut tail, &mut tail_r);
        let mut after = vec![0.0; 480];
        let mut after_r = vec![0.0; 480];
        p.render_add(48_000.0, &mut after, &mut after_r);
        assert!(after.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn key_release_damps_piano_and_tracks_held_keys() {
        let shared = Shared::default();
        shared.set_key(60, true);
        shared.set_key(100, true);
        assert_eq!(shared.held_keys(), (1u128 << 60) | (1u128 << 100));
        shared.set_key(60, false);
        assert_eq!(shared.held_keys(), 1u128 << 100);

        let mut p = PianoSynth::default();
        p.note_on(48, 1.0, 48_000.0);
        p.note_on(52, 1.0, 48_000.0); // chord: both sound
        let (mut l, mut r) = (vec![0.0; 480], vec![0.0; 480]);
        p.render_add(48_000.0, &mut l, &mut r);
        p.note_off(48);
        p.note_off(52);
        let (mut l, mut r) = (vec![0.0; 24_000], vec![0.0; 24_000]);
        p.render_add(48_000.0, &mut l, &mut r);
        assert!(l[23_000..].iter().all(|x| x.abs() < 1e-3), "still ringing after release");
    }

    #[test]
    fn preview_runs_without_audio_when_rec_armed() {
        let shared = Shared::default();
        shared.rec_armed.store(true, Ordering::Relaxed);
        let mut p = Player::default();
        shared.command.store(CMD_PLAY, Ordering::Release);
        let (mut l, mut r) = (vec![0.0; 10], vec![0.0; 10]);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        assert!(shared.previewing.load(Ordering::Acquire));
        assert!((shared.position_s.load(Ordering::Relaxed) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn midi_ring_preserves_order_and_fills_up() {
        let q = MidiRing::default();
        let ev = |n| MidiIn { on: true, note: n, velocity: 100, channel: 16, time_s: n as f32 * 0.5 };
        assert!(q.push(ev(60)) && q.push(MidiIn { on: false, ..ev(61) }));
        assert_eq!(q.pop(), Some(ev(60)));
        assert_eq!(q.pop(), Some(MidiIn { on: false, ..ev(61) }));
        assert_eq!(q.pop(), None);
        for i in 0..RING {
            assert!(q.push(ev((i % 128) as u8)));
        }
        assert!(!q.push(ev(1)));
    }

    #[test]
    fn daw_stops_built_in_player() {
        let shared = Shared::default();
        shared.publish_mix(vec![MixStem::new(track(0.0, 0.1), 1.0, 0.0)]);
        let mut p = Player::default();
        shared.command.store(CMD_PLAY, Ordering::Release);
        let (mut l, mut r) = (vec![0.0; 4], vec![0.0; 4]);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        assert!(shared.previewing.load(Ordering::Acquire));
        p.render_stereo(&shared, Clock::HostSeconds(0.5), 10.0, &mut l, &mut r);
        assert!(!shared.previewing.load(Ordering::Acquire));
    }

    #[test]
    fn interpolates_and_respects_start_offset() {
        let t = track(-0.5, 0.05);
        assert_eq!(t.sample_at(-1.0), 0.0);
        assert_eq!(t.sample_at(-0.5), 0.0);
        assert!((t.sample_at(0.0) - 0.25).abs() < 1e-5);
        assert!((t.sample_at(0.05) - 0.275).abs() < 1e-5);
        assert_eq!(t.sample_at(10.0), 0.0);
    }

    #[test]
    fn mixes_two_voices_in_parallel_stereo() {
        let shared = Shared::default();
        // Voice 1 hard left, Voice 2 hard right.
        let s1 = MixStem::new(track(0.0, 0.1), 1.0, -1.0);
        let s2 = MixStem::new(track(0.0, 0.2), 1.0, 1.0);
        shared.publish_mix(vec![s1, s2]);
        let mut p = Player::default();
        let (mut l, mut r) = ([0.0; 3], [0.0; 3]);
        shared.command.store(CMD_PLAY, Ordering::Release);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        approx(&l, &[0.0, 0.1, 0.2]);
        approx(&r, &[0.0, 0.2, 0.4]);
    }

    #[test]
    fn built_in_player_starts_before_zero() {
        let shared = Shared::default();
        shared.publish(track(-0.5, 0.05));
        let mut p = Player::default();
        let (mut l, mut r) = ([0.0; 4], [0.0; 4]);
        shared.command.store(CMD_PLAY, Ordering::Release);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        approx(&l, &[0.0, 0.05, 0.10, 0.15]);
        assert!(shared.previewing.load(Ordering::Acquire));
        shared.publish(track(0.0, 0.05));
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        approx(&l, &[0.0, 0.0, 0.05, 0.10]);
        shared.collect_garbage();
        assert!(shared.retired.lock().unwrap().is_empty());
    }

    #[test]
    fn follows_host_beats() {
        let shared = Shared::default();
        shared.publish(track(0.0, 0.05));
        let mut p = Player::default();
        let (mut l, mut r) = ([0.0; 2], [0.0; 2]);
        // Beat 1 at 120 BPM = 0.5 s = sample 5 (0.25).
        p.render_stereo(&shared, Clock::HostBeats(1.0), 10.0, &mut l, &mut r);
        approx(&l, &[0.25, 0.30]);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        assert_eq!(l, [0.0, 0.0]);
    }
}

#[cfg(test)]
mod splice_tests {
    use super::*;

    #[test]
    fn move_and_remove_audio_piece() {
        // 1 s at 1000 Hz sample rate: [0, 0.5) is 1, [0.5, 1) is 2
        let samples: Vec<f32> = (0..1000).map(|i| if i < 500 { 1.0 } else { 2.0 }).collect();
        let tr = Track { samples, sample_rate: 1000, start_s: 1.0, bpm: 120.0, wav: vec![] };
        // 2nd half-second, 1 s later
        let m = tr.spliced(1.5, 2.0, Some(1.0));
        assert!((m.start_s - 1.0).abs() < 1e-9);
        assert!((m.end_s() - 3.0).abs() < 1e-9);
        assert_eq!(m.sample_at(1.25), 1.0);
        assert_eq!(m.sample_at(1.75), 0.0, "leaves a gap where it was");
        assert_eq!(m.sample_at(2.75), 2.0);
        assert!(!m.wav.is_empty());
        // 1st half-second, 1.5 s earlier: audio starts earlier
        let m = tr.spliced(1.0, 1.5, Some(-1.5));
        assert!((m.start_s + 0.5).abs() < 1e-9);
        assert_eq!(m.sample_at(-0.25), 1.0);
        // remove
        let m = tr.spliced(1.0, 1.5, None);
        assert_eq!(m.sample_at(1.25), 0.0);
        assert_eq!(m.sample_at(1.75), 2.0);
    }
}
