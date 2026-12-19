//! El audio renderizado y cómo suena en el hilo de audio (multi-pista estéreo).
//!
//! El hilo de audio nunca bloquea ni libera memoria: coge la mezcla nueva con
//! `try_lock` cuando cambia la generación, y el hilo de la interfaz guarda las
//! mezclas viejas hasta que el audio ya no las usa (así el último `Arc` nunca
//! se suelta en el hilo de audio).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nih_plug::prelude::AtomicF32;

/// Voz renderizada, lista para sonar.
pub struct Track {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Segundo de la canción de `samples[0]` (< 0 si la primera consonante va antes del 0).
    pub start_s: f64,
    /// Tempo al que se renderizó (para seguir los pulsos del host).
    pub bpm: f64,
    pub wav: Vec<u8>,
}

impl Track {
    pub fn end_s(&self) -> f64 {
        self.start_s + self.samples.len() as f64 / self.sample_rate as f64
    }

    /// Muestra en el segundo `t` de la canción, con interpolación lineal (0 fuera).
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

/// Una pista dentro de la mezcla en paralelo, con su ganancia izquierda/derecha.
#[derive(Clone)]
pub struct MixStem {
    pub track: Arc<Track>,
    pub gain_l: f32,
    pub gain_r: f32,
}

impl MixStem {
    /// Ganancias estéreo con ley de potencia constante (`pan` en -1..=1).
    pub fn new(track: Arc<Track>, volume: f32, pan: f32) -> Self {
        let p = pan.clamp(-1.0, 1.0);
        let angle = (p + 1.0) * std::f32::consts::FRAC_PI_4;
        let v = volume.max(0.0);
        Self { track, gain_l: v * angle.cos(), gain_r: v * angle.sin() }
    }
}

/// Mezcla una lista de pistas en un WAV estéreo PCM 16-bit (para exportar duetos, acordes y coros).
pub fn mix_to_stereo_wav(stems: &[MixStem], sample_rate: u32) -> anyhow::Result<(Vec<u8>, f64)> {
    anyhow::ensure!(!stems.is_empty(), "no hay pistas audibles para exportar");
    let start_s = stems.iter().map(|s| s.track.start_s).fold(f64::INFINITY, f64::min);
    let end_s = stems.iter().map(|s| s.track.end_s()).fold(f64::NEG_INFINITY, f64::max);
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
                let s = st.track.sample_at(t);
                l += s * st.gain_l;
                r += s * st.gain_r;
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

/// Estado compartido entre la interfaz y el audio.
pub struct Shared {
    mix: Mutex<Arc<Vec<MixStem>>>,
    generation: AtomicU64,
    /// Generación que el hilo de audio ya ha cogido.
    audio_generation: AtomicU64,
    /// Orden de la interfaz al reproductor propio (CMD_*).
    pub command: AtomicU8,
    /// El reproductor propio está sonando.
    pub previewing: AtomicBool,
    /// Posición actual en segundos de canción (para el cursor de la interfaz); NaN = parado.
    pub position_s: AtomicF32,
    pub sample_rate: AtomicF32,
    /// Desde dónde arranca el reproductor propio (segundos de canción); NaN = desde el principio.
    pub seek_s: AtomicF32,
    /// Tempo del host (0 si no lo da).
    pub host_bpm: AtomicF32,
    /// El transporte del host está en marcha.
    pub host_playing: AtomicBool,
    /// Tempo de la canción (lo escribe la interfaz; el audio lo usa para pasar pulsos a segundos).
    pub song_bpm: AtomicF32,
    /// Grabación MIDI armada (botón REC).
    pub rec_armed: AtomicBool,
    /// Segundo de canción actual mientras se puede grabar (host o reproductor propio en marcha); NaN si no.
    pub rec_pos_s: AtomicF32,
    /// Último segundo de canción visto en marcha (para cerrar notas si se para con teclas pulsadas).
    pub rec_last_s: AtomicF32,
    /// Notas del teclado del hilo de audio a la interfaz.
    pub midi_in: MidiRing,
    /// Nota a escuchar en piano (clic o arrastre en el piano roll): contador << 8 | nota.
    audition: AtomicU32,
    /// Teclas MIDI pulsadas ahora mismo (bits 0..127), para iluminarlas en el piano roll.
    held: [AtomicU64; 2],
    /// Mezclas que la interfaz ya sustituyó pero el audio quizá aún usa.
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
    /// Desde el audio: marca una tecla como pulsada o suelta.
    pub fn set_key(&self, note: u8, on: bool) {
        let n = (note & 127) as usize;
        let bit = 1u64 << (n % 64);
        if on {
            self.held[n / 64].fetch_or(bit, Ordering::Relaxed);
        } else {
            self.held[n / 64].fetch_and(!bit, Ordering::Relaxed);
        }
    }

    /// Teclas pulsadas (bit n = nota MIDI n).
    pub fn held_keys(&self) -> u128 {
        self.held[0].load(Ordering::Relaxed) as u128 | (self.held[1].load(Ordering::Relaxed) as u128) << 64
    }

    /// Desde la interfaz: que suene `note` en piano (corta la anterior).
    pub fn audition(&self, note: u8) {
        let prev = self.audition.load(Ordering::Relaxed);
        self.audition.store(((prev >> 8).wrapping_add(1) << 8) | note as u32, Ordering::Release);
    }

    /// Desde el audio: la nota pedida desde la última vez, si la hay.
    pub fn take_audition(&self, seen: &mut u32) -> Option<u8> {
        let v = self.audition.load(Ordering::Acquire);
        if v == *seen {
            return None;
        }
        *seen = v;
        Some((v & 0xff) as u8)
    }

    /// Desde la interfaz: publica una mezcla nueva de pistas en paralelo.
    pub fn publish_mix(&self, stems: Vec<MixStem>) {
        let mut guard = self.mix.lock().unwrap();
        let old = std::mem::replace(&mut *guard, Arc::new(stems));
        self.retired.lock().unwrap().push(old);
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Atajo para una sola pista mono centrada.
    #[cfg(test)]
    pub fn publish(&self, track: Arc<Track>) {
        self.publish_mix(vec![MixStem { track, gain_l: 1.0, gain_r: 1.0 }]);
    }

    /// Desde la interfaz, de vez en cuando: suelta las mezclas que el audio ya no usa.
    pub fn collect_garbage(&self) {
        if self.audio_generation.load(Ordering::Acquire) == self.generation.load(Ordering::Acquire) {
            self.retired.lock().unwrap().clear();
        }
    }
}

/// La parte del reproductor que vive en el hilo de audio.
pub struct Player {
    mix: Arc<Vec<MixStem>>,
    seen_generation: u64,
    /// Posición del reproductor propio, en segundos de canción.
    preview_s: f64,
}

impl Default for Player {
    fn default() -> Self {
        Self { mix: Arc::new(Vec::new()), seen_generation: 0, preview_s: 0.0 }
    }
}

/// Nota del teclado con su segundo de canción.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MidiIn {
    pub on: bool,
    pub note: u8,
    pub velocity: u8,
    pub time_s: f32,
}

impl MidiIn {
    fn pack(self) -> u64 {
        self.time_s.to_bits() as u64 | (self.note as u64) << 32 | (self.velocity as u64) << 40 | (self.on as u64) << 48
    }
    fn unpack(v: u64) -> Self {
        Self {
            time_s: f32::from_bits(v as u32),
            note: (v >> 32) as u8,
            velocity: (v >> 40) as u8,
            on: (v >> 48) & 1 == 1,
        }
    }
}

const RING: usize = 4096;

/// Cola sin bloqueos de un productor (audio) y un consumidor (interfaz).
/// Si se llena (interfaz cerrada mucho rato) se descartan las notas nuevas.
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
    /// Solo desde el hilo de audio.
    pub fn push(&self, ev: MidiIn) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        if head.wrapping_sub(self.tail.load(Ordering::Acquire)) >= RING {
            return false;
        }
        self.slots[head % RING].store(ev.pack(), Ordering::Relaxed);
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Solo desde la interfaz.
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

/// Piano sencillo: suena al tocar el teclado MIDI y al hacer clic o mover notas en el
/// piano roll. Parciales armónicos que se apagan antes cuanto más agudos (golpe brillante
/// que se vuelve redondo); soltar la tecla lo apaga en ~0,1 s.
pub struct PianoSynth {
    // nota, fase, edad en muestras, ganancia, apagando, velocidad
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

    /// Tecla pulsada (`velocity` 0..1).
    pub fn note_on(&mut self, note: u8, velocity: f32, sample_rate: f32) {
        let max_age = (PIANO_MAX_S * sample_rate) as u32;
        // la misma tecla otra vez: la anterior se apaga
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

    /// Nota del piano roll: una a la vez (al arrastrar no se amontonan).
    pub fn strike(&mut self, note: u8, sample_rate: f32) {
        for v in self.voices.iter_mut() {
            v.4 = true;
        }
        self.note_on(note, 0.8, sample_rate);
        // suena entera aunque nadie "suelte la tecla"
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
            // decaimiento: más corto en notas agudas, como un piano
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

/// De dónde sale el tiempo en este bloque.
pub enum Clock {
    /// Nada suena.
    Stopped,
    /// Pulsos del host (se convierten con el tempo del render).
    HostBeats(f64),
    /// Segundos del host.
    HostSeconds(f64),
}

impl Player {
    /// Coge la mezcla nueva si la hay (sin bloquear).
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

    /// Llena `out_l` y `out_r` sumando todas las pistas activas en paralelo.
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
        // Sin audio solo corre el reproductor propio (para grabar con REC); el host no.
        if self.mix.is_empty() && !shared.previewing.load(Ordering::Acquire) {
            out_l[..n].fill(0.0);
            out_r[..n].fill(0.0);
            shared.position_s.store(f32::NAN, Ordering::Relaxed);
            return;
        }
        let max_end = self.mix.iter().map(|s| s.track.end_s()).fold(0.0_f64, f64::max);
        let ref_bpm = self.mix.first().map(|m| m.track.bpm).unwrap_or(shared.song_bpm.load(Ordering::Relaxed) as f64).max(1.0);
        let dt = 1.0 / sample_rate as f64;
        // El transporte del DAW manda: si arranca, se para el reproductor propio.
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
                        let s = st.track.sample_at(t);
                        l += s * st.gain_l;
                        r += s * st.gain_r;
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
    fn piano_suena_y_se_apaga() {
        let shared = Shared::default();
        let mut seen = 0;
        assert_eq!(shared.take_audition(&mut seen), None);
        shared.audition(60);
        assert_eq!(shared.take_audition(&mut seen), Some(60));
        assert_eq!(shared.take_audition(&mut seen), None);
        shared.audition(60); // la misma nota otra vez también suena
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
    fn soltar_la_tecla_apaga_el_piano_y_se_ve_pulsada() {
        let shared = Shared::default();
        shared.set_key(60, true);
        shared.set_key(100, true);
        assert_eq!(shared.held_keys(), (1u128 << 60) | (1u128 << 100));
        shared.set_key(60, false);
        assert_eq!(shared.held_keys(), 1u128 << 100);

        let mut p = PianoSynth::default();
        p.note_on(48, 1.0, 48_000.0);
        p.note_on(52, 1.0, 48_000.0); // acorde: suenan las dos
        let (mut l, mut r) = (vec![0.0; 480], vec![0.0; 480]);
        p.render_add(48_000.0, &mut l, &mut r);
        p.note_off(48);
        p.note_off(52);
        let (mut l, mut r) = (vec![0.0; 24_000], vec![0.0; 24_000]);
        p.render_add(48_000.0, &mut l, &mut r);
        assert!(l[23_000..].iter().all(|x| x.abs() < 1e-3), "sigue sonando tras soltar");
    }

    #[test]
    fn con_rec_el_play_propio_corre_sin_audio() {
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
    fn cola_midi_en_orden_y_se_llena() {
        let q = MidiRing::default();
        let ev = |n| MidiIn { on: true, note: n, velocity: 100, time_s: n as f32 * 0.5 };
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
    fn el_daw_para_el_reproductor_propio() {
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
    fn interpola_y_respeta_el_inicio() {
        let t = track(-0.5, 0.05);
        assert_eq!(t.sample_at(-1.0), 0.0);
        assert_eq!(t.sample_at(-0.5), 0.0);
        assert!((t.sample_at(0.0) - 0.25).abs() < 1e-5);
        assert!((t.sample_at(0.05) - 0.275).abs() < 1e-5);
        assert_eq!(t.sample_at(10.0), 0.0);
    }

    #[test]
    fn mezcla_dos_voces_en_paralelo_estereo() {
        let shared = Shared::default();
        // Voz 1 totalmente a la izquierda, Voz 2 totalmente a la derecha.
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
    fn reproductor_propio_empieza_antes_del_cero() {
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
    fn sigue_los_pulsos_del_host() {
        let shared = Shared::default();
        shared.publish(track(0.0, 0.05));
        let mut p = Player::default();
        let (mut l, mut r) = ([0.0; 2], [0.0; 2]);
        // Pulso 1 a 120 BPM = 0,5 s = muestra 5 (0.25).
        p.render_stereo(&shared, Clock::HostBeats(1.0), 10.0, &mut l, &mut r);
        approx(&l, &[0.25, 0.30]);
        p.render_stereo(&shared, Clock::Stopped, 10.0, &mut l, &mut r);
        assert_eq!(l, [0.0, 0.0]);
    }
}
