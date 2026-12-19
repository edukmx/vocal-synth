//! VocalSynth as a plugin (VST3/CLAP) and standalone app.
//!
//! Loads a MIDI file, requests lyrics from the engine (which calls the LLM), lets you edit them,
//! renders the vocal with the engine, and plays it back: with its own play button or,
//! inside a DAW, following the host transport.
//! All network calls run on background threads; the audio thread only reads the track.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use nih_plug::prelude::*;
use nih_plug_egui::EguiState;

#[macro_use]
mod i18n;
mod bridge;
mod editor;
#[cfg(target_os = "macos")]
pub mod ext_midi;
pub mod playback;
mod roll;
pub mod state;
mod theme;
mod undo;
pub mod fx;
mod window;

use bridge::Bridge;
use playback::{Clock, MidiIn, PianoSynth, Player, Shared};
use state::SongState;

/// `true` when running as a standalone app (its transport always "plays": do not follow it).
pub static STANDALONE: AtomicBool = AtomicBool::new(false);

pub struct VocalSynth {
    params: Arc<VsParams>,
    shared: Arc<Shared>,
    bridge: Arc<Bridge>,
    player: Player,
    piano: PianoSynth,
    audition_seen: u32,
    sample_rate: f32,
    left: Vec<f32>,
    right: Vec<f32>,
}

#[derive(Params)]
pub struct VsParams {
    #[persist = "editor-state"]
    editor_state: Arc<EguiState>,
    /// The MIDI, lyrics, and selections (saved with the DAW project).
    #[persist = "song"]
    pub song: Arc<Mutex<SongState>>,
    #[id = "gain"]
    pub gain: FloatParam,
}

impl Default for VsParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(1320, 820),
            song: Arc::new(Mutex::new(SongState::default())),
            gain: FloatParam::new(
                t!("Volume", "Volumen"),
                util::db_to_gain(0.0),
                FloatRange::Skewed {
                    min: util::db_to_gain(-30.0),
                    max: util::db_to_gain(12.0),
                    factor: FloatRange::gain_skew_factor(-30.0, 12.0),
                },
            )
            .with_smoother(SmoothingStyle::Logarithmic(50.0))
            .with_unit(" dB")
            .with_value_to_string(formatters::v2s_f32_gain_to_db(1))
            .with_string_to_value(formatters::s2v_f32_gain_to_db()),
        }
    }
}

impl Default for VocalSynth {
    fn default() -> Self {
        let params = Arc::new(VsParams::default());
        let bridge = Bridge::start(params.song.clone());
        Self {
            params,
            shared: Arc::new(Shared::default()),
            bridge,
            player: Player::default(),
            piano: PianoSynth::default(),
            audition_seen: 0,
            sample_rate: 48_000.0,
            left: Vec::new(),
            right: Vec::new(),
        }
    }
}

impl Plugin for VocalSynth {
    const NAME: &'static str = "VocalSynth";
    const VENDOR: &'static str = "VocalSynth";
    const URL: &'static str = "http://127.0.0.1:8080";
    // Keyboard notes: always play on piano and light up; with REC they are recorded.
    // Ableton also requires event input on every Instrument-category plugin.
    const MIDI_INPUT: MidiConfig = MidiConfig::Basic;
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout { main_input_channels: None, main_output_channels: NonZeroU32::new(2), ..AudioIOLayout::const_default() },
        AudioIOLayout { main_input_channels: None, main_output_channels: NonZeroU32::new(1), ..AudioIOLayout::const_default() },
    ];

    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        editor::create(self.params.clone(), self.shared.clone(), self.bridge.clone())
    }

    fn initialize(
        &mut self,
        _layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate;
        self.shared.sample_rate.store(buffer_config.sample_rate, Ordering::Relaxed);
        // Pre-allocated here: no allocations in `process`.
        let cap = buffer_config.max_buffer_size as usize;
        self.left = vec![0.0; cap];
        self.right = vec![0.0; cap];
        true
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let transport = context.transport();
        self.shared.host_bpm.store(transport.tempo.unwrap_or(0.0) as f32, Ordering::Relaxed);
        let clock = if STANDALONE.load(Ordering::Relaxed) || !transport.playing {
            Clock::Stopped
        } else if let Some(b) = transport.pos_beats() {
            Clock::HostBeats(b)
        } else if let Some(s) = transport.pos_seconds() {
            Clock::HostSeconds(s)
        } else {
            Clock::Stopped
        };

        let host_rolling = !matches!(clock, Clock::Stopped);
        self.shared.host_playing.store(host_rolling, Ordering::Relaxed);

        // Song second at the start of the block and song seconds per sample.
        let sr = self.sample_rate.max(1.0) as f64;
        let song_bpm = (self.shared.song_bpm.load(Ordering::Relaxed) as f64).max(1.0);
        let rolling_at: Option<(f64, f64)> = match clock {
            Clock::HostBeats(b) => {
                let host_bpm = transport.tempo.unwrap_or(song_bpm);
                Some((b * 60.0 / song_bpm, host_bpm / song_bpm / sr))
            }
            Clock::HostSeconds(sec) => Some((sec, 1.0 / sr)),
            Clock::Stopped if self.shared.previewing.load(Ordering::Relaxed) => {
                let p = self.shared.position_s.load(Ordering::Relaxed) as f64;
                p.is_finite().then_some((p, 1.0 / sr))
            }
            Clock::Stopped => None,
        };

        // Recording uses REC in the standalone app; inside a DAW, when the DAW records (its record button).
        let host_recording = transport.recording && transport.playing && !STANDALONE.load(Ordering::Relaxed);
        self.shared.host_recording.store(host_recording, Ordering::Relaxed);
        let armed = if STANDALONE.load(Ordering::Relaxed) { self.shared.rec_armed.load(Ordering::Relaxed) } else { host_recording };
        loop {
            let (on, timing, note, vel) = match context.next_event() {
                Some(NoteEvent::NoteOn { timing, note, velocity, .. }) => (velocity > 0.0, timing, note, velocity),
                Some(NoteEvent::NoteOff { timing, note, .. }) => (false, timing, note, 0.0),
                Some(_) => continue,
                None => match self.external_note() {
                    Some(ev) => ev,
                    None => break,
                },
            };
            self.shared.set_key(note, on);
            // Piano on key press: when transport is stopped or recording. Not when playing back without recording,
            // because the MIDI clip the DAW creates while recording would sound on top of the vocal.
            // Keys always light up (so incoming notes are visible).
            if on && (armed || !host_rolling) {
                self.piano.note_on(note, vel, self.sample_rate);
            } else {
                self.piano.note_off(note);
            }
            if !armed {
                continue;
            }
            if let Some((t0, per_sample)) = rolling_at {
                self.shared.midi_in.push(MidiIn {
                    on,
                    note,
                    velocity: (vel * 127.0).round().clamp(1.0, 127.0) as u8,
                    channel: 0,
                    time_s: (t0 + timing as f64 * per_sample) as f32,
                });
            }
        }

        let n = buffer.samples().min(self.left.len()).min(self.right.len());
        match rolling_at {
            Some((t0, per_sample)) if armed => {
                let t_end = (t0 + n as f64 * per_sample) as f32;
                self.shared.rec_pos_s.store(t_end, Ordering::Relaxed);
                self.shared.rec_last_s.store(t_end, Ordering::Relaxed);
            }
            _ => self.shared.rec_pos_s.store(f32::NAN, Ordering::Relaxed),
        }
        self.player.render_stereo(&self.shared, clock, self.sample_rate, &mut self.left[..n], &mut self.right[..n]);
        // Without rendered audio the player has no position: keep the playhead following the DAW anyway.
        if host_rolling && self.shared.position_s.load(Ordering::Relaxed).is_nan() {
            if let Some((t0, _)) = rolling_at {
                self.shared.position_s.store(t0 as f32, Ordering::Relaxed);
            }
        }
        if let Some(note) = self.shared.take_audition(&mut self.audition_seen) {
            self.piano.strike(note, self.sample_rate);
        }
        self.piano.render_add(self.sample_rate, &mut self.left[..n], &mut self.right[..n]);
        for (i, mut frame) in buffer.iter_samples().enumerate() {
            let gain = self.params.gain.smoothed.next();
            let (vl, vr) = if i < n { (self.left[i] * gain, self.right[i] * gain) } else { (0.0, 0.0) };
            let ch = frame.len();
            if ch == 1 {
                *frame.get_mut(0).unwrap() = (vl + vr) * 0.5;
            } else {
                for (c, s) in frame.iter_mut().enumerate() {
                    *s = if c % 2 == 0 { vl } else { vr };
                }
            }
        }
        ProcessStatus::Normal
    }
}

impl VocalSynth {
    /// In the standalone app, next note from the MIDI keyboard (CoreMIDI) for this block.
    fn external_note(&self) -> Option<(bool, u32, u8, f32)> {
        #[cfg(target_os = "macos")]
        if STANDALONE.load(Ordering::Relaxed) {
            return ext_midi::pop().map(|e| (e.on, 0, e.note, e.velocity as f32 / 127.0));
        }
        None
    }
}

impl ClapPlugin for VocalSynth {
    const CLAP_ID: &'static str = "com.vocalsynth.plugin";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("MIDI + LLM lyrics -> singing voice (DiffSinger)");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] =
        &[ClapFeature::Instrument, ClapFeature::Synthesizer, ClapFeature::Stereo, ClapFeature::Mono];
}

impl Vst3Plugin for VocalSynth {
    const VST3_CLASS_ID: [u8; 16] = *b"VocalSynthPlugV1";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Instrument, Vst3SubCategory::Synth];
}

nih_export_clap!(VocalSynth);

// Originates inside the external `vst3_com::vtable` macro expanded by `nih_export_vst3!`.
// `unknown_lints` keeps older Rust toolchains (where this lint had another name) happy.
#[allow(unknown_lints, semicolon_in_expressions_from_non_local_macros)]
mod vst3_export {
    use super::*;
    nih_export_vst3!(VocalSynth);
}
