//! API contract types (see SPECS.md, section 4).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// An installed voice (a DiffSinger voicebank).
#[derive(Debug, Clone, Serialize)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub language: String,
    #[serde(rename = "type")]
    pub kind: String,
    /// Available modes within the same voicebank for use in `expression.speaker_mix`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub modes: Vec<String>,
    /// Languages supported by the voicebank (e.g. `["en", "es"]`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
}

/// Response for GET /v1/voices
#[derive(Debug, Serialize)]
pub struct VoicesResponse {
    pub voices: Vec<Voice>,
}

/// Per-note expression (optional; all fields default to 0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoteExpr {
    /// Per-note breathiness / air (dB, -24..=24).
    pub breathiness: f32,
    /// Vibrato depth (0..=1.0).
    pub vibrato: f32,
    /// Per-note intensity / energy (dB, -24..=24).
    pub energy: f32,
    /// Per-note volume attenuation (dB, -24..=0).
    pub attenuation: f32,
    /// Pitch offset in cents (-100..=100).
    pub pitch_cents: f32,
    /// Per-note vocal tension (-10..=10).
    pub tension: f32,
}

impl NoteExpr {
    pub fn is_default(&self) -> bool {
        self.breathiness.abs() < 1e-4
            && self.vibrato.abs() < 1e-4
            && self.energy.abs() < 1e-4
            && self.attenuation.abs() < 1e-4
            && self.pitch_cents.abs() < 1e-4
            && self.tension.abs() < 1e-4
    }
}

/// A note with its syllable. Times are in seconds.
#[derive(Debug, Clone, Deserialize)]
pub struct Note {
    pub start: f32,
    pub duration: f32,
    pub midi: u8,
    pub lyric: String,
    #[serde(default)]
    pub expr: NoteExpr,
}

/// `(time in seconds, value)` point on a continuous parameter curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CurvePoint {
    pub t: f32,
    pub v: f32,
}

/// Continuous curves drawn in the piano roll (Phase 3): added frame by frame in the engine.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Curves {
    /// Pitch offset in cents (-200..=200).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pitch_cents: Vec<CurvePoint>,
    /// Breathiness / air offset in dB (-24..=24).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub breathiness: Vec<CurvePoint>,
    /// Energy / intensity offset in dB (-24..=24).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub energy: Vec<CurvePoint>,
    /// Tension offset (-10..=10).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tension: Vec<CurvePoint>,
    /// Actual pitch from an imported vocal: fractional MIDI (every ~20 ms, voiced frames only).
    /// Each note tracks it shifted to its own pitch; where there are no points, the model predicts.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pitch_abs: Vec<CurvePoint>,
}

impl Curves {
    pub fn is_empty(&self) -> bool {
        self.pitch_cents.is_empty()
            && self.breathiness.is_empty()
            && self.energy.is_empty()
            && self.tension.is_empty()
            && self.pitch_abs.is_empty()
    }
}

/// Inference-time timbre and expression controls (optional).
#[derive(Debug, Clone, Deserialize)]
pub struct Expression {
    /// Formant/gender shift in [-1.0, 1.0].
    #[serde(default)]
    pub gender: f32,
    /// Articulation speed (default 1.0; range 0.25..=4.0).
    #[serde(default = "default_one")]
    pub velocity: f32,
    /// Pitch expressiveness (default 1.0; range 0.0..=2.0).
    #[serde(default = "default_one")]
    pub expr: f32,
    /// Offset on top of the predicted energy curve (dB, -48..=48).
    #[serde(default)]
    pub energy: f32,
    /// Offset on top of the predicted breathiness/air curve (dB, -48..=48).
    #[serde(default)]
    pub breathiness: f32,
    /// Offset on top of the predicted voicing curve (dB, -48..=48).
    #[serde(default)]
    pub voicing: f32,
    /// Offset on top of the predicted tension curve (-10..=10).
    #[serde(default)]
    pub tension: f32,
    /// Linear blend of modes within the same voicebank (e.g. `{"power": 0.6, "soft": 0.4}`).
    /// Automatically normalized to sum to 1.0.
    #[serde(default)]
    pub speaker_mix: HashMap<String, f32>,
    /// Optional RVC model (ONNX timbre conversion after the vocoder).
    #[serde(default)]
    pub rvc_model: Option<String>,
    /// Pitch shift for RVC in semitones (-24..=24).
    #[serde(default)]
    pub rvc_pitch_shift: f32,
    /// Final quality: 50 acoustic diffusion steps (otherwise 20 = draft for editing).
    #[serde(default)]
    pub final_quality: bool,
    /// Automatic `AP` breaths before each phrase after a pause > 280 ms.
    #[serde(default = "default_true")]
    pub breaths: bool,
    /// Humanization (micro-vibrato, entry scoop, end-of-phrase energy taper).
    #[serde(default = "default_true")]
    pub humanize: bool,
    /// Vocal polish chain (HPF, de-harsh, light compression, subtle room).
    #[serde(default = "default_true")]
    pub polish: bool,
}

fn default_true() -> bool {
    true
}

impl Default for Expression {
    fn default() -> Self {
        Self {
            gender: 0.0,
            velocity: 1.0,
            expr: 1.0,
            energy: 0.0,
            breathiness: 0.0,
            voicing: 0.0,
            tension: 0.0,
            speaker_mix: HashMap::new(),
            rvc_model: None,
            rvc_pitch_shift: 0.0,
            final_quality: false,
            breaths: true,
            humanize: true,
            polish: true,
        }
    }
}

fn default_one() -> f32 {
    1.0
}

fn default_language() -> String {
    "en".into()
}

/// Request body for POST /v1/render
#[derive(Debug, Deserialize)]
pub struct RenderRequest {
    pub voice: String,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_tempo")]
    pub tempo: f32,
    /// Lyric language ("en" or "es").
    #[serde(default = "default_language")]
    pub language: String,
    pub notes: Vec<Note>,
    #[serde(default)]
    pub expression: Expression,
    #[serde(default)]
    pub curves: Curves,
}

fn default_sample_rate() -> u32 {
    44_100
}
fn default_tempo() -> f32 {
    120.0
}

/// Note without lyrics (seconds), for the melody and chords in POST /v1/lyrics.
#[derive(Debug, Clone, Deserialize)]
pub struct PlainNote {
    pub start: f32,
    pub duration: f32,
    pub midi: u8,
}

/// Request body for POST /v1/lyrics: the LLM writes lyrics for the melody.
#[derive(Debug, Deserialize)]
pub struct LyricsRequest {
    /// Voice that will sing the lyrics: validated against its pronunciation.
    pub voice: String,
    /// Melody (one note at a time).
    pub notes: Vec<PlainNote>,
    /// Optional accompaniment (chords); provides harmony and key context.
    #[serde(default)]
    pub chords: Vec<PlainNote>,
    /// Musical style: "techno", "melodic techno", "house"...
    pub style: String,
    /// Lyric theme or idea (optional).
    #[serde(default)]
    pub theme: String,
    #[serde(default)]
    pub tempo: Option<f32>,
}

/// A detected chord.
#[derive(Debug, Serialize)]
pub struct ChordOut {
    pub start: f64,
    pub end: f64,
    pub name: String,
}

/// Response for POST /v1/lyrics.
#[derive(Debug, Serialize)]
pub struct LyricsResponse {
    /// Detected key ("A minor"), if any.
    pub key: Option<String>,
    pub chords: Vec<ChordOut>,
    /// One token per melody note, in chronological order: word or "+".
    pub lyrics: Vec<String>,
    pub attempts: usize,
    pub model: String,
}
