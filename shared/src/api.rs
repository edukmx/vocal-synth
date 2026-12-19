//! Engine API contract (client side). See `engine/src/types.rs`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// `(time in seconds, value)` point on a continuous parameter curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CurvePoint {
    pub t: f32,
    pub v: f32,
}

/// Continuous curves drawn in the piano roll (Phase 3).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Curves {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pitch_cents: Vec<CurvePoint>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub breathiness: Vec<CurvePoint>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub energy: Vec<CurvePoint>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tension: Vec<CurvePoint>,
    /// Actual pitch of an imported vocal (fractional MIDI note numbers); see the engine.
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Expression {
    pub gender: f32,
    pub velocity: f32,
    pub expr: f32,
    pub energy: f32,
    pub breathiness: f32,
    pub voicing: f32,
    pub tension: f32,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub speaker_mix: HashMap<String, f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rvc_model: Option<String>,
    #[serde(default)]
    pub rvc_pitch_shift: f32,
    /// Final quality (more diffusion steps). `false` = fast draft for editing.
    #[serde(default)]
    pub final_quality: bool,
    /// Automatic `AP` breaths before each phrase after a pause.
    pub breaths: bool,
    /// Humanization: micro-vibrato on long notes, entry scoop, end-of-phrase energy decay.
    pub humanize: bool,
    /// Polish chain: 85 Hz HPF, 5–7 kHz smoothing, light compression, subtle room.
    pub polish: bool,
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

/// Per-note expression (optional; all 0 by default).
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
    /// Hidden by trimming its piece's edge: kept (with its syllable and expression) so the
    /// edge can be dragged back out, but not sung or exported. Never sent to the engine.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
}

impl NoteExpr {
    pub fn is_default(&self) -> bool {
        !self.hidden
            && self.breathiness.abs() < 1e-4
            && self.vibrato.abs() < 1e-4
            && self.energy.abs() < 1e-4
            && self.attenuation.abs() < 1e-4
            && self.pitch_cents.abs() < 1e-4
            && self.tension.abs() < 1e-4
    }
}

/// Note with its syllable (seconds), for POST /v1/render.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Note {
    pub start: f32,
    pub duration: f32,
    pub midi: u8,
    pub lyric: String,
    #[serde(default, skip_serializing_if = "NoteExpr::is_default")]
    pub expr: NoteExpr,
}

#[derive(Debug, Serialize)]
pub struct RenderRequest {
    pub voice: String,
    pub sample_rate: u32,
    pub tempo: f32,
    pub language: String,
    pub notes: Vec<Note>,
    pub expression: Expression,
    #[serde(skip_serializing_if = "Curves::is_empty")]
    pub curves: Curves,
}

/// Note without lyrics (seconds), for melody and chords in POST /v1/lyrics.
#[derive(Debug, Clone, Serialize)]
pub struct PlainNote {
    pub start: f32,
    pub duration: f32,
    pub midi: u8,
}

#[derive(Debug, Serialize)]
pub struct LyricsRequest {
    pub voice: String,
    pub notes: Vec<PlainNote>,
    pub chords: Vec<PlainNote>,
    pub style: String,
    pub theme: String,
    pub tempo: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChordOut {
    pub start: f64,
    pub end: f64,
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LyricsResponse {
    pub key: Option<String>,
    pub chords: Vec<ChordOut>,
    pub lyrics: Vec<String>,
    pub attempts: usize,
    pub model: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub language: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub modes: Vec<String>,
    #[serde(default)]
    pub languages: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct VoicesResponse {
    pub voices: Vec<Voice>,
}

/// MIDI notes (seconds) -> lyricless notes for /v1/lyrics.
pub fn plain(notes: &[crate::midi::MidiNote]) -> Vec<PlainNote> {
    notes.iter().map(|n| PlainNote { start: n.start as f32, duration: n.duration as f32, midi: n.midi }).collect()
}
