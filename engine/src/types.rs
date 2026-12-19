//! Tipos del contrato de API (ver SPECS.md, sección 4).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Una voz instalada (un voicebank DiffSinger).
#[derive(Debug, Clone, Serialize)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub language: String,
    #[serde(rename = "type")]
    pub kind: String,
    /// Modos disponibles en el mismo banco para usar en `expression.speaker_mix`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub modes: Vec<String>,
    /// Idiomas que canta el banco (p. ej. `["en", "es"]`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
}

/// Respuesta de GET /v1/voices
#[derive(Debug, Serialize)]
pub struct VoicesResponse {
    pub voices: Vec<Voice>,
}

/// Expresión por nota (opcional; todo a 0 por defecto).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoteExpr {
    /// Aire / respiración por nota (dB, -24..=24).
    pub breathiness: f32,
    /// Profundidad de vibrato (0..=1.0).
    pub vibrato: f32,
    /// Intensidad / energía por nota (dB, -24..=24).
    pub energy: f32,
    /// Atenuación de volumen por nota (dB, -24..=0).
    pub attenuation: f32,
    /// Desplazamiento de afinación en cents (-100..=100).
    pub pitch_cents: f32,
    /// Tensión vocal por nota (-10..=10).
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

/// Una nota con su sílaba. Tiempos en segundos.
#[derive(Debug, Clone, Deserialize)]
pub struct Note {
    pub start: f32,
    pub duration: f32,
    pub midi: u8,
    pub lyric: String,
    #[serde(default)]
    pub expr: NoteExpr,
}

/// Punto `(tiempo en segundos, valor)` de una curva continua de parámetro.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CurvePoint {
    pub t: f32,
    pub v: f32,
}

/// Curvas continuas dibujadas en el piano roll (Fase 3): se suman frame a frame en el motor.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Curves {
    /// Desplazamiento de pitch en cents (-200..=200).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pitch_cents: Vec<CurvePoint>,
    /// Offset de aire / respiración en dB (-24..=24).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub breathiness: Vec<CurvePoint>,
    /// Offset de energía / intensidad en dB (-24..=24).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub energy: Vec<CurvePoint>,
    /// Offset de tensión (-10..=10).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tension: Vec<CurvePoint>,
}

impl Curves {
    pub fn is_empty(&self) -> bool {
        self.pitch_cents.is_empty()
            && self.breathiness.is_empty()
            && self.energy.is_empty()
            && self.tension.is_empty()
    }
}

/// Controles de timbre y expresión en tiempo de inferencia (opcionales).
#[derive(Debug, Clone, Deserialize)]
pub struct Expression {
    /// Desplazamiento de formantes/género en [-1.0, 1.0].
    #[serde(default)]
    pub gender: f32,
    /// Velocidad de articulación (por defecto 1.0; rango 0.25..=4.0).
    #[serde(default = "default_one")]
    pub velocity: f32,
    /// Expresividad de pitch (por defecto 1.0; rango 0.0..=2.0).
    #[serde(default = "default_one")]
    pub expr: f32,
    /// Offset sobre la curva de energía predicha (dB, -48..=48).
    #[serde(default)]
    pub energy: f32,
    /// Offset sobre la curva de respiración/aire predicha (dB, -48..=48).
    #[serde(default)]
    pub breathiness: f32,
    /// Offset sobre la curva de sonoridad predicha (dB, -48..=48).
    #[serde(default)]
    pub voicing: f32,
    /// Offset sobre la curva de tensión predicha (-10..=10).
    #[serde(default)]
    pub tension: f32,
    /// Mezcla lineal de modos del mismo banco (p. ej. `{"power": 0.6, "soft": 0.4}`).
    /// Se normaliza automáticamente para sumar 1.0.
    #[serde(default)]
    pub speaker_mix: HashMap<String, f32>,
    /// Modelo RVC opcional (conversión de timbre ONNX tras el vocoder).
    #[serde(default)]
    pub rvc_model: Option<String>,
    /// Desplazamiento de tono para RVC en semitonos (-24..=24).
    #[serde(default)]
    pub rvc_pitch_shift: f32,
    /// Calidad final: 50 pasos de difusión acústica (si no, 20 = borrador para editar).
    #[serde(default)]
    pub final_quality: bool,
    /// Respiraciones `AP` automáticas antes de cada frase tras una pausa > 280 ms.
    #[serde(default = "default_true")]
    pub breaths: bool,
    /// Humanización (micro-vibrato, scoop de entrada, caída de energía al final de frase).
    #[serde(default = "default_true")]
    pub humanize: bool,
    /// Cadena de pulido de la voz (HPF, de-harsh, compresión ligera, sala mínima).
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

/// Cuerpo de POST /v1/render
#[derive(Debug, Deserialize)]
pub struct RenderRequest {
    pub voice: String,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_tempo")]
    pub tempo: f32,
    /// Idioma de la letra ("en" o "es").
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

/// Nota sin letra (segundos), para la melodía y los acordes de POST /v1/lyrics.
#[derive(Debug, Clone, Deserialize)]
pub struct PlainNote {
    pub start: f32,
    pub duration: f32,
    pub midi: u8,
}

/// Cuerpo de POST /v1/lyrics: el LLM escribe una letra para la melodía.
#[derive(Debug, Deserialize)]
pub struct LyricsRequest {
    /// Voz que la cantará: la letra se valida con su pronunciación.
    pub voice: String,
    /// Melodía (una nota a la vez).
    pub notes: Vec<PlainNote>,
    /// Acompañamiento opcional (acordes); da contexto de armonía y tonalidad.
    #[serde(default)]
    pub chords: Vec<PlainNote>,
    /// Estilo musical: "techno", "melodic techno", "house"...
    pub style: String,
    /// Tema o idea de la letra (opcional).
    #[serde(default)]
    pub theme: String,
    #[serde(default)]
    pub tempo: Option<f32>,
}

/// Un acorde detectado.
#[derive(Debug, Serialize)]
pub struct ChordOut {
    pub start: f64,
    pub end: f64,
    pub name: String,
}

/// Respuesta de POST /v1/lyrics.
#[derive(Debug, Serialize)]
pub struct LyricsResponse {
    /// Tonalidad detectada ("A minor"), si la hay.
    pub key: Option<String>,
    pub chords: Vec<ChordOut>,
    /// Un token por nota de la melodía, en orden de tiempo: palabra o "+".
    pub lyrics: Vec<String>,
    pub attempts: usize,
    pub model: String,
}
