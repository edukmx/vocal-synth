//! Letra para una melodía: análisis musical + LLM + validación con reintentos.

use crate::llm::{Llm, Message};
use crate::lyrics::{self, ChordSpan, Key, LyricsBrief, MelodyNote};

/// Intentos como máximo (el primero más las correcciones).
pub const MAX_ATTEMPTS: usize = 3;

pub struct Song<'a> {
    pub melody: &'a [MelodyNote],
    pub accompaniment: &'a [MelodyNote],
    pub style: &'a str,
    pub theme: &'a str,
    pub tempo_bpm: Option<f64>,
    /// Umbral de silencio (segundos) que corta una frase; debe coincidir con `frame_s()` del voicebank.
    pub phrase_gap_s: f64,
}

pub struct Written {
    pub key: Option<Key>,
    pub chords: Vec<ChordSpan>,
    /// Un token por nota de la melodía (palabra o "+").
    pub lyrics: Vec<String>,
    pub attempts: usize,
}

pub enum WriteError {
    /// Petición inválida (melodía vacía o con notas solapadas).
    BadRequest(String),
    /// El LLM no dio una letra válida tras los reintentos; lleva los últimos problemas.
    Unfit(Vec<String>),
    /// Fallo de red o del proveedor.
    Llm(anyhow::Error),
}

/// Escribe la letra. `vowels(word)` dice cuántas vocales canta la voz en esa palabra.
pub fn write(llm: &Llm, song: &Song, vowels: impl Fn(&str) -> Result<usize, String>) -> Result<Written, WriteError> {
    if song.melody.is_empty() {
        return Err(WriteError::BadRequest("la melodía no tiene notas".into()));
    }
    let mut melody = song.melody.to_vec();
    melody.sort_by(|a, b| a.start.total_cmp(&b.start));
    for w in melody.windows(2) {
        if w[1].start + 1e-3 < w[0].end() {
            return Err(WriteError::BadRequest(format!(
                "la melodía tiene notas solapadas en t={:.3}s; usa una sola voz (o pasa los acordes aparte)",
                w[1].start
            )));
        }
    }
    let chords = lyrics::chords_from_notes(song.accompaniment);
    let key = lyrics::detect_key_hinted(
        melody.iter().chain(song.accompaniment).map(|n| (n.midi, n.duration)),
        chords.first().and_then(|c| lyrics::chord_root(&c.name)),
        melody.last().map(|n| n.midi),
    );
    // Mismo umbral que el motor (frame_s del voicebank).
    let ranges = lyrics::phrases(&melody, song.phrase_gap_s);
    let brief = LyricsBrief { style: song.style, theme: song.theme, key, chords: &chords, tempo_bpm: song.tempo_bpm };

    let mut messages = vec![
        Message { role: "system", content: lyrics::SYSTEM_PROMPT.to_string() },
        Message { role: "user", content: lyrics::user_prompt(&melody, &ranges, &brief) },
    ];
    let mut last_errors = Vec::new();
    for attempt in 1..=MAX_ATTEMPTS {
        let reply = llm.chat_json(&messages).map_err(WriteError::Llm)?;
        let checked = lyrics::parse_reply(&reply)
            .map_err(|e| vec![e])
            .and_then(|phrases| lyrics::validate(&phrases, &ranges, &vowels));
        match checked {
            Ok(flat) => return Ok(Written { key, chords, lyrics: flat, attempts: attempt }),
            Err(errors) => {
                tracing::info!("letra intento {attempt}: {} problema(s): {}", errors.len(), errors.join(" | "));
                messages.push(Message { role: "assistant", content: reply });
                messages.push(Message {
                    role: "user",
                    content: format!(
                        "Fix these problems and return the complete JSON again, same format:\n- {}",
                        errors.join("\n- ")
                    ),
                });
                last_errors = errors;
            }
        }
    }
    Err(WriteError::Unfit(last_errors))
}
