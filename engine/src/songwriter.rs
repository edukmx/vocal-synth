//! Lyrics for a melody: musical analysis + LLM + validation with retries.

use crate::llm::{Llm, Message};
use crate::lyrics::{self, ChordSpan, Key, LyricsBrief, MelodyNote};

/// Maximum attempts (initial call plus corrections).
pub const MAX_ATTEMPTS: usize = 3;

pub struct Song<'a> {
    pub melody: &'a [MelodyNote],
    pub accompaniment: &'a [MelodyNote],
    pub style: &'a str,
    pub theme: &'a str,
    pub tempo_bpm: Option<f64>,
    /// Silence threshold (seconds) that splits a phrase; should match the voicebank's `frame_s()`.
    pub phrase_gap_s: f64,
}

pub struct Written {
    pub key: Option<Key>,
    pub chords: Vec<ChordSpan>,
    /// One token per melody note (word or "+").
    pub lyrics: Vec<String>,
    pub attempts: usize,
}

pub enum WriteError {
    /// Invalid request (empty melody or overlapping notes).
    BadRequest(String),
    /// The LLM did not produce valid lyrics after retries; carries the latest issues.
    Unfit(Vec<String>),
    /// Network or provider failure.
    Llm(anyhow::Error),
}

/// Writes lyrics. `vowels(word)` returns how many vowels the voice sings for that word.
pub fn write(llm: &Llm, song: &Song, vowels: impl Fn(&str) -> Result<usize, String>) -> Result<Written, WriteError> {
    if song.melody.is_empty() {
        return Err(WriteError::BadRequest("melody has no notes".into()));
    }
    let mut melody = song.melody.to_vec();
    melody.sort_by(|a, b| a.start.total_cmp(&b.start));
    for w in melody.windows(2) {
        if w[1].start + 1e-3 < w[0].end() {
            return Err(WriteError::BadRequest(format!(
                "melody has overlapping notes at t={:.3}s; use a single voice (or pass chords separately)",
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
    // Same threshold as the engine (the voicebank's frame_s).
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
                tracing::info!("lyrics attempt {attempt}: {} issue(s): {}", errors.len(), errors.join(" | "));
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
