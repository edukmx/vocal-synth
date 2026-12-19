//! Synthesis engine: selects the voice and returns audio aligned to song time.
//!
//! Voices:
//! - `placeholder_tone`: a sine wave per note (always available, for testing the API).
//! - One voice per loaded DiffSinger voicebank (feature `onnx`), in English with
//!   CMUdict. Loaded from `VOCALSYNTH_VOICEBANKS` (a folder with one voicebank per
//!   subfolder) and/or `VOCALSYNTH_VOICEBANK` (a single voicebank), with `VOCALSYNTH_CMUDICT`.
//!   The voice id is its folder name in lowercase (`Chiaki` -> `chiaki`).

use crate::types::{Curves, Expression, Note, Voice};

/// Safety limit per request to prevent memory exhaustion (5 minutes).
const MAX_RENDER_SECONDS: f64 = 300.0;
const MIN_SAMPLE_RATE: u32 = 8_000;
const MAX_SAMPLE_RATE: u32 = 192_000;
const DEFAULT_FRAME_S: f64 = 512.0 / 44_100.0;

/// Rendered audio. Sample 0 corresponds to song time `start_s`
/// (0 unless the first consonant starts before t=0).
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub start_s: f64,
}

#[derive(Debug)]
pub enum RenderError {
    /// Request error (unknown voice, unpronounceable word...).
    BadRequest(String),
    /// Internal engine or model failure.
    Internal(anyhow::Error),
}

pub struct Engine {
    voices: Vec<Voice>,
    #[cfg(feature = "onnx")]
    /// Voice -> (shared voicebank, speaker mode). Modes in a voicebank share models and metadata.
    banks: std::collections::HashMap<String, (std::sync::Arc<ds::DsVoice>, usize)>,
    #[cfg(feature = "onnx")]
    rvc: crate::rvc::RvcBank,
}

impl Engine {
    pub fn new() -> anyhow::Result<Self> {
        #[cfg_attr(not(feature = "onnx"), allow(unused_mut))]
        let mut voices = vec![Voice {
            id: "placeholder_tone".to_string(),
            name: "Test tone".to_string(),
            language: "es".to_string(),
            kind: "placeholder".to_string(),
            modes: Vec::new(),
            languages: vec!["es".into(), "en".into()],
        }];
        #[cfg(feature = "onnx")]
        let mut banks = std::collections::HashMap::new();
        #[cfg(feature = "onnx")]
        for (modes, bank) in ds::load_from_env()? {
            let bank = std::sync::Arc::new(bank);
            for (voice, speaker) in modes {
                banks.insert(voice.id.clone(), (bank.clone(), speaker));
                voices.push(voice);
            }
        }
        #[cfg(feature = "onnx")]
        let rvc = match crate::diffsinger::shared_env() {
            Ok(env) => crate::rvc::RvcBank::load_from_env(&env).unwrap_or_else(|e| {
                tracing::warn!("RVC disabled: {e:#}");
                crate::rvc::RvcBank::empty()
            }),
            Err(_) => crate::rvc::RvcBank::empty(),
        };
        Ok(Self {
            voices,
            #[cfg(feature = "onnx")]
            banks,
            #[cfg(feature = "onnx")]
            rvc,
        })
    }

    pub fn rvc_models(&self) -> Vec<String> {
        #[cfg(feature = "onnx")]
        {
            self.rvc.model_names()
        }
        #[cfg(not(feature = "onnx"))]
        {
            Vec::new()
        }
    }

    pub fn voices(&self) -> &[Voice] {
        &self.voices
    }

    pub fn has_voice(&self, id: &str) -> bool {
        self.voices.iter().any(|v| v.id == id)
    }

    /// Duration of one frame (in seconds) for the voice; matches the engine's silence threshold.
    pub fn frame_s(&self, voice: &str) -> f64 {
        #[cfg(feature = "onnx")]
        if let Some((bank, _)) = self.banks.get(voice) {
            return bank.frame_s();
        }
        let _ = voice;
        DEFAULT_FRAME_S
    }

    /// How many vowels the voice sings for a word (same lookup as render:
    /// voicebank dictionary first, then CMUdict). Returns an error if unpronounceable.
    /// Does not lock ONNX sessions: safe to run concurrently with a render.
    pub fn word_vowels(&self, voice: &str, word: &str) -> Result<usize, String> {
        #[cfg(feature = "onnx")]
        if let Some((bank, _)) = self.banks.get(voice) {
            return bank.word_vowels(word);
        }
        let _ = word;
        Err(format!("voice {voice:?} does not support English lyrics"))
    }

    /// Renders the notes with the requested voice. Blocking: call off the async runtime.
    pub fn render(
        &self,
        voice: &str,
        notes: &[Note],
        sample_rate: u32,
        language: &str,
        expression: &Expression,
        curves: &Curves,
    ) -> Result<Audio, RenderError> {
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
            return Err(RenderError::BadRequest(format!(
                "sample_rate out of range ({MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE}): {sample_rate}"
            )));
        }
        if !matches!(language, "en" | "es") {
            return Err(RenderError::BadRequest(format!("unsupported language: {language:?} (use \"en\" or \"es\")")));
        }
        validate_expression(expression)?;
        validate_curves(curves)?;
        if notes.is_empty() {
            return Err(RenderError::BadRequest("no notes provided".into()));
        }
        let mut max_end = 0.0_f64;
        for n in notes {
            if !n.start.is_finite() || !n.duration.is_finite() {
                return Err(RenderError::BadRequest("some notes have non-finite start time or duration".into()));
            }
            if n.start < 0.0 {
                return Err(RenderError::BadRequest(format!("note with negative start time: t={}", n.start)));
            }
            if n.duration <= 0.0 {
                return Err(RenderError::BadRequest(format!("note with duration {} at t={}", n.duration, n.start)));
            }
            if n.midi > 127 {
                return Err(RenderError::BadRequest(format!("MIDI note out of range (0..=127): {}", n.midi)));
            }
            validate_note_expr(&n.expr)?;
            max_end = max_end.max(n.start as f64 + n.duration as f64);
        }
        if max_end > MAX_RENDER_SECONDS {
            return Err(RenderError::BadRequest(format!(
                "song duration is {max_end:.1}s, maximum allowed is {MAX_RENDER_SECONDS:.0}s"
            )));
        }
        if voice == "placeholder_tone" {
            return Ok(Audio { samples: render_placeholder(notes, sample_rate), sample_rate, start_s: 0.0 });
        }
        #[cfg(feature = "onnx")]
        if let Some((bank, speaker)) = self.banks.get(voice) {
            if let Some(rvc_id) = &expression.rvc_model {
                if !self.rvc.has_model(rvc_id) {
                    return Err(RenderError::BadRequest(format!("unknown RVC model: {rvc_id:?}")));
                }
            }
            // One render at a time per voicebank (ONNX sessions do not support concurrent calls).
            return bank.render(notes, *speaker, language, expression, curves, &self.rvc);
        }
        Err(RenderError::BadRequest(format!("unknown voice: {voice}")))
    }
}

fn validate_curves(c: &Curves) -> Result<(), RenderError> {
    const MAX_PTS: usize = 20_000;
    let check = |name: &str, pts: &[crate::types::CurvePoint], lo: f32, hi: f32| -> Result<(), RenderError> {
        if pts.len() > MAX_PTS {
            return Err(RenderError::BadRequest(format!("curves.{name} exceeds the maximum of {MAX_PTS} points")));
        }
        for p in pts {
            if !p.t.is_finite() || !p.v.is_finite() || !(lo..=hi).contains(&p.v) {
                return Err(RenderError::BadRequest(format!("invalid point in curves.{name}: ({}, {})", p.t, p.v)));
            }
        }
        Ok(())
    };
    check("pitch_cents", &c.pitch_cents, -200.0, 200.0)?;
    check("breathiness", &c.breathiness, -24.0, 24.0)?;
    check("energy", &c.energy, -24.0, 24.0)?;
    check("tension", &c.tension, -10.0, 10.0)?;
    Ok(())
}

fn validate_expression(e: &Expression) -> Result<(), RenderError> {
    let check = |name: &str, v: f32, lo: f32, hi: f32| -> Result<(), RenderError> {
        if !v.is_finite() || !(lo..=hi).contains(&v) {
            return Err(RenderError::BadRequest(format!("expression.{name} out of range ({lo}..={hi}): {v}")));
        }
        Ok(())
    };
    check("gender", e.gender, -1.0, 1.0)?;
    check("velocity", e.velocity, 0.25, 4.0)?;
    check("expr", e.expr, 0.0, 2.0)?;
    check("energy", e.energy, -48.0, 48.0)?;
    check("breathiness", e.breathiness, -48.0, 48.0)?;
    check("voicing", e.voicing, -48.0, 48.0)?;
    check("tension", e.tension, -10.0, 10.0)?;
    if !e.speaker_mix.is_empty() {
        let mut sum = 0.0f32;
        for (mode, &w) in &e.speaker_mix {
            if !w.is_finite() || w < 0.0 {
                return Err(RenderError::BadRequest(format!("invalid weight for mode {mode:?}: {w}")));
            }
            sum += w;
        }
        if sum <= 0.0 {
            return Err(RenderError::BadRequest("expression.speaker_mix must sum to > 0".into()));
        }
    }
    Ok(())
}

fn validate_note_expr(e: &crate::types::NoteExpr) -> Result<(), RenderError> {
    let check = |name: &str, v: f32, lo: f32, hi: f32| -> Result<(), RenderError> {
        if !v.is_finite() || !(lo..=hi).contains(&v) {
            return Err(RenderError::BadRequest(format!("note.expr.{name} out of range ({lo}..={hi}): {v}")));
        }
        Ok(())
    };
    check("breathiness", e.breathiness, -24.0, 24.0)?;
    check("vibrato", e.vibrato, 0.0, 1.0)?;
    check("energy", e.energy, -24.0, 24.0)?;
    check("attenuation", e.attenuation, -24.0, 0.0)?;
    check("pitch_cents", e.pitch_cents, -100.0, 100.0)?;
    check("tension", e.tension, -10.0, 10.0)?;
    Ok(())
}

#[cfg(feature = "onnx")]
mod ds {
    use std::collections::{HashMap, HashSet};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use super::{Audio, RenderError};
    use crate::diffsinger::{SynthNote, SynthParams, VoiceMeta, Voicebank};
    use crate::en_g2p::CmuDict;
    use crate::types::{Curves, Expression, Note, Voice};

    pub type LoadedBank = (Vec<(Voice, usize)>, DsVoice);

    pub struct DsVoice {
        /// ONNX sessions: locked only during `render`.
        vb: Mutex<Voicebank>,
        /// Immutable voicebank metadata: accessible without blocking an in-flight render.
        meta: VoiceMeta,
        dict: Arc<CmuDict>,
        /// Voicebank's own pronunciations (`dsdur/dsdict-en.yaml`), which take precedence
        /// over CMUdict, matching OpenUtau's "DIFFS EN" phonemizer.
        bank_words: HashMap<String, Vec<String>>,
    }

    /// Entries `- {grapheme: x, phonemes: [a, b]}` from the `entries:` section of the first
    /// available dictionary (`dsdict-en.yaml`, falling back to `dsdict.yaml`) in `dsdur/`.
    /// Only entries whose phonemes are all supported by the voicebank are kept.
    fn load_bank_words(root: &Path, vb: &Voicebank) -> HashMap<String, Vec<String>> {
        let mut out = HashMap::new();
        let Some(text) = ["dsdict-en.yaml", "dsdict.yaml"]
            .iter()
            .find_map(|n| std::fs::read_to_string(root.join("dsdur").join(n)).ok())
        else {
            return out;
        };
        let mut in_entries = false;
        for line in text.lines() {
            let line = line.trim_start_matches('\u{feff}');
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue; // comments (`#English`) and blank lines do not close the section
            }
            if !line.starts_with(' ') && !line.starts_with('-') {
                in_entries = line.trim_end() == "entries:";
                continue;
            }
            if !in_entries {
                continue;
            }
            let Some(body) = line.trim().strip_prefix("- {grapheme:").and_then(|b| b.strip_suffix('}')) else {
                continue;
            };
            let Some((grapheme, rest)) = body.split_once(", phonemes:") else { continue };
            let grapheme = grapheme.trim().trim_matches(|c| c == '"' || c == '\'');
            let Some(list) = rest.trim().strip_prefix('[').and_then(|r| r.strip_suffix(']')) else { continue };
            let phonemes: Vec<String> = list.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect();
            if grapheme.is_empty() || phonemes.is_empty() || !phonemes.iter().all(|p| vb.resolve_symbol(p).is_some()) {
                continue;
            }
            out.entry(grapheme.to_string()).or_insert(phonemes);
        }
        out
    }

    /// Loads voicebanks from environment variables. A voicebank that fails to load or
    /// lacks English phonemes is skipped with a warning; the rest continue loading.
    /// Per voicebank: its voices (one per speaker mode, with mode index) and the bank itself.
    pub fn load_from_env() -> anyhow::Result<Vec<LoadedBank>> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Ok(root) = std::env::var("VOCALSYNTH_VOICEBANKS") {
            let mut subdirs: Vec<PathBuf> = std::fs::read_dir(&root)
                .map_err(|e| anyhow::anyhow!("read VOCALSYNTH_VOICEBANKS={root}: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.join("dsconfig.yaml").is_file())
                .collect();
            subdirs.sort();
            dirs.extend(subdirs);
        }
        if let Ok(one) = std::env::var("VOCALSYNTH_VOICEBANK") {
            dirs.push(PathBuf::from(one));
        }
        if dirs.is_empty() {
            tracing::info!("no VOCALSYNTH_VOICEBANKS/VOCALSYNTH_VOICEBANK set: test tone voice only");
            return Ok(Vec::new());
        }
        let Ok(dict_path) = std::env::var("VOCALSYNTH_CMUDICT") else {
            tracing::warn!("voicebanks configured but VOCALSYNTH_CMUDICT is missing: none loaded");
            return Ok(Vec::new());
        };
        let dict = Arc::new(CmuDict::load(Path::new(&dict_path))?);

        let mut seen_dirs = HashSet::new();
        let mut ids = HashSet::new();
        let mut out = Vec::new();
        for dir in dirs {
            let canonical = dir.canonicalize().unwrap_or_else(|_| dir.clone());
            if !seen_dirs.insert(canonical) {
                continue; // same voicebank referenced by both env vars
            }
            let vb = match Voicebank::load(&dir) {
                Ok(vb) => vb,
                Err(e) => {
                    tracing::warn!("voicebank {} skipped: failed to load: {e:#}", dir.display());
                    continue;
                }
            };
            if !vb.supports_english() {
                tracing::warn!("voicebank {} skipped: missing English phonemes", dir.display());
                continue;
            }
            let base = unique_id(&voice_id(&dir), &mut ids);
            let bank_words = load_bank_words(&dir, &vb);
            // The first mode is the primary voice (`nishiren`); the rest are `nishiren_soft`...
            // If the voicebank is single-speaker without embeds, register a single voice at index 0.
            let mut modes = Vec::new();
            let names = vb.speaker_names();
            let meta = vb.meta();
            let mut langs = vec!["en".to_string()];
            if meta.supports_spanish() {
                langs.push("es".to_string());
            }
            let shared_modes = if names.len() > 1 { names.clone() } else { Vec::new() };
            if names.is_empty() {
                modes.push((
                    Voice {
                        id: base.clone(),
                        name: vb.name.clone(),
                        language: "en".into(),
                        kind: "diffsinger".into(),
                        modes: Vec::new(),
                        languages: langs.clone(),
                    },
                    0,
                ));
            } else {
                for (k, mode) in names.iter().enumerate() {
                    let (id, name) = if k == 0 {
                        (base.clone(), vb.name.clone())
                    } else {
                        (unique_id(&format!("{base}_{}", slug(mode)), &mut ids), format!("{} ({mode})", vb.name))
                    };
                    modes.push((
                        Voice {
                            id,
                            name,
                            language: "en".into(),
                            kind: "diffsinger".into(),
                            modes: shared_modes.clone(),
                            languages: langs.clone(),
                        },
                        k,
                    ));
                }
            }
            tracing::info!(
                "voice loaded: {} = {} ({}; languages: {}; modes: {}; bank dict: {} entries)",
                modes.iter().map(|(v, _)| v.id.as_str()).collect::<Vec<_>>().join(", "),
                vb.name,
                dir.display(),
                langs.join(","),
                if names.is_empty() { "single".to_string() } else { names.join(", ") },
                bank_words.len()
            );
            out.push((modes, DsVoice { vb: Mutex::new(vb), meta, dict: dict.clone(), bank_words }));
        }
        tracing::info!("{} voicebank(s) loaded; CMUdict: {} words", out.len(), dict.len());
        Ok(out)
    }

    /// Folder name -> id: lowercase, replacing non-alphanumeric characters with `_`.
    pub fn voice_id(dir: &Path) -> String {
        let id = slug(dir.file_name().and_then(|n| n.to_str()).unwrap_or("voice"));
        if id.is_empty() || id == "placeholder_tone" { format!("vb_{id}") } else { id }
    }

    /// Lowercase, replacing non-alphanumeric characters with `_` (trimming leading/trailing `_`).
    pub fn slug(name: &str) -> String {
        let id: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .collect();
        id.trim_matches('_').to_string()
    }

    fn unique_id(base: &str, taken: &mut HashSet<String>) -> String {
        let mut id = base.to_string();
        let mut n = 2;
        while !taken.insert(id.clone()) {
            id = format!("{base}_{n}");
            n += 1;
        }
        id
    }

    impl DsVoice {
        pub fn frame_s(&self) -> f64 {
            self.meta.frame_s()
        }

        /// Phonemes for a lyric using the voicebank's symbols (excluding "+"), in English or Spanish.
        fn lyric_phonemes(&self, lyric: &str, language: &str) -> Result<Vec<String>, String> {
            if matches!(lyric, "AP" | "br") {
                return self
                    .meta
                    .resolve_symbol("AP")
                    .map(|s| vec![s])
                    .ok_or_else(|| "voice does not have the AP phoneme".to_string());
            }
            if language == "es" {
                if !self.meta.supports_spanish() {
                    return Err("this voice does not have Spanish phonemes (es/*)".into());
                }
                let cands = crate::phonemizer::g2p_diffsinger_es(lyric);
                if cands.is_empty() {
                    return Err(format!("empty Spanish lyric: {lyric:?}"));
                }
                return cands
                    .into_iter()
                    .map(|c| {
                        self.meta
                            .resolve_any(c)
                            .ok_or_else(|| format!("voice does not have a Spanish phoneme for {c:?} (lyric {lyric:?})"))
                    })
                    .collect();
            }
            let generic = match self.bank_word(lyric) {
                Some(p) => p.clone(),
                None => self.dict.phonemes(lyric).map_err(|e| e.to_string())?,
            };
            generic
                .iter()
                .map(|p| self.meta.resolve_symbol(p).ok_or_else(|| format!("voice does not have phoneme {p:?} (lyric {lyric:?})")))
                .collect()
        }

        pub fn word_vowels(&self, word: &str) -> Result<usize, String> {
            Ok(self.lyric_phonemes(word, "en")?.iter().filter(|p| self.meta.is_vowel(p)).count())
        }

        /// Like OpenUtau: exact lyric first, then lowercase (and stripped of punctuation).
        fn bank_word(&self, lyric: &str) -> Option<&Vec<String>> {
            self.bank_words
                .get(lyric)
                .or_else(|| self.bank_words.get(&lyric.to_lowercase()))
                .or_else(|| self.bank_words.get(&crate::en_g2p::normalize(lyric)))
        }

        fn resolve_speaker_mix(&self, mix: &HashMap<String, f32>) -> Result<Vec<(usize, f32)>, RenderError> {
            if mix.is_empty() {
                return Ok(Vec::new());
            }
            let names = self.meta.speaker_names();
            if names.is_empty() {
                return Err(RenderError::BadRequest("this voice has only one mode and does not support speaker_mix".into()));
            }
            let mut out = Vec::with_capacity(mix.len());
            for (key, &weight) in mix {
                let key_slug = slug(key);
                let idx = names
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(key) || slug(n) == key_slug)
                    .ok_or_else(|| {
                        RenderError::BadRequest(format!(
                            "unknown mode {key:?} in speaker_mix; available modes: {}",
                            names.join(", ")
                        ))
                    })?;
                out.push((idx, weight));
            }
            Ok(out)
        }

        pub fn render(
            &self,
            notes: &[Note],
            speaker: usize,
            language: &str,
            expression: &Expression,
            curves: &Curves,
            rvc: &crate::rvc::RvcBank,
        ) -> Result<Audio, RenderError> {
            let speaker_weights = self.resolve_speaker_mix(&expression.speaker_mix)?;
            let mut sorted_curves = curves.clone();
            sorted_curves.pitch_cents.sort_by(|a, b| a.t.total_cmp(&b.t));
            sorted_curves.breathiness.sort_by(|a, b| a.t.total_cmp(&b.t));
            sorted_curves.energy.sort_by(|a, b| a.t.total_cmp(&b.t));
            sorted_curves.tension.sort_by(|a, b| a.t.total_cmp(&b.t));
            let params = SynthParams {
                gender: expression.gender,
                velocity: expression.velocity,
                expr: expression.expr,
                energy_offset: expression.energy,
                breathiness_offset: expression.breathiness,
                voicing_offset: expression.voicing,
                tension_offset: expression.tension,
                speaker_weights,
                curves: sorted_curves,
                final_quality: expression.final_quality,
                breaths: expression.breaths,
                humanize: expression.humanize,
                polish: expression.polish,
            };
            let mut sorted: Vec<&Note> = notes.iter().collect();
            sorted.sort_by(|a, b| a.start.total_cmp(&b.start));
            let mut synth = Vec::with_capacity(sorted.len());
            for n in sorted {
                if n.duration <= 0.0 {
                    return Err(RenderError::BadRequest(format!("note with duration {} at t={}", n.duration, n.start)));
                }
                let lyric = n.lyric.trim();
                // Dictionary symbols -> this voicebank's symbol names ("+" continues the word).
                let phonemes = match lyric {
                    "+" => None,
                    _ => Some(self.lyric_phonemes(lyric, language).map_err(RenderError::BadRequest)?),
                };
                synth.push(SynthNote {
                    start: n.start as f64,
                    duration: n.duration as f64,
                    midi: n.midi,
                    phonemes,
                    expr: n.expr,
                });
            }
            if synth[0].phonemes.is_none() {
                return Err(RenderError::BadRequest("the first note cannot be \"+\"".into()));
            }
            // Rounding overlaps (MIDI ticks -> f32 seconds): trim the previous note
            // if it overlaps the next by less than 5 ms; larger overlaps are genuine errors.
            for k in 1..synth.len() {
                let overlap = synth[k - 1].start + synth[k - 1].duration - synth[k].start;
                if overlap > 0.0 && overlap < 0.005 {
                    synth[k - 1].duration = synth[k].start - synth[k - 1].start;
                }
            }
            let frame_s = self.meta.frame_s();
            for w in synth.windows(2) {
                let prev_end = w[0].start + w[0].duration;
                if w[1].start + 1e-9 < prev_end {
                    return Err(RenderError::BadRequest(format!("overlapping notes at t={:.3}", w[1].start)));
                }
                // "+" continues the previous word: it must follow immediately without a rest.
                if w[1].phonemes.is_none() && w[1].start - prev_end >= frame_s {
                    return Err(RenderError::BadRequest(format!(
                        "\"+\" at t={:.3} follows a rest; it must immediately follow a word",
                        w[1].start
                    )));
                }
            }

            // Lock ONNX sessions only after the request has been validated.
            let r = {
                let mut vb = self.vb.lock().unwrap_or_else(|e| e.into_inner());
                vb.set_speaker(speaker).map_err(RenderError::Internal)?;
                vb.synthesize_with(&synth, &params).map_err(RenderError::Internal)?
            };
            let mut samples = r.samples;
            if let Some(rvc_id) = &expression.rvc_model {
                samples = rvc
                    .convert(rvc_id, &samples, r.sample_rate, &r.pitch_midi, r.frame_s, expression.rvc_pitch_shift)
                    .map_err(RenderError::Internal)?;
            }
            // Final vocal polish (HPF, de-harsh, light compression, subtle room), after RVC.
            if params.polish {
                crate::diffsinger::polish(&mut samples, r.sample_rate as f32);
            }
            // Align sample 0 to t=0 if there is room: prepend leading silence.
            let mut start_s = r.start_s;
            if start_s > 0.0 {
                let pad = (start_s * r.sample_rate as f64).round() as usize;
                samples.splice(0..0, std::iter::repeat_n(0.0, pad));
                start_s = 0.0;
            }
            Ok(Audio { samples, sample_rate: r.sample_rate, start_s })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn voice_ids() {
            assert_eq!(voice_id(Path::new("/x/Chiaki")), "chiaki");
            assert_eq!(voice_id(Path::new("/x/My Voice v2!")), "my_voice_v2");
            assert_eq!(voice_id(Path::new("/x/placeholder_tone")), "vb_placeholder_tone");
            assert_eq!(slug("2P"), "2p");
            let mut taken = HashSet::new();
            assert_eq!(unique_id("chiaki", &mut taken), "chiaki");
            assert_eq!(unique_id("chiaki", &mut taken), "chiaki_2");
        }
    }
}

/// MIDI -> frequency in Hz (A4 = 69 = 440 Hz).
fn midi_to_hz(midi: u8) -> f32 {
    440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0)
}

/// Generates a buffer with a sine wave per note, respecting start/duration.
fn render_placeholder(notes: &[Note], sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate as f32;
    let end_sec = notes
        .iter()
        .map(|n| n.start + n.duration)
        .fold(0.0_f32, f32::max);
    let total = ((end_sec * sr).ceil() as usize) + 1;
    let mut buf = vec![0.0_f32; total];

    for n in notes {
        let freq = midi_to_hz(n.midi);
        let start_i = (n.start * sr) as usize;
        let len = (n.duration * sr) as usize;
        for i in 0..len {
            let idx = start_i + i;
            if idx >= buf.len() {
                break;
            }
            let t = i as f32 / sr;
            // 10 ms fade in/out to avoid clicks
            let fade = 0.010 * sr;
            let env = (i as f32 / fade).min(1.0).min((len as f32 - i as f32) / fade);
            buf[idx] += (2.0 * std::f32::consts::PI * freq * t).sin() * 0.3 * env.max(0.0);
        }
    }
    buf
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    fn note(start: f32, duration: f32, midi: u8) -> Note {
        Note { start, duration, midi, lyric: "la".into(), expr: Default::default() }
    }

    #[test]
    fn validates_render_inputs() {
        let engine = Engine {
            voices: vec![Voice {
                id: "placeholder_tone".into(),
                name: "Tone".into(),
                language: "es".into(),
                kind: "placeholder".into(),
                modes: Vec::new(),
                languages: vec!["es".into(), "en".into()],
            }],
            #[cfg(feature = "onnx")]
            banks: std::collections::HashMap::new(),
            #[cfg(feature = "onnx")]
            rvc: crate::rvc::RvcBank::empty(),
        };
        let def = Expression::default();
        let c = Curves::default();
        assert!(matches!(engine.render("placeholder_tone", &[note(0.0, 0.5, 60)], 0, "en", &def, &c), Err(RenderError::BadRequest(_))));
        assert!(matches!(engine.render("placeholder_tone", &[note(-0.1, 0.5, 60)], 44_100, "en", &def, &c), Err(RenderError::BadRequest(_))));
        assert!(matches!(engine.render("placeholder_tone", &[note(0.0, 0.0, 60)], 44_100, "en", &def, &c), Err(RenderError::BadRequest(_))));
        assert!(matches!(engine.render("placeholder_tone", &[note(0.0, 0.5, 128)], 44_100, "en", &def, &c), Err(RenderError::BadRequest(_))));
        assert!(matches!(engine.render("placeholder_tone", &[note(400.0, 1.0, 60)], 44_100, "en", &def, &c), Err(RenderError::BadRequest(_))));
        assert!(matches!(engine.render("placeholder_tone", &[note(0.0, 0.5, 60)], 44_100, "fr", &def, &c), Err(RenderError::BadRequest(_))));
        assert!(engine.render("placeholder_tone", &[note(0.0, 0.5, 60)], 44_100, "en", &def, &c).is_ok());
        assert!(engine.render("placeholder_tone", &[note(0.0, 0.5, 60)], 44_100, "es", &def, &c).is_ok());
        // Expression validation
        let bad_gender = Expression { gender: 1.5, ..Expression::default() };
        assert!(matches!(engine.render("placeholder_tone", &[note(0.0, 0.5, 60)], 44_100, "en", &bad_gender, &c), Err(RenderError::BadRequest(_))));
        let bad_vel = Expression { velocity: 0.0, ..Expression::default() };
        assert!(matches!(engine.render("placeholder_tone", &[note(0.0, 0.5, 60)], 44_100, "en", &bad_vel, &c), Err(RenderError::BadRequest(_))));
    }
}
