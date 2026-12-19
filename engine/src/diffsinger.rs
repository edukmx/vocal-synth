//! Full DiffSinger pipeline (8 ONNX models) for an OpenUtau-style voicebank.
//!
//! Follows OpenUtau conventions (`OpenUtau.Core/DiffSinger`, MIT):
//! - Duration: 500 ms padding before each phrase; a "word" starts at a note's
//!   vowel and the onset consonants of the next note belong to the previous
//!   word. Phrase-initial consonants keep their predicted duration; the rest
//!   are scaled so each vowel lands on its note onset.
//! - Render: 8 SP frames at head and tail, SP in gaps.
//! - Language of SP/AP = 0. Pitch in MIDI; acoustic and vocoder take f0 in Hz.
//! - Defaults: expr 1, velocity 1, gender 0, depth = min(1, max_depth).
//!
//! Compiles with the `onnx` feature (or `cuda` / `coreml`).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::types::{CurvePoint, Curves, NoteExpr};

const PHRASE_PADDING_S: f64 = 0.5;
const HEAD_FRAMES: i64 = 8;
const TAIL_FRAMES: i64 = 8;
const STEPS_PITCH: i64 = 10;
const STEPS_VARIANCE: i64 = 40;
/// Acoustic diffusion steps: draft (live editing) and final quality (Render/Export).
const STEPS_ACOUSTIC: i64 = 20;
const STEPS_ACOUSTIC_FINAL: i64 = 50;
/// Minimum pause between phrases to insert an `AP` breath before the next phrase.
const BREATH_MIN_GAP_S: f64 = 0.28;
/// Automatic breath duration (clamped to the available gap).
const BREATH_MIN_S: f64 = 0.12;
const BREATH_MAX_S: f64 = 0.18;

/// A note ready to synthesize. `phonemes: None` = extension note ("+"):
/// continues the previous word (melisma or next syllable of the word).
#[derive(Debug, Clone)]
pub struct SynthNote {
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
    pub phonemes: Option<Vec<String>>,
    pub expr: NoteExpr,
}

impl SynthNote {
    fn end(&self) -> f64 {
        self.start + self.duration
    }
}

/// Inference-time timbre and expression controls.
#[derive(Debug, Clone)]
pub struct SynthParams {
    pub gender: f32,
    pub velocity: f32,
    pub expr: f32,
    pub energy_offset: f32,
    pub breathiness_offset: f32,
    pub voicing_offset: f32,
    pub tension_offset: f32,
    /// Normalized speaker blend `(index, weight)`; empty = use the current speaker.
    pub speaker_weights: Vec<(usize, f32)>,
    /// Continuous curves drawn in the piano roll (Phase 3).
    pub curves: Curves,
    /// 50 acoustic diffusion steps instead of 20.
    pub final_quality: bool,
    /// Automatic `AP` breath before each phrase (if the voicebank has `AP`).
    pub breaths: bool,
    /// Micro-vibrato on long notes, entry scoop, and end-of-phrase energy taper.
    pub humanize: bool,
    /// Polish chain on the final waveform (applied by the engine after RVC, see `polish`).
    pub polish: bool,
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            gender: 0.0,
            velocity: 1.0,
            expr: 1.0,
            energy_offset: 0.0,
            breathiness_offset: 0.0,
            voicing_offset: 0.0,
            tension_offset: 0.0,
            speaker_weights: Vec::new(),
            curves: Curves::default(),
            final_quality: false,
            breaths: true,
            humanize: true,
            polish: true,
        }
    }
}

/// Resulting audio. `start_s` = song time corresponding to sample 0
/// (negative if the leading consonant starts before t=0).
pub struct Rendered {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub start_s: f64,
    /// Predicted pitch curve (MIDI), one value per frame starting at `start_s`.
    pub pitch_midi: Vec<f32>,
    pub frame_s: f64,
    /// Diagnostics: `(phoneme, frames)` from the render.
    pub phones: Vec<(String, i64)>,
    /// Diagnostics: `(curve, min, avg, max)` of the variance curves.
    pub curves: Vec<(&'static str, f32, f32, f32)>,
}

#[derive(Debug, Clone)]
struct Phone {
    symbol: String,
    start: f64,
    end: f64,
}

struct Speaker {
    name: String,
    dur: Vec<f32>,
    pitch: Vec<f32>,
    var: Vec<f32>,
    acoustic: Vec<f32>,
}

struct PitchStage {
    ling: Session,
    model: Session,
    ids: HashMap<String, i64>,
    hid: usize,
}

struct VarianceStage {
    ling: Session,
    model: Session,
    ids: HashMap<String, i64>,
    hid: usize,
}

/// Immutable voicebank metadata (phoneme dictionary, vowels, and timing),
/// shareable without locking ONNX sessions during a render.
#[derive(Clone)]
pub struct VoiceMeta {
    phoneme_ids: HashMap<String, i64>,
    vowels: HashSet<String>,
    speaker_names: Vec<String>,
    sample_rate: u32,
    hop: usize,
}

impl VoiceMeta {
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn frame_s(&self) -> f64 {
        self.hop as f64 / self.sample_rate as f64
    }

    pub fn speaker_names(&self) -> &[String] {
        &self.speaker_names
    }

    /// Translates a language-prefixed symbol (`en/ah`, `hh`) to the name used by
    /// this voicebank: verbatim, unprefixed (`ah`), or prefixed (`en/hh`).
    pub fn resolve_symbol(&self, symbol: &str) -> Option<String> {
        if self.phoneme_ids.contains_key(symbol) {
            return Some(symbol.to_string());
        }
        let alternative = match symbol.split_once('/') {
            Some((_, bare)) => bare.to_string(),
            None => format!("en/{symbol}"),
        };
        self.phoneme_ids.contains_key(&alternative).then_some(alternative)
    }

    /// Whether the symbol is a vowel (or SP/AP) according to the voicebank's dictionaries.
    pub fn is_vowel(&self, symbol: &str) -> bool {
        self.vowels.contains(symbol)
    }

    /// Returns the first candidate symbol that exists in the voicebank.
    pub fn resolve_any(&self, candidates: &[&str]) -> Option<String> {
        candidates.iter().find_map(|c| self.resolve_symbol(c))
    }

    /// Whether the voicebank has all 5 Spanish vowels (`es/a..es/u`).
    pub fn supports_spanish(&self) -> bool {
        ["es/a", "es/e", "es/i", "es/o", "es/u"].iter().all(|s| self.phoneme_ids.contains_key(*s))
    }
}

pub struct Voicebank {
    _env: Environment,
    ling_dur: Session,
    dur: Session,
    /// Optional pitch predictor: without it, the curve is generated from the notes (`rule_pitch`).
    pitch: Option<PitchStage>,
    /// Optional variance stage: some OpenUtau voicebanks do not include `dsvariance/`.
    var: Option<VarianceStage>,
    acoustic: Session,
    vocoder: Session,
    /// Acoustic model phoneme table. Each stage may assign different IDs to the same symbols.
    phoneme_ids: HashMap<String, i64>,
    ids_dur: HashMap<String, i64>,
    lang_ids: HashMap<String, i64>,
    vowels: HashSet<String>,
    /// Voice modes (speakers) of the bank, with each stage's embed (empty for single-speaker without embeds).
    speakers: Vec<Speaker>,
    /// Active speaker mode for rendering (`set_speaker`).
    current: usize,
    hid_dur: usize,
    hid_ac: usize,
    sample_rate: u32,
    hop: usize,
    depth: f32,
    pub name: String,
}

impl Voicebank {
    /// Loads an OpenUtau DiffSinger voicebank (folder with `dsconfig.yaml`,
    /// `dsdur/`, `dspitch/`, optionally `dsvariance/`, and the vocoder).
    pub fn load(root: &Path) -> Result<Self> {
        let env = make_env()?;
        let cfg = Yaml::load(&root.join("dsconfig.yaml"))?;
        let dur_dir = root.join("dsdur");
        let pitch_dir = root.join("dspitch");
        let var_dir = root.join("dsvariance");
        let cfg_dur = Yaml::load(&dur_dir.join("dsconfig.yaml"))?;
        let cfg_pitch = if pitch_dir.join("dsconfig.yaml").is_file() {
            Some(Yaml::load(&pitch_dir.join("dsconfig.yaml"))?)
        } else {
            None
        };
        let cfg_var = if var_dir.join("dsconfig.yaml").is_file() {
            Some(Yaml::load(&var_dir.join("dsconfig.yaml"))?)
        } else {
            None
        };
        let voc_dir = find_vocoder(root, cfg.get("vocoder")?)?;
        let cfg_voc = Yaml::load(&voc_dir.join("vocoder.yaml"))?;

        let sample_rate: u32 = cfg.get("sample_rate")?.parse()?;
        let hop: usize = cfg.get("hop_size")?.parse()?;
        let hidden: usize = cfg.get("hidden_size")?.parse()?;
        // Each stage can have its own hidden size (Nishiren: 256 in dur/pitch/variance).
        let stage_hidden = |c: &Yaml| -> Result<usize> {
            match c.get("hidden_size") {
                Ok(v) => Ok(v.parse()?),
                Err(_) => Ok(hidden),
            }
        };
        let hid_dur = stage_hidden(&cfg_dur)?;
        let hid_pitch = match &cfg_pitch {
            Some(c) => Some(stage_hidden(c)?),
            None => None,
        };
        let hid_var = match &cfg_var {
            Some(c) => Some(stage_hidden(c)?),
            None => None,
        };
        // Only used if the acoustic model has a `depth` input.
        let max_depth: f32 = match cfg.get("max_depth") {
            Ok(v) => v.parse()?,
            Err(_) => 1.0,
        };
        ensure!(
            cfg_voc.get("sample_rate")?.parse::<u32>()? == sample_rate
                && cfg_voc.get("hop_size")?.parse::<usize>()? == hop,
            "vocoder sample_rate/hop_size does not match the acoustic model"
        );

        // Phoneme tokens and language IDs (languages.json is optional in monolingual voicebanks).
        let phoneme_ids = read_phoneme_map(&root.join(cfg.get("phonemes")?))?;
        let lang_ids = match cfg.get("languages") {
            Ok(rel) => read_json_map(&root.join(rel))?,
            Err(_) => HashMap::new(),
        };
        // Same symbols across all stages; IDs may differ (Nishiren: dspitch).
        let stage_ids = |dir: &Path, c: &Yaml| -> Result<HashMap<String, i64>> {
            let ids = read_phoneme_map(&dir.join(c.get("phonemes")?))?;
            ensure!(
                ids.len() == phoneme_ids.len() && ids.keys().all(|k| phoneme_ids.contains_key(k)),
                "{} has different phoneme symbols than the acoustic model",
                dir.display()
            );
            if !lang_ids.is_empty() {
                if let Ok(l) = c.get("languages") {
                    ensure!(read_json_map(&dir.join(l))? == lang_ids, "mismatched language IDs in {}", dir.display());
                }
            }
            Ok(ids)
        };
        let ids_dur = stage_ids(&dur_dir, &cfg_dur)?;
        let ids_pitch = match &cfg_pitch {
            Some(c) => Some(stage_ids(&pitch_dir, c)?),
            None => None,
        };
        let ids_var = match &cfg_var {
            Some(c) => Some(stage_ids(&var_dir, c)?),
            None => None,
        };

        // Phoneme types (vowel or not) from dictionaries in `dsdur/` (and root if present).
        let mut vowels = HashSet::new();
        for dir in [&dur_dir, root] {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries {
                    let p = entry?.path();
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.starts_with("dsdict") && name.ends_with(".yaml") {
                        read_vowels(&p, &mut vowels)?;
                    }
                }
            }
        }
        // In older voicebanks SP/AP may be in phonemes.json but omitted from dsdict.
        for special in ["SP", "AP"] {
            if phoneme_ids.contains_key(special) {
                vowels.insert(special.to_string());
            }
        }
        ensure!(vowels.contains("SP"), "voicebank is missing the SP phoneme");
        ensure!(vowels.len() > 2, "{}: dsdict files mark no vowels (only SP/AP)", root.display());
        tracing::info!("{}: {} vowels in dsdict files", root.display(), vowels.len());

        // Voice modes (optional: single-speaker banks may omit `speakers`).
        let base = |item: &str| item.rsplit('/').next().unwrap_or(item).to_string();
        let embed = |dir: &Path, c: &Yaml, name: &str, size: usize| -> Result<Vec<f32>> {
            let item = c
                .list_items("speakers")?
                .into_iter()
                .find(|i| base(i) == name)
                .ok_or_else(|| anyhow!("{} is missing speaker {name:?}", dir.display()))?;
            read_embed(&dir.join(format!("{item}.emb")), size)
        };
        let mut speakers = Vec::new();
        if let Ok(items) = cfg.list_items("speakers") {
            for item in items {
                let name = base(item);
                let var_emb = match (&cfg_var, hid_var) {
                    (Some(cv), Some(hv)) => embed(&var_dir, cv, &name, hv)?,
                    _ => Vec::new(),
                };
                speakers.push(Speaker {
                    dur: embed(&dur_dir, &cfg_dur, &name, hid_dur)?,
                    pitch: match (&cfg_pitch, hid_pitch) {
                        (Some(cp), Some(hp)) => embed(&pitch_dir, cp, &name, hp)?,
                        _ => Vec::new(),
                    },
                    var: var_emb,
                    acoustic: embed(root, &cfg, &name, hidden)?,
                    name,
                });
            }
        }

        let open = |dir: &Path, rel: &str| open_session(&env, &dir.join(rel));
        let var = match (&cfg_var, ids_var, hid_var) {
            (Some(cv), Some(ids), Some(hid)) => Some(VarianceStage {
                ling: open(&var_dir, cv.get("linguistic")?)?,
                model: open(&var_dir, cv.get("variance")?)?,
                ids,
                hid,
            }),
            _ => None,
        };
        let pitch = match (&cfg_pitch, ids_pitch, hid_pitch) {
            (Some(cp), Some(ids), Some(hid)) => Some(PitchStage {
                ling: open(&pitch_dir, cp.get("linguistic")?)?,
                model: open(&pitch_dir, cp.get("pitch")?)?,
                ids,
                hid,
            }),
            _ => None,
        };
        let vb = Self {
            ling_dur: open(&dur_dir, cfg_dur.get("linguistic")?)?,
            dur: open(&dur_dir, cfg_dur.get("dur")?)?,
            pitch,
            var,
            acoustic: open(root, cfg.get("acoustic")?)?,
            vocoder: open(&voc_dir, cfg_voc.get("model")?)?,
            speakers,
            current: 0,
            name: character_name(root).unwrap_or_else(|| "DiffSinger".into()),
            phoneme_ids,
            ids_dur,
            lang_ids,
            vowels,
            hid_dur,
            hid_ac: hidden,
            sample_rate,
            hop,
            depth: max_depth.min(1.0),
            _env: env,
        };
        vb.check_inputs()?;
        Ok(vb)
    }

    /// Fails on load if any model requests an input the engine does not supply, so the
    /// voicebank is skipped at startup with a clear reason rather than failing on every render.
    /// These lists mirror what `synthesize_with` offers; `run` re-verifies them.
    fn check_inputs(&self) -> Result<()> {
        const LING: &[&str] = &["tokens", "languages", "ph_dur"];
        let has_spk = !self.speakers.is_empty();
        let mut stages: Vec<(&str, &Session, &[&str])> = vec![
            ("dsdur/linguistic", &self.ling_dur, &["tokens", "languages", "word_div", "word_dur"]),
            ("dsdur/dur", &self.dur, &["encoder_out", "x_masks", "ph_midi", "word_div", "word_dur", "spk_embed"]),
            ("acoustic", &self.acoustic, &[
                "tokens", "languages", "durations", "f0", "energy", "breathiness", "voicing", "tension", "gender",
                "velocity", "spk_embed", "depth", "steps",
            ]),
            ("vocoder", &self.vocoder, &["mel", "f0"]),
        ];
        if let Some(p) = &self.pitch {
            stages.push(("dspitch/linguistic", &p.ling, LING));
            stages.push(("dspitch/pitch", &p.model, &[
                "encoder_out", "ph_dur", "note_midi", "note_dur", "note_rest", "pitch", "expr", "retake", "spk_embed",
                "steps",
            ]));
        }
        if let Some(v) = &self.var {
            stages.push(("dsvariance/linguistic", &v.ling, LING));
            stages.push(("dsvariance/variance", &v.model, &[
                "encoder_out", "ph_dur", "pitch", "energy", "breathiness", "voicing", "tension", "retake", "spk_embed",
                "steps",
            ]));
        }
        for (stage, session, offered) in stages {
            for input in session.inputs() {
                let name = input.name();
                ensure!(
                    offered.contains(&name) && (has_spk || name != "spk_embed"),
                    "model {stage} requires input {name:?}, which the engine does not provide"
                );
            }
        }
        Ok(())
    }

    /// Names of the voice modes in `dsconfig.yaml` order (empty for single-speaker without embeds).
    pub fn speaker_names(&self) -> Vec<String> {
        self.speakers.iter().map(|s| s.name.clone()).collect()
    }

    /// Selects the voice mode for subsequent renders.
    pub fn set_speaker(&mut self, index: usize) -> Result<()> {
        if self.speakers.is_empty() {
            ensure!(index == 0, "speaker {index} out of range (single-speaker voicebank)");
            self.current = 0;
            return Ok(());
        }
        ensure!(index < self.speakers.len(), "speaker {index} out of range");
        self.current = index;
        Ok(())
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether the symbol exists in every stage that tokenizes it (acoustic, pitch, variance).
    fn knows_phoneme(&self, sym: &str) -> bool {
        self.phoneme_ids.contains_key(sym)
            && self.pitch.as_ref().is_none_or(|p| p.ids.contains_key(sym))
            && self.var.as_ref().is_none_or(|v| v.ids.contains_key(sym))
    }

    pub fn frame_s(&self) -> f64 {
        self.hop as f64 / self.sample_rate as f64
    }

    /// Clone of the voicebank's immutable metadata (phonemes, vowels, speakers, sample_rate/hop).
    pub fn meta(&self) -> VoiceMeta {
        VoiceMeta {
            phoneme_ids: self.phoneme_ids.clone(),
            vowels: self.vowels.clone(),
            speaker_names: self.speaker_names(),
            sample_rate: self.sample_rate,
            hop: self.hop,
        }
    }

    /// Translates a language-prefixed symbol (`en/ah`, `hh`) to the name used by
    /// this voicebank: verbatim, unprefixed (`ah`), or prefixed (`en/hh`).
    pub fn resolve_symbol(&self, symbol: &str) -> Option<String> {
        if self.phoneme_ids.contains_key(symbol) {
            return Some(symbol.to_string());
        }
        let alternative = match symbol.split_once('/') {
            Some((_, bare)) => bare.to_string(),
            None => format!("en/{symbol}"),
        };
        self.phoneme_ids.contains_key(&alternative).then_some(alternative)
    }

    /// Whether the voicebank has all English CMUdict phonemes (with or without `en/` prefix).
    pub fn supports_english(&self) -> bool {
        const ARPABET: [&str; 39] = [
            "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh", "er", "ey", "f", "g", "hh", "ih", "iy",
            "jh", "k", "l", "m", "n", "ng", "ow", "oy", "p", "r", "s", "sh", "t", "th", "uh", "uw", "v", "w", "y",
            "z", "zh",
        ];
        ARPABET.iter().all(|p| self.resolve_symbol(&format!("en/{p}")).is_some())
    }

    /// Whether the symbol is a vowel (or SP/AP) according to the voicebank's dictionaries.
    pub fn is_vowel(&self, symbol: &str) -> bool {
        self.vowels.contains(symbol)
    }

    /// Verifies that all phonemes exist in the voicebank.
    pub fn check_phonemes(&self, phonemes: &[String]) -> Result<()> {
        for p in phonemes {
            if !self.phoneme_ids.contains_key(p) {
                bail!("voicebank does not have phoneme {p:?}");
            }
        }
        Ok(())
    }

    /// Notes -> audio using default parameters.
    pub fn synthesize(&mut self, notes: &[SynthNote]) -> Result<Rendered> {
        self.synthesize_with(notes, &SynthParams::default())
    }

    /// Notes -> audio with timbre/expression controls and speaker blending.
    /// Notes must be sorted and non-overlapping.
    pub fn synthesize_with(&mut self, notes: &[SynthNote], params: &SynthParams) -> Result<Rendered> {
        ensure!(!notes.is_empty(), "no notes provided");
        for n in notes {
            ensure!(
                n.start.is_finite() && n.duration.is_finite() && n.duration > 0.0,
                "note with invalid start time or duration at t={}",
                n.start
            );
            ensure!(n.midi <= 127, "MIDI note out of range: {}", n.midi);
        }
        for w in notes.windows(2) {
            ensure!(w[1].start + 1e-6 >= w[0].end(), "overlapping notes at t={:.3}", w[1].start);
        }
        ensure!(notes[0].phonemes.is_some(), "the first note cannot be an extension (+)");

        // Blended embeddings per stage (or None for single-speaker banks without embeds).
        let (emb_dur, emb_pitch, emb_var, emb_ac) = self.resolve_embeds(&params.speaker_weights)?;

        // 1) Per-phrase durations (one phrase = contiguous notes without rests).
        let mut phones: Vec<Phone> = Vec::new();
        let mut prev_phrase_end: Option<f64> = None;
        let mut i = 0;
        while i < notes.len() {
            let mut j = i + 1;
            while j < notes.len() && notes[j].start - notes[j - 1].end() < self.frame_s() {
                j += 1;
            }
            ensure!(
                notes[i].phonemes.is_some(),
                "a phrase cannot start with an extension (+) at t={:.3}",
                notes[i].start
            );
            phones.extend(self.phrase_phones(&notes[i..j], prev_phrase_end, emb_dur.as_deref())?);
            prev_phrase_end = Some(notes[j - 1].end());
            i = j;
        }

        // 2) Render timeline: head SP, phonemes (+SP in gaps), tail SP.
        //    With breaths enabled: AP at the end of each long gap and before the first phrase.
        let fs = self.frame_s();
        let breaths = params.breaths && self.knows_phoneme("AP");
        let head_breath = if breaths { (BREATH_MIN_S + BREATH_MAX_S) / 2.0 } else { 0.0 };
        let start_s = phones[0].start - HEAD_FRAMES as f64 * fs - head_breath;
        let mut segs: Vec<(String, f64)> = vec![("SP".into(), HEAD_FRAMES as f64 * fs)];
        if breaths {
            segs.push(("AP".into(), head_breath));
        }
        for k in 0..phones.len() {
            if k + 1 < phones.len() && phones[k + 1].start < phones[k].end {
                // next phrase's leading consonant trims the end of the previous one
                phones[k].end = phones[k + 1].start.max(phones[k].start);
            }
            if k > 0 {
                let gap = phones[k].start - phones[k - 1].end;
                if breaths && gap >= BREATH_MIN_GAP_S {
                    let b = (gap * 0.45).clamp(BREATH_MIN_S, BREATH_MAX_S);
                    segs.push(("SP".into(), gap - b));
                    segs.push(("AP".into(), b));
                } else if gap > 1e-9 {
                    segs.push(("SP".into(), gap));
                }
            }
            segs.push((phones[k].symbol.clone(), phones[k].end - phones[k].start));
        }
        segs.push(("SP".into(), TAIL_FRAMES as f64 * fs));

        let mut ph_dur = durations_to_frames(&segs.iter().map(|s| s.1).collect::<Vec<_>>(), fs);
        fix_zero_durations(&mut ph_dur)?;
        let n_frames: i64 = ph_dur.iter().sum();
        let f = n_frames as usize;
        let t = segs.len();
        let tokens = tokenize(&self.phoneme_ids, segs.iter().map(|s| s.0.as_str()))?;
        let langs: Vec<i64> = segs.iter().map(|s| self.lang_of(&s.0)).collect();

        // 3) Notes for the pitch predictor (head padding, gaps, and tail as in OpenUtau).
        let (note_midi, note_dur, note_rest) = note_timeline(notes, start_s, fs, n_frames);
        ensure!(note_dur.iter().sum::<i64>() == n_frames, "note_dur does not sum to F");

        // 4) Pitch: predicted by the bank's model or, if absent, rule-generated from notes.
        // With imported pitch, those frames are pinned (retake = false) and preserved.
        let fixed = follow_pitch(&params.curves.pitch_abs, notes, start_s, fs, f);
        let pitch_midi = match &mut self.pitch {
            Some(ps) => {
                let tok_pitch = tokenize(&ps.ids, segs.iter().map(|s| s.0.as_str()))?;
                let enc = encode_stage(&mut ps.ling, ps.hid, &tok_pitch, &langs, &ph_dur)?;
                let n = note_midi.len() as i64;
                let mut pitch_feed = feed![
                    "encoder_out" => tensor(vec![1, t as i64, ps.hid as i64], enc)?,
                    "ph_dur" => tensor(vec![1, t as i64], ph_dur.clone())?,
                    "note_midi" => tensor(vec![1, n], note_midi)?,
                    "note_dur" => tensor(vec![1, n], note_dur)?,
                    "note_rest" => tensor(vec![1, n], note_rest)?,
                    "pitch" => tensor(vec![1, n_frames], fixed.iter().map(|p| p.unwrap_or(60.0)).collect::<Vec<f32>>())?,
                    "expr" => tensor(vec![1, n_frames], vec![params.expr; f])?,
                    "retake" => tensor(vec![1, n_frames], fixed.iter().map(|p| p.is_none()).collect::<Vec<bool>>())?,
                    "steps" => scalar(STEPS_PITCH)?,
                ];
                if let Some(emb) = &emb_pitch {
                    pitch_feed.push(("spk_embed", tensor(vec![1, n_frames, ps.hid as i64], repeat(emb, f))?.into_dyn()));
                }
                let out = run(&mut ps.model, pitch_feed)?;
                let p = extract::<f32>(&out, "pitch_pred", f)?;
                drop(out);
                p
            }
            None => rule_pitch(&note_midi, &note_dur, &note_rest, fs),
        };
        let mut pitch_midi = pitch_midi;
        for (pm, fx) in pitch_midi.iter_mut().zip(&fixed) {
            if let Some(v) = fx {
                *pm = *v;
            }
        }

        // Per-note expression + continuous pitch curve: pitch_cents and vibrato (~5.5 Hz with 80 ms ramp).
        for (k, pm) in pitch_midi.iter_mut().enumerate() {
            let t_s = start_s + k as f64 * fs;
            if let Some(n) = note_at(notes, t_s) {
                if n.expr.pitch_cents.abs() > 1e-4 {
                    *pm += n.expr.pitch_cents / 100.0;
                }
                if n.expr.vibrato > 1e-4 {
                    let dt = (t_s - n.start).max(0.0);
                    let ramp = (dt / 0.08).min(1.0) as f32;
                    let vib = ramp * n.expr.vibrato * 0.55 * (2.0 * std::f64::consts::PI * 5.5 * dt).sin() as f32;
                    *pm += vib;
                }
            }
            let c_pitch = sample_curve(&params.curves.pitch_cents, t_s);
            if c_pitch.abs() > 1e-4 {
                *pm += c_pitch / 100.0;
            }
        }

        if params.humanize {
            humanize_pitch(&mut pitch_midi, notes, start_s, fs);
        }

        // 5) Variance (optional): predicted curves + global and per-note expression offsets.
        let (mut energy, mut breathiness, voicing, mut tension, curves) = if let Some(var_stage) = &mut self.var {
            let tok_var = tokenize(&var_stage.ids, segs.iter().map(|s| s.0.as_str()))?;
            let n_var = var_stage.model.outputs().iter().filter(|o| o.name().ends_with("_pred")).count();
            ensure!(n_var > 0, "variance model predicts no curves");
            let enc = encode_stage(&mut var_stage.ling, var_stage.hid, &tok_var, &langs, &ph_dur)?;
            let mut var_feed = feed![
                "encoder_out" => tensor(vec![1, t as i64, var_stage.hid as i64], enc)?,
                "ph_dur" => tensor(vec![1, t as i64], ph_dur.clone())?,
                "pitch" => tensor(vec![1, n_frames], pitch_midi.clone())?,
                "energy" => tensor(vec![1, n_frames], vec![0f32; f])?,
                "breathiness" => tensor(vec![1, n_frames], vec![0f32; f])?,
                "voicing" => tensor(vec![1, n_frames], vec![0f32; f])?,
                "tension" => tensor(vec![1, n_frames], vec![0f32; f])?,
                "retake" => tensor(vec![1, n_frames, n_var as i64], vec![true; f * n_var])?,
                "steps" => scalar(STEPS_VARIANCE)?,
            ];
            if let Some(emb) = &emb_var {
                var_feed.push(("spk_embed", tensor(vec![1, n_frames, var_stage.hid as i64], repeat(emb, f))?.into_dyn()));
            }
            let out = run(&mut var_stage.model, var_feed)?;
            // Curves not predicted by the bank stay at 0 + offset (and if the acoustic model doesn't ask for them, they're ignored).
            let curve = |name: &str, offset: f32, lo: f32, hi: f32| -> Result<Vec<f32>> {
                if out.get(name).is_none() {
                    return Ok(vec![offset.clamp(lo, hi); f]);
                }
                Ok(extract::<f32>(&out, name, f)?.into_iter().map(|x| (x + offset).clamp(lo, hi)).collect())
            };
            let energy = curve("energy_pred", params.energy_offset, -96.0, 0.0)?;
            let breathiness = curve("breathiness_pred", params.breathiness_offset, -96.0, 0.0)?;
            let voicing = curve("voicing_pred", params.voicing_offset, -96.0, 0.0)?;
            let tension = curve("tension_pred", params.tension_offset, -10.0, 10.0)?;
            let stats = |v: &[f32]| {
                let (mn, mx) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
                (mn, v.iter().sum::<f32>() / v.len().max(1) as f32, mx)
            };
            if std::env::var_os("VOCALSYNTH_DEBUG_CURVES").is_some() {
                let mut k = 0usize;
                for (sym, d) in segs.iter().map(|s| &s.0).zip(ph_dur.iter()) {
                    let e = (k + *d as usize).min(f);
                    let m = |v: &[f32]| v[k..e].iter().sum::<f32>() / (e - k).max(1) as f32;
                    eprintln!("{sym:>7} {d:3}  breath {:7.2}  voicing {:7.2}  tension {:6.2}", m(&breathiness), m(&voicing), m(&tension));
                    k = e;
                }
            }
            let curves: Vec<(&'static str, f32, f32, f32)> =
                [("energy", &energy), ("breathiness", &breathiness), ("voicing", &voicing), ("tension", &tension)]
                    .into_iter()
                    .filter(|(n, _)| out.get(format!("{n}_pred")).is_some())
                    .map(|(n, v)| {
                        let (a, b, c) = stats(v);
                        (n, a, b, c)
                    })
                    .collect();
            drop(out);
            (energy, breathiness, voicing, tension, curves)
        } else {
            (
                vec![params.energy_offset.clamp(-96.0, 0.0); f],
                vec![params.breathiness_offset.clamp(-96.0, 0.0); f],
                vec![params.voicing_offset.clamp(-96.0, 0.0); f],
                vec![params.tension_offset.clamp(-10.0, 10.0); f],
                Vec::new(),
            )
        };

        // Per-note offsets and continuous curves for breathiness, energy, and tension.
        for k in 0..f {
            let t_s = start_s + k as f64 * fs;
            if let Some(n) = note_at(notes, t_s) {
                if n.expr.energy.abs() > 1e-4 {
                    energy[k] = (energy[k] + n.expr.energy).clamp(-96.0, 0.0);
                }
                if n.expr.breathiness.abs() > 1e-4 {
                    breathiness[k] = (breathiness[k] + n.expr.breathiness).clamp(-96.0, 0.0);
                }
                if n.expr.tension.abs() > 1e-4 {
                    tension[k] = (tension[k] + n.expr.tension).clamp(-10.0, 10.0);
                }
            }
            let ce = sample_curve(&params.curves.energy, t_s);
            if ce.abs() > 1e-4 {
                energy[k] = (energy[k] + ce).clamp(-96.0, 0.0);
            }
            let cb = sample_curve(&params.curves.breathiness, t_s);
            if cb.abs() > 1e-4 {
                breathiness[k] = (breathiness[k] + cb).clamp(-96.0, 0.0);
            }
            let ct = sample_curve(&params.curves.tension, t_s);
            if ct.abs() > 1e-4 {
                tension[k] = (tension[k] + ct).clamp(-10.0, 10.0);
            }
        }

        // 6) Acoustic -> mel.
        let f0: Vec<f32> = pitch_midi.iter().map(|m| 440.0 * 2f32.powf((m - 69.0) / 12.0)).collect();
        let mut ac_feed = feed![
            "tokens" => tensor(vec![1, t as i64], tokens.clone())?,
            "languages" => tensor(vec![1, t as i64], langs.clone())?,
            "durations" => tensor(vec![1, t as i64], ph_dur.clone())?,
            "f0" => tensor(vec![1, n_frames], f0.clone())?,
            "energy" => tensor(vec![1, n_frames], energy)?,
            "breathiness" => tensor(vec![1, n_frames], breathiness)?,
            "voicing" => tensor(vec![1, n_frames], voicing)?,
            "tension" => tensor(vec![1, n_frames], tension)?,
            "gender" => tensor(vec![1, n_frames], vec![params.gender; f])?,
            "velocity" => tensor(vec![1, n_frames], vec![params.velocity; f])?,
            "depth" => scalar(self.depth)?,
            "steps" => scalar(if params.final_quality { STEPS_ACOUSTIC_FINAL } else { STEPS_ACOUSTIC })?,
        ];
        if let Some(emb) = &emb_ac {
            ac_feed.push(("spk_embed", tensor(vec![1, n_frames, self.hid_ac as i64], repeat(emb, f))?.into_dyn()));
        }
        let out = run(&mut self.acoustic, ac_feed)?;
        let (mel_shape, mel) = {
            let mel_val = out.get("mel").ok_or_else(|| anyhow!("acoustic model did not return mel"))?;
            let (shape, data) = mel_val.try_extract_tensor::<f32>()?;
            (shape.to_vec(), data.to_vec())
        };
        drop(out);
        ensure!(mel_shape.len() == 3 && mel_shape[1] == n_frames, "unexpected mel shape: {mel_shape:?}");

        // 7) Vocoder -> waveform.
        let out = run(&mut self.vocoder, feed![
            "mel" => tensor(mel_shape.clone(), mel)?,
            "f0" => tensor(vec![1, n_frames], f0)?,
        ])?;
        let mut samples = extract::<f32>(&out, "waveform", f * self.hop)?;
        drop(out);
        ensure!(samples.iter().all(|x| x.is_finite()), "vocoder returned NaN/inf");

        // Per-note volume attenuation with ~10 ms smoothing to avoid clicks.
        if notes.iter().any(|n| n.expr.attenuation.abs() > 1e-4) {
            let sr = self.sample_rate as f64;
            let alpha = 1.0 - (-1.0 / (0.010 * sr)).exp() as f32;
            let mut gain = 1.0_f32;
            for (idx, s) in samples.iter_mut().enumerate() {
                let t_s = start_s + idx as f64 / sr;
                let target = note_at(notes, t_s)
                    .map(|n| 10.0_f32.powf(n.expr.attenuation.clamp(-24.0, 0.0) / 20.0))
                    .unwrap_or(1.0);
                gain += (target - gain) * alpha;
                *s *= gain;
            }
        }

        if params.humanize {
            phrase_end_fade(&mut samples, notes, start_s, self.sample_rate as f64, fs);
        }
        let phones = segs.iter().map(|s| s.0.clone()).zip(ph_dur.iter().copied()).collect();
        Ok(Rendered { samples, sample_rate: self.sample_rate, start_s, pitch_midi, frame_s: fs, phones, curves })
    }

    /// Blended embeddings per stage from `speaker_weights` (or `self.current` if empty).
    #[allow(clippy::type_complexity)]
    fn resolve_embeds(
        &self,
        weights: &[(usize, f32)],
    ) -> Result<(Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>)> {
        if self.speakers.is_empty() {
            return Ok((None, None, None, None));
        }
        let active: Vec<(usize, f32)> = if weights.is_empty() {
            vec![(self.current, 1.0)]
        } else {
            let mut sum = 0.0f32;
            for &(idx, w) in weights {
                ensure!(idx < self.speakers.len(), "speaker {idx} out of range");
                ensure!(w.is_finite() && w >= 0.0, "invalid speaker weight: {w}");
                sum += w;
            }
            ensure!(sum > 0.0, "speaker mix sums to 0");
            weights.iter().map(|&(idx, w)| (idx, w / sum)).collect()
        };
        let dur = blend_embeddings(&active, |i| &self.speakers[i].dur);
        let pitch = self.pitch.as_ref().map(|_| blend_embeddings(&active, |i| &self.speakers[i].pitch));
        let var = self.var.as_ref().map(|_| blend_embeddings(&active, |i| &self.speakers[i].var));
        let ac = blend_embeddings(&active, |i| &self.speakers[i].acoustic);
        Ok((Some(dur), pitch, var, Some(ac)))
    }

    /// Phrase durations: duration model + alignment to notes.
    /// If `prev_phrase_end` is `Some`, compresses leading consonants so they
    /// do not encroach on the previous phrase (avoiding pitch/phoneme misalignment).
    fn phrase_phones(
        &mut self,
        notes: &[SynthNote],
        prev_phrase_end: Option<f64>,
        emb_dur: Option<&[f32]>,
    ) -> Result<Vec<Phone>> {
        struct Word {
            tone: u8,
            pos: f64,
            phonemes: Vec<String>,
        }
        let mut words = vec![Word {
            tone: notes[0].midi,
            pos: notes[0].start - PHRASE_PADDING_S,
            phonemes: vec!["SP".into()],
        }];
        let mut i = 0;
        while i < notes.len() {
            let symbols = notes[i].phonemes.clone().ok_or_else(|| anyhow!("extension without preceding word"))?;
            ensure!(!symbols.is_empty(), "note without phonemes at t={:.3}", notes[i].start);
            self.check_phonemes(&symbols)?;
            let mut j = i + 1;
            while j < notes.len() && notes[j].phonemes.is_none() {
                j += 1;
            }
            let word_notes = &notes[i..j];
            // Each vowel starts a note of the word; if there are no vowels, the first phoneme does.
            let is_vowel: Vec<bool> = symbols.iter().map(|s| self.vowels.contains(s)).collect();
            let no_vowel = !is_vowel.iter().any(|v| *v);
            let mut note_idx = 0;
            for (k, sym) in symbols.iter().enumerate() {
                let is_start = is_vowel[k] || (no_vowel && k == 0);
                if is_start && note_idx < word_notes.len() {
                    let n = &word_notes[note_idx];
                    words.push(Word { tone: n.midi, pos: n.start, phonemes: Vec::new() });
                    note_idx += 1;
                }
                words.last_mut().unwrap().phonemes.push(sym.clone());
            }
            i = j;
        }
        let last = notes.last().unwrap();
        let end_pos = last.end();

        let fs = self.frame_s();
        let symbols: Vec<&str> = words.iter().flat_map(|w| w.phonemes.iter().map(|s| s.as_str())).collect();
        let t = symbols.len();
        let tokens = tokenize(&self.ids_dur, symbols.iter().copied())?;
        let langs: Vec<i64> = symbols.iter().map(|s| self.lang_of(s)).collect();
        let word_div: Vec<i64> = words.iter().map(|w| w.phonemes.len() as i64).collect();
        let mut bounds: Vec<f64> = words.iter().map(|w| w.pos).collect();
        bounds.push(end_pos);
        let word_dur = durations_to_frames(&bounds.windows(2).map(|b| b[1] - b[0]).collect::<Vec<_>>(), fs);
        let ph_midi: Vec<i64> =
            words.iter().flat_map(|w| std::iter::repeat_n(w.tone as i64, w.phonemes.len())).collect();
        let w = word_div.len() as i64;

        let out = run(&mut self.ling_dur, feed![
            "tokens" => tensor(vec![1, t as i64], tokens)?,
            "languages" => tensor(vec![1, t as i64], langs)?,
            "word_div" => tensor(vec![1, w], word_div.clone())?,
            "word_dur" => tensor(vec![1, w], word_dur.clone())?,
        ])?;
        let enc = extract::<f32>(&out, "encoder_out", t * self.hid_dur)?;
        let masks = extract::<bool>(&out, "x_masks", t)?;
        drop(out);
        let mut dur_feed = feed![
            "encoder_out" => tensor(vec![1, t as i64, self.hid_dur as i64], enc)?,
            "x_masks" => tensor(vec![1, t as i64], masks)?,
            "ph_midi" => tensor(vec![1, t as i64], ph_midi)?,
            "word_div" => tensor(vec![1, w], word_div)?,
            "word_dur" => tensor(vec![1, w], word_dur)?,
        ];
        if let Some(emb) = emb_dur {
            dur_feed.push(("spk_embed", tensor(vec![1, t as i64, self.hid_dur as i64], repeat(emb, t))?.into_dyn()));
        }
        let out = run(&mut self.dur, dur_feed)?;
        let pred: Vec<f64> = extract::<f32>(&out, "ph_dur_pred", t)?
            .into_iter()
            .map(|x| (x as f64).max(1e-3))
            .collect();
        drop(out);

        // Alignment: `(phoneme index, time)` points at the start of each word after the head.
        let mut align: Vec<(usize, f64)> = Vec::new();
        let mut acc = 0;
        for k in 0..words.len() {
            acc += words[k].phonemes.len();
            align.push((acc, if k + 1 < words.len() { words[k + 1].pos } else { end_pos }));
        }
        let mut starts: Vec<f64> = Vec::with_capacity(t);
        starts.push(words[0].pos); // head SP is not used in the render
        // Leading consonants: keep predicted duration and end at the first note,
        // unless a previous phrase is nearby: in that case compress to fit the gap.
        let lead = &pred[1..align[0].0];
        let lead_ratio = match prev_phrase_end {
            Some(pe) if !lead.is_empty() => {
                let sum: f64 = lead.iter().sum();
                let avail = (align[0].1 - pe).max(0.0);
                if sum > 0.0 { (avail / sum).min(fs) } else { fs }
            }
            _ => fs,
        };
        starts.extend(stretch(lead, lead_ratio, align[0].1));
        for pair in align.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let group = &pred[a.0..b.0];
            let ratio = (b.1 - a.1) / group.iter().sum::<f64>();
            starts.extend(stretch(group, ratio, b.1));
        }
        ensure!(starts.len() == t, "alignment: {} positions for {t} phonemes", starts.len());

        Ok((1..t)
            .map(|k| Phone {
                symbol: symbols[k].to_string(),
                start: starts[k],
                end: if k + 1 < t { starts[k + 1] } else { end_pos },
            })
            .collect())
    }

    /// `en/ah` -> language ID of `en`; unprefixed (SP, AP, hh...) -> 0.
    fn lang_of(&self, symbol: &str) -> i64 {
        symbol
            .split_once('/')
            .and_then(|(lang, _)| self.lang_ids.get(lang).copied())
            .unwrap_or(0)
    }
}

fn encode_stage(
    session: &mut Session,
    hidden: usize,
    tokens: &[i64],
    langs: &[i64],
    ph_dur: &[i64],
) -> Result<Vec<f32>> {
    let t = tokens.len() as i64;
    let out = run(session, feed![
        "tokens" => tensor(vec![1, t], tokens.to_vec())?,
        "languages" => tensor(vec![1, t], langs.to_vec())?,
        "ph_dur" => tensor(vec![1, t], ph_dur.to_vec())?,
    ])?;
    extract::<f32>(&out, "encoder_out", tokens.len() * hidden)
}

/// Linear interpolation of a continuous curve sorted by `t` (0.0 outside range).
fn sample_curve(points: &[CurvePoint], t_s: f64) -> f32 {
    if points.len() < 2 {
        return 0.0;
    }
    let t = t_s as f32;
    if t < points[0].t || t > points[points.len() - 1].t {
        return 0.0;
    }
    let idx = points.partition_point(|p| p.t <= t);
    if idx == 0 {
        return points[0].v;
    }
    if idx >= points.len() {
        return points[points.len() - 1].v;
    }
    let a = points[idx - 1];
    let b = points[idx];
    let dt = b.t - a.t;
    if dt <= 1e-6 {
        a.v
    } else {
        a.v + (b.v - a.v) * ((t - a.t) / dt)
    }
}

/// Imported pitch per frame: `None` where the model should predict. Each note tracks
/// the underlying curve shifted to its own pitch (the rounded median of the curve becomes
/// the note), so transposing or harmonizing preserves vibrato and slides. Notes without a curve: `None`.
fn follow_pitch(curve: &[CurvePoint], notes: &[SynthNote], start_s: f64, fs: f64, frames: usize) -> Vec<Option<f32>> {
    let mut out = vec![None; frames];
    if curve.len() < 2 {
        return out;
    }
    // value at t if points exist within 40 ms on both sides (without crossing rests)
    let at = |t: f32| -> Option<f32> {
        let i = curve.partition_point(|p| p.t <= t);
        let (a, b) = (curve.get(i.wrapping_sub(1))?, curve.get(i)?);
        if b.t - a.t > 0.04 {
            return None;
        }
        let w = if b.t > a.t { (t - a.t) / (b.t - a.t) } else { 0.0 };
        Some(a.v + (b.v - a.v) * w)
    };
    for n in notes {
        let k0 = (((n.start - start_s) / fs).round().max(0.0) as usize).min(frames);
        let k1 = (((n.end() - start_s) / fs).round().max(0.0) as usize).min(frames);
        let vals: Vec<(usize, f32)> = (k0..k1).filter_map(|k| at((start_s + k as f64 * fs) as f32).map(|v| (k, v))).collect();
        if vals.len() * 2 < k1.saturating_sub(k0) {
            continue; // less than half the note covered by curve: does not belong to this note
        }
        let mut sorted: Vec<f32> = vals.iter().map(|v| v.1).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let offset = n.midi as f32 - sorted[sorted.len() / 2].round();
        for (k, v) in vals {
            out[k] = Some(v + offset);
        }
    }
    out
}

/// Note covering instant `t_s` (notes sorted by `start`).
fn note_at(notes: &[SynthNote], t_s: f64) -> Option<&SynthNote> {
    let idx = notes.partition_point(|n| n.start <= t_s);
    if idx == 0 {
        return None;
    }
    let n = &notes[idx - 1];
    (t_s < n.end()).then_some(n)
}

/// Linear combination of speaker embeddings (with already-normalized weights).
fn blend_embeddings<'a>(weights: &[(usize, f32)], get: impl Fn(usize) -> &'a [f32]) -> Vec<f32> {
    let dim = get(weights[0].0).len();
    let mut out = vec![0.0f32; dim];
    for &(idx, w) in weights {
        for (dst, &src) in out.iter_mut().zip(get(idx)) {
            *dst += src * w;
        }
    }
    out
}

/// Note timeline for the pitch predictor: head, gaps, and tail are "rests" that
/// inherit the neighboring note's pitch (`note_rest` is only requested by some banks).
/// Returns `(midi, frames, is_rest)` per entry.
fn note_timeline(notes: &[SynthNote], start_s: f64, fs: f64, n_frames: i64) -> (Vec<f32>, Vec<i64>, Vec<bool>) {
    let mut durs = vec![(notes[0].start - start_s).max(0.0)];
    let mut midis = vec![notes[0].midi as f32];
    let mut rests = vec![true];
    let mut prev_end = notes[0].start;
    for n in notes {
        let gap = n.start - prev_end;
        if gap > 0.0 {
            durs.push(gap);
            midis.push(midis[midis.len() - 1]); // gap continues at the previous note's pitch
            rests.push(true);
        }
        durs.push(n.duration);
        midis.push(n.midi as f32);
        rests.push(false);
        prev_end = n.end();
    }
    durs.push(TAIL_FRAMES as f64 * fs);
    midis.push(notes[notes.len() - 1].midi as f32);
    rests.push(true);
    let frames = fit_duration_sum(durations_to_frames(&durs, fs), n_frames);
    (midis, frames, rests)
}

/// Rule-based pitch curve (MIDI per frame) without a pitch model: each note's pitch,
/// with portamento between consecutive notes and vibrato on long notes, as a manual editor would draw.
/// Rests inherit the neighboring note's pitch (already set by `note_timeline`).
pub fn rule_pitch(note_midi: &[f32], note_frames: &[i64], note_rest: &[bool], frame_s: f64) -> Vec<f32> {
    const GLIDE_S: f64 = 0.07; // total portamento duration, centered on the note boundary
    const VIB_DELAY_S: f64 = 0.28;
    const VIB_FADE_S: f64 = 0.25;
    const VIB_RATE_HZ: f64 = 5.5;
    const VIB_DEPTH: f64 = 0.28; // semitones (peak)
    let total: i64 = note_frames.iter().sum();
    let mut out = Vec::with_capacity(total as usize);
    for (k, (&m, &nf)) in note_midi.iter().zip(note_frames).enumerate() {
        let dur_s = nf as f64 * frame_s;
        for j in 0..nf {
            let t = j as f64 * frame_s;
            let mut p = m as f64;
            if !note_rest[k] && dur_s > VIB_DELAY_S + 0.1 {
                let tv = t - VIB_DELAY_S;
                if tv > 0.0 {
                    let fade = (tv / VIB_FADE_S).min(1.0);
                    // fades out at the end of the note for a clean transition to the next
                    let tail = ((dur_s - t) / 0.08).clamp(0.0, 1.0);
                    p += VIB_DEPTH * fade * tail * (2.0 * std::f64::consts::PI * VIB_RATE_HZ * tv).sin();
                }
            }
            out.push(p as f32);
        }
    }
    // Portamento: smooths each jump between segments with a cosine ramp.
    let half = ((GLIDE_S / 2.0) / frame_s).round().max(1.0) as i64;
    let mut edge = 0i64;
    for k in 0..note_midi.len().saturating_sub(1) {
        edge += note_frames[k];
        let (a, b) = (note_midi[k], note_midi[k + 1]);
        if a == b {
            continue;
        }
        let lo = (edge - half).max(0);
        let hi = (edge + half).min(total);
        for i in lo..hi {
            let x = (i - lo) as f64 / (hi - lo).max(1) as f64;
            let w = (1.0 - (std::f64::consts::PI * x).cos()) / 2.0;
            let base = a as f64 + (b - a) as f64 * w;
            // preserves any vibrato relative to the source or destination note
            let own = if i < edge { a } else { b } as f64;
            let idx = i as usize;
            out[idx] = (base + (out[idx] as f64 - own)) as f32;
        }
    }
    out
}

/// Seconds -> frames with cumulative rounding, matching DiffSinger training:
/// round(cumsum / frame + 0.5), round-half-to-even.
pub fn durations_to_frames(durations_s: &[f64], frame_s: f64) -> Vec<i64> {
    let mut acc = 0.0;
    let mut prev = 0i64;
    durations_s
        .iter()
        .map(|d| {
            acc += d.max(0.0);
            let frame = (acc / frame_s + 0.5).round_ties_even() as i64;
            let out = frame - prev;
            prev = frame;
            out
        })
        .collect()
}

/// Adjusts the last duration so the total sum equals `total`.
fn fit_duration_sum(mut d: Vec<i64>, total: i64) -> Vec<i64> {
    let delta = total - d.iter().sum::<i64>();
    let last = d.len() - 1;
    d[last] += delta;
    let mut deficit = -d[last].min(0);
    d[last] = d[last].max(0);
    for k in (0..last).rev() {
        if deficit == 0 {
            break;
        }
        let take = d[k].min(deficit);
        d[k] -= take;
        deficit -= take;
    }
    d
}

/// No phoneme may have 0 frames: borrows 1 frame from the nearest neighbor with >1 frame.
fn fix_zero_durations(d: &mut [i64]) -> Result<()> {
    for k in 0..d.len() {
        if d[k] == 0 {
            let donor = (1..d.len())
                .find_map(|dist| {
                    let left = k.checked_sub(dist).filter(|&j| d[j] > 1);
                    let right = (k + dist < d.len()).then_some(k + dist).filter(|&j| d[j] > 1);
                    [left, right].into_iter().flatten().max_by_key(|&j| d[j])
                })
                .ok_or_else(|| anyhow!("0-frame phoneme with no neighbor to borrow from"))?;
            d[donor] -= 1;
            d[k] = 1;
        }
    }
    Ok(())
}

/// Scales `source` (in frames) by `ratio` and places it ending at `end`;
/// returns the start time of each element.
fn stretch(source: &[f64], ratio: f64, end: f64) -> Vec<f64> {
    let mut pos = end - source.iter().sum::<f64>() * ratio;
    source
        .iter()
        .map(|d| {
            let start = pos;
            pos += d * ratio;
            start
        })
        .collect()
}

fn repeat(emb: &[f32], n: usize) -> Vec<f32> {
    emb.iter().copied().cycle().take(emb.len() * n).collect()
}

fn tokenize<'a>(ids: &HashMap<String, i64>, symbols: impl Iterator<Item = &'a str>) -> Result<Vec<i64>> {
    symbols.map(|s| ids.get(s).copied().ok_or_else(|| anyhow!("unknown phoneme {s:?}"))).collect()
}

/// Named inputs helper for `run`.
macro_rules! feed {
    ($($k:literal => $v:expr),* $(,)?) => {
        vec![$(($k, $v.into_dyn())),*]
    };
}
use feed;

/// Runs a model passing only the inputs it declares. This lets the same code
/// work with voicebanks that have different inputs (depth, voicing, word_div...).
/// If the model requires an input the engine doesn't offer, fails with its name.
fn run<'s>(
    session: &'s mut Session,
    offered: Vec<(&'static str, ort::value::DynValue)>,
) -> Result<ort::session::SessionOutputs<'s>> {
    let declared: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
    for d in &declared {
        ensure!(offered.iter().any(|(n, _)| n == d), "model requires input {d:?}, which the engine does not provide");
    }
    let feed: Vec<(&str, ort::value::DynValue)> =
        offered.into_iter().filter(|(n, _)| declared.iter().any(|d| d == n)).collect();
    Ok(session.run(feed)?)
}

/// Vocoder folder: the one named in `dsconfig.yaml` (CHiAKi: `dsvocoder`) or, if the
/// name is a vocoder ID rather than a folder (Nishiren: `gda_pc-hifigan`), `dsvocoder/`.
fn find_vocoder(root: &Path, name: &str) -> Result<PathBuf> {
    for dir in [root.join(name), root.join("dsvocoder")] {
        if dir.join("vocoder.yaml").is_file() {
            return Ok(dir);
        }
    }
    // Voicebanks that expect a separately installed OpenUtau vocoder: use a compatible fallback
    // (same sample rate and hop; verified on load).
    if let Some(dir) = std::env::var_os("VOCALSYNTH_FALLBACK_VOCODER").map(PathBuf::from) {
        if dir.join("vocoder.yaml").is_file() {
            tracing::info!("{}: vocoder {name:?} not bundled; using {}", root.display(), dir.display());
            return Ok(dir);
        }
    }
    bail!("vocoder {name:?} not found (neither {name}/vocoder.yaml nor dsvocoder/vocoder.yaml; VOCALSYNTH_FALLBACK_VOCODER can be set as a fallback)")
}

fn tensor<T>(shape: Vec<i64>, data: Vec<T>) -> Result<Tensor<T>>
where
    T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static,
{
    let expected: i64 = shape.iter().product();
    ensure!(expected as usize == data.len(), "tensor {shape:?} has {} elements", data.len());
    Ok(Tensor::from_array((shape, data))?)
}

fn scalar<T>(v: T) -> Result<Tensor<T>>
where
    T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static,
{
    Ok(Tensor::from_array((Vec::<i64>::new(), vec![v]))?)
}

fn extract<T>(out: &ort::session::SessionOutputs<'_>, name: &str, expected: usize) -> Result<Vec<T>>
where
    T: ort::value::PrimitiveTensorElementType + Clone,
{
    let value = out.get(name).ok_or_else(|| anyhow!("model did not return {name}"))?;
    let (_, data) = value.try_extract_tensor::<T>()?;
    ensure!(data.len() == expected, "{name}: {} values, expected {expected}", data.len());
    Ok(data.to_vec())
}

/// Process-wide shared ONNX Runtime environment (used by DiffSinger and RVC).
pub fn shared_env() -> Result<Environment> {
    make_env()
}

/// ONNX Runtime allows only one environment per process: created once and
/// shared by all voicebanks.
fn make_env() -> Result<Environment> {
    static ENV: std::sync::Mutex<Option<Environment>> = std::sync::Mutex::new(None);
    let mut slot = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = slot.as_ref() {
        return Ok(env.clone());
    }
    let env = build_env()?;
    *slot = Some(env.clone());
    Ok(env)
}

fn build_env() -> Result<Environment> {
    let builder = ort::environment::init().with_name("vocalsynth");
    #[cfg(feature = "cuda")]
    let builder = builder.with_execution_providers([ort::ep::CUDA::default().with_device_id(0).build()]);
    #[cfg(feature = "coreml")]
    let builder = builder.with_execution_providers([ort::ep::CoreML::default().build()]);
    builder.build().context("initialize ONNX Runtime")
}

fn open_session(env: &Environment, path: &Path) -> Result<Session> {
    Session::builder(env)?
        .commit_from_file(path)
        .with_context(|| format!("load {}", path.display()))
}

/// Phoneme table: `phonemes.json` (symbol -> id) or, in older banks,
/// `phonemes.txt` (one symbol per line; id is the line number).
fn read_phoneme_map(path: &Path) -> Result<HashMap<String, i64>> {
    if path.extension().and_then(|e| e.to_str()) == Some("txt") {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        return Ok(text
            .lines()
            .map(str::trim)
            .enumerate()
            .filter(|(_, l)| !l.is_empty())
            .map(|(i, l)| (l.to_string(), i as i64))
            .collect());
    }
    read_json_map(path)
}

fn read_json_map(path: &Path) -> Result<HashMap<String, i64>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("invalid JSON in {}", path.display()))
}

/// Speaker embedding: `hidden` little-endian f32 values.
fn read_embed(path: &Path, hidden: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(bytes.len() == hidden * 4, "{}: {} bytes, expected {}", path.display(), bytes.len(), hidden * 4);
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Reads `- {symbol: X, type: vowel}` lines from a dsdict (tolerates quotes, BOM, and key order).
fn read_vowels(path: &Path, vowels: &mut HashSet<String>) -> Result<()> {
    parse_vowels(&std::fs::read_to_string(path)?, vowels);
    Ok(())
}

/// Extracts vowels from a dsdict, in flow style (`- {symbol: aa, type: vowel}`) or block style
/// (`- symbol: aa` + `  type: vowel` on the next line).
fn parse_vowels(text: &str, vowels: &mut HashSet<String>) {
    fn flush(symbol: &mut Option<String>, kind: &mut Option<String>, vowels: &mut HashSet<String>) {
        if kind.as_deref() == Some("vowel") {
            if let Some(s) = symbol.take().filter(|s| !s.is_empty()) {
                vowels.insert(s);
            }
        }
        *symbol = None;
        *kind = None;
    }
    let (mut symbol, mut kind): (Option<String>, Option<String>) = (None, None);
    for raw in text.lines() {
        let line = raw.trim_start_matches('\u{feff}').trim_end();
        let trimmed = line.trim_start();
        let body = if let Some(rest) = trimmed.strip_prefix("- ") {
            flush(&mut symbol, &mut kind, vowels);
            rest.trim()
        } else if line.starts_with(' ') || line.starts_with('\t') {
            trimmed
        } else {
            // top-level key (`symbols:`, `entries:`): closes the open item
            flush(&mut symbol, &mut kind, vowels);
            continue;
        };
        let inner = body.strip_prefix('{').and_then(|x| x.strip_suffix('}')).unwrap_or(body);
        for part in inner.split(',') {
            if let Some((k, v)) = part.split_once(':') {
                let v = unquote(v.trim()).to_string();
                match k.trim() {
                    "symbol" => symbol = Some(v),
                    "type" => kind = Some(v),
                    _ => {}
                }
            }
        }
    }
    flush(&mut symbol, &mut kind, vowels);
}

/// Strips inline YAML comments (`# ...` outside quotes) and surrounding quotes (`"` or `'`).
fn clean_yaml_scalar(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix('"') {
        if let Some(end) = rest.find('"') {
            return &rest[..end];
        }
    } else if let Some(rest) = s.strip_prefix('\'') {
        if let Some(end) = rest.find('\'') {
            return &rest[..end];
        }
    }
    let without_comment = match s.find(" #") {
        Some(idx) => &s[..idx],
        None if s.starts_with('#') => "",
        None => s,
    };
    unquote(without_comment.trim())
}

fn unquote(s: &str) -> &str {
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// Voicebank display name: `name` from character.yaml or, if absent, `name=` from character.txt.
fn character_name(root: &Path) -> Option<String> {
    if let Some(n) = Yaml::load(&root.join("character.yaml")).ok().and_then(|y| y.get("name").ok().map(str::to_string)) {
        return Some(n);
    }
    let txt = std::fs::read(root.join("character.txt")).ok()?;
    String::from_utf8_lossy(&txt)
        .lines()
        .find_map(|l| l.trim_start_matches('\u{feff}').strip_prefix("name="))
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
}

/// Minimal YAML reader: top-level `key: value` pairs and `key:\n- value` lists.
/// Tolerates UTF-8 BOM, inline comments, and single/double quotes.
struct Yaml {
    path: PathBuf,
    text: String,
}

impl Yaml {
    fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Ok(Self { path: path.to_path_buf(), text })
    }

    fn get(&self, key: &str) -> Result<&str> {
        self.text
            .lines()
            .find_map(|l| {
                let l = l.trim_start_matches('\u{feff}');
                l.strip_prefix(key)?.strip_prefix(':').map(clean_yaml_scalar)
            })
            .filter(|v| !v.is_empty())
            .ok_or_else(|| anyhow!("missing `{key}` in {}", self.path.display()))
    }

    /// `- value` items of a top-level list.
    fn list_items(&self, key: &str) -> Result<Vec<&str>> {
        let header = format!("{key}:");
        let mut lines = self.text.lines().skip_while(|l| {
            let l = l.trim_start_matches('\u{feff}');
            clean_yaml_scalar(l) != header && l.trim_end() != header
        });
        if lines.next().is_none() {
            bail!("missing list `{key}` in {}", self.path.display());
        }
        let mut items = Vec::new();
        for raw in lines {
            let l = raw.trim_start_matches('\u{feff}');
            let trimmed = l.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("- ") {
                let val = clean_yaml_scalar(rest);
                if !val.is_empty() {
                    items.push(val);
                }
            } else {
                break;
            }
        }
        Ok(items)
    }

}

/// Phrases: `[i, j)` ranges of contiguous notes without rests (gap < one frame).
fn phrase_bounds(notes: &[SynthNote], fs: f64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < notes.len() {
        let mut j = i + 1;
        while j < notes.len() && notes[j].start - notes[j - 1].end() < fs {
            j += 1;
        }
        out.push((i, j));
        i = j;
    }
    out
}

/// Pitch humanization (semitones added to the per-frame MIDI curve):
/// - entry scoop: the first note of each phrase enters ~0.4 st below and rises over ~90 ms;
/// - micro-vibrato on notes ≥ 0.45 s without explicit vibrato: grows from 0 after 0.2 s
///   up to ±0.12 st at 5.3 Hz, and fades out over the last 60 ms.
fn humanize_pitch(pitch: &mut [f32], notes: &[SynthNote], start_s: f64, fs: f64) {
    use std::f64::consts::PI;
    let f = pitch.len();
    let frame_of = |t: f64| (((t - start_s) / fs).round().max(0.0) as usize).min(f);
    for (pi, &(i, _)) in phrase_bounds(notes, fs).iter().enumerate() {
        let n = &notes[i];
        let len = 0.09_f64.min(n.duration * 0.4);
        let (a, b) = (frame_of(n.start), frame_of(n.start + len));
        for (k, pm) in pitch.iter_mut().enumerate().take(b).skip(a) {
            let x = ((start_s + k as f64 * fs - n.start) / len).clamp(0.0, 1.0);
            // distinct phase per phrase so they don't all sound identical
            let depth = 0.32 + 0.12 * ((pi as f64 * 1.7).sin() * 0.5 + 0.5);
            *pm -= (depth * (1.0 - x).powi(2)) as f32;
        }
    }
    for (ni, n) in notes.iter().enumerate() {
        if n.duration < 0.45 || n.expr.vibrato > 1e-4 {
            continue;
        }
        let (a, b) = (frame_of(n.start), frame_of(n.end()));
        let phase = ni as f64 * 2.1;
        for (k, pm) in pitch.iter_mut().enumerate().take(b).skip(a) {
            let dt = start_s + k as f64 * fs - n.start;
            let grow = ((dt - 0.2) / (n.duration * 0.6).max(0.15)).clamp(0.0, 1.0);
            let tail = ((n.duration - dt) / 0.06).clamp(0.0, 1.0);
            let rate = 5.3 + 0.25 * (dt * 0.9 + phase).sin();
            *pm += (0.12 * grow * tail * (2.0 * PI * rate * dt + phase).sin()) as f32;
        }
    }
}

/// Gentle end-of-phrase energy taper (down to −4 dB over the last 35% of the
/// final note, at most 0.3 s), so phrases don't end abruptly.
fn phrase_end_fade(samples: &mut [f32], notes: &[SynthNote], start_s: f64, sr: f64, fs: f64) {
    let floor = 10f32.powf(-4.0 / 20.0);
    for &(_, j) in &phrase_bounds(notes, fs) {
        let n = &notes[j - 1];
        let len = (n.duration * 0.35).min(0.3);
        if len < 0.05 {
            continue;
        }
        let t0 = n.end() - len;
        let a = (((t0 - start_s) * sr).max(0.0) as usize).min(samples.len());
        let b = (((n.end() - start_s) * sr).max(0.0) as usize).min(samples.len());
        let span = (b - a).max(1) as f32;
        for (k, s) in samples[a..b].iter_mut().enumerate() {
            let x = k as f32 / span;
            // smooth cosine curve from 1 down to `floor`
            let g = 1.0 + (floor - 1.0) * (0.5 - 0.5 * (std::f32::consts::PI * x).cos());
            *s *= g;
        }
    }
}

/// Transposed Direct Form II biquad filter (RBJ).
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
        Self {
            b0: (b[0] / a[0]) as f32,
            b1: (b[1] / a[0]) as f32,
            b2: (b[2] / a[0]) as f32,
            a1: (a[1] / a[0]) as f32,
            a2: (a[2] / a[0]) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(sr: f32, f0: f64, q: f64) -> Self {
        let w = 2.0 * std::f64::consts::PI * f0 / sr as f64;
        let (c, alpha) = (w.cos(), w.sin() / (2.0 * q));
        Self::new([(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0], [1.0 + alpha, -2.0 * c, 1.0 - alpha])
    }

    fn peaking(sr: f32, f0: f64, q: f64, gain_db: f64) -> Self {
        let w = 2.0 * std::f64::consts::PI * f0 / sr as f64;
        let (c, alpha) = (w.cos(), w.sin() / (2.0 * q));
        let a = 10f64.powf(gain_db / 40.0);
        Self::new([1.0 + alpha * a, -2.0 * c, 1.0 - alpha * a], [1.0 + alpha / a, -2.0 * c, 1.0 - alpha / a])
    }

    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Gentle vocal polish chain:
/// 1. 85 Hz HPF (removes rumble and low-end vocoder noise);
/// 2. −2.5 dB peaking cut at 6 kHz (Q 0.9) to tame 5–7 kHz harshness;
/// 3. light compressor (−18 dBFS threshold, 2.5:1, 8 ms attack, 120 ms release, +2 dB makeup);
/// 4. subtle room: a few low-passed early reflections (≈10% wet);
/// 5. peak ceiling at −1 dBFS.
pub fn polish(samples: &mut [f32], sr: f32) {
    if samples.is_empty() || sr < 8_000.0 {
        return;
    }
    let mut hpf = Biquad::highpass(sr, 85.0, 0.707);
    let mut deharsh = Biquad::peaking(sr, 6_000.0, 0.9, -2.5);
    for s in samples.iter_mut() {
        *s = deharsh.process(hpf.process(*s));
    }

    // compressor (peak detector with attack/release)
    let att = (-1.0 / (0.008 * sr)).exp();
    let rel = (-1.0 / (0.120 * sr)).exp();
    let thr_db = -18.0f32;
    let ratio = 2.5f32;
    let makeup = 10f32.powf(2.0 / 20.0);
    let mut env = 0.0f32;
    for s in samples.iter_mut() {
        let x = s.abs();
        let coef = if x > env { att } else { rel };
        env = coef * env + (1.0 - coef) * x;
        let lvl_db = 20.0 * env.max(1e-6).log10();
        let gr_db = if lvl_db > thr_db { (lvl_db - thr_db) * (1.0 - 1.0 / ratio) } else { 0.0 };
        *s *= 10f32.powf(-gr_db / 20.0) * makeup;
    }

    // subtle room: early reflections through a one-pole low-pass filter
    let taps: [(f32, f32); 5] = [(0.011, 0.16), (0.017, 0.12), (0.023, 0.10), (0.031, 0.08), (0.043, 0.06)];
    let dry = samples.to_vec();
    let lp = (-2.0 * std::f32::consts::PI * 4_500.0 / sr).exp();
    let mut z = 0.0f32;
    let wet_mix = 0.6f32;
    for (k, s) in samples.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for &(d, g) in &taps {
            let back = (d * sr) as usize;
            if k >= back {
                acc += dry[k - back] * g;
            }
        }
        z = (1.0 - lp) * acc + lp * z;
        *s += z * wet_mix;
    }

    // peak ceiling at −1 dBFS
    let peak = samples.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let ceil = 10f32.powf(-1.0 / 20.0);
    if peak > ceil {
        let g = ceil / peak;
        for s in samples.iter_mut() {
            *s *= g;
        }
    }
}

#[cfg(test)]
mod tests {

    fn sn(start: f64, dur: f64, midi: u8) -> SynthNote {
        SynthNote { start, duration: dur, midi, phonemes: None, expr: NoteExpr::default() }
    }

    #[test]
    fn imported_pitch_follows_transposed_note() {
        // actual curve: 60 with ±0.3 vibrato for 1 s
        let curve: Vec<CurvePoint> = (0..50).map(|i| CurvePoint { t: i as f32 * 0.02, v: 60.0 + 0.3 * (i as f32).sin() }).collect();
        let fs = 0.01;
        // same note: copied verbatim
        let same = follow_pitch(&curve, &[sn(0.0, 1.0, 60)], 0.0, fs, 100);
        assert!((same[10].unwrap() - (60.0 + 0.3 * 5f32.sin())).abs() < 0.05);
        // +4 harmony: same contour, 4 semitones higher
        let up = follow_pitch(&curve, &[sn(0.0, 1.0, 64)], 0.0, fs, 100);
        assert!((up[10].unwrap() - same[10].unwrap() - 4.0).abs() < 1e-4);
        // note with no curve: model predicts
        let none = follow_pitch(&curve, &[sn(2.0, 1.0, 60)], 0.0, fs, 300);
        assert!(none.iter().all(|v| v.is_none()));
    }


    #[test]
    fn vowels_in_flow_and_block_style() {
        let mut v = HashSet::new();
        parse_vowels("symbols:\n- {symbol: aa, type: vowel}\n- {symbol: b, type: stop}\n", &mut v);
        parse_vowels("symbols:\n- symbol: en/ae\n  type: vowel\n- symbol: en/b\n  type: stop\n- symbol: SP\n  type: vowel\nentries:\n- grapheme: x\n  phonemes: [en/b]\n", &mut v);
        let mut got: Vec<_> = v.into_iter().collect();
        got.sort();
        assert_eq!(got, ["SP", "aa", "en/ae"]);
    }

    #[test]
    fn rule_based_pitch_curve() {
        let fs: f64 = 512.0 / 44100.0;
        // rest (10 fr), A4 0.7 s, C5 0.7 s, tail (8 fr)
        let nf = (0.7 / fs).round() as i64;
        let midi = [69.0, 69.0, 72.0, 72.0];
        let frames = [10, nf, nf, 8];
        let rest = [true, false, false, true];
        let p = rule_pitch(&midi, &frames, &rest, fs);
        assert_eq!(p.len() as i64, frames.iter().sum::<i64>());
        // at note start, before vibrato: exact pitch
        assert!((p[15] - 69.0).abs() < 1e-4);
        // note transition is gradual (portamento): halfway at the boundary
        let edge = (10 + nf) as usize;
        assert!(p[edge] > 69.5 && p[edge] < 71.5, "{}", p[edge]);
        // vibrato on the long note: oscillates around A4 within ±0.3 st
        let seg = &p[(10 + (0.45 / fs) as i64) as usize..(10 + (0.6 / fs) as i64) as usize];
        let (lo, hi) = seg.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(hi - lo > 0.2 && lo > 68.65 && hi < 69.35, "{lo}..{hi}");
    }

    use super::*;

    #[test]
    fn cumulative_frames_match_openutau() {
        // 3 durations of 1.5 frames -> boundaries at round(1.5+.5)=2, round(3+.5)=4 (even), round(4.5+.5)=5
        assert_eq!(durations_to_frames(&[1.5, 1.5, 1.5], 1.0), vec![2, 2, 1]);
    }

    #[test]
    fn fits_sum_and_removes_zeros() {
        assert_eq!(fit_duration_sum(vec![3, 4, 2], 10), vec![3, 4, 3]);
        assert_eq!(fit_duration_sum(vec![3, 4, 2], 6), vec![3, 3, 0]);
        let mut d = vec![5, 0, 1];
        fix_zero_durations(&mut d).unwrap();
        assert_eq!(d, vec![4, 1, 1]);
        // Three consecutive zeros: searches for donors beyond the immediate neighbor.
        let mut d3 = vec![8, 0, 0, 0, 10];
        fix_zero_durations(&mut d3).unwrap();
        assert_eq!(d3.iter().sum::<i64>(), 18);
        assert!(d3.iter().all(|&x| x >= 1));
    }

    #[test]
    fn yaml_bom_comments_and_quotes() {
        let y = Yaml {
            path: PathBuf::from("test.yaml"),
            text: "\u{feff}hop_size: 512 # samples\nname: 'Chiaki'\nspeakers:\n  # primary\n  - \"Standard\" # mode 0\n\n  - Soft\nother: 1\n".into(),
        };
        assert_eq!(y.get("hop_size").unwrap(), "512");
        assert_eq!(y.get("name").unwrap(), "Chiaki");
        assert_eq!(y.list_items("speakers").unwrap(), vec!["Standard", "Soft"]);
    }

    #[test]
    fn stretch_ends_at_target() {
        let s = stretch(&[1.0, 3.0], 0.5, 10.0);
        assert_eq!(s, vec![8.0, 8.5]);
    }

    #[test]
    fn blends_embeddings_linearly() {
        let embs = [vec![1.0f32, 0.0, 2.0], vec![0.0f32, 4.0, 6.0]];
        let mix = blend_embeddings(&[(0, 0.25), (1, 0.75)], |i| &embs[i]);
        assert_eq!(mix, vec![0.25, 3.0, 5.0]);
    }
}
