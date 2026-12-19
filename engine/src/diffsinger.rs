//! Cadena DiffSinger completa (8 modelos ONNX) para un voicebank estilo OpenUtau.
//!
//! Sigue las convenciones de OpenUtau (`OpenUtau.Core/DiffSinger`, MIT):
//! - Duración: 500 ms de relleno antes de cada frase; una "palabra" empieza en
//!   la vocal de una nota y las consonantes de ataque de la nota siguiente
//!   pertenecen a la palabra anterior. Las consonantes iniciales de la frase
//!   conservan su duración predicha; el resto se escala para que cada vocal
//!   caiga en el inicio de su nota.
//! - Render: 8 frames de SP al principio y al final, SP en los huecos.
//! - Idioma de SP/AP = 0. Pitch en MIDI; acústico y vocoder reciben f0 en Hz.
//! - Valores por defecto: expr 1, velocity 1, gender 0, depth = min(1, max_depth).
//!
//! Compila con la feature `onnx` (o `cuda` / `coreml`).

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
/// Pasos de difusión del acústico: borrador (edición en vivo) y calidad final (Render/Exportar).
const STEPS_ACOUSTIC: i64 = 20;
const STEPS_ACOUSTIC_FINAL: i64 = 50;
/// Pausa mínima entre frases para meter una respiración `AP` antes de la siguiente.
const BREATH_MIN_GAP_S: f64 = 0.28;
/// Duración de la respiración automática (se ajusta al hueco disponible).
const BREATH_MIN_S: f64 = 0.12;
const BREATH_MAX_S: f64 = 0.18;

/// Una nota lista para sintetizar. `phonemes: None` = nota de extensión ("+"):
/// continúa la palabra anterior (melisma o siguiente sílaba de la palabra).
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

/// Controles de timbre y expresión en tiempo de inferencia.
#[derive(Debug, Clone)]
pub struct SynthParams {
    pub gender: f32,
    pub velocity: f32,
    pub expr: f32,
    pub energy_offset: f32,
    pub breathiness_offset: f32,
    pub voicing_offset: f32,
    pub tension_offset: f32,
    /// Mezcla de speakers `(índice, peso)` normalizada; vacía = usa el speaker actual.
    pub speaker_weights: Vec<(usize, f32)>,
    /// Curvas continuas dibujadas en el piano roll (Fase 3).
    pub curves: Curves,
    /// 50 pasos de difusión acústica en vez de 20.
    pub final_quality: bool,
    /// Respiración `AP` automática antes de cada frase (si el banco tiene `AP`).
    pub breaths: bool,
    /// Micro-vibrato en notas largas, scoop de entrada y caída de energía al final de frase.
    pub humanize: bool,
    /// Cadena de pulido sobre la onda final (la aplica el motor tras RVC, ver `polish`).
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

/// Audio resultante. `start_s` = tiempo de la canción que corresponde a la
/// primera muestra (negativo si la consonante inicial empieza antes de t=0).
pub struct Rendered {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub start_s: f64,
    /// Curva de pitch predicha (MIDI), un valor por frame desde `start_s`.
    pub pitch_midi: Vec<f32>,
    pub frame_s: f64,
    /// Diagnóstico: (fonema, frames) del render.
    pub phones: Vec<(String, i64)>,
    /// Diagnóstico: (curva, mínimo, media, máximo) de las curvas de variance.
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

/// Metadatos inmutables de un voicebank (diccionario de fonemas, vocales y timing),
/// compartibles sin bloquear las sesiones ONNX durante el render.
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

    /// Traduce un símbolo con prefijo de idioma (`en/ah`, `hh`) al nombre que usa
    /// este banco: tal cual, sin prefijo (`ah`) o con él (`en/hh`).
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

    /// El símbolo es vocal (o SP/AP) según los diccionarios del banco.
    pub fn is_vowel(&self, symbol: &str) -> bool {
        self.vowels.contains(symbol)
    }

    /// Devuelve el primer símbolo candidato que exista en el banco.
    pub fn resolve_any(&self, candidates: &[&str]) -> Option<String> {
        candidates.iter().find_map(|c| self.resolve_symbol(c))
    }

    /// El banco tiene las 5 vocales españolas (`es/a..es/u`).
    pub fn supports_spanish(&self) -> bool {
        ["es/a", "es/e", "es/i", "es/o", "es/u"].iter().all(|s| self.phoneme_ids.contains_key(*s))
    }
}

pub struct Voicebank {
    _env: Environment,
    ling_dur: Session,
    dur: Session,
    /// Predictor de pitch opcional: sin él, la curva se genera de las notas (`rule_pitch`).
    pitch: Option<PitchStage>,
    /// Etapa de variance opcional: algunos bancos OpenUtau no traen `dsvariance/`.
    var: Option<VarianceStage>,
    acoustic: Session,
    vocoder: Session,
    /// Tabla del modelo acústico. Cada etapa puede numerar los mismos símbolos distinto.
    phoneme_ids: HashMap<String, i64>,
    ids_dur: HashMap<String, i64>,
    lang_ids: HashMap<String, i64>,
    vowels: HashSet<String>,
    /// Modos de voz (speakers) del banco, con el embed de cada etapa (vacío si es single-speaker sin embeds).
    speakers: Vec<Speaker>,
    /// Modo con el que se renderiza (`set_speaker`).
    current: usize,
    hid_dur: usize,
    hid_ac: usize,
    sample_rate: u32,
    hop: usize,
    depth: f32,
    pub name: String,
}

impl Voicebank {
    /// Carga un voicebank DiffSinger de OpenUtau (carpeta con `dsconfig.yaml`,
    /// `dsdur/`, `dspitch/`, opcionalmente `dsvariance/`, y el vocoder).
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
        // Cada etapa puede tener su propio tamaño oculto (Nishiren: 256 en dur/pitch/variance).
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
        // Solo se usa si el modelo acústico tiene la entrada `depth`.
        let max_depth: f32 = match cfg.get("max_depth") {
            Ok(v) => v.parse()?,
            Err(_) => 1.0,
        };
        ensure!(
            cfg_voc.get("sample_rate")?.parse::<u32>()? == sample_rate
                && cfg_voc.get("hop_size")?.parse::<usize>()? == hop,
            "el vocoder no usa el mismo sample_rate/hop que el modelo acústico"
        );

        // Tokens de fonema e ids de idioma (languages.json es opcional en bancos monolingües).
        let phoneme_ids = read_phoneme_map(&root.join(cfg.get("phonemes")?))?;
        let lang_ids = match cfg.get("languages") {
            Ok(rel) => read_json_map(&root.join(rel))?,
            Err(_) => HashMap::new(),
        };
        // Mismos símbolos en todas las etapas; los ids pueden cambiar (Nishiren: dspitch).
        let stage_ids = |dir: &Path, c: &Yaml| -> Result<HashMap<String, i64>> {
            let ids = read_phoneme_map(&dir.join(c.get("phonemes")?))?;
            ensure!(
                ids.len() == phoneme_ids.len() && ids.keys().all(|k| phoneme_ids.contains_key(k)),
                "{} tiene otros símbolos que el modelo acústico",
                dir.display()
            );
            if !lang_ids.is_empty() {
                if let Ok(l) = c.get("languages") {
                    ensure!(read_json_map(&dir.join(l))? == lang_ids, "ids de idioma distintos en {}", dir.display());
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

        // Tipos de fonema (vocal o no) de los diccionarios de `dsdur/` (y de la raíz si los hay).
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
        // En bancos antiguos SP/AP pueden estar en phonemes.json pero omitidos en dsdict.
        for special in ["SP", "AP"] {
            if phoneme_ids.contains_key(special) {
                vowels.insert(special.to_string());
            }
        }
        ensure!(vowels.contains("SP"), "el voicebank no tiene el fonema SP");
        ensure!(vowels.len() > 2, "{}: los dsdict no marcan ninguna vocal (solo SP/AP)", root.display());
        tracing::info!("{}: {} vocales en los dsdict", root.display(), vowels.len());

        // Modos de voz (opcional: los bancos de un solo hablante pueden no tener `speakers`).
        let base = |item: &str| item.rsplit('/').next().unwrap_or(item).to_string();
        let embed = |dir: &Path, c: &Yaml, name: &str, size: usize| -> Result<Vec<f32>> {
            let item = c
                .list_items("speakers")?
                .into_iter()
                .find(|i| base(i) == name)
                .ok_or_else(|| anyhow!("{} no tiene el speaker {name:?}", dir.display()))?;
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

    /// Falla al cargar si algún modelo pide una entrada que el motor no da, para que el
    /// banco se salte al arrancar con el motivo en vez de fallar en cada render.
    /// Las listas reflejan lo que ofrece `synthesize_with`; `run` vuelve a comprobarlo.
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
                    "el modelo {stage} pide la entrada {name:?}, que el motor no sabe dar"
                );
            }
        }
        Ok(())
    }

    /// Nombres de los modos de voz, en el orden de `dsconfig.yaml` (vacío si es single-speaker sin embeds).
    pub fn speaker_names(&self) -> Vec<String> {
        self.speakers.iter().map(|s| s.name.clone()).collect()
    }

    /// Elige el modo de voz de los siguientes renders.
    pub fn set_speaker(&mut self, index: usize) -> Result<()> {
        if self.speakers.is_empty() {
            ensure!(index == 0, "speaker {index} fuera de rango (banco de un solo hablante)");
            self.current = 0;
            return Ok(());
        }
        ensure!(index < self.speakers.len(), "speaker {index} fuera de rango");
        self.current = index;
        Ok(())
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// El símbolo existe en todas las etapas que lo tokenizan (acústico, pitch, variance).
    fn knows_phoneme(&self, sym: &str) -> bool {
        self.phoneme_ids.contains_key(sym)
            && self.pitch.as_ref().is_none_or(|p| p.ids.contains_key(sym))
            && self.var.as_ref().is_none_or(|v| v.ids.contains_key(sym))
    }

    pub fn frame_s(&self) -> f64 {
        self.hop as f64 / self.sample_rate as f64
    }

    /// Copia de los metadatos inmutables del banco (fonemas, vocales, speakers, sample_rate/hop).
    pub fn meta(&self) -> VoiceMeta {
        VoiceMeta {
            phoneme_ids: self.phoneme_ids.clone(),
            vowels: self.vowels.clone(),
            speaker_names: self.speaker_names(),
            sample_rate: self.sample_rate,
            hop: self.hop,
        }
    }

    /// Traduce un símbolo con prefijo de idioma (`en/ah`, `hh`) al nombre que usa
    /// este banco: tal cual, sin prefijo (`ah`) o con él (`en/hh`).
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

    /// El banco tiene todos los fonemas ingleses de CMUdict (con o sin prefijo `en/`).
    pub fn supports_english(&self) -> bool {
        const ARPABET: [&str; 39] = [
            "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh", "er", "ey", "f", "g", "hh", "ih", "iy",
            "jh", "k", "l", "m", "n", "ng", "ow", "oy", "p", "r", "s", "sh", "t", "th", "uh", "uw", "v", "w", "y",
            "z", "zh",
        ];
        ARPABET.iter().all(|p| self.resolve_symbol(&format!("en/{p}")).is_some())
    }

    /// El símbolo es vocal (o SP/AP) según los diccionarios del banco.
    pub fn is_vowel(&self, symbol: &str) -> bool {
        self.vowels.contains(symbol)
    }

    /// Comprueba que todos los fonemas existen en el banco.
    pub fn check_phonemes(&self, phonemes: &[String]) -> Result<()> {
        for p in phonemes {
            if !self.phoneme_ids.contains_key(p) {
                bail!("el voicebank no tiene el fonema {p:?}");
            }
        }
        Ok(())
    }

    /// Notas -> audio con parámetros por defecto.
    pub fn synthesize(&mut self, notes: &[SynthNote]) -> Result<Rendered> {
        self.synthesize_with(notes, &SynthParams::default())
    }

    /// Notas -> audio con controles de timbre/expresión y mezcla de speakers.
    /// Las notas deben estar ordenadas y no solaparse.
    pub fn synthesize_with(&mut self, notes: &[SynthNote], params: &SynthParams) -> Result<Rendered> {
        ensure!(!notes.is_empty(), "no hay notas");
        for n in notes {
            ensure!(
                n.start.is_finite() && n.duration.is_finite() && n.duration > 0.0,
                "nota con tiempo o duración inválidos en t={}",
                n.start
            );
            ensure!(n.midi <= 127, "nota MIDI fuera de rango: {}", n.midi);
        }
        for w in notes.windows(2) {
            ensure!(w[1].start + 1e-6 >= w[0].end(), "notas solapadas en t={:.3}", w[1].start);
        }
        ensure!(notes[0].phonemes.is_some(), "la primera nota no puede ser una extensión (+)");

        // Embeddings mezclados por etapa (o None si el banco es single-speaker sin embeds).
        let (emb_dur, emb_pitch, emb_var, emb_ac) = self.resolve_embeds(&params.speaker_weights)?;

        // 1) Duraciones por frase (una frase = notas seguidas sin silencio).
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
                "una frase no puede empezar con una extensión (+) en t={:.3}",
                notes[i].start
            );
            phones.extend(self.phrase_phones(&notes[i..j], prev_phrase_end, emb_dur.as_deref())?);
            prev_phrase_end = Some(notes[j - 1].end());
            i = j;
        }

        // 2) Línea de tiempo del render: SP de cabeza, fonemas (+SP en huecos), SP de cola.
        //    Con respiraciones: AP al final de cada hueco largo y antes de la primera frase.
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
                // la consonante de la frase siguiente se come el final de la anterior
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

        // 3) Notas para el predictor de pitch (relleno, huecos y cola como en OpenUtau).
        let (note_midi, note_dur, note_rest) = note_timeline(notes, start_s, fs, n_frames);
        ensure!(note_dur.iter().sum::<i64>() == n_frames, "note_dur no suma F");

        // 4) Pitch: predicho por el modelo del banco o, si no trae, generado de las notas.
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
                    "pitch" => tensor(vec![1, n_frames], vec![60f32; f])?,
                    "expr" => tensor(vec![1, n_frames], vec![params.expr; f])?,
                    "retake" => tensor(vec![1, n_frames], vec![true; f])?,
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

        // Expresión por nota + curva continua sobre el pitch: pitch_cents y vibrato (~5,5 Hz con rampa de 80 ms).
        let mut pitch_midi = pitch_midi;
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

        // 5) Variance (opcional): curvas predichas + offsets de expresión globales y por nota.
        let (mut energy, mut breathiness, voicing, mut tension, curves) = if let Some(var_stage) = &mut self.var {
            let tok_var = tokenize(&var_stage.ids, segs.iter().map(|s| s.0.as_str()))?;
            let n_var = var_stage.model.outputs().iter().filter(|o| o.name().ends_with("_pred")).count();
            ensure!(n_var > 0, "el modelo de variance no predice ninguna curva");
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
            // Curvas que el banco no predice quedan en 0 + offset (y si el acústico no las pide, se ignoran).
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

        // Offsets por nota y curvas continuas sobre aire, intensidad y tensión.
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

        // 6) Acústico -> mel.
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
            let mel_val = out.get("mel").ok_or_else(|| anyhow!("el modelo acústico no devolvió mel"))?;
            let (shape, data) = mel_val.try_extract_tensor::<f32>()?;
            (shape.to_vec(), data.to_vec())
        };
        drop(out);
        ensure!(mel_shape.len() == 3 && mel_shape[1] == n_frames, "forma de mel inesperada: {mel_shape:?}");

        // 7) Vocoder -> onda.
        let out = run(&mut self.vocoder, feed![
            "mel" => tensor(mel_shape.clone(), mel)?,
            "f0" => tensor(vec![1, n_frames], f0)?,
        ])?;
        let mut samples = extract::<f32>(&out, "waveform", f * self.hop)?;
        drop(out);
        ensure!(samples.iter().all(|x| x.is_finite()), "el vocoder devolvió NaN/inf");

        // Atenuación de volumen por nota con suavizado de ~10 ms para evitar clics.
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

    /// Embeddings mezclados por etapa según `speaker_weights` (o `self.current` si está vacío).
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
                ensure!(idx < self.speakers.len(), "speaker {idx} fuera de rango");
                ensure!(w.is_finite() && w >= 0.0, "peso de speaker inválido: {w}");
                sum += w;
            }
            ensure!(sum > 0.0, "la mezcla de speakers suma 0");
            weights.iter().map(|&(idx, w)| (idx, w / sum)).collect()
        };
        let dur = blend_embeddings(&active, |i| &self.speakers[i].dur);
        let pitch = self.pitch.as_ref().map(|_| blend_embeddings(&active, |i| &self.speakers[i].pitch));
        let var = self.var.as_ref().map(|_| blend_embeddings(&active, |i| &self.speakers[i].var));
        let ac = blend_embeddings(&active, |i| &self.speakers[i].acoustic);
        Ok((Some(dur), pitch, var, Some(ac)))
    }

    /// Duraciones de una frase: modelo de duración + alineado a las notas.
    /// Si `prev_phrase_end` es `Some`, comprime las consonantes iniciales para que
    /// no invadan la frase anterior (evitando desalinear los fonemas del pitch).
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
            let symbols = notes[i].phonemes.clone().ok_or_else(|| anyhow!("extensión sin palabra"))?;
            ensure!(!symbols.is_empty(), "nota sin fonemas en t={:.3}", notes[i].start);
            self.check_phonemes(&symbols)?;
            let mut j = i + 1;
            while j < notes.len() && notes[j].phonemes.is_none() {
                j += 1;
            }
            let word_notes = &notes[i..j];
            // Cada vocal empieza una nota de la palabra; si no hay vocales, el primer fonema.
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

        // Alineado: puntos (índice de fonema, tiempo) en el inicio de cada palabra tras la cabeza.
        let mut align: Vec<(usize, f64)> = Vec::new();
        let mut acc = 0;
        for k in 0..words.len() {
            acc += words[k].phonemes.len();
            align.push((acc, if k + 1 < words.len() { words[k + 1].pos } else { end_pos }));
        }
        let mut starts: Vec<f64> = Vec::with_capacity(t);
        starts.push(words[0].pos); // el SP de cabeza no se usa en el render
        // Consonantes iniciales: conservan la duración predicha y terminan en la primera nota,
        // salvo que haya una frase previa cerca: en ese caso se comprimen para caber en el hueco.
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
        ensure!(starts.len() == t, "alineado: {} posiciones para {t} fonemas", starts.len());

        Ok((1..t)
            .map(|k| Phone {
                symbol: symbols[k].to_string(),
                start: starts[k],
                end: if k + 1 < t { starts[k + 1] } else { end_pos },
            })
            .collect())
    }

    /// `en/ah` -> id de `en`; sin prefijo (SP, AP, hh...) -> 0.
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

/// Interpolación lineal de una curva continua ordenada por `t` (0.0 fuera del rango).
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

/// Nota que cubre el instante `t_s` (notas ordenadas por `start`).
fn note_at(notes: &[SynthNote], t_s: f64) -> Option<&SynthNote> {
    let idx = notes.partition_point(|n| n.start <= t_s);
    if idx == 0 {
        return None;
    }
    let n = &notes[idx - 1];
    (t_s < n.end()).then_some(n)
}

/// Combinación lineal de embeddings de hablante (ya con pesos normalizados).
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

/// Timeline de notas para el pitch: cabeza, huecos y cola son "descansos" que
/// toman el tono de la nota vecina (no se usa note_rest en este banco).
/// Devuelve (midi, frames, es_silencio) por nota; `note_rest` solo lo piden algunos bancos.
fn note_timeline(notes: &[SynthNote], start_s: f64, fs: f64, n_frames: i64) -> (Vec<f32>, Vec<i64>, Vec<bool>) {
    let mut durs = vec![(notes[0].start - start_s).max(0.0)];
    let mut midis = vec![notes[0].midi as f32];
    let mut rests = vec![true];
    let mut prev_end = notes[0].start;
    for n in notes {
        let gap = n.start - prev_end;
        if gap > 0.0 {
            durs.push(gap);
            midis.push(midis[midis.len() - 1]); // el hueco sigue en el tono de la nota anterior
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

/// Curva de pitch (MIDI por frame) sin modelo: la nota de cada tramo, con portamento
/// entre notas seguidas y vibrato en las notas largas, como haría un editor a mano.
/// Los descansos toman el tono de la nota vecina (ya viene así de `note_timeline`).
pub fn rule_pitch(note_midi: &[f32], note_frames: &[i64], note_rest: &[bool], frame_s: f64) -> Vec<f32> {
    const GLIDE_S: f64 = 0.07; // portamento total, centrado en el cambio de nota
    const VIB_DELAY_S: f64 = 0.28;
    const VIB_FADE_S: f64 = 0.25;
    const VIB_RATE_HZ: f64 = 5.5;
    const VIB_DEPTH: f64 = 0.28; // semitonos (pico)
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
                    // se apaga al final de la nota para enlazar limpio con la siguiente
                    let tail = ((dur_s - t) / 0.08).clamp(0.0, 1.0);
                    p += VIB_DEPTH * fade * tail * (2.0 * std::f64::consts::PI * VIB_RATE_HZ * tv).sin();
                }
            }
            out.push(p as f32);
        }
    }
    // Portamento: suaviza cada salto entre tramos con una rampa coseno.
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
            // conserva el vibrato que hubiera, sobre la nota de destino o de origen
            let own = if i < edge { a } else { b } as f64;
            let idx = i as usize;
            out[idx] = (base + (out[idx] as f64 - own)) as f32;
        }
    }
    out
}

/// ms -> frames con redondeo acumulado, como el entrenamiento de DiffSinger:
/// round(cumsum / frame + 0.5), redondeo al par.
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

/// Ajusta la última duración para que la suma sea exactamente `total`.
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

/// Ningún fonema puede durar 0 frames: le presta 1 frame el vecino más cercano con >1 frame.
fn fix_zero_durations(d: &mut [i64]) -> Result<()> {
    for k in 0..d.len() {
        if d[k] == 0 {
            let donor = (1..d.len())
                .find_map(|dist| {
                    let left = k.checked_sub(dist).filter(|&j| d[j] > 1);
                    let right = (k + dist < d.len()).then_some(k + dist).filter(|&j| d[j] > 1);
                    [left, right].into_iter().flatten().max_by_key(|&j| d[j])
                })
                .ok_or_else(|| anyhow!("fonema de 0 frames sin vecino que preste"))?;
            d[donor] -= 1;
            d[k] = 1;
        }
    }
    Ok(())
}

/// Escala `source` (en frames) por `ratio` y lo coloca terminando en `end`;
/// devuelve el inicio de cada elemento.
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
    symbols.map(|s| ids.get(s).copied().ok_or_else(|| anyhow!("fonema desconocido {s:?}"))).collect()
}

/// Entradas con nombre, para `run`.
macro_rules! feed {
    ($($k:literal => $v:expr),* $(,)?) => {
        vec![$(($k, $v.into_dyn())),*]
    };
}
use feed;

/// Ejecuta un modelo pasándole solo las entradas que declara. Así un mismo
/// código sirve para bancos con entradas distintas (depth, voicing, word_div...).
/// Si el modelo pide una entrada que el motor no ofrece, falla con su nombre.
fn run<'s>(
    session: &'s mut Session,
    offered: Vec<(&'static str, ort::value::DynValue)>,
) -> Result<ort::session::SessionOutputs<'s>> {
    let declared: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
    for d in &declared {
        ensure!(offered.iter().any(|(n, _)| n == d), "el modelo pide la entrada {d:?}, que el motor no sabe dar");
    }
    let feed: Vec<(&str, ort::value::DynValue)> =
        offered.into_iter().filter(|(n, _)| declared.iter().any(|d| d == n)).collect();
    Ok(session.run(feed)?)
}

/// Carpeta del vocoder: la que nombra `dsconfig.yaml` (CHiAKi: `dsvocoder`) o, si el
/// nombre es el del vocoder y no una carpeta (Nishiren: `gda_pc-hifigan`), `dsvocoder/`.
fn find_vocoder(root: &Path, name: &str) -> Result<PathBuf> {
    for dir in [root.join(name), root.join("dsvocoder")] {
        if dir.join("vocoder.yaml").is_file() {
            return Ok(dir);
        }
    }
    // Bancos que cuentan con un vocoder de OpenUtau instalado aparte: se usa uno compatible
    // (misma frecuencia y hop; se comprueba al cargar).
    if let Some(dir) = std::env::var_os("VOCALSYNTH_FALLBACK_VOCODER").map(PathBuf::from) {
        if dir.join("vocoder.yaml").is_file() {
            tracing::info!("{}: vocoder {name:?} no incluido; uso {}", root.display(), dir.display());
            return Ok(dir);
        }
    }
    bail!("no encuentro el vocoder {name:?} (ni {name}/vocoder.yaml ni dsvocoder/vocoder.yaml; VOCALSYNTH_FALLBACK_VOCODER sirve de reserva)")
}

fn tensor<T>(shape: Vec<i64>, data: Vec<T>) -> Result<Tensor<T>>
where
    T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static,
{
    let expected: i64 = shape.iter().product();
    ensure!(expected as usize == data.len(), "tensor {shape:?} con {} datos", data.len());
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
    let value = out.get(name).ok_or_else(|| anyhow!("el modelo no devolvió {name}"))?;
    let (_, data) = value.try_extract_tensor::<T>()?;
    ensure!(data.len() == expected, "{name}: {} valores, se esperaban {expected}", data.len());
    Ok(data.to_vec())
}

/// Entorno ONNX Runtime compartido en todo el proceso (usado por DiffSinger y RVC).
pub fn shared_env() -> Result<Environment> {
    make_env()
}

/// ONNX Runtime admite un solo entorno por proceso: se crea la primera vez y
/// todos los voicebanks lo comparten.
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
    builder.build().context("inicializar ONNX Runtime")
}

fn open_session(env: &Environment, path: &Path) -> Result<Session> {
    Session::builder(env)?
        .commit_from_file(path)
        .with_context(|| format!("cargar {}", path.display()))
}

/// Tabla de fonemas: `phonemes.json` (símbolo -> id) o, en bancos antiguos,
/// `phonemes.txt` (un símbolo por línea; el id es el número de línea).
fn read_phoneme_map(path: &Path) -> Result<HashMap<String, i64>> {
    if path.extension().and_then(|e| e.to_str()) == Some("txt") {
        let text = std::fs::read_to_string(path).with_context(|| format!("leer {}", path.display()))?;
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
    let text = std::fs::read_to_string(path).with_context(|| format!("leer {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("JSON inválido en {}", path.display()))
}

/// Embedding de hablante: `hidden` floats en little-endian.
fn read_embed(path: &Path, hidden: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("leer {}", path.display()))?;
    ensure!(bytes.len() == hidden * 4, "{}: {} bytes, se esperaban {}", path.display(), bytes.len(), hidden * 4);
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Lee las líneas `- {symbol: X, type: vowel}` de un dsdict (tolera comillas, BOM y orden).
fn read_vowels(path: &Path, vowels: &mut HashSet<String>) -> Result<()> {
    parse_vowels(&std::fs::read_to_string(path)?, vowels);
    Ok(())
}

/// Vocales de un dsdict, en estilo de flujo (`- {symbol: aa, type: vowel}`) o de bloque
/// (`- symbol: aa` + `  type: vowel` en la línea siguiente).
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
            // clave de primer nivel (`symbols:`, `entries:`): cierra el elemento abierto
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

/// Quita comentarios YAML inline (`# ...` fuera de comillas) y comillas exteriores (`"` o `'`).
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

/// Nombre del banco: `name` de character.yaml o, si no está, `name=` de character.txt.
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

/// Lector mínimo de YAML: claves de primer nivel `clave: valor` y listas
/// `clave:\n- valor`. Tolera BOM UTF-8, comentarios inline y comillas simples/dobles.
struct Yaml {
    path: PathBuf,
    text: String,
}

impl Yaml {
    fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("leer {}", path.display()))?;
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
            .ok_or_else(|| anyhow!("falta `{key}` en {}", self.path.display()))
    }

    /// Elementos `- valor` de una lista de primer nivel.
    fn list_items(&self, key: &str) -> Result<Vec<&str>> {
        let header = format!("{key}:");
        let mut lines = self.text.lines().skip_while(|l| {
            let l = l.trim_start_matches('\u{feff}');
            clean_yaml_scalar(l) != header && l.trim_end() != header
        });
        if lines.next().is_none() {
            bail!("falta la lista `{key}` en {}", self.path.display());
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

/// Frases: rangos `[i, j)` de notas seguidas sin silencio (hueco < un frame).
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

/// Humanización del pitch (semitonos sobre la curva MIDI por frame):
/// - scoop de entrada: la primera nota de cada frase entra ~0,4 st por debajo y sube en ~90 ms;
/// - micro-vibrato en notas ≥ 0,45 s que no tienen vibrato propio: crece desde 0 tras 0,2 s
///   hasta ±0,12 st a 5,3 Hz, y se apaga en los últimos 60 ms.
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
            // fase distinta por frase para que no suenen todas iguales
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

/// Caída suave de energía al final de cada frase (hasta −4 dB en el último 35 % de la
/// última nota, como máximo 0,3 s), para que las frases no terminen "a plomo".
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
            // curva suave (coseno) de 1 a `floor`
            let g = 1.0 + (floor - 1.0) * (0.5 - 0.5 * (std::f32::consts::PI * x).cos());
            *s *= g;
        }
    }
}

/// Biquad (RBJ) en forma directa II transpuesta.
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

/// Cadena de pulido suave para la voz:
/// 1. HPF a 85 Hz (quita retumbe y ruido grave del vocoder);
/// 2. −2,5 dB en 6 kHz (Q 0,9) para suavizar la estridencia de 5–7 kHz;
/// 3. compresor ligero (umbral −18 dBFS, 2,5:1, ataque 8 ms, relajación 120 ms, +2 dB);
/// 4. sala mínima: unas pocas reflexiones tempranas filtradas (≈10 % húmedo);
/// 5. techo de pico a −1 dBFS.
pub fn polish(samples: &mut [f32], sr: f32) {
    if samples.is_empty() || sr < 8_000.0 {
        return;
    }
    let mut hpf = Biquad::highpass(sr, 85.0, 0.707);
    let mut deharsh = Biquad::peaking(sr, 6_000.0, 0.9, -2.5);
    for s in samples.iter_mut() {
        *s = deharsh.process(hpf.process(*s));
    }

    // compresor (detector de pico con ataque/relajación)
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

    // sala mínima: reflexiones tempranas con paso bajo de un polo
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

    // techo de pico a −1 dBFS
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

    #[test]
    fn vocales_en_flujo_y_en_bloque() {
        let mut v = HashSet::new();
        parse_vowels("symbols:\n- {symbol: aa, type: vowel}\n- {symbol: b, type: stop}\n", &mut v);
        parse_vowels("symbols:\n- symbol: en/ae\n  type: vowel\n- symbol: en/b\n  type: stop\n- symbol: SP\n  type: vowel\nentries:\n- grapheme: x\n  phonemes: [en/b]\n", &mut v);
        let mut got: Vec<_> = v.into_iter().collect();
        got.sort();
        assert_eq!(got, ["SP", "aa", "en/ae"]);
    }

    #[test]
    fn curva_de_pitch_sin_modelo() {
        let fs: f64 = 512.0 / 44100.0;
        // descanso (10 fr), A4 0,7 s, C5 0,7 s, cola (8 fr)
        let nf = (0.7 / fs).round() as i64;
        let midi = [69.0, 69.0, 72.0, 72.0];
        let frames = [10, nf, nf, 8];
        let rest = [true, false, false, true];
        let p = rule_pitch(&midi, &frames, &rest, fs);
        assert_eq!(p.len() as i64, frames.iter().sum::<i64>());
        // al principio de la nota, sin vibrato: el tono exacto
        assert!((p[15] - 69.0).abs() < 1e-4);
        // el cambio de nota es gradual (portamento): en la frontera, a medio camino
        let edge = (10 + nf) as usize;
        assert!(p[edge] > 69.5 && p[edge] < 71.5, "{}", p[edge]);
        // vibrato en la nota larga: oscila alrededor de A4 sin pasar de ±0,3 st
        let seg = &p[(10 + (0.45 / fs) as i64) as usize..(10 + (0.6 / fs) as i64) as usize];
        let (lo, hi) = seg.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(hi - lo > 0.2 && lo > 68.65 && hi < 69.35, "{lo}..{hi}");
    }

    use super::*;

    #[test]
    fn frames_acumulados_como_openutau() {
        // 3 duraciones de 1,5 frames -> límites en round(1.5+.5)=2, round(3+.5)=4 (par), round(4.5+.5)=5
        assert_eq!(durations_to_frames(&[1.5, 1.5, 1.5], 1.0), vec![2, 2, 1]);
    }

    #[test]
    fn ajusta_suma_y_quita_ceros() {
        assert_eq!(fit_duration_sum(vec![3, 4, 2], 10), vec![3, 4, 3]);
        assert_eq!(fit_duration_sum(vec![3, 4, 2], 6), vec![3, 3, 0]);
        let mut d = vec![5, 0, 1];
        fix_zero_durations(&mut d).unwrap();
        assert_eq!(d, vec![4, 1, 1]);
        // Tres ceros seguidos: busca donantes más allá del vecino inmediato.
        let mut d3 = vec![8, 0, 0, 0, 10];
        fix_zero_durations(&mut d3).unwrap();
        assert_eq!(d3.iter().sum::<i64>(), 18);
        assert!(d3.iter().all(|&x| x >= 1));
    }

    #[test]
    fn yaml_bom_comentarios_y_comillas() {
        let y = Yaml {
            path: PathBuf::from("test.yaml"),
            text: "\u{feff}hop_size: 512 # samples\nname: 'Chiaki'\nspeakers:\n  # principal\n  - \"Standard\" # modo 0\n\n  - Soft\nother: 1\n".into(),
        };
        assert_eq!(y.get("hop_size").unwrap(), "512");
        assert_eq!(y.get("name").unwrap(), "Chiaki");
        assert_eq!(y.list_items("speakers").unwrap(), vec!["Standard", "Soft"]);
    }

    #[test]
    fn stretch_termina_en_end() {
        let s = stretch(&[1.0, 3.0], 0.5, 10.0);
        assert_eq!(s, vec![8.0, 8.5]);
    }

    #[test]
    fn mezcla_embeddings_lineal() {
        let embs = [vec![1.0f32, 0.0, 2.0], vec![0.0f32, 4.0, 6.0]];
        let mix = blend_embeddings(&[(0, 0.25), (1, 0.75)], |i| &embs[i]);
        assert_eq!(mix, vec![0.25, 3.0, 5.0]);
    }
}
