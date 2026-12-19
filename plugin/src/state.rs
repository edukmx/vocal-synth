//! Lo que el plugin guarda en el proyecto (o en la sesión standalone): el MIDI
//! cargado, las pistas vocales en paralelo (duetos, acordes, coros), sus elecciones
//! de cantante/timbre y la letra. Nunca la clave del motor.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use vocalsynth_shared::api::{Curves, Expression, NoteExpr};
use vocalsynth_shared::midi::{self, MidiNote, MidiSong};
use vocalsynth_shared::song::{lines_to_lyrics, lyrics_to_lines};

pub const DEFAULT_URL: &str = "http://127.0.0.1:8080";

pub const STYLES: &[&str] = &[
    "techno",
    "melodic techno",
    "house",
    "deep house",
    "tech house",
    "progressive house",
    "afro house",
    "trance",
    "drum and bass",
    "synthwave",
    "pop",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct NoteS {
    /// Segundos al tempo de referencia (`ref_bpm`).
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
    #[serde(default)]
    pub expr: NoteExpr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartS {
    pub label: String,
    pub polyphony: usize,
    pub notes: Vec<NoteS>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MidiS {
    pub path: String,
    /// Tempo del fichero (el primero, si cambia).
    pub bpm: f64,
    pub tempo_changes: bool,
    pub parts: Vec<PartS>,
}

/// Una pista vocal independiente (para duetos, acordes vocales, armonías y coros).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VocalTrack {
    pub id: u64,
    pub name: String,
    pub voice: String,
    /// Idioma de canto de la pista ("en" o "es").
    pub language: String,
    pub expression: Expression,
    /// Curvas continuas dibujadas en el piano roll (Fase 3).
    pub curves: Curves,
    pub notes: Vec<NoteS>,
    pub lyrics: String,
    /// Volumen relativo de la pista (0.0..=1.5, por defecto 1.0).
    pub volume: f32,
    /// Panorama estéreo (-1.0 izquierda, 0.0 centro, +1.0 derecha).
    pub pan: f32,
    pub muted: bool,
    pub solo: bool,
}

impl Default for VocalTrack {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Voz 1".into(),
            voice: String::new(),
            language: "en".into(),
            expression: Expression::default(),
            curves: Curves::default(),
            notes: Vec::new(),
            lyrics: String::new(),
            volume: 1.0,
            pan: 0.0,
            muted: false,
            solo: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SongState {
    pub engine_url: String,
    /// Campos legacy (se migran automáticamente a `tracks[0]` al cargar proyectos antiguos).
    pub voice: String,
    pub midi_path: String,
    pub midi: Option<MidiS>,
    /// Índices 0-based en `midi.parts`.
    pub melody_part: usize,
    pub chords_part: Option<usize>,
    /// Cerrar huecos menores que una semicorchea (legato humanizado).
    pub close_gaps: bool,
    /// Tempo al que se canta (por defecto el del MIDI).
    pub bpm: f64,
    pub style: String,
    pub theme: String,
    /// Campo legacy (se migra a `tracks[0].lyrics`).
    pub lyrics: String,
    pub key: Option<String>,
    /// Acordes detectados por el motor: (inicio, fin, nombre) en segundos al tempo de la letra.
    pub chord_spans: Vec<(f64, f64, String)>,
    /// Campo legacy (se migra a `tracks[0].expression`).
    pub expression: Expression,
    /// Pistas vocales en paralelo (duetos, acordes, coros). Siempre hay al menos 1 tras `ensure_tracks()`.
    pub tracks: Vec<VocalTrack>,
    /// Índice de la pista activa en el piano roll y panel lateral.
    pub active_track: usize,
    next_track_id: u64,
    /// Contador interno para reencuadrar la cámara solo al cargar un MIDI o cambiar de parte.
    #[serde(skip)]
    pub view_epoch: u64,
    /// Ruta del proyecto `.vsp` actualmente abierto/guardado (no se serializa dentro del fichero).
    #[serde(skip)]
    pub project_path: Option<PathBuf>,
}

impl Default for SongState {
    fn default() -> Self {
        Self {
            engine_url: DEFAULT_URL.into(),
            voice: String::new(),
            midi_path: String::new(),
            midi: None,
            melody_part: 0,
            chords_part: None,
            close_gaps: true,
            bpm: 120.0,
            style: "melodic techno".into(),
            theme: String::new(),
            lyrics: String::new(),
            key: None,
            chord_spans: Vec::new(),
            expression: Expression::default(),
            tracks: vec![VocalTrack::default()],
            active_track: 0,
            next_track_id: 2,
            view_epoch: 0,
            project_path: None,
        }
    }
}

fn to_s(n: &MidiNote) -> NoteS {
    NoteS { start: n.start, duration: n.duration, midi: n.midi, expr: NoteExpr::default() }
}

fn from_s(n: &NoteS, scale: f64) -> MidiNote {
    MidiNote { start: n.start * scale, duration: n.duration * scale, midi: n.midi }
}

impl SongState {
    /// Garantiza que hay al menos una pista y migra campos legacy de sesiones antiguas.
    pub fn ensure_tracks(&mut self) {
        if self.tracks.is_empty() {
            let notes = self
                .midi
                .as_ref()
                .and_then(|m| m.parts.get(self.melody_part))
                .map(|p| p.notes.clone())
                .unwrap_or_default();
            self.tracks.push(VocalTrack {
                id: 1,
                name: "Voz 1".into(),
                voice: self.voice.clone(),
                language: "en".into(),
                expression: self.expression.clone(),
                curves: Curves::default(),
                notes,
                lyrics: self.lyrics.clone(),
                volume: 1.0,
                pan: 0.0,
                muted: false,
                solo: false,
            });
            self.active_track = 0;
            self.next_track_id = 2;
        } else if self.tracks.len() == 1
            && self.tracks[0].voice.is_empty()
            && self.tracks[0].notes.is_empty()
            && (!self.voice.is_empty() || !self.lyrics.is_empty())
        {
            // Migración de sesiones guardadas antes de `tracks`.
            self.tracks[0].voice = self.voice.clone();
            self.tracks[0].lyrics = self.lyrics.clone();
            self.tracks[0].expression = self.expression.clone();
            if let Some(notes) = self.midi.as_ref().and_then(|m| m.parts.get(self.melody_part)).map(|p| p.notes.clone()) {
                self.tracks[0].notes = notes;
            }
        }
        let max_id = self.tracks.iter().map(|t| t.id).max().unwrap_or(0);
        if self.next_track_id <= max_id {
            self.next_track_id = max_id + 1;
        }
        if self.active_track >= self.tracks.len() {
            self.active_track = self.tracks.len() - 1;
        }
    }

    pub fn active(&self) -> &VocalTrack {
        &self.tracks[self.active_track.min(self.tracks.len().saturating_sub(1))]
    }

    pub fn active_mut(&mut self) -> &mut VocalTrack {
        self.ensure_tracks();
        let idx = self.active_track;
        &mut self.tracks[idx]
    }

    /// Añade una pista vocal vacía en paralelo y la activa.
    pub fn add_track(&mut self, name: impl Into<String>, voice: impl Into<String>) -> usize {
        self.ensure_tracks();
        let id = self.next_track_id;
        self.next_track_id += 1;
        self.tracks.push(VocalTrack {
            id,
            name: name.into(),
            voice: voice.into(),
            ..VocalTrack::default()
        });
        self.active_track = self.tracks.len() - 1;
        self.active_track
    }

    /// Duplica la pista `src` transportada `semitones` (para acordes vocales, armonías y coros).
    pub fn duplicate_track_transposed(
        &mut self,
        src: usize,
        semitones: i8,
        name: impl Into<String>,
        pan: f32,
        gender_delta: f32,
    ) -> usize {
        self.ensure_tracks();
        let src_t = self.tracks[src.min(self.tracks.len() - 1)].clone();
        let id = self.next_track_id;
        self.next_track_id += 1;
        let notes: Vec<NoteS> = src_t
            .notes
            .iter()
            .map(|n| NoteS {
                midi: (n.midi as i16 + semitones as i16).clamp(24, 108) as u8,
                ..*n
            })
            .collect();
        let mut expression = src_t.expression;
        expression.gender = (expression.gender + gender_delta).clamp(-1.0, 1.0);
        self.tracks.push(VocalTrack {
            id,
            name: name.into(),
            voice: src_t.voice,
            language: src_t.language,
            expression,
            curves: src_t.curves,
            notes,
            lyrics: src_t.lyrics,
            volume: (src_t.volume * 0.85).clamp(0.1, 1.5),
            pan: pan.clamp(-1.0, 1.0),
            muted: false,
            solo: false,
        });
        self.active_track = self.tracks.len() - 1;
        self.active_track
    }

    /// Duplica la pista `src` como armonía EN TONO: cada nota sube (o baja) `steps` grados
    /// de la escala detectada (p. ej. +2 = tercera, +4 = quinta), no semitonos fijos.
    /// Con `from_s` solo copia las frases que empiezan en ese segundo o después (p. ej. el
    /// estribillo), con sus líneas de letra.
    #[allow(clippy::too_many_arguments)]
    pub fn duplicate_track_diatonic(
        &mut self,
        src: usize,
        steps: i32,
        from_s: Option<f64>,
        name: impl Into<String>,
        pan: f32,
        gender_delta: f32,
    ) -> usize {
        let idx = self.duplicate_track_transposed(src, 0, name, pan, gender_delta);
        let (root, minor) = detect_key(&self.tracks[idx].notes);
        for n in &mut self.tracks[idx].notes {
            n.midi = harmonize(n.midi, steps, root, minor);
        }
        if let Some(t0) = from_s {
            let mel = self.track_melody(idx);
            let ranges = vocalsynth_shared::song::phrase_ranges(&mel);
            if let Some(k) = ranges.iter().position(|r| mel[r.start].start >= t0 - 1e-6) {
                let cut = mel[ranges[k].start].start / self.scale().max(1e-9);
                let tr = &mut self.tracks[idx];
                tr.notes.retain(|n| n.start >= cut - 1e-6);
                tr.lyrics = tr.lyrics.lines().filter(|l| !l.trim().is_empty()).skip(k).collect::<Vec<_>>().join("\n");
            }
        }
        idx
    }

    /// Elimina la pista `idx` (mantiene siempre al menos 1) y devuelve su `id`.
    pub fn remove_track(&mut self, idx: usize) -> Option<u64> {
        self.ensure_tracks();
        if self.tracks.len() <= 1 || idx >= self.tracks.len() {
            return None;
        }
        let removed = self.tracks.remove(idx);
        if self.active_track >= self.tracks.len() {
            self.active_track = self.tracks.len() - 1;
        }
        Some(removed.id)
    }

    /// Índices de las pistas que deben sonar (respeta Solo y Mute).
    pub fn audible_indices(&self) -> Vec<usize> {
        let any_solo = self.tracks.iter().any(|t| t.solo);
        self.tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| if any_solo { t.solo && !t.muted } else { !t.muted })
            .map(|(i, _)| i)
            .collect()
    }

    /// Sustituye el MIDI y carga la melodía elegida en la pista activa.
    pub fn set_midi(&mut self, path: &str, song: &MidiSong) -> anyhow::Result<()> {
        self.ensure_tracks();
        let (mel, ch) = midi::pick_parts(song, None, None)?;
        self.midi = Some(MidiS {
            path: path.to_string(),
            bpm: song.tempo_bpm,
            tempo_changes: song.tempo_changes,
            parts: song
                .parts
                .iter()
                .map(|p| PartS { label: p.label(), polyphony: p.polyphony(), notes: p.notes.iter().map(to_s).collect() })
                .collect(),
        });
        self.melody_part = mel;
        self.chords_part = ch;
        self.bpm = song.tempo_bpm;
        let part_notes = self.midi.as_ref().and_then(|m| m.parts.get(mel)).map(|p| p.notes.clone()).unwrap_or_default();
        let active = self.active_mut();
        active.notes = part_notes;
        active.lyrics.clear();
        self.key = None;
        self.chord_spans.clear();
        self.view_epoch = self.view_epoch.wrapping_add(1);
        Ok(())
    }

    /// Carga la parte `part_idx` del MIDI actual en la pista vocal activa.
    pub fn load_midi_part_into_active(&mut self, part_idx: usize) {
        self.ensure_tracks();
        self.melody_part = part_idx;
        if let Some(notes) = self.midi.as_ref().and_then(|m| m.parts.get(part_idx)).map(|p| p.notes.clone()) {
            let active = self.active_mut();
            active.notes = notes;
            active.lyrics.clear();
            self.view_epoch = self.view_epoch.wrapping_add(1);
        }
    }

    /// Fija la melodía de la pista activa como notas propias y apaga `close_gaps`.
    pub fn bake_melody(&mut self) {
        if !self.close_gaps {
            return;
        }
        self.ensure_tracks();
        let scale = self.scale().max(1e-6);
        for i in 0..self.tracks.len() {
            let mel = self.track_melody(i);
            let exprs = self.track_exprs(i);
            self.tracks[i].notes = mel
                .iter()
                .zip(exprs)
                .map(|(n, expr)| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr })
                .collect();
        }
        self.close_gaps = false;
    }

    /// Factor tiempo de referencia -> tiempo actual de la canción.
    fn scale(&self) -> f64 {
        match &self.midi {
            Some(m) if self.bpm > 0.0 => m.bpm / self.bpm,
            _ => 1.0,
        }
    }

    /// Melodía de la pista `idx` en segundos al tempo actual (monofónica + close_gaps opcional).
    pub fn track_melody(&self, idx: usize) -> Vec<MidiNote> {
        let Some(tr) = self.tracks.get(idx) else { return Vec::new() };
        let scale = self.scale();
        let notes: Vec<MidiNote> = tr.notes.iter().map(|n| from_s(n, scale)).collect();
        let mut mel = midi::monophonic(&notes);
        if self.close_gaps && self.bpm > 0.0 {
            midi::close_gaps(&mut mel, 15.0 / self.bpm);
        }
        mel
    }

    /// Expresión por nota alineada 1:1 con `self.track_melody(idx)`.
    pub fn track_exprs(&self, idx: usize) -> Vec<NoteExpr> {
        let mel = self.track_melody(idx);
        let Some(tr) = self.tracks.get(idx) else { return vec![NoteExpr::default(); mel.len()] };
        let scale = self.scale().max(1e-6);
        mel.iter()
            .map(|n| {
                let target_start = n.start / scale;
                tr.notes
                    .iter()
                    .find(|s| s.midi == n.midi && (s.start - target_start).abs() < 1e-3)
                    .map(|s| s.expr)
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Melodía de la pista activa.
    pub fn melody(&self) -> Vec<MidiNote> {
        self.track_melody(self.active_track)
    }

    /// Expresiones por nota de la pista activa.
    pub fn melody_exprs(&self) -> Vec<NoteExpr> {
        self.track_exprs(self.active_track)
    }

    /// Melodías del resto de pistas paralelas (para dibujar notas fantasma en el piano roll).
    pub fn ghost_melodies(&self) -> Vec<(usize, Vec<MidiNote>)> {
        (0..self.tracks.len())
            .filter(|&i| i != self.active_track && !self.tracks[i].muted)
            .map(|i| (i, self.track_melody(i)))
            .filter(|(_, m)| !m.is_empty())
            .collect()
    }

    /// Cambia el tempo sin mover nada de su pulso: notas, curvas y acordes siguen en el
    /// mismo compás (para seguir el tempo del DAW). Con un MIDI cargado las notas ya
    /// están en tiempo del MIDI y las reescala `scale()`; sin MIDI están en segundos.
    pub fn set_bpm_keep_beats(&mut self, new_bpm: f64) -> bool {
        if !new_bpm.is_finite() || new_bpm < 20.0 || self.bpm <= 0.0 || (new_bpm - self.bpm).abs() < 0.005 {
            return false;
        }
        let k = self.bpm / new_bpm;
        if self.midi.is_none() {
            for tr in &mut self.tracks {
                for n in &mut tr.notes {
                    n.start *= k;
                    n.duration *= k;
                }
            }
        }
        for tr in &mut self.tracks {
            let c = &mut tr.curves;
            for pts in [&mut c.pitch_cents, &mut c.breathiness, &mut c.energy, &mut c.tension] {
                for p in pts.iter_mut() {
                    p.t *= k as f32;
                }
            }
        }
        for span in &mut self.chord_spans {
            span.0 *= k;
            span.1 *= k;
        }
        self.bpm = new_bpm;
        true
    }

    /// Añade una nota a la pista `track` sin cambiar cuál es la activa.
    pub fn add_note_to_track(&mut self, track: usize, start_s: f64, duration_s: f64, midi: u8) {
        self.ensure_tracks();
        if track >= self.tracks.len() {
            return;
        }
        let prev = self.active_track;
        self.active_track = track;
        self.add_note(start_s, duration_s, midi);
        self.active_track = prev;
    }

    /// Añade una nota a la pista activa (en segundos al tempo actual) y devuelve su índice.
    pub fn add_note(&mut self, start_s: f64, duration_s: f64, midi: u8) -> usize {
        self.ensure_tracks();
        let idx = self.active_track;
        let old_mel = self.track_melody(idx);
        let old_tokens = lines_to_lyrics(&self.tracks[idx].lyrics, &old_mel).ok();

        let scale = self.scale().max(1e-6);
        let new_note = NoteS {
            start: (start_s.max(0.0)) / scale,
            duration: (duration_s.max(0.05)) / scale,
            midi: midi.min(127),
            expr: NoteExpr::default(),
        };
        let notes = &mut self.tracks[idx].notes;
        notes.push(new_note);
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));
        resolve_overlaps(notes);

        let new_mel = self.track_melody(idx);
        let inserted_idx = new_mel
            .iter()
            .position(|n| (n.start - start_s.max(0.0)).abs() < 1e-3 && n.midi == midi.min(127))
            .unwrap_or_else(|| new_mel.len().saturating_sub(1));

        if let Some(mut toks) = old_tokens {
            if new_mel.len() == toks.len() + 1 {
                toks.insert(inserted_idx.min(toks.len()), "la".to_string());
                self.tracks[idx].lyrics = lyrics_to_lines(&new_mel, &toks);
            }
        }
        inserted_idx
    }

    /// Mueve o redimensiona la nota `note_idx` en la pista activa y devuelve su nuevo índice.
    pub fn update_note(&mut self, note_idx: usize, start_s: f64, duration_s: f64, midi: u8) -> Option<usize> {
        self.ensure_tracks();
        let tidx = self.active_track;
        let old_mel = self.track_melody(tidx);
        if note_idx >= old_mel.len() {
            return None;
        }
        let old_exprs = self.track_exprs(tidx);
        let old_tokens = lines_to_lyrics(&self.tracks[tidx].lyrics, &old_mel).ok();
        let moved_tok = old_tokens.as_ref().and_then(|t| t.get(note_idx).cloned());

        let scale = self.scale().max(1e-6);
        let mut updated: Vec<NoteS> = old_mel
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let expr = old_exprs.get(i).copied().unwrap_or_default();
                if i == note_idx {
                    NoteS {
                        start: start_s.max(0.0) / scale,
                        duration: duration_s.max(0.05) / scale,
                        midi: midi.min(127),
                        expr,
                    }
                } else {
                    NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr }
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..updated.len()).collect();
        order.sort_by(|&a, &b| updated[a].start.total_cmp(&updated[b].start));
        let new_idx = order.iter().position(|&orig| orig == note_idx).unwrap_or(note_idx);
        updated = order.iter().map(|&orig| updated[orig]).collect();
        resolve_overlaps(&mut updated);

        self.tracks[tidx].notes = updated;

        let new_mel = self.track_melody(tidx);
        if let (Some(toks), Some(_)) = (old_tokens, moved_tok) {
            if toks.len() == order.len() && new_mel.len() == order.len() {
                let reordered: Vec<String> = order.iter().map(|&orig| toks[orig].clone()).collect();
                self.tracks[tidx].lyrics = lyrics_to_lines(&new_mel, &reordered);
            }
        }
        Some(new_idx.min(new_mel.len().saturating_sub(1)))
    }

    /// Borra la nota `note_idx` de la pista activa.
    pub fn delete_note(&mut self, note_idx: usize) {
        self.ensure_tracks();
        let tidx = self.active_track;
        let old_mel = self.track_melody(tidx);
        if note_idx >= old_mel.len() {
            return;
        }
        let old_exprs = self.track_exprs(tidx);
        let old_tokens = lines_to_lyrics(&self.tracks[tidx].lyrics, &old_mel).ok();
        let scale = self.scale().max(1e-6);
        self.tracks[tidx].notes = old_mel
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != note_idx)
            .map(|(i, n)| NoteS {
                start: n.start / scale,
                duration: n.duration / scale,
                midi: n.midi,
                expr: old_exprs.get(i).copied().unwrap_or_default(),
            })
            .collect();

        let new_mel = self.track_melody(tidx);
        if let Some(mut toks) = old_tokens {
            if note_idx < toks.len() {
                toks.remove(note_idx);
                if toks.len() == new_mel.len() {
                    self.tracks[tidx].lyrics = lyrics_to_lines(&new_mel, &toks);
                }
            }
        }
    }

    /// Actualiza la expresión de la nota `note_idx` en la pista activa.
    pub fn set_note_expr(&mut self, note_idx: usize, expr: NoteExpr) {
        self.ensure_tracks();
        let tidx = self.active_track;
        let mel = self.track_melody(tidx);
        if note_idx >= mel.len() {
            return;
        }
        let mut exprs = self.track_exprs(tidx);
        exprs[note_idx] = expr;
        let scale = self.scale().max(1e-6);
        self.tracks[tidx].notes = mel
            .iter()
            .zip(exprs)
            .map(|(n, e)| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr: e })
            .collect();
    }

    /// Notas de la parte de acordes, en segundos al tempo elegido.
    pub fn chord_notes(&self) -> Vec<MidiNote> {
        let (Some(m), Some(c)) = (&self.midi, self.chords_part) else { return Vec::new() };
        let Some(part) = m.parts.get(c) else { return Vec::new() };
        let scale = self.scale();
        part.notes.iter().map(|n| from_s(n, scale)).collect()
    }

    /// Reinicia el proyecto a uno nuevo en blanco conservando la URL del motor y la voz por defecto.
    pub fn reset_new(&mut self, default_voice: String) {
        let url = self.engine_url.clone();
        let epoch = self.view_epoch.wrapping_add(1);
        *self = SongState { engine_url: url, view_epoch: epoch, ..SongState::default() };
        self.tracks[0].voice = default_voice;
    }

    /// Nombre corto del proyecto actual (nombre del fichero sin extensión o `"Sin título"`).
    pub fn project_name(&self) -> String {
        self.project_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map(str::to_string)
            .unwrap_or_else(|| "Sin título".into())
    }

    /// Guarda el proyecto completo como JSON `.vsp`.
    pub fn save_to_file(&mut self, path: &Path) -> anyhow::Result<()> {
        self.ensure_tracks();
        let json = serde_json::to_string_pretty(self).context("serializar proyecto")?;
        std::fs::write(path, json).with_context(|| format!("guardar {}", path.display()))?;
        self.project_path = Some(path.to_path_buf());
        push_recent_project(path);
        Ok(())
    }

    /// Abre un proyecto `.vsp` guardado.
    pub fn load_from_file(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("leer {}", path.display()))?;
        let mut s: Self = serde_json::from_str(&text).with_context(|| format!("proyecto inválido en {}", path.display()))?;
        s.ensure_tracks();
        s.project_path = Some(path.to_path_buf());
        s.view_epoch = 1;
        push_recent_project(path);
        Ok(s)
    }
}

fn recent_file() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| Path::new(&h).join(".config/vocalsynth/recent.json"))
}

/// Últimos proyectos `.vsp` abiertos o guardados (los que aún existen en disco).
pub fn recent_projects() -> Vec<PathBuf> {
    let Some(path) = recent_file() else { return Vec::new() };
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let list: Vec<PathBuf> = serde_json::from_str(&text).unwrap_or_default();
    list.into_iter().filter(|p| p.is_file()).take(6).collect()
}

pub fn push_recent_project(project: &Path) {
    let Some(path) = recent_file() else { return };
    let mut list = recent_projects();
    list.retain(|p| p != project);
    list.insert(0, project.to_path_buf());
    list.truncate(6);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&list) {
        let _ = std::fs::write(path, json);
    }
}

/// Recorta la duración de cada nota para que no se solape con la siguiente (voz monofónica).
fn resolve_overlaps(notes: &mut [NoteS]) {
    for i in 0..notes.len().saturating_sub(1) {
        let next_start = notes[i + 1].start;
        if notes[i].start + notes[i].duration > next_start {
            notes[i].duration = (next_start - notes[i].start).max(0.02);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cambiar_tempo_conserva_el_pulso() {
        let mut s = SongState::default();
        s.ensure_tracks();
        s.bpm = 120.0;
        s.add_note(1.0, 0.5, 60); // pulso 2, medio pulso... a 120 BPM
        assert!(s.set_bpm_keep_beats(60.0));
        let m = s.melody();
        assert!((m[0].start - 2.0).abs() < 1e-6 && (m[0].duration - 1.0).abs() < 1e-6, "{m:?}");
        assert!(!s.set_bpm_keep_beats(60.0));
    }

    #[test]
    fn nota_en_otra_pista_no_cambia_la_activa() {
        let mut s = SongState::default();
        s.ensure_tracks();
        s.add_track("Coro", "x");
        s.active_track = 0;
        s.add_note_to_track(1, 0.0, 0.5, 64);
        assert_eq!(s.active_track, 0);
        assert_eq!(s.track_melody(1).len(), 1);
        assert!(s.track_melody(0).is_empty());
    }

    fn song() -> SongState {
        let notes = vec![
            NoteS { start: 0.0, duration: 0.48, midi: 69, expr: NoteExpr::default() },
            NoteS { start: 0.5, duration: 0.5, midi: 72, expr: NoteExpr::default() },
            NoteS { start: 2.0, duration: 0.5, midi: 71, expr: NoteExpr::default() },
        ];
        SongState {
            midi: Some(MidiS {
                path: "x.mid".into(),
                bpm: 120.0,
                tempo_changes: false,
                parts: vec![PartS { label: "Lead".into(), polyphony: 1, notes: notes.clone() }],
            }),
            tracks: vec![VocalTrack { id: 1, name: "Voz 1".into(), notes, ..VocalTrack::default() }],
            bpm: 120.0,
            ..SongState::default()
        }
    }

    #[test]
    fn melodia_cierra_huecos_y_escala_tempo() {
        let mut s = song();
        let m = s.melody();
        assert_eq!(m[0].duration, 0.5); // hueco cerrado
        assert_eq!(m[2].start, 2.0); // el silencio largo se queda
        s.close_gaps = false;
        assert!((s.melody()[0].duration - 0.48).abs() < 1e-9);
        s.bpm = 60.0; // a la mitad de tempo todo dura el doble
        assert_eq!(s.melody()[2].start, 4.0);
    }

    #[test]
    fn estado_se_serializa_sin_campos_nuevos() {
        let mut s: SongState = serde_json::from_str(r#"{"voice":"chiaki"}"#).unwrap();
        s.ensure_tracks();
        assert_eq!(s.active().voice, "chiaki");
        assert_eq!(s.engine_url, DEFAULT_URL);
        assert!(s.close_gaps);
    }

    #[test]
    fn editar_notas_desde_vacio() {
        let mut s = SongState::default();
        assert!(s.melody().is_empty());
        let i0 = s.add_note(0.0, 0.5, 60);
        let i1 = s.add_note(0.5, 0.5, 64);
        assert_eq!((i0, i1), (0, 1));
        assert_eq!(s.melody().len(), 2);
        let moved = s.update_note(0, 1.0, 0.5, 67).unwrap();
        assert_eq!(moved, 1);
        assert_eq!(s.melody()[1].midi, 67);
        s.delete_note(0);
        assert_eq!(s.melody().len(), 1);
        assert_eq!(s.melody()[0].midi, 67);
    }

    #[test]
    fn pistas_paralelas_armonia_y_solo_mute() {
        let mut s = song();
        let t2 = s.duplicate_track_transposed(0, 4, "3ª mayor", 0.4, 0.1);
        assert_eq!(t2, 1);
        assert_eq!(s.tracks.len(), 2);
        assert_eq!(s.track_melody(1)[0].midi, 73); // 69 + 4
        assert_eq!(s.ghost_melodies().len(), 1); // pista 0 visible como fantasma
        assert_eq!(s.audible_indices(), vec![0, 1]);
        s.tracks[1].solo = true;
        assert_eq!(s.audible_indices(), vec![1]);
        s.tracks[1].solo = false;
        s.tracks[0].muted = true;
        assert_eq!(s.audible_indices(), vec![1]);
    }

    #[test]
    fn guardar_y_abrir_proyecto_vsp() {
        let mut s = song();
        s.tracks[0].voice = "chiaki".into();
        s.tracks[0].lyrics = "hello + world".into();
        s.duplicate_track_transposed(0, 7, "Quinta", -0.4, 0.1);
        let tmp = std::env::temp_dir().join("vocalsynth_test_proj.vsp");
        s.save_to_file(&tmp).unwrap();
        let loaded = SongState::load_from_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.tracks.len(), 2);
        assert_eq!(loaded.tracks[0].voice, "chiaki");
        assert_eq!(loaded.tracks[1].name, "Quinta");
        assert!((loaded.tracks[1].pan - (-0.4)).abs() < 1e-5);
    }
}

const MAJOR: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const MINOR: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];

/// Tonalidad que mejor encaja con las notas (duración dentro de la escala, desempate
/// por la tónica): devuelve (raíz 0..11, es_menor).
pub fn detect_key(notes: &[NoteS]) -> (i32, bool) {
    let mut hist = [0.0f64; 12];
    for n in notes {
        hist[(n.midi % 12) as usize] += n.duration.max(0.0);
    }
    let mut best = (0, false, f64::MIN);
    for root in 0..12 {
        for (minor, sc) in [(false, &MAJOR), (true, &MINOR)] {
            let fit: f64 = sc.iter().map(|i| hist[((root + i) % 12) as usize]).sum::<f64>()
                + 0.5 * hist[root as usize]
                + 0.25 * hist[((root + 7) % 12) as usize];
            if fit > best.2 + 1e-9 {
                best = (root, minor, fit);
            }
        }
    }
    (best.0, best.1)
}

/// Mueve `midi` `steps` grados dentro de la escala; una nota fuera de la escala conserva su
/// alteración respecto al grado inferior.
pub fn harmonize(midi: u8, steps: i32, root: i32, minor: bool) -> u8 {
    let sc = if minor { &MINOR } else { &MAJOR };
    let rel = midi as i32 - root;
    let oct = rel.div_euclid(12);
    let pc = rel.rem_euclid(12);
    let d = sc.iter().rposition(|&i| i <= pc).unwrap_or(0) as i32;
    let alt = pc - sc[d as usize];
    let a = oct * 7 + d + steps;
    let out = root + a.div_euclid(7) * 12 + sc[a.rem_euclid(7) as usize] + alt;
    out.clamp(24, 108) as u8
}

#[cfg(test)]
mod harmony_tests {
    use super::*;

    #[test]
    fn armonia_en_tono_fa_menor() {
        // Fa menor: F G Ab Bb C Db Eb
        let notes: Vec<NoteS> = [65u8, 67, 68, 70, 72, 73, 75, 65, 72]
            .iter()
            .enumerate()
            .map(|(i, &m)| NoteS { start: i as f64, duration: 1.0, midi: m, expr: Default::default() })
            .collect();
        assert_eq!(detect_key(&notes), (5, true));
        assert_eq!(harmonize(65, 2, 5, true), 68); // F -> Ab (3ª menor)
        assert_eq!(harmonize(68, 2, 5, true), 72); // Ab -> C (3ª mayor)
        assert_eq!(harmonize(65, 4, 5, true), 72); // F -> C (5ª)
        assert_eq!(harmonize(75, 2, 5, true), 79); // Eb -> G (sube de octava)
        assert_eq!(harmonize(72, -2, 5, true), 68); // C -> Ab (3ª por debajo)
    }
}
