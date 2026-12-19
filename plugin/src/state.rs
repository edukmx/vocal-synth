//! What the plugin stores in the project (or standalone session): the loaded MIDI,
//! parallel vocal tracks (duets, chords, choirs), singer/timbre choices,
//! and lyrics. Never the engine API key.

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
    /// Seconds at the reference tempo (`ref_bpm`).
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
    #[serde(default)]
    pub expr: NoteExpr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartS {
    pub label: String,
    pub polyphony: usize,
    pub notes: Vec<NoteS>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidiS {
    pub path: String,
    /// Tempo of the file (the first one, if it changes).
    pub bpm: f64,
    pub tempo_changes: bool,
    pub parts: Vec<PartS>,
}

/// An independent vocal track (for duets, vocal chords, harmonies, and choirs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VocalTrack {
    pub id: u64,
    pub name: String,
    pub voice: String,
    /// Singing language of the track ("en" or "es").
    pub language: String,
    pub expression: Expression,
    /// Continuous curves drawn in the piano roll (Phase 3).
    pub curves: Curves,
    pub notes: Vec<NoteS>,
    pub lyrics: String,
    /// Relative track volume (0.0..=1.5, default 1.0).
    pub volume: f32,
    /// Stereo pan (-1.0 left, 0.0 center, +1.0 right).
    pub pan: f32,
    pub muted: bool,
    pub solo: bool,
    /// Track split points into pieces (seconds at reference tempo, like `NoteS::start`).
    /// A note belongs to the piece where it starts. Without cuts, the track is a single block.
    pub cuts: Vec<f64>,
    /// Effects (EQ, compressor, delay, reverb) applied to the rendered audio; all off by default.
    pub fx: crate::fx::TrackFx,
}

impl VocalTrack {
    /// Fields that affect how the track sings (not mix or name): if different, it must re-render.
    pub fn sings_like(&self, o: &VocalTrack) -> bool {
        self.notes == o.notes
            && self.lyrics == o.lyrics
            && self.curves == o.curves
            && self.voice == o.voice
            && self.language == o.language
            && self.expression == o.expression
    }
}

/// A track piece for the waveform lane, in song seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Piece {
    /// First and last note (melody indices) of the piece.
    pub first: usize,
    pub last: usize,
    /// Piece range (its notes with margin for consonants and tails), without overlapping neighbors.
    pub lo: f64,
    pub hi: f64,
    /// How far it can be shifted (seconds) without overlapping neighbors or going before 0.
    pub min_d: f64,
    pub max_d: f64,
    /// First and last visible note (not hidden by trimming an edge); `None` if all are hidden.
    pub vis: Option<(usize, usize)>,
    /// Range drawn as the block: its visible notes with margins (all notes if none visible).
    pub vlo: f64,
    pub vhi: f64,
}

/// Only the notes that are sung (not hidden by a trimmed edge), with their expressions and
/// syllables. A first visible note that continued a hidden word ("+") gets that word.
pub fn visible_only(mel: &[MidiNote], exprs: &[NoteExpr], tokens: &[String]) -> (Vec<MidiNote>, Vec<NoteExpr>, Vec<String>) {
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    let mut prev_hidden = false;
    let mut word: Option<&str> = None; // last word that started on a note
    for (i, n) in mel.iter().enumerate() {
        let e = exprs.get(i).copied().unwrap_or_default();
        let tok = tokens.get(i).map(String::as_str).unwrap_or("la");
        if !tok.starts_with('+') {
            word = Some(tok);
        }
        if e.hidden {
            prev_hidden = true;
            continue;
        }
        let tok = if prev_hidden && tok.starts_with('+') { word.unwrap_or("la") } else { tok };
        out.0.push(*n);
        out.1.push(e);
        out.2.push(tok.to_string());
        prev_hidden = false;
    }
    out
}

/// Audio margin before the first note (consonants) and after the last (tails).
const PIECE_PRE: f64 = 0.35;
const PIECE_POST: f64 = 0.5;

impl Default for VocalTrack {
    fn default() -> Self {
        Self {
            id: 1,
            name: t!("Voice 1", "Voz 1").into(),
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
            cuts: Vec::new(),
            fx: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SongState {
    pub engine_url: String,
    /// Legacy fields (automatically migrated to `tracks[0]` when loading older projects).
    pub voice: String,
    pub midi_path: String,
    pub midi: Option<MidiS>,
    /// 0-based indices into `midi.parts`.
    pub melody_part: usize,
    pub chords_part: Option<usize>,
    /// Close gaps shorter than a sixteenth note (humanized legato).
    pub close_gaps: bool,
    /// Singing tempo (defaults to the MIDI tempo).
    pub bpm: f64,
    pub style: String,
    pub theme: String,
    /// Legacy field (migrated to `tracks[0].lyrics`).
    pub lyrics: String,
    pub key: Option<String>,
    /// Chords detected by the engine: (start, end, name) in seconds at the lyrics tempo.
    pub chord_spans: Vec<(f64, f64, String)>,
    /// Legacy field (migrated to `tracks[0].expression`).
    pub expression: Expression,
    /// Parallel vocal tracks (duets, chords, choirs). Always at least 1 after `ensure_tracks()`.
    pub tracks: Vec<VocalTrack>,
    /// Index of the active track in the piano roll and sidebar.
    pub active_track: usize,
    next_track_id: u64,
    /// Internal counter to reframe the camera only when loading a MIDI or switching parts.
    #[serde(skip)]
    pub view_epoch: u64,
    /// Path of the currently opened/saved `.vsp` project (not serialized inside the file).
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
    /// Ensures there is at least one track and migrates legacy fields from older sessions.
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
                name: t!("Voice 1", "Voz 1").into(),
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
                cuts: Vec::new(),
                fx: Default::default(),
            });
            self.active_track = 0;
            self.next_track_id = 2;
        } else if self.tracks.len() == 1
            && self.tracks[0].voice.is_empty()
            && self.tracks[0].notes.is_empty()
            && (!self.voice.is_empty() || !self.lyrics.is_empty())
        {
            // Migration for sessions saved before `tracks` existed.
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

    /// Adds an empty parallel vocal track and makes it active.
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

    /// Duplicates track `src` transposed by `semitones` (for vocal chords, harmonies, and choirs).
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
            cuts: src_t.cuts.clone(),
            // harmonies and choirs share the source's effects chain
            fx: src_t.fx,
        });
        self.active_track = self.tracks.len() - 1;
        self.active_track
    }

    /// Shifts track `idx` in time (notes, lyrics, and curves) by `delta_s` song seconds.
    /// Prevents the first note from going before 0. Returns the actual shift applied.
    pub fn shift_track(&mut self, idx: usize, delta_s: f64) -> f64 {
        self.ensure_tracks();
        if idx >= self.tracks.len() {
            return 0.0;
        }
        self.bake_melody();
        let scale = self.scale().max(1e-6);
        let tr = &mut self.tracks[idx];
        let first = tr.notes.iter().map(|n| n.start * scale).fold(f64::INFINITY, f64::min);
        let applied = if first.is_finite() { delta_s.max(-first) } else { delta_s };
        if applied == 0.0 {
            return 0.0;
        }
        for n in &mut tr.notes {
            n.start += applied / scale;
        }
        for c in &mut tr.cuts {
            *c += applied / scale;
        }
        let c = &mut tr.curves;
        for pts in [&mut c.pitch_cents, &mut c.breathiness, &mut c.energy, &mut c.tension, &mut c.pitch_abs] {
            for p in pts.iter_mut() {
                p.t += applied as f32;
            }
        }
        applied
    }

    /// Pieces of track `idx` in order (empty if it has no notes). Cuts that no longer
    /// separate notes (due to later edits) are ignored.
    pub fn pieces(&self, idx: usize) -> Vec<Piece> {
        let Some(tr) = self.tracks.get(idx) else { return Vec::new() };
        let mel = self.track_melody(idx);
        if mel.is_empty() {
            return Vec::new();
        }
        let scale = self.scale().max(1e-6);
        let mut cuts: Vec<f64> = tr.cuts.iter().map(|c| c * scale).collect();
        cuts.sort_by(f64::total_cmp);
        // groups of consecutive notes between cuts
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut g = 0usize;
        for (i, n) in mel.iter().enumerate() {
            let k = cuts.iter().filter(|&&c| n.start >= c - 1e-9).count();
            if i == 0 || k != g {
                groups.push((i, i));
                g = k;
            } else if let Some(last) = groups.last_mut() {
                last.1 = i;
            }
        }
        let end = |i: usize| mel[i].start + mel[i].duration;
        let exprs = self.track_exprs(idx);
        let hidden = |i: usize| exprs.get(i).is_some_and(|e| e.hidden);
        (0..groups.len())
            .map(|k| {
                let (a, b) = groups[k];
                let prev_end = (k > 0).then(|| end(groups[k - 1].1));
                let next_start = groups.get(k + 1).map(|g| mel[g.0].start);
                let lo = match prev_end {
                    Some(pe) => (mel[a].start - PIECE_PRE).max((pe + mel[a].start) / 2.0),
                    None => mel[a].start - PIECE_PRE,
                };
                let hi = match next_start {
                    Some(ns) => (end(b) + PIECE_POST).min((end(b) + ns) / 2.0),
                    None => end(b) + PIECE_POST,
                };
                let vis = (a..=b).find(|&i| !hidden(i)).zip((a..=b).rev().find(|&i| !hidden(i)));
                let (vlo, vhi) = match vis {
                    Some((va, vb)) => (
                        if va == a { lo } else { (mel[va].start - PIECE_PRE).max((end(va - 1) + mel[va].start) / 2.0) },
                        if vb == b { hi } else { (end(vb) + PIECE_POST).min((end(vb) + mel[vb + 1].start) / 2.0) },
                    ),
                    None => (lo, hi),
                };
                Piece {
                    first: a,
                    last: b,
                    lo,
                    hi,
                    min_d: prev_end.map(|pe| pe - mel[a].start).unwrap_or(-mel[a].start).min(0.0),
                    max_d: next_start.map(|ns| ns - end(b)).unwrap_or(f64::INFINITY).max(0.0),
                    vis,
                    vlo,
                    vhi,
                }
            })
            .collect()
    }

    /// Saves the cuts that actually separate the current pieces (one between each pair).
    fn set_cuts_from(&mut self, idx: usize, bounds: &[f64]) {
        let scale = self.scale().max(1e-6);
        self.tracks[idx].cuts = bounds.iter().map(|b| b / scale).collect();
    }

    /// Clean cut positions between pieces: the midpoint of the gap between one and the next.
    fn piece_bounds(&self, idx: usize, pieces: &[Piece]) -> Vec<f64> {
        let mel = self.track_melody(idx);
        pieces
            .windows(2)
            .map(|w| {
                let e = mel[w[0].last].start + mel[w[0].last].duration;
                let s = mel[w[1].first].start;
                ((e.min(s) + s) / 2.0).max(mel[w[0].last].start + 1e-4)
            })
            .collect()
    }

    /// Splits track `idx` at song second `t`. If it lands inside a note, splits at the
    /// nearest edge of that note. Returns whether a split was made (requires notes on
    /// both sides and no existing cut there).
    pub fn cut_track_at(&mut self, idx: usize, t: f64) -> bool {
        self.ensure_tracks();
        if idx >= self.tracks.len() {
            return false;
        }
        self.bake_melody();
        let mel = self.track_melody(idx);
        // index of the first note of the new piece
        let split = match mel.iter().position(|n| n.start + n.duration > t) {
            Some(i) if mel[i].start < t => {
                let n = mel[i];
                if t - n.start < n.start + n.duration - t { i } else { i + 1 }
            }
            Some(i) => i,
            None => return false,
        };
        if split == 0 || split >= mel.len() {
            return false;
        }
        let pieces = self.pieces(idx);
        if pieces.iter().any(|p| p.first == split) {
            return false;
        }
        let mut bounds = self.piece_bounds(idx, &pieces);
        let e = mel[split - 1].start + mel[split - 1].duration;
        let s = mel[split].start;
        bounds.push(((e.min(s) + s) / 2.0).max(mel[split - 1].start + 1e-4));
        bounds.sort_by(f64::total_cmp);
        self.set_cuts_from(idx, &bounds);
        true
    }

    /// Drags the left (`left`) or right edge of piece `k` of track `idx` to second `t` of the
    /// song. Inside the piece it hides the notes left outside (snapping to the nearest note
    /// boundary, always leaving one visible); outward it shows them again and, past the
    /// piece's own notes, takes notes from the neighbouring piece (leaving it at least one
    /// visible note).
    /// Returns the range (song seconds) of the notes that were hidden now, if any, to silence
    /// their audio; `None` if nothing changed.
    pub fn set_piece_edge(&mut self, idx: usize, k: usize, left: bool, t: f64) -> Option<Option<(f64, f64)>> {
        self.ensure_tracks();
        self.bake_melody();
        let pieces = self.pieces(idx);
        let p = *pieces.get(k)?;
        let mel = self.track_melody(idx);
        let mut exprs = self.track_exprs(idx);
        let before = exprs.clone();
        let mut groups: Vec<(usize, usize)> = pieces.iter().map(|q| (q.first, q.last)).collect();
        let (vf, vl) = p.vis.unwrap_or((p.first, p.last));
        let nearest = |cands: &mut dyn Iterator<Item = (usize, f64)>| {
            cands.min_by(|a, b| (a.1 - t).abs().total_cmp(&(b.1 - t).abs())).map(|c| c.0)
        };
        if left {
            if t < mel[p.first].start && k > 0 {
                // take notes from the previous piece (it keeps at least one visible note)
                let prev = groups[k - 1];
                let keep = pieces[k - 1].vis.map(|v| v.0).unwrap_or(prev.0);
                let take = nearest(&mut ((keep + 1)..=prev.1).map(|j| (j, mel[j].start)).chain(std::iter::once((p.first, mel[p.first].start))))?;
                groups[k - 1].1 = take - 1;
                groups[k].0 = take;
                for e in &mut exprs[take..=vl] {
                    e.hidden = false;
                }
            } else {
                // first visible note: the piece note whose start is nearest, up to the last visible
                let s = nearest(&mut (p.first..=vl).map(|j| (j, mel[j].start)))?;
                for (j, e) in exprs.iter_mut().enumerate().take(vl + 1).skip(p.first) {
                    e.hidden = j < s;
                }
            }
        } else if t > mel[p.last].start + mel[p.last].duration && k + 1 < groups.len() {
            let next = groups[k + 1];
            let keep = pieces[k + 1].vis.map(|v| v.1).unwrap_or(next.1);
            let end = |j: usize| mel[j].start + mel[j].duration;
            let take = nearest(&mut (next.0..keep).map(|j| (j, end(j))).chain(std::iter::once((p.last, end(p.last)))))?;
            groups[k].1 = take;
            groups[k + 1].0 = take + 1;
            for e in &mut exprs[vf..=take] {
                e.hidden = false;
            }
        } else {
            let end = |j: usize| mel[j].start + mel[j].duration;
            let s = nearest(&mut (vf..=p.last).map(|j| (j, end(j))))?;
            for (j, e) in exprs.iter_mut().enumerate().take(p.last + 1).skip(vf) {
                e.hidden = j > s;
            }
        }
        let changed_groups = groups != pieces.iter().map(|q| (q.first, q.last)).collect::<Vec<_>>();
        if exprs == before && !changed_groups {
            return None;
        }
        let newly_hidden = (0..mel.len()).any(|j| exprs[j].hidden && !before[j].hidden);
        let scale = self.scale().max(1e-6);
        self.tracks[idx].notes = mel
            .iter()
            .zip(&exprs)
            .map(|(n, e)| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr: *e })
            .collect();
        if changed_groups {
            let regrouped: Vec<Piece> = groups.iter().map(|&(a, b)| Piece { first: a, last: b, ..p }).collect();
            let bounds = self.piece_bounds(idx, &regrouped);
            self.set_cuts_from(idx, &bounds);
        }
        // audio to silence: from the old edge of the block to the new one (consonants and tails included)
        let silence = if newly_hidden {
            self.pieces(idx).get(k).map(|n| if left { (p.vlo, n.vlo) } else { (n.vhi, p.vhi) }).filter(|r| r.1 > r.0)
        } else {
            None
        };
        Some(silence)
    }

    /// Shows hidden note `i` of the active track again. Returns whether it was hidden.
    pub fn show_note(&mut self, i: usize) -> bool {
        self.ensure_tracks();
        let tidx = self.active_track;
        let mut exprs = self.track_exprs(tidx);
        if !exprs.get(i).is_some_and(|e| e.hidden) {
            return false;
        }
        exprs[i].hidden = false;
        let mel = self.track_melody(tidx);
        let scale = self.scale().max(1e-6);
        self.tracks[tidx].notes = mel
            .iter()
            .zip(exprs)
            .map(|(n, e)| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr: e })
            .collect();
        true
    }

    /// Joins piece `k` of track `idx` with the next one.
    pub fn join_piece_with_next(&mut self, idx: usize, k: usize) -> bool {
        let pieces = self.pieces(idx);
        if k + 1 >= pieces.len() {
            return false;
        }
        let mut bounds = self.piece_bounds(idx, &pieces);
        bounds.remove(k);
        self.set_cuts_from(idx, &bounds);
        true
    }

    /// Shifts piece `k` of track `idx` by `delta_s` seconds (its notes, lyrics, and curves),
    /// without overlapping neighbors. Returns the actual shift applied and the piece's
    /// previous range (for shifting audio as well).
    pub fn move_piece(&mut self, idx: usize, k: usize, delta_s: f64) -> Option<(f64, f64, f64)> {
        self.ensure_tracks();
        self.bake_melody();
        let pieces = self.pieces(idx);
        let p = *pieces.get(k)?;
        let d = delta_s.clamp(p.min_d, p.max_d);
        if d.abs() < 1e-6 {
            return None;
        }
        let mel = self.track_melody(idx);
        let toks = lines_to_lyrics(&self.tracks[idx].lyrics, &mel).ok();
        let exprs = self.track_exprs(idx);
        let scale = self.scale().max(1e-6);
        let notes: Vec<NoteS> = mel
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let shift = if (p.first..=p.last).contains(&i) { d } else { 0.0 };
                NoteS { start: (n.start + shift) / scale, duration: n.duration / scale, midi: n.midi, expr: exprs[i] }
            })
            .collect();
        let tr = &mut self.tracks[idx];
        tr.notes = notes;
        let c = &mut tr.curves;
        for pts in [&mut c.pitch_cents, &mut c.breathiness, &mut c.energy, &mut c.tension, &mut c.pitch_abs] {
            for pt in pts.iter_mut() {
                if (pt.t as f64) >= p.lo && (pt.t as f64) < p.hi {
                    pt.t += d as f32;
                }
            }
            pts.sort_by(|a, b| a.t.total_cmp(&b.t));
        }
        let new_mel = self.track_melody(idx);
        if let Some(toks) = toks.filter(|t| t.len() == new_mel.len()) {
            // gaps changed: recalculate phrases (lyric lines)
            self.tracks[idx].lyrics = lyrics_to_lines(&new_mel, &toks);
        }
        // note order didn't change: same indices, cuts placed in the new gaps
        let bounds = self.piece_bounds(idx, &pieces);
        self.set_cuts_from(idx, &bounds);
        Some((d, p.lo, p.hi))
    }

    /// Deletes piece `k` of track `idx` (its notes, syllables, and curves). Returns its range.
    pub fn delete_piece(&mut self, idx: usize, k: usize) -> Option<(f64, f64)> {
        self.ensure_tracks();
        self.bake_melody();
        let pieces = self.pieces(idx);
        let p = *pieces.get(k)?;
        let mel = self.track_melody(idx);
        // cuts before deletion; remove the one that separated the deleted piece
        let mut bounds = self.piece_bounds(idx, &pieces);
        if !bounds.is_empty() {
            bounds.remove(k.min(bounds.len() - 1));
        }
        let toks = lines_to_lyrics(&self.tracks[idx].lyrics, &mel).ok();
        let exprs = self.track_exprs(idx);
        let scale = self.scale().max(1e-6);
        let keep = |i: usize| !(p.first..=p.last).contains(&i);
        let tr = &mut self.tracks[idx];
        tr.notes = mel
            .iter()
            .enumerate()
            .filter(|(i, _)| keep(*i))
            .map(|(i, n)| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr: exprs[i] })
            .collect();
        let c = &mut tr.curves;
        for pts in [&mut c.pitch_cents, &mut c.breathiness, &mut c.energy, &mut c.tension, &mut c.pitch_abs] {
            pts.retain(|pt| (pt.t as f64) < p.lo || (pt.t as f64) >= p.hi);
        }
        let new_mel = self.track_melody(idx);
        if let Some(toks) = toks.filter(|t| t.len() == mel.len()) {
            let kept: Vec<String> = toks.into_iter().enumerate().filter(|(i, _)| keep(*i)).map(|(_, t)| t).collect();
            if kept.len() == new_mel.len() {
                self.tracks[idx].lyrics = lyrics_to_lines(&new_mel, &kept);
            }
        }
        self.set_cuts_from(idx, &bounds);
        Some((p.lo, p.hi))
    }

    /// Copies track `src` as-is (notes, lyrics, curves, expression, and mix) to be sung
    /// by another voice. Style mix is kept only if the new voice has the same modes.
    /// Returns the index of the new track, which becomes active.
    pub fn copy_track_to_voice(&mut self, src: usize, voice: &str, language: &str, name: impl Into<String>, same_modes: bool) -> usize {
        self.ensure_tracks();
        let mut tr = self.tracks[src.min(self.tracks.len() - 1)].clone();
        tr.id = self.next_track_id;
        self.next_track_id += 1;
        tr.name = name.into();
        tr.voice = voice.to_string();
        tr.language = language.to_string();
        tr.solo = false;
        tr.muted = false;
        if !same_modes {
            tr.expression.speaker_mix.clear();
        }
        self.tracks.push(tr);
        self.active_track = self.tracks.len() - 1;
        self.active_track
    }

    /// Duplicates track `src` as an in-key harmony: each note moves up (or down) `steps`
    /// degrees in the detected scale (e.g. +2 = third, +4 = fifth), not fixed semitones.
    /// With `from_s`, only copies phrases starting at or after that second (e.g. the chorus),
    /// along with their lyric lines.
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

    /// Removes track `idx` (always keeps at least 1) and returns its `id`.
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

    /// Indices of tracks that should be heard (respecting Solo and Mute).
    pub fn audible_indices(&self) -> Vec<usize> {
        let any_solo = self.tracks.iter().any(|t| t.solo);
        self.tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| if any_solo { t.solo && !t.muted } else { !t.muted })
            .map(|(i, _)| i)
            .collect()
    }

    /// Replaces the MIDI and loads the chosen melody into the active track.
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

    /// Loads part `part_idx` of the current MIDI into the active vocal track.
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

    /// Bakes the active track's melody into its own notes and turns off `close_gaps`.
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

    /// Conversion factor from reference time to current song time.
    pub fn scale(&self) -> f64 {
        match &self.midi {
            Some(m) if self.bpm > 0.0 => m.bpm / self.bpm,
            _ => 1.0,
        }
    }

    /// Melody of track `idx` in seconds at the current tempo (monophonic + optional close_gaps).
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

    /// Per-note expression aligned 1:1 with `self.track_melody(idx)`.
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

    /// Melody of the active track.
    pub fn melody(&self) -> Vec<MidiNote> {
        self.track_melody(self.active_track)
    }

    /// Per-note expressions of the active track.
    pub fn melody_exprs(&self) -> Vec<NoteExpr> {
        self.track_exprs(self.active_track)
    }

    /// Melodies of the other parallel tracks (for drawing ghost notes in the piano roll).
    pub fn ghost_melodies(&self) -> Vec<(usize, Vec<MidiNote>)> {
        (0..self.tracks.len())
            .filter(|&i| i != self.active_track && !self.tracks[i].muted)
            .map(|i| (i, self.track_melody(i)))
            .filter(|(_, m)| !m.is_empty())
            .collect()
    }

    /// Changes tempo without moving anything off its beat: notes, curves, and chords stay
    /// in the same bar (to follow the DAW tempo). With a MIDI loaded, notes are already in
    /// MIDI time and rescaled by `scale()`; without MIDI, they are in seconds.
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
                // cuts use the same time scale as notes
                for c in &mut tr.cuts {
                    *c *= k;
                }
            }
        }
        for tr in &mut self.tracks {
            let c = &mut tr.curves;
            for pts in [&mut c.pitch_cents, &mut c.breathiness, &mut c.energy, &mut c.tension, &mut c.pitch_abs] {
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

    /// Adds a note to `track` without changing which track is active.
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

    /// Adds a note to the active track (in seconds at the current tempo) and returns its index.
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

    /// Moves or resizes note `note_idx` in the active track and returns its new index.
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

    /// Deletes note `note_idx` from the active track.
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

    /// Updates the expression of note `note_idx` in the active track.
    pub fn set_note_expr(&mut self, note_idx: usize, expr: NoteExpr) {
        self.ensure_tracks();
        let tidx = self.active_track;
        let mel = self.track_melody(tidx);
        if note_idx >= mel.len() {
            return;
        }
        let mut exprs = self.track_exprs(tidx);
        // the toolbar and "Reset note" do not decide whether a trimmed note is hidden
        exprs[note_idx] = NoteExpr { hidden: exprs[note_idx].hidden, ..expr };
        let scale = self.scale().max(1e-6);
        self.tracks[tidx].notes = mel
            .iter()
            .zip(exprs)
            .map(|(n, e)| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr: e })
            .collect();
    }

    /// Notes of the chords part, in seconds at the chosen tempo.
    pub fn chord_notes(&self) -> Vec<MidiNote> {
        let (Some(m), Some(c)) = (&self.midi, self.chords_part) else { return Vec::new() };
        let Some(part) = m.parts.get(c) else { return Vec::new() };
        let scale = self.scale();
        part.notes.iter().map(|n| from_s(n, scale)).collect()
    }

    /// Resets the project to a blank new one, preserving the engine URL and default voice.
    pub fn reset_new(&mut self, default_voice: String) {
        let url = self.engine_url.clone();
        let epoch = self.view_epoch.wrapping_add(1);
        *self = SongState { engine_url: url, view_epoch: epoch, ..SongState::default() };
        self.tracks[0].voice = default_voice;
    }

    /// Short name of the current project (file stem or `"Untitled"`).
    pub fn project_name(&self) -> String {
        self.project_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map(str::to_string)
            .unwrap_or_else(|| t!("Untitled", "Sin título").into())
    }

    /// Saves the full project as `.vsp` JSON.
    pub fn save_to_file(&mut self, path: &Path) -> anyhow::Result<()> {
        self.ensure_tracks();
        let json = serde_json::to_string_pretty(self).context(t!("serialize project", "serializar proyecto"))?;
        std::fs::write(path, json).with_context(|| tf!("save {}", "guardar {}", path.display()))?;
        self.project_path = Some(path.to_path_buf());
        push_recent_project(path);
        Ok(())
    }

    /// Opens a saved `.vsp` project.
    pub fn load_from_file(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| tf!("read {}", "leer {}", path.display()))?;
        let mut s: Self = serde_json::from_str(&text).with_context(|| tf!("invalid project in {}", "proyecto inválido en {}", path.display()))?;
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

/// Recently opened or saved `.vsp` projects (only those still on disk).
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

/// Trims each note's duration so it does not overlap the next one (monophonic voice).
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

    fn four_notes() -> SongState {
        let mut s = SongState::default();
        s.ensure_tracks();
        let n = |start, midi| NoteS { start, duration: 0.5, midi, expr: NoteExpr::default() };
        s.active_mut().notes = vec![n(1.0, 60), n(1.5, 62), n(4.0, 64), n(4.5, 65)];
        s.active_mut().lyrics = "do re\nmi fa".into();
        s.active_mut().curves.energy = vec![vocalsynth_shared::api::CurvePoint { t: 1.2, v: 0.1 }, vocalsynth_shared::api::CurvePoint { t: 4.2, v: 0.9 }];
        s
    }

    #[test]
    fn project_without_cuts_is_a_single_piece() {
        let s = four_notes();
        let p = s.pieces(0);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].first, p[0].last), (0, 3));
        assert!((p[0].min_d + 1.0).abs() < 1e-9 && p[0].max_d.is_infinite());
        // a project saved before pieces were added opens without `cuts`
        let tr: VocalTrack = serde_json::from_str(r#"{"id":3,"name":"Voice","notes":[]}"#).unwrap();
        assert!(tr.cuts.is_empty());
    }

    #[test]
    fn pieces_follow_tempo_changes_and_track_shifts() {
        let mut s = four_notes();
        s.bpm = 120.0;
        assert!(s.cut_track_at(0, 1.9));
        assert!(s.set_bpm_keep_beats(60.0));
        let p = s.pieces(0);
        assert_eq!(p.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), [(0, 1), (2, 3)]);
        s.shift_track(0, 3.0);
        let p = s.pieces(0);
        assert_eq!(p.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), [(0, 1), (2, 3)]);
    }

    #[test]
    fn cut_move_join_and_delete_pieces() {
        let mut s = four_notes();
        // inside the 2nd note, closer to its end: cuts after it
        assert!(s.cut_track_at(0, 1.9));
        let p = s.pieces(0);
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].first, p[0].last, p[1].first, p[1].last), (0, 1, 2, 3));
        assert!(!s.cut_track_at(0, 2.5), "cut already exists in that gap");
        assert!(!s.cut_track_at(0, 0.2), "nothing to cut before the first note");
        // 2nd piece cannot overlap 1st: at most until they touch
        let (d, lo, hi) = s.move_piece(0, 1, -5.0).unwrap();
        assert!((d + 2.0).abs() < 1e-9, "{d}");
        assert!(lo < 4.0 && hi > 5.0);
        let tr = s.active();
        assert!((tr.notes[2].start - 2.0).abs() < 1e-9 && (tr.notes[3].start - 2.5).abs() < 1e-9);
        assert!((tr.curves.energy[1].t - 2.2).abs() < 1e-5, "the piece's curve moves with it");
        assert!((tr.curves.energy[0].t - 1.2).abs() < 1e-5, "the other piece's curve does not");
        assert_eq!(s.pieces(0).len(), 2, "still two pieces even when touching");
        // and back to the right
        let (d, _, _) = s.move_piece(0, 1, 1.0).unwrap();
        assert!((d - 1.0).abs() < 1e-9);
        assert_eq!(s.active().lyrics.split_whitespace().collect::<Vec<_>>(), ["do", "re", "mi", "fa"]);
        // join
        assert!(s.join_piece_with_next(0, 0));
        assert_eq!(s.pieces(0).len(), 1);
        // cut again and delete the first piece
        assert!(s.cut_track_at(0, 2.5));
        let (lo, hi) = s.delete_piece(0, 0).unwrap();
        assert!(lo < 1.0 && hi > 2.0);
        let tr = s.active();
        assert_eq!(tr.notes.iter().map(|n| n.midi).collect::<Vec<_>>(), [64, 65]);
        assert_eq!(tr.lyrics.split_whitespace().collect::<Vec<_>>(), ["mi", "fa"]);
        assert_eq!(tr.curves.energy.len(), 1);
        assert_eq!(s.pieces(0).len(), 1);
    }

    #[test]
    fn trimming_an_edge_hides_notes_and_extending_brings_them_back() {
        let mut s = four_notes();
        let vib = NoteExpr { vibrato: 0.6, ..Default::default() };
        s.set_note_expr(0, vib);
        // left edge to 1.4 s: the nearest note start is 1.5, so the first note is hidden
        let Some(Some((lo, hi))) = s.set_piece_edge(0, 0, true, 1.4) else { panic!("left trim") };
        assert!(lo <= 1.0 - 0.3 && hi > 1.0 && hi <= 1.5 + 1e-9, "silences the hidden note and its consonant: {lo}..{hi}");
        assert_eq!(s.pieces(0)[0].vis, Some((1, 3)));
        assert!(s.pieces(0)[0].vlo > 1.0, "block starts at the first visible note");
        // other edits rebuild the notes: the hidden note stays hidden, with its expression
        s.set_note_expr(3, NoteExpr { energy: 3.0, ..Default::default() });
        s.set_note_expr(0, NoteExpr::default()); // "reset note" does not unhide it
        assert!(s.track_exprs(0)[0].hidden);
        s.set_note_expr(0, vib);
        // right edge to 4.6 s: the nearest note end is 4.5, so the last note is hidden too
        let Some(Some((lo, hi))) = s.set_piece_edge(0, 0, false, 4.6) else { panic!("right trim") };
        assert!((4.5 - 1e-9..5.0).contains(&lo) && hi >= 5.4, "silences the hidden note and its tail: {lo}..{hi}");
        assert_eq!(s.pieces(0)[0].vis, Some((1, 2)));
        // you cannot trim away every note: one always stays
        s.set_piece_edge(0, 0, true, 9.0);
        assert_eq!(s.pieces(0)[0].vis, Some((2, 2)));
        // dragging both edges back out shows them all again, with syllables and expression
        assert_eq!(s.set_piece_edge(0, 0, true, 0.2), Some(None));
        assert_eq!(s.set_piece_edge(0, 0, false, 9.0), Some(None));
        assert_eq!(s.pieces(0)[0].vis, Some((0, 3)));
        let ex = s.track_exprs(0);
        assert!(ex.iter().all(|e| !e.hidden));
        assert!((ex[0].vibrato - 0.6).abs() < 1e-6 && (ex[3].energy - 3.0).abs() < 1e-6);
        assert_eq!(s.active().lyrics.split_whitespace().collect::<Vec<_>>(), ["do", "re", "mi", "fa"]);
        assert_eq!(s.set_piece_edge(0, 0, false, 9.0), None, "nothing changed");
    }

    #[test]
    fn extending_past_a_piece_takes_notes_from_its_neighbour() {
        let mut s = four_notes();
        assert!(s.cut_track_at(0, 1.9));
        // left edge of the 2nd piece to 1.4 s: it takes "re" from the 1st, which keeps "do"
        assert_eq!(s.set_piece_edge(0, 1, true, 1.4), Some(None));
        let p = s.pieces(0);
        assert_eq!(p.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), [(0, 0), (1, 3)]);
        // and the 1st piece can take it back from its right edge, never the last note
        s.set_piece_edge(0, 0, false, 9.0);
        let p = s.pieces(0);
        assert_eq!(p.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), [(0, 2), (3, 3)]);
    }

    #[test]
    fn a_neighbour_always_keeps_a_visible_note() {
        let mut s = four_notes();
        assert!(s.cut_track_at(0, 1.9));
        // 1st piece shows only "re"; the 2nd cannot take it
        s.set_piece_edge(0, 0, true, 1.4);
        assert_eq!(s.pieces(0)[0].vis, Some((1, 1)));
        assert_eq!(s.set_piece_edge(0, 1, true, 1.5), None, "nothing to take or show");
        let p = s.pieces(0);
        assert_eq!(p.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), [(0, 1), (2, 3)]);
        assert_eq!(p[0].vis, Some((1, 1)));
        // same from the right: the 2nd piece shows only "mi"
        s.set_piece_edge(0, 1, false, 4.6);
        s.set_piece_edge(0, 0, false, 9.0);
        let p = s.pieces(0);
        assert_eq!(p.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), [(0, 1), (2, 3)]);
        assert_eq!(p[1].vis, Some((2, 2)));
    }

    #[test]
    fn joining_trimmed_pieces_keeps_hidden_notes_until_shown() {
        let mut s = four_notes();
        assert!(s.cut_track_at(0, 1.9));
        s.set_piece_edge(0, 0, false, 1.6); // hides "re"
        assert!(s.join_piece_with_next(0, 0));
        let p = s.pieces(0);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].vis, Some((0, 3)), "the hidden note is now inside the piece");
        assert!(s.track_exprs(0)[1].hidden, "joining does not make it sing");
        assert!(s.show_note(1));
        assert!(!s.track_exprs(0)[1].hidden);
        assert!(!s.show_note(1), "already shown");
    }

    #[test]
    fn a_trimmed_piece_still_cannot_overlap_its_neighbour() {
        let mut s = four_notes();
        assert!(s.cut_track_at(0, 1.9));
        assert!(matches!(s.set_piece_edge(0, 1, true, 4.4), Some(Some(_))));
        // the hidden note counts: the piece stops where it would touch the 1st piece
        let (d, _, _) = s.move_piece(0, 1, -5.0).unwrap();
        assert!((d + 2.0).abs() < 1e-9, "{d}");
        let tr = s.active();
        assert!(tr.notes[2].start >= tr.notes[1].start + tr.notes[1].duration - 1e-9);
        assert!(s.track_exprs(0)[2].hidden, "moving keeps it hidden");
    }

    #[test]
    fn hidden_notes_are_not_sung_and_a_cut_word_keeps_its_text() {
        let n = |start, midi| MidiNote { start, duration: 0.5, midi };
        let mel = [n(0.0, 60), n(0.5, 62), n(1.0, 64)];
        let hidden = NoteExpr { hidden: true, ..Default::default() };
        let toks: Vec<String> = ["hel", "+", "lo"].map(String::from).to_vec();
        let (m, e, t) = visible_only(&mel, &[hidden, NoteExpr::default(), NoteExpr::default()], &toks);
        assert_eq!(m.len(), 2);
        assert!(e.iter().all(|e| !e.hidden));
        assert_eq!(t, ["hel", "lo"], "the first sung note does not start with a bare continuation");
        // the flag is never sent to the engine
        assert!(!serde_json::to_string(&e[0]).unwrap().contains("hidden"));
        let back: NoteExpr = serde_json::from_str(&serde_json::to_string(&hidden).unwrap()).unwrap();
        assert!(back.hidden, "but it is saved with the project");
    }

    #[test]
    fn shift_track_moves_notes_and_curves_and_clamps_at_zero() {
        let mut s = SongState::default();
        s.ensure_tracks();
        s.active_mut().notes = vec![
            NoteS { start: 1.0, duration: 0.5, midi: 60, expr: NoteExpr::default() },
            NoteS { start: 2.0, duration: 0.5, midi: 62, expr: NoteExpr::default() },
        ];
        s.active_mut().curves.pitch_abs = vec![vocalsynth_shared::api::CurvePoint { t: 1.1, v: 60.0 }];
        s.active_mut().curves.energy = vec![vocalsynth_shared::api::CurvePoint { t: 2.2, v: 0.5 }];
        assert!((s.shift_track(0, 0.75) - 0.75).abs() < 1e-9);
        let tr = s.active();
        assert!((tr.notes[0].start - 1.75).abs() < 1e-9 && (tr.notes[1].start - 2.75).abs() < 1e-9);
        assert!((tr.curves.pitch_abs[0].t - 1.85).abs() < 1e-5 && (tr.curves.energy[0].t - 2.95).abs() < 1e-5);
        // backward, at most until the first note touches 0
        let applied = s.shift_track(0, -5.0);
        assert!((applied + 1.75).abs() < 1e-9, "{applied}");
        assert!(s.active().notes[0].start.abs() < 1e-9);
        assert_eq!(s.shift_track(0, -1.0), 0.0);
        assert_eq!(s.shift_track(7, 1.0), 0.0, "non-existent track");
    }

    #[test]
    fn copy_to_another_voice_preserves_notes_lyrics_and_curves() {
        let mut s = SongState::default();
        s.ensure_tracks();
        {
            let tr = s.active_mut();
            tr.voice = "nishiren_power".into();
            tr.language = "es".into();
            tr.notes = vec![NoteS { start: 0.5, duration: 0.4, midi: 64, expr: NoteExpr::default() }];
            tr.lyrics = "hello".into();
            tr.curves.pitch_abs = vec![vocalsynth_shared::api::CurvePoint { t: 0.5, v: 64.1 }];
            tr.expression.speaker_mix.insert("power".into(), 1.0);
            tr.pan = -0.4;
            tr.muted = true;
        }
        let src_id = s.active().id;
        let i = s.copy_track_to_voice(0, "chiaki", "es", "Voice 1 · Chiaki", false);
        assert_eq!(s.tracks.len(), 2);
        assert_eq!(s.active_track, i);
        let (a, b) = (&s.tracks[0], &s.tracks[1]);
        assert_ne!(b.id, src_id);
        assert_eq!((b.voice.as_str(), b.language.as_str(), b.name.as_str()), ("chiaki", "es", "Voice 1 · Chiaki"));
        assert_eq!(b.notes, a.notes);
        assert_eq!(b.lyrics, a.lyrics);
        assert_eq!(b.curves, a.curves);
        assert_eq!(b.pan, a.pan);
        assert!(!b.muted, "copy is unmuted even if original is muted");
        assert!(b.expression.speaker_mix.is_empty(), "different voice without matching modes: clears style mix");
        assert_eq!(a.voice, "nishiren_power", "original is unchanged");
    }

    #[test]
    fn changing_tempo_preserves_beats() {
        let mut s = SongState::default();
        s.ensure_tracks();
        s.bpm = 120.0;
        s.add_note(1.0, 0.5, 60); // beat 2, half beat... at 120 BPM
        assert!(s.set_bpm_keep_beats(60.0));
        let m = s.melody();
        assert!((m[0].start - 2.0).abs() < 1e-6 && (m[0].duration - 1.0).abs() < 1e-6, "{m:?}");
        assert!(!s.set_bpm_keep_beats(60.0));
    }

    #[test]
    fn adding_note_to_other_track_keeps_active_track() {
        let mut s = SongState::default();
        s.ensure_tracks();
        s.add_track("Choir", "x");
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
            tracks: vec![VocalTrack { id: 1, name: "Voice 1".into(), notes, ..VocalTrack::default() }],
            bpm: 120.0,
            ..SongState::default()
        }
    }

    #[test]
    fn melody_closes_gaps_and_scales_tempo() {
        let mut s = song();
        let m = s.melody();
        assert_eq!(m[0].duration, 0.5); // gap closed
        assert_eq!(m[2].start, 2.0); // long rest stays
        s.close_gaps = false;
        assert!((s.melody()[0].duration - 0.48).abs() < 1e-9);
        s.bpm = 60.0; // at half tempo everything lasts twice as long
        assert_eq!(s.melody()[2].start, 4.0);
    }

    #[test]
    fn state_deserializes_without_new_fields() {
        let mut s: SongState = serde_json::from_str(r#"{"voice":"chiaki"}"#).unwrap();
        s.ensure_tracks();
        assert_eq!(s.active().voice, "chiaki");
        assert_eq!(s.engine_url, DEFAULT_URL);
        assert!(s.close_gaps);
    }

    #[test]
    fn edit_notes_from_empty() {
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
    fn parallel_tracks_harmony_and_solo_mute() {
        let mut s = song();
        let t2 = s.duplicate_track_transposed(0, 4, "Major 3rd", 0.4, 0.1);
        assert_eq!(t2, 1);
        assert_eq!(s.tracks.len(), 2);
        assert_eq!(s.track_melody(1)[0].midi, 73); // 69 + 4
        assert_eq!(s.ghost_melodies().len(), 1); // track 0 visible as ghost
        assert_eq!(s.audible_indices(), vec![0, 1]);
        s.tracks[1].solo = true;
        assert_eq!(s.audible_indices(), vec![1]);
        s.tracks[1].solo = false;
        s.tracks[0].muted = true;
        assert_eq!(s.audible_indices(), vec![1]);
    }

    #[test]
    fn save_and_load_vsp_project() {
        let mut s = song();
        s.tracks[0].voice = "chiaki".into();
        s.tracks[0].lyrics = "hello + world".into();
        s.duplicate_track_transposed(0, 7, "Fifth", -0.4, 0.1);
        let tmp = std::env::temp_dir().join("vocalsynth_test_proj.vsp");
        s.save_to_file(&tmp).unwrap();
        let loaded = SongState::load_from_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.tracks.len(), 2);
        assert_eq!(loaded.tracks[0].voice, "chiaki");
        assert_eq!(loaded.tracks[1].name, "Fifth");
        assert!((loaded.tracks[1].pan - (-0.4)).abs() < 1e-5);
    }
}

const MAJOR: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const MINOR: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];

/// Best-fitting key for the notes (duration inside the scale, tie-broken
/// by the tonic): returns (root 0..11, is_minor).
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

/// Shifts `midi` by `steps` scale degrees; an out-of-scale note preserves its
/// accidental relative to the lower scale degree.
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
    fn diatonic_harmony_f_minor() {
        // F minor: F G Ab Bb C Db Eb
        let notes: Vec<NoteS> = [65u8, 67, 68, 70, 72, 73, 75, 65, 72]
            .iter()
            .enumerate()
            .map(|(i, &m)| NoteS { start: i as f64, duration: 1.0, midi: m, expr: Default::default() })
            .collect();
        assert_eq!(detect_key(&notes), (5, true));
        assert_eq!(harmonize(65, 2, 5, true), 68); // F -> Ab (minor 3rd)
        assert_eq!(harmonize(68, 2, 5, true), 72); // Ab -> C (major 3rd)
        assert_eq!(harmonize(65, 4, 5, true), 72); // F -> C (5th)
        assert_eq!(harmonize(75, 2, 5, true), 79); // Eb -> G (wraps up an octave)
        assert_eq!(harmonize(72, -2, 5, true), 68); // C -> Ab (3rd below)
    }
}
