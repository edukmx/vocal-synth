//! Undo / redo: snapshots of the song taken whenever an edit settles (mouse released, typing
//! paused). Each settled change, whatever made it (piano roll, panels, AI agents, imports),
//! becomes one step.

use crate::state::SongState;

/// How many steps are kept.
const MAX_STEPS: usize = 100;

#[derive(Default)]
pub struct History {
    undo: Vec<SongState>,
    redo: Vec<SongState>,
    /// Last settled state: what an undo goes back to from the next change.
    base: Option<SongState>,
}

/// The parts of the song an edit can change (not the engine URL, the open file, the
/// selected track or view counters).
fn same_content(a: &SongState, b: &SongState) -> bool {
    a.tracks == b.tracks
        && a.midi == b.midi
        && a.midi_path == b.midi_path
        && a.melody_part == b.melody_part
        && a.chords_part == b.chords_part
        && a.close_gaps == b.close_gaps
        && a.bpm == b.bpm
        && a.style == b.style
        && a.theme == b.theme
        && a.key == b.key
        && a.chord_spans == b.chord_spans
}

impl History {
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Forget everything (new or opened project).
    pub fn reset(&mut self) {
        *self = History::default();
    }

    /// Call once per frame. With `settled` (no edit in progress), a change since the last
    /// settled state becomes an undo step.
    pub fn observe(&mut self, song: &SongState, settled: bool) {
        let Some(base) = &self.base else {
            self.base = Some(song.clone());
            return;
        };
        if !settled || same_content(base, song) {
            return;
        }
        if base.bpm != song.bpm || base.project_path != song.project_path {
            // another tempo (the DAW's) or another project: older steps no longer fit
            self.reset();
            self.base = Some(song.clone());
            return;
        }
        let prev = self.base.replace(song.clone()).expect("base");
        self.undo.push(prev);
        if self.undo.len() > MAX_STEPS {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Go back one step. Returns the ids of the tracks whose content changed.
    pub fn undo(&mut self, song: &mut SongState) -> Option<Vec<u64>> {
        self.observe(song, true);
        let prev = self.undo.pop()?;
        self.redo.push(song.clone());
        Some(self.apply(song, prev))
    }

    /// Go forward one step. Returns the ids of the tracks whose content changed.
    pub fn redo(&mut self, song: &mut SongState) -> Option<Vec<u64>> {
        self.observe(song, true);
        let next = self.redo.pop()?;
        self.undo.push(song.clone());
        Some(self.apply(song, next))
    }

    fn apply(&mut self, song: &mut SongState, mut to: SongState) -> Vec<u64> {
        // keep what is not part of the edit
        to.engine_url = song.engine_url.clone();
        to.project_path = song.project_path.clone();
        to.view_epoch = song.view_epoch;
        to.active_track = to.active_track.min(to.tracks.len().saturating_sub(1));
        let changed: Vec<u64> = to
            .tracks
            .iter()
            .filter(|t| !song.tracks.iter().any(|o| o.id == t.id && o.sings_like(t)))
            .map(|t| t.id)
            .collect();
        *song = to;
        self.base = Some(song.clone());
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::NoteS;

    fn song_with(n: usize) -> SongState {
        let mut s = SongState::default();
        s.ensure_tracks();
        s.active_mut().notes = (0..n).map(|i| NoteS { start: i as f64, duration: 0.5, midi: 60, expr: Default::default() }).collect();
        s
    }

    #[test]
    fn undo_and_redo_settled_steps() {
        let mut h = History::default();
        let mut s = song_with(1);
        h.observe(&s, true);
        // a drag in progress is not a step yet
        s.active_mut().notes[0].start = 0.3;
        h.observe(&s, false);
        assert!(!h.can_undo());
        s.active_mut().notes[0].start = 0.5;
        h.observe(&s, true);
        assert!(h.can_undo());
        s.active_mut().notes.push(NoteS { start: 2.0, duration: 0.5, midi: 62, expr: Default::default() });
        h.observe(&s, true);

        let id = s.active().id;
        assert_eq!(h.undo(&mut s), Some(vec![id]));
        assert_eq!(s.active().notes.len(), 1);
        assert_eq!(h.undo(&mut s), Some(vec![id]));
        assert_eq!(s.active().notes[0].start, 0.0, "back before the drag, not to its middle");
        assert_eq!(h.undo(&mut s), None);
        assert!(h.can_redo());
        h.redo(&mut s).unwrap();
        h.redo(&mut s).unwrap();
        assert_eq!(s.active().notes.len(), 2);
        assert!(!h.can_redo());
        // a new edit after an undo drops the redo steps
        h.undo(&mut s).unwrap();
        s.active_mut().lyrics = "la".into();
        h.observe(&s, true);
        assert!(!h.can_redo());
    }

    #[test]
    fn another_project_or_tempo_clears_history() {
        let mut h = History::default();
        let mut s = song_with(1);
        h.observe(&s, true);
        s.active_mut().notes.clear();
        h.observe(&s, true);
        assert!(h.can_undo());
        s.bpm = 90.0;
        h.observe(&s, true);
        assert!(!h.can_undo(), "steps at another tempo would put notes out of place");
        // the selected track and the engine URL are not edits
        s.active_track = 0;
        s.engine_url = "http://x".into();
        h.observe(&s, true);
        assert!(!h.can_undo());
    }
}
