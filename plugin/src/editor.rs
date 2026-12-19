//! The UI: transport bar on top, sidebar (singer, MIDI, AI lyrics),
//! piano roll as the main view, and status bar.
//! Engine calls run on background threads and drop their results into an inbox
//! that the UI collects on the next frame.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nih_plug::prelude::*;
use nih_plug_egui::egui::{self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use nih_plug_egui::create_egui_editor;
use vocalsynth_shared::api::{plain, Expression, LyricsRequest, LyricsResponse, Note, RenderRequest, Voice};
use vocalsynth_shared::http::{api_key, EngineClient, Transcription};
use vocalsynth_shared::midi::{self, MidiNote};
use vocalsynth_shared::song::{lines_to_lyrics, lyrics_to_lines, phrase_ranges};

use crate::bridge::{Bridge, BridgeCmd};
use crate::playback::{mix_to_stereo_wav, MixStem, Shared, Track, CMD_PLAY, CMD_STOP};
use crate::roll::{self, View, WaveLane};
use crate::state::{recent_projects, NoteS, SongState, STYLES};
use crate::theme as t;
use crate::{VsParams, STANDALONE};

/// Placeholder syllable for notes without lyrics (standard in vocal editors).
const PLACEHOLDER: &str = "la";

enum Done {
    /// DiffSinger voices + RVC models available on the engine.
    Voices(anyhow::Result<(Vec<Voice>, Vec<String>)>),
    /// `(track_id, melody, result)` to apply lyrics to the right track.
    Lyrics(u64, Vec<MidiNote>, anyhow::Result<LyricsResponse>),
    /// One or more rendered stems `(track_id, Track)` + optional warning/error
    /// + whether they were rendered in final quality (50 steps) or draft.
    Render(Vec<(u64, Track)>, Option<String>, bool),
    /// Results from native file dialogs (run on a background thread to avoid blocking DAW/UI).
    OpenProject(Option<PathBuf>),
    SaveProject(Option<PathBuf>),
    ImportMidi(Option<PathBuf>),
    ExportWav(Option<PathBuf>),
    ExportMidi(Option<PathBuf>),
    /// Selected file for importing a sung vocal.
    ImportVocalFile(Option<PathBuf>),
    /// What the engine heard in that vocal.
    ImportVocal(PathBuf, anyhow::Result<Transcription>),
}

#[derive(Default)]
struct Ui {
    inbox: Arc<Mutex<Vec<Done>>>,
    busy: Option<&'static str>,
    status: String,
    error: bool,
    voices: Vec<Voice>,
    connected: bool,
    started: bool,
    view: View,
    /// Rendered audio by `VocalTrack.id`.
    rendered: HashMap<u64, Arc<Track>>,
    /// Changes (edited notes, new singer) requiring a re-render of the active track.
    rerender: bool,
    /// Mix changes (volume, pan, mute, solo) that only need to update the mixer.
    mix_dirty: bool,
    /// Unsaved changes in the `.vsp` project.
    dirty: bool,
    /// Cached list of recent projects.
    recent: Vec<PathBuf>,
    /// Last seen revision from the MCP bridge (to refresh the mix immediately).
    seen_bridge_rev: u64,
    /// Diatonic harmonies only copy from the playhead onward.
    chorus_only: bool,
    /// Playhead position in seconds (for "from playhead only").
    view_cursor_s: f64,
    /// Whether the native window has been made resizable (standalone only).
    window_ready: bool,
    /// RVC models on the engine (optional timbre conversion after DiffSinger).
    rvc_models: Vec<String>,
    /// Tracks whose current audio was rendered in final quality (not draft).
    final_ids: std::collections::HashSet<u64>,
    /// WAV export requested: open the dialog once final-quality rendering finishes.
    pending_export: bool,
    /// Selected sung vocal file waiting to be sent to the engine.
    pending_import: Option<PathBuf>,
    /// Last keystroke in the full-lyrics box (re-renders after a pause).
    lyrics_typed_at: Option<Instant>,
    /// Undo / redo history.
    history: crate::undo::History,
    /// Open the export dialog on the next frame (needs `ctx`).
    open_export_dialog: bool,
    /// Singer portraits, uploaded the first time they are drawn.
    portraits: HashMap<&'static str, egui::TextureHandle>,
    /// In-progress MIDI recording take.
    rec: Take,
    /// MIDI settings window open (standalone app).
    show_midi: bool,
    /// Choir tracks created when recording chords: (base track id, voice) -> track id.
    chord_tracks: HashMap<(u64, usize), u64>,
    /// Tracks (by id) queued to re-render as soon as the engine is free.
    pending_render: Vec<u64>,
    /// Last tempo change received from the DAW (re-renders once stabilized).
    tempo_changed: Option<Instant>,
    /// "Connect to Agents" (MCP) modal open.
    show_agents: bool,
    /// Active tab in the "Connect to Agents" modal.
    agent_tab: AgentTab,
    /// Last item copied to clipboard (to show "Copied").
    copied_tag: Option<(&'static str, Instant)>,
    /// Track audio with its effects applied, by `VocalTrack.id` (`rendered` stays dry).
    fx_cache: HashMap<u64, FxDone>,
    /// Effects processed in the background, waiting to be picked up.
    fx_inbox: Arc<Mutex<Vec<(u64, FxDone)>>>,
    /// Tracks whose effects are being processed.
    fx_busy: std::collections::HashSet<u64>,
}

/// A track's audio with its effects: for which dry audio and settings. `Weak` holds the
/// address (so a new render can never reuse it) without keeping the samples alive.
struct FxDone {
    src: std::sync::Weak<Track>,
    fx: crate::fx::TrackFx,
    track: Arc<Track>,
    wet: Option<Arc<crate::fx::Wet>>,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum AgentTab {
    #[default]
    Codex,
    Claude,
    Other,
}

/// Notes currently being recorded from the keyboard.
#[derive(Default)]
struct Take {
    /// Track receiving the lead voice (the active track when recording started).
    base: Option<u64>,
    /// Held keys: note -> (start second, voice lane).
    held: HashMap<u8, (f64, usize)>,
    /// Tracks that received notes during this take.
    touched: Vec<u64>,
}

impl Ui {
    fn ok(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.error = false;
    }
    fn fail(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.error = true;
    }

    /// Spawns `job` on a background thread; its result lands in the inbox and wakes the UI.
    fn spawn(&mut self, ctx: &egui::Context, what: &'static str, job: impl FnOnce() -> Done + Send + 'static) {
        self.busy = Some(what);
        self.ok(format!("{what}…"));
        let inbox = self.inbox.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let done = job();
            inbox.lock().unwrap().push(done);
            ctx.request_repaint();
        });
    }
}

impl Ui {
    /// Currently singing (render in progress): notes and lyrics are read-only.
    fn is_singing(&self) -> bool {
        self.busy.is_some_and(|b| b.starts_with(t!("Singing", "Cantando")))
    }
}

fn client(url: &str) -> anyhow::Result<EngineClient> {
    Ok(EngineClient::new(url, api_key()?))
}

/// Lyrics as one token per note. When empty: "la" on every note (placeholder).
/// If the text doesn't match the melody, returns whatever tokens exist plus the problems.
struct Lyrics {
    tokens: Vec<String>,
    placeholder: bool,
    problems: Vec<String>,
}

fn lyrics_of_text(text: &str, melody: &[MidiNote]) -> Lyrics {
    if text.trim().is_empty() {
        return Lyrics { tokens: vec![PLACEHOLDER.to_string(); melody.len()], placeholder: true, problems: vec![] };
    }
    match lines_to_lyrics(text, melody) {
        Ok(tokens) => Lyrics { tokens, placeholder: false, problems: vec![] },
        Err(problems) => {
            let mut tokens: Vec<String> = text.split_whitespace().map(str::to_string).collect();
            tokens.resize(melody.len(), PLACEHOLDER.to_string());
            Lyrics { tokens, placeholder: false, problems }
        }
    }
}

fn lyrics_of(song: &SongState, melody: &[MidiNote]) -> Lyrics {
    lyrics_of_text(&song.active().lyrics, melody)
}

/// Stems of the audible tracks. For playback (`exact` false) a track with effects uses the
/// processed audio of its current render, even with slightly older settings while the new
/// ones are processed. For export (`exact` true) effects always match the current settings:
/// if they are not ready yet, they are processed here.
fn build_audible_stems(st: &Ui, song: &SongState, exact: bool) -> Vec<MixStem> {
    song.audible_indices()
        .into_iter()
        .filter_map(|i| {
            let tr = &song.tracks[i];
            let audio = st.rendered.get(&tr.id)?.clone();
            if !tr.fx.any_on() {
                return Some(MixStem::new(audio, tr.volume, tr.pan));
            }
            let cached = st
                .fx_cache
                .get(&tr.id)
                .filter(|d| std::ptr::eq(d.src.as_ptr(), Arc::as_ptr(&audio)) && (!exact || d.fx == tr.fx))
                .map(|d| (d.track.clone(), d.wet.clone()));
            let processed = cached.or_else(|| {
                exact.then(|| {
                    let (t, w) = crate::fx::process(&audio, &tr.fx);
                    (Arc::new(t), w.map(Arc::new))
                })
            });
            Some(match processed {
                Some((t, w)) => MixStem::new(t, tr.volume, tr.pan).with_wet(w, tr.volume, tr.pan),
                None => MixStem::new(audio, tr.volume, tr.pan),
            })
        })
        .collect()
}

/// Keeps each track's effects up to date: picks up processed audio and starts processing
/// (in the background, one job per track at a time) when the audio or the settings change.
fn update_fx(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let done: Vec<(u64, FxDone)> = std::mem::take(&mut *st.fx_inbox.lock().unwrap());
    for (id, d) in done {
        st.fx_busy.remove(&id);
        st.fx_cache.insert(id, d);
        st.mix_dirty = true;
    }
    st.fx_cache.retain(|id, _| song.tracks.iter().any(|t| t.id == *id && t.fx.any_on()));
    for tr in &song.tracks {
        if !tr.fx.any_on() || st.fx_busy.contains(&tr.id) {
            continue;
        }
        let Some(audio) = st.rendered.get(&tr.id).cloned() else { continue };
        let src = Arc::downgrade(&audio);
        if st.fx_cache.get(&tr.id).is_some_and(|d| std::ptr::eq(d.src.as_ptr(), Arc::as_ptr(&audio)) && d.fx == tr.fx) {
            continue;
        }
        st.fx_busy.insert(tr.id);
        let (id, fx, inbox, ctx) = (tr.id, tr.fx, st.fx_inbox.clone(), ctx.clone());
        std::thread::spawn(move || {
            let (track, wet) = crate::fx::process(&audio, &fx);
            inbox.lock().unwrap().push((id, FxDone { src, fx, track: Arc::new(track), wet: wet.map(Arc::new) }));
            ctx.request_repaint();
        });
    }
}

fn publish_mix(st: &Ui, song: &SongState, shared: &Shared) {
    shared.publish_mix(build_audible_stems(st, song, false));
}

pub fn create(params: Arc<VsParams>, shared: Arc<Shared>, bridge: Arc<Bridge>) -> Option<Box<dyn Editor>> {
    let egui_state = params.editor_state.clone();
    let win_state = egui_state.clone();
    create_egui_editor(egui_state, Ui::default(), |ctx, st: &mut Ui| {
        t::apply(ctx);
        // When closing the editor, the DAW destroys the window and its graphics context:
        // portrait textures from the previous window no longer exist and must be re-uploaded.
        st.portraits.clear();
        // Inside a DAW, keys unused by the UI pass through to the host (computer MIDI keyboard,
        // Space): otherwise clicking here would stop the DAW from receiving notes.
        nih_plug_egui::PASS_KEYS_TO_HOST.store(!STANDALONE.load(Ordering::Relaxed), Ordering::Relaxed);
    }, move |ctx, setter, st| {
        if STANDALONE.load(Ordering::Relaxed) {
            crate::window::sync(&win_state, &mut st.window_ready);
        }
        shared.collect_garbage();
        bridge.busy.store(st.busy.is_some(), Ordering::Release);
        // Full window background (no unpainted gaps between panels).
        ctx.layer_painter(egui::LayerId::background()).rect_filled(ctx.screen_rect(), 0.0, t::PANEL);
        let mut song = params.song.lock().unwrap();
        song.ensure_tracks();
        receive(st, &mut song, &shared, &bridge);
        follow_host_tempo(&shared, st, &mut song);
        record_midi(&shared, st, &mut song);
        if !st.pending_render.is_empty() && st.busy.is_none() && st.connected && st.view.dragging().is_none() && !st.view.is_moving_clip() && st.view.editing.is_none() {
            let ids = std::mem::take(&mut st.pending_render);
            let idx: Vec<usize> = song.tracks.iter().enumerate().filter(|(_, t)| ids.contains(&t.id)).map(|(i, _)| i).collect();
            if !idx.is_empty() {
                render_tracks(ctx, &shared, st, &song, &idx, false);
            }
        }
        if std::mem::take(&mut st.open_export_dialog) {
            spawn_export_wav_dialog(ctx, st, &song);
        }
        if !st.started {
            st.started = true;
            st.recent = recent_projects();
            fetch_voices(ctx, st, &song);
        }
        // Dropping a .vsp or .mid onto the window opens/loads it automatically.
        if let Some(path) = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone())) {
            let is_project = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("vsp") || e.eq_ignore_ascii_case("json"));
            if is_project {
                open_project_path(st, &mut song, &shared, &path);
            } else {
                song.midi_path = path.to_string_lossy().into_owned();
                load_midi(st, &mut song);
            }
        }

        let melody = song.melody();
        let melody_exprs = song.melody_exprs();
        let active_curves = song.active().curves.clone();
        let ghosts = song.ghost_melodies();
        let lyrics = lyrics_of(&song, &melody);
        let has_audio = !build_audible_stems(st, &song, false).is_empty();

        // Keyboard shortcuts: Space (play/stop), Cmd+N (new), Cmd+O (open), Cmd+S / Cmd+Shift+S
        // (save), Cmd+Z / Cmd+Shift+Z (undo / redo). While typing in a text box, Cmd+Z undoes text.
        if !ctx.wants_keyboard_input() && st.view.editing.is_none() {
            let (space, cmd, shift, key_n, key_o, key_s, key_z, key_y) = ctx.input(|i| {
                (
                    i.key_pressed(Key::Space),
                    i.modifiers.command,
                    i.modifiers.shift,
                    i.key_pressed(Key::N),
                    i.key_pressed(Key::O),
                    i.key_pressed(Key::S),
                    i.key_pressed(Key::Z),
                    i.key_pressed(Key::Y),
                )
            });
            if cmd && ((shift && key_z) || key_y) {
                undo_redo(st, &mut song, &shared, true);
            } else if cmd && key_z {
                undo_redo(st, &mut song, &shared, false);
            } else if space {
                toggle_play(&shared, has_audio || shared.rec_armed.load(Ordering::Relaxed));
            } else if cmd && key_n {
                new_project(st, &mut song, &shared);
            } else if cmd && key_o {
                spawn_open_project_dialog(ctx, st);
            } else if cmd && shift && key_s {
                spawn_save_project_dialog(ctx, st, &song);
            } else if cmd && key_s {
                save_project_or_dialog(ctx, st, &mut song);
            }
        }

        top_bar(ctx, setter, &params, &shared, st, &mut song, &melody, &lyrics, has_audio);
        status_bar(ctx, &shared, st, &song);
        side_panel(ctx, &shared, st, &mut song, &melody, &lyrics);

        egui::CentralPanel::default().frame(egui::Frame::default().fill(t::BG)).show(ctx, |ui| {
            let singers: Vec<(Option<egui::TextureId>, String)> = song
                .tracks
                .iter()
                .map(|tr| {
                    let bank = bank_of(&tr.voice).to_string();
                    match SINGERS.iter().find(|x| x.bank == bank) {
                        Some(info) => (Some(portrait(ctx, st, info).id()), info.name.to_string()),
                        None => (None, bank),
                    }
                })
                .collect();
            let lanes: Vec<WaveLane<'_>> = song
                .tracks
                .iter()
                .enumerate()
                .map(|(i, tr)| WaveLane {
                    name: &tr.name,
                    active: i == song.active_track,
                    muted: tr.muted,
                    track: st.rendered.get(&tr.id),
                    portrait: singers[i].0,
                    singer: &singers[i].1,
                    pieces: song.pieces(i),
                })
                .collect();
            // Notes currently being recorded (keys still held): grow up to the playhead.
            let rec_now = shared.rec_pos_s.load(Ordering::Relaxed) as f64;
            let recording: Vec<(f64, f64, u8)> = if rec_now.is_finite() {
                st.rec.held.iter().map(|(n, (start, _))| (*start, rec_now.max(*start + 0.02), *n)).collect()
            } else {
                Vec::new()
            };
            let inp = roll::Input {
                melody: &melody,
                exprs: &melody_exprs,
                curves: &active_curves,
                ghosts: &ghosts,
                tokens: &lyrics.tokens,
                placeholder: lyrics.placeholder,
                chords: &song.chord_spans,
                bpm: song.bpm,
                lanes: &lanes,
                position_s: shared.position_s.load(Ordering::Relaxed),
                seek_s: shared.seek_s.load(Ordering::Relaxed),
                view_epoch: song.view_epoch,
                held_keys: shared.held_keys(),
                recording: &recording,
                locked: st.is_singing(),
            };
            for ev in roll::show(ui, &mut st.view, &inp) {
                match ev {
                    roll::Event::Seek(s) => {
                        shared.seek_s.store(s as f32, Ordering::Relaxed);
                        if shared.previewing.load(Ordering::Relaxed) {
                            shared.command.store(CMD_PLAY, Ordering::Release);
                        }
                    }
                    roll::Event::SelectTrack(idx) => {
                        if idx < song.tracks.len() {
                            song.active_track = idx;
                            st.view.selected = None;
                            st.view.editing = None;
                        }
                    }
                    roll::Event::SetToken(i, word) => {
                        let mut tokens = lyrics.tokens.clone();
                        // One note = one token: no internal whitespace.
                        tokens[i] = word.split_whitespace().collect::<Vec<_>>().join("");
                        song.active_mut().lyrics = lyrics_to_lines(&melody, &tokens);
                        st.rerender = true;
                        st.dirty = true;
                    }
                    roll::Event::Audition(note) => shared.audition(note),
                    roll::Event::AddNote(start_s, dur_s, midi) => {
                        song.bake_melody();
                        let idx = song.add_note(start_s, dur_s, midi);
                        st.view.selected = Some(idx);
                        st.rerender = true;
                        st.dirty = true;
                    }
                    roll::Event::UpdateNote(idx, start_s, dur_s, midi) => {
                        song.bake_melody();
                        st.view.selected = song.update_note(idx, start_s, dur_s, midi);
                        st.rerender = true;
                        st.dirty = true;
                    }
                    roll::Event::DeleteNote(idx) => {
                        song.bake_melody();
                        song.delete_note(idx);
                        st.rerender = true;
                        st.dirty = true;
                    }
                    roll::Event::SetNoteExpr(idx, expr) => {
                        song.bake_melody();
                        song.set_note_expr(idx, expr);
                        st.rerender = true;
                        st.dirty = true;
                    }
                    roll::Event::DrawCurvePoint(kind, pt) => {
                        let pts = kind.points_mut(&mut song.active_mut().curves);
                        // Replace very close points (< 15 ms) to keep the curve clean.
                        pts.retain(|p| (p.t - pt.t).abs() >= 0.015);
                        pts.push(pt);
                        pts.sort_by(|a, b| a.t.total_cmp(&b.t));
                        st.dirty = true;
                    }
                    roll::Event::ClearCurve(kind) => {
                        kind.points_mut(&mut song.active_mut().curves).clear();
                        st.dirty = true;
                    }
                    roll::Event::CommitCurve => {
                        st.rerender = true;
                    }
                    roll::Event::MovePiece(li, k, delta_s) if song.pieces(li).len() > 1 => {
                        // multiple pieces: gaps between phrases change, so re-render;
                        // meanwhile splice the piece's audio to see and hear it immediately
                        if let Some((d, lo, hi)) = song.move_piece(li, k, delta_s) {
                            piece_audio_edit(st, &song, li, lo, hi, Some(d));
                        }
                    }
                    roll::Event::CutAt(li, t_s) => {
                        if song.cut_track_at(li, t_s) {
                            st.dirty = true;
                        } else {
                            st.status = t!("No notes on both sides to split there", "No hay notas a los dos lados para cortar ahí").into();
                        }
                    }
                    roll::Event::JoinPiece(li, k) => {
                        if song.join_piece_with_next(li, k) {
                            st.dirty = true;
                        }
                    }
                    roll::Event::PieceEdge(li, k, left, t_s) => {
                        match song.set_piece_edge(li, k, left, t_s) {
                            // trimmed: silence the now-hidden notes at once, then re-render
                            Some(Some((lo, hi))) => piece_audio_edit(st, &song, li, lo, hi, None),
                            // extended: the shown notes have no audio yet
                            Some(None) => {
                                if let Some(tr) = song.tracks.get(li) {
                                    if !st.pending_render.contains(&tr.id) {
                                        st.pending_render.push(tr.id);
                                    }
                                }
                                st.dirty = true;
                            }
                            None => {}
                        }
                    }
                    roll::Event::ShowNote(i) => {
                        if song.show_note(i) {
                            let id = song.active().id;
                            if !st.pending_render.contains(&id) {
                                st.pending_render.push(id);
                            }
                            st.dirty = true;
                        }
                    }
                    roll::Event::DeletePiece(li, k) => {
                        if let Some((lo, hi)) = song.delete_piece(li, k) {
                            piece_audio_edit(st, &song, li, lo, hi, None);
                        }
                    }
                    roll::Event::MovePiece(li, _, delta_s) => {
                        // single block: shift everything together without re-rendering
                        let applied = song.shift_track(li, delta_s);
                        if applied != 0.0 {
                            // shift the rendered audio by the same amount: no need to re-render
                            if let Some(tr) = song.tracks.get(li) {
                                if let Some(a) = st.rendered.get(&tr.id) {
                                    // audio is in seconds at its render tempo (in a DAW it may
                                    // briefly differ from song tempo): preserve the same beat count
                                    let mut moved = (**a).clone();
                                    let k = if a.bpm > 0.0 && song.bpm > 0.0 { song.bpm / a.bpm } else { 1.0 };
                                    moved.start_s += applied * k;
                                    st.rendered.insert(tr.id, Arc::new(moved));
                                }
                            }
                            st.mix_dirty = true;
                            st.dirty = true;
                            st.view.selected = None;
                        }
                    }
                }
            }
        });

        update_fx(ctx, st, &song);
        if st.mix_dirty {
            st.mix_dirty = false;
            publish_mix(st, &song, &shared);
        }

        // Remote commands from the MCP/CLI bridge (render, play/stop, export WAV, clear audio)
        for cmd in bridge.take_cmds() {
            match cmd {
                BridgeCmd::RenderAll if st.busy.is_none() => {
                    let all: Vec<usize> = (0..song.tracks.len()).collect();
                    render_tracks(ctx, &shared, st, &song, &all, true);
                }
                BridgeCmd::RenderTrack(idx) if st.busy.is_none() && idx < song.tracks.len() => {
                    render_tracks(ctx, &shared, st, &song, &[idx], true);
                }
                BridgeCmd::Play(seek_s) => {
                    if let Some(s) = seek_s {
                        shared.seek_s.store(s.max(0.0), Ordering::Relaxed);
                    }
                    shared.command.store(CMD_PLAY, Ordering::Release);
                }
                BridgeCmd::Stop => {
                    shared.command.store(CMD_STOP, Ordering::Release);
                }
                BridgeCmd::ClearAudio => {
                    st.rendered.clear();
                    shared.command.store(CMD_STOP, Ordering::Release);
                    publish_mix(st, &song, &shared);
                }
                BridgeCmd::ExportWav(path) => {
                    export_wav_to_path(st, &song, &path);
                }
                _ => {}
            }
        }
        let cur_rev = bridge.revision.load(Ordering::Acquire);
        if cur_rev != st.seen_bridge_rev {
            st.seen_bridge_rev = cur_rev;
            publish_mix(st, &song, &shared);
        }

        // Selected sung vocal: send it to the engine as soon as no other job is running.
        if st.busy.is_none() {
            if let Some(path) = st.pending_import.take() {
                let url = song.engine_url.clone();
                st.spawn(ctx, t!("Listening to vocal (notes and lyrics)", "Escuchando la voz (notas y letra)"), move || {
                    let r = read_vocal_as_wav(&path).and_then(|wav| client(&url)?.transcribe(&wav, ""));
                    Done::ImportVocal(path, r)
                });
            }
        }

        // History: a change becomes a step once the edit settles (mouse released, not typing,
        // no syllable editor open).
        let settled = !ctx.input(|i| i.pointer.any_down())
            && !ctx.wants_keyboard_input()
            && st.lyrics_typed_at.is_none()
            && st.view.dragging().is_none()
            && !st.view.is_drawing_curve()
            && !st.view.is_moving_clip()
            && st.view.editing.is_none();
        st.history.observe(&song, settled);

        // Re-render the active track after an edit without clobbering an in-progress render.
        // Hand-typed lyrics: render after 1 s of inactivity (not on every keystroke).
        if st.lyrics_typed_at.is_some_and(|t| t.elapsed() > Duration::from_secs(1)) {
            st.lyrics_typed_at = None;
            st.rerender = true;
        }

        // Re-render after a change, without clobbering an in-progress render or interrupting
        // an ongoing edit (drag, curve, or open syllable box in the piano roll).
        if st.rerender
            && st.busy.is_none()
            && st.lyrics_typed_at.is_none()
            && st.view.dragging().is_none()
            && !st.view.is_drawing_curve()
            && !st.view.is_moving_clip()
            && st.view.editing.is_none()
        {
            st.rerender = false;
            let melody = song.melody();
            let lyrics = lyrics_of(&song, &melody);
            if st.connected && !song.active().voice.is_empty() && !melody.is_empty() {
                match lyrics.problems.first() {
                    Some(p) => st.fail(tf!("Skipping re-render: lyrics no longer match notes ({p})", "No se vuelve a cantar: la letra ya no cuadra con las notas ({p})")),
                    None => render_tracks(ctx, &shared, st, &song, &[song.active_track], false),
                }
            }
        }

        #[cfg(target_os = "macos")]
        if st.show_midi {
            midi_settings_window(ctx, st);
        }
        if st.show_agents {
            agents_modal(ctx, st, &bridge);
        }

        // The MIDI keyboard can sound at any time: repaint frequently so keys
        // light up without waiting for mouse movement.
        ctx.request_repaint_after(Duration::from_millis(40));
        if shared.previewing.load(Ordering::Relaxed)
            || !shared.position_s.load(Ordering::Relaxed).is_nan()
            || st.busy.is_some()
            || shared.rec_armed.load(Ordering::Relaxed)
            || st.tempo_changed.is_some()
            || shared.host_playing.load(Ordering::Relaxed)
            || shared.held_keys() != 0
        {
            ctx.request_repaint_after(Duration::from_millis(30));
        }
    })
}

/// Inside a DAW the song tempo always follows the project tempo. Notes keep
/// their beat positions; rendered audio is re-rendered once the tempo stabilizes.
fn follow_host_tempo(shared: &Shared, st: &mut Ui, song: &mut SongState) {
    let host = shared.host_bpm.load(Ordering::Relaxed) as f64;
    if !STANDALONE.load(Ordering::Relaxed) && host > 0.0 && song.set_bpm_keep_beats(host) {
        st.tempo_changed = Some(Instant::now());
        st.dirty = true;
    }
    shared.song_bpm.store(song.bpm as f32, Ordering::Relaxed);
    if st.tempo_changed.is_some_and(|t| t.elapsed() > Duration::from_millis(800)) {
        st.tempo_changed = None;
        // Previously rendered audio used the old tempo: re-render at the new tempo.
        let stale: Vec<u64> = song
            .tracks
            .iter()
            .filter(|t| st.rendered.get(&t.id).is_some_and(|r| (r.bpm - song.bpm).abs() > 0.005))
            .map(|t| t.id)
            .collect();
        for id in stale {
            if !st.pending_render.contains(&id) {
                st.pending_render.push(id);
            }
        }
    }
}

/// Voice (track) assignment for a new key. Only a chord (notes starting almost simultaneously)
/// splits voices from high (voice 0) to low; a legato melody stays on voice 0 and
/// `resolve_overlaps` trims the previous note where the next one starts.
fn assign_lane(held: &mut HashMap<u8, (f64, usize)>, note: u8, t: f64, window: f64) {
    held.insert(note, (t, 0));
    let mut group: Vec<u8> = held.iter().filter(|(_, h)| (t - h.0).abs() < window).map(|(n, _)| *n).collect();
    if group.len() < 2 {
        return;
    }
    // Voices already occupied by keys held from earlier (outside the chord).
    let busy: Vec<usize> = held.iter().filter(|(n, _)| !group.contains(n)).map(|(_, h)| h.1).collect();
    group.sort_unstable_by(|a, b| b.cmp(a));
    let mut free = (0..).filter(|l| *l == 0 || !busy.contains(l));
    for n in group {
        let l = free.next().unwrap_or(0);
        if let Some(h) = held.get_mut(&n) {
            h.1 = l;
        }
    }
}

/// Writes notes arriving from the MIDI keyboard while REC is armed into the piano roll.
/// Each track sings one note at a time: in a chord, the highest note goes to the active
/// track and the rest go to choir tracks (created the first time and reused).
fn record_midi(shared: &Shared, st: &mut Ui, song: &mut SongState) {
    const CHORD_WINDOW_S: f64 = 0.06;
    while let Some(ev) = shared.midi_in.pop() {
        let t = ev.time_s as f64;
        if ev.on {
            if st.rec.held.contains_key(&ev.note) {
                continue;
            }
            if st.rec.base.is_none() {
                st.rec.base = Some(song.active().id);
            }
            assign_lane(&mut st.rec.held, ev.note, t, CHORD_WINDOW_S);
        } else if let Some((start, lane)) = st.rec.held.remove(&ev.note) {
            commit_recorded(st, song, lane, start, t, ev.note);
        }
    }
    // Transport stopped (or REC disarmed): close any still-held keys and render what was recorded.
    if shared.rec_pos_s.load(Ordering::Relaxed).is_nan() && st.rec.base.is_some() {
        let end = shared.rec_last_s.load(Ordering::Relaxed) as f64;
        let held: Vec<(u8, (f64, usize))> = st.rec.held.drain().collect();
        for (note, (start, lane)) in held {
            commit_recorded(st, song, lane, start, end.max(start + 0.05), note);
        }
        let take = std::mem::take(&mut st.rec);
        if !take.touched.is_empty() {
            // Disarm so a DAW MIDI clip won't re-record itself on Play.
            shared.rec_armed.store(false, Ordering::Relaxed);
            st.ok(tf!("Recorded notes on {} track(s): singing… (REC disarmed)", "Grabadas las notas en {} pista(s): cantando… (REC desarmado)", take.touched.len()));
            for id in take.touched {
                if !st.pending_render.contains(&id) {
                    st.pending_render.push(id);
                }
            }
        }
    }
}

fn commit_recorded(st: &mut Ui, song: &mut SongState, lane: usize, start: f64, end: f64, note: u8) {
    let Some(base_id) = st.rec.base else { return };
    let base = song.tracks.iter().position(|t| t.id == base_id).unwrap_or(song.active_track);
    let idx = if lane == 0 {
        base
    } else if let Some(i) = st.chord_tracks.get(&(base_id, lane)).and_then(|id| song.tracks.iter().position(|t| t.id == *id)) {
        i
    } else {
        let (name, voice, expr, lang) = {
            let b = &song.tracks[base];
            (tf!("{} · choir {lane}", "{} · coro {lane}", b.name), b.voice.clone(), b.expression.clone(), b.language.clone())
        };
        let i = song.add_track(name, voice);
        song.tracks[i].expression = expr;
        song.tracks[i].language = lang;
        song.active_track = base;
        st.chord_tracks.insert((base_id, lane), song.tracks[i].id);
        i
    };
    song.add_note_to_track(idx, start, (end - start).max(0.05), note);
    let id = song.tracks[idx].id;
    if !st.rec.touched.contains(&id) {
        st.rec.touched.push(id);
    }
    st.dirty = true;
}

/// MIDI settings for the standalone app: input device and channel.
#[cfg(target_os = "macos")]
fn midi_settings_window(ctx: &egui::Context, st: &mut Ui) {
    use crate::ext_midi;
    let mut open = true;
    let mut cfg = ext_midi::settings();
    let before = cfg.clone();
    let ports = ext_midi::ports();
    egui::Window::new("MIDI")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(Align2::LEFT_TOP, Vec2::new(300.0, 64.0))
        .frame(egui::Frame::default().fill(t::PANEL).stroke(Stroke::new(1.0_f32, t::BORDER)).corner_radius(CornerRadius::same(10)).inner_margin(egui::Margin::same(14)))
        .show(ctx, |ui| {
            ui.set_width(300.0);
            ui.label(egui::RichText::new(t!("INPUT", "ENTRADA")).size(10.0).color(t::TEXT_FAINT).strong());
            let label = match &cfg.device {
                None => t!("All devices", "Todos los dispositivos").to_string(),
                Some(d) if ports.contains(d) => d.clone(),
                Some(d) => tf!("{d} (disconnected)", "{d} (desconectado)"),
            };
            egui::ComboBox::from_id_salt("midi-device").width(290.0).selected_text(label).show_ui(ui, |ui| {
                ui.selectable_value(&mut cfg.device, None, t!("All devices", "Todos los dispositivos"));
                for p in &ports {
                    ui.selectable_value(&mut cfg.device, Some(p.clone()), p);
                }
            });
            if ports.is_empty() {
                ui.label(egui::RichText::new(t!("No MIDI devices connected. Plug one in and it will appear here within a few seconds.", "No hay dispositivos MIDI conectados. Al enchufar uno aparece aquí en unos segundos.")).size(11.0).color(t::TEXT_DIM));
            }
            ui.add_space(8.0);
            ui.label(egui::RichText::new(t!("CHANNEL", "CANAL")).size(10.0).color(t::TEXT_FAINT).strong());
            let ch_label = |c: u8| if c == 0 { t!("Omni (all)", "Omni (todos)").to_string() } else { tf!("Channel {c}", "Canal {c}") };
            egui::ComboBox::from_id_salt("midi-channel").width(290.0).selected_text(ch_label(cfg.channel)).show_ui(ui, |ui| {
                for c in 0..=16u8 {
                    ui.selectable_value(&mut cfg.channel, c, ch_label(c));
                }
            });
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                match ext_midi::last_activity() {
                    Some((port, ago)) => {
                        let lit = ago < 250;
                        ui.painter().circle_filled(r.center(), 4.5, if lit { t::TEAL } else { t::TEXT_FAINT });
                        let when = if ago < 2_000 { t!("just now", "ahora").to_string() } else { tf!("{} s ago", "hace {} s", ago / 1000) };
                        ui.label(egui::RichText::new(tf!("Last note: {port} · {when}", "Última nota: {port} · {when}")).size(11.5).color(t::TEXT_DIM));
                    }
                    None => {
                        ui.painter().circle_filled(r.center(), 4.5, t::TEXT_FAINT);
                        ui.label(egui::RichText::new(t!("No notes received yet", "Aún no ha llegado ninguna nota")).size(11.5).color(t::TEXT_DIM));
                    }
                }
            });
            ui.add_space(4.0);
            ui.label(egui::RichText::new(t!("To record: arm REC, press Play, and play. Notes also sound on piano.", "Para grabar: REC, play y toca. Las notas también suenan en piano.")).size(11.0).color(t::TEXT_FAINT));
        });
    if cfg != before {
        ext_midi::set_settings(cfg);
    }
    if !open {
        st.show_midi = false;
    }
}

fn toggle_play(shared: &Shared, has_track: bool) {
    if shared.previewing.load(Ordering::Relaxed) {
        shared.command.store(CMD_STOP, Ordering::Release);
    } else if has_track {
        shared.command.store(CMD_PLAY, Ordering::Release);
    }
}

/// Collects completed background thread results.
fn receive(ui: &mut Ui, song: &mut SongState, shared: &Shared, bridge: &Bridge) {
    let done: Vec<Done> = std::mem::take(&mut *ui.inbox.lock().unwrap());
    for d in done {
        ui.busy = None;
        match d {
            Done::Voices(Ok((v, rvc))) => {
                ui.rvc_models = rvc;
                let v: Vec<Voice> = v.into_iter().filter(|x| x.kind != "placeholder").collect();
                if let Some(first) = v.first() {
                    for tr in &mut song.tracks {
                        if !v.iter().any(|x| x.id == tr.voice) {
                            tr.voice = first.id.clone();
                        }
                    }
                }
                ui.connected = true;
                ui.ok(tf!("Engine connected · {} voices", "Motor conectado · {} voces", v.len()));
                *bridge.voices.lock().unwrap() = v.clone();
                ui.voices = v;
            }
            Done::Voices(Err(e)) => {
                ui.connected = false;
                ui.fail(format!("{e:#}"));
            }
            Done::Lyrics(track_id, melody, Ok(r)) => {
                if let Some(tr) = song.tracks.iter_mut().find(|t| t.id == track_id) {
                    tr.lyrics = lyrics_to_lines(&melody, &r.lyrics);
                    // new lyrics: render as soon as possible
                    if !ui.pending_render.contains(&track_id) {
                        ui.pending_render.push(track_id);
                    }
                }
                song.key = r.key.clone();
                song.chord_spans = r.chords.iter().map(|c| (c.start, c.end, c.name.clone())).collect();
                ui.ok(tf!("Lyrics ready · {} · {} attempt(s)", "Letra lista · {} · {} intento(s)", r.model.rsplit('/').next().unwrap_or(&r.model), r.attempts));
            }
            Done::Lyrics(_, _, Err(e)) => ui.fail(format!("{e:#}")),
            Done::Render(results, err, final_quality) => {
                let count = results.len();
                let mut last_secs = 0.0;
                for (id, t) in results {
                    last_secs = t.samples.len() as f64 / t.sample_rate as f64;
                    ui.rendered.insert(id, Arc::new(t));
                    if final_quality {
                        ui.final_ids.insert(id);
                    } else {
                        ui.final_ids.remove(&id);
                    }
                }
                if ui.pending_export {
                    ui.pending_export = false;
                    if err.is_none() {
                        ui.open_export_dialog = true;
                    }
                }
                publish_mix(ui, song, shared);
                match err {
                    Some(msg) => ui.fail(msg),
                    None if count > 1 => ui.ok(tf!("{count} voices rendered in parallel · Press Space to play", "{count} voces renderizadas en paralelo · Espacio para escuchar")),
                    None => ui.ok(tf!("Vocal rendered · {last_secs:.1} s · Press Space to play", "Voz renderizada · {last_secs:.1} s · Espacio para escuchar")),
                }
            }
            Done::OpenProject(Some(path)) => open_project_path(ui, song, shared, &path),
            Done::OpenProject(None) => ui.ok(t!("Open project cancelled", "Abrir proyecto cancelado")),
            Done::SaveProject(Some(path)) => save_project_path(ui, song, &path),
            Done::SaveProject(None) => ui.ok(t!("Save project cancelled", "Guardar proyecto cancelado")),
            Done::ImportMidi(Some(path)) => {
                song.midi_path = path.to_string_lossy().into_owned();
                load_midi(ui, song);
                ui.dirty = true;
            }
            Done::ImportMidi(None) => ui.ok(t!("Import cancelled", "Importación cancelada")),
            Done::ImportVocalFile(Some(path)) => ui.pending_import = Some(path),
            Done::ImportVocalFile(None) => ui.ok(t!("Import cancelled", "Importación cancelada")),
            Done::ImportVocal(path, Ok(t)) => apply_transcription(ui, song, &path, t),
            Done::ImportVocal(_, Err(e)) => ui.fail(tf!("Could not import vocal: {e:#}", "No se pudo importar la voz: {e:#}")),
            Done::ExportWav(Some(path)) => export_wav_to_path(ui, song, &path),
            Done::ExportWav(None) => ui.ok(t!("Export cancelled", "Exportación cancelada")),
            Done::ExportMidi(Some(path)) => export_midi_to_path(ui, song, &path),
            Done::ExportMidi(None) => ui.ok(t!("MIDI export cancelled", "Exportación MIDI cancelada")),
        }
    }
}

/// Undoes (or redoes) one step: restores the project state and re-renders tracks
/// whose notes, lyrics, curves, voice, or expression changed. Blocked while singing.
fn undo_redo(st: &mut Ui, song: &mut SongState, shared: &Shared, redo: bool) {
    if st.is_singing() {
        st.fail(t!("Wait for rendering to finish before undoing", "Espera a que termine de cantar para deshacer"));
        return;
    }
    let changed = if redo { st.history.redo(song) } else { st.history.undo(song) };
    let Some(changed) = changed else {
        st.ok(if redo { t!("Nothing to redo", "No hay nada que rehacer") } else { t!("Nothing to undo", "No hay nada que deshacer") });
        return;
    };
    for tr in &song.tracks {
        if !changed.contains(&tr.id) {
            continue;
        }
        if tr.notes.is_empty() {
            st.rendered.remove(&tr.id);
        } else if !st.pending_render.contains(&tr.id) {
            st.pending_render.push(tr.id);
        }
    }
    st.view.selected = None;
    st.view.editing = None;
    st.rerender = false;
    st.dirty = true;
    st.mix_dirty = true;
    publish_mix(st, song, shared);
    st.ok(if redo { t!("Redone", "Rehecho") } else { t!("Undone", "Deshecho") });
}

fn new_project(st: &mut Ui, song: &mut SongState, shared: &Shared) {
    let default_voice = st.voices.first().map(|v| v.id.clone()).unwrap_or_default();
    song.reset_new(default_voice);
    st.history.reset();
    st.rendered.clear();
    st.view.selected = None;
    st.view.editing = None;
    st.dirty = false;
    st.rerender = false;
    shared.command.store(CMD_STOP, Ordering::Release);
    publish_mix(st, song, shared);
    st.ok(t!("New project created", "Nuevo proyecto creado"));
}

fn open_project_path(st: &mut Ui, song: &mut SongState, shared: &Shared, path: &Path) {
    match SongState::load_from_file(path) {
        Ok(mut loaded) => {
            // Keep the current engine URL if the project's is empty
            if loaded.engine_url.trim().is_empty() {
                loaded.engine_url = song.engine_url.clone();
            }
            // Ensure valid voices if already connected
            if let Some(first) = st.voices.first() {
                for tr in &mut loaded.tracks {
                    if !st.voices.iter().any(|v| v.id == tr.voice) {
                        tr.voice = first.id.clone();
                    }
                }
            }
            let name = loaded.project_name();
            let n_tracks = loaded.tracks.len();
            *song = loaded;
            st.history.reset();
            st.rendered.clear();
            st.view.selected = None;
            st.view.editing = None;
            st.dirty = false;
            st.recent = recent_projects();
            shared.command.store(CMD_STOP, Ordering::Release);
            publish_mix(st, song, shared);
            st.ok(tf!("Opened project: {name} ({n_tracks} track(s))", "Proyecto abierto: {name} ({n_tracks} pista(s))"));
        }
        Err(e) => st.fail(tf!("Could not open {}: {e:#}", "No se pudo abrir {}: {e:#}", path.display())),
    }
}

fn save_project_path(st: &mut Ui, song: &mut SongState, path: &Path) {
    let path = if path.extension().is_none() { path.with_extension("vsp") } else { path.to_path_buf() };
    match song.save_to_file(&path) {
        Ok(()) => {
            st.dirty = false;
            st.recent = recent_projects();
            st.ok(tf!("Project saved to {}", "Proyecto guardado en {}", path.display()));
        }
        Err(e) => st.fail(tf!("Could not save: {e:#}", "No se pudo guardar: {e:#}")),
    }
}

fn save_project_or_dialog(ctx: &egui::Context, st: &mut Ui, song: &mut SongState) {
    if let Some(path) = song.project_path.clone() {
        save_project_path(st, song, &path);
    } else {
        spawn_save_project_dialog(ctx, st, song);
    }
}

fn export_wav_to_path(st: &mut Ui, song: &SongState, path: &Path) {
    let path = if path.extension().is_none() { path.with_extension("wav") } else { path.to_path_buf() };
    let stems = build_audible_stems(st, song, true);
    if stems.is_empty() {
        st.fail(t!("No rendered tracks to export", "No hay pistas renderizadas para exportar"));
        return;
    }
    // a single dry track is written as rendered; with effects it goes through the mix
    let res = if stems.len() == 1 && stems[0].wet.is_none() && !stems[0].track.wav.is_empty() {
        std::fs::write(&path, &stems[0].track.wav)
            .map(|()| stems[0].track.start_s)
            .map_err(anyhow::Error::from)
    } else {
        let sr = stems.first().map(|s| s.track.sample_rate).unwrap_or(44_100);
        mix_to_stereo_wav(&stems, sr)
            .and_then(|(bytes, start_s)| std::fs::write(&path, bytes).map(|()| start_s).map_err(anyhow::Error::from))
    };
    match res {
        Ok(start_s) if start_s < -0.0005 => st.ok(tf!(
            "Exported {} · starts {:.0} ms before bar 1",
            "Exportado {} · empieza {:.0} ms antes del compás 1",
            path.display(),
            -start_s * 1000.0
        )),
        Ok(_) => st.ok(tf!("Exported {}", "Exportado {}", path.display())),
        Err(e) => st.fail(tf!("Could not save {}: {e:#}", "No se pudo guardar {}: {e:#}", path.display())),
    }
}

fn export_midi_to_path(st: &mut Ui, song: &SongState, path: &Path) {
    let path = if path.extension().is_none() { path.with_extension("mid") } else { path.to_path_buf() };
    let mut owned: Vec<(String, Vec<MidiNote>, Vec<String>)> = Vec::new();
    for (i, tr) in song.tracks.iter().enumerate() {
        let mel = song.track_melody(i);
        if mel.is_empty() {
            continue;
        }
        let lyr = lyrics_of_text(&tr.lyrics, &mel);
        let placeholder = lyr.placeholder;
        let (mel, _, tokens) = crate::state::visible_only(&mel, &song.track_exprs(i), &lyr.tokens);
        if mel.is_empty() {
            continue;
        }
        owned.push((tr.name.clone(), mel, if placeholder { Vec::new() } else { tokens }));
    }
    if owned.is_empty() {
        st.fail(t!("No MIDI notes to export", "No hay notas MIDI para exportar"));
        return;
    }
    let refs: Vec<(&str, &[MidiNote], &[String])> =
        owned.iter().map(|(n, m, l)| (n.as_str(), m.as_slice(), l.as_slice())).collect();
    match midi::write_smf(song.bpm, &refs).and_then(|b| std::fs::write(&path, b).map_err(anyhow::Error::from)) {
        Ok(()) => st.ok(tf!("MIDI exported ({} track(s)) to {}", "MIDI exportado ({} pista(s)) en {}", owned.len(), path.display())),
        Err(e) => st.fail(tf!("Could not export MIDI: {e:#}", "No se pudo exportar MIDI: {e:#}")),
    }
}

fn spawn_dialog(ctx: &egui::Context, st: &mut Ui, job: impl FnOnce() -> Done + Send + 'static) {
    let inbox = st.inbox.clone();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let done = job();
        inbox.lock().unwrap().push(done);
        ctx.request_repaint();
    });
}

fn spawn_open_project_dialog(ctx: &egui::Context, st: &mut Ui) {
    spawn_dialog(ctx, st, || Done::OpenProject(pick_open_file(t!("Open VocalSynth project (.vsp)", "Abrir proyecto VocalSynth (.vsp)"), &["vsp", "json"])));
}

fn spawn_save_project_dialog(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let default_name = format!("{}.vsp", song.project_name());
    spawn_dialog(ctx, st, move || Done::SaveProject(pick_save_file(t!("Save VocalSynth project", "Guardar proyecto VocalSynth"), &default_name)));
}

fn spawn_import_vocal_dialog(ctx: &egui::Context, st: &mut Ui) {
    spawn_dialog(ctx, st, || {
        Done::ImportVocalFile(pick_open_file(t!("Import sung vocal (WAV, MP3, M4A, AIFF, or FLAC; dry solo vocal)", "Importar voz cantada (WAV, MP3, M4A, AIFF o FLAC; voz sola y seca)"), VOCAL_EXTS))
    });
}

/// Formats supported for vocal import (non-WAV files are converted by macOS).
const VOCAL_EXTS: &[&str] = &["wav", "wave", "mp3", "m4a", "aac", "aif", "aiff", "flac", "caf"];

/// Reads a sung vocal as WAV for the engine. WAV is passed as-is; MP3, M4A, AIFF, FLAC…
/// are converted with `afconvert` (built into macOS) to 16 kHz mono WAV, which is what
/// the engine uses to listen (and is 8x smaller than 44.1 kHz stereo).
fn read_vocal_as_wav(path: &Path) -> anyhow::Result<Vec<u8>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "wav" || ext == "wave" {
        return std::fs::read(path).map_err(|e| anyhow::anyhow!("{}", tf!("could not read {}: {e}", "no se pudo leer {}: {e}", path.display())));
    }
    if !VOCAL_EXTS.contains(&ext.as_str()) {
        anyhow::bail!("{}", tf!("unsupported .{ext} format: use WAV, MP3, M4A, AIFF, or FLAC", "formato .{ext} no soportado: usa WAV, MP3, M4A, AIFF o FLAC"));
    }
    let tmp = std::env::temp_dir().join(format!("vocalsynth-import-{}-{}.wav", std::process::id(), rand_tag()));
    let out = std::process::Command::new("/usr/bin/afconvert")
        .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
        .arg(path)
        .arg(&tmp)
        .output()
        .map_err(|e| anyhow::anyhow!("{}", tf!("could not run afconvert: {e}", "no se pudo ejecutar afconvert: {e}")))?;
    let result = if out.status.success() {
        std::fs::read(&tmp).map_err(|e| anyhow::anyhow!("{}", tf!("could not read converted file: {e}", "no se pudo leer la conversión: {e}")))
    } else {
        Err(anyhow::anyhow!(
            "{}",
            tf!(
            "could not convert {} to WAV: {}",
            "no se pudo convertir {} a WAV: {}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or(t!("the file", "el archivo")),
            String::from_utf8_lossy(&out.stderr).trim()
        )))
    };
    let _ = std::fs::remove_file(&tmp);
    result
}

/// Unique suffix per call for temporary files.
fn rand_tag() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
}

/// Converts what the engine heard into a new track (or the active track if empty): notes,
/// phrase-grouped lyrics, language, and actual pitch contour, then triggers rendering.
fn apply_transcription(st: &mut Ui, song: &mut SongState, path: &Path, t: Transcription) {
    if t.notes.is_empty() {
        st.fail(t!("No sung notes detected: use a solo vocal without instruments or heavy reverb", "No se oyó ninguna nota cantada: usa una voz sola, sin instrumentos ni mucha reverb"));
        return;
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or(t!("Imported vocal", "Voz importada")).to_string();
    // Singer: the active track's voice; Nishiren's terms disallow lyrics not written by
    // the human author, so Chiaki is used by default.
    let current = song.active().voice.clone();
    let voice = if !current.is_empty() && bank_of(&current) != "nishiren" {
        current
    } else {
        st.voices
            .iter()
            .find(|v| bank_of(&v.id) == "chiaki")
            .or_else(|| st.voices.first())
            .map(|v| v.id.clone())
            .unwrap_or(current)
    };
    let speaks = |lang: &str| st.voices.iter().any(|v| v.id == voice && (v.language == lang || v.languages.iter().any(|l| l == lang)));
    let language = if speaks(&t.language) {
        t.language.clone()
    } else {
        st.voices.iter().find(|v| v.id == voice).map(|v| v.language.clone()).unwrap_or_else(|| "en".into())
    };

    let reuse = song.active().notes.is_empty();
    let idx = if reuse {
        song.active_track
    } else {
        song.add_track(stem.clone(), voice.clone())
    };
    let scale = song.scale().max(1e-6);
    {
        let tr = &mut song.tracks[idx];
        tr.name = stem.clone();
        tr.voice = voice.clone();
        tr.language = language.clone();
        tr.notes = t
            .notes
            .iter()
            .map(|n| NoteS { start: n.start / scale, duration: n.duration / scale, midi: n.midi, expr: Default::default() })
            .collect();
        tr.curves = vocalsynth_shared::api::Curves { pitch_abs: t.pitch.clone(), ..Default::default() };
    }
    // Lyrics grouped by phrases over the sung melody (may merge short gaps)
    let mel = song.track_melody(idx);
    let mut tokens: Vec<String> = t.lyrics.clone();
    tokens.resize(mel.len(), "+".into());
    for r in phrase_ranges(&mel) {
        if tokens.get(r.start).is_some_and(|w| w == "+") {
            tokens[r.start] = "la".into();
        }
    }
    let text = lyrics_to_lines(&mel, &tokens);
    let ok = lines_to_lyrics(&text, &mel).is_ok();
    song.tracks[idx].lyrics = text;
    st.rendered.remove(&song.tracks[idx].id);
    st.view.selected = None;
    st.view.editing = None;
    st.dirty = true;
    st.rerender = true;
    let name = st.voices.iter().find(|v| v.id == voice).map(|v| v.name.clone()).unwrap_or(voice);
    if ok {
        st.ok(tf!(
            "Vocal imported: {} notes, {} lyrics · sung by {name}. Review lyrics and notes",
            "Voz importada: {} notas, letra en {} · la canta {name}. Revisa la letra y las notas",
            mel.len(),
            if language == "es" { t!("Spanish", "español") } else { t!("English", "inglés") }
        ));
    } else {
        st.fail(t!("Vocal imported, but lyrics don't match notes: review before rendering", "Voz importada, pero la letra no cuadra con las notas: revísala antes de cantar"));
    }
}

fn spawn_import_midi_dialog(ctx: &egui::Context, st: &mut Ui) {
    spawn_dialog(ctx, st, || Done::ImportMidi(pick_open_file(t!("Import MIDI file", "Importar archivo MIDI"), &["mid", "midi"])));
}

/// Always export WAV in final quality: if any voice was rendered as a draft (20 steps,
/// automatic re-render after editing), re-render in final quality first and open the
/// save dialog when finished.
fn request_export_wav(ctx: &egui::Context, shared: &Shared, st: &mut Ui, song: &SongState) {
    let drafts: Vec<usize> = (0..song.tracks.len())
        .filter(|&i| {
            let tr = &song.tracks[i];
            !tr.voice.is_empty() && !song.track_melody(i).is_empty() && !st.final_ids.contains(&tr.id)
        })
        .collect();
    if st.busy.is_some() {
        st.ok(t!("Currently singing: wait for it to finish and export again", "Está cantando: espera a que termine y vuelve a exportar"));
        return;
    }
    if drafts.is_empty() {
        spawn_export_wav_dialog(ctx, st, song);
        return;
    }
    let all: Vec<usize> = (0..song.tracks.len()).collect();
    st.pending_export = true;
    render_tracks(ctx, shared, st, song, &all, true);
    if st.busy.is_none() {
        // nothing left to render: export what we have
        st.pending_export = false;
        spawn_export_wav_dialog(ctx, st, song);
    } else {
        st.ok(t!("Rendering in final quality before exporting…", "Cantando en calidad final antes de exportar…"));
    }
}

fn spawn_export_wav_dialog(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let default_name = format!("{}_vocal.wav", song.project_name());
    spawn_dialog(ctx, st, move || Done::ExportWav(pick_save_file(t!("Export WAV mix", "Exportar mezcla WAV"), &default_name)));
}

fn spawn_export_midi_dialog(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let default_name = format!("{}.mid", song.project_name());
    spawn_dialog(ctx, st, move || Done::ExportMidi(pick_save_file(t!("Export MIDI notes", "Exportar notas MIDI"), &default_name)));
}

/// Native open-file dialog (macOS via `osascript`, Windows/Linux via `rfd`).
#[cfg(target_os = "macos")]
fn pick_open_file(prompt: &str, exts: &[&str]) -> Option<PathBuf> {
    let prompt = prompt.replace('"', "\\\"");
    let types = exts.iter().map(|e| format!("\"{e}\"")).collect::<Vec<_>>().join(", ");
    let script = format!("POSIX path of (choose file with prompt \"{prompt}\" of type {{{types}}})");
    let out = std::process::Command::new("osascript").args(["-e", &script]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then(|| PathBuf::from(s))
}

#[cfg(not(target_os = "macos"))]
fn pick_open_file(prompt: &str, exts: &[&str]) -> Option<PathBuf> {
    let mut dlg = rfd::FileDialog::new().set_title(prompt);
    if !exts.is_empty() {
        dlg = dlg.add_filter(t!("Supported files", "Archivos compatibles"), exts);
    }
    dlg.pick_file()
}

/// Native save-file dialog (macOS via `osascript`, Windows/Linux via `rfd`).
#[cfg(target_os = "macos")]
fn pick_save_file(prompt: &str, default_name: &str) -> Option<PathBuf> {
    let prompt = prompt.replace('"', "\\\"");
    let default_name = default_name.replace('"', "\\\"");
    let script = format!("POSIX path of (choose file name with prompt \"{prompt}\" default name \"{default_name}\")");
    let out = std::process::Command::new("osascript").args(["-e", &script]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then(|| PathBuf::from(s))
}

#[cfg(not(target_os = "macos"))]
fn pick_save_file(prompt: &str, default_name: &str) -> Option<PathBuf> {
    rfd::FileDialog::new().set_title(prompt).set_file_name(default_name).save_file()
}

fn fetch_voices(ctx: &egui::Context, ui: &mut Ui, song: &SongState) {
    let url = song.engine_url.clone();
    ui.spawn(ctx, t!("Connecting to engine", "Conectando con el motor"), move || {
        Done::Voices(client(&url).and_then(|c| {
            let voices = c.voices()?;
            // RVC is optional: if the engine doesn't have it configured, the list stays empty.
            let rvc = c.rvc_models().unwrap_or_default();
            Ok((voices, rvc))
        }))
    });
}

fn load_midi(st: &mut Ui, song: &mut SongState) {
    let path = song.midi_path.trim().trim_matches('\'').trim_matches('"').to_string();
    match std::fs::read(&path).map_err(anyhow::Error::from).and_then(|b| midi::read(&b)) {
        Ok(m) => match song.set_midi(&path, &m) {
            Ok(()) => st.ok(tf!("MIDI loaded · {} part(s) · {:.1} BPM", "MIDI cargado · {} parte(s) · {:.1} BPM", m.parts.len(), m.tempo_bpm)),
            Err(e) => st.fail(format!("{e:#}")),
        },
        Err(e) => st.fail(tf!("Could not read {path}: {e:#}", "No se pudo leer {path}: {e:#}")),
    }
}

/// Renders one or more vocal tracks on a background thread and updates the stereo mix.
/// `final_quality`: 50 diffusion steps (Render buttons); `false` = fast draft
/// (automatic re-render after editing).
fn render_tracks(ctx: &egui::Context, shared: &Shared, st: &mut Ui, song: &SongState, indices: &[usize], final_quality: bool) {
    let sr = (shared.sample_rate.load(Ordering::Relaxed).round() as u32).clamp(8_000, 192_000);
    let mut jobs: Vec<(u64, String, RenderRequest)> = Vec::new();
    for &idx in indices {
        let Some(tr) = song.tracks.get(idx) else { continue };
        let mel = song.track_melody(idx);
        if mel.is_empty() || tr.voice.is_empty() {
            continue;
        }
        let lyr = lyrics_of_text(&tr.lyrics, &mel);
        if !lyr.problems.is_empty() {
            continue;
        }
        // notes hidden by trimming a piece's edge are not sung
        let (mel, exprs, tokens) = crate::state::visible_only(&mel, &song.track_exprs(idx), &lyr.tokens);
        if mel.is_empty() {
            continue;
        }
        let notes: Vec<Note> = mel
            .iter()
            .zip(&exprs)
            .zip(&tokens)
            .map(|((n, e), lyric)| Note {
                start: n.start as f32,
                duration: n.duration as f32,
                midi: n.midi,
                lyric: lyric.clone(),
                expr: *e,
            })
            .collect();
        let mut expression = tr.expression.clone();
        expression.speaker_mix.retain(|_, w| *w > 1e-4);
        expression.final_quality = final_quality;
        jobs.push((
            tr.id,
            tr.name.clone(),
            RenderRequest {
                voice: tr.voice.clone(),
                sample_rate: sr,
                tempo: song.bpm as f32,
                language: tr.language.clone(),
                notes,
                expression,
                curves: tr.curves.clone(),
            },
        ));
    }
    if jobs.is_empty() {
        return;
    }
    let url = song.engine_url.clone();
    let bpm = song.bpm;
    let label = if jobs.len() > 1 { t!("Singing voices", "Cantando voces") } else { t!("Singing", "Cantando") };
    st.spawn(ctx, label, move || {
        let c = match client(&url) {
            Ok(c) => c,
            Err(e) => return Done::Render(Vec::new(), Some(format!("{e:#}")), final_quality),
        };
        let mut out = Vec::with_capacity(jobs.len());
        let mut first_err = None;
        for (id, name, req) in jobs {
            match c.render(&req) {
                Ok(r) => out.push((
                    id,
                    Track { samples: r.samples, sample_rate: r.sample_rate, start_s: r.start_s, bpm, wav: r.wav },
                )),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(format!("{name}: {e:#}"));
                    }
                }
            }
        }
        Done::Render(out, first_err, final_quality)
    });
}

#[derive(Clone, Copy)]
enum MenuIcon {
    New,
    Open,
    Save,
    SaveAs,
    ImportMidi,
    ImportVocal,
    ExportMidi,
    ExportWav,
    Recent,
    Undo,
    Redo,
}

/// Menu item with vector icon on the left, label, and right-aligned shortcut.
fn menu_item(ui: &mut egui::Ui, icon: MenuIcon, label: &str, shortcut: &str, enabled: bool) -> bool {
    let desired = Vec2::new(ui.available_width().max(220.0), 28.0);
    let (rect, resp) = ui.allocate_exact_size(desired, if enabled { Sense::click() } else { Sense::hover() });
    let hovered = enabled && resp.hovered();
    let p = ui.painter();
    if hovered {
        p.rect_filled(rect, CornerRadius::same(6), t::ACCENT.gamma_multiply(0.24));
    }
    let fg = if !enabled {
        t::TEXT_FAINT
    } else if hovered {
        Color32::WHITE
    } else {
        t::TEXT
    };
    let icon_col = if !enabled {
        t::TEXT_FAINT
    } else if hovered {
        t::ACCENT_HI
    } else {
        t::TEXT_DIM
    };
    let icon_rect = egui::Rect::from_center_size(Pos2::new(rect.left() + 14.0, rect.center().y), Vec2::splat(16.0));
    draw_menu_icon(p, icon_rect, icon, icon_col);
    p.text(Pos2::new(rect.left() + 30.0, rect.center().y), Align2::LEFT_CENTER, label, FontId::proportional(13.0), fg);
    if !shortcut.is_empty() {
        p.text(
            Pos2::new(rect.right() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            shortcut,
            FontId::monospace(11.0),
            if enabled { t::TEXT_DIM } else { t::TEXT_FAINT },
        );
    }
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    enabled && resp.clicked()
}

/// Flecha curva de deshacer (o de rehacer si `mirror`), centrada en `c`, a escala `k`.
fn paint_undo_arrow(p: &egui::Painter, c: Pos2, k: f32, col: Color32, mirror: bool) {
    let sx = if mirror { -1.0 } else { 1.0 };
    let pt = |x: f32, y: f32| Pos2::new(c.x + sx * x * k, c.y + y * k);
    let stroke = Stroke::new(1.7 * k.max(0.8), col);
    // arc: tip on the left, curves up and drops down on the right
    let mut path: Vec<Pos2> = (0..=14)
        .map(|i| {
            let a = std::f32::consts::PI * (i as f32 / 14.0);
            // upper semicircle of radius 5 centered at (0.5, 1)
            pt(0.5 - 5.0 * a.cos(), 1.0 - 5.0 * a.sin())
        })
        .collect();
    path.push(pt(5.5, 5.0));
    p.add(egui::Shape::line(path, stroke));
    // downward arrowhead at the left end
    p.add(egui::Shape::line(vec![pt(-7.3, -1.2), pt(-4.5, 2.2), pt(-1.7, -1.2)], stroke));
}

fn draw_menu_icon(p: &egui::Painter, r: egui::Rect, icon: MenuIcon, col: Color32) {
    let c = r.center();
    let s = r.width() * 0.42;
    let st = Stroke::new(1.4_f32, col);
    match icon {
        MenuIcon::Undo | MenuIcon::Redo => {
            let _ = (s, &st);
            paint_undo_arrow(p, c, r.width() / 22.0, col, matches!(icon, MenuIcon::Redo));
        }
        MenuIcon::New => {
            // Sheet with + sign
            let doc = egui::Rect::from_center_size(c, Vec2::new(s * 1.5, s * 1.8));
            p.rect_stroke(doc, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            p.line_segment([Pos2::new(c.x - s * 0.35, c.y), Pos2::new(c.x + s * 0.35, c.y)], st);
            p.line_segment([Pos2::new(c.x, c.y - s * 0.35), Pos2::new(c.x, c.y + s * 0.35)], st);
        }
        MenuIcon::Open => {
            // Open folder
            let body = egui::Rect::from_min_max(Pos2::new(c.x - s, c.y - s * 0.4), Pos2::new(c.x + s, c.y + s * 0.8));
            p.rect_stroke(body, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            p.line_segment([Pos2::new(c.x - s, c.y - s * 0.4), Pos2::new(c.x - s * 0.75, c.y - s * 0.85)], st);
            p.line_segment([Pos2::new(c.x - s * 0.75, c.y - s * 0.85), Pos2::new(c.x - s * 0.1, c.y - s * 0.85)], st);
            p.line_segment([Pos2::new(c.x - s * 0.1, c.y - s * 0.85), Pos2::new(c.x + s * 0.1, c.y - s * 0.4)], st);
        }
        MenuIcon::Save => {
            // Floppy disk / save
            let box_r = egui::Rect::from_center_size(c, Vec2::splat(s * 1.75));
            p.rect_stroke(box_r, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            let top = egui::Rect::from_min_max(Pos2::new(c.x - s * 0.45, box_r.top()), Pos2::new(c.x + s * 0.45, c.y - s * 0.1));
            p.rect_stroke(top, CornerRadius::same(1), st, egui::StrokeKind::Inside);
            let bot = egui::Rect::from_min_max(Pos2::new(c.x - s * 0.5, c.y + s * 0.15), Pos2::new(c.x + s * 0.5, box_r.bottom()));
            p.rect_filled(bot, CornerRadius::same(1), col.gamma_multiply(0.35));
        }
        MenuIcon::SaveAs => {
            // Double sheet (Save As)
            let back = egui::Rect::from_center_size(c + Vec2::new(1.8, -1.8), Vec2::new(s * 1.35, s * 1.6));
            let front = egui::Rect::from_center_size(c + Vec2::new(-1.5, 1.5), Vec2::new(s * 1.35, s * 1.6));
            p.rect_stroke(back, CornerRadius::same(2), Stroke::new(1.1_f32, col.gamma_multiply(0.6)), egui::StrokeKind::Inside);
            p.rect_filled(front, CornerRadius::same(2), t::SURFACE);
            p.rect_stroke(front, CornerRadius::same(2), st, egui::StrokeKind::Inside);
        }
        MenuIcon::ImportMidi => {
            // Downward arrow into a tray
            p.line_segment([Pos2::new(c.x, c.y - s * 0.85), Pos2::new(c.x, c.y + s * 0.3)], st);
            p.line_segment([Pos2::new(c.x - s * 0.45, c.y - s * 0.1), Pos2::new(c.x, c.y + s * 0.35)], st);
            p.line_segment([Pos2::new(c.x + s * 0.45, c.y - s * 0.1), Pos2::new(c.x, c.y + s * 0.35)], st);
            p.line_segment([Pos2::new(c.x - s * 0.85, c.y + s * 0.8), Pos2::new(c.x + s * 0.85, c.y + s * 0.8)], st);
        }
        MenuIcon::ImportVocal => {
            // Microphone: capsule, cradle, and stand
            p.rect_stroke(
                Rect::from_center_size(Pos2::new(c.x, c.y - s * 0.35), Vec2::new(s * 0.7, s * 1.05)),
                CornerRadius::same((s * 0.35) as u8),
                st,
                StrokeKind::Middle,
            );
            p.line_segment([Pos2::new(c.x - s * 0.65, c.y - s * 0.1), Pos2::new(c.x - s * 0.65, c.y + s * 0.1)], st);
            p.line_segment([Pos2::new(c.x + s * 0.65, c.y - s * 0.1), Pos2::new(c.x + s * 0.65, c.y + s * 0.1)], st);
            p.line_segment([Pos2::new(c.x - s * 0.65, c.y + s * 0.1), Pos2::new(c.x, c.y + s * 0.55)], st);
            p.line_segment([Pos2::new(c.x + s * 0.65, c.y + s * 0.1), Pos2::new(c.x, c.y + s * 0.55)], st);
            p.line_segment([Pos2::new(c.x, c.y + s * 0.55), Pos2::new(c.x, c.y + s * 0.9)], st);
            p.line_segment([Pos2::new(c.x - s * 0.4, c.y + s * 0.9), Pos2::new(c.x + s * 0.4, c.y + s * 0.9)], st);
        }
        MenuIcon::ExportMidi => {
            // Music note with outgoing flag
            p.circle_filled(Pos2::new(c.x - s * 0.35, c.y + s * 0.5), s * 0.35, col);
            p.line_segment([Pos2::new(c.x, c.y + s * 0.5), Pos2::new(c.x, c.y - s * 0.7)], st);
            p.line_segment([Pos2::new(c.x, c.y - s * 0.7), Pos2::new(c.x + s * 0.75, c.y - s * 0.4)], st);
        }
        MenuIcon::ExportWav => {
            // Waveform bars
            for (i, h) in [0.4_f32, 0.9, 0.65, 1.0, 0.45].iter().enumerate() {
                let x = c.x - s * 0.8 + i as f32 * s * 0.4;
                let hh = h * s * 0.8;
                p.line_segment([Pos2::new(x, c.y - hh), Pos2::new(x, c.y + hh)], Stroke::new(1.6_f32, col));
            }
        }
        MenuIcon::Recent => {
            // Recents clock
            p.circle_stroke(c, s * 0.8, st);
            p.line_segment([c, Pos2::new(c.x, c.y - s * 0.45)], st);
            p.line_segment([c, Pos2::new(c.x + s * 0.4, c.y + s * 0.15)], st);
        }
    }
}

/// Round transport button with drawn icon (play, stop, return to start).
fn transport_button(ui: &mut egui::Ui, icon: &str, big: bool, active: bool, enabled: bool) -> egui::Response {
    let d = if big { 40.0 } else { 30.0 };
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(d), if enabled { Sense::click() } else { Sense::hover() });
    let p = ui.painter();
    let hovered = resp.hovered() && enabled;
    let fill = match (big, active, hovered) {
        (true, true, _) => t::TEAL,
        (true, false, true) => t::ACCENT_HI,
        (true, false, false) => t::ACCENT,
        (false, _, true) => t::SURFACE_HI,
        (false, _, false) => t::SURFACE,
    };
    let fill = if enabled { fill } else { fill.gamma_multiply(0.4) };
    p.circle_filled(rect.center(), d / 2.0, fill);
    let c = rect.center();
    let fg = if enabled { Color32::WHITE } else { t::TEXT_FAINT };
    let s = d * 0.22;
    match icon {
        "play" => {
            p.add(egui::Shape::convex_polygon(
                vec![Pos2::new(c.x - s * 0.7, c.y - s), Pos2::new(c.x - s * 0.7, c.y + s), Pos2::new(c.x + s, c.y)],
                fg,
                Stroke::NONE,
            ));
        }
        "stop" => {
            p.rect_filled(egui::Rect::from_center_size(c, Vec2::splat(s * 1.5)), CornerRadius::same(2), fg);
        }
        _ => {
            // Return to start: bar + left-pointing triangle.
            p.rect_filled(egui::Rect::from_center_size(Pos2::new(c.x - s * 0.9, c.y), Vec2::new(2.0, s * 1.8)), 0.0, fg);
            p.add(egui::Shape::convex_polygon(
                vec![Pos2::new(c.x + s * 0.8, c.y - s * 0.9), Pos2::new(c.x + s * 0.8, c.y + s * 0.9), Pos2::new(c.x - s * 0.6, c.y)],
                fg,
                Stroke::NONE,
            ));
        }
    }
    resp
}

#[allow(clippy::too_many_arguments)]
fn top_bar(
    ctx: &egui::Context,
    setter: &ParamSetter,
    params: &VsParams,
    shared: &Shared,
    st: &mut Ui,
    song: &mut SongState,
    melody: &[MidiNote],
    lyrics: &Lyrics,
    has_audio: bool,
) {
    egui::TopBottomPanel::top("top")
        .exact_height(60.0)
        .frame(egui::Frame::default().fill(t::PANEL).inner_margin(egui::Margin::symmetric(16, 10)).stroke(Stroke::new(1.0_f32, t::BORDER)))
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                // Compact layout for narrow windows so nothing overlaps:
                // compact = hide project name, dB readout, and icon-only "Agents";
                // tight = also hide "VocalSynth" wordmark and key (shown in tempo tooltip).
                // Measured widths: the rest of the header takes ~1140 px; project name
                // (max 180) and key add to it; compact saves ~150 px and tight ~110 more.
                let avail = ui.available_width();
                let title_text = format!("{}{}", song.project_name(), if st.dirty { " •" } else { "" });
                let title_w = ui.fonts(|f| f.layout_no_wrap(title_text, FontId::proportional(12.0), t::TEXT).size().x).min(180.0) + 14.0;
                let key_w = song.key.as_ref().map_or(0.0, |k| ui.fonts(|f| f.layout_no_wrap(k.clone(), FontId::proportional(14.0), t::TEAL).size().x) + 12.0);
                let full = 1140.0 + title_w + key_w;
                let compact = avail < full;
                let tight = avail < full - title_w - 150.0;
                // Brand mark
                let (r, _) = ui.allocate_exact_size(Vec2::new(30.0, 30.0), Sense::hover());
                ui.painter().rect_filled(r, CornerRadius::same(8), t::ACCENT);
                for (i, h) in [0.35_f32, 0.7, 1.0, 0.55].iter().enumerate() {
                    let x = r.left() + 7.0 + i as f32 * 5.5;
                    let hh = h * 14.0;
                    ui.painter().line_segment([Pos2::new(x, r.center().y - hh / 2.0), Pos2::new(x, r.center().y + hh / 2.0)], Stroke::new(2.5_f32, Color32::WHITE));
                }
                if !tight {
                    ui.label(egui::RichText::new("VocalSynth").size(17.0).strong());
                }
                ui.add_space(10.0);

                // Project menu with vector icons (no Unicode glyphs missing from the font)
                let proj_title = format!("{}{}", song.project_name(), if st.dirty { " •" } else { "" });
                let menu_resp = ui.menu_button(egui::RichText::new(t!("Project   ", "Proyecto   ")).size(12.5).color(t::TEXT), |ui| {
                    ui.set_min_width(236.0);
                    if menu_item(ui, MenuIcon::New, t!("New project", "Nuevo proyecto"), "⌘N", true) {
                        new_project(st, song, shared);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::Open, t!("Open project…", "Abrir proyecto…"), "⌘O", true) {
                        spawn_open_project_dialog(ctx, st);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::Undo, t!("Undo", "Deshacer"), "⌘Z", st.history.can_undo()) {
                        undo_redo(st, song, shared, false);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::Redo, t!("Redo", "Rehacer"), "Shift+⌘Z", st.history.can_redo()) {
                        undo_redo(st, song, shared, true);
                        ui.close_menu();
                    }
                    ui.separator();
                    if menu_item(ui, MenuIcon::Save, t!("Save", "Guardar"), "⌘S", true) {
                        save_project_or_dialog(ctx, st, song);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::SaveAs, t!("Save as…", "Guardar como…"), "Shift+⌘S", true) {
                        spawn_save_project_dialog(ctx, st, song);
                        ui.close_menu();
                    }
                    ui.separator();
                    if menu_item(ui, MenuIcon::ImportMidi, t!("Import MIDI…", "Importar MIDI…"), "", true) {
                        spawn_import_midi_dialog(ctx, st);
                        ui.close_menu();
                    }
                    let can_listen = st.connected && st.busy.is_none();
                    // Solo vocal WAV: AI extracts notes, lyrics, and pitch so a singer can re-sing it
                    if menu_item(ui, MenuIcon::ImportVocal, t!("Import sung vocal…", "Importar voz cantada…"), "", can_listen) {
                        spawn_import_vocal_dialog(ctx, st);
                        ui.close_menu();
                    }
                    let has_any_notes = song.tracks.iter().any(|tr| !tr.notes.is_empty());
                    if menu_item(ui, MenuIcon::ExportMidi, t!("Export MIDI…", "Exportar MIDI…"), "", has_any_notes) {
                        spawn_export_midi_dialog(ctx, st, song);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::ExportWav, t!("Export WAV…", "Exportar WAV…"), "", has_audio) {
                        request_export_wav(ctx, shared, st, song);
                        ui.close_menu();
                    }
                    if !st.recent.is_empty() {
                        ui.separator();
                        ui.label(egui::RichText::new(t!("RECENT", "RECIENTES")).size(9.5).color(t::TEXT_FAINT).strong());
                        let recents = st.recent.clone();
                        for p in recents {
                            let label = p.file_name().and_then(|n| n.to_str()).unwrap_or(t!("project.vsp", "proyecto.vsp"));
                            if menu_item(ui, MenuIcon::Recent, label, "", true) {
                                open_project_path(st, song, shared, &p);
                                ui.close_menu();
                            }
                        }
                    }
                    // App language (each name in its own language, so it can always be found)
                    ui.separator();
                    ui.label(egui::RichText::new(t!("LANGUAGE", "IDIOMA")).size(9.5).color(t::TEXT_FAINT).strong());
                    ui.horizontal(|ui| {
                        let cur = crate::i18n::lang();
                        for (l, name) in [(crate::i18n::Lang::En, "English"), (crate::i18n::Lang::Es, "Español")] {
                            if ui.selectable_label(cur == l, egui::RichText::new(name).size(12.0)).clicked() && cur != l {
                                crate::i18n::set_lang(l);
                                ctx.request_repaint();
                                ui.close_menu();
                            }
                        }
                    });
                });
                // Small vector dropdown triangle next to "Project"
                let mr = menu_resp.response.rect;
                let cx = mr.right() - 7.0;
                let cy = mr.center().y + 1.0;
                ui.painter().add(egui::Shape::convex_polygon(
                    vec![Pos2::new(cx - 3.5, cy - 2.0), Pos2::new(cx + 3.5, cy - 2.0), Pos2::new(cx, cy + 2.5)],
                    t::TEXT_DIM,
                    Stroke::NONE,
                ));
                if compact {
                    menu_resp.response.on_hover_text(proj_title);
                } else {
                    ui.scope(|ui| {
                        ui.set_max_width(180.0);
                        ui.add(egui::Label::new(egui::RichText::new(proj_title).size(12.0).color(if st.dirty { t::ACCENT_HI } else { t::TEXT_DIM })).truncate());
                    });
                }
                // Undo / redo
                if !compact {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let can = !st.is_singing();
                    if icon_button(ui, TopIcon::Undo, false, can && st.history.can_undo()).on_hover_text(t!("Undo (⌘Z)", "Deshacer (⌘Z)")).clicked() {
                        undo_redo(st, song, shared, false);
                    }
                    if icon_button(ui, TopIcon::Redo, false, can && st.history.can_redo()).on_hover_text(t!("Redo (Shift+⌘Z)", "Rehacer (Shift+⌘Z)")).clicked() {
                        undo_redo(st, song, shared, true);
                    }
                }
                ui.add_space(14.0);

                // Transport
                let playing = shared.previewing.load(Ordering::Relaxed);
                if transport_button(ui, "start", false, false, true).on_hover_text(t!("Return to start", "Al inicio")).clicked() {
                    shared.seek_s.store(f32::NAN, Ordering::Relaxed);
                    if playing {
                        shared.command.store(CMD_PLAY, Ordering::Release);
                    }
                }
                let armed = shared.rec_armed.load(Ordering::Relaxed);
                let icon = if playing { "stop" } else { "play" };
                if transport_button(ui, icon, true, playing, has_audio || playing || armed).on_hover_text(t!("Play / Stop (Space)", "Reproducir / parar (Espacio)")).clicked() {
                    toggle_play(shared, has_audio || armed);
                }
                if STANDALONE.load(Ordering::Relaxed) {
                    let tip = if armed { t!("Recording MIDI keyboard: press Play and play. Click to disarm", "Grabando el teclado MIDI: dale Play y toca. Clic para desarmar") } else { t!("Record MIDI keyboard: arm, press Play, and play", "Grabar el teclado MIDI: arma, dale Play y toca") };
                    if icon_button(ui, TopIcon::Record, armed, true).on_hover_text(tip).clicked() {
                        shared.rec_armed.store(!armed, Ordering::Relaxed);
                        if armed {
                            st.ok(t!("Recording disarmed", "Grabación desarmada"));
                        } else {
                            st.ok(t!("REC armed: press Play and play your keyboard", "REC armado: dale Play y toca en tu teclado"));
                        }
                    }
                    #[cfg(target_os = "macos")]
                    if icon_button(ui, TopIcon::Midi, st.show_midi, true).on_hover_text(t!("MIDI settings: device and channel", "Configuración MIDI: dispositivo y canal")).clicked() {
                        st.show_midi = !st.show_midi;
                    }
                } else {
                    // Inside a DAW, recording is controlled by the DAW's record button: indicator only here.
                    let rec = shared.host_recording.load(Ordering::Relaxed);
                    let tip = if rec {
                        t!("Recording: the DAW is recording and notes on this track are written here", "Grabando: el DAW está grabando y las notas de esta pista se escriben aquí")
                    } else {
                        t!("To record notes here, record in the DAW (track selected or armed)", "Para grabar notas aquí, graba en el DAW (pista seleccionada o armada)")
                    };
                    icon_button(ui, TopIcon::Record, rec, false).on_hover_text(tip);
                }
                ui.add_space(10.0);

                // Time readout
                let pos = shared.position_s.load(Ordering::Relaxed);
                let seek = shared.seek_s.load(Ordering::Relaxed);
                let s = if pos.is_finite() { pos } else if seek.is_finite() { seek } else { 0.0 }.max(0.0) as f64;
                let beat = s * song.bpm / 60.0;
                let bbt = format!("{:>3}.{}.{:03}", (beat / 4.0).floor() as i64 + 1, (beat % 4.0).floor() as i64 + 1, ((beat.fract()) * 480.0) as i64);
                let clock = format!("{:02}:{:05.2}", (s / 60.0).floor() as i64, s % 60.0);
                egui::Frame::default().fill(t::BG).corner_radius(CornerRadius::same(8)).inner_margin(egui::Margin::symmetric(12, 4)).show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.label(egui::RichText::new(bbt).font(FontId::monospace(17.0)).color(t::TEAL));
                        ui.label(egui::RichText::new(clock).font(FontId::monospace(11.0)).color(t::TEXT_DIM));
                    });
                });
                ui.add_space(6.0);
                // Tempo and key in a single capsule.
                let key = song.key.clone();
                egui::Frame::default().fill(t::BG).corner_radius(CornerRadius::same(8)).inner_margin(egui::Margin::symmetric(10, 8)).show(ui, |ui| {
                    let key_tip = key.as_deref().map(|k| tf!(" · Key: {k}", " · Tonalidad: {k}")).unwrap_or_default();
                    if !STANDALONE.load(Ordering::Relaxed) && shared.host_bpm.load(Ordering::Relaxed) > 0.0 {
                        ui.label(egui::RichText::new(format!("{:.1} BPM", song.bpm)).color(t::TEXT))
                            .on_hover_text(tf!("Follows the DAW project tempo{key_tip}", "Sigue el tempo del proyecto del DAW{key_tip}"));
                    } else {
                        let r = ui.add(egui::DragValue::new(&mut song.bpm).range(40.0..=250.0).speed(0.1).max_decimals(1).suffix(" BPM"));
                        if tight && !key_tip.is_empty() {
                            r.on_hover_text(key_tip.trim_start_matches(" · "));
                        }
                    }
                    if let (Some(k), false) = (&key, tight) {
                        ui.add_space(4.0);
                        let (r, _) = ui.allocate_exact_size(Vec2::new(1.0, 16.0), Sense::hover());
                        ui.painter().rect_filled(r, CornerRadius::ZERO, t::BORDER);
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(k).color(t::TEAL)).on_hover_text(t!("Key", "Tonalidad"));
                    }
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if STANDALONE.load(Ordering::Relaxed)
                        && icon_button(ui, TopIcon::Maximize, false, true).on_hover_text(t!("Maximize / restore window", "Maximizar / restaurar ventana")).clicked()
                    {
                        crate::window::toggle_maximize();
                    }
                    if icon_button(ui, TopIcon::Export, false, has_audio).on_hover_text(t!("Export WAV (mix). Export MIDI is in the Project menu", "Exportar WAV (la mezcla). Exportar MIDI está en el menú Proyecto")).clicked() {
                        request_export_wav(ctx, shared, st, song);
                    }
                    if song.tracks.len() > 1 {
                        let any_ready = (0..song.tracks.len()).any(|i| !song.track_melody(i).is_empty() && !song.tracks[i].voice.is_empty());
                        let busy_all = st.busy == Some(t!("Singing voices", "Cantando voces"));
                        if icon_button(ui, if busy_all { TopIcon::Busy } else { TopIcon::RenderAll }, true, st.busy.is_none() && any_ready)
                            .on_hover_text(t!("Render all voices and mix them in stereo", "Renderizar todas las voces y mezclarlas en estéreo"))
                            .clicked()
                        {
                            let all: Vec<usize> = (0..song.tracks.len()).collect();
                            render_tracks(ctx, shared, st, song, &all, true);
                        }
                    }
                    let can = st.busy.is_none() && !melody.is_empty() && lyrics.problems.is_empty() && !song.active().voice.is_empty();
                    let busy_one = st.busy == Some(t!("Singing", "Cantando"));
                    let tip = if song.tracks.len() > 1 { t!("Render active track", "Renderizar la pista activa") } else { t!("Render vocal: sing the lyrics over the melody", "Renderizar voz: canta la letra sobre la melodía") };
                    if icon_button(ui, if busy_one { TopIcon::Busy } else { TopIcon::Render }, song.tracks.len() == 1, can).on_hover_text(tip).clicked() {
                        render_tracks(ctx, shared, st, song, &[song.active_track], true);
                    }
                    ui.add_space(8.0);
                    if connect_agents_button(ui, compact).on_hover_text(t!("Connect Claude, Codex, Antigravity, or other agents via MCP", "Conectar Claude, Codex, Antigravity u otros agentes vía MCP")).clicked() {
                        st.show_agents = !st.show_agents;
                    }
                    ui.add_space(6.0);
                    volume_control(ui, params, setter, compact);
                });
            });
        });
}

fn status_bar(ctx: &egui::Context, shared: &Shared, st: &Ui, song: &SongState) {
    egui::TopBottomPanel::bottom("status")
        .exact_height(28.0)
        .frame(egui::Frame::default().fill(t::PANEL).inner_margin(egui::Margin::symmetric(14, 4)).stroke(Stroke::new(1.0_f32, t::BORDER)))
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                if st.busy.is_some() {
                    ui.add(egui::Spinner::new().size(14.0).color(t::ACCENT_HI));
                }
                let color = if st.error { t::DANGER } else { t::TEXT_DIM };
                ui.label(egui::RichText::new(&st.status).size(12.0).color(color));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let sr = shared.sample_rate.load(Ordering::Relaxed);
                    ui.label(egui::RichText::new(format!("{:.1} kHz", sr / 1000.0)).size(11.5).color(t::TEXT_FAINT));
                    let mode = if STANDALONE.load(Ordering::Relaxed) { "Standalone" } else { t!("Plugin · follows DAW transport", "Plugin · sigue el transporte del DAW") };
                    ui.label(egui::RichText::new(mode).size(11.5).color(t::TEXT_FAINT));
                    let (dot, txt) = if st.connected { (t::OK, t!("Engine", "Motor")) } else { (t::DANGER, t!("Engine offline", "Motor desconectado")) };
                    ui.label(egui::RichText::new(txt).size(11.5).color(t::TEXT_DIM));
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(r.center(), 4.0, dot);
                    let _ = song;
                });
            });
        });
}

/// Singer card metadata: short name, description, and portrait (AI-generated, 192x192 RGBA).
struct Singer {
    bank: &'static str,
    name: &'static str,
    /// (English, Spanish).
    tagline: (&'static str, &'static str),
    portrait: &'static [u8],
}

const SINGERS: &[Singer] = &[
    Singer { bank: "chiaki", name: "Chiaki", tagline: ("Dark · warm", "Oscura · cálida"), portrait: include_bytes!("../assets/singers/chiaki.rgba") },
    Singer { bank: "hanami", name: "Hanami", tagline: ("Sweet · pop · non-commercial", "Dulce · pop · no comercial"), portrait: include_bytes!("../assets/singers/hanami.rgba") },
    Singer { bank: "nishiren", name: "Nishiren", tagline: ("Powerful · rock", "Potente · rock"), portrait: include_bytes!("../assets/singers/nishiren.rgba") },
];
const PORTRAIT_PX: usize = 192;

/// Voicebank of a voice: the id up to the first "_" (`nishiren_power` -> `nishiren`).
fn bank_of(id: &str) -> &str {
    id.split('_').next().unwrap_or(id)
}

/// Mode of a voice ("Power"), extracted from "Nishiren DS v2.1 (Power)".
fn mode_of(v: &Voice) -> String {
    v.name.split_once(" (").map(|(_, m)| m.trim_end_matches(')').to_string()).unwrap_or_else(|| "Standard".into())
}

fn portrait(ctx: &egui::Context, st: &mut Ui, s: &Singer) -> egui::TextureHandle {
    st.portraits
        .entry(s.bank)
        .or_insert_with(|| {
            let img = egui::ColorImage::from_rgba_unmultiplied([PORTRAIT_PX, PORTRAIT_PX], s.portrait);
            ctx.load_texture(format!("singer-{}", s.bank), img, egui::TextureOptions::LINEAR)
        })
        .clone()
}

/// Vocal-editor-style singer picker: a portrait card per singer, with the chosen
/// singer's styles (modes) underneath.
fn singer_picker(ctx: &egui::Context, ui: &mut egui::Ui, st: &mut Ui, song: &mut SongState) {
    if st.voices.is_empty() {
        t::card(ui, |ui| {
            ui.label(egui::RichText::new(t!("No voices: connect the engine (below)", "Sin voces: conecta el motor (abajo)")).color(t::TEXT_DIM));
        });
        return;
    }
    let cur = song.active().voice.clone();
    let cur_bank = bank_of(&cur).to_string();
    // Singers present on the engine, ordered by SINGERS metadata first, then any unknown ones.
    let mut banks: Vec<String> = Vec::new();
    for v in &st.voices {
        let b = bank_of(&v.id).to_string();
        if !banks.contains(&b) {
            banks.push(b);
        }
    }
    banks.sort_by_key(|b| SINGERS.iter().position(|s| s.bank == b).unwrap_or(usize::MAX));

    let mut pick: Option<String> = None;
    let gap = 8.0;
    let cols = 3usize;
    let w = ((ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32).floor();
    for row in banks.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for b in row {
                let info = SINGERS.iter().find(|s| s.bank == b);
                let selected = *b == cur_bank;
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, w + 40.0), Sense::click());
                let img_rect = Rect::from_min_size(rect.min, Vec2::splat(w));
                let p = ui.painter();
                match info {
                    Some(s) => {
                        let tex = portrait(ctx, st, s);
                        egui::Image::new(&tex).corner_radius(CornerRadius::same(12)).paint_at(ui, img_rect);
                    }
                    None => {
                        p.rect_filled(img_rect, CornerRadius::same(12), t::SURFACE_HI);
                        let initial: String = b.chars().next().map(|c| c.to_uppercase().collect()).unwrap_or_default();
                        p.text(img_rect.center(), Align2::CENTER_CENTER, initial, FontId::proportional(30.0), t::TEXT_DIM);
                    }
                }
                if !selected {
                    // dim unselected singers; brighten on hover
                    let a = if resp.hovered() { 40 } else { 110 };
                    p.rect_filled(img_rect, CornerRadius::same(12), Color32::from_black_alpha(a));
                }
                let stroke = if selected { Stroke::new(2.0_f32, t::ACCENT_HI) } else { Stroke::new(1.0_f32, t::BORDER) };
                p.rect_stroke(img_rect, CornerRadius::same(12), stroke, StrokeKind::Inside);
                let name = info.map(|s| s.name.to_string()).unwrap_or_else(|| {
                    let mut c = b.chars();
                    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
                });
                p.text(
                    Pos2::new(rect.center().x, img_rect.bottom() + 12.0),
                    Align2::CENTER_CENTER,
                    name,
                    FontId::proportional(13.5),
                    if selected { Color32::WHITE } else { t::TEXT },
                );
                let tag = info.map(|s| if crate::i18n::is_es() { s.tagline.1 } else { s.tagline.0 }.split(" · ").take(2).collect::<Vec<_>>().join(" · ")).unwrap_or_default();
                p.text(Pos2::new(rect.center().x, img_rect.bottom() + 29.0), Align2::CENTER_CENTER, tag, FontId::proportional(10.0), t::TEXT_DIM);
                if resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if let Some(s) = info.filter(|s| s.tagline.0.contains("non-commercial")) {
                    resp.clone().on_hover_text(tf!("{}: its vocoder is for non-commercial use only", "{}: su vocoder es solo para uso no comercial", s.name));
                }
                if resp.clicked() && !selected {
                    // when switching singers, pick their first style
                    pick = st.voices.iter().find(|v| bank_of(&v.id) == b).map(|v| v.id.clone());
                }
            }
        });
        ui.add_space(6.0);
    }

    // Styles for the selected singer.
    let modes: Vec<(String, String)> =
        st.voices.iter().filter(|v| bank_of(&v.id) == cur_bank).map(|v| (v.id.clone(), mode_of(v))).collect();
    if modes.len() > 1 {
        ui.label(egui::RichText::new(t!("Style", "Estilo")).size(11.0).color(t::TEXT_DIM));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for (id, mode) in &modes {
                if t::chip(ui, *id == cur, mode).clicked() && *id != cur {
                    pick = Some(id.clone());
                }
            }
        });
    }

    if let Some(id) = pick {
        let prev_modes = st.voices.iter().find(|x| x.id == cur).map(|x| x.modes.clone());
        let new_modes = st.voices.iter().find(|x| x.id == id).map(|x| x.modes.clone());
        if prev_modes != new_modes {
            song.active_mut().expression.speaker_mix.clear();
        }
        song.active_mut().voice = id;
        st.rerender = true;
    }
}

fn side_panel(ctx: &egui::Context, shared: &Shared, st: &mut Ui, song: &mut SongState, melody: &[MidiNote], lyrics: &Lyrics) {
    {
        let pos = shared.position_s.load(Ordering::Relaxed);
        let seek = shared.seek_s.load(Ordering::Relaxed);
        st.view_cursor_s = if pos.is_finite() { pos } else if seek.is_finite() { seek } else { 0.0 }.max(0.0) as f64;
    }
    egui::SidePanel::left("side")
        .exact_width(310.0)
        .resizable(false)
        .frame(egui::Frame::default().fill(t::PANEL).inner_margin(14.0).stroke(Stroke::new(1.0_f32, t::BORDER)))
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                // --- Parallel vocal tracks (duets, chords, choirs) ---
                tracks_section(ctx, ui, st, song);
                ui.add_space(6.0);

                // --- Singer (for active track) ---
                t::divider(ui);
                if t::section_header(ui, "singer", t::Icon::Mic, t!("Singer", "Cantante"), true, |ui| {
                    let lang = song.active().language.clone();
                    if t::chip(ui, lang == "es", "ES").on_hover_text(t!("Sing in Spanish (es/*)", "Cantar en español (es/*)")).clicked() && lang != "es" {
                        song.active_mut().language = "es".into();
                        st.rerender = true;
                        st.dirty = true;
                    }
                    if t::chip(ui, lang == "en", "EN").on_hover_text(t!("Sing in English (en/*)", "Cantar en inglés (en/*)")).clicked() && lang != "en" {
                        song.active_mut().language = "en".into();
                        st.rerender = true;
                        st.dirty = true;
                    }
                }) {
                    singer_picker(ctx, ui, st, song);
                }

                // --- Timbre and expression (for active track) ---
                t::divider(ui);
                if timbre_section(ctx, ui, &mut song.active_mut().expression, &st.rvc_models) {
                    st.rerender = true;
                    st.dirty = true;
                }

                // --- Style mix (multi-mode voicebanks only, e.g. Nishiren) ---
                let active_modes: Vec<String> = st
                    .voices
                    .iter()
                    .find(|v| v.id == song.active().voice)
                    .map(|v| v.modes.clone())
                    .unwrap_or_default();
                if active_modes.len() > 1 {
                    t::divider(ui);
                    style_mixer_section(ctx, ui, &active_modes, &mut song.active_mut().expression.speaker_mix);
                }

                // --- MIDI ---
                t::divider(ui);
                if t::section_header(ui, "midi", t::Icon::Piano, t!("Melody (MIDI)", "Melodía (MIDI)"), true, |_| {}) {
                t::card(ui, |ui| {
                    // Buttons first (from the right), then the path field takes what is left, so
                    // the row never gets wider than the panel whatever the language.
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(t!("Load", "Cargar")).clicked() {
                            load_midi(st, song);
                            st.dirty = true;
                        }
                        if ui.button(t!("Browse…", "Elegir…")).on_hover_text(t!("Choose a .mid file", "Buscar un archivo .mid")).clicked() {
                            spawn_import_midi_dialog(ctx, st);
                        }
                        ui.add(egui::TextEdit::singleline(&mut song.midi_path).desired_width(ui.available_width()).hint_text(t!("/path/to/song.mid", "/ruta/al/tema.mid")));
                    });
                    if let Some(m) = song.midi.clone() {
                        let label = |i: usize| m.parts.get(i).map(|p| tf!("{}. {} · {} notes", "{}. {} · {} notas", i + 1, p.label, p.notes.len())).unwrap_or_default();
                        ui.label(egui::RichText::new(t!("Lead voice", "Voz principal")).size(11.5).color(t::TEXT_DIM));
                        let prev_mel = song.melody_part;
                        egui::ComboBox::from_id_salt("melody").selected_text(label(song.melody_part)).width(ui.available_width()).show_ui(ui, |ui| {
                            for i in 0..m.parts.len() {
                                ui.selectable_value(&mut song.melody_part, i, label(i));
                            }
                        });
                        if song.melody_part != prev_mel {
                            let part_idx = song.melody_part;
                            song.load_midi_part_into_active(part_idx);
                        }
                        ui.label(egui::RichText::new(t!("Chords", "Acordes")).size(11.5).color(t::TEXT_DIM));
                        let ch_text = song.chords_part.map(label).unwrap_or_else(|| t!("none", "ninguno").into());
                        egui::ComboBox::from_id_salt("chords").selected_text(ch_text).width(ui.available_width()).show_ui(ui, |ui| {
                            ui.selectable_value(&mut song.chords_part, None, t!("none", "ninguno"));
                            for i in 0..m.parts.len() {
                                if i != song.melody_part {
                                    ui.selectable_value(&mut song.chords_part, Some(i), label(i));
                                }
                            }
                        });
                        ui.checkbox(&mut song.close_gaps, t!("Legato: close gaps < 1/16", "Legato: cerrar huecos < 1/16"));
                        if (song.bpm - m.bpm).abs() > 0.005 && ui.small_button(tf!("Reset to MIDI tempo ({:.1})", "Volver al tempo del MIDI ({:.1})", m.bpm)).clicked() {
                            song.bpm = m.bpm;
                        }
                        let host = shared.host_bpm.load(Ordering::Relaxed) as f64;
                        if !STANDALONE.load(Ordering::Relaxed) && host > 0.0 && (song.bpm - host).abs() > 0.005
                            && ui.small_button(tf!("Use DAW tempo ({host:.1})", "Usar el tempo del DAW ({host:.1})")).clicked()
                        {
                            song.bpm = host;
                        }
                        if m.tempo_changes {
                            ui.colored_label(Color32::from_rgb(250, 200, 90), t!("MIDI has tempo changes: using a single tempo", "El MIDI cambia de tempo: se usa uno solo"));
                        }
                    }
                });
                }

                // --- AI Lyrics ---
                t::divider(ui);
                if t::section_header(ui, "ai_lyrics", t::Icon::Sparkle, t!("AI Lyrics", "Letra con IA"), true, |_| {}) {
                t::card(ui, |ui| {
                    ui.label(egui::RichText::new(t!("Style", "Estilo")).size(11.5).color(t::TEXT_DIM));
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                        for s in STYLES {
                            if t::chip(ui, song.style == *s, s).clicked() {
                                song.style = s.to_string();
                            }
                        }
                    });
                    ui.add(egui::TextEdit::singleline(&mut song.style).desired_width(f32::INFINITY).hint_text(t!("or another style", "u otro estilo")));
                    ui.label(egui::RichText::new(t!("Theme", "Tema")).size(11.5).color(t::TEXT_DIM));
                    ui.add(egui::TextEdit::singleline(&mut song.theme).desired_width(f32::INFINITY).hint_text(t!("night drive, summer love…", "conducir de noche, amor de verano…")));
                    ui.add_space(4.0);
                    let can = st.busy.is_none() && !melody.is_empty() && !song.style.trim().is_empty() && !song.active().voice.is_empty();
                    let label = if st.busy == Some(t!("Writing lyrics", "Escribiendo la letra")) { t!("Writing…", "Escribiendo…") } else { t!("Generate lyrics", "Generar letra") };
                    if ui.add_enabled(can, t::primary(label).min_size(Vec2::new(ui.available_width(), 36.0))).clicked() {
                        let track_id = song.active().id;
                        let req = LyricsRequest {
                            voice: song.active().voice.clone(),
                            notes: plain(melody),
                            chords: plain(&song.chord_notes()),
                            style: song.style.trim().to_string(),
                            theme: song.theme.trim().to_string(),
                            tempo: song.bpm as f32,
                        };
                        let url = song.engine_url.clone();
                        let mel = melody.to_vec();
                        st.spawn(ctx, t!("Writing lyrics", "Escribiendo la letra"), move || Done::Lyrics(track_id, mel, client(&url).and_then(|c| c.lyrics(&req))));
                    }
                    ui.label(
                        egui::RichText::new(t!("Takes key, chords, and syllables per note into account. Double-click a note to edit its word; Tab moves to the next.", "Tiene en cuenta tonalidad, acordes y sílabas por nota. Doble clic en una nota para cambiar su palabra; Tab pasa a la siguiente."))
                            .size(11.0)
                            .color(t::TEXT_FAINT),
                    );
                });
                }

                // --- Full lyrics ---
                t::divider(ui);
                let n_problems = lyrics.problems.len();
                let lyrics_open = t::section_header(ui, "full_text", t::Icon::Text, t!("Full lyrics", "Letra completa"), false, |ui| {
                    if n_problems > 0 {
                        ui.label(egui::RichText::new(tf!("{n_problems} warning(s)", "{n_problems} aviso(s)")).size(11.0).color(t::DANGER));
                    }
                });
                if lyrics_open || n_problems > 0 {
                        let phrases = phrase_ranges(melody);
                        ui.label(
                            egui::RichText::new(tf!(
                                "One line per phrase ({}), one word per note, \"+\" extends the previous syllable.",
                                "Una línea por frase ({}), una palabra por nota, \"+\" alarga la anterior.",
                                phrases.iter().map(|r| r.len().to_string()).collect::<Vec<_>>().join(" · ")
                            ))
                            .size(11.0)
                            .color(t::TEXT_DIM),
                        );
                        let singing = st.is_singing();
                        let r = ui.add(
                            egui::TextEdit::multiline(&mut song.active_mut().lyrics)
                                .font(egui::TextStyle::Monospace)
                                .desired_rows(5)
                                .desired_width(f32::INFINITY)
                                .interactive(!singing)
                                .hint_text(t!("Paste or type lyrics", "Pega o escribe la letra")),
                        );
                        if singing {
                            r.on_hover_text(t!("Singing: lyrics can be edited once finished", "Cantando: la letra se puede editar al terminar"));
                        } else if r.changed() {
                            st.lyrics_typed_at = Some(Instant::now());
                            st.dirty = true;
                        }
                }
                for p in &lyrics.problems {
                    ui.colored_label(t::DANGER, p);
                }

                // --- Engine ---
                t::divider(ui);
                let connected = st.connected;
                let engine_open = t::section_header(ui, "engine", t::Icon::Power, t!("Engine", "Motor"), !connected, |ui| {
                    let (txt, col) = if connected { (t!("connected", "conectado"), t::OK) } else { (t!("offline", "sin conexión"), t::DANGER) };
                    ui.label(egui::RichText::new(txt).size(11.0).color(col));
                    let (d, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(d.center(), 3.5, col);
                });
                if engine_open {
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut song.engine_url).desired_width(ui.available_width() - 82.0));
                        if ui.add_enabled(st.busy.is_none(), egui::Button::new(t!("Connect", "Conectar"))).clicked() {
                            fetch_voices(ctx, st, song);
                        }
                    });
                }
                ui.add_space(12.0);
            });
        });
}

/// Parallel vocal tracks panel: add duets, harmonies (+3rd/+5th/+8va),
/// stereo L/R choirs, Mute/Solo, per-track volume and pan.
/// After moving or deleting a piece: splice the existing audio immediately, and queue
/// a re-render (phrase gaps affect how it is sung).
fn piece_audio_edit(st: &mut Ui, song: &SongState, li: usize, lo: f64, hi: f64, delta: Option<f64>) {
    let Some(tr) = song.tracks.get(li) else { return };
    if let Some(a) = st.rendered.get(&tr.id) {
        // audio is in seconds at its render tempo (may briefly differ in a DAW)
        let k = if a.bpm > 0.0 && song.bpm > 0.0 { song.bpm / a.bpm } else { 1.0 };
        let to_audio = |t: f64| a.start_s + (t - a.start_s) * k;
        let edited = a.spliced(to_audio(lo), to_audio(hi), delta.map(|d| d * k));
        st.rendered.insert(tr.id, Arc::new(edited));
    }
    if !tr.notes.is_empty() && !st.pending_render.contains(&tr.id) {
        st.pending_render.push(tr.id);
    }
    st.mix_dirty = true;
    st.dirty = true;
    st.view.selected = None;
    st.view.editing = None;
}

/// "Copy to another singer" menu: copies the entire `src` track (notes, lyrics, pitch,
/// expression) into a new track with the chosen voice, and queues it to render immediately.
fn copy_to_singer_menu(ui: &mut egui::Ui, st: &mut Ui, song: &mut SongState, src: usize) {
    ui.label(egui::RichText::new(t!("COPY TO ANOTHER SINGER", "COPIAR A OTRA CANTANTE")).size(9.5).color(t::TEXT_FAINT).strong());
    let Some(tr) = song.tracks.get(src) else { return };
    let (cur, lang, name, empty) = (tr.voice.clone(), tr.language.clone(), tr.name.clone(), tr.notes.is_empty());
    if empty {
        ui.label(egui::RichText::new(t!("Track has no notes", "La pista no tiene notas")).size(11.5).color(t::TEXT_DIM));
        return;
    }
    let cur_modes = st.voices.iter().find(|v| v.id == cur).map(|v| v.modes.clone());
    let mut pick: Option<(String, String, String, bool)> = None;
    for v in &st.voices {
        if v.id == cur {
            continue;
        }
        let speaks = v.language == lang || v.languages.contains(&lang);
        let tip = if speaks { tf!("Same melody and lyrics sung by {}", "La misma melodía y letra cantadas por {}", v.name) } else { tf!("{} does not sing in \"{lang}\": will sing in \"{}\"", "{} no canta en «{lang}»: cantará en «{}»", v.name, v.language) };
        if ui.button(egui::RichText::new(&v.name).size(12.0)).on_hover_text(tip).clicked() {
            let singer = SINGERS.iter().find(|s| s.bank == bank_of(&v.id)).map(|s| s.name.to_string()).unwrap_or_else(|| v.name.clone());
            let base = name.split(" · ").next().unwrap_or(&name).to_string();
            pick = Some((
                v.id.clone(),
                if speaks { lang.clone() } else { v.language.clone() },
                format!("{base} · {singer}"),
                cur_modes.as_ref() == Some(&v.modes),
            ));
            ui.close_menu();
        }
    }
    if let Some((voice, language, new_name, same_modes)) = pick {
        let idx = song.copy_track_to_voice(src, &voice, &language, new_name, same_modes);
        let id = song.tracks[idx].id;
        if !st.pending_render.contains(&id) {
            st.pending_render.push(id);
        }
        st.view.selected = None;
        st.view.editing = None;
        st.mix_dirty = true;
        st.dirty = true;
    }
}

/// Effects icon (three mixer faders) painted over a button.
fn paint_fx_icon(ui: &egui::Ui, r: Rect, col: Color32) {
    let p = ui.painter();
    let c = r.center();
    for (k, knob) in [(-1.0_f32, 2.5_f32), (0.0, -2.5), (1.0, 1.0)] {
        let x = c.x + k * 4.0;
        p.line_segment([Pos2::new(x, c.y - 5.5), Pos2::new(x, c.y + 5.5)], Stroke::new(1.2, col.gamma_multiply(0.7)));
        p.rect_filled(Rect::from_center_size(Pos2::new(x, c.y + knob), Vec2::new(4.5, 2.6)), CornerRadius::same(1), col);
    }
}

/// One effect's header: on/off toggle with its name. Returns whether it was toggled.
fn fx_header(ui: &mut egui::Ui, on: &mut bool, name: &str) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        if t::chip(ui, *on, if *on { "ON" } else { "OFF" }).clicked() {
            *on = !*on;
            changed = true;
        }
        ui.label(egui::RichText::new(name).size(12.5).strong().color(if *on { t::TEXT } else { t::TEXT_DIM }));
    });
    changed
}

/// One effect parameter: label, slider and its value.
fn fx_slider(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, fmt: impl Fn(f32) -> String, log: bool) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized([82.0, 18.0], egui::Label::new(egui::RichText::new(label).size(11.0).color(t::TEXT_DIM)));
        ui.spacing_mut().slider_width = 100.0;
        changed = ui.add(egui::Slider::new(v, range).show_value(false).logarithmic(log)).changed();
        ui.label(egui::RichText::new(fmt(*v)).font(FontId::monospace(10.5)).color(t::TEXT_DIM));
    });
    changed
}

/// Effects panel of one track. Returns whether anything changed.
fn fx_menu(ui: &mut egui::Ui, fx: &mut crate::fx::TrackFx) -> bool {
    let db = |v: f32| format!("{v:+.1} dB");
    let hz = |v: f32| if v >= 1000.0 { format!("{:.1} kHz", v / 1000.0) } else { format!("{v:.0} Hz") };
    let pct = |v: f32| format!("{:.0}%", v * 100.0);
    let ms = |v: f32| format!("{v:.0} ms");
    let mut ch = false;
    ui.label(egui::RichText::new(t!("TRACK EFFECTS", "EFECTOS DE LA PISTA")).size(9.5).color(t::TEXT_FAINT).strong());
    ui.add_space(2.0);

    ch |= fx_header(ui, &mut fx.eq.on, "EQ");
    if fx.eq.on {
        let e = &mut fx.eq;
        ch |= fx_slider(ui, &mut e.low_cut_hz, 20.0..=400.0, t!("Low cut", "Corte graves"), |v| if v <= 21.0 { t!("off", "no").into() } else { hz(v) }, true);
        ch |= fx_slider(ui, &mut e.low_db, -12.0..=12.0, t!("Lows", "Graves"), db, false);
        ch |= fx_slider(ui, &mut e.mid_db, -12.0..=12.0, t!("Mids", "Medios"), db, false);
        ch |= fx_slider(ui, &mut e.mid_hz, 300.0..=6000.0, t!("Mid freq", "Frec. medios"), hz, true);
        ch |= fx_slider(ui, &mut e.high_db, -12.0..=12.0, t!("Highs", "Agudos"), db, false);
    }
    ui.separator();
    ch |= fx_header(ui, &mut fx.comp.on, t!("Compression", "Compresión"));
    if fx.comp.on {
        let c = &mut fx.comp;
        ch |= fx_slider(ui, &mut c.threshold_db, -40.0..=0.0, t!("Threshold", "Umbral"), |v| format!("{v:.0} dB"), false);
        ch |= fx_slider(ui, &mut c.ratio, 1.0..=12.0, "Ratio", |v| format!("{v:.1}:1"), true);
        ch |= fx_slider(ui, &mut c.attack_ms, 1.0..=100.0, t!("Attack", "Ataque"), ms, true);
        ch |= fx_slider(ui, &mut c.release_ms, 20.0..=600.0, "Release", ms, true);
        ch |= fx_slider(ui, &mut c.makeup_db, 0.0..=18.0, t!("Gain", "Ganancia"), db, false);
    }
    ui.separator();
    ch |= fx_header(ui, &mut fx.delay.on, "Delay");
    if fx.delay.on {
        let d = &mut fx.delay;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            for (beats, name) in [(0.25, "1/16"), (0.5, "1/8"), (0.75, "1/8."), (1.0, "1/4"), (1.5, "1/4."), (2.0, "1/2")] {
                if t::chip(ui, (d.beats - beats).abs() < 1e-3, name).on_hover_text(t!("Delay time, follows the tempo", "Tiempo del delay, sigue el tempo")).clicked() {
                    d.beats = beats;
                    ch = true;
                }
            }
        });
        ch |= fx_slider(ui, &mut d.feedback, 0.0..=0.9, t!("Feedback", "Repeticiones"), pct, false);
        ch |= fx_slider(ui, &mut d.mix, 0.0..=1.0, t!("Level", "Nivel"), pct, false);
    }
    ui.separator();
    ch |= fx_header(ui, &mut fx.reverb.on, "Reverb");
    if fx.reverb.on {
        let r = &mut fx.reverb;
        ch |= fx_slider(ui, &mut r.size, 0.0..=1.0, t!("Size", "Tamaño"), pct, false);
        ch |= fx_slider(ui, &mut r.damping, 0.0..=1.0, t!("Damping", "Amortiguar"), pct, false);
        ch |= fx_slider(ui, &mut r.predelay_ms, 0.0..=120.0, "Pre-delay", ms, false);
        ch |= fx_slider(ui, &mut r.mix, 0.0..=1.0, t!("Level", "Nivel"), pct, false);
    }
    if fx.any_on() {
        ui.add_space(4.0);
        if ui.small_button(t!("Turn all off", "Apagar todos")).clicked() {
            *fx = crate::fx::TrackFx { eq: crate::fx::EqFx { on: false, ..fx.eq }, comp: crate::fx::CompFx { on: false, ..fx.comp }, delay: crate::fx::DelayFx { on: false, ..fx.delay }, reverb: crate::fx::ReverbFx { on: false, ..fx.reverb } };
            ch = true;
        }
    }
    ch
}

/// Copy icon (two overlapping sheets) painted over a button.
fn paint_copy_icon(ui: &egui::Ui, r: Rect, col: Color32) {
    let p = ui.painter();
    let s = Stroke::new(1.3_f32, col);
    let c = r.center();
    p.rect_stroke(Rect::from_center_size(c + Vec2::new(-2.0, -2.0), Vec2::splat(8.0)), CornerRadius::same(2), s, StrokeKind::Middle);
    p.rect_filled(Rect::from_center_size(c + Vec2::new(2.0, 2.0), Vec2::splat(8.0)), CornerRadius::same(2), t::BG);
    p.rect_stroke(Rect::from_center_size(c + Vec2::new(2.0, 2.0), Vec2::splat(8.0)), CornerRadius::same(2), s, StrokeKind::Middle);
}

fn tracks_section(ctx: &egui::Context, ui: &mut egui::Ui, st: &mut Ui, song: &mut SongState) {
    let title = tf!("Vocal tracks · {}", "Pistas vocales · {}", song.tracks.len());
    let open = t::section_header(ui, "tracks", t::Icon::Tracks, &title, true, |ui| {
        {
            if ui.add(t::ghost(t!("+ Voice", "+ Voz"))).on_hover_text(t!("Add a new parallel vocal track (duet / counterpoint)", "Añadir una pista vocal nueva en paralelo (dueto / contrapunto)")).clicked() {
                let n = song.tracks.len() + 1;
                let default_voice = st
                    .voices
                    .get((n - 1) % st.voices.len().max(1))
                    .map(|v| v.id.clone())
                    .unwrap_or_else(|| song.active().voice.clone());
                song.add_track(tf!("Voice {n}", "Voz {n}"), default_voice);
                st.view.selected = None;
                st.view.editing = None;
            }
        }
    });
    if !open {
        return;
    }

    t::card(ui, |ui| {
        let mut to_remove: Option<usize> = None;
        let n_tracks = song.tracks.len();
        for i in 0..n_tracks {
            let col = roll::track_color(i);
            let selected = song.active_track == i;
            let (tr_name, tr_muted, voice_short, n_notes) = {
                let tr = &song.tracks[i];
                (
                    tr.name.clone(),
                    tr.muted,
                    tr.voice.split('_').next().unwrap_or(&tr.voice).to_string(),
                    tr.notes.len(),
                )
            };
            let fill = if selected { col.gamma_multiply(0.18) } else { Color32::TRANSPARENT };
            let stroke = if selected { Stroke::new(1.0_f32, col.gamma_multiply(0.6)) } else { Stroke::NONE };

            egui::Frame::default()
                .fill(fill)
                .stroke(stroke)
                .corner_radius(CornerRadius::same(7))
                .inner_margin(egui::Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (av, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
                        let singer = SINGERS.iter().find(|s| s.bank == voice_short);
                        match singer {
                            Some(s) => {
                                let tex = portrait(ctx, st, s);
                                let img = egui::Image::new(&tex).corner_radius(CornerRadius::same(13));
                                let img = if tr_muted { img.tint(Color32::from_gray(90)) } else { img };
                                img.paint_at(ui, av);
                            }
                            None => {
                                ui.painter().circle_filled(av.center(), 13.0, t::SURFACE_HI);
                            }
                        }
                        let dot = av.right_bottom() - Vec2::splat(3.0);
                        ui.painter().circle_filled(dot, 4.5, t::PANEL);
                        ui.painter().circle_filled(dot, 3.2, if tr_muted { t::TEXT_FAINT } else { col });
                        let singer_name = singer.map(|s| s.name.to_string()).unwrap_or_else(|| voice_short.clone());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            if n_tracks > 1 && ui.small_button("×").on_hover_text(t!("Delete track", "Eliminar pista")).clicked() {
                                to_remove = Some(i);
                            }
                            let copy = ui.menu_button(egui::RichText::new("    ").size(10.5), |ui| {
                                ui.set_min_width(200.0);
                                copy_to_singer_menu(ui, st, song, i);
                            });
                            paint_copy_icon(ui, copy.response.rect, t::TEXT_DIM);
                            copy.response.on_hover_text(t!("Copy to another singer: same melody and lyrics with another model", "Copiar a otra cantante: la misma melodía y letra con otro modelo"));
                            let fx_on = song.tracks[i].fx.any_on();
                            let fx_btn = ui.menu_button(egui::RichText::new("    ").size(10.5), |ui| {
                                ui.set_min_width(250.0);
                                ui.set_max_width(250.0);
                                if fx_menu(ui, &mut song.tracks[i].fx) {
                                    st.mix_dirty = true;
                                    st.dirty = true;
                                }
                            });
                            paint_fx_icon(ui, fx_btn.response.rect, if fx_on { t::ACCENT } else { t::TEXT_DIM });
                            fx_btn.response.on_hover_text(if fx_on {
                                t!("Effects (on): EQ, compression, delay and reverb", "Efectos (activos): EQ, compresión, delay y reverb")
                            } else {
                                t!("Effects: EQ, compression, delay and reverb", "Efectos: EQ, compresión, delay y reverb")
                            });
                            let tr_mut = &mut song.tracks[i];
                            let s_btn = egui::Button::new(egui::RichText::new("S").size(10.5).strong().color(if tr_mut.solo { Color32::BLACK } else { t::TEXT_DIM }))
                                .fill(if tr_mut.solo { Color32::from_rgb(0xfb, 0xbf, 0x24) } else { t::BG })
                                .min_size(Vec2::new(20.0, 20.0));
                            if ui.add(s_btn).on_hover_text("Solo").clicked() {
                                tr_mut.solo = !tr_mut.solo;
                                st.mix_dirty = true;
                            }
                            let m_btn = egui::Button::new(egui::RichText::new("M").size(10.5).strong().color(if tr_mut.muted { Color32::WHITE } else { t::TEXT_DIM }))
                                .fill(if tr_mut.muted { t::DANGER } else { t::BG })
                                .min_size(Vec2::new(20.0, 20.0));
                            if ui.add(m_btn).on_hover_text(t!("Mute", "Silenciar (Mute)")).clicked() {
                                tr_mut.muted = !tr_mut.muted;
                                st.mix_dirty = true;
                            }
                            // name and note count take whatever the buttons leave (the row never widens the panel)
                            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                let label_resp = ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(format!("{tr_name} · {singer_name}"))
                                            .size(12.0)
                                            .strong()
                                            .color(if tr_muted { t::TEXT_FAINT } else if selected { Color32::WHITE } else { t::TEXT }),
                                    )
                                    .sense(Sense::click())
                                    .truncate(),
                                )
                                .on_hover_text(tf!("{} · {} — {} notes", "{} · {} — {} notas", tr_name, singer_name, n_notes));
                                if label_resp.clicked() {
                                    song.active_track = i;
                                    st.view.selected = None;
                                    st.view.editing = None;
                                }
                                if label_resp.hovered() {
                                    ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                                }

                            });
                        });
                    });
                });
        }
        if let Some(idx) = to_remove {
            if let Some(removed_id) = song.remove_track(idx) {
                st.rendered.remove(&removed_id);
                st.mix_dirty = true;
                st.view.selected = None;
                st.view.editing = None;
            }
        }

        // Quick mix for active track (Volume + Pan L/C/R, without re-rendering)
        ui.add_space(4.0);
        let prev_vol = song.active().volume;
        let prev_pan = song.active().pan;
        {
            let active = song.active_mut();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Vol ").size(11.0).color(t::TEXT_DIM));
                ui.spacing_mut().slider_width = ui.available_width() - 48.0;
                ui.add(egui::Slider::new(&mut active.volume, 0.0..=1.5).show_value(false).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)));
                ui.label(egui::RichText::new(format!("{:.0}%", active.volume * 100.0)).font(FontId::monospace(10.5)).color(t::TEXT_DIM));
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Pan").size(11.0).color(t::TEXT_DIM));
                ui.spacing_mut().slider_width = ui.available_width() - 48.0;
                ui.add(egui::Slider::new(&mut active.pan, -1.0..=1.0).show_value(false));
                let pan_txt = if active.pan.abs() < 0.04 {
                    "C".to_string()
                } else if active.pan < 0.0 {
                    format!("L{:.0}", -active.pan * 100.0)
                } else {
                    format!("R{:.0}", active.pan * 100.0)
                };
                ui.label(egui::RichText::new(pan_txt).font(FontId::monospace(10.5)).color(t::TEXT_DIM));
            });
        }
        if (song.active().volume - prev_vol).abs() > 1e-4 || (song.active().pan - prev_pan).abs() > 1e-4 {
            st.mix_dirty = true;
        }

        // Quick buttons for harmonies, vocal chords, and stereo choir
        let has_notes = !song.active().notes.is_empty();
        ui.add_space(4.0);
        ui.label(egui::RichText::new(t!("Duplicate harmony / choir", "Duplicar armonía / coro")).size(10.5).color(t::TEXT_FAINT));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            let src = song.active_track;
            ui.add_enabled_ui(has_notes, |ui| {
                ui.menu_button(egui::RichText::new(t!("Other singer…", "Otra cantante…")).size(11.5).color(t::ACCENT_HI), |ui| {
                    ui.set_min_width(200.0);
                    copy_to_singer_menu(ui, st, song, src);
                })
                .response
                .on_hover_text(t!("Copy this track so another singer sings the same melody and lyrics", "Copia esta pista para que otra cantante cante la misma melodía y letra"));
            });
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(t!("+3rd", "+3ª")).size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(t!("Add major third (+4 semitones)", "Añade tercera mayor (+4 semitonos)")).clicked() {
                song.duplicate_track_transposed(src, 4, t!("Harmony +3rd", "Armonía +3ª"), 0.35, 0.08);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(t!("+m3", "+3ªm")).size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(t!("Add minor third (+3 semitones)", "Añade tercera menor (+3 semitonos)")).clicked() {
                song.duplicate_track_transposed(src, 3, t!("Harmony +m3", "Armonía +3ªm"), 0.35, 0.08);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(t!("+5th", "+5ª")).size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(t!("Add perfect fifth (+7 semitones)", "Añade quinta justa (+7 semitonos)")).clicked() {
                song.duplicate_track_transposed(src, 7, t!("Harmony +5th", "Armonía +5ª"), -0.35, -0.08);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(t!("+8va", "+8ª")).size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(t!("Add octave above (+12 semitones)", "Añade octava arriba (+12 semitonos)")).clicked() {
                song.duplicate_track_transposed(src, 12, t!("Octave +8va", "Octava +8ª"), 0.0, -0.15);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(t!("+Choir L/R", "+Coro L/R")).size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(t!("Add stereo double choir (L/R) with subtle timbre variation", "Añade doble coro estéreo (L/R) con ligera variación de timbre")).clicked() {
                let l = song.duplicate_track_transposed(src, 0, t!("Choir L", "Coro L"), -0.65, -0.12);
                song.tracks[l].expression.breathiness = (song.tracks[l].expression.breathiness + 4.0).clamp(-24.0, 24.0);
                let r = song.duplicate_track_transposed(src, 0, t!("Choir R", "Coro R"), 0.65, 0.12);
                song.tracks[r].expression.breathiness = (song.tracks[r].expression.breathiness + 4.0).clamp(-24.0, 24.0);
            }
        });
        ui.add_space(2.0);
        ui.label(egui::RichText::new(t!("In-key harmony (follows scale)", "Armonía en tono (sigue la escala)")).size(10.5).color(t::TEXT_FAINT));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            let src = song.active_track;
            let from = if st.chorus_only { Some(st.view_cursor_s) } else { None };
            for (label, steps, pan, gd, tip) in [
                (t!("+3rd", "+3ª"), 2, 0.4f32, 0.05f32, t!("Third above, diatonic to the scale", "Tercera por encima, dentro de la escala")),
                (t!("+5th", "+5ª"), 4, -0.4, -0.05, t!("Fifth above, diatonic to the scale", "Quinta por encima, dentro de la escala")),
                (t!("−3rd", "−3ª"), -2, -0.25, 0.15, t!("Third below, diatonic to the scale", "Tercera por debajo, dentro de la escala")),
                (t!("−8va", "−8ª"), -7, 0.0, 0.25, t!("Octave below (low reinforcement)", "Octava por debajo (refuerzo grave)")),
            ] {
                if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(label).size(11.5).color(t::ACCENT_HI)).fill(t::ACCENT.gamma_multiply(0.12)).stroke(Stroke::new(1.0_f32, t::ACCENT.gamma_multiply(0.5))).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(tip).clicked() {
                    song.duplicate_track_diatonic(src, steps, from, tf!("Harmony {label}", "Armonía {label}"), pan, gd);
                    st.mix_dirty = true;
                }
            }
        });
        ui.checkbox(&mut st.chorus_only, egui::RichText::new(t!("From playhead only (e.g. chorus)", "Solo desde el cursor (p. ej. el estribillo)")).size(11.0).color(t::TEXT_DIM));
    });
}

/// Slim DAW / ACE Studio-style slider: rounded bar filled from the neutral point,
/// formatted readout on the right, and double-click to reset.
#[allow(clippy::too_many_arguments)]
fn timbre_slider(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    min: f32,
    max: f32,
    default: f32,
    suffix: &str,
    accent: Color32,
    hint: &str,
) {
    let changed_from_default = (*value - default).abs() > 1e-3;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(12.0).color(if changed_from_default { t::TEXT } else { t::TEXT_DIM }));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let txt = if suffix == "x" {
                format!("{:.2}x", *value)
            } else if suffix.is_empty() {
                format!("{:+.2}", *value)
            } else {
                format!("{:+.1}{suffix}", *value)
            };
            ui.label(
                egui::RichText::new(txt)
                    .font(FontId::monospace(11.5))
                    .color(if changed_from_default { accent } else { t::TEXT_FAINT }),
            );
        });
    });

    let desired = Vec2::new(ui.available_width(), 18.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    if resp.double_clicked() {
        *value = default;
    } else if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let frac = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            *value = min + frac * (max - min);
        }
    }
    if resp.hovered() || resp.dragged() {
        ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    let p = ui.painter();
    let track_h = 5.0;
    let track = egui::Rect::from_center_size(rect.center(), Vec2::new(rect.width(), track_h));
    p.rect_filled(track, CornerRadius::same(3), t::BG);

    let to_x = |v: f32| rect.left() + ((v - min) / (max - min)).clamp(0.0, 1.0) * rect.width();
    let x_val = to_x(*value);
    let x_def = to_x(default);

    // Neutral point tick
    p.line_segment(
        [Pos2::new(x_def, track.top() - 2.0), Pos2::new(x_def, track.bottom() + 2.0)],
        Stroke::new(1.0_f32, t::BORDER),
    );

    // Active fill from neutral point to current value
    let fill_l = x_val.min(x_def);
    let fill_r = x_val.max(x_def);
    if fill_r - fill_l > 0.5 {
        let fill_rect = egui::Rect::from_min_max(Pos2::new(fill_l, track.top()), Pos2::new(fill_r, track.bottom()));
        p.rect_filled(fill_rect, CornerRadius::same(3), accent);
    }

    // Circular thumb
    let r = if resp.hovered() || resp.dragged() { 6.5 } else { 5.5 };
    let thumb_fill = if changed_from_default || resp.hovered() || resp.dragged() { Color32::WHITE } else { t::TEXT_DIM };
    p.circle_filled(Pos2::new(x_val, rect.center().y), r, thumb_fill);
    if resp.hovered() || resp.dragged() {
        p.circle_stroke(Pos2::new(x_val, rect.center().y), r + 1.5, Stroke::new(1.5_f32, accent.gamma_multiply(0.7)));
    }

    resp.on_hover_text(tf!("{hint}\n(Double-click to reset)", "{hint}\n(Doble clic para restablecer)"));
}

fn is_timbre_default(e: &Expression) -> bool {
    e.gender.abs() < 1e-3
        && e.tension.abs() < 1e-3
        && e.breathiness.abs() < 1e-3
        && e.voicing.abs() < 1e-3
        && e.energy.abs() < 1e-3
        && (e.velocity - 1.0).abs() < 1e-3
        && (e.expr - 1.0).abs() < 1e-3
}

fn reset_timbre(e: &mut Expression) {
    let mix = std::mem::take(&mut e.speaker_mix);
    // Finish options (breaths, humanize, polish) are not timbre: preserve them.
    let (breaths, humanize, polish) = (e.breaths, e.humanize, e.polish);
    *e = Expression { speaker_mix: mix, breaths, humanize, polish, ..Expression::default() };
}

/// Returns `true` if a finish option changed (requires re-rendering).
fn timbre_section(ctx: &egui::Context, ui: &mut egui::Ui, expr: &mut Expression, rvc_models: &[String]) -> bool {
    let open = t::section_header(ui, "timbre", t::Icon::Sliders, t!("Timbre & expression", "Timbre y expresión"), true, |ui| {
        if !is_timbre_default(expr) && ui.add(t::ghost(t!("Reset", "Restablecer"))).clicked() {
            reset_timbre(expr);
        }
    });
    if !open {
        return false;
    }
    let mut finish_changed = false;
    t::card(ui, |ui| {
        // Quick vocal character presets
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            if t::chip(ui, is_timbre_default(expr), t!("Neutral", "Neutro")).clicked() {
                reset_timbre(expr);
            }
            let airy = expr.breathiness > 6.0 && expr.tension < -1.0;
            if t::chip(ui, airy, t!("Airy", "Aireado")).clicked() {
                reset_timbre(expr);
                expr.breathiness = 10.0;
                expr.tension = -2.5;
                expr.gender = -0.10;
            }
            let power = expr.tension > 3.0 && expr.energy > 3.0;
            if t::chip(ui, power, t!("Power", "Potente")).clicked() {
                reset_timbre(expr);
                expr.tension = 4.5;
                expr.energy = 6.0;
                expr.breathiness = -6.0;
            }
            let deep = expr.gender > 0.25 && expr.tension <= 2.5;
            if t::chip(ui, deep, t!("Deep", "Grave")).clicked() {
                reset_timbre(expr);
                expr.gender = 0.35;
                expr.tension = 1.5;
            }
            let bright = expr.gender < -0.25;
            if t::chip(ui, bright, t!("Bright", "Agudo")).clicked() {
                reset_timbre(expr);
                expr.gender = -0.35;
                expr.breathiness = 4.0;
            }
        });
        ui.add_space(4.0);

        timbre_slider(ctx, ui, t!("Gender", "Género"), &mut expr.gender, -1.0, 1.0, 0.0, "", t::ACCENT, t!("Shifts formants: negative is brighter, positive is deeper.", "Desplaza los formantes: negativo más agudo, positivo más grave."));
        timbre_slider(ctx, ui, t!("Tension", "Tensión"), &mut expr.tension, -10.0, 10.0, 0.0, "", t::ACCENT, t!("Blends from soft/relaxed to tense/powerful.", "Cambia de voz suave/relajada a tensa/potente."));
        timbre_slider(ctx, ui, t!("Breathiness", "Aire"), &mut expr.breathiness, -24.0, 24.0, 0.0, " dB", t::TEAL, t!("Amount of air/breath in the voice.", "Cantidad de aire/respiración en la voz."));
        timbre_slider(ctx, ui, t!("Expressiveness", "Expresividad"), &mut expr.expr, 0.0, 2.0, 1.0, "x", t::TEAL, t!("Strength of pitch inflections.", "Intensidad de las inflexiones de pitch."));

        egui::CollapsingHeader::new(egui::RichText::new(t!("Advanced", "Avanzado")).size(11.0).color(t::TEXT_DIM))
            .id_salt("timbre_adv")
            .default_open(false)
            .show(ui, |ui| {
                timbre_slider(ctx, ui, t!("Energy", "Energía"), &mut expr.energy, -24.0, 24.0, 0.0, " dB", t::ACCENT_HI, t!("Vocal energy offset.", "Offset de energía vocal."));
                timbre_slider(ctx, ui, t!("Voicing", "Sonoridad"), &mut expr.voicing, -24.0, 24.0, 0.0, " dB", t::ACCENT_HI, t!("Balance between harmonic and noise components.", "Balance entre componente armónico y ruido."));
                timbre_slider(ctx, ui, t!("Velocity", "Velocidad"), &mut expr.velocity, 0.5, 2.0, 1.0, "x", t::TEAL, t!("Consonant articulation speed.", "Velocidad de articulación de consonantes."));
            });

        // Engine finish: breaths, humanization, and polish (per track).
        ui.add_space(6.0);
        ui.label(egui::RichText::new(t!("FINISH", "ACABADO")).size(9.5).color(t::TEXT_FAINT).strong());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            if t::chip(ui, expr.breaths, t!("Breaths", "Respiraciones"))
                .on_hover_text(t!("Automatic breath (120–180 ms) before each phrase after a pause", "Respiración automática (120–180 ms) antes de cada frase tras una pausa"))
                .clicked()
            {
                expr.breaths = !expr.breaths;
                finish_changed = true;
            }
            if t::chip(ui, expr.humanize, t!("Humanize", "Humanizar"))
                .on_hover_text(t!("Micro-vibrato on sustained notes, scooped attacks, and phrase-end energy taper", "Micro-vibrato en notas largas, entrada con scoop y caída de energía al final de frase"))
                .clicked()
            {
                expr.humanize = !expr.humanize;
                finish_changed = true;
            }
            if t::chip(ui, expr.polish, t!("Polish", "Pulido"))
                .on_hover_text(t!("85 Hz high-pass, smooths 5–7 kHz harshness, light compression, and subtle room", "Filtro de graves a 85 Hz, suaviza la estridencia de 5–7 kHz, compresión ligera y una sala mínima"))
                .clicked()
            {
                expr.polish = !expr.polish;
                finish_changed = true;
            }
        });

        // RVC timbre (optional): converts the DiffSinger vocal to the timbre of an RVC v2 model.
        if !rvc_models.is_empty() || expr.rvc_model.is_some() {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(t!("RVC TIMBRE", "TIMBRE RVC")).size(9.5).color(t::TEXT_FAINT).strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                if t::chip(ui, expr.rvc_model.is_none(), t!("None", "Ninguno")).on_hover_text(t!("DiffSinger only", "Solo DiffSinger")).clicked() && expr.rvc_model.is_some() {
                    expr.rvc_model = None;
                    finish_changed = true;
                }
                for m in rvc_models {
                    let sel = expr.rvc_model.as_deref() == Some(m.as_str());
                    if t::chip(ui, sel, m).on_hover_text(t!("Run the vocal through this RVC v2 model after DiffSinger", "Pasar la voz por este modelo RVC v2 después de DiffSinger")).clicked() && !sel {
                        expr.rvc_model = Some(m.clone());
                        finish_changed = true;
                    }
                }
                if let Some(m) = &expr.rvc_model {
                    if !rvc_models.contains(m) {
                        ui.label(egui::RichText::new(tf!("\"{m}\" is not on the engine", "«{m}» no está en el motor")).size(11.0).color(t::DANGER));
                    }
                }
            });
            if expr.rvc_model.is_some() {
                timbre_slider(ctx, ui, t!("RVC Pitch", "Tono RVC"), &mut expr.rvc_pitch_shift, -12.0, 12.0, 0.0, " st", t::TEAL, t!("Transposes the pitch sent to RVC (semitones), e.g. +12 for a higher voice model. Applied on render.", "Transpone el pitch que recibe RVC (semitonos), p. ej. +12 para un modelo de voz aguda. Se aplica al renderizar."));
                expr.rvc_pitch_shift = expr.rvc_pitch_shift.round();
            }
        }
    });
    finish_changed
}

fn mode_color(i: usize) -> Color32 {
    const PALETTE: [Color32; 7] = [
        Color32::from_rgb(0x8b, 0x6c, 0xff), // violet
        Color32::from_rgb(0x2e, 0xd3, 0xc0), // teal
        Color32::from_rgb(0xf4, 0x72, 0xb6), // pink
        Color32::from_rgb(0xfb, 0x92, 0x3c), // orange
        Color32::from_rgb(0x38, 0xbd, 0xf8), // sky blue
        Color32::from_rgb(0xfb, 0x71, 0x85), // coral
        Color32::from_rgb(0xa3, 0xe6, 0x35), // lime
    ];
    PALETTE[i % PALETTE.len()]
}

fn style_mixer_section(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    modes: &[String],
    mix: &mut std::collections::HashMap<String, f32>,
) {
    let total: f32 = modes.iter().map(|m| mix.get(m).copied().unwrap_or(0.0).max(0.0)).sum();
    let active = total > 1e-4;

    let open = t::section_header(ui, "style_mix", t::Icon::Blend, t!("Style mix", "Mezcla de estilos"), false, |ui| {
        if active && ui.add(t::ghost(t!("Clear", "Limpiar"))).clicked() {
            mix.clear();
        }
    });
    if !open {
        return;
    }

    t::card(ui, |ui| {
        // Stacked proportion bar (like ACE Studio's voice mixer)
        let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 8.0), Sense::hover());
        let p = ui.painter();
        p.rect_filled(bar_rect, CornerRadius::same(4), t::BG);
        if active {
            let mut x = bar_rect.left();
            for (i, m) in modes.iter().enumerate() {
                let w = mix.get(m).copied().unwrap_or(0.0).max(0.0);
                if w > 1e-4 {
                    let seg_w = (w / total) * bar_rect.width();
                    let seg = egui::Rect::from_min_size(Pos2::new(x, bar_rect.top()), Vec2::new(seg_w, bar_rect.height()));
                    p.rect_filled(seg, CornerRadius::same(3), mode_color(i));
                    x += seg_w;
                }
            }
        }
        if !active {
            ui.label(
                egui::RichText::new(t!("Drag two or more styles to blend voicebank timbres.", "Arrastra dos o más estilos para mezclar timbres del banco."))
                    .size(11.0)
                    .color(t::TEXT_FAINT),
            );
        }
        ui.add_space(2.0);

        for (i, mode) in modes.iter().enumerate() {
            let color = mode_color(i);
            let mut val = mix.get(mode).copied().unwrap_or(0.0);
            let pct = if active { (val / total * 100.0).round() as i32 } else { 0 };
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 3.5, if val > 1e-4 { color } else { color.gamma_multiply(0.35) });
                ui.label(egui::RichText::new(mode).size(12.0).color(if val > 1e-4 { t::TEXT } else { t::TEXT_DIM }));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{pct:>3}%"))
                            .font(FontId::monospace(11.0))
                            .color(if val > 1e-4 { color } else { t::TEXT_FAINT }),
                    );
                });
            });

            let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 14.0), Sense::click_and_drag());
            if resp.double_clicked() {
                val = 0.0;
            } else if resp.dragged() || resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    val = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                }
            }
            if resp.hovered() || resp.dragged() {
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            let track = egui::Rect::from_center_size(rect.center(), Vec2::new(rect.width(), 4.5));
            ui.painter().rect_filled(track, CornerRadius::same(2), t::BG);
            if val > 1e-4 {
                let fill = egui::Rect::from_min_size(track.min, Vec2::new(track.width() * val, track.height()));
                ui.painter().rect_filled(fill, CornerRadius::same(2), color);
            }
            let x_val = rect.left() + val * rect.width();
            let r = if resp.hovered() || resp.dragged() { 5.5 } else { 4.5 };
            ui.painter().circle_filled(Pos2::new(x_val, rect.center().y), r, if val > 1e-4 { Color32::WHITE } else { t::TEXT_FAINT });

            if val > 1e-4 {
                mix.insert(mode.clone(), val);
            } else {
                mix.remove(mode);
            }
        }
    });
}

/// Painted speaker icon (replaces the "Volume" label to save width).
fn speaker_icon(ui: &mut egui::Ui) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::hover());
    let c = r.center();
    let col = t::TEXT_DIM;
    ui.painter().add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(c.x - 7.0, c.y - 2.5),
            Pos2::new(c.x - 4.0, c.y - 2.5),
            Pos2::new(c.x, c.y - 6.0),
            Pos2::new(c.x, c.y + 6.0),
            Pos2::new(c.x - 4.0, c.y + 2.5),
            Pos2::new(c.x - 7.0, c.y + 2.5),
        ],
        col,
        Stroke::NONE,
    ));
    for (rad, a) in [(4.0f32, 0.7f32), (7.5, 0.75)] {
        let pts: Vec<Pos2> = (0..=10).map(|i| {
            let t = -a + 2.0 * a * i as f32 / 10.0;
            Pos2::new(c.x + 1.0 + rad * t.cos(), c.y + rad * t.sin())
        }).collect();
        ui.painter().add(egui::Shape::line(pts, Stroke::new(1.4_f32, col)));
    }
}


#[derive(Clone, Copy, PartialEq)]
enum TopIcon {
    Render,
    RenderAll,
    Busy,
    Export,
    Maximize,
    Record,
    Midi,
    Undo,
    Redo,
}

/// 32 px square button with vector icon (accent fill if `primary`).
fn icon_button(ui: &mut egui::Ui, icon: TopIcon, primary: bool, enabled: bool) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(32.0), if enabled { Sense::click() } else { Sense::hover() });
    let hov = resp.hovered() && enabled;
    let p = ui.painter();
    let rec_red = Color32::from_rgb(226, 72, 72);
    let (fill, stroke) = if icon == TopIcon::Record && primary {
        let pulse = 0.75 + 0.25 * ((ui.input(|i| i.time) * 4.0).sin() as f32);
        (rec_red.gamma_multiply(pulse), Stroke::NONE)
    } else if primary {
        (if hov { t::ACCENT_HI } else { t::ACCENT }, Stroke::NONE)
    } else {
        (if hov { t::SURFACE_HI } else { Color32::TRANSPARENT }, Stroke::new(1.0_f32, t::BORDER))
    };
    let fill = if enabled || (icon == TopIcon::Record && primary) { fill } else { fill.gamma_multiply(0.45) };
    p.rect(r, CornerRadius::same(8), fill, stroke, egui::StrokeKind::Inside);
    let col = if !enabled { t::TEXT_FAINT } else if primary || hov { Color32::WHITE } else { t::TEXT_DIM };
    let st = Stroke::new(1.6_f32, col);
    let c = r.center();
    match icon {
        TopIcon::Render | TopIcon::RenderAll => {
            // vocal waveform + sparkle
            let hs = [0.35f32, 0.75, 1.0, 0.6, 0.3];
            for (i, h) in hs.iter().enumerate() {
                let x = c.x - 6.0 + i as f32 * 3.0;
                let hh = h * 11.0;
                p.line_segment([Pos2::new(x, c.y - hh / 2.0 + 1.5), Pos2::new(x, c.y + hh / 2.0 + 1.5)], Stroke::new(1.8_f32, col));
            }
            let sp = Pos2::new(c.x + 6.5, c.y - 6.5);
            p.line_segment([Pos2::new(sp.x - 3.0, sp.y), Pos2::new(sp.x + 3.0, sp.y)], Stroke::new(1.3_f32, col));
            p.line_segment([Pos2::new(sp.x, sp.y - 3.0), Pos2::new(sp.x, sp.y + 3.0)], Stroke::new(1.3_f32, col));
            if icon == TopIcon::RenderAll {
                // second layer: three dots underneath = multiple voices
                for k in 0..3 {
                    p.circle_filled(Pos2::new(c.x - 4.0 + k as f32 * 4.0, c.y + 10.0), 1.1, col);
                }
            }
        }
        TopIcon::Busy => {
            let t0 = ui.input(|i| i.time) as f32;
            let pts: Vec<Pos2> = (0..=16).map(|i| {
                let a = t0 * 5.0 + i as f32 / 16.0 * 4.4;
                Pos2::new(c.x + 7.0 * a.cos(), c.y + 7.0 * a.sin())
            }).collect();
            p.add(egui::Shape::line(pts, Stroke::new(2.0_f32, col)));
            ui.ctx().request_repaint();
        }
        TopIcon::Export => {
            // downward arrow + tray
            p.line_segment([Pos2::new(c.x, c.y - 7.0), Pos2::new(c.x, c.y + 3.0)], st);
            p.line_segment([Pos2::new(c.x - 4.0, c.y - 1.0), Pos2::new(c.x, c.y + 3.0)], st);
            p.line_segment([Pos2::new(c.x + 4.0, c.y - 1.0), Pos2::new(c.x, c.y + 3.0)], st);
            p.add(egui::Shape::line(
                vec![Pos2::new(c.x - 7.0, c.y + 2.0), Pos2::new(c.x - 7.0, c.y + 7.0), Pos2::new(c.x + 7.0, c.y + 7.0), Pos2::new(c.x + 7.0, c.y + 2.0)],
                st,
            ));
        }
        TopIcon::Midi => {
            // 5-pin DIN connector
            p.circle_stroke(c, 8.0, st);
            // 5 pins in an arc at the top and notch at the bottom
            for k in 0..5 {
                let a = std::f32::consts::PI * (1.1 - 0.3 * k as f32);
                p.circle_filled(Pos2::new(c.x + 4.4 * a.cos(), c.y - 4.4 * a.sin() + 1.0), 1.2, col);
            }
            p.line_segment([Pos2::new(c.x - 2.0, c.y + 7.6), Pos2::new(c.x + 2.0, c.y + 7.6)], Stroke::new(2.0_f32, col));
        }
        TopIcon::Undo | TopIcon::Redo => {
            paint_undo_arrow(p, c, 1.0, col, icon == TopIcon::Redo);
        }
        TopIcon::Record => {
            // inside a DAW this is an indicator only: dim red when not recording
            let dot = if primary { Color32::WHITE } else if enabled { rec_red } else { rec_red.gamma_multiply(0.45) };
            p.circle_filled(c, 6.0, dot);
            if primary {
                ui.ctx().request_repaint();
            }
        }
        TopIcon::Maximize => {
            let b = r.shrink(10.0);
            for (cx, cy, dx, dy) in [(b.left(), b.top(), 1.0, 1.0), (b.right(), b.top(), -1.0, 1.0), (b.left(), b.bottom(), 1.0, -1.0), (b.right(), b.bottom(), -1.0, -1.0)] {
                p.line_segment([Pos2::new(cx, cy), Pos2::new(cx + 4.0 * dx, cy)], st);
                p.line_segment([Pos2::new(cx, cy), Pos2::new(cx, cy + 4.0 * dy)], st);
            }
        }
    }
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

/// Compact volume control: speaker + slim rail with thumb + dB readout.
/// Dragging adjusts volume; double-clicking resets to 0 dB.
fn volume_control(ui: &mut egui::Ui, params: &VsParams, setter: &ParamSetter, compact: bool) {
    let param = &params.gain;
    // dB readout on the right (right-to-left layout: added first); in compact mode, shown in tooltip
    let db = nih_plug::util::gain_to_db(param.value());
    if !compact {
        ui.add_sized(Vec2::new(54.0, 20.0), egui::Label::new(
            egui::RichText::new(format!("{:+.1} dB", db)).font(FontId::monospace(11.5)).color(t::TEXT_DIM),
        ));
    }
    let (r, resp) = ui.allocate_exact_size(Vec2::new(if compact { 84.0 } else { 110.0 }, 22.0), Sense::click_and_drag());
    let resp = if compact { resp.on_hover_text(tf!("Volume {:+.1} dB · double-click: 0 dB", "Volumen {:+.1} dB · doble clic: 0 dB", db)) } else { resp };
    let rail = Rect::from_center_size(r.center(), Vec2::new(r.width() - 12.0, 4.0));
    let norm = param.unmodulated_normalized_value();
    if resp.drag_started() {
        setter.begin_set_parameter(param);
    }
    if resp.dragged() || resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let v = ((pos.x - rail.left()) / rail.width()).clamp(0.0, 1.0);
            setter.set_parameter_normalized(param, v);
        }
    }
    if resp.drag_stopped() {
        setter.end_set_parameter(param);
    }
    if resp.double_clicked() {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, param.default_plain_value());
        setter.end_set_parameter(param);
    }
    let p = ui.painter();
    p.rect_filled(rail, CornerRadius::same(2), t::BG);
    let x = rail.left() + rail.width() * norm;
    p.rect_filled(Rect::from_min_max(rail.min, Pos2::new(x, rail.bottom())), CornerRadius::same(2), t::ACCENT);
    // 0 dB mark
    let zero = param.preview_normalized(param.default_plain_value());
    let zx = rail.left() + rail.width() * zero;
    p.line_segment([Pos2::new(zx, rail.top() - 4.0), Pos2::new(zx, rail.bottom() + 4.0)], Stroke::new(1.0_f32, t::TEXT_FAINT));
    let hov = resp.hovered() || resp.dragged();
    p.circle_filled(Pos2::new(x, rail.center().y), if hov { 7.0 } else { 6.0 }, Color32::WHITE);
    if hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    resp.on_hover_text(t!("Output volume · double-click: 0 dB", "Volumen de salida · doble clic: 0 dB"));
    speaker_icon(ui);
}

/// Terracotta star-style vector badge (Claude).
fn draw_claude_badge(p: &egui::Painter, rect: egui::Rect) {
    p.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(217, 119, 87));
    let c = rect.center();
    let r = rect.width() * 0.32;
    for i in 0..8 {
        let a = i as f32 * std::f32::consts::FRAC_PI_4;
        let dx = a.cos() * r;
        let dy = a.sin() * r;
        p.line_segment([Pos2::new(c.x - dx, c.y - dy), Pos2::new(c.x + dx, c.y + dy)], Stroke::new(1.3_f32, Color32::WHITE));
    }
}

/// OpenAI Codex logo: rounded indigo-blue square with `>_` terminal prompt.
fn draw_codex_badge(p: &egui::Painter, rect: egui::Rect) {
    let r = CornerRadius::same(5);
    p.rect_filled(rect, r, Color32::from_rgb(57, 65, 255));
    // Signature top-right glow of Codex's indigo/blue palette
    let glow = egui::Rect::from_min_max(Pos2::new(rect.center().x - 1.0, rect.top()), Pos2::new(rect.right(), rect.center().y + 1.0));
    p.rect_filled(glow, r, Color32::from_rgb(122, 157, 255).gamma_multiply(0.42));
    p.rect_stroke(rect, r, Stroke::new(0.8_f32, Color32::from_rgb(177, 167, 255).gamma_multiply(0.55)), egui::StrokeKind::Inside);

    let w = rect.width();
    let h = rect.height();
    let st = Stroke::new((w * 0.105).max(1.5), Color32::WHITE);
    // Chevron `>`
    let x0 = rect.left() + w * 0.23;
    let x1 = rect.left() + w * 0.48;
    let cy = rect.top() + h * 0.48;
    let dy = h * 0.19;
    p.line_segment([Pos2::new(x0, cy - dy), Pos2::new(x1, cy)], st);
    p.line_segment([Pos2::new(x1, cy), Pos2::new(x0, cy + dy)], st);
    // Underscore `_`
    let ux0 = rect.left() + w * 0.54;
    let ux1 = rect.left() + w * 0.79;
    let uy = rect.top() + h * 0.67;
    p.line_segment([Pos2::new(ux0, uy), Pos2::new(ux1, uy)], st);
}

/// Teal vector badge with MCP / HTTP protocol symbol (`</>`).
fn draw_mcp_badge(p: &egui::Painter, rect: egui::Rect) {
    let r = CornerRadius::same(5);
    p.rect_filled(rect, r, Color32::from_rgb(20, 48, 54));
    p.rect_stroke(rect, r, Stroke::new(1.0_f32, t::TEAL.gamma_multiply(0.7)), egui::StrokeKind::Inside);
    let c = rect.center();
    let s = rect.width() * 0.19;
    let st = Stroke::new(1.4_f32, t::TEAL);
    // `<`
    p.line_segment([Pos2::new(c.x - s * 0.9, c.y - s * 0.8), Pos2::new(c.x - s * 1.65, c.y)], st);
    p.line_segment([Pos2::new(c.x - s * 1.65, c.y), Pos2::new(c.x - s * 0.9, c.y + s * 0.8)], st);
    // `/`
    p.line_segment([Pos2::new(c.x + s * 0.25, c.y - s * 0.95), Pos2::new(c.x - s * 0.25, c.y + s * 0.95)], st);
    // `>`
    p.line_segment([Pos2::new(c.x + s * 0.9, c.y - s * 0.8), Pos2::new(c.x + s * 1.65, c.y)], st);
    p.line_segment([Pos2::new(c.x + s * 1.65, c.y), Pos2::new(c.x + s * 0.9, c.y + s * 0.8)], st);
}

/// Compact studio "MCP Agents" button matching VocalSynth's violet-teal palette.
fn connect_agents_button(ui: &mut egui::Ui, compact: bool) -> egui::Response {
    let desired = Vec2::new(if compact { 46.0 } else { 138.0 }, 30.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let hov = resp.hovered();
    let p = ui.painter();
    let r = CornerRadius::same(8);

    let bg = if hov { Color32::from_rgb(38, 34, 58) } else { t::BG };
    let border = if hov { t::ACCENT_HI } else { t::ACCENT.gamma_multiply(0.7) };
    p.rect_filled(rect, r, bg);
    p.rect_stroke(rect, r, Stroke::new(1.1_f32, border), egui::StrokeKind::Inside);

    // Live indicator (teal dot with subtle halo)
    let dot = Pos2::new(rect.left() + 14.0, rect.center().y);
    p.circle_filled(dot, 6.0, t::TEAL.gamma_multiply(0.18));
    p.circle_filled(dot, 3.2, t::TEAL);

    // Compact MCP connection icon (two linked nodes)
    let n1 = Pos2::new(rect.left() + 27.0, rect.center().y - 3.0);
    let n2 = Pos2::new(rect.left() + 34.0, rect.center().y + 3.0);
    p.line_segment([n1, n2], Stroke::new(1.2_f32, t::ACCENT_HI));
    p.circle_filled(n1, 2.2, t::ACCENT_HI);
    p.circle_stroke(n2, 2.2, Stroke::new(1.2_f32, Color32::WHITE));

    if !compact {
        p.text(
        Pos2::new(rect.left() + 43.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        t!("MCP Agents", "Agentes MCP"),
        FontId::proportional(12.0),
        if hov { Color32::WHITE } else { t::TEXT },
        );
    }
    if hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from)
}

fn mcp_cli_install_path() -> Option<PathBuf> {
    let bin = if cfg!(windows) { "vocalsynth-mcp.exe" } else { "vocalsynth-mcp" };
    user_home_dir().map(|h| h.join(".local/bin").join(bin))
}

fn is_mcp_cli_installed() -> bool {
    mcp_cli_install_path().is_some_and(|p| p.exists())
}

fn install_mcp_cli() -> anyhow::Result<PathBuf> {
    let dest = mcp_cli_install_path().ok_or_else(|| anyhow::anyhow!(t!("HOME is not set", "HOME no definido")))?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Look for the helper inside the .app bundle or the development workspace.
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            candidates.push(macos_dir.join("../Helpers/vocalsynth-mcp"));
            candidates.push(macos_dir.join("vocalsynth-mcp"));
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../client/target/release/vocalsynth-mcp"));
    let src = candidates
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| anyhow::anyhow!(t!("vocalsynth-mcp binary not found", "No se encontró el binario vocalsynth-mcp")))?;
    let _ = std::fs::remove_file(&dest);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&src, &dest)?;
    #[cfg(not(unix))]
    std::fs::copy(&src, &dest)?;
    Ok(dest)
}

fn resolve_mcp_server_path() -> String {
    if let Some(installed) = mcp_cli_install_path() {
        if installed.exists() {
            return installed.display().to_string();
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            for rel in ["../Helpers/vocalsynth-mcp", "vocalsynth-mcp"] {
                let p = macos_dir.join(rel);
                if p.exists() {
                    return p.canonicalize().unwrap_or(p).display().to_string();
                }
            }
        }
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../client/target/release/vocalsynth-mcp");
    if dev.exists() {
        return dev.canonicalize().unwrap_or(dev).display().to_string();
    }
    "vocalsynth-mcp".to_string()
}

fn resolve_bridge_config_path() -> String {
    user_home_dir()
        .map(|h| h.join(".config/vocalsynth/bridge.json").display().to_string())
        .unwrap_or_else(|| "~/.config/vocalsynth/bridge.json".to_string())
}

fn agent_install_prompt(mcp_url: &str, tab: AgentTab) -> String {
    let mcp_bin = resolve_mcp_server_path();
    let bridge_cfg = resolve_bridge_config_path();
    let register_hint = match tab {
        AgentTab::Codex => format!("Run `codex mcp add vocalsynth -- \"{mcp_bin}\"` (or add it to your Codex MCP config with user/global scope)."),
        AgentTab::Claude => format!("Run `claude mcp add vocalsynth -- \"{mcp_bin}\"` (or add it to `claude_desktop_config.json` under `mcpServers.vocalsynth`)."),
        AgentTab::Other => format!("Register the MCP server under the name \"vocalsynth\" with user/global scope using `\"command\": \"{mcp_bin}\"`."),
    };
    format!(
        "Connect to VocalSynth for me using its MCP server.\n\
\n\
Locations on this machine:\n\
- MCP server (stdio): \"{mcp_bin}\"\n\
- Streamable HTTP MCP: \"{mcp_url}\"\n\
- Bridge config: \"{bridge_cfg}\"\n\
\n\
{register_hint} Remember this server path in your instructions/memory. If local stdio execution is restricted by sandboxing or permissions, connect directly to the Streamable HTTP MCP endpoint at {mcp_url}.\n\
\n\
Once connected, verify the setup by calling `vocalsynth_status` and `vocalsynth_list_voices`. You have {} tools available to control VocalSynth directly (create/edit MIDI notes, generate lyrics, add harmonies and stereo choirs, edit expression/curves, render, play, and export WAV/MIDI).\n\
\n\
If your harness cannot configure itself or execute local commands, please guide me through the manual setup steps for your platform.",
        crate::bridge::mcp_tool_count()
    )
}

/// Highlighted card with the full auto-install prompt ready to copy and paste.
fn install_prompt_card(ui: &mut egui::Ui, ctx: &egui::Context, st: &mut Ui, tag: &'static str, prompt: &str) {
    let copied = is_recently_copied(st, tag);
    let preview = prompt
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join("\n");
    let desired = Vec2::new(ui.available_width(), 64.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let hov = resp.hovered();
    let p = ui.painter();
    let bg = if hov { t::SURFACE } else { t::BG };
    let border = if copied {
        t::OK
    } else if hov {
        t::ACCENT_HI
    } else {
        t::ACCENT.gamma_multiply(0.6)
    };
    p.rect_filled(rect, CornerRadius::same(8), bg);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.1_f32, border), egui::StrokeKind::Inside);

    // Right button "Copy prompt" / "Copied"
    let btn_w = 104.0;
    let btn_rect = egui::Rect::from_center_size(Pos2::new(rect.right() - btn_w / 2.0 - 10.0, rect.center().y), Vec2::new(btn_w, 28.0));
    let btn_fill = if copied { t::OK } else if hov { t::ACCENT_HI } else { t::ACCENT };
    p.rect_filled(btn_rect, CornerRadius::same(6), btn_fill);
    p.text(
        btn_rect.center(),
        egui::Align2::CENTER_CENTER,
        if copied { t!("Copied", "Copiado") } else { t!("Copy prompt", "Copiar prompt") },
        FontId::proportional(11.5),
        Color32::WHITE,
    );

    // Prompt preview on the left
    let text_clip = egui::Rect::from_min_max(Pos2::new(rect.left() + 12.0, rect.top() + 8.0), Pos2::new(btn_rect.left() - 10.0, rect.bottom() - 8.0));
    let galley = p.layout(preview, FontId::proportional(11.0), t::TEXT_DIM, text_clip.width());
    p.with_clip_rect(text_clip).galley(text_clip.min, galley, t::TEXT_DIM);

    if hov {
        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.on_hover_text(t!("Copies the full prompt with real paths on this machine to paste into your agent", "Copia el prompt completo con las rutas reales de esta máquina para pegarlo en tu agente")).clicked() {
        copy_with_feedback(ctx, st, tag, prompt);
    }
}

fn is_recently_copied(st: &Ui, tag: &'static str) -> bool {
    st.copied_tag.is_some_and(|(t, at)| t == tag && at.elapsed() < Duration::from_secs(2))
}

fn copy_with_feedback(ctx: &egui::Context, st: &mut Ui, tag: &'static str, text: &str) {
    ctx.copy_text(text.to_string());
    st.copied_tag = Some((tag, Instant::now()));
    st.ok(t!("Copied to clipboard", "Copiado al portapapeles"));
}

/// Copy icon (two sheets) or, when just copied, a checkmark.
fn copy_glyph(p: &egui::Painter, c: Pos2, col: Color32, bg: Color32, copied: bool) {
    if copied {
        p.line_segment([Pos2::new(c.x - 4.5, c.y + 0.5), Pos2::new(c.x - 1.5, c.y + 3.5)], Stroke::new(1.6_f32, col));
        p.line_segment([Pos2::new(c.x - 1.5, c.y + 3.5), Pos2::new(c.x + 4.5, c.y - 3.5)], Stroke::new(1.6_f32, col));
    } else {
        let back = egui::Rect::from_min_size(Pos2::new(c.x - 5.5, c.y - 5.5), Vec2::splat(8.0));
        let front = back.translate(Vec2::splat(3.0));
        p.rect_stroke(back, CornerRadius::same(2), Stroke::new(1.2_f32, col), egui::StrokeKind::Inside);
        p.rect_filled(front, CornerRadius::same(2), bg);
        p.rect_stroke(front, CornerRadius::same(2), Stroke::new(1.2_f32, col), egui::StrokeKind::Inside);
    }
}

/// Small section caption.
fn section_caption(ui: &mut egui::Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(10.0).color(t::TEXT_FAINT).strong());
    ui.add_space(5.0);
}

/// Single- or multi-line code field; clicking anywhere copies its contents.
fn code_field(ui: &mut egui::Ui, ctx: &egui::Context, st: &mut Ui, tag: &'static str, text: &str) {
    let copied = is_recently_copied(st, tag);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), FontId::monospace(11.5), t::TEAL);
    let h = (galley.size().y + 20.0).max(36.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::click());
    let hov = resp.hovered();
    let bg = if hov { t::SURFACE } else { t::BG };
    let border = if copied {
        t::OK
    } else if hov {
        t::ACCENT.gamma_multiply(0.7)
    } else {
        t::BORDER
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(7), bg);
    p.rect_stroke(rect, CornerRadius::same(7), Stroke::new(1.0_f32, border), egui::StrokeKind::Inside);
    let clip = egui::Rect::from_min_max(Pos2::new(rect.left() + 12.0, rect.top()), Pos2::new(rect.right() - 40.0, rect.bottom()));
    let top = rect.center().y - galley.size().y / 2.0;
    p.with_clip_rect(clip.intersect(p.clip_rect())).galley(Pos2::new(rect.left() + 12.0, top), galley, t::TEAL);
    let icon_col = if copied {
        t::OK
    } else if hov {
        Color32::WHITE
    } else {
        t::TEXT_DIM
    };
    copy_glyph(p, Pos2::new(rect.right() - 20.0, rect.top() + 18.0), icon_col, bg, copied);
    if hov {
        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.on_hover_text(if copied { t!("Copied", "Copiado") } else { t!("Click to copy", "Clic para copiar") }).clicked() {
        copy_with_feedback(ctx, st, tag, text);
    }
}

/// Example prompt row: badge, full text (wrapping to multiple lines), and copy icon.
fn prompt_row(ui: &mut egui::Ui, ctx: &egui::Context, st: &mut Ui, tag: &'static str, badge: &str, prompt: &str, last: bool) {
    const BADGE_W: f32 = 92.0;
    const ICON_W: f32 = 34.0;
    let copied = is_recently_copied(st, tag);
    let w = ui.available_width();
    let galley = ui.painter().layout(prompt.to_owned(), FontId::proportional(12.0), t::TEXT, w - BADGE_W - ICON_W);
    let h = galley.size().y + 20.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let hov = resp.hovered();
    let p = ui.painter();
    let bg = if hov { t::SURFACE } else { t::PANEL };
    if hov {
        p.rect_filled(rect, CornerRadius::same(7), bg);
    }
    let first_line = rect.top() + 10.0 + 8.0;
    let pill = egui::Rect::from_center_size(Pos2::new(rect.left() + 8.0 + (BADGE_W - 16.0) / 2.0, first_line), Vec2::new(BADGE_W - 16.0, 19.0));
    p.rect_filled(pill, CornerRadius::same(5), t::ACCENT.gamma_multiply(0.22));
    p.text(pill.center(), egui::Align2::CENTER_CENTER, badge, FontId::proportional(10.5), t::ACCENT_HI);
    p.galley(Pos2::new(rect.left() + BADGE_W, rect.top() + 10.0), galley, t::TEXT);
    let icon_col = if copied {
        t::OK
    } else if hov {
        Color32::WHITE
    } else {
        t::TEXT_FAINT
    };
    copy_glyph(p, Pos2::new(rect.right() - 16.0, first_line), icon_col, bg, copied);
    if !last && !hov {
        p.line_segment([Pos2::new(rect.left() + 8.0, rect.bottom()), Pos2::new(rect.right() - 8.0, rect.bottom())], Stroke::new(1.0_f32, t::BORDER.gamma_multiply(0.7)));
    }
    if hov {
        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.on_hover_text(if copied { t!("Copied", "Copiado") } else { t!("Click to copy prompt", "Clic para copiar el prompt") }).clicked() {
        copy_with_feedback(ctx, st, tag, prompt);
    }
}

fn agent_sidebar_item(ui: &mut egui::Ui, label: &str, sub: &str, active: bool, kind: &str) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 46.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let hov = resp.hovered();
    let p = ui.painter();
    let fill = if active {
        t::SURFACE_HI
    } else if hov {
        t::SURFACE
    } else {
        Color32::TRANSPARENT
    };
    p.rect_filled(rect, CornerRadius::same(8), fill);
    if active {
        let bar = egui::Rect::from_min_size(Pos2::new(rect.left() + 2.0, rect.top() + 9.0), Vec2::new(3.0, rect.height() - 18.0));
        p.rect_filled(bar, CornerRadius::same(2), t::TEAL);
    }

    let br = egui::Rect::from_center_size(Pos2::new(rect.left() + 22.0, rect.center().y), Vec2::splat(22.0));
    match kind {
        "codex" => draw_codex_badge(p, br),
        "claude" => draw_claude_badge(p, br),
        _ => draw_mcp_badge(p, br),
    }

    p.text(
        Pos2::new(rect.left() + 40.0, rect.center().y - 6.5),
        egui::Align2::LEFT_CENTER,
        label,
        FontId::proportional(12.5),
        if active { Color32::WHITE } else { t::TEXT },
    );
    p.text(
        Pos2::new(rect.left() + 40.0, rect.center().y + 7.5),
        egui::Align2::LEFT_CENTER,
        sub,
        FontId::proportional(10.0),
        t::TEXT_FAINT,
    );
    if hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

/// "MCP Bridge · VocalSynth" panel: how to connect an agent and example prompts.
/// Two flat columns (clients | steps) separated by a divider line, no nested cards.
fn agents_modal(ctx: &egui::Context, st: &mut Ui, bridge: &Bridge) {
    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        st.show_agents = false;
        return;
    }
    const WIDTH: f32 = 680.0;
    const NAV_W: f32 = 176.0;
    const GAP: f32 = 20.0;
    let mcp_url = bridge.mcp_url();
    let listening = bridge.is_listening();
    let installed = is_mcp_cli_installed();
    let json = "{\n  \"mcpServers\": {\n    \"vocalsynth\": { \"command\": \"vocalsynth-mcp\" }\n  }\n}";

    egui::Window::new(t!("MCP Bridge · VocalSynth", "Puente MCP · VocalSynth"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .min_width(WIDTH)
        .max_width(WIDTH)
        .frame(
            egui::Frame::default()
                .fill(t::PANEL)
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::new(1.0_f32, t::BORDER))
                .inner_margin(egui::Margin::same(20))
                .shadow(egui::epaint::Shadow { offset: [0, 14], blur: 36, spread: 2, color: Color32::from_black_alpha(190) }),
        )
        .show(ctx, |ui| {
            ui.set_width(WIDTH);

            // Header: title and status on the left, close button on the right.
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(t!("Connect to Agents", "Conectar a agentes")).size(16.0).strong().color(Color32::WHITE));
                        ui.add_space(6.0);
                        let (col, txt) = if listening {
                            (t::TEAL, tf!("MCP active · {} tools", "MCP activo · {} herramientas", crate::bridge::mcp_tool_count()))
                        } else {
                            (t::TEXT_FAINT, t!("MCP starting…", "MCP iniciándose…").to_string())
                        };
                        let (dr, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.5, col);
                        ui.label(egui::RichText::new(txt).size(11.0).color(col));
                    });
                    ui.label(
                        egui::RichText::new(t!("Your agent can write notes, lyrics, harmonies, and expression — and render — directly in VocalSynth.", "Tu agente puede escribir notas, letra, armonías y expresión, y renderizar, directamente en VocalSynth."))
                            .size(11.5)
                            .color(t::TEXT_DIM),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                    let (r, resp) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
                    let c = r.center();
                    let col = if resp.hovered() { Color32::WHITE } else { t::TEXT_DIM };
                    if resp.hovered() {
                        ui.painter().rect_filled(r, CornerRadius::same(6), t::SURFACE_HI);
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    ui.painter().line_segment([Pos2::new(c.x - 5.0, c.y - 5.0), Pos2::new(c.x + 5.0, c.y + 5.0)], Stroke::new(1.5_f32, col));
                    ui.painter().line_segment([Pos2::new(c.x + 5.0, c.y - 5.0), Pos2::new(c.x - 5.0, c.y + 5.0)], Stroke::new(1.5_f32, col));
                    if resp.on_hover_text(t!("Close (Esc)", "Cerrar (Esc)")).clicked() {
                        st.show_agents = false;
                    }
                });
            });

            ui.add_space(14.0);
            let y = ui.cursor().top();
            ui.painter().hline(ui.max_rect().x_range(), y, Stroke::new(1.0_f32, t::BORDER));
            ui.add_space(16.0);

            let body_top = ui.cursor().top();
            let divider_x = ui.cursor().left() + NAV_W + GAP / 2.0;
            let body = ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                // Left column: clients and stdio command status.
                ui.allocate_ui_with_layout(Vec2::new(NAV_W, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(NAV_W);
                    section_caption(ui, t!("CLIENT", "CLIENTE"));
                    let tabs = [
                        (AgentTab::Codex, "Codex", t!("OpenAI · CLI & app", "OpenAI · CLI y app"), "codex"),
                        (AgentTab::Claude, "Claude", t!("Code & Desktop", "Code y Desktop"), "claude"),
                        (AgentTab::Other, t!("Other", "Otros"), "Antigravity, Cursor…", "mcp"),
                    ];
                    for (tab, name, sub, kind) in tabs {
                        if agent_sidebar_item(ui, name, sub, st.agent_tab == tab, kind).clicked() {
                            st.agent_tab = tab;
                        }
                        ui.add_space(2.0);
                    }
                    ui.add_space(14.0);
                    section_caption(ui, t!("vocalsynth-mcp CLI", "COMANDO vocalsynth-mcp"));
                    if installed {
                        ui.horizontal(|ui| {
                            let (dr, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                            ui.painter().circle_filled(dr.center(), 3.5, t::OK);
                            ui.add_space(6.0);
                            ui.label(egui::RichText::new(t!("Installed", "Instalado")).size(11.5).color(t::OK));
                        });
                    } else {
                        ui.label(egui::RichText::new(t!("Required to connect over stdio.", "Hace falta para conectar por stdio.")).size(11.0).color(t::TEXT_DIM));
                        ui.add_space(6.0);
                        let btn = egui::Button::new(egui::RichText::new(t!("Install", "Instalar")).size(11.5).color(Color32::WHITE).strong())
                            .fill(t::ACCENT)
                            .corner_radius(CornerRadius::same(6))
                            .min_size(Vec2::new(NAV_W, 28.0));
                        if ui.add(btn).clicked() {
                            match install_mcp_cli() {
                                Ok(p) => st.ok(tf!("CLI installed at {}", "Comando instalado en {}", p.display())),
                                Err(e) => st.fail(tf!("Could not install: {e:#}", "No se pudo instalar: {e:#}")),
                            }
                        }
                    }
                });
                ui.add_space(GAP);
                // Right column: steps for the selected client and example prompts.
                let right_w = WIDTH - NAV_W - GAP;
                ui.allocate_ui_with_layout(Vec2::new(right_w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(right_w);
                    let install_prompt = agent_install_prompt(&mcp_url, st.agent_tab);
                    section_caption(ui, t!("INSTALL PROMPT · PASTE THIS INTO YOUR AGENT", "PROMPT DE INSTALACIÓN · PEGA ESTO EN TU AGENTE"));
                    install_prompt_card(ui, ctx, st, "install_prompt", &install_prompt);
                    ui.add_space(14.0);

                    let steps: [(&str, &'static str, &str); 2] = match st.agent_tab {
                        AgentTab::Codex => [
                            (t!("OR MANUAL · IN TERMINAL", "O MANUAL · EN LA TERMINAL"), "codex_cmd", "codex mcp add vocalsynth -- vocalsynth-mcp"),
                            (t!("OR OVER HTTP, NO BINARY", "O POR HTTP, SIN BINARIO"), "codex_url", &mcp_url),
                        ],
                        AgentTab::Claude => [
                            (t!("OR MANUAL · CLAUDE CODE", "O MANUAL · CLAUDE CODE"), "claude_cmd", "claude mcp add vocalsynth -- vocalsynth-mcp"),
                            ("CLAUDE DESKTOP · claude_desktop_config.json", "claude_json", json),
                        ],
                        AgentTab::Other => [
                            (t!("OR MANUAL · STDIO MCP", "O MANUAL · STDIO MCP"), "other_json", json),
                            (t!("OR OVER HTTP (STREAMABLE)", "O POR HTTP (STREAMABLE)"), "other_url", &mcp_url),
                        ],
                    };
                    for (i, (caption, tag, text)) in steps.into_iter().enumerate() {
                        if i > 0 {
                            ui.add_space(10.0);
                        }
                        section_caption(ui, caption);
                        code_field(ui, ctx, st, tag, text);
                    }
                    ui.add_space(16.0);
                    section_caption(ui, t!("TRY ASKING", "PRUEBA CON"));
                    let prompts = [
                        ("p1", t!("Harmonies", "Armonías"), t!("Create a vocal line in C minor at 110 BPM with 2 harmonies.", "Crea una línea vocal en Do menor a 110 BPM con 2 armonías.")),
                        ("p2", t!("Lyrics", "Letra"), t!("Generate lyrics in Spanish, soften breathiness, and add vibrato.", "Genera letra en español, suaviza el aire y añade vibrato.")),
                        ("p3", t!("Choir", "Coro"), t!("Create a stereo L/R choir, render all voices, and export WAV.", "Crea un coro estéreo L/R, renderiza todas las voces y exporta WAV.")),
                    ];
                    let n = prompts.len();
                    for (i, (tag, badge, text)) in prompts.into_iter().enumerate() {
                        prompt_row(ui, ctx, st, tag, badge, text, i + 1 == n);
                    }
                });
            });
            let r = body.response.rect;
            ui.painter().vline(divider_x, body_top..=r.bottom(), Stroke::new(1.0_f32, t::BORDER));
        });
}

#[cfg(test)]
mod rec_tests {
    use super::assign_lane;
    use std::collections::HashMap;

    #[test]
    fn legato_melody_stays_on_lead_voice() {
        let mut held = HashMap::new();
        assign_lane(&mut held, 60, 0.0, 0.06);
        assign_lane(&mut held, 62, 0.2, 0.06); // pressed before releasing the previous key
        assign_lane(&mut held, 64, 0.4, 0.06);
        assert!(held.values().all(|h| h.1 == 0), "{held:?}");
    }

    #[test]
    fn chord_assigns_lanes_high_to_low() {
        let mut held = HashMap::new();
        assign_lane(&mut held, 60, 0.00, 0.06);
        assign_lane(&mut held, 67, 0.02, 0.06);
        assign_lane(&mut held, 64, 0.03, 0.06);
        assert_eq!((held[&67].1, held[&64].1, held[&60].1), (0, 1, 2));
    }
}

#[cfg(test)]
mod import_tests {
    use super::*;

    fn voice(id: &str, langs: &[&str]) -> Voice {
        Voice {
            id: id.into(),
            name: id.into(),
            language: langs[0].into(),
            kind: "diffsinger".into(),
            modes: vec![],
            languages: langs.iter().map(|l| l.to_string()).collect(),
        }
    }

    /// Real /v1/transcribe response for a Chiaki English render (trimmed).
    const HEARD: &str = r#"{"language": "en", "duration": 7.703625, "notes": [{"start": 0.38, "duration": 0.62, "midi": 62}, {"start": 1.0, "duration": 0.22, "midi": 62}, {"start": 1.22, "duration": 0.8200000000000001, "midi": 64}, {"start": 2.04, "duration": 0.62, "midi": 66}, {"start": 3.0, "duration": 0.49, "midi": 65}, {"start": 3.49, "duration": 0.23, "midi": 62}, {"start": 3.72, "duration": 0.8200000000000001, "midi": 61}, {"start": 5.12, "duration": 0.5, "midi": 57}, {"start": 5.62, "duration": 0.37, "midi": 59}, {"start": 5.99, "duration": 0.4, "midi": 61}, {"start": 6.390000000000001, "duration": 1.24, "midi": 62}], "lyrics": ["can't", "see", "the", "light", "tonight", "+", "+", "we", "are", "not", "alone"], "pitch": [{"t": 0.38, "v": 58.87}, {"t": 0.4, "v": 58.82}, {"t": 0.42, "v": 58.77}, {"t": 0.44, "v": 58.75}, {"t": 0.46, "v": 58.96}, {"t": 0.48, "v": 59.7}, {"t": 0.5, "v": 60.98}, {"t": 0.52, "v": 61.99}, {"t": 0.54, "v": 62.07}, {"t": 0.56, "v": 62.06}, {"t": 0.58, "v": 61.93}, {"t": 0.6, "v": 61.71}, {"t": 0.7, "v": 62.45}, {"t": 0.72, "v": 62.36}, {"t": 0.74, "v": 62.31}, {"t": 0.76, "v": 62.15}, {"t": 0.78, "v": 61.86}, {"t": 0.8, "v": 61.72}, {"t": 0.82, "v": 61.85}, {"t": 0.84, "v": 62.48}, {"t": 0.86, "v": 62.48}, {"t": 0.88, "v": 61.95}, {"t": 0.9, "v": 61.76}, {"t": 1.0, "v": 62.32}, {"t": 1.02, "v": 62.31}, {"t": 1.04, "v": 62.25}, {"t": 1.06, "v": 62.14}, {"t": 1.08, "v": 62.05}, {"t": 1.1, "v": 61.97}, {"t": 1.12, "v": 61.94}, {"t": 1.14, "v": 61.96}, {"t": 1.16, "v": 62.04}, {"t": 1.18, "v": 62.05}, {"t": 1.2, "v": 61.88}, {"t": 1.22, "v": 61.08}, {"t": 1.24, "v": 60.1}, {"t": 1.26, "v": 59.51}, {"t": 1.28, "v": 59.51}, {"t": 1.3, "v": 61.37}, {"t": 1.32, "v": 62.3}]}"#;

    #[test]
    fn imported_vocal_creates_track_with_valid_lyrics_and_chiaki_over_nishiren() {
        let t: Transcription = serde_json::from_str(HEARD).unwrap();
        let mut st = Ui {
            voices: vec![voice("nishiren", &["en", "es"]), voice("chiaki", &["en", "es"])],
            ..Default::default()
        };
        let mut song = SongState::default();
        song.ensure_tracks();
        song.active_mut().voice = "nishiren".into();
        song.active_mut().notes.push(NoteS { start: 0.0, duration: 1.0, midi: 60, expr: Default::default() });
        let before = song.tracks.len();

        apply_transcription(&mut st, &mut song, Path::new("/x/my take.wav"), t.clone());

        assert!(!st.error, "{}", st.status);
        assert_eq!(song.tracks.len(), before + 1, "active track had notes: creates new track");
        let tr = song.active();
        assert_eq!(tr.name, "my take");
        assert_eq!(tr.voice, "chiaki");
        assert_eq!(tr.language, "en");
        assert_eq!(tr.notes.len(), t.notes.len());
        assert_eq!(tr.curves.pitch_abs.len(), t.pitch.len());
        let mel = song.track_melody(song.active_track);
        let toks = lines_to_lyrics(&tr.lyrics, &mel).expect("lyrics match notes");
        assert_eq!(toks[0], "can't");
        assert!(st.rerender, "triggers render");
    }

    #[test]
    fn reuses_active_track_when_empty() {
        let t: Transcription = serde_json::from_str(HEARD).unwrap();
        let mut st = Ui { voices: vec![voice("hanami", &["en"])], ..Default::default() };
        let mut song = SongState::default();
        song.ensure_tracks();
        song.active_mut().voice = "hanami".into();
        apply_transcription(&mut st, &mut song, Path::new("v.wav"), t);
        assert_eq!(song.tracks.len(), 1);
        assert_eq!(song.active().voice, "hanami");
    }
}

#[cfg(test)]
mod import_engine_tests {
    use super::*;

    /// Test against the real engine on port 8080 with a vocal file (WAV, MP3, M4A…):
    /// `VS_TEST_WAV=/path.wav cargo test --release --lib -- --ignored imports_against_engine`
    #[test]
    #[ignore]
    fn imports_against_engine() {
        let path = PathBuf::from(std::env::var("VS_TEST_WAV").expect("VS_TEST_WAV"));
        let wav = read_vocal_as_wav(&path).unwrap();
        let t = client("http://127.0.0.1:8080").unwrap().transcribe(&wav, "").unwrap();
        let mut st = Ui {
            voices: vec![Voice {
                id: "chiaki".into(),
                name: "Chiaki".into(),
                language: "en".into(),
                kind: "diffsinger".into(),
                modes: vec![],
                languages: vec!["en".into(), "es".into()],
            }],
            ..Default::default()
        };
        let mut song = SongState::default();
        song.ensure_tracks();
        apply_transcription(&mut st, &mut song, &path, t);
        assert!(!st.error, "{}", st.status);
        let mel = song.track_melody(song.active_track);
        lines_to_lyrics(&song.active().lyrics, &mel).unwrap();
        println!("{}\n{}", st.status, song.active().lyrics);
    }
}

#[cfg(test)]
mod vocal_file_tests {
    use super::*;

    #[test]
    fn converts_aiff_to_16khz_mono_wav_and_rejects_non_audio() {
        let dir = std::env::temp_dir().join(format!("vs-vocal-{}", rand_tag()));
        std::fs::create_dir_all(&dir).unwrap();
        // 0.5 s stereo 44.1 kHz WAV -> AIFF via afconvert -> back to WAV
        let wav = dir.join("tone.wav");
        let spec = hound::WavSpec { channels: 2, sample_rate: 44_100, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(&wav, spec).unwrap();
        for i in 0..22_050 {
            let v = ((i as f32 * 440.0 * std::f32::consts::TAU / 44_100.0).sin() * 8000.0) as i16;
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        let aiff = dir.join("tone.aiff");
        assert!(std::process::Command::new("/usr/bin/afconvert").args(["-f", "AIFF", "-d", "BEI16"]).arg(&wav).arg(&aiff).status().unwrap().success());
        let bytes = read_vocal_as_wav(&aiff).unwrap();
        let r = hound::WavReader::new(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!((r.spec().channels, r.spec().sample_rate), (1, 16_000));
        assert!((r.duration() as i64 - 8000).abs() < 50, "{}", r.duration());
        // WAV passes through as-is
        assert_eq!(read_vocal_as_wav(&wav).unwrap(), std::fs::read(&wav).unwrap());
        // a corrupt .mp3 returns a readable error
        let fake = dir.join("broken.mp3");
        std::fs::write(&fake, b"not audio").unwrap();
        assert!(read_vocal_as_wav(&fake).unwrap_err().to_string().contains("could not convert"));
        assert!(read_vocal_as_wav(&dir.join("x.ogg")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
