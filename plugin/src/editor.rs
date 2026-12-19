//! La interfaz: barra de transporte arriba, panel lateral (cantante, MIDI,
//! letra con IA), piano roll como vista principal y barra de estado.
//! Las llamadas al motor van en hilos aparte y dejan su resultado en un buzón
//! que la interfaz recoge en el siguiente frame.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nih_plug::prelude::*;
use nih_plug_egui::egui::{self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use nih_plug_egui::create_egui_editor;
use vocalsynth_shared::api::{plain, Expression, LyricsRequest, LyricsResponse, Note, RenderRequest, Voice};
use vocalsynth_shared::http::{api_key, EngineClient};
use vocalsynth_shared::midi::{self, MidiNote};
use vocalsynth_shared::song::{lines_to_lyrics, lyrics_to_lines, phrase_ranges};

use crate::bridge::{Bridge, BridgeCmd};
use crate::playback::{mix_to_stereo_wav, MixStem, Shared, Track, CMD_PLAY, CMD_STOP};
use crate::roll::{self, View, WaveLane};
use crate::state::{recent_projects, SongState, STYLES};
use crate::theme as t;
use crate::{VsParams, STANDALONE};

/// Sílaba provisional de las notas sin letra (como en los editores vocales).
const PLACEHOLDER: &str = "la";

enum Done {
    /// Voces DiffSinger + modelos RVC disponibles en el motor.
    Voices(anyhow::Result<(Vec<Voice>, Vec<String>)>),
    /// `(track_id, melodía, resultado)` para aplicar la letra a la pista correcta.
    Lyrics(u64, Vec<MidiNote>, anyhow::Result<LyricsResponse>),
    /// Uno o varios stems renderizados `(track_id, Track)` + posible aviso/error
    /// + si se cantaron en calidad final (50 pasos) o en borrador.
    Render(Vec<(u64, Track)>, Option<String>, bool),
    /// Resultados de diálogos nativos de archivo (en hilo aparte para no bloquear el DAW/UI).
    OpenProject(Option<PathBuf>),
    SaveProject(Option<PathBuf>),
    ImportMidi(Option<PathBuf>),
    ExportWav(Option<PathBuf>),
    ExportMidi(Option<PathBuf>),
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
    /// Audio renderizado por `VocalTrack.id`.
    rendered: HashMap<u64, Arc<Track>>,
    /// Hay cambios (notas editadas, otro cantante) que piden volver a cantar la pista activa.
    rerender: bool,
    /// Hay cambios de mezcla (volumen, pan, mute, solo) que solo actualizan el mezclador.
    mix_dirty: bool,
    /// Hay cambios sin guardar en el proyecto `.vsp`.
    dirty: bool,
    /// Lista en caché de proyectos recientes.
    recent: Vec<PathBuf>,
    /// Última revisión vista del puente MCP (para refrescar la mezcla al instante).
    seen_bridge_rev: u64,
    /// Las armonías en tono solo copian desde el cursor de reproducción.
    chorus_only: bool,
    /// Posición del cursor de reproducción en segundos (para "solo desde el cursor").
    view_cursor_s: f64,
    /// La ventana nativa ya es redimensionable (solo standalone).
    window_ready: bool,
    /// Modelos RVC del motor (timbre opcional tras DiffSinger).
    rvc_models: Vec<String>,
    /// Pistas cuyo audio actual se cantó en calidad final (no borrador).
    final_ids: std::collections::HashSet<u64>,
    /// Exportar WAV pedido: se abre el diálogo cuando acabe el render en calidad final.
    pending_export: bool,
    /// Abrir el diálogo de exportar en el próximo frame (hace falta `ctx`).
    open_export_dialog: bool,
    /// Retratos de los cantantes, cargados la primera vez que se dibujan.
    portraits: HashMap<&'static str, egui::TextureHandle>,
    /// Toma de grabación MIDI en curso.
    rec: Take,
    /// Pistas de coro creadas al grabar acordes: (id de la pista base, voz) -> id de la pista.
    chord_tracks: HashMap<(u64, usize), u64>,
    /// Pistas (por id) que hay que volver a cantar en cuanto el motor esté libre.
    pending_render: Vec<u64>,
    /// Último cambio de tempo llegado del DAW (se re-canta cuando se estabiliza).
    tempo_changed: Option<Instant>,
    /// Modal "Conectar a agentes" (MCP) abierto.
    show_agents: bool,
    /// Pestaña activa del modal "Conectar a agentes".
    agent_tab: AgentTab,
    /// Último elemento copiado al portapapeles (para mostrar "Copiado").
    copied_tag: Option<(&'static str, Instant)>,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum AgentTab {
    #[default]
    Codex,
    Claude,
    Other,
}

/// Notas que se están grabando desde el teclado.
#[derive(Default)]
struct Take {
    /// Pista a la que va la voz principal (la activa al empezar).
    base: Option<u64>,
    /// Teclas pulsadas: nota -> (segundo de inicio, voz).
    held: HashMap<u8, (f64, usize)>,
    /// Pistas que han recibido notas en esta toma.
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

    /// Lanza `job` en un hilo; su resultado llega al buzón y despierta la interfaz.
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

fn client(url: &str) -> anyhow::Result<EngineClient> {
    Ok(EngineClient::new(url, api_key()?))
}

/// La letra como un token por nota. Sin letra: "la" en cada nota (provisional).
/// Si el texto no cuadra con la melodía, los tokens que haya y los problemas.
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

fn build_audible_stems(st: &Ui, song: &SongState) -> Vec<MixStem> {
    song.audible_indices()
        .into_iter()
        .filter_map(|i| {
            let tr = &song.tracks[i];
            let audio = st.rendered.get(&tr.id)?.clone();
            Some(MixStem::new(audio, tr.volume, tr.pan))
        })
        .collect()
}

fn publish_mix(st: &Ui, song: &SongState, shared: &Shared) {
    shared.publish_mix(build_audible_stems(st, song));
}

pub fn create(params: Arc<VsParams>, shared: Arc<Shared>, bridge: Arc<Bridge>) -> Option<Box<dyn Editor>> {
    let egui_state = params.editor_state.clone();
    let win_state = egui_state.clone();
    create_egui_editor(egui_state, Ui::default(), |ctx, st: &mut Ui| {
        t::apply(ctx);
        // Al cerrar el editor el DAW destruye la ventana y su contexto gráfico: las texturas
        // de los retratos de la ventana anterior ya no existen y hay que volver a subirlas.
        st.portraits.clear();
    }, move |ctx, setter, st| {
        if STANDALONE.load(Ordering::Relaxed) {
            crate::window::sync(&win_state, &mut st.window_ready);
        }
        shared.collect_garbage();
        bridge.busy.store(st.busy.is_some(), Ordering::Release);
        // Fondo de toda la ventana (sin huecos sin pintar entre paneles).
        ctx.layer_painter(egui::LayerId::background()).rect_filled(ctx.screen_rect(), 0.0, t::PANEL);
        let mut song = params.song.lock().unwrap();
        song.ensure_tracks();
        receive(st, &mut song, &shared, &bridge);
        follow_host_tempo(&shared, st, &mut song);
        record_midi(&shared, st, &mut song);
        if !st.pending_render.is_empty() && st.busy.is_none() && st.connected && st.view.dragging().is_none() {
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
        // Un .vsp o .mid arrastrado a la ventana se abre/carga automáticamente.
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
        let has_audio = !build_audible_stems(st, &song).is_empty();

        // Atajos de teclado: Espacio (play/stop), Cmd+N (nuevo), Cmd+O (abrir), Cmd+S / Cmd+Shift+S (guardar).
        if !ctx.wants_keyboard_input() && st.view.editing.is_none() {
            let (space, cmd, shift, key_n, key_o, key_s) = ctx.input(|i| {
                (
                    i.key_pressed(Key::Space),
                    i.modifiers.command,
                    i.modifiers.shift,
                    i.key_pressed(Key::N),
                    i.key_pressed(Key::O),
                    i.key_pressed(Key::S),
                )
            });
            if space {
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
                })
                .collect();
            // Notas que se están grabando (teclas aún pulsadas): crecen hasta el cursor.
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
                        // Una nota = un token: sin espacios dentro.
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
                        // Sustituye puntos muy cercanos (< 15 ms) para mantener la curva limpia.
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
                }
            }
        });

        if st.mix_dirty {
            st.mix_dirty = false;
            publish_mix(st, &song, &shared);
        }

        // Órdenes remotas desde el puente MCP/CLI (render, play/stop, exportar WAV, limpiar audio)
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

        // Volver a cantar la pista activa tras un cambio sin pisar un render en curso.
        if st.rerender && st.busy.is_none() && st.view.dragging().is_none() && !st.view.is_drawing_curve() {
            st.rerender = false;
            let melody = song.melody();
            let lyrics = lyrics_of(&song, &melody);
            if st.connected && !song.active().voice.is_empty() && !melody.is_empty() {
                match lyrics.problems.first() {
                    Some(p) => st.fail(format!("No se vuelve a cantar: la letra ya no cuadra con las notas ({p})")),
                    None => render_tracks(ctx, &shared, st, &song, &[song.active_track], false),
                }
            }
        }

        if st.show_agents {
            agents_modal(ctx, st, &bridge);
        }

        // El teclado MIDI puede sonar en cualquier momento: se repinta a menudo para
        // iluminar las teclas sin esperar a mover el ratón.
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

/// Dentro de un DAW el tempo de la canción sigue siempre al del proyecto. Las notas
/// conservan su pulso; el audio ya cantado se vuelve a cantar cuando el tempo se estabiliza.
fn follow_host_tempo(shared: &Shared, st: &mut Ui, song: &mut SongState) {
    let host = shared.host_bpm.load(Ordering::Relaxed) as f64;
    if !STANDALONE.load(Ordering::Relaxed) && host > 0.0 && song.set_bpm_keep_beats(host) {
        st.tempo_changed = Some(Instant::now());
        st.dirty = true;
    }
    shared.song_bpm.store(song.bpm as f32, Ordering::Relaxed);
    if st.tempo_changed.is_some_and(|t| t.elapsed() > Duration::from_millis(800)) {
        st.tempo_changed = None;
        // Lo ya cantado se cantó al tempo anterior: vuelve a cantarse al nuevo.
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

/// Voz (pista) para una tecla nueva. Solo un acorde (notas que empiezan casi a la vez)
/// reparte voces, de aguda (voz 0) a grave; una melodía ligada sigue en la voz 0 y
/// `resolve_overlaps` corta la nota anterior donde empieza la siguiente.
fn assign_lane(held: &mut HashMap<u8, (f64, usize)>, note: u8, t: f64, window: f64) {
    held.insert(note, (t, 0));
    let mut group: Vec<u8> = held.iter().filter(|(_, h)| (t - h.0).abs() < window).map(|(n, _)| *n).collect();
    if group.len() < 2 {
        return;
    }
    // Voces ya ocupadas por teclas pulsadas de antes (fuera del acorde).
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

/// Pasa al piano roll las notas que llegan del teclado MIDI con REC armado.
/// Cada pista canta una nota a la vez: en un acorde la nota más aguda va a la pista
/// activa y las demás a pistas de coro (se crean la primera vez y se reutilizan).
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
    // Se paró el transporte (o se desarmó REC): se cierran las teclas que sigan pulsadas
    // y se canta lo grabado.
    if shared.rec_pos_s.load(Ordering::Relaxed).is_nan() && st.rec.base.is_some() {
        let end = shared.rec_last_s.load(Ordering::Relaxed) as f64;
        let held: Vec<(u8, (f64, usize))> = st.rec.held.drain().collect();
        for (note, (start, lane)) in held {
            commit_recorded(st, song, lane, start, end.max(start + 0.05), note);
        }
        let take = std::mem::take(&mut st.rec);
        if !take.touched.is_empty() {
            // Se desarma: así un clip MIDI del DAW no se vuelve a grabar al darle Play.
            shared.rec_armed.store(false, Ordering::Relaxed);
            st.ok(format!("Grabadas las notas en {} pista(s): cantando… (REC desarmado)", take.touched.len()));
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
            (format!("{} · coro {lane}", b.name), b.voice.clone(), b.expression.clone(), b.language.clone())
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

fn toggle_play(shared: &Shared, has_track: bool) {
    if shared.previewing.load(Ordering::Relaxed) {
        shared.command.store(CMD_STOP, Ordering::Release);
    } else if has_track {
        shared.command.store(CMD_PLAY, Ordering::Release);
    }
}

/// Recoge lo que han terminado los hilos.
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
                ui.ok(format!("Motor conectado · {} voces", v.len()));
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
                }
                song.key = r.key.clone();
                song.chord_spans = r.chords.iter().map(|c| (c.start, c.end, c.name.clone())).collect();
                ui.ok(format!("Letra lista · {} · {} intento(s)", r.model.rsplit('/').next().unwrap_or(&r.model), r.attempts));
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
                    None if count > 1 => ui.ok(format!("{count} voces renderizadas en paralelo · Espacio para escuchar")),
                    None => ui.ok(format!("Voz renderizada · {last_secs:.1} s · Espacio para escuchar")),
                }
            }
            Done::OpenProject(Some(path)) => open_project_path(ui, song, shared, &path),
            Done::OpenProject(None) => ui.ok("Abrir proyecto cancelado"),
            Done::SaveProject(Some(path)) => save_project_path(ui, song, &path),
            Done::SaveProject(None) => ui.ok("Guardar proyecto cancelado"),
            Done::ImportMidi(Some(path)) => {
                song.midi_path = path.to_string_lossy().into_owned();
                load_midi(ui, song);
                ui.dirty = true;
            }
            Done::ImportMidi(None) => ui.ok("Importación cancelada"),
            Done::ExportWav(Some(path)) => export_wav_to_path(ui, song, &path),
            Done::ExportWav(None) => ui.ok("Exportación cancelada"),
            Done::ExportMidi(Some(path)) => export_midi_to_path(ui, song, &path),
            Done::ExportMidi(None) => ui.ok("Exportación MIDI cancelada"),
        }
    }
}

fn new_project(st: &mut Ui, song: &mut SongState, shared: &Shared) {
    let default_voice = st.voices.first().map(|v| v.id.clone()).unwrap_or_default();
    song.reset_new(default_voice);
    st.rendered.clear();
    st.view.selected = None;
    st.view.editing = None;
    st.dirty = false;
    st.rerender = false;
    shared.command.store(CMD_STOP, Ordering::Release);
    publish_mix(st, song, shared);
    st.ok("Nuevo proyecto creado");
}

fn open_project_path(st: &mut Ui, song: &mut SongState, shared: &Shared, path: &Path) {
    match SongState::load_from_file(path) {
        Ok(mut loaded) => {
            // Conserva la URL del motor actual si la del proyecto está vacía
            if loaded.engine_url.trim().is_empty() {
                loaded.engine_url = song.engine_url.clone();
            }
            // Asegura voces válidas si ya estamos conectados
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
            st.rendered.clear();
            st.view.selected = None;
            st.view.editing = None;
            st.dirty = false;
            st.recent = recent_projects();
            shared.command.store(CMD_STOP, Ordering::Release);
            publish_mix(st, song, shared);
            st.ok(format!("Proyecto abierto: {name} ({n_tracks} pista(s))"));
        }
        Err(e) => st.fail(format!("No se pudo abrir {}: {e:#}", path.display())),
    }
}

fn save_project_path(st: &mut Ui, song: &mut SongState, path: &Path) {
    let path = if path.extension().is_none() { path.with_extension("vsp") } else { path.to_path_buf() };
    match song.save_to_file(&path) {
        Ok(()) => {
            st.dirty = false;
            st.recent = recent_projects();
            st.ok(format!("Proyecto guardado en {}", path.display()));
        }
        Err(e) => st.fail(format!("No se pudo guardar: {e:#}")),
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
    let stems = build_audible_stems(st, song);
    if stems.is_empty() {
        st.fail("No hay pistas renderizadas para exportar");
        return;
    }
    let res = if stems.len() == 1 {
        std::fs::write(&path, &stems[0].track.wav)
            .map(|()| stems[0].track.start_s)
            .map_err(anyhow::Error::from)
    } else {
        let sr = stems.first().map(|s| s.track.sample_rate).unwrap_or(44_100);
        mix_to_stereo_wav(&stems, sr)
            .and_then(|(bytes, start_s)| std::fs::write(&path, bytes).map(|()| start_s).map_err(anyhow::Error::from))
    };
    match res {
        Ok(start_s) if start_s < -0.0005 => st.ok(format!(
            "Exportado {} · empieza {:.0} ms antes del compás 1",
            path.display(),
            -start_s * 1000.0
        )),
        Ok(_) => st.ok(format!("Exportado {}", path.display())),
        Err(e) => st.fail(format!("No se pudo guardar {}: {e:#}", path.display())),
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
        let tokens = if lyr.placeholder { Vec::new() } else { lyr.tokens };
        owned.push((tr.name.clone(), mel, tokens));
    }
    if owned.is_empty() {
        st.fail("No hay notas MIDI para exportar");
        return;
    }
    let refs: Vec<(&str, &[MidiNote], &[String])> =
        owned.iter().map(|(n, m, l)| (n.as_str(), m.as_slice(), l.as_slice())).collect();
    match midi::write_smf(song.bpm, &refs).and_then(|b| std::fs::write(&path, b).map_err(anyhow::Error::from)) {
        Ok(()) => st.ok(format!("MIDI exportado ({} pista(s)) en {}", owned.len(), path.display())),
        Err(e) => st.fail(format!("No se pudo exportar MIDI: {e:#}")),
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
    spawn_dialog(ctx, st, || Done::OpenProject(pick_open_file("Abrir proyecto VocalSynth (.vsp)", &["vsp", "json"])));
}

fn spawn_save_project_dialog(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let default_name = format!("{}.vsp", song.project_name());
    spawn_dialog(ctx, st, move || Done::SaveProject(pick_save_file("Guardar proyecto VocalSynth", &default_name)));
}

fn spawn_import_midi_dialog(ctx: &egui::Context, st: &mut Ui) {
    spawn_dialog(ctx, st, || Done::ImportMidi(pick_open_file("Importar archivo MIDI", &["mid", "midi"])));
}

/// Exportar WAV siempre en calidad final: si alguna voz se cantó en borrador (20 pasos,
/// re-render automático tras editar), primero se vuelve a cantar en calidad final y el
/// diálogo de guardar se abre al terminar.
fn request_export_wav(ctx: &egui::Context, shared: &Shared, st: &mut Ui, song: &SongState) {
    let drafts: Vec<usize> = (0..song.tracks.len())
        .filter(|&i| {
            let tr = &song.tracks[i];
            !tr.voice.is_empty() && !song.track_melody(i).is_empty() && !st.final_ids.contains(&tr.id)
        })
        .collect();
    if st.busy.is_some() {
        st.ok("Está cantando: espera a que termine y vuelve a exportar");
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
        // no había nada que cantar: exportar lo que haya
        st.pending_export = false;
        spawn_export_wav_dialog(ctx, st, song);
    } else {
        st.ok("Cantando en calidad final antes de exportar…");
    }
}

fn spawn_export_wav_dialog(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let default_name = format!("{}_vocal.wav", song.project_name());
    spawn_dialog(ctx, st, move || Done::ExportWav(pick_save_file("Exportar mezcla WAV", &default_name)));
}

fn spawn_export_midi_dialog(ctx: &egui::Context, st: &mut Ui, song: &SongState) {
    let default_name = format!("{}.mid", song.project_name());
    spawn_dialog(ctx, st, move || Done::ExportMidi(pick_save_file("Exportar notas MIDI", &default_name)));
}

/// Diálogo nativo de apertura en macOS vía `osascript` (no bloquea el hilo del DAW/UI).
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

/// Diálogo nativo de guardado en macOS vía `osascript`.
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

fn fetch_voices(ctx: &egui::Context, ui: &mut Ui, song: &SongState) {
    let url = song.engine_url.clone();
    ui.spawn(ctx, "Conectando con el motor", move || {
        Done::Voices(client(&url).and_then(|c| {
            let voices = c.voices()?;
            // RVC es opcional: si el motor no lo tiene configurado, la lista queda vacía.
            let rvc = c.rvc_models().unwrap_or_default();
            Ok((voices, rvc))
        }))
    });
}

fn load_midi(st: &mut Ui, song: &mut SongState) {
    let path = song.midi_path.trim().trim_matches('\'').trim_matches('"').to_string();
    match std::fs::read(&path).map_err(anyhow::Error::from).and_then(|b| midi::read(&b)) {
        Ok(m) => match song.set_midi(&path, &m) {
            Ok(()) => st.ok(format!("MIDI cargado · {} parte(s) · {:.1} BPM", m.parts.len(), m.tempo_bpm)),
            Err(e) => st.fail(format!("{e:#}")),
        },
        Err(e) => st.fail(format!("No se pudo leer {path}: {e:#}")),
    }
}

/// Renderiza una o varias pistas vocales en un hilo de fondo y actualiza la mezcla estéreo.
/// `final_quality`: 50 pasos de difusión (botones Renderizar); `false` = borrador rápido
/// (re-render automático tras editar).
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
        let exprs = song.track_exprs(idx);
        let notes: Vec<Note> = mel
            .iter()
            .enumerate()
            .zip(&lyr.tokens)
            .map(|((i, n), lyric)| Note {
                start: n.start as f32,
                duration: n.duration as f32,
                midi: n.midi,
                lyric: lyric.clone(),
                expr: exprs.get(i).copied().unwrap_or_default(),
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
    let label = if jobs.len() > 1 { "Cantando voces" } else { "Cantando" };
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
    ExportMidi,
    ExportWav,
    Recent,
}

/// Elemento de menú con icono vectorial a la izquierda, etiqueta y atajo alineado a la derecha.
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

fn draw_menu_icon(p: &egui::Painter, r: egui::Rect, icon: MenuIcon, col: Color32) {
    let c = r.center();
    let s = r.width() * 0.42;
    let st = Stroke::new(1.4, col);
    match icon {
        MenuIcon::New => {
            // Hoja con signo +
            let doc = egui::Rect::from_center_size(c, Vec2::new(s * 1.5, s * 1.8));
            p.rect_stroke(doc, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            p.line_segment([Pos2::new(c.x - s * 0.35, c.y), Pos2::new(c.x + s * 0.35, c.y)], st);
            p.line_segment([Pos2::new(c.x, c.y - s * 0.35), Pos2::new(c.x, c.y + s * 0.35)], st);
        }
        MenuIcon::Open => {
            // Carpeta abierta
            let body = egui::Rect::from_min_max(Pos2::new(c.x - s, c.y - s * 0.4), Pos2::new(c.x + s, c.y + s * 0.8));
            p.rect_stroke(body, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            p.line_segment([Pos2::new(c.x - s, c.y - s * 0.4), Pos2::new(c.x - s * 0.75, c.y - s * 0.85)], st);
            p.line_segment([Pos2::new(c.x - s * 0.75, c.y - s * 0.85), Pos2::new(c.x - s * 0.1, c.y - s * 0.85)], st);
            p.line_segment([Pos2::new(c.x - s * 0.1, c.y - s * 0.85), Pos2::new(c.x + s * 0.1, c.y - s * 0.4)], st);
        }
        MenuIcon::Save => {
            // Disquete / guardar
            let box_r = egui::Rect::from_center_size(c, Vec2::splat(s * 1.75));
            p.rect_stroke(box_r, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            let top = egui::Rect::from_min_max(Pos2::new(c.x - s * 0.45, box_r.top()), Pos2::new(c.x + s * 0.45, c.y - s * 0.1));
            p.rect_stroke(top, CornerRadius::same(1), st, egui::StrokeKind::Inside);
            let bot = egui::Rect::from_min_max(Pos2::new(c.x - s * 0.5, c.y + s * 0.15), Pos2::new(c.x + s * 0.5, box_r.bottom()));
            p.rect_filled(bot, CornerRadius::same(1), col.gamma_multiply(0.35));
        }
        MenuIcon::SaveAs => {
            // Doble hoja (Guardar como)
            let back = egui::Rect::from_center_size(c + Vec2::new(1.8, -1.8), Vec2::new(s * 1.35, s * 1.6));
            let front = egui::Rect::from_center_size(c + Vec2::new(-1.5, 1.5), Vec2::new(s * 1.35, s * 1.6));
            p.rect_stroke(back, CornerRadius::same(2), Stroke::new(1.1, col.gamma_multiply(0.6)), egui::StrokeKind::Inside);
            p.rect_filled(front, CornerRadius::same(2), t::SURFACE);
            p.rect_stroke(front, CornerRadius::same(2), st, egui::StrokeKind::Inside);
        }
        MenuIcon::ImportMidi => {
            // Flecha hacia abajo entrando a una bandeja
            p.line_segment([Pos2::new(c.x, c.y - s * 0.85), Pos2::new(c.x, c.y + s * 0.3)], st);
            p.line_segment([Pos2::new(c.x - s * 0.45, c.y - s * 0.1), Pos2::new(c.x, c.y + s * 0.35)], st);
            p.line_segment([Pos2::new(c.x + s * 0.45, c.y - s * 0.1), Pos2::new(c.x, c.y + s * 0.35)], st);
            p.line_segment([Pos2::new(c.x - s * 0.85, c.y + s * 0.8), Pos2::new(c.x + s * 0.85, c.y + s * 0.8)], st);
        }
        MenuIcon::ExportMidi => {
            // Nota musical con flecha de salida
            p.circle_filled(Pos2::new(c.x - s * 0.35, c.y + s * 0.5), s * 0.35, col);
            p.line_segment([Pos2::new(c.x, c.y + s * 0.5), Pos2::new(c.x, c.y - s * 0.7)], st);
            p.line_segment([Pos2::new(c.x, c.y - s * 0.7), Pos2::new(c.x + s * 0.75, c.y - s * 0.4)], st);
        }
        MenuIcon::ExportWav => {
            // Barras de forma de onda
            for (i, h) in [0.4_f32, 0.9, 0.65, 1.0, 0.45].iter().enumerate() {
                let x = c.x - s * 0.8 + i as f32 * s * 0.4;
                let hh = h * s * 0.8;
                p.line_segment([Pos2::new(x, c.y - hh), Pos2::new(x, c.y + hh)], Stroke::new(1.6, col));
            }
        }
        MenuIcon::Recent => {
            // Reloj de recientes
            p.circle_stroke(c, s * 0.8, st);
            p.line_segment([c, Pos2::new(c.x, c.y - s * 0.45)], st);
            p.line_segment([c, Pos2::new(c.x + s * 0.4, c.y + s * 0.15)], st);
        }
    }
}

/// Botón redondo de transporte con icono dibujado (play, stop, volver al inicio).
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
            // Al inicio: barra + triángulo hacia la izquierda.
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
        .frame(egui::Frame::default().fill(t::PANEL).inner_margin(egui::Margin::symmetric(16, 10)).stroke(Stroke::new(1.0, t::BORDER)))
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                // Marca
                let (r, _) = ui.allocate_exact_size(Vec2::new(30.0, 30.0), Sense::hover());
                ui.painter().rect_filled(r, CornerRadius::same(8), t::ACCENT);
                for (i, h) in [0.35_f32, 0.7, 1.0, 0.55].iter().enumerate() {
                    let x = r.left() + 7.0 + i as f32 * 5.5;
                    let hh = h * 14.0;
                    ui.painter().line_segment([Pos2::new(x, r.center().y - hh / 2.0), Pos2::new(x, r.center().y + hh / 2.0)], Stroke::new(2.5, Color32::WHITE));
                }
                ui.label(egui::RichText::new("VocalSynth").size(17.0).strong());
                ui.add_space(10.0);

                // Menú Proyecto con iconos vectoriales (sin glifos Unicode que falten en la fuente)
                let proj_title = format!("{}{}", song.project_name(), if st.dirty { " •" } else { "" });
                let menu_resp = ui.menu_button(egui::RichText::new("Proyecto   ").size(12.5).color(t::TEXT), |ui| {
                    ui.set_min_width(236.0);
                    if menu_item(ui, MenuIcon::New, "Nuevo proyecto", "⌘N", true) {
                        new_project(st, song, shared);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::Open, "Abrir proyecto…", "⌘O", true) {
                        spawn_open_project_dialog(ctx, st);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::Save, "Guardar", "⌘S", true) {
                        save_project_or_dialog(ctx, st, song);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::SaveAs, "Guardar como…", "Shift+⌘S", true) {
                        spawn_save_project_dialog(ctx, st, song);
                        ui.close_menu();
                    }
                    ui.separator();
                    if menu_item(ui, MenuIcon::ImportMidi, "Importar MIDI…", "", true) {
                        spawn_import_midi_dialog(ctx, st);
                        ui.close_menu();
                    }
                    let has_any_notes = song.tracks.iter().any(|tr| !tr.notes.is_empty());
                    if menu_item(ui, MenuIcon::ExportMidi, "Exportar MIDI…", "", has_any_notes) {
                        spawn_export_midi_dialog(ctx, st, song);
                        ui.close_menu();
                    }
                    if menu_item(ui, MenuIcon::ExportWav, "Exportar WAV…", "", has_audio) {
                        request_export_wav(ctx, shared, st, song);
                        ui.close_menu();
                    }
                    if !st.recent.is_empty() {
                        ui.separator();
                        ui.label(egui::RichText::new("RECIENTES").size(9.5).color(t::TEXT_FAINT).strong());
                        let recents = st.recent.clone();
                        for p in recents {
                            let label = p.file_name().and_then(|n| n.to_str()).unwrap_or("proyecto.vsp");
                            if menu_item(ui, MenuIcon::Recent, label, "", true) {
                                open_project_path(st, song, shared, &p);
                                ui.close_menu();
                            }
                        }
                    }
                });
                // Pequeño triángulo vectorial junto a "Proyecto"
                let mr = menu_resp.response.rect;
                let cx = mr.right() - 7.0;
                let cy = mr.center().y + 1.0;
                ui.painter().add(egui::Shape::convex_polygon(
                    vec![Pos2::new(cx - 3.5, cy - 2.0), Pos2::new(cx + 3.5, cy - 2.0), Pos2::new(cx, cy + 2.5)],
                    t::TEXT_DIM,
                    Stroke::NONE,
                ));
                ui.label(egui::RichText::new(proj_title).size(12.0).color(if st.dirty { t::ACCENT_HI } else { t::TEXT_DIM }));
                ui.add_space(14.0);

                // Transporte
                let playing = shared.previewing.load(Ordering::Relaxed);
                if transport_button(ui, "start", false, false, true).on_hover_text("Al inicio").clicked() {
                    shared.seek_s.store(f32::NAN, Ordering::Relaxed);
                    if playing {
                        shared.command.store(CMD_PLAY, Ordering::Release);
                    }
                }
                let armed = shared.rec_armed.load(Ordering::Relaxed);
                let icon = if playing { "stop" } else { "play" };
                if transport_button(ui, icon, true, playing, has_audio || playing || armed).on_hover_text("Reproducir / parar (Espacio)").clicked() {
                    toggle_play(shared, has_audio || armed);
                }
                {
                    let tip = if armed {
                        "Grabando el teclado MIDI: dale Play y toca. Clic para desarmar"
                    } else {
                        if STANDALONE.load(Ordering::Relaxed) {
                            "Grabar el teclado MIDI: arma, dale Play y toca"
                        } else {
                            "Grabar el teclado MIDI: arma y dale Play (en el DAW o aquí). La pista del DAW debe estar seleccionada o armada"
                        }
                    };
                    if icon_button(ui, TopIcon::Record, armed, true).on_hover_text(tip).clicked() {
                        shared.rec_armed.store(!armed, Ordering::Relaxed);
                        if armed {
                            st.ok("Grabación desarmada");
                        } else {
                            st.ok("REC armado: dale Play y toca en tu teclado");
                        }
                    }
                }
                ui.add_space(10.0);

                // Tiempo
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
                egui::Frame::default().fill(t::BG).corner_radius(CornerRadius::same(8)).inner_margin(egui::Margin::symmetric(10, 8)).show(ui, |ui| {
                    if !STANDALONE.load(Ordering::Relaxed) && shared.host_bpm.load(Ordering::Relaxed) > 0.0 {
                        ui.label(egui::RichText::new(format!("{:.1} BPM", song.bpm)).color(t::TEXT))
                            .on_hover_text("Sigue el tempo del proyecto del DAW");
                    } else {
                        ui.add(egui::DragValue::new(&mut song.bpm).range(40.0..=250.0).speed(0.1).max_decimals(1).suffix(" BPM"));
                    }
                });
                if let Some(k) = &song.key {
                    egui::Frame::default().fill(t::BG).corner_radius(CornerRadius::same(8)).inner_margin(egui::Margin::symmetric(10, 8)).show(ui, |ui| {
                        ui.label(egui::RichText::new(k).color(t::TEAL));
                    });
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if STANDALONE.load(Ordering::Relaxed)
                        && icon_button(ui, TopIcon::Maximize, false, true).on_hover_text("Maximizar / restaurar ventana").clicked()
                    {
                        crate::window::toggle_maximize();
                    }
                    if icon_button(ui, TopIcon::Export, false, has_audio).on_hover_text("Exportar WAV (la mezcla). Exportar MIDI está en el menú Proyecto").clicked() {
                        request_export_wav(ctx, shared, st, song);
                    }
                    if song.tracks.len() > 1 {
                        let any_ready = (0..song.tracks.len()).any(|i| !song.track_melody(i).is_empty() && !song.tracks[i].voice.is_empty());
                        let busy_all = st.busy == Some("Cantando voces");
                        if icon_button(ui, if busy_all { TopIcon::Busy } else { TopIcon::RenderAll }, true, st.busy.is_none() && any_ready)
                            .on_hover_text("Renderizar todas las voces y mezclarlas en estéreo")
                            .clicked()
                        {
                            let all: Vec<usize> = (0..song.tracks.len()).collect();
                            render_tracks(ctx, shared, st, song, &all, true);
                        }
                    }
                    let can = st.busy.is_none() && !melody.is_empty() && lyrics.problems.is_empty() && !song.active().voice.is_empty();
                    let busy_one = st.busy == Some("Cantando");
                    let tip = if song.tracks.len() > 1 { "Renderizar la pista activa" } else { "Renderizar voz: canta la letra sobre la melodía" };
                    if icon_button(ui, if busy_one { TopIcon::Busy } else { TopIcon::Render }, song.tracks.len() == 1, can).on_hover_text(tip).clicked() {
                        render_tracks(ctx, shared, st, song, &[song.active_track], true);
                    }
                    ui.add_space(8.0);
                    if connect_agents_button(ui).on_hover_text("Conectar Claude, Codex, Antigravity u otros agentes vía MCP").clicked() {
                        st.show_agents = !st.show_agents;
                    }
                    ui.add_space(6.0);
                    volume_control(ui, params, setter);
                });
            });
        });
}

fn status_bar(ctx: &egui::Context, shared: &Shared, st: &Ui, song: &SongState) {
    egui::TopBottomPanel::bottom("status")
        .exact_height(28.0)
        .frame(egui::Frame::default().fill(t::PANEL).inner_margin(egui::Margin::symmetric(14, 4)).stroke(Stroke::new(1.0, t::BORDER)))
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
                    let mode = if STANDALONE.load(Ordering::Relaxed) { "Standalone" } else { "Plugin · sigue el transporte del DAW" };
                    ui.label(egui::RichText::new(mode).size(11.5).color(t::TEXT_FAINT));
                    let (dot, txt) = if st.connected { (t::OK, "Motor") } else { (t::DANGER, "Motor desconectado") };
                    ui.label(egui::RichText::new(txt).size(11.5).color(t::TEXT_DIM));
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(r.center(), 4.0, dot);
                    let _ = song;
                });
            });
        });
}

/// Ficha de un cantante: nombre corto, descripción y retrato (hecho con IA, 192x192 RGBA).
struct Singer {
    bank: &'static str,
    name: &'static str,
    tagline: &'static str,
    portrait: &'static [u8],
}

const SINGERS: &[Singer] = &[
    Singer { bank: "chiaki", name: "Chiaki", tagline: "Oscura · cálida", portrait: include_bytes!("../assets/singers/chiaki.rgba") },
    Singer { bank: "hanami", name: "Hanami", tagline: "Dulce · pop · no comercial", portrait: include_bytes!("../assets/singers/hanami.rgba") },
    Singer { bank: "nishiren", name: "Nishiren", tagline: "Potente · rock", portrait: include_bytes!("../assets/singers/nishiren.rgba") },
];
const PORTRAIT_PX: usize = 192;

/// Banco de una voz: el id hasta el primer "_" (`nishiren_power` -> `nishiren`).
fn bank_of(id: &str) -> &str {
    id.split('_').next().unwrap_or(id)
}

/// Modo de una voz ("Power"), sacado de "Nishiren DS v2.1 (Power)".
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

/// Selector de cantante al estilo de los editores vocales: una tarjeta con retrato por
/// cantante y, debajo, los estilos (modos) del cantante elegido.
fn singer_picker(ctx: &egui::Context, ui: &mut egui::Ui, st: &mut Ui, song: &mut SongState) {
    if st.voices.is_empty() {
        t::card(ui, |ui| {
            ui.label(egui::RichText::new("Sin voces: conecta el motor (abajo)").color(t::TEXT_DIM));
        });
        return;
    }
    let cur = song.active().voice.clone();
    let cur_bank = bank_of(&cur).to_string();
    // Cantantes presentes en el motor, en el orden de la ficha y luego los desconocidos.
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
                    // atenúa a los no elegidos; al pasar el ratón se iluminan
                    let a = if resp.hovered() { 40 } else { 110 };
                    p.rect_filled(img_rect, CornerRadius::same(12), Color32::from_black_alpha(a));
                }
                let stroke = if selected { Stroke::new(2.0, t::ACCENT_HI) } else { Stroke::new(1.0, t::BORDER) };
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
                let tag = info.map(|s| s.tagline.split(" · ").take(2).collect::<Vec<_>>().join(" · ")).unwrap_or_default();
                p.text(Pos2::new(rect.center().x, img_rect.bottom() + 29.0), Align2::CENTER_CENTER, tag, FontId::proportional(10.0), t::TEXT_DIM);
                if resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if let Some(s) = info.filter(|s| s.tagline.contains("no comercial")) {
                    resp.clone().on_hover_text(format!("{}: su vocoder es solo para uso no comercial", s.name));
                }
                if resp.clicked() && !selected {
                    // al cambiar de cantante, su primer estilo
                    pick = st.voices.iter().find(|v| bank_of(&v.id) == b).map(|v| v.id.clone());
                }
            }
        });
        ui.add_space(6.0);
    }

    // Estilos del cantante elegido.
    let modes: Vec<(String, String)> =
        st.voices.iter().filter(|v| bank_of(&v.id) == cur_bank).map(|v| (v.id.clone(), mode_of(v))).collect();
    if modes.len() > 1 {
        ui.label(egui::RichText::new("Estilo").size(11.0).color(t::TEXT_DIM));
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
        .frame(egui::Frame::default().fill(t::PANEL).inner_margin(14.0).stroke(Stroke::new(1.0, t::BORDER)))
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                // --- Pistas vocales en paralelo (duetos, acordes, coros) ---
                tracks_section(ctx, ui, st, song);
                ui.add_space(6.0);

                // --- Cantante (de la pista activa) ---
                t::divider(ui);
                if t::section_header(ui, "singer", t::Icon::Mic, "Cantante", true, |ui| {
                    let lang = song.active().language.clone();
                    if t::chip(ui, lang == "es", "ES").on_hover_text("Cantar en español (es/*)").clicked() && lang != "es" {
                        song.active_mut().language = "es".into();
                        st.rerender = true;
                        st.dirty = true;
                    }
                    if t::chip(ui, lang == "en", "EN").on_hover_text("Cantar en inglés (en/*)").clicked() && lang != "en" {
                        song.active_mut().language = "en".into();
                        st.rerender = true;
                        st.dirty = true;
                    }
                }) {
                    singer_picker(ctx, ui, st, song);
                }

                // --- Timbre y expresión (de la pista activa) ---
                t::divider(ui);
                if timbre_section(ctx, ui, &mut song.active_mut().expression, &st.rvc_models) {
                    st.rerender = true;
                    st.dirty = true;
                }

                // --- Mezcla de estilos (solo bancos multi-modo, p. ej. Nishiren) ---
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
                if t::section_header(ui, "midi", t::Icon::Piano, "Melodía (MIDI)", true, |_| {}) {
                t::card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut song.midi_path).desired_width(ui.available_width() - 122.0).hint_text("/ruta/al/tema.mid"));
                        if ui.button("Elegir…").on_hover_text("Buscar un archivo .mid").clicked() {
                            spawn_import_midi_dialog(ctx, st);
                        }
                        if ui.button("Cargar").clicked() {
                            load_midi(st, song);
                            st.dirty = true;
                        }
                    });
                    if let Some(m) = song.midi.clone() {
                        let label = |i: usize| m.parts.get(i).map(|p| format!("{}. {} · {} notas", i + 1, p.label, p.notes.len())).unwrap_or_default();
                        ui.label(egui::RichText::new("Voz principal").size(11.5).color(t::TEXT_DIM));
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
                        ui.label(egui::RichText::new("Acordes").size(11.5).color(t::TEXT_DIM));
                        let ch_text = song.chords_part.map(label).unwrap_or_else(|| "ninguno".into());
                        egui::ComboBox::from_id_salt("chords").selected_text(ch_text).width(ui.available_width()).show_ui(ui, |ui| {
                            ui.selectable_value(&mut song.chords_part, None, "ninguno");
                            for i in 0..m.parts.len() {
                                if i != song.melody_part {
                                    ui.selectable_value(&mut song.chords_part, Some(i), label(i));
                                }
                            }
                        });
                        ui.checkbox(&mut song.close_gaps, "Legato: cerrar huecos < 1/16");
                        if (song.bpm - m.bpm).abs() > 0.005 && ui.small_button(format!("Volver al tempo del MIDI ({:.1})", m.bpm)).clicked() {
                            song.bpm = m.bpm;
                        }
                        let host = shared.host_bpm.load(Ordering::Relaxed) as f64;
                        if !STANDALONE.load(Ordering::Relaxed) && host > 0.0 && (song.bpm - host).abs() > 0.005
                            && ui.small_button(format!("Usar el tempo del DAW ({host:.1})")).clicked()
                        {
                            song.bpm = host;
                        }
                        if m.tempo_changes {
                            ui.colored_label(Color32::from_rgb(250, 200, 90), "El MIDI cambia de tempo: se usa uno solo");
                        }
                    }
                });
                }

                // --- Letra con IA ---
                t::divider(ui);
                if t::section_header(ui, "ai_lyrics", t::Icon::Sparkle, "Letra con IA", true, |_| {}) {
                t::card(ui, |ui| {
                    ui.label(egui::RichText::new("Estilo").size(11.5).color(t::TEXT_DIM));
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                        for s in STYLES {
                            if t::chip(ui, song.style == *s, s).clicked() {
                                song.style = s.to_string();
                            }
                        }
                    });
                    ui.add(egui::TextEdit::singleline(&mut song.style).desired_width(f32::INFINITY).hint_text("u otro estilo"));
                    ui.label(egui::RichText::new("Tema").size(11.5).color(t::TEXT_DIM));
                    ui.add(egui::TextEdit::singleline(&mut song.theme).desired_width(f32::INFINITY).hint_text("night drive, summer love…"));
                    ui.add_space(4.0);
                    let can = st.busy.is_none() && !melody.is_empty() && !song.style.trim().is_empty() && !song.active().voice.is_empty();
                    let label = if st.busy == Some("Escribiendo la letra") { "Escribiendo…" } else { "Generar letra" };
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
                        st.spawn(ctx, "Escribiendo la letra", move || Done::Lyrics(track_id, mel, client(&url).and_then(|c| c.lyrics(&req))));
                    }
                    ui.label(
                        egui::RichText::new("Tiene en cuenta tonalidad, acordes y sílabas por nota. Doble clic en una nota para cambiar su palabra; Tab pasa a la siguiente.")
                            .size(11.0)
                            .color(t::TEXT_FAINT),
                    );
                });
                }

                // --- Texto completo ---
                t::divider(ui);
                let n_problems = lyrics.problems.len();
                let lyrics_open = t::section_header(ui, "full_text", t::Icon::Text, "Letra completa", false, |ui| {
                    if n_problems > 0 {
                        ui.label(egui::RichText::new(format!("{n_problems} aviso(s)")).size(11.0).color(t::DANGER));
                    }
                });
                if lyrics_open || n_problems > 0 {
                        let phrases = phrase_ranges(melody);
                        ui.label(
                            egui::RichText::new(format!(
                                "Una línea por frase ({}), una palabra por nota, \"+\" alarga la anterior.",
                                phrases.iter().map(|r| r.len().to_string()).collect::<Vec<_>>().join(" · ")
                            ))
                            .size(11.0)
                            .color(t::TEXT_DIM),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut song.active_mut().lyrics)
                                .font(egui::TextStyle::Monospace)
                                .desired_rows(5)
                                .desired_width(f32::INFINITY)
                                .hint_text("Pega o escribe la letra"),
                        );
                }
                for p in &lyrics.problems {
                    ui.colored_label(t::DANGER, p);
                }

                // --- Motor ---
                t::divider(ui);
                let connected = st.connected;
                let engine_open = t::section_header(ui, "engine", t::Icon::Power, "Motor", !connected, |ui| {
                    let (txt, col) = if connected { ("conectado", t::OK) } else { ("sin conexión", t::DANGER) };
                    ui.label(egui::RichText::new(txt).size(11.0).color(col));
                    let (d, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(d.center(), 3.5, col);
                });
                if engine_open {
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut song.engine_url).desired_width(ui.available_width() - 82.0));
                        if ui.add_enabled(st.busy.is_none(), egui::Button::new("Conectar")).clicked() {
                            fetch_voices(ctx, st, song);
                        }
                    });
                }
                ui.add_space(12.0);
            });
        });
}

/// Panel de pistas vocales en paralelo: añadir duetos, armonías (+3ª/+5ª/+8ª),
/// coros estéreo L/R, Mute/Solo, volumen y panorama por pista.
fn tracks_section(ctx: &egui::Context, ui: &mut egui::Ui, st: &mut Ui, song: &mut SongState) {
    let title = format!("Pistas vocales · {}", song.tracks.len());
    let open = t::section_header(ui, "tracks", t::Icon::Tracks, &title, true, |ui| {
        {
            if ui.add(t::ghost("+ Voz")).on_hover_text("Añadir una pista vocal nueva en paralelo (dueto / contrapunto)").clicked() {
                let n = song.tracks.len() + 1;
                let default_voice = st
                    .voices
                    .get((n - 1) % st.voices.len().max(1))
                    .map(|v| v.id.clone())
                    .unwrap_or_else(|| song.active().voice.clone());
                song.add_track(format!("Voz {n}"), default_voice);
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
            let stroke = if selected { Stroke::new(1.0, col.gamma_multiply(0.6)) } else { Stroke::NONE };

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
                        let label_resp = ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!("{tr_name} · {singer_name}"))
                                    .size(12.0)
                                    .strong()
                                    .color(if tr_muted { t::TEXT_FAINT } else if selected { Color32::WHITE } else { t::TEXT }),
                            )
                            .sense(Sense::click()),
                        );
                        if label_resp.clicked() {
                            song.active_track = i;
                            st.view.selected = None;
                            st.view.editing = None;
                        }
                        if label_resp.hovered() {
                            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                        }

                        ui.label(egui::RichText::new(format!("{n_notes}")).size(10.5).color(t::TEXT_FAINT))
                            .on_hover_text("notas en la pista");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            if n_tracks > 1 && ui.small_button("×").on_hover_text("Eliminar pista").clicked() {
                                to_remove = Some(i);
                            }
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
                            if ui.add(m_btn).on_hover_text("Silenciar (Mute)").clicked() {
                                tr_mut.muted = !tr_mut.muted;
                                st.mix_dirty = true;
                            }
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

        // Mezcla rápida de la pista activa (Volumen + Pan L/C/R, sin re-renderizar)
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

        // Botones rápidos de armonía, acordes vocales y coro estéreo
        let has_notes = !song.active().notes.is_empty();
        ui.add_space(4.0);
        ui.label(egui::RichText::new("Duplicar armonía / coro").size(10.5).color(t::TEXT_FAINT));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            let src = song.active_track;
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new("+3ª").size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text("Añade tercera mayor (+4 semitonos)").clicked() {
                song.duplicate_track_transposed(src, 4, "Armonía +3ª", 0.35, 0.08);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new("+3ªm").size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text("Añade tercera menor (+3 semitonos)").clicked() {
                song.duplicate_track_transposed(src, 3, "Armonía +3ªm", 0.35, 0.08);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new("+5ª").size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text("Añade quinta justa (+7 semitonos)").clicked() {
                song.duplicate_track_transposed(src, 7, "Armonía +5ª", -0.35, -0.08);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new("+8ª").size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text("Añade octava arriba (+12 semitonos)").clicked() {
                song.duplicate_track_transposed(src, 12, "Octava +8ª", 0.0, -0.15);
            }
            if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new("+Coro L/R").size(11.5).color(t::TEXT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0, t::BORDER)).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text("Añade doble coro estéreo (L/R) con ligera variación de timbre").clicked() {
                let l = song.duplicate_track_transposed(src, 0, "Coro L", -0.65, -0.12);
                song.tracks[l].expression.breathiness = (song.tracks[l].expression.breathiness + 4.0).clamp(-24.0, 24.0);
                let r = song.duplicate_track_transposed(src, 0, "Coro R", 0.65, 0.12);
                song.tracks[r].expression.breathiness = (song.tracks[r].expression.breathiness + 4.0).clamp(-24.0, 24.0);
            }
        });
        ui.add_space(2.0);
        ui.label(egui::RichText::new("Armonía en tono (sigue la escala)").size(10.5).color(t::TEXT_FAINT));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            let src = song.active_track;
            let from = if st.chorus_only { Some(st.view_cursor_s) } else { None };
            for (label, steps, pan, gd, tip) in [
                ("+3ª", 2, 0.4f32, 0.05f32, "Tercera por encima, dentro de la escala"),
                ("+5ª", 4, -0.4, -0.05, "Quinta por encima, dentro de la escala"),
                ("−3ª", -2, -0.25, 0.15, "Tercera por debajo, dentro de la escala"),
                ("−8ª", -7, 0.0, 0.25, "Octava por debajo (refuerzo grave)"),
            ] {
                if ui.add_enabled(has_notes, egui::Button::new(egui::RichText::new(label).size(11.5).color(t::ACCENT_HI)).fill(t::ACCENT.gamma_multiply(0.12)).stroke(Stroke::new(1.0, t::ACCENT.gamma_multiply(0.5))).corner_radius(CornerRadius::same(12)).min_size(Vec2::new(0.0, 24.0))).on_hover_text(tip).clicked() {
                    song.duplicate_track_diatonic(src, steps, from, format!("Armonía {label}"), pan, gd);
                    st.mix_dirty = true;
                }
            }
        });
        ui.checkbox(&mut st.chorus_only, egui::RichText::new("Solo desde el cursor (p. ej. el estribillo)").size(11.0).color(t::TEXT_DIM));
    });
}

/// Slider fino estilo DAW / ACE Studio: barra redondeada con relleno desde el punto neutro,
/// valor formateado a la derecha y doble clic para restablecer.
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

    // Marca del punto neutro
    p.line_segment(
        [Pos2::new(x_def, track.top() - 2.0), Pos2::new(x_def, track.bottom() + 2.0)],
        Stroke::new(1.0, t::BORDER),
    );

    // Relleno activo desde el punto neutro hasta el valor actual
    let fill_l = x_val.min(x_def);
    let fill_r = x_val.max(x_def);
    if fill_r - fill_l > 0.5 {
        let fill_rect = egui::Rect::from_min_max(Pos2::new(fill_l, track.top()), Pos2::new(fill_r, track.bottom()));
        p.rect_filled(fill_rect, CornerRadius::same(3), accent);
    }

    // Tirador circular
    let r = if resp.hovered() || resp.dragged() { 6.5 } else { 5.5 };
    let thumb_fill = if changed_from_default || resp.hovered() || resp.dragged() { Color32::WHITE } else { t::TEXT_DIM };
    p.circle_filled(Pos2::new(x_val, rect.center().y), r, thumb_fill);
    if resp.hovered() || resp.dragged() {
        p.circle_stroke(Pos2::new(x_val, rect.center().y), r + 1.5, Stroke::new(1.5, accent.gamma_multiply(0.7)));
    }

    resp.on_hover_text(format!("{hint}\n(Doble clic para restablecer)"));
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
    // Las opciones de acabado (respiraciones, humanizar, pulido) no son timbre: se conservan.
    let (breaths, humanize, polish) = (e.breaths, e.humanize, e.polish);
    *e = Expression { speaker_mix: mix, breaths, humanize, polish, ..Expression::default() };
}

/// Devuelve `true` si cambió una opción de acabado (hay que volver a cantar).
fn timbre_section(ctx: &egui::Context, ui: &mut egui::Ui, expr: &mut Expression, rvc_models: &[String]) -> bool {
    let open = t::section_header(ui, "timbre", t::Icon::Sliders, "Timbre y expresión", true, |ui| {
        if !is_timbre_default(expr) && ui.add(t::ghost("Reset")).clicked() {
            reset_timbre(expr);
        }
    });
    if !open {
        return false;
    }
    let mut finish_changed = false;
    t::card(ui, |ui| {
        // Presets rápidos de carácter vocal
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            if t::chip(ui, is_timbre_default(expr), "Neutro").clicked() {
                reset_timbre(expr);
            }
            let airy = expr.breathiness > 6.0 && expr.tension < -1.0;
            if t::chip(ui, airy, "Aireado").clicked() {
                reset_timbre(expr);
                expr.breathiness = 10.0;
                expr.tension = -2.5;
                expr.gender = -0.10;
            }
            let power = expr.tension > 3.0 && expr.energy > 3.0;
            if t::chip(ui, power, "Potente").clicked() {
                reset_timbre(expr);
                expr.tension = 4.5;
                expr.energy = 6.0;
                expr.breathiness = -6.0;
            }
            let deep = expr.gender > 0.25 && expr.tension <= 2.5;
            if t::chip(ui, deep, "Grave").clicked() {
                reset_timbre(expr);
                expr.gender = 0.35;
                expr.tension = 1.5;
            }
            let bright = expr.gender < -0.25;
            if t::chip(ui, bright, "Agudo").clicked() {
                reset_timbre(expr);
                expr.gender = -0.35;
                expr.breathiness = 4.0;
            }
        });
        ui.add_space(4.0);

        timbre_slider(ctx, ui, "Género", &mut expr.gender, -1.0, 1.0, 0.0, "", t::ACCENT, "Desplaza los formantes: negativo más agudo, positivo más grave.");
        timbre_slider(ctx, ui, "Tensión", &mut expr.tension, -10.0, 10.0, 0.0, "", t::ACCENT, "Cambia de voz suave/relajada a tensa/potente.");
        timbre_slider(ctx, ui, "Aire", &mut expr.breathiness, -24.0, 24.0, 0.0, " dB", t::TEAL, "Cantidad de aire/respiración en la voz.");
        timbre_slider(ctx, ui, "Expresividad", &mut expr.expr, 0.0, 2.0, 1.0, "x", t::TEAL, "Intensidad de las inflexiones de pitch.");

        egui::CollapsingHeader::new(egui::RichText::new("Avanzado").size(11.0).color(t::TEXT_DIM))
            .id_salt("timbre_adv")
            .default_open(false)
            .show(ui, |ui| {
                timbre_slider(ctx, ui, "Energía", &mut expr.energy, -24.0, 24.0, 0.0, " dB", t::ACCENT_HI, "Offset de energía vocal.");
                timbre_slider(ctx, ui, "Sonoridad", &mut expr.voicing, -24.0, 24.0, 0.0, " dB", t::ACCENT_HI, "Balance entre componente armónico y ruido.");
                timbre_slider(ctx, ui, "Velocidad", &mut expr.velocity, 0.5, 2.0, 1.0, "x", t::TEAL, "Velocidad de articulación de consonantes.");
            });

        // Acabado del motor: respiraciones, humanización y pulido (por pista).
        ui.add_space(6.0);
        ui.label(egui::RichText::new("ACABADO").size(9.5).color(t::TEXT_FAINT).strong());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            if t::chip(ui, expr.breaths, "Respiraciones")
                .on_hover_text("Respiración automática (120–180 ms) antes de cada frase tras una pausa")
                .clicked()
            {
                expr.breaths = !expr.breaths;
                finish_changed = true;
            }
            if t::chip(ui, expr.humanize, "Humanizar")
                .on_hover_text("Micro-vibrato en notas largas, entrada con scoop y caída de energía al final de frase")
                .clicked()
            {
                expr.humanize = !expr.humanize;
                finish_changed = true;
            }
            if t::chip(ui, expr.polish, "Pulido")
                .on_hover_text("Filtro de graves a 85 Hz, suaviza la estridencia de 5–7 kHz, compresión ligera y una sala mínima")
                .clicked()
            {
                expr.polish = !expr.polish;
                finish_changed = true;
            }
        });

        // Timbre RVC (opcional): convierte la voz de DiffSinger al timbre de un modelo RVC v2.
        if !rvc_models.is_empty() || expr.rvc_model.is_some() {
            ui.add_space(6.0);
            ui.label(egui::RichText::new("TIMBRE RVC").size(9.5).color(t::TEXT_FAINT).strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                if t::chip(ui, expr.rvc_model.is_none(), "Ninguno").on_hover_text("Solo DiffSinger").clicked() && expr.rvc_model.is_some() {
                    expr.rvc_model = None;
                    finish_changed = true;
                }
                for m in rvc_models {
                    let sel = expr.rvc_model.as_deref() == Some(m.as_str());
                    if t::chip(ui, sel, m).on_hover_text("Pasar la voz por este modelo RVC v2 después de DiffSinger").clicked() && !sel {
                        expr.rvc_model = Some(m.clone());
                        finish_changed = true;
                    }
                }
                if let Some(m) = &expr.rvc_model {
                    if !rvc_models.contains(m) {
                        ui.label(egui::RichText::new(format!("«{m}» no está en el motor")).size(11.0).color(t::DANGER));
                    }
                }
            });
            if expr.rvc_model.is_some() {
                timbre_slider(ctx, ui, "Tono RVC", &mut expr.rvc_pitch_shift, -12.0, 12.0, 0.0, " st", t::TEAL, "Transpone el pitch que recibe RVC (semitonos), p. ej. +12 para un modelo de voz aguda. Se aplica al renderizar.");
                expr.rvc_pitch_shift = expr.rvc_pitch_shift.round();
            }
        }
    });
    finish_changed
}

fn mode_color(i: usize) -> Color32 {
    const PALETTE: [Color32; 7] = [
        Color32::from_rgb(0x8b, 0x6c, 0xff), // violeta
        Color32::from_rgb(0x2e, 0xd3, 0xc0), // turquesa
        Color32::from_rgb(0xf4, 0x72, 0xb6), // rosa
        Color32::from_rgb(0xfb, 0x92, 0x3c), // naranja
        Color32::from_rgb(0x38, 0xbd, 0xf8), // azul cielo
        Color32::from_rgb(0xfb, 0x71, 0x85), // coral
        Color32::from_rgb(0xa3, 0xe6, 0x35), // lima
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

    let open = t::section_header(ui, "style_mix", t::Icon::Blend, "Mezcla de estilos", false, |ui| {
        if active && ui.add(t::ghost("Limpiar")).clicked() {
            mix.clear();
        }
    });
    if !open {
        return;
    }

    t::card(ui, |ui| {
        // Barra apilada de proporciones (como el mezclador de voces de ACE Studio)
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
                egui::RichText::new("Arrastra dos o más estilos para mezclar timbres del banco.")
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

/// Icono de altavoz pintado (sustituye a la etiqueta "Volumen" para ahorrar ancho).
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
        ui.painter().add(egui::Shape::line(pts, Stroke::new(1.4, col)));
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
}

/// Botón cuadrado de 32 px con icono vectorial (relleno de acento si `primary`).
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
        (if hov { t::SURFACE_HI } else { Color32::TRANSPARENT }, Stroke::new(1.0, t::BORDER))
    };
    let fill = if enabled { fill } else { fill.gamma_multiply(0.45) };
    p.rect(r, CornerRadius::same(8), fill, stroke, egui::StrokeKind::Inside);
    let col = if !enabled { t::TEXT_FAINT } else if primary || hov { Color32::WHITE } else { t::TEXT_DIM };
    let st = Stroke::new(1.6, col);
    let c = r.center();
    match icon {
        TopIcon::Render | TopIcon::RenderAll => {
            // onda de voz + chispa
            let hs = [0.35f32, 0.75, 1.0, 0.6, 0.3];
            for (i, h) in hs.iter().enumerate() {
                let x = c.x - 6.0 + i as f32 * 3.0;
                let hh = h * 11.0;
                p.line_segment([Pos2::new(x, c.y - hh / 2.0 + 1.5), Pos2::new(x, c.y + hh / 2.0 + 1.5)], Stroke::new(1.8, col));
            }
            let sp = Pos2::new(c.x + 6.5, c.y - 6.5);
            p.line_segment([Pos2::new(sp.x - 3.0, sp.y), Pos2::new(sp.x + 3.0, sp.y)], Stroke::new(1.3, col));
            p.line_segment([Pos2::new(sp.x, sp.y - 3.0), Pos2::new(sp.x, sp.y + 3.0)], Stroke::new(1.3, col));
            if icon == TopIcon::RenderAll {
                // segunda capa: tres puntos debajo = varias voces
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
            p.add(egui::Shape::line(pts, Stroke::new(2.0, col)));
            ui.ctx().request_repaint();
        }
        TopIcon::Export => {
            // flecha hacia abajo + bandeja
            p.line_segment([Pos2::new(c.x, c.y - 7.0), Pos2::new(c.x, c.y + 3.0)], st);
            p.line_segment([Pos2::new(c.x - 4.0, c.y - 1.0), Pos2::new(c.x, c.y + 3.0)], st);
            p.line_segment([Pos2::new(c.x + 4.0, c.y - 1.0), Pos2::new(c.x, c.y + 3.0)], st);
            p.add(egui::Shape::line(
                vec![Pos2::new(c.x - 7.0, c.y + 2.0), Pos2::new(c.x - 7.0, c.y + 7.0), Pos2::new(c.x + 7.0, c.y + 7.0), Pos2::new(c.x + 7.0, c.y + 2.0)],
                st,
            ));
        }
        TopIcon::Record => {
            let dot = if primary { Color32::WHITE } else if enabled { rec_red } else { t::TEXT_FAINT };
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

/// Volumen compacto: altavoz + raíl fino con tirador + lectura en dB.
/// Arrastrar cambia el volumen; doble clic lo vuelve a 0 dB.
fn volume_control(ui: &mut egui::Ui, params: &VsParams, setter: &ParamSetter) {
    let param = &params.gain;
    // lectura dB a la derecha (layout de derecha a izquierda: se añade primero)
    let db = nih_plug::util::gain_to_db(param.value());
    ui.add_sized(Vec2::new(54.0, 20.0), egui::Label::new(
        egui::RichText::new(format!("{:+.1} dB", db)).font(FontId::monospace(11.5)).color(t::TEXT_DIM),
    ));
    let (r, resp) = ui.allocate_exact_size(Vec2::new(110.0, 22.0), Sense::click_and_drag());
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
    // marca de 0 dB
    let zero = param.preview_normalized(param.default_plain_value());
    let zx = rail.left() + rail.width() * zero;
    p.line_segment([Pos2::new(zx, rail.top() - 4.0), Pos2::new(zx, rail.bottom() + 4.0)], Stroke::new(1.0, t::TEXT_FAINT));
    let hov = resp.hovered() || resp.dragged();
    p.circle_filled(Pos2::new(x, rail.center().y), if hov { 7.0 } else { 6.0 }, Color32::WHITE);
    if hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    resp.on_hover_text("Volumen de salida · doble clic: 0 dB");
    speaker_icon(ui);
}

/// Insignia vectorial terracota tipo estrella (Claude).
fn draw_claude_badge(p: &egui::Painter, rect: egui::Rect) {
    p.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(217, 119, 87));
    let c = rect.center();
    let r = rect.width() * 0.32;
    for i in 0..8 {
        let a = i as f32 * std::f32::consts::FRAC_PI_4;
        let dx = a.cos() * r;
        let dy = a.sin() * r;
        p.line_segment([Pos2::new(c.x - dx, c.y - dy), Pos2::new(c.x + dx, c.y + dy)], Stroke::new(1.3, Color32::WHITE));
    }
}

/// Logo de OpenAI Codex: cuadrado redondeado índigo-azul con prompt de terminal `>_`.
fn draw_codex_badge(p: &egui::Painter, rect: egui::Rect) {
    let r = CornerRadius::same(5);
    p.rect_filled(rect, r, Color32::from_rgb(57, 65, 255));
    // Brillo superior-derecho característico de la paleta índigo/azul de Codex
    let glow = egui::Rect::from_min_max(Pos2::new(rect.center().x - 1.0, rect.top()), Pos2::new(rect.right(), rect.center().y + 1.0));
    p.rect_filled(glow, r, Color32::from_rgb(122, 157, 255).gamma_multiply(0.42));
    p.rect_stroke(rect, r, Stroke::new(0.8, Color32::from_rgb(177, 167, 255).gamma_multiply(0.55)), egui::StrokeKind::Inside);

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
    // Guion bajo `_`
    let ux0 = rect.left() + w * 0.54;
    let ux1 = rect.left() + w * 0.79;
    let uy = rect.top() + h * 0.67;
    p.line_segment([Pos2::new(ux0, uy), Pos2::new(ux1, uy)], st);
}

/// Insignia vectorial teal con símbolo de protocolo MCP / HTTP (`</>`).
fn draw_mcp_badge(p: &egui::Painter, rect: egui::Rect) {
    let r = CornerRadius::same(5);
    p.rect_filled(rect, r, Color32::from_rgb(20, 48, 54));
    p.rect_stroke(rect, r, Stroke::new(1.0, t::TEAL.gamma_multiply(0.7)), egui::StrokeKind::Inside);
    let c = rect.center();
    let s = rect.width() * 0.19;
    let st = Stroke::new(1.4, t::TEAL);
    // `<`
    p.line_segment([Pos2::new(c.x - s * 0.9, c.y - s * 0.8), Pos2::new(c.x - s * 1.65, c.y)], st);
    p.line_segment([Pos2::new(c.x - s * 1.65, c.y), Pos2::new(c.x - s * 0.9, c.y + s * 0.8)], st);
    // `/`
    p.line_segment([Pos2::new(c.x + s * 0.25, c.y - s * 0.95), Pos2::new(c.x - s * 0.25, c.y + s * 0.95)], st);
    // `>`
    p.line_segment([Pos2::new(c.x + s * 0.9, c.y - s * 0.8), Pos2::new(c.x + s * 1.65, c.y)], st);
    p.line_segment([Pos2::new(c.x + s * 1.65, c.y), Pos2::new(c.x + s * 0.9, c.y + s * 0.8)], st);
}

/// Botón compacto de estudio "Agentes MCP" coherente con la paleta violeta-teal de VocalSynth.
fn connect_agents_button(ui: &mut egui::Ui) -> egui::Response {
    let desired = Vec2::new(138.0, 30.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let hov = resp.hovered();
    let p = ui.painter();
    let r = CornerRadius::same(8);

    let bg = if hov { Color32::from_rgb(38, 34, 58) } else { t::BG };
    let border = if hov { t::ACCENT_HI } else { t::ACCENT.gamma_multiply(0.7) };
    p.rect_filled(rect, r, bg);
    p.rect_stroke(rect, r, Stroke::new(1.1, border), egui::StrokeKind::Inside);

    // Indicador en vivo (punto teal con halo sutil)
    let dot = Pos2::new(rect.left() + 14.0, rect.center().y);
    p.circle_filled(dot, 6.0, t::TEAL.gamma_multiply(0.18));
    p.circle_filled(dot, 3.2, t::TEAL);

    // Icono compacto de conexión MCP (dos nodos enlazados)
    let n1 = Pos2::new(rect.left() + 27.0, rect.center().y - 3.0);
    let n2 = Pos2::new(rect.left() + 34.0, rect.center().y + 3.0);
    p.line_segment([n1, n2], Stroke::new(1.2, t::ACCENT_HI));
    p.circle_filled(n1, 2.2, t::ACCENT_HI);
    p.circle_stroke(n2, 2.2, Stroke::new(1.2, Color32::WHITE));

    p.text(
        Pos2::new(rect.left() + 43.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        "Agentes MCP",
        FontId::proportional(12.0),
        if hov { Color32::WHITE } else { t::TEXT },
    );
    if hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

fn mcp_cli_install_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/bin/vocalsynth-mcp"))
}

fn is_mcp_cli_installed() -> bool {
    mcp_cli_install_path().is_some_and(|p| p.exists())
}

fn install_mcp_cli() -> anyhow::Result<PathBuf> {
    let dest = mcp_cli_install_path().ok_or_else(|| anyhow::anyhow!("HOME no definido"))?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Busca el helper dentro del bundle .app o en el workspace de desarrollo.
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
        .ok_or_else(|| anyhow::anyhow!("No se encontró el binario vocalsynth-mcp"))?;
    let _ = std::fs::remove_file(&dest);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&src, &dest)?;
    #[cfg(not(unix))]
    std::fs::copy(&src, &dest)?;
    Ok(dest)
}

fn is_recently_copied(st: &Ui, tag: &'static str) -> bool {
    st.copied_tag.is_some_and(|(t, at)| t == tag && at.elapsed() < Duration::from_secs(2))
}

fn copy_with_feedback(ctx: &egui::Context, st: &mut Ui, tag: &'static str, text: &str) {
    ctx.copy_text(text.to_string());
    st.copied_tag = Some((tag, Instant::now()));
    st.ok("Copiado al portapapeles");
}

fn copy_code_card(ui: &mut egui::Ui, ctx: &egui::Context, st: &mut Ui, tag: &'static str, heading: &str, text: &str, btn_label: &str) {
    let copied = is_recently_copied(st, tag);
    egui::Frame::default()
        .fill(t::BG)
        .corner_radius(CornerRadius::same(9))
        .stroke(Stroke::new(1.0, if copied { t::OK } else { t::BORDER }))
        .inner_margin(egui::Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(heading).size(10.0).color(t::TEXT_FAINT).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let fill = if copied { t::OK } else { t::ACCENT };
                    let label = if copied { "Copiado" } else { btn_label };
                    let btn = egui::Button::new(egui::RichText::new(label).size(11.0).color(Color32::WHITE).strong())
                        .fill(fill)
                        .corner_radius(CornerRadius::same(6))
                        .min_size(Vec2::new(72.0, 22.0));
                    if ui.add(btn).clicked() {
                        copy_with_feedback(ctx, st, tag, text);
                    }
                });
            });
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(egui::RichText::new(text).font(FontId::monospace(11.5)).color(t::TEAL))
                    .truncate(),
            );
        });
}

fn copy_prompt_chip(ui: &mut egui::Ui, ctx: &egui::Context, st: &mut Ui, tag: &'static str, badge: &str, prompt: &str) {
    let copied = is_recently_copied(st, tag);
    let desired = Vec2::new(ui.available_width(), 34.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let hov = resp.hovered();
    let p = ui.painter();
    let fill = if hov { t::SURFACE_HI } else { t::SURFACE };
    let border = if copied {
        t::OK
    } else if hov {
        t::ACCENT_HI
    } else {
        t::BORDER
    };
    p.rect_filled(rect, CornerRadius::same(8), fill);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0, border), egui::StrokeKind::Inside);

    // Etiqueta corta tipo cápsula a la izquierda
    let pill = egui::Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.center().y - 9.0), Vec2::new(66.0, 18.0));
    p.rect_filled(pill, CornerRadius::same(5), t::ACCENT.gamma_multiply(0.24));
    p.text(pill.center(), egui::Align2::CENTER_CENTER, badge, FontId::proportional(10.0), t::ACCENT_HI);

    let text_rect = egui::Rect::from_min_max(Pos2::new(pill.right() + 8.0, rect.top()), Pos2::new(rect.right() - 56.0, rect.bottom()));
    p.with_clip_rect(text_rect).text(
        Pos2::new(text_rect.left(), rect.center().y),
        egui::Align2::LEFT_CENTER,
        prompt,
        FontId::proportional(11.5),
        t::TEXT,
    );

    let status_txt = if copied { "Copiado" } else { "Copiar" };
    let status_col = if copied {
        t::OK
    } else if hov {
        Color32::WHITE
    } else {
        t::TEXT_FAINT
    };
    p.text(
        Pos2::new(rect.right() - 10.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        status_txt,
        FontId::proportional(10.5),
        status_col,
    );
    if hov {
        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.clicked() {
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

/// Panel de estudio "Puente MCP · VocalSynth" (layout propio de 2 columnas).
fn agents_modal(ctx: &egui::Context, st: &mut Ui, bridge: &Bridge) {
    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        st.show_agents = false;
        return;
    }
    let mcp_url = bridge.mcp_url();
    let installed = is_mcp_cli_installed();

    egui::Window::new("Puente MCP · VocalSynth")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .min_width(640.0)
        .max_width(640.0)
        .frame(
            egui::Frame::default()
                .fill(t::PANEL)
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::new(1.0, t::ACCENT.gamma_multiply(0.55)))
                .inner_margin(egui::Margin::same(16))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 14],
                    blur: 36,
                    spread: 2,
                    color: Color32::from_black_alpha(190),
                }),
        )
        .show(ctx, |ui| {
            // Cabecera propia de VocalSynth
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(egui::RichText::new("Puente MCP · VocalSynth").size(15.0).strong().color(Color32::WHITE));
                    ui.label(
                        egui::RichText::new("Control directo de notas, letra, armonías, expresión y render desde tu agente")
                            .size(11.0)
                            .color(t::TEXT_DIM),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Botón cerrar
                    let (r, resp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
                    let c = r.center();
                    let col = if resp.hovered() { Color32::WHITE } else { t::TEXT_DIM };
                    if resp.hovered() {
                        ui.painter().rect_filled(r, CornerRadius::same(6), t::SURFACE_HI);
                    }
                    ui.painter().line_segment([Pos2::new(c.x - 4.5, c.y - 4.5), Pos2::new(c.x + 4.5, c.y + 4.5)], Stroke::new(1.5, col));
                    ui.painter().line_segment([Pos2::new(c.x + 4.5, c.y - 4.5), Pos2::new(c.x - 4.5, c.y + 4.5)], Stroke::new(1.5, col));
                    if resp.clicked() {
                        st.show_agents = false;
                    }
                    ui.add_space(6.0);
                    // Cápsula de estado en vivo
                    egui::Frame::default()
                        .fill(t::BG)
                        .corner_radius(CornerRadius::same(12))
                        .stroke(Stroke::new(1.0, t::TEAL.gamma_multiply(0.45)))
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (dr, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.2, t::TEAL);
                                ui.label(egui::RichText::new("Activo · 20 tools").size(10.5).color(t::TEAL));
                            });
                        });
                });
            });

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(12.0);

            // Cuerpo de 2 columnas: selector lateral + configuración y prompts
            ui.horizontal_top(|ui| {
                // Columna izquierda: lista de agentes + estado del binario CLI
                egui::Frame::default()
                    .fill(t::BG)
                    .corner_radius(CornerRadius::same(10))
                    .stroke(Stroke::new(1.0, t::BORDER))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(166.0);
                        ui.label(egui::RichText::new("CLIENTES").size(9.5).color(t::TEXT_FAINT).strong());
                        ui.add_space(6.0);
                        if agent_sidebar_item(ui, "Codex", "OpenAI CLI / App", st.agent_tab == AgentTab::Codex, "codex").clicked() {
                            st.agent_tab = AgentTab::Codex;
                        }
                        ui.add_space(4.0);
                        if agent_sidebar_item(ui, "Claude", "Code / Desktop", st.agent_tab == AgentTab::Claude, "claude").clicked() {
                            st.agent_tab = AgentTab::Claude;
                        }
                        ui.add_space(4.0);
                        if agent_sidebar_item(ui, "Antigravity / Otros", "Stdio o HTTP MCP", st.agent_tab == AgentTab::Other, "mcp").clicked() {
                            st.agent_tab = AgentTab::Other;
                        }
                        ui.add_space(16.0);
                        ui.separator();
                        ui.add_space(8.0);
                        ui.label(egui::RichText::new("BINARIO STDIO").size(9.5).color(t::TEXT_FAINT).strong());
                        ui.add_space(4.0);
                        if installed {
                            ui.horizontal(|ui| {
                                let (dr, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.2, t::OK);
                                ui.label(egui::RichText::new("vocalsynth-mcp listo").size(10.5).color(t::OK));
                            });
                        } else if ui
                            .add_sized(
                                [ui.available_width(), 26.0],
                                egui::Button::new(egui::RichText::new("Instalar vocalsynth-mcp").size(11.0).color(Color32::WHITE))
                                    .fill(t::ACCENT)
                                    .corner_radius(CornerRadius::same(6)),
                            )
                            .clicked()
                        {
                            match install_mcp_cli() {
                                Ok(p) => st.ok(format!("Comando instalado en {}", p.display())),
                                Err(e) => st.fail(format!("No se pudo instalar: {e:#}")),
                            }
                        }
                    });

                ui.add_space(12.0);

                // Columna derecha: conexión + prompts rápidos
                ui.vertical(|ui| {
                    ui.set_width(420.0);
                    let snippet = r#"{"mcpServers":{"vocalsynth":{"command":"vocalsynth-mcp"}}}"#;
                    match st.agent_tab {
                        AgentTab::Codex => {
                            copy_code_card(
                                ui,
                                ctx,
                                st,
                                "codex_cmd",
                                "COMANDO CODEX CLI",
                                "codex mcp add vocalsynth -- vocalsynth-mcp",
                                "Copiar",
                            );
                            ui.add_space(8.0);
                            copy_code_card(
                                ui,
                                ctx,
                                st,
                                "codex_url",
                                "STREAMABLE HTTP MCP (SIN BINARIO)",
                                &mcp_url,
                                "Copiar URL",
                            );
                        }
                        AgentTab::Claude => {
                            copy_code_card(
                                ui,
                                ctx,
                                st,
                                "claude_cmd",
                                "CLAUDE CODE CLI",
                                "claude mcp add vocalsynth -- vocalsynth-mcp",
                                "Copiar",
                            );
                            ui.add_space(8.0);
                            copy_code_card(
                                ui,
                                ctx,
                                st,
                                "claude_json",
                                "CLAUDE DESKTOP (claude_desktop_config.json)",
                                snippet,
                                "Copiar JSON",
                            );
                        }
                        AgentTab::Other => {
                            copy_code_card(
                                ui,
                                ctx,
                                st,
                                "other_json",
                                "STDIO MCP (ANTIGRAVITY / CURSOR / WINDSURF)",
                                snippet,
                                "Copiar JSON",
                            );
                            ui.add_space(8.0);
                            copy_code_card(
                                ui,
                                ctx,
                                st,
                                "other_url",
                                "STREAMABLE HTTP MCP (URL DIRECTA)",
                                &mcp_url,
                                "Copiar URL",
                            );
                        }
                    }

                    ui.add_space(12.0);
                    ui.label(egui::RichText::new("PROMPTS RÁPIDOS").size(10.0).color(t::TEXT_FAINT).strong());
                    ui.add_space(6.0);
                    copy_prompt_chip(
                        ui,
                        ctx,
                        st,
                        "p1",
                        "Armonías",
                        "Crea una línea vocal en Do menor a 110 BPM y 2 armonías.",
                    );
                    ui.add_space(5.0);
                    copy_prompt_chip(
                        ui,
                        ctx,
                        st,
                        "p2",
                        "Letra + Expr",
                        "Genera letra en español, suaviza el aire y añade vibrato.",
                    );
                    ui.add_space(5.0);
                    copy_prompt_chip(
                        ui,
                        ctx,
                        st,
                        "p3",
                        "Coro WAV",
                        "Crea un coro estéreo L/R, renderiza todas las voces y exporta WAV.",
                    );
                });
            });
        });
}

#[cfg(test)]
mod rec_tests {
    use super::assign_lane;
    use std::collections::HashMap;

    #[test]
    fn melodia_ligada_va_toda_a_la_voz_principal() {
        let mut held = HashMap::new();
        assign_lane(&mut held, 60, 0.0, 0.06);
        assign_lane(&mut held, 62, 0.2, 0.06); // pulsada antes de soltar la anterior
        assign_lane(&mut held, 64, 0.4, 0.06);
        assert!(held.values().all(|h| h.1 == 0), "{held:?}");
    }

    #[test]
    fn acorde_de_aguda_a_grave() {
        let mut held = HashMap::new();
        assign_lane(&mut held, 60, 0.00, 0.06);
        assign_lane(&mut held, 67, 0.02, 0.06);
        assign_lane(&mut held, 64, 0.03, 0.06);
        assert_eq!((held[&67].1, held[&64].1, held[&60].1), (0, 1, 2));
    }
}
