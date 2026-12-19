//! Local HTTP remote-control bridge for agents (MCP / CLI) on `127.0.0.1`.
//!
//! Starts on a background thread when the app/plugin runs, writes the URL and a
//! random token to `~/.config/vocalsynth/bridge.json` (mode 600), and exposes
//! full project control with concurrency guardrails (`revision` / `If-Match`
//! and `busy` state).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::Deserialize;
use serde_json::{json, Value};
use vocalsynth_shared::api::{CurvePoint, Curves, LyricsRequest, NoteExpr, Voice};
use vocalsynth_shared::http::{api_key, EngineClient};
use vocalsynth_shared::midi::{self, MidiNote};
use vocalsynth_shared::song::{lyrics_to_lines, note_to_midi};

use crate::state::{NoteS, SongState};

/// Async commands queued by the bridge to run on the UI thread.
pub enum BridgeCmd {
    RenderAll,
    RenderTrack(usize),
    Play(Option<f32>),
    Stop,
    ClearAudio,
    ExportWav(PathBuf),
}

pub struct Bridge {
    pub song: Arc<Mutex<SongState>>,
    pub voices: Mutex<Vec<Voice>>,
    pub cmds: Mutex<Vec<BridgeCmd>>,
    pub revision: AtomicU64,
    pub busy: AtomicBool,
    pub port: AtomicU64,
}

impl Bridge {
    pub fn start(song: Arc<Mutex<SongState>>) -> Arc<Self> {
        let bridge = Arc::new(Self {
            song,
            voices: Mutex::new(Vec::new()),
            cmds: Mutex::new(Vec::new()),
            revision: AtomicU64::new(1),
            busy: AtomicBool::new(false),
            port: AtomicU64::new(0),
        });
        let b = bridge.clone();
        std::thread::spawn(move || run_server(b));
        bridge
    }

    pub fn url(&self) -> String {
        let p = self.port.load(Ordering::Acquire);
        let p = if p == 0 { 8085 } else { p };
        format!("http://127.0.0.1:{p}")
    }

    pub fn mcp_url(&self) -> String {
        format!("{}/mcp", self.url())
    }

    pub fn push_cmd(&self, cmd: BridgeCmd) {
        self.cmds.lock().unwrap().push(cmd);
    }

    pub fn take_cmds(&self) -> Vec<BridgeCmd> {
        std::mem::take(&mut *self.cmds.lock().unwrap())
    }
}

fn gen_token() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let mixed = nanos.wrapping_mul(6364136223846793005).wrapping_add(pid ^ 0x9e3779b97f4a7c15);
    format!("{mixed:032x}")
}

fn bridge_config_path() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|h| Path::new(&h).join(".config/vocalsynth/bridge.json"))
}

fn write_bridge_config(port: u16, token: &str) {
    let Some(path) = bridge_config_path() else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let body = json!({
        "url": format!("http://127.0.0.1:{port}"),
        "token": token,
    });
    if std::fs::write(&path, serde_json::to_string_pretty(&body).unwrap_or_default()).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
    }
}

fn run_server(bridge: Arc<Bridge>) {
    let listener = TcpListener::bind("127.0.0.1:8085").or_else(|_| TcpListener::bind("127.0.0.1:0"));
    let Ok(listener) = listener else { return };
    let Ok(addr) = listener.local_addr() else { return };
    bridge.port.store(addr.port() as u64, Ordering::Release);
    let token = gen_token();
    write_bridge_config(addr.port(), &token);

    for stream in listener.incoming().flatten() {
        let _ = handle_conn(stream, &bridge, &token);
    }
}

fn is_local_origin(origin: &str) -> bool {
    let o = origin.trim().to_ascii_lowercase();
    o.starts_with("http://127.0.0.1") || o.starts_with("http://localhost")
}

fn handle_conn(mut stream: TcpStream, bridge: &Bridge, expected_token: &str) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return send_json(&mut stream, 400, &json!({"error": "bad request"}));
    }
    let (method, path) = (parts[0], parts[1].split('?').next().unwrap_or(parts[1]));

    let mut content_len: usize = 0;
    let mut auth_ok = false;
    let mut origin: Option<String> = None;
    let mut if_match: Option<u64> = None;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            match k.as_str() {
                "content-length" => content_len = v.parse().unwrap_or(0).min(4 * 1024 * 1024),
                "authorization" => {
                    if let Some(tok) = v.strip_prefix("Bearer ") {
                        auth_ok = tok == expected_token;
                    }
                }
                "origin" => origin = Some(v.to_string()),
                "if-match" => if_match = v.trim_matches('"').parse().ok(),
                _ => {}
            }
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    // Direct Streamable HTTP MCP endpoint at `POST /mcp` (loopback only; blocks external Origin).
    if path == "/mcp" {
        if let Some(ref orig) = origin {
            if !is_local_origin(orig) {
                return send_json(&mut stream, 403, &json!({"error": "forbidden origin"}));
            }
        }
        if method == "POST" {
            return match handle_mcp_rpc(&body, bridge) {
                Some(resp) => send_json(&mut stream, 200, &resp),
                None => send_empty(&mut stream, 202),
            };
        }
        return send_json(&mut stream, 405, &json!({"error": "use POST /mcp with JSON-RPC 2.0"}));
    }

    if !auth_ok {
        return send_json(&mut stream, 401, &json!({"error": "unauthorized"}));
    }

    if let Some(expected_rev) = if_match {
        let cur = bridge.revision.load(Ordering::Acquire);
        if cur != expected_rev {
            return send_json(&mut stream, 412, &json!({"error": "revision mismatch", "revision": cur}));
        }
    }

    let (status, resp) = dispatch(method, path, &body, bridge);
    send_json(&mut stream, status, &resp)
}

fn parse_midi_val(val: &Value) -> Option<u8> {
    if let Some(n) = val.as_u64() {
        return (n <= 127).then_some(n as u8);
    }
    if let Some(s) = val.as_str() {
        return note_to_midi(s).ok();
    }
    None
}

fn dispatch(method: &str, path: &str, body: &[u8], bridge: &Bridge) -> (u16, Value) {
    match (method, path) {
        ("GET", "/v1/status") => {
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let tracks: Vec<Value> = s
                .tracks
                .iter()
                .enumerate()
                .map(|(i, tr)| {
                    json!({
                        "index": i,
                        "id": tr.id,
                        "name": tr.name,
                        "voice": tr.voice,
                        "language": tr.language,
                        "notes": tr.notes.len(),
                        "lyrics": tr.lyrics,
                        "volume": tr.volume,
                        "pan": tr.pan,
                        "muted": tr.muted,
                        "solo": tr.solo,
                        "expression": tr.expression,
                    })
                })
                .collect();
            (
                200,
                json!({
                    "project": s.project_name(),
                    "project_path": s.project_path.as_ref().map(|p| p.display().to_string()),
                    "bpm": s.bpm,
                    "key": s.key,
                    "active_track": s.active_track,
                    "busy": bridge.busy.load(Ordering::Acquire),
                    "revision": bridge.revision.load(Ordering::Acquire),
                    "tracks": tracks,
                }),
            )
        }
        ("GET", "/v1/voices") => {
            let cached = bridge.voices.lock().unwrap().clone();
            let list: Vec<Value> = cached
                .into_iter()
                .map(|v| {
                    json!({
                        "id": v.id,
                        "name": v.name,
                        "language": v.language,
                        "languages": v.languages,
                        "modes": v.modes,
                    })
                })
                .collect();
            (200, json!({ "voices": list }))
        }
        ("POST", "/v1/project/new") => {
            #[derive(Deserialize, Default)]
            struct Req {
                bpm: Option<f64>,
                voice: Option<String>,
                language: Option<String>,
            }
            let req = serde_json::from_slice::<Req>(body).unwrap_or_default();
            let default_voice = req
                .voice
                .or_else(|| bridge.voices.lock().unwrap().first().map(|v| v.id.clone()))
                .unwrap_or_default();
            let mut s = bridge.song.lock().unwrap();
            s.reset_new(default_voice);
            if let Some(bpm) = req.bpm.filter(|b| b.is_finite() && (40.0..=250.0).contains(b)) {
                s.bpm = bpm;
            }
            if let Some(l) = req.language.filter(|l| matches!(l.as_str(), "en" | "es")) {
                s.tracks[0].language = l;
            }
            bridge.push_cmd(BridgeCmd::ClearAudio);
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"project": s.project_name(), "bpm": s.bpm, "revision": rev}))
        }
        ("POST", "/v1/project/open") => {
            #[derive(Deserialize)]
            struct Req {
                path: String,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "missing path"}));
            };
            match SongState::load_from_file(Path::new(&req.path)) {
                Ok(mut loaded) => {
                    let mut s = bridge.song.lock().unwrap();
                    if loaded.engine_url.trim().is_empty() {
                        loaded.engine_url = s.engine_url.clone();
                    }
                    let name = loaded.project_name();
                    let n = loaded.tracks.len();
                    *s = loaded;
                    bridge.push_cmd(BridgeCmd::ClearAudio);
                    let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
                    (200, json!({"project": name, "tracks": n, "revision": rev}))
                }
                Err(e) => (400, json!({"error": format!("{e:#}")})),
            }
        }
        ("POST", "/v1/project/save") => {
            #[derive(Deserialize, Default)]
            struct Req {
                path: Option<String>,
            }
            let req = serde_json::from_slice::<Req>(body).unwrap_or_default();
            let mut s = bridge.song.lock().unwrap();
            let target = req.path.map(PathBuf::from).or_else(|| s.project_path.clone());
            match target {
                Some(p) => {
                    let p = if p.extension().is_none() { p.with_extension("vsp") } else { p };
                    match s.save_to_file(&p) {
                        Ok(()) => (200, json!({"saved": p.display().to_string()})),
                        Err(e) => (500, json!({"error": format!("{e:#}")})),
                    }
                }
                None => (400, json!({"error": "missing path for unsaved project"})),
            }
        }
        ("POST", "/v1/project/bpm") => {
            #[derive(Deserialize)]
            struct Req {
                bpm: f64,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "missing bpm"}));
            };
            if !req.bpm.is_finite() || !(40.0..=250.0).contains(&req.bpm) {
                return (400, json!({"error": "bpm must be 40..=250"}));
            }
            let mut s = bridge.song.lock().unwrap();
            s.bpm = req.bpm;
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"bpm": s.bpm, "revision": rev}))
        }
        ("POST", "/v1/tracks") => {
            #[derive(Deserialize, Default)]
            struct Req {
                name: Option<String>,
                voice: Option<String>,
                language: Option<String>,
                duplicate_from: Option<usize>,
                #[serde(default)]
                semitones: i8,
                #[serde(default)]
                pan: f32,
                #[serde(default)]
                gender_delta: f32,
                #[serde(default)]
                choir_lr: bool,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let mut added = Vec::new();
            if req.choir_lr {
                let src = req.duplicate_from.unwrap_or(s.active_track);
                let l = s.duplicate_track_transposed(src, 0, "Choir L", -0.65, -0.12);
                s.tracks[l].expression.breathiness = (s.tracks[l].expression.breathiness + 4.0).clamp(-24.0, 24.0);
                let r = s.duplicate_track_transposed(src, 0, "Choir R", 0.65, 0.12);
                s.tracks[r].expression.breathiness = (s.tracks[r].expression.breathiness + 4.0).clamp(-24.0, 24.0);
                added.push(l);
                added.push(r);
            } else if let Some(src) = req.duplicate_from {
                let name = req.name.unwrap_or_else(|| format!("Harmony {:+}", req.semitones));
                added.push(s.duplicate_track_transposed(src, req.semitones, name, req.pan, req.gender_delta));
            } else {
                let name = req.name.unwrap_or_else(|| format!("Voice {}", s.tracks.len() + 1));
                let voice = req.voice.unwrap_or_else(|| s.active().voice.clone());
                let idx = s.add_track(name, voice);
                if let Some(lang) = req.language.filter(|l| matches!(l.as_str(), "en" | "es")) {
                    s.tracks[idx].language = lang;
                }
                added.push(idx);
            }
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"tracks": added, "active_track": s.active_track, "revision": rev}))
        }
        ("POST", "/v1/tracks/delete") => {
            #[derive(Deserialize)]
            struct Req {
                track: usize,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "missing track index"}));
            };
            let mut s = bridge.song.lock().unwrap();
            match s.remove_track(req.track) {
                Some(_) => {
                    let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
                    (200, json!({"deleted": req.track, "tracks": s.tracks.len(), "revision": rev}))
                }
                None => (400, json!({"error": "cannot delete track (out of range or only 1 track left)"})),
            }
        }
        ("POST", "/v1/tracks/mix") => {
            #[derive(Deserialize)]
            struct Req {
                track: Option<usize>,
                name: Option<String>,
                volume: Option<f32>,
                pan: Option<f32>,
                muted: Option<bool>,
                solo: Option<bool>,
                select: Option<bool>,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let tidx = req.track.unwrap_or(s.active_track).min(s.tracks.len() - 1);
            if req.select == Some(true) {
                s.active_track = tidx;
            }
            let tr = &mut s.tracks[tidx];
            if let Some(n) = req.name {
                tr.name = n;
            }
            if let Some(v) = req.volume {
                tr.volume = v.clamp(0.0, 1.5);
            }
            if let Some(p) = req.pan {
                tr.pan = p.clamp(-1.0, 1.0);
            }
            if let Some(m) = req.muted {
                tr.muted = m;
            }
            if let Some(so) = req.solo {
                tr.solo = so;
            }
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"track": tidx, "revision": rev}))
        }
        ("POST", "/v1/tracks/notes") => {
            #[derive(Deserialize)]
            struct InNote {
                start: Option<f64>,
                duration: Option<f64>,
                start_beat: Option<f64>,
                duration_beats: Option<f64>,
                midi: Value,
                #[serde(default)]
                lyric: String,
                #[serde(default)]
                expr: NoteExpr,
            }
            #[derive(Deserialize)]
            struct Req {
                track: Option<usize>,
                language: Option<String>,
                notes: Vec<InNote>,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let tidx = req.track.unwrap_or(s.active_track).min(s.tracks.len() - 1);
            let spb = 60.0 / s.bpm.max(1.0);
            let mut pairs: Vec<(NoteS, String)> = Vec::with_capacity(req.notes.len());
            for n in &req.notes {
                let Some(midi) = parse_midi_val(&n.midi) else {
                    return (400, json!({"error": format!("invalid MIDI note: {}", n.midi)}));
                };
                let start = n.start.or_else(|| n.start_beat.map(|b| b * spb)).unwrap_or(0.0).max(0.0);
                let duration = n.duration.or_else(|| n.duration_beats.map(|b| b * spb)).unwrap_or(spb).max(0.05);
                let tok = if n.lyric.trim().is_empty() { "la".to_string() } else { n.lyric.trim().to_string() };
                pairs.push((NoteS { start, duration, midi, expr: n.expr }, tok));
            }
            pairs.sort_by(|a, b| a.0.start.total_cmp(&b.0.start));
            let notes: Vec<NoteS> = pairs.iter().map(|(n, _)| *n).collect();
            let toks: Vec<String> = pairs.into_iter().map(|(_, t)| t).collect();
            s.close_gaps = false;
            s.tracks[tidx].notes = notes;
            if let Some(lang) = req.language.filter(|l| matches!(l.as_str(), "en" | "es")) {
                s.tracks[tidx].language = lang;
            }
            let mel = s.track_melody(tidx);
            if toks.len() == mel.len() {
                s.tracks[tidx].lyrics = lyrics_to_lines(&mel, &toks);
            }
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"track": tidx, "notes": mel.len(), "revision": rev}))
        }
        ("POST", "/v1/tracks/note_expr") => {
            #[derive(Deserialize)]
            struct Req {
                track: Option<usize>,
                note_index: usize,
                lyric: Option<String>,
                expr: Option<NoteExpr>,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let tidx = req.track.unwrap_or(s.active_track).min(s.tracks.len() - 1);
            let prev = s.active_track;
            s.active_track = tidx;
            if let Some(e) = req.expr {
                s.set_note_expr(req.note_index, e);
            }
            if let Some(w) = req.lyric {
                let mel = s.track_melody(tidx);
                if req.note_index < mel.len() {
                    let mut toks: Vec<String> = s.tracks[tidx].lyrics.split_whitespace().map(str::to_string).collect();
                    toks.resize(mel.len(), "la".into());
                    toks[req.note_index] = w.trim().to_string();
                    s.tracks[tidx].lyrics = lyrics_to_lines(&mel, &toks);
                }
            }
            s.active_track = prev;
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"track": tidx, "note_index": req.note_index, "revision": rev}))
        }
        ("POST", "/v1/tracks/expression") => {
            #[derive(Deserialize)]
            struct Req {
                track: Option<usize>,
                voice: Option<String>,
                language: Option<String>,
                gender: Option<f32>,
                tension: Option<f32>,
                breathiness: Option<f32>,
                voicing: Option<f32>,
                energy: Option<f32>,
                velocity: Option<f32>,
                expr: Option<f32>,
                speaker_mix: Option<HashMap<String, f32>>,
                rvc_model: Option<Option<String>>,
                rvc_pitch_shift: Option<f32>,
                volume: Option<f32>,
                pan: Option<f32>,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let tidx = req.track.unwrap_or(s.active_track).min(s.tracks.len() - 1);
            let tr = &mut s.tracks[tidx];
            if let Some(v) = req.voice {
                tr.voice = v;
            }
            if let Some(l) = req.language.filter(|l| matches!(l.as_str(), "en" | "es")) {
                tr.language = l;
            }
            if let Some(g) = req.gender {
                tr.expression.gender = g.clamp(-1.0, 1.0);
            }
            if let Some(t) = req.tension {
                tr.expression.tension = t.clamp(-10.0, 10.0);
            }
            if let Some(b) = req.breathiness {
                tr.expression.breathiness = b.clamp(-48.0, 48.0);
            }
            if let Some(vo) = req.voicing {
                tr.expression.voicing = vo.clamp(-48.0, 48.0);
            }
            if let Some(e) = req.energy {
                tr.expression.energy = e.clamp(-48.0, 48.0);
            }
            if let Some(vel) = req.velocity {
                tr.expression.velocity = vel.clamp(0.25, 4.0);
            }
            if let Some(ex) = req.expr {
                tr.expression.expr = ex.clamp(0.0, 2.0);
            }
            if let Some(mix) = req.speaker_mix {
                tr.expression.speaker_mix = mix;
            }
            if let Some(rvc) = req.rvc_model {
                tr.expression.rvc_model = rvc;
            }
            if let Some(ps) = req.rvc_pitch_shift {
                tr.expression.rvc_pitch_shift = ps.clamp(-24.0, 24.0);
            }
            if let Some(vol) = req.volume {
                tr.volume = vol.clamp(0.0, 1.5);
            }
            if let Some(p) = req.pan {
                tr.pan = p.clamp(-1.0, 1.0);
            }
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"track": tidx, "revision": rev}))
        }
        ("POST", "/v1/tracks/curves") => {
            #[derive(Deserialize)]
            struct Req {
                track: Option<usize>,
                pitch_cents: Option<Vec<CurvePoint>>,
                breathiness: Option<Vec<CurvePoint>>,
                energy: Option<Vec<CurvePoint>>,
                tension: Option<Vec<CurvePoint>>,
                #[serde(default)]
                clear: bool,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let mut s = bridge.song.lock().unwrap();
            s.ensure_tracks();
            let tidx = req.track.unwrap_or(s.active_track).min(s.tracks.len() - 1);
            if req.clear {
                // imported vocal pitch contour is not cleared from here
                let pitch_abs = std::mem::take(&mut s.tracks[tidx].curves.pitch_abs);
                s.tracks[tidx].curves = Curves { pitch_abs, ..Curves::default() };
            }
            if let Some(p) = req.pitch_cents {
                s.tracks[tidx].curves.pitch_cents = p;
            }
            if let Some(b) = req.breathiness {
                s.tracks[tidx].curves.breathiness = b;
            }
            if let Some(e) = req.energy {
                s.tracks[tidx].curves.energy = e;
            }
            if let Some(t) = req.tension {
                s.tracks[tidx].curves.tension = t;
            }
            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
            (200, json!({"track": tidx, "revision": rev}))
        }
        ("POST", "/v1/lyrics/generate") => {
            #[derive(Deserialize)]
            struct Req {
                track: Option<usize>,
                style: String,
                #[serde(default)]
                theme: String,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "invalid json"}));
            };
            let (url, voice, mel, chords, bpm, tidx) = {
                let mut s = bridge.song.lock().unwrap();
                s.ensure_tracks();
                let tidx = req.track.unwrap_or(s.active_track).min(s.tracks.len() - 1);
                (s.engine_url.clone(), s.tracks[tidx].voice.clone(), s.track_melody(tidx), s.chord_notes(), s.bpm, tidx)
            };
            if mel.is_empty() {
                return (400, json!({"error": "track has no notes"}));
            }
            let lreq = LyricsRequest {
                voice,
                notes: vocalsynth_shared::api::plain(&mel),
                chords: vocalsynth_shared::api::plain(&chords),
                style: req.style,
                theme: req.theme,
                tempo: bpm as f32,
            };
            let res = api_key().and_then(|k| EngineClient::new(&url, k).lyrics(&lreq));
            match res {
                Ok(r) => {
                    let mut s = bridge.song.lock().unwrap();
                    if tidx < s.tracks.len() {
                        s.tracks[tidx].lyrics = lyrics_to_lines(&mel, &r.lyrics);
                    }
                    s.key = r.key.clone();
                    s.chord_spans = r.chords.iter().map(|c| (c.start, c.end, c.name.clone())).collect();
                    let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
                    (200, json!({"track": tidx, "key": r.key, "lyrics": r.lyrics, "revision": rev}))
                }
                Err(e) => (502, json!({"error": format!("{e:#}")})),
            }
        }
        ("POST", "/v1/midi/import") => {
            #[derive(Deserialize)]
            struct Req {
                path: String,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "missing path"}));
            };
            match std::fs::read(&req.path).map_err(anyhow::Error::from).and_then(|b| midi::read(&b)) {
                Ok(m) => {
                    let mut s = bridge.song.lock().unwrap();
                    match s.set_midi(&req.path, &m) {
                        Ok(()) => {
                            let rev = bridge.revision.fetch_add(1, Ordering::AcqRel) + 1;
                            (200, json!({"parts": m.parts.len(), "bpm": m.tempo_bpm, "revision": rev}))
                        }
                        Err(e) => (400, json!({"error": format!("{e:#}")})),
                    }
                }
                Err(e) => (400, json!({"error": format!("{e:#}")})),
            }
        }
        ("POST", "/v1/midi/export") => {
            #[derive(Deserialize)]
            struct Req {
                path: String,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "missing path"}));
            };
            let s = bridge.song.lock().unwrap();
            let mut owned: Vec<(String, Vec<MidiNote>, Vec<String>)> = Vec::new();
            for (i, tr) in s.tracks.iter().enumerate() {
                let mel = s.track_melody(i);
                let mut toks: Vec<String> = tr.lyrics.split_whitespace().map(str::to_string).collect();
                let no_lyrics = toks.is_empty();
                toks.resize(mel.len(), "la".into());
                let (mel, _, toks) = crate::state::visible_only(&mel, &s.track_exprs(i), &toks);
                let toks = if no_lyrics { Vec::new() } else { toks };
                if mel.is_empty() {
                    continue;
                }
                owned.push((tr.name.clone(), mel, toks));
            }
            let refs: Vec<(&str, &[MidiNote], &[String])> =
                owned.iter().map(|(n, m, l)| (n.as_str(), m.as_slice(), l.as_slice())).collect();
            let p = PathBuf::from(&req.path);
            let p = if p.extension().is_none() { p.with_extension("mid") } else { p };
            match midi::write_smf(s.bpm, &refs).and_then(|b| std::fs::write(&p, b).map_err(anyhow::Error::from)) {
                Ok(()) => (200, json!({"exported": p.display().to_string(), "tracks": owned.len()})),
                Err(e) => (500, json!({"error": format!("{e:#}")})),
            }
        }
        ("POST", "/v1/wav/export") => {
            #[derive(Deserialize)]
            struct Req {
                path: String,
            }
            let Ok(req) = serde_json::from_slice::<Req>(body) else {
                return (400, json!({"error": "missing path"}));
            };
            bridge.push_cmd(BridgeCmd::ExportWav(PathBuf::from(&req.path)));
            (202, json!({"queued": true, "path": req.path}))
        }
        ("POST", "/v1/render") => {
            #[derive(Deserialize, Default)]
            struct Req {
                track: Option<usize>,
            }
            let req = serde_json::from_slice::<Req>(body).unwrap_or_default();
            match req.track {
                Some(idx) => bridge.push_cmd(BridgeCmd::RenderTrack(idx)),
                None => bridge.push_cmd(BridgeCmd::RenderAll),
            }
            (202, json!({"queued": true, "revision": bridge.revision.load(Ordering::Acquire)}))
        }
        ("POST", "/v1/transport/play") => {
            #[derive(Deserialize, Default)]
            struct Req {
                seek_s: Option<f32>,
            }
            let req = serde_json::from_slice::<Req>(body).unwrap_or_default();
            bridge.push_cmd(BridgeCmd::Play(req.seek_s));
            (200, json!({"playing": true}))
        }
        ("POST", "/v1/transport/stop") => {
            bridge.push_cmd(BridgeCmd::Stop);
            (200, json!({"playing": false}))
        }
        _ => (404, json!({"error": "not found"})),
    }
}

fn send_empty(stream: &mut TcpStream, status: u16) -> std::io::Result<()> {
    let reason = if status == 202 { "Accepted" } else { "No Content" };
    let resp = format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    stream.write_all(resp.as_bytes())
}

fn send_json(stream: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
    let body = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    let reason = match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        412 => "Precondition Failed",
        502 => "Bad Gateway",
        _ => "Internal Server Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())
}

fn mcp_tool(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    let mut schema = json!({ "type": "object", "properties": properties });
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    json!({
        "name": name,
        "description": description,
        "inputSchema": schema,
    })
}

fn mcp_tools_list() -> Value {
    let tools = vec![
        mcp_tool("vocalsynth_status", "Returns the full VocalSynth project state: BPM, key, active track, revision, busy state, and track details.", json!({}), &[]),
        mcp_tool("vocalsynth_list_voices", "Lists available DiffSinger voices with their supported languages and modes/styles.", json!({}), &[]),
        mcp_tool("vocalsynth_new_project", "Creates a new empty project.", json!({"bpm": {"type": "number"}, "voice": {"type": "string"}}), &[]),
        mcp_tool("vocalsynth_open_project", "Opens a .vsp project from disk.", json!({"path": {"type": "string"}}), &["path"]),
        mcp_tool("vocalsynth_save_project", "Saves the current project in .vsp format.", json!({"path": {"type": "string"}}), &[]),
        mcp_tool("vocalsynth_set_bpm", "Sets the tempo in BPM (40..250).", json!({"bpm": {"type": "number"}, "keep_beats": {"type": "boolean"}}), &["bpm"]),
        mcp_tool("vocalsynth_add_track", "Adds a new vocal track, transposed harmony, or stereo L/R choir.", json!({"name": {"type": "string"}, "voice": {"type": "string"}, "language": {"type": "string"}, "from_track": {"type": "integer"}, "transpose": {"type": "integer"}, "choir_lr": {"type": "boolean"}, "pan": {"type": "number"}, "volume": {"type": "number"}}), &[]),
        mcp_tool("vocalsynth_delete_track", "Deletes a vocal track by index.", json!({"track": {"type": "integer"}}), &["track"]),
        mcp_tool("vocalsynth_set_track_mix", "Adjusts name, voice, language, volume, pan, mute, solo, or active track.", json!({"track": {"type": "integer"}, "active": {"type": "boolean"}, "name": {"type": "string"}, "voice": {"type": "string"}, "language": {"type": "string"}, "volume": {"type": "number"}, "pan": {"type": "number"}, "mute": {"type": "boolean"}, "solo": {"type": "boolean"}, "rvc_model": {"type": "string"}}), &[]),
        mcp_tool("vocalsynth_set_notes", "Creates or replaces MIDI notes and lyrics for a track (seconds or beats, MIDI number or 'C4', per-note expression).", json!({"track": {"type": "integer"}, "append": {"type": "boolean"}, "lyrics": {"type": "string"}, "notes": {"type": "array", "items": {"type": "object"}}}), &["notes"]),
        mcp_tool("vocalsynth_edit_note", "Edits per-note expression (breathiness, vibrato, energy, attenuation, pitch_cents, tension).", json!({"track": {"type": "integer"}, "index": {"type": "integer"}, "breathiness": {"type": "number"}, "vibrato": {"type": "number"}, "energy": {"type": "number"}, "attenuation": {"type": "number"}, "pitch_cents": {"type": "number"}, "tension": {"type": "number"}}), &["index"]),
        mcp_tool("vocalsynth_generate_lyrics", "Generates lyrics matched to the melody using the AI engine.", json!({"track": {"type": "integer"}, "prompt": {"type": "string"}, "language": {"type": "string"}}), &["prompt"]),
        mcp_tool("vocalsynth_set_expression", "Adjusts global timbre/expression and style mix (speaker_mix).", json!({"track": {"type": "integer"}, "gender": {"type": "number"}, "tension": {"type": "number"}, "breathiness": {"type": "number"}, "voicing": {"type": "number"}, "energy": {"type": "number"}, "velocity": {"type": "number"}, "expr": {"type": "number"}, "speaker_mix": {"type": "object"}}), &[]),
        mcp_tool("vocalsynth_set_curves", "Sets continuous curves for pitch, tension, breathiness, or energy.", json!({"track": {"type": "integer"}, "pitch": {"type": "array"}, "tension": {"type": "array"}, "breathiness": {"type": "array"}, "energy": {"type": "array"}}), &[]),
        mcp_tool("vocalsynth_import_midi", "Imports a .mid file into the project.", json!({"path": {"type": "string"}}), &["path"]),
        mcp_tool("vocalsynth_export_midi", "Exports the tracks to a .mid file.", json!({"path": {"type": "string"}}), &["path"]),
        mcp_tool("vocalsynth_export_wav", "Exports the rendered vocal mix to a .wav file.", json!({"path": {"type": "string"}}), &["path"]),
        mcp_tool("vocalsynth_render", "Renders vocals with DiffSinger (all tracks or a specific one).", json!({"track": {"type": "integer"}, "wait": {"type": "boolean"}}), &[]),
        mcp_tool("vocalsynth_play", "Starts playback in VocalSynth.", json!({"seek_s": {"type": "number"}}), &[]),
        mcp_tool("vocalsynth_stop", "Stops playback.", json!({}), &[]),
    ];
    json!({ "tools": tools })
}

fn handle_mcp_rpc(body: &[u8], bridge: &Bridge) -> Option<Value> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Invalid JSON: {e}") }
            }));
        }
    };
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap();

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "vocalsynth-mcp", "version": "0.1.0" }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(mcp_tools_list()),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let (status, val) = mcp_call_tool(name, &args, bridge);
            let is_err = status >= 400;
            let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
            Ok(json!({
                "content": [{ "type": "text", "text": text }],
                "isError": is_err
            }))
        }
        other => Err((-32601, format!("unsupported method: {other}"))),
    };

    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err((code, msg)) => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }),
    })
}

fn mcp_call_tool(name: &str, args: &Value, bridge: &Bridge) -> (u16, Value) {
    let body = serde_json::to_vec(args).unwrap_or_else(|_| b"{}".to_vec());
    match name {
        "vocalsynth_status" => dispatch("GET", "/v1/status", b"", bridge),
        "vocalsynth_list_voices" => dispatch("GET", "/v1/voices", b"", bridge),
        "vocalsynth_new_project" => dispatch("POST", "/v1/project/new", &body, bridge),
        "vocalsynth_open_project" => dispatch("POST", "/v1/project/open", &body, bridge),
        "vocalsynth_save_project" => dispatch("POST", "/v1/project/save", &body, bridge),
        "vocalsynth_set_bpm" => dispatch("POST", "/v1/project/bpm", &body, bridge),
        "vocalsynth_add_track" => dispatch("POST", "/v1/tracks", &body, bridge),
        "vocalsynth_delete_track" => dispatch("POST", "/v1/tracks/delete", &body, bridge),
        "vocalsynth_set_track_mix" => dispatch("POST", "/v1/tracks/mix", &body, bridge),
        "vocalsynth_set_notes" => dispatch("POST", "/v1/tracks/notes", &body, bridge),
        "vocalsynth_edit_note" => dispatch("POST", "/v1/tracks/note_expr", &body, bridge),
        "vocalsynth_generate_lyrics" => dispatch("POST", "/v1/lyrics/generate", &body, bridge),
        "vocalsynth_set_expression" => dispatch("POST", "/v1/tracks/expression", &body, bridge),
        "vocalsynth_set_curves" => dispatch("POST", "/v1/tracks/curves", &body, bridge),
        "vocalsynth_import_midi" => dispatch("POST", "/v1/midi/import", &body, bridge),
        "vocalsynth_export_midi" => dispatch("POST", "/v1/midi/export", &body, bridge),
        "vocalsynth_export_wav" => dispatch("POST", "/v1/wav/export", &body, bridge),
        "vocalsynth_render" => {
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            let res = dispatch("POST", "/v1/render", &body, bridge);
            if wait && res.0 < 400 {
                std::thread::sleep(std::time::Duration::from_millis(350));
                for _ in 0..240 {
                    if !bridge.busy.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                return dispatch("GET", "/v1/status", b"", bridge);
            }
            res
        }
        "vocalsynth_play" => dispatch("POST", "/v1/transport/play", &body, bridge),
        "vocalsynth_stop" => dispatch("POST", "/v1/transport/stop", &body, bridge),
        other => (404, json!({"error": format!("unknown tool: {other}")})),
    }
}

/// Number of MCP tools exposed by the bridge (for display in the UI).
pub fn mcp_tool_count() -> usize {
    mcp_tools_list()["tools"].as_array().map_or(0, |a| a.len())
}

impl Bridge {
    /// Whether the local server is listening (MCP available).
    pub fn is_listening(&self) -> bool {
        self.port.load(Ordering::Acquire) != 0
    }
}
