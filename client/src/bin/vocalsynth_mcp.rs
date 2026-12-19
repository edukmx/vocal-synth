//! Full MCP server (Model Context Protocol, JSON-RPC 2.0 over stdio) for
//! controlling `VocalSynth.app` from Claude, Antigravity, Codex, Cursor, or any
//! MCP-compatible agent — without touching mouse or keyboard.
//!
//! Reads the local URL and token from `~/.config/vocalsynth/bridge.json` (created
//! when `VocalSynth.app` starts).

#![recursion_limit = "512"]

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct BridgeCfg {
    url: String,
    token: String,
}

fn load_bridge() -> Result<BridgeCfg> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .ok_or_else(|| anyhow!("HOME/USERPROFILE is not set"))?;
    let path = PathBuf::from(home).join(".config/vocalsynth/bridge.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("read {} (is VocalSynth.app running?)", path.display()))?;
    serde_json::from_str(&text).context("invalid bridge.json")
}

fn bridge_get(cfg: &BridgeCfg, path: &str) -> Result<Value> {
    let url = format!("{}{path}", cfg.url.trim_end_matches('/'));
    let resp = ureq::get(&url)
        .set("Authorization", &format!("Bearer {}", cfg.token))
        .call()
        .map_err(|e| anyhow!("GET {url}: {e}"))?;
    resp.into_json().context("JSON response")
}

fn bridge_post(cfg: &BridgeCfg, path: &str, body: &Value, if_match: Option<u64>) -> Result<Value> {
    let url = format!("{}{path}", cfg.url.trim_end_matches('/'));
    let mut req = ureq::post(&url)
        .set("Authorization", &format!("Bearer {}", cfg.token))
        .set("Content-Type", "application/json");
    if let Some(rev) = if_match {
        req = req.set("If-Match", &rev.to_string());
    }
    let resp = req.send_json(body.clone()).map_err(|e| anyhow!("POST {url}: {e}"))?;
    resp.into_json().context("JSON response")
}

fn tools_schema() -> Value {
    json!({
        "tools": [
            {
                "name": "vocalsynth_status",
                "description": "Full state of the open project: name, BPM, key, vocal tracks, notes, lyrics, revision, and whether it is rendering.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "vocalsynth_list_voices",
                "description": "Lists the singers installed on the engine, their languages ('en', 'es'), and available modes for speaker_mix.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "vocalsynth_new_project",
                "description": "Creates a new blank project (optionally setting BPM, voice, and language).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "bpm": { "type": "number" },
                        "voice": { "type": "string" },
                        "language": { "type": "string", "enum": ["en", "es"] }
                    }
                }
            },
            {
                "name": "vocalsynth_open_project",
                "description": "Opens a VocalSynth project (.vsp) from disk.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_save_project",
                "description": "Saves the open project as a .vsp file.",
                "inputSchema": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_set_bpm",
                "description": "Changes the project tempo (40..=250 BPM).",
                "inputSchema": {
                    "type": "object",
                    "required": ["bpm"],
                    "properties": {
                        "bpm": { "type": "number" },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_add_track",
                "description": "Adds a parallel vocal track (duet), duplicates an existing track transposed (harmony +3/+4/+7/+12), or creates a stereo L/R choir (choir_lr: true).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "voice": { "type": "string" },
                        "language": { "type": "string", "enum": ["en", "es"] },
                        "duplicate_from": { "type": "integer" },
                        "semitones": { "type": "integer" },
                        "pan": { "type": "number" },
                        "gender_delta": { "type": "number" },
                        "choir_lr": { "type": "boolean" },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_delete_track",
                "description": "Deletes a vocal track by index (at least 1 track always remains).",
                "inputSchema": {
                    "type": "object",
                    "required": ["track"],
                    "properties": {
                        "track": { "type": "integer" },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_set_track_mix",
                "description": "Sets track name, volume (0..1.5), pan (-1..1), mute, solo, or selects a track.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "track": { "type": "integer" },
                        "name": { "type": "string" },
                        "volume": { "type": "number" },
                        "pan": { "type": "number" },
                        "muted": { "type": "boolean" },
                        "solo": { "type": "boolean" },
                        "select": { "type": "boolean" },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_set_notes",
                "description": "Creates or replaces a track's melody. Accepts timing in seconds (start/duration) or beats (start_beat/duration_beats), numeric MIDI note or name ('C4', 'F#4'), lyrics, and per-note expression (breathiness, vibrato, energy, attenuation, pitch_cents, tension).",
                "inputSchema": {
                    "type": "object",
                    "required": ["notes"],
                    "properties": {
                        "track": { "type": "integer" },
                        "language": { "type": "string", "enum": ["en", "es"] },
                        "if_match": { "type": "integer" },
                        "notes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["midi"],
                                "properties": {
                                    "start": { "type": "number" },
                                    "duration": { "type": "number" },
                                    "start_beat": { "type": "number" },
                                    "duration_beats": { "type": "number" },
                                    "midi": { "oneOf": [{ "type": "integer" }, { "type": "string" }] },
                                    "lyric": { "type": "string" },
                                    "expr": {
                                        "type": "object",
                                        "properties": {
                                            "breathiness": { "type": "number" },
                                            "vibrato": { "type": "number" },
                                            "energy": { "type": "number" },
                                            "attenuation": { "type": "number" },
                                            "pitch_cents": { "type": "number" },
                                            "tension": { "type": "number" }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            {
                "name": "vocalsynth_edit_note",
                "description": "Edits the syllable or expression (breathiness, vibrato, energy, attenuation, pitch_cents, tension) of a specific note.",
                "inputSchema": {
                    "type": "object",
                    "required": ["note_index"],
                    "properties": {
                        "track": { "type": "integer" },
                        "note_index": { "type": "integer" },
                        "lyric": { "type": "string" },
                        "expr": { "type": "object" },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_generate_lyrics",
                "description": "Automatically generates lyrics using the engine's LLM matched to a track's melody, key, and chords.",
                "inputSchema": {
                    "type": "object",
                    "required": ["style"],
                    "properties": {
                        "track": { "type": "integer" },
                        "style": { "type": "string" },
                        "theme": { "type": "string" }
                    }
                }
            },
            {
                "name": "vocalsynth_set_expression",
                "description": "Sets voice, language, timbre (gender, tension, breathiness, voicing, energy, velocity, expr), speaker_mix ({mode: weight}), rvc_model, volume, and pan.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "track": { "type": "integer" },
                        "voice": { "type": "string" },
                        "language": { "type": "string", "enum": ["en", "es"] },
                        "gender": { "type": "number" },
                        "tension": { "type": "number" },
                        "breathiness": { "type": "number" },
                        "voicing": { "type": "number" },
                        "energy": { "type": "number" },
                        "velocity": { "type": "number" },
                        "expr": { "type": "number" },
                        "speaker_mix": { "type": "object" },
                        "rvc_model": { "type": ["string", "null"] },
                        "rvc_pitch_shift": { "type": "number" },
                        "volume": { "type": "number" },
                        "pan": { "type": "number" },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_set_curves",
                "description": "Writes or clears continuous curves for pitch_cents, breathiness, energy, and tension ([{t, v}, ...]) on a track.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "track": { "type": "integer" },
                        "clear": { "type": "boolean" },
                        "pitch_cents": { "type": "array", "items": { "type": "object", "properties": { "t": { "type": "number" }, "v": { "type": "number" } } } },
                        "breathiness": { "type": "array", "items": { "type": "object", "properties": { "t": { "type": "number" }, "v": { "type": "number" } } } },
                        "energy": { "type": "array", "items": { "type": "object", "properties": { "t": { "type": "number" }, "v": { "type": "number" } } } },
                        "tension": { "type": "array", "items": { "type": "object", "properties": { "t": { "type": "number" }, "v": { "type": "number" } } } },
                        "if_match": { "type": "integer" }
                    }
                }
            },
            {
                "name": "vocalsynth_import_midi",
                "description": "Imports a MIDI file (.mid) into the open project.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_export_midi",
                "description": "Exports all vocal tracks (notes + lyrics + tempo) to a standard .mid file.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_export_wav",
                "description": "Exports the rendered stereo vocal mix to a .wav file.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_render",
                "description": "Renders a specific track or all vocal tracks (use wait: true to wait until completion).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "track": { "type": "integer" },
                        "wait": { "type": "boolean" }
                    }
                }
            },
            {
                "name": "vocalsynth_play",
                "description": "Starts playback in VocalSynth.app (optionally starting at seek_s seconds).",
                "inputSchema": {
                    "type": "object",
                    "properties": { "seek_s": { "type": "number" } }
                }
            },
            {
                "name": "vocalsynth_stop",
                "description": "Stops playback in VocalSynth.app.",
                "inputSchema": { "type": "object", "properties": {} }
            }
        ]
    })
}

fn call_tool(name: &str, args: &Value) -> Result<Value> {
    let cfg = load_bridge()?;
    let if_match = args.get("if_match").and_then(|v| v.as_u64());
    match name {
        "vocalsynth_status" => bridge_get(&cfg, "/v1/status"),
        "vocalsynth_list_voices" => bridge_get(&cfg, "/v1/voices"),
        "vocalsynth_new_project" => bridge_post(&cfg, "/v1/project/new", args, if_match),
        "vocalsynth_open_project" => bridge_post(&cfg, "/v1/project/open", args, if_match),
        "vocalsynth_save_project" => bridge_post(&cfg, "/v1/project/save", args, if_match),
        "vocalsynth_set_bpm" => bridge_post(&cfg, "/v1/project/bpm", args, if_match),
        "vocalsynth_add_track" => bridge_post(&cfg, "/v1/tracks", args, if_match),
        "vocalsynth_delete_track" => bridge_post(&cfg, "/v1/tracks/delete", args, if_match),
        "vocalsynth_set_track_mix" => bridge_post(&cfg, "/v1/tracks/mix", args, if_match),
        "vocalsynth_set_notes" => bridge_post(&cfg, "/v1/tracks/notes", args, if_match),
        "vocalsynth_edit_note" => bridge_post(&cfg, "/v1/tracks/note_expr", args, if_match),
        "vocalsynth_generate_lyrics" => bridge_post(&cfg, "/v1/lyrics/generate", args, if_match),
        "vocalsynth_set_expression" => bridge_post(&cfg, "/v1/tracks/expression", args, if_match),
        "vocalsynth_set_curves" => bridge_post(&cfg, "/v1/tracks/curves", args, if_match),
        "vocalsynth_import_midi" => bridge_post(&cfg, "/v1/midi/import", args, if_match),
        "vocalsynth_export_midi" => bridge_post(&cfg, "/v1/midi/export", args, if_match),
        "vocalsynth_export_wav" => bridge_post(&cfg, "/v1/wav/export", args, if_match),
        "vocalsynth_play" => bridge_post(&cfg, "/v1/transport/play", args, None),
        "vocalsynth_stop" => bridge_post(&cfg, "/v1/transport/stop", &json!({}), None),
        "vocalsynth_render" => {
            let res = bridge_post(&cfg, "/v1/render", args, None)?;
            if args.get("wait").and_then(|v| v.as_bool()).unwrap_or(false) {
                std::thread::sleep(Duration::from_millis(250));
                for _ in 0..240 {
                    let st = bridge_get(&cfg, "/v1/status")?;
                    if !st.get("busy").and_then(|v| v.as_bool()).unwrap_or(false) {
                        return Ok(st);
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
            Ok(res)
        }
        other => Err(anyhow!("unknown tool: {other}")),
    }
}

fn main() -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else { continue };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        if id.is_none() {
            continue;
        }
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "vocalsynth-mcp", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "tools/list" => json!({ "jsonrpc": "2.0", "id": id, "result": tools_schema() }),
            "tools/call" => {
                let name = req["params"]["name"].as_str().unwrap_or("");
                let args = req["params"].get("arguments").cloned().unwrap_or_else(|| json!({}));
                match call_tool(name, &args) {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val)? }] }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "isError": true, "content": [{ "type": "text", "text": format!("{e:#}") }] }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };
        writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
        stdout.flush()?;
    }
    Ok(())
}
