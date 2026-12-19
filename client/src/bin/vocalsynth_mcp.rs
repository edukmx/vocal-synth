//! Servidor MCP completo (Model Context Protocol, JSON-RPC 2.0 por stdio) para
//! controlar `VocalSynth.app` desde Claude, Antigravity, Codex, Cursor o cualquier
//! agente compatible con MCP — sin tocar ratón ni teclado.
//!
//! Lee la URL y el token local de `~/.config/vocalsynth/bridge.json` (creado al
//! abrir `VocalSynth.app`).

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
    let home = std::env::var_os("HOME").ok_or_else(|| anyhow!("HOME no definida"))?;
    let path = PathBuf::from(home).join(".config/vocalsynth/bridge.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("leer {} (¿está abierta VocalSynth.app?)", path.display()))?;
    serde_json::from_str(&text).context("bridge.json inválido")
}

fn bridge_get(cfg: &BridgeCfg, path: &str) -> Result<Value> {
    let url = format!("{}{path}", cfg.url.trim_end_matches('/'));
    let resp = ureq::get(&url)
        .set("Authorization", &format!("Bearer {}", cfg.token))
        .call()
        .map_err(|e| anyhow!("GET {url}: {e}"))?;
    resp.into_json().context("respuesta JSON")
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
    resp.into_json().context("respuesta JSON")
}

fn tools_schema() -> Value {
    json!({
        "tools": [
            {
                "name": "vocalsynth_status",
                "description": "Estado completo del proyecto abierto: nombre, BPM, tonalidad, pistas vocales, notas, letras, revisión y si está renderizando.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "vocalsynth_list_voices",
                "description": "Lista los cantantes instalados en el motor, sus idiomas ('en', 'es') y modos disponibles para speaker_mix.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "vocalsynth_new_project",
                "description": "Crea un proyecto nuevo en blanco (opcionalmente fija BPM, cantante e idioma).",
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
                "description": "Abre un proyecto VocalSynth (.vsp) desde disco.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_save_project",
                "description": "Guarda el proyecto abierto como fichero .vsp.",
                "inputSchema": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_set_bpm",
                "description": "Cambia el tempo del proyecto (40..=250 BPM).",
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
                "description": "Añade una pista vocal paralela (dueto), duplica una existente transportada (armonía +3/+4/+7/+12) o crea un coro estéreo L/R (choir_lr: true).",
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
                "description": "Elimina una pista vocal por su índice (siempre queda al menos 1).",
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
                "description": "Ajusta nombre, volumen (0..1.5), panorama (-1..1), mute, solo o selecciona una pista.",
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
                "description": "Crea o reemplaza la melodía de una pista. Acepta tiempos en segundos (start/duration) o pulsos (start_beat/duration_beats), nota MIDI numérica o nombre ('C4', 'F#4'), letra y expresión por nota (breathiness, vibrato, energy, attenuation, pitch_cents, tension).",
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
                "description": "Edita la sílaba o la expresión (aire, vibrato, intensidad, atenuación, pitch_cents, tensión) de una nota concreta.",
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
                "description": "Genera la letra automáticamente con el LLM del motor ajustada a la melodía, tonalidad y acordes de una pista.",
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
                "description": "Ajusta cantante, idioma, timbre (gender, tension, breathiness, voicing, energy, velocity, expr), speaker_mix ({modo: peso}), rvc_model, volumen y pan.",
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
                "description": "Escribe o limpia las curvas continuas de pitch_cents, breathiness, energy y tension ([{t, v}, ...]) de una pista.",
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
                "description": "Importa un fichero MIDI (.mid) en el proyecto abierto.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_export_midi",
                "description": "Exporta todas las pistas vocales (notas + letras + tempo) a un fichero .mid estándar.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_export_wav",
                "description": "Exporta la mezcla vocal estéreo renderizada a un fichero .wav.",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            },
            {
                "name": "vocalsynth_render",
                "description": "Renderiza una pista concreta o todas las pistas vocales (usa wait: true para esperar a que acabe).",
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
                "description": "Inicia la reproducción en VocalSynth.app (opcionalmente desde seek_s segundos).",
                "inputSchema": {
                    "type": "object",
                    "properties": { "seek_s": { "type": "number" } }
                }
            },
            {
                "name": "vocalsynth_stop",
                "description": "Detiene la reproducción en VocalSynth.app.",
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
        other => Err(anyhow!("herramienta desconocida: {other}")),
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
