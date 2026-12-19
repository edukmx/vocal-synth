# VocalSynth MCP Server Guide

**VocalSynth** includes a full **MCP (Model Context Protocol, JSON-RPC 2.0)** server that lets any AI agent (**Codex**, **Claude Code**, **Claude Desktop**, **Antigravity**, **Cursor**, **Windsurf**, etc.) control the application in real time without mouse or keyboard automation.

---

## 1. How It Works

When `VocalSynth.app` (or the plugin) is open, it automatically starts a local bridge on **`127.0.0.1:8085`** and saves the URL and a random token in `~/.config/vocalsynth/bridge.json` (`0600` permissions).

There are **two ways to connect** your agent:

1. **Stdio MCP (recommended for local agents):** `vocalsynth-mcp` binary (automatically installed at `~/.local/bin/vocalsynth-mcp` when running `plugin/scripts/make_app.sh` or clicking **Install** inside the app's **MCP Agents** modal).
2. **Streamable HTTP MCP (no binary required):** direct endpoint `POST http://127.0.0.1:8085/mcp` (loopback only; blocks requests with an external `Origin`).

Both transports expose the exact same **20 MCP tools** and sync changes live with the `VocalSynth.app` UI.

---

## 2. Quick Setup

### Option A — From the App (1 Click)

Open `VocalSynth.app`, click the **`MCP Agents`** button in the top bar, choose your client (**Codex**, **Claude**, or **Others**), and click **Copy prompt**. Paste the prompt into your agent so it auto-configures itself with the exact paths on your machine.

### Option B — Manual

**Codex CLI:**
```bash
codex mcp add vocalsynth -- vocalsynth-mcp
```

**Claude Code:**
```bash
claude mcp add vocalsynth -- vocalsynth-mcp
```

**Claude Desktop / Antigravity / Cursor / Windsurf (`mcp_config.json` / `claude_desktop_config.json`):**
```json
{
  "mcpServers": {
    "vocalsynth": {
      "command": "vocalsynth-mcp"
    }
  }
}
```

**Clients supporting Streamable HTTP MCP (direct URL):**
```json
{
  "mcpServers": {
    "vocalsynth": {
      "url": "http://127.0.0.1:8085/mcp"
    }
  }
}
```

---

## 3. Reference of All 20 MCP Tools

### Status & Catalog

| Tool | Description | Key Parameters |
|---|---|---|
| `vocalsynth_status` | Returns BPM, key, active track, `revision`, `busy`, and full state of all tracks. | *(none)* |
| `vocalsynth_list_voices` | Lists available DiffSinger voicebanks, their languages, and modes/speakers. | *(none)* |

### Project & Tempo

| Tool | Description | Key Parameters |
|---|---|---|
| `vocalsynth_new_project` | Creates a new empty project. | `bpm?`, `voice?` |
| `vocalsynth_open_project` | Opens a `.vsp` project from disk. | `path` |
| `vocalsynth_save_project` | Saves the current project to `.vsp`. | `path?` |
| `vocalsynth_set_bpm` | Changes tempo (40..250 BPM). | `bpm`, `keep_beats?` |

### Tracks, Harmonies & Mix

| Tool | Description | Key Parameters |
|---|---|---|
| `vocalsynth_add_track` | Adds an empty track, transposed harmony, or stereo L/R choir. | `name?`, `voice?`, `language?`, `from_track?`, `transpose?`, `choir_lr?`, `pan?`, `volume?` |
| `vocalsynth_delete_track` | Deletes a track by 0-based index. | `track` |
| `vocalsynth_set_track_mix` | Adjusts mix, voice, language, RVC, or active track. | `track?`, `active?`, `name?`, `voice?`, `language?`, `volume?`, `pan?`, `mute?`, `solo?`, `rvc_model?` |

### Melody, Notes & Lyrics

| Tool | Description | Key Parameters |
|---|---|---|
| `vocalsynth_set_notes` | Creates or replaces MIDI notes and lyrics on a track. | `track?`, `append?`, `lyrics?`, `notes` (array with numeric `midi` or `"C4"`, `start`/`duration` in seconds or `start_beat`/`duration_beats`, `lyric?`, `expr?`) |
| `vocalsynth_edit_note` | Edits the expression of a specific note. | `track?`, `index`, `breathiness?`, `vibrato?`, `energy?`, `attenuation?`, `pitch_cents?`, `tension?` |
| `vocalsynth_generate_lyrics` | Generates lyrics fitted to the melody using the AI engine. | `track?`, `prompt`, `language?` |

### Global Expression & Continuous Curves

| Tool | Description | Key Parameters |
|---|---|---|
| `vocalsynth_set_expression` | Adjusts global timbre/expression and style mix. | `track?`, `gender?`, `tension?`, `breathiness?`, `voicing?`, `energy?`, `velocity?`, `expr?`, `speaker_mix?` (object `{ "power": 0.6, "soft": 0.4 }`) |
| `vocalsynth_set_curves` | Sets continuous curves (arrays of `{ "time": sec, "value": f32 }`). | `track?`, `pitch?`, `tension?`, `breathiness?`, `energy?` |

### MIDI, WAV, Render & Transport

| Tool | Description | Key Parameters |
|---|---|---|
| `vocalsynth_import_midi` | Imports a `.mid` file into the project. | `path` |
| `vocalsynth_export_midi` | Exports all tracks to a `.mid` file. | `path` |
| `vocalsynth_export_wav` | Exports the rendered vocal mix to `.wav`. | `path` |
| `vocalsynth_render` | Renders one or all tracks with DiffSinger. | `track?`, `wait?` (`true` waits until rendering finishes) |
| `vocalsynth_play` | Starts playback in VocalSynth. | `seek_s?` |
| `vocalsynth_stop` | Stops playback. | *(none)* |

---

## 4. End-to-End Example (JSON-RPC / Agent)

An agent can create a vocal line in C minor with harmony and render it in 4 calls:

1. `vocalsynth_new_project` → `{ "bpm": 110, "voice": "chiaki" }`
2. `vocalsynth_set_notes`:
   ```json
   {
     "track": 0,
     "notes": [
       { "midi": "C4", "start_beat": 0, "duration_beats": 1, "lyric": "al" },
       { "midi": "Eb4", "start_beat": 1, "duration_beats": 1, "lyric": "ways" },
       { "midi": "G4", "start_beat": 2, "duration_beats": 2, "lyric": "light", "expr": { "vibrato": 0.6, "breathiness": 0.2 } }
     ]
   }
   ```
3. `vocalsynth_add_track` → `{ "from_track": 0, "choir_lr": true }`
4. `vocalsynth_render` → `{ "wait": true }` and then `vocalsynth_play` → `{}` or `vocalsynth_export_wav` → `{ "path": "/tmp/choir.wav" }`.

---

## 5. Quick Terminal Test

With `VocalSynth.app` open, you can test both transports:

```bash
# 1) Streamable HTTP MCP
curl -s http://127.0.0.1:8085/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'

# 2) Stdio MCP
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}\n' | vocalsynth-mcp
```
