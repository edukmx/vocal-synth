# VocalSynth

**Local neural singing synthesizer in Rust** with a studio GUI (**Standalone App**, **VST3**, and **CLAP**), local **DiffSinger + RVC** ONNX inference engine, multi-track piano roll with per-note expression and continuous curves, and a built-in **MCP server** so AI agents (**Codex**, **Claude**, **Antigravity**, **Cursor**, etc.) can compose, edit, render, and export vocals directly.

![VocalSynth Studio](docs/assets/vocalsynth-studio.jpg)

### Audio Demo

Hear a 1:11 example synthesized locally with VocalSynth (English vocals):

- **[Play Demo Video (MP4 · 1.6 MB)](docs/assets/vocalsynth-demo.mp4)** — opens the playable preview on GitHub.
- **[Download Audio (MP3 · 1.4 MB)](docs/assets/vocalsynth-demo.mp3)** — 160 kbps stereo.

---

## Quickstart with an AI Agent (Recommended)

Using **Codex**, **Claude Code**, **Antigravity**, or **Cursor**? Skip manual setup:

1. Clone this repository and open it in your AI agent.
2. Copy the prompt from [`prompts/01-install-and-run.md`](prompts/01-install-and-run.md) and paste it into your agent — it will check prerequisites, download an open-source voicebank, compile the engine + standalone app + VST3/CLAP + `vocalsynth-mcp`, install everything, and launch VocalSynth.
3. Connect your agent using [`prompts/02-connect-mcp.md`](prompts/02-connect-mcp.md) (or click **MCP Agents** inside the app) and start creating with [`prompts/03-compose-vocals.md`](prompts/03-compose-vocals.md).

> **Noncommercial License:** VocalSynth is source-available for personal, educational, research, and noncommercial use under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**. Copyright © 2026 **Eduard Camacho (`edukmx`)**. Commercial use, resale, or paid redistribution is prohibited without explicit written permission from the owner.

---

## Key Features

- **Local Neural Engine (`engine/`):** **DiffSinger** singing synthesis (compatible with OpenUtau-format voicebanks), optional **CoreML** (Apple Silicon) or **CUDA** (NVIDIA GPU) acceleration, optional **RVC** timbre conversion stage, and optional vocal-to-MIDI + lyrics transcription (**RMVPE + Whisper**).
- **Standalone App + VST3 / CLAP Plugin (`plugin/`):**
  - Multi-track vocal mixer with rendered waveforms on top and an interactive piano roll below.
  - Create, move, and resize notes; inline per-note lyrics; MIDI keyboard recording; ghost notes across tracks.
  - One-click transposed harmonies and stereo L/R choirs.
  - Global expression (`Gender`, `Tension`, `Breathiness`, `Expressiveness`, `Speaker Mix`), per-note expression (`Breathiness`, `Vibrato`, `Energy`, `Attenuation`, `Pitch cents`, `Tension`), and drawable continuous parameter curves.
  - Project files (`.vsp`), multi-track **MIDI** import/export, and automatic final-quality **WAV** export (50-step diffusion).
- **Native MCP Control (`client/` + bridge in `plugin/`):** 20 MCP tools available over both **stdio** (`vocalsynth-mcp`) and **Streamable HTTP** (`http://127.0.0.1:8085/mcp`), plus an in-app **MCP Agents** modal with a one-click auto-setup prompt.

---

## Platform Compatibility

| Component | macOS (Apple Silicon / Intel) | Windows (x64) | Linux (x64) |
|---|---|---|---|
| **Neural Engine (`vocalsynth-engine`)** | Full (`onnx`, `coreml`, `transcribe`) | Full (`onnx`, `cuda` NVIDIA) | Full (`onnx`, `cuda`) |
| **MCP Server (`vocalsynth-mcp`) & CLI** | Full (stdio + HTTP) | Full (stdio + HTTP) | Full (stdio + HTTP) |
| **VST3 / CLAP Plugin (`plugin/`)** | Full (tested in Ableton/DAWs) | Full (native `rfd` dialogs, host MIDI) | Full (native `rfd` dialogs, host MIDI) |
| **Standalone App (`VocalSynth.app` / binary)** | Full (CoreAudio + CoreMIDI) | Supported* (CPAL audio + native dialogs) | Supported* (CPAL/JACK + native dialogs) |

> **\* Standalone note for Windows & Linux:** External MIDI keyboard capture in standalone mode currently uses CoreMIDI (macOS). Inside any DAW (**VST3 / CLAP**), MIDI comes directly from the host on **macOS, Windows, and Linux**.

### Hardware Requirements

| Tier | CPU | RAM | GPU / VRAM | Disk (SSD) | Best For |
|---|---|---|---|---|---|
| **Minimum** | 4-core x64 (AVX2) or Intel Mac | **8 GB** | None required (CPU-only `onnx`; any GPU with OpenGL 3.2+ for the UI) | **3 GB** (build + 1 voicebank) | Single/light multi-track DiffSinger synthesis |
| **Recommended** | Apple Silicon (M1+) or 8-core x64 (Ryzen 5/7, Core i5/i7 12th+) | **16 GB+** | **Apple Silicon** (`coreml`, unified memory) or **NVIDIA GPU, 6–8 GB VRAM** (`cuda`) | **10 GB+** | Fast rendering, multi-track choirs, RVC & Whisper import |

**Per-model / feature footprint:**

| Component | Disk Size | RAM / VRAM (typical) | Acceleration Notes |
|---|---|---|---|
| **DiffSinger + Vocoder** (`onnx`) | ~500–700 MB / voicebank | ~1–2 GB RAM (or ~2–4 GB VRAM) | Works well on CPU; `coreml` (macOS) and `cuda` (NVIDIA) speed up inference. Unsupported CoreML ops fall back to CPU automatically. |
| **RVC Timbre Stage** (`_rvc/`) | ~420 MB (ContentVec + model) | +1–2 GB RAM/VRAM (~4 GB VRAM comfortable) | Optional post-processing stage via ONNX Runtime. |
| **Vocal-to-MIDI + Lyrics** (`--features transcribe`) | ~950 MB (RMVPE + Whisper `large-v3-turbo-q5_0`) | +2–3 GB RAM (16 GB total recommended; ~4–6 GB VRAM) | Uses **Metal** on macOS (`whisper-rs/metal`). On CPU it works but is noticeably slower. |
| **Studio UI / Plugin** (`egui`) | Minimal | <300 MB RAM | Lightweight hardware-accelerated UI; note that running inside a DAW adds the host's own RAM/CPU usage. |

> **GPU compatibility:** NVIDIA GPUs use the `cuda` feature; Apple Silicon uses `coreml` (unified memory, no separate VRAM limit). **AMD and Intel GPUs** are not directly accelerated by CUDA/CoreML right now and run on CPU via the default `onnx` build.

---

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent<br/>(Codex / Claude / Antigravity / Cursor)"]
    MCP["vocalsynth-mcp (stdio)<br/>or POST /mcp (HTTP)"]
    App["VocalSynth App / VST3 / CLAP<br/>(egui UI + Local Bridge 127.0.0.1:8085)"]
    Engine["vocalsynth-engine<br/>(HTTP 127.0.0.1:8080 · DiffSinger + RVC)"]
    VB["voicebanks/<br/>(DiffSinger ONNX + Vocoder + RVC)"]

    Agent <--> MCP
    MCP <--> App
    App <--> Engine
    Engine --> VB
```

Repository layout (4 independent Rust crates):

| Directory | Description |
|---|---|
| `engine/` | Local HTTP inference server (`vocalsynth-engine`) with DiffSinger, EN/ES/JA phonemizer, optional RVC, and Whisper+RMVPE transcription. |
| `plugin/` | Studio GUI (`egui` + `nih-plug`), standalone app (`VocalSynth.app`), **VST3 / CLAP** plugins, and local MCP bridge. |
| `client/` | CLI client (`vocalsynth-client`) and stdio MCP server (`vocalsynth-mcp`). |
| `shared/` | Shared API types, MIDI reader/writer, and HTTP client contract. |
| `dicts/` | Bundled CMUdict English phonetic dictionary (`cmudict.dict`). |
| `docs/` | Detailed [Usage Guide](docs/USAGE.md) and [MCP Reference](docs/MCP.md). |
| `prompts/` | Copy-paste prompts to let an AI agent install, build, connect MCP, and compose vocals. |

---

## 1. Prerequisites

- **Rust (stable)** with `cargo`: [rustup.rs](https://rustup.rs) (`rustc >= 1.80` recommended).
- **macOS (Apple Silicon or Intel):** Xcode Command Line Tools (`xcode-select --install`).
- **Windows:** Visual Studio Build Tools (C++ workload); `cmake` only if building `--features transcribe`.
- **Linux:** `build-essential`, `pkg-config`, `libasound2-dev`, `libx11-dev`, `libxcb1-dev`, `libgl1-mesa-dev`.
- **Disk space:** ~1.5–2 GB for compilation, ~500–700 MB per DiffSinger voicebank, +~420 MB for RVC, +~950 MB for RMVPE + Whisper (`transcribe`).

---

## 2. What to Download (Voicebanks & Optional Models)

Model weights and voicebanks are **not** stored in this repository due to file size and third-party licenses (see [`THIRD_PARTY.md`](THIRD_PARTY.md)). Create a `voicebanks/` directory at the repo root:

```text
vocal-synth/
└── voicebanks/
    ├── Chiaki/                 # DiffSinger voicebank (includes Apache-2.0 vocoder)
    ├── Nishiren/               # (Optional) Multi-style voicebank (7 embeddings)
    ├── _rvc/                   # (Optional) RVC timbre conversion
    │   ├── vec-768-layer-12.onnx
    │   └── models/my_voice.onnx
    └── _import/                # (Optional) Vocal audio -> MIDI + lyrics import
        ├── rmvpe/rmvpe.onnx
        └── whisper/ggml-large-v3-turbo-q5_0.bin
```

### Recommended Free / Community DiffSinger Voicebanks

| Voicebank | Official Download | Notes |
|---|---|---|
| **CHiAKi** *(recommended starter)* | [huggingface.co/chiakic/chiaki-diffsinger](https://huggingface.co/chiakic/chiaki-diffsinger) | Includes an Apache-2.0 vocoder (`Chiaki/dsvocoder`), also usable as `VOCALSYNTH_FALLBACK_VOCODER` for other banks. |
| **Nishiren Gard v2.1** | [github.com/Gardanana/Nishiren-AI-Diffsinger](https://github.com/Gardanana/Nishiren-AI-Diffsinger) | 7 vocal styles/modes (supports `speaker_mix`). Check its terms of service. |
| **Hoshino Hanami ~AIdol~** | [lottev.moe](https://lottev.moe) | Vocoder is CC BY-NC-SA 4.0 (noncommercial only). |
| **Lem the Shapeshifter DS 2.5** | [wik-wav.neocities.org/lem-utau-voicebank](https://wik-wav.neocities.org/lem-utau-voicebank) | No bundled vocoder; uses `VOCALSYNTH_FALLBACK_VOCODER`. |

> Most OpenUtau DiffSinger voicebanks work out of the box (including monolingual banks or banks without `dsvariance/`). Always check each voicebank's `terms.txt`.

### Optional Models

- **RVC timbre stage:** place `vec-768-layer-12.onnx` (ContentVec) in `voicebanks/_rvc/` and exported RVC `.onnx` models in `voicebanks/_rvc/models/`.
- **Vocal-to-MIDI + lyrics import (`--features transcribe`):**
  - RMVPE (`rmvpe.onnx`): [huggingface.co/lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI) → `voicebanks/_import/rmvpe/rmvpe.onnx`.
  - Whisper GGML (`ggml-large-v3-turbo-q5_0.bin`): [huggingface.co/ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) → `voicebanks/_import/whisper/`.
- **AI lyrics generation:** optionally set `DEEPINFRA_API_KEY` (see [`.env.example`](.env.example)).

---

## 3. Build & Install

Clone the repository:

```bash
git clone https://github.com/edukmx/vocal-synth.git
cd vocal-synth
```

### 3.1. Build the Engine (`vocalsynth-engine`)

Choose the feature set for your hardware:

```bash
cd engine

# Cross-platform CPU (recommended default, fast and reliable)
cargo build --release --features onnx

# macOS Apple Silicon (CoreML acceleration with automatic CPU fallback)
cargo build --release --features coreml

# Windows / Linux with NVIDIA GPU (CUDA)
cargo build --release --features cuda

# With vocal-to-MIDI + lyrics import (RMVPE + Whisper)
cargo build --release --features transcribe
```

### 3.2. Build the MCP Server & CLI (`vocalsynth-mcp`)

```bash
cd ../client
cargo build --release --bin vocalsynth-mcp --bin vocalsynth-client
```

### 3.3. Build & Install the Standalone App

```bash
cd ../plugin
cargo build --release --bin vocalsynth

# macOS only: bundle VocalSynth.app + embed vocalsynth-mcp + symlink ~/.local/bin/vocalsynth-mcp
scripts/make_app.sh
```

- **macOS:** copy `plugin/target/bundled/VocalSynth.app` to `/Applications/` (or run it directly).
- **Windows / Linux:** run `plugin/target/release/vocalsynth` (`vocalsynth.exe` on Windows) and place `client/target/release/vocalsynth-mcp(.exe)` in your `PATH`.

### 3.4. Build & Install VST3 & CLAP Plugins (Ableton Live, Reaper, Bitwig, etc.)

```bash
cd plugin
cargo xtask bundle vocalsynth-plugin --release
```

Outputs:
- `plugin/target/bundled/vocalsynth-plugin.vst3`
- `plugin/target/bundled/vocalsynth-plugin.clap`

Copy them to your OS plugin folder and rescan plugins in your DAW:

| OS | VST3 Folder | CLAP Folder |
|---|---|---|
| **macOS** | `~/Library/Audio/Plug-Ins/VST3/` | `~/Library/Audio/Plug-Ins/CLAP/` |
| **Windows** | `%COMMONPROGRAMFILES%\VST3\` | `%COMMONPROGRAMFILES%\CLAP\` |
| **Linux** | `~/.vst3/` | `~/.clap/` |

macOS example:

```bash
mkdir -p ~/Library/Audio/Plug-Ins/VST3 ~/Library/Audio/Plug-Ins/CLAP
cp -R target/bundled/vocalsynth-plugin.vst3 ~/Library/Audio/Plug-Ins/VST3/
cp -R target/bundled/vocalsynth-plugin.clap ~/Library/Audio/Plug-Ins/CLAP/
```

---

## 4. Run VocalSynth

1. **Start the local engine** (from the repo root):
   ```bash
   ./start_engine.sh
   ```
   *(On Windows, set the environment variables from [`.env.example`](.env.example) and run `engine\target\release\vocalsynth-engine.exe`.)*
2. **Launch the standalone app** (or load **VocalSynth** as a VST3/CLAP instrument in your DAW):
   ```bash
   open plugin/target/bundled/VocalSynth.app
   ```
3. The app connects automatically to `http://127.0.0.1:8080` and loads every voicebank in `voicebanks/`.

---

## 5. Documentation & Agent Prompts

- **[Usage Guide (`docs/USAGE.md`)](docs/USAGE.md)** — Piano roll, multi-track harmonies & choirs, expression, curves, `.vsp` projects, DAW integration, shortcuts, and troubleshooting.
- **[MCP Reference (`docs/MCP.md`)](docs/MCP.md)** — Setup for Codex, Claude, Antigravity & Cursor (stdio + Streamable HTTP) and documentation for all 20 MCP tools.
- **[Agent Prompts (`prompts/`)](prompts/):**
  - [`01-install-and-run.md`](prompts/01-install-and-run.md) — End-to-end automated setup, voicebank download, build, and launch.
  - [`02-connect-mcp.md`](prompts/02-connect-mcp.md) — MCP server registration and verification.
  - [`03-compose-vocals.md`](prompts/03-compose-vocals.md) — Creative prompts for harmonies, expressive lyrics, choirs, and WAV/MIDI export.
- **[Third-Party Notices (`THIRD_PARTY.md`)](THIRD_PARTY.md)** · **[Contributing (`CONTRIBUTING.md`)](CONTRIBUTING.md)** · **[Security (`SECURITY.md`)](SECURITY.md)** · **[License (`LICENSE`)](LICENSE)**.

---

## License

Copyright © 2026 **Eduard Camacho (`edukmx`)**. All rights reserved.

Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**:
- **Permitted:** personal, educational, research, modification, contribution, and **noncommercial** sharing.
- **Prohibited:** commercial use, sale, resale, or paid redistribution without explicit written permission from the copyright holder.
- **VST3 note:** the optional VST3 target links `vst3-sys` (`GPL-3.0-or-later`); see [`THIRD_PARTY.md`](THIRD_PARTY.md) before redistributing binaries built with VST3 support.
