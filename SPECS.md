# VocalSynth — Technical Specifications

Open-source AI singing voice studio, inspired by ACE Studio.
**Lyrics + MIDI → sung voice (acapella)**, with the inference engine on a PC and a VST plugin on macOS.

> Status: draft v0.1 · Date: 2026-12-18
> Based on OpenUtau's public source code and ACE Studio's documented workflow (ACE Bridge). No proprietary binaries are decompiled.

---

## 1. Goal

Build a self-hosted system that, inside Ableton Live (or another DAW), lets you write notes + lyrics and get a realistic sung voice, acapella, using open-source models. The heavy engine runs on a PC with an RTX 4070; the Mac only runs the UI (VST) and communicates with the PC over an HTTP API.

### Non-goals (for now)
- Not real-time note-by-note synthesis. You compose and press *render* (ACE Studio works the same way: 3–10 s per render).
- No musical accompaniment generation. Vocals only.
- No cloning of a real person's voice without their consent.

---

## 2. High-Level Architecture

```
   MAC (Ableton Live)                         PC with RTX 4070 (Ubuntu)
┌──────────────────────────┐   HTTP/JSON   ┌───────────────────────────────┐
│  VST3/AU "VocalSynth"     │ ────────────> │  Inference Server             │
│  - notes + lyrics editor  │ notes+lyrics  │  ├─ Phonemizer (text→phonemes)│
│  - voice selection        │ + voice + opt │  ├─ Duration model (dsdur)    │
│  - Render button          │               │  ├─ Pitch model (dspitch)     │
│  - playback / bounce wav  │ <──────────── │  ├─ Variance model            │
│                           │   wav audio   │  ├─ Acoustic model            │
└──────────────────────────┘               │  └─ Vocoder (nsf_hifigan)     │
                                            │  (+ optional RVC timbre conv) │
                                            └───────────────────────────────┘
```

This split mirrors ACE Studio's ACE Bridge plugin: thin client in the DAW, engine on another machine.

### Networking
- The PC exposes the API only on the LAN (or over VPN for remote access).
- Firewall: port open only to the Mac's IP.
- Authentication via API key header (`Authorization: Bearer <key>`).

---

## 3. Components

### 3.1 Inference Engine (PC)

Reuses OpenUtau's DiffSinger stack instead of reinventing it.

| Stage | Responsibility | Origin |
|---|---|---|
| Phonemizer | Converts lyrics into timed phonemes based on neighboring notes | OpenUtau (renderer-independent) |
| `dsdur` | Predicts the duration of each phoneme | DiffSinger voicebank |
| `dspitch` | Predicts the pitch curve | DiffSinger voicebank |
| `dsvariance` | Dynamics / variable timbre | DiffSinger voicebank |
| Acoustic | Generates the mel-spectrogram | DiffSinger voicebank |
| Vocoder | Mel → audio (wav) | `nsf_hifigan` |
| RVC (opt.) | Converts timbre to another voice | Retrieval-based Voice Conversion |

- One **voice** = one DiffSinger voicebank (`character.yaml`, `ds*` models, default phonemizer).
- Server: **Rust** (`axum`) wrapping ONNX inference with **`ort`** (ONNX Runtime). GPU via CUDA (ORT execution provider).
- Runs as a systemd service; no auto-unloading or short timeouts that kill long renders.

**Language decision: Rust end-to-end.** The neural networks are ONNX models loaded via `ort`, just as OpenUtau runs them in C# without Python. The trade-off of going straight to Rust is that **the phonemizer and feature preparation must be ported** from OpenUtau's C# code, as they do not exist in Rust. Breakdown:

| Part | In Rust | Effort |
|---|---|---|
| HTTP server (`axum`) | Native | Low |
| ONNX inference (`ort`, dur/pitch/variance/acoustic/vocoder) | Native, load & run | Low |
| **Phonemizer** (lyrics→timed phonemes) | **Port from OpenUtau** | **High** |
| Inter-stage feature preparation | **Port from OpenUtau** | **Medium-high** |

The phonemizer is ported per language. **English** (CMUdict) first; Spanish exists and needs mapping to the bank's phoneme set.

### 3.2 VST Plugin (Mac)

Equivalent to ACE Bridge.

- Framework: **JUCE** (C++), VST3 and AU output.
- Custom notes + lyrics UI: DAW MIDI **does not carry syllables**, so the plugin needs its own piano roll or per-note lyric field (like OpenUtau/ACE).
- v1 features: load/write notes, write per-note lyrics, pick a voice, Render button, play back and bounce wav to track.
- Communication: HTTP client talking to the PC API.

> Quick-start alternative: a **standalone app** (not VST) that reads MIDI + lyrics and sends them to the PC. Validates the engine before tackling JUCE, then moves to VST3/AU.

---

## 4. API Contract (PC ↔ Mac)

### `GET /v1/voices`
Lists installed voices.
```json
{ "voices": [ { "id": "es_female_01", "name": "Maria", "language": "es", "type": "diffsinger" } ] }
```

### `POST /v1/render`
Receives a phrase and returns audio.
```json
// Request
{
  "voice": "es_female_01",
  "sample_rate": 44100,
  "tempo": 120,
  "notes": [
    { "start": 0.0, "duration": 0.5, "midi": 60, "lyric": "ho" },
    { "start": 0.5, "duration": 0.5, "midi": 62, "lyric": "la" }
  ],
  "expression": { "vibrato": true, "pitch_bend": [] }   // v2
}
// Response
{ "audio_format": "wav", "sample_rate": 44100, "audio_base64": "..." }
// or binary: Content-Type: audio/wav
```
- `start`/`duration` in seconds; `midi` note number; `lyric` syllable.
- Synchronous render for short phrases; for long phrases, `POST /v1/render` returns `job_id` and is polled via `GET /v1/render/{job_id}`.

---

## 5. Data Model (Plugin)

```
Project
 └─ Track (one voice)
     └─ Phrase
         └─ Note { start, duration, midi, lyric, phonemes?, pitchBend?, vibrato? }
```
- Lyrics are assigned per note (one syllable per note, with rules for sustained notes and melismas).
- The PC phonemizer resolves phonemes; the plugin can display them for editing.

---

## 6. Phases

### Phase 0 — Engine (foundation, in Rust)

> Status 2026-12-18: **done and working on Mac (CPU)**: sings in English with CHiAKi via `/v1/render`. Still needs testing on PC with `cuda`.
- Rust (`cargo`) project with `axum` + `ort`, compiled against ONNX Runtime with CUDA.
- Load a DiffSinger voicebank and its **8** ONNX models: encoder + duration, pitch, and variance predictors, acoustic model, and vocoder (see `voicebanks/CHIAKI.md`).
- Port the **Spanish phonemizer** and feature preparation from OpenUtau.
- Minimal `POST /v1/render` API receiving notes+lyrics and returning wav.
- Test: `curl` with a simple phrase → valid wav.

> Suggested internal order for Phase 0: (a) `axum` responds and loads an ONNX model with `ort`; (b) inference chain with hand-crafted test features; (c) Spanish phonemizer; (d) wire everything into `/v1/render`.

### Phase 1 — Minimal Client on Mac

> Status 2026-12-18: **done**: CLI `client/` (text notation → engine → wav).
- Script/app that reads MIDI + lyrics, calls the API, and plays the result.
- Validates the full Mac→PC→audio pipeline without touching JUCE yet.

### Phase 2 — VST v1
- JUCE plugin (VST3/AU): notes+lyrics editor, voice selector, Render, bounce wav.
- No expression editing yet.

### Phase 3 — Expression (what makes it sound "pro")
- Pitch bend and vibrato editing (DiffSinger pitch/variance models).
- Phrasing, legato, melismas.

### Phase 4 — ACE Studio-style Extras
- Timbre conversion with RVC.
- Choir mode (stacking lines by chord).
- Audio-to-MIDI+lyrics for resynthesizing recorded vocals.

---

## 7. Stack and Hardware

| Piece | Choice | Where |
|---|---|---|
| SVS Engine | DiffSinger (via OpenUtau logic) | PC 4070 |
| Vocoder | nsf_hifigan | PC |
| Voice conversion | RVC / so-vits-svc (optional) | PC |
| API | **Rust** + `axum`, inference with `ort` 2.0.0-rc.15: CPU, CoreML (Mac) or CUDA (PC) | PC or Mac |
| Phonemizer + features | Ported to Rust from OpenUtau (C#) | PC |
| Plugin | JUCE (C++), VST3 + AU | Mac |
| Custom voice (opt.) | NNSVS (trained on recordings) | PC |

- The 4070 (12 GB) is more than enough for DiffSinger; it is lightweight.
- Legal code reference: OpenUtau repository (reading the renderer and phonemizer).

---

## 8. Pending Decisions (confirmed)

1. **Expression in v1 or v2.** Decided: v1 = notes+lyrics→voice; expression (pitch bend/vibrato) in Phase 3.
2. **Voice language(s).** Changed (2026-12-18): **English first** with the CHiAKi voicebank and CMUdict; Spanish next by mapping the phonemizer to the bank's `es/*` symbols.
3. **Standalone first** (Phase 1) or straight to VST. Decided: standalone first to validate the engine.
4. **API output format:** JSON base64 vs binary `audio/wav`. Decided: binary for long phrases.
5. **Engine language.** Decided: **Rust** end-to-end (`axum` + `ort`), porting the phonemizer from OpenUtau.

---

## 9. Legal Note

- All project software is built on open-source components (OpenUtau, DiffSinger, RVC, JUCE).
- ACE Studio is used solely as a product reference from its public documentation; neither its binaries nor its voices are decompiled or copied.
- Voices trained from recordings of a real person require their explicit consent.
