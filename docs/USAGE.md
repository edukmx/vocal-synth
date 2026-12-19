# VocalSynth Usage Guide

This guide explains how to work with **VocalSynth** both in **Standalone** mode (`VocalSynth.app`) and as a **VST3 / CLAP plugin** inside a DAW (Ableton Live, Reaper, Bitwig, etc.).

---

## 1. Starting the Environment

VocalSynth runs as two local components:

1. **Neural engine (`vocalsynth-engine`, port `127.0.0.1:8080`):** runs DiffSinger, the phonemizer, and (optionally) RVC/Whisper.
   ```bash
   ./start_engine.sh
   ```
2. **Editor (`VocalSynth.app` or VST3/CLAP plugin):** multi-track UI, piano roll, real-time playback, and MCP bridge (`127.0.0.1:8085`).

In the bottom status bar you will see a green **`Engine`** indicator when the connection is active. If you run the engine on another address, you can change it in the left sidebar (**Engine**).

---

## 2. Studio Interface

The window is divided into 4 areas:

1. **Top bar:** **Project** menu (`.vsp`, MIDI import/export, WAV export, recents), transport (`Rewind`, `Play/Stop`), `Bar.Beat.Tick` and `mm:ss` clock, **BPM** selector, detected key, **MCP Agents** button, master volume, and render buttons.
2. **Left sidebar (Voice & Expression Inspector):**
   - **Voice** (voicebank), **Language** (`en`, `es`, `ja`, etc.), and **Styles / Speaker Mix** selection (in multi-style banks like Nishiren you can blend multiple embeddings at once).
   - **Global expression:** `Gender` (formant shift), `Tension`, `Breathiness`, `Expressiveness`, and advanced parameters (`Voicing`, `Energy`, `Velocity`).
   - **RVC Timbre (optional):** if you placed `.onnx` models in `voicebanks/_rvc/models/`, you can apply a second-stage timbre conversion on top of the sung voice.
   - **AI Lyrics:** enter a topic/style and click generate to fit syllables to your melody, or paste/edit the full text manually.
3. **Vocal Track Mixer (top):**
   - Shows all parallel tracks with their **time ruler**, **rendered waveform**, and clip block.
   - Per-track controls: **Mute (`M`)**, **Solo (`S`)**, **Volume**, **Stereo Pan**, and buttons to add new tracks, **automatic harmonies**, or a **stereo L/R choir**.
4. **Piano Roll & Expression Lane (bottom):**
   - Edit the active track while viewing notes from other tracks as **ghost notes**.
   - Collapsible bottom lane for drawing **continuous curves** (`Pitch`, `Tension`, `Breathiness`, `Energy`).

---

## 3. Editing Notes and Lyrics in the Piano Roll

- **Create note:** double-click an empty spot in the piano roll (or drag a `.mid` file onto the window).
- **Move note:** drag the note body horizontally or vertically.
- **Resize note:** drag the left or right edge of the note.
- **Delete note:** select the note and press `Delete` / `Backspace`.
- **Edit syllable / word:** double-click a note (or press `Enter` with a note selected). Press `Tab` to jump to the next note. Use `+` to extend the vowel of the previous syllable (melisma).
- **Navigation:** scroll wheel / trackpad to pan; `Cmd` + scroll or pinch to zoom.
- **Play from a point:** click the time ruler and press `Space`.

### Per-Note Expression

Selecting a note reveals the **per-note expression icon bar**:
- **Breathiness**
- **Vibrato**
- **Energy**
- **Attenuation**
- **Pitch cents** (micro-tuning)
- **Tension**

Changes apply only to that note and combine with global expression and continuous curves.

---

## 4. Parallel Voices, Harmonies, and Choirs

- Click **`+`** in the top mixer to add a new track, or use the quick actions to duplicate the melody as a **transposed harmony** (thirds, fifths, octaves) or as a **stereo L/R choir** (two tracks panned left/right with subtle variation).
- Under **Render**, you can render only the active track or **all tracks** and mix them in stereo automatically.

---

## 5. `.vsp` Projects and Export

- **Save / Open project (`.vsp`):** from the **Project** menu or with `Cmd+S`, `Shift+Cmd+S`, `Cmd+O`, `Cmd+N`. You can also drag and drop a `.vsp` or `.mid` directly onto the window.
- **Export MIDI (`.mid`):** exports all tracks with their notes and embedded lyrics.
- **Export WAV (`.wav`):** mixes all audible tracks in stereo. If any track was rendered in fast draft mode (20 steps after editing), VocalSynth automatically re-renders it at **final quality (50 steps)** before opening the save dialog.

---

## 6. Using as a VST3 / CLAP Plugin in a DAW

1. Start the engine (`./start_engine.sh`).
2. Insert **VocalSynth** on an instrument track in your DAW.
3. The plugin automatically follows the DAW's **tempo (BPM)** and **transport** (bar 1 corresponds to time 0 in the piano roll).
4. You can import a `.mid`, draw notes in the editor, or arm **REC** to record notes/chords from your MIDI keyboard (in a chord, simultaneous notes are automatically distributed across choir tracks).

---

## 7. Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Space` | Play / Stop |
| `Cmd + N` | New project |
| `Cmd + O` | Open `.vsp` project |
| `Cmd + S` | Save project |
| `Shift + Cmd + S` | Save project as… |
| `Enter` | Edit lyric of selected note |
| `Tab` | Jump to next note while editing lyrics |
| `Esc` | Close modal / cancel editing |

---

## 8. Quick Troubleshooting

- **"Engine disconnected":** check that `./start_engine.sh` ran without errors and inspect `/tmp/vocalsynth-engine.log`.
- **No voices appear:** verify that `VOCALSYNTH_VOICEBANKS` points to your `voicebanks/` folder and that each bank is extracted into its own subfolder (for example `voicebanks/Chiaki/`).
- **Missing vocoder:** set `VOCALSYNTH_FALLBACK_VOCODER=../voicebanks/Chiaki/dsvocoder` in your environment or in `start_engine.sh`.
