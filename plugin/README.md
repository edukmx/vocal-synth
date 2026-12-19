# VocalSynth — Plugin & Standalone App

Vocal editor: load a MIDI file, let AI write lyrics (key, chords, and per-note syllables), edit
word by word on the piano roll, and have the engine sing it. Formats: **standalone app**, **VST3**, and **CLAP**.

![interface](../renders/plugin_ui.jpg)

## Build

```sh
cd plugin
cargo xtask bundle vocalsynth-plugin --release   # target/bundled/vocalsynth-plugin.{vst3,clap}
cargo build --release --bin vocalsynth && scripts/make_app.sh   # target/bundled/VocalSynth.app
```

To use the VST3 in Ableton: copy `vocalsynth-plugin.vst3` to `~/Library/Audio/Plug-Ins/VST3/`.

## Usage

1. Start the engine (see `engine/README.md`), preferably local-only: `VOCALSYNTH_ADDR=127.0.0.1:8080`.
2. Open `VocalSynth.app`. It connects automatically to `http://127.0.0.1:8080` (change it under **Engine**, left panel).
3. **Melody (MIDI):** enter the `.mid` path and click Load (or drag it onto the window). Pick the vocal
   part and the chord part.
4. **AI Lyrics:** style and theme → Generate lyrics. The detected key and chords appear at the top.
5. **Edit:** double-click a note (or press Enter with a note selected) to change its word; Tab moves
   to the next note; `+` extends the previous word. "Full text" lets you paste the entire lyrics.
   Without lyrics, every note sings "la".
6. **Render voice** and press **Space** to listen. Click the ruler to play from that position.
   **Export WAV** saves it next to the MIDI (`<track>_vocal.wav`).

Scroll wheel / trackpad: pan; Cmd+scroll or pinch: zoom.

Inside a DAW, the vocal follows host transport: bar 1 corresponds to MIDI time 0.

## Engine API Key

If the engine uses `VOCALSYNTH_API_KEY`, the plugin reads it from the environment or from
`~/.config/vocalsynth/api.key` (`0600` permissions). It is never saved inside the DAW project.
The DeepInfra key lives only in the engine.

## Layout

- `src/lib.rs`: the plugin (parameters, `process`, VST3/CLAP export).
- `src/playback.rs`: lock-free playback on the audio thread (`try_lock` track, generation swap).
- `src/editor.rs`: UI and engine calls on background threads.
- `src/roll.rs`: piano roll (keyboard, ruler, chords, notes with syllables, waveform).
- `src/theme.rs`: visual theme.
- `src/state.rs`: project-persisted state (MIDI, selections, lyrics).
- `../shared`: code shared with the CLI client (MIDI, API contract, HTTP).

## Pending

- Per-note expression: energy, breathiness, tension, vibrato, and vocal fry/rasp. Both voicebanks
  support breathiness and tension; Nishiren also supports voicing.
- Live MIDI capture from the DAW track in Ableton (currently loads a `.mid` file).
