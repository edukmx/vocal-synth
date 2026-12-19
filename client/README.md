# VocalSynth — Minimal CLI Client (Phase 1)

CLI for macOS (and cross-platform): reads a text melody, sends it to the engine (`/v1/render`), and saves or plays the wav.

```bash
cd client
cargo build --release
VOCALSYNTH_API_KEY=your_key ./target/release/vocalsynth-client examples/hello_es.txt \
  --url http://PC_IP:8080 --tempo 100 --play
```

Options: `--url` (or `VOCALSYNTH_URL`), `--voice ID`, `--tempo BPM` (120 by default), `-o output.wav`, `--play` (uses `afplay`).

## Notation

One note per line: `<syllable> <note> <beats>`. `#` starts a comment. `R` is a rest.

```
o   C4  1
la  E4  1
-   R   0.5
que G4  1
tal E4  2
```

Notes like `C4`, `F#3`, `Bb4`, or a MIDI number (`60`). The client computes timings in seconds from the tempo.

## Real English Voice

With the engine running with CHiAKi (see `../engine/README.md`), use `--voice chiaki` and
write one English word per note. `+` continues the previous word (next syllable or
melisma). Example in `examples/hello.txt`:

```bash
./target/release/vocalsynth-client examples/hello.txt --voice chiaki --tempo 110 --play
```

## From a MIDI File

`--midi` reads a `.mid` file (respecting tempo changes). Each track+channel with notes is a
"part": the melody is the monophonic part with the most notes, and chords are the most polyphonic
of the remaining parts; you can pick them manually with `--melody N` and `--chords N` (the client
lists available parts). If melody notes overlap (legato), each note is trimmed where the next begins,
and gaps shorter than a sixteenth note are closed (recorded or humanized clips rarely have perfectly
abutting notes, and every tiny gap would break the phrase); `--keep-gaps` leaves them untouched.
With `--midi`, `--voice` is required.

Lyrics are written by the engine's LLM (`--style`, optional `--theme`) or provided directly
(`--lyrics`, one token per note). The lyrics are always saved as a text song alongside the wav
(`output.txt`) so you can edit and re-render them.

```bash
# LLM writes the lyrics and CHiAKi sings
./target/release/vocalsynth-client --midi ../examples/demo_melodic_techno.mid --voice chiaki \
    --style "melodic techno" --theme "night drive" -o ../renders/midi/demo.wav --play

# Lyrics only, without rendering
./target/release/vocalsynth-client --midi track.mid --voice chiaki --style house --lyrics-only

# Custom lyrics (18 notes in the demo)
./target/release/vocalsynth-client --midi ../examples/demo_melodic_techno.mid --voice chiaki \
    --lyrics "lost in the night + we fall away + hold on to me now never + let go"
```

Tests: `cargo test`.
