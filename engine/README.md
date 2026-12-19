# VocalSynth — Engine

Rust HTTP API that receives **notes + lyrics** and returns **wav**. See `../SPECS.md`.

Status: **sings in English with real DiffSinger voicebanks** (CHiAKi and Nishiren), on CPU on macOS.
Verified: per-note pitch measured in rendered audio for both voices; pronunciation listened to and
intelligible (CHiAKi 2026-12-18; Nishiren 2026-12-19, using its own dictionary).
Also includes a test voice (`placeholder_tone`, a sine wave per note) that works without models.

## Build and Run

```bash
cd engine
# Test voice only (does not require ONNX Runtime):
cargo build --release
# With real voices. CPU on any machine; GPU with `coreml` (Mac) or `cuda` (PC):
cargo build --release --features onnx

VOCALSYNTH_API_KEY=your_api_key \
VOCALSYNTH_VOICEBANKS=../voicebanks \
VOCALSYNTH_CMUDICT=../dicts/cmudict.dict \
./target/release/vocalsynth-engine
```

Environment variables:
- `VOCALSYNTH_ADDR`: bind address (default `0.0.0.0:8080`).
- `VOCALSYNTH_API_KEY`: if set, requires `Authorization: Bearer <key>`. Otherwise the API is open.
- `VOCALSYNTH_VOICEBANKS`: directory with one DiffSinger voicebank per subfolder. Each becomes a
  voice whose ID is the lowercase folder name (`Chiaki` → `chiaki`).
- `VOCALSYNTH_VOICEBANK`: a single bank (can be combined with the above; never loaded twice).
- `VOCALSYNTH_FALLBACK_VOCODER`: vocoder folder (containing `vocoder.yaml`) for banks that do not
  bundle their own (e.g. Lem). Recommended: `../voicebanks/Chiaki/dsvocoder` (Apache 2.0).
- `VOCALSYNTH_CMUDICT`: required for real voices (all sing in English using CMUdict).

Supported voicebanks: OpenUtau banks with `dsconfig.yaml` at the root, `dsdur/` and `dspitch/`
folders (and optionally `dsvariance/`) with their models, vocoder, and the 39 English phonemes
(with `en/` prefix or monolingual without prefix). Both `languages.json` and `speakers` are optional
(supports monolingual and single-speaker banks without `.emb`). Tested: CHiAKi v1.8.1 and Nishiren
v2.1. The engine adapts to differences between banks:
- Each model only receives the inputs it declares (`depth`, `voicing`, `note_rest`,
  `word_div`, ...). If it requires an unsupported input, the bank is skipped with its name logged.
- Each stage uses its own phoneme ID table and its own embedding size.
- The vocoder is looked up in the folder specified by `dsconfig.yaml` or, if missing, in `dsvocoder/`.
- Each voice mode (speaker) in a bank becomes a separate voice. The first gets the bank ID and the
  rest get `<bank>_<mode>`: Nishiren exposes `nishiren` (Standard), `nishiren_sweet`, `nishiren_soft`,
  `nishiren_power`, `nishiren_emotional`, `nishiren_screamo`, and `nishiren_2p`. Modes of the same
  bank share loaded models in memory and render sequentially.

A bank that does not meet requirements is skipped at startup with a log warning explaining why; the
remaining banks continue loading.

`ort` is pinned to **2.0.0-rc.15** (2.x is still prerelease), with `ort/std` and native TLS.
The `coreml` feature compiles; measuring which model stages it actually accelerates is still pending.

## Endpoints

- `GET /health` → `ok`
- `GET /v1/voices` → list of voices (`placeholder_tone` plus one per loaded voicebank)
- `POST /v1/render` → JSON body `{voice, sample_rate, tempo, notes[], expression?}`, returns `audio/wav`.
  Sample 0 is song time 0; if the first consonant starts before 0, the `X-Audio-Start-Seconds` header
  reports by how much (negative). DiffSinger voices use the bank's native `sample_rate` (indicated in
  the WAV header). Invalid input/lyrics → 400.
  `expression` (optional) tunes timbre and style on the fly: `gender` (`-1..1`), `tension`
  (`-10..10`), `breathiness` / `voicing` / `energy` (dB offsets, `-48..48`), `velocity` (`0.25..4`),
  `expr` (`0..2`), and `speaker_mix` (e.g. `{"power": 0.6, "soft": 0.4}`, normalized to 1.0).
- `POST /v1/phonemize` → timed phonemes from the Spanish phonemizer (debugging, no audio)
- `POST /v1/lyrics` → LLM writes lyrics for a melody (see below). 503 if no API key is configured.

### AI Lyrics (`POST /v1/lyrics`)

Body: `{voice, notes[{start,duration,midi}], chords[...], style, theme, tempo}`. `notes` is the
melody (one note at a time); `chords` is the optional accompaniment. Response:
`{key, chords[{start,end,name}], lyrics[], attempts, model}`, with one token per note (word or `+`).

- The engine estimates the key (Krumhansl profiles, with the first chord root breaking ties between
  relative keys, e.g. C major / A minor) and labels the chords. It passes this to the LLM along with
  the style, theme, and each phrase note by note (pitch, short/long, underlying chord).
- Every word is validated against **that voice's** pronunciation (bank dictionary and CMUdict): it
  must exist and not have more syllables than the notes it spans. If anything fails, the engine
  returns the list of errors to the LLM and retries (up to 3 attempts); if it still fails, returns
  422 with the error list.
- Style changes the lyrics (register, repetition, density), not how the voice sings.
- Provider: DeepSeek on DeepInfra (OpenAI-compatible API). Environment variables:
  - Key: `DEEPINFRA_API_KEY`, or `~/.config/vocalsynth/deepinfra.key` with `0600` permissions
    (the engine refuses to start if the file is readable by other users). The key lives only in the engine.
  - `VOCALSYNTH_LLM_MODEL` (default `deepseek-ai/DeepSeek-V4.1-Flash-1214`).
  - `VOCALSYNTH_LLM_URL` (default `https://api.deepinfra.com/v1/openai`).
  - `VOCALSYNTH_DEBUG_LLM=1` prints the response and token usage.
- Tested with DeepSeek V4.1 Flash 1214 on 2026-12-19: 13–17 s per lyric set (mostly reasoning,
  ~1,200–1,700 tokens), ~\$0.0005 per lyric set, valid on the first try. The `-1207` version does
  not exist on DeepInfra (404).

### Lyrics for Real Voices (English)

- One English word per note. Looked up first in the bank's own dictionary (`dsdur/dsdict-en.yaml`,
  just like OpenUtau) and, if not found, in CMUdict (126,052 words). Nishiren ships pronunciations
  for ~38,000 words (reduced vowels `ax`, flaps `dx`); common words (love, my, you...) come from
  CMUdict, just as in OpenUtau.
- `+` on a note = continues the previous word: next syllable (`hello` + `+` → "hel" / "lo") or
  melisma if no syllables remain.
- `AP` or `br` = breath. Gaps between notes are rests.
- A word missing from CMUdict returns 400 with the offending word.

## How Real Voices Work (`src/diffsinger.rs`)

8 ONNX models per voicebank (exact contract in `../voicebanks/CHIAKI.md`):
duration (encoder + predictor) → pitch (encoder + predictor) → variance
(encoder + predictor: breathiness, tension) → acoustic (mel) → vocoder (waveform).

Conventions follow OpenUtau (`OpenUtau.Core/DiffSinger`, MIT): 500 ms padding per phrase for
leading consonants, onset consonants belong to the previous word, the vowel lands on its note onset,
8 silence frames at start and end, 11.61 ms frames with cumulative rounding, pitch in MIDI and f0 in
Hz for acoustic and vocoder. Steps: pitch 10, variance 40, acoustic 20; depth 0.3.

Measured performance on M4 Max (CPU): ~2.2 s compute for 6.6 s of audio.

## Tools

`render_test` prints the frames of each phoneme and the range of variance curves; with
`VOCALSYNTH_DEBUG_CURVES=1` it also prints the mean of each curve per phoneme.

```bash
# Inputs/outputs of any ONNX model
cargo run --release --features onnx --bin inspect -- model.onnx
# Standalone render ("I love you so much") with per-note pitch verification
cargo run --release --features onnx --bin render_test -- ../voicebanks/Chiaki ../dicts/cmudict.dict output.wav
```

## Spanish Phonemizer (`src/phonemizer.rs`)

Rule-based G2P: vowels, digraphs (ch, ll, rr, qu, gu/gü), c/g before e/i, ñ, j, z, v, silent h, x.
Seseo by default (`const SESEO`). Still **not wired to CHiAKi**: CHiAKi uses its own `es/*` symbols
(language 4) which must be mapped before singing in Spanish.

Limitations: word-initial `r`/`rr`, diphthongs (weak i/u as glides).

## Pending

- Spanish with CHiAKi: map the phonemizer to the bank's `es/*` symbols.
- Benchmark `coreml` (Mac) and `cuda` (PC).
- Banks with alternative layouts (no `dsvariance`, no language IDs, single unprefixed language in
  models): currently skipped on load.
- Expression (Phase 3): manual gender, tension, breathiness, and pitch curves.
- Plugin (VST3 + standalone) calling `/v1/lyrics` and `/v1/render`.

## Layout

```
engine/
├─ Cargo.toml             # deps; features onnx / cuda / coreml
├─ src/
│  ├─ main.rs             # axum server, routes, auth, wav
│  ├─ lib.rs              # engine modules
│  ├─ types.rs            # API contract (Note, RenderRequest, Voice)
│  ├─ engine.rs           # voice selection, audio alignment to t=0
│  ├─ diffsinger.rs       # 8-model pipeline (feature onnx)
│  ├─ en_g2p.rs           # English G2P with CMUdict
│  ├─ lyrics.rs           # key, chords, phrases, prompt, and lyric validation
│  ├─ songwriter.rs       # lyrics = LLM + validation + retries
│  ├─ llm.rs              # chat client (DeepInfra)
│  ├─ phonemizer.rs       # Spanish G2P
│  └─ bin/                # inspect, render_test
└─ scripts/test.sh        # curl smoke test
```

## Installed Voices

| Voice | Type | Modes | Notes |
|---|---|---|---|
| CHiAKi | female | chiaki | own pitch model |
| Nishiren | female | Standard, Sweet, Soft, Power, Emotional, Screamo, 2P | own pitch model |
| Hanami Hoshino | female (F3–A5) | Root, Fragrance, Nectar | phonemes in `phonemes.txt`; vocoder is noncommercial |
| Lem DS 2.5 | male, baritone (A2–D5) | Civet, Phascogale, Quoll | no pitch model: rule-generated pitch curve (`rule_pitch`: portamento + vibrato); needs `VOCALSYNTH_FALLBACK_VOCODER` |

For male voices, lower the melody: `vocalsynth-client ... --transpose -12`.
