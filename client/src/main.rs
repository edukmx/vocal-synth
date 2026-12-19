//! VocalSynth — minimal CLI client (Phase 1).
//!
//! Reads a melody in text notation, converts it into an API request
//! (absolute timestamps in seconds), and sends it to the engine; saves the WAV
//! and optionally plays it back with `afplay` (macOS).
//!
//! Notation (one note per line; `#` = comment):
//!     <syllable> <note> <beats>
//!     ho  C4  1
//!     la  E4  1
//!     aa  G4  2
//!     -   R   1      # 1-beat rest (note "R")
//!
//! Usage:
//!     vocalsynth-client song.txt [--url http://PC:8080] [--voice ID]
//!                       [--tempo 120] [-o output.wav] [--play]
//!
//! From MIDI (lyrics are written by the engine's LLM, or provided by you):
//!     vocalsynth-client --midi track.mid --voice chiaki --style "melodic techno"
//!                       [--theme "night drive"] [--melody N] [--chords N]
//!                       [--lyrics "into + the night ..."] [--lyrics-only]
//!                       [-o output.wav] [--play]
//! Also saves the lyrics as a text song (output.txt) for editing.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{anyhow, bail, Context, Result};
use vocalsynth_shared::api::{plain, Curves, Expression, LyricsRequest, LyricsResponse, Note, RenderRequest};
use vocalsynth_shared::http::{api_key, EngineClient};
use vocalsynth_shared::midi;
use vocalsynth_shared::song::{parse_song, song_text};

struct Args {
    song: Option<PathBuf>,
    midi: Option<PathBuf>,
    style: Option<String>,
    theme: String,
    lyrics: Option<String>,
    melody: Option<usize>,
    chords: Option<usize>,
    lyrics_only: bool,
    keep_gaps: bool,
    transpose: i32,
    url: String,
    voice: String,
    language: String,
    tempo: Option<f32>,
    expression: Expression,
    out: PathBuf,
    play: bool,
}

const USAGE: &str = "usage:
  vocalsynth-client song.txt [--url URL] [--voice ID] [--tempo BPM] [-o output.wav] [--play]
  vocalsynth-client --midi track.mid --voice ID (--style STYLE | --lyrics \"w + w ...\")
                    [--theme THEME] [--melody N] [--chords N] [--lyrics-only] [--keep-gaps] [--transpose ST]
                    [-o output.wav] [--play]
  timbre/expression: [--gender F] [--tension F] [--breathiness F] [--voicing F] [--energy F]
                     [--velocity F] [--expr F] [--mix \"power=0.6,soft=0.4\"]";

fn parse_args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let mut args = Args {
        song: None,
        midi: None,
        style: None,
        theme: String::new(),
        lyrics: None,
        melody: None,
        chords: None,
        lyrics_only: false,
        keep_gaps: false,
        transpose: 0,
        url: std::env::var("VOCALSYNTH_URL").unwrap_or_else(|_| "http://localhost:8080".into()),
        voice: "placeholder_tone".into(),
        language: "en".into(),
        tempo: None,
        expression: Expression::default(),
        out: PathBuf::from("output.wav"),
        play: false,
    };
    let value = |it: &mut std::iter::Skip<std::env::Args>, flag: &str| -> Result<String> {
        it.next().ok_or_else(|| anyhow!("{flag} requires a value"))
    };
    let index = |v: String, flag: &str| -> Result<usize> {
        v.parse().with_context(|| format!("{flag} must be a part number (1, 2...)"))
    };
    let float = |v: String, flag: &str| -> Result<f32> {
        let n: f32 = v.parse().with_context(|| format!("{flag} must be a number"))?;
        if !n.is_finite() {
            bail!("{flag} must be a finite number");
        }
        Ok(n)
    };
    let mut voice_given = false;
    while let Some(a) = it.next() {
        match a.as_str() {
            "--keep-gaps" => args.keep_gaps = true,
            "--transpose" => {
                args.transpose = value(&mut it, "--transpose")?
                    .parse()
                    .map_err(|_| anyhow!("--transpose requires an integer number of semitones (-24..24)"))?;
                if !(-24..=24).contains(&args.transpose) {
                    bail!("--transpose must be between -24 and 24");
                }
            }
            "--midi" => args.midi = Some(value(&mut it, "--midi")?.into()),
            "--style" => args.style = Some(value(&mut it, "--style")?),
            "--theme" => args.theme = value(&mut it, "--theme")?,
            "--lyrics" => args.lyrics = Some(value(&mut it, "--lyrics")?),
            "--melody" => args.melody = Some(index(value(&mut it, "--melody")?, "--melody")?),
            "--chords" => args.chords = Some(index(value(&mut it, "--chords")?, "--chords")?),
            "--lyrics-only" => args.lyrics_only = true,
            "--gender" => args.expression.gender = float(value(&mut it, "--gender")?, "--gender")?,
            "--tension" => args.expression.tension = float(value(&mut it, "--tension")?, "--tension")?,
            "--breathiness" => args.expression.breathiness = float(value(&mut it, "--breathiness")?, "--breathiness")?,
            "--voicing" => args.expression.voicing = float(value(&mut it, "--voicing")?, "--voicing")?,
            "--energy" => args.expression.energy = float(value(&mut it, "--energy")?, "--energy")?,
            "--velocity" => args.expression.velocity = float(value(&mut it, "--velocity")?, "--velocity")?,
            "--expr" => args.expression.expr = float(value(&mut it, "--expr")?, "--expr")?,
            "--mix" => args.expression.speaker_mix = parse_mix(&value(&mut it, "--mix")?)?,
            "--lang" => args.language = value(&mut it, "--lang")?,
            "--url" => args.url = it.next().ok_or_else(|| anyhow!("--url requires a value"))?,
            "--voice" => {
                args.voice = value(&mut it, "--voice")?;
                voice_given = true;
            }
            "--tempo" => {
                args.tempo = Some(value(&mut it, "--tempo")?.parse().context("--tempo must be a number")?)
            }
            "-o" | "--out" => {
                args.out = it.next().ok_or_else(|| anyhow!("-o requires a value"))?.into()
            }
            "--play" => args.play = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => bail!("unknown option: {other}"),
            other => {
                if args.song.is_some() {
                    bail!("unexpected argument: {other} (a song file was already specified)");
                }
                args.song = Some(PathBuf::from(other));
            }
        }
    }
    match (&args.song, &args.midi) {
        (None, None) => bail!("missing song (.txt) or --midi\n{USAGE}"),
        (Some(_), Some(_)) => bail!("use either a .txt file or --midi, not both"),
        (None, Some(_)) if args.style.is_none() && args.lyrics.is_none() => {
            bail!("--midi requires --style (LLM lyrics) or --lyrics (your own lyrics)")
        }
        (None, Some(_)) if !voice_given => bail!("--midi requires --voice (e.g. chiaki; list via GET /v1/voices)"),
        _ => {}
    }
    if args.tempo.is_some_and(|t| !t.is_finite() || t <= 0.0) {
        bail!("--tempo must be a finite number > 0");
    }
    Ok(args)
}

/// Parses `--mix "power=0.6,soft=0.4"` into a mode -> weight map.
fn parse_mix(spec: &str) -> Result<HashMap<String, f32>> {
    let mut out = HashMap::new();
    for entry in spec.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (mode, w) = entry
            .split_once('=')
            .ok_or_else(|| anyhow!("invalid --mix ({entry:?}): use mode=weight, e.g. power=0.6,soft=0.4"))?;
        let mode = mode.trim();
        if mode.is_empty() {
            bail!("--mix: empty mode name in {entry:?}");
        }
        let weight: f32 = w.trim().parse().with_context(|| format!("--mix: invalid weight in {entry:?}"))?;
        if !weight.is_finite() || weight < 0.0 {
            bail!("--mix: weight must be a finite number >= 0 in {entry:?}");
        }
        out.insert(mode.to_string(), weight);
    }
    if out.is_empty() {
        bail!("--mix contains no modes");
    }
    Ok(out)
}

fn engine(url: &str) -> Result<EngineClient> {
    Ok(EngineClient::new(url, api_key()?))
}

/// Prints lyrics phrase by phrase (a rest breaks the phrase).
fn print_lyrics(notes: &[midi::MidiNote], lyrics: &[String]) {
    let mut line = String::new();
    for (i, (n, w)) in notes.iter().zip(lyrics).enumerate() {
        if i > 0 && n.start - notes[i - 1].end() >= 0.0116 {
            println!("    {}", line.trim());
            line.clear();
        }
        if w == "+" {
            line.push_str(" ~");
        } else {
            line.push(' ');
            line.push_str(w);
        }
    }
    println!("    {}", line.trim());
}

/// MIDI mode: reads the file, obtains lyrics, and returns the notes to render.
fn notes_from_midi(args: &Args, path: &std::path::Path) -> Result<(Vec<Note>, f32)> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let song = midi::read(&bytes)?;
    println!("MIDI: {} part(s), tempo {:.1} BPM{}", song.parts.len(), song.tempo_bpm,
        if song.tempo_changes { " (with tempo changes)" } else { "" });
    for (i, p) in song.parts.iter().enumerate() {
        println!("  {}. {}: {} notes, polyphony {}", i + 1, p.label(), p.notes.len(), p.polyphony());
    }
    let (mel, ch) = midi::pick_parts(&song, args.melody, args.chords)?;
    let mut melody = midi::monophonic(&song.parts[mel].notes);
    if args.transpose != 0 {
        for n in &mut melody {
            n.midi = (n.midi as i32 + args.transpose).clamp(0, 127) as u8;
        }
        println!("  melody transposed {:+} semitones", args.transpose);
    }
    if !args.keep_gaps {
        // Gaps shorter than a sixteenth note = humanized legato, not a rest.
        let closed = midi::close_gaps(&mut melody, 15.0 / song.tempo_bpm);
        if closed > 0 {
            println!("  closed {closed} gap(s) shorter than a sixteenth note (--keep-gaps to preserve)");
        }
    }
    let chords = ch.map(|c| song.parts[c].notes.clone()).unwrap_or_default();
    println!("  melody: part {} ({} notes){}", mel + 1, melody.len(),
        ch.map(|c| format!(" · chords: part {}", c + 1)).unwrap_or_else(|| " · no chords".into()));
    let bpm = args.tempo.unwrap_or(song.tempo_bpm as f32);

    let lyrics: Vec<String> = match &args.lyrics {
        Some(text) => {
            let words: Vec<String> = text.split_whitespace().map(str::to_string).collect();
            if words.len() != melody.len() {
                bail!("--lyrics has {} tokens and the melody has {} notes (one token per note; \"+\" extends the word)", words.len(), melody.len());
            }
            words
        }
        None => {
            let style = args.style.as_deref().unwrap_or_default();
            println!("→ generating lyrics with LLM, style \"{style}\"…");
            let req = LyricsRequest {
                voice: args.voice.clone(),
                notes: plain(&melody),
                chords: plain(&chords),
                style: style.to_string(),
                theme: args.theme.clone(),
                tempo: bpm,
            };
            let resp: LyricsResponse = engine(&args.url)?.lyrics(&req)?;
            let prog: Vec<&str> = resp.chords.iter().map(|c| c.name.as_str()).collect();
            println!("  key: {} · chords: {}", resp.key.as_deref().unwrap_or("?"),
                if prog.is_empty() { "-".to_string() } else { prog.join(" ") });
            println!("  {} · {} attempt(s)", resp.model, resp.attempts);
            resp.lyrics
        }
    };
    println!("  lyrics:");
    print_lyrics(&melody, &lyrics);

    let txt = args.out.with_extension("txt");
    std::fs::write(&txt, song_text(&melody, &lyrics, bpm as f64)).with_context(|| format!("write {}", txt.display()))?;
    if song.tempo_changes {
        println!("✓ {} (warning: MIDI has tempo changes and .txt uses a single tempo, {bpm:.2} BPM)", txt.display());
    } else {
        println!("✓ {}", txt.display());
    }

    let notes = melody
        .iter()
        .zip(lyrics)
        .map(|(n, lyric)| Note { start: n.start as f32, duration: n.duration as f32, midi: n.midi, lyric, expr: Default::default() })
        .collect();
    Ok((notes, bpm))
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let (notes, tempo) = match (&args.song, &args.midi) {
        (Some(song), _) => {
            let tempo = args.tempo.unwrap_or(120.0);
            let text = std::fs::read_to_string(song).with_context(|| format!("read {}", song.display()))?;
            (parse_song(&text, tempo)?, tempo)
        }
        (None, Some(path)) => notes_from_midi(&args, path)?,
        (None, None) => unreachable!("checked by parse_args"),
    };
    if args.lyrics_only {
        return Ok(());
    }
    let n = notes.len();
    let total: f32 = notes.last().map(|x| x.start + x.duration).unwrap_or(0.0);

    let req = RenderRequest {
        voice: args.voice.clone(),
        sample_rate: 44_100,
        tempo,
        language: args.language.clone(),
        notes,
        expression: args.expression,
        curves: Curves::default(),
    };
    println!("→ {n} notes ({total:.2} s) to {}/v1/render", args.url.trim_end_matches('/'));
    let r = engine(&args.url)?.render(&req)?;
    std::fs::write(&args.out, &r.wav).with_context(|| format!("write {}", args.out.display()))?;
    println!("✓ {} ({} KB)", args.out.display(), r.wav.len() / 1024);
    if r.start_s < 0.0 {
        println!("  (audio starts {:.3} s before song time 0)", -r.start_s);
    }

    if args.play {
        let status = std::process::Command::new("afplay").arg(&args.out).status();
        if !matches!(status, Ok(s) if s.success()) {
            eprintln!("(could not play with afplay; open the WAV manually)");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mode_mix() {
        let m = parse_mix("power=0.6, soft=0.4").unwrap();
        assert_eq!(m.get("power"), Some(&0.6));
        assert_eq!(m.get("soft"), Some(&0.4));
        assert!(parse_mix("power").is_err());
        assert!(parse_mix("power=-0.1").is_err());
        assert!(parse_mix("").is_err());
    }
}
