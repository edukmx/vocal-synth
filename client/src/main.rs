//! VocalSynth — cliente mínimo (Fase 1).
//!
//! Lee una melodía en notación de texto, la convierte en la petición de la API
//! (tiempos absolutos en segundos) y la manda al motor; guarda el wav y,
//! opcionalmente, lo reproduce con `afplay` (macOS).
//!
//! Notación (una nota por línea; `#` = comentario):
//!     <sílaba> <nota> <pulsos>
//!     ho  C4  1
//!     la  E4  1
//!     aa  G4  2
//!     -   R   1      # silencio de 1 pulso (nota "R")
//!
//! Uso:
//!     vocalsynth-client cancion.txt [--url http://PC:8080] [--voice ID]
//!                       [--tempo 120] [-o salida.wav] [--play]
//!
//! Desde MIDI (la letra la escribe el LLM del motor, o la das tú):
//!     vocalsynth-client --midi tema.mid --voice chiaki --style "melodic techno"
//!                       [--theme "night drive"] [--melody N] [--chords N]
//!                       [--lyrics "into + the night ..."] [--lyrics-only]
//!                       [-o salida.wav] [--play]
//! Guarda también la letra como canción de texto (salida.txt) para editarla.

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

const USAGE: &str = "uso:
  vocalsynth-client cancion.txt [--url URL] [--voice ID] [--tempo BPM] [-o salida.wav] [--play]
  vocalsynth-client --midi tema.mid --voice ID (--style ESTILO | --lyrics \"w + w ...\")
                    [--theme TEMA] [--melody N] [--chords N] [--lyrics-only] [--keep-gaps] [--transpose ST]
                    [-o salida.wav] [--play]
  timbre/expresión: [--gender F] [--tension F] [--breathiness F] [--voicing F] [--energy F]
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
        out: PathBuf::from("salida.wav"),
        play: false,
    };
    let value = |it: &mut std::iter::Skip<std::env::Args>, flag: &str| -> Result<String> {
        it.next().ok_or_else(|| anyhow!("{flag} necesita valor"))
    };
    let index = |v: String, flag: &str| -> Result<usize> {
        v.parse().with_context(|| format!("{flag} debe ser un número de parte (1, 2...)"))
    };
    let float = |v: String, flag: &str| -> Result<f32> {
        let n: f32 = v.parse().with_context(|| format!("{flag} debe ser un número"))?;
        if !n.is_finite() {
            bail!("{flag} debe ser un número finito");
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
                    .map_err(|_| anyhow!("--transpose necesita un entero de semitonos (-24..24)"))?;
                if !(-24..=24).contains(&args.transpose) {
                    bail!("--transpose debe estar entre -24 y 24");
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
            "--url" => args.url = it.next().ok_or_else(|| anyhow!("--url necesita valor"))?,
            "--voice" => {
                args.voice = value(&mut it, "--voice")?;
                voice_given = true;
            }
            "--tempo" => {
                args.tempo = Some(value(&mut it, "--tempo")?.parse().context("--tempo debe ser un número")?)
            }
            "-o" | "--out" => {
                args.out = it.next().ok_or_else(|| anyhow!("-o necesita valor"))?.into()
            }
            "--play" => args.play = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => bail!("opción desconocida: {other}"),
            other => {
                if args.song.is_some() {
                    bail!("argumento inesperado: {other} (ya se especificó un fichero de canción)");
                }
                args.song = Some(PathBuf::from(other));
            }
        }
    }
    match (&args.song, &args.midi) {
        (None, None) => bail!("falta la canción (.txt) o --midi\n{USAGE}"),
        (Some(_), Some(_)) => bail!("usa un .txt o --midi, no los dos"),
        (None, Some(_)) if args.style.is_none() && args.lyrics.is_none() => {
            bail!("con --midi hace falta --style (letra con LLM) o --lyrics (letra tuya)")
        }
        (None, Some(_)) if !voice_given => bail!("con --midi hace falta --voice (p. ej. chiaki; lista en GET /v1/voices)"),
        _ => {}
    }
    if args.tempo.is_some_and(|t| !t.is_finite() || t <= 0.0) {
        bail!("--tempo debe ser un número finito > 0");
    }
    Ok(args)
}

/// Parsea `--mix "power=0.6,soft=0.4"` en mapa modo -> peso.
fn parse_mix(spec: &str) -> Result<HashMap<String, f32>> {
    let mut out = HashMap::new();
    for entry in spec.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (mode, w) = entry
            .split_once('=')
            .ok_or_else(|| anyhow!("--mix inválido ({entry:?}): usa modo=peso, p. ej. power=0.6,soft=0.4"))?;
        let mode = mode.trim();
        if mode.is_empty() {
            bail!("--mix: nombre de modo vacío en {entry:?}");
        }
        let weight: f32 = w.trim().parse().with_context(|| format!("--mix: peso inválido en {entry:?}"))?;
        if !weight.is_finite() || weight < 0.0 {
            bail!("--mix: el peso debe ser un número finito >= 0 en {entry:?}");
        }
        out.insert(mode.to_string(), weight);
    }
    if out.is_empty() {
        bail!("--mix no contiene ningún modo");
    }
    Ok(out)
}

/// Imprime la letra por frases (un silencio corta la frase).
fn engine(url: &str) -> Result<EngineClient> {
    Ok(EngineClient::new(url, api_key()?))
}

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

/// Modo MIDI: lee el fichero, consigue la letra y devuelve las notas a renderizar.
fn notes_from_midi(args: &Args, path: &std::path::Path) -> Result<(Vec<Note>, f32)> {
    let bytes = std::fs::read(path).with_context(|| format!("leer {}", path.display()))?;
    let song = midi::read(&bytes)?;
    println!("MIDI: {} parte(s), tempo {:.1} BPM{}", song.parts.len(), song.tempo_bpm,
        if song.tempo_changes { " (con cambios de tempo)" } else { "" });
    for (i, p) in song.parts.iter().enumerate() {
        println!("  {}. {}: {} notas, polifonía {}", i + 1, p.label(), p.notes.len(), p.polyphony());
    }
    let (mel, ch) = midi::pick_parts(&song, args.melody, args.chords)?;
    let mut melody = midi::monophonic(&song.parts[mel].notes);
    if args.transpose != 0 {
        for n in &mut melody {
            n.midi = (n.midi as i32 + args.transpose).clamp(0, 127) as u8;
        }
        println!("  melodía transportada {:+} semitonos", args.transpose);
    }
    if !args.keep_gaps {
        // Huecos menores que una semicorchea = legato humanizado, no silencio.
        let closed = midi::close_gaps(&mut melody, 15.0 / song.tempo_bpm);
        if closed > 0 {
            println!("  {closed} hueco(s) de menos de una semicorchea cerrados (--keep-gaps para no tocarlos)");
        }
    }
    let chords = ch.map(|c| song.parts[c].notes.clone()).unwrap_or_default();
    println!("  melodía: parte {} ({} notas){}", mel + 1, melody.len(),
        ch.map(|c| format!(" · acordes: parte {}", c + 1)).unwrap_or_else(|| " · sin acordes".into()));
    let bpm = args.tempo.unwrap_or(song.tempo_bpm as f32);

    let lyrics: Vec<String> = match &args.lyrics {
        Some(text) => {
            let words: Vec<String> = text.split_whitespace().map(str::to_string).collect();
            if words.len() != melody.len() {
                bail!("--lyrics tiene {} tokens y la melodía {} notas (un token por nota; \"+\" alarga la palabra)", words.len(), melody.len());
            }
            words
        }
        None => {
            let style = args.style.as_deref().unwrap_or_default();
            println!("→ letra con LLM, estilo \"{style}\"…");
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
            println!("  tonalidad: {} · acordes: {}", resp.key.as_deref().unwrap_or("?"),
                if prog.is_empty() { "-".to_string() } else { prog.join(" ") });
            println!("  {} · {} intento(s)", resp.model, resp.attempts);
            resp.lyrics
        }
    };
    println!("  letra:");
    print_lyrics(&melody, &lyrics);

    let txt = args.out.with_extension("txt");
    std::fs::write(&txt, song_text(&melody, &lyrics, bpm as f64)).with_context(|| format!("escribir {}", txt.display()))?;
    if song.tempo_changes {
        println!("✓ {} (aviso: el MIDI cambia de tempo y el .txt usa uno solo, {bpm:.2} BPM)", txt.display());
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
            let text = std::fs::read_to_string(song).with_context(|| format!("leer {}", song.display()))?;
            (parse_song(&text, tempo)?, tempo)
        }
        (None, Some(path)) => notes_from_midi(&args, path)?,
        (None, None) => unreachable!("parse_args lo comprueba"),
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
    println!("→ {n} notas ({total:.2} s) a {}/v1/render", args.url.trim_end_matches('/'));
    let r = engine(&args.url)?.render(&req)?;
    std::fs::write(&args.out, &r.wav).with_context(|| format!("escribir {}", args.out.display()))?;
    println!("✓ {} ({} KB)", args.out.display(), r.wav.len() / 1024);
    if r.start_s < 0.0 {
        println!("  (el audio empieza {:.3} s antes del tiempo 0 de la canción)", -r.start_s);
    }

    if args.play {
        let status = std::process::Command::new("afplay").arg(&args.out).status();
        if !matches!(status, Ok(s) if s.success()) {
            eprintln!("(no se pudo reproducir con afplay; abre el wav a mano)");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsea_mezcla_de_modos() {
        let m = parse_mix("power=0.6, soft=0.4").unwrap();
        assert_eq!(m.get("power"), Some(&0.6));
        assert_eq!(m.get("soft"), Some(&0.4));
        assert!(parse_mix("power").is_err());
        assert!(parse_mix("power=-0.1").is_err());
        assert!(parse_mix("").is_err());
    }
}
