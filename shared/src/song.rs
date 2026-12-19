//! La canción de texto (`<sílaba> <nota> <pulsos>`) y la letra por frases.

use std::ops::Range;

use anyhow::{anyhow, bail, Context, Result};

use crate::api::Note;
use crate::midi::MidiNote;

/// Un hueco de al menos un frame del motor (11,6 ms) es un silencio y corta la frase.
pub const PHRASE_GAP_S: f64 = 0.0116;

/// "C4" -> 60, "F#3" -> 54, "Bb4" -> 70. También acepta un número MIDI ("60").
pub fn note_to_midi(s: &str) -> Result<u8> {
    if let Ok(n) = s.parse::<u8>() {
        if n <= 127 {
            return Ok(n);
        }
    }
    let mut chars = s.chars();
    let letter = chars.next().ok_or_else(|| anyhow!("nota vacía"))?;
    let base: i32 = match letter.to_ascii_uppercase() {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => bail!("nota inválida: {s}"),
    };
    let rest: String = chars.collect();
    let (acc, oct) = if let Some(r) = rest.strip_prefix('#') {
        (1, r)
    } else if let Some(r) = rest.strip_prefix('b') {
        (-1, r)
    } else {
        (0, rest.as_str())
    };
    let octave: i32 = oct.parse().with_context(|| format!("octava inválida en {s}"))?;
    let midi = 12 * (octave + 1) + base + acc;
    if !(0..=127).contains(&midi) {
        bail!("nota fuera de rango MIDI: {s}");
    }
    Ok(midi as u8)
}

/// Nombre con bemoles ("Bb4"): en el .txt "#" empieza un comentario.
pub fn note_name(midi: u8) -> String {
    const NAMES: [&str; 12] = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
    format!("{}{}", NAMES[(midi % 12) as usize], midi as i32 / 12 - 1)
}

/// Convierte el texto de la canción en notas con tiempos absolutos.
pub fn parse_song(text: &str, tempo: f32) -> Result<Vec<Note>> {
    let sec_per_beat = 60.0 / tempo;
    let mut t = 0.0_f32;
    let mut notes = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 3 {
            bail!("línea {}: se esperaba '<sílaba> <nota> <pulsos>', hay: {raw:?}", i + 1);
        }
        let beats: f32 = parts[2].parse().with_context(|| format!("línea {}: pulsos inválidos", i + 1))?;
        if !beats.is_finite() || beats <= 0.0 {
            bail!("línea {}: los pulsos deben ser un número finito > 0", i + 1);
        }
        let dur = beats * sec_per_beat;
        if !parts[1].eq_ignore_ascii_case("R") {
            let midi = note_to_midi(parts[1]).with_context(|| format!("línea {}", i + 1))?;
            notes.push(Note { start: t, duration: dur, midi, lyric: parts[0].to_string(), expr: Default::default() });
        }
        t += dur;
    }
    if notes.is_empty() {
        bail!("la canción no tiene notas");
    }
    Ok(notes)
}

/// Notas + letra -> canción de texto (`<sílaba> <nota> <pulsos>`, silencios con R).
pub fn song_text(notes: &[MidiNote], lyrics: &[String], bpm: f64) -> String {
    let beats = |s: f64| {
        let b = format!("{:.4}", s * bpm / 60.0);
        b.trim_end_matches('0').trim_end_matches('.').to_string()
    };
    let mut out = format!("# tempo {bpm:.2} BPM (usa --tempo {bpm:.2} al renderizar este fichero)\n");
    let mut t = 0.0;
    for (n, word) in notes.iter().zip(lyrics) {
        if n.start - t > 0.001 {
            out.push_str(&format!("-  R  {}\n", beats(n.start - t)));
        }
        out.push_str(&format!("{word}  {}  {}\n", note_name(n.midi), beats(n.duration)));
        t = n.end();
    }
    out
}

/// Índices de nota de cada frase (un silencio corta la frase). Notas ordenadas.
pub fn phrase_ranges(notes: &[MidiNote]) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut from = 0;
    for i in 1..notes.len() {
        if notes[i].start - notes[i - 1].end() >= PHRASE_GAP_S {
            out.push(from..i);
            from = i;
        }
    }
    if !notes.is_empty() {
        out.push(from..notes.len());
    }
    out
}

/// Letra (un token por nota) -> texto editable: una línea por frase, tokens con espacios.
pub fn lyrics_to_lines(notes: &[MidiNote], lyrics: &[String]) -> String {
    phrase_ranges(notes)
        .into_iter()
        .map(|r| lyrics.get(r).map(|w| w.join(" ")).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Texto editable -> letra (un token por nota). Los errores dicen qué línea no cuadra.
/// Las líneas vacías se ignoran.
pub fn lines_to_lyrics(text: &str, notes: &[MidiNote]) -> Result<Vec<String>, Vec<String>> {
    let ranges = phrase_ranges(notes);
    let lines: Vec<Vec<String>> = text
        .lines()
        .map(|l| l.split_whitespace().map(str::to_string).collect::<Vec<_>>())
        .filter(|l| !l.is_empty())
        .collect();
    let mut problems = Vec::new();
    if lines.len() != ranges.len() {
        problems.push(format!("hay {} línea(s) y la melodía tiene {} frase(s)", lines.len(), ranges.len()));
    }
    for (i, (line, r)) in lines.iter().zip(&ranges).enumerate() {
        if line.len() != r.len() {
            problems.push(format!("línea {}: {} palabra(s) para {} nota(s)", i + 1, line.len(), r.len()));
        }
        if line.first().is_some_and(|w| w == "+") {
            problems.push(format!("línea {}: una frase no puede empezar con \"+\"", i + 1));
        }
    }
    if problems.is_empty() {
        Ok(lines.into_iter().flatten().collect())
    } else {
        Err(problems)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi;

    fn n(start: f64, duration: f64, midi: u8) -> MidiNote {
        MidiNote { start, duration, midi }
    }

    #[test]
    fn notas_a_midi() {
        assert_eq!(note_to_midi("C4").unwrap(), 60);
        assert_eq!(note_to_midi("A4").unwrap(), 69);
        assert_eq!(note_to_midi("F#3").unwrap(), 54);
        assert_eq!(note_to_midi("Bb4").unwrap(), 70);
        assert_eq!(note_to_midi("64").unwrap(), 64);
        assert!(note_to_midi("H4").is_err());
    }

    #[test]
    fn cancion_a_tiempos() {
        let song = "ho C4 1\n# comentario\nla E4 1\n- R 1\naa G4 2\n";
        let notes = parse_song(song, 120.0).unwrap(); // 0.5 s por pulso
        assert_eq!(notes.len(), 3);
        assert_eq!(notes[1].start, 0.5);
        assert_eq!(notes[2].start, 1.5); // tras el silencio
        assert_eq!(notes[2].duration, 1.0);
    }

    #[test]
    fn midi_a_cancion_de_texto() {
        let song = midi::read(&midi::tests::sample_smf()).unwrap();
        let mut mel = midi::monophonic(&song.parts[0].notes);
        mel[2].midi = 70; // Bb4 / A#4: no debe escribirse con "#"
        let words: Vec<String> = ["into", "+", "the", "night"].iter().map(|w| w.to_string()).collect();
        let txt = song_text(&mel, &words, 120.0);
        let back = parse_song(&txt, 120.0).unwrap();
        assert_eq!(back.iter().map(|n| n.lyric.as_str()).collect::<Vec<_>>(), ["into", "+", "the", "night"]);
        assert_eq!(back.iter().map(|n| n.midi).collect::<Vec<_>>(), [69, 72, 70, 69]);
        assert_eq!(back[3].start, 2.0); // el silencio se conserva
    }

    #[test]
    fn linea_mal_formada() {
        assert!(parse_song("ho C4\n", 120.0).is_err());
        assert!(parse_song("ho C4 NaN\n", 120.0).is_err());
        assert!(parse_song("ho C4 inf\n", 120.0).is_err());
    }

    #[test]
    fn letra_por_lineas() {
        // Dos frases: [0,1,2] y [3,4] (hueco de 0,5 s entre la 3 y la 4).
        let notes = [n(0.0, 0.5, 60), n(0.5, 0.5, 62), n(1.0, 0.5, 64), n(2.0, 0.5, 65), n(2.5, 0.5, 67)];
        let lyrics: Vec<String> = ["into", "+", "night", "we", "go"].iter().map(|w| w.to_string()).collect();
        let text = lyrics_to_lines(&notes, &lyrics);
        assert_eq!(text, "into + night\nwe go");
        assert_eq!(lines_to_lyrics(&format!("{text}\n\n"), &notes).unwrap(), lyrics);
        let errs = lines_to_lyrics("into night\n+ go", &notes).unwrap_err();
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert!(lines_to_lyrics("una sola linea", &notes).is_err());
    }
}
