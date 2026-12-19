//! Letra generada por LLM para una melodía: análisis musical (tonalidad, acordes,
//! frases), prompt, y validación de que cada palabra cabe en sus notas.
//!
//! Formato de letra: un token por nota. Una palabra va en su primera nota y cada
//! nota más en la que se canta esa palabra lleva `+` (sílaba siguiente o melisma).
//! Un silencio corta la frase: una palabra nunca cruza un silencio.

use serde::Deserialize;

/// Una nota de la melodía (segundos).
#[derive(Debug, Clone, Copy)]
pub struct MelodyNote {
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
}

impl MelodyNote {
    pub fn end(&self) -> f64 {
        self.start + self.duration
    }
}

const NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Key {
    /// Clase de altura de la tónica (0 = C).
    pub tonic: u8,
    pub minor: bool,
}

impl Key {
    pub fn name(&self) -> String {
        format!("{} {}", NAMES[self.tonic as usize], if self.minor { "minor" } else { "major" })
    }
}

/// Tonalidad por correlación con los perfiles de Krumhansl-Kessler, con cada nota
/// pesada por su duración. `None` si no hay notas.
pub fn detect_key(notes: impl IntoIterator<Item = (u8, f64)>) -> Option<Key> {
    key_scores(notes).first().map(|k| k.0)
}

/// Como `detect_key`, pero si la mejor tonalidad y su relativa (do mayor / la menor)
/// casi empatan, decide la que tiene de tónica la raíz del primer acorde o, si no,
/// la última nota de la melodía.
pub fn detect_key_hinted(notes: impl IntoIterator<Item = (u8, f64)>, first_chord_root: Option<u8>, last_note: Option<u8>) -> Option<Key> {
    let scores = key_scores(notes);
    let (best, best_score) = *scores.first()?;
    let relative = if best.minor {
        Key { tonic: (best.tonic + 3) % 12, minor: false }
    } else {
        Key { tonic: (best.tonic + 9) % 12, minor: true }
    };
    let rel_score = scores.iter().find(|k| k.0 == relative).map(|k| k.1).unwrap_or(f64::MIN);
    if best_score - rel_score > 0.15 {
        return Some(best);
    }
    for hint in [first_chord_root, last_note].into_iter().flatten() {
        let pc = hint % 12;
        if pc == best.tonic {
            return Some(best);
        }
        if pc == relative.tonic {
            return Some(relative);
        }
    }
    Some(best)
}

/// Correlación de cada una de las 24 tonalidades, de mayor a menor.
fn key_scores(notes: impl IntoIterator<Item = (u8, f64)>) -> Vec<(Key, f64)> {
    const MAJOR: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
    const MINOR: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
    let mut hist = [0f64; 12];
    let mut any = false;
    for (midi, w) in notes {
        hist[(midi % 12) as usize] += w.max(0.0);
        any = true;
    }
    if !any || hist.iter().sum::<f64>() <= 0.0 {
        return Vec::new();
    }
    let corr = |profile: &[f64; 12], tonic: usize| -> f64 {
        let x: Vec<f64> = (0..12).map(|i| hist[(i + tonic) % 12]).collect();
        let (mx, my) = (x.iter().sum::<f64>() / 12.0, profile.iter().sum::<f64>() / 12.0);
        let (mut num, mut dx, mut dy) = (0.0, 0.0, 0.0);
        for i in 0..12 {
            num += (x[i] - mx) * (profile[i] - my);
            dx += (x[i] - mx).powi(2);
            dy += (profile[i] - my).powi(2);
        }
        if dx == 0.0 { 0.0 } else { num / (dx * dy).sqrt() }
    };
    let mut out = Vec::with_capacity(24);
    for tonic in 0..12 {
        for (minor, profile) in [(false, &MAJOR), (true, &MINOR)] {
            out.push((Key { tonic: tonic as u8, minor }, corr(profile, tonic)));
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// Raíz (clase de altura) de un nombre de acorde como "F#m7/A".
pub fn chord_root(name: &str) -> Option<u8> {
    let two = name.get(..2).and_then(|p| NAMES.iter().position(|n| *n == p));
    let one = name.get(..1).and_then(|p| NAMES.iter().position(|n| *n == p));
    two.or(one).map(|i| i as u8)
}

/// Nombre de acorde para un conjunto de notas MIDI (la más grave desempata la raíz).
pub fn chord_name(notes: &[u8]) -> Option<String> {
    const TEMPLATES: [(&str, &[u8]); 10] = [
        ("maj7", &[0, 4, 7, 11]),
        ("m7", &[0, 3, 7, 10]),
        ("7", &[0, 4, 7, 10]),
        ("m7b5", &[0, 3, 6, 10]),
        ("", &[0, 4, 7]),
        ("m", &[0, 3, 7]),
        ("dim", &[0, 3, 6]),
        ("aug", &[0, 4, 8]),
        ("sus4", &[0, 5, 7]),
        ("sus2", &[0, 2, 7]),
    ];
    let bass = *notes.iter().min()? % 12;
    let mut pcs: Vec<u8> = notes.iter().map(|n| n % 12).collect();
    pcs.sort_unstable();
    pcs.dedup();
    if pcs.len() < 2 {
        return None;
    }
    // (notas del acorde cubiertas, raíz = bajo, -notas sobrantes)
    let mut best: Option<((usize, bool, i32), String)> = None;
    for root in 0..12u8 {
        for (suffix, tpl) in TEMPLATES {
            let chord: Vec<u8> = tpl.iter().map(|i| (root + i) % 12).collect();
            if !chord.iter().all(|c| pcs.contains(c)) {
                continue;
            }
            let extra = pcs.len() as i32 - chord.len() as i32;
            let score = (chord.len(), root == bass, -extra);
            let mut name = format!("{}{}", NAMES[root as usize], suffix);
            if root != bass {
                name = format!("{name}/{}", NAMES[bass as usize]);
            }
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, name));
            }
        }
    }
    if let Some((_, name)) = best {
        return Some(name);
    }
    // Díadas (2 notas distintas): quinta (power chord), cuarta invertida, o tercera mayor/menor.
    if pcs.len() == 2 {
        let other = if pcs[0] == bass { pcs[1] } else { pcs[0] };
        let iv = (other + 12 - bass) % 12;
        return match iv {
            7 => Some(format!("{}5", NAMES[bass as usize])),
            5 => Some(format!("{}5/{}", NAMES[other as usize], NAMES[bass as usize])),
            4 => Some(NAMES[bass as usize].to_string()),
            3 => Some(format!("{}m", NAMES[bass as usize])),
            _ => None,
        };
    }
    None
}

/// Un acorde y cuándo suena (segundos).
#[derive(Debug, Clone, PartialEq)]
pub struct ChordSpan {
    pub start: f64,
    pub end: f64,
    pub name: String,
}

/// Agrupa notas de acompañamiento en acordes: notas que arrancan juntas (±40 ms)
/// forman un acorde, que dura hasta el siguiente. Acordes repetidos se funden.
pub fn chords_from_notes(notes: &[MelodyNote]) -> Vec<ChordSpan> {
    let mut sorted: Vec<&MelodyNote> = notes.iter().collect();
    sorted.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut groups: Vec<(f64, f64, Vec<u8>)> = Vec::new();
    for n in sorted {
        match groups.last_mut() {
            Some(g) if n.start - g.0 < 0.04 => {
                g.1 = g.1.max(n.end());
                g.2.push(n.midi);
            }
            _ => groups.push((n.start, n.end(), vec![n.midi])),
        }
    }
    let mut out: Vec<ChordSpan> = Vec::new();
    for (i, (start, end, midis)) in groups.iter().enumerate() {
        let Some(name) = chord_name(midis) else { continue };
        let end = groups.get(i + 1).map(|g| g.0).unwrap_or(*end);
        match out.last_mut() {
            Some(last) if last.name == name && (last.end - start).abs() < 0.05 => last.end = end,
            _ => out.push(ChordSpan { start: *start, end, name }),
        }
    }
    out
}

/// Frases: rangos de notas sin silencio entre ellas (un hueco ≥ `min_gap` corta).
pub fn phrases(notes: &[MelodyNote], min_gap: f64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..=notes.len() {
        if i == notes.len() || notes[i].start - notes[i - 1].end() >= min_gap {
            if start < i {
                out.push(start..i);
            }
            start = i;
        }
    }
    out
}

/// Petición de letra.
pub struct LyricsBrief<'a> {
    pub style: &'a str,
    pub theme: &'a str,
    pub key: Option<Key>,
    pub chords: &'a [ChordSpan],
    pub tempo_bpm: Option<f64>,
}

fn chord_at(chords: &[ChordSpan], t: f64) -> Option<&str> {
    chords.iter().find(|c| c.start - 1e-3 <= t && t < c.end).map(|c| c.name.as_str())
}

/// Prompt de sistema: reglas fijas del formato.
pub const SYSTEM_PROMPT: &str = "You write lyrics for an AI singing voice. You get a melody split into \
phrases, with one entry per note. You return exactly one token per note.\n\
Rules:\n\
- A token is either one plain English word (letters and apostrophes only, no spaces, hyphens or \
punctuation) or \"+\".\n\
- Put each word on its first note. Every further note that word is sung on gets \"+\": its next \
syllable, or a held vowel. Example: 4 notes for \"hello world\" -> [\"hello\", \"+\", \"world\", \"+\"].\n\
- A word must not have more syllables than the notes it covers (its note plus the \"+\" notes after it). \
Fewer syllables is fine: the last vowel is held.\n\
- Never start a phrase with \"+\".\n\
- Use common, singable words; long notes suit open vowels. Make the lines rhyme or echo where it fits.\n\
- Match the style: its mood, vocabulary and how much text it uses. Electronic dance styles favour short, \
repetitive, hook-like lines.\n\
Return only JSON: {\"phrases\": [[token, ...], ...]}, one array per phrase, in order, each with exactly \
as many tokens as that phrase has notes.";

/// Mensaje de usuario con el análisis de la melodía.
pub fn user_prompt(notes: &[MelodyNote], phrase_ranges: &[std::ops::Range<usize>], brief: &LyricsBrief) -> String {
    let mut s = String::new();
    s.push_str(&format!("Style: {}\n", brief.style));
    if !brief.theme.trim().is_empty() {
        s.push_str(&format!("Theme: {}\n", brief.theme.trim()));
    }
    if let Some(k) = brief.key {
        s.push_str(&format!("Key: {}\n", k.name()));
    }
    if let Some(bpm) = brief.tempo_bpm {
        s.push_str(&format!("Tempo: {bpm:.0} BPM\n"));
    }
    if !brief.chords.is_empty() {
        let prog: Vec<&str> = brief.chords.iter().map(|c| c.name.as_str()).collect();
        s.push_str(&format!("Chord progression: {}\n", prog.join(" | ")));
    }
    s.push_str(&format!("\n{} phrases:\n", phrase_ranges.len()));
    for (i, r) in phrase_ranges.iter().enumerate() {
        s.push_str(&format!("Phrase {} ({} notes):", i + 1, r.len()));
        for n in &notes[r.clone()] {
            let len = if n.duration >= 0.6 { "long" } else if n.duration < 0.2 { "short" } else { "mid" };
            let chord = chord_at(brief.chords, n.start).map(|c| format!(" over {c}")).unwrap_or_default();
            s.push_str(&format!(" [{} {len}{chord}]", NAMES[(n.midi % 12) as usize]));
        }
        s.push('\n');
    }
    s
}

#[derive(Deserialize)]
struct LlmLyrics {
    phrases: Vec<Vec<String>>,
}

/// Saca el JSON de la respuesta (tolera ```json ... ``` alrededor).
pub fn parse_reply(reply: &str) -> Result<Vec<Vec<String>>, String> {
    let t = reply.trim();
    let start = t.find('{').ok_or("la respuesta no contiene JSON")?;
    let end = t.rfind('}').ok_or("la respuesta no contiene JSON")?;
    if start > end {
        return Err("la respuesta no contiene JSON".into());
    }
    serde_json::from_str::<LlmLyrics>(&t[start..=end]).map(|l| l.phrases).map_err(|e| format!("JSON inválido: {e}"))
}

/// Comprueba la letra frase a frase. `vowels(word)` da cuántas vocales canta la voz
/// para esa palabra, o un error si no sabe pronunciarla. Devuelve la letra plana
/// (un token por nota) o la lista de problemas para pedir una corrección.
pub fn validate(
    phrases_tokens: &[Vec<String>],
    phrase_ranges: &[std::ops::Range<usize>],
    vowels: impl Fn(&str) -> Result<usize, String>,
) -> Result<Vec<String>, Vec<String>> {
    let mut errors = Vec::new();
    if phrases_tokens.len() != phrase_ranges.len() {
        errors.push(format!("expected {} phrases, got {}", phrase_ranges.len(), phrases_tokens.len()));
        return Err(errors);
    }
    let mut flat = Vec::new();
    for (i, (tokens, range)) in phrases_tokens.iter().zip(phrase_ranges).enumerate() {
        let p = i + 1;
        if tokens.len() != range.len() {
            errors.push(format!("phrase {p}: expected {} tokens, got {}", range.len(), tokens.len()));
            continue;
        }
        let tokens: Vec<String> = tokens.iter().map(|t| t.trim().to_string()).collect();
        if tokens.first().map(String::as_str) == Some("+") {
            errors.push(format!("phrase {p}: starts with \"+\""));
        }
        let mut k = 0;
        while k < tokens.len() {
            let word = &tokens[k];
            let mut covered = 1;
            while k + covered < tokens.len() && tokens[k + covered] == "+" {
                covered += 1;
            }
            if word != "+" {
                let valid_word = !word.is_empty()
                    && word.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
                    && word.chars().any(|c| c.is_ascii_alphabetic());
                if !valid_word {
                    errors.push(format!("phrase {p}: \"{word}\" is not a single plain word"));
                } else {
                    match vowels(word) {
                        Err(e) => errors.push(format!("phrase {p}: \"{word}\" can't be sung ({e}); use a more common word")),
                        Ok(v) if v > covered => errors.push(format!(
                            "phrase {p}: \"{word}\" has {v} syllables but covers {covered} note(s); add \"+\" notes or pick a shorter word"
                        )),
                        Ok(_) => {}
                    }
                }
            }
            k += covered;
        }
        flat.extend(tokens);
    }
    if errors.is_empty() { Ok(flat) } else { Err(errors) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(start: f64, duration: f64, midi: u8) -> MelodyNote {
        MelodyNote { start, duration, midi }
    }

    #[test]
    fn tonalidad_de_escalas() {
        // Escala de do mayor con la tónica larga.
        let c = [(60, 2.0), (62, 1.0), (64, 1.0), (65, 1.0), (67, 1.5), (69, 1.0), (71, 0.5), (72, 2.0)];
        assert_eq!(detect_key(c).unwrap().name(), "C major");
        // La menor: arpegio de la menor y su escala.
        let a = [(57, 2.0), (60, 1.5), (64, 1.5), (62, 0.5), (59, 0.5), (65, 0.5), (69, 2.0), (67, 0.5)];
        assert_eq!(detect_key(a).unwrap().name(), "A minor");
        assert!(detect_key(std::iter::empty()).is_none());
        // Am F C G con melodía en la: sin pistas suele salir do mayor; con el primer acorde, la menor.
        let pop = [(57, 4.0), (60, 4.0), (64, 4.0), (53, 4.0), (57, 4.0), (60, 4.0), (60, 4.0), (64, 4.0), (67, 4.0),
                   (55, 4.0), (59, 4.0), (62, 4.0), (69, 2.0), (72, 2.0), (71, 1.0), (69, 2.0)];
        assert_eq!(detect_key_hinted(pop, Some(9), Some(69)).unwrap().name(), "A minor");
        assert_eq!(detect_key_hinted(pop, Some(0), None).unwrap().name(), "C major");
        assert_eq!(chord_root("F#m7/A"), Some(6));
        assert_eq!(chord_root("Bb"), Some(10));
        assert_eq!(chord_root("G"), Some(7));
    }

    #[test]
    fn nombres_de_acordes() {
        assert_eq!(chord_name(&[57, 60, 64]).unwrap(), "Am");
        assert_eq!(chord_name(&[53, 57, 60, 64]).unwrap(), "Fmaj7");
        assert_eq!(chord_name(&[55, 59, 62, 65]).unwrap(), "G7");
        assert_eq!(chord_name(&[52, 55, 60]).unwrap(), "C/E");
        assert_eq!(chord_name(&[45, 52]).unwrap(), "A5");
        assert_eq!(chord_name(&[57, 60]).unwrap(), "Am");
        assert_eq!(chord_name(&[60, 64]).unwrap(), "C");
        assert!(chord_name(&[60, 61]).is_none());
    }

    #[test]
    fn acordes_y_frases() {
        let acomp = [n(0.0, 2.0, 57), n(0.0, 2.0, 60), n(0.01, 2.0, 64), n(2.0, 2.0, 53), n(2.0, 2.0, 57), n(2.0, 2.0, 60)];
        let spans = chords_from_notes(&acomp);
        assert_eq!(spans.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["Am", "F"]);
        assert_eq!((spans[1].start, spans[1].end), (2.0, 4.0));

        let mel = [n(0.0, 0.5, 69), n(0.5, 0.5, 71), n(1.5, 0.5, 72), n(2.0, 1.0, 71)];
        assert_eq!(phrases(&mel, 0.02), vec![0..2, 2..4]);
    }

    #[test]
    fn validacion_de_letra() {
        let ranges = vec![0..4, 4..6];
        let syl = |w: &str| match w {
            "hello" => Ok(2),
            "world" | "sing" | "now" => Ok(1),
            "beautiful" => Ok(3),
            _ => Err("not in dictionary".to_string()),
        };
        let ok = vec![vec!["hello".into(), "+".into(), "world".into(), "+".into()], vec!["sing".into(), "now".into()]];
        assert_eq!(validate(&ok, &ranges, syl).unwrap().len(), 6);

        let bad = vec![
            vec!["+".into(), "beautiful".into(), "+".into(), "xyzzy".into()],
            vec!["sing now".into()],
        ];
        let errs = validate(&bad, &ranges, syl).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("starts with")));
        assert!(errs.iter().any(|e| e.contains("\"beautiful\" has 3 syllables but covers 2")));
        assert!(errs.iter().any(|e| e.contains("xyzzy")));
        assert!(errs.iter().any(|e| e.contains("phrase 2: expected 2 tokens, got 1")));

        assert_eq!(parse_reply("```json\n{\"phrases\": [[\"a\"]]}\n```").unwrap(), vec![vec!["a".to_string()]]);
        // `}` antes de `{` no debe hacer panic.
        assert!(parse_reply("} sin json {").is_err());
        // Apóstrofo suelto y caracteres no-ASCII se rechazan como palabra plana.
        let non_ascii = vec![vec!["'".into(), "café".into(), "world".into(), "now".into()], vec!["sing".into(), "now".into()]];
        let errs2 = validate(&non_ascii, &ranges, syl).unwrap_err();
        assert_eq!(errs2.len(), 2);
    }
}
