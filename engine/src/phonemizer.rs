//! Rule-based Spanish phonemizer (G2P) for SVS.
//!
//! Converts lyrics (one syllable per note) into phonemes and distributes them
//! in time following OpenUtau conventions: onset consonants go BEFORE the note
//! start (leading into it) and the vowel is sustained across the note.
//!
//! Phoneme inventory: X-SAMPA style, with **seseo by default** (c/z before
//! e,i -> /s/). For Peninsular distinction (ceceo/distinción), set `SESEO` to false.
//!
//! IMPORTANT: symbols must match the DICTIONARY of the DiffSinger voicebank
//! you use. This table is a sensible starting point; when picking a voicebank,
//! align `symbol_for` with its phoneme list (its `dsdict`).

use serde::Serialize;

/// Latin American Spanish (seseo). Set to false for Peninsular distinction.
const SESEO: bool = true;
/// Duration of onset consonants (lead-in before the note), in seconds.
const CONSONANT_LEAD: f32 = 0.06;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Kind {
    Vowel,
    Consonant,
    Glide,
}

#[derive(Debug, Clone, Serialize)]
pub struct Phoneme {
    pub symbol: String,
    pub kind: Kind,
}

impl Phoneme {
    fn v(s: &str) -> Self {
        Self { symbol: s.into(), kind: Kind::Vowel }
    }
    fn c(s: &str) -> Self {
        Self { symbol: s.into(), kind: Kind::Consonant }
    }
    fn g(s: &str) -> Self {
        Self { symbol: s.into(), kind: Kind::Glide }
    }
}

/// Phoneme positioned in time (seconds).
#[derive(Debug, Clone, Serialize)]
pub struct TimedPhoneme {
    pub symbol: String,
    pub kind: Kind,
    pub start: f32,
    pub duration: f32,
}

/// G2P for a Spanish syllable/word -> sequence of phonemes.
///
/// Processes character by character with lookahead for digraphs (ch, ll, rr, qu, gu)
/// and context rules (c/g before e, i).
pub fn g2p(text: &str) -> Vec<Phoneme> {
    let s = text.to_lowercase();
    let ch: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let n = ch.len();

    let is_front = |c: char| c == 'e' || c == 'i' || c == 'é' || c == 'í';

    while i < n {
        let c = ch[i];
        let next = if i + 1 < n { Some(ch[i + 1]) } else { None };

        match c {
            // --- vowels ---
            'a' | 'á' => out.push(Phoneme::v("a")),
            'e' | 'é' => out.push(Phoneme::v("e")),
            'i' | 'í' => out.push(Phoneme::v("i")),
            'o' | 'ó' => out.push(Phoneme::v("o")),
            'u' | 'ú' => out.push(Phoneme::v("u")),
            'ü' => out.push(Phoneme::v("u")),

            // --- digraphs and context-dependent consonants ---
            'c' => {
                if next == Some('h') {
                    out.push(Phoneme::c("tS")); // ch
                    i += 1;
                } else if next.is_some_and(is_front) {
                    out.push(Phoneme::c(if SESEO { "s" } else { "T" }));
                } else {
                    out.push(Phoneme::c("k"));
                }
            }
            'q' => {
                // qu + e/i -> k (silent u)
                if next == Some('u') {
                    out.push(Phoneme::c("k"));
                    i += 1; // skip u
                } else {
                    out.push(Phoneme::c("k"));
                }
            }
            'g' => {
                if next.is_some_and(is_front) {
                    out.push(Phoneme::c("x")); // ge, gi -> /x/ (jota)
                } else if matches!(next, Some('u' | 'ü')) {
                    // gu + e/i -> g (silent u); gü + e/i -> gw; gu + a/o -> gw
                    let after = if i + 2 < n { Some(ch[i + 2]) } else { None };
                    if ch[i + 1] == 'ü' {
                        out.push(Phoneme::c("g"));
                        out.push(Phoneme::g("w"));
                        i += 1;
                    } else if after.is_some_and(is_front) {
                        out.push(Phoneme::c("g"));
                        i += 1; // silent u
                    } else {
                        out.push(Phoneme::c("g")); // gua, guo -> g + w (w comes from u as vowel/glide)
                    }
                } else {
                    out.push(Phoneme::c("g"));
                }
            }
            'l' => {
                if next == Some('l') {
                    out.push(Phoneme::c("Z")); // ll (yeísmo) -> palatal approx; adjust per voicebank
                    i += 1;
                } else {
                    out.push(Phoneme::c("l"));
                }
            }
            'r' => {
                if next == Some('r') {
                    out.push(Phoneme::c("rr")); // alveolar trill
                    i += 1;
                } else {
                    // word-initial r is usually trilled; tap by default here
                    out.push(Phoneme::c("r"));
                }
            }
            'h' => { /* silent */ }
            'ñ' => out.push(Phoneme::c("J")),
            'j' => out.push(Phoneme::c("x")),
            'z' => out.push(Phoneme::c(if SESEO { "s" } else { "T" })),
            'v' => out.push(Phoneme::c("b")),
            'w' => out.push(Phoneme::g("w")),
            'y' => {
                // vowel y (standalone) vs consonant
                if n == 1 {
                    out.push(Phoneme::v("i"));
                } else {
                    out.push(Phoneme::c("Z"));
                }
            }
            'x' => {
                out.push(Phoneme::c("k"));
                out.push(Phoneme::c("s"));
            }
            'b' => out.push(Phoneme::c("b")),
            'd' => out.push(Phoneme::c("d")),
            'f' => out.push(Phoneme::c("f")),
            'k' => out.push(Phoneme::c("k")),
            'm' => out.push(Phoneme::c("m")),
            'n' => out.push(Phoneme::c("n")),
            'p' => out.push(Phoneme::c("p")),
            's' => out.push(Phoneme::c("s")),
            't' => out.push(Phoneme::c("t")),
            _ => { /* ignore punctuation/whitespace */ }
        }
        i += 1;
    }
    out
}

/// Converts a Spanish word or syllable to DiffSinger (`es/*`) symbol candidates.
/// Each position returns a preference-ordered list to adapt to different voicebanks
/// (e.g. CHiAKi uses `es/nJ`, `es/x`; Nishiren uses `es/gn`, `es/j`).
pub fn g2p_diffsinger_es(text: &str) -> Vec<&'static [&'static str]> {
    let raw = g2p(text);
    let mut out: Vec<&'static [&'static str]> = Vec::with_capacity(raw.len());
    for (idx, p) in raw.iter().enumerate() {
        let cands: &'static [&'static str] = match p.symbol.as_str() {
            "a" => &["es/a", "a"],
            "e" => &["es/e", "e"],
            "i" => &["es/i", "i"],
            "o" => &["es/o", "o"],
            "u" => &["es/u", "u"],
            "b" => &["es/b", "b"],
            "d" => &["es/d", "d"],
            "f" => &["es/f", "f"],
            "g" => &["es/g", "g"],
            "k" => &["es/k", "k"],
            "l" => &["es/l", "l"],
            "m" => &["es/m", "m"],
            "n" => &["es/n", "n"],
            "p" => &["es/p", "p"],
            "s" => &["es/s", "s"],
            "t" => &["es/t", "t"],
            "w" => &["es/w", "es/u", "w"],
            "tS" => &["es/ch", "ch"],
            "J" => &["es/gn", "es/nJ", "es/n"],
            "x" => &["es/x", "es/j", "es/h", "hh"],
            "Z" => &["es/y", "es/lh", "es/i"],
            "T" => &["es/T", "es/z", "es/s"],
            "rr" => &["es/rr", "es/r"],
            "r" if idx == 0 => &["es/rr", "es/r"],
            "r" => &["es/r", "r"],
            _ => continue,
        };
        out.push(cands);
    }
    out
}

/// Distributes each note's phonemes over time.
///
/// Rule (OpenUtau style): onset consonants/glides end at the note's start
/// (leading into it); the vowel occupies the rest of the note.
/// The lead-in is trimmed if it does not fit in the gap after the previous note.
pub fn distribute(notes: &[(f32, f32, &str)]) -> Vec<TimedPhoneme> {
    let mut out: Vec<TimedPhoneme> = Vec::new();
    let mut prev_end: Option<f32> = None;

    for &(start, duration, lyric) in notes {
        if !start.is_finite() || !duration.is_finite() || duration <= 0.0 {
            continue;
        }
        // onset (consonants/glides) + vowel/coda
        let (lead_phs, vowel_phs) = split_onset(&g2p(lyric));

        if !lead_phs.is_empty() {
            // The first note can anticipate its consonant before start (even t < 0).
            // Subsequent notes use the gap or steal at most half of the previous phoneme.
            let lead_total = match prev_end {
                None => CONSONANT_LEAD,
                Some(pe) => {
                    let gap = (start - pe).max(0.0);
                    let max_steal = out.last().map_or(0.0, |p| (p.duration * 0.5).max(0.0));
                    CONSONANT_LEAD.min(gap + max_steal)
                }
            };
            let lead_start = start - lead_total;
            if let Some(prev) = out.last_mut() {
                let prev_ph_end = prev.start + prev.duration;
                if lead_start < prev_ph_end {
                    prev.duration = (lead_start - prev.start).max(0.0);
                }
            }
            let per = lead_total / lead_phs.len() as f32;
            let mut t = lead_start;
            for p in &lead_phs {
                out.push(TimedPhoneme { symbol: p.symbol.clone(), kind: p.kind, start: t, duration: per });
                t += per;
            }
        }
        // vowel(s)/coda occupy the full note duration
        if !vowel_phs.is_empty() {
            let per_v = duration / vowel_phs.len() as f32;
            let mut tv = start;
            for p in &vowel_phs {
                out.push(TimedPhoneme { symbol: p.symbol.clone(), kind: p.kind, start: tv, duration: per_v });
                tv += per_v;
            }
        }
        prev_end = Some(start + duration);
    }
    out
}

/// Splits the onset (consonants/glides before the first vowel) from the rest.
fn split_onset(phs: &[Phoneme]) -> (Vec<Phoneme>, Vec<Phoneme>) {
    let first_vowel = phs.iter().position(|p| p.kind == Kind::Vowel);
    match first_vowel {
        Some(idx) => (phs[..idx].to_vec(), phs[idx..].to_vec()),
        None => (phs.to_vec(), Vec::new()), // no vowel (e.g. "s"): all treated as onset
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syms(s: &str) -> Vec<String> {
        g2p(s).into_iter().map(|p| p.symbol).collect()
    }

    #[test]
    fn basic_vowels_and_consonants() {
        assert_eq!(syms("la"), vec!["l", "a"]);
        assert_eq!(syms("ho"), vec!["o"]); // silent h
        assert_eq!(syms("pan"), vec!["p", "a", "n"]);
    }

    #[test]
    fn digraphs() {
        assert_eq!(syms("cha"), vec!["tS", "a"]);
        assert_eq!(syms("rra"), vec!["rr", "a"]);
        assert_eq!(syms("lla"), vec!["Z", "a"]);
    }

    #[test]
    fn context_c_g_q() {
        assert_eq!(syms("ce"), vec!["s", "e"]); // seseo
        assert_eq!(syms("ca"), vec!["k", "a"]);
        assert_eq!(syms("que"), vec!["k", "e"]); // silent u
        assert_eq!(syms("gui"), vec!["g", "i"]); // silent u
        assert_eq!(syms("güe"), vec!["g", "w", "e"]); // diaeresis: w glide
        assert_eq!(syms("ge"), vec!["x", "e"]);
        assert_eq!(syms("ga"), vec!["g", "a"]);
    }

    #[test]
    fn special_letters() {
        assert_eq!(syms("ña"), vec!["J", "a"]);
        assert_eq!(syms("ja"), vec!["x", "a"]);
        assert_eq!(syms("za"), vec!["s", "a"]); // seseo
        assert_eq!(syms("va"), vec!["b", "a"]);
    }

    #[test]
    fn maps_spanish_to_diffsinger() {
        let cands = g2p_diffsinger_es("niña");
        assert_eq!(cands.len(), 4);
        assert!(cands[2].contains(&"es/gn") && cands[2].contains(&"es/nJ"));
        let r = g2p_diffsinger_es("rosa");
        assert_eq!(r[0][0], "es/rr");
    }

    #[test]
    fn time_distribution() {
        let notes = [(0.0_f32, 0.5_f32, "la"), (0.5, 0.5, "cha")];
        let timed = distribute(&notes);
        // 'l' leads in before 0.0 with positive duration; 'a' starts at 0.0
        assert!(timed.iter().any(|t| t.symbol == "l" && t.start < 0.0 && t.duration > 0.0));
        assert!(timed.iter().any(|t| t.symbol == "a" && (t.start - 0.0).abs() < 1e-3));
        // 2nd note's vowel starts at 0.5 and no phoneme overlaps the next
        assert!(timed.iter().any(|t| t.symbol == "a" && (t.start - 0.5).abs() < 1e-3));
        for w in timed.windows(2) {
            assert!(w[0].start + w[0].duration <= w[1].start + 1e-5);
            assert!(w[0].duration >= 0.0);
        }
    }
}
