//! Phonemizer de español (G2P por reglas) para SVS.
//!
//! Convierte la letra (una sílaba por nota) en fonemas y los reparte en el
//! tiempo según OpenUtau: las consonantes de ataque van ANTES del inicio de la
//! nota (entran hacia ella) y la vocal se sostiene durante la nota.
//!
//! Inventario de fonemas: estilo X-SAMPA, con **seseo por defecto** (c/z ante
//! e,i -> /s/). Para peninsular (ceceo/distinción) cambia `SESEO` a false.
//!
//! IMPORTANTE: los símbolos deben coincidir con el DICCIONARIO del voicebank
//! DiffSinger que uses. Esta tabla es un punto de partida sensato; al elegir el
//! banco, alinea `symbol_for` con su lista de fonemas (su `dsdict`).

use serde::Serialize;

/// Español latino (seseo). Ponlo en false para distinción peninsular.
const SESEO: bool = true;
/// Cuánto duran las consonantes de ataque (lead antes de la nota), en segundos.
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

/// Fonema ya situado en el tiempo (segundos).
#[derive(Debug, Clone, Serialize)]
pub struct TimedPhoneme {
    pub symbol: String,
    pub kind: Kind,
    pub start: f32,
    pub duration: f32,
}

/// G2P de una sílaba/palabra en español -> secuencia de fonemas.
///
/// Procesa carácter a carácter con lookahead para dígrafos (ch, ll, rr, qu, gu)
/// y reglas de contexto (c/g ante e,i).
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
            // --- vocales ---
            'a' | 'á' => out.push(Phoneme::v("a")),
            'e' | 'é' => out.push(Phoneme::v("e")),
            'i' | 'í' => out.push(Phoneme::v("i")),
            'o' | 'ó' => out.push(Phoneme::v("o")),
            'u' | 'ú' => out.push(Phoneme::v("u")),
            'ü' => out.push(Phoneme::v("u")),

            // --- dígrafos y consonantes con contexto ---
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
                // qu + e/i -> k  (la u es muda)
                if next == Some('u') {
                    out.push(Phoneme::c("k"));
                    i += 1; // saltar la u
                } else {
                    out.push(Phoneme::c("k"));
                }
            }
            'g' => {
                if next.is_some_and(is_front) {
                    out.push(Phoneme::c("x")); // ge, gi -> jota
                } else if matches!(next, Some('u' | 'ü')) {
                    // gu + e/i -> g (u muda); gü + e/i -> gw; gu + a/o -> gw
                    let after = if i + 2 < n { Some(ch[i + 2]) } else { None };
                    if ch[i + 1] == 'ü' {
                        out.push(Phoneme::c("g"));
                        out.push(Phoneme::g("w"));
                        i += 1;
                    } else if after.is_some_and(is_front) {
                        out.push(Phoneme::c("g"));
                        i += 1; // u muda
                    } else {
                        out.push(Phoneme::c("g")); // gua, guo -> g + w (la w sale de la u como vocal/glide)
                    }
                } else {
                    out.push(Phoneme::c("g"));
                }
            }
            'l' => {
                if next == Some('l') {
                    out.push(Phoneme::c("Z")); // ll (yeísmo) -> aprox palatal; ajusta al banco
                    i += 1;
                } else {
                    out.push(Phoneme::c("l"));
                }
            }
            'r' => {
                if next == Some('r') {
                    out.push(Phoneme::c("rr")); // vibrante múltiple
                    i += 1;
                } else {
                    // r a principio de sílaba suele ser múltiple; aquí simple por defecto
                    out.push(Phoneme::c("r"));
                }
            }
            'h' => { /* muda */ }
            'ñ' => out.push(Phoneme::c("J")),
            'j' => out.push(Phoneme::c("x")),
            'z' => out.push(Phoneme::c(if SESEO { "s" } else { "T" })),
            'v' => out.push(Phoneme::c("b")),
            'w' => out.push(Phoneme::g("w")),
            'y' => {
                // y vocal (sola) vs consonante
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
            _ => { /* ignorar signos/espacios */ }
        }
        i += 1;
    }
    out
}

/// Convierte una palabra o sílaba en español a candidatos de símbolos DiffSinger (`es/*`).
/// Cada posición devuelve una lista por orden de preferencia para adaptarse a bancos distintos
/// (p. ej. CHiAKi usa `es/nJ`, `es/x`; Nishiren usa `es/gn`, `es/j`).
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

/// Reparte los fonemas de cada nota en el tiempo.
///
/// Regla (estilo OpenUtau): las consonantes/glides de ataque terminan en el
/// inicio de la nota (entran hacia ella); la vocal ocupa el resto de la nota.
/// El lead se recorta si no cabe en el hueco con la nota anterior.
pub fn distribute(notes: &[(f32, f32, &str)]) -> Vec<TimedPhoneme> {
    let mut out: Vec<TimedPhoneme> = Vec::new();
    let mut prev_end: Option<f32> = None;

    for &(start, duration, lyric) in notes {
        if !start.is_finite() || !duration.is_finite() || duration <= 0.0 {
            continue;
        }
        // ataque (consonantes/glides) + vocal/coda
        let (lead_phs, vowel_phs) = split_onset(&g2p(lyric));

        if !lead_phs.is_empty() {
            // La primera nota puede anticipar su consonante antes de start (incluso t < 0).
            // Las siguientes usan el hueco o roban como máximo la mitad del fonema previo.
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
        // la(s) vocal(es)/coda ocupan toda la nota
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

/// Separa el ataque (consonantes/glides antes de la primera vocal) del resto.
fn split_onset(phs: &[Phoneme]) -> (Vec<Phoneme>, Vec<Phoneme>) {
    let first_vowel = phs.iter().position(|p| p.kind == Kind::Vowel);
    match first_vowel {
        Some(idx) => (phs[..idx].to_vec(), phs[idx..].to_vec()),
        None => (phs.to_vec(), Vec::new()), // sin vocal (p.ej. "s"): todo como ataque
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syms(s: &str) -> Vec<String> {
        g2p(s).into_iter().map(|p| p.symbol).collect()
    }

    #[test]
    fn vocales_y_consonantes_basicas() {
        assert_eq!(syms("la"), vec!["l", "a"]);
        assert_eq!(syms("ho"), vec!["o"]); // h muda
        assert_eq!(syms("pan"), vec!["p", "a", "n"]);
    }

    #[test]
    fn digrafos() {
        assert_eq!(syms("cha"), vec!["tS", "a"]);
        assert_eq!(syms("rra"), vec!["rr", "a"]);
        assert_eq!(syms("lla"), vec!["Z", "a"]);
    }

    #[test]
    fn contexto_c_g_q() {
        assert_eq!(syms("ce"), vec!["s", "e"]); // seseo
        assert_eq!(syms("ca"), vec!["k", "a"]);
        assert_eq!(syms("que"), vec!["k", "e"]); // u muda
        assert_eq!(syms("gui"), vec!["g", "i"]); // u muda
        assert_eq!(syms("güe"), vec!["g", "w", "e"]); // diéresis: glide w
        assert_eq!(syms("ge"), vec!["x", "e"]);
        assert_eq!(syms("ga"), vec!["g", "a"]);
    }

    #[test]
    fn letras_especiales() {
        assert_eq!(syms("ña"), vec!["J", "a"]);
        assert_eq!(syms("ja"), vec!["x", "a"]);
        assert_eq!(syms("za"), vec!["s", "a"]); // seseo
        assert_eq!(syms("va"), vec!["b", "a"]);
    }

    #[test]
    fn mapea_espanol_a_diffsinger() {
        let cands = g2p_diffsinger_es("niña");
        assert_eq!(cands.len(), 4);
        assert!(cands[2].contains(&"es/gn") && cands[2].contains(&"es/nJ"));
        let r = g2p_diffsinger_es("rosa");
        assert_eq!(r[0][0], "es/rr");
    }

    #[test]
    fn distribucion_temporal() {
        let notes = [(0.0_f32, 0.5_f32, "la"), (0.5, 0.5, "cha")];
        let timed = distribute(&notes);
        // la 'l' entra antes de 0.0 con duración positiva; la 'a' empieza en 0.0
        assert!(timed.iter().any(|t| t.symbol == "l" && t.start < 0.0 && t.duration > 0.0));
        assert!(timed.iter().any(|t| t.symbol == "a" && (t.start - 0.0).abs() < 1e-3));
        // la vocal de la 2a nota empieza en 0.5 y ningún fonema se solapa con el siguiente
        assert!(timed.iter().any(|t| t.symbol == "a" && (t.start - 0.5).abs() < 1e-3));
        for w in timed.windows(2) {
            assert!(w[0].start + w[0].duration <= w[1].start + 1e-5);
            assert!(w[0].duration >= 0.0);
        }
    }
}
