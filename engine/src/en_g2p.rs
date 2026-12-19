//! Phonemizer inglés: palabra -> fonemas del voicebank, con CMUdict.
//!
//! CMUdict da ARPAbet en mayúsculas con acento (`HH AH0 L OW1`). Los voicebanks
//! DiffSinger multilingües como CHiAKi usan los mismos símbolos en minúsculas,
//! sin acento y con prefijo de idioma (`en/ah`), salvo `hh`, que es global.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

pub struct CmuDict {
    words: HashMap<String, Vec<String>>,
}

impl CmuDict {
    /// Carga `cmudict.dict` (formato de cmusphinx: `palabra FON FON ...`).
    /// Las variantes `palabra(2)` se ignoran: se usa la primera pronunciación.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("leer CMUdict en {}", path.display()))?;
        Ok(Self::parse(&text))
    }

    pub fn parse(text: &str) -> Self {
        let mut words = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let mut parts = line.split_whitespace();
            let Some(word) = parts.next() else { continue };
            if word.contains('(') {
                continue; // pronunciación alternativa
            }
            let phones: Vec<String> = parts.map(map_arpabet).collect();
            if !phones.is_empty() {
                words.entry(word.to_lowercase()).or_insert(phones);
            }
        }
        Self { words }
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Fonemas de una palabra, ya con los símbolos del voicebank.
    pub fn phonemes(&self, lyric: &str) -> Result<Vec<String>> {
        let word = normalize(lyric);
        if word.is_empty() {
            bail!("letra vacía: {lyric:?}");
        }
        match self.words.get(&word) {
            Some(p) => Ok(p.clone()),
            None => bail!("palabra no encontrada en CMUdict: {lyric:?}"),
        }
    }
}

/// `AH0` -> `en/ah`; `HH` -> `hh` (símbolo global del banco).
fn map_arpabet(p: &str) -> String {
    let base = p.trim_end_matches(|c: char| c.is_ascii_digit()).to_lowercase();
    if base == "hh" {
        base
    } else {
        format!("en/{base}")
    }
}

/// Minúsculas, solo letras y apóstrofo ("Don't," -> "don't").
pub fn normalize(lyric: &str) -> String {
    lyric
        .chars()
        .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
        .collect::<String>()
        .to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "hello HH AH0 L OW1\nhello(2) HH EH0 L OW1\nlove L AH1 V\ndon't D OW1 N T # comentario\n";

    #[test]
    fn convierte_arpabet_a_simbolos_del_banco() {
        let d = CmuDict::parse(SAMPLE);
        assert_eq!(d.phonemes("hello").unwrap(), vec!["hh", "en/ah", "en/l", "en/ow"]);
        assert_eq!(d.phonemes("Love!").unwrap(), vec!["en/l", "en/ah", "en/v"]);
        assert_eq!(d.phonemes("Don't,").unwrap(), vec!["en/d", "en/ow", "en/n", "en/t"]);
    }

    #[test]
    fn ignora_alternativas_y_falla_en_desconocidas() {
        let d = CmuDict::parse(SAMPLE);
        assert_eq!(d.len(), 3);
        assert!(d.phonemes("zzyzx").is_err());
    }
}
