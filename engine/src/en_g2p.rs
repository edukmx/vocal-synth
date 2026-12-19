//! English phonemizer: word -> voicebank phonemes, using CMUdict.
//!
//! CMUdict provides uppercase ARPAbet with stress digits (`HH AH0 L OW1`).
//! Multilingual DiffSinger voicebanks like CHiAKi use the same symbols in
//! lowercase, without stress, and with a language prefix (`en/ah`), except
//! `hh`, which is global.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

pub struct CmuDict {
    words: HashMap<String, Vec<String>>,
}

impl CmuDict {
    /// Loads `cmudict.dict` (cmusphinx format: `word PHON PHON ...`).
    /// Variants `word(2)` are ignored: the first pronunciation is used.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read CMUdict at {}", path.display()))?;
        Ok(Self::parse(&text))
    }

    pub fn parse(text: &str) -> Self {
        let mut words = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let mut parts = line.split_whitespace();
            let Some(word) = parts.next() else { continue };
            if word.contains('(') {
                continue; // alternative pronunciation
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

    /// Phonemes for a word, already using the voicebank's symbols.
    pub fn phonemes(&self, lyric: &str) -> Result<Vec<String>> {
        let word = normalize(lyric);
        if word.is_empty() {
            bail!("empty lyric: {lyric:?}");
        }
        match self.words.get(&word) {
            Some(p) => Ok(p.clone()),
            None => bail!("word not found in CMUdict: {lyric:?}"),
        }
    }
}

/// `AH0` -> `en/ah`; `HH` -> `hh` (global voicebank symbol).
fn map_arpabet(p: &str) -> String {
    let base = p.trim_end_matches(|c: char| c.is_ascii_digit()).to_lowercase();
    if base == "hh" {
        base
    } else {
        format!("en/{base}")
    }
}

/// Lowercase, letters and apostrophes only ("Don't," -> "don't").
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

    const SAMPLE: &str = "hello HH AH0 L OW1\nhello(2) HH EH0 L OW1\nlove L AH1 V\ndon't D OW1 N T # comment\n";

    #[test]
    fn converts_arpabet_to_bank_symbols() {
        let d = CmuDict::parse(SAMPLE);
        assert_eq!(d.phonemes("hello").unwrap(), vec!["hh", "en/ah", "en/l", "en/ow"]);
        assert_eq!(d.phonemes("Love!").unwrap(), vec!["en/l", "en/ah", "en/v"]);
        assert_eq!(d.phonemes("Don't,").unwrap(), vec!["en/d", "en/ow", "en/n", "en/t"]);
    }

    #[test]
    fn ignores_alternatives_and_fails_on_unknown() {
        let d = CmuDict::parse(SAMPLE);
        assert_eq!(d.len(), 3);
        assert!(d.phonemes("zzyzx").is_err());
    }
}
