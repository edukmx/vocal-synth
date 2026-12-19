//! App language: English (default) or Spanish. Every UI text is written as a pair at its
//! place of use, `t!("English", "Español")`, or `tf!(...)` for `format!` strings; the choice
//! is stored in `~/.config/vocalsynth/language` and shared by the standalone app and the
//! plugin.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    En,
    Es,
}

impl Lang {
    fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::Es => "es",
        }
    }

    pub fn from_code(code: &str) -> Lang {
        if code.trim().eq_ignore_ascii_case("es") { Lang::Es } else { Lang::En }
    }
}

/// 0 = not loaded yet, 1 = English, 2 = Spanish.
static LANG: AtomicU8 = AtomicU8::new(0);

fn file() -> Option<PathBuf> {
    if cfg!(test) {
        return None; // tests always run in English, whatever the user picked
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|h| PathBuf::from(h).join(".config/vocalsynth/language"))
}

/// Current language (read from disk the first time).
pub fn lang() -> Lang {
    match LANG.load(Ordering::Relaxed) {
        1 => Lang::En,
        2 => Lang::Es,
        _ => {
            let l = file().and_then(|p| std::fs::read_to_string(p).ok()).map(|s| Lang::from_code(&s)).unwrap_or(Lang::En);
            LANG.store(if l == Lang::Es { 2 } else { 1 }, Ordering::Relaxed);
            l
        }
    }
}

pub fn is_es() -> bool {
    lang() == Lang::Es
}

/// Change the language now and remember it.
pub fn set_lang(l: Lang) {
    LANG.store(if l == Lang::Es { 2 } else { 1 }, Ordering::Relaxed);
    if let Some(p) = file() {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(p, l.code());
    }
}

/// UI text in the current language: `t!("Save", "Guardar")`.
macro_rules! t {
    ($en:literal, $es:literal) => {
        if $crate::i18n::is_es() { $es } else { $en }
    };
}

/// `format!` in the current language: `tf!("{n} notes", "{n} notas")`, extra args as in `format!`.
macro_rules! tf {
    ($en:literal, $es:literal $($rest:tt)*) => {
        if $crate::i18n::is_es() { format!($es $($rest)*) } else { format!($en $($rest)*) }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_and_default() {
        assert_eq!(Lang::from_code("es\n"), Lang::Es);
        assert_eq!(Lang::from_code("en"), Lang::En);
        assert_eq!(Lang::from_code("fr"), Lang::En, "anything else falls back to English");
        // English by default (the global language is not changed here: other tests read it)
        let n = 3;
        assert_eq!(tf!("{n} notes", "{n} notas"), "3 notes");
        assert_eq!(t!("Save", "Guardar"), "Save");
    }
}
