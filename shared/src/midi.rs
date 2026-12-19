//! Lectura de ficheros MIDI (SMF): notas en segundos, con el mapa de tempo.
//!
//! Cada combinación pista+canal con notas es una "parte". La melodía es una
//! parte monofónica (o casi: los solapes de legato se recortan) y los acordes
//! una parte polifónica.

use anyhow::{anyhow, bail, Context, Result};
use midly::num::{u15, u24, u28, u4, u7};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MidiNote {
    pub start: f64,
    pub duration: f64,
    pub midi: u8,
}

impl MidiNote {
    pub fn end(&self) -> f64 {
        self.start + self.duration
    }
}

#[derive(Debug)]
pub struct Part {
    pub track: usize,
    pub channel: u8,
    pub name: String,
    pub notes: Vec<MidiNote>,
}

impl Part {
    /// Máximo de notas sonando a la vez.
    pub fn polyphony(&self) -> usize {
        let mut ev: Vec<(f64, i32)> = self.notes.iter().flat_map(|n| [(n.start, 1), (n.end(), -1)]).collect();
        // A igual tiempo, los finales antes que los inicios (legato exacto no cuenta).
        ev.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut cur, mut max) = (0i32, 0i32);
        for (_, d) in ev {
            cur += d;
            max = max.max(cur);
        }
        max as usize
    }

    pub fn label(&self) -> String {
        let name = if self.name.is_empty() { String::new() } else { format!(" \"{}\"", self.name) };
        format!("pista {} canal {}{}", self.track, self.channel + 1, name)
    }
}

pub struct MidiSong {
    pub parts: Vec<Part>,
    /// Primer tempo del fichero (BPM).
    pub tempo_bpm: f64,
    /// Hay más de un tempo.
    pub tempo_changes: bool,
}

/// Lee el fichero y devuelve sus partes.
pub fn read(bytes: &[u8]) -> Result<MidiSong> {
    let smf = Smf::parse(bytes).map_err(|e| anyhow!("MIDI inválido: {e}"))?;
    let ppq = match smf.header.timing {
        Timing::Metrical(t) => t.as_int() as u64,
        Timing::Timecode(..) => bail!("MIDI con tiempo SMPTE no soportado; expórtalo con tiempo musical (PPQ)"),
    };
    if ppq == 0 {
        bail!("MIDI con resolución 0");
    }

    // Mapa de tempo global: (tick, microsegundos por negra). En formato 1 está en la pista 0,
    // pero se recoge de todas.
    let mut tempos: Vec<(u64, u32)> = Vec::new();
    for track in &smf.tracks {
        let mut tick = 0u64;
        for ev in track {
            tick += ev.delta.as_int() as u64;
            if let TrackEventKind::Meta(MetaMessage::Tempo(t)) = ev.kind {
                tempos.push((tick, t.as_int()));
            }
        }
    }
    tempos.sort_by_key(|t| t.0);
    if tempos.first().is_none_or(|t| t.0 > 0) {
        tempos.insert(0, (0, 500_000)); // 120 BPM por defecto
    }
    tempos.dedup_by(|b, a| a.0 == b.0 && { a.1 = b.1; true });
    let tempo_changes = tempos.windows(2).any(|w| w[0].1 != w[1].1);
    let tempo_bpm = 60_000_000.0 / tempos[0].1 as f64;
    let seconds = |tick: u64| -> f64 {
        let mut s = 0.0;
        for (i, &(t0, us)) in tempos.iter().enumerate() {
            let t1 = tempos.get(i + 1).map(|t| t.0).unwrap_or(u64::MAX);
            if tick <= t0 {
                break;
            }
            s += (tick.min(t1) - t0) as f64 * us as f64 / 1e6 / ppq as f64;
        }
        s
    };

    let mut parts: Vec<Part> = Vec::new();
    for (ti, track) in smf.tracks.iter().enumerate() {
        let mut tick = 0u64;
        let mut name = String::new();
        // (canal, nota) -> pila de ticks de inicio
        let mut open: std::collections::HashMap<(u8, u8), Vec<u64>> = Default::default();
        let mut by_channel: std::collections::BTreeMap<u8, Vec<MidiNote>> = Default::default();
        for ev in track {
            tick += ev.delta.as_int() as u64;
            match ev.kind {
                TrackEventKind::Meta(MetaMessage::TrackName(n)) => name = String::from_utf8_lossy(n).trim().to_string(),
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    let (key, on) = match message {
                        MidiMessage::NoteOn { key, vel } => (key.as_int(), vel.as_int() > 0),
                        MidiMessage::NoteOff { key, .. } => (key.as_int(), false),
                        _ => continue,
                    };
                    if on {
                        open.entry((ch, key)).or_default().push(tick);
                    } else if let Some(start) = open.get_mut(&(ch, key)).and_then(|v| (!v.is_empty()).then(|| v.remove(0))) {
                        let (s, e) = (seconds(start), seconds(tick));
                        if e > s {
                            by_channel.entry(ch).or_default().push(MidiNote { start: s, duration: e - s, midi: key });
                        }
                    }
                }
                _ => {}
            }
        }
        for (ch, mut notes) in by_channel {
            notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(b.midi.cmp(&a.midi)));
            parts.push(Part { track: ti, channel: ch, name: name.clone(), notes });
        }
    }
    if parts.is_empty() {
        bail!("el MIDI no tiene notas");
    }
    Ok(MidiSong { parts, tempo_bpm, tempo_changes })
}

/// Deja la melodía en una nota a la vez: de varias que empiezan juntas queda la
/// más aguda, y una nota que se pisa con la siguiente se corta donde empieza esa.
pub fn monophonic(notes: &[MidiNote]) -> Vec<MidiNote> {
    let mut sorted = notes.to_vec();
    sorted.sort_by(|a, b| a.start.total_cmp(&b.start).then(b.midi.cmp(&a.midi)));
    let mut out: Vec<MidiNote> = Vec::new();
    for n in sorted {
        if let Some(prev) = out.last_mut() {
            if (n.start - prev.start).abs() < 0.01 {
                continue; // acorde en la melodía: ya está la más aguda
            }
            if prev.end() > n.start {
                prev.duration = n.start - prev.start;
            }
        }
        out.push(n);
    }
    out
}

/// Alarga cada nota hasta la siguiente si el hueco es menor que `max_gap` segundos
/// (las notas grabadas o humanizadas casi nunca se tocan). Devuelve cuántos cerró.
pub fn close_gaps(notes: &mut [MidiNote], max_gap: f64) -> usize {
    let mut closed = 0;
    for i in 1..notes.len() {
        let gap = notes[i].start - notes[i - 1].end();
        if gap > 0.0 && gap < max_gap {
            notes[i - 1].duration = notes[i].start - notes[i - 1].start;
            closed += 1;
        }
    }
    closed
}

/// Elige melodía y acordes. `melody`/`chords` son índices de parte (1 = la primera)
/// dados por el usuario; si faltan: melodía = la parte más monofónica con más notas,
/// acordes = la parte más polifónica de las demás (si tiene polifonía ≥ 2).
pub fn pick_parts(song: &MidiSong, melody: Option<usize>, chords: Option<usize>) -> Result<(usize, Option<usize>)> {
    let check = |i: usize, what: &str| -> Result<usize> {
        if i == 0 || i > song.parts.len() {
            bail!("{what} {i} no existe: el MIDI tiene {} parte(s)", song.parts.len());
        }
        Ok(i - 1)
    };
    let mel = match melody {
        Some(i) => check(i, "--melody")?,
        None => (0..song.parts.len())
            .min_by_key(|&i| (song.parts[i].polyphony(), std::cmp::Reverse(song.parts[i].notes.len())))
            .context("sin partes")?,
    };
    let ch = match chords {
        Some(i) => Some(check(i, "--chords")?).filter(|&c| c != mel),
        None => (0..song.parts.len())
            .filter(|&i| i != mel && song.parts[i].polyphony() >= 2)
            .max_by_key(|&i| (song.parts[i].polyphony(), song.parts[i].notes.len())),
    };
    Ok((mel, ch))
}

/// Exporta una o varias pistas vocales `(nombre, notas, letras)` a un fichero MIDI estándar (SMF tipo 1, 480 PPQ).
/// Incluye el tempo, el nombre de cada pista, las notas y las sílabas como eventos `MetaMessage::Lyric`.
pub fn write_smf(bpm: f64, tracks: &[(&str, &[MidiNote], &[String])]) -> Result<Vec<u8>> {
    let bpm = bpm.clamp(20.0, 300.0);
    let ppq: u16 = 480;
    let us_per_beat = (60_000_000.0 / bpm).round() as u32;
    let ticks_per_s = ppq as f64 * bpm / 60.0;

    let mut smf_tracks: Vec<Vec<TrackEvent<'_>>> = Vec::with_capacity(tracks.len() + 1);
    // Pista 0: mapa de tempo
    smf_tracks.push(vec![
        TrackEvent { delta: u28::new(0), kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us_per_beat))) },
        TrackEvent { delta: u28::new(0), kind: TrackEventKind::Meta(MetaMessage::EndOfTrack) },
    ]);

    for (ti, (name, notes, lyrics)) in tracks.iter().enumerate() {
        // Evita el canal 9 (percusión GM) al asignar canales por pista.
        let ch_num = if ti < 9 { ti } else { (ti + 1) % 16 } as u8;
        let ch = u4::new(ch_num);
        // (tick, prioridad: 0=NoteOff, 1=Lyric, 2=NoteOn, evento)
        let mut raw: Vec<(u64, u8, TrackEventKind<'_>)> = Vec::with_capacity(notes.len() * 3 + 2);
        for (i, n) in notes.iter().enumerate() {
            let t0 = (n.start.max(0.0) * ticks_per_s).round() as u64;
            let t1 = ((n.end().max(n.start + 0.01)) * ticks_per_s).round().max(t0 as f64 + 1.0) as u64;
            let key = u7::new(n.midi.min(127));
            if let Some(tok) = lyrics.get(i).filter(|s| !s.is_empty()) {
                raw.push((t0, 1, TrackEventKind::Meta(MetaMessage::Lyric(tok.as_bytes()))));
            }
            raw.push((t0, 2, TrackEventKind::Midi { channel: ch, message: MidiMessage::NoteOn { key, vel: u7::new(100) } }));
            raw.push((t1, 0, TrackEventKind::Midi { channel: ch, message: MidiMessage::NoteOff { key, vel: u7::new(0) } }));
        }
        raw.sort_by_key(|(tick, prio, _)| (*tick, *prio));

        let mut evs: Vec<TrackEvent<'_>> = Vec::with_capacity(raw.len() + 2);
        if !name.is_empty() {
            evs.push(TrackEvent { delta: u28::new(0), kind: TrackEventKind::Meta(MetaMessage::TrackName(name.as_bytes())) });
        }
        let mut prev_tick = 0u64;
        for (tick, _, kind) in raw {
            let delta = tick.saturating_sub(prev_tick).min(u28::max_value().as_int() as u64) as u32;
            prev_tick = tick;
            evs.push(TrackEvent { delta: u28::new(delta), kind });
        }
        evs.push(TrackEvent { delta: u28::new(0), kind: TrackEventKind::Meta(MetaMessage::EndOfTrack) });
        smf_tracks.push(evs);
    }

    let smf = Smf { header: Header::new(Format::Parallel, Timing::Metrical(u15::new(ppq))), tracks: smf_tracks };
    let mut out = Vec::new();
    smf.write_std(&mut out).context("escribir SMF")?;
    Ok(out)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use midly::num::{u15, u24, u28, u4, u7};
    use midly::{Format, Header, TrackEvent};

    /// Escribe un SMF formato 1 a 120→60 BPM (cambio en el compás 2) con una melodía
    /// en la pista 1 y un acorde en la pista 2. PPQ = 480.
    pub fn sample_smf() -> Vec<u8> {
        let ev = |delta: u32, kind| TrackEvent { delta: u28::new(delta), kind };
        let on = |k: u8| TrackEventKind::Midi { channel: u4::new(0), message: MidiMessage::NoteOn { key: u7::new(k), vel: u7::new(100) } };
        let off = |k: u8| TrackEventKind::Midi { channel: u4::new(0), message: MidiMessage::NoteOff { key: u7::new(k), vel: u7::new(0) } };
        let tempo = vec![
            ev(0, TrackEventKind::Meta(MetaMessage::Tempo(u24::new(500_000)))),
            ev(1920, TrackEventKind::Meta(MetaMessage::Tempo(u24::new(1_000_000)))),
            ev(0, TrackEventKind::Meta(MetaMessage::EndOfTrack)),
        ];
        // Melodía: negras A4 C5 (la segunda se pisa 60 ticks con la tercera), silencio, B4 tras el cambio.
        let melody = vec![
            ev(0, TrackEventKind::Meta(MetaMessage::TrackName(b"Lead"))),
            ev(0, on(69)), ev(480, off(69)),
            ev(0, on(72)), ev(480, on(71)), ev(60, off(72)),
            ev(420, off(71)),
            ev(480, on(69)), ev(480, off(69)), // tick 1920..2400 (60 BPM)
            ev(0, TrackEventKind::Meta(MetaMessage::EndOfTrack)),
        ];
        let chords = vec![
            ev(0, on(57)), ev(0, on(60)), ev(0, on(64)),
            ev(1920, off(57)), ev(0, off(60)), ev(0, off(64)),
            ev(0, TrackEventKind::Meta(MetaMessage::EndOfTrack)),
        ];
        let smf = Smf {
            header: Header::new(Format::Parallel, Timing::Metrical(u15::new(480))),
            tracks: vec![tempo, melody, chords],
        };
        let mut out = Vec::new();
        smf.write_std(&mut out).unwrap();
        out
    }

    #[test]
    fn lee_partes_y_tempo() {
        let song = read(&sample_smf()).unwrap();
        assert_eq!(song.parts.len(), 2);
        assert_eq!(song.tempo_bpm, 120.0);
        assert!(song.tempo_changes);
        let (mel, ch) = pick_parts(&song, None, None).unwrap();
        assert_eq!(song.parts[mel].name, "Lead");
        assert_eq!(song.parts[ch.unwrap()].polyphony(), 3);

        let m = monophonic(&song.parts[mel].notes);
        assert_eq!(m.iter().map(|n| n.midi).collect::<Vec<_>>(), [69, 72, 71, 69]);
        assert!((m[1].end() - 1.0).abs() < 1e-9, "el solape se recorta al inicio de la siguiente");
        // Tick 1920 = 2 s (120 BPM); a 60 BPM, 480 ticks = 1 s.
        assert!((m[3].start - 2.0).abs() < 1e-9 && (m[3].duration - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cierra_huecos_pequenos() {
        let n = |start, duration| MidiNote { start, duration, midi: 60 };
        // Corcheas a 124 BPM (0,242 s) acortadas un 5 %, y un silencio de verdad de medio pulso.
        let mut notes = vec![n(0.0, 0.23), n(0.242, 0.23), n(0.484, 0.23), n(0.968, 0.23)];
        assert_eq!(close_gaps(&mut notes, 15.0 / 124.0), 2);
        assert!((notes[0].end() - 0.242).abs() < 1e-9 && (notes[1].end() - 0.484).abs() < 1e-9);
        assert!((notes[2].end() - 0.714).abs() < 1e-9, "el silencio de verdad se queda");
    }

    #[test]
    fn indices_fuera_de_rango() {
        let song = read(&sample_smf()).unwrap();
        assert!(pick_parts(&song, Some(3), None).is_err());
        assert_eq!(pick_parts(&song, Some(2), Some(1)).unwrap(), (1, Some(0)));
    }

    #[test]
    fn exporta_y_relee_midi_multipista() {
        let t1 = [MidiNote { start: 0.0, duration: 0.5, midi: 60 }, MidiNote { start: 0.5, duration: 0.5, midi: 64 }];
        let t2 = [MidiNote { start: 0.0, duration: 1.0, midi: 67 }];
        let l1 = ["hel".to_string(), "lo".to_string()];
        let l2 = ["ah".to_string()];
        let bytes = write_smf(120.0, &[("Voz 1", &t1, &l1), ("Armonía", &t2, &l2)]).unwrap();
        let song = read(&bytes).unwrap();
        assert_eq!(song.parts.len(), 2);
        assert!((song.tempo_bpm - 120.0).abs() < 0.01);
        assert_eq!(song.parts[0].name, "Voz 1");
        assert_eq!(song.parts[0].notes.len(), 2);
        assert_eq!(song.parts[1].name, "Armonía");
        assert_eq!(song.parts[1].notes[0].midi, 67);
    }
}
