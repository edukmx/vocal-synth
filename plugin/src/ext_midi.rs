//! Teclado MIDI en la app independiente: el backend standalone de nih-plug solo da MIDI
//! con JACK, así que aquí se leen directamente todos los puertos de entrada de CoreMIDI.
//! Dentro de un DAW no se usa: allí el MIDI lo entrega el host.

use std::sync::{LazyLock, Mutex};

use crate::playback::{MidiIn, MidiRing};

/// Notas que llegan de CoreMIDI; las lee el hilo de audio (sin bloquear).
static RING: LazyLock<MidiRing> = LazyLock::new(MidiRing::default);
/// La cola es de un productor: los hilos de CoreMIDI (uno por puerto) se turnan aquí.
static PRODUCER: Mutex<()> = Mutex::new(());

/// Desde el hilo de audio: siguiente nota recibida (el tiempo se pone al inicio del bloque).
pub fn pop() -> Option<MidiIn> {
    RING.pop()
}

/// Traduce un mensaje MIDI a nota pulsada/soltada (cualquier canal).
pub fn parse(msg: &[u8]) -> Option<MidiIn> {
    let (&status, rest) = msg.split_first()?;
    let (&note, rest) = rest.split_first()?;
    let vel = rest.first().copied().unwrap_or(0);
    let on = match status & 0xF0 {
        0x90 => vel > 0,
        0x80 => false,
        _ => return None,
    };
    Some(MidiIn { on, note: note & 0x7F, velocity: vel & 0x7F, time_s: 0.0 })
}

fn push(ev: MidiIn) {
    let _turn = PRODUCER.lock().unwrap_or_else(|e| e.into_inner());
    RING.push(ev);
}

/// Conecta todos los teclados MIDI y vuelve a mirar cada 2 s por si se enchufa uno nuevo.
pub fn start() {
    std::thread::Builder::new()
        .name("vocalsynth-midi-in".into())
        .spawn(|| {
            let mut connected: Vec<(String, midir::MidiInputConnection<()>)> = Vec::new();
            loop {
                if let Ok(probe) = midir::MidiInput::new("VocalSynth") {
                    let names: Vec<String> = probe.ports().iter().filter_map(|p| probe.port_name(p).ok()).collect();
                    // Puertos desenchufados: se sueltan.
                    connected.retain(|(n, _)| names.contains(n));
                    for name in names {
                        if connected.iter().any(|(n, _)| *n == name) {
                            continue;
                        }
                        let Ok(input) = midir::MidiInput::new("VocalSynth") else { continue };
                        let Some(port) = input.ports().into_iter().find(|p| input.port_name(p).ok().as_deref() == Some(name.as_str())) else {
                            continue;
                        };
                        let cb = |_stamp: u64, msg: &[u8], _: &mut ()| {
                            if let Some(ev) = parse(msg) {
                                push(ev);
                            }
                        };
                        if let Ok(conn) = input.connect(&port, "VocalSynth entrada", cb, ()) {
                            connected.push((name, conn));
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn lee_note_on_y_note_off_de_cualquier_canal() {
        let on = parse(&[0x93, 60, 100]).unwrap();
        assert!(on.on && on.note == 60 && on.velocity == 100);
        assert!(!parse(&[0x90, 60, 0]).unwrap().on, "note on con velocidad 0 = soltar");
        assert!(!parse(&[0x80, 62, 40]).unwrap().on);
        assert!(parse(&[0xB0, 64, 127]).is_none(), "el pedal y otros controles no son notas");
        assert!(parse(&[0x90]).is_none());
    }
}
