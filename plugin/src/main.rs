//! App standalone: `vocalsynth` (audio por CoreAudio; `--help` para elegir dispositivo).

use std::sync::atomic::Ordering;

use nih_plug::prelude::*;
use vocalsynth_plugin::{VocalSynth, STANDALONE};

fn main() {
    STANDALONE.store(true, Ordering::Relaxed);
    let mut args: Vec<String> = std::env::args().collect();
    // Abrir la salida a la frecuencia real del dispositivo: si no coincide (p. ej. altavoces
    // a 44,1 kHz y la app a 48 kHz), CoreAudio remuestrea y entrega bloques más grandes que el
    // buffer configurado, y el backend de nih-plug aborta ("Received 558 samples...").
    if !args.iter().any(|a| a == "--sample-rate" || a.starts_with("--sample-rate=")) {
        if let Some(sr) = default_output_rate() {
            args.push("--sample-rate".into());
            args.push(sr.to_string());
        }
    }
    // Teclado MIDI: el backend standalone de nih-plug solo lo da con JACK.
    #[cfg(target_os = "macos")]
    vocalsynth_plugin::ext_midi::start();
    nih_export_standalone_with_args::<VocalSynth, _>(args);
}

#[cfg(target_os = "macos")]
fn default_output_rate() -> Option<u32> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let dev = cpal::default_host().default_output_device()?;
    Some(dev.default_output_config().ok()?.sample_rate().0)
}

#[cfg(not(target_os = "macos"))]
fn default_output_rate() -> Option<u32> {
    None
}
