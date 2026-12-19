//! Standalone app: `vocalsynth` (audio via CoreAudio; `--help` to choose device).

use std::sync::atomic::Ordering;

use nih_plug::prelude::*;
use vocalsynth_plugin::{VocalSynth, STANDALONE};

fn main() {
    STANDALONE.store(true, Ordering::Relaxed);
    let mut args: Vec<String> = std::env::args().collect();
    // Open the output at the device's actual sample rate: if they don't match (e.g. speakers
    // at 44.1 kHz and the app at 48 kHz), CoreAudio resamples and delivers blocks larger than the
    // configured buffer, causing the nih-plug backend to abort ("Received 558 samples...").
    if !args.iter().any(|a| a == "--sample-rate" || a.starts_with("--sample-rate=")) {
        if let Some(sr) = default_output_rate() {
            args.push("--sample-rate".into());
            args.push(sr.to_string());
        }
    }
    // MIDI keyboard: nih-plug's standalone backend only provides it with JACK.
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
