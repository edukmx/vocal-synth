//! MIDI keyboard in the standalone app: nih-plug's standalone backend only provides MIDI
//! with JACK, so here we read CoreMIDI input ports directly.
//! Not used inside a DAW: there, MIDI is delivered by the host.
//!
//! Settings (saved in `~/.config/vocalsynth/midi.json`): which device to listen to
//! (all or a specific one) and which channel (omni or 1..16).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::playback::{MidiIn, MidiRing};

/// Notes arriving from CoreMIDI; read by the audio thread (non-blocking).
static RING: LazyLock<MidiRing> = LazyLock::new(MidiRing::default);
/// The queue is single-producer: CoreMIDI threads (one per port) take turns here.
static PRODUCER: Mutex<()> = Mutex::new(());

/// Listened channel: 0 = all (omni), 1..16.
static CHANNEL: AtomicU8 = AtomicU8::new(0);
/// Listened device: `None` = all.
static DEVICE: Mutex<Option<String>> = Mutex::new(None);
/// Currently connected MIDI input devices.
static PORTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Last accepted note (ms since 1970) and from which device, for the activity indicator.
static LAST_NOTE_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PORT: Mutex<String> = Mutex::new(String::new());

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MidiSettings {
    /// `None` = all devices.
    pub device: Option<String>,
    /// 0 = omni, 1..16 = that channel only.
    pub channel: u8,
}

fn settings_file() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/vocalsynth/midi.json"))
}

pub fn settings() -> MidiSettings {
    MidiSettings {
        device: DEVICE.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        channel: CHANNEL.load(Ordering::Relaxed),
    }
}

/// Applies and saves settings.
pub fn set_settings(s: MidiSettings) {
    CHANNEL.store(s.channel.min(16), Ordering::Relaxed);
    *DEVICE.lock().unwrap_or_else(|e| e.into_inner()) = s.device.clone();
    if let Some(path) = settings_file() {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(json) = serde_json::to_string_pretty(&s) {
            let _ = std::fs::write(path, json);
        }
    }
}

fn load_settings() {
    let s: MidiSettings = settings_file()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    CHANNEL.store(s.channel.min(16), Ordering::Relaxed);
    *DEVICE.lock().unwrap_or_else(|e| e.into_inner()) = s.device;
}

/// Connected input devices.
pub fn ports() -> Vec<String> {
    PORTS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Device of the last note and how many ms ago it arrived (for the activity indicator).
pub fn last_activity() -> Option<(String, u64)> {
    let t = LAST_NOTE_MS.load(Ordering::Relaxed);
    (t > 0).then(|| (LAST_PORT.lock().unwrap_or_else(|e| e.into_inner()).clone(), now_ms().saturating_sub(t)))
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// From the audio thread: next received note (timestamp is set at the start of the block).
pub fn pop() -> Option<MidiIn> {
    RING.pop()
}

/// Translates a MIDI message into a note-on/note-off event with its channel (1..16).
pub fn parse(msg: &[u8]) -> Option<MidiIn> {
    let (&status, rest) = msg.split_first()?;
    let (&note, rest) = rest.split_first()?;
    let vel = rest.first().copied().unwrap_or(0);
    let on = match status & 0xF0 {
        0x90 => vel > 0,
        0x80 => false,
        _ => return None,
    };
    Some(MidiIn { on, note: note & 0x7F, velocity: vel & 0x7F, channel: (status & 0x0F) + 1, time_s: 0.0 })
}

/// Whether a note from `port` on `channel` is accepted under these settings.
pub fn accepts(settings: &MidiSettings, port: &str, channel: u8) -> bool {
    settings.device.as_deref().is_none_or(|d| d == port) && (settings.channel == 0 || settings.channel == channel)
}

fn on_message(port: &str, msg: &[u8]) {
    let Some(ev) = parse(msg) else { return };
    let ok_channel = {
        let c = CHANNEL.load(Ordering::Relaxed);
        c == 0 || c == ev.channel
    };
    // try_lock: the CoreMIDI thread never blocks on the UI.
    let ok_device = match DEVICE.try_lock() {
        Ok(d) => d.as_deref().is_none_or(|d| d == port),
        Err(_) => true,
    };
    // Note-off always passes through: otherwise a note could get stuck when switching channels.
    if ev.on && !(ok_channel && ok_device) {
        return;
    }
    let _turn = PRODUCER.lock().unwrap_or_else(|e| e.into_inner());
    RING.push(ev);
    if ev.on {
        LAST_NOTE_MS.store(now_ms(), Ordering::Relaxed);
        if let Ok(mut p) = LAST_PORT.try_lock() {
            p.clear();
            p.push_str(port);
        }
    }
}

/// Connects MIDI devices and rescans every 2 s in case one is plugged in or unplugged.
pub fn start() {
    load_settings();
    std::thread::Builder::new()
        .name("vocalsynth-midi-in".into())
        .spawn(|| {
            let mut connected: Vec<(String, midir::MidiInputConnection<()>)> = Vec::new();
            loop {
                if let Ok(probe) = midir::MidiInput::new("VocalSynth") {
                    let names: Vec<String> = probe.ports().iter().filter_map(|p| probe.port_name(p).ok()).collect();
                    connected.retain(|(n, _)| names.contains(n));
                    for name in &names {
                        if connected.iter().any(|(n, _)| n == name) {
                            continue;
                        }
                        let Ok(input) = midir::MidiInput::new("VocalSynth") else { continue };
                        let Some(port) = input.ports().into_iter().find(|p| input.port_name(p).ok().as_deref() == Some(name.as_str())) else {
                            continue;
                        };
                        let port_name = name.clone();
                        let cb = move |_stamp: u64, msg: &[u8], _: &mut ()| on_message(&port_name, msg);
                        if let Ok(conn) = input.connect(&port, t!("VocalSynth input", "VocalSynth entrada"), cb, ()) {
                            connected.push((name.clone(), conn));
                        }
                    }
                    *PORTS.lock().unwrap_or_else(|e| e.into_inner()) = names;
                }
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_note_on_and_note_off_with_channel() {
        let on = parse(&[0x93, 60, 100]).unwrap();
        assert!(on.on && on.note == 60 && on.velocity == 100 && on.channel == 4);
        assert!(!parse(&[0x90, 60, 0]).unwrap().on, "note on with velocity 0 = note off");
        assert!(!parse(&[0x80, 62, 40]).unwrap().on);
        assert!(parse(&[0xB0, 64, 127]).is_none(), "pedal and other CCs are not notes");
        assert!(parse(&[0x90]).is_none());
    }

    #[test]
    fn filters_by_device_and_channel() {
        let omni = MidiSettings::default();
        assert!(accepts(&omni, "Keystation", 1) && accepts(&omni, "Other", 16));
        let solo = MidiSettings { device: Some("Keystation".into()), channel: 2 };
        assert!(accepts(&solo, "Keystation", 2));
        assert!(!accepts(&solo, "Keystation", 1));
        assert!(!accepts(&solo, "Other", 2));
    }
}
