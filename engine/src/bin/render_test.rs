//! Prueba aislada de la cadena DiffSinger (sin servidor): una frase fija -> wav.
//!     cargo run --release --features onnx --bin render_test -- <voicebank> <cmudict> <salida.wav>

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use vocalsynth_engine::diffsinger::{SynthNote, Voicebank};
use vocalsynth_engine::en_g2p::CmuDict;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() == 3, "uso: render_test <voicebank> <cmudict> <salida.wav>");
    let (vb_dir, dict_path, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));

    let t = Instant::now();
    let mut vb = Voicebank::load(&vb_dir)?;
    let dict = CmuDict::load(&dict_path)?;
    println!("cargado {} + CMUdict ({} palabras) en {:.1}s", vb.name, dict.len(), t.elapsed().as_secs_f32());

    // "I love you so much" a 100 BPM (0,6 s por pulso), una palabra por nota.
    let beat = 0.6;
    let melody: [(&str, u8, f64); 5] = [("I", 67, 1.0), ("love", 69, 1.0), ("you", 71, 2.0), ("so", 69, 1.0), ("much", 67, 2.0)];
    let mut notes = Vec::new();
    let mut time = 0.5; // la frase empieza en 0,5 s, con sitio para la consonante inicial
    for (word, midi, beats) in melody {
        let phonemes = dict.phonemes(word).with_context(|| format!("palabra {word}"))?;
        println!("  {word:<5} midi {midi}  {phonemes:?}");
        notes.push(SynthNote { start: time, duration: beats * beat, midi, phonemes: Some(phonemes), expr: Default::default() });
        time += beats * beat;
    }

    let t = Instant::now();
    let r = vb.synthesize(&notes)?;
    let secs = r.samples.len() as f64 / r.sample_rate as f64;
    let peak = r.samples.iter().fold(0f32, |m, x| m.max(x.abs()));
    let rms = (r.samples.iter().map(|x| (x * x) as f64).sum::<f64>() / r.samples.len() as f64).sqrt();
    println!(
        "render: {secs:.2}s de audio en {:.1}s | inicio {:.3}s | pico {peak:.3} | rms {rms:.4}",
        t.elapsed().as_secs_f32(),
        r.start_s
    );

    // El pitch predicho debe seguir las notas (mediana del tramo central de cada nota).
    for n in &notes {
        let a = ((n.start + n.duration * 0.25 - r.start_s) / r.frame_s).max(0.0) as usize;
        let b = ((n.start + n.duration * 0.75 - r.start_s) / r.frame_s).max(0.0) as usize;
        let end = b.min(r.pitch_midi.len());
        if a >= end {
            println!("  nota {}  (demasiado corta para medir pitch)", n.midi);
            continue;
        }
        let mut seg: Vec<f32> = r.pitch_midi[a..end].to_vec();
        seg.sort_by(f32::total_cmp);
        let med = seg[seg.len() / 2];
        println!("  nota {}  pitch predicho {:.2}  (desvío {:+.2} semitonos)", n.midi, med, med - n.midi as f32);
    }

    let line: Vec<String> = r.phones.iter().map(|(p, f)| format!("{}:{f}", p.trim_start_matches("en/"))).collect();
    println!("  fonemas (frames): {}", line.join(" "));
    for (n, mn, avg, mx) in &r.curves {
        println!("  {n:<11} min {mn:7.2}  media {avg:7.2}  max {mx:7.2}");
    }

    let spec = hound::WavSpec { channels: 1, sample_rate: r.sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(&out, spec)?;
    for s in &r.samples {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    w.finalize()?;
    println!("✓ {}", out.display());
    Ok(())
}
