//! VocalSynth — motor de síntesis de voz cantada.

pub mod en_g2p;
pub mod llm;
pub mod lyrics;
pub mod engine;
pub mod phonemizer;
pub mod songwriter;
pub mod types;

#[cfg(feature = "onnx")]
pub mod diffsinger;
#[cfg(feature = "onnx")]
pub mod rvc;
