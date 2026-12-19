//! VocalSynth — singing voice synthesis engine.

pub mod en_g2p;
pub mod llm;
pub mod lyrics;
pub mod engine;
pub mod phonemizer;
pub mod songwriter;
pub mod transcribe;
pub mod types;

#[cfg(feature = "onnx")]
pub mod diffsinger;
#[cfg(feature = "onnx")]
pub mod rvc;
