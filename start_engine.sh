#!/bin/bash
# Starts the VocalSynth engine (DiffSinger + RVC) on 127.0.0.1:8080.
# Required by the standalone app and the VST3/CLAP plugin. No-op if already running.
cd "$(dirname "$0")/engine" || exit 1
if curl -s -m 2 127.0.0.1:8080/v1/rvc >/dev/null; then echo "Engine is already running."; exit 0; fi
export VOCALSYNTH_ADDR=127.0.0.1:8080
export VOCALSYNTH_VOICEBANKS=../voicebanks
export VOCALSYNTH_CMUDICT=../dicts/cmudict.dict
export VOCALSYNTH_FALLBACK_VOCODER=../voicebanks/Chiaki/dsvocoder
export VOCALSYNTH_RVC_MODELS=../voicebanks/_rvc/models
export VOCALSYNTH_CONTENTVEC=../voicebanks/_rvc/vec-768-layer-12.onnx
# Vocal-to-MIDI+lyrics import (engine built with `cargo build --release --features transcribe`)
export VOCALSYNTH_RMVPE=../voicebanks/_import/rmvpe/rmvpe.onnx
export VOCALSYNTH_WHISPER=../voicebanks/_import/whisper/ggml-large-v3-turbo-q5_0.bin
nohup ./target/release/vocalsynth-engine > /tmp/vocalsynth-engine.log 2>&1 &
for i in $(seq 1 30); do sleep 1; curl -s -m 2 127.0.0.1:8080/v1/rvc >/dev/null && { echo "Engine ready (log: /tmp/vocalsynth-engine.log)."; exit 0; }; done
echo "Engine did not respond; check /tmp/vocalsynth-engine.log"; exit 1
