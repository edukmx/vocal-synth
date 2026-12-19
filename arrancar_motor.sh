#!/bin/bash
# Arranca el motor de VocalSynth (DiffSinger + RVC) en 127.0.0.1:8080.
# Lo necesitan la app y el plugin VST3/CLAP. Si ya está corriendo, no hace nada.
cd "$(dirname "$0")/engine" || exit 1
if curl -s -m 2 127.0.0.1:8080/v1/rvc >/dev/null; then echo "El motor ya está en marcha."; exit 0; fi
export VOCALSYNTH_ADDR=127.0.0.1:8080
export VOCALSYNTH_VOICEBANKS=../voicebanks
export VOCALSYNTH_CMUDICT=../dicts/cmudict.dict
export VOCALSYNTH_FALLBACK_VOCODER=../voicebanks/Chiaki/dsvocoder
export VOCALSYNTH_RVC_MODELS=../voicebanks/_rvc/models
export VOCALSYNTH_CONTENTVEC=../voicebanks/_rvc/vec-768-layer-12.onnx
nohup ./target/release/vocalsynth-engine > /tmp/vocalsynth-engine.log 2>&1 &
for i in $(seq 1 30); do sleep 1; curl -s -m 2 127.0.0.1:8080/v1/rvc >/dev/null && { echo "Motor listo (log: /tmp/vocalsynth-engine.log)."; exit 0; }; done
echo "El motor no respondió; mira /tmp/vocalsynth-engine.log"; exit 1
