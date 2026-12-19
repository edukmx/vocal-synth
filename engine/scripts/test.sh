#!/usr/bin/env bash
# Smoke-tests the API: requests a 3-note phrase and saves the wav.
set -euo pipefail
ADDR="${1:-http://localhost:8080}"
KEY="${VOCALSYNTH_API_KEY:-}"
AUTH=()
if [ -n "$KEY" ]; then AUTH=(-H "Authorization: Bearer $KEY"); fi

echo "== voices =="
curl -s ${AUTH[@]:+"${AUTH[@]}"} "$ADDR/v1/voices"; echo

echo "== render -> output.wav =="
curl -s ${AUTH[@]:+"${AUTH[@]}"} -H "Content-Type: application/json" \
  -X POST "$ADDR/v1/render" -o output.wav \
  -d '{
    "voice": "placeholder_tone",
    "sample_rate": 44100,
    "notes": [
      { "start": 0.0, "duration": 0.5, "midi": 60, "lyric": "ho" },
      { "start": 0.5, "duration": 0.5, "midi": 64, "lyric": "la" },
      { "start": 1.0, "duration": 0.8, "midi": 67, "lyric": "aa" }
    ]
  }'
echo "wrote: output.wav"
