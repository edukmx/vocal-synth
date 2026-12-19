# VocalSynth · Train RVC Voices on PC

This package trains **two RVC v2 voices** (one female and one male) from **VocalSet 1.2**
(dry studio recordings of professional singers, CC BY 4.0 license) using **Applio** on an
RTX 4070. The result is two `.onnx` models that VocalSynth on macOS uses as a timbre conversion
stage after DiffSinger.

## How to Run

1. Copy this folder to your PC, for example at `C:\VocalSynth-RVC-PC`.
   Use a path **without spaces or accents**.
2. Open Claude Code in that folder and paste the contents of `PROMPT.txt`.
3. Claude handles everything:
   - downloads VocalSet (6 GB), Applio, and its base models;
   - prepares the audio clips;
   - trains both voices and exports them to ONNX.
   Expect around **6–8 hours** total; it can run unattended.
4. Once finished, copy the files from `output\` to your Mac:
   - `vocalset_f.onnx` and `vocalset_m.onnx` → `~/Projects/vocal-synth/voicebanks/_rvc/models/`
   - and `ATTRIBUTION.txt`.
   Then restart the engine.

Free disk space required: about **25 GB** (dataset, PyTorch environment, and checkpoints).

If you prefer running without Claude: use `tools\train_manual.bat` once the dataset is prepared
(step 4 of `CLAUDE.md`).
