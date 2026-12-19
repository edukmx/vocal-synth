# Third-Party Components

## OpenUtau (MIT)

`engine/src/diffsinger.rs` ports the duration, alignment, and input preparation logic from
`OpenUtau.Core/DiffSinger` (https://github.com/stakira/OpenUtau) to Rust.

Copyright (c) 2021 stakira and OpenUtau contributors. Distributed under the MIT license:
permission is granted to use, copy, modify, and distribute, provided this copyright notice
and the MIT license text are retained. The software is provided "as is", without warranty.

## CMUdict (BSD)

`dicts/cmudict.dict`, from https://github.com/cmusphinx/cmudict. Copyright (C) 1993-2015
Carnegie Mellon University. Full license in `dicts/CMUDICT-LICENSE`; it must be included
if the dictionary is redistributed.

## CHiAKi (DiffSinger voicebank)

`voicebanks/Chiaki/`, from https://huggingface.co/chiakic/chiaki-diffsinger. Terms in
`voicebanks/Chiaki/terms.txt`. Summary:
- Works made with it may be published and sold. **Credit required**, for example:
  `Vocal: CHiAKi (DiffSinger)`.
- You may not redistribute the voicebank separately or extract its weights for other models.
- The bundled vocoder (`chiaki_vocoder_2026.12.1`) is Apache-2.0.

## Nishiren Gard (DiffSinger voicebank)

`voicebanks/Nishiren/`, from https://github.com/Gardanana/Nishiren-AI-Diffsinger (release v2.1,
SHA-256 138baf89…a5c7). Author: Gardanana. Terms in `terms-of-service.md` in that repository. Summary:
- **Credit required** with the voicebank name (`Nishiren`).
- Free for noncommercial use. **Commercial use requires author approval** on a case-by-case basis.
- Requires permission for sexual or violent content; prohibits political or religious content, NFTs,
  model training, or using it as input to voice conversion (SVC) models.
- Intended only for the target program or compatible tools that do not require editing the bank;
  porting it to another program requires approval. Loaded here unmodified (personal use).
- Redistribute only as the complete, unmodified voicebank.
- Vocoder fine-tuned from Potluck Vocoder (tigermeat).

## nih-plug (ISC) and vst3-sys (GPLv3) — plugin
- Source: https://github.com/robbert-vdh/nih-plug, pinned to commit `de421011f41a6d10fc8c7a6084e4f4dee0143683`.
- nih-plug, nih_plug_egui, and CLAP/standalone export are ISC.
- VST3 export uses `vst3-sys` (GPLv3). The `.vst3`, `.clap` (same binary, copied), and
  standalone app (links the same library) include that code: **all three are GPLv3**. For personal use
  nothing changes; if distributed, source must be provided under GPLv3. A GPL-free build requires
  `nih_plug` with `default-features = false` (without the `vst3` feature) and removing `nih_export_vst3!`.
- UI and audio dependencies: egui / egui-baseview / baseview (MIT/Apache-2.0), cpal (Apache-2.0),
  midir (MIT), jack (MIT), rtrb (MIT/Apache-2.0), clap-sys (MIT/Apache-2.0).

## Hoshino Hanami ~AI❤dol~ for DiffSinger v1.0 (Lotte V) — voicebank
- Source: author's link at https://lottev.moe (MediaFire, `Hoshino Hanami ~AIdol~ for DiffSinger v1.0.zip`, 524 MB).
- Voice: commercial and noncommercial use without asking permission; credit "Lotte V"; do not re-upload
  the original (link to the official download). Political or hate content is prohibited. Full terms:
  `voicebanks/Hanami/Terms of Use.pdf` and `__License/`.
- **Its vocoder (AI❤dolGAN) is CC BY-NC-SA 4.0: noncommercial only.** The engine does not yet allow
  swapping its vocoder (the fallback vocoder is only used for banks without one), and swapping it does
  not guarantee identical sound (AI❤dolGAN uses its own mel range). Currently, Hanami renders are for
  noncommercial use only.
- DLLs from `_Phonemizers/` were not extracted (Windows OpenUtau plugins; unused by the engine).

## Lem the Shapeshifter DS 2.5 (wik_wav) — voicebank
- Source: https://wik-wav.neocities.org/lem-utau-voicebank (Google Drive, `Lem-the-Shapeshifter-DS-2.5-dur26.7z`, 181 MB).
- Free for commercial use; credit "Lem the Shapeshifter DS 2.5"; no NFT/crypto; adult content must be
  age-labeled. Redistribute only complete and unmodified. Terms: `voicebanks/Lem/documentation/terms/`.
- Does not ship a pitch model or vocoder: the engine generates the note pitch curve (portamento and
  vibrato) and uses CHiAKi's vocoder (Apache-2.0) via `VOCALSYNTH_FALLBACK_VOCODER`.

## egui-baseview (MIT)
- Local copy in `plugin/vendor/egui_baseview`, from commit `ec70c3fe6b2f070dcacbc22924431edbe24bd1c0` of https://github.com/BillyDM/egui-baseview.
- Change: inside a DAW, keys unused by the UI are forwarded back to the host (`PASS_KEYS_TO_HOST`).

## Singing Voice Import (models, not included in the repo)

- **RMVPE** (`voicebanks/_import/rmvpe/rmvpe.onnx`): pitch detector from the RVC project, MIT license.
  Downloaded from huggingface.co/lj1995/VoiceConversionWebUI.
- **Whisper large-v3-turbo** (`voicebanks/_import/whisper/ggml-large-v3-turbo-q5_0.bin`): OpenAI model,
  MIT license; GGML format from ggerganov/whisper.cpp (MIT). Used via the `whisper-rs` crate (Unlicense).
- SOME (openvpi note segmenter) is not used: its code is MIT, but its weights are CC BY-NC-SA 4.0
  (noncommercial). Notes are produced by a custom segmenter over the RMVPE pitch curve.
