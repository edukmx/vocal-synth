# Terceros

## OpenUtau (MIT)

`engine/src/diffsinger.rs` porta a Rust la lógica de duración, alineado y preparación de
entradas de `OpenUtau.Core/DiffSinger` (https://github.com/stakira/OpenUtau).

Copyright (c) 2021 stakira and OpenUtau contributors. Distribuido bajo la licencia MIT:
se permite usar, copiar, modificar y distribuir, conservando este aviso de copyright y el
texto de la licencia MIT. El software se ofrece "tal cual", sin garantías.

## CMUdict (BSD)

`dicts/cmudict.dict`, de https://github.com/cmusphinx/cmudict. Copyright (C) 1993-2015
Carnegie Mellon University. Licencia completa en `dicts/CMUDICT-LICENSE`; hay que incluirla
si se redistribuye el diccionario.

## CHiAKi (voicebank DiffSinger)

`voicebanks/Chiaki/`, de https://huggingface.co/chiakic/chiaki-diffsinger. Términos en
`voicebanks/Chiaki/terms.txt`. Resumen:
- Las obras hechas con ella se pueden publicar y vender. **Crédito obligatorio**, por
  ejemplo: `Vocal: CHiAKi (DiffSinger)`.
- No se puede redistribuir el voicebank por separado ni extraer sus pesos para otros modelos.
- El vocoder incluido (`chiaki_vocoder_2026.12.1`) es Apache-2.0.

## Nishiren Gard (voicebank DiffSinger)

`voicebanks/Nishiren/`, de https://github.com/Gardanana/Nishiren-AI-Diffsinger (release v2.1,
SHA-256 138baf89…a5c7). Autor: Gardanana. Términos en `terms-of-service.md` del repositorio. Resumen:
- **Crédito obligatorio** con el nombre del voicebank (`Nishiren`).
- Uso no comercial libre. **Uso comercial: hay que pedir aprobación al autor** caso por caso.
- Pide permiso para contenido sexual o violento; prohíbe contenido político o religioso, NFTs,
  usarlo para entrenar modelos o como entrada de conversores de voz (SVC).
- Solo en el programa previsto o similares que no requieran editar el banco; portarlo a otro
  programa requiere aprobación. Aquí se carga sin modificar ningún archivo (uso personal).
- Redistribuir solo el banco completo y sin editar.
- Vocoder afinado a partir de Potluck Vocoder (tigermeat).

## nih-plug (ISC) y vst3-sys (GPLv3) — plugin
- Origen: https://github.com/robbert-vdh/nih-plug, fijado al commit `de421011f41a6d10fc8c7a6084e4f4dee0143683`.
- nih-plug, nih_plug_egui y la exportación CLAP/standalone son ISC.
- La exportación VST3 usa `vst3-sys` (GPLv3). El `.vst3`, el `.clap` (es el mismo binario, copiado) y
  la app standalone (enlaza la misma librería) llevan ese código: **los tres son GPLv3**. Para uso personal
  no cambia nada; si se distribuyen, tiene que ser con su código bajo GPLv3. Una versión sin GPL necesita
  `nih_plug` con `default-features = false` (sin la feature `vst3`) y quitar `nih_export_vst3!`.
- Dependencias de interfaz y audio: egui / egui-baseview / baseview (MIT/Apache-2.0), cpal (Apache-2.0),
  midir (MIT), jack (MIT), rtrb (MIT/Apache-2.0), clap-sys (MIT/Apache-2.0).

## Hoshino Hanami ~AI❤dol~ for DiffSinger v1.0 (Lotte V) — voicebank
- Origen: enlace de la autora en https://lottev.moe (MediaFire, `Hoshino Hanami ~AIdol~ for DiffSinger v1.0.zip`, 524 MB).
- Voz: uso comercial y no comercial sin pedir permiso; hay que acreditar a "Lotte V"; no volver a subir el
  original (enlazar la descarga oficial). Prohibido el uso político o de odio. Términos completos:
  `voicebanks/Hanami/Terms of Use.pdf` y `__License/`.
- **Su vocoder (AI❤dolGAN) es CC BY-NC-SA 4.0: no comercial.** El motor aún no permite cambiarle el vocoder
  (el de reserva solo se usa en bancos que no traen uno), y cambiarlo tampoco garantiza que suene igual
  (AI❤dolGAN usa su propio rango de mel). Hoy, los renders de Hanami son solo para uso no comercial.
- No se extrajeron las DLL de `_Phonemizers/` (plugins de OpenUtau para Windows; el motor no las usa).

## Lem the Shapeshifter DS 2.5 (wik_wav) — voicebank
- Origen: https://wik-wav.neocities.org/lem-utau-voicebank (Google Drive, `Lem-the-Shapeshifter-DS-2.5-dur26.7z`, 181 MB).
- Uso comercial libre; hay que nombrar "Lem the Shapeshifter DS 2.5"; prohibido NFT/cripto; contenido adulto
  etiquetado por edad. Redistribuir solo completo y sin modificar. Términos: `voicebanks/Lem/documentation/terms/`.
- No trae modelo de tono ni vocoder: el motor genera la curva de tono de las notas (portamento y vibrato) y
  usa el vocoder de CHiAKi (Apache 2.0) vía `VOCALSYNTH_FALLBACK_VOCODER`.
