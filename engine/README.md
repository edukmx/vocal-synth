# VocalSynth — motor

API HTTP en Rust que recibe **notas + letra** y devuelve **wav**. Ver `../SPECS.md`.

Estado: **canta en inglés con dos voicebanks DiffSinger reales** (CHiAKi y Nishiren), en CPU en el Mac.
Verificado: pitch de cada nota medido en el audio en las dos voces; pronunciación de las dos
escuchada y entendible (CHiAKi 18-12-2026; Nishiren 19-12-2026, ya con su diccionario propio).
También tiene una voz de prueba (`placeholder_tone`, un seno por nota) que funciona sin modelos.

## Compilar y arrancar

```bash
cd engine
# Solo voz de prueba (no necesita ONNX Runtime):
cargo build --release
# Con voz real. CPU en cualquier máquina; GPU con `coreml` (Mac) o `cuda` (PC):
cargo build --release --features onnx

VOCALSYNTH_API_KEY=pon_una_clave \
VOCALSYNTH_VOICEBANKS=../voicebanks \
VOCALSYNTH_CMUDICT=../dicts/cmudict.dict \
./target/release/vocalsynth-engine
```

Variables de entorno:
- `VOCALSYNTH_ADDR`: dirección de escucha (por defecto `0.0.0.0:8080`).
- `VOCALSYNTH_API_KEY`: si la pones, exige `Authorization: Bearer <key>`. Si no, API abierta.
- `VOCALSYNTH_VOICEBANKS`: carpeta con un voicebank DiffSinger por subcarpeta. Cada uno es una
  voz más; su id es el nombre de la carpeta en minúsculas (`Chiaki` → `chiaki`).
- `VOCALSYNTH_VOICEBANK`: un solo banco (se puede combinar con la anterior; no se carga dos veces).
- `VOCALSYNTH_FALLBACK_VOCODER`: carpeta de un vocoder (con `vocoder.yaml`) para los bancos que no traen el
  suyo (Lem). Recomendado: `../voicebanks/Chiaki/dsvocoder` (Apache 2.0).
- `VOCALSYNTH_CMUDICT`: obligatorio para las voces reales (todas cantan en inglés con CMUdict).

Qué bancos sirven: los de OpenUtau con `dsconfig.yaml` en la raíz, carpetas `dsdur/` y `dspitch/`
(y opcionalmente `dsvariance/`) con sus modelos, vocoder y los 39 fonemas ingleses (con prefijo
`en/` o monolingües sin prefijo). Tanto `languages.json` como `speakers` son opcionales (soporta
bancos monolingües y de un solo hablante sin `.emb`). Probados: CHiAKi v1.8.1 y Nishiren v2.1. El
motor se adapta a lo que cambia entre bancos:
- Cada modelo recibe solo las entradas que declara (`depth`, `voicing`, `note_rest`,
  `word_div`...). Si pide una que el motor no sabe dar, el banco se salta con su nombre.
- Cada etapa usa su propia tabla de ids de fonema y su propio tamaño de embed.
- El vocoder se busca en la carpeta que nombra `dsconfig.yaml` o, si no existe, en `dsvocoder/`.
- Cada modo de voz (speaker) del banco es una voz más. El primero lleva el id del banco y el
  resto, `<banco>_<modo>`: Nishiren da `nishiren` (Standard), `nishiren_sweet`, `nishiren_soft`,
  `nishiren_power`, `nishiren_emotional`, `nishiren_screamo` y `nishiren_2p`. Los modos de un banco
  comparten los modelos cargados (un solo banco en memoria) y renderizan por turnos.

Un banco que no cumple se salta al arrancar con un aviso en el log que dice por qué; los demás siguen.

`ort` está fijado a **2.0.0-rc.15** (la 2.x aún es prerelease), con `ort/std` y TLS nativo.
La feature `coreml` compila; falta medir qué partes de los modelos acelera de verdad.

## Endpoints

- `GET /health` → `ok`
- `GET /v1/voices` → lista de voces (`placeholder_tone` y una por voicebank cargado)
- `POST /v1/render` → cuerpo JSON `{voice, sample_rate, tempo, notes[], expression?}`, devuelve `audio/wav`.
  La muestra 0 es el tiempo 0 de la canción; si la primera consonante empieza antes de 0,
  la cabecera `X-Audio-Start-Seconds` dice cuánto (negativo). Las voces DiffSinger usan el
  `sample_rate` nativo del banco (indicado en la cabecera WAV). Errores de entrada/letra → 400.
  `expression` (opcional) permite ajustar timbre y estilo al vuelo: `gender` (`-1..1`), `tension`
  (`-10..10`), `breathiness` / `voicing` / `energy` (offsets en dB, `-48..48`), `velocity` (`0.25..4`),
  `expr` (`0..2`) y `speaker_mix` (p. ej. `{"power": 0.6, "soft": 0.4}`, normalizado a 1.0).
- `POST /v1/phonemize` → fonemas con timing del phonemizer español (depuración, sin audio)
- `POST /v1/lyrics` → el LLM escribe la letra para una melodía (ver abajo). 503 si no hay clave.

### Letra con LLM (`POST /v1/lyrics`)

Cuerpo: `{voice, notes[{start,duration,midi}], chords[...], style, theme, tempo}`. `notes` es la
melodía (una nota a la vez); `chords` el acompañamiento, opcional. Respuesta:
`{key, chords[{start,end,name}], lyrics[], attempts, model}`, con un token por nota (palabra o `+`).

- El motor calcula la tonalidad (perfiles de Krumhansl, y la raíz del primer acorde desempata
  entre relativas, p. ej. do mayor / la menor) y nombra los acordes. Se lo da al LLM junto con
  el estilo, el tema y cada frase nota a nota (altura, si es corta o larga, sobre qué acorde).
- Cada palabra se comprueba con la pronunciación de **esa voz** (diccionario del banco y
  CMUdict): debe existir y no tener más sílabas que notas cubre. Si algo falla, el motor le
  devuelve al LLM la lista de problemas y reintenta (3 intentos); si sigue mal, 422 con la lista.
- El estilo cambia la letra (registro, repetición, cuánto texto), no cómo canta la voz.
- Proveedor: DeepSeek en DeepInfra (API compatible con OpenAI). Variables:
  - Clave: `DEEPINFRA_API_KEY`, o el fichero `~/.config/vocalsynth/deepinfra.key` con permisos 600
    (el motor no arranca si el fichero lo puede leer otro usuario). La clave solo vive en el motor.
  - `VOCALSYNTH_LLM_MODEL` (por defecto `deepseek-ai/DeepSeek-V4.1-Flash-1214`).
  - `VOCALSYNTH_LLM_URL` (por defecto `https://api.deepinfra.com/v1/openai`).
  - `VOCALSYNTH_DEBUG_LLM=1` imprime la respuesta y el uso de tokens.
- Probado con DeepSeek V4.1 Flash 1214 el 19-12-2026: 13–17 s por letra (casi todo es razonamiento,
  ~1 200–1 700 tokens), unos 0,0005 $ por letra, válida al primer intento. La versión `-1207` no
  existe en DeepInfra (404).

### Letras de las voces reales (inglés)

- Una palabra inglesa por nota. Se busca primero en el diccionario del propio banco
  (`dsdur/dsdict-en.yaml`, como hace OpenUtau) y, si no está, en CMUdict (126 052 palabras).
  Nishiren trae su pronunciación de unas 38 000 palabras (vocales reducidas `ax`, flaps `dx`);
  las básicas (love, my, you...) no están y salen de CMUdict, igual que en OpenUtau.
- `+` en una nota = continúa la palabra anterior: siguiente sílaba (`hello` + `+` → "hel" / "lo")
  o melisma si ya no quedan sílabas.
- `AP` o `br` = respiración. Los huecos entre notas son silencio.
- Una palabra que no esté en CMUdict devuelve 400 con la palabra.

## Cómo funciona la voz real (`src/diffsinger.rs`)

8 modelos ONNX por voicebank (contrato exacto en `../voicebanks/CHIAKI.md`):
duración (codificador + predictor) → pitch (codificador + predictor) → variance
(codificador + predictor: respiración, tensión) → acústico (mel) → vocoder (onda).

Las convenciones siguen a OpenUtau (`OpenUtau.Core/DiffSinger`, MIT): 500 ms de relleno por
frase para las consonantes iniciales, las consonantes de ataque pertenecen a la palabra
anterior, la vocal cae en el inicio de su nota, 8 frames de silencio al principio y al
final, frames de 11,61 ms con redondeo acumulado, pitch en MIDI y f0 en Hz para acústico y
vocoder. Pasos: pitch 10, variance 40, acústico 20; depth 0,3.

Rendimiento medido en el M4 Max (CPU): unos 2,2 s de cálculo por 6,6 s de audio.

## Herramientas

`render_test` imprime los frames de cada fonema y el rango de las curvas de variance; con
`VOCALSYNTH_DEBUG_CURVES=1` también la media de cada curva por fonema.

```bash
# Entradas/salidas de cualquier ONNX
cargo run --release --features onnx --bin inspect -- modelo.onnx
# Render aislado ("I love you so much") con comprobación de pitch por nota
cargo run --release --features onnx --bin render_test -- ../voicebanks/Chiaki ../dicts/cmudict.dict salida.wav
```

## Phonemizer de español (`src/phonemizer.rs`)

G2P por reglas: vocales, dígrafos (ch, ll, rr, qu, gu/gü), c/g ante e,i, ñ, j, z, v, h muda, x.
Seseo por defecto (`const SESEO`). Aún **no está conectado a CHiAKi**: CHiAKi usa sus propios
símbolos `es/*` (idioma 4) y hay que mapearlos antes de cantar en español.

Limitaciones: `r`/`rr` a principio de palabra, diptongos (i/u débiles como glides).

## Pendiente

- Español con CHiAKi: mapear el phonemizer a los símbolos `es/*` del banco.
- Probar `coreml` (Mac) y `cuda` (PC) y medir.
- Bancos con otra estructura (sin `dsvariance`, sin ids de idioma, un solo idioma sin prefijo en
  los modelos): hoy se saltan al cargar.
- Expresión (Fase 3): curvas de género, tensión, respiración, pitch a mano.
- Plugin (VST3 + standalone) que use `/v1/lyrics` y `/v1/render`.

## Estructura

```
engine/
├─ Cargo.toml             # deps; features onnx / cuda / coreml
├─ src/
│  ├─ main.rs             # servidor axum, rutas, auth, wav
│  ├─ lib.rs              # módulos del motor
│  ├─ types.rs            # contrato de API (Note, RenderRequest, Voice)
│  ├─ engine.rs           # elige voz, alinea el audio a t=0
│  ├─ diffsinger.rs       # cadena de 8 modelos (feature onnx)
│  ├─ en_g2p.rs           # inglés con CMUdict
│  ├─ lyrics.rs           # tonalidad, acordes, frases, prompt y validación de la letra
│  ├─ songwriter.rs       # letra = LLM + validación + reintentos
│  ├─ llm.rs              # cliente de chat (DeepInfra)
│  ├─ phonemizer.rs       # G2P español
│  └─ bin/                # inspect, render_test
└─ scripts/test.sh        # prueba con curl
```

## Voces instaladas

| Voz | Tipo | Modos | Notas |
|---|---|---|---|
| CHiAKi | femenina | chiaki | modelo de tono propio |
| Nishiren | femenina | Standard, Sweet, Soft, Power, Emotional, Screamo, 2P | modelo de tono propio |
| Hanami Hoshino | femenina (F3–A5) | Root, Fragrance, Nectar | fonemas en `phonemes.txt`; su vocoder es no comercial |
| Lem DS 2.5 | masculina, barítono (A2–D5) | Civet, Phascogale, Quoll | sin modelo de tono: curva generada de las notas (`rule_pitch`: portamento + vibrato); necesita `VOCALSYNTH_FALLBACK_VOCODER` |

Para voces masculinas, baja la melodía: `vocalsynth-client ... --transpose -12`.
