# VocalSynth — Especificaciones técnicas

Estudio de voz cantada por IA, open source, estilo ACE Studio.
**Letra + MIDI → voz cantada (acapella)**, con el motor en el PC y un VST en el Mac.

> Estado: borrador v0.1 · Fecha: 2026-12-18
> Basado en el código público de OpenUtau y el flujo documentado de ACE Studio (ACE Bridge). No se descompila ningún binario propietario.

---

## 1. Objetivo

Construir un sistema propio que, dentro de Ableton Live (u otro DAW), permita escribir notas + letra y obtener una voz cantada realista, sin música, usando modelos open source. El motor pesado corre en el PC con la 4070; el Mac solo lleva la interfaz (VST) y habla con el PC por API.

### No-objetivos (de momento)
- No es síntesis en tiempo real nota a nota. Se compone y se pulsa *render* (ACE Studio funciona igual: 3–10 s por render).
- No se genera acompañamiento musical. Solo voz.
- No se clona la voz de una persona real sin su consentimiento.

---

## 2. Arquitectura general

```
   MAC (Ableton Live)                         PC con RTX 4070 (Ubuntu)
┌──────────────────────────┐   HTTP/JSON   ┌───────────────────────────────┐
│  VST3/AU "VocalSynth"     │ ────────────> │  Servidor de inferencia        │
│  - editor notas + letra   │  notas+letra  │  ├─ Phonemizer (letra→fonemas) │
│  - selección de voz       │  + voz + opts │  ├─ Modelo duración (dsdur)    │
│  - botón Render           │               │  ├─ Modelo pitch (dspitch)     │
│  - reproduce / vuelca wav │ <──────────── │  ├─ Modelo variance            │
│                           │   audio wav   │  ├─ Modelo acústico            │
└──────────────────────────┘               │  └─ Vocoder (nsf_hifigan)      │
                                            │  (+ RVC opcional, timbre final)│
                                            └───────────────────────────────┘
```

El reparto es el mismo que usa ACE Studio con su plugin ACE Bridge: cliente fino en el DAW, motor en otra máquina. Valida que el diseño es correcto.

### Red
- El PC expone la API solo en la LAN (o por la VPN si se accede desde fuera).
- Firewall: puerto abierto únicamente a la IP del Mac.
- Autenticación por API key en cabecera (`Authorization: Bearer <key>`).

---

## 3. Componentes

### 3.1 Motor de inferencia (PC)

Reutiliza el stack DiffSinger de OpenUtau en lugar de reescribirlo.

| Etapa | Qué hace | Origen |
|---|---|---|
| Phonemizer | Convierte la letra en fonemas repartidos en el tiempo según las notas vecinas | OpenUtau (independiente del renderer) |
| `dsdur` | Predice la duración de cada fonema | Voicebank DiffSinger |
| `dspitch` | Predice la curva de entonación | Voicebank DiffSinger |
| `dsvariance` | Dinámica/timbre variable | Voicebank DiffSinger |
| Acústico | Genera el mel-espectrograma | Voicebank DiffSinger |
| Vocoder | Mel → audio (wav) | `nsf_hifigan` |
| RVC (opc.) | Convierte el timbre a otra voz | Retrieval-based Voice Conversion |

- Una **voz** = un voicebank DiffSinger (`character.yaml`, modelos `ds*`, phonemizer por defecto).
- Servidor: **Rust** (`axum`) envolviendo la inferencia ONNX con **`ort`** (ONNX Runtime). GPU vía CUDA (execution provider de ORT).
- Arranca como servicio systemd; sin autodescarga ni timeouts que maten renders largos.

**Decisión de lenguaje: Rust de principio a fin.** La red neuronal son modelos ONNX y se cargan con `ort`, igual que OpenUtau los corre en C# sin Python. El coste de ir directo a Rust es que **el phonemizer y la preparación de features hay que portarlos** desde el código de OpenUtau (C#), porque no existen en Rust. Reparto:

| Parte | En Rust | Esfuerzo |
|---|---|---|
| Servidor HTTP (`axum`) | Nativo | Bajo |
| Inferencia ONNX (`ort`, dur/pitch/variance/acústico/vocoder) | Nativo, solo cargar y ejecutar | Bajo |
| **Phonemizer** (letra→fonemas con timing) | **Portar desde OpenUtau** | **Alto** |
| Preparación de features entre etapas | **Portar desde OpenUtau** | **Medio-alto** |

El phonemizer se porta por idioma. Hecho primero el **inglés** (CMUdict); el de español existe pero falta mapearlo al banco.

### 3.2 Plugin VST (Mac)

Equivalente a ACE Bridge.

- Framework: **JUCE** (C++), salida VST3 y AU.
- UI propia de notas + letra: el MIDI del DAW **no transporta sílabas**, así que el plugin necesita su propio piano roll o campo de letra por nota (igual que OpenUtau/ACE).
- Funciones v1: cargar/escribir notas, escribir letra por nota, elegir voz, botón Render, reproducir y volcar el wav a la pista.
- Comunicación: cliente HTTP a la API del PC.

> Alternativa de arranque rápido: una **app standalone** (no VST) que lea un MIDI + letra y mande al PC. Permite validar el motor antes de pelearse con JUCE. Salto a VST3/AU después.

---

## 4. Contrato de API (PC ↔ Mac)

### `GET /v1/voices`
Lista las voces instaladas.
```json
{ "voices": [ { "id": "es_female_01", "name": "María", "language": "es", "type": "diffsinger" } ] }
```

### `POST /v1/render`
Recibe la frase y devuelve el audio.
```json
// Request
{
  "voice": "es_female_01",
  "sample_rate": 44100,
  "tempo": 120,
  "notes": [
    { "start": 0.0, "duration": 0.5, "midi": 60, "lyric": "ho" },
    { "start": 0.5, "duration": 0.5, "midi": 62, "lyric": "la" }
  ],
  "expression": { "vibrato": true, "pitch_bend": [] }   // v2
}
// Response
{ "audio_format": "wav", "sample_rate": 44100, "audio_base64": "..." }
// o binario: Content-Type: audio/wav
```
- `start`/`duration` en segundos; `midi` nota; `lyric` sílaba.
- Render síncrono para frases cortas; para frases largas, `POST /v1/render` devuelve `job_id` y se consulta `GET /v1/render/{job_id}`.

---

## 5. Modelo de datos (plugin)

```
Project
 └─ Track (una voz)
     └─ Phrase
         └─ Note { start, duration, midi, lyric, phonemes?, pitchBend?, vibrato? }
```
- La letra se asigna por nota (una sílaba por nota, con reglas para sostenidos y melismas).
- El phonemizer del PC resuelve los fonemas; el plugin puede mostrarlos para editar.

---

## 6. Fases

### Fase 0 — Motor (fundamento, en Rust)

> Estado 18-12-2026: **hecho y funcionando en el Mac (CPU)**: canta en inglés con CHiAKi por `/v1/render`. Falta probarlo en el PC con `cuda`.
- Proyecto Rust (`cargo`) con `axum` + `ort`, compilado contra ONNX Runtime con CUDA.
- Cargar una voicebank DiffSinger y sus **8** modelos ONNX: codificador + predictor de duración, de pitch y de variance, acústico y vocoder (ver `voicebanks/CHIAKI.md`).
- Portar el **phonemizer de español** y la preparación de features desde OpenUtau.
- API mínima `POST /v1/render` que reciba notas+letra y devuelva wav.
- Prueba: `curl` con una frase simple → wav correcto.

> Orden interno sugerido de la Fase 0: (a) `axum` responde y carga un ONNX con `ort`; (b) cadena de inferencia con features de prueba hechas a mano; (c) phonemizer de español; (d) unir todo en `/v1/render`.

### Fase 1 — Cliente mínimo en el Mac

> Estado 18-12-2026: **hecho**: CLI `client/` (notación de texto → motor → wav).
- Script/app que lea un MIDI + letra, llame a la API y reproduzca el resultado.
- Valida la cadena completa Mac→PC→audio sin tocar aún JUCE.

### Fase 2 — VST v1
- Plugin JUCE (VST3/AU): editor notas+letra, selección de voz, Render, volcar wav.
- Sin edición de expresión todavía.

### Fase 3 — Expresión (lo que hace que suene "pro")
- Edición de pitch bend y vibrato (modelos pitch/variance de DiffSinger).
- Fraseo, legato, melismas.

### Fase 4 — Extras tipo ACE Studio
- Conversión de timbre con RVC.
- Modo coro (apilar líneas por acorde).
- Audio-a-MIDI+letra para resintetizar voces grabadas.

---

## 7. Stack y hardware

| Pieza | Elección | Dónde |
|---|---|---|
| Motor SVS | DiffSinger (vía código OpenUtau) | PC 4070 |
| Vocoder | nsf_hifigan | PC |
| Conversión voz | RVC / so-vits-svc (opcional) | PC |
| API | **Rust** + `axum`, inferencia con `ort` 2.0.0-rc.15: CPU, CoreML (Mac) o CUDA (PC) | PC o Mac |
| Phonemizer + features | Portados a Rust desde OpenUtau (C#) | PC |
| Plugin | JUCE (C++), VST3 + AU | Mac |
| Voz propia (opc.) | NNSVS (entrenar con grabaciones) | PC |

- El 4070 (12 GB) sobra para DiffSinger; es ligero.
- Referencia de código legal: repositorio de OpenUtau (lectura del renderer y el phonemizer).

---

## 8. Decisiones pendientes (confirmar)

1. **Expresión en v1 o v2.** Decidido: v1 = notas+letra→voz; expresión (pitch bend/vibrato) en Fase 3.
2. **Idioma(s) de las voces.** Cambiado (18-12-2026): **inglés primero** con el voicebank CHiAKi y CMUdict; español después, mapeando el phonemizer a los símbolos `es/*` del banco.
3. **Standalone primero** (Fase 1) o ir directo a VST. Decidido: standalone primero para validar el motor.
4. **Formato de salida de la API:** base64 en JSON vs binario `audio/wav`. Decidido: binario para frases largas.
5. **Lenguaje del motor.** Decidido: **Rust** de principio a fin (`axum` + `ort`), portando el phonemizer desde OpenUtau.

---

## 9. Nota legal

- Todo el software del proyecto se construye con componentes open source (OpenUtau, DiffSinger, RVC, JUCE).
- ACE Studio se usa solo como referencia de producto a partir de su documentación pública; no se descompila ni se copia su binario ni sus voces.
- Las voces entrenadas a partir de grabaciones de una persona requieren su consentimiento.
