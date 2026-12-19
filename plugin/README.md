# VocalSynth — plugin y app standalone

Editor vocal: carga un MIDI, la IA escribe la letra (tonalidad, acordes y sílabas por nota), editas
palabra a palabra sobre el piano roll y el motor la canta. Formatos: **app standalone**, **VST3** y **CLAP**.

![interfaz](../renders/plugin_ui.jpg)

## Compilar

```sh
cd plugin
cargo xtask bundle vocalsynth-plugin --release   # target/bundled/vocalsynth-plugin.{vst3,clap}
cargo build --release --bin vocalsynth && scripts/make_app.sh   # target/bundled/VocalSynth.app
```

Para usar el VST3 en Ableton: copia `vocalsynth-plugin.vst3` a `~/Library/Audio/Plug-Ins/VST3/`.

## Uso

1. Arranca el motor (ver `engine/README.md`), mejor solo en local: `VOCALSYNTH_ADDR=127.0.0.1:8080`.
2. Abre VocalSynth.app. Se conecta solo a `http://127.0.0.1:8080` (cámbialo en **Motor**, panel izquierdo).
3. **Melodía (MIDI)**: ruta del `.mid` y Cargar (o arrástralo a la ventana). Elige la parte de la voz
   y la de acordes.
4. **Letra con IA**: estilo y tema → Generar letra. Sale la tonalidad y los acordes arriba.
5. **Editar**: doble clic en una nota (o Enter con la nota elegida) cambia su palabra; Tab pasa a la
   siguiente; `+` alarga la palabra anterior. "Texto completo" permite pegar la letra entera.
   Sin letra, cada nota canta "la".
6. **Renderizar voz** y **Espacio** para escuchar. Clic en la regla = reproducir desde ahí.
   **Exportar WAV** lo guarda junto al MIDI (`<tema>_vocal.wav`).

Rueda/trackpad: desplaza; Cmd+rueda o pellizco: zoom.

En un DAW la voz sigue el transporte del host: el compás 1 es el tiempo 0 del MIDI.

## Clave del motor

Si el motor usa `VOCALSYNTH_API_KEY`, el plugin la lee del entorno o de `~/.config/vocalsynth/api.key`
(permisos 600). Nunca se guarda en el proyecto del DAW. La clave de DeepInfra solo la tiene el motor.

## Estructura

- `src/lib.rs`: el plugin (parámetros, `process`, exportación VST3/CLAP).
- `src/playback.rs`: reproducción sin bloqueos en el hilo de audio (pista con `try_lock`, cambio por generación).
- `src/editor.rs`: interfaz y llamadas al motor en hilos aparte.
- `src/roll.rs`: piano roll (teclado, regla, acordes, notas con sílaba, onda).
- `src/theme.rs`: tema visual.
- `src/state.rs`: lo que se guarda con el proyecto (MIDI, elecciones, letra).
- `../shared`: código común con el cliente de terminal (MIDI, contrato de la API, HTTP).

## Pendiente

- Expresión por nota: intensidad, aire (breathiness), tensión, vibrato y voz rasgada. Los dos
  voicebanks aceptan breathiness y tensión; Nishiren también voicing.
- Captura del MIDI de la pista en Ableton (hoy se carga un `.mid`).
