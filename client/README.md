# VocalSynth — cliente mínimo (Fase 1)

CLI para el Mac: lee una melodía en texto, la manda al motor (`/v1/render`) y guarda o reproduce el wav.

```bash
cd client
cargo build --release
VOCALSYNTH_API_KEY=tu_clave ./target/release/vocalsynth-client examples/hola.txt \
  --url http://IP_DEL_PC:8080 --tempo 100 --play
```

Opciones: `--url` (o `VOCALSYNTH_URL`), `--voice ID`, `--tempo BPM` (120 por defecto), `-o salida.wav`, `--play` (usa `afplay`).

## Notación

Una nota por línea: `<sílaba> <nota> <pulsos>`. `#` empieza un comentario. `R` es un silencio.

```
o   C4  1
la  E4  1
-   R   0.5
que G4  1
tal E4  2
```

Notas como `C4`, `F#3`, `Bb4` o un número MIDI (`60`). El cliente calcula los tiempos en segundos a partir del tempo.

## Voz real en inglés

Con el motor arrancado con CHiAKi (ver `../engine/README.md`), usa `--voice chiaki` y
escribe una palabra inglesa por nota. `+` continúa la palabra anterior (siguiente sílaba o
melisma). Ejemplo en `examples/hello.txt`:

```bash
./target/release/vocalsynth-client examples/hello.txt --voice chiaki --tempo 110 --play
```

## Desde un MIDI

`--midi` lee un `.mid` (respeta los cambios de tempo). Cada pista+canal con notas es una
"parte": la melodía es la parte monofónica con más notas y los acordes la más polifónica de las
demás; se eligen a mano con `--melody N` y `--chords N` (el cliente lista las partes). Si la
melodía se pisa (legato), cada nota se corta donde empieza la siguiente, y los huecos de menos de una semicorchea
se cierran (un clip grabado o humanizado casi nunca deja las notas pegadas y cada hueco partiría
la frase); `--keep-gaps` los deja como están. Con `--midi`, `--voice` es obligatorio.

La letra la escribe el LLM del motor (`--style`, opcional `--theme`) o la das tú (`--lyrics`, un
token por nota). Siempre guarda la letra como canción de texto junto al wav (`salida.txt`) para
editarla y volver a renderizar.

```bash
# LLM escribe la letra y canta CHiAKi
./target/release/vocalsynth-client --midi ../examples/demo_melodic_techno.mid --voice chiaki \
    --style "melodic techno" --theme "night drive" -o ../renders/midi/demo.wav --play

# Solo la letra, sin renderizar
./target/release/vocalsynth-client --midi tema.mid --voice chiaki --style house --lyrics-only

# Letra tuya (18 notas en el demo)
./target/release/vocalsynth-client --midi ../examples/demo_melodic_techno.mid --voice chiaki \
    --lyrics "lost in the night + we fall away + hold on to me now never + let go"
```

Tests: `cargo test`.
