#!/usr/bin/env python3
"""Vocal de melodic techno: Fa menor, 122 BPM, 34 compases, ~67 s (Fm - Db - Ab - Eb, 2 compases cada uno; estrofa, estribillo y final).

Uso: python3 -I melodic_techno_vocal.py SALIDA.wav [voz] [gender] [tension] [breath]
Escribe también SALIDA.mid con la melodía (para arrastrarla al DAW).
"""
import json
import struct
import sys
import urllib.request

BPM = 122.0
B = 60.0 / BPM

# (pulso, duración en pulsos, nota MIDI, sílaba). "+" alarga la palabra (siguiente sílaba o melisma).
F3, G3, Ab3, Bb3, C4, Db4, Eb4, F4, G4, Ab4 = 53, 55, 56, 58, 60, 61, 63, 65, 67, 68
MELODY = [
    # Fm — "I still hear your name"
    (0, .5, C4, "I"), (.5, .5, Eb4, "still"), (1, 1, C4, "hear"), (2, .5, Bb3, "your"), (2.5, 1.5, Ab3, "name"), (4, 2, G3, "+"),
    # Db — "in the cold machine"
    (8, .5, Ab3, "in"), (8.5, .5, Bb3, "the"), (9, 1.5, Db4, "cold"), (10.5, .5, C4, "machine"), (11, 3, Bb3, "+"),
    # Ab — "all the lights go down"
    (16, .5, C4, "all"), (16.5, .5, Eb4, "the"), (17, 1, F4, "lights"), (18, 1, Eb4, "go"), (19, 3, C4, "down"),
    # Eb — "nothing in between"
    (24, .5, Bb3, "nothing"), (24.5, .5, C4, "+"), (25, 1, Bb3, "in"), (26, .5, Ab3, "between"), (26.5, 3.5, G3, "+"),
    # Fm — "hold me in the dark"
    (32, 1.5, F4, "hold"), (33.5, .5, Eb4, "+"), (34, .5, C4, "me"), (34.5, .5, Bb3, "in"), (35, .5, Ab3, "the"), (35.5, 2.5, C4, "dark"),
    # Db — "till the echoes fade"
    (40, .5, Db4, "till"), (40.5, .5, C4, "the"), (41, 1, Bb3, "echoes"), (42, .5, Ab3, "+"), (42.5, 3.5, F3, "fade"),
    # Ab — "we were never lost" (clímax)
    (48, .5, C4, "we"), (48.5, .5, Eb4, "were"), (49, 1, Ab4, "never"), (50, 1, G4, "+"), (51, 3, F4, "lost"),
    # Eb — "only far away"
    (56, 1, Eb4, "only"), (57, 1, C4, "+"), (58, .5, Bb3, "far"), (58.5, .5, Ab3, "away"), (59, 2, G3, "+"), (61, 2.5, F3, "+"),
    # --- Estribillo (compases 17-32) ---
    # Fm — "say my name again"
    (64, .5, C4, "say"), (64.5, .5, Eb4, "my"), (65, 1, F4, "name"), (66, 1, Eb4, "again"), (67, 3, C4, "+"),
    # Db — "through the static"
    (72, .5, Db4, "through"), (72.5, .5, C4, "the"), (73, 1.5, Db4, "static"), (74.5, 3.5, Bb3, "+"),
    # Ab — "I am only light"
    (80, .5, C4, "I"), (80.5, .5, Eb4, "am"), (81, 1, F4, "only"), (82, 1, Eb4, "+"), (83, 3, C4, "light"),
    # Eb — "falling through the night"
    (88, 1, Bb3, "falling"), (89, .5, C4, "+"), (89.5, .5, Bb3, "through"), (90, .5, Ab3, "the"), (90.5, 3.5, G3, "night"),
    # Fm — "don't let me go"
    (96, 1.5, F4, "don't"), (97.5, .5, Eb4, "let"), (98, 1, C4, "me"), (99, 3, Ab3, "go"),
    # Db — "don't let me fade"
    (104, 1.5, Db4, "don't"), (105.5, .5, C4, "let"), (106, 1, Bb3, "me"), (107, 3, F3, "fade"),
    # Ab — "we were never lost" (clímax)
    (112, .5, C4, "we"), (112.5, .5, Eb4, "were"), (113, 1, Ab4, "never"), (114, 1, G4, "+"), (115, 3, F4, "lost"),
    # Eb — "only far away"
    (120, 1, Eb4, "only"), (121, 1, C4, "+"), (122, .5, Bb3, "far"), (122.5, .5, Ab3, "away"), (123, 2, G3, "+"), (125, 2.5, F3, "+"),
    # --- Final (compases 33-34, Fm) — "far away"
    (128, 1, C4, "far"), (129, 1, Ab3, "away"), (130, 1, G3, "+"), (131, 5, F3, "+"),
]


def note_expr(i):
    beat, length, midi, _ = MELODY[i]
    nxt = MELODY[i + 1][0] if i + 1 < len(MELODY) else 1e9
    phrase_end = nxt - (beat + length) > 0.5
    e = {}
    if length >= 2:
        e["vibrato"] = 0.35 if not phrase_end else 0.5
    if phrase_end:
        # cola de frase: se rompe, más aire y menos cuerpo
        e["breathiness"] = 8.0
        e["attenuation"] = -3.0
        e["tension"] = -1.5
    if midi >= F4:
        # notas altas: empuje y raspado
        e["energy"] = 3.0
        e["tension"] = e.get("tension", 0) + 3.0
    return e


def write_midi(path):
    tpq = 480
    ev = []
    for beat, length, midi, _ in MELODY:
        ev.append((round(beat * tpq), 0x90, midi, 90))
        ev.append((round((beat + length) * tpq), 0x80, midi, 0))
    ev.sort(key=lambda x: (x[0], x[1] == 0x90))
    track, last = bytearray(), 0
    tempo = round(60_000_000 / BPM)

    def vlq(n):
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.insert(0, (n & 0x7F) | 0x80)
            n >>= 7
        return bytes(out)

    track += b"\x00\xff\x51\x03" + tempo.to_bytes(3, "big")
    for t, st, m, v in ev:
        track += vlq(t - last) + bytes([st, m, v])
        last = t
    track += b"\x00\xff\x2f\x00"
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq))
        f.write(b"MTrk" + struct.pack(">I", len(track)) + track)


def main():
    out = sys.argv[1]
    voice = sys.argv[2] if len(sys.argv) > 2 else "chiaki"
    gender = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    tension = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    breath = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    notes = []
    for i, (beat, length, midi, lyric) in enumerate(MELODY):
        # 0,5 ms de margen al final: en f32 dos notas que se tocan pueden solaparse por redondeo
        n = {"start": round(beat * B, 4), "duration": round(length * B - 0.0005, 4), "midi": midi, "lyric": lyric}
        e = note_expr(i)
        if e:
            n["expr"] = e
        notes.append(n)
    req = {
        "voice": voice,
        "sample_rate": 48000,
        "tempo": BPM,
        "notes": notes,
        "expression": {"gender": gender, "tension": tension, "breathiness": breath, "expr": 1.1},
    }
    r = urllib.request.Request(
        "http://127.0.0.1:8080/v1/render", json.dumps(req).encode(), {"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(r, timeout=300) as resp:
            data = resp.read()
            start = resp.headers.get("x-audio-start-seconds")
    except urllib.error.HTTPError as e:
        sys.exit(f"error {e.code}: {e.read().decode()[:500]}")
    with open(out, "wb") as f:
        f.write(data)
    write_midi(out.rsplit(".", 1)[0] + ".mid")
    print(f"{out}: {len(data) // 1024} KB, empieza en {start} s")


if __name__ == "__main__":
    main()
