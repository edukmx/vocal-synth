"""Prepara los datasets RVC a partir de VocalSet 1.2 (CC BY 4.0).

Uso: python3 -I prep_vocalset.py <carpeta_vocalset_extraida> <salida_pc_dataset>

- Recorre FULL/<cantante>/<contexto>/<técnica>/*.wav
- Se queda con técnicas útiles para una voz de canción (straight, vibrato, breathy,
  belt, forte, pp, messa, slow/fast...) y descarta fry, lip trill, inhalado, trillo.
- Puntúa cada cantante: minutos útiles, ruido de fondo (percentil 10 de RMS por ventana)
  y recortes (muestras a fondo de escala). Elige la mejor mujer (f*) y el mejor hombre (m*).
- Copia sus clips a <salida>/vocalset_f y <salida>/vocalset_m (mono, tal cual).
"""
import os, sys, wave, struct, math, shutil, json

EXCLUDE = ("fry", "lip_trill", "liptrill", "inhaled", "trill", "trillo", "spoken")

try:  # en el entorno de Applio hay numpy + soundfile: rápido y lee 16/24/32 bits
    import numpy as np
    import soundfile as sf
except ImportError:
    np = sf = None


def read_wav(p):
    """Devuelve (muestras mono en [-1, 1], sr) o (None, sr) si no se puede leer."""
    if sf is not None:
        try:
            x, sr = sf.read(p, dtype="float32", always_2d=True)
            return x.mean(axis=1), sr
        except Exception:
            return None, 0
    with wave.open(p) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        return None, sr
    x = struct.unpack("<%dh" % (len(raw) // 2), raw)[::ch]
    return [v / 32768 for v in x], sr


def stats(x, sr):
    """(ruido de fondo dB = percentil 10 de RMS en ventanas de 50 ms, pico de RMS dB, fracción recortada)."""
    win = max(1, sr // 20)
    if np is not None:
        n = len(x) // win
        if n < 2:
            return None
        frames = np.asarray(x[: n * win]).reshape(n, win)
        rms = np.sqrt((frames ** 2).mean(axis=1)) + 1e-9
        floor_db = 20 * np.log10(np.percentile(rms, 10))
        peak_db = 20 * np.log10(rms.max())
        clip = float((np.abs(x) >= 0.999).mean())
        return float(floor_db), float(peak_db), clip
    rms = []
    for i in range(0, len(x) - win, win):
        s = x[i:i + win:8]
        rms.append(math.sqrt(sum(v * v for v in s) / len(s)) + 1e-9)
    if len(rms) < 2:
        return None
    rms.sort()
    clip = sum(1 for v in x[::7] if abs(v) >= 0.999) / max(1, len(x[::7]))
    return 20 * math.log10(rms[len(rms) // 10]), 20 * math.log10(rms[-1]), clip


def main(src, out):
    full = None
    for root, dirs, _ in os.walk(src):
        if os.path.basename(root) == "FULL":
            full = root
            break
    if not full:
        sys.exit("no encuentro la carpeta FULL de VocalSet")
    report = {}
    for singer in sorted(os.listdir(full)):
        sdir = os.path.join(full, singer)
        if not os.path.isdir(sdir):
            continue
        files, secs, floors, snrs, clips = [], 0.0, [], [], []
        for root, _, fs in os.walk(sdir):
            rel = os.path.relpath(root, sdir).lower()
            if any(e in rel for e in EXCLUDE):
                continue
            for f in fs:
                if not f.lower().endswith(".wav") or any(e in f.lower() for e in EXCLUDE):
                    continue
                p = os.path.join(root, f)
                x, sr = read_wav(p)
                if x is None or len(x) == 0:
                    continue
                st = stats(x, sr)
                if not st:
                    continue
                floor_db, peak_db, clip = st
                files.append(p)
                secs += len(x) / sr
                floors.append(floor_db); snrs.append(peak_db - floor_db); clips.append(clip)
        if not files:
            continue
        floors.sort(); snrs.sort()
        med = lambda v: v[len(v) // 2]
        score = min(secs / 60, 30) + 0.5 * med(snrs) - 400 * (sum(clips) / len(clips))
        report[singer] = dict(files=files, minutes=round(secs / 60, 1), floor_db=round(med(floors), 1),
                              snr_db=round(med(snrs), 1), clip_pct=round(100 * sum(clips) / len(clips), 3),
                              score=round(score, 2))
        print(f"{singer:5} {report[singer]['minutes']:5.1f} min  ruido {report[singer]['floor_db']:6.1f} dB  "
              f"SNR {report[singer]['snr_db']:5.1f} dB  recortes {report[singer]['clip_pct']:.3f}%  puntuación {score:.1f}")
    picks = {}
    for g, prefix in (("vocalset_f", "f"), ("vocalset_m", "m")):
        cands = [s for s in report if s.lower().startswith(prefix)]
        if not cands:
            sys.exit(f"no hay cantantes {prefix}*")
        best = max(cands, key=lambda s: report[s]["score"])
        picks[g] = best
        dst = os.path.join(out, g)
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for i, p in enumerate(report[best]["files"]):
            shutil.copy2(p, os.path.join(dst, f"{best}_{i:04d}_" + os.path.basename(p)))
        print(f"-> {g}: {best} ({report[best]['minutes']} min, {len(report[best]['files'])} clips)")
    with open(os.path.join(out, "seleccion.json"), "w") as fh:
        json.dump({g: {"cantante": s, **{k: v for k, v in report[s].items() if k != "files"}} for g, s in picks.items()},
                  fh, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
