# VocalSynth · Entrenar voces RVC en el PC

Este paquete entrena **dos voces RVC v2** (una de mujer y una de hombre) a partir de
**VocalSet 1.2** (cantantes profesionales grabados en seco, licencia CC BY 4.0) usando
**Applio** en la RTX 4070. El resultado son dos `.onnx` que VocalSynth en el Mac usa
como timbre detrás de DiffSinger.

## Qué hacer

1. Descarga esta carpeta de Drive al PC, por ejemplo en `C:\VocalSynth-RVC-PC`.
   Usa una ruta **sin espacios ni acentos**.
2. Abre Claude Code en esa carpeta y pega el contenido de `PROMPT.txt`.
3. Claude lo hace todo:
   - descarga VocalSet (6 GB), Applio y sus modelos base;
   - prepara los clips;
   - entrena las dos voces y las exporta a ONNX.
   Calcula unas **6–8 horas** en total; se puede dejar sola.
4. Al terminar, trae al Mac los dos ficheros de `salida\`:
   - `vocalset_f.onnx` y `vocalset_m.onnx` → `~/Projects/vocal-synth/voicebanks/_rvc/models/`
   - y `ATRIBUCION.txt`.
   Después reinicia el motor.

Espacio libre necesario: unos **25 GB**: dataset, entorno de PyTorch y checkpoints.

Si prefieres hacerlo sin Claude: `tools\entrenar_manual.bat`, con el dataset ya preparado.
Es el paso 4 de CLAUDE.md.
