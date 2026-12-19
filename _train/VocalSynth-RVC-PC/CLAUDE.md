# Tarea: entrenar dos voces RVC v2 con VocalSet para VocalSynth

Eres Claude Code en el PC Windows del usuario, que tiene una NVIDIA RTX 4070 (12 GB).
Esta carpeta es tu directorio de trabajo; la llamamos `%ROOT%`.
Hazlo todo tú, de principio a fin y sin interrumpir al usuario, salvo que algo te bloquee
de verdad. Escríbele siempre en **español**.

## Objetivo

Entrenar con **Applio** dos modelos RVC v2 a 40 kHz con pitch (f0):

- `vocalset_f`: la mejor cantante de VocalSet.
- `vocalset_m`: el mejor cantante de VocalSet.

Exporta cada uno a ONNX en `%ROOT%\salida\` y escribe `salida\ATRIBUCION.txt`.

## Reglas

- Usa **solo** VocalSet 1.2 (CC BY 4.0). No descargues ni uses otras voces, ni modelos de
  personas reales, ni datasets con otra licencia.
- Las únicas descargas autorizadas son las de la tabla siguiente. Si hiciera falta otra
  cosa, pregunta antes al usuario.
- No subas nada a ningún sitio, salvo los resultados finales a Google Drive y solo si el
  usuario te lo pide.
- No toques nada fuera de `%ROOT%`, salvo lo que instala el propio instalador de Applio:
  Miniconda en `%UserProfile%\Miniconda3`.
- Trabaja siempre en una ruta sin espacios. Si `%ROOT%` tiene espacios o acentos, pide al
  usuario que mueva la carpeta, por ejemplo a `C:\VocalSynth-RVC-PC`.

## Descargas autorizadas

| Qué | De dónde | Tamaño | Licencia | Dónde va |
|---|---|---|---|---|
| VocalSet 1.2 | https://zenodo.org/records/1442513/files/VocalSet1-2.zip?download=1 | 5,99 GB · md5 `c5e5efab412637fc94972b93c343a2f0` | CC BY 4.0 | `%ROOT%\datos\VocalSet1-2.zip` |
| Applio, commit `f6d1a022940899db60174b05acac7970300cfdee` | https://github.com/IAHispano/Applio/archive/f6d1a022940899db60174b05acac7970300cfdee.zip | ~50 MB | MIT | `%ROOT%\Applio\` |
| Entorno de Applio: Miniconda, Python 3.12, PyTorch CUDA… | lo descarga `run-install.bat` de Applio | ~5 GB | varias, open source | `%ROOT%\Applio\env\` |
| Modelos base: ContentVec, RMVPE, preentrenados HiFi-GAN | los descarga `core.py prerequisites` desde HF `IAHispano/Applio` | ~1 GB | MIT | `%ROOT%\Applio\rvc\models\` |

## Pasos

### 0. Comprobaciones

- Comprueba la GPU con `nvidia-smi`: tiene que salir la RTX 4070 y el driver.
- Comprueba el espacio libre: hacen falta unos 25 GB en la unidad de `%ROOT%`.
- Crea las carpetas `datos\`, `dataset\` y `salida\`.

### 1. VocalSet

Lanza la descarga **en segundo plano**, porque es larga, y mientras tanto haz el paso 2:

```powershell
curl.exe -L -o datos\VocalSet1-2.zip "https://zenodo.org/records/1442513/files/VocalSet1-2.zip?download=1"
```

Al terminar:

- Comprueba el MD5 con `(Get-FileHash datos\VocalSet1-2.zip -Algorithm MD5).Hash`.
  Debe ser `C5E5EFAB412637FC94972B93C343A2F0`.
- Descomprime con `tar -xf datos\VocalSet1-2.zip -C datos`. `tar` viene con Windows 10/11 y
  es mucho más rápido que `Expand-Archive`.
- Cuando todo esté preparado, borra el zip para ahorrar espacio.

### 2. Applio

1. Descarga el zip del commit fijado y descomprímelo como `%ROOT%\Applio`, de forma que
   exista `%ROOT%\Applio\core.py`.
2. Instala el entorno. El instalador termina con `pause`, así que pásale una tecla:
   ```powershell
   cd Applio; cmd /c "echo.| run-install.bat"
   ```
   Comprueba que existe `Applio\env\python.exe`.
3. Comprueba que PyTorch ve la GPU:
   ```powershell
   env\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   Si da `False`, arréglalo antes de seguir, por ejemplo reinstalando la rueda CUDA de
   torch que indique Applio.
4. Descarga los modelos base:
   ```powershell
   env\python.exe core.py prerequisites --pretraineds-hifigan --models --exe
   ```

### 3. Preparar los clips

Usa el Python de Applio. El script solo usa la biblioteca estándar.

```powershell
Applio\env\python.exe -I tools\prep_vocalset.py datos dataset
```

- El script puntúa a cada cantante por minutos útiles, ruido de fondo y recortes.
- Elige la mejor mujer (`f*`) y el mejor hombre (`m*`).
- Copia sus clips a `dataset\vocalset_f` y `dataset\vocalset_m`.
- Deja la elección en `dataset\seleccion.json`.
- Descarta las técnicas que no sirven para una voz de canción: fry, lip trill, inhalado,
  trillo y hablado.

Revisa la salida. Cada voz debería tener **al menos ~15 minutos** de audio. Si una se queda
corta, elige la siguiente mejor del mismo grupo (está en la tabla que imprime el script) y
explica el cambio.

### 4. Entrenar y exportar cada voz

Haz esto para `vocalset_f` y después para `vocalset_m`. Los comandos se ejecutan desde
`%ROOT%\Applio`:

```powershell
env\python.exe core.py preprocess --model-name vocalset_f --dataset-path "%ROOT%\dataset\vocalset_f" --sample-rate 40000 --cut-preprocess Automatic --normalization-mode post
env\python.exe core.py extract --model-name vocalset_f --f0-method rmvpe --gpu 0 --sample-rate 40000 --embedder-model contentvec
env\python.exe core.py train --model-name vocalset_f --save-every-epoch 25 --save-only-latest --total-epoch 250 --sample-rate 40000 --batch-size 8 --gpu 0 --index-algorithm Auto
```

**Entrenamiento**

- Lánzalo en segundo plano y vigila el log en `Applio\logs\vocalset_f\`.
- Cada época debería tardar menos de un minuto con unos 30 min de audio.
- Si da error de memoria (OOM), baja `--batch-size` a 6 o 4.
- Si se corta, vuelve a lanzar el mismo comando: continúa desde el último checkpoint.

**Pesos y exportación**

1. Los pesos finales son el fichero más reciente
   `Applio\logs\vocalset_f\vocalset_f_<época>e_<paso>s.pth`.
2. Expórtalos:
   ```powershell
   env\python.exe core.py model-onnx-export --pth-path "<ese .pth>" --output-path "%ROOT%\salida\vocalset_f.onnx" --device cpu
   ```
3. Copia también el `.pth` a `salida\vocalset_f.pth`, como respaldo.

### 5. Verificar los ONNX

Las entradas de cada `.onnx` deben ser `phone`, `phone_lengths`, `sid`, `rate`, `pitch` y
`nsff0`; la salida, `audio`. `phone` debe tener la forma `[B, T, 768]`. Compruébalo con:

```powershell
Applio\env\python.exe -c "import onnx,sys; m=onnx.load(sys.argv[1]); print([ (i.name,[d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]); print([o.name for o in m.graph.output])" salida\vocalset_f.onnx
```

Haz además una prueba de conversión real con un clip del dataset:

```powershell
env\python.exe core.py infer --input-path "<un wav de dataset\vocalset_f>" --output-path "%ROOT%\salida\prueba_f.wav" --pth-path "<el .pth>" --index-path "<el .index de logs\vocalset_f>"
```

Si `infer` pide más opciones obligatorias, consulta `env\python.exe core.py infer --help`.
Comprueba que el wav resultante suena a voz y no a ruido.

### 6. Entrega

1. Escribe `salida\ATRIBUCION.txt` con lo siguiente, sustituyendo `<…>` por los cantantes
   de `dataset\seleccion.json`:
   ```
   Voces RVC entrenadas con VocalSet 1.2 (CC BY 4.0):
   Wilkins, J., Seetharaman, P., Wahl, A., Pardo, B. (2018). VocalSet: A Singing Voice Dataset. ISMIR.
   https://doi.org/10.5281/zenodo.1442513
   vocalset_f = cantante <…> · vocalset_m = cantante <…>
   Entrenadas con Applio (MIT), commit f6d1a022940899db60174b05acac7970300cfdee.
   ```
2. Copia `dataset\seleccion.json` a `salida\`.
3. Dile al usuario:
   - qué cantantes se eligieron y cuántos minutos tenía cada uno;
   - cuántas épocas se entrenaron y la pérdida final, si la ves en el log;
   - el tamaño de cada `.onnx`;
   - que tiene que copiar `salida\vocalset_f.onnx`, `salida\vocalset_m.onnx` y
     `ATRIBUCION.txt` al Mac, en `~/Projects/vocal-synth/voicebanks/_rvc/models/`, y
     reiniciar el motor.
4. Si el usuario te lo pide y tienes acceso a Google Drive, sube la carpeta `salida\`, sin
   los `.pth` si pesan demasiado.

## Contexto, por si hace falta

- **El motor** de VocalSynth está en Rust y usa ONNX Runtime. Pasa la voz de DiffSinger
  por ContentVec (`vec-768-layer-12`), repite las features ×2 (100 Hz) y llama al
  generador RVC.
  - Acepta tres convenciones de nombres de entrada: WebUI (`pitchf`, `ds`, `rnd`), Applio
    antiguo (`nsff0`, `sid`, `noise`) y Applio actual (`nsff0`, `sid`, `rate`).
  - Deduce la frecuencia de muestreo de la salida a partir del hop, así que 40k va bien.
- **Por qué 40 kHz:** VocalSet está a 44,1 kHz. A 48k habría que subir la frecuencia de
  muestreo sin ganar contenido real.
