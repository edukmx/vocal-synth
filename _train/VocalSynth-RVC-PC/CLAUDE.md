# Task: Train Two RVC v2 Voices with VocalSet for VocalSynth

You are Claude Code running on the user's Windows PC, which has an NVIDIA RTX 4070 (12 GB).
This folder is your working directory; we refer to it as `%ROOT%`.
Complete everything end to end without interrupting the user unless something genuinely blocks
you.

## Goal

Train two 40 kHz RVC v2 models with pitch (f0) using **Applio**:

- `vocalset_f`: the best female singer in VocalSet.
- `vocalset_m`: the best male singer in VocalSet.

Export each one to ONNX in `%ROOT%\output\` and write `output\ATTRIBUTION.txt`.

## Rules

- Use **only** VocalSet 1.2 (CC BY 4.0). Do not download or use other voices, models of real
  people, or datasets under another license.
- The only authorized downloads are those in the table below. If anything else is needed, ask
  the user first.
- Do not upload anything anywhere, except the final results to Google Drive and only if the user
  asks.
- Do not modify anything outside `%ROOT%`, except what Applio's own installer installs:
  Miniconda in `%UserProfile%\Miniconda3`.
- Always work in a path without spaces. If `%ROOT%` contains spaces or accents, ask the user to
  move the folder, for example to `C:\VocalSynth-RVC-PC`.

## Authorized Downloads

| Item | Source | Size | License | Destination |
|---|---|---|---|---|
| VocalSet 1.2 | https://zenodo.org/records/1442513/files/VocalSet1-2.zip?download=1 | 5.99 GB · md5 `c5e5efab412637fc94972b93c343a2f0` | CC BY 4.0 | `%ROOT%\data\VocalSet1-2.zip` |
| Applio, commit `f6d1a022940899db60174b05acac7970300cfdee` | https://github.com/IAHispano/Applio/archive/f6d1a022940899db60174b05acac7970300cfdee.zip | ~50 MB | MIT | `%ROOT%\Applio\` |
| Applio environment: Miniconda, Python 3.12, PyTorch CUDA… | downloaded by Applio's `run-install.bat` | ~5 GB | various, open source | `%ROOT%\Applio\env\` |
| Base models: ContentVec, RMVPE, HiFi-GAN pretraineds | downloaded by `core.py prerequisites` from HF `IAHispano/Applio` | ~1 GB | MIT | `%ROOT%\Applio\rvc\models\` |

## Steps

### 0. Checks

- Check the GPU with `nvidia-smi`: the RTX 4070 and driver should appear.
- Check free disk space: around 25 GB is needed on the `%ROOT%` drive.
- Create folders `data\`, `dataset\`, and `output\`.

### 1. VocalSet

Start the download **in the background**, as it takes a while, and proceed to step 2 meanwhile:

```powershell
curl.exe -L -o data\VocalSet1-2.zip "https://zenodo.org/records/1442513/files/VocalSet1-2.zip?download=1"
```

Once finished:

- Verify the MD5 with `(Get-FileHash data\VocalSet1-2.zip -Algorithm MD5).Hash`.
  It must be `C5E5EFAB412637FC94972B93C343A2F0`.
- Extract with `tar -xf data\VocalSet1-2.zip -C data`. `tar` ships with Windows 10/11 and is
  much faster than `Expand-Archive`.
- Once everything is prepared, delete the zip to save disk space.

### 2. Applio

1. Download the pinned commit zip and extract it as `%ROOT%\Applio`, so that
   `%ROOT%\Applio\core.py` exists.
2. Install the environment. The installer ends with `pause`, so pipe a keystroke:
   ```powershell
   cd Applio; cmd /c "echo.| run-install.bat"
   ```
   Verify that `Applio\env\python.exe` exists.
3. Verify PyTorch sees the GPU:
   ```powershell
   env\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   If it prints `False`, fix it before continuing (for example, reinstall the CUDA wheel of torch
   specified by Applio).
4. Download the base models:
   ```powershell
   env\python.exe core.py prerequisites --pretraineds-hifigan --models --exe
   ```

### 3. Prepare the Clips

Use Applio's Python. The script only uses the standard library (and optionally numpy/soundfile).

```powershell
Applio\env\python.exe -I tools\prep_vocalset.py data dataset
```

- The script scores each singer by usable minutes, noise floor, and clipping.
- Picks the best female (`f*`) and best male (`m*`) singer.
- Copies their clips to `dataset\vocalset_f` and `dataset\vocalset_m`.
- Writes the selection to `dataset\selection.json`.
- Discards techniques unsuitable for a singing voice: fry, lip trill, inhaled, trill, and spoken.

Review the output. Each voice should have **at least ~15 minutes** of audio. If one falls short,
pick the next best singer from the same group (shown in the table printed by the script) and
explain the change.

### 4. Train and Export Each Voice

Run this for `vocalset_f` and then for `vocalset_m`. Execute commands from `%ROOT%\Applio`:

```powershell
env\python.exe core.py preprocess --model-name vocalset_f --dataset-path "%ROOT%\dataset\vocalset_f" --sample-rate 40000 --cut-preprocess Automatic --normalization-mode post
env\python.exe core.py extract --model-name vocalset_f --f0-method rmvpe --gpu 0 --sample-rate 40000 --embedder-model contentvec
env\python.exe core.py train --model-name vocalset_f --save-every-epoch 25 --save-only-latest --total-epoch 250 --sample-rate 40000 --batch-size 8 --gpu 0 --index-algorithm Auto
```

**Training**

- Run it in the background and monitor the log in `Applio\logs\vocalset_f\`.
- Each epoch should take under a minute with ~30 min of audio.
- If you hit out-of-memory (OOM), lower `--batch-size` to 6 or 4.
- If interrupted, re-run the same command: it resumes from the last checkpoint.

**Weights and Export**

1. The final weights are the newest file
   `Applio\logs\vocalset_f\vocalset_f_<epoch>e_<step>s.pth`.
2. Export them:
   ```powershell
   env\python.exe core.py model-onnx-export --pth-path "<that .pth>" --output-path "%ROOT%\output\vocalset_f.onnx" --device cpu
   ```
3. Also copy the `.pth` to `output\vocalset_f.pth` as a backup.

### 5. Verify the ONNX Models

The inputs of each `.onnx` must be `phone`, `phone_lengths`, `sid`, `rate`, `pitch`, and `nsff0`;
the output must be `audio`. `phone` must have shape `[B, T, 768]`. Verify with:

```powershell
Applio\env\python.exe -c "import onnx,sys; m=onnx.load(sys.argv[1]); print([ (i.name,[d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]); print([o.name for o in m.graph.output])" output\vocalset_f.onnx
```

Also run a real conversion test with a clip from the dataset:

```powershell
env\python.exe core.py infer --input-path "<a wav from dataset\vocalset_f>" --output-path "%ROOT%\output\test_f.wav" --pth-path "<the .pth>" --index-path "<the .index from logs\vocalset_f>"
```

If `infer` requires additional flags, check `env\python.exe core.py infer --help`.
Verify that the resulting wav sounds like a voice and not noise.

### 6. Delivery

1. Write `output\ATTRIBUTION.txt` with the following, replacing `<…>` with the singers from
   `dataset\selection.json`:
   ```
   RVC voices trained on VocalSet 1.2 (CC BY 4.0):
   Wilkins, J., Seetharaman, P., Wahl, A., Pardo, B. (2018). VocalSet: A Singing Voice Dataset. ISMIR.
   https://doi.org/10.5281/zenodo.1442513
   vocalset_f = singer <…> · vocalset_m = singer <…>
   Trained with Applio (MIT), commit f6d1a022940899db60174b05acac7970300cfdee.
   ```
2. Copy `dataset\selection.json` to `output\`.
3. Report to the user:
   - which singers were chosen and how many minutes each had;
   - how many epochs were trained and the final loss, if visible in the log;
   - the size of each `.onnx`;
   - that they should copy `output\vocalset_f.onnx`, `output\vocalset_m.onnx`, and
     `ATTRIBUTION.txt` to their Mac at `~/Projects/vocal-synth/voicebanks/_rvc/models/`, and
     restart the engine.
4. If the user asks and you have Google Drive access, upload the `output\` folder (omitting
   `.pth` files if they are too large).

## Context (if needed)

- **The VocalSynth engine** is written in Rust using ONNX Runtime. It feeds DiffSinger audio
  through ContentVec (`vec-768-layer-12`), repeats features ×2 (100 Hz), and invokes the RVC
  generator.
  - It supports three input naming conventions: WebUI (`pitchf`, `ds`, `rnd`), legacy Applio
    (`nsff0`, `sid`, `noise`), and current Applio (`nsff0`, `sid`, `rate`).
  - It infers the output sample rate from the hop size, so 40 kHz works out of the box.
- **Why 40 kHz:** VocalSet is recorded at 44.1 kHz. Upsampling to 48 kHz adds no real frequency
  content.
