@echo off
rem ======================================================================
rem  VocalSynth - train two RVC v2 voices (VocalSet, CC BY 4.0) with Applio
rem  Run on the PC with an RTX 4070, as a regular user (not admin).
rem  Manual alternative to CLAUDE.md: requires ..\dataset\vocalset_f and vocalset_m already prepared (step 3).
rem ======================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0.."
set "ROOT=%cd%\"
set "APPLIO_COMMIT=f6d1a022940899db60174b05acac7970300cfdee"
set "SR=40000"
set "EPOCHS=250"
set "BATCH=8"

rem --- 1) Applio (MIT) at a pinned commit ---
if not exist "Applio\core.py" (
    echo Downloading Applio %APPLIO_COMMIT% ...
    powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/IAHispano/Applio/archive/%APPLIO_COMMIT%.zip' -OutFile applio.zip; Expand-Archive applio.zip -DestinationPath . -Force; Rename-Item 'Applio-%APPLIO_COMMIT%' 'Applio'; Remove-Item applio.zip"
    if not exist "Applio\core.py" ( echo ERROR: failed to download Applio & pause & exit /b 1 )
)
cd /d "%ROOT%Applio"

rem --- 2) Python + PyTorch CUDA environment (official Applio installer; prompts for a key at the end) ---
if not exist "env\python.exe" (
    call run-install.bat
    if not exist "env\python.exe" ( echo ERROR: Applio installation failed & pause & exit /b 1 )
)

rem --- 3) Base models: ContentVec, RMVPE, and HiFi-GAN pretraineds ---
env\python.exe core.py prerequisites --pretraineds-hifigan --models --exe || goto :fail

if not exist "%ROOT%output" mkdir "%ROOT%output"

rem --- 4) One pass per voice ---
for %%V in (vocalset_f vocalset_m) do (
    if exist "%ROOT%output\%%V.onnx" (
        echo %%V is already exported, skipping.
    ) else (
        echo.
        echo ===== %%V : preprocessing =====
        env\python.exe core.py preprocess --model-name %%V --dataset-path "%ROOT%dataset\%%V" --sample-rate %SR% --cut-preprocess Automatic --normalization-mode post || goto :fail
        echo ===== %%V : extracting pitch [RMVPE] and features [ContentVec] =====
        env\python.exe core.py extract --model-name %%V --f0-method rmvpe --gpu 0 --sample-rate %SR% --embedder-model contentvec || goto :fail
        echo ===== %%V : training %EPOCHS% epochs =====
        env\python.exe core.py train --model-name %%V --save-every-epoch 25 --save-only-latest --total-epoch %EPOCHS% --sample-rate %SR% --batch-size %BATCH% --gpu 0 --index-algorithm Auto || goto :fail
        rem latest final weights: logs\<voice>\<voice>_<epoch>e_<step>s.pth
        set "PTH="
        for /f "delims=" %%P in ('powershell -NoProfile -Command "(Get-ChildItem 'logs\%%V\%%V_*e_*s.pth' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName"') do set "PTH=%%P"
        if not defined PTH ( echo ERROR: no final weights found for %%V & goto :fail )
        echo ===== %%V : exporting ONNX from !PTH! =====
        env\python.exe core.py model-onnx-export --pth-path "!PTH!" --output-path "%ROOT%output\%%V.onnx" --device cpu || goto :fail
        copy /y "!PTH!" "%ROOT%output\%%V.pth" >nul
    )
)

echo.
echo DONE. Copy to Mac: %ROOT%output\vocalset_f.onnx and vocalset_m.onnx
echo (destination: voicebanks/_rvc/models/ in VocalSynth)
pause
exit /b 0

:fail
echo.
echo ERROR: the previous step failed. Check the message above.
pause
exit /b 1
