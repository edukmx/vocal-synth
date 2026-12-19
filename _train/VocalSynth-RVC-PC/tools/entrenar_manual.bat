@echo off
rem ======================================================================
rem  VocalSynth - entrena dos voces RVC v2 (VocalSet, CC BY 4.0) con Applio
rem  Ejecutar en el PC con la RTX 4070, como usuario normal (no admin).
rem  Alternativa manual a CLAUDE.md: requiere ..\dataset\vocalset_f y vocalset_m ya preparados (paso 3).
rem ======================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0.."
set "ROOT=%cd%\"
set "APPLIO_COMMIT=f6d1a022940899db60174b05acac7970300cfdee"
set "SR=40000"
set "EPOCHS=250"
set "BATCH=8"

rem --- 1) Applio (MIT) en una version fijada ---
if not exist "Applio\core.py" (
    echo Descargando Applio %APPLIO_COMMIT% ...
    powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/IAHispano/Applio/archive/%APPLIO_COMMIT%.zip' -OutFile applio.zip; Expand-Archive applio.zip -DestinationPath . -Force; Rename-Item 'Applio-%APPLIO_COMMIT%' 'Applio'; Remove-Item applio.zip"
    if not exist "Applio\core.py" ( echo ERROR: no se pudo descargar Applio & pause & exit /b 1 )
)
cd /d "%ROOT%Applio"

rem --- 2) Entorno Python + PyTorch CUDA (instalador oficial de Applio; al final pide una tecla) ---
if not exist "env\python.exe" (
    call run-install.bat
    if not exist "env\python.exe" ( echo ERROR: la instalacion de Applio fallo & pause & exit /b 1 )
)

rem --- 3) Modelos base: ContentVec, RMVPE y preentrenados HiFi-GAN ---
env\python.exe core.py prerequisites --pretraineds-hifigan --models --exe || goto :fail

if not exist "%ROOT%salida" mkdir "%ROOT%salida"

rem --- 4) Una pasada por voz ---
for %%V in (vocalset_f vocalset_m) do (
    if exist "%ROOT%salida\%%V.onnx" (
        echo %%V ya esta exportada, se salta.
    ) else (
        echo.
        echo ===== %%V : preprocesado =====
        env\python.exe core.py preprocess --model-name %%V --dataset-path "%ROOT%dataset\%%V" --sample-rate %SR% --cut-preprocess Automatic --normalization-mode post || goto :fail
        echo ===== %%V : extraccion de pitch [RMVPE] y features [ContentVec] =====
        env\python.exe core.py extract --model-name %%V --f0-method rmvpe --gpu 0 --sample-rate %SR% --embedder-model contentvec || goto :fail
        echo ===== %%V : entrenamiento %EPOCHS% epocas =====
        env\python.exe core.py train --model-name %%V --save-every-epoch 25 --save-only-latest --total-epoch %EPOCHS% --sample-rate %SR% --batch-size %BATCH% --gpu 0 --index-algorithm Auto || goto :fail
        rem pesos finales mas recientes: logs\<voz>\<voz>_<epoca>e_<paso>s.pth
        set "PTH="
        for /f "delims=" %%P in ('powershell -NoProfile -Command "(Get-ChildItem 'logs\%%V\%%V_*e_*s.pth' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName"') do set "PTH=%%P"
        if not defined PTH ( echo ERROR: no hay pesos finales para %%V & goto :fail )
        echo ===== %%V : exportando a ONNX desde !PTH! =====
        env\python.exe core.py model-onnx-export --pth-path "!PTH!" --output-path "%ROOT%salida\%%V.onnx" --device cpu || goto :fail
        copy /y "!PTH!" "%ROOT%salida\%%V.pth" >nul
    )
)

echo.
echo LISTO. Copia al Mac: %ROOT%salida\vocalset_f.onnx y vocalset_m.onnx
echo (van a voicebanks/_rvc/models/ de VocalSynth)
pause
exit /b 0

:fail
echo.
echo ERROR: el paso anterior fallo. Revisa el mensaje de arriba.
pause
exit /b 1
