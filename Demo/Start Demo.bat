@echo off
setlocal
title UrbanSound8K - Local audio classifier
cd /d "%~dp0"
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Project .venv not found. Place Demo beside cnn_best.pth.
    pause
    exit /b 1
)
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
echo Starting UrbanSound8K. Keep this window open during the demo.
"%PY%" -B -u "%~dp0app.py" %*
if errorlevel 1 pause
endlocal
