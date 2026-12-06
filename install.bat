@echo off
setlocal
cd /d "%~dp0"
title PrelimutensAIWorks - Setup

echo ================================================================
echo   PrelimutensAIWorks - Windows Setup Bootstrap
echo   Optimized for 24 GB+ VRAM GPUs (e.g. RTX 3090 / 4090)
echo ================================================================
echo.

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [1/3] Installing Astral uv package manager...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
) else (
    echo [1/3] uv detected.
)

echo [2/3] Syncing Python 3.12 and local CPU/ONNX dependencies...
uv sync
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Dependency sync failed. Press any key to close.
    pause >nul
    exit /b 1
)

echo [3/3] Launching Graphical Setup Wizard...
uv run python scripts\setup_gui.py %*
endlocal
