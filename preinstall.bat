@echo off
REM PrelimutensAIWorks — Windows Model Pre-Installer
REM Usage:
REM   preinstall.bat            (downloads CPU ONNX models + asks about Qwen 27B GGUF & mmproj)
REM   preinstall.bat --all      (downloads EVERYTHING including Qwen3.8-27B-UD-IQ4_XS + mmproj)
REM   preinstall.bat --cpu-only (downloads ONLY FastEmbed Embedding, Reranker & RapidOCR)

setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
    echo [Preinstall] Installing uv package manager...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)

echo [Preinstall] Syncing Python dependencies...
uv sync
if errorlevel 1 exit /b %errorlevel%

uv run python scripts\preinstall_models.py %*
endlocal
