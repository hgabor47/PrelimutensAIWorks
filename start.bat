@echo off
setlocal
cd /d "%~dp0"
title PrelimutensAIWorks

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
echo Starting PrelimutensAIWorks on http://127.0.0.1:8765 ...
uv run python scripts\launcher.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] PrelimutensAIWorks exited with code %errorlevel%.
    pause
)
endlocal
