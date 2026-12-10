@echo off
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

REM If no CLI flags (--web / --headless) are passed, launch windowless desktop app
if "%~1"=="" (
    if exist ".venv\Scripts\pythonw.exe" (
        start "" ".venv\Scripts\pythonw.exe" "scripts\launcher.py"
        exit /b 0
    )
)

title PrelimutensAIWorks
echo Starting PrelimutensAIWorks %* ...
uv run python scripts\launcher.py %*
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] PrelimutensAIWorks exited with code %errorlevel%.
    pause
)
endlocal
