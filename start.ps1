# PrelimutensAIWorks — Windows Launcher
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

uv run python scripts\launcher.py @args
