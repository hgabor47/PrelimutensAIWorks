# PrelimutensAIWorks — Windows Installer
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "=== PrelimutensAIWorks — Windows Installer ===" -ForegroundColor Cyan

# 1. Ensure Astral uv is installed
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Installing uv package manager..." -ForegroundColor Yellow
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
} else {
    Write-Host "[1/3] uv detected: $(uv --version)" -ForegroundColor Green
}

# 2. Sync Python 3.12 + C++/Rust dependencies
Write-Host "[2/3] Syncing virtual environment and dependencies..." -ForegroundColor Yellow
uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Run cross-platform interactive setup wizard (forwards any CLI flags!)
Write-Host "[3/3] Launching Setup Wizard..." -ForegroundColor Yellow
uv run python scripts\setup_wizard.py @args
