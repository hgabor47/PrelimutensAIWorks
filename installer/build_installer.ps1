# Build dist\PrelimutensAIWorks-Setup.exe using Inno Setup 6
$ErrorActionPreference = "Stop"
Set-Location -Path (Split-Path -Parent $PSScriptRoot)

$iscc = (Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue)
if (-not $iscc) {
    $candidates = @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    $iscc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

if (-not $iscc) {
    Write-Error "Inno Setup 6 (ISCC.exe) not found. Install it from https://jrsoftware.org/isinfo.php"
    exit 1
}

Write-Host "Compiling PrelimutensAIWorks-Setup.exe using $iscc ..." -ForegroundColor Cyan
& $iscc "installer\PrelimutensAIWorks.iss"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$out = Resolve-Path "dist\PrelimutensAIWorks-Setup.exe"
$sizeKb = [math]::Round((Get-Item $out).Length / 1KB, 1)
Write-Host "[OK] Built: $out ($sizeKb KB)" -ForegroundColor Green
