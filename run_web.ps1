$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Virtual environment not found. Create it first with: python -m venv .venv"
    exit 1
}

Set-Location (Join-Path $projectRoot "asl-translator-backend")
& $venvPython "app.py"
