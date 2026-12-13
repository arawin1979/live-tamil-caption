$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\setup.ps1 first."
}

Write-Host "Starting Live Tamil Captions server (rotating logs in logs\server.log)..."
$ErrorActionPreference = "Continue"
& $VenvPython (Join-Path $ProjectRoot "server.py")
