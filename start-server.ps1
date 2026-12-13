$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\setup.ps1 first."
}

$LogDir = Join-Path $ProjectRoot "logs"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir | Out-Null
}

$LogFile = Join-Path $LogDir "server.log"
$ErrFile = Join-Path $LogDir "server.err.log"

Write-Host "Starting Live Tamil Captions server (logging to $LogFile)..."
# PowerShell 5.1 treats stderr output as a terminating error when $ErrorActionPreference is "Stop".
$ErrorActionPreference = "Continue"
& $VenvPython (Join-Path $ProjectRoot "server.py") 1>> $LogFile 2>> $ErrFile
