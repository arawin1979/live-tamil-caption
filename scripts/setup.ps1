$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

Write-Host "=== Live Tamil Captions Setup ===" -ForegroundColor Cyan

# 1. Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "[1/5] Creating Python virtual environment (.venv)..."
    python -m venv .venv
} else {
    Write-Host "[1/5] Virtual environment (.venv) already exists."
}

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvPip = Join-Path $ProjectRoot ".venv\Scripts\pip.exe"

# 2. Upgrade pip and install dependencies
Write-Host "[2/5] Installing Python dependencies..."
& $VenvPython -m pip install --upgrade pip
& $VenvPip install -r (Join-Path $ProjectRoot "requirements.txt")

# 3. Configure PATH for pip-installed NVIDIA CUDA/cuDNN DLLs
Write-Host "[3/5] Configuring PATH for NVIDIA CUDA/cuDNN DLLs..."
$NvidiaSiteDir = Join-Path $ProjectRoot ".venv\Lib\site-packages\nvidia"
$NvidiaBinDirs = @()
if (Test-Path $NvidiaSiteDir) {
    $NvidiaBinDirs = Get-ChildItem -Path $NvidiaSiteDir -Directory |
        ForEach-Object { Join-Path $_.FullName "bin" } |
        Where-Object { Test-Path $_ }
}

foreach ($Dir in $NvidiaBinDirs) {
    if ($env:PATH -notlike "*$Dir*") {
        $env:PATH = "$Dir;$env:PATH"
    }
    Write-Host "  Added to PATH: $Dir"
}

# 4. Verify CUDA GPU detection with ctranslate2 / faster-whisper
Write-Host "[4/5] Verifying CUDA GPU detection..."
& $VenvPython -c "import ctranslate2, faster_whisper; count = ctranslate2.get_cuda_device_count(); print(f'CUDA devices detected: {count}'); assert count >= 1, 'No CUDA device detected!'"

# 5. Check mkcert and generate local TLS certificates if available
Write-Host "[5/5] Checking mkcert for local HTTPS certificates..."
$MkcertCmd = Get-Command mkcert -ErrorAction SilentlyContinue
if ($MkcertCmd) {
    $LanIp = (Get-NetIPAddress -AddressFamily IPv4 |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.PrefixOrigin -ne "WellKnown"
        } |
        Select-Object -First 1 -ExpandProperty IPAddress)

    $Hosts = @("localhost", "127.0.0.1", "::1")
    if ($LanIp) {
        $Hosts = @($LanIp) + $Hosts
        Write-Host "  Detected LAN IP: $LanIp"
    }

    $CertsDir = Join-Path $ProjectRoot "certs"
    New-Item -ItemType Directory -Path $CertsDir -Force | Out-Null
    $CertFile = Join-Path $CertsDir "cert.pem"
    $KeyFile = Join-Path $CertsDir "cert-key.pem"

    Write-Host "  Generating certs\cert.pem and certs\cert-key.pem..."
    & mkcert -cert-file $CertFile -key-file $KeyFile @Hosts
    Write-Host "  Certificates created successfully." -ForegroundColor Green
} else {
    Write-Warning "mkcert is not installed. Install it (e.g. 'winget install FiloSottile.mkcert') and run:"
    Write-Host "  mkcert -install"
    Write-Host "  New-Item -ItemType Directory -Force certs | Out-Null"
    Write-Host "  mkcert -cert-file certs\cert.pem -key-file certs\cert-key.pem <YOUR_LAN_IP> localhost 127.0.0.1 ::1"
}

Write-Host "=== Setup complete! ===" -ForegroundColor Cyan
