# Live Tamil Captions (Windows 11 + iPad Safari)

Self-hosted, real-time Tamil (`ta`) live-captioning web server powered by **FastAPI**, **Uvicorn**, and **faster-whisper** (`large-v3`, `int8_float16` on NVIDIA CUDA). Streams live audio from an iPad Safari client over local HTTPS/WSS.

## Requirements
- Windows 11 with an NVIDIA CUDA GPU (tested for RTX 3050 4GB VRAM)
- Python 3.11+
- [`mkcert`](https://github.com/FiloSottile/mkcert) for local HTTPS certificates (required by iPad Safari for microphone access over LAN)

## Setup

1. Run the setup script from PowerShell:
   ```powershell
   .\scripts\setup.ps1
   ```
   This creates `.venv`, installs dependencies from `requirements.txt` (including `fastapi`, `uvicorn[standard]`, `faster-whisper`, `numpy`, `psutil`, `nvidia-ml-py`, and CUDA/cuDNN wheels), configures NVIDIA DLL paths, verifies CUDA GPU detection, and generates `certs/cert.pem` / `certs/cert-key.pem` if `mkcert` is installed.

2. If `mkcert` is not installed yet:
   ```powershell
   winget install FiloSottile.mkcert
   mkcert -install
   New-Item -ItemType Directory -Force certs | Out-Null
   mkcert -cert-file certs/cert.pem -key-file certs/cert-key.pem <YOUR_LAN_IP> localhost 127.0.0.1 ::1
   ```

3. **Trust the local CA on your iPad** (one-time):
   - Find the root CA file on Windows with `mkcert -CAROOT` (`rootCA.pem`).
   - AirDrop, email, or serve `rootCA.pem` to your iPad and install the profile.
   - On the iPad, go to **Settings → General → VPN & Device Management** to install the profile, then **Settings → General → About → Certificate Trust Settings** and enable full trust for the `mkcert` root certificate.

## Running the Server

```powershell
.\.venv\Scripts\python.exe server.py
```

The server listens on `https://0.0.0.0:8443` (first run downloads the `large-v3` model weights).

### Auto-Start on Windows Logon (Optional)

Keep this separate from Homebox so each service has independent restarts and rotating logs (`logs/server.log`, 10 MB × 5 backups):
```powershell
# Windowless (no terminal window, recommended):
.\scripts\register-startup.ps1 -Windowless

# Or visible terminal window:
.\scripts\register-startup.ps1

Start-ScheduledTask -TaskName LiveTamilCaptions
```

## Monitoring Dashboard

Open `https://localhost:8443/stats` on Windows to monitor live inference latency, RTF, buffer fill, Windows CPU/RAM, and RTX 3050 GPU/VRAM usage.

## Using on iPad Safari

1. Open `https://<YOUR_WINDOWS_LAN_IP>:8443` in Safari on your iPad.
2. Tap **Start** and allow microphone access.
3. Use **Theme** (Yellow / White / Cream / Day), **A-** / **A+**, and **Clear** to adjust readability for TV viewing. Screen Wake Lock keeps the iPad awake while streaming.

## Architecture Decisions & Domain Model

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module and seam overview, [GLOSSARY.md](GLOSSARY.md) for project terminology, and the [adr/](adr/) folder for recorded architecture and tuning decisions:
- [0001: Whisper large-v3, Pause-Cut Chunking, and Two-Signal Hallucination Filtering](adr/0001-model-and-latency-tuning.md)
- [0002: Poll Host and GPU Telemetry In-Process via psutil and NVML](adr/0002-in-process-nvml-performance-monitoring.md)
- [0003: Keep Whisper large-v3 over Tamil Fine-Tuned Medium for TV Audio](adr/0003-keep-large-v3-over-tamil-finetune.md)
- [0004: Rule-Based Phrase and Topic Disambiguation for Pure-Tamil Words](adr/0004-rule-based-phrase-and-topic-loanword-disambiguation.md)
- [0005: Bind HTTPS Immediately with Offline-First Background Model Warmup and Auto-Retry](adr/0005-non-blocking-startup-and-offline-model-cache.md)

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/operator_controls.test.mjs
```
