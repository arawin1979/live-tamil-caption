# Project Specification: Real-Time Tamil Live Captions (Windows + iPad)

## Goal
Build a self-hosted, real-time Tamil live-captioning web server on Windows 11 (NVIDIA RTX 3050 4GB GPU) that streams live Tamil dialogue from an iPad Safari client over local HTTPS/WSS.

## Hardware & Environment
- Host OS: Windows 11
- GPU: NVIDIA GeForce RTX 3050 (4GB VRAM)
- Client: iPad Safari on local LAN
- Language: Tamil (`ta`)

## Architecture & Tech Stack
1. **Backend (`server.py`):**
   - Framework: Python 3.11+, FastAPI, Uvicorn (`ssl_certfile="cert.pem"`, `ssl_keyfile="cert-key.pem"`, port `8443`, host `0.0.0.0`).
   - Inference: `faster-whisper` using model `large-v3-turbo`, `device="cuda"`, `compute_type="int8_float16"`.
   - Audio Pipeline: Accept 16kHz 16-bit mono PCM binary chunks over `/ws`. Maintain a rolling float32 buffer (`WINDOW_SECONDS = 3.0`, `OVERLAP_SECONDS = 0.6`, `MAX_BUFFER_SECONDS = 8.0`). Run transcription inside a `ThreadPoolExecutor` so the async event loop never blocks. Enable Silero VAD (`vad_filter=True`, `min_silence_duration_ms=400`, `beam_size=1`, `condition_on_previous_text=False`).
   - Serve `index.html` at `GET /`.

2. **Frontend (`index.html`):**
   - Single-file dark-mode UI (`#0b0d10` background, high-contrast Tamil text with `Noto Sans Tamil` / system font, `A-` / `A+` font controls, `Clear`, and `Start/Stop` toggle).
   - Audio Capture: `navigator.mediaDevices.getUserMedia` with `channelCount: 1`, `echoCancellation: false`, `noiseSuppression: false`, `autoGainControl: true` (critical so Safari does not filter out distant TV speaker audio). Downsample `AudioContext` sample rate to 16kHz mono Int16 PCM and stream over `wss://<host>/ws`.
   - Screen Wake Lock: Request `navigator.wakeLock.request("screen")` while streaming so the iPad does not sleep during TV shows.

3. **Security & Repo Hygiene (`.gitignore`):**
   - Ignore `.venv/`, `__pycache__/`, `cert.pem`, `cert-key.pem`, and downloaded model caches so local TLS private keys are never committed to Git.

## Setup & Verification Requirements
- Provide a PowerShell setup script (`setup.ps1`) that creates `.venv`, installs `fastapi`, `uvicorn[standard]`, `faster-whisper`, `numpy`, `nvidia-cublas-cu12`, and `nvidia-cudnn-cu12==9.*`, and configures `PATH` for the pip NVIDIA DLL directories.
- Generate local TLS certs (`cert.pem`, `cert-key.pem`) using `mkcert` for the machine's LAN IP and `localhost`.
- Verify CUDA availability (`ctranslate2.get_cuda_device_count() >= 1`) and confirm `server.py` starts cleanly.