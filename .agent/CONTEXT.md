# Project Context: Real-Time Tamil Live Captions (Windows + iPad)

## Goal
Self-hosted, real-time Tamil live-captioning web server on Windows 11 (NVIDIA RTX 3050 4 GB VRAM) streaming live Tamil TV dialogue from an iPad Safari **Viewer** over local HTTPS/WSS.

## Hardware & Environment
- Host OS: Windows 11
- GPU: NVIDIA GeForce RTX 3050 (4 GB VRAM)
- Client: iPad Safari on local LAN
- Language: Tamil (`ta`)

## Architecture & Module Layout
See [ARCHITECTURE.md](../ARCHITECTURE.md), [GLOSSARY.md](../GLOSSARY.md), and [adr/](../adr/) for full details.
1. **Streaming Pipeline (`caption_pipeline.py`):**
   - Pure stdlib + `numpy` **module** (`CaptionStream`, `transcribe_chunk()`, `repair_caption()`).
   - `16 kHz` mono PCM16 input, `MAX_CHUNK_SECONDS = 3.0`, `MIN_FLUSH_SECONDS = 0.9`, `SILENCE_FLUSH_SECONDS = 0.38`, `OVERLAP_SECONDS = 0.5`, `MAX_BUFFER_SECONDS = 8.0`, `SPEECH_RMS_THRESHOLD = 0.006`, `SILENCE_GATE_RMS = 0.003`.
   - Always-on **Repetition collapse** and **Overlap trim**, optional **Pure-Tamil words**, `no_speech_prob <= max_no_speech_prob` (`0.75`), and `5.0s` duplicate suppression.
2. **Model Runtime & Operator Store (`model_runtime.py`):**
   - `ModelRuntime` serializes CUDA inference and `Model` swaps on `ThreadPoolExecutor(max_workers=1)`, enforces unload-before-load + rollback on failure, and persists `config.json` (`large-v3`, `int8_float16` default) and `pure_tamil_words.json`.
3. **Transport & Bootstrap (`server.py`):**
   - FastAPI/Uvicorn (`certs/cert.pem`, `certs/cert-key.pem` with legacy root fallback, port `8443`), explicit `_configure_nvidia_dll_paths()`, `/static` mount, HTTP/WS endpoints, and `psutil`/NVML stats.
4. **Frontend (`static/`):**
   - `static/index.html`: TV-distance **Viewer** UI (themes, `A-`/`A+`, `Clear`, `Start/Stop`, Screen Wake Lock) + closed-by-default `⚙` **Operator** drawer.
   - `static/stats.html`: Performance monitor (`/stats`) with live CPU/RAM/GPU/VRAM/latency charts and log viewer.
   - `static/audio_pcm.js` & `static/operator_controls.js`: Shared zero-build ES modules.
5. **Dependencies, Operations & Tests:**
   - `requirements.txt` + `scripts/setup.ps1` + `scripts/start-server.ps1` + `scripts/register-startup.ps1` (`LiveTamilCaptions` Scheduled Task).
   - Automated tests in `tests/` (`unittest` + `node --test`).
