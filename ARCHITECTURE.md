# Architecture — Live Tamil Captions

Self-hosted real-time Tamil live-captioning system running on Windows 11 (NVIDIA GeForce RTX 3050, 4 GB VRAM) and streaming TV dialogue from an iPad Safari **Viewer** over local HTTPS/WSS.

## Module & Seam Overview

```mermaid
flowchart LR
  subgraph Browser["Browser UIs (Zero-Build ES Modules)"]
    Index["static/index.html (Viewer + ⚙ Operator Drawer)"]
    Stats["static/stats.html (/stats Monitor)"]
    OpCtrl["static/operator_controls.js"]
    Pcm["static/audio_pcm.js"]
    Index --> OpCtrl
    Index --> Pcm
    Stats --> OpCtrl
  end

  subgraph Server["FastAPI / WebSocket Transport (server.py)"]
    Transport["HTTP Routes & /ws Loop"]
    Bootstrap["configure_logging()"]
    StatsPoll["psutil & NVML Telemetry"]
  end

  subgraph Core["Deep In-Process Modules"]
    Pipeline["caption_pipeline.py (CaptionStream · repair_caption)"]
    Runtime["model_runtime.py (ModelRuntime · config.json · pure_tamil_words.json)"]
  end

  subgraph Adapters["Two-Adapter Seams"]
    Cuda["CUDA faster-whisper (WhisperModel)"]
    Fake["Deterministic Test Adapters (tests/)"]
  end

  OpCtrl -- "HTTP /api/*" --> Transport
  Index -- "WSS /ws PCM16" --> Transport
  Transport --> Pipeline
  Transport --> Runtime
  Runtime --> Pipeline
  Runtime -. "Transcriber & ModelLoader seam" .-> Cuda
  Runtime -. "Tests inject fake" .-> Fake
```

## Modules & Responsibilities

### 1. Audio-to-Caption Streaming Pipeline (`caption_pipeline.py`)
Deep in-process **module** (stdlib + `numpy` only) behind a small **interface** (`CaptionStream`, `transcribe_chunk()`, `repair_caption()`), with **Model** transcription injected across a two-**adapter** **seam** (`Transcriber`).

- **Chunk & Overlap invariants (ADR 0001):**
  - `3.0s` max **Chunk** (`MAX_CHUNK_SECONDS = 3.0`) with `0.5s` **Overlap** (`OVERLAP_SECONDS = 0.5`).
  - `0.38s` silence pause cut (`>= 0.9s` buffered after packet `RMS >= 0.006`).
  - Keeps `_had_speech` across `3.0s` max-**Chunk** cuts with `_had_audible_since_cut` (`RMS >= 0.003`) so soft trailing sentence endings still flush on pause, while discarding the retained `0.5s` **Overlap** if followed only by silence.
  - Clears `_previous_text` when an intermediate **Chunk** returns empty text so stale words never trim unrelated later **Captions**.
- **Hallucination & Caption repair invariants:**
  - `< 0.003` RMS pre-inference silence gate skips `Transcriber` execution.
  - Two-signal **Hallucination** guard: **Phrases** (`DecodedPhrase`) with `no_speech_prob > max_no_speech_prob` (`0.75` default) are dropped when `avg_logprob < -0.70` or when the text matches a stock greeting (`"வணக்கம்"`, `"நன்றி"`), preserving confident TV dialogue over background music.
  - **Repetition collapse** (3+ identical consecutive tokens) and **Overlap trim** (up to 4 boundary words) are always on; **Pure-Tamil words** replacement via the **Loanword map** (`pure_tamil_words.json`) is optional and off by default, applying longest-phrase-first matching (excluding standalone **Homographs**) and 2-caption **Session** topic disambiguation with a `45s` expiry window.
  - **Duplicate suppression** (`5.0s` window) blocks back-to-back identical **Hallucination** lines within the same **Session** while allowing genuine repeats later.

### 2. Single-GPU Model Runtime & Operator Store (`model_runtime.py`)
Deep **module** owning `ModelRuntime`, single-GPU serialization, and **Operator** settings persistence (`config.json` and `pure_tamil_words.json`).

- **4 GB VRAM invariants (ADR 0001, ADR 0003):**
  - All GPU inference and **Model** loads serialize on `ThreadPoolExecutor(max_workers=1)`.
  - Hot-swapping clears `_transcriber = None` and runs `gc.collect()` *before* loading the target **Model**.
  - `asyncio.Lock` rejects concurrent switch requests with `409`; failed switches automatically restore the previous **Model** so live **Captions** stay available.
  - `operator_snapshot()` provides one canonical state shape for `/api/models`, `/api/stats`, and WebSocket `status` broadcasts.

### 3. Transport & Explicit Bootstrap (`server.py`)
Thin FastAPI/Uvicorn transport **module** with **zero import-time side effects**.

- `configure_logging()` / `build_logging_config()` apply a standard `dictConfig` schema (`10 MB × 5` rotating `logs/server.log` + console when `sys.stderr` is present, safe under `pythonw.exe`).
- `create_app()` mounts `/static`, wires HTTP routes and `/ws` (creating one `CaptionStream` per active **Session**, resetting **Sessions** during **Model** swaps, and discarding audio while no **Model** is active), starts non-blocking background **Model** warmup with offline-first cache resolution and boot auto-retry (ADR 0005), and polls concrete `psutil` / NVML host stats without a speculative single-**adapter** telemetry **seam**.

### 4. Browser Modules (`static/`)
Zero-build ES **modules** served from `/static`:

- `static/index.html` & `static/stats.html`: **Viewer** caption screen and `/stats` monitor dashboard.
- `static/audio_pcm.js`: `downsampleToInt16()` boxcar-averaging resampler (`48 kHz -> 16 kHz`).
- `static/operator_controls.js`: Shared `createOperatorController()` used by both `static/index.html` (instant-switch inside the closed-by-default `⚙` **Operator** drawer) and `static/stats.html` (explicit `Switch Model` button), keeping controls locked across both pages during swaps.

## Configuration & Operations

| File | Purpose |
| :--- | :--- |
| `config.json` (template: `config.example.json`) | Runtime settings (`model`, `pure_tamil_words`, `duplicate_suppress_seconds`, `max_no_speech_prob`); gitignored and auto-updated by UI actions. |
| `pure_tamil_words.json` | Editable JSON **Loanword map** of English loanword words, phrases, and topic-context rules to native Tamil replacements. |
| `certs/cert.pem` & `certs/cert-key.pem` | Local HTTPS certificates (gitignored; generated by `scripts/setup.ps1`, with legacy root fallback). |
| `requirements.txt` & `scripts/setup.ps1` | Single Python dependency manifest and Windows `.venv` / CUDA / `mkcert` setup script. |
| `scripts/start-server.ps1` & `scripts/register-startup.ps1` | Registers and runs the `LiveTamilCaptions` Windows logon Scheduled Task (`pythonw.exe` or visible terminal). |

## Testing

The **interface is the test surface** — automated tests run offline without a CUDA GPU:

- `tests/test_caption_pipeline.py`: **Chunk** cutting, **Overlap** edge cases, **Hallucination** gates, **Repetition collapse**, **Pure-Tamil words**, `5s` duplicate window, and epoch reset.
- `tests/test_model_runtime.py`: 4 GB VRAM unload-before-load invariant, automatic rollback on load failure, `409` concurrency guard, and `config.json` persistence via temp files.
- `tests/test_server_http.py`: FastAPI `TestClient` HTTP + `/ws` end-to-end tests with a fake `ModelLoader`.
- `tests/operator_controls.test.mjs`: `node --test` suite for `downsampleToInt16` and `createOperatorController`.

## Related Docs

- [GLOSSARY.md](GLOSSARY.md) — Domain terminology (**Viewer**, **Operator**, **Session**, **Chunk**, **Overlap**, **Caption**, **Model**, **Hallucination**, **Repetition collapse**, **Overlap trim**, **Pure-Tamil words**, **Loanword map**, **Homograph**).
- [adr/](adr/) — Architecture Decision Records ([0001](adr/0001-model-and-latency-tuning.md), [0002](adr/0002-in-process-nvml-performance-monitoring.md), [0003](adr/0003-keep-large-v3-over-tamil-finetune.md), [0004](adr/0004-rule-based-phrase-and-topic-loanword-disambiguation.md), [0005](adr/0005-non-blocking-startup-and-offline-model-cache.md)).
