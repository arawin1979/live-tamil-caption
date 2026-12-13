# ADR 0001: Whisper Model Selection, Hallucination Guards, and Latency Tuning

- **Status:** Accepted
- **Date:** 2026-12-12
- **Hardware Target:** Windows 11, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)

## Context
The server streams 16 kHz mono Int16 PCM audio over WebSocket (`/ws`) from an iPad Safari client sitting near a TV speaker and transcribes Tamil (`ta`) dialogue in real time using `faster-whisper`.

## Decisions & What Was Tried

### 1. Model Choice: `large-v3-turbo` → `large-v3` (`int8_float16`)
- **Tried:** `large-v3-turbo` with `beam_size=1` and a `3.0s` rolling window.
- **Outcome:** Fast, but its pruned 4-layer decoder produced garbled/incorrect Tamil words even for simple close-mic sentences.
- **Decision:** Switched to `large-v3` (`compute_type="int8_float16"`). It fits within the 4 GB VRAM budget (~2.4 GB used) and delivers significantly better Tamil script and word accuracy.

### 2. Prompting & Hallucination Filtering
- **Tried:** Setting `initial_prompt="இது தமிழ் உரையாடல்."` to anchor Tamil script.
- **Outcome:** Whisper repeatedly echoed `"தமிழ் உரையாடல்"` during quiet or background-noise chunks.
- **Decision:** Removed `initial_prompt` and added:
  - Pre-inference RMS silence gate (`< 0.003`).
  - Stricter Silero VAD (`vad_filter=True`, `threshold=0.55`).
  - Anti-hallucination thresholds (`no_speech_threshold=0.6`, `log_prob_threshold=-1.0`, `compression_ratio_threshold=2.2`, `repetition_penalty=1.1`).

### 3. Audio Resampling
- **Tried:** Linear-interpolation downsampling from 48 kHz to 16 kHz in `index.html`.
- **Decision:** Request `new AudioContext({ sampleRate: 16000 })` directly when supported by the browser, with a boxcar-averaging low-pass fallback when the hardware rate remains 48 kHz.

### 4. Latency Reduction: Fixed 4.0s Window → Silence-Triggered Flush (Option 1 + 3)
- **Tried:** Fixed `WINDOW_SECONDS=4.0`, `OVERLAP_SECONDS=1.0`, `beam_size=5`.
- **Outcome:** Accurate, but introduced noticeable lag from waiting 4.0 full seconds before starting inference plus `beam_size=5` decode overhead.
- **Decision:**
  - Reduced `beam_size` to `2` and `min_silence_duration_ms` to `350`.
  - Lowered max window cap to `WINDOW_SECONDS=3.0` (`OVERLAP_SECONDS=0.5`).
  - Added silence-triggered flushing: after speech (`RMS >= 0.006`), `0.38s` of silence (`MIN_FLUSH_SECONDS=0.9`) flushes immediately and clears the buffer so the next line starts clean without duplicate overlap.

### 5. Graceful Shutdown on Windows
- **Tried:** Default Uvicorn shutdown.
- **Outcome:** `Ctrl+C` hung indefinitely on `Waiting for connections to close` due to browser keep-alive sockets.
- **Decision:** Set `timeout_graceful_shutdown=2` and `executor.shutdown(wait=False, cancel_futures=True)`.
