import asyncio
import gc
import json
import logging
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Ensure pip-installed NVIDIA CUDA/cuDNN DLLs in .venv are discoverable on Windows
# before importing ctranslate2 / faster_whisper.
def _configure_nvidia_dll_paths() -> None:
    if sys.platform != "win32":
        return
    site_packages = [Path(p) for p in sys.path if "site-packages" in p]
    for sp in site_packages:
        nvidia_dir = sp / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            if bin_dir.is_dir():
                bin_str = str(bin_dir)
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(bin_str)


_configure_nvidia_dll_paths()

import numpy as np
import psutil
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from faster_whisper import WhisperModel
from pydantic import BaseModel

try:
    import pynvml
except ImportError:
    pynvml = None

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
STATS_FILE = BASE_DIR / "stats.html"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "server.log"

# Under pythonw.exe (windowless), sys.stdout/sys.stderr are None; bind to devnull
# so Uvicorn's StreamHandler never crashes on None.isatty().
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

_log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_file_handler = RotatingFileHandler(
    LOG_FILE,
    maxBytes=10 * 1024 * 1024,
    backupCount=5,
    encoding="utf-8",
)
_file_handler.setFormatter(_log_formatter)

_stream_handler = logging.StreamHandler()
_stream_handler.setFormatter(_log_formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[_file_handler, _stream_handler],
    force=True,
)
for _uv_logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    _uv_logger = logging.getLogger(_uv_logger_name)
    _uv_logger.addHandler(_file_handler)

logger = logging.getLogger("live-tamil-caption")

# Audio & rolling buffer configuration
SAMPLE_RATE = 16000
WINDOW_SECONDS = 3.0
MIN_FLUSH_SECONDS = 0.9
SILENCE_FLUSH_SECONDS = 0.38
OVERLAP_SECONDS = 0.5
MAX_BUFFER_SECONDS = 8.0
SPEECH_RMS_THRESHOLD = 0.006

WINDOW_SAMPLES = int(WINDOW_SECONDS * SAMPLE_RATE)
MIN_FLUSH_SAMPLES = int(MIN_FLUSH_SECONDS * SAMPLE_RATE)
SILENCE_FLUSH_SAMPLES = int(SILENCE_FLUSH_SECONDS * SAMPLE_RATE)
OVERLAP_SAMPLES = int(OVERLAP_SECONDS * SAMPLE_RATE)
MAX_BUFFER_SAMPLES = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)

MODEL_CATALOG: dict[str, dict[str, str]] = {
    "large-v3": {
        "label": "large-v3 (Best Tamil / TV & BGM)",
        "source": "large-v3",
    },
    "medium": {
        "label": "medium (Cooler / Faster)",
        "source": "medium",
    },
    "large-v3-turbo": {
        "label": "large-v3-turbo (Fastest)",
        "source": "large-v3-turbo",
    },
    "small": {
        "label": "small (Ultra-light)",
        "source": "small",
    },
}
CONFIG_FILE = BASE_DIR / "config.json"
PURE_TAMIL_FILE = BASE_DIR / "pure_tamil_words.json"


def _load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as exc:
            logger.warning("Could not read config.json: %s", exc)
    return {}


def _save_config() -> None:
    try:
        data = _load_config()
        data["model"] = MODEL_NAME
        data["pure_tamil_words"] = PURE_TAMIL_WORDS_ENABLED
        data.setdefault("duplicate_suppress_seconds", DUPLICATE_SUPPRESS_SECONDS)
        data.setdefault("max_no_speech_prob", MAX_NO_SPEECH_PROB)
        CONFIG_FILE.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not save config.json: %s", exc)


def _load_pure_tamil_words() -> dict[str, str]:
    glossary: dict[str, str] = {}
    if PURE_TAMIL_FILE.exists():
        try:
            custom = json.loads(PURE_TAMIL_FILE.read_text(encoding="utf-8"))
            if isinstance(custom, dict):
                for k, v in custom.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip():
                        glossary[k.strip()] = v.strip()
        except Exception as exc:
            logger.warning("Could not read pure_tamil_words.json: %s", exc)
    return glossary


def _float_cfg(cfg: dict, key: str, default: float, low: float, high: float) -> float:
    try:
        val = float(cfg.get(key, default))
        return max(low, min(high, val))
    except (TypeError, ValueError):
        return default


_config = _load_config()
_saved_model = _config.get("model")
MODEL_NAME = _saved_model if _saved_model in MODEL_CATALOG else "large-v3"
PURE_TAMIL_WORDS_ENABLED = bool(_config.get("pure_tamil_words", False))
DUPLICATE_SUPPRESS_SECONDS = _float_cfg(_config, "duplicate_suppress_seconds", 5.0, 0.0, 60.0)
MAX_NO_SPEECH_PROB = _float_cfg(_config, "max_no_speech_prob", 0.75, 0.0, 1.0)
PURE_TAMIL_WORDS = _load_pure_tamil_words()
DEVICE = "cuda"
COMPUTE_TYPE = "int8_float16"

# Single-worker executor serializes GPU inference so VRAM is never contended.
executor = ThreadPoolExecutor(max_workers=1)
whisper_model: WhisperModel | None = None
model_switching = False
model_switch_lock = asyncio.Lock()
active_websockets: set[WebSocket] = set()

# Lightweight runtime & pipeline metrics
START_TIME = time.monotonic()
PROCESS = psutil.Process(os.getpid())
_nvml_handle = None
_recent_latencies_ms: deque[float] = deque(maxlen=20)
metrics = {
    "active_clients": 0,
    "chunks_processed": 0,
    "chunks_skipped_silence": 0,
    "last_inference_ms": 0.0,
    "last_chunk_seconds": WINDOW_SECONDS,
    "buffer_seconds": 0.0,
}


def _init_nvml() -> None:
    global _nvml_handle
    if pynvml is None:
        return
    try:
        pynvml.nvmlInit()
        _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception as exc:
        logger.warning("NVML unavailable (%s); GPU stats disabled.", exc)
        _nvml_handle = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global whisper_model
    psutil.cpu_percent(interval=None)
    PROCESS.cpu_percent(interval=None)
    _init_nvml()

    model_source = MODEL_CATALOG[MODEL_NAME]["source"]
    logger.info(
        "Loading faster-whisper model '%s' (%s, device=%s, compute_type=%s)...",
        MODEL_NAME,
        model_source,
        DEVICE,
        COMPUTE_TYPE,
    )
    loop = asyncio.get_running_loop()
    whisper_model = await loop.run_in_executor(
        executor,
        lambda: WhisperModel(model_source, device=DEVICE, compute_type=COMPUTE_TYPE),
    )
    logger.info("Model loaded and ready for Tamil live captions.")
    yield
    executor.shutdown(wait=False, cancel_futures=True)
    if _nvml_handle is not None and pynvml is not None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


app = FastAPI(title="Live Tamil Captions", lifespan=lifespan)


_REPEAT_TOKEN_RE = re.compile(r"(?<!\S)(\S+)(?:\s+\1){2,}(?!\S)")
_STRAY_EDGE_PUNCT_RE = re.compile(r"^[\s.,!?;:\-–—…\"']+|[\s.,!?;:\-–—…\"']+$")


def repair_caption(text: str, previous_text: str = "", pure_tamil: bool = False) -> str:
    """Apply always-on caption repair (repetition collapse, overlap trim) and optional pure-Tamil words."""
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""

    # 1. Repetition collapse (always on): collapse 3+ consecutive repeated tokens
    cleaned = _REPEAT_TOKEN_RE.sub(r"\1", cleaned)

    # 2. Pure-Tamil words (optional): normalize common English loanwords to native Tamil
    if pure_tamil and PURE_TAMIL_WORDS:
        for src, dst in PURE_TAMIL_WORDS.items():
            pattern = rf"(?<!\S){re.escape(src)}(?=[.,!?;:\s]|$)"
            cleaned = re.sub(pattern, dst, cleaned)

    # 3. Overlap trim (always on): remove boundary words repeated from previous chunk
    if previous_text:
        prev_words = previous_text.split()
        curr_words = cleaned.split()
        max_k = min(4, len(prev_words), len(curr_words))
        for k in range(max_k, 0, -1):
            if prev_words[-k:] == curr_words[:k]:
                curr_words = curr_words[k:]
                break
        cleaned = " ".join(curr_words)

    cleaned = _STRAY_EDGE_PUNCT_RE.sub("", cleaned).strip()
    return cleaned


def transcribe_audio(audio: np.ndarray, previous_text: str = "") -> str:
    """Run blocking faster-whisper transcription on a float32 16kHz mono chunk."""
    if whisper_model is None:
        return ""
    # Skip near-silent chunks to avoid Whisper hallucinations on room noise
    if float(np.sqrt(np.mean(np.square(audio)))) < 0.003:
        metrics["chunks_skipped_silence"] += 1
        return ""

    t0 = time.perf_counter()
    segments, _info = whisper_model.transcribe(
        audio,
        language="ta",
        task="transcribe",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350, "threshold": 0.55},
        beam_size=2,
        temperature=0.0,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.2,
        repetition_penalty=1.1,
    )
    parts = [
        seg.text.strip()
        for seg in segments
        if seg.text
        and seg.text.strip()
        and getattr(seg, "no_speech_prob", 0.0) <= MAX_NO_SPEECH_PROB
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics["chunks_processed"] += 1
    metrics["last_inference_ms"] = elapsed_ms
    metrics["last_chunk_seconds"] = max(0.1, audio.size / SAMPLE_RATE)
    _recent_latencies_ms.append(elapsed_ms)
    raw_text = " ".join(parts).strip()
    if not raw_text:
        return ""
    return repair_caption(raw_text, previous_text, pure_tamil=PURE_TAMIL_WORDS_ENABLED)


@app.get("/")
async def get_index():
    return FileResponse(INDEX_FILE, media_type="text/html")


@app.get("/stats")
async def get_stats_page():
    return FileResponse(STATS_FILE, media_type="text/html")


async def _broadcast_status(status: str, model_id: str) -> None:
    payload = {"type": "status", "status": status, "model": model_id}
    for ws in list(active_websockets):
        try:
            await ws.send_json(payload)
        except Exception:
            active_websockets.discard(ws)


def _swap_model_sync(new_model: str) -> None:
    """Unload current model, free VRAM, and load the requested faster-whisper model."""
    global whisper_model, MODEL_NAME
    prev_model = MODEL_NAME
    new_source = MODEL_CATALOG[new_model]["source"]
    logger.info(
        "Loading faster-whisper model '%s' (%s, device=%s, compute_type=%s)...",
        new_model,
        new_source,
        DEVICE,
        COMPUTE_TYPE,
    )
    whisper_model = None
    gc.collect()
    try:
        whisper_model = WhisperModel(new_source, device=DEVICE, compute_type=COMPUTE_TYPE)
    except Exception as exc:
        logger.exception("Failed to load model '%s': %s", new_model, exc)
        # Attempt to restore the previous model so live captions remain available
        try:
            prev_source = MODEL_CATALOG[prev_model]["source"]
            whisper_model = WhisperModel(prev_source, device=DEVICE, compute_type=COMPUTE_TYPE)
            logger.info("Restored previous model '%s' after switch failure.", prev_model)
        except Exception as restore_exc:
            logger.exception("Failed to restore previous model '%s': %s", prev_model, restore_exc)
        raise

    MODEL_NAME = new_model
    _recent_latencies_ms.clear()
    metrics["last_inference_ms"] = 0.0
    _save_config()
    logger.info("Model '%s' loaded and ready for Tamil live captions.", new_model)


class ModelSwitchRequest(BaseModel):
    model: str


class PureTamilRequest(BaseModel):
    enabled: bool


@app.get("/api/models")
async def get_models_api():
    return JSONResponse(
        {
            "current": MODEL_NAME,
            "switching": model_switching,
            "pure_tamil_words": PURE_TAMIL_WORDS_ENABLED,
            "models": [{"id": k, "label": v["label"]} for k, v in MODEL_CATALOG.items()],
        }
    )


@app.post("/api/pure-tamil")
async def set_pure_tamil_api(req: PureTamilRequest):
    global PURE_TAMIL_WORDS_ENABLED
    PURE_TAMIL_WORDS_ENABLED = req.enabled
    _save_config()
    logger.info("Pure-Tamil words set to %s.", PURE_TAMIL_WORDS_ENABLED)
    return JSONResponse({"status": "ok", "pure_tamil_words": PURE_TAMIL_WORDS_ENABLED})


@app.post("/api/model")
async def switch_model_api(req: ModelSwitchRequest):
    global model_switching
    if req.model not in MODEL_CATALOG:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{req.model}'. Choose from: {', '.join(MODEL_CATALOG)}",
        )
    if req.model == MODEL_NAME and whisper_model is not None:
        return JSONResponse({"status": "ok", "model": MODEL_NAME})
    if model_switch_lock.locked() or model_switching:
        raise HTTPException(status_code=409, detail="Model switch already in progress.")

    async with model_switch_lock:
        model_switching = True
        await _broadcast_status("switching", req.model)
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(executor, _swap_model_sync, req.model)
            return JSONResponse({"status": "ok", "model": MODEL_NAME})
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model switch failed: {exc}") from exc
        finally:
            model_switching = False
            await _broadcast_status("ready" if whisper_model is not None else "error", MODEL_NAME)


@app.get("/api/logs")
async def get_logs_api(lines: int = 50):
    limit = max(1, min(200, lines))
    if not LOG_FILE.exists():
        return JSONResponse({"lines": []})
    try:
        with LOG_FILE.open("r", encoding="utf-8", errors="replace") as f:
            tail = list(deque(f, maxlen=limit))
        return JSONResponse({"lines": [line.rstrip("\r\n") for line in tail]})
    except Exception as exc:
        return JSONResponse({"lines": [f"Error reading logs: {exc}"]})


@app.get("/api/stats")
async def get_stats_api():
    vm = psutil.virtual_memory()
    cpu_count = psutil.cpu_count() or 1
    proc_mem_mb = PROCESS.memory_info().rss / (1024 * 1024)
    proc_cpu = PROCESS.cpu_percent(interval=None) / cpu_count

    avg_ms = (
        sum(_recent_latencies_ms) / len(_recent_latencies_ms)
        if _recent_latencies_ms
        else 0.0
    )
    rtf = (metrics["last_inference_ms"] / 1000.0) / metrics["last_chunk_seconds"]

    gpu_info: dict = {"available": False}
    if _nvml_handle is not None and pynvml is not None:
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(_nvml_handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(_nvml_handle)
            temp = pynvml.nvmlDeviceGetTemperature(
                _nvml_handle, pynvml.NVML_TEMPERATURE_GPU
            )
            vram_used_mb = mem.used / (1024 * 1024)
            vram_total_mb = mem.total / (1024 * 1024)
            gpu_info = {
                "available": True,
                "gpu_util_percent": float(util.gpu),
                "vram_used_mb": vram_used_mb,
                "vram_total_mb": vram_total_mb,
                "vram_percent": (vram_used_mb / vram_total_mb) * 100.0 if vram_total_mb else 0.0,
                "temp_c": int(temp),
            }
        except Exception:
            gpu_info = {"available": False}

    return JSONResponse(
        {
            "uptime_seconds": time.monotonic() - START_TIME,
            "model": {
                "name": MODEL_NAME,
                "device": DEVICE,
                "compute_type": COMPUTE_TYPE,
                "available_models": [{"id": k, "label": v["label"]} for k, v in MODEL_CATALOG.items()],
                "switching": model_switching,
                "pure_tamil_words": PURE_TAMIL_WORDS_ENABLED,
            },
            "pipeline": {
                "active_clients": metrics["active_clients"],
                "chunks_processed": metrics["chunks_processed"],
                "chunks_skipped_silence": metrics["chunks_skipped_silence"],
                "last_inference_ms": metrics["last_inference_ms"],
                "avg_inference_ms": avg_ms,
                "realtime_factor": rtf,
                "buffer_seconds": metrics["buffer_seconds"],
            },
            "system": {
                "cpu_percent": float(psutil.cpu_percent(interval=None)),
                "ram_used_mb": vm.used / (1024 * 1024),
                "ram_total_mb": vm.total / (1024 * 1024),
                "ram_percent": float(vm.percent),
                "process_cpu_percent": float(proc_cpu),
                "process_ram_mb": float(proc_mem_mb),
            },
            "gpu": gpu_info,
        }
    )


@app.get("/health")
async def get_health():
    return JSONResponse({"status": "ok", "model_loaded": whisper_model is not None})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.add(websocket)
    metrics["active_clients"] += 1
    logger.info("Client connected from %s", websocket.client)
    await websocket.send_json(
        {
            "type": "status",
            "status": "switching" if model_switching else "ready",
            "model": MODEL_NAME,
        }
    )

    loop = asyncio.get_running_loop()
    buffer = np.empty(0, dtype=np.float32)
    had_speech = False
    silence_samples = 0
    transcribing = False
    previous_text = ""
    last_sent_text = ""
    last_sent_at = 0.0
    inference_task: asyncio.Task | None = None

    async def run_inference(chunk: np.ndarray, prev_text: str, reset_prev: bool) -> None:
        nonlocal transcribing, previous_text, last_sent_text, last_sent_at
        try:
            text = await loop.run_in_executor(executor, transcribe_audio, chunk, prev_text)
            if reset_prev:
                previous_text = ""
            elif text:
                previous_text = text
            if text:
                now = time.monotonic()
                if text == last_sent_text and (now - last_sent_at) < DUPLICATE_SUPPRESS_SECONDS:
                    return
                last_sent_text = text
                last_sent_at = now
                await websocket.send_json({"type": "caption", "text": text})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.exception("Transcription error: %s", exc)
        finally:
            transcribing = False

    try:
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue
            if model_switching:
                buffer = np.empty(0, dtype=np.float32)
                had_speech = False
                silence_samples = 0
                previous_text = ""
                last_sent_text = ""
                last_sent_at = 0.0
                metrics["buffer_seconds"] = 0.0
                continue

            # Convert incoming 16-bit little-endian mono PCM to normalized float32
            pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            buffer = np.concatenate((buffer, pcm))

            pkt_rms = float(np.sqrt(np.mean(np.square(pcm))))
            if pkt_rms >= SPEECH_RMS_THRESHOLD:
                had_speech = True
                silence_samples = 0
            elif had_speech:
                silence_samples += pcm.size

            # Cap rolling buffer to bound latency and memory
            if buffer.size > MAX_BUFFER_SAMPLES:
                buffer = buffer[-MAX_BUFFER_SAMPLES:]

            metrics["buffer_seconds"] = buffer.size / SAMPLE_RATE

            if not transcribing:
                silence_flush = (
                    had_speech
                    and buffer.size >= MIN_FLUSH_SAMPLES
                    and silence_samples >= SILENCE_FLUSH_SAMPLES
                )
                max_window_flush = buffer.size >= WINDOW_SAMPLES

                if silence_flush:
                    chunk = buffer.copy()
                    buffer = np.empty(0, dtype=np.float32)
                    had_speech = False
                    silence_samples = 0
                    metrics["buffer_seconds"] = 0.0
                    transcribing = True
                    inference_task = asyncio.create_task(
                        run_inference(chunk, previous_text, True)
                    )
                elif max_window_flush:
                    chunk = buffer[:WINDOW_SAMPLES].copy()
                    # Slide window forward, preserving OVERLAP_SECONDS for mid-sentence context
                    buffer = buffer[WINDOW_SAMPLES - OVERLAP_SAMPLES :]
                    silence_samples = 0
                    metrics["buffer_seconds"] = buffer.size / SAMPLE_RATE
                    transcribing = True
                    inference_task = asyncio.create_task(
                        run_inference(chunk, previous_text, False)
                    )
    except WebSocketDisconnect:
        logger.info("Client disconnected: %s", websocket.client)
    except Exception as exc:
        logger.exception("WebSocket error: %s", exc)
    finally:
        active_websockets.discard(websocket)
        metrics["active_clients"] = max(0, metrics["active_clients"] - 1)
        metrics["buffer_seconds"] = 0.0
        if inference_task and not inference_task.done():
            inference_task.cancel()


if __name__ == "__main__":
    cert_file = BASE_DIR / "cert.pem"
    key_file = BASE_DIR / "cert-key.pem"
    if not cert_file.exists() or not key_file.exists():
        logger.error(
            "TLS certificate files not found (%s, %s). Run setup.ps1 or generate them with mkcert.",
            cert_file.name,
            key_file.name,
        )
        sys.exit(1)

    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8443,
        ssl_certfile=str(cert_file),
        ssl_keyfile=str(key_file),
        timeout_graceful_shutdown=2,
        log_level="info",
    )
