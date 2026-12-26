"""FastAPI/WebSocket transport, explicit Windows/CUDA bootstrap, and NVML stats."""

from __future__ import annotations

import asyncio
import logging
import logging.config
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import psutil
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from caption_pipeline import CaptionStream, DecodedPhrase, Transcriber
from model_runtime import (
    ModelRuntime,
    ModelSwitchConflictError,
    ModelSwitchFailedError,
    UnsupportedModelError,
)

try:
    import pynvml
except ImportError:
    pynvml = None

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"
STATS_FILE = STATIC_DIR / "stats.html"
CERTS_DIR = BASE_DIR / "certs"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "server.log"
CONFIG_FILE = BASE_DIR / "config.json"
PURE_TAMIL_FILE = BASE_DIR / "pure_tamil_words.json"

logger = logging.getLogger("live-tamil-caption")
_configured_dll_dirs: set[str] = set()


def _configure_nvidia_dll_paths() -> None:
    """Make pip-installed NVIDIA CUDA/cuDNN DLLs in .venv discoverable on Windows."""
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
                if bin_str in _configured_dll_dirs:
                    continue
                _configured_dll_dirs.add(bin_str)
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(bin_str)


QUIET_HTTP_PATHS = frozenset({"/api/stats", "/api/logs", "/health"})
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"


def build_logging_config(*, log_file: Path | None) -> dict:
    """Build a standard dictConfig logging schema for console and rotating file output."""
    handlers: dict[str, dict] = {}
    active_handlers: list[str] = []

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "standard",
            "filename": str(log_file),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
            "encoding": "utf-8",
        }
        active_handlers.append("file")

    # Under pythonw.exe (windowless), sys.stderr is None; only attach console when present.
    if sys.stderr is not None:
        handlers["console"] = {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "stream": "ext://sys.stderr",
        }
        active_handlers.append("console")

    if not active_handlers:
        handlers["null"] = {"class": "logging.NullHandler"}
        active_handlers.append("null")

    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {"format": LOG_FORMAT},
        },
        "handlers": handlers,
        "root": {
            "level": "INFO",
            "handlers": active_handlers,
        },
        "loggers": {
            "uvicorn": {"level": "INFO", "handlers": [], "propagate": True},
            "uvicorn.error": {"level": "INFO", "handlers": [], "propagate": True},
            # HTTP request logging is owned by FastAPI middleware using structured ASGI paths.
            "uvicorn.access": {"level": "WARNING", "handlers": [], "propagate": False},
        },
    }


def configure_logging(*, log_file: Path | None) -> dict:
    """Apply declarative logging configuration and return the dictConfig used."""
    config = build_logging_config(log_file=log_file)
    logging.config.dictConfig(config)
    return config


def create_cuda_model_loader():
    """Return a ModelLoader backed by faster_whisper.WhisperModel."""

    def load_model(source: str, device: str, compute_type: str) -> Transcriber:
        _configure_nvidia_dll_paths()
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model

        if os.path.isdir(source):
            model_path = source
        else:
            try:
                model_path = download_model(source, local_files_only=True)
            except Exception:
                logger.info(
                    "Model '%s' not found in local cache; downloading from Hugging Face...",
                    source,
                )
                model_path = download_model(source, local_files_only=False)

        model = WhisperModel(model_path, device=device, compute_type=compute_type)

        def transcribe(audio: np.ndarray) -> list[DecodedPhrase]:
            segments, _info = model.transcribe(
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
            return [
                DecodedPhrase(
                    text=seg.text,
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0)),
                    avg_logprob=float(getattr(seg, "avg_logprob", -0.80)),
                )
                for seg in segments
            ]

        return transcribe

    return load_model


class ModelSwitchRequest(BaseModel):
    model: str


class PureTamilRequest(BaseModel):
    enabled: bool


def create_app(
    runtime: ModelRuntime | None = None,
    *,
    enable_file_logging: bool = True,
    enable_nvml: bool = True,
    startup_max_retries: int = 3,
    startup_retry_delay_seconds: float = 30.0,
) -> FastAPI:
    """Build the FastAPI application around an injected or default ModelRuntime."""
    app_runtime = runtime or ModelRuntime(
        config_path=CONFIG_FILE,
        pure_tamil_path=PURE_TAMIL_FILE,
        model_loader=create_cuda_model_loader(),
    )

    active_sessions: dict[WebSocket, CaptionStream] = {}
    start_time = time.monotonic()
    process = psutil.Process(os.getpid())
    nvml_handle = None

    def init_nvml() -> None:
        nonlocal nvml_handle
        if not enable_nvml or pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as exc:
            logger.warning("NVML unavailable (%s); GPU stats disabled.", exc)
            nvml_handle = None

    async def broadcast_status(status: str, model_id: str) -> None:
        if status == "switching":
            for stream in active_sessions.values():
                stream.reset()
        payload = {
            "type": "status",
            "status": status,
            "model": model_id,
            "operator": app_runtime.operator_snapshot(),
        }
        for ws in list(active_sessions):
            try:
                await ws.send_json(payload)
            except Exception:
                active_sessions.pop(ws, None)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _configure_nvidia_dll_paths()
        if enable_file_logging:
            configure_logging(log_file=LOG_FILE)
        psutil.cpu_percent(interval=None)
        process.cpu_percent(interval=None)
        init_nvml()

        async def _startup_load() -> None:
            initial_switches = app_runtime.manual_switch_count
            max_attempts = 1 + max(0, startup_max_retries)
            for attempt in range(1, max_attempts + 1):
                if app_runtime.is_model_loaded or app_runtime.manual_switch_count != initial_switches:
                    return
                try:
                    await app_runtime.start(on_status_change=broadcast_status)
                    return
                except Exception:
                    if (
                        attempt >= max_attempts
                        or app_runtime.manual_switch_count != initial_switches
                    ):
                        return
                    logger.info(
                        "Retrying initial model '%s' load in %.1fs (retry %d/%d)...",
                        app_runtime.model_name,
                        startup_retry_delay_seconds,
                        attempt,
                        startup_max_retries,
                    )
                    await asyncio.sleep(startup_retry_delay_seconds)

        startup_task = asyncio.create_task(_startup_load())
        try:
            yield
        finally:
            if not startup_task.done():
                startup_task.cancel()
                try:
                    await startup_task
                except (asyncio.CancelledError, Exception):
                    pass
            app_runtime.shutdown()
            if nvml_handle is not None and pynvml is not None:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass

    app = FastAPI(title="Live Tamil Captions", lifespan=lifespan)
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def log_http_requests(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        if request.url.path not in QUIET_HTTP_PATHS:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            client_host = request.client.host if request.client else "-"
            query = f"?{request.url.query}" if request.url.query else ""
            logger.info(
                '%s - "%s %s%s" %d (%.1f ms)',
                client_host,
                request.method,
                request.url.path,
                query,
                response.status_code,
                elapsed_ms,
            )
        return response

    @app.get("/")
    async def get_index():
        return FileResponse(INDEX_FILE, media_type="text/html")

    @app.get("/stats")
    async def get_stats_page():
        return FileResponse(STATS_FILE, media_type="text/html")

    @app.get("/health")
    async def get_health():
        snap = app_runtime.operator_snapshot()
        return JSONResponse({"status": "ok", "model_loaded": snap["model_loaded"]})

    @app.get("/api/models")
    async def get_models_api():
        return JSONResponse(app_runtime.operator_snapshot())

    @app.post("/api/pure-tamil")
    async def set_pure_tamil_api(req: PureTamilRequest):
        snap = app_runtime.set_pure_tamil_words(req.enabled)
        status = "switching" if snap["switching"] else ("ready" if snap["model_loaded"] else "error")
        await broadcast_status(status, snap["current_model"])
        return JSONResponse(
            {
                "status": "ok",
                "pure_tamil_words": snap["pure_tamil_words"],
                "operator": snap,
            }
        )

    @app.post("/api/model")
    async def switch_model_api(req: ModelSwitchRequest):
        try:
            snap = await app_runtime.switch_model(
                req.model,
                on_status_change=broadcast_status,
            )
            return JSONResponse(
                {
                    "status": "ok",
                    "model": snap["current_model"],
                    "operator": snap,
                }
            )
        except UnsupportedModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelSwitchConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ModelSwitchFailedError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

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
        proc_mem_mb = process.memory_info().rss / (1024 * 1024)
        proc_cpu = process.cpu_percent(interval=None) / cpu_count

        gpu_info: dict = {"available": False}
        if nvml_handle is not None and pynvml is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(nvml_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle)
                temp = pynvml.nvmlDeviceGetTemperature(
                    nvml_handle, pynvml.NVML_TEMPERATURE_GPU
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

        snap = app_runtime.operator_snapshot()
        max_buffer = max((s.buffer_seconds for s in active_sessions.values()), default=0.0)
        return JSONResponse(
            {
                "uptime_seconds": time.monotonic() - start_time,
                "operator": snap,
                "model": snap,
                "pipeline": app_runtime.pipeline_snapshot(
                    active_sessions=len(active_sessions),
                    buffer_seconds=max_buffer,
                ),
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

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        client_host = websocket.client.host if websocket.client else None
        if client_host:
            for existing_ws, existing_stream in list(active_sessions.items()):
                existing_host = existing_ws.client.host if existing_ws.client else None
                if existing_host == client_host:
                    active_sessions.pop(existing_ws, None)
                    existing_stream.reset()
                    logger.info("Replacing stale session from %s", existing_ws.client)
                    try:
                        await existing_ws.close(code=1000)
                    except Exception:
                        pass

        stream = CaptionStream()
        active_sessions[websocket] = stream
        logger.info("Session connected from %s", websocket.client)

        snap = app_runtime.operator_snapshot()
        initial_status = (
            "switching"
            if snap["switching"]
            else ("ready" if snap["model_loaded"] else "error")
        )
        await websocket.send_json(
            {
                "type": "status",
                "status": initial_status,
                "model": snap["current_model"],
                "operator": snap,
            }
        )

        inference_task: asyncio.Task | None = None

        def schedule_next_chunk() -> None:
            nonlocal inference_task
            if (
                app_runtime.is_switching
                or not app_runtime.is_model_loaded
                or active_sessions.get(websocket) is not stream
            ):
                return
            next_pending = stream.pop_ready_chunk(now=time.monotonic())
            if next_pending is not None:
                inference_task = asyncio.create_task(run_inference(next_pending))

        async def run_inference(pending) -> None:
            try:
                outcome = await app_runtime.transcribe(pending)
                cfg = app_runtime.caption_config()
                caption = stream.complete_chunk(
                    pending,
                    outcome,
                    now=time.monotonic(),
                    duplicate_suppress_seconds=cfg.duplicate_suppress_seconds,
                )
                if caption:
                    await websocket.send_json({"type": "caption", "text": caption})
            except WebSocketDisconnect:
                stream.abort_chunk(pending)
            except Exception as exc:
                stream.abort_chunk(pending)
                logger.exception("Transcription error: %s", exc)
            finally:
                schedule_next_chunk()

        try:
            while True:
                data = await websocket.receive_bytes()
                if not data:
                    continue
                if app_runtime.is_switching or not app_runtime.is_model_loaded:
                    stream.reset()
                    continue

                stream.push_pcm16(data)
                schedule_next_chunk()
        except WebSocketDisconnect:
            logger.info("Session disconnected: %s", websocket.client)
        except Exception as exc:
            logger.exception("WebSocket error: %s", exc)
        finally:
            if active_sessions.get(websocket) is stream:
                active_sessions.pop(websocket, None)
            if inference_task and not inference_task.done():
                inference_task.cancel()

    return app


app = create_app()


def resolve_tls_cert_paths(base_dir: Path = BASE_DIR) -> tuple[Path, Path]:
    """Prefer certs/cert.pem + certs/cert-key.pem, falling back to legacy root .pem files."""
    certs_dir = base_dir / "certs"
    primary_cert = certs_dir / "cert.pem"
    primary_key = certs_dir / "cert-key.pem"
    if primary_cert.exists() and primary_key.exists():
        return primary_cert, primary_key
    legacy_cert = base_dir / "cert.pem"
    legacy_key = base_dir / "cert-key.pem"
    if legacy_cert.exists() and legacy_key.exists():
        return legacy_cert, legacy_key
    return primary_cert, primary_key


if __name__ == "__main__":
    _configure_nvidia_dll_paths()
    log_cfg = configure_logging(log_file=LOG_FILE)
    cert_file, key_file = resolve_tls_cert_paths(BASE_DIR)
    if not cert_file.exists() or not key_file.exists():
        logger.error(
            "TLS certificate files not found (%s, %s). Run scripts\\setup.ps1 or generate them with mkcert.",
            cert_file.relative_to(BASE_DIR),
            key_file.relative_to(BASE_DIR),
        )
        sys.exit(1)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8443,
        ssl_certfile=str(cert_file),
        ssl_keyfile=str(key_file),
        timeout_graceful_shutdown=2,
        log_level="info",
        log_config=log_cfg,
        access_log=False,
    )
