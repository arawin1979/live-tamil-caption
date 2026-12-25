"""Single-GPU Model runtime, VRAM serialization, rollback, and Operator settings store."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Awaitable, Callable, Mapping

from caption_pipeline import (
    MAX_CHUNK_SECONDS,
    SAMPLE_RATE,
    CaptionConfig,
    ChunkOutcome,
    ContextLoanwordRule,
    PendingChunk,
    Transcriber,
    parse_loanword_map,
    transcribe_chunk,
)

logger = logging.getLogger("live-tamil-caption")

DEFAULT_MODEL_CATALOG: dict[str, dict[str, str]] = {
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


class UnsupportedModelError(ValueError):
    """Raised when an Operator requests a model not in the catalog."""


class ModelSwitchConflictError(RuntimeError):
    """Raised when a model switch is requested while another switch is active."""


class ModelSwitchFailedError(RuntimeError):
    """Raised when loading the requested model fails."""


ModelLoader = Callable[[str, str, str], Transcriber]


def _float_cfg(cfg: Mapping[str, object], key: str, default: float, low: float, high: float) -> float:
    try:
        val = float(cfg.get(key, default))  # type: ignore[arg-type]
        return max(low, min(high, val))
    except (TypeError, ValueError):
        return default


class ModelRuntime:
    """Owns single-GPU Model lifecycle, VRAM-safe hot-swapping, and Operator config."""

    def __init__(
        self,
        *,
        config_path: Path,
        pure_tamil_path: Path,
        model_loader: ModelLoader,
        catalog: Mapping[str, Mapping[str, str]] = DEFAULT_MODEL_CATALOG,
        device: str = "cuda",
        compute_type: str = "int8_float16",
    ) -> None:
        self._config_path = config_path
        self._pure_tamil_path = pure_tamil_path
        self._model_loader = model_loader
        self._catalog = {k: dict(v) for k, v in catalog.items()}
        self._device = device
        self._compute_type = compute_type

        self._config_lock = threading.Lock()
        self._switch_lock = asyncio.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._transcriber: Transcriber | None = None
        self._switching = False
        self._target_model: str | None = None
        self._load_error: str | None = None
        self._manual_switch_count = 0

        raw_cfg = self._read_config_file()
        saved_model = raw_cfg.get("model")
        self._model_name = (
            saved_model if isinstance(saved_model, str) and saved_model in self._catalog else "large-v3"
        )
        self._pure_tamil_enabled = bool(raw_cfg.get("pure_tamil_words", False))
        self._duplicate_suppress_seconds = _float_cfg(
            raw_cfg, "duplicate_suppress_seconds", 5.0, 0.0, 60.0
        )
        self._max_no_speech_prob = _float_cfg(raw_cfg, "max_no_speech_prob", 0.75, 0.0, 1.0)
        self._loanword_map = self._read_pure_tamil_file()

        self._chunks_processed = 0
        self._chunks_skipped_silence = 0
        self._last_inference_ms = 0.0
        self._last_chunk_seconds = MAX_CHUNK_SECONDS
        self._recent_latencies_ms: deque[float] = deque(maxlen=20)

    @property
    def is_switching(self) -> bool:
        return self._switching

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_model_loaded(self) -> bool:
        return self._transcriber is not None

    @property
    def manual_switch_count(self) -> int:
        return self._manual_switch_count

    def _read_config_file(self) -> dict:
        if self._config_path.exists():
            try:
                data = json.loads(self._config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as exc:
                logger.warning("Could not read %s: %s", self._config_path.name, exc)
        return {}

    def _save_config_file(self) -> None:
        with self._config_lock:
            try:
                existing = self._read_config_file()
                existing.pop("tanglish_cleanup", None)
                existing["model"] = self._model_name
                existing["pure_tamil_words"] = self._pure_tamil_enabled
                existing["duplicate_suppress_seconds"] = self._duplicate_suppress_seconds
                existing["max_no_speech_prob"] = self._max_no_speech_prob
                self._config_path.write_text(
                    json.dumps(existing, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.warning("Could not save %s: %s", self._config_path.name, exc)

    def _read_pure_tamil_file(self) -> dict[str, str | ContextLoanwordRule]:
        loanword_map: dict[str, str | ContextLoanwordRule] = {}
        if self._pure_tamil_path.exists():
            try:
                custom = json.loads(self._pure_tamil_path.read_text(encoding="utf-8"))
                if isinstance(custom, dict):
                    loanword_map = parse_loanword_map(custom)
            except Exception as exc:
                logger.warning("Could not read %s: %s", self._pure_tamil_path.name, exc)
        return loanword_map

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            # Single-worker executor serializes GPU inference so VRAM is never contended.
            self._executor = ThreadPoolExecutor(max_workers=1)
        return self._executor

    async def start(
        self,
        *,
        on_status_change: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        """Load the configured Model on the single-worker GPU executor."""
        if self._transcriber is not None and not self._switching:
            return
        async with self._switch_lock:
            if self._transcriber is not None:
                return
            self._switching = True
            self._target_model = self._model_name
            self._load_error = None
            if on_status_change is not None:
                await on_status_change("switching", self._model_name)
            try:
                executor = self._ensure_executor()
                source = self._catalog[self._model_name]["source"]
                logger.info(
                    "Loading faster-whisper model '%s' (%s, device=%s, compute_type=%s)...",
                    self._model_name,
                    source,
                    self._device,
                    self._compute_type,
                )
                loop = asyncio.get_running_loop()
                self._transcriber = await loop.run_in_executor(
                    executor,
                    lambda: self._model_loader(source, self._device, self._compute_type),
                )
                logger.info("Model loaded and ready for Tamil live captions.")
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Initial model '%s' load failed: %s", self._model_name, exc)
                raise
            finally:
                self._switching = False
                self._target_model = None
                if on_status_change is not None:
                    status = "ready" if self._transcriber is not None else "error"
                    await on_status_change(status, self._model_name)

    def shutdown(self) -> None:
        """Release executor and model reference cleanly (ADR 0001)."""
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._transcriber = None

    def caption_config(self) -> CaptionConfig:
        """Return an immutable snapshot of Caption repair and Hallucination guard settings."""
        return CaptionConfig(
            pure_tamil_words_enabled=self._pure_tamil_enabled,
            loanword_map=self._loanword_map,
            duplicate_suppress_seconds=self._duplicate_suppress_seconds,
            max_no_speech_prob=self._max_no_speech_prob,
        )

    def set_pure_tamil_words(self, enabled: bool) -> dict:
        """Toggle Pure-Tamil words and persist to config.json."""
        self._pure_tamil_enabled = bool(enabled)
        if self._pure_tamil_enabled:
            self._loanword_map = self._read_pure_tamil_file()
        self._save_config_file()
        logger.info("Pure-Tamil words set to %s.", self._pure_tamil_enabled)
        return self.operator_snapshot()

    def _swap_sync(self, target_model: str) -> None:
        prev_model = self._model_name
        new_source = self._catalog[target_model]["source"]
        logger.info(
            "Loading faster-whisper model '%s' (%s, device=%s, compute_type=%s)...",
            target_model,
            new_source,
            self._device,
            self._compute_type,
        )
        # Unload and collect before loading the next model so 4 GB VRAM is never contended.
        had_previous = self._transcriber is not None
        self._transcriber = None
        gc.collect()
        try:
            self._transcriber = self._model_loader(new_source, self._device, self._compute_type)
        except Exception as exc:
            logger.exception("Failed to load model '%s': %s", target_model, exc)
            self._load_error = str(exc)
            if had_previous:
                try:
                    prev_source = self._catalog[prev_model]["source"]
                    self._transcriber = self._model_loader(prev_source, self._device, self._compute_type)
                    self._load_error = None
                    logger.info("Restored previous model '%s' after switch failure.", prev_model)
                except Exception as restore_exc:
                    self._load_error = str(restore_exc)
                    logger.exception(
                        "Failed to restore previous model '%s': %s", prev_model, restore_exc
                    )
            raise

        self._load_error = None

        self._model_name = target_model
        self._recent_latencies_ms.clear()
        self._last_inference_ms = 0.0
        self._save_config_file()
        logger.info("Model '%s' loaded and ready for Tamil live captions.", target_model)

    async def switch_model(
        self,
        target_model: str,
        *,
        on_status_change: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> dict:
        """Hot-swap the active Model safely with concurrency lock and rollback."""
        if target_model not in self._catalog:
            raise UnsupportedModelError(
                f"Unsupported model '{target_model}'. Choose from: {', '.join(self._catalog)}"
            )
        if target_model == self._model_name and self._transcriber is not None and not self._switching:
            return self.operator_snapshot()
        if self._switch_lock.locked() or self._switching:
            raise ModelSwitchConflictError("Model switch already in progress.")

        async with self._switch_lock:
            self._manual_switch_count += 1
            self._switching = True
            self._target_model = target_model
            if on_status_change is not None:
                await on_status_change("switching", target_model)
            try:
                executor = self._ensure_executor()
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, self._swap_sync, target_model)
                return self.operator_snapshot()
            except Exception as exc:
                raise ModelSwitchFailedError(f"Model switch failed: {exc}") from exc
            finally:
                self._switching = False
                self._target_model = None
                if on_status_change is not None:
                    status = "ready" if self._transcriber is not None else "error"
                    await on_status_change(status, self._model_name)

    def _transcribe_sync(self, pending: PendingChunk) -> ChunkOutcome:
        if self._transcriber is None:
            return ChunkOutcome(
                caption="",
                skipped_silence=False,
                audio_seconds=max(0.1, pending.audio.size / SAMPLE_RATE),
            )
        t0 = time.perf_counter()
        outcome = transcribe_chunk(pending, self._transcriber, self.caption_config())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if outcome.skipped_silence:
            self._chunks_skipped_silence += 1
        else:
            self._chunks_processed += 1
            self._last_inference_ms = elapsed_ms
            self._last_chunk_seconds = outcome.audio_seconds
            self._recent_latencies_ms.append(elapsed_ms)
        return outcome

    async def transcribe(self, pending: PendingChunk) -> ChunkOutcome:
        """Transcribe a PendingChunk on the single-worker GPU executor."""
        executor = self._ensure_executor()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, self._transcribe_sync, pending)

    def operator_snapshot(self) -> dict:
        """Canonical Operator and Model state shared across HTTP and WebSocket interfaces."""
        models = [{"id": k, "label": v["label"]} for k, v in self._catalog.items()]
        return {
            "current_model": self._model_name,
            "current": self._model_name,
            "name": self._model_name,
            "device": self._device,
            "compute_type": self._compute_type,
            "switching": self._switching,
            "target_model": self._target_model,
            "model_loaded": self._transcriber is not None,
            "load_error": self._load_error,
            "pure_tamil_words": self._pure_tamil_enabled,
            "models": models,
            "available_models": models,
        }

    def pipeline_snapshot(self, *, active_sessions: int, buffer_seconds: float) -> dict:
        """Return runtime pipeline telemetry for /api/stats."""
        avg_ms = (
            sum(self._recent_latencies_ms) / len(self._recent_latencies_ms)
            if self._recent_latencies_ms
            else 0.0
        )
        rtf = (self._last_inference_ms / 1000.0) / self._last_chunk_seconds
        return {
            "active_sessions": active_sessions,
            "active_clients": active_sessions,
            "chunks_processed": self._chunks_processed,
            "chunks_skipped_silence": self._chunks_skipped_silence,
            "last_inference_ms": self._last_inference_ms,
            "avg_inference_ms": avg_ms,
            "realtime_factor": rtf,
            "buffer_seconds": buffer_seconds,
        }
