"""In-process Audio-to-Caption streaming pipeline (stdlib + numpy only)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

# Audio & rolling buffer constants (ADR 0001)
SAMPLE_RATE = 16000
MAX_CHUNK_SECONDS = 3.0
MIN_FLUSH_SECONDS = 0.9
SILENCE_FLUSH_SECONDS = 0.38
OVERLAP_SECONDS = 0.5
MAX_BUFFER_SECONDS = 8.0
SPEECH_RMS_THRESHOLD = 0.006
SILENCE_GATE_RMS = 0.003
CONFIDENT_LOGPROB_THRESHOLD = -0.70

MAX_CHUNK_SAMPLES = int(MAX_CHUNK_SECONDS * SAMPLE_RATE)
MIN_FLUSH_SAMPLES = int(MIN_FLUSH_SECONDS * SAMPLE_RATE)
SILENCE_FLUSH_SAMPLES = int(SILENCE_FLUSH_SECONDS * SAMPLE_RATE)
OVERLAP_SAMPLES = int(OVERLAP_SECONDS * SAMPLE_RATE)
MAX_BUFFER_SAMPLES = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)

_REPEAT_TOKEN_RE = re.compile(r"(?<!\S)(\S+)(?:\s+\1){2,}(?!\S)")
_STRAY_EDGE_PUNCT_RE = re.compile(r"^[\s.,!?;:\-–—…\"']+|[\s.,!?;:\-–—…\"']+$")
_STOCK_HALLUCINATIONS = frozenset({"வணக்கம்", "நன்றி"})


@dataclass(frozen=True)
class DecodedPhrase:
    """Single decoded phrase returned across the transcription seam."""

    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = -0.80


Transcriber = Callable[[np.ndarray], Sequence[DecodedPhrase]]


@dataclass(frozen=True)
class CaptionConfig:
    """Immutable caption-repair and hallucination-guard settings."""

    pure_tamil_words_enabled: bool = False
    loanword_map: Mapping[str, str] = field(default_factory=dict)
    duplicate_suppress_seconds: float = 5.0
    max_no_speech_prob: float = 0.75


@dataclass(frozen=True)
class PendingChunk:
    """Cut audio chunk awaiting transcription."""

    audio: np.ndarray
    previous_text: str
    reset_previous_after: bool
    epoch: int


@dataclass(frozen=True)
class ChunkOutcome:
    """Result of transcribing and repairing one PendingChunk."""

    caption: str
    skipped_silence: bool
    audio_seconds: float


def repair_caption(
    text: str,
    previous_text: str = "",
    *,
    loanword_map: Mapping[str, str] | None = None,
) -> str:
    """Apply always-on repetition collapse + overlap trim and optional pure-Tamil words."""
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""

    # 1. Repetition collapse (always on): collapse 3+ consecutive repeated tokens
    cleaned = _REPEAT_TOKEN_RE.sub(r"\1", cleaned)

    # 2. Pure-Tamil words (optional): normalize English loanwords using Loanword map
    if loanword_map:
        for src, dst in loanword_map.items():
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


def _is_hallucination_phrase(phrase: DecodedPhrase, max_no_speech_prob: float) -> bool:
    if phrase.no_speech_prob <= max_no_speech_prob:
        return False
    normalized = _STRAY_EDGE_PUNCT_RE.sub("", phrase.text).strip()
    if normalized in _STOCK_HALLUCINATIONS:
        return True
    return phrase.avg_logprob < CONFIDENT_LOGPROB_THRESHOLD


def transcribe_chunk(
    pending: PendingChunk,
    transcriber: Transcriber,
    config: CaptionConfig,
) -> ChunkOutcome:
    """Run RMS silence gate, injected transcriber, no_speech_prob filter, and repair."""
    audio_seconds = max(0.1, pending.audio.size / SAMPLE_RATE)
    if (
        pending.audio.size == 0
        or float(np.sqrt(np.mean(np.square(pending.audio)))) < SILENCE_GATE_RMS
    ):
        return ChunkOutcome(
            caption="",
            skipped_silence=True,
            audio_seconds=audio_seconds,
        )

    phrases = transcriber(pending.audio)
    parts = [
        phrase.text.strip()
        for phrase in phrases
        if phrase.text
        and phrase.text.strip()
        and not _is_hallucination_phrase(phrase, config.max_no_speech_prob)
    ]
    raw_text = " ".join(parts).strip()
    if not raw_text:
        return ChunkOutcome(
            caption="",
            skipped_silence=False,
            audio_seconds=audio_seconds,
        )

    active_loanword_map = config.loanword_map if config.pure_tamil_words_enabled else None
    caption = repair_caption(
        raw_text,
        pending.previous_text,
        loanword_map=active_loanword_map,
    )
    return ChunkOutcome(
        caption=caption,
        skipped_silence=False,
        audio_seconds=audio_seconds,
    )


class CaptionStream:
    """Stateful per-Viewer PCM buffer, chunk cutter, overlap tracker, and duplicate guard."""

    def __init__(self) -> None:
        self._buffer = np.empty(0, dtype=np.float32)
        self._had_speech = False
        self._had_audible_since_cut = False
        self._silence_samples = 0
        self._in_flight = False
        self._previous_text = ""
        self._last_sent_text = ""
        self._last_sent_at = -1e9
        self._epoch = 0

    @property
    def buffer_seconds(self) -> float:
        return self._buffer.size / SAMPLE_RATE

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    def reset(self) -> None:
        """Clear buffered audio, overlap state, and invalidate any in-flight chunk."""
        self._buffer = np.empty(0, dtype=np.float32)
        self._had_speech = False
        self._had_audible_since_cut = False
        self._silence_samples = 0
        self._in_flight = False
        self._previous_text = ""
        self._last_sent_text = ""
        self._last_sent_at = -1e9
        self._epoch += 1

    def push_pcm16(self, data: bytes) -> None:
        """Append 16-bit little-endian mono PCM bytes and update speech/silence state."""
        usable_len = len(data) - (len(data) % 2)
        if usable_len <= 0:
            return

        pcm = np.frombuffer(data[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
        self._buffer = np.concatenate((self._buffer, pcm))

        pkt_rms = float(np.sqrt(np.mean(np.square(pcm))))
        if pkt_rms >= SILENCE_GATE_RMS:
            self._had_audible_since_cut = True
        if pkt_rms >= SPEECH_RMS_THRESHOLD:
            self._had_speech = True
            self._silence_samples = 0
        elif self._had_speech:
            self._silence_samples += pcm.size

        if self._buffer.size > MAX_BUFFER_SAMPLES:
            self._buffer = self._buffer[-MAX_BUFFER_SAMPLES:]

    def pop_ready_chunk(self) -> PendingChunk | None:
        """Cut the next silence-flushed or overlap-preserving chunk if ready and idle."""
        if self._in_flight:
            return None

        # If a 3.0s cut was followed only by silence (no audible trailing speech),
        # discard the retained 0.5s overlap so it neither re-flushes nor pollutes future speech.
        if (
            self._had_speech
            and not self._had_audible_since_cut
            and self._silence_samples >= SILENCE_FLUSH_SAMPLES
        ):
            self._buffer = np.empty(0, dtype=np.float32)
            self._had_speech = False
            self._silence_samples = 0
            self._previous_text = ""
            return None

        pause_cut = (
            self._had_speech
            and self._had_audible_since_cut
            and self._buffer.size >= MIN_FLUSH_SAMPLES
            and self._silence_samples >= SILENCE_FLUSH_SAMPLES
        )
        max_chunk_cut = self._buffer.size >= MAX_CHUNK_SAMPLES

        if pause_cut:
            chunk = self._buffer.copy()
            self._buffer = np.empty(0, dtype=np.float32)
            self._had_speech = False
            self._had_audible_since_cut = False
            self._silence_samples = 0
            self._in_flight = True
            return PendingChunk(
                audio=chunk,
                previous_text=self._previous_text,
                reset_previous_after=True,
                epoch=self._epoch,
            )

        if max_chunk_cut:
            chunk = self._buffer[:MAX_CHUNK_SAMPLES].copy()
            self._buffer = self._buffer[MAX_CHUNK_SAMPLES - OVERLAP_SAMPLES :]
            # Keep _had_speech active so soft trailing sentence endings still flush on pause,
            # while requiring at least one audible post-cut packet before flushing.
            self._had_audible_since_cut = False
            self._silence_samples = 0
            self._in_flight = True
            return PendingChunk(
                audio=chunk,
                previous_text=self._previous_text,
                reset_previous_after=False,
                epoch=self._epoch,
            )

        return None

    def complete_chunk(
        self,
        pending: PendingChunk,
        outcome: ChunkOutcome,
        *,
        now: float,
        duplicate_suppress_seconds: float = 5.0,
    ) -> str:
        """Apply chunk outcome to overlap/duplicate state and return caption to emit."""
        if pending.epoch != self._epoch:
            return ""

        self._in_flight = False
        self._previous_text = "" if pending.reset_previous_after else outcome.caption
        if not outcome.caption:
            return ""

        if (
            outcome.caption == self._last_sent_text
            and (now - self._last_sent_at) < duplicate_suppress_seconds
        ):
            return ""

        self._last_sent_text = outcome.caption
        self._last_sent_at = now
        return outcome.caption

    def abort_chunk(self, pending: PendingChunk) -> None:
        """Release in-flight lock if transcription failed on the current epoch."""
        if pending.epoch == self._epoch:
            self._in_flight = False

    def process_pcm16_sync(
        self,
        data: bytes,
        transcriber: Transcriber,
        config: CaptionConfig,
        *,
        now: float,
    ) -> list[str]:
        """Synchronous helper for offline evaluation and tests."""
        self.push_pcm16(data)
        emitted: list[str] = []
        while (pending := self.pop_ready_chunk()) is not None:
            outcome = transcribe_chunk(pending, transcriber, config)
            caption = self.complete_chunk(
                pending,
                outcome,
                now=now,
                duplicate_suppress_seconds=config.duplicate_suppress_seconds,
            )
            if caption:
                emitted.append(caption)
        return emitted
