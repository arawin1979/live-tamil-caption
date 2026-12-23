"""In-process Audio-to-Caption streaming pipeline (stdlib + numpy only)."""

from __future__ import annotations

import re
from collections import deque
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
TOPIC_CONTEXT_SECONDS = 45.0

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
class ContextBranch:
    """Single topic branch matching keyword prefixes in current or recent captions."""

    keywords: tuple[str, ...]
    replace: str


@dataclass(frozen=True)
class ContextLoanwordRule:
    """Context-sensitive replacement rule for a polysemous loanword."""

    rules: tuple[ContextBranch, ...]
    default: str


LoanwordEntry = str | ContextLoanwordRule | Mapping[str, object]


def _coerce_context_rule(src: str, raw_rule: Mapping[str, object]) -> ContextLoanwordRule | None:
    raw_branches = raw_rule.get("rules", ())
    if not isinstance(raw_branches, Sequence) or isinstance(raw_branches, (str, bytes)):
        return None
    branches: list[ContextBranch] = []
    for item in raw_branches:
        if not isinstance(item, Mapping):
            continue
        raw_kws = item.get("keywords", ())
        rep = item.get("replace")
        if (
            not isinstance(raw_kws, Sequence)
            or isinstance(raw_kws, (str, bytes))
            or not isinstance(rep, str)
            or not rep.strip()
        ):
            continue
        kws = tuple(kw.strip() for kw in raw_kws if isinstance(kw, str) and kw.strip())
        if kws:
            branches.append(ContextBranch(keywords=kws, replace=rep.strip()))
    if not branches:
        return None
    raw_default = raw_rule.get("default", src)
    default_val = raw_default.strip() if isinstance(raw_default, str) and raw_default.strip() else src
    return ContextLoanwordRule(rules=tuple(branches), default=default_val)


def parse_loanword_map(raw: Mapping[str, object]) -> dict[str, str | ContextLoanwordRule]:
    """Parse raw JSON loanword entries into normalized strings and ContextLoanwordRules."""
    parsed: dict[str, str | ContextLoanwordRule] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        src = " ".join(k.split())
        if not src:
            continue
        if isinstance(v, str):
            dst = v.strip()
            if dst:
                parsed[src] = dst
        elif isinstance(v, ContextLoanwordRule):
            parsed[src] = v
        elif isinstance(v, Mapping):
            rule = _coerce_context_rule(src, v)
            if rule is not None:
                parsed[src] = rule
    return parsed


@dataclass(frozen=True)
class CaptionConfig:
    """Immutable caption-repair and hallucination-guard settings."""

    pure_tamil_words_enabled: bool = False
    loanword_map: Mapping[str, LoanwordEntry] = field(default_factory=dict)
    duplicate_suppress_seconds: float = 5.0
    max_no_speech_prob: float = 0.75


@dataclass(frozen=True)
class PendingChunk:
    """Cut audio chunk awaiting transcription."""

    audio: np.ndarray
    previous_text: str
    reset_previous_after: bool
    epoch: int
    context_text: str = ""


@dataclass(frozen=True)
class ChunkOutcome:
    """Result of transcribing and repairing one PendingChunk."""

    caption: str
    skipped_silence: bool
    audio_seconds: float


def _matches_context_source(source: str, exclude_src: str, keywords: tuple[str, ...]) -> bool:
    tokens = [
        tok
        for raw_tok in source.split()
        if (tok := _STRAY_EDGE_PUNCT_RE.sub("", raw_tok).strip()) and tok != exclude_src
    ]
    if not tokens:
        return False
    filtered_source = " ".join(tokens)
    for kw in keywords:
        if " " in kw:
            if kw in filtered_source:
                return True
        elif any(tok.startswith(kw) for tok in tokens):
            return True
    return False


def _resolve_context_replacement(
    src: str,
    rule: ContextLoanwordRule,
    current_caption: str,
    context_text: str,
    previous_text: str,
) -> str:
    sources: list[str] = [current_caption]
    if context_text:
        sources.extend(line.strip() for line in context_text.splitlines() if line.strip())
    if previous_text:
        sources.append(previous_text)

    for source in sources:
        for branch in rule.rules:
            if _matches_context_source(source, src, branch.keywords):
                return branch.replace
    return rule.default


def repair_caption(
    text: str,
    previous_text: str = "",
    *,
    loanword_map: Mapping[str, LoanwordEntry] | None = None,
    context_text: str = "",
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
        normalized_map = parse_loanword_map(loanword_map)
        direct_entries = sorted(
            ((src, dst) for src, dst in normalized_map.items() if isinstance(dst, str)),
            key=lambda kv: (len(kv[0].split()), len(kv[0])),
            reverse=True,
        )
        for src, dst in direct_entries:
            pattern = rf"(?<!\S){re.escape(src)}(?=[.,!?;:\s]|$)"
            cleaned = re.sub(pattern, dst, cleaned)

        context_entries = sorted(
            (
                (src, rule)
                for src, rule in normalized_map.items()
                if isinstance(rule, ContextLoanwordRule)
            ),
            key=lambda kv: (len(kv[0].split()), len(kv[0])),
            reverse=True,
        )
        for src, rule in context_entries:
            pattern = rf"(?<!\S){re.escape(src)}(?=[.,!?;:\s]|$)"
            if not re.search(pattern, cleaned):
                continue
            chosen = _resolve_context_replacement(src, rule, cleaned, context_text, previous_text)
            if chosen != src:
                cleaned = re.sub(pattern, chosen, cleaned)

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
        context_text=pending.context_text,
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
        self._recent_captions: deque[tuple[float, str]] = deque(maxlen=2)
        self._last_sent_text = ""
        self._last_sent_at = -1e9
        self._epoch = 0

    def _active_context_text(self, now: float | None) -> str:
        if now is not None:
            while self._recent_captions and (now - self._recent_captions[0][0]) > TOPIC_CONTEXT_SECONDS:
                self._recent_captions.popleft()
            return "\n".join(
                text
                for ts, text in reversed(self._recent_captions)
                if (now - ts) <= TOPIC_CONTEXT_SECONDS
            )
        return "\n".join(text for _ts, text in reversed(self._recent_captions))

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
        self._recent_captions.clear()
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

    def pop_ready_chunk(self, *, now: float | None = None) -> PendingChunk | None:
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
                context_text=self._active_context_text(now),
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
                context_text=self._active_context_text(now),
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

        while self._recent_captions and (now - self._recent_captions[0][0]) > TOPIC_CONTEXT_SECONDS:
            self._recent_captions.popleft()

        self._in_flight = False
        self._previous_text = "" if pending.reset_previous_after else outcome.caption
        if not outcome.caption:
            return ""

        if self._recent_captions and self._recent_captions[-1][1] == outcome.caption:
            self._recent_captions[-1] = (now, outcome.caption)
        else:
            self._recent_captions.append((now, outcome.caption))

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
        while (pending := self.pop_ready_chunk(now=now)) is not None:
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
