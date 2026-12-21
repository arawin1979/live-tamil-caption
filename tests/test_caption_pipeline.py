"""Unit tests for the Audio-to-Caption streaming pipeline (GPU-free)."""

from __future__ import annotations

import unittest

import numpy as np

from caption_pipeline import (
    MIN_FLUSH_SAMPLES,
    OVERLAP_SAMPLES,
    SAMPLE_RATE,
    SILENCE_FLUSH_SAMPLES,
    WINDOW_SAMPLES,
    CaptionConfig,
    CaptionStream,
    TranscriptSegment,
    repair_caption,
    transcribe_chunk,
)


def _pcm_bytes(amplitude: float, samples: int) -> bytes:
    arr = np.full(samples, amplitude, dtype=np.float32)
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    return pcm16.tobytes()


class TestCaptionPipeline(unittest.TestCase):
    def test_silence_gate_skips_transcriber(self) -> None:
        stream = CaptionStream()
        called = False

        def fake_transcriber(_audio: np.ndarray):
            nonlocal called
            called = True
            return [TranscriptSegment("வணக்கம்!")]

        stream.push_pcm16(_pcm_bytes(0.001, WINDOW_SAMPLES))
        pending = stream.pop_ready_chunk()
        self.assertIsNotNone(pending)
        outcome = transcribe_chunk(pending, fake_transcriber, CaptionConfig())
        self.assertFalse(called)
        self.assertTrue(outcome.skipped_silence)
        self.assertEqual(outcome.caption, "")

    def test_silence_flush_emits_tamil_caption(self) -> None:
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, int(0.6 * SAMPLE_RATE)))
        self.assertIsNone(stream.pop_ready_chunk())

        stream.push_pcm16(_pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES + 100))
        pending = stream.pop_ready_chunk()
        self.assertIsNotNone(pending)
        self.assertTrue(pending.reset_previous_after)

        def fake_transcriber(_audio: np.ndarray):
            return [TranscriptSegment("அவன் வீட்டுக்கு போனான்")]

        outcome = transcribe_chunk(pending, fake_transcriber, CaptionConfig())
        caption = stream.complete_chunk(pending, outcome, now=1.0)
        self.assertEqual(caption, "அவன் வீட்டுக்கு போனான்")
        self.assertEqual(stream.buffer_seconds, 0.0)

    def test_overlap_trim_and_spurious_overlap_flush_regression(self) -> None:
        stream = CaptionStream()
        # Push 3.0s of speech -> triggers max_window_flush, keeps 0.5s overlap
        stream.push_pcm16(_pcm_bytes(0.05, WINDOW_SAMPLES))
        pending1 = stream.pop_ready_chunk()
        self.assertIsNotNone(pending1)
        self.assertFalse(pending1.reset_previous_after)
        self.assertAlmostEqual(stream.buffer_seconds, OVERLAP_SAMPLES / SAMPLE_RATE, places=3)

        out1 = transcribe_chunk(
            pending1,
            lambda _a: [TranscriptSegment("அவன் வீட்டுக்கு போனான்")],
            CaptionConfig(),
        )
        self.assertEqual(stream.complete_chunk(pending1, out1, now=1.0), "அவன் வீட்டுக்கு போனான்")

        # Regression: 0.5s of pure silence after a max_window_flush must NOT spuriously flush
        # the retained 0.5s overlap tail without new speech.
        stream.push_pcm16(_pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES + 500))
        self.assertIsNone(stream.pop_ready_chunk())

        # Now push new speech reaching WINDOW_SAMPLES and verify overlap trim
        remaining = WINDOW_SAMPLES - int(stream.buffer_seconds * SAMPLE_RATE)
        stream.push_pcm16(_pcm_bytes(0.05, remaining))
        pending2 = stream.pop_ready_chunk()
        self.assertIsNotNone(pending2)
        out2 = transcribe_chunk(
            pending2,
            lambda _a: [TranscriptSegment("வீட்டுக்கு போனான் நேற்று")],
            CaptionConfig(),
        )
        self.assertEqual(stream.complete_chunk(pending2, out2, now=4.0), "நேற்று")

    def test_empty_intermediate_chunk_clears_previous_text(self) -> None:
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, WINDOW_SAMPLES))
        p1 = stream.pop_ready_chunk()
        out1 = transcribe_chunk(
            p1, lambda _a: [TranscriptSegment("அவன் வீட்டுக்கு போனான்")], CaptionConfig()
        )
        stream.complete_chunk(p1, out1, now=1.0)

        # Next max-window chunk returns empty (e.g. high no_speech_prob hallucination dropped)
        stream.push_pcm16(_pcm_bytes(0.05, WINDOW_SAMPLES - OVERLAP_SAMPLES))
        p2 = stream.pop_ready_chunk()
        out2 = transcribe_chunk(
            p2, lambda _a: [TranscriptSegment("வணக்கம்!", no_speech_prob=0.9)], CaptionConfig()
        )
        self.assertEqual(stream.complete_chunk(p2, out2, now=4.0), "")

        # Third chunk starts with "வீட்டுக்கு போனான்" legitimately; must NOT be trimmed by chunk 1
        stream.push_pcm16(_pcm_bytes(0.05, WINDOW_SAMPLES - OVERLAP_SAMPLES))
        p3 = stream.pop_ready_chunk()
        out3 = transcribe_chunk(
            p3, lambda _a: [TranscriptSegment("வீட்டுக்கு போனான்")], CaptionConfig()
        )
        self.assertEqual(stream.complete_chunk(p3, out3, now=7.0), "வீட்டுக்கு போனான்")

    def test_no_speech_prob_filters_hallucination_only(self) -> None:
        cfg = CaptionConfig(max_no_speech_prob=0.75)
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, MIN_FLUSH_SAMPLES))
        stream.push_pcm16(_pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES))
        pending = stream.pop_ready_chunk()

        out = transcribe_chunk(
            pending,
            lambda _a: [
                TranscriptSegment("வணக்கம்!", no_speech_prob=0.85),
                TranscriptSegment("நல்லா இருக்கீங்களா", no_speech_prob=0.10),
            ],
            cfg,
        )
        self.assertEqual(out.caption, "நல்லா இருக்கீங்களா")

    def test_repetition_collapse_and_pure_tamil_words(self) -> None:
        self.assertEqual(repair_caption("என்ன என்ன என்ன இது"), "என்ன இது")
        glossary = {"ஹாஸ்பிடல்": "மருத்துவமனை"}
        self.assertEqual(
            repair_caption("சாரி ஹாஸ்பிடல் போனேன்", pure_tamil_words=None),
            "சாரி ஹாஸ்பிடல் போனேன்",
        )
        self.assertEqual(
            repair_caption("சாரி ஹாஸ்பிடல் போனேன்", pure_tamil_words=glossary),
            "சாரி மருத்துவமனை போனேன்",
        )

    def test_duplicate_suppression_5s_window(self) -> None:
        stream = CaptionStream()
        cfg = CaptionConfig(duplicate_suppress_seconds=5.0)
        speech = _pcm_bytes(0.05, MIN_FLUSH_SAMPLES)
        silence = _pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES)

        stream.push_pcm16(speech)
        first = stream.process_pcm16_sync(
            silence, lambda _a: [TranscriptSegment("சரி")], cfg, now=10.0
        )
        stream.push_pcm16(speech)
        blocked = stream.process_pcm16_sync(
            silence, lambda _a: [TranscriptSegment("சரி")], cfg, now=13.0
        )
        stream.push_pcm16(speech)
        allowed = stream.process_pcm16_sync(
            silence, lambda _a: [TranscriptSegment("சரி")], cfg, now=15.5
        )
        self.assertEqual(first, ["சரி"])
        self.assertEqual(blocked, [])
        self.assertEqual(allowed, ["சரி"])

    def test_reset_discards_in_flight_stale_chunk(self) -> None:
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, WINDOW_SAMPLES))
        pending = stream.pop_ready_chunk()
        self.assertTrue(stream.in_flight)

        stream.reset()
        self.assertFalse(stream.in_flight)
        out = transcribe_chunk(pending, lambda _a: [TranscriptSegment("பழைய வரி")], CaptionConfig())
        self.assertEqual(stream.complete_chunk(pending, out, now=2.0), "")


if __name__ == "__main__":
    unittest.main()
