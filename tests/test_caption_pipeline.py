"""Unit tests for the Audio-to-Caption streaming pipeline (GPU-free)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from caption_pipeline import (
    MAX_CHUNK_SAMPLES,
    MIN_FLUSH_SAMPLES,
    OVERLAP_SAMPLES,
    SAMPLE_RATE,
    SILENCE_FLUSH_SAMPLES,
    TOPIC_CONTEXT_SECONDS,
    CaptionConfig,
    CaptionStream,
    ContextLoanwordRule,
    DecodedPhrase,
    parse_loanword_map,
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
            return [DecodedPhrase("வணக்கம்!")]

        stream.push_pcm16(_pcm_bytes(0.001, MAX_CHUNK_SAMPLES))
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
            return [DecodedPhrase("அவன் வீட்டுக்கு போனான்")]

        outcome = transcribe_chunk(pending, fake_transcriber, CaptionConfig())
        caption = stream.complete_chunk(pending, outcome, now=1.0)
        self.assertEqual(caption, "அவன் வீட்டுக்கு போனான்")
        self.assertEqual(stream.buffer_seconds, 0.0)

    def test_overlap_trim_and_spurious_overlap_flush_regression(self) -> None:
        stream = CaptionStream()
        # Push 3.0s of speech -> triggers max_chunk_cut, keeps 0.5s overlap
        stream.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES))
        pending1 = stream.pop_ready_chunk()
        self.assertIsNotNone(pending1)
        self.assertFalse(pending1.reset_previous_after)
        self.assertAlmostEqual(stream.buffer_seconds, OVERLAP_SAMPLES / SAMPLE_RATE, places=3)

        out1 = transcribe_chunk(
            pending1,
            lambda _a: [DecodedPhrase("அவன் வீட்டுக்கு போனான்")],
            CaptionConfig(),
        )
        self.assertEqual(stream.complete_chunk(pending1, out1, now=1.0), "அவன் வீட்டுக்கு போனான்")

        # Continuous speech (no 0.38s silence gap) reaches MAX_CHUNK_SAMPLES and trims overlap
        remaining = MAX_CHUNK_SAMPLES - int(stream.buffer_seconds * SAMPLE_RATE)
        stream.push_pcm16(_pcm_bytes(0.05, remaining))
        pending2 = stream.pop_ready_chunk()
        self.assertIsNotNone(pending2)
        out2 = transcribe_chunk(
            pending2,
            lambda _a: [DecodedPhrase("வீட்டுக்கு போனான் நேற்று")],
            CaptionConfig(),
        )
        self.assertEqual(stream.complete_chunk(pending2, out2, now=4.0), "நேற்று")

    def test_empty_intermediate_chunk_clears_previous_text(self) -> None:
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES))
        p1 = stream.pop_ready_chunk()
        out1 = transcribe_chunk(
            p1, lambda _a: [DecodedPhrase("அவன் வீட்டுக்கு போனான்")], CaptionConfig()
        )
        stream.complete_chunk(p1, out1, now=1.0)

        # Next max-chunk cut returns empty (e.g. high no_speech_prob hallucination dropped)
        stream.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES - OVERLAP_SAMPLES))
        p2 = stream.pop_ready_chunk()
        out2 = transcribe_chunk(
            p2, lambda _a: [DecodedPhrase("வணக்கம்!", no_speech_prob=0.9)], CaptionConfig()
        )
        self.assertEqual(stream.complete_chunk(p2, out2, now=4.0), "")

        # Third chunk starts with "வீட்டுக்கு போனான்" legitimately; must NOT be trimmed by chunk 1
        stream.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES - OVERLAP_SAMPLES))
        p3 = stream.pop_ready_chunk()
        out3 = transcribe_chunk(
            p3, lambda _a: [DecodedPhrase("வீட்டுக்கு போனான்")], CaptionConfig()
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
                DecodedPhrase("வணக்கம்!", no_speech_prob=0.85),
                DecodedPhrase("நல்லா இருக்கீங்களா", no_speech_prob=0.10),
            ],
            cfg,
        )
        self.assertEqual(out.caption, "நல்லா இருக்கீங்களா")

    def test_repetition_collapse_and_pure_tamil_words(self) -> None:
        self.assertEqual(repair_caption("என்ன என்ன என்ன இது"), "என்ன இது")
        loanword_map = {"ஹாஸ்பிடல்": "மருத்துவமனை"}
        self.assertEqual(
            repair_caption("சாரி ஹாஸ்பிடல் போனேன்", loanword_map=None),
            "சாரி ஹாஸ்பிடல் போனேன்",
        )
        self.assertEqual(
            repair_caption("சாரி ஹாஸ்பிடல் போனேன்", loanword_map=loanword_map),
            "சாரி மருத்துவமனை போனேன்",
        )

    def test_duplicate_suppression_5s_window(self) -> None:
        stream = CaptionStream()
        cfg = CaptionConfig(duplicate_suppress_seconds=5.0)
        speech = _pcm_bytes(0.05, MIN_FLUSH_SAMPLES)
        silence = _pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES)

        stream.push_pcm16(speech)
        first = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("சரி")], cfg, now=10.0
        )
        stream.push_pcm16(speech)
        blocked = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("சரி")], cfg, now=13.0
        )
        stream.push_pcm16(speech)
        allowed = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("சரி")], cfg, now=15.5
        )
        self.assertEqual(first, ["சரி"])
        self.assertEqual(blocked, [])
        self.assertEqual(allowed, ["சரி"])

    def test_reset_discards_in_flight_stale_chunk(self) -> None:
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES))
        pending = stream.pop_ready_chunk()
        self.assertTrue(stream.in_flight)

        stream.reset()
        self.assertFalse(stream.in_flight)
        out = transcribe_chunk(pending, lambda _a: [DecodedPhrase("பழைய வரி")], CaptionConfig())
        self.assertEqual(stream.complete_chunk(pending, out, now=2.0), "")

    def test_soft_trailing_speech_after_max_chunk_cut_flushes_on_pause(self) -> None:
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES))
        p1 = stream.pop_ready_chunk()
        self.assertIsNotNone(p1)
        out1 = transcribe_chunk(p1, lambda _a: [DecodedPhrase("முதல் பகுதி")], CaptionConfig())
        self.assertEqual(stream.complete_chunk(p1, out1, now=1.0), "முதல் பகுதி")

        # Softer trailing syllables (0.0045 RMS) + 0.4s pause must flush via pause_cut
        stream.push_pcm16(_pcm_bytes(0.0045, int(0.45 * SAMPLE_RATE)))
        stream.push_pcm16(_pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES + 200))
        p2 = stream.pop_ready_chunk()
        self.assertIsNotNone(p2)
        self.assertTrue(p2.reset_previous_after)
        out2 = transcribe_chunk(p2, lambda _a: [DecodedPhrase("முடிவு")], CaptionConfig())
        self.assertEqual(stream.complete_chunk(p2, out2, now=2.5), "முடிவு")
        self.assertEqual(stream.buffer_seconds, 0.0)

        # Pure silence after a 3.0s cut must NOT re-flush the 0.5s overlap and must clear it
        stream2 = CaptionStream()
        stream2.push_pcm16(_pcm_bytes(0.05, MAX_CHUNK_SAMPLES))
        q1 = stream2.pop_ready_chunk()
        self.assertIsNotNone(q1)
        stream2.complete_chunk(
            q1,
            transcribe_chunk(q1, lambda _a: [DecodedPhrase("முதல் பகுதி")], CaptionConfig()),
            now=1.0,
        )
        stream2.push_pcm16(_pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES + 200))
        self.assertIsNone(stream2.pop_ready_chunk())
        self.assertEqual(stream2.buffer_seconds, 0.0)

    def test_confident_dialogue_over_bgm_survives_high_no_speech_prob(self) -> None:
        cfg = CaptionConfig(max_no_speech_prob=0.75)
        stream = CaptionStream()
        stream.push_pcm16(_pcm_bytes(0.05, MIN_FLUSH_SAMPLES))
        stream.push_pcm16(_pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES))
        pending = stream.pop_ready_chunk()
        self.assertIsNotNone(pending)

        out = transcribe_chunk(
            pending,
            lambda _a: [
                DecodedPhrase("வணக்கம்!", no_speech_prob=0.85, avg_logprob=-0.25),
                DecodedPhrase("சத்தம்", no_speech_prob=0.85, avg_logprob=-0.95),
                DecodedPhrase("அம்மா இங்கே வாங்க", no_speech_prob=0.82, avg_logprob=-0.35),
            ],
            cfg,
        )
        self.assertEqual(out.caption, "அம்மா இங்கே வாங்க")

    def test_pure_tamil_words_json_file_entries(self) -> None:
        loanword_path = Path(__file__).resolve().parent.parent / "pure_tamil_words.json"
        raw_text = loanword_path.read_text(encoding="utf-8")

        def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
            out: dict[str, object] = {}
            for k, v in pairs:
                self.assertNotIn(k, out, f"Duplicate JSON key: {k}")
                out[k] = v
            return out

        raw_map = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys)
        loanword_map = parse_loanword_map(raw_map)
        self.assertEqual(len(loanword_map), 360)
        self.assertEqual(len(raw_map), len(loanword_map))
        self.assertTrue(
            all(
                isinstance(k, str)
                and k.strip()
                and isinstance(v, (str, ContextLoanwordRule))
                for k, v in loanword_map.items()
            )
        )
        self.assertEqual(
            repair_caption(
                "ஹஸ்பண்ட் வைஃப் ரெட் பிளேட் பௌல் ஸ்ட்ரைட்டா லெஃப்ட் ரைட் ஒயிட் கிரீன் யெல்லோ",
                loanword_map=loanword_map,
            ),
            "கணவர் மனைவி சிவப்பு தட்டு கிண்ணம் நேராக இடது வலது வெள்ளை பச்சை மஞ்சள்",
        )
        self.assertEqual(
            repair_caption(
                "ரெஸ்டாரண்ட் ஃபுட் சப்போர்ட் பிரேக்ஃபாஸ்ட் மீல்ஸ் டின்னர் காலேஜ்",
                loanword_map=loanword_map,
            ),
            "உணவகம் உணவு ஆதரவு காலை உணவு மதிய உணவு இரவு உணவு கல்லூரி",
        )
        self.assertEqual(
            repair_caption(
                "ரெஸ்டாரன்ட் புட் பிரேக்பாஸ்ட் ப்ரேக்பாஸ்ட்",
                loanword_map=loanword_map,
            ),
            "உணவகம் உணவு காலை உணவு காலை உணவு",
        )
        self.assertEqual(
            repair_caption(
                "லஞ்ச் ஸ்நாக்ஸ் வாட்டர் ஸ்பூன் கிச்சன் ரூம் பெட்ரூம் டேபிள் டோர் விண்டோ",
                loanword_map=loanword_map,
            ),
            "மதிய உணவு சிற்றுண்டி தண்ணீர் கரண்டி சமையலறை அறை படுக்கையறை மேசை கதவு ஜன்னல்",
        )
        self.assertEqual(
            repair_caption(
                "ஸ்கூல் பேரண்ட்ஸ் ரிலேட்டிவ்ஸ் ஃப்ரெண்ட்ஸ் ஷாப் மார்க்கெட் டாக்டர் மெடிசின் டேப்லெட் ட்ரீட்மென்ட் ஃபீவர் பெயின்",
                loanword_map=loanword_map,
            ),
            "பள்ளி பெற்றோர் உறவினர்கள் நண்பர்கள் கடை சந்தை மருத்துவர் மருந்து மாத்திரை சிகிச்சை காய்ச்சல் வலி",
        )
        self.assertEqual(
            repair_caption(
                "ப்ளூ பிளாக் பிங்க் பிரவுன் மார்னிங் ஈவினிங் நைட் டைம் லேட்டா ஹெல்ப் டவுட் மிஸ்டேக் ரீசன் டெசிஷன் பர்மிஷன் இம்பார்ட்டன்ட் ரெடி கரெக்ட் தேங்க்ஸ் ப்ளீஸ்",
                loanword_map=loanword_map,
            ),
            "நீலம் கருப்பு இளஞ்சிவப்பு பழுப்பு காலை மாலை இரவு நேரம் தாமதமாக உதவி சந்தேகம் தவறு காரணம் முடிவு அனுமதி முக்கியம் தயார் சரி நன்றி தயவுசெய்து",
        )
        # Option 1: Multi-word phrase matching (longest-phrase-first)
        self.assertEqual(
            repair_caption("ஃபுட் ஆர்டர் பண்ணு", loanword_map=loanword_map),
            "உணவு வரவழை",
        )
        self.assertEqual(
            repair_caption("டின்னர் ஆர்டர் பண்ணேன்", loanword_map=loanword_map),
            "இரவு உணவு வரவழைத்தேன்",
        )
        self.assertEqual(
            repair_caption("கோர்ட் ஆர்டர் வந்தது", loanword_map=loanword_map),
            "நீதிமன்ற உத்தரவு வந்தது",
        )
        self.assertEqual(
            repair_caption("ஆர்டர் போட்டாங்க", loanword_map=loanword_map),
            "உத்தரவு போட்டார்கள்",
        )
        self.assertEqual(
            repair_caption("ஆர்டரா வை", loanword_map=loanword_map),
            "வரிசையாக வை",
        )
        self.assertEqual(
            repair_caption("வெயிட் பண்ணுங்க கால் பண்ணு போன் கால்", loanword_map=loanword_map),
            "காத்திருங்கள் அழை தொலைபேசி அழைப்பு",
        )
        self.assertEqual(
            repair_caption(
                "கேஷுவலா சொன்னேன் கேஷுவல் பேச்சு கேஜுவலா கேஸுவல்",
                loanword_map=loanword_map,
            ),
            "சாதாரணமாக சொன்னேன் சாதாரண பேச்சு சாதாரணமாக சாதாரண",
        )
        # Option 2: Same-caption context disambiguation + fallback
        self.assertEqual(
            repair_caption("ரெஸ்டாரண்ட்ல ஆர்டர் வந்தாச்சு", loanword_map=loanword_map),
            "ரெஸ்டாரண்ட்ல பதிவு வந்தாச்சு",
        )
        self.assertEqual(
            repair_caption("கோர்ட்ல ஆர்டர் வந்தது", loanword_map=loanword_map),
            "கோர்ட்ல உத்தரவு வந்தது",
        )
        self.assertEqual(
            repair_caption("ஆபீஸ்ல ஆர்டர் வந்தது", loanword_map=loanword_map),
            "ஆபீஸ்ல உத்தரவு வந்தது",
        )
        self.assertEqual(
            repair_caption("நம்பர் ஆர்டர் பாரு", loanword_map=loanword_map),
            "நம்பர் வரிசை பாரு",
        )
        self.assertEqual(
            repair_caption("ஆர்டர் வந்தாச்சு", loanword_map=loanword_map),
            "ஆர்டர் வந்தாச்சு",
        )
        # Native Tamil words and excluded homographs must stay untouched
        self.assertEqual(
            repair_caption(
                "எல்லோரும் புட்டு வைப்பது சரி சாரி சேர் கால் வெயிட் எண்டு மாமா மாம்பழம் போர் மணி அவர்",
                loanword_map=loanword_map,
            ),
            "எல்லோரும் புட்டு வைப்பது சரி சாரி சேர் கால் வெயிட் எண்டு மாமா மாம்பழம் போர் மணி அவர்",
        )
        self.assertEqual(
            repair_caption(
                "மாம் டாட் ஸ்டார்ட் பண்ணலாம் எண்ட் ஆச்சு என்கொயரி கன்பியூஸ் பண்ணாத சிச்சுவேஷன்ல எண்ட்",
                loanword_map=loanword_map,
            ),
            "அம்மா அப்பா தொடங்கலாம் முடிந்தது விசாரணை குழப்பாதே சூழ்நிலையில் முடிவு",
        )
        # Plan entries
        self.assertEqual(
            repair_caption(
                "பிளான் ப்ளான் பண்ணலாம் பிளான் பண்ணுங்க பிளானிங்",
                loanword_map=loanword_map,
            ),
            "திட்டம் திட்டமிடலாம் திட்டமிடுங்கள் திட்டமிடல்",
        )
        # Group A: Everyday actions & conversation
        self.assertEqual(
            repair_caption(
                "கேன்சல் ஆயிடுச்சு கன்ஃபார்ம் பண்ணு ட்ரை பண்ணுங்க சேஞ்ச் பண்ணு ஐடியா பிராமிஸ் சீக்ரெட் டீடெய்ல்ஸ் நியூஸ் மேட்டர்",
                loanword_map=loanword_map,
            ),
            "ரத்தானது உறுதிப்படுத்து முயற்சி செய்யுங்கள் மாற்று யோசனை சத்தியம் ரகசியம் விவரங்கள் செய்தி விஷயம்",
        )
        # Group B: Feelings & reactions
        self.assertEqual(
            repair_caption(
                "ஹேப்பியா ஷாக் ஆயிட்டேன் சீரியஸா கேர்ஃபுல்லா சேஃபா டயர்டா பிஸியா போர் அடிக்குது ஃபீல் பண்ணாத",
                loanword_map=loanword_map,
            ),
            "மகிழ்ச்சியாக அதிர்ச்சியாகிவிட்டேன் தீவிரமாக கவனமாக பாதுகாப்பாக சோர்வாக வேலையாக சலிப்பாக இருக்கிறது வருத்தப்படாதே",
        )
        # Group C: Time, travel & work (including context-sensitive வீக்)
        self.assertEqual(
            repair_caption(
                "ஆஃப்டர்நூன் நெக்ஸ்ட் வீக் மந்த் இயர் லீவ் ட்ரிப் டூர் டிராஃபிக் ரோடு ஸ்ட்ரீட் ஏரியா வில்லேஜ் வொர்க் மீட்டிங் சேலரி லோன் பிரைஸ்",
                loanword_map=loanword_map,
            ),
            "மதியம் அடுத்த வாரம் மாதம் வருடம் விடுமுறை பயணம் சுற்றுலா போக்குவரத்து நெரிசல் சாலை தெரு பகுதி கிராமம் வேலை கூட்டம் சம்பளம் கடன் விலை",
        )
        self.assertEqual(
            repair_caption("வீக்", loanword_map=loanword_map),
            "வாரம்",
        )
        self.assertEqual(
            repair_caption("உடம்பு வீக்", loanword_map=loanword_map),
            "உடம்பு பலவீனம்",
        )
        # Group D: Family events & household
        self.assertEqual(
            repair_caption(
                "மேரேஜ் பர்த்டே ஃபங்ஷன் கெஸ்ட் நெய்பர்ஸ் பிரதர் சிஸ்டர் கிஃப்ட் டிரஸ் மெசேஜ் பாக்ஸ் மில்க் சுகர் சால்ட் ஆயில் வெஜிடபிள்ஸ் ஃப்ரூட்ஸ்",
                loanword_map=loanword_map,
            ),
            "திருமணம் பிறந்தநாள் விழா விருந்தினர் அண்டை வீட்டார் சகோதரர் சகோதரி பரிசு உடை தகவல் பெட்டி பால் சர்க்கரை உப்பு எண்ணெய் காய்கறிகள் பழங்கள்",
        )
        # Court & Divorce
        self.assertEqual(
            repair_caption(
                "கோர்ட் டைவர்ஸ் டிவோர்ஸ்",
                loanword_map=loanword_map,
            ),
            "நீதிமன்றம் விவாகரத்து விவாகரத்து",
        )
        # Second (time vs ordinal)
        self.assertEqual(
            repair_caption(
                "ஒரு செகண்ட் ஒன் செகண்ட் செகண்ட்ஸ்",
                loanword_map=loanword_map,
            ),
            "ஒரு வினாடி ஒரு வினாடி வினாடிகள்",
        )
        self.assertEqual(
            repair_caption("செகண்ட் டைம்", loanword_map=loanword_map),
            "இரண்டாவது முறை",
        )
        self.assertEqual(
            repair_caption("செகண்ட் மாடி", loanword_map=loanword_map),
            "இரண்டாவது மாடி",
        )
        # Hour (homograph-safe phrases for அவர்)
        self.assertEqual(
            repair_caption(
                "ஹவர் ஒன் அவர் ஹாஃப் அன் அவர் டூ அவர்ஸ் ரெண்டு ஹவர்",
                loanword_map=loanword_map,
            ),
            "மணி நேரம் ஒரு மணி நேரம் அரை மணி நேரம் இரண்டு மணி நேரம் இரண்டு மணி நேரம்",
        )
        self.assertEqual(
            repair_caption("அவர் வந்தார்", loanword_map=loanword_map),
            "அவர் வந்தார்",
        )
        # Minute
        self.assertEqual(
            repair_caption(
                "மினிட் மினிட்ஸ் ஒன் மினிட் ஃபைவ் மினிட்ஸ் டென் மினிட்ஸ்",
                loanword_map=loanword_map,
            ),
            "நிமிடம் நிமிடங்கள் ஒரு நிமிடம் ஐந்து நிமிடங்கள் பத்து நிமிடங்கள்",
        )

    def test_session_context_disambiguates_across_pauses_and_resets(self) -> None:
        loanword_path = Path(__file__).resolve().parent.parent / "pure_tamil_words.json"
        loanword_map = parse_loanword_map(json.loads(loanword_path.read_text(encoding="utf-8")))
        cfg = CaptionConfig(pure_tamil_words_enabled=True, loanword_map=loanword_map)
        stream = CaptionStream()
        speech = _pcm_bytes(0.05, MIN_FLUSH_SAMPLES)
        silence = _pcm_bytes(0.0, SILENCE_FLUSH_SAMPLES)

        stream.push_pcm16(speech)
        first = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("ரெஸ்டாரண்ட் போலாம்")], cfg, now=1.0
        )
        self.assertEqual(first, ["உணவகம் போலாம்"])

        # After pause, standalone "ஆர்டர்" uses previous caption's food context
        stream.push_pcm16(speech)
        second = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("ஆர்டர் வந்தாச்சா")], cfg, now=4.0
        )
        self.assertEqual(second, ["பதிவு வந்தாச்சா"])

        # Current caption's legal keyword overrides previous food context
        stream.push_pcm16(speech)
        third = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("கோர்ட்ல ஆர்டர் வந்தது")], cfg, now=7.0
        )
        self.assertEqual(third, ["கோர்ட்ல உத்தரவு வந்தது"])

        # After > 45s of silence, stale topic context expires
        stream.push_pcm16(speech)
        expired = stream.process_pcm16_sync(
            silence,
            lambda _a: [DecodedPhrase("ஆர்டர் வந்தாச்சு")],
            cfg,
            now=7.0 + TOPIC_CONTEXT_SECONDS + 1.0,
        )
        self.assertEqual(expired, ["ஆர்டர் வந்தாச்சு"])

        # Re-establish food context, verify within 45s, then clear via session reset
        stream.push_pcm16(speech)
        stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("ரெஸ்டாரண்ட் போலாம்")], cfg, now=60.0
        )
        stream.push_pcm16(speech)
        active = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("ஆர்டர் வந்தாச்சா")], cfg, now=70.0
        )
        self.assertEqual(active, ["பதிவு வந்தாச்சா"])

        # Session reset clears previous topic context
        stream.reset()
        stream.push_pcm16(speech)
        fourth = stream.process_pcm16_sync(
            silence, lambda _a: [DecodedPhrase("ஆர்டர் வந்தாச்சு")], cfg, now=72.0
        )
        self.assertEqual(fourth, ["ஆர்டர் வந்தாச்சு"])


if __name__ == "__main__":
    unittest.main()
