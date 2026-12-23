# ADR 0001: Whisper large-v3, Pause-Cut Chunking, and Two-Signal Hallucination Filtering

- **Status:** Accepted
- **Date:** 2026-12-12 (updated 2026-12-23)

We run `faster-whisper` `large-v3` (`int8_float16`) on the 4 GB RTX 3050 with a `0.38s` silence pause-cut (`3.0s` max **Chunk**, `0.5s` **Overlap**), no `initial_prompt`, and two-signal **Hallucination** filtering (`no_speech_prob > 0.75` drops a **Phrase** only when `avg_logprob < -0.70` or the text is a stock greeting like `"வணக்கம்"` / `"நன்றி"`). This preserves real-time responsiveness and keeps confident Tamil TV dialogue over loud background music while staying within 4 GB VRAM (~2.4 GB used).

## Considered Options

- **`large-v3-turbo` (`beam_size=1`):** Rejected because its pruned 4-layer decoder produced garbled Tamil words even on close-mic speech.
- **Tamil `initial_prompt` (`"இது தமிழ் உரையாடல்."`):** Rejected because Whisper repeatedly echoed the prompt during quiet or noisy chunks.
- **Fixed `4.0s` window with `beam_size=5`:** Rejected due to noticeable caption lag from waiting a full 4 seconds before decoding.
- **Unconditional `no_speech_prob > 0.75` filtering:** Rejected after live TV testing showed it dropped valid Tamil dialogue spoken over background music.
