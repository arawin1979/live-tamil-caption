# ADR 0003: Keep Whisper large-v3 over Tamil Fine-Tuned Medium for TV Audio

- **Status:** Accepted
- **Date:** 2026-12-20

We keep `large-v3` (`int8_float16`) as our primary Tamil model on the 4 GB RTX 3050 and omit `vasista22/whisper-tamil-medium` (`mohankumars26/whisper-tamil-medium-ct2`) from the UI model catalog. Although a Tamil-specific fine-tune is the intuitive choice over a general multilingual model, `large-v3`'s pre-training on diverse noisy audio handles live TV dialogue and background music reliably, whereas the fine-tune breaks down on real TV speaker input.

## Considered Options

- **`vasista22/whisper-tamil-medium` (`mohankumars26/whisper-tamil-medium-ct2`):** Evaluated via `faster-whisper` on live Tamil TV serial audio. Even with `compute_type="int8"`, `without_timestamps=True` (since the checkpoint was trained without timestamp tokens), and `repetition_penalty=1.0`, it consistently stopped after emitting 1–2 word fragments per chunk before hitting `<|endoftext|>`, likely due to fine-tuning on clean, short read-speech datasets (Common Voice / OpenSLR). Under the exact same TV audio, `large-v3` produced full Tamil sentences. Rejected and removed from the UI catalog so an Operator cannot accidentally switch the Viewer to an unusable TV model.
