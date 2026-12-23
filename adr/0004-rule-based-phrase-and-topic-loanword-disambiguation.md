# ADR 0004: Rule-Based Phrase and Topic Disambiguation for Pure-Tamil Words

- **Status:** Accepted
- **Date:** 2026-12-23

When **Pure-Tamil words** is enabled, we disambiguate polysemous loanwords (e.g., `"ஆர்டர்"`) and **Homographs** (e.g., `"கால்"`, `"வெயிட்"`) deterministically using longest-phrase-first matching and prefix-matched topic keywords from the current and recent **Captions** (up to 2 captions within a `45s` window) in `pure_tamil_words.json`. This adds `< 1 ms` CPU time, `0 MB` VRAM, and zero hallucination risk alongside `large-v3`.

## Considered Options

- **Flat single-word dictionary only:** Rejected because polysemous words like `"ஆர்டர்"` have incompatible meanings across food (`பதிவு`), legal/office (`உத்தரவு`), and sequence (`வரிசை`), and standalone **Homographs** like `"கால்"` or `"சேர்"` would corrupt native Tamil sentences.
- **Local LLM / neural sentence rewriter:** Rejected because `large-v3` already uses ~2.4 GB of the 4 GB RTX 3050 VRAM; adding another model would add 300–800 ms latency and risk hallucinations on short 1–3 word live chunks.
