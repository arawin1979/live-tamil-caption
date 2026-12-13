# ADR 0002: iPad TV-Distance Readability and Performance Monitoring

- **Status:** Accepted
- **Date:** 2026-12-12

## Context
The iPad client is positioned directly beneath a bright living-room TV and viewed from couch distance. The Windows host also needs a low-overhead way to monitor CPU, RAM, GPU/VRAM, and Whisper inference latency.

## Decisions

### 1. TV-Distance Readability (`index.html`)
- **Theme Switcher:** Added a `Theme` button cycling through 4 themes persisted in `localStorage`:
  1. **Cinema Yellow** (`#000000` background, `#ffd54f` text) — default for TV-bezel blending and glare-free contrast.
  2. **Cinema White** (`#000000` background, `#ffffff` text).
  3. **Soft Cream** (`#12151c` background, `#fff8e7` text) — reduced halation in dim rooms.
  4. **Daylight** (`#f8fafc` background, `#0f172a` text) — bright rooms.
- **Newest-Line Highlight:** Older caption lines dim to `opacity: 0.52` while `.caption-line:last-child` stays at `opacity: 1.0` so the eye locks onto the active dialogue immediately.

### 2. Built-In `/stats` Monitoring Dashboard (`stats.html`, `/api/stats`)
- **Alternatives Considered:** Windows Task Manager / `nvidia-smi` (manual), Prometheus + Grafana (heavyweight for a single-PC setup).
- **Decision:** Added `GET /stats` and `GET /api/stats` using `psutil` and `nvidia-ml-py` (NVML C bindings, zero extra VRAM and no `nvidia-smi.exe` subprocess overhead). The browser polls every 2 seconds only while `/stats` is open, adding negligible CPU/RAM overhead and zero GPU impact.
