# ADR 0002: Poll Host and GPU Telemetry In-Process via psutil and NVML

- **Status:** Accepted
- **Date:** 2026-12-12

We expose host CPU, RAM, and RTX 3050 GPU/VRAM metrics from `/api/stats` using in-process `psutil` and `nvidia-ml-py` (NVML C bindings), polled every 2 seconds only while `/stats` is open. This avoids extra VRAM usage, background daemons, and subprocess overhead on the 4 GB GPU host.

## Considered Options

- **Spawning `nvidia-smi.exe` subprocesses:** Rejected due to per-poll Windows process creation overhead during live GPU transcription.
- **Prometheus + Grafana:** Rejected as heavyweight operational overhead for a single-PC household server.
