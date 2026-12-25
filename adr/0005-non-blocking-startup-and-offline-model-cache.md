# ADR 0005: Bind HTTPS Immediately with Offline-First Background Model Warmup and Auto-Retry

- **Status:** Accepted
- **Date:** 2026-12-25

We bind port `8443` immediately on FastAPI startup and load the configured **Model** asynchronously in the background—resolving local Hugging Face cache files offline first (`local_files_only=True`) before falling back to network download, discarding **Session** audio while no **Model** is active, and auto-retrying transient boot-time load failures in the background unless the **Operator** switches **Models**. On this windowless single-PC Windows logon setup (`pythonw.exe`), cold post-reboot disk I/O and `3.1 GB` `large-v3` loading can take several minutes; binding first keeps `/stats` and logs immediately reachable for the **Operator** while preserving hands-free self-healing for the **Viewer** after a boot-time GPU reset.

## Considered Options

- **Awaiting `ModelRuntime.start()` synchronously before FastAPI `lifespan` yields (previous behavior):** Rejected because Uvicorn kept port `8443` closed for up to 14 minutes after a cold Windows reboot (and queried `huggingface.co` on every boot even when cached), leaving `/stats` with `ERR_CONNECTION_REFUSED` so a slow warmup looked indistinguishable from a dead server.
- **Keeping `/stats` up on initial load failure without background retries:** Rejected because keeping `pythonw.exe` alive bypasses Windows Task Scheduler's `RestartOnFailure`, which would leave a Tamil-only **Viewer** without **Captions** after a transient post-reboot GPU watchdog reset until an **Operator** manually intervened.
