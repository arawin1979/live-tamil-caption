"""End-to-end FastAPI HTTP and WebSocket tests using a fake ModelLoader."""

from __future__ import annotations

import importlib.util
import logging
import logging.config
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None


def _wait_until_model_loaded(client, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health").json().get("model_loaded"):
            return
        time.sleep(0.005)
    raise AssertionError("Timed out waiting for background model startup")


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi not installed in active interpreter")
class TestServerHttpAndWebSocket(unittest.TestCase):
    def test_http_endpoints_and_ws_caption_flow(self) -> None:
        from fastapi.testclient import TestClient

        from caption_pipeline import DecodedPhrase, MIN_FLUSH_SAMPLES, SILENCE_FLUSH_SAMPLES
        from model_runtime import ModelRuntime
        from server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_loader(source: str, _device: str, _compute: str):
                if source == "small":
                    raise RuntimeError("broken checkpoint")
                return lambda _audio: [DecodedPhrase(f"தமிழ் ({source})")]

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=fake_loader,
            )
            app = create_app(runtime, enable_file_logging=False, enable_nvml=False)

            with TestClient(app) as client:
                _wait_until_model_loaded(client)
                with self.assertLogs("live-tamil-caption", level="INFO") as logs:
                    res_health = client.get("/health")
                    self.assertEqual(res_health.status_code, 200)
                    self.assertEqual(res_health.json(), {"status": "ok", "model_loaded": True})

                    client.get("/api/stats")
                    client.get("/api/logs?lines=10")

                    res_models = client.get("/api/models")
                    self.assertEqual(res_models.status_code, 200)
                    self.assertEqual(res_models.json()["current_model"], "large-v3")
                    self.assertFalse(res_models.json()["pure_tamil_words"])

                joined_logs = "\n".join(logs.output)
                self.assertIn("GET /api/models", joined_logs)
                self.assertNotIn("GET /health", joined_logs)
                self.assertNotIn("GET /api/stats", joined_logs)
                self.assertNotIn("GET /api/logs", joined_logs)

                res_pt = client.post("/api/pure-tamil", json={"enabled": True})
                self.assertEqual(res_pt.status_code, 200)
                self.assertTrue(res_pt.json()["pure_tamil_words"])

                res_bad = client.post("/api/model", json={"model": "tamil-medium"})
                self.assertEqual(res_bad.status_code, 400)

                res_fail = client.post("/api/model", json={"model": "small"})
                self.assertEqual(res_fail.status_code, 500)
                self.assertEqual(client.get("/api/models").json()["current_model"], "large-v3")

                res_ok = client.post("/api/model", json={"model": "medium"})
                self.assertEqual(res_ok.status_code, 200)
                self.assertEqual(res_ok.json()["model"], "medium")

                res_stats = client.get("/api/stats")
                self.assertEqual(res_stats.status_code, 200)
                self.assertEqual(res_stats.json()["operator"]["current_model"], "medium")
                self.assertEqual(res_stats.json()["pipeline"]["active_sessions"], 0)

                res_js = client.get("/static/operator_controls.js")
                self.assertEqual(res_js.status_code, 200)
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/stats").status_code, 200)

                with client.websocket_connect("/ws") as ws:
                    status_msg = ws.receive_json()
                    self.assertEqual(status_msg["type"], "status")
                    self.assertEqual(status_msg["status"], "ready")
                    self.assertEqual(status_msg["model"], "medium")

                    speech = (np.full(MIN_FLUSH_SAMPLES, 0.05, dtype=np.float32) * 32767.0).astype(
                        np.int16
                    )
                    silence = np.zeros(SILENCE_FLUSH_SAMPLES, dtype=np.int16)
                    ws.send_bytes(speech.tobytes())
                    ws.send_bytes(silence.tobytes())

                    cap_msg = ws.receive_json()
                    self.assertEqual(cap_msg, {"type": "caption", "text": "தமிழ் (medium)"})

    def test_build_logging_config_omits_console_when_windowless(self) -> None:
        from server import build_logging_config, configure_logging

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "logs" / "server.log"
            try:
                with mock.patch.object(sys, "stderr", None):
                    cfg = build_logging_config(log_file=log_file)
                    self.assertNotIn("console", cfg["handlers"])
                    self.assertIn("file", cfg["handlers"])
                    self.assertEqual(cfg["loggers"]["uvicorn.access"]["level"], "WARNING")
                    logging.config.dictConfig(cfg)
            finally:
                logging.shutdown()
                configure_logging(log_file=None)

    def test_same_ip_websocket_replaces_stale_session(self) -> None:
        from fastapi.testclient import TestClient

        from caption_pipeline import DecodedPhrase
        from model_runtime import ModelRuntime
        from server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=lambda _s, _d, _c: (lambda _a: [DecodedPhrase("சரி")]),
            )
            app = create_app(runtime, enable_file_logging=False, enable_nvml=False)

            with TestClient(app) as client:
                _wait_until_model_loaded(client)
                with client.websocket_connect("/ws") as ws1:
                    self.assertEqual(ws1.receive_json()["type"], "status")
                    self.assertEqual(client.get("/api/stats").json()["pipeline"]["active_sessions"], 1)

                    with client.websocket_connect("/ws") as ws2:
                        self.assertEqual(ws2.receive_json()["type"], "status")
                        self.assertEqual(
                            client.get("/api/stats").json()["pipeline"]["active_sessions"], 1
                        )

    def test_stats_and_health_respond_while_initial_model_loads(self) -> None:
        from fastapi.testclient import TestClient

        from caption_pipeline import DecodedPhrase
        from model_runtime import ModelRuntime
        from server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            started = threading.Event()
            release = threading.Event()

            def gated_loader(source: str, _device: str, _compute: str):
                started.set()
                release.wait(timeout=5.0)
                return lambda _audio: [DecodedPhrase(f"தமிழ் ({source})")]

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=gated_loader,
            )
            app = create_app(runtime, enable_file_logging=False, enable_nvml=False)

            try:
                with TestClient(app) as client:
                    self.assertTrue(started.wait(timeout=2.0))
                    self.assertFalse(release.is_set())

                    self.assertEqual(client.get("/stats").status_code, 200)
                    self.assertEqual(
                        client.get("/health").json(),
                        {"status": "ok", "model_loaded": False},
                    )
                    stats_snap = client.get("/api/stats").json()["operator"]
                    self.assertTrue(stats_snap["switching"])
                    self.assertFalse(stats_snap["model_loaded"])

                    self.assertEqual(
                        client.post("/api/model", json={"model": "medium"}).status_code,
                        409,
                    )

                    with client.websocket_connect("/ws") as ws:
                        first = ws.receive_json()
                        self.assertEqual(first["type"], "status")
                        self.assertEqual(first["status"], "switching")
                        self.assertFalse(first["operator"]["model_loaded"])

                        release.set()
                        ready = ws.receive_json()
                        self.assertEqual(ready["type"], "status")
                        self.assertEqual(ready["status"], "ready")
                        self.assertTrue(ready["operator"]["model_loaded"])
            finally:
                release.set()

    def test_startup_auto_retry_discards_audio_while_unloaded_and_recovers(self) -> None:
        from fastapi.testclient import TestClient

        from caption_pipeline import DecodedPhrase, MIN_FLUSH_SAMPLES, SILENCE_FLUSH_SAMPLES
        from model_runtime import ModelRuntime
        from server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempts = 0
            first_failed = threading.Event()
            allow_retry = threading.Event()

            def flaky_loader(source: str, _device: str, _compute: str):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    first_failed.set()
                    raise RuntimeError("CUDA driver resetting")
                allow_retry.wait(timeout=5.0)
                return lambda _audio: [DecodedPhrase(f"தமிழ் ({source})")]

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=flaky_loader,
            )
            app = create_app(
                runtime,
                enable_file_logging=False,
                enable_nvml=False,
                startup_max_retries=2,
                startup_retry_delay_seconds=0.02,
            )

            try:
                with TestClient(app) as client:
                    self.assertTrue(first_failed.wait(timeout=2.0))
                    # Wait briefly so attempt 1 settles into error state before retry runs
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        snap = client.get("/api/stats").json()["operator"]
                        if not snap["switching"] and not snap["model_loaded"]:
                            break
                        time.sleep(0.005)

                    self.assertEqual(client.get("/stats").status_code, 200)
                    with client.websocket_connect("/ws") as ws:
                        status_msg = ws.receive_json()
                        self.assertEqual(status_msg["type"], "status")
                        self.assertIn(status_msg["status"], {"error", "switching"})
                        self.assertFalse(status_msg["operator"]["model_loaded"])

                        speech = (
                            np.full(MIN_FLUSH_SAMPLES, 0.05, dtype=np.float32) * 32767.0
                        ).astype(np.int16)
                        silence = np.zeros(SILENCE_FLUSH_SAMPLES, dtype=np.int16)
                        ws.send_bytes(speech.tobytes())
                        ws.send_bytes(silence.tobytes())
                        self.assertEqual(
                            client.get("/api/stats").json()["pipeline"]["buffer_seconds"],
                            0.0,
                        )

                        allow_retry.set()
                        _wait_until_model_loaded(client)

                        ws.send_bytes(speech.tobytes())
                        ws.send_bytes(silence.tobytes())
                        # Drain any status broadcast before caption
                        msg = ws.receive_json()
                        while msg.get("type") == "status":
                            msg = ws.receive_json()
                        self.assertEqual(msg, {"type": "caption", "text": "தமிழ் (large-v3)"})
            finally:
                allow_retry.set()

    def test_operator_switch_cancels_remaining_startup_retries(self) -> None:
        from fastapi.testclient import TestClient

        from caption_pipeline import DecodedPhrase
        from model_runtime import ModelRuntime
        from server import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[str] = []

            def loader(source: str, _device: str, _compute: str):
                calls.append(source)
                if source == "large-v3":
                    raise RuntimeError("bad large-v3")
                return lambda _audio: [DecodedPhrase(f"தமிழ் ({source})")]

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=loader,
            )
            app = create_app(
                runtime,
                enable_file_logging=False,
                enable_nvml=False,
                startup_max_retries=3,
                startup_retry_delay_seconds=0.5,
            )

            with TestClient(app) as client:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    snap = client.get("/api/stats").json()["operator"]
                    if not snap["switching"] and not snap["model_loaded"]:
                        break
                    time.sleep(0.005)

                res = client.post("/api/model", json={"model": "medium"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["model"], "medium")
                time.sleep(0.05)
                self.assertEqual(calls, ["large-v3", "medium"])

    def test_resolve_tls_cert_paths_prefers_certs_dir_with_root_fallback(self) -> None:
        from server import resolve_tls_cert_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(
                resolve_tls_cert_paths(root),
                (root / "certs" / "cert.pem", root / "certs" / "cert-key.pem"),
            )

            legacy_cert = root / "cert.pem"
            legacy_key = root / "cert-key.pem"
            legacy_cert.write_text("legacy-cert", encoding="utf-8")
            legacy_key.write_text("legacy-key", encoding="utf-8")
            self.assertEqual(resolve_tls_cert_paths(root), (legacy_cert, legacy_key))

            certs_dir = root / "certs"
            certs_dir.mkdir()
            primary_cert = certs_dir / "cert.pem"
            primary_key = certs_dir / "cert-key.pem"
            primary_cert.write_text("primary-cert", encoding="utf-8")
            primary_key.write_text("primary-key", encoding="utf-8")
            self.assertEqual(resolve_tls_cert_paths(root), (primary_cert, primary_key))


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi not installed in active interpreter")
class TestCudaModelLoaderCacheFirst(unittest.TestCase):
    def test_uses_local_cache_first_and_falls_back_on_cache_miss(self) -> None:
        from server import create_cuda_model_loader

        download_calls: list[tuple[str, bool]] = []
        whisper_calls: list[tuple[str, str, str]] = []

        def fake_download_cache_hit(source: str, *, local_files_only: bool = False) -> str:
            download_calls.append((source, local_files_only))
            return "/cached/large-v3"

        class FakeWhisperModel:
            def __init__(self, model_path: str, *, device: str, compute_type: str) -> None:
                whisper_calls.append((model_path, device, compute_type))

        fake_fw = types.ModuleType("faster_whisper")
        fake_fw.WhisperModel = FakeWhisperModel
        fake_fw_utils = types.ModuleType("faster_whisper.utils")
        fake_fw_utils.download_model = fake_download_cache_hit

        with mock.patch.dict(
            sys.modules,
            {"faster_whisper": fake_fw, "faster_whisper.utils": fake_fw_utils},
        ):
            loader = create_cuda_model_loader()
            loader("large-v3", "cuda", "int8_float16")

        self.assertEqual(download_calls, [("large-v3", True)])
        self.assertEqual(whisper_calls, [("/cached/large-v3", "cuda", "int8_float16")])

        download_calls.clear()
        whisper_calls.clear()

        def fake_download_cache_miss(source: str, *, local_files_only: bool = False) -> str:
            download_calls.append((source, local_files_only))
            if local_files_only:
                raise FileNotFoundError("not in local cache")
            return "/downloaded/medium"

        fake_fw_utils.download_model = fake_download_cache_miss
        with mock.patch.dict(
            sys.modules,
            {"faster_whisper": fake_fw, "faster_whisper.utils": fake_fw_utils},
        ):
            loader = create_cuda_model_loader()
            loader("medium", "cuda", "int8_float16")

        self.assertEqual(download_calls, [("medium", True), ("medium", False)])
        self.assertEqual(whisper_calls, [("/downloaded/medium", "cuda", "int8_float16")])


if __name__ == "__main__":
    unittest.main()
