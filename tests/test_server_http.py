"""End-to-end FastAPI HTTP and WebSocket tests using a fake ModelLoader."""

from __future__ import annotations

import importlib.util
import logging
import logging.config
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None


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
                with client.websocket_connect("/ws") as ws1:
                    self.assertEqual(ws1.receive_json()["type"], "status")
                    self.assertEqual(client.get("/api/stats").json()["pipeline"]["active_sessions"], 1)

                    with client.websocket_connect("/ws") as ws2:
                        self.assertEqual(ws2.receive_json()["type"], "status")
                        self.assertEqual(
                            client.get("/api/stats").json()["pipeline"]["active_sessions"], 1
                        )


if __name__ == "__main__":
    unittest.main()
