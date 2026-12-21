"""End-to-end FastAPI HTTP and WebSocket tests using a fake ModelLoader."""

from __future__ import annotations

import importlib.util
import logging
import tempfile
import unittest
from pathlib import Path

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
                uv_access = logging.getLogger("uvicorn.access")
                self.assertTrue(uv_access.propagate)
                self.assertEqual(uv_access.handlers, [])

                def _make_access_record(path: str) -> logging.LogRecord:
                    return logging.LogRecord(
                        "uvicorn.access",
                        logging.INFO,
                        __file__,
                        1,
                        '%s - "%s %s HTTP/%s" %d',
                        ("127.0.0.1:1234", "GET", path, "1.1", 200),
                        None,
                    )

                self.assertFalse(uv_access.filter(_make_access_record("/api/stats")))
                self.assertFalse(uv_access.filter(_make_access_record("/api/logs?lines=40")))
                self.assertFalse(uv_access.filter(_make_access_record("/health")))
                self.assertTrue(uv_access.filter(_make_access_record("/stats")))
                self.assertTrue(uv_access.filter(_make_access_record("/api/model")))

                res_health = client.get("/health")
                self.assertEqual(res_health.status_code, 200)
                self.assertEqual(res_health.json(), {"status": "ok", "model_loaded": True})

                res_models = client.get("/api/models")
                self.assertEqual(res_models.status_code, 200)
                self.assertEqual(res_models.json()["current_model"], "large-v3")
                self.assertFalse(res_models.json()["pure_tamil_words"])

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


if __name__ == "__main__":
    unittest.main()
