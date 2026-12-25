"""Unit tests for ModelRuntime: 4 GB VRAM unload-before-load, rollback, concurrency, and config."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from caption_pipeline import DecodedPhrase, PendingChunk
from model_runtime import (
    ModelRuntime,
    ModelSwitchConflictError,
    ModelSwitchFailedError,
    UnsupportedModelError,
)


class TestModelRuntime(unittest.IsolatedAsyncioTestCase):
    async def test_unload_before_load_and_config_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            cfg_path.write_text(
                json.dumps({"model": "large-v3", "tanglish_cleanup": True}),
                encoding="utf-8",
            )
            pt_path = root / "pure_tamil_words.json"
            pt_path.write_text(json.dumps({"ஹாஸ்பிடல்": "மருத்துவமனை"}), encoding="utf-8")

            loaded_models: list[str] = []

            def fake_loader(source: str, _device: str, _compute: str):
                # Invariant: no previous transcriber may remain alive when loading a new one
                self.assertIsNone(runtime._transcriber)
                loaded_models.append(source)
                return lambda _audio: [DecodedPhrase(f"from-{source}")]

            runtime = ModelRuntime(
                config_path=cfg_path,
                pure_tamil_path=pt_path,
                model_loader=fake_loader,
            )
            await runtime.start()
            try:
                self.assertEqual(loaded_models, ["large-v3"])
                statuses: list[tuple[str, str]] = []

                async def on_status(status: str, model_id: str) -> None:
                    statuses.append((status, model_id))

                snap = await runtime.switch_model("medium", on_status_change=on_status)
                self.assertEqual(snap["current_model"], "medium")
                self.assertEqual(loaded_models, ["large-v3", "medium"])
                self.assertEqual(statuses, [("switching", "medium"), ("ready", "medium")])

                snap2 = runtime.set_pure_tamil_words(True)
                self.assertTrue(snap2["pure_tamil_words"])

                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["model"], "medium")
                self.assertTrue(saved["pure_tamil_words"])
                self.assertNotIn("tanglish_cleanup", saved)
            finally:
                runtime.shutdown()

    async def test_rollback_on_switch_failure_keeps_captions_alive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            pt_path = root / "pure_tamil_words.json"

            def failing_medium_loader(source: str, _device: str, _compute: str):
                if source == "medium":
                    raise OSError("Simulated Hub timeout")
                return lambda _audio: [DecodedPhrase("வணக்கம் நண்பா")]

            runtime = ModelRuntime(
                config_path=cfg_path,
                pure_tamil_path=pt_path,
                model_loader=failing_medium_loader,
            )
            await runtime.start()
            try:
                with self.assertRaises(ModelSwitchFailedError):
                    await runtime.switch_model("medium")

                snap = runtime.operator_snapshot()
                self.assertEqual(snap["current_model"], "large-v3")
                self.assertFalse(snap["switching"])
                self.assertTrue(snap["model_loaded"])

                pending = PendingChunk(
                    audio=np.full(1600, 0.05, dtype=np.float32),
                    previous_text="",
                    reset_previous_after=True,
                    epoch=0,
                )
                outcome = await runtime.transcribe(pending)
                self.assertEqual(outcome.caption, "வணக்கம் நண்பா")
            finally:
                runtime.shutdown()

    async def test_concurrent_switch_conflict_and_unsupported_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def slow_loader(source: str, _device: str, _compute: str):
                if source == "small":
                    time.sleep(0.15)
                return lambda _audio: []

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=slow_loader,
            )
            await runtime.start()
            try:
                with self.assertRaises(UnsupportedModelError):
                    await runtime.switch_model("tamil-medium")

                first_task = asyncio.create_task(runtime.switch_model("small"))
                await asyncio.sleep(0.03)
                with self.assertRaises(ModelSwitchConflictError):
                    await runtime.switch_model("medium")
                await first_task
            finally:
                runtime.shutdown()

    async def test_loads_phrase_and_context_rules_from_pure_tamil_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt_path = root / "pure_tamil_words.json"
            pt_path.write_text(
                json.dumps(
                    {
                        "ஆர்டர் பண்ணு": "வரவழை",
                        "ஆர்டர்": {
                            "rules": [{"keywords": ["கோர்ட்"], "replace": "உத்தரவு"}],
                            "default": "ஆர்டர்",
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=pt_path,
                model_loader=lambda _s, _d, _c: (
                    lambda _audio: [DecodedPhrase("ஆர்டர் பண்ணு மற்றும் கோர்ட்ல ஆர்டர்")]
                ),
            )
            await runtime.start()
            try:
                runtime.set_pure_tamil_words(True)
                pending = PendingChunk(
                    audio=np.full(1600, 0.05, dtype=np.float32),
                    previous_text="",
                    reset_previous_after=True,
                    epoch=0,
                )
                outcome = await runtime.transcribe(pending)
                self.assertEqual(outcome.caption, "வரவழை மற்றும் கோர்ட்ல உத்தரவு")
            finally:
                runtime.shutdown()

    async def test_start_tracks_switching_load_error_and_recovers_on_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            started = threading.Event()
            release = threading.Event()
            calls: list[str] = []

            def loader(source: str, _device: str, _compute: str):
                calls.append(source)
                if source == "large-v3":
                    started.set()
                    release.wait(timeout=2.0)
                    raise RuntimeError("corrupt large-v3")
                if source == "small":
                    raise RuntimeError("corrupt small")
                return lambda _audio: [DecodedPhrase(f"ok-{source}")]

            runtime = ModelRuntime(
                config_path=root / "config.json",
                pure_tamil_path=root / "pure_tamil_words.json",
                model_loader=loader,
            )
            statuses: list[tuple[str, str]] = []

            async def on_status(status: str, model_id: str) -> None:
                statuses.append((status, model_id))

            start_task = asyncio.create_task(runtime.start(on_status_change=on_status))
            try:
                await asyncio.to_thread(started.wait, 2.0)
                snap_loading = runtime.operator_snapshot()
                self.assertTrue(snap_loading["switching"])
                self.assertFalse(snap_loading["model_loaded"])
                self.assertIsNone(snap_loading["load_error"])

                with self.assertRaises(ModelSwitchConflictError):
                    await runtime.switch_model("medium")

                release.set()
                with self.assertRaises(RuntimeError):
                    await start_task

                snap_err = runtime.operator_snapshot()
                self.assertFalse(snap_err["switching"])
                self.assertFalse(snap_err["model_loaded"])
                self.assertIn("corrupt large-v3", snap_err["load_error"] or "")
                self.assertEqual(statuses, [("switching", "large-v3"), ("error", "large-v3")])

                with self.assertRaises(ModelSwitchFailedError):
                    await runtime.switch_model("small")
                # Must not re-attempt loading the broken initial large-v3 model
                self.assertEqual(calls, ["large-v3", "small"])
                self.assertIn("corrupt small", runtime.operator_snapshot()["load_error"] or "")

                snap_ok = await runtime.switch_model("medium")
                self.assertTrue(snap_ok["model_loaded"])
                self.assertIsNone(snap_ok["load_error"])
                self.assertEqual(snap_ok["current_model"], "medium")
            finally:
                release.set()
                if not start_task.done():
                    start_task.cancel()
                    try:
                        await start_task
                    except BaseException:
                        pass
                runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
