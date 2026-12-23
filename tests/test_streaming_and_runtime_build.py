"""Streaming telemetry, stream timeout semantics, and runtime build detection."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import unittest
from typing import Any
from unittest import mock

import aiohttp

import model_registry
from queue_db import QueueJob
from server import LocalAIProxy, StreamStatsTap
from tests.fake_backend import FakeLlamaBackend
from tests.test_helpers import make_metrics, make_temp_dir, make_test_config, run_proxy_server

TIMINGS = {"cache_n": 100, "prompt_n": 20, "prompt_ms": 10.0, "predicted_n": 7, "predicted_ms": 70.0}


class StreamStatsTapTests(unittest.TestCase):
    def test_reads_final_timings_across_split_chunks(self) -> None:
        raw = (
            'data: {"choices":[{"delta":{"content":"say \\"timings\\" é"}}]}\n\n'
            ": ping\n\n"
            "data: not json with \"timings\"\n\n"
            f'data: {json.dumps({"choices": [], "timings": TIMINGS})}\r\n\r\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        for size in (1, 7, len(raw)):
            with self.subTest(size=size):
                tap = StreamStatsTap()
                for i in range(0, len(raw), size):
                    tap.feed(raw[i : i + size])
                data = tap.response_data()
                self.assertEqual(data["timings"], TIMINGS)
                self.assertEqual(
                    data["usage"],
                    {
                        "prompt_tokens": 120,
                        "completion_tokens": 7,
                        "total_tokens": 127,
                        "prompt_tokens_details": {"cached_tokens": 100},
                    },
                )

    def test_backend_usage_wins_and_missing_stats_stay_empty(self) -> None:
        tap = StreamStatsTap()
        usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        tap.feed(f'data: {json.dumps({"usage": usage, "timings": TIMINGS})}\n\n'.encode())
        self.assertEqual(tap.response_data()["usage"], usage)
        self.assertEqual(StreamStatsTap().response_data(), {"usage": None, "timings": None})


class StreamingExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir()
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.cfg = make_test_config(self.tmp.name, self.backend.port)

    async def asyncTearDown(self) -> None:
        await self.backend.stop()
        self.tmp.cleanup()

    async def _stream(self) -> tuple[str, QueueJob, dict[str, Any]]:
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.effective_state = "full"
        proxy.governor.active_profile = "idle"
        proxy.governor.active_alias = self.cfg["models"]["idle"]["alias"]
        proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=300.0)  # type: ignore[method-assign]

        async def ready(queue_has_work: bool, *, job_running: bool = False) -> bool:
            return True

        proxy.governor.reconcile = ready  # type: ignore[method-assign]
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/v1/chat/completions",
                    json={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    job_id = resp.headers["X-Queue-Job-Id"]
                    body = await resp.text()
            for _ in range(100):
                if proxy.db.get_job(job_id).status not in ("queued", "running"):  # type: ignore[union-attr]
                    break
                await asyncio.sleep(0.02)
            # Shutdown closes the database, so read the outcome first.
            job = proxy.db.get_job(job_id)
            attempt = proxy.db.get_attempts(job_id)[0]
        assert job is not None
        return body, job, attempt

    async def test_completed_stream_records_stats_without_altering_output(self) -> None:
        self.backend.config.stream_final_timings = TIMINGS
        body, job, attempt = await self._stream()
        self.assertNotIn('"usage"', body)
        self.assertNotIn("stream_options", self.backend.requests[0].payload or {})
        self.assertEqual(attempt["outcome"], "completed")
        self.assertEqual(attempt["timings"], TIMINGS)
        self.assertEqual(attempt["token_counts"]["total_tokens"], 127)
        self.assertEqual(job.provenance["token_counts"]["completion_tokens"], 7)  # type: ignore[index]

    async def test_active_stream_outlives_execution_and_queue_timeouts(self) -> None:
        self.cfg["queue"]["execution_timeout_seconds"] = 0.6
        self.cfg["queue"]["queue_wait_timeout_seconds"] = 0.6
        self.backend.config.stream_chunks = [f"c{i}" for i in range(10)]
        self.backend.config.stream_chunk_delay = 0.2
        body, job, attempt = await self._stream()
        self.assertIn('"c9"', body)
        self.assertNotIn('"error"', body)
        self.assertEqual(job.status, "completed")

    async def test_queue_timeout_still_applies_while_waiting(self) -> None:
        self.cfg["queue"]["queue_wait_timeout_seconds"] = 0.3
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.effective_state = "paused"

        async def never_ready(queue_has_work: bool, *, job_running: bool = False) -> bool:
            return False

        proxy.governor.reconcile = never_ready  # type: ignore[method-assign]
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/v1/chat/completions",
                    json={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    body = await resp.text()
                    job = proxy.db.get_job(resp.headers["X-Queue-Job-Id"])
        self.assertIn("queue_timeout", body)
        self.assertEqual(job.status, "cancelled")  # type: ignore[union-attr]
        self.assertEqual(self.backend.requests, [])

    async def test_stalled_stream_fails_with_readable_error(self) -> None:
        self.cfg["queue"]["execution_timeout_seconds"] = 0.3
        self.backend.config.stream_chunk_delay = 0.0
        self.backend.config.stream_stall_after_chunks = 1
        body, job, attempt = await self._stream()
        self.assertIn("stream_interrupted", body)
        self.assertEqual(job.status, "failed")
        self.assertIn("no data", str(job.error))
        self.assertIn("no data", attempt["error_message"])


class RuntimeBuildDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir()
        self.addCleanup(self.tmp.cleanup)

    def _detect(self, path: str, **server: str) -> str:
        return model_registry._detect_runtime_build({"server": {"llama_server_path": path, **server}})

    def test_asks_the_binary_first(self) -> None:
        exe = os.path.join(self.tmp.name, "llama-server.exe")
        open(exe, "wb").close()
        done = subprocess.CompletedProcess([], 0, stdout="", stderr="version: 1.2.0-dev (build 13581, commit 50283ac0e)\n")
        with mock.patch("model_registry.subprocess.run", return_value=done) as run:
            self.assertEqual(self._detect(exe), "llama.cpp-build-13581")
            self.assertEqual(self._detect(exe, runtime_build="pinned"), "pinned")
        self.assertEqual(run.call_count, 1)

    def test_falls_back_to_folder_name_then_unknown(self) -> None:
        self.assertEqual(self._detect(r"Z:\missing\llama-b13581\bin\llama-server.exe"), "llama.cpp-build-13581")
        self.assertEqual(self._detect(r"Z:\missing\idlellm\bin\llama-server.exe"), "llama.cpp-build-unknown")


if __name__ == "__main__":
    unittest.main()
