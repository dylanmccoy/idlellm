"""T1: Isolated test harness verification and baseline bug reproduction.

Each test in BaselineBugReproductionTests documents a known baseline issue:
- The assertion verifies the CURRENT baseline behavior so the suite passes on T1.
- Docstrings state the TARGET behavior to be enforced in T2/T4/T5/T6.
"""

from __future__ import annotations

import asyncio
import os
import time
import unittest

import aiohttp

from queue_db import QueueDB
from server import LocalAIProxy
from tests.fake_backend import FakeBackendConfig, FakeLlamaBackend
from tests.test_helpers import FakeProc, make_metrics, make_temp_dir, make_test_config, run_proxy_server


class FakeBackendHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.backend = FakeLlamaBackend()
        await self.backend.start()

    async def asyncTearDown(self) -> None:
        await self.backend.stop()

    async def test_health_cold_load_and_completion(self) -> None:
        self.backend.config.cold_load_delay = 0.08
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.backend.base_url}/health") as resp:
                self.assertEqual(resp.status, 503)
            await asyncio.sleep(0.1)
            async with session.get(f"{self.backend.base_url}/health") as resp:
                self.assertEqual(resp.status, 200)
            async with session.post(
                f"{self.backend.base_url}/v1/chat/completions",
                json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                body = await resp.json()
                self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    async def test_response_delay_on_request_started_and_reset_stats(self) -> None:
        started: list[str] = []

        async def on_start(rec) -> None:
            started.append(rec.path)

        self.backend.on_request_started = on_start
        self.backend.enqueue_response(FakeBackendConfig(response_delay=0.06))
        t0 = time.monotonic()
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.backend.base_url}/v1/chat/completions",
                json={"model": "test", "messages": []},
            ) as resp:
                self.assertEqual(resp.status, 200)
        self.assertGreaterEqual(time.monotonic() - t0, 0.05)
        self.assertEqual(started, ["/v1/chat/completions"])
        self.assertEqual(len(self.backend.requests), 1)
        self.backend.reset_stats()
        self.assertEqual(len(self.backend.requests), 0)
        self.assertFalse(self.backend.request_started_event.is_set())

    async def test_http_error_and_mid_stream_drop(self) -> None:
        self.backend.enqueue_response(FakeBackendConfig(http_error_status=503, http_error_body="busy"))
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.backend.base_url}/v1/chat/completions",
                json={"model": "test", "messages": []},
            ) as resp:
                self.assertEqual(resp.status, 503)
                self.assertEqual(await resp.text(), "busy")

        self.backend.enqueue_response(
            FakeBackendConfig(stream_chunks=["a", "b", "c"], stream_drop_after_chunks=1, stream_chunk_delay=0.0)
        )
        async with aiohttp.ClientSession() as session:
            with self.assertRaises(aiohttp.ClientError):
                async with session.post(
                    f"{self.backend.base_url}/v1/chat/completions",
                    json={"model": "test", "messages": [], "stream": True},
                ) as resp:
                    async for _ in resp.content.iter_any():
                        pass


class BaselineBugReproductionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir()
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.cfg = make_test_config(self.tmp.name, self.backend.port)

    async def asyncTearDown(self) -> None:
        await self.backend.stop()
        self.tmp.cleanup()

    def _make_proxy_with_fake_gov(self) -> LocalAIProxy:
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.effective_state = "full"
        proxy.governor.active_profile = "idle"
        proxy.governor.active_alias = self.cfg["models"]["idle"]["alias"]
        proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=300.0)  # type: ignore[method-assign]

        async def fake_reconcile(queue_has_work: bool, *, job_running: bool = False) -> bool:
            return proxy.governor.effective_state != "paused"

        proxy.governor.reconcile = fake_reconcile  # type: ignore[method-assign]
        return proxy

    async def test_bug1_sync_waiter_wakes_early_on_preemption_requeue(self) -> None:
        """FIXED in T5: sync waiter stays waiting across preemption and receives the completed result."""
        proxy = self._make_proxy_with_fake_gov()
        async with run_proxy_server(proxy) as base_url:
            from aiohttp import web

            calls = 0

            async def preempt_then_succeed(request: aiohttp.web.Request) -> aiohttp.web.StreamResponse:
                nonlocal calls
                calls += 1
                if calls == 1:
                    proxy.governor.effective_state = "paused"
                    proxy.governor.state_reason = "heavy GPU load detected"
                    if request.transport is not None:
                        request.transport.abort()
                    raise ConnectionResetError("preempted by governor")
                return web.json_response(
                    {
                        "id": "chatcmpl-ok",
                        "object": "chat.completion",
                        "model": "qwen3.6-35b-a3b",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered"}, "finish_reason": "stop"}],
                    }
                )

            preempt_app = web.Application()
            preempt_app.router.add_post("/v1/chat/completions", preempt_then_succeed)
            preempt_runner = web.AppRunner(preempt_app)
            await preempt_runner.setup()
            try:
                preempt_site = web.TCPSite(preempt_runner, "127.0.0.1", 0)
                await preempt_site.start()
                preempt_port = preempt_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
                proxy.cfg["server"]["backend_port"] = preempt_port

                async def unpause_soon() -> None:
                    await asyncio.sleep(0.15)
                    proxy.governor.effective_state = "full"
                    proxy.governor._state_event.set()
                    proxy.notify_work()

                unpause_task = asyncio.create_task(unpause_soon())
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{base_url}/v1/chat/completions",
                        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                    ) as resp:
                        self.assertEqual(resp.status, 200)
                        body = await resp.json()
                        self.assertEqual(body["choices"][0]["message"]["content"], "recovered")
                await unpause_task
                jobs = proxy.db.list_jobs()
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0]["status"], "completed")
                self.assertEqual(calls, 2)
            finally:
                await preempt_runner.cleanup()

    async def test_bug2_shutdown_starts_before_paused_state_published(self) -> None:
        """FIXED in T2: governor.reconcile() publishes effective_state = 'paused' BEFORE stopping backend."""
        from tests.test_backend_adapter import FakeAdapter

        proxy = LocalAIProxy(self.cfg)
        try:
            adapter = FakeAdapter(self.cfg)
            proxy.governor.backend = adapter
            adapter.loaded = True
            adapter.profile = "idle"
            adapter.alias = "qwen3.6-35b-a3b"
            proxy.governor.effective_state = "full"
            proxy.governor.active_profile = "idle"
            proxy.governor.active_alias = "qwen3.6-35b-a3b"
            proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=0.0)  # type: ignore[method-assign]

            observed_states: list[str] = []
            adapter.on_unload = lambda: observed_states.append(proxy.governor.effective_state)

            await proxy.governor.reconcile(queue_has_work=True)

            self.assertEqual(observed_states, ["paused"], "T2 FIX: paused state must be published before stop")
            self.assertEqual(proxy.governor.effective_state, "paused")
        finally:
            proxy.governor.close()
            proxy.db.close()

    async def test_bug3_duplicate_job_creation_on_retried_submit(self) -> None:
        """FIXED in T4: same (client, idempotency_key) + same payload returns original job_id."""
        proxy = self._make_proxy_with_fake_gov()
        proxy.governor.effective_state = "paused"
        async with run_proxy_server(proxy) as base_url:
            body = {
                "client": "recipe-app",
                "idempotency_key": "req-123",
                "payload": {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{base_url}/queue/submit", json=body) as r1:
                    self.assertEqual(r1.status, 202)
                    d1 = await r1.json()
                    j1 = d1["job_id"]
                    self.assertFalse(d1["deduplicated"])
                async with session.post(f"{base_url}/queue/submit", json=body) as r2:
                    self.assertEqual(r2.status, 200)
                    d2 = await r2.json()
                    j2 = d2["job_id"]
                    self.assertTrue(d2["deduplicated"])
            self.assertEqual(j1, j2, "T4 FIX: retry must return the original job ID")

    async def test_bug4_delete_fails_on_running_job(self) -> None:
        """FIXED in T5: DELETE /queue/jobs/{id} cancels running jobs."""
        proxy = self._make_proxy_with_fake_gov()
        proxy.governor.effective_state = "paused"
        async with run_proxy_server(proxy) as base_url:
            job = proxy.db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []}, "auto")
            running = proxy.db.dequeue_next()
            self.assertIsNotNone(running)
            self.assertEqual(running.status, "running")  # type: ignore[union-attr]

            async with aiohttp.ClientSession() as session:
                async with session.delete(f"{base_url}/queue/jobs/{job.id}") as resp:
                    self.assertEqual(resp.status, 200)
                    body = await resp.json()
                    self.assertTrue(body["cancelled"])
                    self.assertEqual(body["status"], "cancelled")
            self.assertEqual(proxy.db.get_job(job.id).status, "cancelled")  # type: ignore[union-attr]

    async def test_bug5_active_alias_silently_overwrites_requested_model(self) -> None:
        """FIXED in T6: active_alias never overwrites a pinned/exact requested model."""
        proxy = self._make_proxy_with_fake_gov()
        try:
            proxy.governor.active_alias = "qwen3-4b"
            resolved = proxy.model_registry.resolve_policy("qwen3.6-35b-a3b", {"mode": "exact", "model": "qwen3.6-35b-a3b"})
            job = proxy.db.enqueue(
                "/v1/chat/completions",
                {"model": "qwen3.6-35b-a3b", "messages": [{"role": "user", "content": "hi"}]},
                model_requested="qwen3.6-35b-a3b",
                model_policy={"mode": "exact", "model": "qwen3.6-35b-a3b"},
                resolved_model=resolved.resolved_model,
                model_revision=resolved.model_revision,
            )
            action, reason = proxy.model_registry.check_dispatch_eligibility(
                model_policy=job.model_policy,
                resolved_model=job.resolved_model,
                model_revision=job.model_revision,
                active_alias="qwen3-4b",
            )
            self.assertEqual(action, "wait")
            self.assertEqual(reason, "waiting_for_model:qwen3.6-35b-a3b")
            self.assertEqual(len(self.backend.requests), 0)
        finally:
            proxy.governor.close()
            proxy.db.close()

    def test_bug6_restart_recovery_requeues_running_jobs(self) -> None:
        """Baseline: reopening QueueDB blindly resets 'running' jobs to 'queued'.

        Target (T5): restart recovery preserves cancel_requested (finalizing cancelled jobs)
        and records structured wait_reason / attempt history for recovered jobs.
        """
        db_path = os.path.join(self.tmp.name, "recover.db")
        db1 = QueueDB(db_path)
        job = db1.enqueue("/v1/chat/completions", {"model": "auto", "messages": []}, "auto")
        claimed = db1.dequeue_next()
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed.status, "running")  # type: ignore[union-attr]
        db1.close()

        db2 = QueueDB(db_path)
        try:
            recovered = db2.get_job(job.id)
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered.status, "queued")  # type: ignore[union-attr]
        finally:
            db2.close()


if __name__ == "__main__":
    unittest.main()
