"""T1: Isolated test harness verification and baseline bug reproduction.

Each test in BaselineBugReproductionTests documents a known baseline issue:
- The assertion verifies the CURRENT baseline behavior so the suite passes on T1.
- Docstrings state the TARGET behavior to be enforced in T2/T4/T5/T6.
"""

from __future__ import annotations

import asyncio
import os
import unittest

import aiohttp
from aiohttp import web

from queue_db import QueueDB
from server import LocalAIProxy
from tests.fake_backend import FakeBackendConfig, FakeLlamaBackend
from tests.test_helpers import FakeProc, make_metrics, make_temp_dir, make_test_config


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

        async def fake_reconcile(queue_has_work: bool) -> bool:
            return proxy.governor.effective_state != "paused"

        proxy.governor.reconcile = fake_reconcile  # type: ignore[method-assign]
        return proxy

    async def test_bug1_sync_waiter_wakes_early_on_preemption_requeue(self) -> None:
        """Baseline: worker_loop sets waiter in finally even when job is requeued.

        Target (T5): sync waiter stays waiting across preemption and receives the
        eventual completed result.
        """
        proxy = self._make_proxy_with_fake_gov()
        app = proxy.build_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            async def preempt_on_start(rec):
                proxy.governor.effective_state = "paused"
                # Drop connection by raising inside handler after pause state is visible
                raise aiohttp.web.HTTPServiceUnavailable(text="preempted")

            self.backend.enqueue_response(FakeBackendConfig(http_error_status=500, http_error_body="boom"))
            # Use a direct call to force exception path while paused
            job = proxy.db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []}, "auto")
            waiter = asyncio.Event()
            proxy._job_waiters[job.id] = waiter
            # Simulate worker requeueing on pause:
            orig_reconcile = proxy.governor.reconcile

            async def drop_backend_conn():
                proxy.governor.effective_state = "paused"
                await self.backend.stop()

            await drop_backend_conn()
            proxy.notify_work()
            # Run a single dequeue+execute cycle via the real worker_loop semantics:
            proxy.governor.reconcile = orig_reconcile  # type: ignore[method-assign]
            dequeued = proxy.db.dequeue_next()
            self.assertIsNotNone(dequeued)
            proxy._current_job_id = dequeued.id  # type: ignore[union-attr]
            try:
                await proxy._execute_job(dequeued)  # type: ignore[arg-type]
            finally:
                proxy._current_job_id = None
                w = proxy._job_waiters.pop(dequeued.id, None)  # type: ignore[union-attr]
                if w is not None:
                    w.set()

            after = proxy.db.get_job(job.id)
            self.assertIsNotNone(after)
            self.assertEqual(after.status, "queued")  # type: ignore[union-attr]
            self.assertTrue(waiter.is_set(), "BASELINE BUG: waiter was woken even though job was requeued")
        finally:
            await runner.cleanup()

    async def test_bug2_shutdown_starts_before_paused_state_published(self) -> None:
        """Baseline: governor.reconcile() calls stop_backend() before setting effective_state = 'paused'.

        Target (T2): publish effective_state = 'paused' BEFORE initiating backend shutdown.
        """
        proxy = LocalAIProxy(self.cfg)
        try:
            proxy.governor.effective_state = "full"
            proxy.governor.active_profile = "idle"
            proxy.governor.active_alias = "qwen3.6-35b-a3b"
            proxy.governor.proc = FakeProc(pid=12345)  # type: ignore[assignment]
            proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=0.0)  # type: ignore[method-assign]

            observed_states: list[str] = []

            async def spy_stop() -> None:
                observed_states.append(proxy.governor.effective_state)
                proxy.governor.proc = None

            proxy.governor.stop_backend = spy_stop  # type: ignore[method-assign]
            await proxy.governor.reconcile(queue_has_work=True)

            self.assertEqual(observed_states, ["full"], "BASELINE BUG: state was still 'full' when stop started")
            self.assertEqual(proxy.governor.effective_state, "paused")
        finally:
            proxy.governor.close()
            proxy.db.close()

    async def test_bug3_duplicate_job_creation_on_retried_submit(self) -> None:
        """Baseline: POST /queue/submit creates a new job ID on every retry.

        Target (T4): same (client, idempotency_key) + same payload returns original job_id.
        """
        proxy = self._make_proxy_with_fake_gov()
        proxy.governor.effective_state = "paused"
        app = proxy.build_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            body = {
                "client": "recipe-app",
                "idempotency_key": "req-123",
                "payload": {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(f"http://127.0.0.1:{port}/queue/submit", json=body) as r1:
                    self.assertEqual(r1.status, 202)
                    j1 = (await r1.json())["job_id"]
                async with session.post(f"http://127.0.0.1:{port}/queue/submit", json=body) as r2:
                    self.assertEqual(r2.status, 202)
                    j2 = (await r2.json())["job_id"]
            self.assertNotEqual(j1, j2, "BASELINE BUG: retry created a duplicate job ID")
        finally:
            await runner.cleanup()

    async def test_bug4_delete_fails_on_running_job(self) -> None:
        """Baseline: DELETE /queue/jobs/{id} returns 404 for running jobs.

        Target (T5): marks cancel_requested, aborts in-flight backend call, guards terminal write.
        """
        proxy = self._make_proxy_with_fake_gov()
        proxy.governor.effective_state = "paused"
        app = proxy.build_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            job = proxy.db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []}, "auto")
            running = proxy.db.dequeue_next()
            self.assertIsNotNone(running)
            self.assertEqual(running.status, "running")  # type: ignore[union-attr]

            async with aiohttp.ClientSession() as session:
                async with session.delete(f"http://127.0.0.1:{port}/queue/jobs/{job.id}") as resp:
                    self.assertEqual(resp.status, 404, "BASELINE BUG: running job cannot be cancelled")
        finally:
            await runner.cleanup()

    async def test_bug5_active_alias_silently_overwrites_requested_model(self) -> None:
        """Baseline: _execute_job overwrites payload['model'] with governor.active_alias.

        Target (T6): enforce model_policy ('auto' / 'default' / 'exact') and pinning; never silently substitute.
        """
        proxy = self._make_proxy_with_fake_gov()
        try:
            proxy.governor.active_alias = "qwen3-4b"
            job = proxy.db.enqueue(
                "/v1/chat/completions",
                {"model": "qwen3.6-35b-a3b", "messages": [{"role": "user", "content": "hi"}]},
                model_requested="qwen3.6-35b-a3b",
            )
            running = proxy.db.dequeue_next()
            await proxy._execute_job(running)  # type: ignore[arg-type]

            self.assertEqual(len(self.backend.requests), 1)
            sent_model = self.backend.requests[0].payload["model"]  # type: ignore[index]
            self.assertEqual(
                sent_model,
                "qwen3-4b",
                "BASELINE BUG: active_alias silently overwrote requested model",
            )
        finally:
            proxy.governor.close()
            proxy.db.close()

    def test_bug6_restart_recovery_requeues_running_jobs(self) -> None:
        """Baseline behavior: reopening QueueDB recovers 'running' jobs back to 'queued'."""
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
