"""T5 tests: preemption budget, sync waiter isolation, stream errors, and cancellation."""

from __future__ import annotations

import asyncio
import json
import unittest

import aiohttp
from aiohttp import web

from server import LocalAIProxy
from tests.fake_backend import FakeBackendConfig, FakeLlamaBackend
from tests.test_helpers import make_metrics, make_temp_dir, make_test_config, run_proxy_server


class WorkerStateMachineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir()
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.cfg = make_test_config(self.tmp.name, self.backend.port, max_retries=1)

    async def asyncTearDown(self) -> None:
        await self.backend.stop()
        self.tmp.cleanup()

    def _make_proxy(self) -> LocalAIProxy:
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.effective_state = "full"
        proxy.governor.active_profile = "idle"
        proxy.governor.active_alias = self.cfg["models"]["idle"]["alias"]
        proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=300.0)  # type: ignore[method-assign]

        async def fake_reconcile(queue_has_work: bool, *, job_running: bool = False) -> bool:
            return proxy.governor.effective_state != "paused"

        proxy.governor.reconcile = fake_reconcile  # type: ignore[method-assign]
        return proxy

    async def test_preempted_five_times_consumes_zero_retry_budget(self) -> None:
        proxy = self._make_proxy()
        calls = 0

        async def handler(request: web.Request) -> web.StreamResponse:
            nonlocal calls
            calls += 1
            if calls <= 5:
                proxy.governor.effective_state = "paused"
                proxy.governor.state_reason = "heavy GPU load detected (ext VRAM 8000 MB)"
                if request.transport is not None:
                    request.transport.abort()
                raise ConnectionResetError("preempted")
            return web.json_response(
                {
                    "id": "chatcmpl-final",
                    "object": "chat.completion",
                    "model": "qwen3.6-35b-a3b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            proxy.cfg["server"]["backend_port"] = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

            job = proxy.db.enqueue("/v1/chat/completions", {"model": "auto", "messages": []}, "auto")
            for i in range(5):
                proxy.governor.effective_state = "full"
                claimed = proxy.db.dequeue_next()
                self.assertIsNotNone(claimed)
                await proxy._execute_job(claimed)  # type: ignore[arg-type]
                st = proxy.db.get_job(job.id)
                self.assertEqual(st.status, "queued")  # type: ignore[union-attr]
                self.assertEqual(st.wait_reason, "preempted_heavy_gpu")  # type: ignore[union-attr]
                self.assertEqual(proxy.db.count_failure_attempts(job.id), 0)

            proxy.governor.effective_state = "full"
            claimed = proxy.db.dequeue_next()
            await proxy._execute_job(claimed)  # type: ignore[arg-type]
            done = proxy.db.get_job(job.id)
            self.assertEqual(done.status, "completed")  # type: ignore[union-attr]
            self.assertEqual(done.result["choices"][0]["message"]["content"], "done")  # type: ignore[index,union-attr]
            self.assertEqual(len(proxy.db.get_attempts(job.id)), 6)
        finally:
            await runner.cleanup()
            proxy.governor.close()
            proxy.db.close()

    async def test_mid_stream_preemption_emits_terminal_error_no_retry(self) -> None:
        proxy = self._make_proxy()

        async def stream_then_preempt(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n')
            await asyncio.sleep(0.02)
            proxy.governor.effective_state = "paused"
            proxy.governor.state_reason = "manual override (paused)"
            if request.transport is not None:
                request.transport.abort()
            raise ConnectionResetError("preempted mid-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", stream_then_preempt)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            proxy.cfg["server"]["backend_port"] = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

            async with run_proxy_server(proxy) as base_url:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{base_url}/v1/chat/completions",
                        json={"model": "auto", "messages": [], "stream": True},
                    ) as resp:
                        text = await resp.text()
                self.assertIn("part1", text)
                self.assertIn("stream_interrupted", text)
                self.assertEqual(text.count("part1"), 1)
                jobs = proxy.db.list_jobs()
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0]["status"], "failed")
                self.assertEqual(jobs[0]["error_code"], "stream_interrupted")
        finally:
            await runner.cleanup()

    async def test_running_cancel_aborts_backend_and_blocks_late_completion(self) -> None:
        proxy = self._make_proxy()
        started = asyncio.Event()

        async def on_start(rec) -> None:
            started.set()

        self.backend.on_request_started = on_start
        self.backend.enqueue_response(FakeBackendConfig(response_delay=0.5))

        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={"client": "app1", "payload": {"model": "auto", "messages": []}},
                ) as sub:
                    self.assertEqual(sub.status, 202)
                    job_id = (await sub.json())["job_id"]

                await asyncio.wait_for(started.wait(), timeout=2.0)

                async with session.delete(f"{base_url}/queue/jobs/{job_id}") as cancel_resp:
                    self.assertEqual(cancel_resp.status, 200)
                    body = await cancel_resp.json()
                    self.assertTrue(body["cancelled"])
                    self.assertEqual(body["status"], "cancelled")

                # Second cancel on terminal job is idempotent
                async with session.delete(f"{base_url}/queue/jobs/{job_id}") as cancel2:
                    self.assertEqual(cancel2.status, 200)
                    body2 = await cancel2.json()
                    self.assertFalse(body2["cancelled"])
                    self.assertEqual(body2["status"], "cancelled")

                # Simulate late backend completion write after cancel
                self.assertFalse(proxy.db.mark_completed(job_id, {"late": True}))
                await asyncio.sleep(0.05)
                job = proxy.db.get_job(job_id)
                self.assertEqual(job.status, "cancelled")  # type: ignore[union-attr]
                self.assertIsNone(job.result)  # type: ignore[union-attr]
                self.assertIsNone(proxy._current_job_id)
                self.assertEqual(len(self.backend.requests), 1)

    async def test_group_cancel_scoped_to_client_and_group(self) -> None:
        proxy = self._make_proxy()
        proxy.governor.effective_state = "paused"
        async with run_proxy_server(proxy) as base_url:
            j_g1_a = proxy.db.enqueue("/v1/chat/completions", {"messages": []}, client="c1", group_id="g1")
            j_g1_b = proxy.db.enqueue("/v1/chat/completions", {"messages": []}, client="c1", group_id="g1")
            j_g2 = proxy.db.enqueue("/v1/chat/completions", {"messages": []}, client="c1", group_id="g2")
            j_other_client = proxy.db.enqueue("/v1/chat/completions", {"messages": []}, client="c2", group_id="g1")

            async with aiohttp.ClientSession() as session:
                async with session.delete(f"{base_url}/queue/groups/g1?client=c1") as resp:
                    self.assertEqual(resp.status, 200)
                    data = await resp.json()
                    self.assertEqual(data["cancelled_count"], 2)
                    self.assertEqual(set(data["cancelled_job_ids"]), {j_g1_a.id, j_g1_b.id})

                async with session.delete(
                    f"{base_url}/queue/groups/g1",
                    data="{bad-json",
                    headers={"Content-Type": "application/json"},
                ) as bad_resp:
                    self.assertEqual(bad_resp.status, 400)

            self.assertEqual(proxy.db.get_job(j_g1_a.id).status, "cancelled")  # type: ignore[union-attr]
            self.assertEqual(proxy.db.get_job(j_g1_b.id).status, "cancelled")  # type: ignore[union-attr]
            self.assertEqual(proxy.db.get_job(j_g2.id).status, "queued")  # type: ignore[union-attr]
            self.assertEqual(proxy.db.get_job(j_other_client.id).status, "queued")  # type: ignore[union-attr]

    async def test_queued_cancel_requested_recovered_on_startup(self) -> None:
        from queue_db import QueueDB

        db_path = self.tmp.name + "/cancel-queued.db"
        db1 = QueueDB(db_path)
        job = db1.enqueue("/v1/chat/completions", {"messages": []}, client="c1")
        db1._conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job.id,))
        db1._conn.commit()
        db1.close()

        db2 = QueueDB(db_path)
        try:
            recovered = db2.get_job(job.id)
            self.assertEqual(recovered.status, "cancelled")  # type: ignore[union-attr]
            self.assertIsNone(db2.dequeue_next())
        finally:
            db2.close()


if __name__ == "__main__":
    unittest.main()
