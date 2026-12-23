"""T8 tests: zero-dependency Python client, restart resilience, and provenance."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

CLIENT_SRC = str(Path(__file__).resolve().parents[1] / "clients" / "python" / "src")
if CLIENT_SRC not in sys.path:
    sys.path.insert(0, CLIENT_SRC)

from idlellm_client import (  # noqa: E402
    IdempotencyConflictError,
    IdleLLMClient,
    IdleLLMError,
    JobNotFoundError,
    ModelPolicyError,
)
from server import LocalAIProxy  # noqa: E402
from tests.fake_backend import FakeLlamaBackend  # noqa: E402
from tests.test_helpers import make_metrics, make_temp_dir, make_test_config, run_proxy_server  # noqa: E402


class PythonClientIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir()
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.cfg = make_test_config(self.tmp.name, self.backend.port)

    async def asyncTearDown(self) -> None:
        await self.backend.stop()
        self.tmp.cleanup()

    def _make_proxy(self) -> LocalAIProxy:
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.effective_state = "paused"
        proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=0.0)  # type: ignore[method-assign]

        async def fake_reconcile(queue_has_work: bool, *, job_running: bool = False) -> bool:
            return proxy.governor.effective_state != "paused"

        proxy.governor.reconcile = fake_reconcile  # type: ignore[method-assign]
        return proxy

    async def test_submit_paused_restart_poll_recovery_completes_once(self) -> None:
        # Phase 1: submit while paused, verify capabilities while unloaded, then stop server (restart)
        p1 = self._make_proxy()
        async with run_proxy_server(p1) as base_url:
            client = IdleLLMClient(base_url, client="recipe-app", timeout=5.0)
            caps = await asyncio.to_thread(client.capabilities)
            self.assertEqual(caps["backend_mode"], "direct")

            sub = await asyncio.to_thread(
                client.submit,
                {"messages": [{"role": "user", "content": "parse"}]},
                idempotency_key="import-42",
                group_id="batch-1",
                model_policy={"mode": "default"},
            )
            job_id = sub["job_id"]
            self.assertFalse(sub["deduplicated"])

            # Idempotent retry returns same job ID
            sub2 = await asyncio.to_thread(
                client.submit,
                {"messages": [{"role": "user", "content": "parse"}]},
                idempotency_key="import-42",
                group_id="batch-1",
                model_policy={"mode": "default"},
            )
            self.assertEqual(sub2["job_id"], job_id)
            self.assertTrue(sub2["deduplicated"])

            # Conflicting retry raises IdempotencyConflictError
            with self.assertRaises(IdempotencyConflictError):
                await asyncio.to_thread(
                    client.submit,
                    {"messages": [{"role": "user", "content": "different"}]},
                    idempotency_key="import-42",
                    group_id="batch-1",
                    model_policy={"mode": "default"},
                )

            # Unknown exact model raises ModelPolicyError
            with self.assertRaises(ModelPolicyError):
                await asyncio.to_thread(
                    client.submit,
                    {"messages": []},
                    model_policy={"mode": "exact", "model": "does-not-exist"},
                )

        # Phase 2: simulate transient poll drop while server is down, then restart with same DB
        p2 = self._make_proxy()
        async with run_proxy_server(p2) as base_url2:
            client2 = IdleLLMClient(base_url2, client="recipe-app", timeout=5.0)
            orig_get = client2.get_job
            calls = 0

            def flaky_get(jid: str, *, timeout: float | None = None):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise IdleLLMError("simulated poll drop")
                return orig_get(jid, timeout=timeout)

            client2.get_job = flaky_get  # type: ignore[method-assign]

            async def unpause_soon() -> None:
                await asyncio.sleep(0.1)
                p2.governor.effective_state = "full"
                p2.governor.active_profile = "idle"
                p2.governor.active_alias = self.cfg["models"]["idle"]["alias"]
                p2.governor._state_event.set()
                p2.notify_work()

            t = asyncio.create_task(unpause_soon())
            result = await asyncio.to_thread(
                client2.wait_for_job,
                job_id,
                poll_interval=0.05,
                max_interval=0.2,
                timeout=5.0,
            )
            await t

            self.assertEqual(result["id"], job_id)
            self.assertEqual(result["status"], "completed")
            self.assertGreaterEqual(calls, 2)
            self.assertEqual(result["provenance"]["model_alias"], "qwen3.6-35b-a3b")
            self.assertEqual(len(self.backend.requests), 1)
            self.assertEqual(len(p2.db.list_jobs()), 1)

            with self.assertRaises(JobNotFoundError):
                await asyncio.to_thread(orig_get, "missing-job-id")

            # Pause so the worker cannot finish these jobs before they are cancelled.
            p2.governor.effective_state = "paused"

            # Group cancel API smoke test
            g_sub = await asyncio.to_thread(
                client2.submit,
                {"messages": []},
                group_id="g-cancel",
            )
            c_res = await asyncio.to_thread(client2.cancel_group, "g-cancel")
            self.assertEqual(c_res["cancelled_count"], 1)
            self.assertEqual(c_res["cancelled_job_ids"], [g_sub["job_id"]])

            # Single job cancel API smoke test
            s_sub = await asyncio.to_thread(client2.submit, {"messages": []})
            p2.governor.effective_state = "paused"
            sc_res = await asyncio.to_thread(client2.cancel_job, s_sub["job_id"])
            self.assertTrue(sc_res["cancelled"])
            self.assertEqual(sc_res["status"], "cancelled")

            # Transient 503 during polling retries cleanly without resubmitting
            retry_calls = 0

            def flaky_503(jid: str, *, timeout: float | None = None):
                nonlocal retry_calls
                retry_calls += 1
                if retry_calls == 1:
                    raise IdleLLMError("service unavailable", status=503)
                return orig_get(jid, timeout=timeout)

            client2.get_job = flaky_503  # type: ignore[method-assign]
            polled = await asyncio.to_thread(client2.wait_for_job, job_id, poll_interval=0.01, timeout=2.0)
            self.assertEqual(polled["status"], "completed")
            self.assertEqual(retry_calls, 2)


if __name__ == "__main__":
    unittest.main()
