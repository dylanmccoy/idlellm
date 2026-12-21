"""T6 tests: model_policy resolution, monthly swap pinning, HOL avoidance, and provenance."""

from __future__ import annotations

import asyncio
import os
import unittest

import aiohttp

from server import LocalAIProxy
from tests.fake_backend import FakeLlamaBackend
from tests.test_helpers import make_metrics, make_temp_dir, make_test_config, run_proxy_server


class ModelPolicyAndProvenanceTests(unittest.IsolatedAsyncioTestCase):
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
        proxy.governor.active_profile = None
        proxy.governor.active_alias = None
        proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=0.0)  # type: ignore[method-assign]

        async def fake_reconcile(queue_has_work: bool, *, job_running: bool = False) -> bool:
            return proxy.governor.effective_state != "paused"

        proxy.governor.reconcile = fake_reconcile  # type: ignore[method-assign]
        return proxy

    async def test_default_pinning_and_monthly_swap_missing_fails_explicitly(self) -> None:
        proxy = self._make_proxy()
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                # Submit while paused/unloaded: still resolves and pins primary revision
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={
                        "client": "recipe-app",
                        "model_policy": {"mode": "default"},
                        "payload": {"messages": [{"role": "user", "content": "hi"}]},
                    },
                ) as resp:
                    self.assertEqual(resp.status, 202)
                    job_id = (await resp.json())["job_id"]

            job = proxy.db.get_job(job_id)
            self.assertEqual(job.resolved_model, "qwen3.6-35b-a3b")  # type: ignore[union-attr]
            self.assertIsNotNone(job.model_revision)  # type: ignore[union-attr]

            # Monthly swap removes the old primary model file
            os.remove(self.cfg["models"]["idle"]["path"])

            # Unpause so worker checks eligibility and fails explicitly
            proxy.governor.effective_state = "low"
            proxy.governor.active_profile = "low"
            proxy.governor.active_alias = "qwen3-4b"
            proxy.governor._state_event.set()
            proxy.notify_work()
            await asyncio.sleep(0.25)

            failed = proxy.db.get_job(job_id)
            self.assertEqual(failed.status, "failed")  # type: ignore[union-attr]
            self.assertEqual(failed.error_code, "model_revision_missing")  # type: ignore[union-attr]
            self.assertFalse(failed.error_retryable)  # type: ignore[union-attr]
            self.assertEqual(len(self.backend.requests), 0)

    async def test_exact_unknown_model_rejected_without_fallback(self) -> None:
        proxy = self._make_proxy()
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={
                        "client": "recipe-app",
                        "model_policy": {"mode": "exact", "model": "nonexistent-model"},
                        "payload": {"messages": []},
                    },
                ) as resp:
                    self.assertEqual(resp.status, 404)
                    body = await resp.json()
                    self.assertEqual(body["error"]["code"], "model_not_found")
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={
                        "client": "recipe-app",
                        "model_policy": {"mode": "bogus"},
                        "payload": {"messages": []},
                    },
                ) as bad_mode:
                    self.assertEqual(bad_mode.status, 400)
                self.assertEqual(proxy.db.stats()["queued"], 0)

    async def test_swapped_file_at_same_path_fails_pinned_revision_no_stale_hash(self) -> None:
        proxy = self._make_proxy()
        proxy.model_registry.warm_cache()
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={
                        "model_policy": {"mode": "default"},
                        "payload": {"messages": [{"role": "user", "content": "hi"}]},
                    },
                ) as resp:
                    self.assertEqual(resp.status, 202)
                    job_id = (await resp.json())["job_id"]

            # Replace the file in-place with different content/size (do NOT re-warm cache)
            with open(self.cfg["models"]["idle"]["path"], "wb") as f:
                f.write(b"GGUF-IDLE-REPLACED-NEW-MODEL")

            proxy.governor.effective_state = "full"
            proxy.governor.active_profile = "idle"
            proxy.governor.active_alias = "qwen3.6-35b-a3b"
            proxy.governor._state_event.set()
            proxy.notify_work()

            for _ in range(40):
                st = proxy.db.get_job(job_id)
                if st and st.status == "failed":
                    break
                await asyncio.sleep(0.025)

            failed = proxy.db.get_job(job_id)
            self.assertEqual(failed.status, "failed")  # type: ignore[union-attr]
            self.assertEqual(failed.error_code, "model_revision_missing")  # type: ignore[union-attr]
            self.assertEqual(len(self.backend.requests), 0)

    async def test_ineligible_pinned_job_does_not_block_eligible_job(self) -> None:
        proxy = self._make_proxy()
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                # High-priority job pinned to idle model
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={
                        "priority": 10,
                        "model_policy": {"mode": "exact", "model": "qwen3.6-35b-a3b"},
                        "payload": {"messages": [{"role": "user", "content": "idle"}]},
                    },
                ) as r1:
                    self.assertEqual(r1.status, 202)
                    j_idle = (await r1.json())["job_id"]

                # Lower-priority job compatible with currently loaded low model
                async with session.post(
                    f"{base_url}/queue/submit",
                    json={
                        "priority": 1,
                        "model_policy": {"mode": "auto"},
                        "payload": {"messages": [{"role": "user", "content": "any"}], "temperature": 0.2},
                    },
                ) as r2:
                    self.assertEqual(r2.status, 202)
                    j_auto = (await r2.json())["job_id"]

            proxy.model_registry.warm_cache()
            proxy.governor.effective_state = "low"
            proxy.governor.active_profile = "low"
            proxy.governor.active_alias = "qwen3-4b"
            proxy.governor._state_event.set()
            proxy.notify_work()
            await asyncio.sleep(0.3)

            auto_done = proxy.db.get_job(j_auto)
            idle_wait = proxy.db.get_job(j_idle)
            self.assertEqual(auto_done.status, "completed")  # type: ignore[union-attr]
            self.assertEqual(idle_wait.status, "queued")  # type: ignore[union-attr]
            prov = auto_done.provenance  # type: ignore[union-attr]
            self.assertIsNotNone(prov)
            self.assertEqual(prov["model_alias"], "qwen3-4b")  # type: ignore[index]
            self.assertEqual(prov["backend_mode"], "direct")  # type: ignore[index]
            self.assertEqual(prov["sampling"]["temperature"], 0.2)  # type: ignore[index]
            self.assertIsNotNone(prov["artifact_fingerprint"]["sha256"])  # type: ignore[index]
            self.assertEqual(prov["token_counts"]["total_tokens"], 7)  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
