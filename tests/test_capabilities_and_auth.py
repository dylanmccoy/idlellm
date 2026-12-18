"""T7 tests: GET /capabilities while unloaded and optional local admin token gating."""

from __future__ import annotations

import os
import unittest

import aiohttp

from server import LocalAIProxy
from tests.test_helpers import make_metrics, make_temp_dir, make_test_config, run_proxy_server


class CapabilitiesAndAdminAuthTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_proxy(self, *, admin_token_file: str | None = None) -> LocalAIProxy:
        extra = {"admin_token_file": admin_token_file} if admin_token_file else None
        cfg = make_test_config(self.tmp.name, backend_port=1, extra_server=extra)
        proxy = LocalAIProxy(cfg)
        proxy.governor.effective_state = "paused"
        proxy.governor.sample_metrics = lambda: make_metrics(idle_seconds=0.0)  # type: ignore[method-assign]
        return proxy

    async def test_capabilities_available_while_paused_and_unloaded(self) -> None:
        proxy = self._make_proxy()
        proxy.model_registry.warm_cache()
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{base_url}/capabilities") as resp:
                    self.assertEqual(resp.status, 200)
                    data = await resp.json()
        self.assertEqual(data["backend_mode"], "direct")
        self.assertFalse(data["native_decision_inference"])
        self.assertIn("structured_generation", data["supported_operations"])
        self.assertIn("classification_via_constrained_generation", data["supported_operations"])
        aliases = {m["alias"] for m in data["models"]}
        self.assertEqual(aliases, {"qwen3.6-35b-a3b", "qwen3-4b"})
        for m in data["models"]:
            self.assertTrue(m["available"])
            self.assertIsNotNone(m["revision"])
            self.assertIsNotNone(m["artifact_fingerprint"]["sha256"])
            self.assertIsInstance(m["ctx_size"], int)

    async def test_control_open_when_admin_token_unconfigured(self) -> None:
        proxy = self._make_proxy()
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{base_url}/control/status") as r1:
                    self.assertEqual(r1.status, 200)
                async with session.post(f"{base_url}/control/mode", json={"override": "paused"}) as r2:
                    self.assertEqual(r2.status, 200)
                async with session.get(f"{base_url}/") as dash:
                    self.assertEqual(dash.status, 200)
                    self.assertIn("X-Admin-Token", await dash.text())

    async def test_control_gated_when_admin_token_configured(self) -> None:
        token_path = os.path.join(self.tmp.name, "admin.token")
        with open(token_path, "w", encoding="utf-8") as f:
            f.write("super-secret-token\n")
        proxy = self._make_proxy(admin_token_file=token_path)
        async with run_proxy_server(proxy) as base_url:
            async with aiohttp.ClientSession() as session:
                # Missing token -> 401
                async with session.post(f"{base_url}/control/mode", json={"override": "paused"}) as r1:
                    self.assertEqual(r1.status, 401)
                async with session.get(f"{base_url}/control/status") as r2:
                    self.assertEqual(r2.status, 401)
                # Wrong token -> 401
                async with session.post(
                    f"{base_url}/control/mode",
                    json={"override": "paused"},
                    headers={"X-Admin-Token": "wrong"},
                ) as r3:
                    self.assertEqual(r3.status, 401)
                # Valid X-Admin-Token -> 200
                async with session.post(
                    f"{base_url}/control/mode",
                    json={"override": "paused"},
                    headers={"X-Admin-Token": "super-secret-token"},
                ) as r4:
                    self.assertEqual(r4.status, 200)
                # Valid Bearer token -> 200
                async with session.get(
                    f"{base_url}/control/status",
                    headers={"Authorization": "Bearer super-secret-token"},
                ) as r5:
                    self.assertEqual(r5.status, 200)
                # Public capabilities stays open
                async with session.get(f"{base_url}/capabilities") as r6:
                    self.assertEqual(r6.status, 200)

    async def test_control_fails_closed_on_empty_or_missing_token_file(self) -> None:
        empty_path = os.path.join(self.tmp.name, "empty.token")
        with open(empty_path, "w", encoding="utf-8") as f:
            f.write("   \n")
        for path in (empty_path, os.path.join(self.tmp.name, "missing.token")):
            proxy = self._make_proxy(admin_token_file=path)
            async with run_proxy_server(proxy) as base_url:
                async with aiohttp.ClientSession() as session:
                    async with session.get(f"{base_url}/control/status") as r1:
                        self.assertEqual(r1.status, 401)
                    async with session.post(f"{base_url}/control/mode", json={"override": "paused"}) as r2:
                        self.assertEqual(r2.status, 401)


if __name__ == "__main__":
    unittest.main()
