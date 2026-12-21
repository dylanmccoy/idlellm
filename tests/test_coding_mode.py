"""Coding mode on an isolated queue with an in-memory GPU and fake HTTP backend."""

import asyncio
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp

import cli
from backend_adapter import DirectBackendAdapter, RouterBackendAdapter
from governor import ResourceGovernor
from server import LocalAIProxy
from tests.fake_backend import FakeLlamaBackend
from tests.test_backend_adapter import FakeAdapter
from tests.test_helpers import FakeProc, make_metrics, make_temp_dir, make_test_config, run_proxy_server


class CodingModeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = make_temp_dir()
        self.addCleanup(tmp.cleanup)
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.addAsyncCleanup(self.backend.stop)
        self.cfg = make_test_config(tmp.name, self.backend.port)
        primary = self.cfg["models"]["idle"]
        primary.update(
            alias="muse-glimmer-1.5", ctx_size=8192,
            extra_args=["--no-mmproj", "--reasoning-effort", "low"],
            coding={"ctx_size": 32768, "extra_args": ["--no-mmproj", "--reasoning-effort", "high"]},
        )
        self.cfg["governor"].update(queue_empty_unload_grace_seconds=30, coding_unload_grace_seconds=120)
        self.adapter = FakeAdapter(self.cfg)
        self.metrics = make_metrics(idle_seconds=0)

    def governor(self):
        gov = ResourceGovernor(self.cfg, backend=self.adapter)
        self.addCleanup(gov.close)
        gov.sample_metrics = lambda: self.metrics
        return gov

    async def test_coding_on_demand_while_typing_then_auto_unload(self):
        gov = self.governor()
        gov.set_override("coding")
        self.assertFalse(await gov.reconcile(False))
        self.assertEqual(self.adapter.load_calls, [])
        self.assertTrue(await gov.reconcile(True))
        self.assertEqual(gov.active_alias, "muse-glimmer-1.5")
        self.assertEqual(gov.effective_state, "coding")
        with patch("governor.time") as timer:
            clock = timer.monotonic
            clock.return_value = 1000
            self.assertTrue(await gov.reconcile(False))
            clock.return_value += 119
            self.assertTrue(await gov.reconcile(False))
            self.assertTrue(await gov.reconcile(True))
            self.assertTrue(await gov.reconcile(False))
            clock.return_value += 120
            self.assertFalse(await gov.reconcile(False))
        self.assertFalse(self.adapter.is_loaded())
        self.assertEqual(self.adapter.load_calls, ["coding"])
        self.assertEqual(gov.override, "coding")
        self.assertTrue(await gov.reconcile(True))
        gov.set_override("auto")
        self.assertFalse(await gov.reconcile(True))
        self.assertFalse(self.adapter.is_loaded())
        self.metrics.idle_seconds = 300
        with patch("governor.time") as timer:
            clock = timer.monotonic
            clock.return_value = 2000
            self.assertTrue(await gov.reconcile(True))
            self.assertEqual(gov.active_profile, "idle")
            self.assertTrue(await gov.reconcile(False))
            clock.return_value += 30
            self.assertFalse(await gov.reconcile(False))

    async def test_coding_respects_blocklist_gpu_pressure_and_cooldown(self):
        heavy = self.cfg["governor"]["heavy_detection"]
        heavy.update(cooldown_after_heavy_seconds=20, min_free_vram_mb=2048)
        gov = self.governor()
        gov.set_override("coding")
        with patch("governor.time") as timer:
            clock = timer.monotonic
            clock.return_value = 1000
            self.metrics.gpu_util_percent = 90
            self.assertFalse(await gov.reconcile(True))
            self.metrics.gpu_util_percent = 0
            self.assertFalse(await gov.reconcile(True))
            clock.return_value += 21
            self.assertTrue(await gov.reconcile(True))
            self.metrics.gpu_util_percent = 100  # Our own inference is allowed.
            self.assertTrue(await gov.reconcile(True))
            self.metrics.gpu_util_percent = 0
            for pressure in (dict(external_vram_mb=5000), dict(vram_used_mb=23500),
                             dict(blocklist_hits=["blender.exe"])):
                self.metrics = make_metrics(idle_seconds=0, **pressure)
                self.assertFalse(await gov.reconcile(True, job_running=True))
                self.assertFalse(self.adapter.is_loaded())
                self.metrics = make_metrics(idle_seconds=0)
                clock.return_value += 21
                self.assertTrue(await gov.reconcile(True))

    async def test_switch_waits_for_running_job_and_avoids_empty_reload(self):
        gov = self.governor()
        self.metrics.idle_seconds = 300
        self.assertTrue(await gov.reconcile(True))
        gov.set_override("coding")
        self.assertFalse(await gov.reconcile(True, job_running=True))
        self.assertEqual(self.adapter.load_calls, ["idle"])
        self.assertFalse(await gov.reconcile(False))
        self.assertFalse(self.adapter.is_loaded())
        self.assertTrue(await gov.reconcile(True))
        self.assertEqual(self.adapter.load_calls, ["idle", "coding"])

    async def test_game_starting_during_cold_load_prevents_dispatch(self):
        gov = self.governor()
        gov.set_override("coding")
        self.cfg["governor"]["heavy_detection"]["consecutive_checks_to_trigger"] = 2
        self.metrics.gpu_util_percent = 90
        self.assertFalse(await gov.reconcile(True))
        self.assertEqual(self.adapter.load_calls, [])
        self.metrics.gpu_util_percent = 0
        load = self.adapter.ensure_loaded

        async def start_game(profile):
            self.metrics.blocklist_hits = ["blender.exe"]
            return await load(profile)

        self.adapter.ensure_loaded = start_game
        self.assertFalse(await gov.reconcile(True))
        self.assertFalse(self.adapter.is_loaded())
        self.assertIn("blocked app", gov.state_reason)

    async def test_direct_and_router_switch_context_without_changing_alias(self):
        direct = DirectBackendAdapter(self.cfg)
        router = RouterBackendAdapter(self.cfg)
        with (
            patch("backend_adapter.subprocess.Popen", side_effect=lambda *a, **kw: FakeProc()) as spawn,
            patch("backend_adapter._apply_windows_priority"),
        ):
            for mode, size, effort in [("idle", "8192", "low"), ("coding", "32768", "high")]:
                self.assertTrue(await direct.ensure_loaded(mode))
                args = spawn.call_args.args[0]
                self.assertEqual(args[args.index("--ctx-size") + 1], size)
                self.assertEqual(args[args.index("--reasoning-effort") + 1], effort)
                self.assertIn("--no-mmproj", args)
                self.assertIn("muse-glimmer-1.5", args)
            await direct.unload()
            for mode, size in [("idle", "8192"), ("coding", "32768"), ("idle", "8192")]:
                self.assertTrue(await router.ensure_loaded(mode))
                ini = (Path(self.cfg["server"]["log_dir"]) / "router-models.ini").read_text()
                self.assertEqual(ini.count("[muse-glimmer-1.5]"), 1)
                self.assertIn("ctx-size = " + size, ini)
            await router.unload()

    async def test_cli_prioritizes_live_chat_over_background_and_ignores_cpu_only_work(self):
        self.cfg["governor"]["coding_unload_grace_seconds"] = 0
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.backend = self.adapter
        proxy.governor.sample_metrics = lambda: self.metrics
        async with run_proxy_server(proxy) as url, aiohttp.ClientSession() as client:
            async with client.get(url + "/") as response:
                self.assertIn('data-mode="coding"', await response.text())
            async with client.get(url + "/capabilities") as response:
                models = (await response.json())["models"]
                self.assertEqual(models[0]["coding_ctx_size"], 32768)
            for alias in ("qwen3-4b", "auto"):
                async with client.post(url + "/queue/submit", json={
                    "payload": {"model": alias, "messages": [], "seed": 1}, "priority": 10,
                }) as response:
                    self.assertEqual(response.status, 202)
            # Streaming headers confirm the client is waiting before mode selection.
            async with client.post(url + "/v1/chat/completions", json={
                "model": "muse-glimmer-1.5", "messages": [], "seed": 2, "stream": True,
            }) as stream:
                with (patch.object(cli, "BASE", url), patch("sys.argv", ["cli.py", "coding"]),
                      patch("sys.stdout", new_callable=io.StringIO) as output):
                    await asyncio.to_thread(cli.main)
                    self.assertIn('"override": "coding"', output.getvalue())
                self.assertIn("[DONE]", await asyncio.wait_for(stream.text(), timeout=5))
            async with asyncio.timeout(5):
                while proxy.db.stats()["completed"] < 2 or self.adapter.is_loaded():
                    await asyncio.sleep(0.02)
            self.assertEqual([r.payload["seed"] for r in self.backend.requests], [2, 1])
            self.assertEqual(proxy.db.stats()["queued"], 1)
            self.assertEqual(self.adapter.load_calls, ["coding"])
