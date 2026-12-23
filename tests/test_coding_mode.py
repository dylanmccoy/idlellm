"""Coding mode on an isolated queue with an in-memory GPU and fake HTTP backend."""

import asyncio
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
import yaml

import cli
from backend_adapter import (
    DirectBackendAdapter, RouterBackendAdapter, launch_extra_args, profile_config, reads_images,
    render_router_preset_ini,
)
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
            alias="muse-glimmer-1.5", ctx_size=8192, cache_type_k="f16", cache_type_v="f16",
            extra_args=["--no-mmproj", "--reasoning-effort", "low"],
            coding={"ctx_size": 262144, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
                    "extra_args": ["--no-mmproj", "--reasoning-effort", "high"]},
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
        self.assertEqual(gov.coding_context, "256k-q8")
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

    async def test_context_change_defers_reload_and_skips_unused_presets(self):
        gov = self.governor()
        gov.set_override("coding")
        self.assertTrue(await gov.reconcile(True))
        gov.set_override("coding", "256k-fp16")
        self.assertFalse(await gov.reconcile(True, job_running=True))
        self.assertEqual(gov.active_coding_context, "256k-q8")
        self.assertEqual(self.adapter.unload_calls, 0)
        self.assertTrue(await gov.reconcile(True))
        self.assertEqual(gov.active_coding_context, "256k-fp16")
        self.assertEqual(self.adapter.unload_calls, 1)
        gov.set_override("coding", "256k-fp16")
        self.assertTrue(await gov.reconcile(True))
        self.assertEqual(self.adapter.unload_calls, 1)
        gov.set_override("coding", "512k")
        self.assertFalse(await gov.reconcile(False))
        self.assertIsNone(gov.active_coding_context)
        self.assertFalse(self.adapter.is_loaded())
        self.assertEqual(self.adapter.load_calls, ["coding", "coding"])
        gov.set_override("auto")
        gov.set_override("coding")
        self.assertTrue(await gov.reconcile(True))
        self.assertEqual(gov.active_coding_context, "512k")

    async def test_change_during_load_never_dispatches_old_context(self):
        gov = self.governor()
        gov.set_override("coding", "64k")
        load = self.adapter.ensure_loaded

        async def change_context(profile):
            gov.set_override("coding", "128k")
            return await load(profile)

        self.adapter.ensure_loaded = change_context
        self.assertFalse(await gov.reconcile(True))
        self.assertFalse(self.adapter.is_loaded())
        self.assertTrue(await gov.reconcile(True))
        self.assertEqual(gov.active_coding_context, "128k")

    async def test_all_launch_presets_and_background_isolation(self):
        settings = [
            ("32k", 32768, "f16"), ("64k", 65536, "f16"), ("128k", 131072, "f16"),
            ("128k-q8", 131072, "q8_0"), ("256k-fp16", 262144, "f16"), ("256k-q8", 262144, "q8_0"), ("512k", 524288, "q8_0"),
        ]
        for adapter in (DirectBackendAdapter, RouterBackendAdapter):
            gov = self.governor()
            gov.backend = adapter(self.cfg)
            with (
                patch("backend_adapter.subprocess.Popen", side_effect=lambda *a, **kw: FakeProc()) as spawn,
                patch("backend_adapter._apply_windows_priority"),
            ):
                for key, tokens, cache in settings + [(None, 8192, "f16")]:
                    with self.subTest(backend=adapter.__name__, context=key):
                        self.metrics.idle_seconds = 300
                        gov.set_override("coding" if key else "auto", key)
                        self.assertTrue(await gov.reconcile(True))
                        self.assertEqual(gov.active_coding_context, key)
                        if adapter is DirectBackendAdapter:
                            args = spawn.call_args.args[0]
                            self.assertEqual(args[args.index("--ctx-size") + 1], str(tokens))
                            for flag in ("--cache-type-k", "--cache-type-v"):
                                self.assertEqual(args[args.index(flag) + 1], cache)
                        else:
                            ini = (Path(self.cfg["server"]["log_dir"]) / "router-models.ini").read_text()
                            primary = ini.split("[qwen3-4b]")[0]
                            self.assertIn(f"ctx-size = {tokens}", primary)
                            self.assertIn(f"cache-type-k = {cache}", primary)
                            self.assertIn(f"cache-type-v = {cache}", primary)
                await gov.stop_backend()

    async def test_draft_model_follows_context_limit_in_both_adapters(self):
        draft = Path(self.cfg["server"]["db_path"]).with_name("draft.gguf")
        self.cfg["models"]["idle"]["draft"] = {
            "path": str(draft), "max_ctx_size": 131072,
            "extra_args": ["--spec-type", "draft-dflash", "--spec-draft-n-max", 7],
        }
        gov = self.governor()

        def launched(key):
            gov.set_override("coding" if key else "auto", key)
            args = launch_extra_args(profile_config(self.cfg, "coding" if key else "idle"))
            ini = render_router_preset_ini(self.cfg, coding=bool(key))
            self.assertEqual("--spec-draft-model" in args, f"spec-draft-model = {draft}" in ini)
            self.assertNotIn("spec-draft-model", ini.split("[qwen3-4b]")[1])
            return args

        with self.assertLogs("idlellm.backend", level="WARNING"):
            self.assertNotIn("--spec-draft-model", launched("128k-q8"))
        draft.write_bytes(b"GGUF-DRAFT-FAKE")
        for key in (None, "32k", "128k-q8"):
            with self.subTest(context=key):
                self.assertEqual(launched(key)[-6:], [
                    "--spec-draft-model", str(draft), "--spec-type", "draft-dflash", "--spec-draft-n-max", "7",
                ])
        for key in ("256k-fp16", "256k-q8", "512k"):
            with self.subTest(context=key):
                self.assertNotIn("--spec-draft-model", launched(key))

    async def test_shipped_config_defaults_to_128k_q8_with_draft(self):
        cfg = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text(encoding="utf-8"))
        gov = ResourceGovernor(cfg, backend=self.adapter)
        self.addCleanup(gov.close)
        self.assertEqual(gov.coding_context, "128k-q8")
        with patch("backend_adapter.os.path.exists", return_value=True):
            for profile in ("idle", "coding"):
                self.assertIn("draft-dflash", launch_extra_args(profile_config(cfg, profile)))

    async def test_cli_context_updates_status_without_loading_and_rejects_invalid_choices(self):
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.backend = self.adapter
        proxy.governor.sample_metrics = lambda: self.metrics
        async with run_proxy_server(proxy) as url, aiohttp.ClientSession() as client:
            with (patch.object(cli, "BASE", url), patch("sys.argv", ["cli.py", "coding", "128K"]),
                  patch("sys.stdout", new_callable=io.StringIO) as output):
                await asyncio.to_thread(cli.main)
                self.assertEqual(json.loads(output.getvalue())["coding_context_label"], "128K FP16")
            for mode, context in [("coding", "256k"), ("coding", "512k-fp16"), ("auto", "64k")]:
                async with client.post(url + "/control/mode", json={
                    "override": mode, "coding_context": context,
                }) as response:
                    self.assertEqual(response.status, 400)
            async with client.get(url + "/control/status") as response:
                status = await response.json()
                self.assertEqual(status["override"], "coding")
                self.assertEqual(status["coding_context"], "128k")
                self.assertIsNone(status["active_coding_context"])
            async with client.get(url + "/capabilities") as response:
                model = (await response.json())["models"][0]
                self.assertEqual(model["ctx_size"], 8192)
                self.assertEqual(model["coding_ctx_size"], 131072)
            self.assertEqual(self.adapter.load_calls, [])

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
            for mode, size, effort in [("idle", "8192", "low"), ("coding", "262144", "high")]:
                self.assertTrue(await direct.ensure_loaded(mode))
                args = spawn.call_args.args[0]
                self.assertEqual(args[args.index("--ctx-size") + 1], size)
                self.assertEqual(args[args.index("--reasoning-effort") + 1], effort)
                self.assertIn("--no-mmproj", args)
                self.assertIn("muse-glimmer-1.5", args)
            await direct.unload()
            for mode, size in [("idle", "8192"), ("coding", "262144"), ("idle", "8192")]:
                self.assertTrue(await router.ensure_loaded(mode))
                ini = (Path(self.cfg["server"]["log_dir"]) / "router-models.ini").read_text()
                self.assertEqual(ini.count("[muse-glimmer-1.5]"), 1)
                self.assertIn("ctx-size = " + size, ini)
            await router.unload()

    def test_reads_images_needs_a_projector_on_disk(self):
        projector = Path(self.cfg["server"]["db_path"]).with_name("mmproj.gguf")
        args = ["--mmproj", str(projector), "--no-mmproj-offload"]
        self.assertFalse(reads_images({"extra_args": args}))
        projector.write_bytes(b"GGUF-MMPROJ-FAKE")
        self.assertTrue(reads_images({"extra_args": args}))
        self.assertTrue(reads_images({"extra_args": ["-mm", str(projector)]}))
        self.assertFalse(reads_images({"extra_args": [*args, "--no-mmproj"]}))
        self.assertFalse(reads_images({"extra_args": ["--mmproj"]}))
        self.assertFalse(reads_images({}))

    def test_shipped_config_reads_images_only_in_coding(self):
        cfg = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text(encoding="utf-8"))
        with patch("backend_adapter.os.path.exists", return_value=True):
            found = {p: reads_images(profile_config(cfg, p)) for p in ("idle", "coding", "low")}
        self.assertEqual(found, {"idle": False, "coding": True, "low": False})

    async def test_jobs_record_which_profile_ran_and_whether_it_reads_images(self):
        projector = Path(self.cfg["server"]["db_path"]).with_name("mmproj.gguf")
        projector.write_bytes(b"GGUF-MMPROJ-FAKE")
        self.cfg["models"]["idle"]["coding"]["extra_args"] = ["--mmproj", str(projector)]
        proxy = LocalAIProxy(self.cfg)
        proxy.governor.backend = self.adapter
        proxy.governor.sample_metrics = lambda: self.metrics

        async def forget_profile(_request):
            # A pause clears the profile while a reply can still be on its way.
            proxy.governor.active_profile = None

        self.backend.on_request_started = forget_profile
        async with run_proxy_server(proxy) as url, aiohttp.ClientSession() as client:
            async with client.get(url + "/capabilities") as response:
                models = (await response.json())["models"]
            self.assertEqual({m["alias"]: m["image_input_profiles"] for m in models},
                             {"muse-glimmer-1.5": ["coding"], "qwen3-4b": []})
            for mode, profile, image_input in (("full", "idle", False), ("coding", "coding", True)):
                for stream in (False, True):
                    with self.subTest(mode=mode, stream=stream):
                        proxy.governor.set_override(mode)
                        payload = {"model": "muse-glimmer-1.5", "messages": [], "stream": stream}
                        if stream:
                            async with client.post(url + "/v1/chat/completions", json=payload) as response:
                                job_id = response.headers["X-Queue-Job-Id"]
                                await asyncio.wait_for(response.read(), timeout=5)
                        else:
                            async with client.post(url + "/queue/submit", json={"payload": payload}) as response:
                                job_id = (await response.json())["job_id"]
                        async with asyncio.timeout(5):
                            while proxy.db.get_job(job_id).status != "completed":
                                await asyncio.sleep(0.02)
                        provenance = proxy.db.get_job(job_id).provenance
                        self.assertEqual(provenance["model_alias"], "muse-glimmer-1.5")
                        self.assertEqual(provenance["model_profile"], profile)
                        self.assertIs(provenance["image_input"], image_input)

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
                self.assertEqual(models[0]["coding_ctx_size"], 262144)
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
