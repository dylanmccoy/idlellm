"""T3 tests: RouterBackendAdapter preset generation, load/unload, and mode switching."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from backend_adapter import (
    DirectBackendAdapter,
    RouterBackendAdapter,
    create_backend_adapter,
    render_router_preset_ini,
)
from tests.fake_backend import FakeLlamaBackend
from tests.test_helpers import FakeProc, make_temp_dir, make_test_config


class RouterBackendAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir()
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.cfg = make_test_config(
            self.tmp.name,
            self.backend.port,
            extra_server={"backend_mode": "router"},
        )

    async def asyncTearDown(self) -> None:
        await self.backend.stop()
        self.tmp.cleanup()

    def test_factory_switches_direct_and_router(self) -> None:
        router = create_backend_adapter(self.cfg)
        self.assertIsInstance(router, RouterBackendAdapter)
        self.assertEqual(router.mode, "router")

        direct_cfg = dict(self.cfg)
        direct_cfg["server"] = dict(self.cfg["server"], backend_mode="direct")
        direct = create_backend_adapter(direct_cfg)
        self.assertIsInstance(direct, DirectBackendAdapter)

    def test_render_router_preset_ini_contains_both_profiles(self) -> None:
        self.cfg["models"]["low"]["jinja"] = False
        self.cfg["models"]["low"]["extra_args"] = ["--reasoning=off"]
        ini = render_router_preset_ini(self.cfg)
        self.assertIn("[qwen3.6-35b-a3b]", ini)
        self.assertIn("[qwen3-4b]", ini)
        self.assertIn("reasoning = off", ini)
        self.assertIn("jinja = true", ini)
        self.assertIn("jinja = false", ini)
        self.assertIn("n-gpu-layers = all", ini)
        self.assertIn("n-gpu-layers = 0", ini)

    async def test_router_ensure_loaded_switch_and_unload_wait_for_exit(self) -> None:
        adapter = RouterBackendAdapter(self.cfg)
        fake_proc = FakeProc(pid=77777)
        with (
            patch("backend_adapter.subprocess.Popen", return_value=fake_proc) as mock_popen,
            patch("backend_adapter._apply_windows_priority") as mock_prio,
        ):
            self.assertTrue(await adapter.ensure_loaded("idle"))
            self.assertTrue(adapter.is_loaded())
            self.assertEqual(adapter.active_info().profile, "idle")
            self.assertEqual(adapter.active_info().alias, "qwen3.6-35b-a3b")
            self.assertEqual(adapter.active_info().backend_mode, "router")
            args = mock_popen.call_args[0][0]
            self.assertIn("--models-max", args)
            self.assertIn("1", args)
            self.assertIn("--no-models-autoload", args)
            self.assertIn("--models-preset", args)
            preset_path = os.path.join(self.cfg["server"]["log_dir"], "router-models.ini")
            self.assertTrue(os.path.exists(preset_path))
            mock_prio.assert_called_with(77777, "normal", include_children=True)

            # Switch to low unloads previous model and applies below_normal priority
            self.assertTrue(await adapter.ensure_loaded("low"))
            self.assertEqual(adapter.active_info().profile, "low")
            mock_prio.assert_called_with(77777, "below_normal", include_children=True)

            # Unload calls /models/unload and terminates router process
            await adapter.unload()
            self.assertFalse(adapter.is_loaded())
            self.assertTrue(fake_proc.terminated)
            self.assertIsNone(adapter.active_info().pid)

        paths = [r.path for r in self.backend.requests]
        self.assertEqual(paths, ["/models/load", "/models/unload", "/models/load", "/models/unload"])

    async def test_router_load_error_cleans_up_process(self) -> None:
        adapter = RouterBackendAdapter(self.cfg)
        fake_proc = FakeProc(pid=88888)
        with (
            patch("backend_adapter.subprocess.Popen", return_value=fake_proc),
            patch("backend_adapter.RouterBackendAdapter._post_unload", return_value=False),
            patch("backend_adapter.aiohttp.ClientSession.post", side_effect=OSError("load failed")),
        ):
            self.assertFalse(await adapter.ensure_loaded("idle"))
            self.assertFalse(adapter.is_loaded())
            self.assertTrue(fake_proc.terminated)


if __name__ == "__main__":
    unittest.main()
