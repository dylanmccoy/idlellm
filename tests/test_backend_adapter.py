"""T2 tests: BackendAdapter seam, DirectBackendAdapter, and pause-before-stop ordering."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from backend_adapter import ActiveBackendInfo, BackendAdapter, DirectBackendAdapter, create_backend_adapter
from governor import ResourceGovernor
from tests.fake_backend import FakeLlamaBackend
from tests.test_helpers import FakeProc, make_metrics, make_temp_dir, make_test_config


class FakeAdapter(BackendAdapter):
    """In-memory BackendAdapter for verifying ResourceGovernor interactions."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.loaded = False
        self.profile: str | None = None
        self.alias: str | None = None
        self.unload_calls = 0
        self.load_calls: list[str] = []
        self.on_unload = None

    @property
    def mode(self) -> str:
        return "direct"

    async def ensure_loaded(self, profile: str) -> bool:
        self.load_calls.append(profile)
        self.loaded = True
        self.profile = profile
        self.alias = self.cfg["models"]["idle" if profile == "coding" else profile]["alias"]
        return True

    async def unload(self) -> None:
        self.unload_calls += 1
        if self.on_unload is not None:
            self.on_unload()
        self.loaded = False
        self.profile = None
        self.alias = None

    def unload_sync(self) -> None:
        self.unload_calls += 1
        self.loaded = False
        self.profile = None
        self.alias = None

    def is_loaded(self) -> bool:
        return self.loaded

    def active_info(self) -> ActiveBackendInfo:
        return ActiveBackendInfo(
            profile=self.profile,
            alias=self.alias,
            pid=4242 if self.loaded else None,
            backend_mode=self.mode,
        )


class BackendAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir()
        self.backend = FakeLlamaBackend()
        await self.backend.start()
        self.cfg = make_test_config(self.tmp.name, self.backend.port)

    async def asyncTearDown(self) -> None:
        await self.backend.stop()
        self.tmp.cleanup()

    def test_factory_defaults_to_direct_and_rejects_unknown(self) -> None:
        adapter = create_backend_adapter(self.cfg)
        self.assertIsInstance(adapter, DirectBackendAdapter)
        self.assertEqual(adapter.mode, "direct")

        bad_cfg = dict(self.cfg)
        bad_cfg["server"] = dict(self.cfg["server"], backend_mode="unknown")
        with self.assertRaises(ValueError):
            create_backend_adapter(bad_cfg)

    async def test_governor_publishes_paused_before_adapter_unload(self) -> None:
        adapter = FakeAdapter(self.cfg)
        gov = ResourceGovernor(self.cfg, backend=adapter)
        try:
            gov.sample_metrics = lambda: make_metrics(idle_seconds=300.0)  # type: ignore[method-assign]
            ready = await gov.reconcile(queue_has_work=True)
            self.assertTrue(ready)
            self.assertEqual(gov.effective_state, "full")
            self.assertEqual(gov.active_profile, "idle")
            self.assertEqual(adapter.load_calls, ["idle"])

            observed: list[tuple[str, str | None, str | None]] = []
            adapter.on_unload = lambda: observed.append((gov.effective_state, gov.active_profile, gov.active_alias))

            gov.sample_metrics = lambda: make_metrics(idle_seconds=0.0)  # type: ignore[method-assign]
            ready_after = await gov.reconcile(queue_has_work=True)
            self.assertFalse(ready_after)
            self.assertEqual(observed, [("paused", None, None)])
            self.assertEqual(adapter.unload_calls, 1)
            self.assertFalse(adapter.is_loaded())
        finally:
            gov.close()

    async def test_direct_adapter_ensure_loaded_and_unload_with_fake_popen(self) -> None:
        adapter = DirectBackendAdapter(self.cfg)
        fake_proc = FakeProc(pid=55555)
        with patch("backend_adapter.subprocess.Popen", return_value=fake_proc) as mock_popen:
            ok = await adapter.ensure_loaded("idle")
            self.assertTrue(ok)
            self.assertTrue(adapter.is_loaded())
            self.assertEqual(adapter.active_info().pid, 55555)
            self.assertEqual(adapter.active_info().alias, "qwen3.6-35b-a3b")
            # Second call with same profile reuses running process
            ok2 = await adapter.ensure_loaded("idle")
            self.assertTrue(ok2)
            self.assertEqual(mock_popen.call_count, 1)

            await adapter.unload()
            self.assertFalse(adapter.is_loaded())
            self.assertTrue(fake_proc.terminated)
            self.assertIsNone(adapter.active_info().pid)

    async def test_direct_adapter_missing_model_early_exit_and_switch(self) -> None:
        adapter = DirectBackendAdapter(self.cfg)
        self.assertIsNone(adapter.abort_hint())

        # Missing model returns False without spawning
        bad_cfg = dict(self.cfg)
        bad_cfg["models"] = {
            "idle": dict(self.cfg["models"]["idle"], path=self.tmp.name + "/missing.gguf"),
            "low": dict(self.cfg["models"]["low"]),
        }
        bad_adapter = DirectBackendAdapter(bad_cfg)
        self.assertFalse(await bad_adapter.ensure_loaded("idle"))
        self.assertFalse(bad_adapter.is_loaded())

        # Early process exit cleans up handle and returns False
        exited_proc = FakeProc(pid=11111, returncode=1)
        with patch("backend_adapter.subprocess.Popen", return_value=exited_proc):
            self.assertFalse(await adapter.ensure_loaded("idle"))
            self.assertFalse(adapter.is_loaded())
            self.assertIsNone(adapter._log_file)

        # Spawn exception closes log file cleanly
        with patch("backend_adapter.subprocess.Popen", side_effect=OSError("missing binary")):
            self.assertFalse(await adapter.ensure_loaded("idle"))
            self.assertIsNone(adapter._log_file)

        # Switching profile unloads previous process before spawning new one
        p1 = FakeProc(pid=22222)
        p2 = FakeProc(pid=33333)
        with patch("backend_adapter.subprocess.Popen", side_effect=[p1, p2]):
            self.assertTrue(await adapter.ensure_loaded("idle"))
            self.assertTrue(await adapter.ensure_loaded("low"))
            self.assertTrue(p1.terminated)
            self.assertEqual(adapter.active_info().profile, "low")
            self.assertEqual(adapter.active_info().pid, 33333)
            await adapter.unload()
            self.assertTrue(p2.terminated)


if __name__ == "__main__":
    unittest.main()
