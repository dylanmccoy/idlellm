"""Shared helpers for isolated unit and integration tests."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from aiohttp import web

from governor import SystemMetrics


class FakeProc:
    """Minimal subprocess.Popen stand-in for governor tests."""

    def __init__(self, pid: int = 99999, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def make_metrics(
    idle_seconds: float = 300.0,
    gpu_util_percent: int = 0,
    vram_total_mb: int = 24576,
    vram_used_mb: int = 500,
    external_vram_mb: int = 0,
    gpu_power_w: float = 20.0,
    blocklist_hits: list[str] | None = None,
) -> SystemMetrics:
    return SystemMetrics(
        idle_seconds=idle_seconds,
        gpu_util_percent=gpu_util_percent,
        vram_total_mb=vram_total_mb,
        vram_used_mb=vram_used_mb,
        external_vram_mb=external_vram_mb,
        gpu_power_w=gpu_power_w,
        blocklist_hits=blocklist_hits or [],
    )


def make_test_config(
    temp_dir: str,
    backend_port: int,
    *,
    backend_host: str = "127.0.0.1",
    create_model_files: bool = True,
    max_retries: int = 1,
    request_timeout_seconds: float = 10.0,
    extra_server: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create an isolated config dict pointing only at temp_dir and backend_port."""
    idle_path = os.path.join(temp_dir, "idle-model.gguf")
    low_path = os.path.join(temp_dir, "low-model.gguf")
    if create_model_files:
        for p, data in ((idle_path, b"GGUF-IDLE-FAKE"), (low_path, b"GGUF-LOW-FAKE")):
            if not os.path.exists(p):
                with open(p, "wb") as f:
                    f.write(data)

    server_cfg: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 0,
        "backend_host": backend_host,
        "backend_port": backend_port,
        "llama_server_path": os.path.join(temp_dir, "nonexistent-llama-server.exe"),
        "db_path": os.path.join(temp_dir, "queue.db"),
        "log_dir": os.path.join(temp_dir, "logs"),
        "backend_startup_timeout_seconds": 5,
    }
    if extra_server:
        server_cfg.update(extra_server)

    return {
        "server": server_cfg,
        "models": {
            "idle": {
                "alias": "qwen3.6-35b-a3b",
                "path": idle_path,
                "ngl": "all",
                "ctx_size": 32768,
                "flash_attn": "on",
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "load_mode": "none",
                "jinja": True,
                "threads": 8,
                "parallel": 1,
                "process_priority": "normal",
                "extra_args": ["--reasoning", "off"],
            },
            "low": {
                "alias": "qwen3-4b",
                "path": low_path,
                "ngl": "0",
                "ctx_size": 16384,
                "flash_attn": "off",
                "cache_type_k": "f16",
                "cache_type_v": "f16",
                "load_mode": "none",
                "jinja": True,
                "threads": 4,
                "parallel": 1,
                "process_priority": "below_normal",
                "extra_args": ["--reasoning", "off"],
            },
        },
        "governor": {
            "poll_interval_seconds": 0.1,
            "idle_threshold_seconds": 180,
            "idle_enter_hysteresis_seconds": 0,
            "queue_empty_unload_grace_seconds": 120,
            "browsing_behavior": "paused",
            "heavy_detection": {
                "gpu_util_threshold_percent": 25,
                "external_vram_threshold_mb": 4500,
                "consecutive_checks_to_trigger": 1,
                "cooldown_after_heavy_seconds": 0,
                "process_blocklist": ["blender.exe"],
            },
        },
        "queue": {
            "request_timeout_seconds": request_timeout_seconds,
            "max_retries": max_retries,
            "default_profile": "auto",
        },
    }


def make_temp_dir(prefix: str = "idlellm-test-") -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix=prefix)


@asynccontextmanager
async def run_proxy_server(proxy: Any) -> AsyncIterator[str]:
    """Start a LocalAIProxy aiohttp app on an ephemeral 127.0.0.1 port with guaranteed cleanup."""
    app = proxy.build_app()
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        sockets = site._server.sockets  # type: ignore[union-attr]
        port = sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()
