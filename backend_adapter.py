"""Backend adapter seam isolating llama-server lifecycle from ResourceGovernor."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import aiohttp

log = logging.getLogger("idlellm.backend")

PRIORITY_MAP = {
    "idle": getattr(subprocess, "IDLE_PRIORITY_CLASS", 0x00000040),
    "below_normal": getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000),
    "normal": getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0x00000020),
}


@dataclass(frozen=True)
class ActiveBackendInfo:
    """Snapshot of the currently loaded backend state."""

    profile: str | None = None
    alias: str | None = None
    pid: int | None = None
    backend_mode: str = "direct"


class BackendAdapter(ABC):
    """Minimal interface for managing a local inference backend process/model."""

    @property
    @abstractmethod
    def mode(self) -> str:
        """Return adapter mode identifier ('direct' | 'router')."""

    @abstractmethod
    async def ensure_loaded(self, profile: str) -> bool:
        """Ensure the requested profile is loaded and healthy. Returns True on success."""

    @abstractmethod
    async def unload(self) -> None:
        """Stop/unload the active backend and wait until resources are released."""

    @abstractmethod
    def unload_sync(self) -> None:
        """Synchronous teardown used during process shutdown."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if a backend process/model is currently running."""

    @abstractmethod
    def active_info(self) -> ActiveBackendInfo:
        """Return snapshot of active profile, alias, PID, and mode."""

    def abort_hint(self) -> None:
        """Optional best-effort hint that an in-flight request is being aborted."""
        return None


class DirectBackendAdapter(BackendAdapter):
    """Baseline adapter launching a single llama-server.exe subprocess per profile."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen[bytes] | None = None
        self.active_profile: str | None = None
        self.active_alias: str | None = None
        self._proc_lock = asyncio.Lock()
        self._log_file = None

    @property
    def mode(self) -> str:
        return "direct"

    def is_loaded(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def active_info(self) -> ActiveBackendInfo:
        pid = self.proc.pid if self.is_loaded() and self.proc is not None else None
        return ActiveBackendInfo(
            profile=self.active_profile,
            alias=self.active_alias,
            pid=pid,
            backend_mode=self.mode,
        )

    def unload_sync(self) -> None:
        proc = self.proc
        self.proc = None
        self.active_profile = None
        self.active_alias = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    async def unload(self) -> None:
        async with self._proc_lock:
            await asyncio.to_thread(self.unload_sync)

    async def ensure_loaded(self, profile: str) -> bool:
        async with self._proc_lock:
            if self.active_profile == profile and self.is_loaded():
                return True

            await asyncio.to_thread(self.unload_sync)

            srv_cfg = self.cfg["server"]
            m_cfg = self.cfg["models"][profile]
            model_path = m_cfg["path"]
            if not os.path.exists(model_path):
                log.error("Model file missing: %s", model_path)
                return False

            cmd = [
                srv_cfg["llama_server_path"],
                "-m", model_path,
                "--alias", m_cfg["alias"],
                "--host", srv_cfg["backend_host"],
                "--port", str(srv_cfg["backend_port"]),
                "--n-gpu-layers", str(m_cfg["ngl"]),
                "--ctx-size", str(m_cfg["ctx_size"]),
                "--flash-attn", str(m_cfg["flash_attn"]),
                "--cache-type-k", str(m_cfg["cache_type_k"]),
                "--cache-type-v", str(m_cfg["cache_type_v"]),
                "--load-mode", str(m_cfg.get("load_mode", "none")),
                "--threads", str(m_cfg["threads"]),
                "--parallel", str(m_cfg.get("parallel", 1)),
            ]
            if m_cfg.get("jinja", True):
                cmd.append("--jinja")
            for arg in m_cfg.get("extra_args", []):
                cmd.append(str(arg))

            os.makedirs(srv_cfg["log_dir"], exist_ok=True)
            log_path = os.path.join(srv_cfg["log_dir"], f"llama-server-{profile}.log")
            creationflags = PRIORITY_MAP.get(m_cfg.get("process_priority", "normal"), PRIORITY_MAP["normal"])
            creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)

            log.info("Starting llama-server (%s -> %s)...", profile, m_cfg["alias"])
            try:
                self._log_file = open(log_path, "ab")
                self.proc = subprocess.Popen(
                    cmd,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                )
            except Exception as exc:
                log.error("Failed to spawn llama-server (%s): %s", profile, exc)
                self.unload_sync()
                return False

            health_url = f"http://{srv_cfg['backend_host']}:{srv_cfg['backend_port']}/health"
            deadline = time.monotonic() + srv_cfg.get("backend_startup_timeout_seconds", 90)
            async with aiohttp.ClientSession() as session:
                while time.monotonic() < deadline:
                    if self.proc.poll() is not None:
                        log.error("llama-server exited early with code %s (see %s)", self.proc.returncode, log_path)
                        self.unload_sync()
                        return False
                    try:
                        async with session.get(health_url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                            if resp.status == 200:
                                log.info("llama-server (%s) ready in VRAM/RAM.", m_cfg["alias"])
                                self.active_profile = profile
                                self.active_alias = m_cfg["alias"]
                                return True
                    except Exception as exc:
                        log.debug("Health check for %s not ready yet: %s", profile, exc)
                    await asyncio.sleep(0.5)

            log.error("Timed out waiting for llama-server (%s) health check.", profile)
            self.unload_sync()
            return False


def create_backend_adapter(cfg: dict[str, Any]) -> BackendAdapter:
    """Instantiate the configured BackendAdapter (default: 'direct')."""
    mode = str(cfg.get("server", {}).get("backend_mode", "direct")).lower()
    if mode == "direct":
        return DirectBackendAdapter(cfg)
    raise ValueError(f"Unsupported server.backend_mode: {mode!r}")
