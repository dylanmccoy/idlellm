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
import psutil

log = logging.getLogger("idlellm.backend")

PRIORITY_MAP = {
    "idle": getattr(subprocess, "IDLE_PRIORITY_CLASS", 0x00000040),
    "below_normal": getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000),
    "normal": getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0x00000020),
}


def profile_config(cfg: dict[str, Any], profile: str) -> dict[str, Any]:
    """Coding changes the primary model's launch settings, never its identity."""
    if profile != "coding":
        return cfg["models"][profile]
    primary = cfg["models"]["idle"]
    overrides = primary.get("coding", {})
    if {"alias", "path", "revision"} & overrides.keys():
        raise ValueError("Coding overrides cannot change the primary model or revision")
    return {**primary, **overrides}


def launch_extra_args(m_cfg: dict[str, Any]) -> list[str]:
    """Return `extra_args` plus the draft model's flags when it fits this context.

    Speculative decoding only changes speed, so a missing draft file or a context
    too large to share VRAM with it falls back to plain decoding.
    """
    args = [str(a) for a in m_cfg.get("extra_args") or []]
    draft = m_cfg.get("draft")
    if not draft or int(m_cfg["ctx_size"]) > draft.get("max_ctx_size", float("inf")):
        return args
    if not os.path.exists(draft["path"]):
        log.warning("Draft model missing, continuing without it: %s", draft["path"])
        return args
    return [*args, "--spec-draft-model", draft["path"], *(str(a) for a in draft.get("extra_args") or [])]


def reads_images(m_cfg: dict[str, Any]) -> bool:
    """Return True if these launch settings load a vision projector that is on disk."""
    args = [str(a) for a in m_cfg.get("extra_args") or []]
    if "--no-mmproj" in args or "--no-mmproj-auto" in args:
        return False
    return any(flag in ("--mmproj", "-mm") and os.path.exists(path) for flag, path in zip(args, args[1:]))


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
        log_file = self._log_file
        self.proc = None
        self._log_file = None
        self.active_profile = None
        self.active_alias = None
        _terminate_process_tree_and_close(proc, log_file)

    async def unload(self) -> None:
        async with self._proc_lock:
            await asyncio.to_thread(self.unload_sync)

    async def ensure_loaded(self, profile: str) -> bool:
        async with self._proc_lock:
            if self.active_profile == profile and self.is_loaded():
                return True

            await asyncio.to_thread(self.unload_sync)

            srv_cfg = self.cfg["server"]
            m_cfg = profile_config(self.cfg, profile)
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
            cmd.extend(launch_extra_args(m_cfg))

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


def _terminate_process_tree_and_close(proc: Any, log_file: Any) -> None:
    """Terminate a backend subprocess and any recursive children, then close log_file."""
    if proc is not None and proc.poll() is None:
        children: list[psutil.Process] = []
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied, Exception):
            children = []
        for child in children:
            try:
                child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
        for child in children:
            try:
                if child.is_running():
                    child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    if log_file is not None:
        try:
            log_file.close()
        except Exception:
            pass


def _apply_windows_priority(pid: int | None, priority_name: str, *, include_children: bool = False) -> None:
    if pid is None or priority_name not in PRIORITY_MAP:
        return
    try:
        proc = psutil.Process(pid)
        proc.nice(PRIORITY_MAP[priority_name])
        if include_children:
            for child in proc.children(recursive=True):
                try:
                    child.nice(PRIORITY_MAP[priority_name])
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
    except Exception as exc:
        log.debug("Unable to set process priority (%s) on pid=%s: %s", priority_name, pid, exc)


def render_router_preset_ini(cfg: dict[str, Any], *, coding: bool = False) -> str:
    """Render an INI preset file for `llama-server --models-preset`."""
    lines: list[str] = []
    for profile in cfg["models"]:
        m_cfg = profile_config(cfg, "coding" if coding and profile == "idle" else profile)
        alias = m_cfg["alias"]
        lines.append(f"[{alias}]")
        lines.append(f"model = {m_cfg['path']}")
        lines.append(f"n-gpu-layers = {m_cfg['ngl']}")
        lines.append(f"ctx-size = {m_cfg['ctx_size']}")
        lines.append(f"flash-attn = {m_cfg['flash_attn']}")
        lines.append(f"cache-type-k = {m_cfg['cache_type_k']}")
        lines.append(f"cache-type-v = {m_cfg['cache_type_v']}")
        lines.append(f"load-mode = {m_cfg.get('load_mode', 'none')}")
        lines.append(f"threads = {m_cfg['threads']}")
        lines.append(f"parallel = {m_cfg.get('parallel', 1)}")
        jinja_val = m_cfg.get("jinja", True)
        lines.append(f"jinja = {'true' if jinja_val else 'false'}")
        extra = launch_extra_args(m_cfg)
        i = 0
        while i < len(extra):
            tok = str(extra[i])
            if tok.startswith("--"):
                key = tok[2:]
                if "=" in key:
                    k, v = key.split("=", 1)
                    lines.append(f"{k} = {v}")
                    i += 1
                    continue
                if i + 1 < len(extra) and not str(extra[i + 1]).startswith("--"):
                    lines.append(f"{key} = {extra[i + 1]}")
                    i += 2
                    continue
                lines.append(f"{key} = true")
            i += 1
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


class RouterBackendAdapter(BackendAdapter):
    """Experimental adapter driving `llama-server.exe` in router mode.

    Uses `--models-preset`, `--models-max 1`, and `--no-models-autoload` on the
    private loopback backend port (127.0.0.1:8081).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen[bytes] | None = None
        self.active_profile: str | None = None
        self.active_alias: str | None = None
        self._proc_lock = asyncio.Lock()
        self._log_file = None
        self._preset_path: str | None = None

    @property
    def mode(self) -> str:
        return "router"

    def _base_url(self) -> str:
        srv_cfg = self.cfg["server"]
        return f"http://{srv_cfg['backend_host']}:{srv_cfg['backend_port']}"

    def _router_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def is_loaded(self) -> bool:
        return self._router_alive() and self.active_profile is not None

    def active_info(self) -> ActiveBackendInfo:
        pid = self.proc.pid if self._router_alive() and self.proc is not None else None
        return ActiveBackendInfo(
            profile=self.active_profile,
            alias=self.active_alias,
            pid=pid,
            backend_mode=self.mode,
        )

    def _write_preset_file(self, *, coding: bool) -> str:
        srv_cfg = self.cfg["server"]
        os.makedirs(srv_cfg["log_dir"], exist_ok=True)
        preset_path = os.path.join(srv_cfg["log_dir"], "router-models.ini")
        with open(preset_path, "w", encoding="utf-8") as f:
            f.write(render_router_preset_ini(self.cfg, coding=coding))
        self._preset_path = preset_path
        return preset_path

    async def _ensure_router_running(self, *, coding: bool) -> bool:
        if self._router_alive():
            return True

        srv_cfg = self.cfg["server"]
        preset_path = self._write_preset_file(coding=coding)
        cmd = [
            srv_cfg["llama_server_path"],
            "--models-preset", preset_path,
            "--models-max", "1",
            "--no-models-autoload",
            "--host", srv_cfg["backend_host"],
            "--port", str(srv_cfg["backend_port"]),
        ]
        log_path = os.path.join(srv_cfg["log_dir"], "llama-server-router.log")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._log_file = open(log_path, "ab")
            self.proc = subprocess.Popen(
                cmd,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except Exception as exc:
            log.error("Failed to spawn llama-server router: %s", exc)
            self.unload_sync()
            return False

        health_url = f"{self._base_url()}/health"
        deadline = time.monotonic() + srv_cfg.get("backend_startup_timeout_seconds", 90)
        async with aiohttp.ClientSession() as session:
            while time.monotonic() < deadline:
                if not self._router_alive():
                    log.error("llama-server router exited early (see %s)", log_path)
                    self.unload_sync()
                    return False
                try:
                    async with session.get(health_url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        if resp.status == 200:
                            return True
                except Exception as exc:
                    log.debug("Router health check not ready yet: %s", exc)
                await asyncio.sleep(0.25)

        log.error("Timed out waiting for llama-server router health check.")
        self.unload_sync()
        return False

    async def _post_unload(self, alias: str) -> bool:
        url = f"{self._base_url()}/models/unload"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json={"model": alias},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    return resp.status == 200
        except Exception as exc:
            log.debug("Router /models/unload failed for %s: %s", alias, exc)
            return False

    async def ensure_loaded(self, profile: str) -> bool:
        async with self._proc_lock:
            if self.active_profile == profile and self._router_alive():
                return True

            m_cfg = profile_config(self.cfg, profile)
            if not os.path.exists(m_cfg["path"]):
                log.error("Model file missing: %s", m_cfg["path"])
                return False

            # The router reads its preset at launch. Both modes use one public alias.
            coding = profile == "coding"
            if self._router_alive() and coding != (self.active_profile == "coding"):
                await asyncio.to_thread(self.unload_sync)
            if not await self._ensure_router_running(coding=coding):
                return False

            alias = m_cfg["alias"]
            if self.active_alias and self.active_alias != alias:
                unloaded = await self._post_unload(self.active_alias)
                self.active_profile = None
                self.active_alias = None
                if not unloaded:
                    log.warning("Router unload API failed during switch; restarting router process.")
                    await asyncio.to_thread(self.unload_sync)
                    if not await self._ensure_router_running(coding=coding):
                        return False

            priority_name = m_cfg.get("process_priority", "normal")
            _apply_windows_priority(self.proc.pid if self.proc is not None else None, priority_name)

            load_url = f"{self._base_url()}/models/load"
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        load_url,
                        json={"model": alias},
                        timeout=aiohttp.ClientTimeout(total=self.cfg["server"].get("backend_startup_timeout_seconds", 90)),
                    ) as resp:
                        if resp.status != 200:
                            log.error("Router /models/load failed (%s): %s", resp.status, await resp.text())
                            await asyncio.to_thread(self.unload_sync)
                            return False
            except Exception as exc:
                log.error("Router /models/load error for %s: %s", alias, exc)
                await asyncio.to_thread(self.unload_sync)
                return False

            _apply_windows_priority(
                self.proc.pid if self.proc is not None else None,
                priority_name,
                include_children=True,
            )
            self.active_profile = profile
            self.active_alias = alias
            return True

    async def unload(self) -> None:
        async with self._proc_lock:
            alias = self.active_alias
            self.active_profile = None
            self.active_alias = None
            if alias and self._router_alive():
                unloaded = await self._post_unload(alias)
                if not unloaded:
                    log.warning("Router unload API failed for %s; terminating router process.", alias)
            await asyncio.to_thread(self.unload_sync)

    def unload_sync(self) -> None:
        proc = self.proc
        log_file = self._log_file
        self.proc = None
        self._log_file = None
        self.active_profile = None
        self.active_alias = None
        _terminate_process_tree_and_close(proc, log_file)


def create_backend_adapter(cfg: dict[str, Any]) -> BackendAdapter:
    """Instantiate the configured BackendAdapter (default: 'direct')."""
    mode = str(cfg.get("server", {}).get("backend_mode", "direct")).lower()
    if mode == "direct":
        return DirectBackendAdapter(cfg)
    if mode == "router":
        return RouterBackendAdapter(cfg)
    raise ValueError(f"Unsupported server.backend_mode: {mode!r}")
