"""Windows resource monitor, mode state machine, and llama-server lifecycle manager."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import aiohttp
import psutil
import pynvml

log = logging.getLogger("local_ai.governor")


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def get_windows_idle_seconds() -> float:
    """Return seconds elapsed since the last keyboard or mouse input on Windows."""
    lii = _LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
        tick_now = ctypes.windll.kernel32.GetTickCount()
        elapsed_ms = (tick_now - lii.dwTime) & 0xFFFFFFFF
        return elapsed_ms / 1000.0
    return 0.0


PRIORITY_MAP = {
    "idle": getattr(subprocess, "IDLE_PRIORITY_CLASS", 0x00000040),
    "below_normal": getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000),
    "normal": getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0x00000020),
}


@dataclass
class SystemMetrics:
    idle_seconds: float
    gpu_util_percent: int
    vram_total_mb: int
    vram_used_mb: int
    external_vram_mb: int
    gpu_power_w: float
    blocklist_hits: list[str]


class ResourceGovernor:
    """Monitors Windows idle/GPU state and controls the active llama-server process."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.override: str = "auto"  # auto | paused | low | full
        self.effective_state: str = "paused"  # paused | low | full
        self.state_reason: str = "startup"
        self.active_profile: str | None = None
        self.active_alias: str | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.last_metrics: SystemMetrics | None = None

        self._nvml_ok = False
        self._nvml_handle = None
        self._init_nvml()

        self._heavy_streak = 0
        self._heavy_cooldown_until = 0.0
        self._idle_ready_since: float | None = None
        self._queue_empty_since: float | None = None
        self._proc_lock = asyncio.Lock()
        self._state_event = asyncio.Event()
        self._log_file = None

    def _init_nvml(self) -> None:
        try:
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml_ok = True
        except Exception as exc:
            log.warning("NVML init failed (%s); falling back to process-only heavy detection.", exc)
            self._nvml_ok = False

    def close(self) -> None:
        """Cleanly terminate llama-server and shutdown NVML."""
        self.stop_backend_sync()
        if self._nvml_ok:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_ok = False

    def sample_metrics(self) -> SystemMetrics:
        """Collect current Windows idle time, GPU utilization/VRAM, and blocklist matches."""
        idle_s = get_windows_idle_seconds()
        blocklist = {p.lower() for p in self.cfg["governor"]["heavy_detection"].get("process_blocklist", [])}
        hits: list[str] = []
        if blocklist:
            for proc in psutil.process_iter(["name"]):
                try:
                    name = (proc.info["name"] or "").lower()
                    if name in blocklist:
                        hits.append(proc.info["name"])
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

        gpu_util = 0
        vram_total_mb = 0
        vram_used_mb = 0
        external_vram_mb = 0
        gpu_power_w = 0.0
        own_pid = self.proc.pid if self.proc and self.proc.poll() is None else -1

        if self._nvml_ok and self._nvml_handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                gpu_util = int(util.gpu)
                vram_total_mb = int(mem.total // (1024 * 1024))
                vram_used_mb = int(mem.used // (1024 * 1024))
                try:
                    gpu_power_w = pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle) / 1000.0
                except Exception:
                    gpu_power_w = 0.0

                seen_pids: dict[int, int] = {}
                for fn in (
                    pynvml.nvmlDeviceGetComputeRunningProcesses,
                    pynvml.nvmlDeviceGetGraphicsRunningProcesses,
                ):
                    try:
                        for p in fn(self._nvml_handle):
                            used = int((p.usedGpuMemory or 0) // (1024 * 1024))
                            if p.pid != own_pid:
                                seen_pids[p.pid] = max(seen_pids.get(p.pid, 0), used)
                    except Exception:
                        pass
                external_vram_mb = sum(seen_pids.values())
            except Exception as exc:
                log.debug("NVML sample error: %s", exc)

        metrics = SystemMetrics(
            idle_seconds=idle_s,
            gpu_util_percent=gpu_util,
            vram_total_mb=vram_total_mb,
            vram_used_mb=vram_used_mb,
            external_vram_mb=external_vram_mb,
            gpu_power_w=gpu_power_w,
            blocklist_hits=sorted(set(hits)),
        )
        self.last_metrics = metrics
        return metrics

    def evaluate_desired_state(self, metrics: SystemMetrics, queue_has_work: bool) -> tuple[str, str]:
        """Determine desired state ('paused' | 'low' | 'full') and human-readable reason."""
        if self.override != "auto":
            return self.override, f"manual override ({self.override})"

        gov_cfg = self.cfg["governor"]
        heavy_cfg = gov_cfg["heavy_detection"]
        now = time.monotonic()

        if metrics.blocklist_hits:
            self._heavy_streak = heavy_cfg.get("consecutive_checks_to_trigger", 2)
            self._heavy_cooldown_until = now + heavy_cfg.get("cooldown_after_heavy_seconds", 20)
            self._idle_ready_since = None
            return "paused", f"blocked app running: {', '.join(metrics.blocklist_hits)}"

        own_running = self.proc is not None and self.proc.poll() is None
        gpu_busy_external = (
            metrics.external_vram_mb >= heavy_cfg.get("external_vram_threshold_mb", 4500)
            or (not own_running and metrics.gpu_util_percent >= heavy_cfg.get("gpu_util_threshold_percent", 25))
        )

        if gpu_busy_external:
            self._heavy_streak += 1
        else:
            self._heavy_streak = 0

        if self._heavy_streak >= heavy_cfg.get("consecutive_checks_to_trigger", 2):
            self._heavy_cooldown_until = now + heavy_cfg.get("cooldown_after_heavy_seconds", 20)
            self._idle_ready_since = None
            return "paused", (
                f"heavy GPU load detected (ext VRAM {metrics.external_vram_mb} MB, GPU {metrics.gpu_util_percent}%)"
            )

        if now < self._heavy_cooldown_until:
            self._idle_ready_since = None
            return "paused", "cooling down after heavy GPU activity"

        idle_thresh = gov_cfg.get("idle_threshold_seconds", 180)
        if metrics.idle_seconds < idle_thresh:
            self._idle_ready_since = None
            browsing_mode = gov_cfg.get("browsing_behavior", "paused")
            if browsing_mode == "low":
                return "low", f"active desktop ({metrics.idle_seconds:.0f}s idle) -> low profile"
            return "paused", f"active desktop ({metrics.idle_seconds:.0f}s idle < {idle_thresh}s)"

        # User is idle; require brief hysteresis before loading heavy 18 GB model
        if self._idle_ready_since is None:
            self._idle_ready_since = now
        hyst = gov_cfg.get("idle_enter_hysteresis_seconds", 15)
        if (now - self._idle_ready_since) < hyst:
            return self.effective_state if self.effective_state != "full" else "full", "entering idle hysteresis"

        if not queue_has_work:
            if not own_running:
                return "paused", "idle (queue empty, keeping VRAM free)"
            if self._queue_empty_since is None:
                self._queue_empty_since = now
            grace = gov_cfg.get("queue_empty_unload_grace_seconds", 120)
            if (now - self._queue_empty_since) >= grace:
                return "paused", f"idle (queue empty for {grace}s, unloading VRAM)"
        else:
            self._queue_empty_since = None

        return "full", f"PC idle ({metrics.idle_seconds:.0f}s)"

    async def reconcile(self, queue_has_work: bool) -> bool:
        """Sample metrics, compute desired state, and start/stop llama-server if needed."""
        metrics = self.sample_metrics()
        desired_state, reason = self.evaluate_desired_state(metrics, queue_has_work)
        self.state_reason = reason

        if desired_state == "paused":
            if self.proc is not None and self.proc.poll() is None:
                log.info("Stopping llama-server (%s)", reason)
                await self.stop_backend()
            changed = self.effective_state != "paused"
            self.effective_state = "paused"
            self.active_profile = None
            self.active_alias = None
            if changed:
                self._state_event.set()
            return False

        target_profile = "idle" if desired_state == "full" else "low"
        if not os.path.exists(self.cfg["models"][target_profile]["path"]):
            fallback = "low" if target_profile == "idle" else "idle"
            if os.path.exists(self.cfg["models"][fallback]["path"]):
                log.warning("Model for '%s' not found; falling back to '%s'.", target_profile, fallback)
                target_profile = fallback
        model_cfg = self.cfg["models"][target_profile]

        # If queue is empty past grace period in auto mode, keep VRAM free
        if self.override == "auto" and not queue_has_work:
            own_running = self.proc is not None and self.proc.poll() is None
            if not own_running:
                self.effective_state = "paused"
                self.state_reason = "idle (queue empty, keeping VRAM free)"
                self.active_profile = None
                self.active_alias = None
                return False

        if self.active_profile != target_profile or self.proc is None or self.proc.poll() is not None:
            ok = await self.ensure_backend(target_profile)
            if not ok:
                self.effective_state = "paused"
                self.state_reason = f"failed to start {target_profile} backend"
                return False

        changed = self.effective_state != desired_state
        self.effective_state = desired_state
        self.active_profile = target_profile
        self.active_alias = model_cfg["alias"]
        if changed:
            self._state_event.set()
        return True

    async def wait_for_state_change(self, timeout: float = 2.0) -> None:
        self._state_event.clear()
        try:
            await asyncio.wait_for(self._state_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    def stop_backend_sync(self) -> None:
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

    async def stop_backend(self) -> None:
        async with self._proc_lock:
            await asyncio.to_thread(self.stop_backend_sync)

    async def ensure_backend(self, profile: str) -> bool:
        async with self._proc_lock:
            if self.active_profile == profile and self.proc is not None and self.proc.poll() is None:
                return True

            await asyncio.to_thread(self.stop_backend_sync)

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
            self._log_file = open(log_path, "ab")
            creationflags = PRIORITY_MAP.get(m_cfg.get("process_priority", "normal"), PRIORITY_MAP["normal"])
            creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)

            log.info("Starting llama-server (%s -> %s)...", profile, m_cfg["alias"])
            self.proc = subprocess.Popen(
                cmd,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )

            health_url = f"http://{srv_cfg['backend_host']}:{srv_cfg['backend_port']}/health"
            deadline = time.monotonic() + srv_cfg.get("backend_startup_timeout_seconds", 90)
            async with aiohttp.ClientSession() as session:
                while time.monotonic() < deadline:
                    if self.proc.poll() is not None:
                        log.error("llama-server exited early with code %s (see %s)", self.proc.returncode, log_path)
                        self.stop_backend_sync()
                        return False
                    try:
                        async with session.get(health_url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                            if resp.status == 200:
                                log.info("llama-server (%s) ready in VRAM/RAM.", m_cfg["alias"])
                                self.active_profile = profile
                                self.active_alias = m_cfg["alias"]
                                return True
                    except Exception:
                        pass
                    await asyncio.sleep(0.5)

            log.error("Timed out waiting for llama-server (%s) health check.", profile)
            self.stop_backend_sync()
            return False

    def set_override(self, mode: str) -> None:
        if mode not in ("auto", "paused", "low", "full"):
            raise ValueError(f"Invalid mode: {mode}")
        self.override = mode
        self._state_event.set()
