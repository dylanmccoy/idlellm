"""Windows resource monitor, mode state machine, and llama-server lifecycle manager."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import psutil
import pynvml

from backend_adapter import BackendAdapter, DirectBackendAdapter, PRIORITY_MAP, create_backend_adapter

log = logging.getLogger("idlellm.governor")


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
    """Monitors Windows idle/GPU state and controls the active backend adapter."""

    def __init__(self, cfg: dict[str, Any], backend: BackendAdapter | None = None) -> None:
        self.cfg = cfg
        self.backend: BackendAdapter = backend if backend is not None else create_backend_adapter(cfg)
        self.override: str = "auto"  # auto | paused | low | full
        self.effective_state: str = "paused"  # paused | low | full
        self.state_reason: str = "startup"
        self.active_profile: str | None = None
        self.active_alias: str | None = None
        self.last_metrics: SystemMetrics | None = None

        self._nvml_ok = False
        self._nvml_handle = None
        self._init_nvml()

        self._heavy_streak = 0
        self._heavy_cooldown_until = 0.0
        self._idle_ready_since: float | None = None
        self._queue_empty_since: float | None = None
        self._state_event = asyncio.Event()

    @property
    def proc(self) -> Any:
        """Backward-compatible accessor for the direct backend subprocess."""
        if isinstance(self.backend, DirectBackendAdapter):
            return self.backend.proc
        return None

    @proc.setter
    def proc(self, value: Any) -> None:
        if isinstance(self.backend, DirectBackendAdapter):
            self.backend.proc = value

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
        own_pid = self.backend.active_info().pid or -1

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

        own_running = self.backend.is_loaded()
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
            # Publish paused intent BEFORE stopping the backend so in-flight handlers
            # deterministically classify the resulting interruption as preemption.
            changed = self.effective_state != "paused"
            self.effective_state = "paused"
            self.active_profile = None
            self.active_alias = None
            if changed:
                self._state_event.set()
            if self.backend.is_loaded():
                log.info("Stopping backend (%s)", reason)
                await self.stop_backend()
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
            if not self.backend.is_loaded():
                self.effective_state = "paused"
                self.state_reason = "idle (queue empty, keeping VRAM free)"
                self.active_profile = None
                self.active_alias = None
                return False

        if self.active_profile != target_profile or not self.backend.is_loaded():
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
        self.active_profile = None
        self.active_alias = None
        self.backend.unload_sync()

    async def stop_backend(self) -> None:
        self.active_profile = None
        self.active_alias = None
        await self.backend.unload()

    async def ensure_backend(self, profile: str) -> bool:
        ok = await self.backend.ensure_loaded(profile)
        if ok:
            info = self.backend.active_info()
            self.active_profile = info.profile or profile
            self.active_alias = info.alias or self.cfg["models"][profile]["alias"]
        return ok

    def set_override(self, mode: str) -> None:
        if mode not in ("auto", "paused", "low", "full"):
            raise ValueError(f"Invalid mode: {mode}")
        self.override = mode
        self._state_event.set()
