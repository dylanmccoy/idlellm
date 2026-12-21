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

from backend_adapter import BackendAdapter, create_backend_adapter, profile_config
from coding_context import CODING_CONTEXTS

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
        self.override: str = "auto"
        self.effective_state: str = "paused"
        self.state_reason: str = "startup"
        self.active_profile: str | None = None
        self.active_alias: str | None = None
        coding = profile_config(cfg, "coding")
        self.coding_context = next(
            (key for key, preset in CODING_CONTEXTS.items()
             if preset.tokens == coding["ctx_size"]
             and preset.cache == coding["cache_type_k"] == coding["cache_type_v"]),
            "custom",
        )
        self.active_coding_context: str | None = None
        self._selection_version = 0
        self.last_metrics: SystemMetrics | None = None

        self._nvml_ok = False
        self._nvml_handle = None
        self._init_nvml()

        self._heavy_streak = 0
        self._heavy_cooldown_until = 0.0
        self._idle_ready_since: float | None = None
        self._queue_empty_since: float | None = None
        self._state_event = asyncio.Event()
        self._reconcile_lock = asyncio.Lock()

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
                # On WDDM per-process memory may be unavailable. Before loading,
                # all allocations are external, including desktop allocations.
                external_vram_mb = vram_used_mb if own_pid == -1 else sum(seen_pids.values())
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
        """Auto and Coding both honor GPU pressure, blocklists and cooldown."""
        if self.override not in ("auto", "coding"):
            return self.override, f"manual override ({self.override})"

        gov_cfg = self.cfg["governor"]
        heavy_cfg = gov_cfg["heavy_detection"]
        now = time.monotonic()

        if metrics.blocklist_hits:
            self._heavy_streak = heavy_cfg.get("consecutive_checks_to_trigger", 2)
            self._heavy_cooldown_until = now + heavy_cfg.get("cooldown_after_heavy_seconds", 20)
            self._idle_ready_since = None
            return "paused", f"blocked app running: {', '.join(metrics.blocklist_hits)}"

        own_running = self.backend.active_info().pid is not None
        free_mb = metrics.vram_total_mb - metrics.vram_used_mb
        low_headroom = metrics.vram_total_mb > 0 and free_mb < heavy_cfg.get("min_free_vram_mb", 0)
        gpu_busy_external = (
            low_headroom
            or metrics.external_vram_mb >= heavy_cfg.get("external_vram_threshold_mb", 4500)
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
                f"heavy GPU load detected (ext VRAM {metrics.external_vram_mb} MB, "
                f"free {free_mb} MB, GPU {metrics.gpu_util_percent}%)"
            )

        if now < self._heavy_cooldown_until:
            self._idle_ready_since = None
            return "paused", "cooling down after heavy GPU activity"

        if gpu_busy_external and not own_running:
            # Do not start a model between two samples confirming a busy GPU.
            return "paused", "checking GPU activity before loading"

        if self.override == "coding":
            grace = gov_cfg.get("coding_unload_grace_seconds", 120)
            return self._on_demand_state("coding", "coding", queue_has_work, now, grace, "coding enabled")

        idle_thresh = gov_cfg.get("idle_threshold_seconds", 180)
        if metrics.idle_seconds < idle_thresh:
            self._idle_ready_since = None
            browsing_mode = gov_cfg.get("browsing_behavior", "paused")
            if browsing_mode == "low":
                return "low", f"active desktop ({metrics.idle_seconds:.0f}s idle) -> low profile"
            return "paused", f"active desktop ({metrics.idle_seconds:.0f}s idle < {idle_thresh}s)"

        # Require brief hysteresis before loading the primary model.
        if self._idle_ready_since is None:
            self._idle_ready_since = now
        hyst = gov_cfg.get("idle_enter_hysteresis_seconds", 15)
        if (now - self._idle_ready_since) < hyst:
            return "paused", "entering idle hysteresis"

        grace = gov_cfg.get("queue_empty_unload_grace_seconds", 120)
        return self._on_demand_state(
            "full", "idle", queue_has_work, now, grace, f"PC idle ({metrics.idle_seconds:.0f}s)"
        )

    def _on_demand_state(
        self, state: str, profile: str, queue_has_work: bool, now: float, grace: float, reason: str
    ) -> tuple[str, str]:
        if not queue_has_work:
            if not self.backend.is_loaded() or self.active_profile != profile:
                return "paused", f"{reason} (no work, keeping VRAM free)"
            if self._queue_empty_since is None:
                self._queue_empty_since = now
            if (now - self._queue_empty_since) >= grace:
                return "paused", f"{reason} (queue empty for {grace}s, unloading VRAM)"
            return state, f"{reason} (keeping warm for {grace - (now - self._queue_empty_since):.0f}s)"
        self._queue_empty_since = None
        return state, reason

    async def reconcile(self, queue_has_work: bool, *, job_running: bool = False) -> bool:
        """Sample metrics, compute desired state, and start/stop llama-server if needed."""
        async with self._reconcile_lock:
            return await self._reconcile(queue_has_work, job_running)

    async def _reconcile(self, queue_has_work: bool, job_running: bool) -> bool:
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
            self.active_coding_context = None
            if changed:
                self._state_event.set()
            if self.backend.is_loaded():
                log.info("Stopping backend (%s)", reason)
                await self.stop_backend()
            return False

        target_profile = "idle" if desired_state == "full" else desired_state
        if target_profile != "coding" and not os.path.exists(self.cfg["models"][target_profile]["path"]):
            fallback = "low" if target_profile == "idle" else "idle"
            if os.path.exists(self.cfg["models"][fallback]["path"]):
                log.warning("Model for '%s' not found; falling back to '%s'.", target_profile, fallback)
                target_profile = fallback
        model_cfg = profile_config(self.cfg, target_profile)

        context_changed = (
            target_profile == self.active_profile == "coding"
            and self.active_coding_context != self.coding_context
        )
        if job_running and self.backend.is_loaded() and (self.active_profile != target_profile or context_changed):
            self.state_reason = f"finishing current request before switching to {target_profile}"
            return False

        if context_changed:
            # Both adapters reuse a loaded profile by name. Release the old
            # context before reusing the same alias with different KV settings.
            self.effective_state = "paused"
            self.state_reason = "releasing previous coding context"
            await self.stop_backend()
            if not queue_has_work or self.override != "coding":
                return False

        # If queue is empty past grace period in auto mode, keep VRAM free
        if self.override == "auto" and not queue_has_work:
            if not self.backend.is_loaded():
                self.effective_state = "paused"
                self.state_reason = "idle (queue empty, keeping VRAM free)"
                self.active_profile = None
                self.active_alias = None
                return False

        if self.active_profile != target_profile or not self.backend.is_loaded():
            if not await self._load_while_allowed(target_profile, desired_state):
                return False

        changed = self.effective_state != desired_state
        self.effective_state = desired_state
        self.active_profile = target_profile
        self.active_alias = model_cfg["alias"]
        if changed:
            self._state_event.set()
        return True

    async def _load_while_allowed(self, profile: str, state: str) -> bool:
        """Monitor desktop and GPU pressure even during a long cold start."""
        version = self._selection_version
        self.effective_state = "paused"
        self.active_alias = self.active_profile = None
        self.active_coding_context = None
        self.state_reason = f"loading {profile}"
        loading = asyncio.create_task(self.ensure_backend(profile))
        try:
            while True:
                await asyncio.wait({loading}, timeout=1)
                if version != self._selection_version:
                    self.state_reason = "mode or context changed while loading"
                    break
                if loading.done() and not loading.result():
                    self.state_reason = f"failed to start {profile} backend"
                    break
                current, reason = self.evaluate_desired_state(self.sample_metrics(), queue_has_work=True)
                if current != state:
                    self.state_reason = reason
                    break
                if loading.done():
                    return True
        finally:
            if not loading.done():
                loading.cancel()
                await asyncio.gather(loading, return_exceptions=True)
        await self.stop_backend()
        return False

    async def wait_for_state_change(self, timeout: float = 2.0) -> None:
        self._state_event.clear()
        try:
            await asyncio.wait_for(self._state_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    def stop_backend_sync(self) -> None:
        self.active_profile = None
        self.active_alias = None
        self.active_coding_context = None
        self.backend.unload_sync()

    async def stop_backend(self) -> None:
        self.active_profile = None
        self.active_alias = None
        self.active_coding_context = None
        await self.backend.unload()

    async def ensure_backend(self, profile: str) -> bool:
        context = self.coding_context if profile == "coding" else None
        ok = await self.backend.ensure_loaded(profile)
        if ok:
            info = self.backend.active_info()
            self.active_profile = info.profile or profile
            self.active_alias = info.alias or profile_config(self.cfg, profile)["alias"]
            self.active_coding_context = context
        return ok

    def set_override(self, mode: str, coding_context: str | None = None) -> None:
        if mode not in ("auto", "coding", "paused", "low", "full"):
            raise ValueError(f"Invalid mode: {mode}")
        if coding_context is not None:
            if mode != "coding" or not isinstance(coding_context, str) or coding_context not in CODING_CONTEXTS:
                raise ValueError("Use coding with one of " + ", ".join(CODING_CONTEXTS))
        if mode != self.override or (coding_context is not None and coding_context != self.coding_context):
            self._selection_version += 1
            self._idle_ready_since = None
            self._queue_empty_since = None
        if coding_context is not None:
            preset = CODING_CONTEXTS[coding_context]
            # The adapters and registry share this in-memory config. Leave YAML
            # and the background profile unchanged.
            self.cfg["models"]["idle"].setdefault("coding", {}).update(
                ctx_size=preset.tokens, cache_type_k=preset.cache, cache_type_v=preset.cache,
            )
            self.coding_context = coding_context
        self.override = mode
        self._state_event.set()
